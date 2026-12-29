"""Neutral §10 interchange exporters: `gradients.json`, ParaView `.vtk`, and `.rfpack.zip`.

Strictly preserves solved values without silent passivity enforcement and rejects unsafe
archive member paths (zip-slip protection) and mismatched SHA-256 digests on load.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.text_io import decode_text_bytes
from rfauto_helm.spi import SolveReceipt

# Authentic v1/v2 `.rfpack.zip` optional payload keys (19 total including nominal touchstone)
RFPACK_ALL_REGISTERED_KEYS: tuple[str, ...] = (
    "accuracy_certificate",
    "gradients",
    "corner_manifest",
    "contract_mask",
    "contract_report",
    "kb_provenance",
    "mesh_quality",
    "geometry_spec",
    "farfield",
    "budget_context",
    "thermal_drift",
    "calibration_profile",
    "causal_receipt",
    "poynting_audit",
    "hb_receipt",
    "load_pull_receipt",
    "layout_ports",
    "solver_hints",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_rel_member(name: str) -> str:
    """Validate that a ZIP archive member name is a strict safe relative POSIX path."""
    if "\x00" in name:
        raise ValueError(f"Unsafe NUL byte in rfpack path: {name!r}")
    norm = name.replace("\\", "/")
    if not norm or norm.startswith("/") or ":" in norm:
        raise ValueError(f"Unsafe absolute or drive-prefixed rfpack path: {name!r}")
    pp = PurePosixPath(norm)
    if pp.is_absolute() or ".." in pp.parts:
        raise ValueError(f"Unsafe traversal rfpack path: {name!r}")
    return pp.as_posix()


def export_gradients_json(
    receipt: SolveReceipt,
    path: str | Path,
    *,
    case: str = "",
    mode: str | None = None,
) -> Path:
    """Write §10 ``gradients.json`` from a receipt carrying exact adjoint ``adjoint_dS_dp``.

    Refuses to fabricate ``gradients.json`` from legacy ``dS/df`` proxies.
    """
    dS_map = receipt.artifacts.get("adjoint_dS_dp")
    if not isinstance(dS_map, dict) or not dS_map:
        raise ValueError(
            "Receipt does not contain exact 'adjoint_dS_dp'; run solve(..., compute_adjoint=True) "
            "on a supported case or operator with 'param_derivatives'."
        )
    adj_meta = receipt.convergence.get("adjoint", {})
    eff_mode = str(mode if mode is not None else adj_meta.get("mode", "exact_adjoint"))
    eff_case = str(case or adj_meta.get("case", ""))
    adj_freqs_raw = receipt.artifacts.get("adjoint_freqs_hz")
    if adj_freqs_raw is not None:
        freqs_hz = [float(f) for f in np.asarray(adj_freqs_raw, dtype=np.float64).ravel()]
    else:
        freqs_hz = [float(f) for f in receipt.s_params.freqs_hz]

    params_payload: dict[str, dict[str, Any]] = {}
    for pname, dS_raw in dS_map.items():
        arr = np.asarray(dS_raw, dtype=np.complex128)
        n_ports = int(arr.shape[1]) if arr.ndim == 3 else 0
        s11 = arr[:, 0, 0] if n_ports >= 1 else np.zeros(arr.shape[0], dtype=np.complex128)
        s21 = arr[:, 1, 0] if n_ports >= 2 else np.zeros(arr.shape[0], dtype=np.complex128)
        params_payload[str(pname)] = {
            "max_abs_dS": float(np.max(np.abs(arr))),
            "mean_abs_dS21": float(np.mean(np.abs(s21))),
            "mean_abs_dS11": float(np.mean(np.abs(s11))),
            "dS_real": np.asarray(arr.real, dtype=np.float64).tolist(),
            "dS_imag": np.asarray(arr.imag, dtype=np.float64).tolist(),
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "provenance": "exact_adjoint_helm",
        "case": eff_case,
        "mode": eff_mode,
        "freqs_hz": freqs_hz,
        "params": params_payload,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return target


def export_sensitivity_vtk(
    path: str | Path,
    nodes: np.ndarray,
    tets: np.ndarray,
    cell_sensitivities: np.ndarray,
    *,
    field_name: str = "sensitivity",
) -> Path:
    """Export tetrahedral cell sensitivities as ASCII Legacy VTK ``UNSTRUCTURED_GRID``."""
    pts = np.asarray(nodes, dtype=np.float64)
    cells = np.asarray(tets, dtype=np.int64)
    vals = np.asarray(cell_sensitivities, dtype=np.float64).ravel()
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"nodes must have shape (N, 3), got {pts.shape}")
    if cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError(f"tets must have shape (M, 4), got {cells.shape}")
    if vals.size != cells.shape[0]:
        raise ValueError(
            f"cell_sensitivities length {vals.size} does not match n_tets {cells.shape[0]}"
        )
    if not np.all(np.isfinite(vals)):
        raise ValueError("cell_sensitivities contains non-finite values")

    n_pts = int(pts.shape[0])
    n_cells = int(cells.shape[0])
    lines: list[str] = [
        "# vtk DataFile Version 3.0",
        "rfauto-helm adjoint sensitivity field",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {n_pts} double",
    ]
    for i in range(n_pts):
        lines.append(f"{pts[i, 0]:.12g} {pts[i, 1]:.12g} {pts[i, 2]:.12g}")

    lines.append(f"CELLS {n_cells} {n_cells * 5}")
    for i in range(n_cells):
        c0, c1, c2, c3 = cells[i]
        lines.append(f"4 {c0} {c1} {c2} {c3}")

    lines.append(f"CELL_TYPES {n_cells}")
    lines.extend(["10"] * n_cells)  # VTK_TETRA = 10

    safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in field_name)
    lines.append(f"CELL_DATA {n_cells}")
    lines.append(f"SCALARS {safe_name or 'sensitivity'} double 1")
    lines.append("LOOKUP_TABLE default")
    for i in range(n_cells):
        lines.append(f"{vals[i]:.12e}")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def export_rfpack(
    out_zip: str | Path,
    receipt: SolveReceipt,
    *,
    touchstone_path: str | Path | None = None,
    gradients_path: str | Path | None = None,
    corner_manifest_path: str | Path | None = None,
    contract_mask_path: str | Path | None = None,
    contract_report_path: str | Path | None = None,
    kb_provenance_path: str | Path | None = None,
    mesh_quality_path: str | Path | None = None,
    mesh_quality: dict[str, Any] | None = None,
    geometry_spec_path: str | Path | None = None,
    geometry_spec: dict[str, Any] | None = None,
    farfield_path: str | Path | None = None,
    farfield: dict[str, Any] | None = None,
    budget_context_path: str | Path | None = None,
    budget_context: dict[str, Any] | None = None,
    thermal_drift_path: str | Path | None = None,
    thermal_drift: dict[str, Any] | None = None,
    calibration_profile_path: str | Path | None = None,
    calibration_profile: dict[str, Any] | None = None,
    causal_receipt_path: str | Path | None = None,
    causal_receipt: dict[str, Any] | None = None,
    poynting_audit_path: str | Path | None = None,
    poynting_audit: dict[str, Any] | None = None,
    hb_receipt_path: str | Path | None = None,
    hb_receipt: dict[str, Any] | None = None,
    load_pull_receipt_path: str | Path | None = None,
    load_pull_receipt: dict[str, Any] | None = None,
    layout_ports_path: str | Path | None = None,
    layout_ports: dict[str, Any] | None = None,
    measured_mask: np.ndarray | None = None,
    design_id: str | None = None,
    geometry_revision: str | None = None,
    solve_request_id: str | None = None,
    solve_receipt_id: str | None = None,
    observation_id: str | None = None,
    artifact_id: str | None = None,
    derived_from: str | None = None,
    reexport_of: str | None = None,
    extra_payloads: Mapping[str, Any] | None = None,
    created_by: str = "rfauto-helm",
) -> Path:
    """Create a §10 ``RFAuto Portable Bundle`` (``.rfpack.zip``) with SHA-256 verification.

    Maintains `schema_version = "1.0"` backward compatibility with 16 authentic v1/v2
    payloads (`touchstone`, `accuracy_certificate`, `gradients`, `corner_manifest`,
    `contract_mask`, `contract_report`, `kb_provenance`, `mesh_quality`, `geometry_spec`,
    `farfield`, `budget_context`, `thermal_drift`, `calibration_profile`, `causal_receipt`,
    `poynting_audit`, `hb_receipt`) plus safe `extra_payloads` unknown-key passthrough.
    """
    target = Path(out_zip)
    target.parent.mkdir(parents=True, exist_ok=True)

    n_ports = int(receipt.s_params.s_matrix.shape[1]) if receipt.s_params.s_matrix.ndim == 3 else 2
    if touchstone_path is not None:
        from rfauto_helm.io.neutral_contract import resolve_touchstone_path

        ts_src = resolve_touchstone_path(touchstone_path, n_ports)
        if not ts_src.is_file():
            ts_src = Path(touchstone_path)
        ts_bytes = ts_src.read_bytes()
        norm_suffix = resolve_touchstone_path(f"nominal{ts_src.suffix.lower()}", n_ports).suffix
        ts_member = _validate_rel_member(f"nominal{norm_suffix}")
    else:
        import tempfile

        ts_member = f"nominal.s{n_ports}p"
        with tempfile.TemporaryDirectory() as td:
            tmp_ts = Path(td) / ts_member
            write_touchstone(tmp_ts, receipt.s_params)
            ts_bytes = tmp_ts.read_bytes()

    ts_sha = _sha256_bytes(ts_bytes)
    files_map: dict[str, str] = {}
    extra_entries: list[tuple[str, bytes]] = []

    cert = receipt.convergence.get("accuracy_certificate")
    if isinstance(cert, dict):
        cert_bytes = (json.dumps(cert, allow_nan=False, indent=2) + "\n").encode("utf-8")
        files_map["accuracy_certificate"] = "accuracy_certificate.json"
        extra_entries.append(("accuracy_certificate.json", cert_bytes))

    optional_inputs: list[tuple[str, str, str | Path | None]] = [
        ("gradients", "gradients.json", gradients_path),
        ("corner_manifest", "corner_manifest.json", corner_manifest_path),
        ("contract_mask", "contract_mask.json", contract_mask_path),
        ("contract_report", "contract_report.json", contract_report_path),
        ("kb_provenance", "kb_provenance.json", kb_provenance_path),
        ("mesh_quality", "mesh_quality.json", mesh_quality_path),
        ("geometry_spec", "geometry_spec.json", geometry_spec_path),
        ("farfield", "farfield.json", farfield_path),
        ("budget_context", "budget_context.json", budget_context_path),
        ("thermal_drift", "thermal_drift.json", thermal_drift_path),
        ("calibration_profile", "calibration_profile.json", calibration_profile_path),
        ("causal_receipt", "causal_receipt.json", causal_receipt_path),
        ("poynting_audit", "poynting_audit.json", poynting_audit_path),
        ("hb_receipt", "hb_receipt.json", hb_receipt_path),
        ("load_pull_receipt", "load_pull_receipt.json", load_pull_receipt_path),
        ("layout_ports", "layout_ports.json", layout_ports_path),
    ]
    for key, member_name, src_path in optional_inputs:
        if src_path is not None:
            safe_name = _validate_rel_member(member_name)
            files_map[key] = safe_name
            extra_entries.append((safe_name, Path(src_path).read_bytes()))

    optional_dicts: list[tuple[str, str, dict[str, Any] | None]] = [
        ("mesh_quality", "mesh_quality.json", mesh_quality),
        ("geometry_spec", "geometry_spec.json", geometry_spec),
        ("farfield", "farfield.json", farfield),
        ("budget_context", "budget_context.json", budget_context),
        ("thermal_drift", "thermal_drift.json", thermal_drift),
        ("calibration_profile", "calibration_profile.json", calibration_profile),
        ("causal_receipt", "causal_receipt.json", causal_receipt),
        ("poynting_audit", "poynting_audit.json", poynting_audit),
        ("hb_receipt", "hb_receipt.json", hb_receipt),
        ("load_pull_receipt", "load_pull_receipt.json", load_pull_receipt),
        ("layout_ports", "layout_ports.json", layout_ports),
    ]
    for key, member_name, payload_dict in optional_dicts:
        if payload_dict is not None and key not in files_map:
            safe_name = _validate_rel_member(member_name)
            payload_bytes = (json.dumps(payload_dict, allow_nan=False, indent=2) + "\n").encode(
                "utf-8"
            )
            files_map[key] = safe_name
            extra_entries.append((safe_name, payload_bytes))

    if extra_payloads is not None:
        for raw_key, raw_val in extra_payloads.items():
            key_s = str(raw_key)
            if raw_val is None:
                continue
            if key_s.strip().lower() in ("manifest", "manifest.json"):
                raise ValueError("Cannot overwrite reserved rfpack member 'manifest.json'")
            safe_name = _validate_rel_member(
                key_s if key_s.lower().endswith(".json") else f"{key_s}.json"
            )
            if safe_name.lower() == "manifest.json":
                raise ValueError("Cannot overwrite reserved rfpack member 'manifest.json'")
            if key_s in files_map:
                continue
            if isinstance(raw_val, (str, Path)):
                payload_bytes = Path(raw_val).read_bytes()
            elif isinstance(raw_val, bytes):
                payload_bytes = raw_val
            else:
                payload_bytes = (json.dumps(raw_val, allow_nan=False, indent=2) + "\n").encode(
                    "utf-8"
                )
            files_map[key_s] = safe_name
            extra_entries.append((safe_name, payload_bytes))

    files_sha256: dict[str, str] = {}
    member_to_bytes = {mname: pbytes for mname, pbytes in extra_entries}
    for key, mname in files_map.items():
        if mname in member_to_bytes:
            files_sha256[key] = _sha256_bytes(member_to_bytes[mname])

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_type": "rfauto_rfpack",
        "created_by": str(created_by),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "touchstone": ts_member,
        "touchstone_sha256": ts_sha,
        "files": files_map,
        "files_sha256": files_sha256,
    }
    eff_mask = measured_mask if measured_mask is not None else receipt.measured_mask
    if eff_mask is not None:
        manifest["measured_mask"] = np.asarray(eff_mask, dtype=bool).tolist()
    prov_fields: dict[str, Any] = {}
    existing_prov = receipt.artifacts.get("provenance_chain")
    if isinstance(existing_prov, Mapping):
        prov_fields.update(existing_prov)
    for k_p, v_p in (
        ("design_id", design_id),
        ("geometry_revision", geometry_revision),
        ("solve_request_id", solve_request_id),
        ("solve_receipt_id", solve_receipt_id),
        ("observation_id", observation_id),
        ("artifact_id", artifact_id),
        ("derived_from", derived_from),
        ("reexport_of", reexport_of),
    ):
        if v_p is not None:
            prov_fields[k_p] = str(v_p)
    if prov_fields:
        prov_fields.setdefault("schema_version", "1.0")
        prov_fields.setdefault("touchstone_sha256", ts_sha)
        manifest["provenance_chain"] = prov_fields
    manifest_bytes = (json.dumps(manifest, allow_nan=False, indent=2) + "\n").encode("utf-8")

    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr(ts_member, ts_bytes)
        for member_name, payload_bytes in extra_entries:
            zf.writestr(member_name, payload_bytes)
    return target


def load_rfpack(zip_path: str | Path) -> dict[str, Any]:
    """Load and verify a §10 ``.rfpack.zip`` bundle (path-traversal & SHA-256 checks)."""
    p = Path(zip_path)
    with zipfile.ZipFile(p, mode="r") as zf:
        for info in zf.infolist():
            _validate_rel_member(info.filename)

        if "manifest.json" not in zf.namelist():
            raise ValueError(f"rfpack {p} is missing required 'manifest.json'")
        manifest = json.loads(decode_text_bytes(zf.read("manifest.json"), errors="replace"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must be a JSON object")
        if str(manifest.get("schema_version")) != "1.0":
            raise ValueError(
                f"Unsupported rfpack schema_version {manifest.get('schema_version')!r}"
            )
        if manifest.get("bundle_type") != "rfauto_rfpack":
            raise ValueError(f"Invalid rfpack bundle_type {manifest.get('bundle_type')!r}")

        ts_name = _validate_rel_member(str(manifest["touchstone"]))
        if ts_name not in zf.namelist():
            raise ValueError(f"rfpack {p} is missing declared touchstone {ts_name!r}")
        ts_bytes = zf.read(ts_name)
        expected_sha = str(manifest.get("touchstone_sha256", "")).lower()
        actual_sha = _sha256_bytes(ts_bytes).lower()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"rfpack touchstone SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

        parsed_files: dict[str, Any] = {}
        files_map = manifest.get("files", {})
        files_sha = manifest.get("files_sha256")
        if isinstance(files_map, dict):
            for key, member in files_map.items():
                safe_m = _validate_rel_member(str(member))
                if safe_m not in zf.namelist():
                    raise ValueError(f"rfpack {p} is missing declared file {safe_m!r}")
                raw = zf.read(safe_m)
                if isinstance(files_sha, dict) and key in files_sha:
                    exp_fsha = str(files_sha[key]).lower()
                    act_fsha = _sha256_bytes(raw).lower()
                    if act_fsha != exp_fsha:
                        raise ValueError(
                            f"rfpack file {key!r} SHA-256 mismatch: "
                            f"expected {exp_fsha}, got {act_fsha}"
                        )
                if safe_m.lower().endswith(".json"):
                    parsed_files[str(key)] = json.loads(decode_text_bytes(raw, errors="replace"))
                else:
                    parsed_files[str(key)] = raw

    return {
        "manifest": manifest,
        "touchstone_name": ts_name,
        "touchstone_bytes": ts_bytes,
        "files": parsed_files,
        "measured_mask": manifest.get("measured_mask"),
        "provenance_chain": manifest.get("provenance_chain"),
    }


__all__ = [
    "RFPACK_ALL_REGISTERED_KEYS",
    "export_gradients_json",
    "export_rfpack",
    "export_sensitivity_vtk",
    "load_rfpack",
]
