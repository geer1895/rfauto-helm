"""Shared CLI helpers for Touchstone export, port impedance telemetry & version parsing."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.io.neutral_contract import resolve_touchstone_path, write_touchstone


def resolve_spec_path(raw: str | Path) -> Path:
    """Resolve `--spec` path, falling back to bundled `rfauto_helm/examples_specs/` JSONs."""
    p = Path(raw)
    if p.exists():
        return p
    norm = str(raw).replace("\\", "/").lstrip("./")
    if norm.startswith("examples/specs/"):
        bundled = Path(__file__).resolve().parents[1] / "examples_specs" / p.name
        if bundled.is_file():
            return bundled
    return p


def _write_touchstone_cli(
    requested_out: str | Path,
    s_params: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write Touchstone via `resolve_touchstone_path` and report suffix & version metadata."""
    n_ports = int(s_params.s_matrix.shape[1]) if s_params.s_matrix.ndim == 3 else 0
    req_path = Path(requested_out)
    resolved = resolve_touchstone_path(req_path, n_ports)
    out_path = write_touchstone(req_path, s_params)
    pz_arr = np.asarray(s_params.port_z, dtype=np.complex128).ravel()
    if n_ports > 1 and pz_arr.size >= n_ports:
        pz_vals = [float(np.real(pz_arr[i])) for i in range(n_ports)]
        is_v20 = not np.allclose(pz_vals, pz_vals[0], rtol=1.0e-9, atol=1.0e-9)
    else:
        is_v20 = False
    meta: dict[str, Any] = {"touchstone_version": "2.0" if is_v20 else "1.1"}
    if resolved != req_path:
        print(
            f"Warning: adjusted Touchstone output suffix from {req_path} to {out_path} "
            f"for {n_ports}-port network.",
            file=sys.stderr,
        )
        meta["requested_out"] = str(req_path)
        meta["out_suffix_adjusted"] = True
    return out_path, meta


def _extract_port_impedance_telemetry(
    sys_em: Any, *, ref_freq_hz: float | None = None
) -> dict[str, Any]:
    """Return honest `port_z0_ohms`, `port_modal_z0_ohms`, and `port_normalization`."""
    pz_refs = [float(z) for z in np.asarray(sys_em.port_z_refs, dtype=np.float64).ravel()]
    disp_list = list(getattr(sys_em, "port_dispersion", ()) or ())
    renorm_flags = list(getattr(sys_em, "port_renorm_enabled", ()) or ())
    lumped_flags = list(getattr(sys_em, "port_is_lumped", ()) or ())
    modal_z0: list[float | None] = []
    for p_idx in range(len(pz_refs)):
        val: float | None = None
        is_lp = p_idx < len(lumped_flags) and bool(lumped_flags[p_idx])
        if not is_lp and p_idx < len(disp_list):
            dspec = disp_list[p_idx]
            samples = [
                float(z)
                for z in getattr(dspec, "z0_sample_ohm", ())
                if math.isfinite(float(z)) and float(z) > 0.0
            ]
            if samples:
                val = float(np.median(samples))
            elif (
                getattr(dspec, "kind", None) == "waveguide"
                and ref_freq_hz is not None
                and math.isfinite(float(ref_freq_hz))
                and float(ref_freq_hz) > 0.0
            ):
                beta_f = dspec.eval_beta(float(ref_freq_hz))
                if float(np.real(beta_f)) > 1.0e-6:
                    omega_f = 2.0 * math.pi * float(ref_freq_hz)
                    val = float(omega_f * (4.0e-7 * math.pi) / float(np.real(beta_f)))
        modal_z0.append(val)
    n_p = len(pz_refs)
    if n_p > 0 and len(renorm_flags) == n_p and all(renorm_flags):
        norm_mode = "kurokawa_renorm"
    elif n_p > 0 and len(lumped_flags) == n_p and all(lumped_flags):
        norm_mode = "lumped"
    elif any(renorm_flags):
        norm_mode = "mixed"
    else:
        norm_mode = "modal"
    return {
        "port_z0_ohms": pz_refs,
        "port_modal_z0_ohms": modal_z0,
        "port_normalization": norm_mode,
        "port_mode_reports": [
            rep.to_dict() for rep in getattr(sys_em, "port_mode_reports", ())
        ],
    }


def _parse_renorm_ohm(raw: str | float | None) -> float | str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.lower() == "modal":
            return "modal"
        try:
            val = float(s)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --renorm-ohm {raw!r}; expected positive float or 'modal'"
            ) from exc
    else:
        val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"--renorm-ohm must be finite and positive (or 'modal'), got {raw!r}")
    return val



def _normalize_version_pep440(raw: str) -> str:
    """Normalize PEP 440 and Cargo SemVer pre-release strings (e.g. 2.0.0-rc.1 -> 2.0.0rc1)."""
    text = raw.strip()
    norm = re.sub(r"-rc\.(\d+)$", r"rc\1", text)
    norm = re.sub(r"-alpha\.(\d+)$", r"a\1", norm)
    norm = re.sub(r"-beta\.(\d+)$", r"b\1", norm)
    return norm




__all__ = [
    "_extract_port_impedance_telemetry",
    "_normalize_version_pep440",
    "_parse_renorm_ohm",
    "_write_touchstone_cli",
    "resolve_spec_path",
]
