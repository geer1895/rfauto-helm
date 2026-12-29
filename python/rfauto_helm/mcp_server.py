"""Optional zero-LLM read/compute MCP server for ``rfauto-helm`` (lazy ``mcp`` SDK import).

All 13 tools are direct-callable deterministic Python functions returning JSON-serializable
dictionaries (safe with ``json.dumps(..., allow_nan=False)``) without requiring the ``mcp``
package unless :func:`run_stdio_server` is invoked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.io.rfpack import export_gradients_json, export_rfpack
from rfauto_helm.plugin import _probe_backends, rfauto_helm_solver
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY, ProblemDescriptor, recommend_plugins
from rfauto_helm.signoff.rf_signoff import audit_sparam_physics


def helm_info() -> dict[str, Any]:
    """Return engine version, backends, hardware profile & capabilities (read-only).

    Do NOT call this tool to run a solve or validate geometry; use `helm_solve_*` instead.
    """
    caps = rfauto_helm_solver.capabilities()
    return {
        "name": "rfauto-helm",
        "version": __version__,
        "license": "Apache-2.0",
        "standalone": True,
        "uses_llm": False,
        "backends": _probe_backends(),
        "capabilities": caps,
    }


def helm_recommend_plugins(problem: Mapping[str, Any]) -> dict[str, Any]:
    """Recommend default and specialized plugins for a ProblemDescriptor dict (read-only).

    Units: `n_dofs>=0`, `n_freqs>=1`. Do NOT call this tool when you already chose a CLI
    subcommand/archetype or want S-parameters.
    """
    valid_fields = set(ProblemDescriptor.__dataclass_fields__.keys())
    unknown = sorted(str(k) for k in problem if k not in valid_fields)
    if unknown:
        raise ValueError(
            f"Unknown ProblemDescriptor field(s): {unknown}; "
            f"allowed: {sorted(valid_fields)}"
        )
    filtered = {k: v for k, v in problem.items() if k in valid_fields}
    desc = ProblemDescriptor(**filtered)
    rec = recommend_plugins(desc)
    return {
        "universal_defaults": list(rec.universal_defaults),
        "recommended_specialized": list(rec.recommended_specialized),
        "reasons": dict(rec.reasons),
        "total_plugins": len(PLUGIN_REGISTRY),
    }


def helm_audit_snp(path: str) -> dict[str, Any]:
    """Audit Touchstone `.sNp` passivity, reciprocity & Kramers-Kronig causality (read-only).

    Expects an existing `.sNp` path (zero mutation, zero passivity enforcement). Do NOT call
    this tool for CAD/CAM layout comparison (use `helm_verify_cam_equiv`) or de-embedding.
    """
    sp = read_touchstone(path)
    aud = audit_sparam_physics(sp.freqs_hz, sp.s_matrix)
    return {
        "path": str(path),
        "ok": bool(aud.is_passive and aud.is_reciprocal),
        "n_freqs": int(sp.freqs_hz.size),
        "n_ports": int(sp.s_matrix.shape[1]),
        "audit": aud.to_dict(),
    }


def helm_solve_case(
    case: str,
    f_start_hz: float,
    f_stop_hz: float,
    n_freqs: int = 21,
    *,
    compute_adjoint: bool = False,
    deterministic: bool = False,
    out_touchstone: str | None = None,
) -> dict[str, Any]:
    """Run a built-in EM benchmark case sweep.

    Units: `f_start_hz`, `f_stop_hz` in Hz (`0 <= f_start_hz < f_stop_hz`), `n_freqs >= 2`.
    Do NOT call this tool for custom `.kicad_pcb`/`.xml`/Gerber layouts (use `helm_solve_board`
    or `helm_solve_geom`) or nonlinear PA/mixer HB (use `helm_solve_hb`).
    """
    if n_freqs < 2:
        raise ValueError("n_freqs must be >= 2")
    if f_stop_hz <= f_start_hz:
        raise ValueError("f_stop_hz must be > f_start_hz")
    freqs = np.linspace(float(f_start_hz), float(f_stop_hz), int(n_freqs), dtype=np.float64)
    rec = rfauto_helm_solver.solve(
        {"case": str(case), "freqs_hz": freqs, "deterministic": bool(deterministic)},
        compute_adjoint=bool(compute_adjoint),
    )
    ts_written: str | None = None
    if out_touchstone is not None:
        ts_written = str(write_touchstone(out_touchstone, rec.s_params))

    s_mat = rec.s_params.s_matrix
    max_sv = float(np.max(np.linalg.svd(s_mat, compute_uv=False))) if s_mat.size > 0 else 0.0
    out: dict[str, Any] = {
        "ok": True,
        "engine_version": __version__,
        "case": str(case),
        "n_freqs": int(freqs.size),
        "n_ports": int(s_mat.shape[1]),
        "passivity_max_sv": max_sv,
        "touchstone_path": ts_written,
        "convergence": {
            "n_anchors": int(rec.convergence.get("n_anchors", 0)),
            "anchor_ratio": float(rec.convergence.get("anchor_ratio", 0.0)),
            "n_variational_skips": int(rec.convergence.get("n_variational_skips", 0)),
            "max_rel_residual": float(rec.convergence.get("max_rel_residual", 0.0)),
            "t_total_e2e_s": float(rec.convergence.get("t_total_e2e_s", 0.0)),
            "backend_name": str(rec.convergence.get("backend_name", "")),
            "adjoint": rec.convergence.get("adjoint"),
            "accuracy_certificate": rec.convergence.get("accuracy_certificate"),
        },
        "warnings": list(rec.warnings),
    }
    if compute_adjoint and isinstance(rec.artifacts.get("gradients"), dict):
        out["gradients"] = {k: float(v) for k, v in rec.artifacts["gradients"].items()}
    return out


def helm_export_rfpack(
    out_zip: str,
    case: str,
    f_start_hz: float,
    f_stop_hz: float,
    n_freqs: int = 21,
    *,
    compute_adjoint: bool = False,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Solve a built-in case and bundle results into a neutral `.rfpack.zip` archive.

    Units: `f_start_hz`, `f_stop_hz` in Hz (`0 <= f_start_hz < f_stop_hz`), `n_freqs >= 2`.
    Do NOT call this tool when you only need metrics without creating a zip archive.
    """
    if n_freqs < 2:
        raise ValueError("n_freqs must be >= 2")
    if f_stop_hz <= f_start_hz:
        raise ValueError("f_stop_hz must be > f_start_hz")
    from rfauto_helm.backends.determinism import deterministic_execution

    freqs = np.linspace(float(f_start_hz), float(f_stop_hz), int(n_freqs), dtype=np.float64)
    with deterministic_execution(bool(deterministic)):
        rec = rfauto_helm_solver.solve(
            {"case": str(case), "freqs_hz": freqs, "deterministic": bool(deterministic)},
            compute_adjoint=bool(compute_adjoint),
        )
    import tempfile

    target_zip = Path(out_zip)
    with tempfile.TemporaryDirectory() as td:
        grad_path: Path | None = None
        if compute_adjoint and isinstance(rec.artifacts.get("adjoint_dS_dp"), dict):
            grad_path = export_gradients_json(rec, Path(td) / "gradients.json", case=str(case))
        export_rfpack(target_zip, rec, gradients_path=grad_path)

    return {
        "ok": True,
        "engine_version": __version__,
        "case": str(case),
        "rfpack_path": str(target_zip),
        "has_gradients": bool(
            compute_adjoint and isinstance(rec.artifacts.get("adjoint_dS_dp"), dict)
        ),
        "warnings": list(rec.warnings),
    }


def helm_solve_board(
    case: str = "microstrip_50ohm",
    f_start_hz: float = 0.0,
    f_stop_hz: float = 20.0e9,
    n_freqs: int = 51,
    *,
    spec: str | Mapping[str, Any] | None = None,
    layout_file: str | None = None,
    smd_bindings: str | Mapping[str, Any] | None = None,
    smd_tune: bool = False,
    emit_layout_patch: str | None = None,
    etch_corners_um: float | None = None,
    etch_out_dir: str | None = None,
    optimize: bool = False,
    homotopy_alpha: float | None = None,
    rfjit_cache_dir: str | None = None,
    out_noise: str | None = None,
    max_anchors: int = 12,
    deterministic: bool = False,
    compute_adjoint: bool = False,
    compute_sensitivity_map: bool = False,
    use_voronoi_lfs: bool = False,
    solver_hints: str | None = None,
    contract_mask: str | None = None,
    out_touchstone: str | None = None,
    out_poynting: str | None = None,
    out_ports: str | None = None,
    out_gradients: str | None = None,
    out_spice: str | None = None,
    out_rfpack: str | None = None,
    dry_run: bool = False,
    threads: int | None = None,
    max_rss_mb: float | None = None,
    detail: str = "full",
    close_to_contract: bool = False,
    verify_full_cold: bool = False,
    worst_case_corner: bool = False,
    baseline: str | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run 2.5D board-level prism FEM + DC-anchored Krylov sweep (or `dry_run=True` preflight).

    Units: `f_start_hz`/`f_stop_hz` in Hz (`0 <= f_start_hz < f_stop_hz`), `n_freqs >= 2`,
    dimensions in meters (`sub_height_m <= 0.2`). Do NOT call for full-3D radiation/far-field
    (use `helm_solve_geom`) or nonlinear active circuits (use `helm_solve_hb`).
    """
    import json

    from rfauto_helm.fem.prism_board_solver import run_board_case
    from rfauto_helm.limits import check_memory_budget, compact_payload, resource_guard
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    spec_overrides: dict[str, Any] = {}
    eff_case = str(case)
    if isinstance(spec, Mapping):
        spec_overrides = dict(spec)
    elif isinstance(spec, str) and spec.strip():
        from rfauto_helm.cli.common import resolve_spec_path
        from rfauto_helm.io.text_io import read_text_bom_safe

        loaded_sp = json.loads(read_text_bom_safe(resolve_spec_path(spec)))
        if not isinstance(loaded_sp, dict):
            raise ValueError("spec JSON must be an object")
        spec_overrides = dict(loaded_sp)
    if "case" in spec_overrides and isinstance(spec_overrides["case"], str):
        eff_case = str(spec_overrides["case"])

    if dry_run:
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec = dict(spec_overrides)
        pf_spec.update(
            {
                "case": eff_case,
                "f_start_hz": float(f_start_hz),
                "f_stop_hz": float(f_stop_hz),
                "n_freqs": int(n_freqs),
            }
        )
        return preflight_spec(
            pf_spec,
            mode="board",
            layout_file=layout_file,
            max_rss_mb=max_rss_mb,
        )

    if n_freqs < 2:
        raise ValueError("n_freqs must be >= 2")
    if f_start_hz < 0.0 or f_stop_hz <= f_start_hz:
        raise ValueError("Require 0.0 <= f_start_hz < f_stop_hz")

    if max_rss_mb is not None:
        from rfauto_helm.solver.preflight import _estimate_dofs

        est_d, est_nz = _estimate_dofs("board", {"case": eff_case, **spec_overrides}, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_mb))

    opt_alpha: float | None = None
    if bool(optimize):
        opt_alpha = float(homotopy_alpha) if homotopy_alpha is not None else 1.5e9
    elif homotopy_alpha is not None:
        opt_alpha = float(homotopy_alpha)

    freqs = np.linspace(float(f_start_hz), float(f_stop_hz), int(n_freqs), dtype=np.float64)
    with resource_guard(threads=threads, max_rss_mb=max_rss_mb, deterministic=bool(deterministic)):
        res = run_board_case(
            eff_case,
            freqs,
            layout_file=layout_file,
            smd_bindings=smd_bindings,
            smd_tune=bool(smd_tune),
            emit_layout_patch=emit_layout_patch,
            deterministic=bool(deterministic),
            compute_adjoint=bool(compute_adjoint),
            compute_sensitivity_map=bool(compute_sensitivity_map),
            export_spice_subckt_path=out_spice,
            max_anchors=int(max_anchors),
            spec_overrides=spec_overrides,
            use_voronoi_lfs=bool(use_voronoi_lfs),
            solver_hints=solver_hints,
            contract_mask=contract_mask,
            optimize_homotopy_alpha=opt_alpha,
            etch_corners_um=None if etch_corners_um is None else float(etch_corners_um),
            etch_out_dir=etch_out_dir,
            rfjit_cache_dir=rfjit_cache_dir,
            backend=str(backend or "auto"),
        )
    model = res["model"]
    sw = res["sweep"]
    poy = res["poynting_audit"]
    poy_dict = poy.to_dict()

    n_out_ports = int(sw.s_matrices.shape[1]) if sw.s_matrices.ndim == 3 else int(model.n_ports)
    port_z_arr = np.asarray(model.port_z0_ohms[:n_out_ports], dtype=np.float64)
    if port_z_arr.size < n_out_ports:
        port_z_arr = np.full(n_out_ports, float(model.z0_ohms), dtype=np.float64)
    sparam = SParamData(
        freqs_hz=sw.freqs_hz,
        s_matrix=sw.s_matrices,
        port_z=port_z_arr,
        source=f"rfauto-helm:{__version__}:solve_board:{model.name}",
    )
    ts_written: str | None = None
    if out_touchstone is not None:
        ts_written = str(write_touchstone(out_touchstone, sparam))
    poy_written: str | None = None
    if out_poynting is not None:
        pp = Path(out_poynting)
        pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(poy_dict, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        poy_written = str(pp)

    noise_written: str | None = None
    if out_noise is not None:
        from rfauto_helm.signoff.thermal_noise import compute_twiss_bosma_noise_correlation

        tb_res = compute_twiss_bosma_noise_correlation(
            sw.freqs_hz,
            sw.s_matrices,
            t0_k=290.0,
            require_passive=True,
        )
        np_path = Path(out_noise)
        np_path.parent.mkdir(parents=True, exist_ok=True)
        tb_json = {
            "schema_version": tb_res["schema_version"],
            "mode": tb_res["mode"],
            "method": tb_res["method"],
            "derived": True,
            "passive_thermal_only": True,
            "active_device_noise_included": False,
            "disclaimer": tb_res["disclaimer"],
            "t0_k": tb_res["t0_k"],
            "n_ports": tb_res["n_ports"],
            "freqs_hz": tb_res["freqs_hz"],
            "cs_re_w_per_hz": tb_res["cs_w_per_hz"].real.tolist(),
            "cs_im_w_per_hz": tb_res["cs_w_per_hz"].imag.tolist(),
            "noise_temp_k_diag": tb_res["noise_temp_k_diag"],
            "min_eig_w_per_hz": tb_res["min_eig_w_per_hz"],
            "is_psd": tb_res["is_psd"],
        }
        np_path.write_text(json.dumps(tb_json, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        noise_written = str(np_path)

    layout_ports_dict = res.get("layout_ports")
    ports_written: str | None = None
    if out_ports is not None and layout_ports_dict is not None:
        lpp = Path(out_ports)
        lpp.parent.mkdir(parents=True, exist_ok=True)
        lpp.write_text(
            json.dumps(layout_ports_dict, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        ports_written = str(lpp)

    artifacts: dict[str, Any] = {
        "sparams": ts_written or "memory:SParamData",
        "poynting_audit": poy_dict,
    }
    conv_board: dict[str, Any] = {
        "poynting_audit": poy_dict,
        "accuracy_certificate": {
            "schema_version": "3.0",
            "engine_version": __version__,
            "passed": bool(poy.passed),
            "max_power_balance_residual": float(poy.max_power_balance_residual),
        },
    }
    if res["adjoint"] is not None:
        adj = res["adjoint"]
        ds_single = np.asarray(adj["dS_dp"], dtype=np.complex128)
        artifacts["adjoint_dS_dp"] = {"buffer_shape_param": ds_single[np.newaxis, :, :]}
        artifacts["adjoint_freqs_hz"] = np.array([float(adj["freq_hz"])], dtype=np.float64)
        artifacts["gradients"] = {"buffer_shape_param": float(np.linalg.norm(ds_single))}
        conv_board["adjoint"] = {
            "mode": "exact_prism_buffer_ring_adjoint",
            "freq_hz": float(adj["freq_hz"]),
            "n_active_tris": int(adj["n_active_tris"]),
            "min_det_ratio": float(adj["min_det_ratio"]),
            "max_det_ratio": float(adj["max_det_ratio"]),
            "max_abs_dS_dp": float(np.max(np.abs(ds_single))),
        }

    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=__version__,
            engine="prism_2p5d_krylov",
            backends=tuple(_probe_backends()),
        ),
        ir_hash="",
        s_params=sparam,
        measured_mask=None,
        convergence=conv_board,
        artifacts=artifacts,
        warnings=[],
    )

    grad_written: str | None = None
    if out_gradients is not None and "adjoint_dS_dp" in rec.artifacts:
        grad_written = str(export_gradients_json(rec, out_gradients, case=eff_case))

    rfp_written: str | None = None
    if out_rfpack is not None:
        import tempfile

        tmp_td: tempfile.TemporaryDirectory[str] | None = None
        grad_src: str | Path | None = grad_written
        if grad_src is None and "adjoint_dS_dp" in rec.artifacts:
            tmp_td = tempfile.TemporaryDirectory()
            grad_src = export_gradients_json(
                rec, Path(tmp_td.name) / "gradients.json", case=eff_case
            )
        try:
            rfp_written = str(
                export_rfpack(
                    out_rfpack,
                    rec,
                    touchstone_path=ts_written,
                    gradients_path=grad_src,
                    poynting_audit=poy_dict,
                    layout_ports=layout_ports_dict,
                )
            )
        finally:
            if tmp_td is not None:
                tmp_td.cleanup()

    out: dict[str, Any] = {
        "ok": bool(poy.passed),
        "engine_version": __version__,
        "case": eff_case,
        "backend_name": str(res.get("backend_name") or ""),
        "n_freqs": int(sw.freqs_hz.size),
        "n_ports": n_out_ports,
        "port_z0_ohms": [float(z) for z in port_z_arr],
        "port_modal_z0_ohms": (
            [
                float(z) if z is not None else None
                for z in res["reported_modal_z0_ohms"][:n_out_ports]
            ]
            if isinstance(res.get("reported_modal_z0_ohms"), list)
            and len(res["reported_modal_z0_ohms"]) >= n_out_ports
            else [float(z) for z in model.port_modal_z0_ohms[:n_out_ports]]
        ),
        "n_free_dofs": int(model.n_free),
        "n_factorizations": int(sw.n_factorizations),
        "has_dc_anchor": bool(sw.has_dc_anchor),
        "subspace_dim": int(sw.subspace_dim),
        "online_sweep_ms": float(sw.online_sweep_ms),
        "gram_residual_max": float(sw.gram_residual_max),
        "prefix_hit_rate": float(sw.prefix_hit_rate),
        "saved_factorizations": int(sw.saved_factorizations),
        "poynting_audit": poy_dict,
        "layout_ports": layout_ports_dict,
        "dc_topology": sw.dc_topology,
        "voronoi_lfs": model.snap_meta.get("voronoi_lfs"),
        "symmetry_folding": res.get("symmetry_folding"),
        "smd_schur": res.get("smd_schur"),
        "layout_patch": res.get("layout_patch"),
        "etch_corners": res.get("etch_corners"),
        "fsi_early_kill": res.get("fsi_early_kill"),
        "touchstone_path": ts_written,
        "poynting_path": poy_written,
        "noise_out": noise_written,
        "rfjit_cache_dir": res.get("rfjit_cache_dir"),
        "ports_path": ports_written,
        "gradients_path": grad_written,
        "rfpack_path": rfp_written,
        "spice_rom": res["spice_rom"],
    }
    if res.get("sensitivity_map") is not None:
        sm = res["sensitivity_map"]
        out["sensitivity_map"] = {
            "method": sm["method"],
            "freq_hz": float(sm["freq_hz"]),
            "n_extra_solves": int(sm["n_extra_solves"]),
            "sum_consistency_err": float(sm["sum_consistency_err"]),
            "top_regions": sm["ranked_regions"][:3],
        }
    if res["adjoint"] is not None:
        out["adjoint"] = {
            "freq_hz": float(res["adjoint"]["freq_hz"]),
            "n_active_tris": int(res["adjoint"]["n_active_tris"]),
            "min_det_ratio": float(res["adjoint"]["min_det_ratio"]),
            "max_det_ratio": float(res["adjoint"]["max_det_ratio"]),
            "max_abs_dS_dp": float(np.max(np.abs(res["adjoint"]["dS_dp"]))),
        }
    from rfauto_helm.signoff.loss_waterfall import (
        check_board_model_validity,
        compute_loss_waterfall,
    )

    out["loss_waterfall"] = compute_loss_waterfall(
        sw.freqs_hz,
        sw.s_matrices,
        model=model,
        x_hat_batch=sw.x_hat_batch,
        v_real=sw.v_real,
    )
    out["model_validity"] = check_board_model_validity(
        eff_case, sw.freqs_hz, spec_overrides=spec_overrides, model=model
    )
    if close_to_contract and contract_mask is None:
        from rfauto_helm.limits import HelmStructuredError

        raise HelmStructuredError(
            "close_to_contract=True requires contract_mask",
            error_code="MISSING_CONTRACT_MASK",
            field="contract_mask",
            received=None,
            expected="path to contract_mask.json or mapping",
            remediation="Pass contract_mask alongside close_to_contract=True.",
        )
    if close_to_contract and contract_mask is not None:
        from rfauto_helm.solver.contract_closure import close_board_to_contract

        out["contract_closure"] = close_board_to_contract(
            model,
            sw,
            sw.freqs_hz,
            contract_mask,
            smd_tuner=res.get("smd_tuner"),
            verify_full_cold=bool(verify_full_cold),
            case_name=eff_case,
            spec_overrides=spec_overrides,
            layout_file=layout_file,
            smd_bindings=smd_bindings,
            backend=str(backend or "auto"),
        )
    if worst_case_corner:
        from rfauto_helm.solver.contract_closure import hunt_worst_case_corner

        out["worst_case_corner"] = hunt_worst_case_corner(
            eff_case,
            sw.freqs_hz,
            model=model,
            sweep=sw,
            mask=contract_mask,
            spec_overrides=spec_overrides,
            layout_file=layout_file,
            backend=str(backend or "auto"),
        )
    if baseline is not None:
        from rfauto_helm.signoff.regression_diff import compute_regression_diff

        out["regression_diff"] = compute_regression_diff(
            baseline, sw.freqs_hz, sw.s_matrices, contract_mask=contract_mask
        )
    return compact_payload(out, detail=detail)


def helm_solve_hb(
    case: str = "hemt_pa_match",
    *,
    spec_path: str | None = None,
    f0_ghz: float | None = None,
    n_harmonics: int | None = None,
    pin_dbm: float | None = None,
    pin_sweep: str | None = None,
    two_tone_df_mhz: float | None = None,
    z_bb_ohm: float | None = None,
    compute_adjoint: bool = False,
    osdi_lib: str | None = None,
    osdi_model: str | None = None,
    osdi_params: str | Mapping[str, float] | None = None,
    em_snp: str | None = None,
    rth_k_per_w: float | None = None,
    t_amb_c: float | None = None,
    cth_j_per_k: float | None = None,
    thermal_topology: str = "foster",
    autonomous: bool = False,
    xparam_out: str | None = None,
    ndf_out: str | None = None,
    hb_noise_out: str | None = None,
    deterministic: bool = False,
    out_rfpack: str | None = None,
    dry_run: bool = False,
    threads: int | None = None,
    max_rss_mb: float | None = None,
    detail: str = "full",
    contract_mask: str | None = None,
) -> dict[str, Any]:
    """Run nonlinear Piecewise Harmonic Balance (or `dry_run=True` preflight).

    Units: `f0_ghz` in GHz (`0 < f0_ghz <= 1e5`), `n_harmonics >= 1`, `pin_dbm` in dBm.
    Do NOT call for passive linear S-parameter sweeps (use `helm_solve_board`/`helm_solve_geom`)
    or Smith-chart sweeps (use `helm_load_pull`).
    """
    import json
    import math

    from rfauto_helm.limits import compact_payload, resource_guard
    from rfauto_helm.solver.piecewise_hb import run_hb_case
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    if dry_run:
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec: dict[str, Any] = {"case": str(case)}
        if spec_path is not None:
            from rfauto_helm.cli.common import resolve_spec_path
            from rfauto_helm.io.text_io import read_text_bom_safe

            raw_pf = json.loads(read_text_bom_safe(resolve_spec_path(spec_path)))
            if isinstance(raw_pf, dict):
                pf_spec.update(raw_pf)
        if f0_ghz is not None:
            pf_spec["f0_ghz"] = float(f0_ghz)
        if n_harmonics is not None:
            pf_spec["n_harmonics"] = int(n_harmonics)
        return preflight_spec(pf_spec, mode="hb", max_rss_mb=max_rss_mb)

    if f0_ghz is not None and (not math.isfinite(float(f0_ghz)) or float(f0_ghz) <= 0.0):
        raise ValueError("f0_ghz must be finite and > 0")
    if n_harmonics is not None and n_harmonics < 1:
        raise ValueError("n_harmonics must be >= 1")
    if max_rss_mb is not None:
        from rfauto_helm.limits import check_memory_budget
        from rfauto_helm.solver.preflight import _estimate_dofs

        hb_sp_est: dict[str, Any] = {"case": str(case)}
        if n_harmonics is not None:
            hb_sp_est["n_harmonics"] = int(n_harmonics)
        est_d, est_nz = _estimate_dofs("hb", hb_sp_est, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_mb))

    if autonomous:
        from rfauto_helm.cli.common import resolve_spec_path
        from rfauto_helm.io.text_io import read_text_bom_safe
        from rfauto_helm.solver.piecewise_hb import solve_autonomous_oscillator_hb

        spec_d: dict[str, Any] = (
            json.loads(read_text_bom_safe(resolve_spec_path(spec_path)))
            if spec_path is not None
            else {}
        )
        osc_out = solve_autonomous_oscillator_hb(
            topology=str(spec_d.get("topology", "vdp_rlc")),
            r_ohm=float(spec_d.get("r_ohm", 100.0)),
            l_h=float(spec_d.get("l_h", 1.0e-9)),
            c_f=float(spec_d.get("c_f", 1.0e-12)),
            g_neg_s=float(spec_d.get("g_neg_s", 0.02)),
            g_cubic_s_per_v2=float(spec_d.get("g_cubic_s_per_v2", 0.01)),
            g_quad_s_per_v=float(spec_d.get("g_quad_s_per_v", 0.0)),
            n_harmonics=int(n_harmonics)
            if n_harmonics is not None
            else int(spec_d.get("n_harmonics", 7)),
            temp_k=float(spec_d.get("temp_k", 290.0)),
            flicker_kf=float(spec_d.get("flicker_kf", 0.0)),
            flicker_af=float(spec_d.get("flicker_af", 2.0)),
            c1_f=float(spec_d.get("c1_f", 2.0e-12)),
            c2_f=float(spec_d.get("c2_f", 2.0e-12)),
            r_esr_ohm=float(spec_d.get("r_esr_ohm", 2.0)),
            r_gg_ohm=float(spec_d.get("r_gg_ohm", 1000.0)),
            r_dd_ohm=float(spec_d.get("r_dd_ohm", 10.0)),
            v_gg_v=float(spec_d.get("v_gg_v", -0.35)),
            v_dd_v=float(spec_d.get("v_dd_v", 3.0)),
            device_params=spec_d.get("device_params"),
        )
        osc_out["ok"] = bool(osc_out.get("converged", False))
        osc_out["engine_version"] = __version__
        return osc_out

    from rfauto_helm.backends.determinism import deterministic_execution

    df_hz = None if two_tone_df_mhz is None else float(two_tone_df_mhz) * 1.0e6
    f0_hz_arg = None if f0_ghz is None else float(f0_ghz) * 1.0e9
    n_harm_arg = None if n_harmonics is None else int(n_harmonics)
    with (
        resource_guard(threads=threads, max_rss_mb=max_rss_mb, deterministic=bool(deterministic)),
        deterministic_execution(bool(deterministic)),
    ):
        from rfauto_helm.cli.common import resolve_spec_path

        res = run_hb_case(
            case=str(case),
            spec=str(resolve_spec_path(spec_path)) if spec_path is not None else None,
            f0_hz=f0_hz_arg,
            n_harmonics=n_harm_arg,
            pin_dbm=pin_dbm,
            pin_sweep=pin_sweep,
            two_tone_df_hz=df_hz,
            z_bb_ohm=z_bb_ohm,
            compute_adjoint=bool(compute_adjoint),
            osdi_lib=osdi_lib,
            osdi_model=osdi_model,
            osdi_params=osdi_params,
            em_snp=em_snp,
            rth_k_per_w=rth_k_per_w,
            t_amb_c=t_amb_c,
            cth_j_per_k=cth_j_per_k,
            thermal_topology=str(thermal_topology),
        )
    hb_receipt = res["hb_receipt"]

    rfp_written: str | None = None
    if out_rfpack is not None:
        s_nom = res["s_em_nominal"]
        if s_nom is None:
            raise ValueError(
                "Cannot export .rfpack.zip: nominal EM S-parameter matrix (`s_em_nominal`) "
                "is unavailable for this HB specification"
            )
        n_p = int(s_nom.shape[1])
        sparam = SParamData(
            freqs_hz=np.asarray(res["freqs_hz"], dtype=np.float64),
            s_matrix=np.asarray(s_nom, dtype=np.complex128),
            port_z=np.full(n_p, float(res["z0_ohm"]), dtype=np.float64),
            source=f"rfauto-helm:{__version__}:solve_hb:{res['case']}",
        )
        rec = SolveReceipt(
            engine_identity=EngineIdentity(
                name="rfauto-helm",
                version=__version__,
                engine="piecewise_harmonic_balance",
                backends=tuple(_probe_backends()),
            ),
            ir_hash="",
            s_params=sparam,
            measured_mask=None,
            convergence={
                "hb_receipt": hb_receipt,
                "accuracy_certificate": {
                    "schema_version": "3.0",
                    "engine_version": __version__,
                    "passed": bool(res["converged"]),
                    "max_rel_residual": float(res["rel_residual"]),
                },
            },
            artifacts={"sparams": "memory:SParamData", "hb_receipt": hb_receipt},
            warnings=[],
        )
        rfp_written = str(export_rfpack(out_rfpack, rec, hb_receipt=hb_receipt))

    hb_noise_written: str | None = None
    if hb_noise_out is not None and res.get("result") is not None:
        from rfauto_helm.solver.piecewise_hb import compute_hb_cyclostationary_noise

        hb_noise_res = compute_hb_cyclostationary_noise(res, temp_k=290.0)
        hn_path = Path(hb_noise_out)
        hn_path.parent.mkdir(parents=True, exist_ok=True)
        hn_path.write_text(
            json.dumps(hb_noise_res, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        hb_noise_written = str(hn_path)

    ndf_written: str | None = None
    if ndf_out is not None and res.get("x_vec") is not None and res.get("y_em") is not None:
        from rfauto_helm.solver.piecewise_hb import (
            compute_hb_conversion_matrix,
            export_ndf_stability_json,
        )

        f0_ndf = float(res["f0_hz"])
        h_ndf = int(res["n_harmonics"])
        n_sb_ndf = 2 * h_ndf + 1
        y_nom = np.asarray(res["y_em"][0], dtype=np.complex128)
        n_p_ndf = int(y_nom.shape[0])
        f_ss_grid = np.geomspace(1.0e7, max(20.0 * f0_ndf, 50.0e9), 32)
        y_ss = np.broadcast_to(
            y_nom[np.newaxis, :, :], (f_ss_grid.size * n_sb_ndf, n_p_ndf, n_p_ndf)
        ).copy()
        conv_res = compute_hb_conversion_matrix(
            f0_ndf,
            h_ndf,
            np.asarray(res["x_vec"], dtype=np.float64),
            f_ss_grid,
            y_ss,
            device_kind=str(res["device_kind"]),
            device_params=res.get("device_params"),
            n_ext_ports=n_p_ndf,
            osdi_lib=osdi_lib,
            osdi_model=osdi_model,
        )
        ndf_written = str(
            export_ndf_stability_json(conv_res["freqs_hz"], conv_res["ndf"], ndf_out)
        )

    xparam_written: str | None = None
    if xparam_out is not None and res.get("result") is not None:
        from rfauto_helm.solver.piecewise_hb import extract_phd_x_parameters

        xp_res = extract_phd_x_parameters(res["result"], z0_ohm=float(res.get("z0_ohm", 50.0)))
        xp_path = Path(xparam_out)
        xp_path.parent.mkdir(parents=True, exist_ok=True)
        xp_path.write_text(
            json.dumps(xp_res.to_dict(), allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        xparam_written = str(xp_path)

    hb_contract_eval: dict[str, Any] | None = None
    if contract_mask is not None:
        from rfauto_helm.solver.contract_mask import evaluate_hb_contract_mask

        hb_contract_eval = evaluate_hb_contract_mask(
            float(res["f0_hz"]), hb_receipt["metrics"], contract_mask
        )
    return compact_payload(
        {
            "ok": bool(res["converged"]),
            "engine_version": __version__,
            "case": str(res["case"]),
            "device_kind": str(res["device_kind"]),
            "f0_hz": float(res["f0_hz"]),
            "n_harmonics": int(res["n_harmonics"]),
            "has_dc_anchor": True,
            "converged": bool(res["converged"]),
            "residual_norm": float(res["residual_norm"]),
            "rel_residual": float(res["rel_residual"]),
            "newton_iters": int(res["newton_iters"]),
            "anderson_accepts": int(res["anderson_accepts"]),
            "source_steps_taken": int(res["source_steps_taken"]),
            "wall_time_ms": float(res["wall_time_ms"]),
            "continuation_strategy": str(res["continuation_strategy"]),
            "metrics": hb_receipt["metrics"],
            "contract_mask_eval": hb_contract_eval,
            "layout_adjoint_gradients": hb_receipt["layout_adjoint_gradients"],
            "pin_sweep": res.get("pin_sweep"),
            "two_tone": res.get("two_tone"),
            "hb_receipt": hb_receipt,
            "rfpack_path": rfp_written,
            "xparam_out": xparam_written,
            "ndf_out": ndf_written,
            "hb_noise_out": hb_noise_written,
        },
        detail=detail,
    )


def helm_load_pull(
    case: str = "hemt_pa_match",
    *,
    spec_path: str | None = None,
    f0_ghz: float | None = None,
    n_harmonics: int | None = None,
    pin_dbm: float | None = None,
    pull_mode: str = "load",
    gamma_max: float = 0.90,
    n_rings: int = 5,
    n_angles: int = 12,
    two_tone_df_mhz: float | None = None,
    z_bb_ohm: float | None = None,
    osdi_lib: str | None = None,
    osdi_model: str | None = None,
    osdi_params: str | Mapping[str, float] | None = None,
    em_snp: str | None = None,
    rth_k_per_w: float | None = None,
    t_amb_c: float | None = None,
    cth_j_per_k: float | None = None,
    thermal_topology: str = "foster",
    deterministic: bool = False,
    out_report_html: str | None = None,
    out_rfpack: str | None = None,
) -> dict[str, Any]:
    """Run Smith-chart Load-Pull / Source-Pull with tangent continuation & adjoint gradients.

    Units: `f0_ghz` in GHz, `0 < gamma_max < 1`, `n_rings >= 1`, `n_angles >= 1`.
    Do NOT call for single-impedance HB (`helm_solve_hb`) or linear passive EM sweeps.
    """
    from rfauto_helm.backends.determinism import deterministic_execution
    from rfauto_helm.report_html import write_load_pull_report_html
    from rfauto_helm.solver.piecewise_hb import run_hb_load_pull
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    df_hz = None if two_tone_df_mhz is None else float(two_tone_df_mhz) * 1.0e6
    f0_hz_arg = None if f0_ghz is None else float(f0_ghz) * 1.0e9
    n_harm_arg = None if n_harmonics is None else int(n_harmonics)
    from rfauto_helm.cli.common import resolve_spec_path

    with deterministic_execution(bool(deterministic)):
        lp = run_hb_load_pull(
            case=str(case),
            spec=str(resolve_spec_path(spec_path)) if spec_path is not None else None,
            f0_hz=f0_hz_arg,
            n_harmonics=n_harm_arg,
            pin_dbm=pin_dbm,
            pull_mode=str(pull_mode),
            gamma_max=float(gamma_max),
            n_rings=int(n_rings),
            n_angles=int(n_angles),
            two_tone_df_hz=df_hz,
            z_bb_ohm=z_bb_ohm,
            osdi_lib=osdi_lib,
            osdi_model=osdi_model,
            osdi_params=osdi_params,
            em_snp=em_snp,
            rth_k_per_w=rth_k_per_w,
            t_amb_c=t_amb_c,
            cth_j_per_k=cth_j_per_k,
            thermal_topology=str(thermal_topology),
        )
    report_written: str | None = None
    if out_report_html is not None:
        report_written = str(write_load_pull_report_html(out_report_html, lp))
    rfp_written: str | None = None
    if out_rfpack is not None:
        s_nom = lp["s_em_nominal"]
        if s_nom is None:
            raise ValueError(
                "Cannot export .rfpack.zip: nominal EM S-parameter matrix "
                "(`s_em_nominal`) unavailable"
            )
        n_p = int(s_nom.shape[1])
        sparam = SParamData(
            freqs_hz=np.asarray(lp["freqs_hz"], dtype=np.float64),
            s_matrix=np.asarray(s_nom, dtype=np.complex128),
            port_z=np.full(n_p, float(lp["z0_ohm"]), dtype=np.float64),
            source=f"rfauto-helm:{__version__}:load_pull:{lp['case']}",
        )
        rec = SolveReceipt(
            engine_identity=EngineIdentity(
                name="rfauto-helm",
                version=__version__,
                engine="piecewise_harmonic_balance_load_pull",
                backends=tuple(_probe_backends()),
            ),
            ir_hash="",
            s_params=sparam,
            measured_mask=None,
            convergence={
                "load_pull_receipt": lp["load_pull_receipt"],
                "accuracy_certificate": {
                    "schema_version": "3.0",
                    "engine_version": __version__,
                    "passed": bool(lp["all_converged"]),
                    "max_rel_residual": float(lp["max_rel_residual"]),
                },
            },
            artifacts={
                "sparams": "memory:SParamData",
                "load_pull_receipt": lp["load_pull_receipt"],
            },
            warnings=[],
        )
        rfp_written = str(
            export_rfpack(out_rfpack, rec, load_pull_receipt=lp["load_pull_receipt"])
        )
    return {
        "ok": bool(lp["all_converged"]),
        "engine_version": __version__,
        "case": str(lp["case"]),
        "device_kind": str(lp["device_kind"]),
        "pull_mode": str(lp["pull_mode"]),
        "f0_hz": float(lp["f0_hz"]),
        "gamma_max": float(lp["gamma_max"]),
        "n_points": int(lp["n_points"]),
        "n_converged": int(lp["n_converged"]),
        "max_rel_residual": float(lp["max_rel_residual"]),
        "wall_time_ms": float(lp["wall_time_ms"]),
        "opt_pae": lp["opt_pae"],
        "opt_pout": lp["opt_pout"],
        "opt_imd3": lp.get("opt_imd3"),
        "two_tone_summary": lp.get("two_tone_summary"),
        "thermal_summary": lp.get("thermal_summary"),
        "load_pull_receipt": lp["load_pull_receipt"],
        "report_html_path": report_written,
        "rfpack_path": rfp_written,
    }


def helm_extract_poles_q(
    case: str | None = None,
    *,
    archetype: str | None = None,
    spec_path: str | None = None,
    layout_file: str | None = None,
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    n_modes: int = 4,
    method: str = "auto",
    poly_deg: int = 6,
    n_contour_pts: int = 12,
    subspace_dim: int | None = None,
    residual_tol: float = 1.0e-8,
    seed: int = 42,
    deterministic: bool = False,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Extract complex resonant frequencies `f_n` and unloaded `Q_u` via sparse CORK/FEAST.

    Units: `f_start_hz`, `f_stop_hz` in Hz (`0 < f_start_hz < f_stop_hz`), `n_modes >= 1`.
    Do NOT call for broadband S-parameter sweeps (use `helm_solve_board` or `helm_solve_geom`).
    """
    import json
    import math

    from rfauto_helm.cli import _resolve_eigen_operator
    from rfauto_helm.solver.nonlinear_eigen import solve_nonlinear_eigen_cork

    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")
    if method not in ("auto", "cork", "feast"):
        raise ValueError(f"method must be 'auto', 'cork', or 'feast', got {method!r}")

    label, comps, coeff_fn, def_lo, def_hi, n_dofs, _resolved_target = _resolve_eigen_operator(
        case=case,
        archetype=archetype,
        spec_path=spec_path,
        layout_file=layout_file,
        f_start_hz=f_start_hz,
        f_stop_hz=f_stop_hz,
    )
    f_lo = float(f_start_hz) if f_start_hz is not None else float(def_lo)
    f_hi = float(f_stop_hz) if f_stop_hz is not None else float(def_hi)
    if not math.isfinite(f_lo) or not math.isfinite(f_hi) or f_lo <= 0.0 or f_hi <= f_lo:
        raise ValueError(f"Require 0 < f_start_hz < f_stop_hz, got ({f_lo}, {f_hi})")

    from rfauto_helm.backends.determinism import deterministic_execution

    eff_method: Any = str(method)
    with deterministic_execution(bool(deterministic)):
        modes = solve_nonlinear_eigen_cork(
            comps,
            coeff_fn,
            (f_lo, f_hi),
            n_modes=int(n_modes),
            poly_deg=int(poly_deg),
            residual_tol=float(residual_tol),
            method=eff_method,
            n_contour_pts=int(n_contour_pts),
            subspace_dim=subspace_dim,
            seed=int(seed),
        )
    mode_list: list[dict[str, Any]] = []
    for idx_m, m in enumerate(modes):
        fin_q = math.isfinite(m.q_unloaded)
        mode_list.append(
            {
                "mode_index": idx_m,
                "freq_real_hz": float(m.freq_real_hz),
                "freq_imag_hz": float(m.freq_complex_hz.imag),
                "q_unloaded": float(m.q_unloaded) if fin_q else None,
                "q_kind": "loaded_from_poles",
                "is_lossless_infinite_q": not fin_q,
                "rel_residual": float(m.rel_residual),
            }
        )
    out: dict[str, Any] = {
        "ok": len(mode_list) > 0,
        "engine_version": __version__,
        "target": label,
        "method": "cork" if method == "auto" else str(method),
        "f_start_hz": f_lo,
        "f_stop_hz": f_hi,
        "n_dofs": int(n_dofs),
        "n_components": len(comps),
        "n_modes_found": len(mode_list),
        "modes": mode_list,
    }
    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        out["out_path"] = str(op)
    return out


def helm_mesh_gen(
    archetype: str | None = None,
    *,
    spec: str | Mapping[str, Any] | None = None,
    layout_file: str | None = None,
    f_max_hz: float | None = None,
    copper_thickness_um: float = 17.0,
    use_voronoi_lfs: bool = False,
    curved_p2: bool = False,
    deterministic: bool = False,
    out_msh: str | None = None,
    out_quality_json: str | None = None,
    out_spec_json: str | None = None,
) -> dict[str, Any]:
    """Generate & audit a clean-room 3D RF tetrahedral mesh (archetype, CAD, or CAM layout).

    Units: `f_max_hz` in Hz, `copper_thickness_um >= 0`. Do NOT call when you need S-parameters
    directly (use `helm_solve_geom` instead).
    """
    from rfauto_helm.backends.determinism import deterministic_execution
    from rfauto_helm.cli import _execute_mesh_gen

    with deterministic_execution(bool(deterministic)):
        return _execute_mesh_gen(
            archetype=archetype,
            spec=spec,
            layout_file=layout_file,
            f_max_hz=f_max_hz,
            copper_thickness_um=float(copper_thickness_um),
            use_voronoi_lfs=bool(use_voronoi_lfs),
            curved_p2=bool(curved_p2),
            out_msh=out_msh,
            out_quality_json=out_quality_json,
            out_spec_json=out_spec_json,
        )


def helm_solve_geom(
    archetype: str | None = None,
    *,
    spec: str | Mapping[str, Any] | None = None,
    layout_file: str | None = None,
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    n_freqs: int = 21,
    copper_thickness_um: float = 17.0,
    use_voronoi_lfs: bool = False,
    cascadic_dwr: bool = False,
    max_delta_s: float | None = None,
    max_amr_passes: int = 4,
    hybrid_hp: bool = False,
    order_mode: str = "2",
    backend: str = "auto",
    curved_p2: bool = False,
    cma_modes: int = 0,
    cma_out: str | None = None,
    cma_tags: Sequence[int] | None = None,
    renorm_ohm: float | str | None = None,
    compute_adjoint: bool = False,
    compute_farfield: bool = False,
    deterministic: bool = False,
    out_touchstone: str | None = None,
    out_farfield: str | None = None,
    out_gradients: str | None = None,
    out_report_html: str | None = None,
    out_manifest: str | None = None,
    out_rfpack: str | None = None,
    dry_run: bool = False,
    threads: int | None = None,
    max_rss_mb: float | None = None,
    detail: str = "full",
    contract_mask: str | None = None,
    baseline: str | None = None,
) -> dict[str, Any]:
    """Run 3D RF geometry/layout p=2 sweep, far-field & adjoint (or `dry_run=True` preflight).

    Units: `f_start_hz`/`f_stop_hz` in Hz (`0 <= f_start_hz < f_stop_hz`), `n_freqs >= 2`,
    dimensions in meters. Do NOT call for fast 2.5D PCB sweeps (`helm_solve_board`) or
    nonlinear PA/mixer HB (`helm_solve_hb`).
    """
    from rfauto_helm.backends.determinism import deterministic_execution
    from rfauto_helm.cli import _execute_solve_geom
    from rfauto_helm.limits import check_memory_budget, compact_payload, resource_guard

    if dry_run:
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec: dict[str, Any] = {}
        if isinstance(spec, Mapping):
            pf_spec = dict(spec)
        elif isinstance(spec, str) and spec.strip():
            import json as _json

            from rfauto_helm.cli.common import resolve_spec_path
            from rfauto_helm.io.text_io import read_text_bom_safe

            raw_pf_g = _json.loads(read_text_bom_safe(resolve_spec_path(spec)))
            if isinstance(raw_pf_g, dict):
                pf_spec = dict(raw_pf_g)
        if archetype is not None:
            pf_spec["archetype"] = archetype
        if f_start_hz is not None:
            pf_spec["f_start_hz"] = float(f_start_hz)
        if f_stop_hz is not None:
            pf_spec["f_stop_hz"] = float(f_stop_hz)
        pf_spec["n_freqs"] = int(n_freqs)
        return preflight_spec(
            pf_spec,
            mode="geom",
            layout_file=layout_file,
            max_rss_mb=max_rss_mb,
        )

    if max_rss_mb is not None:
        from rfauto_helm.solver.preflight import _estimate_dofs

        pf_sp: dict[str, Any] = {}
        if isinstance(spec, Mapping):
            pf_sp = dict(spec)
        elif isinstance(spec, str) and spec.strip():
            import json as _json

            from rfauto_helm.cli.common import resolve_spec_path
            from rfauto_helm.io.text_io import read_text_bom_safe

            with __import__("contextlib").suppress(Exception):
                raw_s_g = _json.loads(read_text_bom_safe(resolve_spec_path(spec)))
                if isinstance(raw_s_g, dict):
                    pf_sp = dict(raw_s_g)
        if archetype is not None:
            pf_sp["archetype"] = archetype
        est_d, est_nz = _estimate_dofs("geom", pf_sp, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_mb))

    with (
        resource_guard(threads=threads, max_rss_mb=max_rss_mb, deterministic=bool(deterministic)),
        deterministic_execution(bool(deterministic)),
    ):
        res_g = _execute_solve_geom(
            archetype=archetype,
            spec=spec,
            layout_file=layout_file,
            f_start_hz=f_start_hz,
            f_stop_hz=f_stop_hz,
            n_freqs=int(n_freqs),
            copper_thickness_um=float(copper_thickness_um),
            use_voronoi_lfs=bool(use_voronoi_lfs),
            cascadic_dwr=bool(cascadic_dwr),
            max_delta_s=max_delta_s,
            max_amr_passes=int(max_amr_passes),
            hybrid_hp=bool(hybrid_hp),
            order_mode=str(order_mode or "2"),
            backend=str(backend or "auto"),
            curved_p2=bool(curved_p2),
            cma_modes=int(cma_modes),
            cma_out=cma_out,
            cma_tags=cma_tags,
            renorm_ohm=renorm_ohm,
            compute_adjoint=bool(compute_adjoint),
            compute_farfield=bool(compute_farfield),
            deterministic=bool(deterministic),
            out_touchstone=out_touchstone,
            out_farfield=out_farfield,
            out_gradients=out_gradients,
            out_report_html=out_report_html,
            out_manifest=out_manifest,
            out_rfpack=out_rfpack,
            contract_mask=contract_mask,
            baseline=baseline,
        )
    return compact_payload(res_g, detail=detail)


def helm_verify_cam_equiv(
    ref_layout: str,
    cand_cam: str,
    *,
    stackup_spec: str | Mapping[str, Any] | None = None,
    copper_layers: Sequence[str] | None = None,
    tol_hausdorff_um: float = 5.0,
    tol_xor_ratio: float = 1.0e-3,
    align_origin: str = "auto",
    out_json: str | None = None,
    out_cam_signoff_manifest: str | None = None,
) -> dict[str, Any]:
    """Verify exact CAD-vs-CAM polygon XOR, Hausdorff (um), scale/chirality & plated-via LVS.

    Units: `tol_hausdorff_um >= 0` (micrometers), `tol_xor_ratio >= 0`. Do NOT call for
    Touchstone `.sNp` passivity audits (use `helm_audit_snp`).
    """
    import json

    from rfauto_helm.io.layout_importers import verify_cam_layout_equivalence

    res = verify_cam_layout_equivalence(
        ref_layout,
        cand_cam,
        stackup_spec=stackup_spec,
        copper_layers=copper_layers,
        tol_hausdorff_um=float(tol_hausdorff_um),
        tol_xor_ratio=float(tol_xor_ratio),
        align_origin=str(align_origin),
    )
    if out_cam_signoff_manifest is not None:
        mp = Path(out_cam_signoff_manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "schema_version": "1.0",
            "design_name": Path(cand_cam).stem or Path(ref_layout).stem,
            "geometric_equiv": res["geometric_equiv_spec"],
        }
        mp.write_text(
            json.dumps(manifest_payload, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        res["cam_signoff_manifest_out"] = str(mp)
    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        res["out_path"] = str(op)
    return res


def helm_deembed(
    input_snp: str,
    delay_ps: str | float,
    out_snp: str,
    *,
    alpha_db_per_m: float = 0.0,
    eps_eff: float = 1.0,
) -> dict[str, Any]:
    """Deterministic per-port phase & optional lossy dispersive de-embedding (no passivity clip).

    Units: `delay_ps` in picoseconds, `alpha_db_per_m >= 0`, `eps_eff > 0`. Do NOT call to
    audit passivity without mutating files (use `helm_audit_snp`).
    """
    import math

    from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
    from rfauto_helm.spi import SParamData

    sp = read_touchstone(input_snp)
    if isinstance(delay_ps, (int, float)):
        delay_parts = [float(delay_ps)]
    else:
        delay_parts = [float(x.strip()) for x in str(delay_ps).split(",") if x.strip()]
    if not delay_parts or not all(math.isfinite(v) for v in delay_parts):
        raise ValueError("delay_ps must contain finite numeric value(s)")
    n_ports = int(sp.s_matrix.shape[1])
    if len(delay_parts) == 1:
        delays_s = np.full(n_ports, delay_parts[0] * 1e-12, dtype=np.float64)
    elif len(delay_parts) == n_ports:
        delays_s = np.asarray(delay_parts, dtype=np.float64) * 1e-12
    else:
        raise ValueError(f"Expected 1 or {n_ports} comma-separated delays, got {len(delay_parts)}")
    if not math.isfinite(float(alpha_db_per_m)) or float(alpha_db_per_m) < 0.0:
        raise ValueError("alpha_db_per_m must be finite and >= 0")
    if not math.isfinite(float(eps_eff)) or float(eps_eff) <= 0.0:
        raise ValueError("eps_eff must be finite and > 0")

    alpha_np_per_m = float(alpha_db_per_m) / 8.685889638065035
    v_p = 299_792_458.0 / math.sqrt(float(eps_eff))
    lengths_m = delays_s * v_p
    omega = 2.0 * np.pi * sp.freqs_hz[:, np.newaxis]
    d_vec = np.exp(
        (alpha_np_per_m * lengths_m)[np.newaxis, :] + 1j * omega * delays_s[np.newaxis, :]
    )
    s_new = (d_vec[:, :, np.newaxis] * sp.s_matrix) * d_vec[:, np.newaxis, :]
    sp_out = SParamData(
        freqs_hz=sp.freqs_hz,
        s_matrix=s_new,
        port_z=sp.port_z,
        source=f"rfauto-helm:{__version__}:deembed:{Path(input_snp).name}",
    )
    out_path = write_touchstone(out_snp, sp_out)
    max_sv = float(np.max(np.linalg.svd(s_new, compute_uv=False))) if s_new.size > 0 else 0.0
    return {
        "ok": True,
        "engine_version": __version__,
        "input": str(input_snp),
        "out": str(out_path),
        "delay_ps": [float(d * 1e12) for d in delays_s],
        "alpha_db_per_m": float(alpha_db_per_m),
        "eps_eff": float(eps_eff),
        "passivity_max_sv": max_sv,
        "zero_silent_passivity_enforcement": True,
    }


def _wrap_mcp_boundary(fn: Any) -> Any:
    """Wrap direct Python tool so FastMCP boundary returns `error_envelope_v1` dicts."""
    import functools

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            from rfauto_helm.limits import format_error_envelope

            return format_error_envelope(exc, exit_code=2)

    return _wrapped


def _compact_info() -> dict[str, Any]:
    """Engine version & backends."""
    return {"name": "rfauto-helm", "version": __version__, "backends": _probe_backends()}


def _compact_solve(mode: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Run solver (`case|board|geom|hb|load_pull|eigen`). Supports `dry_run`, `detail`."""
    from rfauto_helm.limits import check_memory_budget, compact_payload, resource_guard
    from rfauto_helm.solver.preflight import _estimate_dofs, preflight_spec

    m = str(mode).strip().lower()
    p = dict(params)
    if m == "board":
        return helm_solve_board(**p)
    if m == "geom":
        return helm_solve_geom(**p)
    if m == "hb":
        return helm_solve_hb(**p)

    dry_run = bool(p.pop("dry_run", False))
    threads = p.pop("threads", None)
    max_rss_mb = p.pop("max_rss_mb", None)
    detail = str(p.pop("detail", "full") or "full")
    det_flag = bool(p.get("deterministic", False))

    if m not in ("case", "load_pull", "eigen"):
        raise ValueError(f"Unsupported mode {mode!r}; expected case|board|geom|hb|load_pull|eigen")

    if dry_run:
        pf_mode = "hb" if m == "load_pull" else ("geom" if m in ("eigen", "case") else "board")
        return preflight_spec(p, mode=pf_mode, max_rss_mb=max_rss_mb)

    if max_rss_mb is not None:
        est_mode = "hb" if m == "load_pull" else "geom"
        est_d, est_nz = _estimate_dofs(est_mode, p, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_mb))

    with resource_guard(threads=threads, max_rss_mb=max_rss_mb, deterministic=det_flag):
        if m == "case":
            out = helm_solve_case(**p)
        elif m == "load_pull":
            out = helm_load_pull(**p)
        else:
            out = helm_extract_poles_q(**p)
    return compact_payload(out, detail=detail)


def _compact_audit(mode: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Audit (`audit_snp|cam_equiv|deembed`)."""
    m = str(mode).strip().lower()
    p = dict(params)
    if m == "audit_snp":
        return helm_audit_snp(**p)
    if m == "cam_equiv":
        return helm_verify_cam_equiv(**p)
    if m == "deembed":
        return helm_deembed(**p)
    raise ValueError(f"Unsupported audit mode {mode!r}; expected audit_snp|cam_equiv|deembed")


def _compact_batch_eval(
    candidates: Sequence[Mapping[str, Any]],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Batch funnel (`preflight->FSI->Top-K`)."""
    from rfauto_helm.solver.batch_eval import batch_evaluate

    return batch_evaluate(candidates, **dict(opts or {}))


def _compact_get_schema(target: str = "all") -> dict[str, Any]:
    """JSON Schema for spec targets."""
    from rfauto_helm.cli.schemas import _build_cli_spec_schemas

    schemas = _build_cli_spec_schemas()
    if target == "all":
        return {"ok": True, "schemas": schemas}
    if target not in schemas:
        raise ValueError(f"Unknown schema target {target!r}")
    return {"ok": True, "target": target, "schema": schemas[target]}


def _rename_tool(fn: Any, name: str) -> Any:
    import functools

    @functools.wraps(fn)
    def _renamed(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return fn(*args, **kwargs)

    _renamed.__name__ = name
    _renamed.__qualname__ = name
    return _renamed


def build_mcp_server(profile: str = "full") -> Any:
    """Construct a FastMCP server instance for `profile` in `{'full', 'compact'}`."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'mcp' is not installed. "
            "Install with: pip install 'rfauto-helm[mcp] @ git+https://github.com/geer1895/rfauto-helm.git'"
        ) from exc

    eff_profile = str(profile or "full").strip().lower()
    if eff_profile not in ("full", "compact"):
        raise ValueError(f"Unsupported MCP profile {profile!r}; expected 'full' or 'compact'")

    server = FastMCP("rfauto-helm")
    if eff_profile == "compact":
        server.tool()(_wrap_mcp_boundary(_rename_tool(_compact_info, "helm_info")))
        server.tool()(_wrap_mcp_boundary(_rename_tool(_compact_solve, "helm_solve")))
        server.tool()(_wrap_mcp_boundary(_rename_tool(_compact_audit, "helm_audit")))
        server.tool()(_wrap_mcp_boundary(_rename_tool(_compact_batch_eval, "helm_batch_eval")))
        server.tool()(_wrap_mcp_boundary(_rename_tool(_compact_get_schema, "helm_get_schema")))
        return server

    for fn in (
        helm_info,
        helm_recommend_plugins,
        helm_audit_snp,
        helm_solve_case,
        helm_solve_board,
        helm_solve_hb,
        helm_load_pull,
        helm_extract_poles_q,
        helm_export_rfpack,
        helm_mesh_gen,
        helm_solve_geom,
        helm_verify_cam_equiv,
        helm_deembed,
    ):
        server.tool()(_wrap_mcp_boundary(fn))
    return server


def run_stdio_server(profile: str = "full") -> None:
    """Launch the optional stdio MCP server (requires ``mcp>=1.2.0``)."""
    server = build_mcp_server(profile=profile)
    server.run(transport="stdio")


__all__ = [
    "build_mcp_server",
    "helm_audit_snp",
    "helm_deembed",
    "helm_export_rfpack",
    "helm_extract_poles_q",
    "helm_info",
    "helm_load_pull",
    "helm_mesh_gen",
    "helm_recommend_plugins",
    "helm_solve_board",
    "helm_solve_case",
    "helm_solve_geom",
    "helm_solve_hb",
    "helm_verify_cam_equiv",
    "run_stdio_server",
]
