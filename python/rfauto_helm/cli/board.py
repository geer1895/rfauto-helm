"""Board-level 2.5D prism FEM CLI handler (`solve-board`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.cli.common import (
    _write_touchstone_cli,
    resolve_spec_path,
)
from rfauto_helm.cli.schemas import _build_cli_spec_schemas
from rfauto_helm.io.text_io import get_peak_rss_mb, read_text_bom_safe
from rfauto_helm.plugin import _probe_backends


def _cmd_solve_board(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.fem.prism_board_solver import run_board_case
    from rfauto_helm.io.rfpack import export_gradients_json, export_rfpack
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    f_start = float(args.f_start)
    f_stop = float(args.f_stop)
    n_freqs = int(args.n_freqs)

    spec_overrides: dict[str, Any] = {}
    case_name = str(args.case)
    if args.spec:
        try:
            raw_spec = json.loads(read_text_bom_safe(resolve_spec_path(args.spec)))
        except Exception as exc:  # noqa: BLE001
            print(f"Error reading board spec {args.spec!r}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(raw_spec, dict):
            print("Board --spec JSON must be an object", file=sys.stderr)
            return 2
        if "case" in raw_spec and isinstance(raw_spec["case"], str):
            case_name = raw_spec["case"]
        spec_overrides = dict(raw_spec)
        board_schema_props = _build_cli_spec_schemas()["board"]["json_schema"]["properties"]
        unknown_board = sorted(str(k) for k in spec_overrides if k not in board_schema_props)
        if unknown_board:
            print(
                f"Error: unknown solve-board --spec key(s): {unknown_board}; "
                f"allowed: {sorted(board_schema_props)}",
                file=sys.stderr,
            )
            return 2

    eff_layout_arg = getattr(args, "layout_file", None) or spec_overrides.get("layout_file")
    if bool(getattr(args, "dry_run", False)):
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec = dict(spec_overrides)
        pf_spec.update(
            {
                "case": case_name,
                "f_start_hz": f_start,
                "f_stop_hz": f_stop,
                "n_freqs": n_freqs,
            }
        )
        pf = preflight_spec(
            pf_spec,
            mode="board",
            layout_file=eff_layout_arg,
            max_rss_mb=getattr(args, "max_rss_mb", None),
        )
        if args.json:
            print(json.dumps(pf, allow_nan=False, indent=2))
        else:
            print(
                f"Dry-run solve-board {case_name}: ok={pf['ok']}, "
                f"est_dofs={pf['est_dofs']}, tier={pf['wall_clock_tier']}, "
                f"elapsed={pf['elapsed_ms']:.2f} ms"
            )
        return 0 if pf["ok"] else 2

    if (
        not math.isfinite(f_start)
        or not math.isfinite(f_stop)
        or f_start < 0.0
        or f_stop <= f_start
        or n_freqs < 2
    ):
        print(
            "Invalid frequency sweep range: require 0.0 <= f_start < f_stop and n_freqs >= 2",
            file=sys.stderr,
        )
        return 2

    max_rss_arg = getattr(args, "max_rss_mb", None)
    if max_rss_arg is not None:
        from rfauto_helm.limits import check_memory_budget
        from rfauto_helm.solver.preflight import _estimate_dofs

        est_d, est_nz = _estimate_dofs("board", {"case": case_name, **spec_overrides}, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_arg))
    if args.gradients_out and not args.adjoint:
        print("Error: --gradients-out requires --adjoint", file=sys.stderr)
        return 2
    if getattr(args, "emit_layout_patch", None) and not eff_layout_arg:
        print("Error: --emit-layout-patch requires --layout-file", file=sys.stderr)
        return 2
    if getattr(args, "ports_out", None) and not eff_layout_arg:
        print("Error: --ports-out requires --layout-file", file=sys.stderr)
        return 2
    if bool(getattr(args, "close_to_contract", False)) and not getattr(
        args, "contract_mask", None
    ):
        from rfauto_helm.limits import HelmStructuredError

        raise HelmStructuredError(
            "--close-to-contract requires --contract-mask <mask.json>",
            error_code="MISSING_CONTRACT_MASK",
            field="contract_mask",
            received=None,
            expected="path to contract_mask.json",
            remediation="Pass --contract-mask <mask.json> alongside --close-to-contract.",
        )

    freqs = np.linspace(f_start, f_stop, n_freqs, dtype=np.float64)
    opt_alpha: float | None = None
    if bool(getattr(args, "optimize", False)):
        raw_alpha = getattr(args, "homotopy_alpha", None)
        opt_alpha = float(raw_alpha) if raw_alpha is not None else 1.5e9
    elif getattr(args, "homotopy_alpha", None) is not None:
        opt_alpha = float(args.homotopy_alpha)

    etch_um_arg = getattr(args, "etch_corners_um", None)
    etch_um = float(etch_um_arg) if etch_um_arg is not None else None
    sens_map_path = getattr(args, "sensitivity_map", None)
    emit_patch_path = getattr(args, "emit_layout_patch", None)
    smd_bind_raw = getattr(args, "smd_bind", None)
    smd_bind_arg: Any = None
    if isinstance(smd_bind_raw, list) and smd_bind_raw:
        smd_bind_arg = smd_bind_raw[0] if len(smd_bind_raw) == 1 else ",".join(smd_bind_raw)
    elif isinstance(smd_bind_raw, str) and smd_bind_raw.strip():
        smd_bind_arg = smd_bind_raw

    t_board_0 = time.perf_counter()
    board_backend_req = str(getattr(args, "backend", "auto") or "auto")
    try:
        res = run_board_case(
            case_name,
            freqs,
            layout_file=getattr(args, "layout_file", None),
            backend=board_backend_req,
            compute_adjoint=bool(args.adjoint),
            compute_sensitivity_map=bool(sens_map_path is not None),
            emit_layout_patch=emit_patch_path,
            smd_bindings=smd_bind_arg,
            smd_tune=bool(getattr(args, "smd_tune", False)),
            deterministic=bool(getattr(args, "deterministic", False)),
            export_spice_subckt_path=args.spice_out,
            max_anchors=int(args.max_anchors),
            spec_overrides=spec_overrides,
            use_voronoi_lfs=bool(getattr(args, "use_voronoi_lfs", False)),
            solver_hints=getattr(args, "solver_hints", None),
            contract_mask=getattr(args, "contract_mask", None),
            optimize_homotopy_alpha=opt_alpha,
            etch_corners_um=etch_um,
            etch_out_dir=getattr(args, "etch_out_dir", None),
            rfjit_cache_dir=getattr(args, "rfjit_cache_dir", None),
        )
    except Exception as exc:  # noqa: BLE001
        if eff_layout_arg:
            print(
                f"Error running solve-board layout {eff_layout_arg!r}: {exc}",
                file=sys.stderr,
            )
        else:
            print(f"Error running solve-board case {case_name!r}: {exc}", file=sys.stderr)
        return 2
    t_board_wall_s = time.perf_counter() - t_board_0

    model = res["model"]
    sw = res["sweep"]
    poy = res["poynting_audit"]
    poy_dict = poy.to_dict()

    t_io_s = 0.0
    sens_out_str: str | None = None
    if sens_map_path is not None and res.get("sensitivity_map") is not None:
        t_io = time.perf_counter()
        sp_path = Path(sens_map_path)
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        sp_path.write_text(
            json.dumps(res["sensitivity_map"], allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        sens_out_str = str(sp_path)
        t_io_s += time.perf_counter() - t_io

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
    out_ts_str: str | None = None
    ts_meta: dict[str, Any] = {}
    if args.out:
        t_io = time.perf_counter()
        out_ts_path, ts_meta = _write_touchstone_cli(args.out, sparam)
        out_ts_str = str(out_ts_path)
        t_io_s += time.perf_counter() - t_io

    poy_out_str: str | None = None
    if args.poynting_out:
        t_io = time.perf_counter()
        pp = Path(args.poynting_out)
        pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(poy_dict, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        poy_out_str = str(pp)
        t_io_s += time.perf_counter() - t_io

    noise_out_str: str | None = None
    noise_summary: dict[str, Any] | None = None
    if getattr(args, "noise_out", None):
        from rfauto_helm.signoff.thermal_noise import compute_twiss_bosma_noise_correlation

        t_io_ns = time.perf_counter()
        try:
            tb_res = compute_twiss_bosma_noise_correlation(
                sw.freqs_hz,
                sw.s_matrices,
                t0_k=290.0,
                require_passive=True,
            )
        except ValueError as exc:
            print(f"solve-board --noise-out rejected non-passive network: {exc}", file=sys.stderr)
            return 2
        np_path = Path(args.noise_out)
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
        noise_out_str = str(np_path)
        noise_summary = {
            "mode": tb_res["mode"],
            "method": tb_res["method"],
            "derived": True,
            "passive_thermal_only": True,
            "active_device_noise_included": False,
            "t0_k": tb_res["t0_k"],
            "is_psd": tb_res["is_psd"],
            "noise_out": noise_out_str,
        }
        t_io_s += time.perf_counter() - t_io_ns

    ports_out_str: str | None = None
    layout_ports_dict = res.get("layout_ports")
    ports_out_arg = getattr(args, "ports_out", None)
    if ports_out_arg and layout_ports_dict is not None:
        t_io = time.perf_counter()
        lpp = Path(ports_out_arg)
        lpp.parent.mkdir(parents=True, exist_ok=True)
        lpp.write_text(
            json.dumps(layout_ports_dict, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        ports_out_str = str(lpp)
        t_io_s += time.perf_counter() - t_io

    artifacts: dict[str, Any] = {
        "sparams": out_ts_str or "memory:SParamData",
        "poynting_audit": poy_dict,
    }
    conv: dict[str, Any] = {
        "poynting_audit": poy_dict,
        "has_dc_anchor": bool(sw.has_dc_anchor),
        "n_factorizations": int(sw.n_factorizations),
        "subspace_dim": int(sw.subspace_dim),
        "online_sweep_ms": float(sw.online_sweep_ms),
        "accuracy_certificate": {
            "schema_version": "3.0",
            "engine_version": __version__,
            "passed": bool(poy.passed),
            "max_power_balance_residual": float(poy.max_power_balance_residual),
            "max_s_singular_value": float(poy.max_s_singular_value),
        },
    }
    adj_summary: dict[str, Any] | None = None
    if res["adjoint"] is not None:
        adj = res["adjoint"]
        ds_single = np.asarray(adj["dS_dp"], dtype=np.complex128)
        ds_1f = ds_single[np.newaxis, :, :]
        artifacts["adjoint_dS_dp"] = {"buffer_shape_param": ds_1f}
        artifacts["adjoint_freqs_hz"] = np.array([float(adj["freq_hz"])], dtype=np.float64)
        artifacts["gradients"] = {"buffer_shape_param": float(np.linalg.norm(ds_single))}
        adj_summary = {
            "mode": "exact_prism_buffer_ring_adjoint",
            "freq_hz": float(adj["freq_hz"]),
            "n_active_tris": int(adj["n_active_tris"]),
            "min_det_ratio": float(adj["min_det_ratio"]),
            "max_det_ratio": float(adj["max_det_ratio"]),
            "max_abs_dS_dp": float(np.max(np.abs(ds_single))),
        }
        conv["adjoint"] = adj_summary

    board_backend_name = res.get("backend_name") or "faer_sparse"
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=__version__,
            engine=f"prism_2p5d_krylov+{board_backend_name}",
            backends=tuple(_probe_backends()),
        ),
        ir_hash="",
        s_params=sparam,
        measured_mask=None,
        convergence=conv,
        artifacts=artifacts,
        warnings=[],
    )

    grad_out_str: str | None = None
    if args.gradients_out and "adjoint_dS_dp" in rec.artifacts:
        t_io = time.perf_counter()
        grad_out_str = str(export_gradients_json(rec, args.gradients_out, case=case_name))
        t_io_s += time.perf_counter() - t_io

    rfpack_str: str | None = None
    if args.rfpack:
        t_io = time.perf_counter()
        tmp_td: tempfile.TemporaryDirectory[str] | None = None
        grad_src: str | Path | None = grad_out_str
        if grad_src is None and "adjoint_dS_dp" in rec.artifacts:
            tmp_td = tempfile.TemporaryDirectory()
            grad_src = export_gradients_json(
                rec, Path(tmp_td.name) / "gradients.json", case=case_name
            )
        try:
            rfpack_str = str(
                export_rfpack(
                    args.rfpack,
                    rec,
                    touchstone_path=out_ts_str,
                    gradients_path=grad_src,
                    poynting_audit=poy_dict,
                    layout_ports=layout_ports_dict,
                )
            )
        finally:
            if tmp_td is not None:
                tmp_td.cleanup()
        t_io_s += time.perf_counter() - t_io

    board_timing = dict(res.get("timing") or {})
    t_load_board_s = float(board_timing.get("t_mesh_assemble_s", 0.0))
    t_anchor_board_s = float(
        board_timing.get(
            "t_anchor_factor_s",
            max(0.0, t_board_wall_s - float(sw.online_sweep_ms) * 1.0e-3 - t_load_board_s),
        )
    )
    t_sweep_board_s = float(
        board_timing.get("t_sweep_s", t_anchor_board_s + float(sw.online_sweep_ms) * 1.0e-3)
    )
    t_post_board_s = float(board_timing.get("t_post_s", 0.0))
    t_total_board_e2e_s = max(
        time.perf_counter() - t_cmd_0,
        t_load_board_s + t_sweep_board_s + t_post_board_s + t_io_s,
    )
    reported_modal_z = res.get("reported_modal_z0_ohms")
    if isinstance(reported_modal_z, list) and len(reported_modal_z) >= n_out_ports:
        port_modal_z_out: list[float | None] = [
            float(z) if z is not None else None for z in reported_modal_z[:n_out_ports]
        ]
    else:
        port_modal_z_out = [float(z) for z in model.port_modal_z0_ohms[:n_out_ports]]

    t_signoff_0 = time.perf_counter()
    from rfauto_helm.signoff.loss_waterfall import (
        check_board_model_validity,
        compute_loss_waterfall,
    )

    loss_wf = compute_loss_waterfall(
        sw.freqs_hz,
        sw.s_matrices,
        model=model,
        x_hat_batch=sw.x_hat_batch,
        v_real=sw.v_real,
    )
    mod_val = check_board_model_validity(
        case_name,
        sw.freqs_hz,
        spec_overrides=spec_overrides,
        model=model,
    )

    contract_closure_out: dict[str, Any] | None = None
    if bool(getattr(args, "close_to_contract", False)) and getattr(args, "contract_mask", None):
        from rfauto_helm.solver.contract_closure import close_board_to_contract

        contract_closure_out = close_board_to_contract(
            model,
            sw,
            sw.freqs_hz,
            args.contract_mask,
            smd_tuner=res.get("smd_tuner"),
            verify_full_cold=bool(getattr(args, "verify_full_cold", False)),
            case_name=case_name,
            spec_overrides=spec_overrides,
            layout_file=eff_layout_arg,
            smd_bindings=smd_bind_arg,
            backend=str(getattr(args, "backend", "auto") or "auto"),
        )

    worst_corner_out: dict[str, Any] | None = None
    if bool(getattr(args, "worst_case_corner", False)):
        from rfauto_helm.solver.contract_closure import hunt_worst_case_corner

        tol_map: dict[str, float] | None = None
        if getattr(args, "corner_tol_json", None):
            raw_tol = json.loads(read_text_bom_safe(args.corner_tol_json))
            if isinstance(raw_tol, dict):
                tol_map = {str(k): float(v) for k, v in raw_tol.items()}
        worst_corner_out = hunt_worst_case_corner(
            case_name,
            sw.freqs_hz,
            model=model,
            sweep=sw,
            mask=getattr(args, "contract_mask", None),
            spec_overrides=spec_overrides,
            sigma_frac=float(getattr(args, "corner_sigma_frac", 0.02)),
            corner_tol=tol_map,
            out_dir=getattr(args, "etch_out_dir", None),
            layout_file=eff_layout_arg,
            backend=str(getattr(args, "backend", "auto") or "auto"),
        )

    reg_diff_out: dict[str, Any] | None = None
    if getattr(args, "baseline", None):
        from rfauto_helm.signoff.regression_diff import compute_regression_diff

        reg_diff_out = compute_regression_diff(
            args.baseline,
            sw.freqs_hz,
            sw.s_matrices,
            contract_mask=getattr(args, "contract_mask", None),
        )

    t_signoff_s = float(time.perf_counter() - t_signoff_0)
    t_total_board_e2e_s = max(
        time.perf_counter() - t_cmd_0,
        t_load_board_s + t_sweep_board_s + t_post_board_s + t_io_s + t_signoff_s,
    )
    t_unaccounted_board_s = max(
        0.0,
        t_total_board_e2e_s
        - (t_load_board_s + t_sweep_board_s + t_post_board_s + t_io_s + t_signoff_s),
    )

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": bool(poy.passed),
        "engine_version": __version__,
        "case": case_name,
        "backend_name": str(board_backend_name),
        "n_free_dofs": int(model.n_free),
        "n_ports": n_out_ports,
        "n_freqs": int(sw.freqs_hz.size),
        "port_z0_ohms": [float(z) for z in port_z_arr],
        "port_modal_z0_ohms": port_modal_z_out,
        "n_factorizations": int(sw.n_factorizations),
        "has_dc_anchor": bool(sw.has_dc_anchor),
        "subspace_dim": int(sw.subspace_dim),
        "online_sweep_ms": float(sw.online_sweep_ms),
        "t_load_s": float(t_load_board_s),
        "t_anchor_factor_s": float(t_anchor_board_s),
        "t_sweep_only_s": float(t_sweep_board_s),
        "t_post_s": float(t_post_board_s),
        "t_io_s": float(t_io_s),
        "t_signoff_s": float(t_signoff_s),
        "t_unaccounted_s": float(t_unaccounted_board_s),
        "t_total_e2e_s": float(t_total_board_e2e_s),
        "peak_rss_mb": get_peak_rss_mb(),
        "gram_residual_max": float(sw.gram_residual_max),
        "prefix_hit_rate": float(sw.prefix_hit_rate),
        "saved_factorizations": int(sw.saved_factorizations),
        "loewner_anchor_picks": int(sw.loewner_anchor_picks),
        "rfjit_cache_dir": res.get("rfjit_cache_dir"),
        "rfjit_cache_hit": bool(res.get("rfjit_cache_hit", False)),
        "rfjit_key": res.get("rfjit_key"),
        "out": out_ts_str,
        **ts_meta,
        "poynting_out": poy_out_str,
        "noise_out": noise_out_str,
        "thermal_noise": noise_summary,
        "ports_out": ports_out_str,
        "gradients_out": grad_out_str,
        "sensitivity_map_out": sens_out_str,
        "layout_patch_out": (
            str(emit_patch_path) if (emit_patch_path and res.get("layout_patch")) else None
        ),
        "rfpack": rfpack_str,
        "poynting_audit": poy_dict,
        "loss_waterfall": loss_wf,
        "model_validity": mod_val,
        "contract_closure": contract_closure_out,
        "worst_case_corner": worst_corner_out,
        "regression_diff": reg_diff_out,
        "layout_ports": layout_ports_dict,
        "dc_topology": sw.dc_topology,
        "voronoi_lfs": model.snap_meta.get("voronoi_lfs"),
        "symmetry_folding": res.get("symmetry_folding"),
        "smd_schur": res.get("smd_schur"),
        "spice_rom": res["spice_rom"],
        "adjoint": adj_summary,
        "sensitivity_map": res.get("sensitivity_map"),
        "layout_patch": res.get("layout_patch"),
        "homotopy_optimization": res.get("homotopy_optimization"),
        "etch_corners": res.get("etch_corners"),
        "fsi_early_kill": res.get("fsi_early_kill"),
    }
    if args.json:
        from rfauto_helm.limits import compact_payload

        detail = str(getattr(args, "detail", "full") or "full")
        comp = compact_payload(payload, detail=detail)
        if detail in ("verdict", "diagnostic"):
            print(json.dumps(comp, allow_nan=False, separators=(",", ":")))
        else:
            print(json.dumps(comp, allow_nan=False, indent=2))
    else:
        print(
            f"Solved board {case_name}: {model.n_free} DOFs, {sw.n_factorizations} anchors, "
            f"Poynting={'PASS' if poy.passed else 'FAIL'} "
            f"(res={poy.max_power_balance_residual:.2e})"
        )
    return 0 if poy.passed else 1


