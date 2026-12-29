"""Nonlinear Piecewise Harmonic Balance & Load-Pull CLI handler (`solve-hb`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.cli.common import resolve_spec_path
from rfauto_helm.io.text_io import get_peak_rss_mb
from rfauto_helm.plugin import _probe_backends


def _cmd_solve_hb(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.io.rfpack import export_rfpack
    from rfauto_helm.report_html import write_load_pull_report_html
    from rfauto_helm.solver.piecewise_hb import (
        run_hb_case,
        run_hb_load_pull,
        solve_autonomous_oscillator_hb,
    )

    if bool(getattr(args, "dry_run", False)):
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec: dict[str, Any] = {"case": str(args.case)}
        if args.spec:
            from rfauto_helm.io.text_io import read_text_bom_safe

            raw_pf = json.loads(read_text_bom_safe(resolve_spec_path(args.spec)))
            if isinstance(raw_pf, dict):
                pf_spec.update(raw_pf)
        if args.f0_ghz is not None:
            pf_spec["f0_ghz"] = float(args.f0_ghz)
        if args.n_harmonics is not None:
            pf_spec["n_harmonics"] = int(args.n_harmonics)
        pf = preflight_spec(
            pf_spec,
            mode="hb",
            max_rss_mb=getattr(args, "max_rss_mb", None),
        )
        if args.json:
            print(json.dumps(pf, allow_nan=False, indent=2))
        else:
            print(
                f"Dry-run solve-hb {args.case}: ok={pf['ok']}, "
                f"tier={pf['wall_clock_tier']}, elapsed={pf['elapsed_ms']:.2f} ms"
            )
        return 0 if pf["ok"] else 2

    max_rss_hb = getattr(args, "max_rss_mb", None)
    if max_rss_hb is not None:
        from rfauto_helm.limits import check_memory_budget
        from rfauto_helm.solver.preflight import _estimate_dofs

        hb_pf_sp: dict[str, Any] = {"case": str(args.case)}
        if args.n_harmonics is not None:
            hb_pf_sp["n_harmonics"] = int(args.n_harmonics)
        est_d, est_nz = _estimate_dofs("hb", hb_pf_sp, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_hb))

    if getattr(args, "autonomous", False):
        spec_d: dict[str, Any] = {}
        if args.spec:
            from rfauto_helm.io.text_io import read_text_bom_safe

            spec_d = json.loads(read_text_bom_safe(resolve_spec_path(args.spec)))
        try:
            osc_out = solve_autonomous_oscillator_hb(
                topology=str(spec_d.get("topology", "vdp_rlc")),
                r_ohm=float(spec_d.get("r_ohm", 100.0)),
                l_h=float(spec_d.get("l_h", 1.0e-9)),
                c_f=float(spec_d.get("c_f", 1.0e-12)),
                g_neg_s=float(spec_d.get("g_neg_s", 0.02)),
                g_cubic_s_per_v2=float(spec_d.get("g_cubic_s_per_v2", 0.01)),
                g_quad_s_per_v=float(spec_d.get("g_quad_s_per_v", 0.0)),
                n_harmonics=int(args.n_harmonics)
                if args.n_harmonics is not None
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
        except Exception as exc:  # noqa: BLE001
            print(f"solve-hb --autonomous error: {exc}", file=sys.stderr)
            return 2
        osc_out["t_total_e2e_s"] = float(time.perf_counter() - t_cmd_0)
        if args.json:
            print(json.dumps(osc_out, allow_nan=False, indent=2))
        else:
            print(
                f"Autonomous HB: f_osc={osc_out['f_osc_hz'] * 1e-9:.6f} GHz "
                f"V1={osc_out['v_fund_amp_v']:.4f} V c={osc_out['demir_c_white']:.3e}"
            )
        return 0 if osc_out["converged"] else 1
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    if args.f0_ghz is not None and (
        not math.isfinite(float(args.f0_ghz)) or float(args.f0_ghz) <= 0.0
    ):
        print("Require finite --f0-ghz > 0", file=sys.stderr)
        return 2
    if args.n_harmonics is not None and args.n_harmonics < 1:
        print("Require --n-harmonics >= 1", file=sys.stderr)
        return 2
    if getattr(args, "load_pull", False):
        if args.pin_sweep is not None:
            print("Error: --pin-sweep cannot be combined with --load-pull", file=sys.stderr)
            return 2
        if bool(args.adjoint):
            print(
                "Error: --adjoint is not supported as a separate flag with --load-pull "
                "(tangent adjoint sensitivities are computed automatically)",
                file=sys.stderr,
            )
            return 2
        for _lp_unsup, _lp_flag in (
            (getattr(args, "ndf_out", None), "--ndf-out"),
            (getattr(args, "xparam_out", None), "--xparam-out"),
            (getattr(args, "noise_out", None), "--noise-out"),
            (getattr(args, "contract_mask", None), "--contract-mask"),
        ):
            if _lp_unsup:
                print(
                    f"Error: {_lp_flag} is not supported with --load-pull",
                    file=sys.stderr,
                )
                return 2
    elif args.report:
        print("Error: --report on solve-hb requires --load-pull", file=sys.stderr)
        return 2

    df_hz = None if args.two_tone_df_mhz is None else float(args.two_tone_df_mhz) * 1.0e6
    f0_hz_arg = None if args.f0_ghz is None else float(args.f0_ghz) * 1.0e9
    n_harm_arg = None if args.n_harmonics is None else int(args.n_harmonics)
    rth_arg = getattr(args, "rth_k_per_w", None)
    t_amb_arg = getattr(args, "t_amb_c", None)
    cth_arg = getattr(args, "cth", None)
    z_bb_arg = getattr(args, "z_bb_ohm", None)
    thermal_topo_arg = str(getattr(args, "thermal_topology", "foster"))
    if rth_arg is not None and (not math.isfinite(float(rth_arg)) or float(rth_arg) < 0.0):
        print("Require finite --rth-k-per-w >= 0", file=sys.stderr)
        return 2
    if cth_arg is not None and (not math.isfinite(float(cth_arg)) or float(cth_arg) < 0.0):
        print("Require finite --cth >= 0", file=sys.stderr)
        return 2
    if z_bb_arg is not None and (not math.isfinite(float(z_bb_arg)) or float(z_bb_arg) <= 0.0):
        print("Require finite --z-bb-ohm > 0", file=sys.stderr)
        return 2

    from contextlib import nullcontext

    from rfauto_helm.backends.determinism import deterministic_execution

    det_flag = bool(getattr(args, "deterministic", False))
    det_ctx: Any = deterministic_execution(True) if det_flag else nullcontext()
    t_io_s = 0.0

    if getattr(args, "load_pull", False):
        t_lp_call_0 = time.perf_counter()
        lp_spec_arg = str(resolve_spec_path(args.spec)) if args.spec else None
        try:
            with det_ctx:
                lp = run_hb_load_pull(
                    case=str(args.case),
                    spec=lp_spec_arg,
                    f0_hz=f0_hz_arg,
                    n_harmonics=n_harm_arg,
                    pin_dbm=args.pin_dbm,
                    pull_mode=str(args.pull_mode),
                    gamma_max=float(args.gamma_max),
                    n_rings=int(args.lp_rings),
                    n_angles=int(args.lp_angles),
                    two_tone_df_hz=df_hz,
                    z_bb_ohm=z_bb_arg,
                    osdi_lib=args.osdi_lib,
                    osdi_model=args.osdi_model,
                    osdi_params=args.osdi_params,
                    em_snp=args.em_snp,
                    rth_k_per_w=rth_arg,
                    t_amb_c=t_amb_arg,
                    cth_j_per_k=cth_arg,
                    thermal_topology=thermal_topo_arg,
                )
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"solve-hb --load-pull invalid input: {exc}", file=sys.stderr)
            return 2

        report_str: str | None = None
        if args.report:
            t_io = time.perf_counter()
            report_str = str(write_load_pull_report_html(args.report, lp))
            t_io_s += time.perf_counter() - t_io

        lp_rfpack_str: str | None = None
        if args.rfpack:
            s_nom = lp["s_em_nominal"]
            if s_nom is None:
                print(
                    "solve-hb --load-pull cannot export --rfpack: nominal EM S-parameter matrix "
                    "(`s_em_nominal`) is unavailable.",
                    file=sys.stderr,
                )
                return 2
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
            t_io = time.perf_counter()
            lp_rfpack_str = str(
                export_rfpack(args.rfpack, rec, load_pull_receipt=lp["load_pull_receipt"])
            )
            t_io_s += time.perf_counter() - t_io

        t_lp_call_s = time.perf_counter() - t_lp_call_0
        lp_kernel_ms = float(lp["wall_time_ms"])
        t_lp_e2e_s = max(time.perf_counter() - t_cmd_0, t_lp_call_s + t_io_s)
        lp_payload: dict[str, Any] = {
            "schema_version": "3.0",
            "ok": bool(lp["all_converged"]),
            "engine_version": __version__,
            "mode": "load_pull",
            "pull_mode": str(lp["pull_mode"]),
            "case": str(lp["case"]),
            "device_kind": str(lp["device_kind"]),
            "f0_hz": float(lp["f0_hz"]),
            "n_harmonics": int(lp["n_harmonics"]),
            "gamma_max": float(lp["gamma_max"]),
            "n_points": int(lp["n_points"]),
            "n_converged": int(lp["n_converged"]),
            "max_rel_residual": float(lp["max_rel_residual"]),
            "wall_time_ms": lp_kernel_ms,
            "hb_kernel_wall_ms": lp_kernel_ms,
            "t_em_setup_s": max(0.0, t_lp_call_s - lp_kernel_ms * 1.0e-3),
            "t_io_s": float(t_io_s),
            "t_total_e2e_s": float(t_lp_e2e_s),
            "total_e2e_wall_ms": float(t_lp_e2e_s * 1.0e3),
            "peak_rss_mb": get_peak_rss_mb(),
            "deterministic": det_flag,
            "opt_pae": lp["opt_pae"],
            "opt_pout": lp["opt_pout"],
            "opt_imd3": lp.get("opt_imd3"),
            "two_tone_summary": lp.get("two_tone_summary"),
            "thermal_summary": lp.get("thermal_summary"),
            "load_pull_receipt": lp["load_pull_receipt"],
            "report": report_str,
            "rfpack": lp_rfpack_str,
        }
        if args.json:
            from rfauto_helm.limits import compact_payload

            detail = str(getattr(args, "detail", "full") or "full")
            comp_lp = compact_payload(lp_payload, detail=detail)
            if detail in ("verdict", "diagnostic"):
                print(json.dumps(comp_lp, allow_nan=False, separators=(",", ":")))
            else:
                print(json.dumps(comp_lp, allow_nan=False, indent=2))
        else:
            op = lp["opt_pae"]
            ou = lp["opt_pout"]
            print(
                f"Load-Pull ({lp['pull_mode']}) {lp['case']} ({lp['device_kind']}): "
                f"{lp['n_converged']}/{lp['n_points']} converged (|Gamma|<={lp['gamma_max']:.2f}), "
                f"max PAE={op['pae_pct']:.2f}% @ Z={op['z_re_ohm']:.1f}{op['z_im_ohm']:+.1f}j Ohm, "
                f"max Pout={ou['p_out_dbm']:.2f} dBm"
            )
        return 0 if lp["all_converged"] else 1

    hb_spec_arg = str(resolve_spec_path(args.spec)) if args.spec else None
    t_hb_call_0 = time.perf_counter()
    try:
        with det_ctx:
            res = run_hb_case(
                case=str(args.case),
                spec=hb_spec_arg,
                f0_hz=f0_hz_arg,
                n_harmonics=n_harm_arg,
                pin_dbm=args.pin_dbm,
                pin_sweep=args.pin_sweep,
                two_tone_df_hz=df_hz,
                z_bb_ohm=z_bb_arg,
                compute_adjoint=bool(args.adjoint),
                osdi_lib=args.osdi_lib,
                osdi_model=args.osdi_model,
                osdi_params=args.osdi_params,
                em_snp=args.em_snp,
                rth_k_per_w=rth_arg,
                t_amb_c=t_amb_arg,
                cth_j_per_k=cth_arg,
                thermal_topology=thermal_topo_arg,
            )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"solve-hb invalid input: {exc}", file=sys.stderr)
        return 2

    t_hb_call_s = time.perf_counter() - t_hb_call_0
    hb_receipt = res["hb_receipt"]
    noise_out_str: str | None = None
    hb_noise_res: dict[str, Any] | None = None
    if getattr(args, "noise_out", None) and res.get("result") is not None:
        from rfauto_helm.solver.piecewise_hb import compute_hb_cyclostationary_noise

        hb_noise_res = compute_hb_cyclostationary_noise(
            res,
            temp_k=290.0,
        )
        t_io_hn = time.perf_counter()
        hn_path = Path(args.noise_out)
        hn_path.parent.mkdir(parents=True, exist_ok=True)
        hn_path.write_text(
            json.dumps(hb_noise_res, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        noise_out_str = str(hn_path)
        t_io_s += time.perf_counter() - t_io_hn

    rfpack_str: str | None = None
    if args.rfpack:
        s_nom = res["s_em_nominal"]
        if s_nom is None:
            print(
                "solve-hb cannot export --rfpack: nominal EM S-parameter matrix "
                "(`s_em_nominal`) is unavailable for this HB specification.",
                file=sys.stderr,
            )
            return 2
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
        t_io = time.perf_counter()
        rfpack_str = str(
            export_rfpack(
                args.rfpack,
                rec,
                hb_receipt=hb_receipt,
                extra_payloads={"hb_noise": hb_noise_res} if hb_noise_res is not None else None,
            )
        )
        t_io_s += time.perf_counter() - t_io

    ndf_out_str: str | None = None
    if getattr(args, "ndf_out", None) and (
        res.get("x_vec") is None or res.get("y_em") is None
    ):
        print(
            f"Error: --ndf-out is not yet supported for HB case {res.get('case')!r} "
            "(single-device state vector x_vec unavailable).",
            file=sys.stderr,
        )
        return 2
    if (
        getattr(args, "ndf_out", None)
        and res.get("x_vec") is not None
        and res.get("y_em") is not None
    ):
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
            osdi_lib=args.osdi_lib,
            osdi_model=args.osdi_model,
        )
        t_io_n = time.perf_counter()
        ndf_out_str = str(
            export_ndf_stability_json(conv_res["freqs_hz"], conv_res["ndf"], args.ndf_out)
        )
        t_io_s += time.perf_counter() - t_io_n

    xparam_out_str: str | None = None
    xparam_summary: dict[str, Any] | None = None
    if getattr(args, "xparam_out", None) and res.get("result") is not None:
        from rfauto_helm.solver.piecewise_hb import extract_phd_x_parameters

        xp_res = extract_phd_x_parameters(
            res["result"],
            z0_ohm=float(res.get("z0_ohm", 50.0)),
        )
        xp_dict = xp_res.to_dict()
        t_io_x = time.perf_counter()
        xp_path = Path(args.xparam_out)
        xp_path.parent.mkdir(parents=True, exist_ok=True)
        xp_path.write_text(
            json.dumps(xp_dict, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        t_io_s += time.perf_counter() - t_io_x
        xparam_out_str = str(xp_path)
        xparam_summary = {
            "n_ports": xp_dict["n_ports"],
            "max_harmonic": xp_dict["max_harmonic"],
            "z0_ohm": xp_dict["z0_ohm"],
            "phase_ref_deg": xp_dict["phase_ref_deg"],
            "a_jac_cond": xp_dict["a_jac_cond"],
            "xparam_out": xparam_out_str,
        }

    hb_contract_eval: dict[str, Any] | None = None
    if getattr(args, "contract_mask", None):
        from rfauto_helm.solver.contract_mask import evaluate_hb_contract_mask

        hb_contract_eval = evaluate_hb_contract_mask(
            float(res["f0_hz"]), hb_receipt["metrics"], args.contract_mask
        )

    hb_kernel_ms = float(res["wall_time_ms"])
    t_hb_e2e_s = max(time.perf_counter() - t_cmd_0, t_hb_call_s + t_io_s)
    payload: dict[str, Any] = {
        "schema_version": "3.0",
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
        "wall_time_ms": hb_kernel_ms,
        "hb_kernel_wall_ms": hb_kernel_ms,
        "t_em_setup_s": max(0.0, t_hb_call_s - hb_kernel_ms * 1.0e-3),
        "t_io_s": float(t_io_s),
        "t_total_e2e_s": float(t_hb_e2e_s),
        "total_e2e_wall_ms": float(t_hb_e2e_s * 1.0e3),
        "peak_rss_mb": get_peak_rss_mb(),
        "deterministic": det_flag,
        "continuation_strategy": str(res["continuation_strategy"]),
        "metrics": hb_receipt["metrics"],
        "contract_mask_eval": hb_contract_eval,
        "layout_adjoint_gradients": hb_receipt["layout_adjoint_gradients"],
        "pin_sweep": res.get("pin_sweep"),
        "two_tone": res.get("two_tone"),
        "hb_receipt": hb_receipt,
        "rfpack": rfpack_str,
        "ndf_out": ndf_out_str,
        "xparam_out": xparam_out_str,
        "xparam_summary": xparam_summary,
        "noise_out": noise_out_str,
        "hb_noise": (
            {
                "nf_ssb_db": hb_noise_res["nf_ssb_db"],
                "nf_dsb_db": hb_noise_res["nf_dsb_db"],
                "conversion_gain_db": hb_noise_res["conversion_gain_db"],
            }
            if hb_noise_res is not None
            else None
        ),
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
        mm = hb_receipt["metrics"]
        print(
            f"Solved HB {res['case']} ({res['device_kind']}): "
            f"Pout={mm['p_out_dbm']:.2f} dBm, Gain={mm['gain_db']:.2f} dB, "
            f"PAE={mm['pae_pct']:.2f}%, rel_res={res['rel_residual']:.2e}"
        )
    return 0 if res["converged"] else 1


