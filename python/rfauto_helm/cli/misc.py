"""Core CLI handlers: info, audit-snp, self-test, benchmark, corners, deembed, mcp."""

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
from scipy.sparse import linalg as spla

from rfauto_helm import __version__
from rfauto_helm.cli.common import (
    _normalize_version_pep440,
    _write_touchstone_cli,
)
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d, build_wr90_waveguide_2p5d
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.text_io import get_peak_rss_mb
from rfauto_helm.plugin import _probe_backends
from rfauto_helm.report_html import write_sweep_report_html
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.ortho import adaptive_cholesky_qr
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _cmd_info(args: argparse.Namespace) -> int:
    from rfauto_helm.hardware import detect_hardware_profile
    from rfauto_helm.plugins_registry import PLUGIN_REGISTRY

    hw = detect_hardware_profile()
    n_univ = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "universal")
    n_spec = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "specialized")
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "name": "rfauto-helm",
        "version": __version__,
        "license": "Apache-2.0",
        "standalone": True,
        "uses_llm": False,
        "python": sys.version.split()[0],
        "backends": _probe_backends(),
        "hardware": hw.to_dict(),
        "capabilities": {
            "universal_plugins": n_univ,
            "specialized_opt_in_plugins": n_spec,
            "boundaries": [
                "pec",
                "pmc",
                "waveport_affine_pod",
                "lumped_port",
                "abc",
                "huray_sibc",
                "dual_sided_gstc_copper",
            ],
            "materials": ["isotropic", "anisotropic", "djordjevic_sarkar", "debye", "cfs_pml_eim"],
            "amr": ["rust_3d_red_green_conforming", "max_delta_s_loop"],
            "signoff": [
                "trl_deembed",
                "open_short_deembed",
                "mixed_mode",
                "kramers_kronig_audit",
                "poynting_active_power_audit",
            ],
            "interchange": [
                "solve_mesh",
                "solve_board",
                "mesh_gen",
                "solve_geom",
                "rf_mesher_v120_spade_cdt",
                "prism_2p5d_snap_rounding",
                "affine_rational_krylov_dc",
                "passive_spice_rom_opt_in",
                "harmonic_ale_adjoint",
                "febi_aca_blrm",
                "contract_mask_v1",
                "solver_hints_v1",
                "gradients_v1",
                "rfpack_v1",
                "rfpack_v2_optional_keys",
                "corners_v1",
                "deembed_phase",
                "eigen_cork_feast",
                "ipc2581_rev_bc",
                "cpwg_diff_qtem",
                "cli_schema_v1",
                "mcp_optional",
            ],
        },
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"rfauto-helm {__version__} (Apache-2.0, standalone, zero-LLM)")
        print(f"Python:   {payload['python']}")
        print(
            f"CPU/ISA:  {hw.cpu_vendor} ({hw.physical_cores}C/{hw.logical_cores}T, {hw.isa_tier})"
        )
        print(f"Backends: {', '.join(payload['backends'])}")
        print(f"Auto:     {hw.recommended_backend} ({hw.recommended_precision})")
        print(f"Plugins:  {n_univ} universal default-ON, {n_spec} specialized opt-in")
    return 0


def _cmd_audit_snp(args: argparse.Namespace) -> int:
    from rfauto_helm.io.neutral_contract import read_touchstone
    from rfauto_helm.signoff.rf_signoff import audit_sparam_physics

    try:
        sp = read_touchstone(args.path)
    except Exception as exc:  # noqa: BLE001
        print(f"Error reading Touchstone {args.path!r}: {exc}", file=sys.stderr)
        return 2
    aud = audit_sparam_physics(sp.freqs_hz, sp.s_matrix)
    ok = aud.is_passive and aud.is_reciprocal
    payload = {
        "schema_version": "3.0",
        "ok": ok,
        "path": str(args.path),
        "n_freqs": int(sp.freqs_hz.size),
        "n_ports": int(sp.s_matrix.shape[1]),
        "audit": aud.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"Touchstone audit: {args.path} -> {'PASS' if ok else 'WARN'}")
        print(
            f"  max_sv={aud.max_singular_value:.6f}, "
            f"recip={aud.max_reciprocity_err:.3e}, kk={aud.kramers_kronig_score:.3f}"
        )
    return 0 if ok else 1



def _cmd_self_test(args: argparse.Namespace) -> int:
    checks: dict[str, dict[str, Any]] = {}
    ok = True

    # 1. Rust core check (PEP 440 <-> Cargo SemVer, e.g. 2.0.0rc1 == 2.0.0-rc.1)
    try:
        from rfauto_helm import _helm_core

        rust_ver = str(_helm_core.core_version())
        norm_rust = _normalize_version_pep440(rust_ver)
        norm_py = _normalize_version_pep440(__version__)
        ver_match = norm_rust == norm_py
        checks["rust_core"] = {
            "passed": ver_match,
            "version": rust_ver,
            "normalized_version": norm_rust,
            "version_match": ver_match,
        }
        ok = ok and ver_match
    except ImportError as exc:
        checks["rust_core"] = {"passed": False, "error": str(exc)}
        ok = False

    # 2. Adaptive Shifted CholeskyQR3 orthogonality check at cond=1e10
    rng = np.random.default_rng(7)
    U, _ = np.linalg.qr(rng.standard_normal((256, 8)) + 1j * rng.standard_normal((256, 8)))
    V, _ = np.linalg.qr(rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8)))
    A_ill = (U * np.geomspace(1.0, 1e-10, 8)) @ V.conj().T
    Q, _, method = adaptive_cholesky_qr(A_ill)
    orth_err = float(np.linalg.norm(Q.conj().T @ Q - np.eye(8), ord="fro"))
    qr_ok = orth_err <= 1e-13
    checks["shifted_cholesky_qr3"] = {"passed": qr_ok, "orth_err": orth_err, "method": method}
    ok = ok and qr_ok

    # 3. 51-freq high-Q 2.5D PML cavity sweep vs exact FP64 reference
    sys_em = build_high_q_iris_cavity_2p5d(nz=128, nx=12, pml_cells=32, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    S_ref = np.empty((51, 2, 2), dtype=np.complex128)
    t_b = time.perf_counter()
    for fi, f_hz in enumerate(freqs):
        X = spla.spsolve(sys_em.assemble(float(f_hz)).tocsc(), sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))
    t_base = time.perf_counter() - t_b

    cfg = SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    e_max_db = float(
        20.0 * np.log10(max(float(np.max(np.abs(rec.s_params.s_matrix - S_ref))), 1e-30))
    )
    sw_ok = e_max_db <= -55.0
    checks["cavity_2p5d_51f"] = {
        "passed": sw_ok,
        "e_max_db": e_max_db,
        "t_helm_s": acc.t_total_e2e_s,
        "t_baseline_s": t_base,
        "speedup": t_base / max(acc.t_total_e2e_s, 1e-9),
        "n_anchors": acc.n_anchors,
        "n_skips": acc.n_variational_skips,
    }
    ok = ok and sw_ok

    payload = {"ok": ok, "version": __version__, "checks": checks}
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        status = "PASS" if ok else "FAIL"
        print(f"rfauto-helm self-test: {status}")
        for k, v in checks.items():
            print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'} {v}")
    return 0 if ok else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.io.rfpack import export_gradients_json, export_rfpack
    from rfauto_helm.solver.contract_mask import (
        apply_solver_hints,
        compute_band_tau_abs,
        evaluate_fsi_early_kill,
        load_contract_mask,
    )
    from rfauto_helm.spi import SolveReceipt

    if args.n_freqs < 3:
        print("Error: --n-freqs must be >= 3", file=sys.stderr)
        return 2
    cav_nz = 160
    cav_nx = 16
    cav_a_m = 0.02286
    cav_pml_cells = 40
    cav_iris_eps = 14.0
    cav_loss_tan = 1e-4
    cav_pml_strength = 5.0
    t_load_0 = time.perf_counter()
    if args.case == "cavity_2p5d":
        sys_em: Any = build_high_q_iris_cavity_2p5d(
            nz=cav_nz,
            nx=cav_nx,
            a_m=cav_a_m,
            pml_cells=cav_pml_cells,
            iris_eps=cav_iris_eps,
            loss_tan=cav_loss_tan,
            pml_strength=cav_pml_strength,
        )
        sa_comps: Any = (sys_em.K, sys_em.M)
        sym_pair: Any = sys_em.symmetry_pair
    elif args.case == "wr90_waveguide":
        sys_em = build_wr90_waveguide_2p5d()
        sa_comps = (sys_em.K, sys_em.M)
        sym_pair = sys_em.symmetry_pair
    elif args.case == "combline_cavity":
        from rfauto_helm.fem.devices import build_combline_cavity_filter

        sys_em = build_combline_cavity_filter()
        sa_comps = (sys_em.K, sys_em.M, sys_em.M_sibc)
        sym_pair = sys_em.base.symmetry_pair
    elif args.case == "microstrip_filter":
        from rfauto_helm.fem.devices import build_microstrip_filter_ds

        sys_em = build_microstrip_filter_ds()
        sa_comps = (sys_em.K, sys_em.M_air, sys_em.M_sub, sys_em.M_sibc)
        sym_pair = sys_em.base.symmetry_pair
    elif args.case == "wr90_3d_fem":
        from rfauto_helm.fem.waveguide_3d_ports import build_wr90_waveguide_3d_fem

        sys_em = build_wr90_waveguide_3d_fem()
        sa_comps = sys_em.semi_affine_components
        sym_pair = None
    elif args.case == "parallel_plate_3d":
        from rfauto_helm.fem.waveguide_3d_ports import build_parallel_plate_3d_fem

        sys_em = build_parallel_plate_3d_fem()
        sa_comps = sys_em.semi_affine_components
        sym_pair = None
    else:
        print(f"Error: unknown case {args.case!r}", file=sys.stderr)
        return 2
    t_load_s = time.perf_counter() - t_load_0

    f_start_bm = float(args.f_start) if getattr(args, "f_start", None) is not None else 8.2e9
    f_stop_bm = float(args.f_stop) if getattr(args, "f_stop", None) is not None else 12.4e9
    if not (
        math.isfinite(f_start_bm)
        and math.isfinite(f_stop_bm)
        and f_start_bm > 0.0
        and f_stop_bm > f_start_bm
    ):
        print(
            f"Error: require 0 < --f-start < --f-stop, got ({f_start_bm}, {f_stop_bm})",
            file=sys.stderr,
        )
        return 2
    freqs = np.linspace(f_start_bm, f_stop_bm, int(args.n_freqs), dtype=np.float64)
    bm_backend = str(getattr(args, "backend", "auto") or "auto")
    bm_ooc = bool(getattr(args, "ooc", False))
    if bm_ooc and bm_backend == "auto":
        bm_backend = "mkl_pardiso_64_ooc"
    if bm_backend != "auto":
        from rfauto_helm.backends import select_backend

        try:
            _probe_bk = select_backend(bm_backend)
            if hasattr(_probe_bk, "close"):
                _probe_bk.close()
        except Exception as exc:  # noqa: BLE001
            print(f"Error selecting backend {bm_backend!r}: {exc}", file=sys.stderr)
            return 2
    cfg = SolverConfig(
        backend=bm_backend,  # type: ignore[arg-type]
        anchor_precision=str(getattr(args, "anchor_precision", "auto") or "auto"),  # type: ignore[arg-type]
        ooc_mode=2 if bm_ooc else 0,
        ooc_max_core_mb=int(getattr(args, "ooc_max_core_mb", 2000) or 2000),
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
        deterministic=bool(getattr(args, "deterministic", False)),
    )

    loaded_mask: dict[str, Any] | None = None
    tau_abs_per_freq: np.ndarray | None = None
    if getattr(args, "contract_mask", None):
        try:
            loaded_mask = load_contract_mask(args.contract_mask)
            tau_abs_per_freq = compute_band_tau_abs(
                freqs, loaded_mask, default_tau_abs=cfg.gate.tau_abs
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Error loading --contract-mask {args.contract_mask!r}: {exc}", file=sys.stderr)
            return 2

    seed_indices: list[int] | None = None
    hints_meta: dict[str, Any] | None = None
    if getattr(args, "solver_hints", None):
        try:
            seed_indices, cfg, hints_meta = apply_solver_hints(args.solver_hints, freqs, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"Error loading --solver-hints {args.solver_hints!r}: {exc}", file=sys.stderr)
            return 2

    max_rss_bm = getattr(args, "max_rss_mb", None)
    if max_rss_bm is not None:
        from rfauto_helm.limits import check_memory_budget

        k_mat = getattr(sys_em, "K", None)
        if k_mat is None and getattr(sys_em, "semi_affine_components", None):
            k_mat = sys_em.semi_affine_components[0]
        if k_mat is not None:
            check_memory_budget(
                int(k_mat.shape[0]),
                nnz=int(getattr(k_mat, "nnz", int(k_mat.shape[0]) * 20)),
                max_rss_mb=float(max_rss_bm),
            )

    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        port_z=getattr(sys_em, "port_z_refs", 50.0),
        config=cfg,
        semi_affine_components=sa_comps,
        coeff_fn=sys_em.coeff_fn,
        tau_abs_per_freq=tau_abs_per_freq,
        symmetry_perms_signs=sym_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
        seed_anchor_indices=seed_indices,
    )

    new_conv = dict(rec.convergence)
    new_artifacts = dict(rec.artifacts)
    new_warnings = list(rec.warnings)
    if loaded_mask is not None:
        new_conv["contract_mask_applied"] = True
        new_conv["fsi_early_kill"] = evaluate_fsi_early_kill(
            freqs, rec.s_params.s_matrix, loaded_mask
        )
    if hints_meta is not None:
        new_conv["solver_hints_applied"] = hints_meta

    if getattr(args, "adjoint", False):
        t_adj_0 = time.perf_counter()
        from rfauto_helm.solver.geometric_adjoint import (
            compute_cavity_2p5d_parametric_adjoint,
            compute_waveguide_3d_geometric_adjoint,
        )

        if args.case in ("wr90_3d_fem", "parallel_plate_3d"):
            sg, dS_dp, adj_meta = compute_waveguide_3d_geometric_adjoint(
                sys_em, freqs, rec.s_params.s_matrix
            )
            new_artifacts["gradients"] = sg
            new_artifacts["adjoint_dS_dp"] = dS_dp
            new_conv["adjoint"] = adj_meta
        elif args.case == "cavity_2p5d":
            sg, dS_dp, adj_meta = compute_cavity_2p5d_parametric_adjoint(
                sys_em,
                freqs,
                rec.s_params.s_matrix,
                iris_eps=cav_iris_eps,
                loss_tan=cav_loss_tan,
                a_m=cav_a_m,
                pml_cells=cav_pml_cells,
                pml_strength=cav_pml_strength,
            )
            new_artifacts["gradients"] = sg
            new_artifacts["adjoint_dS_dp"] = dS_dp
            new_conv["adjoint"] = adj_meta
        else:
            new_conv["adjoint"] = {
                "mode": "unsupported_builtin_case",
                "supported": False,
                "case": args.case,
            }
            new_warnings.append(
                f"Exact parameter adjoint is not implemented for case {args.case!r}."
            )
        acc.t_adjoint_s += time.perf_counter() - t_adj_0

    rec = SolveReceipt(
        engine_identity=rec.engine_identity,
        ir_hash=rec.ir_hash,
        s_params=rec.s_params,
        measured_mask=rec.measured_mask,
        convergence=new_conv,
        artifacts=new_artifacts,
        warnings=new_warnings,
    )

    grad_written: Path | None = None
    if getattr(args, "gradients_out", None):
        if not isinstance(rec.artifacts.get("adjoint_dS_dp"), dict):
            msg = (
                f"Cannot write --gradients-out for benchmark case {args.case!r}: "
                "no exact adjoint gradients were produced (pass --adjoint on a supported case)."
            )
            print(msg, file=sys.stderr)
            return 2
        t_io = time.perf_counter()
        grad_written = export_gradients_json(rec, args.gradients_out, case=args.case)
        acc.t_io_s += time.perf_counter() - t_io

    ts_meta: dict[str, Any] = {}
    out_ts_str: str | None = None
    if args.out:
        t_io = time.perf_counter()
        out_ts_path, ts_meta = _write_touchstone_cli(args.out, rec.s_params)
        out_ts_str = str(out_ts_path)
        acc.t_io_s += time.perf_counter() - t_io
    if args.report:
        t_io = time.perf_counter()
        write_sweep_report_html(
            args.report, rec, acc, title=f"rfauto-helm {args.case} ({args.n_freqs}f)"
        )
        acc.t_io_s += time.perf_counter() - t_io
    if getattr(args, "rfpack", None):
        t_io = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            gp = grad_written
            if gp is None and isinstance(rec.artifacts.get("adjoint_dS_dp"), dict):
                gp = export_gradients_json(rec, Path(td) / "gradients.json", case=args.case)
            export_rfpack(
                args.rfpack,
                rec,
                touchstone_path=out_ts_str,
                gradients_path=gp,
                contract_mask_path=args.contract_mask
                if getattr(args, "contract_mask", None)
                else None,
            )
        acc.t_io_s += time.perf_counter() - t_io

    acc.t_load_s = float(t_load_s)
    acc.peak_rss_mb = max(acc.peak_rss_mb, get_peak_rss_mb())
    acc.finalize_e2e_wall_time(t_cmd_0)
    n_free_bm = int(sys_em.B.shape[0]) if hasattr(sys_em, "B") else None
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "case": args.case,
        "backend_name": acc.backend_name,
        "n_free_dofs": n_free_bm,
        "accounting": acc.to_dict(),
    }
    if rec.warnings:
        payload["warnings"] = list(rec.warnings)
    if out_ts_str is not None:
        payload["out"] = out_ts_str
    payload.update(ts_meta)
    if "adjoint" in new_conv:
        payload["adjoint"] = new_conv["adjoint"]
    if "gradients" in new_artifacts:
        payload["gradients"] = new_artifacts["gradients"]
    if "fsi_early_kill" in new_conv:
        payload["fsi_early_kill"] = new_conv["fsi_early_kill"]
    if "solver_hints_applied" in new_conv:
        payload["solver_hints_applied"] = new_conv["solver_hints_applied"]
    if getattr(args, "baseline", None):
        from rfauto_helm.signoff.regression_diff import compute_regression_diff

        payload["regression_diff"] = compute_regression_diff(
            args.baseline,
            freqs,
            rec.s_params.s_matrix,
            contract_mask=getattr(args, "contract_mask", None),
        )
    if getattr(args, "manifest", None):
        mp = Path(args.manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "engine_version": __version__,
                    "case": args.case,
                    "n_freqs": int(args.n_freqs),
                    "ir_hash": rec.ir_hash,
                    "accounting": acc.to_dict(),
                    "accuracy_certificate": rec.convergence.get("accuracy_certificate", {}),
                },
                allow_nan=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"Case: {args.case} ({args.n_freqs} freqs) | Backend: {acc.backend_name}")
        print(
            f"Total: {acc.t_total_e2e_s * 1000:.2f} ms | "
            f"Anchors: {acc.n_anchors} | Skips: {acc.n_variational_skips}"
        )
    return 0



def _cmd_corners(args: argparse.Namespace) -> int:
    from rfauto_helm.plugin import rfauto_helm_solver

    if args.n_corners < 1 or not math.isfinite(args.sigma_frac) or args.sigma_frac < 0.0:
        print("Error: require --n-corners >= 1 and finite --sigma-frac >= 0", file=sys.stderr)
        return 2
    if int(args.n_freqs) < 2:
        print("Error: require --n-freqs >= 2", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_freqs = int(args.n_freqs)
    if args.f_start is not None or args.f_stop is not None:
        f_lo = float(args.f_start) if args.f_start is not None else 8.2e9
        f_hi = float(args.f_stop) if args.f_stop is not None else 12.4e9
        if not math.isfinite(f_lo) or not math.isfinite(f_hi) or f_lo < 0.0 or f_hi <= f_lo:
            print("Error: require finite 0 <= --f-start < --f-stop", file=sys.stderr)
            return 2
        freqs = np.linspace(f_lo, f_hi, n_freqs, dtype=np.float64)
    else:
        freqs = np.linspace(8.2e9, 12.4e9, n_freqs, dtype=np.float64)
    rng = np.random.default_rng(int(args.seed))
    sigma = float(args.sigma_frac)
    case = str(args.case)

    base_spec: dict[str, Any]
    perturb_keys: tuple[str, ...]
    if case == "wr90_3d_fem":
        base_spec = {
            "case": case,
            "freqs_hz": freqs,
            "nx": 2,
            "ny": 1,
            "nz": 4,
            "length_m": 0.040,
            "eps_r": 1.0,
            "order": 2,
        }
        perturb_keys = ("length_m", "eps_r")
    elif case == "parallel_plate_3d":
        base_spec = {
            "case": case,
            "freqs_hz": freqs,
            "nx": 2,
            "ny": 1,
            "nz": 4,
            "length_m": 0.020,
            "eps_r": 2.1,
            "order": 2,
        }
        perturb_keys = ("length_m", "eps_r")
    elif case == "cavity_2p5d":
        base_spec = {
            "case": case,
            "freqs_hz": freqs,
            "nz": 80,
            "nx": 12,
            "pml_cells": 20,
            "iris_eps": 14.0,
            "a_m": 0.02286,
        }
        perturb_keys = ("iris_eps", "a_m")
    else:
        print(
            f"Error: corners currently supports cavity_2p5d, wr90_3d_fem, parallel_plate_3d; "
            f"got {case!r}",
            file=sys.stderr,
        )
        return 2

    if bool(getattr(args, "deterministic", False)):
        base_spec["deterministic"] = True
    rec_nom = rfauto_helm_solver.solve(base_spec)
    nom_name = "nominal.s2p"
    write_touchstone(out_dir / nom_name, rec_nom.s_params)

    corners_list: list[dict[str, Any]] = []
    for ci in range(int(args.n_corners)):
        c_spec = dict(base_spec)
        c_params: dict[str, float] = {}
        for key in perturb_keys:
            base_v = float(base_spec[key])
            val = base_v * (1.0 + sigma * float(rng.standard_normal()))
            val = max(val, 1.0) if key == "eps_r" else max(val, 1e-6)
            c_spec[key] = val
            c_params[key] = float(val)
        rec_c = rfauto_helm_solver.solve(c_spec)
        c_name = f"corner_{ci}.s2p"
        write_touchstone(out_dir / c_name, rec_c.s_params)
        corners_list.append({"id": f"c{ci}", "path": c_name, "params": c_params})

    manifest = {
        "schema_version": "1.0",
        "source": "rfauto-helm",
        "nominal_path": nom_name,
        "corners": corners_list,
    }
    manifest_path = out_dir / "corner_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    payload = {
        "schema_version": "1.0",
        "ok": True,
        "case": case,
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "n_corners": len(corners_list),
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"Generated nominal + {len(corners_list)} corners in {out_dir}")
    return 0


def _cmd_deembed(args: argparse.Namespace) -> int:
    from rfauto_helm.io.neutral_contract import read_touchstone
    from rfauto_helm.spi import SParamData

    try:
        sp = read_touchstone(args.input)
        delay_parts = [float(x.strip()) for x in str(args.delay_ps).split(",") if x.strip()]
    except Exception as exc:  # noqa: BLE001
        print(f"Error reading input or delay-ps: {exc}", file=sys.stderr)
        return 2

    if not delay_parts or not all(math.isfinite(v) for v in delay_parts):
        print("Error: --delay-ps must contain finite numeric value(s)", file=sys.stderr)
        return 2
    n_ports = int(sp.s_matrix.shape[1])
    if len(delay_parts) == 1:
        delays_s = np.full(n_ports, delay_parts[0] * 1e-12, dtype=np.float64)
    elif len(delay_parts) == n_ports:
        delays_s = np.asarray(delay_parts, dtype=np.float64) * 1e-12
    else:
        print(
            f"Error: expected 1 or {n_ports} comma-separated delays, got {len(delay_parts)}",
            file=sys.stderr,
        )
        return 2

    # Deterministic per-port phase + optional lossy dispersive attenuation de-embedding:
    # S'(f) = D(f) @ S(f) @ D(f), where D_p(f) = exp((alpha_Np_m + j*omega*sqrt(eps_eff)/c0)*L_p)
    # ZERO silent passivity enforcement!
    omega = 2.0 * np.pi * sp.freqs_hz[:, np.newaxis]  # (F, 1)
    alpha_db_per_m = float(getattr(args, "alpha_db_per_m", 0.0) or 0.0)
    eps_eff = float(getattr(args, "eps_eff", 1.0) or 1.0)
    if not math.isfinite(alpha_db_per_m) or alpha_db_per_m < 0.0:
        print("Error: --alpha-db-per-m must be finite and >= 0", file=sys.stderr)
        return 2
    if not math.isfinite(eps_eff) or eps_eff <= 0.0:
        print("Error: --eps-eff must be finite and > 0", file=sys.stderr)
        return 2
    alpha_np_per_m = alpha_db_per_m / 8.685889638065035
    v_p = 299_792_458.0 / math.sqrt(eps_eff)
    lengths_m = delays_s * v_p
    prop_arg = (alpha_np_per_m * lengths_m)[np.newaxis, :] + 1j * omega * delays_s[np.newaxis, :]
    d_vec = np.exp(prop_arg)  # (F, P)
    s_new = (d_vec[:, :, np.newaxis] * sp.s_matrix) * d_vec[:, np.newaxis, :]
    sp_out = SParamData(
        freqs_hz=sp.freqs_hz,
        s_matrix=s_new,
        port_z=sp.port_z,
        source=f"rfauto-helm:{__version__}:deembed:{Path(args.input).name}",
    )
    out_path, ts_meta = _write_touchstone_cli(args.out, sp_out)
    max_sv = float(np.max(np.linalg.svd(s_new, compute_uv=False))) if s_new.size > 0 else 0.0
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "input": str(args.input),
        "out": str(out_path),
        **ts_meta,
        "delay_ps": [float(d * 1e12) for d in delays_s],
        "alpha_db_per_m": alpha_db_per_m,
        "eps_eff": eps_eff,
        "passivity_max_sv": max_sv,
        "zero_silent_passivity_enforcement": True,
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"De-embedded {args.input} -> {out_path} (max_sv={max_sv:.6f})")
    return 0



def _cmd_mcp(args: argparse.Namespace) -> int:
    from rfauto_helm.mcp_server import run_stdio_server

    try:
        run_stdio_server(profile=str(getattr(args, "profile", "full") or "full"))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


