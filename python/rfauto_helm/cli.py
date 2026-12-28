"""Zero-dependency CLI (`rfauto-helm`) with `--json` output and neutral §10 interchange."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm import __version__
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d, build_wr90_waveguide_2p5d
from rfauto_helm.io.neutral_contract import resolve_touchstone_path, write_touchstone
from rfauto_helm.io.text_io import get_peak_rss_mb, read_text_bom_safe
from rfauto_helm.plugin import _probe_backends
from rfauto_helm.report_html import write_sweep_report_html
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.ortho import adaptive_cholesky_qr
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _write_touchstone_cli(
    requested_out: str | Path,
    s_params: Any,
) -> tuple[Path, dict[str, Any]]:
    """Write Touchstone via `resolve_touchstone_path` and report suffix adjustments."""
    n_ports = int(s_params.s_matrix.shape[1]) if s_params.s_matrix.ndim == 3 else 0
    req_path = Path(requested_out)
    resolved = resolve_touchstone_path(req_path, n_ports)
    out_path = write_touchstone(req_path, s_params)
    meta: dict[str, Any] = {}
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
        if p_idx < len(disp_list):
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


def _normalize_version_pep440(raw: str) -> str:
    """Normalize PEP 440 and Cargo SemVer pre-release strings (e.g. 2.0.0-rc.1 -> 2.0.0rc1)."""
    text = raw.strip()
    norm = re.sub(r"-rc\.(\d+)$", r"rc\1", text)
    norm = re.sub(r"-alpha\.(\d+)$", r"a\1", norm)
    norm = re.sub(r"-beta\.(\d+)$", r"b\1", norm)
    return norm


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
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "case": args.case,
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


def _parse_ports_json_bcs(
    ports_cfg: Mapping[str, Any],
) -> tuple[dict[int, Any], dict[int, Any], dict[int, Any]]:
    """Parse materials, boundaries (incl. lumped_rlc_tags/febi_tags/polarity), and terminations."""
    from rfauto_helm.fem.mesh_solver_3d import BoundarySpec, MaterialSpec

    mats: dict[int, MaterialSpec] = {}
    bcs: dict[int, BoundarySpec] = {}
    lumped_terminations: dict[int, Any] = {}
    for tag_str, mdict in ports_cfg.get("materials", {}).items():
        mats[int(tag_str)] = MaterialSpec(
            eps_r=float(mdict.get("eps_r", 1.0)),
            tan_delta=float(mdict.get("tan_delta", 0.0)),
            mu_r=float(mdict.get("mu_r", 1.0)),
        )
    for tag in ports_cfg.get("pec_tags", []):
        bcs[int(tag)] = BoundarySpec(kind="pec")
    for tag in ports_cfg.get("pmc_tags", []):
        bcs[int(tag)] = BoundarySpec(kind="pmc")
    for tag in ports_cfg.get("abc_tags", []):
        bcs[int(tag)] = BoundarySpec(kind="abc")
    for tag in ports_cfg.get("sibc_tags", []):
        bcs[int(tag)] = BoundarySpec(kind="sibc")
    for tag in ports_cfg.get("febi_tags", []):
        bcs[int(tag)] = BoundarySpec(kind="febi")

    def _parse_vec3(raw: Any) -> tuple[float, float, float] | None:
        if raw is not None and len(raw) == 3:
            return (float(raw[0]), float(raw[1]), float(raw[2]))
        return None

    def _parse_line(
        raw: Any,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        if raw is None:
            return None
        if len(raw) == 2 and len(raw[0]) == 3 and len(raw[1]) == 3:
            p0 = (float(raw[0][0]), float(raw[0][1]), float(raw[0][2]))
            p1 = (float(raw[1][0]), float(raw[1][1]), float(raw[1][2]))
            return (p0, p1)
        raise ValueError(f"integration_line must be [[x0,y0,z0],[x1,y1,z1]], got {raw!r}")

    rlc_tags_raw = ports_cfg.get("lumped_rlc_tags", [])
    if isinstance(rlc_tags_raw, Mapping):
        rlc_items = [{"surface_tag": int(k), **dict(v)} for k, v in rlc_tags_raw.items()]
    else:
        rlc_items = list(rlc_tags_raw)
    for r_item in rlc_items:
        stag = int(r_item["surface_tag"])
        bcs[stag] = BoundarySpec(
            kind="lumped_rlc",
            r_ohm=None if r_item.get("r_ohm") is None else float(r_item["r_ohm"]),
            l_h=None if r_item.get("l_h") is None else float(r_item["l_h"]),
            c_f=None if r_item.get("c_f") is None else float(r_item["c_f"]),
            rlc_topology=str(r_item.get("rlc_topology", "parallel")),  # type: ignore[arg-type]
            port_axis_dir=_parse_vec3(r_item.get("port_axis_dir")),
            lumped_width_m=(
                None if r_item.get("lumped_width_m") is None else float(r_item["lumped_width_m"])
            ),
            lumped_height_m=(
                None if r_item.get("lumped_height_m") is None else float(r_item["lumped_height_m"])
            ),
            tunable_group=r_item.get("tunable_group"),
            load_name=r_item.get("load_name"),
        )

    port_items = ports_cfg.get("ports", [])
    if not isinstance(port_items, list):
        raise ValueError("ports.json 'ports' must be a list")
    seen_port_indices: set[int] = set()
    for p_item in port_items:
        stag = int(p_item["surface_tag"])
        pid_raw = int(p_item.get("id", len(seen_port_indices) + 1))
        if pid_raw < 1:
            raise ValueError(f"Port id must be >= 1, got {pid_raw} in ports.json")
        pidx = pid_raw - 1
        if pidx in seen_port_indices:
            raise ValueError(f"Duplicate port id {pid_raw} in ports.json")
        seen_port_indices.add(pidx)
        mode_raw = str(p_item.get("mode", "tem_or_waveport")).lower()
        kind = "lumped_port" if mode_raw == "lumped_port" else "waveport"
        z_ref = float(p_item["z0_ohm"]) if p_item.get("z0_ohm") is not None else None
        bcs[stag] = BoundarySpec(
            kind=kind,  # type: ignore[arg-type]
            port_index=pidx,
            z_ref_ohm=z_ref,
            port_axis_dir=_parse_vec3(p_item.get("port_axis_dir")),
            lumped_width_m=(
                None if p_item.get("lumped_width_m") is None else float(p_item["lumped_width_m"])
            ),
            lumped_height_m=(
                None if p_item.get("lumped_height_m") is None else float(p_item["lumped_height_m"])
            ),
            z0_mode=str(p_item.get("z0_mode", "z_pi")),  # type: ignore[arg-type]
            integration_line=_parse_line(p_item.get("integration_line")),
            polarity_hint=_parse_vec3(p_item.get("polarity_hint")),
        )
        if p_item.get("lumped_rlc") is not None:
            lumped_terminations[pidx] = p_item["lumped_rlc"]
    if isinstance(ports_cfg.get("lumped_rlc"), Mapping):
        for k_pid, term_spec in ports_cfg["lumped_rlc"].items():
            pid_t = int(k_pid)
            if pid_t < 1:
                raise ValueError(f"lumped_rlc port id must be >= 1, got {pid_t}")
            lumped_terminations[pid_t - 1] = term_spec
    return mats, bcs, lumped_terminations


def _cmd_audit_mesh(args: argparse.Namespace) -> int:
    from rfauto_helm.fem.mesh_solver_3d import read_tagged_gmsh_msh
    from rfauto_helm.fem.rf_mesher import audit_tagged_mesh
    from rfauto_helm.solver.memory_estimator import estimate_peak_memory

    try:
        mesh = read_tagged_gmsh_msh(args.mesh)
        mats: dict[int, Any] = {}
        bcs: dict[int, Any] = {}
        if args.ports:
            ports_cfg = json.loads(read_text_bom_safe(args.ports))
            if not isinstance(ports_cfg, dict):
                raise ValueError("ports.json root must be a JSON object")
            mats, bcs, _ = _parse_ports_json_bcs(ports_cfg)
        report = audit_tagged_mesh(
            mesh,
            mats or None,
            bcs or None,
            f_max_hz=float(args.f_max) if args.f_max is not None else None,
        )
        if args.estimate_memory:
            n_tets = int(report.get("n_tets", 0))
            # Approximate p=2 Nedelec DOFs (~6.5x tetrahedra)
            est_dofs = max(1, int(round(6.5 * n_tets)))
            mem = estimate_peak_memory(est_dofs, nnz=est_dofs * 24)
            report["memory_estimate"] = mem.to_dict()
    except Exception as exc:  # noqa: BLE001
        print(f"Error auditing mesh {args.mesh!r}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {"schema_version": "1.0", "ok": True, **report}, allow_nan=False, indent=2
            )
        )
    else:
        print(
            f"Mesh {args.mesh}: {report['n_vertices']} verts, {report['n_tets']} tets, "
            f"{report['n_untagged_exterior_faces']} untagged exterior faces, "
            f"min_dihedral={report['worst_dihedral_deg']:.2f} deg"
        )
        for w in report.get("warnings", []):
            print(f"  WARN: {w}")
    return 0


def _cmd_solve_mesh(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.fem.mesh_solver_3d import (
        build_general_3d_fem_from_tagged_mesh,
        read_tagged_gmsh_msh,
    )
    from rfauto_helm.fem.rf_mesher import audit_external_mesh_and_ports
    from rfauto_helm.fem.smd_schur_cascade import terminate_lumped_ports
    from rfauto_helm.io.rfpack import export_rfpack
    from rfauto_helm.spi import SolveReceipt

    if (
        args.n_freqs < 2
        or not math.isfinite(args.f_start)
        or not math.isfinite(args.f_stop)
        or args.f_stop <= args.f_start
    ):
        print("Error: require --n-freqs >= 2 and finite --f-stop > --f-start", file=sys.stderr)
        return 2
    try:
        mesh = read_tagged_gmsh_msh(args.mesh)
        ports_cfg = json.loads(read_text_bom_safe(args.ports))
        if not isinstance(ports_cfg, dict):
            raise ValueError("ports.json root must be a JSON object")
    except Exception as exc:  # noqa: BLE001
        print(f"Error loading mesh or ports spec: {exc}", file=sys.stderr)
        return 2

    try:
        mats, bcs, lumped_terminations = _parse_ports_json_bcs(ports_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"Error parsing ports.json: {exc}", file=sys.stderr)
        return 2

    f_start = float(args.f_start)
    f_stop = float(args.f_stop)
    mode_freq = 0.5 * (f_start + f_stop)
    t_load_0 = time.perf_counter()
    mesh_audit = audit_external_mesh_and_ports(mesh, mats, bcs, f_max_hz=f_stop)
    sm_backend = str(getattr(args, "backend", "auto") or "auto")
    sm_ooc = bool(getattr(args, "ooc", False))
    if sm_ooc and sm_backend == "auto":
        sm_backend = "mkl_pardiso_64_ooc"
    cfg = SolverConfig(
        backend=sm_backend,  # type: ignore[arg-type]
        anchor_precision=str(getattr(args, "anchor_precision", "auto") or "auto"),  # type: ignore[arg-type]
        ooc_mode=2 if sm_ooc else 0,
        ooc_max_core_mb=int(getattr(args, "ooc_max_core_mb", 2000) or 2000),
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
        deterministic=bool(getattr(args, "deterministic", False)),
    )
    freqs = np.linspace(f_start, f_stop, int(args.n_freqs), dtype=np.float64)
    amr_summary: dict[str, Any] | None = None
    max_ds_arg = getattr(args, "max_delta_s", None)
    if max_ds_arg is not None:
        from rfauto_helm.fem.error_estimator import run_adaptive_max_delta_s_3d

        try:
            amr_res = run_adaptive_max_delta_s_3d(
                mesh,
                mats,
                bcs,
                freqs,
                name=Path(args.mesh).stem,
                max_delta_s=float(max_ds_arg),
                max_passes=int(getattr(args, "max_amr_passes", 4) or 4),
                max_dofs=getattr(args, "max_dofs", None),
                config=cfg,
                source=f"rfauto-helm:{__version__}:solve-mesh:amr:{Path(args.mesh).name}",
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Error running adaptive solve-mesh: {exc}", file=sys.stderr)
            return 2
        sys_em = amr_res.sys_p2
        rec = amr_res.receipt
        acc = amr_res.accounting
        amr_summary = amr_res.to_summary_dict()
        t_load_s = float(max(0.0, (time.perf_counter() - t_load_0) - float(acc.t_total_e2e_s)))
    else:
        try:
            sys_em = build_general_3d_fem_from_tagged_mesh(
                mesh,
                mats,
                bcs,
                name=Path(args.mesh).stem,
                mode_freq_hz=mode_freq,
                port_freq_range_hz=(f_start, f_stop),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Error building 3D FEM system from mesh: {exc}", file=sys.stderr)
            return 2
        t_load_s = time.perf_counter() - t_load_0
        rec, acc = run_frequency_sweep(
            freqs,
            sys_em.assemble,
            sys_em.B,
            port_z=sys_em.port_z_refs,
            config=cfg,
            semi_affine_components=sys_em.semi_affine_components,
            coeff_fn=sys_em.coeff_fn,
            s_postprocess_fn=sys_em.s_postprocess,
            s_error_scale_fn=sys_em.s_error_scale,
            source=f"rfauto-helm:{__version__}:solve-mesh:{Path(args.mesh).name}",
        )

    # Live Bug A fix: recompute passivity, reciprocity, port_z0_ohm after lumped terminations
    if lumped_terminations:
        s_params_out = terminate_lumped_ports(rec.s_params, lumped_terminations)
        s_arr_t = np.asarray(s_params_out.s_matrix, dtype=np.complex128)
        max_sv_t = (
            float(np.max(np.linalg.svd(s_arr_t, compute_uv=False))) if s_arr_t.size > 0 else 0.0
        )
        rec_err_t = (
            float(np.max(np.abs(s_arr_t - np.swapaxes(s_arr_t, 1, 2))))
            if s_arr_t.ndim == 3 and s_arr_t.shape[1] > 1
            else 0.0
        )
        pz_t = [float(np.real(v)) for v in np.atleast_1d(np.asarray(s_params_out.port_z)).ravel()]
        new_conv = dict(rec.convergence)
        cert_t = dict(new_conv.get("accuracy_certificate", {}))
        cert_t["passivity_max_sv_bare"] = cert_t.get("passivity_max_sv")
        cert_t["passivity_max_sv"] = max_sv_t
        cert_t["reciprocity_max_err"] = rec_err_t
        cert_t["port_z0_ohm"] = pz_t
        new_conv["accuracy_certificate"] = cert_t
        rec_out = SolveReceipt(
            engine_identity=rec.engine_identity,
            ir_hash=rec.ir_hash,
            s_params=s_params_out,
            measured_mask=None,
            convergence=new_conv,
            artifacts=dict(rec.artifacts),
            warnings=list(rec.warnings),
        )
    else:
        s_params_out = rec.s_params
        rec_out = rec

    t_io = time.perf_counter()
    out_ts, ts_meta = _write_touchstone_cli(args.out, s_params_out)
    if args.report:
        write_sweep_report_html(
            args.report, rec_out, acc, title=f"rfauto-helm solve-mesh: {Path(args.mesh).name}"
        )
    if args.rfpack:
        export_rfpack(args.rfpack, rec_out, touchstone_path=out_ts)
    acc.t_load_s = float(t_load_s)
    acc.t_io_s += time.perf_counter() - t_io
    acc.peak_rss_mb = max(acc.peak_rss_mb, get_peak_rss_mb())
    acc.finalize_e2e_wall_time(t_cmd_0)
    port_tel = _extract_port_impedance_telemetry(sys_em, ref_freq_hz=mode_freq)
    port_mode_reports = [
        rep.to_dict() for rep in getattr(sys_em, "port_mode_reports", ())
    ]
    if args.manifest:
        mp = Path(args.manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "engine_version": __version__,
                    "mesh": str(args.mesh),
                    "n_tets": int(sys_em.n_tets),
                    "n_free_dofs": int(sys_em.n_free_dofs),
                    "n_ports": int(s_params_out.s_matrix.shape[1]),
                    "n_em_ports": int(sys_em.n_ports),
                    "n_freqs": int(freqs.size),
                    "touchstone_path": str(out_ts),
                    "mesh_audit": mesh_audit,
                    "port_mode_reports": port_mode_reports,
                    "amr": amr_summary,
                    **port_tel,
                    "accounting": acc.to_dict(),
                    "accuracy_certificate": rec_out.convergence.get("accuracy_certificate", {}),
                },
                allow_nan=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    payload = {
        "schema_version": "3.0",
        "ok": True,
        "mesh": str(args.mesh),
        "n_tets": int(sys_em.n_tets),
        "n_free_dofs": int(sys_em.n_free_dofs),
        "n_ports": int(s_params_out.s_matrix.shape[1]),
        "n_em_ports": int(sys_em.n_ports),
        "out": str(out_ts),
        "mesh_audit": mesh_audit,
        "port_mode_reports": port_mode_reports,
        "amr": amr_summary,
        **ts_meta,
        **port_tel,
        "accounting": acc.to_dict(),
        "accuracy_certificate": rec_out.convergence.get("accuracy_certificate", {}),
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"Solved mesh {args.mesh}: {sys_em.n_free_dofs} DOFs -> {out_ts}")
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


def _load_geometry_target(
    archetype: str | None,
    spec_path: str | Mapping[str, Any] | None,
    layout_file: str | None = None,
) -> tuple[str, Any, tuple[float, float], float]:
    """Resolve CLI `(archetype, spec_or_ir, default_freq_range_hz, max_eps_r)`."""
    from rfauto_helm.fem.mesh_gold_ref import design_rect_patch_cavity
    from rfauto_helm.fem.rf_geometry import (
        CoaxOGridSpec,
        DielectricLayerSpec,
        MultilayerMicrostripSpec,
        RectPatchAntennaSpec,
        RectWaveguideIrisSpec,
    )
    from rfauto_helm.io.layout_importers import (
        import_gdsii_to_layout_ir,
        import_ipc2581_to_layout_ir,
        import_kicad_pcb_to_layout_ir,
        import_oasis_to_layout_ir,
        load_any_layout_or_cam_to_ir,
    )
    from rfauto_helm.io.layout_ir import LayoutDesignIR, StackupLayer, TraceRect

    raw_cfg: dict[str, Any] = {}
    if isinstance(spec_path, Mapping):
        raw_cfg = dict(spec_path)
    elif spec_path is not None:
        raw_obj = json.loads(read_text_bom_safe(spec_path))
        if not isinstance(raw_obj, dict):
            raise ValueError("--spec JSON root must be an object")
        raw_cfg = dict(raw_obj)

    if layout_file is not None:
        lp = Path(layout_file)
        if not lp.exists():
            raise FileNotFoundError(f"--layout-file not found: {lp}")
        if raw_cfg.get("layers"):
            try:
                layers = [StackupLayer(**ly) for ly in raw_cfg["layers"]]
            except TypeError as exc:
                raise ValueError(f"Invalid StackupLayer specification in layers: {exc}") from exc
        else:
            layers = [
                StackupLayer("substrate", 0.0, 0.000508, eps_r=3.66, tan_delta=0.0037, tag=2),
                StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
            ]
        top_sub_y = float(layers[0].y_top_m) if layers else 0.000508
        margin_x_m = float(raw_cfg.get("margin_x_m", 0.002))
        suffix = lp.suffix.lower() if lp.is_file() else ""
        if lp.is_dir():
            ir = load_any_layout_or_cam_to_ir(lp, stackup_spec=raw_cfg or None, name=lp.name)
        elif suffix in (".gds", ".gdsii"):
            raw_map = raw_cfg.get("layer_y_map", {"1": top_sub_y})
            int_map = {int(k): float(v) for k, v in raw_map.items()}
            ir = import_gdsii_to_layout_ir(
                lp, int_map, layers, name=lp.stem, margin_x_m=margin_x_m
            )
        elif suffix in (".oas", ".oasis"):
            raw_map = raw_cfg.get("layer_y_map", {"1": top_sub_y})
            int_map = {int(k): float(v) for k, v in raw_map.items()}
            ir = import_oasis_to_layout_ir(
                lp, int_map, layers, name=lp.stem, margin_x_m=margin_x_m
            )
        elif suffix == ".kicad_pcb":
            raw_map_kc = raw_cfg.get("layer_y_map")
            str_map_kc = (
                {str(k): float(v) for k, v in raw_map_kc.items()}
                if isinstance(raw_map_kc, dict)
                else None
            )
            ir = import_kicad_pcb_to_layout_ir(
                lp,
                str_map_kc,
                layers if raw_cfg.get("layers") else None,
                name=lp.stem,
                margin_x_m=margin_x_m,
                clean_boolean=True,
            )
        elif suffix in (".xml", ".cvg", ".ipc2581"):
            raw_map_ipc = raw_cfg.get("layer_y_map")
            str_map_ipc = (
                {str(k): float(v) for k, v in raw_map_ipc.items()}
                if isinstance(raw_map_ipc, dict)
                else None
            )
            ir = import_ipc2581_to_layout_ir(
                lp,
                layer_y_map=str_map_ipc,
                layers=layers if raw_cfg.get("layers") else None,
                name=lp.stem,
                margin_x_m=margin_x_m,
                clean_boolean=True,
            )
        else:
            ir = load_any_layout_or_cam_to_ir(lp, stackup_spec=raw_cfg or None, name=lp.stem)
        max_er = max((float(ly.eps_r) for ly in ir.layers), default=1.0)
        return "layout_ir", ir, (2.0e9, 8.0e9), max_er

    arch = archetype or str(raw_cfg.get("archetype", ""))
    if not arch and "layers" in raw_cfg and "x_span_m" in raw_cfg:
        arch = "layout_ir"
    if not arch:
        arch = "rect_waveguide_iris"

    clean_cfg = {
        k: v
        for k, v in raw_cfg.items()
        if k not in ("archetype", "resolved_feed_x_m", "analytic_z0_ohm")
    }

    if arch == "rect_waveguide_iris":
        if "iris_positions_z_m" in clean_cfg and isinstance(clean_cfg["iris_positions_z_m"], list):
            clean_cfg["iris_positions_z_m"] = tuple(
                float(z) for z in clean_cfg["iris_positions_z_m"]
            )
        try:
            sp_wg = RectWaveguideIrisSpec(**clean_cfg)
        except TypeError as exc:
            raise ValueError(f"Invalid rect_waveguide_iris spec field(s): {exc}") from exc
        return arch, sp_wg, (8.2e9, 12.4e9), float(sp_wg.eps_r)

    if arch == "multilayer_microstrip":
        if "extra_sub_layers" in clean_cfg and isinstance(clean_cfg["extra_sub_layers"], list):
            try:
                clean_cfg["extra_sub_layers"] = tuple(
                    DielectricLayerSpec(**d) for d in clean_cfg["extra_sub_layers"]
                )
            except TypeError as exc:
                raise ValueError(
                    f"Invalid extra_sub_layers field(s) in multilayer_microstrip spec: {exc}"
                ) from exc
        try:
            sp_ms = MultilayerMicrostripSpec(**clean_cfg)
        except TypeError as exc:
            raise ValueError(f"Invalid multilayer_microstrip spec field(s): {exc}") from exc
        max_er = max([sp_ms.eps_r_sub] + [ly.eps_r for ly in sp_ms.extra_sub_layers])
        return arch, sp_ms, (2.0e9, 8.0e9), float(max_er)

    if arch == "coax_ogrid":
        try:
            sp_cx = CoaxOGridSpec(**clean_cfg)
        except TypeError as exc:
            raise ValueError(f"Invalid coax_ogrid spec field(s): {exc}") from exc
        return arch, sp_cx, (5.0e9, 15.0e9), float(sp_cx.eps_r)

    if arch in ("patch_antenna", "rect_patch_antenna"):
        if not clean_cfg:
            des = design_rect_patch_cavity(
                10.0e9, eps_r=3.48, sub_height_m=0.000762, z_target_ohm=50.0
            )
            sp_pa = RectPatchAntennaSpec(
                patch_length_m=des.patch_length_m,
                patch_width_m=des.patch_width_m,
                sub_h_m=0.000762,
                eps_r=3.48,
                tan_delta=0.0037,
                sub_margin_m=0.0040,
                air_margin_xy_m=0.0080,
                air_top_m=0.0095,
                air_bot_m=0.0040,
                feed_inset_from_edge_m=0.28 * des.patch_length_m,
                feed_width_m=0.0008,
            )
        else:
            pa_cfg = dict(clean_cfg)
            if "feed_x_m" in pa_cfg:
                feed_x_val = float(pa_cfg.pop("feed_x_m"))
                if (
                    "feed_inset_from_edge_m" not in pa_cfg
                    or pa_cfg["feed_inset_from_edge_m"] is None
                ):
                    patch_l_val = float(
                        pa_cfg.get("patch_length_m", 0.00781)
                    )
                    pa_cfg["feed_inset_from_edge_m"] = 0.5 * patch_l_val + feed_x_val
            if "z0_ohm" in pa_cfg:
                z0_val = float(pa_cfg.pop("z0_ohm"))
                if "z_ref_ohm" not in pa_cfg or pa_cfg["z_ref_ohm"] is None:
                    pa_cfg["z_ref_ohm"] = z0_val
            try:
                sp_pa = RectPatchAntennaSpec(**pa_cfg)
            except TypeError as exc:
                raise ValueError(f"Invalid patch_antenna spec field(s): {exc}") from exc
        return "patch_antenna", sp_pa, (8.8e9, 10.8e9), float(sp_pa.eps_r)

    if arch == "layout_ir":
        if raw_cfg:
            ir_clean = {
                k: raw_cfg[k]
                for k in (
                    "name",
                    "x_span_m",
                    "z_span_m",
                    "layers",
                    "traces",
                    "vias",
                    "trace_polys",
                    "antipads",
                    "keepouts",
                    "dielectric_cutouts",
                    "lumped_elements",
                    "ports",
                    "trace_segments",
                    "component_pads",
                    "source_meta",
                    "enclosure_kind",
                )
                if k in raw_cfg
            }
            try:
                ir = LayoutDesignIR.from_json(json.dumps(ir_clean))
            except (TypeError, KeyError) as exc:
                raise ValueError(f"Invalid layout_ir spec field(s): {exc}") from exc
        else:
            ir = LayoutDesignIR(
                name="default_microstrip_ir",
                x_span_m=0.008,
                z_span_m=0.012,
                layers=[
                    StackupLayer("substrate", 0.0, 0.000508, eps_r=3.66, tan_delta=0.0037, tag=2),
                    StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
                ],
                traces=[TraceRect("line", 0.00345, 0.00455, 0.0, 0.012, 0.000508)],
            )
        max_er = max((float(ly.eps_r) for ly in ir.layers), default=1.0)
        return arch, ir, (2.0e9, 8.0e9), max_er

    raise ValueError(
        f"Unsupported archetype {arch!r}; expected one of "
        "rect_waveguide_iris, multilayer_microstrip, coax_ogrid, patch_antenna, layout_ir"
    )


def _execute_mesh_gen(
    *,
    archetype: str | None = None,
    spec: str | Mapping[str, Any] | None = None,
    layout_file: str | None = None,
    f_max_hz: float | None = None,
    copper_thickness_um: float = 17.0,
    use_voronoi_lfs: bool = False,
    curved_p2: bool = False,
    out_msh: str | None = None,
    out_quality_json: str | None = None,
    out_spec_json: str | None = None,
) -> dict[str, Any]:
    """Generate & audit a clean-room 3D RF tetrahedral mesh (shared by CLI & MCP)."""
    from rfauto_helm.fem.rf_mesher import (
        audit_tet_mesh_quality,
        mesh_coax_ogrid,
        mesh_multilayer_microstrip,
        mesh_rect_patch_antenna,
        mesh_rect_waveguide_iris,
        write_tagged_gmsh_msh,
    )
    from rfauto_helm.io.layout_ir import LayoutDesignIR, extrude_layout_ir_to_3d_tagged_mesh

    cu_um = float(copper_thickness_um)
    if not math.isfinite(cu_um) or cu_um < 0.0:
        raise ValueError(
            f"copper_thickness_um must be finite and >= 0, got {copper_thickness_um!r}"
        )
    arch, target, def_range, max_er = _load_geometry_target(archetype, spec, layout_file)
    f_max = float(f_max_hz) if f_max_hz is not None else float(def_range[1])
    if not math.isfinite(f_max) or f_max <= 0.0:
        raise ValueError("f_max_hz must be finite and positive")

    if arch == "rect_waveguide_iris":
        mesh, _, _ = mesh_rect_waveguide_iris(target)
    elif arch == "multilayer_microstrip":
        mesh, _, _ = mesh_multilayer_microstrip(target)
    elif arch == "coax_ogrid":
        mesh, _, _ = mesh_coax_ogrid(target)
    elif arch == "patch_antenna":
        mesh, _, _ = mesh_rect_patch_antenna(target)
    else:
        assert isinstance(target, LayoutDesignIR)
        mesh = extrude_layout_ir_to_3d_tagged_mesh(
            target,
            copper_thickness_um=float(copper_thickness_um),
            use_voronoi_lfs=bool(use_voronoi_lfs),
        )

    curved_stats: dict[str, Any] | None = None
    if curved_p2:
        from rfauto_helm.fem.curved_tet_p2 import (
            AnalyticCylinderSpec,
            curve_p2_mesh_analytic_cylinders,
        )

        cyls_mg: list[AnalyticCylinderSpec] = []
        if arch == "coax_ogrid":
            cyls_mg = [
                AnalyticCylinderSpec(
                    center=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                    radius_m=float(target.r_inner_m),
                    axial_min=0.0,
                    axial_max=float(target.length_m),
                    surface_tags=(13,),
                    name="coax_inner",
                ),
                AnalyticCylinderSpec(
                    center=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                    radius_m=float(target.r_outer_m),
                    axial_min=0.0,
                    axial_max=float(target.length_m),
                    surface_tags=(10,),
                    name="coax_outer",
                ),
            ]
        elif arch == "layout_ir" and getattr(target, "vias", None):
            cyls_mg = [
                AnalyticCylinderSpec(
                    center=(float(v.x_m), 0.0, float(v.z_m)),
                    axis=(0.0, 1.0, 0.0),
                    radius_m=float(v.radius_m),
                    axial_min=float(v.y_bot_m),
                    axial_max=float(v.y_top_m),
                    surface_tags=(15,),
                    name=str(v.name),
                )
                for v in target.vias
                if float(v.radius_m) > 0.0
            ]
        if cyls_mg:
            curved_stats = curve_p2_mesh_analytic_cylinders(mesh, cyls_mg, min_det_ratio=0.25)

    qa = audit_tet_mesh_quality(mesh, f_max_hz=f_max, max_eps_r=max_er)
    geom_spec = mesh.get("geometry_spec", {})
    voronoi_lfs_meta: dict[str, Any] | None = None
    if isinstance(mesh.get("cdt_stats"), dict) and "voronoi_lfs" in mesh["cdt_stats"]:
        voronoi_lfs_meta = dict(mesh["cdt_stats"]["voronoi_lfs"])

    out_msh_str: str | None = None
    if out_msh:
        out_msh_str = str(write_tagged_gmsh_msh(mesh, out_msh))
    if out_quality_json:
        qp = Path(out_quality_json)
        qp.parent.mkdir(parents=True, exist_ok=True)
        qp.write_text(json.dumps(qa, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if out_spec_json:
        sp = Path(out_spec_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(geom_spec, allow_nan=False, indent=2) + "\n", encoding="utf-8")

    return {
        "schema_version": "3.0",
        "ok": bool(qa.get("passed", False)),
        "engine_version": __version__,
        "archetype": arch,
        "n_vertices": int(mesh["vertices"].shape[0]),
        "n_tets": int(mesh["tets"].shape[0]),
        "n_tris": int(mesh["tris"].shape[0]),
        "out_msh": out_msh_str,
        "mesh_quality": qa,
        "geometry_spec": geom_spec,
        "voronoi_lfs": voronoi_lfs_meta,
        "curved_p2": curved_stats,
    }


def _cmd_mesh_gen(args: argparse.Namespace) -> int:
    try:
        payload = _execute_mesh_gen(
            archetype=args.archetype,
            spec=args.spec,
            layout_file=getattr(args, "layout_file", None),
            f_max_hz=args.f_max,
            copper_thickness_um=float(args.copper_thickness_um),
            use_voronoi_lfs=bool(getattr(args, "use_voronoi_lfs", False)),
            curved_p2=bool(getattr(args, "curved_p2", False)),
            out_msh=args.out,
            out_quality_json=args.quality_out,
            out_spec_json=args.spec_out,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error generating RF mesh: {exc}", file=sys.stderr)
        return 2

    ok = bool(payload["ok"])
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"Generated {payload['archetype']}: {payload['n_vertices']} verts, "
            f"{payload['n_tets']} tets, {payload['n_tris']} tris | passed={ok}"
        )
    return 0 if ok else 1


def _execute_solve_geom(
    *,
    archetype: str | None = None,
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
    curved_p2: bool = False,
    cma_modes: int = 0,
    cma_out: str | None = None,
    cma_tags: Sequence[int] | None = None,
    renorm_ohm: float | str | None = None,
    compute_adjoint: bool = False,
    compute_farfield: bool = False,
    deterministic: bool = False,
    backend: str = "auto",
    anchor_precision: str = "auto",
    ooc: bool = False,
    ooc_max_core_mb: int = 2000,
    out_touchstone: str | None = None,
    out_farfield: str | None = None,
    out_gradients: str | None = None,
    out_report_html: str | None = None,
    out_manifest: str | None = None,
    out_rfpack: str | None = None,
) -> dict[str, Any]:
    """Run autonomous 3D RF geometry -> mesh -> p=2 sweep -> S-params (shared by CLI & MCP)."""
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
    from rfauto_helm.fem.harmonic_ale import (
        HarmonicALEMorpher,
        ParametricMorphSession,
        resolve_3d_adjoint_modes,
    )
    from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality, build_rf_system_from_spec
    from rfauto_helm.io.layout_ir import LayoutDesignIR, build_layout_3d_system
    from rfauto_helm.io.rfpack import export_gradients_json, export_rfpack
    from rfauto_helm.radiation.cma_rwg import (
        extract_cma_conductor_surface_from_mesh,
        run_rwg_cma_sweep,
    )
    from rfauto_helm.radiation.huygens_ntff_3d import MU0 as _FF_MU0
    from rfauto_helm.radiation.huygens_ntff_3d import (
        compute_antenna_farfield_metrics,
        extract_huygens_currents_p2,
        rotate_y_up_to_z_up,
    )
    from rfauto_helm.spi import SolveReceipt

    cu_um = float(copper_thickness_um)
    if not math.isfinite(cu_um) or cu_um < 0.0:
        raise ValueError(
            f"copper_thickness_um must be finite and >= 0, got {copper_thickness_um!r}"
        )
    if out_gradients and not compute_adjoint:
        raise ValueError("--gradients-out requires --adjoint")
    if archetype == "floquet_unit_cell" or (
        isinstance(spec, Mapping) and spec.get("archetype") == "floquet_unit_cell"
    ):
        from rfauto_helm.fem.operators.floquet import (
            BlochFloquetUnitCellSpec,
            solve_bloch_floquet_unit_cell,
        )

        raw_sp: dict[str, Any] = {}
        if isinstance(spec, Mapping):
            raw_sp = dict(spec)
        elif spec:
            from rfauto_helm.io.text_io import read_text_bom_safe

            raw_sp = json.loads(read_text_bom_safe(Path(spec)))
        f_lo = (
            float(f_start_hz)
            if f_start_hz is not None
            else float(raw_sp.get("f_start_hz", 8.0e9))
        )
        f_hi = (
            float(f_stop_hz)
            if f_stop_hz is not None
            else float(raw_sp.get("f_stop_hz", 12.0e9))
        )
        freqs_fl = np.linspace(f_lo, f_hi, max(2, int(n_freqs)), dtype=np.float64)
        fl_spec = BlochFloquetUnitCellSpec(
            dx_m=float(raw_sp.get("dx_m", 0.015)),
            dz_m=float(raw_sp.get("dz_m", 0.015)),
            length_y_m=float(raw_sp.get("length_y_m", 0.010)),
            nx=int(raw_sp.get("nx", 2)),
            ny=int(raw_sp.get("ny", 6)),
            nz=int(raw_sp.get("nz", 2)),
            sub_thickness_m=float(raw_sp.get("sub_thickness_m", 0.0)),
            sub_eps_r=float(raw_sp.get("sub_eps_r", 1.0)),
            sub_tan_delta=float(raw_sp.get("sub_tan_delta", 0.0)),
            grounded_slab=bool(raw_sp.get("grounded_slab", False)),
            patch_wx_m=float(raw_sp.get("patch_wx_m", 0.0)),
            patch_wz_m=float(raw_sp.get("patch_wz_m", 0.0)),
            patch_rects_xz=tuple(
                (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                for r in raw_sp.get("patch_rects_xz", ())
            ),
            n_harmonics_x=int(raw_sp.get("n_harmonics_x", 1)),
            n_harmonics_z=int(raw_sp.get("n_harmonics_z", 1)),
            name=str(raw_sp.get("name", "floquet_unit_cell")),
        )
        fl_res = solve_bloch_floquet_unit_cell(
            fl_spec,
            freqs_fl,
            theta_deg=float(raw_sp.get("theta_deg", 0.0)),
            phi_deg=float(raw_sp.get("phi_deg", 0.0)),
            detect_scan_blindness=bool(raw_sp.get("detect_scan_blindness", False)),
        )
        out_fl_str: str | None = None
        pos_json_str: str | None = None
        if out_touchstone:
            from rfauto_helm.spi import SParamData

            n_p = int(fl_res["s_matrices"].shape[1])
            sp_fl = SParamData(
                freqs_hz=freqs_fl,
                s_matrix=fl_res["s_matrices"],
                port_z=np.full(n_p, 376.730_313_668, dtype=np.float64),
                source=f"rfauto-helm:{__version__}:floquet_unit_cell",
            )
            out_p, _ = _write_touchstone_cli(out_touchstone, sp_fl)
            out_fl_str = str(out_p)
            pos_p = out_p.with_name(f"{out_p.stem}_positions.json")
            pos_p.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "element_positions_m": fl_res["element_positions_m"],
                        "dx_m": fl_spec.dx_m,
                        "dz_m": fl_spec.dz_m,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            pos_json_str = str(pos_p)
        t_tot = float(time.perf_counter() - t_cmd_0)
        return {
            "schema_version": "1.0",
            "archetype": "floquet_unit_cell",
            "n_free_dofs": int(fl_res["n_dofs_reduced"]),
            "n_dofs_full": int(fl_res["n_dofs_full"]),
            "n_freqs": int(freqs_fl.size),
            "theta_deg": float(fl_res["theta_deg"]),
            "phi_deg": float(fl_res["phi_deg"]),
            "grating_lobe_present": bool(fl_res["grating_lobe_present"]),
            "is_complex_symmetric": bool(fl_res["is_complex_symmetric"]),
            "used_transposed_adjoint_guard": bool(fl_res["used_transposed_adjoint_guard"]),
            "r_te_mag_db": [
                float(20.0 * math.log10(max(abs(v), 1.0e-12))) for v in fl_res["r_te"]
            ],
            "r_tm_mag_db": [
                float(20.0 * math.log10(max(abs(v), 1.0e-12))) for v in fl_res["r_tm"]
            ],
            "out": out_fl_str,
            "positions_json": pos_json_str,
            "t_total_e2e_s": t_tot,
        }
    arch, target, def_range, max_er = _load_geometry_target(archetype, spec, layout_file)
    eff_renorm = _parse_renorm_ohm(renorm_ohm)
    if eff_renorm is not None:
        if arch in ("multilayer_microstrip", "coax_ogrid"):
            target.z_ref_ohm = None if eff_renorm == "modal" else float(eff_renorm)
        elif arch == "patch_antenna":
            if eff_renorm == "modal":
                raise ValueError(
                    "--renorm-ohm modal is not applicable to lumped-port patch_antenna"
                )
            target.z_ref_ohm = float(eff_renorm)
    f_start = float(f_start_hz) if f_start_hz is not None else float(def_range[0])
    f_stop = float(f_stop_hz) if f_stop_hz is not None else float(def_range[1])
    n_f = int(n_freqs)
    if n_f < 2 or not math.isfinite(f_start) or not math.isfinite(f_stop) or f_stop <= f_start:
        raise ValueError("Require n_freqs >= 2 and finite f_stop_hz > f_start_hz")

    want_ff = bool(compute_farfield) or bool(out_farfield)
    mode_freq = 0.5 * (f_start + f_stop)
    freqs = np.linspace(f_start, f_stop, n_f, dtype=np.float64)
    sg_backend = str(backend or "auto")
    if ooc and sg_backend == "auto":
        sg_backend = "mkl_pardiso_64_ooc"
    cfg = SolverConfig(
        backend=sg_backend,  # type: ignore[arg-type]
        anchor_precision=str(anchor_precision or "auto"),  # type: ignore[arg-type]
        ooc_mode=2 if ooc else 0,
        ooc_max_core_mb=int(ooc_max_core_mb or 2000),
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
        deterministic=bool(deterministic),
    )
    cascadic_summary: dict[str, Any] | None = None
    amr_summary: dict[str, Any] | None = None
    captured_fields: dict[str, np.ndarray] = {}
    t_load_0 = time.perf_counter()

    if cascadic_dwr or max_delta_s is not None:
        from rfauto_helm.fem.error_estimator import (
            run_adaptive_max_delta_s_3d,
            run_cascadic_p1_to_p2_dwr,
        )
        from rfauto_helm.fem.mesh_solver_3d import BoundarySpec, MaterialSpec
        from rfauto_helm.fem.rf_mesher import (
            mesh_coax_ogrid,
            mesh_multilayer_microstrip,
            mesh_rect_patch_antenna,
            mesh_rect_waveguide_iris,
        )
        from rfauto_helm.io.layout_ir import (
            _resolve_3d_port_axis,
            extrude_layout_ir_to_3d_tagged_mesh,
        )

        if arch == "rect_waveguide_iris":
            mesh_c, mats_c, bcs_c = mesh_rect_waveguide_iris(target)
        elif arch == "multilayer_microstrip":
            mesh_c, mats_c, bcs_c = mesh_multilayer_microstrip(target)
        elif arch == "coax_ogrid":
            mesh_c, mats_c, bcs_c = mesh_coax_ogrid(target)
        elif arch == "patch_antenna":
            if getattr(target, "enclosure_kind", None) == "febi":
                raise ValueError(
                    "cascadic_dwr is not supported with enclosure_kind='febi'; "
                    "disable --cascadic-dwr or use enclosure_kind='abc'|'upml'|'cavity'."
                )
            mesh_c, mats_c, bcs_c = mesh_rect_patch_antenna(target)
        else:
            assert isinstance(target, LayoutDesignIR)
            if len(target.ports) != 2 or _resolve_3d_port_axis(target) is None:
                raise ValueError(
                    f"--cascadic-dwr requires a 2-port waveport layout_ir "
                    f"(got {len(target.ports)} ports); run without --cascadic-dwr "
                    f"or use solve-board --layout-file."
                )
            mesh_c = extrude_layout_ir_to_3d_tagged_mesh(
                target,
                copper_thickness_um=float(copper_thickness_um),
                use_voronoi_lfs=bool(use_voronoi_lfs),
            )
            mats_c = {
                int(ly.tag): MaterialSpec(eps_r=float(ly.eps_r), tan_delta=float(ly.tan_delta))
                for ly in target.layers
            }
            z_p0: float | None = None
            z_p1: float | None = None
            if eff_renorm == "modal":
                z_p0 = z_p1 = None
            elif eff_renorm is not None:
                z_p0 = z_p1 = float(eff_renorm)
            elif len(target.ports) == 2:
                z0_a = float(target.ports[0].z0_ohm)
                z0_b = float(target.ports[1].z0_ohm)
                z_p0 = z0_a if math.isfinite(z0_a) and z0_a > 0.0 else None
                z_p1 = z0_b if math.isfinite(z0_b) and z0_b > 0.0 else None
            bcs_c = {
                10: BoundarySpec(kind="pec"),
                11: BoundarySpec(
                    kind="waveport", port_index=0, z_ref_ohm=z_p0, port_axis_dir=(0.0, 1.0, 0.0)
                ),
                12: BoundarySpec(
                    kind="waveport", port_index=1, z_ref_ohm=z_p1, port_axis_dir=(0.0, 1.0, 0.0)
                ),
                13: BoundarySpec(kind="pec"),
            }
            if bool(np.any(np.asarray(mesh_c["tri_tags"], dtype=np.int64) == 15)):
                bcs_c[15] = BoundarySpec(kind="pec")
        if max_delta_s is not None:
            amr_res = run_adaptive_max_delta_s_3d(
                mesh_c,
                mats_c,
                bcs_c,
                freqs,
                name=arch,
                max_delta_s=float(max_delta_s),
                max_passes=int(max_amr_passes),
                adapt_freq_hz=mode_freq,
                config=cfg,
                source=f"rfauto-helm:{__version__}:solve-geom:amr:{arch}",
            )
            t_load_s = time.perf_counter() - t_load_0
            sys_em = amr_res.sys_p2
            mesh = amr_res.mesh_refined
            rec = amr_res.receipt
            acc = amr_res.accounting
            acc.t_load_s = float(max(0.0, t_load_s - float(acc.t_total_e2e_s)))
            amr_summary = amr_res.to_summary_dict()
        else:
            dwr_res = run_cascadic_p1_to_p2_dwr(
                mesh_c,
                mats_c,
                bcs_c,
                freqs,
                name=arch,
                screen_freq_hz=mode_freq,
                config=cfg,
                source=f"rfauto-helm:{__version__}:solve-geom:cascadic_dwr:{arch}",
            )
            t_load_s = time.perf_counter() - t_load_0
            sys_em = dwr_res.sys_p2
            mesh = dwr_res.mesh_refined
            rec = dwr_res.receipt
            acc = dwr_res.accounting
            acc.t_load_s = float(max(0.0, t_load_s - float(acc.t_total_e2e_s)))
            cascadic_summary = dwr_res.to_summary_dict()
    else:
        if arch == "layout_ir":
            assert isinstance(target, LayoutDesignIR)
            sys_em, mesh = build_layout_3d_system(
                target,
                copper_thickness_um=float(copper_thickness_um),
                mode_freq_hz=mode_freq,
                port_freq_range_hz=(f_start, f_stop),
                z_ref_ohm=eff_renorm,
                use_voronoi_lfs=bool(use_voronoi_lfs),
                hybrid_hp=bool(hybrid_hp),
                curved_p2=bool(curved_p2),
            )
        else:
            sys_em, mesh = build_rf_system_from_spec(
                target,
                mode_freq_hz=mode_freq,
                port_freq_range_hz=(f_start, f_stop),
                curved_p2=bool(curved_p2),
            )
        t_load_s = time.perf_counter() - t_load_0
        if getattr(sys_em, "has_febi", False):
            from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

            rec, acc = run_unified_frequency_sweep(
                "febi",
                freqs,
                sys_em,
                config=cfg,
                source=f"rfauto-helm:{__version__}:solve-geom:{arch}",
            )
        else:
            sym_invs = sys_em.detect_symmetry_involutions()
            can_release_unfolded = bool(sym_invs) and not bool(compute_adjoint)

            def _release_unfolded() -> None:
                sym_invs.clear()
                sys_em.release_unfolded_volume_matrices()

            rec, acc = run_frequency_sweep(
                freqs,
                sys_em.assemble,
                sys_em.B,
                port_z=sys_em.port_z_refs,
                config=cfg,
                semi_affine_components=sys_em.semi_affine_components,
                coeff_fn=sys_em.coeff_fn,
                general_symmetry_involutions=sym_invs or None,
                s_postprocess_fn=sys_em.s_postprocess,
                s_error_scale_fn=sys_em.s_error_scale,
                source=f"rfauto-helm:{__version__}:solve-geom:{arch}",
                capture_fields=want_ff,
                captured_fields_out=captured_fields if want_ff else None,
                involutions_preverified=True,
                on_parity_subspaces_ready=_release_unfolded if can_release_unfolded else None,
            )
        acc.t_load_s = float(t_load_s)

    qa = audit_tet_mesh_quality(mesh, f_max_hz=f_stop, max_eps_r=max_er)
    geom_spec = dict(mesh.get("geometry_spec", {}))

    new_conv = dict(rec.convergence)
    new_artifacts = dict(rec.artifacts)
    new_conv["mesh_quality"] = qa
    if cascadic_summary is not None:
        new_conv["cascadic_dwr"] = cascadic_summary
    if amr_summary is not None:
        new_conv["adaptive_amr"] = amr_summary
    hybrid_stats = mesh.get("hybrid_hp_stats")
    if hybrid_stats is not None:
        new_conv["hybrid_hp"] = hybrid_stats
    curved_stats_sg = mesh.get("curved_p2_stats")
    if curved_stats_sg is not None:
        new_conv["curved_p2"] = curved_stats_sg

    cma_res: dict[str, Any] | None = None
    if int(cma_modes) > 0:
        cma_v, cma_t, cma_surf_meta = extract_cma_conductor_surface_from_mesh(
            mesh, surface_tags=cma_tags
        )
        cma_res = run_rwg_cma_sweep(
            cma_v, cma_t, freqs, n_modes=int(cma_modes), compute_farfield=True
        )
        cma_res["surface_selection"] = cma_surf_meta
        new_artifacts["cma_report"] = cma_res
        new_conv["cma"] = {
            "n_modes": int(cma_res["n_modes"]),
            "resonant_freq_hz": cma_res["resonant_freq_hz"],
            "power_orthogonality_max_err": float(cma_res["power_orthogonality_max_err"]),
            "farfield_orthogonality_max_err": float(cma_res["farfield_orthogonality_max_err"]),
        }
        if cma_out:
            cma_p = Path(cma_out)
            cma_p.parent.mkdir(parents=True, exist_ok=True)
            cma_p.write_text(
                json.dumps(cma_res, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )

    adj_summary: dict[str, Any] | None = None
    if compute_adjoint:
        t_adj_0 = time.perf_counter()
        verts = sys_em.vertices
        tets = sys_em.tets
        spec_adj_modes: Any = None
        spec_obj_grad: str = "s11_l2"
        spec_max_eval_f: int = 5
        if isinstance(spec, Mapping):
            spec_adj_modes = spec.get("adjoint_modes")
            if spec.get("objective_grad_s"):
                spec_obj_grad = str(spec["objective_grad_s"])
            if spec.get("adjoint_max_eval_freqs"):
                spec_max_eval_f = max(1, int(spec["adjoint_max_eval_freqs"]))
        if arch == "patch_antenna" and not spec_adj_modes:
            rigid_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [10, 11, 14])
            L_p = float(target.patch_length_m)
            W_p = float(target.patch_width_m)
            h_p = float(target.sub_h_m)
            tol_p = 1e-6
            driven_mask = (
                (np.abs(verts[:, 0] - 0.5 * L_p) <= tol_p)
                & (verts[:, 1] >= -0.5 * W_p - tol_p)
                & (verts[:, 1] <= 0.5 * W_p + tol_p)
                & (np.abs(verts[:, 2] - h_p) <= tol_p)
                & (~rigid_mask)
            )
            resolved_adj = [
                (
                    "patch_dL",
                    driven_mask,
                    np.array([1.0, 0.0, 0.0], dtype=np.float64),
                    np.zeros(verts.shape[0], dtype=bool),
                )
            ] if bool(np.any(driven_mask)) else []
        else:
            rigid_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [10, 11, 12, 14])
            resolved_adj = resolve_3d_adjoint_modes(
                target, mesh, verts, rigid_mask, mode_specs=spec_adj_modes
            )

        if resolved_adj:
            morpher = HarmonicALEMorpher(verts, tets, rigid_mask=rigid_mask, min_det_ratio=0.25)
            reg_adj_names: list[str] = []
            for m_nm, d_mk, d_vc, e_lk in resolved_adj:
                morpher.add_mode(
                    m_nm,
                    d_mk,
                    d_vc,
                    extra_rigid_mask=e_lk if bool(np.any(e_lk)) else None,
                    strict_rigid=False,
                )
                reg_adj_names.append(m_nm)
            idx_adj = (
                np.arange(n_f, dtype=np.int64)
                if n_f <= spec_max_eval_f
                else np.linspace(0, n_f - 1, spec_max_eval_f, dtype=np.int64)
            )
            f_adj = freqs[idx_adj]
            with ParametricMorphSession(sys_em, morpher, backend="faer_sparse") as sess:
                ev = sess.evaluate(
                    f_adj,
                    {mn: 0.0 for mn in reg_adj_names},
                    compute_gradients=True,
                    objective_grad_s=spec_obj_grad,
                )
            dS_full: dict[str, np.ndarray] = {}
            for pname, arr_sub in ev.dS_dtheta.items():
                if f_adj.size == n_f:
                    dS_full[pname] = arr_sub
                else:
                    full_a = np.zeros((n_f, sys_em.n_ports, sys_em.n_ports), dtype=np.complex128)
                    for p_i in range(sys_em.n_ports):
                        for p_j in range(sys_em.n_ports):
                            full_a[:, p_i, p_j] = np.interp(
                                freqs, f_adj, arr_sub[:, p_i, p_j].real
                            ) + 1j * np.interp(freqs, f_adj, arr_sub[:, p_i, p_j].imag)
                    dS_full[pname] = full_a
            new_artifacts["gradients"] = ev.scalar_grads
            new_artifacts["adjoint_dS_dp"] = dS_full
            adj_summary = {
                "mode": "harmonic_ale_exact_p2_adjoint",
                "params": reg_adj_names,
                "scalar_grads": ev.scalar_grads,
                "objective_grad_s": spec_obj_grad,
                "symbolic_reuses": int(ev.accounting.get("symbolic_reuses", 0)),
                "n_eval_freqs": int(f_adj.size),
            }
            new_conv["adjoint"] = adj_summary
        acc.t_adjoint_s += time.perf_counter() - t_adj_0

    rec_final = SolveReceipt(
        engine_identity=rec.engine_identity,
        ir_hash=rec.ir_hash,
        s_params=rec.s_params,
        measured_mask=rec.measured_mask,
        convergence=new_conv,
        artifacts=new_artifacts,
        warnings=rec.warnings,
    )

    ff_payload: dict[str, Any] | None = None
    if want_ff:
        t_ff_0 = time.perf_counter()
        h_tris = mesh.get("huygens_tris")
        if h_tris is None or int(np.asarray(h_tris).shape[0]) == 0:
            raise ValueError(
                f"--farfield requires an open Huygens box surface (not present on {arch!r})"
            )
        s11 = rec_final.s_params.s_matrix[:, 0, 0]
        idx_res = int(np.argmin(np.abs(s11)))
        f_res = float(freqs[idx_res])
        if "fields" in captured_fields:
            x_free = np.asarray(captured_fields["fields"][idx_res, :, 0], dtype=np.complex128)
        elif getattr(sys_em, "has_febi", False):
            x_sol_fb, _, _ = sys_em.solve_febi_at_freq(f_res)
            x_free = np.asarray(x_sol_fb[:, 0], dtype=np.complex128)
        else:
            bk = FaerSparseBackend()
            bk.factorize(sys_em.assemble(f_res), is_complex_symmetric=True, precision="complex128")
            x_free = np.asarray(bk.solve(sys_em.B[:, 0]), dtype=np.complex128)
            bk.close()
        sol_full = sys_em.expand_full_field(x_free)
        pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
            sys_em.vertices,
            sys_em.tets,
            sys_em.elem_dofs,
            sys_em.elem_signs,
            sys_em.inv_mu_diag,
            sol_full,
            np.asarray(h_tris, dtype=np.int64),
            f_res,
            quadrature_order=7,
            outward_center=mesh.get("huygens_box_center"),
        )
        if mesh.get("huygens_up_axis") == "y":
            pos, nrm, e_t, h_t = rotate_y_up_to_z_up(pos, nrm, e_t, h_t)
        omega_res = 2.0 * math.pi * f_res
        k0_res = omega_res / 299792458.0
        a_port_x = np.zeros_like(x_free)
        if getattr(sys_em, "_has_lumped_ports", False) and sys_em.M_ports is not None:
            a_port_x = a_port_x + (1j * k0_res) * (sys_em.M_ports @ x_free)
        if getattr(sys_em, "P_groups", None) and not getattr(sys_em, "affine_pod_ports", False):
            betas_res = sys_em._port_betas_at(f_res)
            for grp, pmat in zip(sys_em.port_group_indices, sys_em.P_groups, strict=True):
                a_port_x = a_port_x + (1j * complex(betas_res[grp[0]])) * (pmat @ x_free)
        p_acc_raw = float(
            np.imag(np.sum(np.conj(x_free) * (sys_em.B[:, 0] - a_port_x)))
        ) / (2.0 * omega_res * _FF_MU0)
        p_acc_w = p_acc_raw if p_acc_raw > 1e-30 else None

        ff_payload = compute_antenna_farfield_metrics(
            pos,
            nrm,
            wts,
            e_t,
            h_t,
            f_res,
            s11_complex=complex(s11[idx_res]),
            accepted_power_w=p_acc_w,
            n_theta_cut=91,
        )
        if out_farfield:
            t_io = time.perf_counter()
            fp = Path(out_farfield)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(
                json.dumps(ff_payload, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
            dt_ff_io = time.perf_counter() - t_io
            acc.t_io_s += dt_ff_io
            acc.t_farfield_s += max(0.0, (time.perf_counter() - t_ff_0) - dt_ff_io)
        else:
            acc.t_farfield_s += max(0.0, time.perf_counter() - t_ff_0)

    out_ts_str: str | None = None
    ts_meta: dict[str, Any] = {}
    if out_touchstone:
        t_io = time.perf_counter()
        out_ts_path, ts_meta = _write_touchstone_cli(out_touchstone, rec_final.s_params)
        out_ts_str = str(out_ts_path)
        acc.t_io_s += time.perf_counter() - t_io

    grad_out_str: str | None = None
    if out_gradients and "adjoint_dS_dp" in rec_final.artifacts:
        t_io = time.perf_counter()
        grad_out_str = str(export_gradients_json(rec_final, out_gradients, case=arch))
        acc.t_io_s += time.perf_counter() - t_io

    if out_report_html:
        t_io = time.perf_counter()
        write_sweep_report_html(
            out_report_html, rec_final, acc, title=f"rfauto-helm solve-geom: {arch}"
        )
        acc.t_io_s += time.perf_counter() - t_io

    rfpack_str: str | None = None
    if out_rfpack:
        t_io = time.perf_counter()
        tmp_grad: Path | None = None
        if grad_out_str is not None:
            grad_src: str | Path | None = grad_out_str
        elif "adjoint_dS_dp" in rec_final.artifacts:
            td_obj = tempfile.TemporaryDirectory()
            tmp_grad = Path(td_obj.name) / "gradients.json"
            export_gradients_json(rec_final, tmp_grad, case=arch)
            grad_src = tmp_grad
        else:
            grad_src = None
        try:
            rfpack_str = str(
                export_rfpack(
                    out_rfpack,
                    rec_final,
                    touchstone_path=out_ts_str,
                    gradients_path=grad_src,
                    mesh_quality=qa,
                    geometry_spec=geom_spec,
                    farfield=ff_payload,
                    extra_payloads={"cma_report": cma_res} if cma_res is not None else None,
                )
            )
        finally:
            if tmp_grad is not None:
                td_obj.cleanup()
        acc.t_io_s += time.perf_counter() - t_io

    acc.peak_rss_mb = max(acc.peak_rss_mb, get_peak_rss_mb())
    acc.finalize_e2e_wall_time(t_cmd_0)
    port_tel = _extract_port_impedance_telemetry(sys_em, ref_freq_hz=mode_freq)

    if out_manifest:
        mp = Path(out_manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "engine_version": __version__,
                    "archetype": arch,
                    "n_tets": int(sys_em.n_tets),
                    "n_free_dofs": int(sys_em.n_free_dofs),
                    "n_ports": int(sys_em.n_ports),
                    "n_freqs": int(freqs.size),
                    **port_tel,
                    "touchstone_path": out_ts_str,
                    "rfpack_path": rfpack_str,
                    "mesh_quality": qa,
                    "geometry_spec": geom_spec,
                    "accounting": acc.to_dict(),
                    "accuracy_certificate": rec_final.convergence.get("accuracy_certificate", {}),
                    "adaptive_amr": amr_summary,
                    "adjoint": adj_summary,
                    "farfield_summary": (
                        {
                            "freq_hz": ff_payload["freq_hz"],
                            "max_directivity_dbi": ff_payload["max_directivity_dbi"],
                            "gain_dbi": ff_payload["gain_dbi"],
                            "realized_gain_dbi": ff_payload["realized_gain_dbi"],
                            "rad_efficiency": ff_payload["rad_efficiency"],
                            "front_to_back_db": ff_payload["front_to_back_db"],
                            "axial_ratio_db": ff_payload["axial_ratio_db"],
                            "e_plane_peak_deg": ff_payload["e_plane_peak_deg"],
                            "h_plane_peak_deg": ff_payload["h_plane_peak_deg"],
                        }
                        if ff_payload is not None
                        else None
                    ),
                },
                allow_nan=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "engine_version": __version__,
        "archetype": arch,
        "n_tets": int(sys_em.n_tets),
        "n_free_dofs": int(sys_em.n_free_dofs),
        "n_ports": int(sys_em.n_ports),
        "n_freqs": int(freqs.size),
        **port_tel,
        "out": out_ts_str,
        **ts_meta,
        "rfpack": rfpack_str,
        "gradients_out": grad_out_str,
        "mesh_quality_passed": bool(qa.get("passed", False)),
        "accounting": acc.to_dict(),
    }
    if adj_summary is not None:
        payload["adjoint"] = adj_summary
    if cascadic_summary is not None:
        payload["cascadic_dwr"] = cascadic_summary
    if amr_summary is not None:
        payload["adaptive_amr"] = amr_summary
    if hybrid_stats is not None:
        payload["hybrid_hp"] = hybrid_stats
    if curved_stats_sg is not None:
        payload["curved_p2"] = curved_stats_sg
    if cma_res is not None:
        payload["cma"] = new_conv["cma"]
        payload["cma_out"] = str(cma_out) if cma_out else None
    if ff_payload is not None:
        payload["farfield"] = {
            "freq_hz": ff_payload["freq_hz"],
            "s11_min_db": ff_payload["s11_min_db"],
            "max_directivity_dbi": ff_payload["max_directivity_dbi"],
            "gain_dbi": ff_payload["gain_dbi"],
            "realized_gain_dbi": ff_payload["realized_gain_dbi"],
            "rad_efficiency": ff_payload["rad_efficiency"],
            "front_to_back_db": ff_payload["front_to_back_db"],
            "axial_ratio_db": ff_payload["axial_ratio_db"],
            "e_plane_peak_deg": ff_payload["e_plane_peak_deg"],
            "h_plane_peak_deg": ff_payload["h_plane_peak_deg"],
        }
    return payload


def _cmd_solve_geom(args: argparse.Namespace) -> int:
    from rfauto_helm.backends.determinism import deterministic_execution

    det_flag = bool(getattr(args, "deterministic", False))
    try:
        with deterministic_execution(det_flag):
            payload = _execute_solve_geom(
                archetype=args.archetype,
                spec=args.spec,
                layout_file=getattr(args, "layout_file", None),
                f_start_hz=args.f_start,
                f_stop_hz=args.f_stop,
                n_freqs=int(args.n_freqs),
                copper_thickness_um=float(args.copper_thickness_um),
                use_voronoi_lfs=bool(getattr(args, "use_voronoi_lfs", False)),
                cascadic_dwr=bool(getattr(args, "cascadic_dwr", False)),
                max_delta_s=(
                    float(args.max_delta_s)
                    if getattr(args, "max_delta_s", None) is not None
                    else None
                ),
                max_amr_passes=int(getattr(args, "max_amr_passes", 4)),
                hybrid_hp=bool(getattr(args, "hybrid_hp", False)),
                curved_p2=bool(getattr(args, "curved_p2", False)),
                cma_modes=int(getattr(args, "cma", 0) or 0),
                cma_out=getattr(args, "cma_out", None),
                cma_tags=(
                    [int(t.strip()) for t in str(args.cma_tags).split(",") if t.strip()]
                    if getattr(args, "cma_tags", None)
                    else None
                ),
                renorm_ohm=getattr(args, "renorm_ohm", None),
                compute_adjoint=bool(args.adjoint),
                compute_farfield=bool(args.farfield),
                deterministic=det_flag,
                backend=str(getattr(args, "backend", "auto") or "auto"),
                anchor_precision=str(getattr(args, "anchor_precision", "auto") or "auto"),
                ooc=bool(getattr(args, "ooc", False)),
                ooc_max_core_mb=int(getattr(args, "ooc_max_core_mb", 2000) or 2000),
                out_touchstone=args.out,
                out_farfield=args.farfield,
                out_gradients=args.gradients_out,
                out_report_html=args.report,
                out_manifest=args.manifest,
                out_rfpack=args.rfpack,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Error building/solving 3D FEM system: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"Solved {payload['archetype']}: {payload['n_free_dofs']} DOFs "
            f"({payload['n_freqs']} freqs) -> {payload['out']}"
        )
    return 0


def _cmd_solve_board(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.fem.prism_board_solver import run_board_case
    from rfauto_helm.io.rfpack import export_gradients_json, export_rfpack
    from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

    f_start = float(args.f_start)
    f_stop = float(args.f_stop)
    n_freqs = int(args.n_freqs)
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

    spec_overrides: dict[str, Any] = {}
    case_name = str(args.case)
    if args.spec:
        try:
            raw_spec = json.loads(read_text_bom_safe(args.spec))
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
    if args.gradients_out and not args.adjoint:
        print("Error: --gradients-out requires --adjoint", file=sys.stderr)
        return 2
    if getattr(args, "emit_layout_patch", None) and not eff_layout_arg:
        print("Error: --emit-layout-patch requires --layout-file", file=sys.stderr)
        return 2
    if getattr(args, "ports_out", None) and not eff_layout_arg:
        print("Error: --ports-out requires --layout-file", file=sys.stderr)
        return 2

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
    try:
        res = run_board_case(
            case_name,
            freqs,
            layout_file=getattr(args, "layout_file", None),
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

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": bool(poy.passed),
        "engine_version": __version__,
        "case": case_name,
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
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"Solved board {case_name}: {model.n_free} DOFs, {sw.n_factorizations} anchors, "
            f"Poynting={'PASS' if poy.passed else 'FAIL'} "
            f"(res={poy.max_power_balance_residual:.2e})"
        )
    return 0 if poy.passed else 1


def _cmd_solve_hb(args: argparse.Namespace) -> int:
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.io.rfpack import export_rfpack
    from rfauto_helm.plugin import _probe_backends
    from rfauto_helm.report_html import write_load_pull_report_html
    from rfauto_helm.solver.piecewise_hb import (
        run_hb_case,
        run_hb_load_pull,
        solve_autonomous_oscillator_hb,
    )

    if getattr(args, "autonomous", False):
        spec_d: dict[str, Any] = {}
        if args.spec:
            from rfauto_helm.io.text_io import read_text_bom_safe

            spec_d = json.loads(read_text_bom_safe(Path(args.spec)))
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
        try:
            with det_ctx:
                lp = run_hb_load_pull(
                    case=str(args.case),
                    spec=args.spec,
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
            print(json.dumps(lp_payload, allow_nan=False, indent=2))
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

    t_hb_call_0 = time.perf_counter()
    try:
        with det_ctx:
            res = run_hb_case(
                case=str(args.case),
                spec=args.spec,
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
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        mm = hb_receipt["metrics"]
        print(
            f"Solved HB {res['case']} ({res['device_kind']}): "
            f"Pout={mm['p_out_dbm']:.2f} dBm, Gain={mm['gain_db']:.2f} dB, "
            f"PAE={mm['pae_pct']:.2f}%, rel_res={res['rel_residual']:.2e}"
        )
    return 0 if res["converged"] else 1


def _resolve_eigen_operator(
    *,
    case: str | None = None,
    archetype: str | None = None,
    spec_path: str | None = None,
    layout_file: str | None = None,
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    copper_thickness_um: float = 17.0,
) -> tuple[str, tuple[Any, ...], Any, float, float, int]:
    """Resolve `(label, components, coeff_fn, def_f_lo, def_f_hi, n_dofs)` for `eigen` / MCP."""
    if case is not None and (archetype is not None or layout_file is not None):
        raise ValueError(
            "Pass either --case or (--archetype / --layout-file), not both simultaneously"
        )

    use_geom = (archetype is not None) or (layout_file is not None) or (
        case is None and spec_path is not None
    )
    if use_geom:
        from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
        from rfauto_helm.io.layout_ir import LayoutDesignIR, build_layout_3d_system

        arch, target, def_range, _ = _load_geometry_target(archetype, spec_path, layout_file)
        f_lo = float(f_start_hz) if f_start_hz is not None else float(def_range[0])
        f_hi = float(f_stop_hz) if f_stop_hz is not None else float(def_range[1])
        mode_f = 0.5 * (f_lo + f_hi)
        if arch == "layout_ir":
            assert isinstance(target, LayoutDesignIR)
            sys_3d, _ = build_layout_3d_system(
                target,
                copper_thickness_um=float(copper_thickness_um),
                mode_freq_hz=mode_f,
                port_freq_range_hz=(f_lo, f_hi),
            )
        else:
            sys_3d, _ = build_rf_system_from_spec(
                target, mode_freq_hz=mode_f, port_freq_range_hz=(f_lo, f_hi)
            )
        if getattr(sys_3d, "has_febi", False):
            raise ValueError(
                "Nonlinear eigenmode extraction is not supported with non-local FE-BI "
                "radiation boundaries; use enclosure_kind='abc', 'upml', or 'cavity'."
            )
        return (
            arch,
            tuple(sys_3d.semi_affine_components),
            sys_3d.coeff_fn,
            f_lo,
            f_hi,
            int(sys_3d.n_free_dofs),
        )

    eff_case = str(case or "cavity_2p5d")
    def_lo, def_hi = 8.2e9, 12.4e9
    if eff_case == "cavity_2p5d":
        sys_em: Any = build_high_q_iris_cavity_2p5d(
            nz=160,
            nx=16,
            a_m=0.02286,
            pml_cells=40,
            iris_eps=14.0,
            loss_tan=1e-4,
            pml_strength=5.0,
        )
        comps: tuple[Any, ...] = (sys_em.K, sys_em.M)
    elif eff_case == "wr90_waveguide":
        sys_em = build_wr90_waveguide_2p5d()
        comps = (sys_em.K, sys_em.M)
    elif eff_case == "combline_cavity":
        from rfauto_helm.fem.devices import build_combline_cavity_filter

        sys_em = build_combline_cavity_filter()
        comps = (sys_em.K, sys_em.M, sys_em.M_sibc)
        def_lo, def_hi = 2.0e9, 6.0e9
    elif eff_case == "microstrip_filter":
        from rfauto_helm.fem.devices import build_microstrip_filter_ds

        sys_em = build_microstrip_filter_ds()
        comps = (sys_em.K, sys_em.M_air, sys_em.M_sub, sys_em.M_sibc)
        def_lo, def_hi = 1.0e9, 6.0e9
    elif eff_case == "wr90_3d_fem":
        from rfauto_helm.fem.waveguide_3d_ports import build_wr90_waveguide_3d_fem

        sys_em = build_wr90_waveguide_3d_fem()
        comps = tuple(sys_em.semi_affine_components)
    elif eff_case == "parallel_plate_3d":
        from rfauto_helm.fem.waveguide_3d_ports import build_parallel_plate_3d_fem

        sys_em = build_parallel_plate_3d_fem()
        comps = tuple(sys_em.semi_affine_components)
        def_lo, def_hi = 1.0e9, 10.0e9
    else:
        raise ValueError(f"Unknown eigen --case {eff_case!r}")
    return eff_case, comps, sys_em.coeff_fn, def_lo, def_hi, int(comps[0].shape[0])


def _cmd_eigen(args: argparse.Namespace) -> int:
    from rfauto_helm.solver.nonlinear_eigen import solve_nonlinear_eigen_cork

    if int(args.n_modes) < 1:
        print("Error: require --n-modes >= 1", file=sys.stderr)
        return 2
    if int(args.poly_deg) < 2 or int(args.n_contour_pts) < 4:
        print("Error: require --poly-deg >= 2 and --n-contour-pts >= 4", file=sys.stderr)
        return 2
    if not math.isfinite(float(args.residual_tol)) or float(args.residual_tol) <= 0.0:
        print("Error: require finite --residual-tol > 0", file=sys.stderr)
        return 2

    try:
        label, comps, coeff_fn, def_lo, def_hi, n_dofs = _resolve_eigen_operator(
            case=args.case,
            archetype=args.archetype,
            spec_path=args.spec,
            layout_file=getattr(args, "layout_file", None),
            f_start_hz=args.f_start,
            f_stop_hz=args.f_stop,
            copper_thickness_um=float(getattr(args, "copper_thickness_um", 17.0)),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error resolving eigen operator: {exc}", file=sys.stderr)
        return 2

    f_lo = float(args.f_start) if args.f_start is not None else float(def_lo)
    f_hi = float(args.f_stop) if args.f_stop is not None else float(def_hi)
    if not math.isfinite(f_lo) or not math.isfinite(f_hi) or f_lo <= 0.0 or f_hi <= f_lo:
        print("Error: require finite 0 < --f-start < --f-stop", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    try:
        modes = solve_nonlinear_eigen_cork(
            comps,
            coeff_fn,
            (f_lo, f_hi),
            n_modes=int(args.n_modes),
            poly_deg=int(args.poly_deg),
            residual_tol=float(args.residual_tol),
            method=args.method,
            n_contour_pts=int(args.n_contour_pts),
            subspace_dim=args.subspace_dim,
            seed=int(args.seed),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error solving nonlinear eigenvalue problem: {exc}", file=sys.stderr)
        return 2
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Derive loaded vs unloaded Q directly from actual operator boundary flags
    is_loaded_q: bool
    if args.archetype is not None or getattr(args, "layout_file", None) is not None or (
        args.case is None and args.spec is not None
    ):
        is_loaded_q = True
        try:
            from rfauto_helm.io.layout_ir import LayoutDesignIR

            arch_q, target_q, _, _ = _load_geometry_target(
                args.archetype, args.spec, getattr(args, "layout_file", None)
            )
            if arch_q == "layout_ir" and isinstance(target_q, LayoutDesignIR):
                enc_q = str(getattr(target_q, "enclosure_kind", "pec") or "pec").lower()
                is_loaded_q = bool(target_q.ports) or enc_q in ("abc", "febi", "pml", "upml")
            else:
                enc_q = str(getattr(target_q, "enclosure_kind", "") or "").lower()
                if enc_q in ("cavity", "pec"):
                    is_loaded_q = False
                elif enc_q in ("abc", "febi", "pml", "upml"):
                    is_loaded_q = True
                else:
                    has_p = bool(getattr(target_q, "has_ports", True))
                    is_loaded_q = arch_q != "coax_ogrid" or has_p
        except Exception:  # noqa: BLE001
            is_loaded_q = True
    else:
        closed_cavity_labels = {"cavity_2p5d", "combline_cavity"}
        is_loaded_q = label not in closed_cavity_labels
    q_kind = "loaded" if is_loaded_q else "unloaded"

    mode_items: list[dict[str, Any]] = []
    for idx_m, m in enumerate(modes):
        fin_q = math.isfinite(m.q_unloaded)
        q_val = float(m.q_unloaded) if fin_q else None
        mode_items.append(
            {
                "mode_index": idx_m,
                "freq_real_hz": float(m.freq_real_hz),
                "freq_imag_hz": float(m.freq_complex_hz.imag),
                "q_kind": q_kind,
                "q_unloaded": None if is_loaded_q else q_val,
                "q_loaded": q_val if is_loaded_q else None,
                "is_lossless_infinite_q": not fin_q,
                "rel_residual": float(m.rel_residual),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "engine_version": __version__,
        "target": label,
        "method": "cork" if args.method == "auto" else str(args.method),
        "f_start_hz": f_lo,
        "f_stop_hz": f_hi,
        "n_dofs": int(n_dofs),
        "n_components": len(comps),
        "n_modes_requested": int(args.n_modes),
        "n_modes_found": len(mode_items),
        "wall_time_ms": float(elapsed_ms),
        "modes": mode_items,
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        payload["out"] = str(op)

    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"Eigen ({payload['method']}) {label}: {len(mode_items)} mode(s) in "
            f"[{f_lo / 1e9:.3f}, {f_hi / 1e9:.3f}] GHz ({elapsed_ms:.1f} ms)"
        )
        for item in mode_items:
            q_raw = item["q_loaded"] if item["q_kind"] == "loaded" else item["q_unloaded"]
            q_tag = "Q_L" if item["q_kind"] == "loaded" else "Q_u"
            q_str = "inf" if q_raw is None else f"{q_raw:.1f}"
            print(
                f"  f{item['mode_index']} = {item['freq_real_hz'] / 1e9:.6f} GHz "
                f"(Im={item['freq_imag_hz']:.3e} Hz, {q_tag}={q_str}, "
                f"res={item['rel_residual']:.2e})"
            )
    return 0


def _parse_copper_layers_arg(raw_items: Sequence[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    out: list[str] = []
    for item in raw_items:
        for tok in str(item).split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out or None


def _cmd_cam_equiv(args: argparse.Namespace) -> int:
    from rfauto_helm.io.layout_importers import verify_cam_layout_equivalence

    tol_h = float(args.tol_hausdorff_um)
    tol_x = float(args.tol_xor_ratio)
    if not math.isfinite(tol_h) or tol_h < 0.0 or not math.isfinite(tol_x) or tol_x < 0.0:
        print("Error: require finite non-negative tolerances for cam-equiv", file=sys.stderr)
        return 2
    cu_layers = _parse_copper_layers_arg(getattr(args, "copper_layers", None))
    try:
        res = verify_cam_layout_equivalence(
            args.ref_layout,
            args.cand_cam,
            stackup_spec=args.stackup,
            copper_layers=cu_layers,
            tol_hausdorff_um=tol_h,
            tol_xor_ratio=tol_x,
            align_origin=str(args.align_origin),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error running cam-equiv: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "emit_cam_signoff", None):
        mp = Path(args.emit_cam_signoff)
        mp.parent.mkdir(parents=True, exist_ok=True)
        design_nm = Path(str(args.cand_cam)).stem or Path(str(args.ref_layout)).stem
        manifest_payload = {
            "schema_version": "1.0",
            "design_name": design_nm,
            "geometric_equiv": res["geometric_equiv_spec"],
        }
        mp.write_text(
            json.dumps(manifest_payload, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        res["cam_signoff_manifest_out"] = str(mp)

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        res["out"] = str(op)

    if args.json:
        print(json.dumps(res, allow_nan=False, indent=2))
    else:
        print(
            f"CAM equivalence {res['status']}: layers={res['ref_copper_layers']} vs "
            f"{res['cand_copper_layers']}, max_dH={res['max_hausdorff_um']:.3f} um, "
            f"max_xor={res['max_xor_ratio']:.3e}, dc_lvs={res['dc_lvs']['passed']}"
        )
        if res["failure_reasons"]:
            print(f"  failure_reasons: {', '.join(res['failure_reasons'])}")
    return 0 if bool(res["passed"]) else 1


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from rfauto_helm.mcp_server import run_stdio_server

    try:
        run_stdio_server()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    from rfauto_helm.plugins_registry import PLUGIN_REGISTRY

    items = [
        {
            "name": d.name,
            "category": d.category,
            "default_enabled": d.default_enabled,
            "summary": d.summary,
            "when_to_enable": d.when_to_enable,
            "potential_overhead": d.potential_overhead,
        }
        for d in PLUGIN_REGISTRY.values()
    ]
    payload = {
        "version": __version__,
        "universal_defaults": [x["name"] for x in items if x["category"] == "universal"],
        "specialized_opt_in": [x["name"] for x in items if x["category"] == "specialized"],
        "plugins": items,
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"rfauto-helm {__version__} plugins:")
        for d in PLUGIN_REGISTRY.values():
            state = "ON (default)" if d.default_enabled else "OFF (opt-in)"
            print(f"  [{d.category:11s} | {state:12s}] {d.name}: {d.summary}")
    return 0


def _build_cli_spec_schemas() -> dict[str, dict[str, Any]]:
    """Build exact Draft 2020-12 JSON Schemas and minimal runnable examples for CLI `--spec`."""
    schema_uri = "https://json-schema.org/draft/2020-12/schema"
    board_example: dict[str, Any] = {
        "case": "microstrip_50ohm",
        "board_width_m": 0.006,
        "trace_width_m": 0.0011,
        "sub_height_m": 0.000508,
        "air_height_m": 0.0025,
        "length_m": 0.008,
        "eps_r": 3.48,
        "tan_delta": 0.0037,
        "copper_thickness_m": 1.8e-05,
        "sigma_s_per_m": 58000000.0,
    }
    board_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-board --spec",
        "description": (
            "JSON specification overrides consumed by `rfauto-helm solve-board --spec` "
            "and `rfauto_helm.fem.prism_board_solver.run_board_case`."
        ),
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "case": {
                "type": "string",
                "enum": [
                    "microstrip_50ohm",
                    "stripline_50ohm",
                    "coupled_filter",
                    "waveguide_prism",
                    "cpwg_50ohm",
                    "diff_microstrip_100ohm",
                ],
                "default": "microstrip_50ohm",
            },
            "board_width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "trace_width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "signal_ground_gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "coupling_gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "sub_height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "air_height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "b_ground_spacing_m": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": (
                    "Ground-to-ground spacing b (m) for stripline_50ohm (alias of height_m)."
                ),
            },
            "z0_ohms": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 50.0,
                "description": (
                    "Default S-parameter reference impedance Z0 (Ohm) via Kurokawa renorm."
                ),
            },
            "port_z0_ohm": {
                "oneOf": [
                    {"type": "number", "exclusiveMinimum": 0.0},
                    {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                    },
                ],
                "description": "Scalar or per-port target reference impedance(s) Z0 (Ohm).",
            },
            "a_m": {"type": "number", "exclusiveMinimum": 0.0},
            "b_m": {"type": "number", "exclusiveMinimum": 0.0},
            "length_m": {"type": "number", "exclusiveMinimum": 0.0},
            "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
            "tan_delta": {"type": "number", "minimum": 0.0},
            "copper_thickness_m": {"type": "number", "minimum": 0.0},
            "sigma_s_per_m": {"type": "number", "exclusiveMinimum": 0.0},
            "use_gstc_copper": {"type": "boolean"},
            "rough_top_area_ratio": {"type": "number", "minimum": 0.0},
            "rough_bot_area_ratio": {"type": "number", "minimum": 0.0},
            "pml_sigma_z": {"type": "number", "minimum": 0.0},
            "pml_thickness_m": {"type": "number", "minimum": 0.0},
            "eps_snap_m": {"type": "number", "minimum": 0.0},
            "use_snap_cdt": {"type": "boolean"},
            "use_voronoi_lfs": {"type": "boolean"},
            "lfs_scale": {"type": "number", "exclusiveMinimum": 0.0},
            "nx": {"type": "integer", "minimum": 2},
            "ny": {"type": "integer", "minimum": 2},
            "p_z": {"type": "integer", "enum": [1, 2]},
            "layout_file": {
                "type": "string",
                "description": (
                    "Optional .kicad_pcb / .xml (IPC-2581) / Gerber CAM dir|.zip|.gbr / "
                    ".dxf / .gds / .oas board layout cleaned via i_overlay."
                ),
            },
            "max_2d_tris": {"type": "integer", "minimum": 64, "default": 2400},
            "clean_boolean": {"type": "boolean", "default": True},
            "simplify_tol_m": {"type": "number", "minimum": 0.0, "default": 0.0},
            "use_edge_grading": {"type": "boolean", "default": True},
            "layer_y_map": {
                "type": "object",
                "description": (
                    "Optional map from copper layer name or GDS/OAS layer number to "
                    "elevation y (m) when using --layout-file."
                ),
            },
            "layers": {
                "type": "array",
                "description": (
                    "Optional explicit stackup layer specifications for --layout-file."
                ),
            },
            "margin_x_m": {"type": "number", "minimum": 0.0},
            "smd_bindings": {
                "type": "object",
                "description": (
                    "Optional map of SMD refdes -> vendor .s2p path or tunable R/L/C spec "
                    "for millisecond N-port Schur complement cascading."
                ),
            },
        },
        "x-allowed-keys-by-case": {
            "microstrip_50ohm": [
                "board_width_m",
                "trace_width_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "rough_top_area_ratio",
                "rough_bot_area_ratio",
                "pml_sigma_z",
                "pml_thickness_m",
                "eps_snap_m",
                "use_snap_cdt",
                "use_voronoi_lfs",
                "lfs_scale",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "stripline_50ohm": [
                "width_m",
                "board_width_m",
                "trace_width_m",
                "height_m",
                "b_ground_spacing_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "nx",
                "ny",
                "copper_thickness_m",
                "sigma_s_per_m",
                "use_gstc_copper",
                "rough_top_area_ratio",
                "rough_bot_area_ratio",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "coupled_filter": [
                "board_width_m",
                "trace_width_m",
                "coupling_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "waveguide_prism": [
                "a_m",
                "b_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "nx",
                "ny",
                "p_z",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "cpwg_50ohm": [
                "board_width_m",
                "trace_width_m",
                "gap_m",
                "signal_ground_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "diff_microstrip_100ohm": [
                "board_width_m",
                "trace_width_m",
                "gap_m",
                "coupling_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "z0_ohms",
                "port_z0_ohm",
            ],
        },
    }

    hb_example: dict[str, Any] = {
        "name": "diode_2p4ghz_min",
        "device_kind": "shockley_diode",
        "f0_hz": 2400000000.0,
        "n_harmonics": 3,
        "pin_dbm": 0.0,
        "z0_ohm": 50.0,
        "v_bias_dc": 0.35,
        "r_series": [4.0],
        "y_em_re": [[[0.02]], [[0.02]], [[0.02]], [[0.02]]],
        "y_em_im": [[[0.0]], [[0.0]], [[0.0]], [[0.0]]],
    }
    mat_3d_schema: dict[str, Any] = {
        "type": "array",
        "description": "3D array of shape [K, P, P] with K = n_harmonics + 1 (k=0 DC mandatory).",
        "items": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
    }
    hb_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-hb --spec",
        "description": (
            "JSON specification consumed by `rfauto-helm solve-hb --spec` and "
            "`rfauto_helm.solver.piecewise_hb.run_hb_case`. Supports built-in EM-coupled cases "
            "or direct custom `y_em_re`/`s_em_re` harmonic network matrices."
        ),
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "case": {
                "type": "string",
                "enum": [
                    "diode_mixer_match",
                    "hemt_pa_match",
                    "doherty_pa_match",
                    "balanced_pa_match",
                ],
                "description": "Built-in PrismBoardModel case when y_em_re/s_em_re are omitted.",
            },
            "autonomous": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Run autonomous oscillator HB + Kurokawa/Barkhausen stability audit."
                ),
            },
            "xparam_out": {
                "type": "string",
                "description": "Optional output JSON path for PHD / X-parameter export.",
            },
            "ndf_out": {
                "type": "string",
                "description": "Optional output JSON path for Platzker NDF loop-stability export.",
            },
            "hb_noise_out": {
                "type": "string",
                "description": (
                    "Optional output JSON path for conversion-matrix HB phase-noise export."
                ),
            },
            "device_kind": {
                "type": "string",
                "enum": ["shockley_diode", "angelov_hemt", "osdi"],
                "default": "angelov_hemt",
                "description": (
                    "Built-in analytical model (1-port diode or 2-port HEMT) or dynamic "
                    "OSDI v0.3/v0.4 compact model (`osdi` with `osdi_lib`)."
                ),
            },
            "osdi_lib": {
                "type": "string",
                "description": (
                    "Path to compiled OSDI v0.3/v0.4 shared library (.osdi/.dll/.so/.dylib)."
                ),
            },
            "osdi_model": {
                "type": "string",
                "description": "Optional model name inside multi-descriptor OSDI library.",
            },
            "osdi_port_terminals": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "description": "Mapping from HB external port index to OSDI terminal index.",
            },
            "osdi_grounded_terminals": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "description": (
                    "OSDI terminal indices tied to ground (omit thermal node for self-heating)."
                ),
            },
            "osdi_temp_k": {"type": "number", "exclusiveMinimum": 0.0, "default": 300.15},
            "osdi_self_heating": {"type": "boolean", "default": False},
            "rth_k_per_w": {
                "type": "number",
                "minimum": 0.0,
                "description": (
                    "Compact electro-thermal resistance Rth (K/W) coupled to thermal node t."
                ),
            },
            "t_amb_c": {
                "type": "number",
                "default": 27.0,
                "description": "Ambient heatsink temperature T_amb (deg C).",
            },
            "cth_j_per_k": {
                "type": "number",
                "minimum": 0.0,
                "default": 1.0e-7,
                "description": "Compact thermal capacitance Cth (J/K).",
            },
            "thermal_topology": {
                "type": "string",
                "enum": ["foster", "cauer"],
                "default": "foster",
            },
            "foster_stages": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "description": "Optional multi-stage [(Rth_i, Cth_i), ...] thermal network stages.",
            },
            "em_snp": {
                "type": "string",
                "description": "Optional external Touchstone .sNp linear EM network path.",
            },
            "f0_hz": {"type": "number", "exclusiveMinimum": 0.0},
            "f0_ghz": {"type": "number", "exclusiveMinimum": 0.0},
            "n_harmonics": {"type": "integer", "minimum": 1, "default": 5},
            "pin_dbm": {"type": "number"},
            "z0_ohm": {"type": "number", "exclusiveMinimum": 0.0, "default": 50.0},
            "z_bb_ohm": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": (
                    "Optional baseband envelope termination resistance Z_bb (Ohm) at df = f2 - f1."
                ),
            },
            "r_series": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0},
                "description": "Per-port series resistance in Ohms (length P).",
            },
            "v_bias_dc": {"type": "number", "description": "DC bias for shockley_diode (V)."},
            "v_gg_dc": {"type": "number", "description": "Gate DC bias for angelov_hemt (V)."},
            "v_dd_dc": {"type": "number", "description": "Drain DC bias for angelov_hemt (V)."},
            "device_params": {"type": "object", "additionalProperties": {"type": "number"}},
            "y_em_re": mat_3d_schema,
            "y_em_im": mat_3d_schema,
            "s_em_re": mat_3d_schema,
            "s_em_im": mat_3d_schema,
            "i_src_re": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Optional [K, P] real Norton source current vector.",
            },
            "i_src_im": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Optional [K, P] imag Norton source current vector.",
            },
            "h_load_re": {"type": "array", "items": {"type": "number"}},
            "h_load_im": {"type": "array", "items": {"type": "number"}},
            "g_load_s": {"type": "array", "items": {"type": "number"}},
            "load_port": {"type": "integer", "minimum": 0},
            "d_y_em_dp": {"type": "object"},
            "d_i_src_dp": {"type": "object"},
            "d_h_load_dp": {"type": "object"},
        },
    }

    geom_example: dict[str, Any] = {
        "archetype": "rect_waveguide_iris",
        "name": "wr90_waveguide_min",
        "a_m": 0.02286,
        "b_m": 0.01016,
        "length_m": 0.03,
        "eps_r": 1.0,
        "tan_delta": 0.0,
        "iris_positions_z_m": [],
        "nx": 4,
        "ny": 2,
        "nz": 6,
    }
    geom_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-geom / mesh-gen --spec",
        "description": (
            "Parametric 3D RF archetype or neutral LayoutDesignIR JSON consumed by "
            "`rfauto-helm mesh-gen --spec` and `rfauto-helm solve-geom --spec`."
        ),
        "oneOf": [
            {"$ref": "#/$defs/rect_waveguide_iris"},
            {"$ref": "#/$defs/multilayer_microstrip"},
            {"$ref": "#/$defs/coax_ogrid"},
            {"$ref": "#/$defs/patch_antenna"},
            {"$ref": "#/$defs/layout_ir"},
        ],
        "$defs": {
            "rect_waveguide_iris": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "rect_waveguide_iris"},
                    "name": {"type": "string"},
                    "a_m": {"type": "number", "exclusiveMinimum": 0.0, "default": 0.02286},
                    "b_m": {"type": "number", "exclusiveMinimum": 0.0, "default": 0.01016},
                    "length_m": {"type": "number", "exclusiveMinimum": 0.0, "default": 0.04},
                    "eps_r": {"type": "number", "exclusiveMinimum": 0.0, "default": 1.0},
                    "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                    "iris_positions_z_m": {"type": "array", "items": {"type": "number"}},
                    "iris_gap_m": {"type": "number", "exclusiveMinimum": 0.0, "default": 0.01},
                    "nx": {"type": "integer", "minimum": 2, "default": 4},
                    "ny": {"type": "integer", "minimum": 2, "default": 2},
                    "nz": {"type": "integer", "minimum": 2, "default": 8},
                    "sibc_sigma": {"type": ["number", "null"]},
                },
            },
            "multilayer_microstrip": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "multilayer_microstrip"},
                    "name": {"type": "string"},
                    "w_trace_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "sub_h_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "length_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "copper_thickness_m": {"type": "number", "minimum": 0.0},
                    "eps_r_sub": {"type": "number", "exclusiveMinimum": 0.0},
                    "tan_delta_sub": {"type": "number", "minimum": 0.0},
                    "x_half_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_h_top_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_h_bot_m": {"type": "number", "minimum": 0.0},
                    "nx_side": {"type": "integer", "minimum": 1},
                    "nx_trace": {"type": "integer", "minimum": 1},
                    "ny_sub": {"type": "integer", "minimum": 1},
                    "ny_air_top": {"type": "integer", "minimum": 1},
                    "ny_air_bot": {"type": "integer", "minimum": 1},
                    "nz": {"type": "integer", "minimum": 2},
                    "side_top_bc": {"type": "string", "enum": ["pec", "abc"]},
                    "sibc_sigma": {"type": ["number", "null"]},
                    "z_ref_ohm": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": (
                            "Target Kurokawa renormalization impedance (Ohm); null (default) "
                            "keeps modal waveport normalization (CLI: --renorm-ohm 50|modal)."
                        ),
                    },
                    "extra_sub_layers": {
                        "type": "array",
                        "description": "Additional dielectric layers (DielectricLayerSpec).",
                        "items": {
                            "type": "object",
                            "required": ["name", "thickness_m"],
                            "additionalProperties": False,
                            "properties": {
                                "name": {"type": "string"},
                                "thickness_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                                "n_sublayers": {"type": "integer", "minimum": 1, "default": 2},
                                "tag": {"type": "integer", "default": 2},
                            },
                        },
                    },
                },
            },
            "coax_ogrid": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "coax_ogrid"},
                    "name": {"type": "string"},
                    "r_inner_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "r_outer_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "length_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
                    "tan_delta": {"type": "number", "minimum": 0.0},
                    "n_radial": {"type": "integer", "minimum": 1},
                    "n_theta_per_quad": {"type": "integer", "minimum": 2},
                    "n_z": {"type": "integer", "minimum": 2},
                    "radial_grading": {"type": "number", "minimum": 1.0},
                    "include_center_post": {"type": "boolean"},
                    "r_core_frac": {"type": "number", "exclusiveMinimum": 0.0},
                    "sibc_sigma": {"type": ["number", "null"]},
                    "z_ref_ohm": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": (
                            "Target Kurokawa renormalization impedance (Ohm); null (default) "
                            "keeps modal waveport normalization (CLI: --renorm-ohm 50|modal)."
                        ),
                    },
                },
            },
            "patch_antenna": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"enum": ["patch_antenna", "rect_patch_antenna"]},
                    "name": {"type": "string"},
                    "patch_length_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "patch_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "sub_h_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
                    "tan_delta": {"type": "number", "minimum": 0.0},
                    "sub_margin_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_margin_xy_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_top_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_bot_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "feed_inset_from_edge_m": {"type": ["number", "null"]},
                    "feed_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "z_ref_ohm": {"type": "number", "exclusiveMinimum": 0.0},
                    "copper_thickness_m": {"type": "number", "minimum": 0.0},
                    "sibc_sigma": {"type": ["number", "null"]},
                    "enclosure_kind": {"type": "string", "enum": ["abc", "upml", "cavity", "febi"]},
                    "n_patch_x": {"type": "integer", "minimum": 2},
                    "n_patch_y": {"type": "integer", "minimum": 2},
                    "n_sub_z": {"type": "integer", "minimum": 1},
                    "n_air_xy": {"type": "integer", "minimum": 1},
                    "n_air_top": {"type": "integer", "minimum": 1},
                    "n_air_bot": {"type": "integer", "minimum": 1},
                    "extra_meta": {"type": "object"},
                },
            },
            "layout_ir": {
                "type": "object",
                "description": (
                    "Neutral multi-layer LayoutDesignIR JSON supporting arbitrary N ports, "
                    "lumped RLC strips, and via backdrilling for both 2.5D "
                    "`solve-board --layout-file` and 3D `solve-geom --layout-file`."
                ),
                "required": ["name", "x_span_m", "z_span_m", "layers"],
                "properties": {
                    "archetype": {"const": "layout_ir"},
                    "name": {"type": "string"},
                    "x_span_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "z_span_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "layers": {
                        "type": "array",
                        "description": "StackupLayer items spanning [y_bot_m, y_top_m].",
                        "items": {
                            "type": "object",
                            "required": ["name", "y_bot_m", "y_top_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                                "tag": {"type": "integer", "default": 1},
                            },
                        },
                    },
                    "traces": {
                        "type": "array",
                        "description": "TraceRect items on horizontal plane y = y_m.",
                        "items": {
                            "type": "object",
                            "required": ["name", "x_min_m", "x_max_m", "z_min_m", "z_max_m", "y_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_min_m": {"type": "number"},
                                "x_max_m": {"type": "number"},
                                "z_min_m": {"type": "number"},
                                "z_max_m": {"type": "number"},
                                "y_m": {"type": "number"},
                                "net": {"type": "string"},
                                "layer_name": {"type": "string"},
                            },
                        },
                    },
                    "vias": {
                        "type": "array",
                        "description": (
                            "ViaCyl items spanning [y_bot_m, y_top_m], with optional "
                            "backdrill_y_bot_m / backdrill_y_top_m / backdrill_radius_m fields."
                        ),
                        "items": {
                            "type": "object",
                            "required": ["name", "x_m", "z_m", "y_bot_m", "y_top_m", "radius_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_m": {"type": "number"},
                                "z_m": {"type": "number"},
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "radius_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "n_sides": {"type": "integer", "minimum": 6, "default": 16},
                                "net": {"type": "string"},
                                "backdrill_y_bot_m": {"type": ["number", "null"]},
                                "backdrill_y_top_m": {"type": ["number", "null"]},
                                "backdrill_radius_m": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                },
                            },
                        },
                    },
                    "trace_polys": {
                        "type": "array",
                        "description": "TracePoly items (2D polygons with optional cutouts).",
                        "items": {
                            "type": "object",
                            "required": ["name", "vertices_xz_m", "y_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "vertices_xz_m": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "y_m": {"type": "number"},
                                "cutouts_xz_m": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "array",
                                            "items": {"type": "number"},
                                            "minItems": 2,
                                            "maxItems": 2,
                                        },
                                    },
                                },
                                "net": {"type": "string"},
                                "layer_name": {"type": "string"},
                            },
                        },
                    },
                    "antipads": {
                        "type": "array",
                        "description": "CircularAntipad clearance cutouts.",
                        "items": {
                            "type": "object",
                            "required": ["name", "x_m", "z_m", "y_m", "radius_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_m": {"type": "number"},
                                "z_m": {"type": "number"},
                                "y_m": {"type": "number"},
                                "radius_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "n_sides": {"type": "integer", "minimum": 6, "default": 16},
                            },
                        },
                    },
                    "dielectric_cutouts": {
                        "type": "array",
                        "description": (
                            "3D polygonal DielectricCutout cavities spanning [y_bot_m, y_top_m] "
                            "(air tag 99 for eps_r=1, tan_delta=0; custom tag 900+k otherwise)."
                        ),
                        "items": {
                            "type": "object",
                            "required": [
                                "name",
                                "vertices_xz_m",
                                "y_bot_m",
                                "y_top_m",
                            ],
                            "properties": {
                                "name": {"type": "string"},
                                "vertices_xz_m": {
                                    "type": "array",
                                    "minItems": 3,
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                            },
                        },
                    },
                    "lumped_elements": {
                        "type": "array",
                        "description": "Internal lumped R/L/C strip elements.",
                        "items": {"type": "object"},
                    },
                    "ports": {
                        "type": "array",
                        "description": (
                            "AutoPortSpec list supporting arbitrary N ports for both "
                            "2.5D `solve-board` and 3D `solve-geom`."
                        ),
                        "items": {
                            "type": "object",
                            "required": [
                                "port_id",
                                "name",
                                "signal_net",
                                "ref_gnd_net",
                                "signal_xz_m",
                                "ref_gnd_xz_m",
                                "y_m",
                            ],
                            "properties": {
                                "port_id": {"type": "integer", "minimum": 1},
                                "name": {"type": "string"},
                                "signal_net": {"type": "string"},
                                "ref_gnd_net": {"type": "string"},
                                "signal_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "ref_gnd_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "y_m": {"type": "number"},
                                "z0_ohm": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 50.0,
                                },
                                "source": {"type": "string", "default": "auto_connector"},
                                "layer_name": {"type": "string"},
                                "width_m": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                },
                                "orientation_deg": {"type": ["number", "null"]},
                                "port_kind": {
                                    "type": "string",
                                    "enum": ["auto", "waveport", "lumped"],
                                    "default": "auto",
                                },
                                "orientation": {
                                    "type": "string",
                                    "enum": ["vertical", "horizontal"],
                                    "default": "vertical",
                                },
                                "ref_y_m": {"type": ["number", "null"]},
                            },
                        },
                    },
                    "enclosure_kind": {
                        "type": "string",
                        "enum": ["pec", "abc", "febi", "upml", "cavity"],
                        "default": "pec",
                    },
                    "floquet_unit_cell": {
                        "type": "object",
                        "description": (
                            "Periodic Floquet unit-cell specification (kx/ky phase shift "
                            "or incidence angle theta/phi)."
                        ),
                    },
                    "adjoint_modes": {
                        "type": "array",
                        "description": (
                            "Optional 3D harmonic-ALE adjoint shape-mode specifications."
                        ),
                        "items": {"type": "object"},
                    },
                },
            },
        },
    }

    return {
        "board": {
            "cli_command": (
                "rfauto-helm solve-board --spec examples/specs/board_microstrip_min.json "
                "--f-start 0 --f-stop 10e9 --n-freqs 11 --json"
            ),
            "example_file": "examples/specs/board_microstrip_min.json",
            "json_schema": board_schema,
            "example": board_example,
            "notes": [
                "All length units are SI meters (m); conductivity is S/m.",
                "Optional 'case' inside --spec overrides the --case CLI default.",
            ],
        },
        "hb": {
            "cli_command": (
                "rfauto-helm solve-hb --spec examples/specs/hb_diode_min.json --json"
            ),
            "example_file": "examples/specs/hb_diode_min.json",
            "json_schema": hb_schema,
            "example": hb_example,
            "notes": [
                "Supports built-in analytical models (Shockley diode, 2-port Angelov HEMT) AND "
                "clean-room Apache-2.0 OSDI v0.3/v0.4 compact models compiled from Verilog-A "
                "via --osdi-lib / --osdi-model / --osdi-params.",
                "External linear Touchstone networks are supported via --em-snp <network.sNp>; "
                "Smith-chart Load-Pull / Source-Pull via --load-pull --report <out.html>.",
                "Omitting --f0-ghz and --n-harmonics preserves f0_hz / n_harmonics from --spec.",
                "Custom y_em_re / s_em_re arrays MUST include the k=0 DC harmonic at index 0.",
            ],
        },
        "geom": {
            "cli_command": (
                "rfauto-helm solve-geom --spec examples/specs/geom_waveguide_min.json "
                "--n-freqs 9 --json"
            ),
            "example_file": "examples/specs/geom_waveguide_min.json",
            "json_schema": geom_schema,
            "example": geom_example,
            "notes": [
                "Works identically with both `rfauto-helm mesh-gen --spec` and "
                "`rfauto-helm solve-geom --spec`.",
                "All length units are SI meters (m); for external STEP/IGES CAD use Gmsh .msh "
                "with `rfauto-helm solve-mesh`.",
            ],
        },
        "mesh": {
            "cli_command": (
                "rfauto-helm solve-mesh model.msh --ports ports.json "
                "--f-start 1e9 --f-stop 10e9 --n-freqs 11 --out out.s2p --json"
            ),
            "example_file": None,
            "json_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "title": "rfauto-helm external .msh ports.json specification",
                "type": "object",
                "required": ["materials", "ports"],
                "properties": {
                    "materials": {
                        "type": "object",
                        "description": "Map of physical volume tag (string int) -> MaterialSpec.",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
                                "tan_delta": {"type": "number", "minimum": 0.0},
                                "mu_r": {"type": "number", "exclusiveMinimum": 0.0},
                            },
                        },
                    },
                    "pec_tags": {"type": "array", "items": {"type": "integer"}},
                    "pmc_tags": {"type": "array", "items": {"type": "integer"}},
                    "abc_tags": {"type": "array", "items": {"type": "integer"}},
                    "sibc_tags": {"type": "array", "items": {"type": "integer"}},
                    "ports": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["surface_tag"],
                            "properties": {
                                "id": {"type": "integer", "minimum": 1},
                                "surface_tag": {"type": "integer"},
                                "mode": {
                                    "type": "string",
                                    "enum": ["tem_or_waveport", "waveport", "lumped_port"],
                                },
                                "z0_ohm": {"type": "number", "exclusiveMinimum": 0.0},
                                "port_axis_dir": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                                "lumped_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "lumped_height_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "lumped_rlc": {"type": ["object", "string", "number"]},
                            },
                        },
                    },
                    "lumped_rlc": {
                        "type": "object",
                        "description": "Optional map of 1-based port id -> Schur termination spec.",
                    },
                },
            },
            "example": {
                "materials": {"1": {"eps_r": 1.0, "tan_delta": 0.0, "mu_r": 1.0}},
                "pec_tags": [10],
                "ports": [
                    {"id": 1, "surface_tag": 11, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                    {"id": 2, "surface_tag": 12, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                ],
            },
            "notes": [
                "All mesh coordinates must be in SI meters (m); port IDs are strictly 1-based "
                "(>= 1).",
                "Optional `lumped_rlc` entries terminate ports via exact Schur cascade "
                "(0 extra EM solves).",
            ],
        },
    }


def _cmd_schema(args: argparse.Namespace) -> int:
    schemas = _build_cli_spec_schemas()
    target = str(args.target)
    if target == "all":
        payload: dict[str, Any] = {
            "schema_version": "3.0",
            "engine_version": __version__,
            "target": "all",
            "targets": schemas,
        }
    elif target in schemas:
        entry = schemas[target]
        payload = {
            "schema_version": "3.0",
            "engine_version": __version__,
            "target": target,
            "cli_command": entry["cli_command"],
            "example_file": entry["example_file"],
            "json_schema": entry["json_schema"],
            "example": entry["example"],
            "notes": entry["notes"],
        }
    else:
        print(
            f"Unknown schema target {target!r}; expected one of board, hb, geom, mesh, all",
            file=sys.stderr,
        )
        return 2

    rendered = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rfauto-helm", description="Clean-room EM sweep engine")
    p.add_argument(
        "-V",
        "--version",
        action="store_true",
        dest="show_version",
        help="Show rfauto-helm version and exit",
    )
    sub = p.add_subparsers(dest="command", required=False)

    p_info = sub.add_parser("info", help="Show version and available backends")
    p_info.add_argument("--json", action="store_true")

    p_pl = sub.add_parser("plugins", help="List universal default-ON and opt-in plugins")
    p_pl.add_argument("--json", action="store_true")

    p_st = sub.add_parser("self-test", help="Run built-in math & physics self-test")
    p_st.add_argument("--json", action="store_true")

    p_au = sub.add_parser(
        "audit-snp", help="Audit a Touchstone .sNp for passivity/reciprocity/causality"
    )
    p_au.add_argument("path", type=str)
    p_au.add_argument("--json", action="store_true")

    p_bm = sub.add_parser("benchmark", help="Run built-in 2.5D PML sweep benchmark")
    p_bm.add_argument(
        "--case",
        choices=(
            "cavity_2p5d",
            "wr90_waveguide",
            "combline_cavity",
            "microstrip_filter",
            "wr90_3d_fem",
            "parallel_plate_3d",
        ),
        default="cavity_2p5d",
    )
    p_bm.add_argument("--f-start", type=float, default=None)
    p_bm.add_argument("--f-stop", type=float, default=None)
    p_bm.add_argument("--n-freqs", type=int, default=101)
    p_bm.add_argument("--out", type=str, default=None)
    p_bm.add_argument("--report", type=str, default=None)
    p_bm.add_argument("--manifest", type=str, default=None)
    p_bm.add_argument("--adjoint", action="store_true")
    p_bm.add_argument("--gradients-out", type=str, default=None)
    p_bm.add_argument("--rfpack", type=str, default=None)
    p_bm.add_argument("--contract-mask", type=str, default=None)
    p_bm.add_argument("--solver-hints", type=str, default=None)
    p_bm.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
        ),
        default="auto",
    )
    p_bm.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_bm.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_bm.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_bm.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_bm.add_argument("--json", action="store_true")

    p_am = sub.add_parser(
        "audit-mesh", help="Audit an external tagged Gmsh v4.1 .msh (+ optional ports.json)"
    )
    p_am.add_argument("mesh", type=str)
    p_am.add_argument("--ports", type=str, default=None)
    p_am.add_argument("--f-max", type=float, default=None)
    p_am.add_argument("--estimate-memory", action="store_true")
    p_am.add_argument("--json", action="store_true")

    p_sm = sub.add_parser(
        "solve-mesh", help="Solve an external tagged Gmsh v4.1 .msh with ports.json"
    )
    p_sm.add_argument("mesh", type=str)
    p_sm.add_argument("--ports", type=str, required=True)
    p_sm.add_argument("--f-start", type=float, required=True)
    p_sm.add_argument("--f-stop", type=float, required=True)
    p_sm.add_argument("--n-freqs", type=int, default=21)
    p_sm.add_argument("--out", type=str, required=True)
    p_sm.add_argument("--manifest", type=str, default=None)
    p_sm.add_argument("--report", type=str, default=None)
    p_sm.add_argument("--rfpack", type=str, default=None)
    p_sm.add_argument("--max-delta-s", type=float, default=None)
    p_sm.add_argument("--max-amr-passes", type=int, default=4)
    p_sm.add_argument("--max-dofs", type=int, default=None)
    p_sm.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
        ),
        default="auto",
    )
    p_sm.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_sm.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_sm.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_sm.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sm.add_argument("--json", action="store_true")

    p_cn = sub.add_parser("corners", help="Generate nominal + Gaussian corner .s2p & manifest")
    p_cn.add_argument(
        "--case",
        choices=("cavity_2p5d", "wr90_3d_fem", "parallel_plate_3d"),
        default="wr90_3d_fem",
    )
    p_cn.add_argument("--n-corners", type=int, default=5)
    p_cn.add_argument("--sigma-frac", type=float, default=0.02)
    p_cn.add_argument("--n-freqs", type=int, default=21)
    p_cn.add_argument("--seed", type=int, default=0)
    p_cn.add_argument("--f-start", type=float, default=None, help="Optional start frequency [Hz]")
    p_cn.add_argument("--f-stop", type=float, default=None, help="Optional stop frequency [Hz]")
    p_cn.add_argument("--out-dir", type=str, required=True)
    p_cn.add_argument("--deterministic", action="store_true")
    p_cn.add_argument("--json", action="store_true")

    p_de = sub.add_parser(
        "deembed",
        help="Deterministic phase/lossy dispersive de-embedding (zero passivity enforcement)",
    )
    p_de.add_argument("input", type=str)
    p_de.add_argument("--delay-ps", type=str, required=True)
    p_de.add_argument(
        "--alpha-db-per-m",
        type=float,
        default=0.0,
        help="Optional conductor/dielectric attenuation [dB/m] for lossy dispersive de-embedding",
    )
    p_de.add_argument(
        "--eps-eff",
        type=float,
        default=1.0,
        help="Effective permittivity to convert delay-ps to length for alpha",
    )
    p_de.add_argument("--out", type=str, required=True)
    p_de.add_argument("--json", action="store_true")

    p_mg = sub.add_parser(
        "mesh-gen", help="Generate & audit clean-room 3D RF tetrahedral mesh (zero Gmsh/GPL)"
    )
    p_mg.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
        ),
        default=None,
    )
    p_mg.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec or LayoutDesignIR "
            "(run `rfauto-helm schema --target geom` or see examples/specs/geom_waveguide_min.json)"
        ),
    )
    p_mg.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb layout file imported to LayoutDesignIR",
    )
    p_mg.add_argument("--out", type=str, default=None, help="Optional output Gmsh v4.1 ASCII .msh")
    p_mg.add_argument("--quality-out", type=str, default=None)
    p_mg.add_argument("--spec-out", type=str, default=None)
    p_mg.add_argument("--f-max", type=float, default=None)
    p_mg.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_mg.add_argument(
        "--use-voronoi-lfs",
        action="store_true",
        help="Enable dual-Voronoi medial axis / Local Feature Size Step-0 sizing",
    )
    p_mg.add_argument(
        "--curved-p2",
        action="store_true",
        help="Project cylindrical coax/via edge midpoints onto exact P2 analytic arcs",
    )
    p_mg.add_argument("--deterministic", action="store_true")
    p_mg.add_argument("--json", action="store_true")

    p_sg = sub.add_parser(
        "solve-geom", help="Autonomous end-to-end 3D RF geometry -> mesh -> p=2 sweep -> S-params"
    )
    p_sg.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
            "floquet_unit_cell",
        ),
        default=None,
    )
    p_sg.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec or LayoutDesignIR "
            "(run `rfauto-helm schema --target geom` or see examples/specs/geom_waveguide_min.json)"
        ),
    )
    p_sg.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb layout file imported to LayoutDesignIR",
    )
    p_sg.add_argument("--f-start", type=float, default=None)
    p_sg.add_argument("--f-stop", type=float, default=None)
    p_sg.add_argument("--n-freqs", type=int, default=21)
    p_sg.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_sg.add_argument("--use-voronoi-lfs", action="store_true")
    p_sg.add_argument(
        "--cascadic-dwr",
        action="store_true",
        help="Run p=1 coarse screening -> Reciprocal DWR -> Rust NVB -> p=2 signoff",
    )
    p_sg.add_argument(
        "--max-delta-s",
        type=float,
        default=None,
        help="Enable multi-pass 3D H(curl)+NVB AMR converging when max|Delta S| <= threshold",
    )
    p_sg.add_argument(
        "--max-amr-passes",
        type=int,
        default=4,
        help="Maximum adaptive refinement passes when --max-delta-s is set (default: 4)",
    )
    p_sg.add_argument(
        "--hybrid-hp",
        action="store_true",
        help="Enable conformal hybrid p=1/p=2 H(curl) subspace for 3D layout_ir solves",
    )
    p_sg.add_argument(
        "--curved-p2",
        action="store_true",
        help="Project cylindrical coax/via edge midpoints onto exact P2 analytic arcs",
    )
    p_sg.add_argument(
        "--cma",
        type=int,
        default=0,
        help="Compute N RWG Characteristic Mode Analysis modes on conductor surface",
    )
    p_sg.add_argument(
        "--cma-out",
        type=str,
        default=None,
        help="Optional output JSON path for RWG CMA report",
    )
    p_sg.add_argument(
        "--cma-tags",
        type=str,
        default=None,
        help="Optional comma-separated surface tags for CMA conductor selection (e.g. '13')",
    )
    p_sg.add_argument(
        "--renorm-ohm",
        type=str,
        default=None,
        help=(
            "Target port renormalization Z0 in Ohms (positive float) or 'modal' to keep "
            "modal waveport normalization (defaults to spec z_ref_ohm=None / modal)"
        ),
    )
    p_sg.add_argument("--out", type=str, default=None)
    p_sg.add_argument("--report", type=str, default=None)
    p_sg.add_argument("--manifest", type=str, default=None)
    p_sg.add_argument("--rfpack", type=str, default=None)
    p_sg.add_argument("--adjoint", action="store_true")
    p_sg.add_argument("--gradients-out", type=str, default=None)
    p_sg.add_argument("--farfield", type=str, default=None)
    p_sg.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
        ),
        default="auto",
    )
    p_sg.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_sg.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_sg.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_sg.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sg.add_argument("--json", action="store_true")

    p_sb = sub.add_parser(
        "solve-board",
        help="Board-level 2.5D triangular prism FEM + DC-anchored Krylov + Poynting audit",
    )
    p_sb.add_argument(
        "--case",
        choices=(
            "microstrip_50ohm",
            "stripline_50ohm",
            "coupled_filter",
            "waveguide_prism",
            "cpwg_50ohm",
            "diff_microstrip_100ohm",
        ),
        default="microstrip_50ohm",
    )
    p_sb.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON board spec overrides (run `rfauto-helm schema --target board` "
            "or see examples/specs/board_microstrip_min.json)"
        ),
    )
    p_sb.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help=(
            "Optional .kicad_pcb / .gds / .oas / .xml / .cvg (IPC-2581) layout cleaned via "
            "i_overlay for 2.5D prism solve"
        ),
    )
    p_sb.add_argument(
        "--ports-out",
        type=str,
        default=None,
        help="Optional output JSON path for auto-generated net-aware layout_ports.json",
    )
    p_sb.add_argument("--f-start", type=float, default=0.0)
    p_sb.add_argument("--f-stop", type=float, default=20.0e9)
    p_sb.add_argument("--n-freqs", type=int, default=51)
    p_sb.add_argument("--max-anchors", type=int, default=8)
    p_sb.add_argument("--use-voronoi-lfs", action="store_true")
    p_sb.add_argument("--out", type=str, default=None, help="Optional output Touchstone .s2p")
    p_sb.add_argument("--poynting-out", type=str, default=None, help="Optional poynting_audit.json")
    p_sb.add_argument(
        "--noise-out",
        type=str,
        default=None,
        help=(
            "Optional passive isothermal Bosma thermal noise correlation matrix JSON "
            "(k_B*T0*(I-S*S^H) only; rejects non-passive networks; excludes active NF)"
        ),
    )
    p_sb.add_argument(
        "--spice-out",
        type=str,
        default=None,
        help="Optional opt-in passive G-C SPICE .subckt export (never mutates .sNp)",
    )
    p_sb.add_argument("--adjoint", action="store_true")
    p_sb.add_argument("--gradients-out", type=str, default=None)
    p_sb.add_argument(
        "--sensitivity-map",
        type=str,
        default=None,
        help="Optional output JSON for zero-extra-solve reciprocal adjoint sensitivity ranking",
    )
    p_sb.add_argument(
        "--emit-layout-patch",
        type=str,
        default=None,
        help=(
            "Optional output JSON path for DRC-bounded KiCad trace-segment edge-shift patch "
            "(when --layout-file is provided)"
        ),
    )
    p_sb.add_argument(
        "--smd-bind",
        action="append",
        default=None,
        help=(
            "Bind KiCad 2-terminal SMD refdes to real vendor .s2p or tunable R/L/C via N-port "
            "Schur cascade (e.g. 'C1=cap.s2p', 'L1=2.2nH', or JSON mapping/file; repeatable)"
        ),
    )
    p_sb.add_argument(
        "--smd-tune",
        action="store_true",
        help=(
            "Run millisecond analytical-gradient Schur matching optimization on tunable "
            "SMD bindings"
        ),
    )
    p_sb.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sb.add_argument(
        "--optimize",
        action="store_true",
        help="Run DRC-guarded reduced-model optimization with complex-frequency homotopy annealing",
    )
    p_sb.add_argument(
        "--homotopy-alpha",
        type=float,
        default=None,
        help="Initial complex-frequency artificial damping alpha (rad/s); anneals to 0.0",
    )
    p_sb.add_argument(
        "--etch-corners-um",
        type=float,
        default=None,
        help="Evaluate & optimize 3-corner (-Delta, 0, +Delta) etch Minimax (um)",
    )
    p_sb.add_argument(
        "--etch-out-dir",
        type=str,
        default=None,
        help="Optional output directory for 3-corner .s2p & corner_manifest.json",
    )
    p_sb.add_argument(
        "--rfjit-cache-dir",
        type=str,
        default=None,
        help="Optional content-addressed .rfjit mmap cache directory for background Schur blocks",
    )
    p_sb.add_argument("--solver-hints", type=str, default=None)
    p_sb.add_argument("--contract-mask", type=str, default=None)
    p_sb.add_argument("--rfpack", type=str, default=None)
    p_sb.add_argument("--json", action="store_true")

    p_hb = sub.add_parser(
        "solve-hb",
        help=(
            "Clean-room multi-port Piecewise Harmonic Balance (built-in Shockley diode / Angelov "
            "HEMT + OSDI v0.3/v0.4 dynamic compact models + external .sNp + Smith-chart Load-Pull)"
        ),
    )
    p_hb.add_argument(
        "--case",
        choices=(
            "diode_mixer_match",
            "hemt_pa_match",
            "doherty_pa_match",
            "balanced_pa_match",
        ),
        default="hemt_pa_match",
    )
    p_hb.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec with Y_EM/S_EM "
            "(run `rfauto-helm schema --target hb` or see examples/specs/hb_diode_min.json)"
        ),
    )
    p_hb.add_argument(
        "--osdi-lib",
        type=str,
        default=None,
        help="Optional OSDI v0.3/v0.4 shared library path (.osdi/.dll/.so/.dylib)",
    )
    p_hb.add_argument(
        "--osdi-model",
        type=str,
        default=None,
        help="Optional model name inside --osdi-lib (defaults to descriptor 0)",
    )
    p_hb.add_argument(
        "--osdi-params",
        type=str,
        default=None,
        help="Optional OSDI parameter overrides as JSON object or 'k=v,k2=v2'",
    )
    p_hb.add_argument(
        "--em-snp",
        type=str,
        default=None,
        help="Optional external Touchstone .sNp file for the linear EM matching network",
    )
    p_hb.add_argument(
        "--f0-ghz",
        type=float,
        default=None,
        help="Fundamental frequency in GHz (defaults to spec['f0_hz'] or 3.5 GHz)",
    )
    p_hb.add_argument(
        "--n-harmonics",
        type=int,
        default=None,
        help="Number of harmonics H >= 1 (defaults to spec['n_harmonics'] or 5)",
    )
    p_hb.add_argument("--pin-dbm", type=float, default=None)
    p_hb.add_argument(
        "--pin-sweep",
        type=str,
        default=None,
        help="Optional Pin sweep 'start:stop:step' or CSV dBm list for P1dB extraction",
    )
    p_hb.add_argument(
        "--two-tone-df-mhz",
        type=float,
        default=None,
        help="Optional two-tone spacing df (MHz) for genuine 2-tone quasi-periodic IMD3",
    )
    p_hb.add_argument(
        "--z-bb-ohm",
        type=float,
        default=None,
        help=(
            "Optional baseband envelope termination resistance Z_bb (Ohm) at df = f2 - f1 "
            "for 2-tone HB / Load-Pull"
        ),
    )
    p_hb.add_argument(
        "--load-pull",
        action="store_true",
        help=(
            "Run Smith-chart Load-Pull / Source-Pull with tangent continuation & adjoint gradients"
        ),
    )
    p_hb.add_argument(
        "--pull-mode",
        choices=("load", "source"),
        default="load",
        help="Termination pull mode when --load-pull is enabled (default: load)",
    )
    p_hb.add_argument(
        "--gamma-max",
        type=float,
        default=0.90,
        help="Maximum |Gamma| radius for --load-pull Smith grid (default: 0.90)",
    )
    p_hb.add_argument(
        "--lp-rings",
        type=int,
        default=6,
        help="Number of concentric Smith-chart rings for --load-pull (default: 6)",
    )
    p_hb.add_argument(
        "--lp-angles",
        type=int,
        default=16,
        help="Number of angular sectors per ring for --load-pull (default: 16)",
    )
    p_hb.add_argument(
        "--report",
        type=str,
        default=None,
        help="Optional zero-CDN interactive Smith-chart HTML report path (for --load-pull)",
    )
    p_hb.add_argument(
        "--rth-k-per-w",
        type=float,
        default=None,
        help="Enable electro-thermal self-heating with compact thermal resistance Rth (K/W)",
    )
    p_hb.add_argument(
        "--t-amb-c",
        type=float,
        default=None,
        help="Ambient temperature T_amb in deg C for electro-thermal HB/Load-Pull (default: 27.0)",
    )
    p_hb.add_argument(
        "--cth",
        type=float,
        default=None,
        help="Compact thermal capacitance Cth (J/K) for electro-thermal Foster/Cauer network",
    )
    p_hb.add_argument(
        "--thermal-topology",
        choices=("foster", "cauer"),
        default="foster",
        help="Compact thermal ladder topology (foster or cauer; default: foster)",
    )
    p_hb.add_argument("--adjoint", action="store_true")
    p_hb.add_argument(
        "--ndf-out",
        type=str,
        default=None,
        help="Optional output path for Platzker NDF JSON (rfauto-contract ndf-stability schema)",
    )
    p_hb.add_argument(
        "--xparam-out",
        type=str,
        default=None,
        help="Optional output path for phase-referenced PHD / X-parameters JSON",
    )
    p_hb.add_argument(
        "--autonomous",
        action="store_true",
        help=(
            "Run autonomous oscillator Kurokawa startup + augmented HB + Demir Floquet PPV "
            "phase noise (1/f^3 & 1/f^2)"
        ),
    )
    p_hb.add_argument(
        "--noise-out",
        type=str,
        default=None,
        help="Optional output path for cyclostationary PTV HB noise JSON",
    )
    p_hb.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce deterministic sequential reductions for bit-reproducible hashes",
    )
    p_hb.add_argument("--rfpack", type=str, default=None)
    p_hb.add_argument("--json", action="store_true")

    p_eig = sub.add_parser(
        "eigen",
        help="Extract complex resonant frequencies f_n and unloaded Q_u via sparse CORK/FEAST",
    )
    p_eig.add_argument(
        "--case",
        choices=(
            "cavity_2p5d",
            "wr90_waveguide",
            "combline_cavity",
            "microstrip_filter",
            "wr90_3d_fem",
            "parallel_plate_3d",
        ),
        default=None,
        help="Built-in 2.5D/3D resonant case (defaults to cavity_2p5d when --archetype omitted)",
    )
    p_eig.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
        ),
        default=None,
        help="Optional 3D RF geometry archetype instead of --case",
    )
    p_eig.add_argument("--spec", type=str, default=None, help="Optional JSON geometry spec")
    p_eig.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb/.xml/.cvg layout file imported to LayoutDesignIR",
    )
    p_eig.add_argument("--f-start", type=float, default=None, help="Lower search window bound (Hz)")
    p_eig.add_argument("--f-stop", type=float, default=None, help="Upper search window bound (Hz)")
    p_eig.add_argument("--n-modes", type=int, default=4, help="Maximum resonant modes to extract")
    p_eig.add_argument(
        "--method",
        choices=("auto", "cork", "feast"),
        default="auto",
        help="Nonlinear eigenvalue algorithm (cork or contour-integral feast; default: auto)",
    )
    p_eig.add_argument("--poly-deg", type=int, default=6, help="Chebyshev CORK degree (default: 6)")
    p_eig.add_argument(
        "--n-contour-pts",
        type=int,
        default=12,
        help="Quadrature points on complex frequency ellipse for FEAST (default: 12)",
    )
    p_eig.add_argument("--subspace-dim", type=int, default=None)
    p_eig.add_argument("--residual-tol", type=float, default=1.0e-8)
    p_eig.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_eig.add_argument("--seed", type=int, default=42)
    p_eig.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    p_eig.add_argument("--deterministic", action="store_true")
    p_eig.add_argument("--json", action="store_true")

    p_cam = sub.add_parser(
        "cam-equiv",
        help=(
            "Verify exact CAD-vs-CAM polygon XOR, boundary Hausdorff (um), scale/chirality, "
            "and multi-layer plated-via DC net connectivity LVS"
        ),
    )
    p_cam.add_argument("ref_layout", type=str, help="Reference CAD layout (.kicad_pcb/.xml/.json)")
    p_cam.add_argument(
        "cand_cam", type=str, help="Candidate CAM dir, .zip, .gbr/.gtl/.gbl, .dxf, or layout"
    )
    p_cam.add_argument(
        "--stackup",
        type=str,
        default=None,
        help="Optional JSON stackup / layer-map / port specification path",
    )
    p_cam.add_argument(
        "--copper-layers",
        action="append",
        default=None,
        help=(
            "Explicit copper layer filter (comma-separated or repeated) for DXF/Gerber "
            "candidates"
        ),
    )
    p_cam.add_argument(
        "--emit-cam-signoff",
        type=str,
        default=None,
        help="Optional output path for rfauto-contract cam-signoff manifest JSON",
    )
    p_cam.add_argument(
        "--tol-hausdorff-um",
        type=float,
        default=5.0,
        help="Maximum allowed boundary Hausdorff distance in micrometers (default: 5.0)",
    )
    p_cam.add_argument(
        "--tol-xor-ratio",
        type=float,
        default=1.0e-3,
        help="Maximum allowed per-layer XOR area ratio |A xor B| / |A| (default: 1e-3)",
    )
    p_cam.add_argument(
        "--align-origin",
        choices=("auto", "world", "bbox_center"),
        default="auto",
        help="Coordinate origin alignment policy (default: auto)",
    )
    p_cam.add_argument(
        "--out", type=str, default=None, help="Optional output equivalence JSON path"
    )
    p_cam.add_argument("--json", action="store_true")

    p_sch = sub.add_parser(
        "schema",
        help="Emit machine-readable JSON Schemas + minimal runnable examples for CLI --spec inputs",
    )
    p_sch.add_argument(
        "--target",
        choices=("board", "hb", "geom", "mesh", "all"),
        default="all",
        help="Spec target to emit JSON Schema + example for (default: all)",
    )
    p_sch.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path to write the JSON schema document",
    )
    p_sch.add_argument(
        "--json", action="store_true", help="Always emits JSON (accepted for parity)"
    )

    sub.add_parser("mcp", help="Run optional stdio MCP server (requires mcp>=1.2.0)")
    return p


def _normalize_negative_option_values(argv: Sequence[str] | None) -> list[str] | None:
    """Allow negative numeric ranges such as `--pin-sweep -16:18:4` cleanly in argparse."""
    if argv is None:
        return None
    raw = list(argv)
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--pin-sweep" and i + 1 < len(raw) and raw[i + 1].startswith("-"):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import contextlib
    import io
    import os

    for _stream in (sys.stdout, sys.stderr):
        if (
            not isinstance(_stream, io.StringIO)
            and hasattr(_stream, "reconfigure")
            and isinstance(getattr(_stream, "encoding", None), str)
            and _stream.encoding.lower().replace("-", "") != "utf8"
        ):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                _stream.reconfigure(errors="replace")

    parser = build_parser()
    norm_argv = _normalize_negative_option_values(
        sys.argv[1:] if argv is None else argv
    )

    _prev_det_env: dict[str, str | None] | None = None
    if norm_argv and "--deterministic" in norm_argv:
        _det_keys = (
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS",
        )
        _prev_det_env = {k: os.environ.get(k) for k in _det_keys}
        for _k in _det_keys:
            os.environ[_k] = "1"
    try:
        want_json = bool(norm_argv and "--json" in norm_argv)
        want_version = bool(
            norm_argv
            and ("--version" in norm_argv or "-V" in norm_argv)
            and set(norm_argv) <= {"--version", "-V", "--json"}
        )
        if want_version:
            if want_json:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "name": "rfauto-helm",
                            "version": __version__,
                            "engine_version": __version__,
                            "exit_code": 0,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"rfauto-helm {__version__}")
            return 0
        if want_json:
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            real_err = sys.stderr
            real_out = sys.stdout
            try:
                sys.stderr = err_buf
                sys.stdout = out_buf
                try:
                    args = parser.parse_args(norm_argv)
                    if not getattr(args, "command", None):
                        parser.error("the following arguments are required: command")
                except SystemExit as exc:
                    sys.stderr = real_err
                    sys.stdout = real_out
                    code = int(exc.code) if isinstance(exc.code, int) else 2
                    if code == 0:
                        help_txt = out_buf.getvalue().strip()
                        print(
                            json.dumps(
                                {
                                    "ok": True,
                                    "exit_code": 0,
                                    "help": help_txt,
                                    "engine_version": __version__,
                                },
                                indent=2,
                            )
                        )
                        return 0
                    msg = err_buf.getvalue().strip() or f"CLI argument error (exit {code})"
                    if msg:
                        print(msg, file=real_err)
                    print(json.dumps({"ok": False, "error": msg, "exit_code": code}))
                    return code
                try:
                    from rfauto_helm.backends.determinism import deterministic_execution

                    det_flag = bool(getattr(args, "deterministic", False)) or (
                        "--deterministic" in (norm_argv or ())
                    )
                    with deterministic_execution(det_flag):
                        rc = _dispatch_command(args)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr = real_err
                    sys.stdout = real_out
                    msg = f"{type(exc).__name__}: {exc}"
                    print(msg, file=real_err)
                    print(json.dumps({"ok": False, "error": msg, "exit_code": 2}))
                    return 2
            finally:
                sys.stderr = real_err
                sys.stdout = real_out
            out_txt = out_buf.getvalue()
            err_txt = err_buf.getvalue()
            if err_txt:
                real_err.write(err_txt)
            if out_txt:
                real_out.write(out_txt)
            elif rc != 0:
                msg = err_txt.strip() or f"Command failed with exit code {rc}"
                print(json.dumps({"ok": False, "error": msg, "exit_code": int(rc)}), file=real_out)
            return int(rc)
        args = parser.parse_args(norm_argv)
        if getattr(args, "show_version", False):
            print(f"rfauto-helm {__version__}")
            return 0
        if not getattr(args, "command", None):
            parser.error("the following arguments are required: command")
        from rfauto_helm.backends.determinism import deterministic_execution

        det_flag = bool(getattr(args, "deterministic", False)) or (
            "--deterministic" in (norm_argv or ())
        )
        with deterministic_execution(det_flag):
            return _dispatch_command(args)
    finally:
        if _prev_det_env is not None:
            for _k, _v in _prev_det_env.items():
                if _v is None:
                    os.environ.pop(_k, None)
                else:
                    os.environ[_k] = _v


def _dispatch_command(args: argparse.Namespace) -> int:
    if args.command == "info":
        return _cmd_info(args)
    if args.command == "plugins":
        return _cmd_plugins(args)
    if args.command == "self-test":
        return _cmd_self_test(args)
    if args.command == "audit-snp":
        return _cmd_audit_snp(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "audit-mesh":
        return _cmd_audit_mesh(args)
    if args.command == "solve-mesh":
        return _cmd_solve_mesh(args)
    if args.command == "corners":
        return _cmd_corners(args)
    if args.command == "deembed":
        return _cmd_deembed(args)
    if args.command == "mesh-gen":
        return _cmd_mesh_gen(args)
    if args.command == "solve-geom":
        return _cmd_solve_geom(args)
    if args.command == "solve-board":
        return _cmd_solve_board(args)
    if args.command == "solve-hb":
        return _cmd_solve_hb(args)
    if args.command == "eigen":
        return _cmd_eigen(args)
    if args.command == "cam-equiv":
        return _cmd_cam_equiv(args)
    if args.command == "schema":
        return _cmd_schema(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
