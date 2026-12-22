"""Zero-dependency CLI (`rfauto-helm`) with `--json` output and neutral §10 interchange."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm import __version__
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d, build_wr90_waveguide_2p5d
from rfauto_helm.io.neutral_contract import write_touchstone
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
            "boundaries": ["pec", "pmc", "waveport_affine_pod", "lumped_port", "abc", "huray_sibc"],
            "materials": ["isotropic", "anisotropic", "djordjevic_sarkar", "debye", "cfs_pml_eim"],
            "amr": ["rust_3d_red_green_conforming", "max_delta_s_loop"],
            "signoff": ["trl_deembed", "open_short_deembed", "mixed_mode", "kramers_kronig_audit"],
            "interchange": [
                "solve_mesh",
                "contract_mask_v1",
                "solver_hints_v1",
                "gradients_v1",
                "rfpack_v1",
                "corners_v1",
                "deembed_phase",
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

    # 1. Rust core check
    try:
        from rfauto_helm import _helm_core

        checks["rust_core"] = {"passed": True, "version": _helm_core.core_version()}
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

    freqs = np.linspace(8.2e9, 12.4e9, int(args.n_freqs), dtype=np.float64)
    cfg = SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))

    loaded_mask: dict[str, Any] | None = None
    tau_abs_per_freq: np.ndarray | None = None
    if getattr(args, "contract_mask", None):
        loaded_mask = load_contract_mask(args.contract_mask)
        tau_abs_per_freq = compute_band_tau_abs(
            freqs, loaded_mask, default_tau_abs=cfg.gate.tau_abs
        )

    seed_indices: list[int] | None = None
    hints_meta: dict[str, Any] | None = None
    if getattr(args, "solver_hints", None):
        seed_indices, cfg, hints_meta = apply_solver_hints(args.solver_hints, freqs, cfg)

    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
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
    if getattr(args, "gradients_out", None) and isinstance(
        rec.artifacts.get("adjoint_dS_dp"), dict
    ):
        t_io = time.perf_counter()
        grad_written = export_gradients_json(rec, args.gradients_out, case=args.case)
        acc.t_io_s += time.perf_counter() - t_io

    if args.out:
        t_io = time.perf_counter()
        write_touchstone(args.out, rec.s_params)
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
                touchstone_path=args.out if args.out else None,
                gradients_path=gp,
                contract_mask_path=args.contract_mask
                if getattr(args, "contract_mask", None)
                else None,
            )
        acc.t_io_s += time.perf_counter() - t_io

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "case": args.case,
        "accounting": acc.to_dict(),
    }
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


def _cmd_solve_mesh(args: argparse.Namespace) -> int:
    from rfauto_helm.fem.mesh_solver_3d import (
        BoundarySpec,
        MaterialSpec,
        build_general_3d_fem_from_tagged_mesh,
        read_tagged_gmsh_msh,
    )
    from rfauto_helm.io.rfpack import export_rfpack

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
        ports_cfg = json.loads(Path(args.ports).read_text(encoding="utf-8"))
        if not isinstance(ports_cfg, dict):
            raise ValueError("ports.json root must be a JSON object")
    except Exception as exc:  # noqa: BLE001
        print(f"Error loading mesh or ports spec: {exc}", file=sys.stderr)
        return 2

    mats: dict[int, MaterialSpec] = {}
    bcs: dict[int, BoundarySpec] = {}
    try:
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
        port_items = ports_cfg.get("ports", [])
        if not isinstance(port_items, list):
            raise ValueError("ports.json 'ports' must be a list")
        seen_port_indices: set[int] = set()
        for p_item in port_items:
            stag = int(p_item["surface_tag"])
            pid_raw = int(p_item.get("id", len(seen_port_indices) + 1))
            pidx = max(0, pid_raw - 1)
            if pidx in seen_port_indices:
                raise ValueError(f"Duplicate port id {pid_raw} in ports.json")
            seen_port_indices.add(pidx)
            mode_raw = str(p_item.get("mode", "tem_or_waveport")).lower()
            kind = "lumped_port" if mode_raw == "lumped_port" else "waveport"
            axis_raw = p_item.get("port_axis_dir")
            axis_dir = (
                (float(axis_raw[0]), float(axis_raw[1]), float(axis_raw[2]))
                if axis_raw is not None and len(axis_raw) == 3
                else None
            )
            z_ref = float(p_item["z0_ohm"]) if p_item.get("z0_ohm") is not None else None
            bcs[stag] = BoundarySpec(
                kind=kind,  # type: ignore[arg-type]
                port_index=pidx,
                z_ref_ohm=z_ref,
                port_axis_dir=axis_dir,
                lumped_width_m=float(p_item.get("lumped_width_m", 1.0)),
                lumped_height_m=float(p_item.get("lumped_height_m", 1.0)),
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Error parsing ports.json: {exc}", file=sys.stderr)
        return 2

    f_start = float(args.f_start)
    f_stop = float(args.f_stop)
    mode_freq = 0.5 * (f_start + f_stop)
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
    freqs = np.linspace(f_start, f_stop, int(args.n_freqs), dtype=np.float64)
    cfg = SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
        source=f"rfauto-helm:{__version__}:solve-mesh:{Path(args.mesh).name}",
    )
    out_ts = write_touchstone(args.out, rec.s_params)
    if args.report:
        write_sweep_report_html(
            args.report, rec, acc, title=f"rfauto-helm solve-mesh: {Path(args.mesh).name}"
        )
    if args.rfpack:
        export_rfpack(args.rfpack, rec, touchstone_path=out_ts)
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
                    "n_ports": int(sys_em.n_ports),
                    "n_freqs": int(freqs.size),
                    "touchstone_path": str(out_ts),
                    "accounting": acc.to_dict(),
                    "accuracy_certificate": rec.convergence.get("accuracy_certificate", {}),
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
        "n_ports": int(sys_em.n_ports),
        "out": str(out_ts),
        "accounting": acc.to_dict(),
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_freqs = max(3, int(args.n_freqs))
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

    # Deterministic per-port phase de-embedding: S'(f) = D(f) @ S(f) @ D(f), NO passivity clip!
    omega = 2.0 * np.pi * sp.freqs_hz[:, np.newaxis]  # (F, 1)
    d_vec = np.exp(1j * omega * delays_s[np.newaxis, :])  # (F, P)
    s_new = (d_vec[:, :, np.newaxis] * sp.s_matrix) * d_vec[:, np.newaxis, :]
    sp_out = SParamData(
        freqs_hz=sp.freqs_hz,
        s_matrix=s_new,
        port_z=sp.port_z,
        source=f"rfauto-helm:{__version__}:deembed:{Path(args.input).name}",
    )
    out_path = write_touchstone(args.out, sp_out)
    max_sv = float(np.max(np.linalg.svd(s_new, compute_uv=False))) if s_new.size > 0 else 0.0
    payload = {
        "schema_version": "3.0",
        "ok": True,
        "input": str(args.input),
        "out": str(out_path),
        "delay_ps": [float(d * 1e12) for d in delays_s],
        "passivity_max_sv": max_sv,
        "zero_silent_passivity_enforcement": True,
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"De-embedded {args.input} -> {out_path} (max_sv={max_sv:.6f})")
    return 0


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rfauto-helm", description="Clean-room EM sweep engine")
    sub = p.add_subparsers(dest="command", required=True)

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
    p_bm.add_argument("--n-freqs", type=int, default=101)
    p_bm.add_argument("--out", type=str, default=None)
    p_bm.add_argument("--report", type=str, default=None)
    p_bm.add_argument("--manifest", type=str, default=None)
    p_bm.add_argument("--adjoint", action="store_true")
    p_bm.add_argument("--gradients-out", type=str, default=None)
    p_bm.add_argument("--rfpack", type=str, default=None)
    p_bm.add_argument("--contract-mask", type=str, default=None)
    p_bm.add_argument("--solver-hints", type=str, default=None)
    p_bm.add_argument("--json", action="store_true")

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
    p_cn.add_argument("--out-dir", type=str, required=True)
    p_cn.add_argument("--json", action="store_true")

    p_de = sub.add_parser(
        "deembed", help="Deterministic per-port phase de-embedding (zero passivity enforcement)"
    )
    p_de.add_argument("input", type=str)
    p_de.add_argument("--delay-ps", type=str, required=True)
    p_de.add_argument("--out", type=str, required=True)
    p_de.add_argument("--json", action="store_true")

    sub.add_parser("mcp", help="Run optional stdio MCP server (requires mcp>=1.2.0)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
    if args.command == "solve-mesh":
        return _cmd_solve_mesh(args)
    if args.command == "corners":
        return _cmd_corners(args)
    if args.command == "deembed":
        return _cmd_deembed(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
