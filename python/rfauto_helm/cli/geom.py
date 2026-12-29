"""3D geometry, meshing, external Gmsh mesh & nonlinear eigen CLI handlers."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.cli.common import (
    _extract_port_impedance_telemetry,
    _parse_renorm_ohm,
    _write_touchstone_cli,
    resolve_spec_path,
)
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d, build_wr90_waveguide_2p5d
from rfauto_helm.io.text_io import get_peak_rss_mb, read_text_bom_safe
from rfauto_helm.report_html import write_sweep_report_html
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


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
    sm_backend = str(getattr(args, "backend", "auto") or "auto")
    sm_ooc = bool(getattr(args, "ooc", False))
    if sm_ooc and sm_backend == "auto":
        sm_backend = "mkl_pardiso_64_ooc"
    if sm_backend != "auto":
        from rfauto_helm.backends import select_backend

        try:
            _probe_bk = select_backend(sm_backend)
            if hasattr(_probe_bk, "close"):
                _probe_bk.close()
        except Exception as exc:  # noqa: BLE001
            print(f"Error selecting backend {sm_backend!r}: {exc}", file=sys.stderr)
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
                order_mode=str(getattr(args, "order", "2") or "2"),  # type: ignore[arg-type]
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Error building 3D FEM system from mesh: {exc}", file=sys.stderr)
            return 2
        max_rss_sm = getattr(args, "max_rss_mb", None)
        if max_rss_sm is not None:
            from rfauto_helm.limits import check_memory_budget

            check_memory_budget(
                int(sys_em.n_free_dofs),
                nnz=int(sys_em.n_free_dofs) * 24,
                max_rss_mb=float(max_rss_sm),
            )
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
        "basis_order_mode": str(getattr(args, "order", "2") or "2"),
        "hybrid_hp": mesh.get("hybrid_hp_stats"),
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
        raw_obj = json.loads(read_text_bom_safe(resolve_spec_path(spec_path)))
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
    order_mode: str = "2",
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
    contract_mask: str | Path | Mapping[str, Any] | None = None,
    baseline: str | Path | None = None,
) -> dict[str, Any]:
    """Run autonomous 3D RF geometry -> mesh -> p=2 sweep -> S-params (shared by CLI & MCP)."""
    t_cmd_0 = time.perf_counter()
    from rfauto_helm.backends import select_backend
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
    if hybrid_hp and str(order_mode) == "1":
        raise ValueError(
            "Conflicting options: --hybrid-hp cannot be combined with --order 1."
        )
    eff_order_mode = "mixed" if (hybrid_hp and str(order_mode) == "2") else str(order_mode)
    if eff_order_mode not in ("1", "mixed", "2"):
        raise ValueError(
            f"Unsupported order_mode {order_mode!r}; expected '1', 'mixed', or '2'."
        )
    if out_gradients and not compute_adjoint:
        raise ValueError("--gradients-out requires --adjoint")
    spec_dict_parsed: dict[str, Any] | None = None
    if isinstance(spec, Mapping):
        spec_dict_parsed = dict(spec)
    elif spec:
        from rfauto_helm.io.text_io import read_text_bom_safe

        raw_loaded = json.loads(read_text_bom_safe(resolve_spec_path(spec)))
        if isinstance(raw_loaded, dict):
            spec_dict_parsed = raw_loaded
    if archetype == "floquet_unit_cell" or (
        spec_dict_parsed is not None and spec_dict_parsed.get("archetype") == "floquet_unit_cell"
    ):
        from rfauto_helm.fem.operators.floquet import (
            BlochFloquetUnitCellSpec,
            solve_bloch_floquet_unit_cell,
        )

        raw_sp: dict[str, Any] = dict(spec_dict_parsed) if spec_dict_parsed is not None else {}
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
        probe_xz_raw = raw_sp.get("probe_xz_m")
        probe_xz = (
            (float(probe_xz_raw[0]), float(probe_xz_raw[1]))
            if isinstance(probe_xz_raw, (list, tuple)) and len(probe_xz_raw) == 2
            else None
        )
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
            conformal_patch_grid=bool(raw_sp.get("conformal_patch_grid", True)),
            n_harmonics_x=int(raw_sp.get("n_harmonics_x", 1)),
            n_harmonics_z=int(raw_sp.get("n_harmonics_z", 1)),
            feed_mode=str(raw_sp.get("feed_mode", "plane_wave")),
            probe_xz_m=probe_xz,
            probe_height_m=(
                float(raw_sp["probe_height_m"])
                if raw_sp.get("probe_height_m") is not None
                else None
            ),
            probe_z0_ohm=float(raw_sp.get("probe_z0_ohm", 50.0)),
            name=str(raw_sp.get("name", "floquet_unit_cell")),
        )
        fl_res = solve_bloch_floquet_unit_cell(
            fl_spec,
            freqs_fl,
            theta_deg=float(raw_sp.get("theta_deg", 0.0)),
            phi_deg=float(raw_sp.get("phi_deg", 0.0)),
            detect_scan_blindness=bool(raw_sp.get("detect_scan_blindness", False)),
            backend=str(backend or "auto"),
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
            "ok": True,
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
    sg_backend = str(backend or "auto")
    if ooc and sg_backend == "auto":
        sg_backend = "mkl_pardiso_64_ooc"
    if sg_backend != "auto":
        from rfauto_helm.backends import select_backend

        _probe_sg = select_backend(sg_backend)
        if hasattr(_probe_sg, "close"):
            _probe_sg.close()
    arch, target, def_range, max_er = _load_geometry_target(archetype, spec, layout_file)
    eff_renorm = _parse_renorm_ohm(renorm_ohm)
    if eff_renorm is not None:
        if arch in ("rect_waveguide_iris", "multilayer_microstrip", "coax_ogrid"):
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

    if baseline is not None:
        bp = Path(baseline)
        if not bp.is_file():
            raise FileNotFoundError(f"--baseline file not found: {baseline!r}")
    if max_delta_s is not None and (
        not math.isfinite(float(max_delta_s)) or float(max_delta_s) <= 0.0
    ):
        raise ValueError(f"--max-delta-s must be finite and > 0, got {max_delta_s!r}")
    want_ff = bool(compute_farfield) or bool(out_farfield)
    if want_ff and arch in ("rect_waveguide_iris", "coax_ogrid"):
        raise ValueError(
            f"--farfield requires an open Huygens box surface (not present on {arch!r})"
        )
    mode_freq = 0.5 * (f_start + f_stop)
    freqs = np.linspace(f_start, f_stop, n_f, dtype=np.float64)
    mask_g: dict[str, Any] | None = None
    tau_abs_per_freq_g: np.ndarray | None = None
    if contract_mask is not None:
        from rfauto_helm.solver.contract_mask import compute_band_tau_abs, load_contract_mask

        mask_g = load_contract_mask(contract_mask)
        tau_abs_per_freq_g = compute_band_tau_abs(freqs, mask_g, default_tau_abs=1e-3)
        eff_tau_min = float(np.min(tau_abs_per_freq_g)) if tau_abs_per_freq_g.size else 1e-3
    else:
        eff_tau_min = 1e-3
    cfg = SolverConfig(
        backend=sg_backend,  # type: ignore[arg-type]
        anchor_precision=str(anchor_precision or "auto"),  # type: ignore[arg-type]
        ooc_mode=2 if ooc else 0,
        ooc_max_core_mb=int(ooc_max_core_mb or 2000),
        gate=GateConfig(tau_abs=eff_tau_min, tau_res=2e-2),
        deterministic=bool(deterministic),
    )
    cascadic_summary: dict[str, Any] | None = None
    amr_summary: dict[str, Any] | None = None
    captured_fields: dict[str, np.ndarray] = {}
    t_load_0 = time.perf_counter()

    if cascadic_dwr and max_delta_s is not None:
        raise ValueError(
            "Conflicting options: --cascadic-dwr cannot be combined with --max-delta-s; "
            "choose one adaptive refinement mode."
        )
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
            enc_ir = str(getattr(target, "enclosure_kind", "pec") or "pec").strip().lower()
            if enc_ir == "febi":
                raise ValueError(
                    "cascadic_dwr/AMR is not supported for layout_ir with enclosure_kind='febi'; "
                    "run without --cascadic-dwr/--max-delta-s or use enclosure_kind='abc'|'pec'."
                )
            if target.lumped_elements:
                raise ValueError(
                    "cascadic_dwr/AMR is not supported for layout_ir with lumped_elements; "
                    "run without --cascadic-dwr/--max-delta-s."
                )
            if any(ly.dispersion_kind is not None for ly in target.layers):
                raise ValueError(
                    "cascadic_dwr/AMR is not supported for layout_ir with dispersive layers; "
                    "run without --cascadic-dwr/--max-delta-s."
                )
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
            tet_tags_c = np.asarray(mesh_c["tet_tags"], dtype=np.int64)
            if bool(np.any(tet_tags_c == 99)):
                mats_c[99] = MaterialSpec(eps_r=1.0, tan_delta=0.0)
            for k_dc, dc in enumerate(target.dielectric_cutouts):
                is_air_dc = (
                    abs(float(dc.eps_r) - 1.0) <= 1e-12 and abs(float(dc.tan_delta)) <= 1e-15
                )
                dc_tag = 99 if is_air_dc else (900 + k_dc)
                if dc_tag != 99 and bool(np.any(tet_tags_c == dc_tag)):
                    mats_c[dc_tag] = MaterialSpec(
                        eps_r=float(dc.eps_r), tan_delta=float(dc.tan_delta)
                    )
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
            tri_tags_c = np.asarray(mesh_c["tri_tags"], dtype=np.int64)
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
            if bool(np.any(tri_tags_c == 14)):
                bcs_c[14] = BoundarySpec(kind="abc")
            if bool(np.any(tri_tags_c == 15)):
                bcs_c[15] = BoundarySpec(kind="pec")
            if bool(np.any(tri_tags_c == 16)):
                bcs_c[16] = BoundarySpec(kind="pmc")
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
                hybrid_hp=bool(eff_order_mode == "mixed"),
                order_mode=eff_order_mode,
                curved_p2=bool(curved_p2),
            )
        else:
            sys_em, mesh = build_rf_system_from_spec(
                target,
                mode_freq_hz=mode_freq,
                port_freq_range_hz=(f_start, f_stop),
                curved_p2=bool(curved_p2),
                order_mode=eff_order_mode,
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
                capture_fields=want_ff,
                captured_fields_out=captured_fields if want_ff else None,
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
                tau_abs_per_freq=tau_abs_per_freq_g,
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
        amr_summary["convergence_note"] = (
            "final_delta_s measures inter-pass max|S_k - S_{k-1}|, "
            "not absolute error against an asymptotic reference."
        )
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
        if spec_dict_parsed is not None:
            spec_adj_modes = spec_dict_parsed.get("adjoint_modes")
            if spec_dict_parsed.get("objective_grad_s"):
                spec_obj_grad = str(spec_dict_parsed["objective_grad_s"])
            if spec_dict_parsed.get("adjoint_max_eval_freqs"):
                spec_max_eval_f = max(1, int(spec_dict_parsed["adjoint_max_eval_freqs"]))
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
            with ParametricMorphSession(sys_em, morpher, backend=sg_backend) as sess:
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
            bk_fb = select_backend(sg_backend)
            try:
                x_sol_fb, _, _ = sys_em.solve_febi_at_freq(f_res, shared_backend=bk_fb)
            finally:
                if hasattr(bk_fb, "close"):
                    bk_fb.close()
            x_free = np.asarray(x_sol_fb[:, 0], dtype=np.complex128)
        else:
            bk = select_backend(sg_backend)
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

    extra_warnings: list[str] = list(rec_final.warnings)
    if (cascadic_dwr or max_delta_s is not None) and eff_order_mode != "2":
        msg_ord = (
            f"--order {eff_order_mode} is overridden by full p=2 AMR/cascadic-dwr refinement."
        )
        extra_warnings.append(msg_ord)
        print(f"Warning: {msg_ord}", file=sys.stderr)
    if amr_summary is not None and not bool(amr_summary.get("converged", False)):
        msg_amr = (
            f"AMR did not reach max_delta_s={amr_summary.get('max_delta_s')} "
            f"(stopped_reason={amr_summary.get('stopped_reason')}, "
            f"final_delta_s={amr_summary.get('final_delta_s')})."
        )
        extra_warnings.append(msg_amr)
        print(f"Warning: {msg_amr}", file=sys.stderr)

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "engine_version": __version__,
        "archetype": arch,
        "basis_order_mode": eff_order_mode,
        "backend_name": acc.backend_name,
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
    if extra_warnings:
        payload["warnings"] = extra_warnings
    if adj_summary is not None:
        payload["adjoint"] = adj_summary
    if cascadic_summary is not None:
        payload["cascadic_dwr"] = cascadic_summary
    if amr_summary is not None:
        payload["adaptive_amr"] = amr_summary
        payload["amr_converged"] = bool(amr_summary.get("converged", False))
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
    from rfauto_helm.signoff.loss_waterfall import compute_loss_waterfall

    payload["loss_waterfall"] = compute_loss_waterfall(
        rec_final.s_params.freqs_hz, rec_final.s_params.s_matrix
    )
    if mask_g is not None:
        from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill

        payload["contract_mask_applied"] = True
        payload["contract_tau_abs_min"] = (
            float(np.min(tau_abs_per_freq_g)) if tau_abs_per_freq_g is not None else None
        )
        payload["fsi_early_kill"] = evaluate_fsi_early_kill(
            rec_final.s_params.freqs_hz, rec_final.s_params.s_matrix, mask_g
        )
    if baseline is not None:
        from rfauto_helm.signoff.regression_diff import compute_regression_diff

        payload["regression_diff"] = compute_regression_diff(
            baseline,
            rec_final.s_params.freqs_hz,
            rec_final.s_params.s_matrix,
            contract_mask=contract_mask,
        )
    acc.peak_rss_mb = max(acc.peak_rss_mb, get_peak_rss_mb())
    acc.finalize_e2e_wall_time(t_cmd_0)
    payload["accounting"] = acc.to_dict()
    return payload


def _cmd_solve_geom(args: argparse.Namespace) -> int:
    if bool(getattr(args, "dry_run", False)):
        from rfauto_helm.solver.preflight import preflight_spec

        pf_spec: dict[str, Any] = {}
        if args.spec:
            raw_pf = json.loads(read_text_bom_safe(resolve_spec_path(args.spec)))
            if isinstance(raw_pf, dict):
                pf_spec.update(raw_pf)
        if args.archetype is not None:
            pf_spec["archetype"] = args.archetype
        if args.f_start is not None:
            pf_spec["f_start_hz"] = float(args.f_start)
        if args.f_stop is not None:
            pf_spec["f_stop_hz"] = float(args.f_stop)
        pf_spec["n_freqs"] = int(args.n_freqs)
        pf = preflight_spec(
            pf_spec,
            mode="geom",
            layout_file=getattr(args, "layout_file", None),
            max_rss_mb=getattr(args, "max_rss_mb", None),
        )
        if args.json:
            print(json.dumps(pf, allow_nan=False, indent=2))
        else:
            print(
                f"Dry-run solve-geom: ok={pf['ok']}, est_dofs={pf['est_dofs']}, "
                f"tier={pf['wall_clock_tier']}, elapsed={pf['elapsed_ms']:.2f} ms"
            )
        return 0 if pf["ok"] else 2

    max_rss_sg = getattr(args, "max_rss_mb", None)
    if max_rss_sg is not None:
        from rfauto_helm.limits import check_memory_budget
        from rfauto_helm.solver.preflight import _estimate_dofs

        pf_sp_sg: dict[str, Any] = {}
        if args.spec:
            with __import__("contextlib").suppress(Exception):
                raw_s = json.loads(read_text_bom_safe(resolve_spec_path(args.spec)))
                if isinstance(raw_s, dict):
                    pf_sp_sg.update(raw_s)
        if args.archetype is not None:
            pf_sp_sg["archetype"] = args.archetype
        est_d, est_nz = _estimate_dofs("geom", pf_sp_sg, None)
        check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(max_rss_sg))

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
                order_mode=str(getattr(args, "order", "2") or "2"),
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
                contract_mask=getattr(args, "contract_mask", None),
                baseline=getattr(args, "baseline", None),
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Error building/solving 3D FEM system: {exc}", file=sys.stderr)
        return 2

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
            f"Solved {payload['archetype']}: {payload['n_free_dofs']} DOFs "
            f"({payload['n_freqs']} freqs) -> {payload['out']}"
        )
    return 0



def _resolve_eigen_operator(
    *,
    case: str | None = None,
    archetype: str | None = None,
    spec_path: str | None = None,
    layout_file: str | None = None,
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    copper_thickness_um: float = 17.0,
) -> tuple[str, tuple[Any, ...], Any, float, float, int, Any]:
    """Resolve `(label, components, coeff_fn, def_f_lo, def_f_hi, n_dofs, target)` for `eigen`."""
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
            target,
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
    return eff_case, comps, sys_em.coeff_fn, def_lo, def_hi, int(comps[0].shape[0]), None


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
        label, comps, coeff_fn, def_lo, def_hi, n_dofs, resolved_target = _resolve_eigen_operator(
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

            target_q = resolved_target
            arch_q = label
            if target_q is None:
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


