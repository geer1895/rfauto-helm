"""Comprehensive regression tests for rfauto-helm v2.14.0 zero-defect hardening.

Covers:
1. 2.5D full-width P2 distributed vertical current sheet (vertex 0.5*dl/W, bubble (1/6)*dl/W),
   flush 2D QTEM edge-port reuse, thick-air p_z=2 + copper transition split, and passivity.
2. 2.5D `max_tris` cap in Rust `snap_round_and_triangulate_2d_rs` and `else`-branch fallback.
3. FE-BI P0 (no `_R12_dense`), P1 (hoisted `_gram_cache`), P2 (`rebuild_for_k0` static cache
   reuse & exact parity vs fresh operator), P3 (anchor-LU right-preconditioned GMRES <= 1e-10).
4. Coax `curved_p2=True` unexcited parity skip threshold (`1e-11`) keeping 19-freq anchors at 3,
   plus `mesh_coax_ogrid` aspect-ratio `n_z` protection on elongated coax lines.
5. Floquet `BlochFloquetUnitCellSpec.patch_rects_xz` multi-rect/ring patch (`ms_ring_patch`),
   and `patch_antenna` CLI `feed_x_m` / `z0_ohm` spec aliases.
6. Version parity (`2.14.0`), byte-identical `SKILL.md` mirror, zero stray `.pyd`, zero `.vdot`.
"""

from __future__ import annotations

import ast
import hashlib
import math
import pathlib
import re

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, _helm_core
from rfauto_helm.cli import _load_geometry_target
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.operators.floquet import (
    BlochFloquetUnitCellSpec,
    solve_bloch_floquet_unit_cell,
)
from rfauto_helm.fem.prism_board_solver import (
    build_prism_board_from_layout_ir as build_layout_ir_board,
)
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec, mesh_coax_ogrid
from rfauto_helm.fem.symmetry_p2 import build_general_parity_subspaces
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
)
from rfauto_helm.radiation.febi_aca import FEBIBoundaryCoupler, RWGFEBIACAOperator
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _make_ms_board_ir(
    *, flush_ports: bool = True, air_h_m: float = 4.0e-3, axis: str = "z"
) -> LayoutDesignIR:
    """Build a minimal 50-Ohm microstrip LayoutDesignIR with thick air layer along `z` or `x`."""
    sub_h = 0.508e-3
    w_tr = 1.15e-3
    if axis == "x":
        x_span = 12.0e-3
        z_span = 10.0e-3
        z0 = 0.5 * (z_span - w_tr)
        z1 = 0.5 * (z_span + w_tr)
        px1 = 0.0 if flush_ports else 2.0e-3
        px2 = x_span if flush_ports else x_span - 2.0e-3
        tr = TraceRect(
            name="rf_line",
            layer_name="F.Cu",
            y_m=sub_h,
            x_min_m=0.0,
            x_max_m=x_span,
            z_min_m=z0,
            z_max_m=z1,
            net="RF",
        )
        ports = [
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(px1, 0.5 * z_span),
                ref_gnd_xz_m=(px1, 0.5 * z_span),
                y_m=sub_h,
                width_m=w_tr,
                orientation_deg=0.0,
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(px2, 0.5 * z_span),
                ref_gnd_xz_m=(px2, 0.5 * z_span),
                y_m=sub_h,
                width_m=w_tr,
                orientation_deg=0.0,
            ),
        ]
    else:
        x_span = 10.0e-3
        z_span = 12.0e-3
        x0 = 0.5 * (x_span - w_tr)
        x1 = 0.5 * (x_span + w_tr)
        pz1 = 0.0 if flush_ports else 2.0e-3
        pz2 = z_span if flush_ports else z_span - 2.0e-3
        tr = TraceRect(
            name="rf_line",
            layer_name="F.Cu",
            y_m=sub_h,
            x_min_m=x0,
            x_max_m=x1,
            z_min_m=0.0,
            z_max_m=z_span,
            net="RF",
        )
        ports = [
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.5 * x_span, pz1),
                ref_gnd_xz_m=(0.5 * x_span, pz1),
                y_m=sub_h,
                width_m=w_tr,
                orientation_deg=90.0,
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.5 * x_span, pz2),
                ref_gnd_xz_m=(0.5 * x_span, pz2),
                y_m=sub_h,
                width_m=w_tr,
                orientation_deg=90.0,
            ),
        ]
    return LayoutDesignIR(
        name=f"ms_v214_{axis}",
        x_span_m=x_span,
        z_span_m=z_span,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=sub_h, eps_r=3.48, tan_delta=0.0037),
            StackupLayer(
                name="air",
                y_bot_m=sub_h,
                y_top_m=sub_h + air_h_m,
                eps_r=1.0,
                tan_delta=0.0,
            ),
        ],
        traces=[tr],
        ports=ports,
    )


def test_v214_2p5d_p2_current_sheet_qtem_flush_and_thick_air_pz2() -> None:
    # 1. Small coupon (max_2d_tris=500 -> n_t <= 750): flush QTEM + p_z=2 + copper split
    ir_flush = _make_ms_board_ir(flush_ports=True, air_h_m=4.0e-3)
    model_q, _rcp_q = build_layout_ir_board(ir_flush, max_2d_tris=500)
    assert model_q.snap_meta["n_2d_tris"] <= 750
    assert model_q.snap_meta["n_qtem_edge_ports"] == 2
    assert 2 in model_q.snap_meta["z_layer_pz"]
    assert model_q.snap_meta["copper_transition_split"] is True

    freqs = np.linspace(1.0e9, 6.0e9, 5)
    for f_hz in freqs:
        s_mat = model_q.solve_direct_ruiz(float(f_hz), precision="c64_direct")["s"]
        max_sv = float(np.max(np.linalg.svd(s_mat, compute_uv=False)))
        assert max_sv <= 1.001, f"Flush QTEM board violated passivity at {f_hz}: {max_sv}"

    # 1b. Default clean coupon (poly_v <= 120, n_t <= 1200) also enables p_z=2 & copper split
    model_q_lg, _ = build_layout_ir_board(ir_flush)
    if model_q_lg.snap_meta["n_2d_tris"] <= 1200:
        assert 2 in model_q_lg.snap_meta["z_layer_pz"]
        assert model_q_lg.snap_meta["copper_transition_split"] is True
    else:
        assert 2 not in model_q_lg.snap_meta["z_layer_pz"]
        assert model_q_lg.snap_meta["copper_transition_split"] is False

    # 2. Interior ports use full-width P2 distributed vertical current sheet (with bubble DOFs!)
    ir_int = _make_ms_board_ir(flush_ports=False, air_h_m=4.0e-3)
    model_i, _rcp_i = build_layout_ir_board(ir_int, max_2d_tris=500)
    assert model_i.snap_meta["n_qtem_edge_ports"] == 0
    z_planes_i = np.array(
        [model_i.layers[0].z_bot_m] + [ly.z_top_m for ly in model_i.layers], dtype=np.float64
    )
    layer_pz_i = np.array([int(ly.p_z) for ly in model_i.layers], dtype=np.int64)
    cu_idx_i = [cp.plane_index for cp in model_i.copper_planes]
    cu_masks_i = [cp.tri_mask.astype(bool).tolist() for cp in model_i.copper_planes]
    raw_i = _helm_core.assemble_prism_2p5d_rs(
        model_i.verts_2d_m,
        model_i.tris,
        z_planes_i,
        layer_pz_i,
        cu_idx_i if cu_idx_i else None,
        cu_masks_i if cu_masks_i else None,
        [False] * len(model_i.layers),
    )
    n_v = int(raw_i["n_2d_verts"])
    lvd0 = raw_i["layer_vert_dofs"][0][0]
    vp = np.zeros(int(raw_i["n_vec_dofs"]), dtype=np.float64)
    vp[model_i.free_dofs] = np.asarray(model_i.port_vecs[0], dtype=np.float64)
    bubble_dofs = [int(d) for d in lvd0[n_v:]]
    vert_dofs = [int(d) for d in lvd0[:n_v]]
    bubble_sum = float(np.sum(vp[bubble_dofs]))
    vert_sum = float(np.sum(vp[vert_dofs]))
    # Exact P2 Galerkin weights: vertex sum = 1.0, midpoint bubble sum = 1/6 (when sheet uses edges)
    assert vert_sum == pytest.approx(1.0, rel=1e-6)
    assert bubble_sum == pytest.approx(1.0 / 6.0, rel=1e-6)

    for f_hz in freqs:
        s_mat = model_i.solve_direct_ruiz(float(f_hz), precision="c64_direct")["s"]
        max_sv = float(np.max(np.linalg.svd(s_mat, compute_uv=False)))
        assert max_sv <= 1.001, f"Interior P2 sheet violated passivity at {f_hz}: {max_sv}"

    # 3. Strict copper confinement: zero port weight leaks onto non-copper dielectric vertices!
    cu_verts_i: set[int] = set()
    for cp in model_i.copper_planes:
        cu_tris = model_i.tris[np.asarray(cp.tri_mask, dtype=bool)]
        cu_verts_i.update(int(v) for v in np.unique(cu_tris).tolist())
    assert cu_verts_i
    for p_idx in range(len(model_i.port_vecs)):
        vp_chk = np.zeros(int(raw_i["n_vec_dofs"]), dtype=np.float64)
        vp_chk[model_i.free_dofs] = np.asarray(model_i.port_vecs[p_idx], dtype=np.float64)
        for v_idx in range(n_v):
            d_v = int(lvd0[v_idx])
            if abs(float(vp_chk[d_v])) > 0.0:
                assert v_idx in cu_verts_i, f"Port {p_idx} leaked onto non-copper vertex {v_idx}"

    # 4. Low-frequency 0.5 GHz thru transmission |S21| > 0.98 (both Z and X orientations)
    s_05_z = model_i.solve_direct_ruiz(0.5e9, precision="c64_direct")["s"]
    assert abs(complex(s_05_z[1, 0])) > 0.98, f"Z-axis interior |S21|(0.5GHz)={abs(s_05_z[1, 0])}"
    s_05_qz = model_q.solve_direct_ruiz(0.5e9, precision="c64_direct")["s"]
    assert abs(complex(s_05_qz[1, 0])) > 0.98, f"Z-axis flush |S21|(0.5GHz)={abs(s_05_qz[1, 0])}"

    ir_flush_x = _make_ms_board_ir(flush_ports=True, air_h_m=4.0e-3, axis="x")
    model_qx, _rcp_qx = build_layout_ir_board(ir_flush_x)
    assert model_qx.snap_meta["n_qtem_edge_ports"] == 2
    s_05_qx = model_qx.solve_direct_ruiz(0.5e9, precision="c64_direct")["s"]
    assert abs(complex(s_05_qx[1, 0])) > 0.98, f"X-axis flush |S21|(0.5GHz)={abs(s_05_qx[1, 0])}"
    assert float(np.max(np.linalg.svd(s_05_qx, compute_uv=False))) <= 1.001

    ir_int_x = _make_ms_board_ir(flush_ports=False, air_h_m=4.0e-3, axis="x")
    model_ix, _rcp_ix = build_layout_ir_board(ir_int_x)
    assert model_ix.snap_meta["n_qtem_edge_ports"] == 0
    s_05_ix = model_ix.solve_direct_ruiz(0.5e9, precision="c64_direct")["s"]
    assert abs(complex(s_05_ix[1, 0])) > 0.98, f"X-axis interior |S21|(0.5GHz)={abs(s_05_ix[1, 0])}"


def test_v214_snap_round_max_tris_cap_and_else_fallback() -> None:
    polys = [
        [[0.002, 0.002], [0.008, 0.002], [0.008, 0.008], [0.002, 0.008]],
    ]
    # Strict tiny cap must raise RuntimeError cleanly rather than blowing up RAM
    with pytest.raises(RuntimeError, match="max_tris"):
        _helm_core.snap_round_and_triangulate_2d_rs(
            0.0, 0.01, 0.0, 0.01, polys, 1.0e-5, 1.8, 0, 22.0, 1.0e-7, False, 1.0, 4
        )
    # Invalid zero cap raises ValueError
    with pytest.raises(ValueError, match="max_tris"):
        _helm_core.snap_round_and_triangulate_2d_rs(
            0.0, 0.01, 0.0, 0.01, polys, 1.0e-5, 1.8, 0, 22.0, 1.0e-6, False, 1.0, 0
        )
    # Reasonable cap succeeds with tris <= max_tris
    res_ok = _helm_core.snap_round_and_triangulate_2d_rs(
        0.0, 0.01, 0.0, 0.01, polys, 1.0e-5, 1.8, 0, 22.0, 5.0e-6, False, 1.0, 300
    )
    assert int(np.asarray(res_ok["tris"]).shape[0]) <= 300

    # Else-branch budget cap triggers smooth fallback to rf_roi_adaptive_2p5d when exceeded
    ir = _make_ms_board_ir(flush_ports=False, air_h_m=2.0e-3)
    model_fb, rcp_fb = build_layout_ir_board(ir, max_2d_tris=16)
    assert model_fb.snap_meta["n_2d_tris"] <= 400
    assert model_fb.snap_meta["mesher"] in ("i_overlay_snap_cdt_2p5d", "rf_roi_adaptive_2p5d")
    assert "decimated_to_ram_budget" in rcp_fb


@pytest.mark.rust_ext
def test_v214_febi_p0_p1_p2_p3_parity_and_acceleration() -> None:
    spec = RectPatchAntennaSpec(enclosure_kind="febi", n_patch_x=2, n_patch_y=2)
    sys_em, _mesh = build_rf_system_from_spec(spec, mode_freq_hz=3.5e9)
    cplr: FEBIBoundaryCoupler = sys_em.febi_coupler
    assert cplr is not None

    # P0: _R12_dense is NOT precomputed
    assert cplr._R12_dense is None
    assert cplr._S22_dense is None

    # P1: Gram cache hoisted onto coupler and shared across frequencies
    op1 = cplr.get_operator(3.4e9)
    g1 = cplr._gram_cache
    assert g1 is not None
    op2 = cplr.get_operator(3.5e9)
    assert op2._gram_cache is g1
    assert op2.gram_matrices()[0] is op1.gram_matrices()[0]

    # P2: rebuild_for_k0 matches freshly constructed RWGFEBIACAOperator to machine precision
    k0_test = 2.0 * math.pi * 3.55e9 / 299_792_458.0
    op_rebuilt = op1.rebuild_for_k0(k0_test)
    op_fresh = RWGFEBIACAOperator(
        cplr.topo, k0_test, tol=cplr.tol, eta=cplr.eta, leaf_size=cplr.leaf_size, build_k=True
    )
    rng = np.random.default_rng(2140)
    v = rng.standard_normal(cplr.topo.n_edges) + 1j * rng.standard_normal(cplr.topo.n_edges)
    l_reb = op_rebuilt.matvec_L(v)
    l_fr = op_fresh.matvec_L(v)
    k_reb = op_rebuilt.matvec_K(v)
    k_fr = op_fresh.matvec_K(v)
    assert np.linalg.norm(l_reb - l_fr) / max(np.linalg.norm(l_fr), 1e-30) < 1e-12
    assert np.linalg.norm(k_reb - k_fr) / max(np.linalg.norm(k_fr), 1e-30) < 1e-12

    # P3: Anchor LU right-preconditioned GMRES inside +-15% band keeps max_rel_res <= 1e-10
    freqs = np.linspace(3.40e9, 3.60e9, 5, dtype=np.float64)
    rec, acc = run_unified_frequency_sweep(
        "febi", freqs, sys_em, config=SolverConfig(outer_tol=1.0e-10)
    )
    assert acc.max_rel_residual <= 1.0e-10
    assert rec.s_params.s_matrix.shape == (5, 1, 1)


def test_v214_coax_curved_p2_parity_skip_and_nz_aspect_guard() -> None:
    # 1. Default CoaxOGridSpec(curved_p2=True) skips all 3 unexcited parity subspaces
    spec = CoaxOGridSpec()
    sys_c, _mesh = build_rf_system_from_spec(spec, mode_freq_hz=10.0e9, curved_p2=True)
    invs = sys_c.detect_symmetry_involutions()
    subs = build_general_parity_subspaces(
        sys_c.semi_affine_components, sys_c.B, sys_c.B, invs, skip_unexcited=True
    )
    active_subs = [s for s in subs if s.components]
    assert len(active_subs) == 1, f"Expected 1 active subspace, got {len(active_subs)}"

    # 2. Elongated coax (length=50mm, n_z=6 -> ~21:1) triggers n_z guard under curved_p2=True
    spec_long = CoaxOGridSpec(length_m=0.050, n_z=6)
    mesh_flat, _, _ = mesh_coax_ogrid(spec_long, curved_p2=False)
    mesh_curved, _, _ = mesh_coax_ogrid(spec_long, curved_p2=True)
    assert mesh_curved["tets"].shape[0] > mesh_flat["tets"].shape[0]

    # Explicit small n_z=4 stays untouched for fast unit tests
    spec_small = CoaxOGridSpec(length_m=0.050, n_z=4)
    mesh_s_flat, _, _ = mesh_coax_ogrid(spec_small, curved_p2=False)
    mesh_s_curved, _, _ = mesh_coax_ogrid(spec_small, curved_p2=True)
    assert mesh_s_curved["tets"].shape[0] == mesh_s_flat["tets"].shape[0]


def test_v214_floquet_multi_rect_ring_patch_and_cli_aliases() -> None:
    # ms_ring_patch: 4 outer ring bars + 1 inner square patch
    dx = dz = 0.015
    t_ring = 0.0015
    outer_lo, outer_hi = 0.002, 0.013
    ring_rects = (
        (outer_lo, outer_hi, outer_lo, outer_lo + t_ring),
        (outer_lo, outer_hi, outer_hi - t_ring, outer_hi),
        (outer_lo, outer_lo + t_ring, outer_lo + t_ring, outer_hi - t_ring),
        (outer_hi - t_ring, outer_hi, outer_lo + t_ring, outer_hi - t_ring),
        (0.0055, 0.0095, 0.0055, 0.0095),
    )
    fl_spec = BlochFloquetUnitCellSpec(
        dx_m=dx,
        dz_m=dz,
        length_y_m=0.010,
        nx=4,
        ny=4,
        nz=4,
        sub_thickness_m=0.0016,
        sub_eps_r=3.5,
        grounded_slab=True,
        patch_rects_xz=ring_rects,
        n_harmonics_x=0,
        n_harmonics_z=0,
        name="ms_ring_patch",
    )
    fl_res = solve_bloch_floquet_unit_cell(fl_spec, np.array([10.0e9]), theta_deg=0.0)
    s_mat = fl_res["s_matrices"][0]
    assert np.all(np.isfinite(s_mat))
    assert float(np.max(np.linalg.svd(s_mat, compute_uv=False))) <= 1.001

    # CLI alias compatibility: feed_x_m & z0_ohm for patch_antenna
    arch, sp_pa, _fwin, _er = _load_geometry_target(
        "patch_antenna",
        {
            "patch_length_m": 0.008,
            "patch_width_m": 0.010,
            "feed_x_m": -0.0015,
            "z0_ohm": 75.0,
        },
    )
    assert arch == "patch_antenna"
    assert isinstance(sp_pa, RectPatchAntennaSpec)
    assert sp_pa.feed_inset_from_edge_m == pytest.approx(0.0025)
    assert sp_pa.z_ref_ohm == pytest.approx(75.0)
    assert sp_pa.resolved_feed_x_m() == pytest.approx(-0.0015)


def test_v214_version_mirror_and_hygiene_gates() -> None:
    assert __version__ == "2.14.0"
    assert rfauto_helm.__version__ == "2.14.0"
    assert _helm_core.core_version() == "2.14.0"

    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert re.search(r'^version\s*=\s*"2\.14\.0"', pyproject, re.M)
    assert re.search(r'^version\s*=\s*"2\.14\.0"', cargo, re.M)

    # Byte-identical SKILL.md mirrors
    s1 = (_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()

    # Zero stray _helm_core*.pyd under python/rfauto_helm/
    strays = list((_ROOT / "python" / "rfauto_helm").glob("_helm_core*.pyd"))
    assert len(strays) == 0, f"Stray .pyd files found: {strays}"

    # Zero .vdot AST nodes under python/rfauto_helm/
    vdot_hits = 0
    for py_file in (_ROOT / "python" / "rfauto_helm").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "vdot")
                or (isinstance(node.func, ast.Name) and node.func.id == "vdot")
            ):
                vdot_hits += 1
    assert vdot_hits == 0
