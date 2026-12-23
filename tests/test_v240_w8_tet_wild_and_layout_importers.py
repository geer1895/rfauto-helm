"""Wave W8 (`v2.4.0`, Contract `C-240-1`) Verification Suite:
1. Clean-room Apache-2.0 `tet_wild_3d.rs` (Van Oosterom-Strackee GWN parity `<= 1e-13` +
   floating-point envelope-constrained 3D tetrahedralization on watertight, non-watertight
   gap + self-intersecting, and multi-material box + embedded cylinder boolean domains,
   plus end-to-end strictly passive 3D `p=2` EM solves).
2. Upgraded pure-stdlib `layout_importers.py`:
   - Hierarchical GDSII (`SREF` reflect/mag/angle, `AREF` 2D arrays, `PATH` width/pathtype,
     cycle detection & instance-bomb guards);
   - SEMI P39 OASIS binary subset (`%SEMI-OASIS\\r\\n`, LEB128, `START`/`CELL`/`RECTANGLE`/
     `POLYGON`/`PATH`/`PLACEMENT`/`END`);
   - Full depth-guarded KiCad `.kicad_pcb` S-expression AST (`segment`, 3-point `arc`/`gr_arc`,
     `zone` `filled_polygon`, `footprint` SMD/THT `pad`, through/blind/buried `via`),
   all routed directly through both `spade` CDT 2.5D and `tet_wild_3d` 3D pipelines.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality
from rfauto_helm.fem.tet_wild_3d import (
    compute_gwn,
    compute_gwn_gold_ref,
    make_box_surface_mesh,
    make_cylinder_surface_mesh,
    merge_surface_meshes,
    tetrahedralize_surface_wild,
)
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    import_oasis_to_layout_ir,
    parse_kicad_sexpr,
    write_gdsii_hierarchical,
    write_oasis_subset,
)
from rfauto_helm.io.layout_ir import StackupLayer, build_layout_3d_system
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

pytestmark = pytest.mark.rust_ext


def _max_singular_value_over_band(s_mat: np.ndarray) -> float:
    return max(float(np.linalg.svd(s_mat[k], compute_uv=False)[0]) for k in range(s_mat.shape[0]))


def test_w8_gwn_rust_matches_fp64_gold_ref() -> None:
    """Rust `rayon` Van Oosterom-Strackee GWN matches pure-NumPy FP64 gold ref to `<= 1e-13`."""
    rng = np.random.default_rng(20261223)

    # 1. Watertight box
    vb, tb, _, _ = make_box_surface_mesh([0.0, 0.0, 0.0], [0.02, 0.01, 0.015])
    pts_box = np.vstack(
        [
            np.array([[0.01, 0.005, 0.0075], [0.03, 0.005, 0.0075], [-0.01, -0.01, -0.01]]),
            rng.uniform([-0.005, -0.005, -0.005], [0.025, 0.015, 0.020], size=(60, 3)),
        ]
    )
    w_rs = compute_gwn(pts_box, vb, tb, use_rust=True)
    w_gold = compute_gwn_gold_ref(pts_box, vb, tb)
    err_box = float(np.max(np.abs(w_rs - w_gold)))
    assert err_box <= 1e-13, f"GWN box parity failed: {err_box:.3e}"
    assert abs(w_rs[0] - 1.0) < 1e-13
    assert abs(w_rs[1]) < 1e-13
    assert abs(w_rs[2]) < 1e-13

    # 2. Watertight cylinder
    vc, tc, _, _ = make_cylinder_surface_mesh(
        (0.0, 0.0), (0.0, 0.01), 0.004, axis="y", n_segments=24
    )
    pts_cyl = rng.uniform([-0.006, -0.002, -0.006], [0.006, 0.012, 0.006], size=(50, 3))
    w_c_rs = compute_gwn(pts_cyl, vc, tc, use_rust=True)
    w_c_gold = compute_gwn_gold_ref(pts_cyl, vc, tc)
    err_cyl = float(np.max(np.abs(w_c_rs - w_c_gold)))
    assert err_cyl <= 1e-13, f"GWN cylinder parity failed: {err_cyl:.3e}"

    # 3. Non-watertight missing-face + self-intersecting surface
    tb_open = np.delete(tb, 6, axis=0)
    extra_v = np.array([[0.002, 0.005, 0.004], [0.018, 0.005, 0.006], [0.010, 0.009, 0.005]])
    v_mix = np.vstack([vb, extra_v])
    t_mix = np.vstack([tb_open, np.array([[8, 9, 10]], dtype=np.int64)])
    w_m_rs = compute_gwn(pts_box, v_mix, t_mix, use_rust=True)
    w_m_gold = compute_gwn_gold_ref(pts_box, v_mix, t_mix)
    err_mix = float(np.max(np.abs(w_m_rs - w_m_gold)))
    assert err_mix <= 1e-13, f"GWN open/self-intersecting parity failed: {err_mix:.3e}"
    assert w_m_rs[0] > 0.5 and w_m_rs[1] < 0.5


def test_w8_tet_wild_three_geometry_benchmarks_and_3d_em_solve() -> None:
    """Verify watertight, non-watertight+self-intersecting, and multi-material box+cylinder
    through `tet_wild_3d.rs` -> `audit_tet_mesh_quality` -> strictly passive 3D `p=2` EM solve.
    """
    a, b, length = 0.02286, 0.01016, 0.018
    freqs = np.array([9.5e9, 10.0e9, 10.5e9], dtype=np.float64)
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }

    # --- Benchmark 1a: Watertight WR-90 box + 3D p=2 waveport solve ---
    vb, tb, rb, tgb = make_box_surface_mesh([0.0, 0.0, 0.0], [a, b, length], region_id=1)
    mesh_wt = tetrahedralize_surface_wild(
        vb,
        tb,
        surf_region_ids=rb,
        surf_tri_tags=tgb,
        grid_res=(4, 2, 4),
        n_refine_levels=0,
        pad_fraction=0.1,
        smooth_iters=1,
    )
    assert mesh_wt["mesher_backend"] == "tet_wild_3d_rs"
    assert mesh_wt["n_inverted"] == 0
    assert mesh_wt["n_hanging_nodes"] == 0
    qa_wt = audit_tet_mesh_quality(mesh_wt, f_max_hz=11.0e9, max_eps_r=1.0)
    assert qa_wt["passed"] and qa_wt["n_inverted"] == 0 and qa_wt["n_hanging_nodes"] == 0
    assert abs(mesh_wt["total_volume_m3"] - a * b * length) / (a * b * length) < 1e-11

    sys_wt = build_general_3d_fem_from_tagged_mesh(
        mesh_wt,
        {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)},
        bcs,
        name="w8_wt_wr90",
        mode_freq_hz=10.0e9,
    )
    rec_wt, _ = run_unified_frequency_sweep("direct_anchor", freqs, sys_wt)
    s_wt = rec_wt.s_params.s_matrix
    assert _max_singular_value_over_band(s_wt) <= 1.0 + 1e-4
    assert float(np.max(np.abs(s_wt[:, 0, 1] - s_wt[:, 1, 0]))) < 1e-8
    assert float(np.min(np.abs(s_wt[:, 1, 0]))) > 0.98

    # --- Benchmark 1b: Watertight cylinder surface with envelope vertex snapping ---
    vc_only, tc_only, rc_only, tgc_only = make_cylinder_surface_mesh(
        (0.0, 0.0), (0.0, 0.012), 0.005, axis="z", n_segments=24, region_id=1, barrel_tag=10,
        cap_bot_tag=11, cap_top_tag=12
    )
    mesh_cyl = tetrahedralize_surface_wild(
        vc_only,
        tc_only,
        surf_region_ids=rc_only,
        surf_tri_tags=tgc_only,
        grid_res=(4, 4, 3),
        n_refine_levels=1,
        pad_fraction=0.08,
        smooth_iters=2,
    )
    assert mesh_cyl["n_inverted"] == 0 and mesh_cyl["n_hanging_nodes"] == 0
    assert mesh_cyl["n_vertices_snapped"] > 0
    qa_cyl = audit_tet_mesh_quality(mesh_cyl)
    assert qa_cyl["passed"] and qa_cyl["n_inverted"] == 0 and qa_cyl["n_hanging_nodes"] == 0

    # --- Benchmark 2: Non-watertight missing-face gap + self-intersecting triangles -> 3D solve ---
    tb_open = np.delete(tb, 6, axis=0)  # Open hole on y=b PEC wall
    tgb_open = np.delete(tgb, 6, axis=0)
    rb_open = np.delete(rb, 6, axis=0)
    # Inject 2 self-intersecting diagonal baffle triangles inside box
    extra_v = np.array(
        [
            [0.002, 0.005, 0.004],
            [0.020, 0.005, 0.008],
            [0.011, 0.009, 0.012],
            [0.011, 0.001, 0.012],
        ],
        dtype=np.float64,
    )
    v_nw = np.vstack([vb, extra_v])
    t_nw = np.vstack([tb_open, np.array([[8, 9, 10], [8, 10, 11]], dtype=np.int64)])
    r_nw = np.concatenate([rb_open, np.array([1, 1], dtype=np.int64)])
    tg_nw = np.concatenate([tgb_open, np.array([10, 10], dtype=np.int64)])

    mesh_nw = tetrahedralize_surface_wild(
        v_nw,
        t_nw,
        surf_region_ids=r_nw,
        surf_tri_tags=tg_nw,
        grid_res=(4, 2, 4),
        n_refine_levels=1,
        pad_fraction=0.1,
        smooth_iters=2,
    )
    assert mesh_nw["n_inverted"] == 0 and mesh_nw["n_hanging_nodes"] == 0
    qa_nw = audit_tet_mesh_quality(mesh_nw, f_max_hz=11.0e9, max_eps_r=1.0)
    assert qa_nw["passed"] and qa_nw["n_inverted"] == 0 and qa_nw["n_hanging_nodes"] == 0

    sys_nw = build_general_3d_fem_from_tagged_mesh(
        mesh_nw,
        {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)},
        bcs,
        name="w8_nw_wr90",
        mode_freq_hz=10.0e9,
    )
    rec_nw, _ = run_unified_frequency_sweep(
        "direct_anchor", np.array([10.0e9], dtype=np.float64), sys_nw
    )
    s_nw = rec_nw.s_params.s_matrix
    assert _max_singular_value_over_band(s_nw) <= 1.0 + 1e-4
    assert float(np.max(np.abs(s_nw[:, 0, 1] - s_nw[:, 1, 0]))) < 1e-8

    # --- Benchmark 3: Multi-material outer box (tag=1) + embedded dielectric cylinder (tag=2) ---
    vc, tc, rc, tgc = make_cylinder_surface_mesh(
        (0.5 * a, 0.5 * length),
        (0.0, b),
        0.0032,
        axis="y",
        n_segments=24,
        region_id=2,
        barrel_tag=20,
    )
    v_mm, t_mm, r_mm, tg_mm = merge_surface_meshes([(vb, tb, rb, tgb), (vc, tc, rc, tgc)])
    mesh_mm = tetrahedralize_surface_wild(
        v_mm,
        t_mm,
        surf_region_ids=r_mm,
        surf_tri_tags=tg_mm,
        grid_res=(5, 2, 4),
        n_refine_levels=1,
        pad_fraction=0.0,
        boolean_mode="union_priority",
        region_priority=[1, 2],
        smooth_iters=2,
    )
    assert mesh_mm["n_inverted"] == 0 and mesh_mm["n_hanging_nodes"] == 0
    qa_mm = audit_tet_mesh_quality(mesh_mm, f_max_hz=11.0e9, max_eps_r=6.0)
    assert qa_mm["passed"] and qa_mm["n_inverted"] == 0 and qa_mm["n_hanging_nodes"] == 0
    assert int(np.sum(mesh_mm["tet_tags"] == 1)) > 0
    assert int(np.sum(mesh_mm["tet_tags"] == 2)) > 0

    mats_mm = {
        1: MaterialSpec(eps_r=1.0, tan_delta=0.0),
        2: MaterialSpec(eps_r=6.0, tan_delta=0.002),
    }
    sys_mm = build_general_3d_fem_from_tagged_mesh(
        mesh_mm, mats_mm, bcs, name="w8_mm_post_wr90", mode_freq_hz=10.0e9
    )
    rec_mm, _ = run_unified_frequency_sweep("direct_anchor", freqs, sys_mm)
    s_mm = rec_mm.s_params.s_matrix
    assert _max_singular_value_over_band(s_mm) <= 1.0 + 1e-4
    assert float(np.max(np.abs(s_mm[:, 0, 1] - s_mm[:, 1, 0]))) < 1e-8
    # Dielectric cylinder post produces genuine physical reflection compared to empty waveguide
    assert float(np.max(np.abs(s_mm[:, 0, 0]))) > 0.05

    # Also test boolean difference (box minus cylinder)
    mesh_diff = tetrahedralize_surface_wild(
        v_mm,
        t_mm,
        surf_region_ids=r_mm,
        surf_tri_tags=tg_mm,
        grid_res=(5, 2, 4),
        n_refine_levels=1,
        pad_fraction=0.0,
        boolean_mode="difference",
        region_priority=[1, 2],
        smooth_iters=1,
    )
    assert mesh_diff["n_inverted"] == 0 and mesh_diff["n_hanging_nodes"] == 0
    assert mesh_diff["total_volume_m3"] < 0.96 * (a * b * length)


def test_w8_hierarchical_gdsii_sref_aref_path_guards_and_3d_solve(tmp_path: Path) -> None:
    """Verify hierarchical GDSII (`SREF` mirror/mag/rot, `AREF`, `PATH`) + cycle/bomb guards
    + direct `spade` & `tet_wild_3d` 3D EM solves.
    """
    layers = [
        StackupLayer("substrate", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    gds_hier = tmp_path / "hier_rf.gds"
    write_gdsii_hierarchical(
        gds_hier,
        {
            "STUB": {
                "boundaries": [(1, [(0.0, 0.0), (0.0008, 0.0), (0.0008, 0.0006), (0.0, 0.0006)])],
                "paths": [
                    {
                        "layer": 1,
                        "pts": [(0.0, 0.0003), (0.0012, 0.0003)],
                        "width_m": 0.0004,
                        "pathtype": 2,
                    }
                ],
            },
            "PAIR": {
                "srefs": [
                    {
                        "sname": "STUB",
                        "xy": (0.0, 0.0),
                        "reflect_x": False,
                        "mag": 1.0,
                        "angle_deg": 0.0,
                    },
                    {
                        "sname": "STUB",
                        "xy": (0.0020, 0.0015),
                        "reflect_x": True,
                        "mag": 1.0,
                        "angle_deg": 90.0,
                    },
                ]
            },
            "TOP": {
                "paths": [
                    {
                        "layer": 1,
                        "pts": [(0.0012, 0.0), (0.0012, 0.0080)],
                        "width_m": 0.0010,
                        "pathtype": 0,
                    }
                ],
                "arefs": [
                    {
                        "sname": "PAIR",
                        "cols": 2,
                        "rows": 2,
                        "p0": (0.0, 0.0010),
                        "p1": (0.0040, 0.0010),
                        "p2": (0.0, 0.0060),
                    }
                ],
            },
        },
    )
    ir = import_gdsii_to_layout_ir(
        gds_hier, {1: 0.000508}, layers, name="gds_hier_rf", margin_x_m=0.0020
    )
    # 2x2 AREF * 2 SREFs = 8 boundary rectangles + 8 stub paths + 1 top main feed path = 9 TracePoly
    assert len(ir.traces) == 8
    assert len(ir.trace_polys) == 9
    assert ir.x_span_m > 0.006 and ir.z_span_m >= 0.0079

    # Cycle detection guard
    gds_cyc = tmp_path / "cyclic.gds"
    write_gdsii_hierarchical(
        gds_cyc,
        {
            "A": {"srefs": [{"sname": "B", "xy": (0.0, 0.0)}]},
            "B": {"srefs": [{"sname": "A", "xy": (0.0, 0.0)}]},
        },
    )
    with pytest.raises(ValueError, match="Cyclic"):
        import_gdsii_to_layout_ir(gds_cyc, {1: 0.000508}, layers)

    # Instance bomb guard
    gds_bomb = tmp_path / "bomb.gds"
    write_gdsii_hierarchical(
        gds_bomb,
        {
            "LEAF": {"boundaries": [(1, [(0.0, 0.0), (0.001, 0.0), (0.001, 0.001), (0.0, 0.001)])]},
            "TOP": {
                "arefs": [
                    {
                        "sname": "LEAF",
                        "cols": 40,
                        "rows": 40,
                        "p0": (0.0, 0.0),
                        "p1": (0.04, 0.0),
                        "p2": (0.0, 0.04),
                    }
                ]
            },
        },
    )
    with pytest.raises(ValueError, match="safety limit"):
        import_gdsii_to_layout_ir(gds_bomb, {1: 0.000508}, layers, max_expanded_instances=500)

    # Route a clean hierarchical GDSII PATH microstrip straight through spade AND tet_wild_3d
    gds_ms = tmp_path / "gds_path_ms.gds"
    write_gdsii_hierarchical(
        gds_ms,
        {
            "LINE": {
                "paths": [
                    {
                        "layer": 1,
                        "pts": [(0.0, 0.0), (0.0, 0.008)],
                        "width_m": 0.0011,
                        "pathtype": 0,
                    }
                ]
            },
            "TOP": {"srefs": [{"sname": "LINE", "xy": (0.0025, 0.0)}]},
        },
    )
    ir_ms = import_gdsii_to_layout_ir(
        gds_ms, {1: 0.000508}, layers, name="gds_path_ms", margin_x_m=0.0025
    )
    assert len(ir_ms.trace_polys) == 1

    freqs = np.array([4.0e9, 6.0e9], dtype=np.float64)
    for mesher_kind in ("spade", "tet_wild_3d"):
        sys_em, mesh = build_layout_3d_system(
            ir_ms, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher=mesher_kind
        )
        qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.48)
        assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
        rec, _ = run_unified_frequency_sweep("direct_anchor", freqs, sys_em)
        assert _max_singular_value_over_band(rec.s_params.s_matrix) <= 1.0 + 1e-4


def test_w8_oasis_subset_roundtrip_and_3d_solve(tmp_path: Path) -> None:
    """Verify SEMI P39 OASIS binary subset reader/writer round-trip & 3D EM solves."""
    layers = [
        StackupLayer("substrate", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    bad_file = tmp_path / "not_oasis.oas"
    bad_file.write_bytes(b"NOT_OASIS_STREAM")
    with pytest.raises(ValueError, match="magic header"):
        import_oasis_to_layout_ir(bad_file, {1: 0.000508}, layers)

    oas_path = tmp_path / "rf_filter.oas"
    write_oasis_subset(
        oas_path,
        {
            "RESONATOR": {
                "rectangles": [(1, 0.0, 0.0, 0.0008, 0.0012)],
                "polygons": [
                    (1, [(0.0010, 0.0), (0.0016, 0.0003), (0.0014, 0.0010), (0.0010, 0.0008)])
                ],
            },
            "TOP": {
                "paths": [
                    {
                        "layer": 1,
                        "pts": [(0.0020, 0.0), (0.0020, 0.0080)],
                        "width_m": 0.0010,
                    }
                ],
                "placements": [
                    {
                        "cell": "RESONATOR",
                        "xy": (0.0004, 0.0025),
                        "reflect_x": False,
                        "mag": 1.0,
                        "angle_deg": 0.0,
                    },
                    {
                        "cell": "RESONATOR",
                        "xy": (0.0042, 0.0055),
                        "reflect_x": True,
                        "mag": 1.0,
                        "angle_deg": 90.0,
                    },
                ],
            },
        },
        dbu_per_um=1000.0,
    )
    ir_oas = import_oasis_to_layout_ir(
        oas_path, {1: 0.000508}, layers, name="oasis_rf", margin_x_m=0.0020
    )
    # 2 placed rectangles + 2 placed non-rect polygons + 1 top path = 2 traces, 3 trace_polys
    assert len(ir_oas.traces) == 2
    assert len(ir_oas.trace_polys) == 3

    # Clean OASIS microstrip -> spade AND tet_wild_3d 3D solve
    oas_ms = tmp_path / "oasis_ms.oas"
    write_oasis_subset(
        oas_ms,
        {
            "TOP": {
                "rectangles": [(1, 0.0, 0.0, 0.0011, 0.0080)],
            }
        },
    )
    ir_ms = import_oasis_to_layout_ir(
        oas_ms, {1: 0.000508}, layers, name="oasis_ms", margin_x_m=0.0025
    )
    assert len(ir_ms.traces) == 1
    assert math.isclose(ir_ms.traces[0].x_max_m - ir_ms.traces[0].x_min_m, 0.0011, rel_tol=1e-6)
    assert math.isclose(ir_ms.traces[0].z_max_m - ir_ms.traces[0].z_min_m, 0.0080, rel_tol=1e-6)

    for mesher_kind in ("spade", "tet_wild_3d"):
        sys_em, mesh = build_layout_3d_system(
            ir_ms, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher=mesher_kind
        )
        qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.48)
        assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
        rec, _ = run_unified_frequency_sweep(
            "direct_anchor", np.array([5.0e9], dtype=np.float64), sys_em
        )
        assert _max_singular_value_over_band(rec.s_params.s_matrix) <= 1.0 + 1e-4


def test_w8_kicad_sexpr_ast_zones_arcs_pads_blind_buried_vias_and_3d_solve(
    tmp_path: Path,
) -> None:
    """Verify depth-guarded KiCad S-expr AST parser (zones, 3-pt arcs, SMD/THT pads,
    through/blind/buried vias) + direct `spade` & `tet_wild_3d` 3D solves.
    """
    # Depth guard & syntax error checks
    with pytest.raises(ValueError, match="nesting depth"):
        parse_kicad_sexpr("(" * 150 + ")" * 150, max_depth=64)
    with pytest.raises(ValueError, match="Unbalanced"):
        parse_kicad_sexpr("(kicad_pcb ))")

    layers = [
        StackupLayer("core_bot", 0.0, 0.00035, eps_r=3.66, tan_delta=0.0037, tag=4),
        StackupLayer("core_mid", 0.00035, 0.00065, eps_r=3.66, tan_delta=0.0037, tag=3),
        StackupLayer("prepreg_top", 0.00065, 0.00100, eps_r=3.48, tan_delta=0.0035, tag=2),
        StackupLayer("air", 0.00100, 0.00350, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    layer_y_map = {
        "F.Cu": 0.00100,
        "In1.Cu": 0.00065,
        "In2.Cu": 0.00035,
        "B.Cu": 0.0,
    }
    # 90-deg circular arc from (0, 2) through mid (2 - sqrt(2), 2 + sqrt(2)) to (2, 4)
    mid_x = 2.0 - math.sqrt(2.0)
    mid_z = 2.0 + math.sqrt(2.0)
    pcb_text = f"""(kicad_pcb (version 20240108)
  ; RF 4-layer board with segments, 3-pt arc, filled zone, SMD/THT pads, blind & buried vias
  (segment (start 0.0 0.0) (end 0.0 2.0) (width 0.8) (layer "F.Cu"))
  (arc (start 0.0 2.0) (mid {mid_x:.6f} {mid_z:.6f}) (end 2.0 4.0) (width 0.8) (layer "F.Cu"))
  (segment (start 2.0 4.0) (end 4.0 6.0) (width 0.8) (layer "F.Cu"))
  (zone (net 1) (layer "In1.Cu")
    (filled_polygon (layer "In1.Cu")
      (pts (xy -1.0 0.5) (xy 5.0 0.5) (xy 5.0 5.5) (xy -1.0 5.5))
    )
  )
  (footprint "RF_Launch" (layer "F.Cu") (at 0.0 0.5 0)
    (pad "1" smd rect (at 0.0 0.0) (size 1.0 0.6) (layers "F.Cu" "F.Mask"))
    (pad "2" thru_hole circle (at 1.8 0.0) (size 0.8 0.8) (drill 0.35) (layers "*.Cu"))
  )
  (via (at 3.0 3.0) (size 0.6) (drill 0.30) (layers "F.Cu" "B.Cu"))
  (via blind (at 1.0 4.5) (size 0.5) (drill 0.25) (layers "F.Cu" "In1.Cu"))
  (via blind (at 2.5 2.0) (size 0.5) (drill 0.25) (layers "In1.Cu" "In2.Cu"))
)
"""
    pcb_path = tmp_path / "multilayer_rf.kicad_pcb"
    pcb_path.write_text(pcb_text, encoding="utf-8")
    ir = import_kicad_pcb_to_layout_ir(
        pcb_path, layer_y_map, layers, name="kicad_4layer", margin_x_m=0.0020
    )

    # Traces: 1 straight segment + 1 SMD rect pad
    assert len(ir.traces) == 2
    # TracePolys: 1 arc + 1 45-deg segment + 1 filled zone + 4 circle pads ("*.Cu" x 4 layers)
    assert len(ir.trace_polys) == 7
    # Vias: 1 THT pad barrel + 1 through via + 1 blind via + 1 buried via = 4
    assert len(ir.vias) == 4
    spans = sorted((round(v.y_bot_m, 6), round(v.y_top_m, 6)) for v in ir.vias)
    assert (0.00065, 0.001) in spans, f"Missing blind via F.Cu..In1.Cu in {spans}"
    assert (0.00035, 0.00065) in spans, f"Missing buried via In1.Cu..In2.Cu in {spans}"
    assert (0.0, 0.001) in spans, f"Missing through via F.Cu..B.Cu in {spans}"

    # Compact KiCad microstrip with arc + blind via -> spade CDT AND tet_wild_3d 3D EM solves
    pcb_simple = tmp_path / "arc_via_ms.kicad_pcb"
    pcb_simple.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (segment (start 0.0 0.0) (end 0.0 8.0) (width 1.1) (layer "F.Cu"))\n'
        '  (zone (layer "In1.Cu") (filled_polygon (layer "In1.Cu")\n'
        "    (pts (xy -0.8 2.0) (xy 0.8 2.0) (xy 0.8 6.0) (xy -0.8 6.0))))\n"
        '  (via blind (at 0.0 4.0) (size 0.55) (drill 0.30) (layers "F.Cu" "In1.Cu"))\n'
        ")\n",
        encoding="utf-8",
    )
    ir_s = import_kicad_pcb_to_layout_ir(
        pcb_simple, layer_y_map, layers, name="kicad_blind_via", margin_x_m=0.0025
    )
    for mesher_kind in ("spade", "tet_wild_3d"):
        sys_em, mesh = build_layout_3d_system(
            ir_s, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher=mesher_kind
        )
        qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.66)
        assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
        rec, _ = run_unified_frequency_sweep(
            "direct_anchor", np.array([5.0e9], dtype=np.float64), sys_em
        )
        assert _max_singular_value_over_band(rec.s_params.s_matrix) <= 1.0 + 1e-4
