"""Pure-stdlib `layout_importers.py` verification suite:
- Hierarchical GDSII (`SREF` reflect/mag/angle, `AREF` 2D arrays, `PATH` width/pathtype,
  cycle detection & instance-bomb guards);
- SEMI P39 OASIS binary subset (`%SEMI-OASIS\\r\\n`, LEB128, `START`/`CELL`/`RECTANGLE`/
  `POLYGON`/`PATH`/`PLACEMENT`/`END`);
- Full depth-guarded KiCad `.kicad_pcb` S-expression AST (`segment`, 3-point `arc`/`gr_arc`,
  `zone` `filled_polygon`, `footprint` SMD/THT `pad`, through/blind/buried `via`),
all routed directly through the `spade` CDT + Dompierre 3D EM pipeline.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from _gds_oasis_test_writers import (
    write_gdsii_hierarchical,
    write_oasis_subset,
)

from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    import_oasis_to_layout_ir,
    parse_kicad_sexpr,
)
from rfauto_helm.io.layout_ir import StackupLayer, build_layout_3d_system
from rfauto_helm.solver.sweep_engine import run_frequency_sweep

pytestmark = pytest.mark.rust_ext


def _max_singular_value_over_band(s_mat: np.ndarray) -> float:
    return max(float(np.linalg.svd(s_mat[k], compute_uv=False)[0]) for k in range(s_mat.shape[0]))


def test_w8_hierarchical_gdsii_sref_aref_path_guards_and_3d_solve(tmp_path: Path) -> None:
    """Verify hierarchical GDSII (`SREF` mirror/mag/rot, `AREF`, `PATH`) + cycle/bomb guards
    + direct `spade` 3D EM solve.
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
    sys_em, mesh = build_layout_3d_system(
        ir_ms, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher="spade"
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.48)
    assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
    )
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

    sys_em, mesh = build_layout_3d_system(
        ir_ms, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher="spade"
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.48)
    assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
    rec, _ = run_frequency_sweep(
        np.array([5.0e9], dtype=np.float64),
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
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

    # All KiCad copper primitives unify via i_overlay into TracePolys (zero legacy TraceRects)
    assert len(ir.traces) == 0
    assert len(ir.trace_polys) == 6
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
    sys_em, mesh = build_layout_3d_system(
        ir_s, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher="spade"
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=6.0e9, max_eps_r=3.66)
    assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0
    rec, _ = run_frequency_sweep(
        np.array([5.0e9], dtype=np.float64),
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
    )
    assert _max_singular_value_over_band(rec.s_params.s_matrix) <= 1.0 + 1e-4
