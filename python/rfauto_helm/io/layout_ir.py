"""Opt-in clean-room neutral multi-layer Layout IR (`LayoutDesignIR`).

Zero embedded CAD kernel and zero ``import gmsh``: serializes multi-layer PCB/SISL/package
stackups to/from JSON, builds a lightweight graded tagged mesh dict directly for
``build_general_3d_fem_from_tagged_mesh``, and exports a neutral Gmsh ``.geo`` script for
optional external high-quality unstructured meshing.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.rf_mesher import (
    _build_rect_2d_triangulation,
    _extrude_dompierre_fast,
    _generate_graded_box_fast,
    apply_hilbert_tet_order,
)


def _regular_polygon_xz(
    cx: float,
    cz: float,
    radius_m: float,
    n_sides: int,
    x_span: float,
    z_span: float,
) -> list[tuple[float, float]]:
    """Build a closed CCW regular polygon approximating a circle in `[0, x_span]x[0, z_span]`."""
    m = max(int(n_sides), 6)
    r = max(float(radius_m), 1e-6)
    ang = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False, dtype=np.float64)
    xs = np.clip(float(cx) + r * np.cos(ang), 0.0, float(x_span))
    zs = np.clip(float(cz) + r * np.sin(ang), 0.0, float(z_span))
    return [(float(xs[i]), float(zs[i])) for i in range(m)]


def _points_in_polygon_2d(pts: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test for `(M, 2)` interior centroids."""
    n_v = len(poly)
    if n_v < 3 or pts.shape[0] == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    px = pts[:, 0]
    pz = pts[:, 1]
    inside = np.zeros(pts.shape[0], dtype=bool)
    x_prev, z_prev = float(poly[-1][0]), float(poly[-1][1])
    for x_cur, z_cur in poly:
        xc, zc = float(x_cur), float(z_cur)
        cond = (zc > pz) != (z_prev > pz)
        if np.any(cond):
            denom = (z_prev - zc) if abs(z_prev - zc) > 1e-30 else 1e-30
            x_int = xc + (pz[cond] - zc) * (x_prev - xc) / denom
            inside[cond] ^= px[cond] < x_int
        x_prev, z_prev = xc, zc
    return inside


def _build_pslg_triangulation(
    ir: LayoutDesignIR,
    *,
    nx: int,
    nz: int,
    min_angle_deg: float = 20.0,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
    edge_grading: bool = True,
    halo_base_h_m: float = 0.0,
    halo_offsets_m: tuple[float, ...] = (),
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    list[tuple[list[tuple[float, float]], float, float]],
    list[tuple[list[tuple[float, float]], float]],
]:
    """Build 2D `(x, z)` PSLG from `LayoutDesignIR` and run pure-Rust `spade` CDT + Ruppert."""
    from rfauto_helm import _helm_core

    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    pts: list[tuple[float, float]] = []
    segs: list[tuple[int, int]] = []

    wall_snap = min(1.0e-6, 1.0e-4 * min(x_span, z_span))

    def _add_loop(loop_pts: list[tuple[float, float]]) -> None:
        clean: list[tuple[float, float]] = []
        for x, z in loop_pts:
            xc = min(max(float(x), 0.0), x_span)
            zc = min(max(float(z), 0.0), z_span)
            if xc <= wall_snap:
                xc = 0.0
            elif x_span - xc <= wall_snap:
                xc = x_span
            if zc <= wall_snap:
                zc = 0.0
            elif z_span - zc <= wall_snap:
                zc = z_span
            if not clean or (abs(xc - clean[-1][0]) + abs(zc - clean[-1][1]) > 1e-12):
                clean.append((xc, zc))
        if (
            len(clean) >= 2
            and abs(clean[0][0] - clean[-1][0]) + abs(clean[0][1] - clean[-1][1]) <= 1e-12
        ):
            clean.pop()
        if len(clean) < 3:
            return
        base = len(pts)
        pts.extend(clean)
        m = len(clean)
        for k in range(m):
            segs.append((base + k, base + ((k + 1) % m)))

    # 1. Outer rectangular boundary subdivided along X and Z for clean port/wall sampling
    lp_sheets_all = _compute_lumped_port_sheets(ir)
    n_bx = max(int(nx), 2)
    n_bz = max(int(nz), 2)
    bx_list = np.linspace(0.0, x_span, n_bx + 1, dtype=np.float64).tolist()
    bz_list = np.linspace(0.0, z_span, n_bz + 1, dtype=np.float64).tolist()
    for lp_s in lp_sheets_all:
        wall = str(lp_s["wall"])
        p0x, p0z = float(lp_s["p0"][0]), float(lp_s["p0"][1])
        p1x, p1z = float(lp_s["p1"][0]), float(lp_s["p1"][1])
        if wall in ("z_lo", "z_hi"):
            bx_list.extend([min(max(p0x, 0.0), x_span), min(max(p1x, 0.0), x_span)])
        elif wall in ("x_lo", "x_hi"):
            bz_list.extend([min(max(p0z, 0.0), z_span), min(max(p1z, 0.0), z_span)])

    def _dedupe_boundary_ticks(vals: list[float], hi: float) -> np.ndarray:
        s = sorted(min(max(float(v), 0.0), hi) for v in vals)
        out_t = [0.0]
        for v in s:
            if v - out_t[-1] > 1e-7 and hi - v > 1e-7:
                out_t.append(v)
        out_t.append(hi)
        return np.asarray(out_t, dtype=np.float64)

    bx = _dedupe_boundary_ticks(bx_list, x_span)
    bz = _dedupe_boundary_ticks(bz_list, z_span)
    outer_loop: list[tuple[float, float]] = []
    outer_loop.extend((float(x), 0.0) for x in bx[:-1])
    outer_loop.extend((x_span, float(z)) for z in bz[:-1])
    outer_loop.extend((float(x), z_span) for x in bx[:0:-1])
    outer_loop.extend((0.0, float(z)) for z in bz[:0:-1])
    _add_loop(outer_loop)

    # 2. Deduplicate TracePoly rectangles that duplicate TraceRect and collect feature bboxes
    def _quant_rect_key(
        x0: float, x1: float, z0: float, z1: float, y_m: float, q_tol: float = 1e-9
    ) -> tuple[int, int, int, int, int]:
        inv_q = 1.0 / max(q_tol, 1e-12)
        return (
            round(float(y_m) * inv_q),
            round(float(x0) * inv_q),
            round(float(x1) * inv_q),
            round(float(z0) * inv_q),
            round(float(z1) * inv_q),
        )

    rect_keys: set[tuple[int, int, int, int, int]] = set()
    trace_items: list[tuple[float, float, float, float]] = []
    trace_y_vals: list[float] = []
    for tr in ir.traces:
        x0 = min(max(float(tr.x_min_m), 0.0), x_span)
        x1 = min(max(float(tr.x_max_m), 0.0), x_span)
        z0 = min(max(float(tr.z_min_m), 0.0), z_span)
        z1 = min(max(float(tr.z_max_m), 0.0), z_span)
        if x1 > x0 + 1e-12 and z1 > z0 + 1e-12:
            rect_keys.add(_quant_rect_key(x0, x1, z0, z1, float(tr.y_m)))
            trace_items.append((x0, x1, z0, z1))
            trace_y_vals.append(float(tr.y_m))

    non_dup_polys: list[tuple[TracePoly, bool, tuple[float, float, float, float] | None]] = []
    for tp in ir.trace_polys:
        if len(tp.vertices_xz_m) < 3 and not tp.cutouts_xz_m:
            continue
        is_aa_rect = False
        rect_bbox: tuple[float, float, float, float] | None = None
        if not tp.cutouts_xz_m and len(tp.vertices_xz_m) == 4:
            xs_u = sorted({float(p[0]) for p in tp.vertices_xz_m})
            zs_u = sorted({float(p[1]) for p in tp.vertices_xz_m})
            rx0, rx1 = min(max(xs_u[0], 0.0), x_span), min(max(xs_u[-1], 0.0), x_span)
            rz0, rz1 = min(max(zs_u[0], 0.0), z_span), min(max(zs_u[-1], 0.0), z_span)
            if (
                all(abs(x - xs_u[0]) <= 1e-9 or abs(x - xs_u[-1]) <= 1e-9 for x in xs_u)
                and all(abs(z - zs_u[0]) <= 1e-9 or abs(z - zs_u[-1]) <= 1e-9 for z in zs_u)
                and rx1 > rx0 + 1e-12
                and rz1 > rz0 + 1e-12
            ):
                is_aa_rect = True
                rect_bbox = (rx0, rx1, rz0, rz1)
                if _quant_rect_key(rx0, rx1, rz0, rz1, float(tp.y_m)) in rect_keys:
                    continue
        non_dup_polys.append((tp, is_aa_rect, rect_bbox))

    # Build feature bounding boxes for collision-free halo filtering
    feature_boxes: list[tuple[float, float, float, float]] = list(trace_items)
    poly_feature_idx: list[int | None] = []
    for tp, _is_aa, r_bb in non_dup_polys:
        if r_bb is not None:
            poly_feature_idx.append(len(feature_boxes))
            feature_boxes.append(r_bb)
        elif len(tp.vertices_xz_m) >= 3:
            pxs = [min(max(float(p[0]), 0.0), x_span) for p in tp.vertices_xz_m]
            pzs = [min(max(float(p[1]), 0.0), z_span) for p in tp.vertices_xz_m]
            poly_feature_idx.append(len(feature_boxes))
            feature_boxes.append((min(pxs), max(pxs), min(pzs), max(pzs)))
        else:
            poly_feature_idx.append(None)

    antipad_polys: list[tuple[list[tuple[float, float]], float]] = []
    for ap in ir.antipads:
        poly_ap = _regular_polygon_xz(ap.x_m, ap.z_m, ap.radius_m, ap.n_sides, x_span, z_span)
        antipad_polys.append((poly_ap, float(ap.y_m)))
        pxs = [p[0] for p in poly_ap]
        pzs = [p[1] for p in poly_ap]
        feature_boxes.append((min(pxs), max(pxs), min(pzs), max(pzs)))

    y_lo = min(float(ly.y_bot_m) for ly in ir.layers)
    y_hi = max(float(ly.y_top_m) for ly in ir.layers)
    via_polys: list[tuple[list[tuple[float, float]], float, float]] = []
    backdrill_loops: list[list[tuple[float, float]]] = []
    for vv in ir.vias:
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vy1 > vy0 + 1e-12 and float(vv.radius_m) > 1e-12:
            poly_v = _regular_polygon_xz(vv.x_m, vv.z_m, vv.radius_m, vv.n_sides, x_span, z_span)
            via_polys.append((poly_v, vy0, vy1))
            pxs = [p[0] for p in poly_v]
            pzs = [p[1] for p in poly_v]
            feature_boxes.append((min(pxs), max(pxs), min(pzs), max(pzs)))
        if (
            vv.backdrill_y_bot_m is not None
            and vv.backdrill_y_top_m is not None
            and vv.backdrill_radius_m is not None
        ):
            by0 = max(y_lo, float(vv.backdrill_y_bot_m))
            by1 = min(y_hi, float(vv.backdrill_y_top_m))
            br = max(float(vv.backdrill_radius_m), float(vv.radius_m))
            if by1 > by0 + 1e-12 and br > 1e-12:
                poly_bd = _regular_polygon_xz(vv.x_m, vv.z_m, br, vv.n_sides, x_span, z_span)
                backdrill_loops.append(poly_bd)
                pxs = [p[0] for p in poly_bd]
                pzs = [p[1] for p in poly_bd]
                feature_boxes.append((min(pxs), max(pxs), min(pzs), max(pzs)))

    lumped_loops: list[list[tuple[float, float]]] = []
    lumped_y_vals: list[float] = []
    for le in ir.lumped_elements:
        dx_l = float(le.pad2_xz_m[0]) - float(le.pad1_xz_m[0])
        dz_l = float(le.pad2_xz_m[1]) - float(le.pad1_xz_m[1])
        d_l = float(np.hypot(dx_l, dz_l))
        if d_l > 1e-9:
            nx_l, nz_l = -dz_l / d_l, dx_l / d_l
            hw_l = 0.5 * max(float(le.width_m), 1e-6)
            p1x, p1z = float(le.pad1_xz_m[0]), float(le.pad1_xz_m[1])
            p2x, p2z = float(le.pad2_xz_m[0]), float(le.pad2_xz_m[1])
            lp_r = [
                (p1x - hw_l * nx_l, p1z - hw_l * nz_l),
                (p2x - hw_l * nx_l, p2z - hw_l * nz_l),
                (p2x + hw_l * nx_l, p2z + hw_l * nz_l),
                (p1x + hw_l * nx_l, p1z + hw_l * nz_l),
            ]
            lumped_loops.append(lp_r)
            lumped_y_vals.append(float(le.y_m))
            pxs = [p[0] for p in lp_r]
            pzs = [p[1] for p in lp_r]
            feature_boxes.append((min(pxs), max(pxs), min(pzs), max(pzs)))

    # Axis-aligned rectangular traces (+ collision-free outward edge-singularity grading rings)
    def _trace_box_halo(x0: float, x1: float, z0: float, z1: float, self_idx: int) -> None:
        if not edge_grading or halo_offsets_m is None or len(halo_offsets_m) == 0:
            return
        min_gap = max(0.15 * float(halo_base_h_m), 1e-6)
        for off in halo_offsets_m:
            ox0 = max(0.0, x0 - off)
            ox1 = min(x_span, x1 + off)
            oz0 = max(0.0, z0 - off)
            oz1 = min(z_span, z1 + off)
            # Snap near-boundary halo edges flush onto the domain wall to avoid sliver strips
            if ox0 < min_gap:
                ox0 = 0.0
            if (x_span - ox1) < min_gap:
                ox1 = x_span
            if oz0 < min_gap:
                oz0 = 0.0
            if (z_span - oz1) < min_gap:
                oz1 = z_span
            if ox1 <= ox0 + 1e-12 or oz1 <= oz0 + 1e-12:
                continue
            # Skip halo ring if its padded bbox overlaps any other feature bbox
            px0, px1 = ox0 - min_gap, ox1 + min_gap
            pz0, pz1 = oz0 - min_gap, oz1 + min_gap
            collides = False
            for f_idx, (fx0, fx1, fz0, fz1) in enumerate(feature_boxes):
                if f_idx == self_idx:
                    continue
                if px0 <= fx1 and px1 >= fx0 and pz0 <= fz1 and pz1 >= fz0:
                    collides = True
                    break
            if not collides:
                _add_loop([(ox0, oz0), (ox1, oz0), (ox1, oz1), (ox0, oz1)])

    is_multi_trace = (len(trace_items) + len(non_dup_polys)) > 1
    if is_multi_trace and not any(tp.cutouts_xz_m for tp, _, _ in non_dup_polys):
        # Group planar traces by y_m plane and union via exact Rust i_overlay boolean engine
        plane_polys_map: dict[int, list[list[tuple[float, float]]]] = defaultdict(list)
        plane_bboxes_map: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
        plane_rlc_map: dict[int, list[list[tuple[float, float]]]] = defaultdict(list)
        for (x0, x1, z0, z1), ym in zip(trace_items, trace_y_vals, strict=True):
            pk = round(float(ym) * 1e9)
            plane_polys_map[pk].append([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
            plane_bboxes_map[pk].append((x0, x1, z0, z1))
        for tp, _is_aa, r_bb in non_dup_polys:
            if len(tp.vertices_xz_m) >= 3:
                pk = round(float(tp.y_m) * 1e9)
                v_cl = [
                    (min(max(float(p[0]), 0.0), x_span), min(max(float(p[1]), 0.0), z_span))
                    for p in tp.vertices_xz_m
                ]
                plane_polys_map[pk].append(v_cl)
                if r_bb is not None:
                    plane_bboxes_map[pk].append(r_bb)
                else:
                    pxs = [p[0] for p in v_cl]
                    pzs = [p[1] for p in v_cl]
                    plane_bboxes_map[pk].append((min(pxs), max(pxs), min(pzs), max(pzs)))
        for lp_r, ym in zip(lumped_loops, lumped_y_vals, strict=True):
            pk = round(float(ym) * 1e9)
            plane_rlc_map[pk].append(lp_r)
            pxs = [p[0] for p in lp_r]
            pzs = [p[1] for p in lp_r]
            plane_bboxes_map[pk].append((min(pxs), max(pxs), min(pzs), max(pzs)))

        for pk, p_polys in sorted(plane_polys_map.items()):
            p_clips = plane_rlc_map.get(pk, [])
            cu_clean = _helm_core.clean_layout_polygons_rs(p_polys, p_clips, 1e-9)
            for sh in cu_clean:
                _add_loop([(float(p[0]), float(p[1])) for p in sh["outer"]])
                for hl in sh["holes"]:
                    _add_loop([(float(p[0]), float(p[1])) for p in hl])
            if (
                edge_grading
                and float(halo_base_h_m) > 0.0
                and not via_polys
                and not backdrill_loops
                and not antipad_polys
            ):
                off = 0.85 * float(halo_base_h_m)
                min_gap = max(0.20 * float(halo_base_h_m), 1e-6)
                exp_polys: list[list[tuple[float, float]]] = []
                for bx0, bx1, bz0, bz1 in plane_bboxes_map[pk]:
                    ox0 = max(0.0, bx0 - off)
                    ox1 = min(x_span, bx1 + off)
                    oz0 = max(0.0, bz0 - off)
                    oz1 = min(z_span, bz1 + off)
                    if ox0 < min_gap:
                        ox0 = 0.0
                    if (x_span - ox1) < min_gap:
                        ox1 = x_span
                    if oz0 < min_gap:
                        oz0 = 0.0
                    if (z_span - oz1) < min_gap:
                        oz1 = z_span
                    if ox1 > ox0 + 1e-12 and oz1 > oz0 + 1e-12:
                        exp_polys.append([(ox0, oz0), (ox1, oz0), (ox1, oz1), (ox0, oz1)])
                if exp_polys:
                    halo_clean = _helm_core.clean_layout_polygons_rs(exp_polys, [], 1e-9)
                    for sh in halo_clean:
                        _add_loop([(float(p[0]), float(p[1])) for p in sh["outer"]])
                        for hl in sh["holes"]:
                            _add_loop([(float(p[0]), float(p[1])) for p in hl])
    else:
        for t_idx, (x0, x1, z0, z1) in enumerate(trace_items):
            _add_loop([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
            _trace_box_halo(x0, x1, z0, z1, t_idx)

        # 3. Non-duplicate arbitrary simple polygon traces (45-deg miters, diagonals, cutouts)
        for (tp, is_aa_rect, rect_bbox), f_idx in zip(
            non_dup_polys, poly_feature_idx, strict=True
        ):
            if len(tp.vertices_xz_m) >= 3:
                _add_loop(list(tp.vertices_xz_m))
                if edge_grading and is_aa_rect and rect_bbox is not None and f_idx is not None:
                    _trace_box_halo(rect_bbox[0], rect_bbox[1], rect_bbox[2], rect_bbox[3], f_idx)
            for hole in tp.cutouts_xz_m:
                if len(hole) >= 3:
                    _add_loop(list(hole))

    # 4. Circular antipads (true >=12-sided regular polygons)
    for poly_ap, _ay in antipad_polys:
        _add_loop(poly_ap)

    # 5. True cylindrical vias, backdrill cavities, and 3D dielectric cutouts
    for poly_v, _vy0, _vy1 in via_polys:
        _add_loop(poly_v)
    for poly_bd in backdrill_loops:
        _add_loop(poly_bd)
    for dc in ir.dielectric_cutouts:
        if len(dc.vertices_xz_m) >= 3:
            _add_loop(list(dc.vertices_xz_m))

    # 6. Horizontal lumped RLC strips (conforming rectangle between pad1 & pad2)
    for lp_r in lumped_loops:
        _add_loop(lp_r)

    # 7. Interior vertical lumped port anchor segments & horizontal lumped port rectangles
    for lp_spec in lp_sheets_all:
        wall_s = str(lp_spec["wall"])
        if wall_s == "horizontal":
            hp_rect = _horizontal_port_rect_xz(lp_spec, x_span, z_span)
            if hp_rect is not None:
                _add_loop(hp_rect)
            continue
        if wall_s != "interior":
            continue
        seg_p0, seg_p1 = lp_spec["p0"], lp_spec["p1"]
        b_i = len(pts)
        pts.append((float(seg_p0[0]), float(seg_p0[1])))
        pts.append((float(seg_p1[0]), float(seg_p1[1])))
        segs.append((b_i, b_i + 1))

    max_area = (x_span / max(int(nx), 2)) * (z_span / max(int(nz), 2)) * 0.75
    cdt_out = _helm_core.triangulate_pslg_2d_rs(
        np.asarray(pts, dtype=np.float64),
        np.asarray(segs, dtype=np.int64),
        float(min_angle_deg),
        float(max_area),
        None,
        0,
        False,
        bool(use_voronoi_lfs),
        float(lfs_scale),
    )
    uv_2d = np.asarray(cdt_out["uv_verts"], dtype=np.float64)
    base_tris = np.asarray(cdt_out["tris"], dtype=np.int64)
    cdt_stats: dict[str, Any] = {
        "refinement_complete": bool(cdt_out["refinement_complete"]),
        "min_tri_angle_deg": float(cdt_out["min_tri_angle_deg"]),
        "max_tri_area": float(cdt_out["max_tri_area"]),
        "n_2d_vertices": int(uv_2d.shape[0]),
        "n_2d_tris": int(base_tris.shape[0]),
        "use_voronoi_lfs": bool(use_voronoi_lfs),
    }
    if "voronoi_lfs" in cdt_out:
        cdt_stats["voronoi_lfs"] = {k: float(v) for k, v in dict(cdt_out["voronoi_lfs"]).items()}
    return uv_2d, base_tris, cdt_stats, via_polys, antipad_polys


@dataclass(slots=True)
class StackupLayer:
    """Horizontal dielectric/air layer spanning ``[y_bot_m, y_top_m]``."""

    name: str
    y_bot_m: float
    y_top_m: float
    eps_r: float = 1.0
    tan_delta: float = 0.0
    tag: int = 1
    dispersion_kind: str | None = None
    dispersion_f_ref_hz: float | None = None


@dataclass(slots=True)
class TraceRect:
    """Zero-thickness PEC metal rectangle on horizontal plane ``y = y_m``."""

    name: str
    x_min_m: float
    x_max_m: float
    z_min_m: float
    z_max_m: float
    y_m: float
    net: str = ""
    layer_name: str = ""


@dataclass(slots=True)
class TracePoly:
    """Arbitrary simple 2D polygon PEC metal trace on horizontal plane ``y = y_m``."""

    name: str
    vertices_xz_m: list[tuple[float, float]]
    y_m: float
    cutouts_xz_m: list[list[tuple[float, float]]] = field(default_factory=list)
    net: str = ""
    layer_name: str = ""


@dataclass(slots=True)
class KeepoutPoly:
    """Copper keepout exclusion polygon on horizontal plane ``y = y_m``."""

    name: str
    vertices_xz_m: list[tuple[float, float]]
    y_m: float
    layer_name: str = ""


@dataclass(slots=True)
class DielectricCutout:
    """3D polygonal dielectric/air cavity region spanning ``[y_bot_m, y_top_m]``."""

    name: str
    vertices_xz_m: list[tuple[float, float]]
    y_bot_m: float
    y_top_m: float
    eps_r: float = 1.0
    tan_delta: float = 0.0


@dataclass(slots=True)
class CircularAntipad:
    """Circular clearance cutout centered at ``(x_m, z_m)`` on plane ``y = y_m``."""

    name: str
    x_m: float
    z_m: float
    y_m: float
    radius_m: float
    n_sides: int = 16


@dataclass(slots=True)
class ViaCyl:
    """Vertical PEC shorting via centered at ``(x_m, z_m)`` from ``y_bot_m`` to ``y_top_m``.

    Optional backdrill fields remove copper and replace the drill cavity with air (`eps_r=1.0`,
    material tag `99`) across ``[backdrill_y_bot_m, backdrill_y_top_m]``.
    """

    name: str
    x_m: float
    z_m: float
    y_bot_m: float
    y_top_m: float
    radius_m: float
    n_sides: int = 16
    net: str = ""
    backdrill_y_bot_m: float | None = None
    backdrill_y_top_m: float | None = None
    backdrill_radius_m: float | None = None


@dataclass(slots=True)
class LumpedElement:
    """2-terminal passive SMD lumped impedance element (`R`, `L`, `C`) (`ENH-01`)."""

    name: str
    kind: str  # "R", "L", or "C"
    value_si: float  # Ohms (R), Henries (L), or Farads (C)
    pad1_xz_m: tuple[float, float]
    pad2_xz_m: tuple[float, float]
    y_m: float
    net1: str = ""
    net2: str = ""
    width_m: float = 0.5e-3
    layer_name: str = ""


@dataclass(slots=True)
class AutoPortSpec:
    """Net-aware automatic RF excitation port paired with its nearest GND reference (`V2-05`)."""

    port_id: int
    name: str
    signal_net: str
    ref_gnd_net: str
    signal_xz_m: tuple[float, float]
    ref_gnd_xz_m: tuple[float, float]
    y_m: float
    z0_ohm: float = 50.0
    source: str = "auto_connector"
    layer_name: str = ""
    width_m: float | None = None
    orientation_deg: float | None = None
    port_kind: str = "auto"  # "auto" | "waveport" | "lumped"
    orientation: str = "vertical"  # "vertical" | "horizontal"
    ref_y_m: float | None = None


@dataclass(slots=True)
class TraceSegmentRef:
    """Source KiCad `(segment ...)` metadata for differentiable layout edge-sensitivity patching."""

    seg_id: str
    index_in_file: int
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    width_mm: float
    layer_name: str
    net: str = ""
    local_start_xz_m: tuple[float, float] = (0.0, 0.0)
    local_end_xz_m: tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class LayoutDesignIR:
    """Neutral Apache-2.0 multi-layer RF/package layout representation."""

    name: str
    x_span_m: float
    z_span_m: float
    layers: list[StackupLayer] = field(default_factory=list)
    traces: list[TraceRect] = field(default_factory=list)
    vias: list[ViaCyl] = field(default_factory=list)
    trace_polys: list[TracePoly] = field(default_factory=list)
    antipads: list[CircularAntipad] = field(default_factory=list)
    keepouts: list[KeepoutPoly] = field(default_factory=list)
    dielectric_cutouts: list[DielectricCutout] = field(default_factory=list)
    lumped_elements: list[LumpedElement] = field(default_factory=list)
    ports: list[AutoPortSpec] = field(default_factory=list)
    trace_segments: list[TraceSegmentRef] = field(default_factory=list)
    component_pads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    source_meta: dict[str, Any] = field(default_factory=dict)
    enclosure_kind: str = "pec"  # "pec" | "abc" | "febi"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def layout_ports_receipt(self) -> dict[str, Any]:
        """Format a `.rfpack.zip`-compatible `layout_ports.json` (`schema_version = "1.0"`)."""
        return {
            "schema_version": "1.0",
            "source_method": "net_aware_auto_port_v205",
            "layout_name": str(self.name),
            "x_span_m": float(self.x_span_m),
            "z_span_m": float(self.z_span_m),
            "n_ports": len(self.ports),
            "n_lumped_elements": len(self.lumped_elements),
            "n_antipads": len(self.antipads),
            "n_vias": len(self.vias),
            "ports": [asdict(p) for p in self.ports],
            "lumped_elements": [asdict(le) for le in self.lumped_elements],
            "derived": True,
            "is_health_verdict": False,
        }

    @classmethod
    def from_json(cls, text: str) -> LayoutDesignIR:
        raw = json.loads(text)
        trace_polys: list[TracePoly] = []
        for d in raw.get("trace_polys", []):
            verts_xz = [(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])]
            cutouts_xz = [
                [(float(p[0]), float(p[1])) for p in hole] for hole in d.get("cutouts_xz_m", [])
            ]
            trace_polys.append(
                TracePoly(
                    name=str(d["name"]),
                    vertices_xz_m=verts_xz,
                    y_m=float(d["y_m"]),
                    cutouts_xz_m=cutouts_xz,
                    net=str(d.get("net", "")),
                    layer_name=str(d.get("layer_name", "")),
                )
            )
        antipads = [
            CircularAntipad(
                name=str(d["name"]),
                x_m=float(d["x_m"]),
                z_m=float(d["z_m"]),
                y_m=float(d["y_m"]),
                radius_m=float(d["radius_m"]),
                n_sides=int(d.get("n_sides", 16)),
            )
            for d in raw.get("antipads", [])
        ]
        vias = [
            ViaCyl(
                name=str(v["name"]),
                x_m=float(v["x_m"]),
                z_m=float(v["z_m"]),
                y_bot_m=float(v["y_bot_m"]),
                y_top_m=float(v["y_top_m"]),
                radius_m=float(v["radius_m"]),
                n_sides=int(v.get("n_sides", 16)),
                net=str(v.get("net", "")),
                backdrill_y_bot_m=(
                    float(v["backdrill_y_bot_m"])
                    if v.get("backdrill_y_bot_m") is not None
                    else None
                ),
                backdrill_y_top_m=(
                    float(v["backdrill_y_top_m"])
                    if v.get("backdrill_y_top_m") is not None
                    else None
                ),
                backdrill_radius_m=(
                    float(v["backdrill_radius_m"])
                    if v.get("backdrill_radius_m") is not None
                    else None
                ),
            )
            for v in raw.get("vias", [])
        ]
        keepouts = [
            KeepoutPoly(
                name=str(d["name"]),
                vertices_xz_m=[(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])],
                y_m=float(d["y_m"]),
                layer_name=str(d.get("layer_name", "")),
            )
            for d in raw.get("keepouts", [])
        ]
        dielectric_cutouts = [
            DielectricCutout(
                name=str(d["name"]),
                vertices_xz_m=[(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])],
                y_bot_m=float(d["y_bot_m"]),
                y_top_m=float(d["y_top_m"]),
                eps_r=float(d.get("eps_r", 1.0)),
                tan_delta=float(d.get("tan_delta", 0.0)),
            )
            for d in raw.get("dielectric_cutouts", [])
        ]
        lumped = [
            LumpedElement(
                name=str(d["name"]),
                kind=str(d["kind"]),
                value_si=float(d["value_si"]),
                pad1_xz_m=(float(d["pad1_xz_m"][0]), float(d["pad1_xz_m"][1])),
                pad2_xz_m=(float(d["pad2_xz_m"][0]), float(d["pad2_xz_m"][1])),
                y_m=float(d["y_m"]),
                net1=str(d.get("net1", "")),
                net2=str(d.get("net2", "")),
                width_m=float(d.get("width_m", 0.5e-3)),
                layer_name=str(d.get("layer_name", "")),
            )
            for d in raw.get("lumped_elements", [])
        ]
        ports = [
            AutoPortSpec(
                port_id=int(d["port_id"]),
                name=str(d["name"]),
                signal_net=str(d["signal_net"]),
                ref_gnd_net=str(d["ref_gnd_net"]),
                signal_xz_m=(float(d["signal_xz_m"][0]), float(d["signal_xz_m"][1])),
                ref_gnd_xz_m=(float(d["ref_gnd_xz_m"][0]), float(d["ref_gnd_xz_m"][1])),
                y_m=float(d["y_m"]),
                z0_ohm=float(d.get("z0_ohm", 50.0)),
                source=str(d.get("source", "auto_connector")),
                layer_name=str(d.get("layer_name", "")),
                width_m=(float(d["width_m"]) if d.get("width_m") is not None else None),
                orientation_deg=(
                    float(d["orientation_deg"]) if d.get("orientation_deg") is not None else None
                ),
                port_kind=str(d.get("port_kind", "auto")),
                orientation=str(d.get("orientation", "vertical")),
                ref_y_m=(float(d["ref_y_m"]) if d.get("ref_y_m") is not None else None),
            )
            for d in raw.get("ports", [])
        ]
        trace_segments = [
            TraceSegmentRef(
                seg_id=str(d["seg_id"]),
                index_in_file=int(d["index_in_file"]),
                start_mm=(float(d["start_mm"][0]), float(d["start_mm"][1])),
                end_mm=(float(d["end_mm"][0]), float(d["end_mm"][1])),
                width_mm=float(d["width_mm"]),
                layer_name=str(d["layer_name"]),
                net=str(d.get("net", "")),
                local_start_xz_m=(
                    float(d.get("local_start_xz_m", [0.0, 0.0])[0]),
                    float(d.get("local_start_xz_m", [0.0, 0.0])[1]),
                ),
                local_end_xz_m=(
                    float(d.get("local_end_xz_m", [0.0, 0.0])[0]),
                    float(d.get("local_end_xz_m", [0.0, 0.0])[1]),
                ),
            )
            for d in raw.get("trace_segments", [])
        ]
        comp_pads_raw = raw.get("component_pads", {})
        comp_pads: dict[str, list[dict[str, Any]]] = {}
        if isinstance(comp_pads_raw, dict):
            for rk, plist in comp_pads_raw.items():
                if isinstance(plist, list):
                    comp_pads[str(rk)] = [dict(p) for p in plist if isinstance(p, dict)]
        src_meta_raw = raw.get("source_meta", {})
        src_meta = dict(src_meta_raw) if isinstance(src_meta_raw, dict) else {}
        return cls(
            name=str(raw["name"]),
            x_span_m=float(raw["x_span_m"]),
            z_span_m=float(raw["z_span_m"]),
            layers=[StackupLayer(**d) for d in raw.get("layers", [])],
            traces=[TraceRect(**d) for d in raw.get("traces", [])],
            vias=vias,
            trace_polys=trace_polys,
            antipads=antipads,
            keepouts=keepouts,
            dielectric_cutouts=dielectric_cutouts,
            lumped_elements=lumped,
            ports=ports,
            trace_segments=trace_segments,
            component_pads=comp_pads,
            source_meta=src_meta,
            enclosure_kind=str(raw.get("enclosure_kind", "pec")).strip().lower() or "pec",
        )


def _compute_lumped_rlc_strip(le: LumpedElement) -> dict[str, Any] | None:
    """Return corners, unit direction, width, and gap length for a horizontal RLC strip."""
    p1x, p1z = float(le.pad1_xz_m[0]), float(le.pad1_xz_m[1])
    p2x, p2z = float(le.pad2_xz_m[0]), float(le.pad2_xz_m[1])
    dx = p2x - p1x
    dz = p2z - p1z
    d = float(np.hypot(dx, dz))
    if d <= 1e-9:
        return None
    ux, uz = dx / d, dz / d
    nx_l, nz_l = -uz, ux
    hw = 0.5 * max(float(le.width_m), 1e-6)
    poly = [
        (p1x - hw * nx_l, p1z - hw * nz_l),
        (p2x - hw * nx_l, p2z - hw * nz_l),
        (p2x + hw * nx_l, p2z + hw * nz_l),
        (p1x + hw * nx_l, p1z + hw * nz_l),
    ]
    return {
        "poly": poly,
        "y_m": float(le.y_m),
        "dir": (ux, 0.0, uz),
        "width_m": 2.0 * hw,
        "length_m": d,
        "kind": str(le.kind).strip().upper(),
        "value_si": float(le.value_si),
    }


def _use_waveport_pair(ir: LayoutDesignIR) -> bool:
    """Return True iff `ir` uses the classic 0/2 opposite-wall 2D-FEM waveport path."""
    if len(ir.ports) == 0:
        return True
    if any(str(getattr(p, "port_kind", "auto")).strip().lower() == "lumped" for p in ir.ports):
        return False
    if any(
        str(getattr(p, "orientation", "vertical")).strip().lower() == "horizontal"
        for p in ir.ports
    ):
        return False
    if len(ir.ports) != 2:
        return False
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    tol_x = max(1.0e-5, 0.02 * x_span)
    tol_z = max(1.0e-5, 0.02 * z_span)
    x0, z0 = float(ir.ports[0].signal_xz_m[0]), float(ir.ports[0].signal_xz_m[1])
    x1, z1 = float(ir.ports[1].signal_xz_m[0]), float(ir.ports[1].signal_xz_m[1])
    on_opp = (
        (abs(z0) <= tol_z and abs(z1 - z_span) <= tol_z)
        or (abs(z0 - z_span) <= tol_z and abs(z1) <= tol_z)
        or (abs(x0) <= tol_x and abs(x1 - x_span) <= tol_x)
        or (abs(x0 - x_span) <= tol_x and abs(x1) <= tol_x)
    )
    if any(str(getattr(p, "port_kind", "auto")).strip().lower() == "waveport" for p in ir.ports):
        if not on_opp:
            raise ValueError(
                "AutoPortSpec.port_kind='waveport' requires 2 ports on opposite outer walls"
            )
        return True
    return on_opp


def _nearest_ref_ground_y(ir: LayoutDesignIR, py: float, y_board_lo: float) -> float:
    """Select the nearest adjacent reference ground layer elevation instead of bottom `y_lo`.

    Prevents shorting internal layers on 4+ layer boards while preserving `y_board_lo` for
    standard 2-layer microstrip stackups.
    """
    if len(ir.layers) <= 2:
        return y_board_lo
    # Collect dielectric layer interfaces strictly distinct from py
    iface_ys = sorted(
        {
            float(val)
            for ly in ir.layers
            for val in (ly.y_bot_m, ly.y_top_m)
            if abs(float(val) - py) > 1.0e-9
        }
    )
    # Prefer closest interface strictly below py (adjacent return plane under signal layer)
    below = [y for y in iface_ys if y < py - 1.0e-9]
    if below:
        return float(below[-1])
    if iface_ys:
        return float(min(iface_ys, key=lambda y: abs(y - py)))
    return y_board_lo


def _horizontal_port_rect_xz(
    lp_spec: Mapping[str, Any],
    x_span: float,
    z_span: float,
) -> list[tuple[float, float]] | None:
    """Return clamped 4-corner `(x, z)` polygon for a horizontal in-plane lumped port sheet."""
    p0x, p0z = float(lp_spec["p0"][0]), float(lp_spec["p0"][1])
    p1x, p1z = float(lp_spec["p1"][0]), float(lp_spec["p1"][1])
    dx, dz = p1x - p0x, p1z - p0z
    slen = float(np.hypot(dx, dz))
    if slen <= 1.0e-12:
        return None
    nx_s, nz_s = -dz / slen, dx / slen
    hw = 0.5 * float(lp_spec["width_m"])
    raw_corners = (
        (p0x - nx_s * hw, p0z - nz_s * hw),
        (p1x - nx_s * hw, p1z - nz_s * hw),
        (p1x + nx_s * hw, p1z + nz_s * hw),
        (p0x + nx_s * hw, p0z + nz_s * hw),
    )
    return [
        (min(max(cx, 0.0), float(x_span)), min(max(cz, 0.0), float(z_span)))
        for cx, cz in raw_corners
    ]


def _compute_lumped_port_sheets(ir: LayoutDesignIR) -> list[dict[str, Any]]:
    """Compute vertical or horizontal in-plane lumped-port sheet descriptors for N-port layouts."""
    if _use_waveport_pair(ir) or not ir.ports:
        return []
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    y_board_lo = min(float(ly.y_bot_m) for ly in ir.layers)
    tol_x = max(1.0e-5, 0.02 * x_span)
    tol_z = max(1.0e-5, 0.02 * z_span)
    h_sub_est = max(
        (float(p.y_m) - y_board_lo for p in ir.ports if float(p.y_m) > y_board_lo),
        default=0.5e-3,
    )
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(ir.ports):
        px = min(max(float(p.signal_xz_m[0]), 0.0), x_span)
        pz = min(max(float(p.signal_xz_m[1]), 0.0), z_span)
        py = float(p.y_m)
        orient = str(getattr(p, "orientation", "vertical")).strip().lower()
        if orient == "horizontal":
            # In-plane gap lumped port from signal_xz_m to ref_gnd_xz_m on layer y = py
            gx = min(max(float(p.ref_gnd_xz_m[0]), 0.0), x_span)
            gz = min(max(float(p.ref_gnd_xz_m[1]), 0.0), z_span)
            dx_g, dz_g = gx - px, gz - pz
            gap_len = float(np.hypot(dx_g, dz_g))
            if gap_len <= 1.0e-9:
                raise ValueError(
                    f"Horizontal lumped port {p.name!r} needs distinct signal_xz_m & ref_gnd_xz_m"
                )
            ux, uz = dx_g / gap_len, dz_g / gap_len
            w_port = (
                float(p.width_m)
                if p.width_m is not None and float(p.width_m) > 1.0e-6
                else max(0.5 * h_sub_est, 0.4e-3)
            )
            out.append(
                {
                    "port_index": idx,
                    "tag": 100 + idx,
                    "p0": (px, pz),
                    "p1": (gx, gz),
                    "y_lo": py,
                    "y_hi": py,
                    "height_m": gap_len,
                    "width_m": w_port,
                    "z0_ohm": float(p.z0_ohm) if float(p.z0_ohm) > 0.0 else 50.0,
                    "wall": "horizontal",
                    "orientation": "horizontal",
                    "axis_dir": (ux, 0.0, uz),
                }
            )
            continue

        ref_y_opt = getattr(p, "ref_y_m", None)
        y_ref = (
            float(ref_y_opt)
            if ref_y_opt is not None
            else _nearest_ref_ground_y(ir, py, y_board_lo)
        )
        y_lo_p = min(y_ref, py)
        y_hi_p = max(y_ref, py)
        hp = max(y_hi_p - y_lo_p, 1e-6)
        on_x_lo = abs(px) <= tol_x
        on_x_hi = abs(px - x_span) <= tol_x
        on_z_lo = abs(pz) <= tol_z
        on_z_hi = abs(pz - z_span) <= tol_z

        # Prefer explicit AutoPortSpec.width_m, falling back to intersecting trace width
        if p.width_m is not None and float(p.width_m) > 1e-6:
            w_port = float(p.width_m)
        else:
            w_found: float | None = None
            for tr in ir.traces:
                if abs(float(tr.y_m) - py) > max(1e-5, 0.1 * h_sub_est):
                    continue
                tx0, tx1 = float(tr.x_min_m), float(tr.x_max_m)
                tz0, tz1 = float(tr.z_min_m), float(tr.z_max_m)
                if (tx0 - tol_x <= px <= tx1 + tol_x) and (tz0 - tol_z <= pz <= tz1 + tol_z):
                    cand = (tz1 - tz0) if (on_x_lo or on_x_hi) else (tx1 - tx0)
                    if cand > 1e-6:
                        w_found = cand if w_found is None else min(w_found, cand)
            w_port = float(w_found) if w_found is not None else max(0.5 * h_sub_est, 0.4e-3)
        hw = 0.5 * w_port
        if on_x_lo:
            p0 = (0.0, max(0.0, pz - hw))
            p1 = (0.0, min(z_span, pz + hw))
            wall = "x_lo"
        elif on_x_hi:
            p0 = (x_span, max(0.0, pz - hw))
            p1 = (x_span, min(z_span, pz + hw))
            wall = "x_hi"
        elif on_z_lo:
            p0 = (max(0.0, px - hw), 0.0)
            p1 = (min(x_span, px + hw), 0.0)
            wall = "z_lo"
        elif on_z_hi:
            p0 = (max(0.0, px - hw), z_span)
            p1 = (min(x_span, px + hw), z_span)
            wall = "z_hi"
        else:
            # Interior vertical coaxial/probe lumped port sheet (centered at px, pz)
            if p.width_m is not None and float(p.width_m) > 1e-6:
                w_port = float(p.width_m)
            else:
                w_port = max(0.35 * h_sub_est, min(w_port, 2.0e-3))
            hw = 0.5 * w_port
            ori = getattr(p, "orientation_deg", None)
            along_x = False
            if ori is not None:
                rad = float(np.deg2rad(float(ori)))
                along_x = abs(float(np.sin(rad))) > abs(float(np.cos(rad)))
            if along_x:
                p0 = (max(0.0, px - hw), pz)
                p1 = (min(x_span, px + hw), pz)
            else:
                p0 = (px, max(0.0, pz - hw))
                p1 = (px, min(z_span, pz + hw))
            wall = "interior"
        eff_w = max(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1e-6)
        out.append(
            {
                "port_index": idx,
                "tag": 100 + idx,
                "p0": p0,
                "p1": p1,
                "y_lo": y_lo_p,
                "y_hi": y_hi_p,
                "height_m": hp,
                "width_m": eff_w,
                "z0_ohm": float(p.z0_ohm) if float(p.z0_ohm) > 0.0 else 50.0,
                "wall": wall,
                "orientation": "vertical",
                "axis_dir": (0.0, 1.0, 0.0),
            }
        )
    return out


def _resolve_3d_port_axis(ir: LayoutDesignIR) -> tuple[str, int, int]:
    """Determine waveport boundary axis and `(lo_face_tag, hi_face_tag)` from `ir.ports`.

    For classic 0/2 opposite-wall edge ports returns ``("z"|"x", 11|12, 12|11)``.
    For arbitrary 1/3/4/N or interior lumped-port layouts returns ``("lumped", 14, 14)``.
    """
    if len(ir.ports) == 0:
        return "z", 11, 12
    if not _use_waveport_pair(ir):
        return "lumped", 14, 14
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    tol_x = max(1.0e-5, 0.02 * x_span)
    tol_z = max(1.0e-5, 0.02 * z_span)
    x0, z0 = float(ir.ports[0].signal_xz_m[0]), float(ir.ports[0].signal_xz_m[1])
    x1, z1 = float(ir.ports[1].signal_xz_m[0]), float(ir.ports[1].signal_xz_m[1])

    if abs(z0) <= tol_z and abs(z1 - z_span) <= tol_z:
        return "z", 11, 12
    if abs(z0 - z_span) <= tol_z and abs(z1) <= tol_z:
        return "z", 12, 11
    if abs(x0) <= tol_x and abs(x1 - x_span) <= tol_x:
        return "x", 11, 12
    return "x", 12, 11


def _all_trace_polys_duplicate_traces(ir: LayoutDesignIR, tol: float = 1e-9) -> bool:
    """Return True iff every `TracePoly` (no cutouts) matches an axis-aligned `TraceRect`."""
    if not ir.trace_polys:
        return True
    if not ir.traces:
        return False
    rect_keys: set[tuple[float, float, float, float, float]] = set()
    for tr in ir.traces:
        rect_keys.add(
            (
                round(float(tr.y_m) / max(tol, 1e-12)),
                round(float(tr.x_min_m) / max(tol, 1e-12)),
                round(float(tr.x_max_m) / max(tol, 1e-12)),
                round(float(tr.z_min_m) / max(tol, 1e-12)),
                round(float(tr.z_max_m) / max(tol, 1e-12)),
            )
        )
    for tp in ir.trace_polys:
        if tp.cutouts_xz_m or len(tp.vertices_xz_m) != 4:
            return False
        xs_u = sorted({float(p[0]) for p in tp.vertices_xz_m})
        zs_u = sorted({float(p[1]) for p in tp.vertices_xz_m})
        # Check axis-aligned rectangle (exactly 2 distinct x and 2 distinct z within tol)
        x0, x1 = xs_u[0], xs_u[-1]
        z0, z1 = zs_u[0], zs_u[-1]
        if any(abs(x - x0) > tol and abs(x - x1) > tol for x in xs_u):
            return False
        if any(abs(z - z0) > tol and abs(z - z1) > tol for z in zs_u):
            return False
        key = (
            round(float(tp.y_m) / max(tol, 1e-12)),
            round(x0 / max(tol, 1e-12)),
            round(x1 / max(tol, 1e-12)),
            round(z0 / max(tol, 1e-12)),
            round(z1 / max(tol, 1e-12)),
        )
        if key not in rect_keys:
            return False
    return True


def _mesh_layout_ir_unified(
    ir: LayoutDesignIR,
    *,
    copper_thickness_m: float = 0.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    hilbert_order: bool = True,
    use_cdt: bool | None = None,
    min_angle_deg: float = 20.0,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
    edge_grading: bool = True,
) -> dict[str, Any]:
    """Unified Dompierre-extruded 3D RF layout mesher with pure-Rust `spade` 2D CDT + Ruppert.

    Automatically uses pure-Rust `spade` 2D Constrained Delaunay Triangulation + Ruppert quality
    refinement whenever non-duplicate arbitrary polygons (`TracePoly`), `CircularAntipad`, or
    true cylindrical `ViaCyl` (`n_sides >= 6`, default `16`) are present, and parity-alternating
    rectilinear grids for pure rectangular layouts. Applies trace-edge singularity grading halos
    and geometric vertical air grading when `edge_grading=True`.
    """
    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = float(sorted_layers[0].y_bot_m)
    y_hi = float(sorted_layers[-1].y_top_m)
    t_cu = max(float(copper_thickness_m), 0.0)
    tol = 1e-9 * max(float(ir.x_span_m), float(ir.z_span_m), abs(y_hi - y_lo), 1e-3)

    trace_y_all = sorted(
        {float(tr.y_m) for tr in ir.traces} | {float(tp.y_m) for tp in ir.trace_polys}
    )
    elevated_trace_ys = [yp for yp in trace_y_all if yp > y_lo + tol and yp < y_hi - tol]
    has_planar_traces = bool(elevated_trace_ys)
    y_top_tr = elevated_trace_ys[-1] if has_planar_traces else y_lo
    h_sub = max(y_top_tr - y_lo, 1e-4) if has_planar_traces else 0.0
    halo_offsets_m: tuple[float, ...] = (
        (0.5 * h_sub, 1.6 * h_sub) if (edge_grading and has_planar_traces) else ()
    )

    y_pts: set[float] = {y_lo, y_hi}
    for ly in sorted_layers:
        ly_bot = float(ly.y_bot_m)
        ly_top = float(ly.y_top_m)
        air_h = ly_top - ly_bot
        if (
            edge_grading
            and has_planar_traces
            and float(ly.eps_r) <= 1.05
            and abs(ly_bot - y_top_tr) <= max(tol, 1e-9)
            and air_h > 2.0 * h_sub
        ):
            n_air = max(int(ny_per_layer), 2)
            y_graded = ly_bot + air_h * (np.linspace(0.0, 1.0, n_air + 1)[1:] ** 1.8)
            y_pts.add(ly_bot)
            y_pts.update(y_graded.tolist())
        else:
            y_pts.update(
                np.linspace(ly_bot, ly_top, max(1, int(ny_per_layer)) + 1).tolist()
            )
    for tr in ir.traces:
        y_pts.add(float(tr.y_m))
        if t_cu > 0.0 and float(tr.y_m) + t_cu < y_hi - 1e-12:
            y_pts.add(float(tr.y_m) + t_cu)
    for tp in ir.trace_polys:
        y_pts.add(float(tp.y_m))
        if t_cu > 0.0 and float(tp.y_m) + t_cu < y_hi - 1e-12:
            y_pts.add(float(tp.y_m) + t_cu)
    for ap in ir.antipads:
        y_pts.add(float(ap.y_m))
    for vv in ir.vias:
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vy1 > vy0 + 1e-12:
            y_pts.update([vy0, vy1])
        if (
            vv.backdrill_y_bot_m is not None
            and vv.backdrill_y_top_m is not None
            and vv.backdrill_radius_m is not None
        ):
            by0 = max(y_lo, float(vv.backdrill_y_bot_m))
            by1 = min(y_hi, float(vv.backdrill_y_top_m))
            if by1 > by0 + 1e-12:
                y_pts.update([by0, by1])
    for dc in ir.dielectric_cutouts:
        cy0 = max(y_lo, float(dc.y_bot_m))
        cy1 = min(y_hi, float(dc.y_top_m))
        if cy1 > cy0 + 1e-12:
            y_pts.update([cy0, cy1])
    for pt_spec in ir.ports:
        py_val = float(pt_spec.y_m)
        if y_lo <= py_val <= y_hi:
            y_pts.add(py_val)
        ry_val = getattr(pt_spec, "ref_y_m", None)
        if ry_val is not None:
            ry_f = float(ry_val)
            if y_lo <= ry_f <= y_hi:
                y_pts.add(ry_f)

    def _dedupe_coords(vals: np.ndarray, tol_c: float = 1e-11) -> np.ndarray:
        s = np.sort(np.asarray(vals, dtype=np.float64))
        keep = [float(s[0])]
        for v in s[1:]:
            if float(v) - keep[-1] > tol_c:
                keep.append(float(v))
        return np.asarray(keep, dtype=np.float64)

    def _merge_halo_coords(
        core_vals: np.ndarray, extra_vals: list[float], min_gap: float, hi: float
    ) -> np.ndarray:
        core_sorted = _dedupe_coords(core_vals, 1e-11)
        kept = list(core_sorted.tolist())
        for ev in extra_vals:
            if ev <= 0.0 or ev >= hi:
                continue
            if all(abs(ev - kv) >= min_gap for kv in kept):
                kept.append(float(ev))
        return np.asarray(sorted(kept), dtype=np.float64)

    ys = _dedupe_coords(np.array(sorted(y_pts), dtype=np.float64))
    lumped_port_sheets = _compute_lumped_port_sheets(ir)
    lumped_rlc_strips: list[dict[str, Any]] = []
    for rlc_idx, le in enumerate(ir.lumped_elements):
        st = _compute_lumped_rlc_strip(le)
        if st is not None:
            st["tag"] = 200 + rlc_idx
            lumped_rlc_strips.append(st)

    has_non_dup_polys = bool(ir.trace_polys) and not _all_trace_polys_duplicate_traces(ir)
    need_cdt = (
        bool(
            ir.vias
            or has_non_dup_polys
            or ir.antipads
            or ir.dielectric_cutouts
            or use_voronoi_lfs
            or lumped_port_sheets
            or lumped_rlc_strips
        )
        if use_cdt is None
        else bool(use_cdt)
    )

    cdt_stats: dict[str, Any] | None = None
    via_polys: list[tuple[list[tuple[float, float]], float, float]] = []
    antipad_polys: list[tuple[list[tuple[float, float]], float]] = []
    mesher_backend = "rect_dompierre"

    if need_cdt:
        uv_2d, base_tris, cdt_stats, via_polys, antipad_polys = _build_pslg_triangulation(
            ir,
            nx=nx,
            nz=nz,
            min_angle_deg=min_angle_deg,
            use_voronoi_lfs=use_voronoi_lfs,
            lfs_scale=lfs_scale,
            edge_grading=edge_grading and has_planar_traces,
            halo_base_h_m=h_sub,
            halo_offsets_m=halo_offsets_m,
        )
        verts, all_tets, _ = _extrude_dompierre_fast(uv_2d, base_tris, ys, extrude_axis=1)
        mesher_backend = "spade_cdt_dompierre"
    else:
        x_pts: set[float] = {0.0, float(ir.x_span_m)}
        z_pts: set[float] = {0.0, float(ir.z_span_m)}
        x_halos: list[float] = []
        z_halos: list[float] = []
        for tr in ir.traces:
            x_pts.update([float(tr.x_min_m), float(tr.x_max_m)])
            z_pts.update([float(tr.z_min_m), float(tr.z_max_m)])
            for off in halo_offsets_m:
                x_halos.extend([float(tr.x_min_m) - off, float(tr.x_max_m) + off])
                z_halos.extend([float(tr.z_min_m) - off, float(tr.z_max_m) + off])
        xs_core = np.concatenate(
            [np.array(sorted(x_pts)), np.linspace(0.0, float(ir.x_span_m), max(nx, 2) + 1)]
        )
        zs_core = np.concatenate(
            [np.array(sorted(z_pts)), np.linspace(0.0, float(ir.z_span_m), max(nz, 2) + 1)]
        )
        if halo_offsets_m:
            min_gap = max(0.15 * h_sub, 1e-6)
            xs = _merge_halo_coords(xs_core, x_halos, min_gap, float(ir.x_span_m))
            zs = _merge_halo_coords(zs_core, z_halos, min_gap, float(ir.z_span_m))
        else:
            xs = _dedupe_coords(xs_core)
            zs = _dedupe_coords(zs_core)
        try:
            uv_2d, base_tris = _build_rect_2d_triangulation(xs, zs, mirror_symmetric=True)
            verts, all_tets, _ = _extrude_dompierre_fast(uv_2d, base_tris, ys, extrude_axis=1)
        except ImportError:
            verts, all_tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)
            mesher_backend = "graded_box_kuhn"

    centroids = verts[all_tets].mean(axis=1)
    cen_xz = centroids[:, [0, 2]]
    n_all = int(all_tets.shape[0])

    # Precompute antipad masks on 3D centroids (matching exact CDT polygon boundary)
    def _in_antipad_at_y(pts_xz: np.ndarray, y_plane: float) -> np.ndarray:
        if not antipad_polys or pts_xz.shape[0] == 0:
            return np.zeros(pts_xz.shape[0], dtype=bool)
        mask = np.zeros(pts_xz.shape[0], dtype=bool)
        for poly_ap, ay in antipad_polys:
            if abs(ay - y_plane) <= max(tol, 1e-9):
                mask |= _points_in_polygon_2d(pts_xz, poly_ap)
        return mask

    # Also build backdrill polygons from ir.vias for copper removal + air tag 99
    backdrill_polys: list[tuple[list[tuple[float, float]], float, float]] = []
    for vv in ir.vias:
        if (
            vv.backdrill_y_bot_m is not None
            and vv.backdrill_y_top_m is not None
            and vv.backdrill_radius_m is not None
        ):
            by0 = max(y_lo, float(vv.backdrill_y_bot_m))
            by1 = min(y_hi, float(vv.backdrill_y_top_m))
            br = max(float(vv.backdrill_radius_m), float(vv.radius_m))
            if by1 > by0 + 1e-12 and br > 1e-12:
                poly_bd = _regular_polygon_xz(
                    vv.x_m, vv.z_m, br, vv.n_sides, float(ir.x_span_m), float(ir.z_span_m)
                )
                backdrill_polys.append((poly_bd, by0, by1))

    def _in_trace_plane_2d(pts_xz: np.ndarray, y_plane: float) -> np.ndarray:
        if pts_xz.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        in_tr = np.zeros(pts_xz.shape[0], dtype=bool)
        for tr in ir.traces:
            if abs(float(tr.y_m) - y_plane) <= max(tol, 1e-9):
                in_tr |= (
                    (pts_xz[:, 0] >= float(tr.x_min_m))
                    & (pts_xz[:, 0] <= float(tr.x_max_m))
                    & (pts_xz[:, 1] >= float(tr.z_min_m))
                    & (pts_xz[:, 1] <= float(tr.z_max_m))
                )
        for tp in ir.trace_polys:
            if abs(float(tp.y_m) - y_plane) <= max(tol, 1e-9):
                m_poly = _points_in_polygon_2d(pts_xz, tp.vertices_xz_m)
                for hole in tp.cutouts_xz_m:
                    m_poly &= ~_points_in_polygon_2d(pts_xz, hole)
                in_tr |= m_poly
        if antipad_polys:
            in_tr &= ~_in_antipad_at_y(pts_xz, y_plane)
        for st in lumped_rlc_strips:
            if abs(float(st["y_m"]) - y_plane) <= max(tol, 1e-9):
                in_tr &= ~_points_in_polygon_2d(pts_xz, st["poly"])
        for lp in lumped_port_sheets:
            if lp.get("orientation") != "horizontal":
                continue
            if abs(float(lp["y_lo"]) - y_plane) <= max(tol, 1e-9):
                hp_rect = _horizontal_port_rect_xz(
                    lp, float(ir.x_span_m), float(ir.z_span_m)
                )
                if hp_rect is not None:
                    in_tr &= ~_points_in_polygon_2d(pts_xz, hp_rect)
        return in_tr

    is_cu = np.zeros(n_all, dtype=bool)
    trace_y_planes = sorted(
        {float(tr.y_m) for tr in ir.traces} | {float(tp.y_m) for tp in ir.trace_polys}
    )
    if t_cu > 0.0 and trace_y_planes:
        for yp in trace_y_planes:
            y_t = min(yp + t_cu, y_hi)
            y_band = (centroids[:, 1] >= yp) & (centroids[:, 1] <= y_t)
            if np.any(y_band):
                idx_b = np.flatnonzero(y_band)
                in_tr_b = _in_trace_plane_2d(cen_xz[idx_b], yp)
                is_cu[idx_b[in_tr_b]] = True

    is_via = np.zeros(n_all, dtype=bool)
    for poly_v, vy0, vy1 in via_polys:
        y_band = (centroids[:, 1] >= vy0) & (centroids[:, 1] <= vy1)
        if np.any(y_band):
            idx_b = np.flatnonzero(y_band)
            in_v = _points_in_polygon_2d(cen_xz[idx_b], poly_v)
            is_via[idx_b[in_v]] = True

    is_backdrill = np.zeros(n_all, dtype=bool)
    for poly_bd, by0, by1 in backdrill_polys:
        y_band = (centroids[:, 1] >= by0) & (centroids[:, 1] <= by1)
        if np.any(y_band):
            idx_b = np.flatnonzero(y_band)
            in_bd = _points_in_polygon_2d(cen_xz[idx_b], poly_bd)
            hit = idx_b[in_bd]
            is_via[hit] = False
            is_backdrill[hit] = True

    is_metal = is_cu | is_via
    has_hollow = bool(np.any(is_metal))

    kept_idx = np.flatnonzero(~is_metal)
    tets = all_tets[kept_idx]
    yc = centroids[kept_idx, 1]
    tet_tags = np.full(tets.shape[0], int(sorted_layers[0].tag), dtype=np.int64)
    for ly in sorted_layers:
        tet_tags[(yc >= float(ly.y_bot_m)) & (yc <= float(ly.y_top_m))] = int(ly.tag)
    if np.any(is_backdrill):
        tet_tags[is_backdrill[kept_idx]] = 99
    cutout_vol_names: dict[int, str] = {}
    if ir.dielectric_cutouts:
        kept_cen_xz = cen_xz[kept_idx]
        for k_dc, dc in enumerate(ir.dielectric_cutouts):
            if len(dc.vertices_xz_m) < 3:
                continue
            cy0 = max(y_lo, float(dc.y_bot_m))
            cy1 = min(y_hi, float(dc.y_top_m))
            if cy1 <= cy0 + 1e-12:
                continue
            y_band_dc = (yc >= cy0) & (yc <= cy1)
            if not np.any(y_band_dc):
                continue
            idx_dc = np.flatnonzero(y_band_dc)
            in_dc = _points_in_polygon_2d(kept_cen_xz[idx_dc], dc.vertices_xz_m)
            if np.any(in_dc):
                is_air_dc = (
                    abs(float(dc.eps_r) - 1.0) <= 1e-12 and abs(float(dc.tan_delta)) <= 1e-15
                )
                dc_tag = 99 if is_air_dc else (900 + k_dc)
                tet_tags[idx_dc[in_dc]] = dc_tag
                cutout_vol_names[dc_tag] = (
                    "air_cavity" if dc_tag == 99 else str(dc.name)
                )

    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_tr: set[tuple[int, int, int]] = set()

    def _is_antipad_face(pt: np.ndarray, y_plane: float) -> bool:
        if not antipad_polys:
            return False
        fc_xz = np.array([[float(np.mean(pt[:, 0])), float(np.mean(pt[:, 2]))]], dtype=np.float64)
        return bool(_in_antipad_at_y(fc_xz, y_plane)[0])

    def _lumped_rlc_tag_for_face(pt: np.ndarray) -> int | None:
        if not lumped_rlc_strips:
            return None
        for st in lumped_rlc_strips:
            if np.all(np.abs(pt[:, 1] - st["y_m"]) <= tol):
                fc_xz = np.array(
                    [[float(np.mean(pt[:, 0])), float(np.mean(pt[:, 2]))]], dtype=np.float64
                )
                if bool(_points_in_polygon_2d(fc_xz, st["poly"])[0]):
                    return int(st["tag"])
        return None

    def _lumped_port_tag_for_face(pt: np.ndarray) -> int | None:
        if not lumped_port_sheets:
            return None
        fc_y = float(np.mean(pt[:, 1]))
        fc_x = float(np.mean(pt[:, 0]))
        fc_z = float(np.mean(pt[:, 2]))
        for lp in lumped_port_sheets:
            if lp.get("orientation") == "horizontal":
                if not np.all(np.abs(pt[:, 1] - float(lp["y_lo"])) <= max(tol, 1e-6)):
                    continue
                p0x, p0z = lp["p0"]
                p1x, p1z = lp["p1"]
                dx, dz = p1x - p0x, p1z - p0z
                slen = float(np.hypot(dx, dz))
                if slen <= 1e-12:
                    continue
                ux, uz = dx / slen, dz / slen
                nx_s, nz_s = -uz, ux
                proj_l = (fc_x - p0x) * ux + (fc_z - p0z) * uz
                proj_n = abs((fc_x - p0x) * nx_s + (fc_z - p0z) * nz_s)
                if (
                    -0.02 * slen <= proj_l <= 1.02 * slen
                    and proj_n <= 0.5 * float(lp["width_m"]) + tol
                ):
                    return int(lp["tag"])
                continue
            if not (lp["y_lo"] - tol <= fc_y <= lp["y_hi"] + tol):
                continue
            p0x, p0z = lp["p0"]
            p1x, p1z = lp["p1"]
            dx, dz = p1x - p0x, p1z - p0z
            slen = float(np.hypot(dx, dz))
            if slen <= 1e-12:
                continue
            # All 3 vertices must lie on the vertical plane containing (p0 -> p1)
            nx_s, nz_s = -dz / slen, dx / slen
            if np.all(np.abs((pt[:, 0] - p0x) * nx_s + (pt[:, 2] - p0z) * nz_s) <= max(tol, 1e-6)):
                t_c = ((fc_x - p0x) * dx + (fc_z - p0z) * dz) / (slen * slen)
                if -0.02 <= t_c <= 1.02:
                    return int(lp["tag"])
        return None

    def _is_sheet_trace_face(pt: np.ndarray) -> bool:
        if not trace_y_planes:
            return False
        if _lumped_rlc_tag_for_face(pt) is not None:
            return False
        if _lumped_port_tag_for_face(pt) is not None:
            return False
        for yp in trace_y_planes:
            if np.all(np.abs(pt[:, 1] - yp) <= tol):
                fc_xz = np.array(
                    [[float(np.mean(pt[:, 0])), float(np.mean(pt[:, 2]))]], dtype=np.float64
                )
                if bool(_in_trace_plane_2d(fc_xz, yp)[0]):
                    return True
        return False

    port_axis, tag_lo, tag_hi = _resolve_3d_port_axis(ir)
    enc_kind = str(getattr(ir, "enclosure_kind", "pec") or "pec").strip().lower()
    if enc_kind not in ("pec", "cavity", "abc", "febi"):
        raise ValueError(
            f"Unsupported LayoutDesignIR enclosure_kind {enc_kind!r}; expected "
            "'pec', 'cavity', 'abc', or 'febi' ('upml' is not yet supported for layout_ir)."
        )
    outer_wall_tag = 14 if enc_kind in ("abc", "febi") else 10
    # Outer vertical side walls carrying flush edge lumped ports use a LOCAL PMC collar
    # (tag 16) around each port sheet under open boundaries, while keeping ABC (tag 14) on
    # the remainder of the side wall: flush ABC absorbs ~50-60% of port fringing fields,
    # while full-wall PMC can trap board-edge cavity modes.
    port_wall_collars: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    if enc_kind in ("abc", "febi") and lumped_port_sheets:
        for lp_w in lumped_port_sheets:
            w_name = str(lp_w["wall"])
            if w_name in ("x_lo", "x_hi", "z_lo", "z_hi"):
                cx = 0.5 * (float(lp_w["p0"][0]) + float(lp_w["p1"][0]))
                cz = 0.5 * (float(lp_w["p0"][1]) + float(lp_w["p1"][1]))
                collar_r = min(max(3.5 * float(lp_w["width_m"]), 6.0 * h_sub, 3.0e-3), 6.0e-3)
                port_wall_collars[w_name].append((cx, cz, collar_r))
    seen_lp_tris: set[tuple[int, int, int]] = set()

    def _side_wall_tag(wall_name: str, waveport_tag: int, tri_pts: np.ndarray) -> int:
        if port_axis == "z" and wall_name in ("z_lo", "z_hi"):
            return waveport_tag
        if port_axis == "x" and wall_name in ("x_lo", "x_hi"):
            return waveport_tag
        collars = port_wall_collars.get(wall_name)
        if collars:
            fc_x = float(np.mean(tri_pts[:, 0]))
            fc_z = float(np.mean(tri_pts[:, 2]))
            for cx, cz, cr in collars:
                if float(np.hypot(fc_x - cx, fc_z - cz)) <= cr:
                    return 16
        return outer_wall_tag

    if has_hollow:
        face_adj: dict[tuple[int, int, int], list[tuple[int, list[int]]]] = defaultdict(list)
        for e in range(n_all):
            nd = all_tets[e]
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                sk = sorted(tri)
                face_adj[(sk[0], sk[1], sk[2])].append((e, tri))

        for key, entries in face_adj.items():
            if len(entries) == 2:
                (e0, t0_v), (e1, _t1_v) = entries
                m0, m1 = bool(is_metal[e0]), bool(is_metal[e1])
                if m0 != m1:
                    em = e0 if m0 else e1
                    tris_list.append(t0_v)
                    tags_list.append(15 if bool(is_via[em]) else 13)
                elif (not m0):
                    pt = verts[t0_v]
                    rlc_t = _lumped_rlc_tag_for_face(pt)
                    lp_t = _lumped_port_tag_for_face(pt) if rlc_t is None else None
                    if rlc_t is not None and key not in seen_tr:
                        seen_tr.add(key)
                        tris_list.append(t0_v)
                        tags_list.append(rlc_t)
                    elif lp_t is not None and key not in seen_lp_tris:
                        seen_lp_tris.add(key)
                        tris_list.append(t0_v)
                        tags_list.append(lp_t)
                    elif (
                        t_cu == 0.0
                        and trace_y_planes
                        and _is_sheet_trace_face(pt)
                        and key not in seen_tr
                    ):
                        seen_tr.add(key)
                        tris_list.append(t0_v)
                        tags_list.append(13)
            elif len(entries) == 1:
                e0, t0_v = entries[0]
                if is_metal[e0]:
                    continue
                pt = verts[t0_v]
                lp_t = _lumped_port_tag_for_face(pt)
                if lp_t is not None and key not in seen_lp_tris:
                    seen_lp_tris.add(key)
                    tris_list.append(t0_v)
                    tags_list.append(lp_t)
                elif np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(_side_wall_tag("z_lo", tag_lo, pt))
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(_side_wall_tag("z_hi", tag_hi, pt))
                elif np.all(np.abs(pt[:, 1] - y_lo) <= tol):
                    if not _is_antipad_face(pt, y_lo):
                        tris_list.append(t0_v)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 1] - y_hi) <= tol):
                    if not _is_antipad_face(pt, y_hi):
                        tris_list.append(t0_v)
                        tags_list.append(outer_wall_tag)
                elif np.all(np.abs(pt[:, 0]) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(_side_wall_tag("x_lo", tag_lo, pt))
                elif np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(_side_wall_tag("x_hi", tag_hi, pt))
    else:
        for e in range(tets.shape[0]):
            nd = tets[e]
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                sk = sorted(tri)
                key = (sk[0], sk[1], sk[2])
                pt = verts[tri]
                lp_t = _lumped_port_tag_for_face(pt)
                rlc_t = _lumped_rlc_tag_for_face(pt) if lp_t is None else None
                if lp_t is not None:
                    if key not in seen_lp_tris:
                        seen_lp_tris.add(key)
                        tris_list.append(tri)
                        tags_list.append(lp_t)
                elif rlc_t is not None:
                    if key not in seen_tr:
                        seen_tr.add(key)
                        tris_list.append(tri)
                        tags_list.append(rlc_t)
                elif np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(_side_wall_tag("z_lo", tag_lo, pt))
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(tri)
                    tags_list.append(_side_wall_tag("z_hi", tag_hi, pt))
                elif np.all(np.abs(pt[:, 1] - y_lo) <= tol):
                    if not _is_antipad_face(pt, y_lo):
                        tris_list.append(tri)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 1] - y_hi) <= tol):
                    if not _is_antipad_face(pt, y_hi):
                        tris_list.append(tri)
                        tags_list.append(outer_wall_tag)
                elif np.all(np.abs(pt[:, 0]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(_side_wall_tag("x_lo", tag_lo, pt))
                elif np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol):
                    tris_list.append(tri)
                    tags_list.append(_side_wall_tag("x_hi", tag_hi, pt))
                elif _is_sheet_trace_face(pt) and key not in seen_tr:
                    seen_tr.add(key)
                    tris_list.append(tri)
                    tags_list.append(13)

    vol_names = {int(ly.tag): str(ly.name) for ly in sorted_layers}
    for dc_tag, dc_nm in cutout_vol_names.items():
        vol_names.setdefault(dc_tag, dc_nm)
    surf_names: dict[int, str] = {
        10: "outer_pec",
        11: "port1",
        12: "port2",
        13: "signal_trace",
        15: "via_metal",
    }
    if enc_kind in ("abc", "febi"):
        surf_names[14] = f"outer_{enc_kind}"
    if port_wall_collars:
        surf_names[16] = "lumped_port_collar_pmc"
    for lp in lumped_port_sheets:
        surf_names[int(lp["tag"])] = f"lumped_port_{int(lp['port_index']) + 1}"
    for st in lumped_rlc_strips:
        surf_names[int(st["tag"])] = f"lumped_rlc_{int(st['tag']) - 200}"
    geom_spec = asdict(ir)
    geom_spec["archetype"] = "layout_ir"
    geom_spec["copper_thickness_m"] = t_cu
    geom_spec["mesher_backend"] = mesher_backend
    if lumped_port_sheets:
        geom_spec["lumped_port_sheets"] = lumped_port_sheets
    if lumped_rlc_strips:
        geom_spec["lumped_rlc_strips"] = lumped_rlc_strips
    if cdt_stats is not None:
        geom_spec["cdt_stats"] = cdt_stats
    tris_arr = np.asarray(tris_list, dtype=np.int64)
    tri_tags_arr = np.asarray(tags_list, dtype=np.int64)
    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": tris_arr,
        "tri_tags": tri_tags_arr,
        "volume_names": vol_names,
        "surface_names": surf_names,
        "geometry_spec": geom_spec,
        "mesher_backend": mesher_backend,
        "cdt_stats": cdt_stats,
        "n_vias_meshed": len(via_polys),
        "n_trace_polys_meshed": len(ir.trace_polys),
        "n_antipads_meshed": len(antipad_polys),
    }
    if enc_kind in ("abc", "febi") and tris_arr.shape[0] > 0:
        h_mask = (tri_tags_arr == 14) | (tri_tags_arr == 16)
        if bool(np.any(h_mask)):
            mesh["huygens_tris"] = tris_arr[h_mask].copy()
            mesh["huygens_box_center"] = np.array(
                [0.5 * float(ir.x_span_m), 0.5 * (y_lo + y_hi), 0.5 * float(ir.z_span_m)],
                dtype=np.float64,
            )
            mesh["huygens_up_axis"] = "y"
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)
    return mesh


def extrude_layout_ir_to_3d_tagged_mesh(
    ir: LayoutDesignIR,
    *,
    copper_thickness_um: float = 35.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
    edge_grading: bool = True,
) -> dict[str, Any]:
    """Build a Dompierre 3D tagged mesh with finite solid copper traces and `ViaCyl` walls."""
    cu_um = float(copper_thickness_um)
    if not np.isfinite(cu_um) or cu_um < 0.0:
        raise ValueError(
            f"copper_thickness_um must be finite and >= 0, got {copper_thickness_um!r}"
        )
    t_cu = cu_um * 1e-6
    return _mesh_layout_ir_unified(
        ir,
        copper_thickness_m=t_cu,
        nx=nx,
        nz=nz,
        ny_per_layer=ny_per_layer,
        use_voronoi_lfs=use_voronoi_lfs,
        lfs_scale=lfs_scale,
        edge_grading=edge_grading,
    )


def build_layout_3d_system(
    ir: LayoutDesignIR,
    *,
    copper_thickness_um: float = 17.0,
    nx: int | None = None,
    nz: int | None = None,
    ny_per_layer: int = 1,
    mode_freq_hz: float = 5.0e9,
    port_freq_range_hz: tuple[float, float] | None = None,
    sibc_sigma: float | None = None,
    huray_radius_m: float = 0.0,
    z_ref_ohm: float | str | None = None,
    mesher: str = "spade",
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
    edge_grading: bool = True,
    auto_air_cushion: bool = True,
    hybrid_hp: bool = False,
    curved_p2: bool = False,
    order_mode: str = "2",
) -> tuple[Any, dict[str, Any]]:
    """Build `(General3DPortSystem, tagged_mesh)` directly from `LayoutDesignIR`.

    Uses `mesher="spade"` (clean-room Rust `spade` 2D CDT + Dompierre conforming extrusion).
    When `nx`/`nz` are omitted (`None`), applies a wavelength-aware mesh resolution floor
    (`>= 6 cells / lambda_g` along the propagation axis, capped at `32`).
    """
    import math as _math
    from dataclasses import replace as _replace

    from rfauto_helm.fem.materials import DjordjevicSarkarMaterial, MultiPoleDebyeMaterial
    from rfauto_helm.fem.mesh_solver_3d import (
        BoundarySpec,
        MaterialSpec,
        build_general_3d_fem_from_tagged_mesh,
    )

    if mesher != "spade":
        raise ValueError(f"Unsupported mesher {mesher!r}; expected 'spade'")

    # Non-destructively ensure sufficient top air cushion under open boundaries (abc/febi)
    ir_eff = ir
    enc_kind = str(getattr(ir, "enclosure_kind", "pec") or "pec").strip().lower()
    if enc_kind not in ("pec", "cavity", "abc", "febi"):
        raise ValueError(
            f"Unsupported LayoutDesignIR enclosure_kind {enc_kind!r}; expected "
            "'pec', 'cavity', 'abc', or 'febi' ('upml' is not yet supported for layout_ir)."
        )
    if auto_air_cushion and enc_kind in ("abc", "febi") and ir.layers:
        sorted_lys = sorted(ir.layers, key=lambda ly: float(ly.y_bot_m))
        y_lo_ir = float(sorted_lys[0].y_bot_m)
        diel_tops = [float(ly.y_top_m) for ly in sorted_lys if float(ly.eps_r) > 1.05]
        y_sub_top = max(diel_tops) if diel_tops else float(sorted_lys[0].y_top_m)
        h_sub_ir = max(y_sub_top - y_lo_ir, 1.0e-4)
        top_ly = sorted_lys[-1]
        existing_air = (
            max(float(top_ly.y_top_m) - float(top_ly.y_bot_m), 0.0)
            if float(top_ly.eps_r) <= 1.05
            else 0.0
        )
        if existing_air < 4.0 * h_sub_ir:
            lam_0_mid = 299_792_458.0 / max(float(mode_freq_hz), 1.0e8)
            target_air = max(existing_air, min(8.0 * h_sub_ir, 0.10 * lam_0_mid))
            if h_sub_ir > 0.25e-3:
                target_air = max(target_air, 0.002)
            cloned_layers = [
                StackupLayer(
                    name=ly.name,
                    y_bot_m=float(ly.y_bot_m),
                    y_top_m=float(ly.y_top_m),
                    eps_r=float(ly.eps_r),
                    tan_delta=float(ly.tan_delta),
                    tag=int(ly.tag),
                    dispersion_kind=ly.dispersion_kind,
                    dispersion_f_ref_hz=ly.dispersion_f_ref_hz,
                )
                for ly in sorted_lys
            ]
            if float(top_ly.eps_r) <= 1.05:
                cloned_layers[-1].y_top_m = cloned_layers[-1].y_bot_m + target_air
            else:
                used_tags = {int(ly.tag) for ly in cloned_layers} | {99}
                air_tag = 1 if 1 not in used_tags else (max(used_tags) + 1)
                cloned_layers.append(
                    StackupLayer(
                        name="auto_air_cushion",
                        y_bot_m=float(top_ly.y_top_m),
                        y_top_m=float(top_ly.y_top_m) + target_air,
                        eps_r=1.0,
                        tan_delta=0.0,
                        tag=air_tag,
                    )
                )
            ir_eff = _replace(ir, layers=cloned_layers)

    port_axis, _, _ = _resolve_3d_port_axis(ir_eff)
    f_max_res = (
        float(port_freq_range_hz[1])
        if port_freq_range_hz is not None and port_freq_range_hz[1] > 0.0
        else float(mode_freq_hz)
    )
    max_er_res = max((float(ly.eps_r) for ly in ir_eff.layers), default=1.0)
    lam_g = 299_792_458.0 / max(f_max_res * _math.sqrt(max(max_er_res, 1.0)), 1.0)
    if nx is None:
        if port_axis == "x":
            eff_nx = max(4, min(32, int(_math.ceil(float(ir_eff.x_span_m) / (lam_g / 6.0)))))
        elif port_axis == "lumped":
            eff_nx = max(4, min(12, int(_math.ceil(float(ir_eff.x_span_m) / (lam_g / 4.0)))))
        else:
            eff_nx = 4
    else:
        eff_nx = int(nx)
    if nz is None:
        if port_axis == "z":
            eff_nz = max(6, min(32, int(_math.ceil(float(ir_eff.z_span_m) / (lam_g / 6.0)))))
        elif port_axis == "lumped":
            eff_nz = max(4, min(12, int(_math.ceil(float(ir_eff.z_span_m) / (lam_g / 4.0)))))
        else:
            eff_nz = 6
    else:
        eff_nz = int(nz)
    z_ref_p0: float | None = None
    z_ref_p1: float | None = None
    if isinstance(z_ref_ohm, str):
        if z_ref_ohm.strip().lower() != "modal":
            raise ValueError(
                f"Invalid z_ref_ohm {z_ref_ohm!r}; expected positive float, 'modal', or None"
            )
    elif z_ref_ohm is not None:
        zr = float(z_ref_ohm)
        if not np.isfinite(zr) or zr <= 0.0:
            raise ValueError(f"z_ref_ohm must be finite and positive, got {z_ref_ohm!r}")
        z_ref_p0 = zr
        z_ref_p1 = zr
    elif len(ir_eff.ports) == 2:
        p0_z = float(ir_eff.ports[0].z0_ohm)
        p1_z = float(ir_eff.ports[1].z0_ohm)
        z_ref_p0 = p0_z if np.isfinite(p0_z) and p0_z > 0.0 else None
        z_ref_p1 = p1_z if np.isfinite(p1_z) and p1_z > 0.0 else None
    mesh = extrude_layout_ir_to_3d_tagged_mesh(
        ir_eff,
        copper_thickness_um=copper_thickness_um,
        nx=eff_nx,
        nz=eff_nz,
        ny_per_layer=ny_per_layer,
        use_voronoi_lfs=use_voronoi_lfs,
        lfs_scale=lfs_scale,
        edge_grading=edge_grading,
    )
    mats: dict[int, MaterialSpec] = {}
    for ly in ir_eff.layers:
        dmod: Any | None = None
        if ly.dispersion_kind is not None:
            dk = str(ly.dispersion_kind).strip().lower()
            f_ref = float(ly.dispersion_f_ref_hz or mode_freq_hz)
            if dk in ("djordjevic_sarkar", "ds"):
                dmod = DjordjevicSarkarMaterial(
                    eps_r_ref=float(ly.eps_r),
                    tan_delta_ref=float(ly.tan_delta),
                    f_ref_hz=f_ref,
                )
            elif dk == "debye":
                d_eps = 2.0 * float(ly.eps_r) * max(float(ly.tan_delta), 0.0)
                eps_inf = max(1.0, float(ly.eps_r) - 0.5 * d_eps)
                tau_s = 1.0 / max(2.0 * _math.pi * f_ref, 1.0)
                dmod = MultiPoleDebyeMaterial(eps_inf=eps_inf, poles=((d_eps, tau_s),))
            else:
                raise ValueError(
                    f"Unsupported dispersion_kind {ly.dispersion_kind!r}; "
                    "expected 'djordjevic_sarkar' or 'debye'"
                )
        mats[int(ly.tag)] = MaterialSpec(
            eps_r=float(ly.eps_r),
            tan_delta=float(ly.tan_delta),
            dispersive_model=dmod,
        )
    tet_tags_arr = np.asarray(mesh["tet_tags"], dtype=np.int64)
    if bool(np.any(tet_tags_arr == 99)):
        mats[99] = MaterialSpec(eps_r=1.0, tan_delta=0.0)
    for k_dc, dc in enumerate(ir_eff.dielectric_cutouts):
        is_air_dc = abs(float(dc.eps_r) - 1.0) <= 1e-12 and abs(float(dc.tan_delta)) <= 1e-15
        dc_tag = 99 if is_air_dc else (900 + k_dc)
        if dc_tag != 99 and bool(np.any(tet_tags_arr == dc_tag)):
            mats[dc_tag] = MaterialSpec(
                eps_r=float(dc.eps_r),
                tan_delta=float(dc.tan_delta),
            )
    if float(huray_radius_m) > 0.0:
        metal_bc = BoundarySpec(
            kind="sibc",
            sigma_s_per_m=float(sibc_sigma if sibc_sigma is not None else 5.8e7),
            huray_radius_m=float(huray_radius_m),
        )
    elif sibc_sigma is not None:
        metal_bc = BoundarySpec(kind="sibc", sigma_s_per_m=float(sibc_sigma))
    else:
        metal_bc = BoundarySpec(kind="pec")
    bcs: dict[int, BoundarySpec] = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref_p0, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref_p1, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        13: metal_bc,
    }
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    if bool(np.any(tri_tags == 14)):
        bcs[14] = BoundarySpec(kind="febi" if enc_kind == "febi" else "abc")
    if bool(np.any(tri_tags == 15)):
        bcs[15] = metal_bc
    if bool(np.any(tri_tags == 16)):
        bcs[16] = BoundarySpec(kind="pmc")
    for lp in _compute_lumped_port_sheets(ir_eff):
        lp_tag = int(lp["tag"])
        if not bool(np.any(tri_tags == lp_tag)):
            raise ValueError(
                f"Lumped port index {int(lp['port_index'])} (surface tag {lp_tag}, "
                f"wall={lp.get('wall')}, orientation={lp.get('orientation', 'vertical')}) "
                "matched zero mesh triangles; refine mesh or adjust port position/width."
            )
        bcs[lp_tag] = BoundarySpec(
            kind="lumped_port",
            port_index=int(lp["port_index"]),
            z_ref_ohm=float(lp["z0_ohm"]),
            lumped_width_m=float(lp["width_m"]),
            lumped_height_m=float(lp["height_m"]),
            port_axis_dir=tuple(lp.get("axis_dir", (0.0, 1.0, 0.0))),
        )
    for rlc_idx, le in enumerate(ir_eff.lumped_elements):
        st = _compute_lumped_rlc_strip(le)
        if st is None:
            continue
        r_tag = 200 + rlc_idx
        if not bool(np.any(tri_tags == r_tag)):
            raise ValueError(
                f"Lumped RLC element {le.name!r} (kind={st['kind']}, surface tag {r_tag}) "
                "matched zero mesh triangles; refine mesh or adjust pad coordinates/width."
            )
        kd = st["kind"]
        bcs[r_tag] = BoundarySpec(
            kind="lumped_rlc",
            r_ohm=st["value_si"] if kd == "R" else None,
            l_h=st["value_si"] if kd == "L" else None,
            c_f=st["value_si"] if kd == "C" else None,
            lumped_width_m=float(st["width_m"]),
            lumped_height_m=float(st["length_m"]),
            port_axis_dir=st["dir"],
        )

    use_curved = False
    if curved_p2 and ir_eff.vias:
        from rfauto_helm.fem.curved_tet_p2 import (
            AnalyticCylinderSpec,
            curve_p2_mesh_analytic_cylinders,
        )

        # Runs strictly AFTER apply_hilbert_tet_order(mesh) in extrude_layout_ir_to_3d_tagged_mesh
        via_cyls = [
            AnalyticCylinderSpec(
                center=(float(v.x_m), 0.0, float(v.z_m)),
                axis=(0.0, 1.0, 0.0),
                radius_m=float(v.radius_m),
                axial_min=float(v.y_bot_m),
                axial_max=float(v.y_top_m),
                surface_tags=(15,),
                name=str(v.name),
            )
            for v in ir_eff.vias
            if float(v.radius_m) > 0.0
        ]
        if via_cyls:
            curve_p2_mesh_analytic_cylinders(mesh, via_cyls, min_det_ratio=0.25)
            use_curved = True

    eff_order = "mixed" if (hybrid_hp and order_mode == "2") else str(order_mode)
    if hybrid_hp and order_mode == "1":
        raise ValueError(
            "Conflicting options: hybrid_hp=True cannot be combined with order_mode='1'"
        )
    upg_tets: np.ndarray | None = None
    if eff_order == "mixed":
        from rfauto_helm.fem.hybrid_p_fem import select_layout_p2_upgrade_tets

        upg_tets = select_layout_p2_upgrade_tets(mesh, ir_eff.layers)
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name=ir_eff.name,
        mode_freq_hz=float(mode_freq_hz),
        port_freq_range_hz=port_freq_range_hz,
        curved_geometry=use_curved,
        order_mode=eff_order,  # type: ignore[arg-type]
        p2_upgrade_tets=upg_tets,
    )
    return sys_em, mesh


__all__ = [
    "AutoPortSpec",
    "CircularAntipad",
    "DielectricCutout",
    "KeepoutPoly",
    "LayoutDesignIR",
    "LumpedElement",
    "StackupLayer",
    "TracePoly",
    "TraceRect",
    "ViaCyl",
    "build_layout_3d_system",
    "extrude_layout_ir_to_3d_tagged_mesh",
]
