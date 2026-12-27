"""Pure-stdlib AutoCAD DXF ASCII layout importer."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_helm.io.importers.common import (
    _IDENTITY_AFFINE,
    Affine2D,
    _affine_scale_factor,
    _apply_affine_pts,
    _circle_ring_2d,
    _compose_affine,
    _expand_polyline_to_polygon,
    _guaranteed_interior_point_2d,
    _point_in_ring_2d,
    _signed_ring_area,
)
from rfauto_helm.io.importers.gerber import (
    _auto_ports_and_finalize_cam_ir,
    _resolve_cam_stackup_spec,
)
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    ViaCyl,
)
from rfauto_helm.io.text_io import read_text_bom_safe


def _dxf_bulge_arc_points(
    p0: tuple[float, float], p1: tuple[float, float], bulge: float
) -> list[tuple[float, float]]:
    """Discretize a DXF polyline segment from `p0` to `p1` with `bulge = tan(theta / 4)`."""
    if abs(bulge) <= 1e-9:
        return [p0, p1]
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    chord = math.hypot(dx, dz)
    if chord <= 1e-12:
        return [p0]
    theta = 4.0 * math.atan(bulge)
    sin_half = math.sin(0.5 * abs(theta))
    if sin_half <= 1e-12:
        return [p0, p1]
    rad = 0.5 * chord / sin_half
    # Signed distance from chord midpoint to arc center along left normal (-dz, dx)/chord
    cot_half = (1.0 - bulge * bulge) / (2.0 * bulge)
    mx, mz = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    nx_u, nz_u = -dz / chord, dx / chord
    cx = mx + 0.5 * chord * cot_half * nx_u
    cz = mz + 0.5 * chord * cot_half * nz_u
    a0 = math.atan2(p0[1] - cz, p0[0] - cx)
    n_st = max(6, min(64, int(math.ceil(abs(theta) / (math.pi / 20.0)))))
    pts = [p0]
    for k in range(1, n_st):
        ak = a0 + theta * (float(k) / float(n_st))
        pts.append((cx + rad * math.cos(ak), cz + rad * math.sin(ak)))
    pts.append(p1)
    return pts

def _assemble_closed_loops_from_segments(
    polylines: Sequence[Sequence[tuple[float, float]]],
    tol_m: float = 2.0e-6,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Chain endpoint-connected DXF `LINE` + `ARC` polylines into closed simple polygon loops."""
    inv_tol = 1.0 / max(tol_m, 1e-9)

    def _snap(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * inv_tol)), int(round(pt[1] * inv_tol)))

    closed_loops: list[list[tuple[float, float]]] = []
    open_chains: list[list[tuple[float, float]]] = []
    for pl in polylines:
        if len(pl) < 2:
            continue
        if len(pl) >= 3 and math.hypot(pl[0][0] - pl[-1][0], pl[0][1] - pl[-1][1]) <= tol_m:
            closed_loops.append(list(pl[:-1]))
        else:
            open_chains.append(list(pl))

    used = [False] * len(open_chains)
    adj: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for idx, ch in enumerate(open_chains):
        adj.setdefault(_snap(ch[0]), []).append((idx, False))
        adj.setdefault(_snap(ch[-1]), []).append((idx, True))

    unclosed_out: list[list[tuple[float, float]]] = []
    for idx in range(len(open_chains)):
        if used[idx]:
            continue
        used[idx] = True
        cur = list(open_chains[idx])
        start_key = _snap(cur[0])
        while True:
            end_key = _snap(cur[-1])
            if end_key == start_key and len(cur) >= 4:
                closed_loops.append(cur[:-1])
                break
            cands = [item for item in adj.get(end_key, ()) if not used[item[0]]]
            if not cands:
                unclosed_out.append(cur)
                break
            next_idx, rev = cands[0]
            used[next_idx] = True
            seg_pts = list(reversed(open_chains[next_idx])) if rev else list(open_chains[next_idx])
            cur.extend(seg_pts[1:])

    return closed_loops, unclosed_out

_DXF_NON_COPPER_TOKENS: frozenset[str] = frozenset(
    {
        "BOARD",
        "OUTLINE",
        "EDGE",
        "CUTS",
        "PROFILE",
        "MILL",
        "ROUT",
        "ROUTE",
        "SILK",
        "SILKSCREEN",
        "LEGEND",
        "SOLDERMASK",
        "MASK",
        "PASTE",
        "KEEPOUT",
        "COURTYARD",
        "CRTYD",
        "FAB",
        "DIM",
        "DIMENSION",
        "DIMENSIONS",
        "CAVITY",
        "MECH",
        "MECHANICAL",
        "TEXT",
        "NOTE",
        "NOTES",
        "TITLE",
        "BLOCK",
        "FRAME",
        "DEFPOINTS",
        "STACKUP",
        "SECTION",
        "TABLES",
        "DRAWING",
        "ASSEMBLY",
        "ASSY",
        "DOC",
        "REFDES",
        "CUTOUT",
        "BORDER",
    }
)

def _classify_dxf_layer_role(layer_name: str) -> str:
    """Classify a DXF layer name into ``'npth' | 'drill_via' | 'non_copper' | 'copper'``."""
    lu = layer_name.strip().upper()
    if any(k in lu for k in ("NPTH", "NONPLATED", "UNPLATED", "NON_PLATED", "NON-PLATED")):
        return "npth"
    if any(k in lu for k in ("VIA", "PTH", "DRILL", "HOLE")):
        return "drill_via"
    toks = [t for t in re.split(r"[_\-.\s]+", lu) if t]
    if any(t in _DXF_NON_COPPER_TOKENS for t in toks):
        return "non_copper"
    return "copper"

def _try_circle_from_loop(
    pts: Sequence[tuple[float, float]], *, rel_tol: float = 0.08
) -> tuple[float, float, float] | None:
    """Return ``(cx, cz, radius)`` if a closed loop is near-circular within ``rel_tol``."""
    if len(pts) < 4:
        return None
    cx = sum(p[0] for p in pts) / len(pts)
    cz = sum(p[1] for p in pts) / len(pts)
    radii = [math.hypot(p[0] - cx, p[1] - cz) for p in pts]
    r_mean = sum(radii) / len(radii)
    if r_mean <= 1e-12:
        return None
    if max(abs(r - r_mean) for r in radii) <= rel_tol * r_mean:
        return (cx, cz, r_mean)
    return None

def import_dxf_to_layout_ir(
    dxf_path: str | Path,
    *,
    stackup_spec: Mapping[str, Any] | str | Path | None = None,
    copper_layers: Sequence[str] | None = None,
    simplify_tol_m: float = 1.0e-6,
    name: str | None = None,
    margin_x_m: float = 0.5e-3,
) -> LayoutDesignIR:
    """Clean-room ASCII DXF closed-loop RF layout importer (`v2.3.0`, zero GPL/third-party deps).

    Parses `$INSUNITS`, `BLOCKS` (`INSERT`), `LWPOLYLINE` (with circular bulge & width),
    `POLYLINE`/`VERTEX`, `CIRCLE`, `SOLID`, and endpoint-chained `LINE` + `ARC` closed loops,
    resolving outer copper contours and enclosed cutout holes via Rust `i_overlay`.
    """
    from rfauto_helm import _helm_core

    clean_fn = _helm_core.clean_layout_polygons_rs
    dp = Path(dxf_path)
    if not dp.is_file():
        raise FileNotFoundError(f"DXF file not found: {dp}")
    lines = read_text_bom_safe(dp, errors="replace").splitlines()
    pairs: list[tuple[int, str]] = []
    for k in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[k].strip())
        except ValueError:
            continue
        pairs.append((code, lines[k + 1].strip()))

    insunits_map = {
        1: 0.0254,      # Inches
        2: 0.3048,      # Feet
        4: 1.0e-3,      # Millimeters (default)
        5: 1.0e-2,      # Centimeters
        6: 1.0,         # Meters
        13: 1.0e-6,     # Microns
        14: 2.54e-5,    # Mils
    }
    unit_scale = 1.0e-3
    n_p = len(pairs)
    idx = 0
    section = ""

    # Parse HEADER for $INSUNITS and collect BLOCKS + ENTITIES
    blocks_ents: dict[str, list[tuple[str, list[tuple[int, str]]]]] = {}
    top_ents: list[tuple[str, list[tuple[int, str]]]] = []
    cur_block_name: str | None = None

    while idx < n_p:
        c, v = pairs[idx]
        if c == 0 and v == "SECTION" and idx + 1 < n_p and pairs[idx + 1][0] == 2:
            section = pairs[idx + 1][1].upper()
            idx += 2
            continue
        if c == 0 and v == "ENDSEC":
            section = ""
            cur_block_name = None
            idx += 1
            continue
        if section == "HEADER":
            if c == 9 and v == "$INSUNITS" and idx + 1 < n_p:
                try:
                    u_code = int(pairs[idx + 1][1])
                    unit_scale = insunits_map.get(u_code, 1.0e-3)
                except ValueError:
                    pass
                idx += 2
                continue
            idx += 1
            continue
        if section == "BLOCKS":
            if c == 0 and v == "BLOCK":
                idx += 1
                bname = ""
                while idx < n_p and pairs[idx][0] != 0:
                    if pairs[idx][0] == 2:
                        bname = pairs[idx][1]
                    idx += 1
                cur_block_name = bname
                blocks_ents.setdefault(bname, [])
                continue
            if c == 0 and v == "ENDBLK":
                cur_block_name = None
                idx += 1
                continue
        if section in ("BLOCKS", "ENTITIES") and c == 0:
            etype = v.upper()
            idx += 1
            epairs: list[tuple[int, str]] = []
            if etype == "POLYLINE":
                while idx < n_p and not (pairs[idx][0] == 0 and pairs[idx][1].upper() == "SEQEND"):
                    epairs.append(pairs[idx])
                    idx += 1
                if idx < n_p:
                    idx += 1
            else:
                while idx < n_p and pairs[idx][0] != 0:
                    epairs.append(pairs[idx])
                    idx += 1
            if section == "BLOCKS" and cur_block_name is not None:
                blocks_ents[cur_block_name].append((etype, epairs))
            elif section == "ENTITIES":
                top_ents.append((etype, epairs))
            continue
        idx += 1

    closed_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    loose_segs_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    stroked_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    vias_dxf: list[tuple[float, float, float]] = []
    ignored_non_copper_set: set[str] = set()
    explicit_cu_upper = (
        {str(s).strip().upper() for s in copper_layers if str(s).strip()}
        if copper_layers is not None
        else None
    )

    def _emit_entity_list(
        elist: Sequence[tuple[str, list[tuple[int, str]]]],
        tf: Affine2D,
        depth: int,
    ) -> None:
        if depth > 16:
            return
        sc = _affine_scale_factor(tf)
        for etype, ep in elist:
            layer_nm = "0"
            for gc, gv in ep:
                if gc == 8:
                    layer_nm = gv.strip() or "0"
                    break
            lu = layer_nm.upper()
            role = _classify_dxf_layer_role(layer_nm)
            is_explicit_cu = explicit_cu_upper is not None and lu in explicit_cu_upper
            if explicit_cu_upper is not None and not is_explicit_cu:
                if role in ("npth", "non_copper"):
                    ignored_non_copper_set.add(layer_nm)
                    continue
                if role == "copper":
                    ignored_non_copper_set.add(layer_nm)
                    continue
            elif explicit_cu_upper is None and role in ("npth", "non_copper"):
                ignored_non_copper_set.add(layer_nm)
                continue
            treat_as_drill_via = (role == "drill_via") and not is_explicit_cu

            if etype == "INSERT":
                bname = ""
                ix_m, iz_m = 0.0, 0.0
                sx_i, sz_i = 1.0, 1.0
                rot_i = 0.0
                for gc, gv in ep:
                    if gc == 2:
                        bname = gv
                    elif gc == 10:
                        ix_m = float(gv) * unit_scale
                    elif gc == 20:
                        iz_m = float(gv) * unit_scale
                    elif gc == 41:
                        sx_i = float(gv)
                    elif gc == 42:
                        sz_i = float(gv)
                    elif gc == 50:
                        rot_i = float(gv)
                if bname in blocks_ents:
                    rad_i = math.radians(rot_i)
                    ci, si = math.cos(rad_i), math.sin(rad_i)
                    child_tf: Affine2D = (
                        (ci * sx_i, -si * sz_i, si * sx_i, ci * sz_i),
                        (ix_m, iz_m),
                    )
                    _emit_entity_list(blocks_ents[bname], _compose_affine(tf, child_tf), depth + 1)

            elif etype == "CIRCLE":
                cx, cz, rad = 0.0, 0.0, 0.0
                for gc, gv in ep:
                    if gc == 10:
                        cx = float(gv) * unit_scale
                    elif gc == 20:
                        cz = float(gv) * unit_scale
                    elif gc == 40:
                        rad = abs(float(gv)) * unit_scale
                if rad > 1e-12:
                    gpt = _apply_affine_pts(tf, [(cx, cz)])[0]
                    if treat_as_drill_via:
                        vias_dxf.append((gpt[0], gpt[1], rad * sc))
                    else:
                        ring = _apply_affine_pts(tf, _circle_ring_2d(cx, cz, rad, 24))
                        closed_by_layer.setdefault(layer_nm, []).append(ring)

            elif etype == "LWPOLYLINE":
                flags = 0
                const_w = 0.0
                verts: list[tuple[float, float, float]] = []  # (x, z, bulge)
                cur_vx: float | None = None
                cur_vz = 0.0
                cur_b = 0.0
                for gc, gv in ep:
                    if gc == 70:
                        flags = int(gv)
                    elif gc == 43:
                        const_w = abs(float(gv)) * unit_scale
                    elif gc == 10:
                        if cur_vx is not None:
                            verts.append((cur_vx, cur_vz, cur_b))
                        cur_vx = float(gv) * unit_scale
                        cur_vz = 0.0
                        cur_b = 0.0
                    elif gc == 20:
                        cur_vz = float(gv) * unit_scale
                    elif gc == 42:
                        cur_b = float(gv)
                if cur_vx is not None:
                    verts.append((cur_vx, cur_vz, cur_b))
                if len(verts) < 2:
                    continue
                is_closed = bool(flags & 1) or (
                    len(verts) >= 3
                    and math.hypot(verts[0][0] - verts[-1][0], verts[0][1] - verts[-1][1]) <= 1e-9
                )
                poly_pts: list[tuple[float, float]] = []
                n_seg = len(verts) if (flags & 1) else (len(verts) - 1)
                for si_v in range(n_seg):
                    p_a = (verts[si_v][0], verts[si_v][1])
                    p_b = (verts[(si_v + 1) % len(verts)][0], verts[(si_v + 1) % len(verts)][1])
                    b_v = verts[si_v][2]
                    seg_arc = _dxf_bulge_arc_points(p_a, p_b, b_v)
                    if not poly_pts:
                        poly_pts.extend(seg_arc)
                    else:
                        poly_pts.extend(seg_arc[1:])
                tf_pts = _apply_affine_pts(tf, poly_pts)
                if treat_as_drill_via:
                    if is_closed:
                        if (
                            len(tf_pts) >= 2
                            and math.hypot(
                                tf_pts[0][0] - tf_pts[-1][0], tf_pts[0][1] - tf_pts[-1][1]
                            )
                            <= 1e-9
                        ):
                            tf_pts.pop()
                        circ = _try_circle_from_loop(tf_pts)
                        if circ is not None:
                            vias_dxf.append(circ)
                    continue
                if const_w > 1e-9 and not is_closed:
                    exp_r = _expand_polyline_to_polygon(tf_pts, const_w * sc, pathtype=1)
                    if len(exp_r) >= 3:
                        stroked_by_layer.setdefault(layer_nm, []).append(exp_r)
                elif is_closed:
                    if (
                        len(tf_pts) >= 2
                        and math.hypot(tf_pts[0][0] - tf_pts[-1][0], tf_pts[0][1] - tf_pts[-1][1])
                        <= 1e-9
                    ):
                        tf_pts.pop()
                    if len(tf_pts) >= 3:
                        closed_by_layer.setdefault(layer_nm, []).append(tf_pts)
                else:
                    loose_segs_by_layer.setdefault(layer_nm, []).append(tf_pts)

            elif etype == "POLYLINE":
                if treat_as_drill_via:
                    continue
                flags = 0
                verts_pl: list[tuple[float, float, float]] = []
                in_v = False
                vx, vz, vb = 0.0, 0.0, 0.0
                for gc, gv in ep:
                    if gc == 0 and gv.upper() == "VERTEX":
                        if in_v:
                            verts_pl.append((vx, vz, vb))
                        in_v = True
                        vx, vz, vb = 0.0, 0.0, 0.0
                    elif not in_v and gc == 70:
                        flags = int(gv)
                    elif in_v:
                        if gc == 10:
                            vx = float(gv) * unit_scale
                        elif gc == 20:
                            vz = float(gv) * unit_scale
                        elif gc == 42:
                            vb = float(gv)
                if in_v:
                    verts_pl.append((vx, vz, vb))
                if len(verts_pl) >= 2:
                    is_closed = bool(flags & 1) or (
                        len(verts_pl) >= 3
                        and math.hypot(
                            verts_pl[0][0] - verts_pl[-1][0], verts_pl[0][1] - verts_pl[-1][1]
                        )
                        <= 1e-9
                    )
                    pts_pl: list[tuple[float, float]] = []
                    n_seg = len(verts_pl) if (flags & 1) else (len(verts_pl) - 1)
                    for si_v in range(n_seg):
                        pa = (verts_pl[si_v][0], verts_pl[si_v][1])
                        pb = (
                            verts_pl[(si_v + 1) % len(verts_pl)][0],
                            verts_pl[(si_v + 1) % len(verts_pl)][1],
                        )
                        seg_a = _dxf_bulge_arc_points(pa, pb, verts_pl[si_v][2])
                        pts_pl.extend(seg_a if not pts_pl else seg_a[1:])
                    tf_pts = _apply_affine_pts(tf, pts_pl)
                    if is_closed:
                        if (
                            len(tf_pts) >= 2
                            and math.hypot(
                                tf_pts[0][0] - tf_pts[-1][0], tf_pts[0][1] - tf_pts[-1][1]
                            )
                            <= 1e-9
                        ):
                            tf_pts.pop()
                        if len(tf_pts) >= 3:
                            closed_by_layer.setdefault(layer_nm, []).append(tf_pts)
                    else:
                        loose_segs_by_layer.setdefault(layer_nm, []).append(tf_pts)

            elif etype == "LINE":
                if treat_as_drill_via:
                    continue
                x0, z0, x1, z1 = 0.0, 0.0, 0.0, 0.0
                for gc, gv in ep:
                    if gc == 10:
                        x0 = float(gv) * unit_scale
                    elif gc == 20:
                        z0 = float(gv) * unit_scale
                    elif gc == 11:
                        x1 = float(gv) * unit_scale
                    elif gc == 21:
                        z1 = float(gv) * unit_scale
                if math.hypot(x1 - x0, z1 - z0) > 1e-12:
                    loose_segs_by_layer.setdefault(layer_nm, []).append(
                        _apply_affine_pts(tf, [(x0, z0), (x1, z1)])
                    )

            elif etype == "ARC":
                if treat_as_drill_via:
                    continue
                cx, cz, rad, a0_deg, a1_deg = 0.0, 0.0, 0.0, 0.0, 360.0
                for gc, gv in ep:
                    if gc == 10:
                        cx = float(gv) * unit_scale
                    elif gc == 20:
                        cz = float(gv) * unit_scale
                    elif gc == 40:
                        rad = abs(float(gv)) * unit_scale
                    elif gc == 50:
                        a0_deg = float(gv)
                    elif gc == 51:
                        a1_deg = float(gv)
                if rad > 1e-12:
                    da_deg = a1_deg - a0_deg
                    while da_deg <= 0.0:
                        da_deg += 360.0
                    n_st = max(6, min(64, int(math.ceil(da_deg / 7.5))))
                    arc_p = [
                        (
                            cx + rad * math.cos(math.radians(a0_deg + da_deg * k / float(n_st))),
                            cz + rad * math.sin(math.radians(a0_deg + da_deg * k / float(n_st))),
                        )
                        for k in range(n_st + 1)
                    ]
                    loose_segs_by_layer.setdefault(layer_nm, []).append(
                        _apply_affine_pts(tf, arc_p)
                    )

            elif etype in ("SOLID", "TRACE"):
                if treat_as_drill_via:
                    continue
                coords_s = {10: 0.0, 20: 0.0, 11: 0.0, 21: 0.0, 12: 0.0, 22: 0.0, 13: 0.0, 23: 0.0}
                has_4 = False
                for gc, gv in ep:
                    if gc in coords_s:
                        coords_s[gc] = float(gv) * unit_scale
                        if gc in (13, 23):
                            has_4 = True
                # DXF SOLID vertex order is (0, 1, 3, 2)!
                ring_s = [
                    (coords_s[10], coords_s[20]),
                    (coords_s[11], coords_s[21]),
                ]
                if has_4:
                    ring_s.append((coords_s[13], coords_s[23]))
                ring_s.append((coords_s[12], coords_s[22]))
                closed_by_layer.setdefault(layer_nm, []).append(_apply_affine_pts(tf, ring_s))

    _emit_entity_list(top_ents, _IDENTITY_AFFINE, 0)

    all_dxf_layers = sorted(
        set(closed_by_layer.keys()) | set(loose_segs_by_layer.keys()) | set(stroked_by_layer.keys())
    )
    if all_dxf_layers != ["0"] and "0" in all_dxf_layers and not (
        closed_by_layer.get("0") or loose_segs_by_layer.get("0") or stroked_by_layer.get("0")
    ):
        all_dxf_layers.remove("0")
    if not all_dxf_layers:
        ignored_list = sorted(ignored_non_copper_set)
        raise ValueError(
            f"No copper polygon entities found in DXF {dp} "
            f"(detected non-copper/filtered layers: {ignored_list}; "
            "specify copper layers explicitly via --copper-layers)"
        )

    # Pre-assemble loops per candidate layer so empty layers are skipped before stackup mapping
    assembled_by_layer: dict[
        str, tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]
    ] = {}
    non_empty_dxf_layers: list[str] = []
    for lnm in all_dxf_layers:
        assembled_closed, _unclosed = _assemble_closed_loops_from_segments(
            loose_segs_by_layer.get(lnm, ())
        )
        loops = list(closed_by_layer.get(lnm, ())) + assembled_closed
        outers_d: list[list[tuple[float, float]]] = []
        holes_d: list[list[tuple[float, float]]] = []
        for i_l, ring_i in enumerate(loops):
            if len(ring_i) < 3 or abs(_signed_ring_area(ring_i)) <= 1e-16:
                continue
            pt_test = _guaranteed_interior_point_2d(ring_i, [])
            ai = abs(_signed_ring_area(ring_i))
            depth_c = 0
            for j_l, ring_j in enumerate(loops):
                if i_l == j_l or len(ring_j) < 3:
                    continue
                aj = abs(_signed_ring_area(ring_j))
                if aj > ai + 1e-15 and _point_in_ring_2d(pt_test[0], pt_test[1], ring_j):
                    depth_c += 1
            if depth_c % 2 == 0:
                outers_d.append(ring_i)
            else:
                holes_d.append(ring_i)
        outers_d.extend(stroked_by_layer.get(lnm, ()))
        is_explicit_lnm = explicit_cu_upper is not None and lnm.upper() in explicit_cu_upper
        if not outers_d and not is_explicit_lnm:
            continue
        assembled_by_layer[lnm] = (outers_d, holes_d)
        non_empty_dxf_layers.append(lnm)

    if not non_empty_dxf_layers:
        ignored_list = sorted(ignored_non_copper_set)
        raise ValueError(
            f"No closed copper polygon layers remained in DXF {dp} "
            f"(detected non-copper/filtered layers: {ignored_list}; "
            "specify copper layers explicitly via --copper-layers)"
        )

    layer_y_map, layers_out, spec_d = _resolve_cam_stackup_spec(stackup_spec, non_empty_dxf_layers)
    raw_shapes_by_layer: dict[str, list[dict[str, Any]]] = {}

    for lnm in non_empty_dxf_layers:
        if lnm not in layer_y_map:
            continue
        outers_d, holes_d = assembled_by_layer[lnm]
        if not outers_d:
            raw_shapes_by_layer[lnm] = []
            continue
        subj_d = [[[float(p[0]), float(p[1])] for p in r] for r in outers_d]
        clip_d = (
            [[[float(p[0]), float(p[1])] for p in h] for h in holes_d] if holes_d else None
        )
        cleaned = clean_fn(subj_d, clip_d, 1.0e-9, 1.0e-13, float(simplify_tol_m))
        raw_shapes_by_layer[lnm] = [
            {
                "outer": [(float(pt[0]), float(pt[1])) for pt in sh["outer"].tolist()],
                "holes": [
                    [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                    for hh in sh["holes"]
                    if len(hh) >= 3
                ],
                "net": "",
            }
            for sh in cleaned
            if len(sh["outer"]) >= 3
        ]

    cu_ys = sorted(layer_y_map.values())
    vy0 = cu_ys[0] if len(cu_ys) >= 2 else 0.0
    vy1 = cu_ys[-1] if cu_ys else 0.508e-3
    vias_out = [
        ViaCyl(
            name=f"dxf_via_{idx_v}",
            x_m=vx,
            z_m=vz,
            y_bot_m=vy0,
            y_top_m=vy1,
            radius_m=vr,
            n_sides=16,
        )
        for idx_v, (vx, vz, vr) in enumerate(vias_dxf)
    ]

    return _auto_ports_and_finalize_cam_ir(
        name=name or dp.stem,
        fmt_tag="dxf",
        layers=layers_out,
        layer_y_map=layer_y_map,
        raw_shapes_by_layer=raw_shapes_by_layer,
        vias=vias_out,
        antipads_raw=[],
        flashed_pads=[],
        spec_dict=spec_d,
        margin_x_m=margin_x_m,
        extra_meta={"ignored_non_copper_layers": sorted(ignored_non_copper_set)},
    )

