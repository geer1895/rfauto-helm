"""Shared 2D geometry, affine transforms, hierarchy expansion, and net helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    TracePoly,
    TraceRect,
)

Affine2D = tuple[tuple[float, float, float, float], tuple[float, float]]

_IDENTITY_AFFINE: Affine2D = ((1.0, 0.0, 0.0, 1.0), (0.0, 0.0))

def _make_affine(
    tx: float = 0.0,
    ty: float = 0.0,
    *,
    reflect_x: bool = False,
    mag: float = 1.0,
    angle_deg: float = 0.0,
) -> Affine2D:
    """Build GDSII/OASIS 2D transform: reflect-X -> scale(mag) -> rotate-CCW(angle) -> translate."""
    rad = math.radians(float(angle_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    m = float(mag)
    sy = -m if reflect_x else m
    # Apply [m 0; 0 sy] then [c -s; s c]
    a00 = c * m
    a01 = -s * sy
    a10 = s * m
    a11 = c * sy
    return ((a00, a01, a10, a11), (float(tx), float(ty)))

def _compose_affine(parent: Affine2D, child: Affine2D) -> Affine2D:
    (p00, p01, p10, p11), (ptx, pty) = parent
    (c00, c01, c10, c11), (ctx, cty) = child
    a00 = p00 * c00 + p01 * c10
    a01 = p00 * c01 + p01 * c11
    a10 = p10 * c00 + p11 * c10
    a11 = p10 * c01 + p11 * c11
    tx = p00 * ctx + p01 * cty + ptx
    ty = p10 * ctx + p11 * cty + pty
    return ((a00, a01, a10, a11), (tx, ty))

def _apply_affine_pts(
    tf: Affine2D, pts: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    (a00, a01, a10, a11), (tx, ty) = tf
    return [(a00 * x + a01 * y + tx, a10 * x + a11 * y + ty) for x, y in pts]

def _affine_scale_factor(tf: Affine2D) -> float:
    (a00, a01, a10, a11), _ = tf
    det = abs(a00 * a11 - a01 * a10)
    return math.sqrt(det) if det > 0.0 else 1.0

def _is_axis_aligned_rect(pts: list[tuple[float, float]], tol: float = 1e-11) -> bool:
    """Return True iff `pts` (open loop) is a 4-corner axis-aligned rectangle."""
    if len(pts) != 4:
        return False
    for k in range(4):
        x0, z0 = pts[k]
        x1, z1 = pts[(k + 1) % 4]
        if abs(x1 - x0) > tol and abs(z1 - z0) > tol:
            return False
    return True

def _expand_polyline_to_polygon(
    centerline: Sequence[tuple[float, float]],
    width_m: float,
    *,
    pathtype: int = 0,
    bgn_ext_m: float = 0.0,
    end_ext_m: float = 0.0,
    round_cap_segs: int = 6,
) -> list[tuple[float, float]]:
    """Expand a 2D centerline polyline with width into a closed simple polygon (open vertex ring).

    Supports GDSII/OASIS `pathtype`:
    - `0`: flush/butt ends
    - `1`: semicircular rounded ends
    - `2`: square half-width extended ends
    - `4`: custom `bgn_ext_m` / `end_ext_m` extensions
    """
    hw = 0.5 * abs(float(width_m))
    pts: list[tuple[float, float]] = []
    for x, y in centerline:
        xf, yf = float(x), float(y)
        if not pts or math.hypot(xf - pts[-1][0], yf - pts[-1][1]) > 1e-13:
            pts.append((xf, yf))
    if len(pts) < 2 or hw <= 1e-13:
        return []

    # Unit tangents & left normals per segment
    tangents: list[tuple[float, float]] = []
    normals: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        seg_l = math.hypot(dx, dy)
        tx, ty = dx / seg_l, dy / seg_l
        tangents.append((tx, ty))
        normals.append((-ty, tx))

    # Apply flush/square/custom start and end extensions
    ext0 = hw if pathtype == 2 else (float(bgn_ext_m) if pathtype == 4 else 0.0)
    ext1 = hw if pathtype == 2 else (float(end_ext_m) if pathtype == 4 else 0.0)
    if ext0 != 0.0:
        pts[0] = (pts[0][0] - ext0 * tangents[0][0], pts[0][1] - ext0 * tangents[0][1])
    if ext1 != 0.0:
        pts[-1] = (pts[-1][0] + ext1 * tangents[-1][0], pts[-1][1] + ext1 * tangents[-1][1])

    left_chain: list[tuple[float, float]] = []
    right_chain: list[tuple[float, float]] = []

    # Start vertex offsets
    left_chain.append((pts[0][0] + hw * normals[0][0], pts[0][1] + hw * normals[0][1]))
    right_chain.append((pts[0][0] - hw * normals[0][0], pts[0][1] - hw * normals[0][1]))

    # Interior miter joins (with bevel clamp against acute spikes)
    miter_limit = 2.5
    for i in range(1, len(pts) - 1):
        n0 = normals[i - 1]
        n1 = normals[i]
        bx = n0[0] + n1[0]
        by = n0[1] + n1[1]
        blen = math.hypot(bx, by)
        if blen <= 1e-9:
            left_chain.append((pts[i][0] + hw * n0[0], pts[i][1] + hw * n0[1]))
            left_chain.append((pts[i][0] + hw * n1[0], pts[i][1] + hw * n1[1]))
            right_chain.append((pts[i][0] - hw * n0[0], pts[i][1] - hw * n0[1]))
            right_chain.append((pts[i][0] - hw * n1[0], pts[i][1] - hw * n1[1]))
            continue
        ux, uy = bx / blen, by / blen
        denom = ux * n0[0] + uy * n0[1]
        if abs(denom) > 1.0 / miter_limit:
            scale = hw / denom
            left_chain.append((pts[i][0] + scale * ux, pts[i][1] + scale * uy))
            right_chain.append((pts[i][0] - scale * ux, pts[i][1] - scale * uy))
        else:
            left_chain.append((pts[i][0] + hw * n0[0], pts[i][1] + hw * n0[1]))
            left_chain.append((pts[i][0] + hw * n1[0], pts[i][1] + hw * n1[1]))
            right_chain.append((pts[i][0] - hw * n0[0], pts[i][1] - hw * n0[1]))
            right_chain.append((pts[i][0] - hw * n1[0], pts[i][1] - hw * n1[1]))

    # End vertex offsets
    left_chain.append((pts[-1][0] + hw * normals[-1][0], pts[-1][1] + hw * normals[-1][1]))
    right_chain.append((pts[-1][0] - hw * normals[-1][0], pts[-1][1] - hw * normals[-1][1]))

    ring: list[tuple[float, float]] = list(left_chain)
    if pathtype == 1:
        # Semicircular end cap around pts[-1] from +normal to -normal through +tangent
        a_start = math.atan2(normals[-1][1], normals[-1][0])
        for k in range(1, round_cap_segs):
            ang = a_start - math.pi * (k / float(round_cap_segs))
            ring.append((pts[-1][0] + hw * math.cos(ang), pts[-1][1] + hw * math.sin(ang)))
    ring.extend(reversed(right_chain))
    if pathtype == 1:
        # Semicircular start cap around pts[0] from -normal to +normal through -tangent
        a_start = math.atan2(-normals[0][1], -normals[0][0])
        for k in range(1, round_cap_segs):
            ang = a_start - math.pi * (k / float(round_cap_segs))
            ring.append((pts[0][0] + hw * math.cos(ang), pts[0][1] + hw * math.sin(ang)))
    return ring

def _discretize_3pt_arc(
    p0: tuple[float, float],
    pm: tuple[float, float],
    p1: tuple[float, float],
    *,
    max_step_deg: float = 15.0,
) -> list[tuple[float, float]]:
    """Discretize a 3-point circular arc `(start, mid, end)` into a polyline through `mid`."""
    x0, y0 = float(p0[0]), float(p0[1])
    xm, ym = float(pm[0]), float(pm[1])
    x1, y1 = float(p1[0]), float(p1[1])
    denom = 2.0 * (x0 * (ym - y1) + xm * (y1 - y0) + x1 * (y0 - ym))
    if abs(denom) <= 1e-18:
        return [(x0, y0), (xm, ym), (x1, y1)]
    r0sq = x0 * x0 + y0 * y0
    rmsq = xm * xm + ym * ym
    r1sq = x1 * x1 + y1 * y1
    ux = (r0sq * (ym - y1) + rmsq * (y1 - y0) + r1sq * (y0 - ym)) / denom
    uy = (r0sq * (x1 - xm) + rmsq * (x0 - x1) + r1sq * (xm - x0)) / denom
    rad = math.hypot(x0 - ux, y0 - uy)
    if rad <= 1e-13 or not math.isfinite(rad):
        return [(x0, y0), (xm, ym), (x1, y1)]

    a0 = math.atan2(y0 - uy, x0 - ux)
    am = math.atan2(ym - uy, xm - ux)
    a1 = math.atan2(y1 - uy, x1 - ux)
    two_pi = 2.0 * math.pi
    dm_ccw = (am - a0) % two_pi
    d1_ccw = (a1 - a0) % two_pi
    sweep = d1_ccw if dm_ccw <= d1_ccw else -(two_pi - d1_ccw)
    step_rad = math.radians(max(float(max_step_deg), 2.0))
    n_seg = max(4, int(math.ceil(abs(sweep) / step_rad)))
    pts: list[tuple[float, float]] = []
    for k in range(n_seg + 1):
        ang = a0 + sweep * (k / float(n_seg))
        pts.append((ux + rad * math.cos(ang), uy + rad * math.sin(ang)))
    return pts

@dataclass(slots=True)
class _CellBoundary:
    layer: int
    pts: list[tuple[float, float]]
    force_poly: bool = False

@dataclass(slots=True)
class _CellPath:
    layer: int
    pts: list[tuple[float, float]]
    width_m: float
    pathtype: int = 0
    abs_width: bool = False
    bgn_ext_m: float = 0.0
    end_ext_m: float = 0.0

@dataclass(slots=True)
class _CellRef:
    sname: str
    tf: Affine2D

@dataclass(slots=True)
class _CellDef:
    name: str
    boundaries: list[_CellBoundary] = field(default_factory=list)
    paths: list[_CellPath] = field(default_factory=list)
    refs: list[_CellRef] = field(default_factory=list)

def _expand_hierarchy_to_layout_ir(
    cells: Mapping[str, _CellDef],
    layer_y_map: Mapping[int, float],
    layers: Sequence[StackupLayer],
    *,
    name: str,
    prefix: str,
    margin_x_m: float = 0.0,
    top_cell: str | None = None,
    max_hierarchy_depth: int = 32,
    max_expanded_instances: int = 100_000,
) -> LayoutDesignIR:
    """Flatten a hierarchical cell library into `LayoutDesignIR` with cycle & bomb guards."""
    if not cells:
        return LayoutDesignIR(name=name, x_span_m=0.01, z_span_m=0.01, layers=list(layers))

    if top_cell is not None:
        if top_cell not in cells:
            raise ValueError(f"Requested top_cell {top_cell!r} not found in library")
        roots = [top_cell]
    else:
        referenced: set[str] = set()
        for cdef in cells.values():
            for ref in cdef.refs:
                referenced.add(ref.sname)
        roots = [cname for cname in cells if cname not in referenced]
        if not roots:
            raise ValueError("Cyclic cell hierarchy detected: no unreferenced root cell exists")

    traces: list[TraceRect] = []
    trace_polys: list[TracePoly] = []
    xs: list[float] = []
    zs: list[float] = []
    state = {"instances": 0}

    def _visit(cname: str, tf: Affine2D, depth: int, stack: set[str]) -> None:
        if cname in stack:
            raise ValueError(f"Cyclic cell reference detected involving {cname!r}")
        if depth > max_hierarchy_depth:
            raise ValueError(f"Hierarchy depth exceeds limit ({max_hierarchy_depth}) at {cname!r}")
        state["instances"] += 1
        if state["instances"] > max_expanded_instances:
            raise ValueError(
                f"Expanded cell instances exceed safety limit ({max_expanded_instances})"
            )
        cdef = cells.get(cname)
        if cdef is None:
            return
        stack.add(cname)
        try:
            for bnd in cdef.boundaries:
                if bnd.layer not in layer_y_map or len(bnd.pts) < 3:
                    continue
                ring = _apply_affine_pts(tf, bnd.pts)
                if (
                    len(ring) >= 2
                    and abs(ring[0][0] - ring[-1][0]) + abs(ring[0][1] - ring[-1][1]) <= 1e-12
                ):
                    ring.pop()
                if len(ring) < 3:
                    continue
                px = [p[0] for p in ring]
                pz = [p[1] for p in ring]
                x0, x1 = min(px), max(px)
                z0, z1 = min(pz), max(pz)
                if (not bnd.force_poly) and _is_axis_aligned_rect(ring):
                    traces.append(
                        TraceRect(
                            name=f"{prefix}_L{bnd.layer}_{len(traces)}",
                            x_min_m=x0,
                            x_max_m=x1,
                            z_min_m=z0,
                            z_max_m=z1,
                            y_m=float(layer_y_map[bnd.layer]),
                        )
                    )
                else:
                    trace_polys.append(
                        TracePoly(
                            name=f"{prefix}_poly_L{bnd.layer}_{len(trace_polys)}",
                            vertices_xz_m=ring,
                            y_m=float(layer_y_map[bnd.layer]),
                        )
                    )
                xs.extend([x0, x1])
                zs.extend([z0, z1])

            for pth in cdef.paths:
                if pth.layer not in layer_y_map or len(pth.pts) < 2:
                    continue
                scale = 1.0 if pth.abs_width else _affine_scale_factor(tf)
                pts_tf = _apply_affine_pts(tf, pth.pts)
                ring = _expand_polyline_to_polygon(
                    pts_tf,
                    pth.width_m * scale,
                    pathtype=pth.pathtype,
                    bgn_ext_m=pth.bgn_ext_m * scale,
                    end_ext_m=pth.end_ext_m * scale,
                )
                if len(ring) < 3:
                    continue
                trace_polys.append(
                    TracePoly(
                        name=f"{prefix}_path_L{pth.layer}_{len(trace_polys)}",
                        vertices_xz_m=ring,
                        y_m=float(layer_y_map[pth.layer]),
                    )
                )
                xs.extend(p[0] for p in ring)
                zs.extend(p[1] for p in ring)

            for ref in cdef.refs:
                child_tf = _compose_affine(tf, ref.tf)
                _visit(ref.sname, child_tf, depth + 1, stack)
        finally:
            stack.remove(cname)

    for root in roots:
        _visit(root, _IDENTITY_AFFINE, 0, set())

    mx = max(float(margin_x_m), 0.0)
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = (max(zs) - min(zs)) if zs else 0.01
    x_off = (min(xs) - mx) if xs else 0.0
    z_off = min(zs) if zs else 0.0
    for tr in traces:
        tr.x_min_m -= x_off
        tr.x_max_m -= x_off
        tr.z_min_m -= z_off
        tr.z_max_m -= z_off
    for tp in trace_polys:
        tp.vertices_xz_m = [(vx - x_off, vz - z_off) for vx, vz in tp.vertices_xz_m]

    return LayoutDesignIR(
        name=name,
        x_span_m=max(x_span, 1e-6),
        z_span_m=max(z_span, 1e-6),
        layers=list(layers),
        traces=traces,
        trace_polys=trace_polys,
        source_meta={
            "format": "gdsii" if prefix == "gds" else str(prefix),
            "x_offset_m": float(x_off),
            "z_offset_m": float(z_off),
            "margin_x_m": float(mx),
        },
    )

def _build_round_cap_segment_poly(
    x0: float, z0: float, x1: float, z1: float, width_m: float, n_cap: int = 6
) -> list[tuple[float, float]]:
    """Build a closed round-cap capsule polygon for segment `(x0,z0)->(x1,z1)` (zero V-notches)."""
    r = 0.5 * max(width_m, 1e-9)
    dx, dz = x1 - x0, z1 - z0
    seg_len = math.hypot(dx, dz)
    if seg_len <= 1e-12:
        n_c = max(8, 2 * n_cap)
        return [
            (x0 + r * math.cos(2.0 * math.pi * k / n_c), z0 + r * math.sin(2.0 * math.pi * k / n_c))
            for k in range(n_c)
        ]
    ang = math.atan2(dz, dx)
    pts: list[tuple[float, float]] = []
    for k in range(n_cap + 1):
        th = (ang - 0.5 * math.pi) + math.pi * (k / float(n_cap))
        pts.append((x1 + r * math.cos(th), z1 + r * math.sin(th)))
    for k in range(n_cap + 1):
        th = (ang + 0.5 * math.pi) + math.pi * (k / float(n_cap))
        pts.append((x0 + r * math.cos(th), z0 + r * math.sin(th)))
    return pts

def _is_gnd_net_name(name: str) -> bool:
    u = name.strip().upper()
    if not u:
        return False
    if u in ("GND", "AGND", "DGND", "PGND", "RF_GND", "RFGND", "VSS", "GNDREF", "0"):
        return True
    return "GND" in u or u.startswith("VSS")

def _signed_ring_area(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % n]
        acc += x0 * z1 - x1 * z0
    return 0.5 * acc

def _point_in_ring_2d(px: float, pz: float, ring: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x_prev, z_prev = ring[-1]
    for x_cur, z_cur in ring:
        if (z_cur > pz) != (z_prev > pz):
            denom = (z_prev - z_cur) if abs(z_prev - z_cur) > 1e-30 else 1e-30
            x_int = x_cur + (pz - z_cur) * (x_prev - x_cur) / denom
            if px < x_int:
                inside = not inside
        x_prev, z_prev = x_cur, z_cur
    return inside

def _point_in_shape_2d(
    px: float,
    pz: float,
    outer: Sequence[tuple[float, float]],
    holes: Sequence[Sequence[tuple[float, float]]],
) -> bool:
    if not _point_in_ring_2d(px, pz, outer):
        return False
    return all(not _point_in_ring_2d(px, pz, h) for h in holes)

def _guaranteed_interior_point_2d(
    outer: Sequence[tuple[float, float]],
    holes: Sequence[Sequence[tuple[float, float]]],
) -> tuple[float, float]:
    """Return a point strictly inside `outer \\ holes` via Jordan scanline widest-chord midpoint."""
    if not outer:
        return (0.0, 0.0)
    zs = sorted({float(p[1]) for p in outer} | {float(p[1]) for h in holes for p in h})
    if len(zs) < 2:
        cx = sum(p[0] for p in outer) / float(len(outer))
        cz = sum(p[1] for p in outer) / float(len(outer))
        return (cx, cz)
    all_rings: list[Sequence[tuple[float, float]]] = [outer, *holes]
    mid_idx = len(zs) // 2
    order = sorted(range(len(zs) - 1), key=lambda k: abs(k - mid_idx))
    best_pt: tuple[float, float] | None = None
    best_w = -1.0
    for idx in order[:16]:
        if zs[idx + 1] - zs[idx] <= 1e-12:
            continue
        z_scan = 0.5 * (zs[idx] + zs[idx + 1])
        xs_cross: list[float] = []
        for ring in all_rings:
            m = len(ring)
            if m < 3:
                continue
            for e in range(m):
                x0, z0 = float(ring[e][0]), float(ring[e][1])
                x1, z1 = float(ring[(e + 1) % m][0]), float(ring[(e + 1) % m][1])
                if (z0 > z_scan) != (z1 > z_scan):
                    t = (z_scan - z0) / (z1 - z0)
                    xs_cross.append(x0 + t * (x1 - x0))
        xs_cross.sort()
        for k in range(0, len(xs_cross) - 1, 2):
            w = xs_cross[k + 1] - xs_cross[k]
            if w > best_w:
                cand = (0.5 * (xs_cross[k] + xs_cross[k + 1]), z_scan)
                if _point_in_shape_2d(cand[0], cand[1], outer, holes):
                    best_w = w
                    best_pt = cand
        if best_pt is not None and best_w > 1e-7:
            return best_pt
    if best_pt is not None:
        return best_pt
    cx = sum(p[0] for p in outer) / float(len(outer))
    cz = sum(p[1] for p in outer) / float(len(outer))
    return (cx, cz)

def _circle_ring_2d(
    cx: float, cz: float, radius_m: float, n_sides: int = 24
) -> list[tuple[float, float]]:
    return [
        (
            cx + radius_m * math.cos(2.0 * math.pi * k / float(n_sides)),
            cz + radius_m * math.sin(2.0 * math.pi * k / float(n_sides)),
        )
        for k in range(n_sides)
    ]

