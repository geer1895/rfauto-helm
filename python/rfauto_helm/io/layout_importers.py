"""Opt-in pure-stdlib GDSII (hierarchical), OASIS subset, and KiCad `.kicad_pcb` AST importers.

Zero third-party CAD / GPL dependencies:
- Hierarchical binary GDSII (`BOUNDARY`, `PATH`, `SREF` with mirror/mag/angle, `AREF` 2D arrays)
  with cycle detection and instance-count guards;
- SEMI P39 OASIS binary subset (`%SEMI-OASIS\\r\\n`, LEB128, `START`/`CELLNAME`/`CELL`/
  `RECTANGLE`/`POLYGON`/`PATH`/`PLACEMENT`/`REPETITION`/`END`);
- Full depth-guarded KiCad `.kicad_pcb` S-expression AST parser extracting `(segment ...)`,
  `(arc ...)`/`(gr_arc ...)` 3-point circular arcs, `(zone ... (filled_polygon ...))`,
  `(footprint ... (pad ...))` SMD/THT pads, and through/blind/buried `(via ... (layers ...))`.

All imported geometries populate the neutral Apache-2.0 `LayoutDesignIR`, ready for
`spade` 2D CDT + Dompierre conforming extrusion (`build_layout_3d_system`).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    CircularAntipad,
    KeepoutPoly,
    LayoutDesignIR,
    LumpedElement,
    StackupLayer,
    TracePoly,
    TraceRect,
    TraceSegmentRef,
    ViaCyl,
)

# ---------------------------------------------------------------------------
# Shared 2D affine transforms & polyline-to-polygon expansion helpers
# ---------------------------------------------------------------------------

# 2D affine matrix ((a, b), (c, d)) and translation (tx, ty)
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


# ---------------------------------------------------------------------------
# Unified hierarchical cell representation (shared by GDSII & OASIS expanders)
# ---------------------------------------------------------------------------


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
    )


# ---------------------------------------------------------------------------
# GDSII binary stream writer & hierarchical reader (BOUNDARY/PATH/SREF/AREF)
# ---------------------------------------------------------------------------


def _gds_record(rec_type: int, data_type: int, payload: bytes = b"") -> bytes:
    total = 4 + len(payload)
    return struct.pack(">HBB", total, rec_type, data_type) + payload


def _gds_str(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


def _parse_gds_real8(raw8: bytes) -> float:
    """Decode IBM/GDSII 8-byte floating-point value (base-16 exponent, bias 64)."""
    b0 = raw8[0]
    sign = -1.0 if (b0 & 0x80) else 1.0
    exp = (b0 & 0x7F) - 64
    mant = int.from_bytes(raw8[1:8], "big")
    if mant == 0:
        return 0.0
    return sign * (mant / float(1 << 56)) * (16.0**exp)


def _encode_gds_real8(val: float) -> bytes:
    """Encode a Python float as standard IBM/GDSII 8-byte floating-point."""
    v = float(val)
    if v == 0.0:
        return b"\x00" * 8
    sign_bit = 0x80 if v < 0.0 else 0x00
    av = abs(v)
    exp = 0
    while av >= 1.0:
        av /= 16.0
        exp += 1
    while av < 1.0 / 16.0:
        av *= 16.0
        exp -= 1
    biased = exp + 64
    if biased < 0 or biased > 127:
        raise ValueError(f"GDSII real8 exponent out of range for {val}")
    mant = int(round(av * float(1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4
        biased += 1
    return bytes([sign_bit | (biased & 0x7F)]) + mant.to_bytes(7, "big")


def write_gdsii_rectangles(
    out_path: str | Path,
    rectangles: list[tuple[int, float, float, float, float]],
    *,
    cell_name: str = "RFAUTO_CELL",
    unit_m: float = 1e-6,
    dbu_per_unit: float = 1000.0,
) -> Path:
    """Write a minimal valid binary GDSII stream of `(layer, xmin, ymin, xmax, ymax)` in meters."""
    dbu_m = unit_m / dbu_per_unit
    chunks = [
        _gds_record(0x00, 0x02, struct.pack(">H", 600)),  # HEADER
        _gds_record(0x01, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),  # BGNLIB
        _gds_record(0x02, 0x06, _gds_str("RFAUTO_LIB")),  # LIBNAME
        _gds_record(
            0x03,
            0x05,
            _encode_gds_real8(1.0 / dbu_per_unit) + _encode_gds_real8(dbu_m),
        ),  # UNITS (standard IBM excess-64 Real8)
        _gds_record(0x05, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),  # BGNSTR
        _gds_record(0x06, 0x06, _gds_str(cell_name)),  # STRNAME
    ]
    for layer, x0, y0, x1, y1 in rectangles:
        ix0, iy0 = int(round(x0 / dbu_m)), int(round(y0 / dbu_m))
        ix1, iy1 = int(round(x1 / dbu_m)), int(round(y1 / dbu_m))
        xy = struct.pack(">10i", ix0, iy0, ix1, iy0, ix1, iy1, ix0, iy1, ix0, iy0)
        chunks.extend(
            [
                _gds_record(0x08, 0x00),  # BOUNDARY
                _gds_record(0x0D, 0x02, struct.pack(">H", int(layer))),  # LAYER
                _gds_record(0x0E, 0x02, struct.pack(">H", 0)),  # DATATYPE
                _gds_record(0x10, 0x03, xy),  # XY
                _gds_record(0x11, 0x00),  # ENDEL
            ]
        )
    chunks.extend([_gds_record(0x07, 0x00), _gds_record(0x04, 0x00)])  # ENDSTR, ENDLIB
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(chunks))
    return p


def write_gdsii_polygons(
    out_path: str | Path,
    polygons: Sequence[tuple[int, Sequence[tuple[float, float]]]],
    *,
    cell_name: str = "RFAUTO_CELL",
    unit_m: float = 1e-6,
    dbu_per_unit: float = 1000.0,
) -> Path:
    """Write a binary GDSII stream of arbitrary `(layer, [(x0, z0), ...])` polygons in meters."""
    dbu_m = unit_m / dbu_per_unit
    chunks = [
        _gds_record(0x00, 0x02, struct.pack(">H", 600)),
        _gds_record(0x01, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),
        _gds_record(0x02, 0x06, _gds_str("RFAUTO_LIB")),
        _gds_record(
            0x03,
            0x05,
            _encode_gds_real8(1.0 / dbu_per_unit) + _encode_gds_real8(dbu_m),
        ),
        _gds_record(0x05, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),
        _gds_record(0x06, 0x06, _gds_str(cell_name)),
    ]
    for layer, poly in polygons:
        if len(poly) < 3:
            continue
        pts_closed = list(poly)
        if pts_closed[0] != pts_closed[-1]:
            pts_closed.append(pts_closed[0])
        flat: list[int] = []
        for xv, zv in pts_closed:
            flat.append(int(round(float(xv) / dbu_m)))
            flat.append(int(round(float(zv) / dbu_m)))
        xy = struct.pack(f">{len(flat)}i", *flat)
        chunks.extend(
            [
                _gds_record(0x08, 0x00),
                _gds_record(0x0D, 0x02, struct.pack(">H", int(layer))),
                _gds_record(0x0E, 0x02, struct.pack(">H", 0)),
                _gds_record(0x10, 0x03, xy),
                _gds_record(0x11, 0x00),
            ]
        )
    chunks.extend([_gds_record(0x07, 0x00), _gds_record(0x04, 0x00)])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(chunks))
    return p


def write_gdsii_hierarchical(
    out_path: str | Path,
    cells: Mapping[str, Mapping[str, Any]],
    *,
    unit_m: float = 1e-6,
    dbu_per_unit: float = 1000.0,
) -> Path:
    """Write a clean-room hierarchical GDSII binary stream supporting BOUNDARY/PATH/SREF/AREF.

    Each entry `cells[cell_name]` accepts optional keys:
    - `"boundaries"`: list of `(layer, [(x, z), ...])` in meters
    - `"paths"`: list of dicts (`layer`, `pts`, `width_m`, optional `pathtype`)
    - `"srefs"`: list of dicts (`sname`, `xy`, optional `reflect_x`, `mag`, `angle_deg`)
    - `"arefs"`: list of dicts (`sname`, `cols`, `rows`, `p0`, `p1`, `p2`, transform keys)
    """
    dbu_m = unit_m / dbu_per_unit
    chunks = [
        _gds_record(0x00, 0x02, struct.pack(">H", 600)),
        _gds_record(0x01, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),
        _gds_record(0x02, 0x06, _gds_str("RFAUTO_HIER")),
        _gds_record(
            0x03,
            0x05,
            _encode_gds_real8(1.0 / dbu_per_unit) + _encode_gds_real8(dbu_m),
        ),
    ]
    for cname, spec in cells.items():
        chunks.extend(
            [
                _gds_record(0x05, 0x02, struct.pack(">12H", *([2026, 1, 1, 0, 0, 0] * 2))),
                _gds_record(0x06, 0x06, _gds_str(cname)),
            ]
        )
        for layer, poly in spec.get("boundaries", []):
            if len(poly) < 3:
                continue
            pts_c = list(poly)
            if pts_c[0] != pts_c[-1]:
                pts_c.append(pts_c[0])
            flat: list[int] = []
            for xv, zv in pts_c:
                flat.extend([int(round(float(xv) / dbu_m)), int(round(float(zv) / dbu_m))])
            chunks.extend(
                [
                    _gds_record(0x08, 0x00),
                    _gds_record(0x0D, 0x02, struct.pack(">H", int(layer))),
                    _gds_record(0x0E, 0x02, struct.pack(">H", 0)),
                    _gds_record(0x10, 0x03, struct.pack(f">{len(flat)}i", *flat)),
                    _gds_record(0x11, 0x00),
                ]
            )
        for pth in spec.get("paths", []):
            pts_p = list(pth["pts"])
            if len(pts_p) < 2:
                continue
            flat_p: list[int] = []
            for xv, zv in pts_p:
                flat_p.extend([int(round(float(xv) / dbu_m)), int(round(float(zv) / dbu_m))])
            w_dbu = int(round(float(pth["width_m"]) / dbu_m))
            pt_type = int(pth.get("pathtype", 0))
            chunks.extend(
                [
                    _gds_record(0x09, 0x00),  # PATH
                    _gds_record(0x0D, 0x02, struct.pack(">H", int(pth["layer"]))),
                    _gds_record(0x0E, 0x02, struct.pack(">H", 0)),
                    _gds_record(0x21, 0x02, struct.pack(">H", pt_type)),  # PATHTYPE
                    _gds_record(0x0F, 0x03, struct.pack(">i", w_dbu)),  # WIDTH
                    _gds_record(0x10, 0x03, struct.pack(f">{len(flat_p)}i", *flat_p)),
                    _gds_record(0x11, 0x00),
                ]
            )
        for sr in spec.get("srefs", []):
            chunks.append(_gds_record(0x0A, 0x00))  # SREF
            chunks.append(_gds_record(0x12, 0x06, _gds_str(str(sr["sname"]))))  # SNAME
            strans = 0x8000 if bool(sr.get("reflect_x", False)) else 0
            mag = float(sr.get("mag", 1.0))
            ang = float(sr.get("angle_deg", 0.0))
            if strans or mag != 1.0 or ang != 0.0:
                chunks.append(_gds_record(0x1A, 0x01, struct.pack(">H", strans)))  # STRANS
                if mag != 1.0:
                    chunks.append(_gds_record(0x1B, 0x05, _encode_gds_real8(mag)))  # MAG
                if ang != 0.0:
                    chunks.append(_gds_record(0x1C, 0x05, _encode_gds_real8(ang)))  # ANGLE
            tx, tz = sr.get("xy", (0.0, 0.0))
            itx = int(round(float(tx) / dbu_m))
            itz = int(round(float(tz) / dbu_m))
            chunks.append(_gds_record(0x10, 0x03, struct.pack(">2i", itx, itz)))
            chunks.append(_gds_record(0x11, 0x00))
        for ar in spec.get("arefs", []):
            chunks.append(_gds_record(0x0B, 0x00))  # AREF
            chunks.append(_gds_record(0x12, 0x06, _gds_str(str(ar["sname"]))))
            strans = 0x8000 if bool(ar.get("reflect_x", False)) else 0
            mag = float(ar.get("mag", 1.0))
            ang = float(ar.get("angle_deg", 0.0))
            if strans or mag != 1.0 or ang != 0.0:
                chunks.append(_gds_record(0x1A, 0x01, struct.pack(">H", strans)))
                if mag != 1.0:
                    chunks.append(_gds_record(0x1B, 0x05, _encode_gds_real8(mag)))
                if ang != 0.0:
                    chunks.append(_gds_record(0x1C, 0x05, _encode_gds_real8(ang)))
            cols = int(ar["cols"])
            rows = int(ar["rows"])
            chunks.append(_gds_record(0x13, 0x02, struct.pack(">2H", cols, rows)))  # COLROW
            p0 = ar["p0"]
            p1 = ar["p1"]
            p2 = ar["p2"]
            xy6 = [
                int(round(float(p0[0]) / dbu_m)),
                int(round(float(p0[1]) / dbu_m)),
                int(round(float(p1[0]) / dbu_m)),
                int(round(float(p1[1]) / dbu_m)),
                int(round(float(p2[0]) / dbu_m)),
                int(round(float(p2[1]) / dbu_m)),
            ]
            chunks.append(_gds_record(0x10, 0x03, struct.pack(">6i", *xy6)))
            chunks.append(_gds_record(0x11, 0x00))
        chunks.append(_gds_record(0x07, 0x00))  # ENDSTR
    chunks.append(_gds_record(0x04, 0x00))  # ENDLIB
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(chunks))
    return p


def import_gdsii_to_layout_ir(
    gds_path: str | Path,
    layer_y_map: dict[int, float],
    layers: list[StackupLayer],
    *,
    name: str = "gdsii_import",
    default_dbu_m: float = 1e-9,
    margin_x_m: float = 0.0,
    top_cell: str | None = None,
    max_hierarchy_depth: int = 32,
    max_expanded_instances: int = 100_000,
) -> LayoutDesignIR:
    """Parse hierarchical binary GDSII (`BOUNDARY`/`PATH`/`SREF`/`AREF`) into `LayoutDesignIR`."""
    raw = Path(gds_path).read_bytes()
    pos = 0
    dbu_m = float(default_dbu_m)
    cells: dict[str, _CellDef] = {}
    cur_cell: _CellDef | None = None
    elem_kind: str | None = None
    cur_layer = 0
    cur_width_dbu = 0
    cur_pathtype = 0
    cur_bgn_ext_dbu = 0
    cur_end_ext_dbu = 0
    cur_sname = ""
    cur_strans = 0
    cur_mag = 1.0
    cur_angle = 0.0
    cur_colrow = (1, 1)
    cur_xy: list[tuple[float, float]] = []

    def _reset_elem(kind: str) -> None:
        nonlocal elem_kind, cur_layer, cur_width_dbu, cur_pathtype, cur_bgn_ext_dbu
        nonlocal cur_end_ext_dbu, cur_sname, cur_strans, cur_mag, cur_angle, cur_colrow, cur_xy
        elem_kind = kind
        cur_layer = 0
        cur_width_dbu = 0
        cur_pathtype = 0
        cur_bgn_ext_dbu = 0
        cur_end_ext_dbu = 0
        cur_sname = ""
        cur_strans = 0
        cur_mag = 1.0
        cur_angle = 0.0
        cur_colrow = (1, 1)
        cur_xy = []

    while pos + 4 <= len(raw):
        length, rec_type, data_type = struct.unpack(">HBB", raw[pos : pos + 4])
        if length < 4 or pos + length > len(raw):
            break
        payload = raw[pos + 4 : pos + length]
        pos += length

        if rec_type == 0x03 and data_type == 0x05 and len(payload) == 16:
            try:
                # P0-36: GDSII UNITS is standard IBM excess-64 Real8; try IBM FIRST, IEEE fallback!
                cand_ibm = _parse_gds_real8(payload[8:16])
                cand_ieee = struct.unpack(">d", payload[8:16])[0]
                if 1e-13 <= cand_ibm <= 1e-3:
                    dbu_m = cand_ibm
                elif 1e-13 <= cand_ieee <= 1e-3:
                    dbu_m = cand_ieee
            except struct.error:
                pass
        elif rec_type == 0x05:  # BGNSTR
            fallback_name = f"__CELL_{len(cells)}__"
            cur_cell = _CellDef(name=fallback_name)
        elif rec_type == 0x06 and cur_cell is not None:  # STRNAME
            cname = payload.rstrip(b"\x00").decode("ascii", errors="replace")
            if cname:
                cur_cell.name = cname
        elif rec_type == 0x07 and cur_cell is not None:  # ENDSTR
            cells[cur_cell.name] = cur_cell
            cur_cell = None
        elif rec_type == 0x08:  # BOUNDARY
            _reset_elem("BOUNDARY")
        elif rec_type == 0x09:  # PATH
            _reset_elem("PATH")
        elif rec_type == 0x0A:  # SREF
            _reset_elem("SREF")
        elif rec_type == 0x0B:  # AREF
            _reset_elem("AREF")
        elif rec_type == 0x0D and elem_kind is not None and len(payload) == 2:  # LAYER
            cur_layer = int(struct.unpack(">H", payload)[0])
        elif rec_type == 0x0F and elem_kind == "PATH" and len(payload) == 4:  # WIDTH
            cur_width_dbu = int(struct.unpack(">i", payload)[0])
        elif rec_type == 0x21 and elem_kind == "PATH" and len(payload) == 2:  # PATHTYPE
            cur_pathtype = int(struct.unpack(">H", payload)[0])
        elif rec_type == 0x30 and elem_kind == "PATH" and len(payload) == 4:  # BGNEXTN
            cur_bgn_ext_dbu = int(struct.unpack(">i", payload)[0])
        elif rec_type == 0x31 and elem_kind == "PATH" and len(payload) == 4:  # ENDEXTN
            cur_end_ext_dbu = int(struct.unpack(">i", payload)[0])
        elif rec_type == 0x12 and elem_kind in ("SREF", "AREF"):  # SNAME
            cur_sname = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rec_type == 0x1A and elem_kind in ("SREF", "AREF") and len(payload) == 2:  # STRANS
            cur_strans = int(struct.unpack(">H", payload)[0])
        elif rec_type == 0x1B and elem_kind in ("SREF", "AREF") and len(payload) == 8:  # MAG
            cur_mag = _parse_gds_real8(payload)
        elif rec_type == 0x1C and elem_kind in ("SREF", "AREF") and len(payload) == 8:  # ANGLE
            cur_angle = _parse_gds_real8(payload)
        elif rec_type == 0x13 and elem_kind == "AREF" and len(payload) == 4:  # COLROW
            cols, rows = struct.unpack(">2H", payload)
            cur_colrow = (max(int(cols), 1), max(int(rows), 1))
        elif rec_type == 0x10 and elem_kind is not None and len(payload) >= 8:  # XY
            n_ints = len(payload) // 4
            ints = struct.unpack(f">{n_ints}i", payload[: n_ints * 4])
            cur_xy = [
                (ints[i] * dbu_m, ints[i + 1] * dbu_m) for i in range(0, n_ints - 1, 2)
            ]
        elif rec_type == 0x11:  # ENDEL
            if cur_cell is None and elem_kind is not None:
                cur_cell = _CellDef(name="__TOP__")
                cells[cur_cell.name] = cur_cell
            if cur_cell is not None:
                if elem_kind == "BOUNDARY" and len(cur_xy) >= 3:
                    cur_cell.boundaries.append(_CellBoundary(layer=cur_layer, pts=list(cur_xy)))
                elif elem_kind == "PATH" and len(cur_xy) >= 2 and cur_width_dbu != 0:
                    cur_cell.paths.append(
                        _CellPath(
                            layer=cur_layer,
                            pts=list(cur_xy),
                            width_m=abs(cur_width_dbu) * dbu_m,
                            pathtype=cur_pathtype,
                            abs_width=cur_width_dbu < 0,
                            bgn_ext_m=cur_bgn_ext_dbu * dbu_m,
                            end_ext_m=cur_end_ext_dbu * dbu_m,
                        )
                    )
                elif elem_kind == "SREF" and cur_sname and cur_xy:
                    tx, tz = cur_xy[0]
                    tf = _make_affine(
                        tx,
                        tz,
                        reflect_x=bool(cur_strans & 0x8000),
                        mag=cur_mag,
                        angle_deg=cur_angle,
                    )
                    cur_cell.refs.append(_CellRef(sname=cur_sname, tf=tf))
                elif elem_kind == "AREF" and cur_sname and len(cur_xy) >= 3:
                    cols, rows = cur_colrow
                    p0, p1, p2 = cur_xy[0], cur_xy[1], cur_xy[2]
                    v_col = ((p1[0] - p0[0]) / float(cols), (p1[1] - p0[1]) / float(cols))
                    v_row = ((p2[0] - p0[0]) / float(rows), (p2[1] - p0[1]) / float(rows))
                    for ic in range(cols):
                        for ir in range(rows):
                            tx = p0[0] + ic * v_col[0] + ir * v_row[0]
                            tz = p0[1] + ic * v_col[1] + ir * v_row[1]
                            tf = _make_affine(
                                tx,
                                tz,
                                reflect_x=bool(cur_strans & 0x8000),
                                mag=cur_mag,
                                angle_deg=cur_angle,
                            )
                            cur_cell.refs.append(_CellRef(sname=cur_sname, tf=tf))
            elem_kind = None

    if cur_cell is not None and cur_cell.name not in cells:
        cells[cur_cell.name] = cur_cell

    return _expand_hierarchy_to_layout_ir(
        cells,
        layer_y_map,
        layers,
        name=name,
        prefix="gds",
        margin_x_m=margin_x_m,
        top_cell=top_cell,
        max_hierarchy_depth=max_hierarchy_depth,
        max_expanded_instances=max_expanded_instances,
    )


# ---------------------------------------------------------------------------
# SEMI P39 OASIS binary subset writer & reader (pure stdlib LEB128)
# ---------------------------------------------------------------------------

_OASIS_MAGIC = b"%SEMI-OASIS\r\n"


def _write_oasis_uint(val: int) -> bytes:
    v = int(val)
    if v < 0:
        raise ValueError(f"OASIS unsigned integer must be >= 0, got {v}")
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _write_oasis_sint(val: int) -> bytes:
    v = int(val)
    if v < 0:
        return _write_oasis_uint(((-v) << 1) | 1)
    return _write_oasis_uint(v << 1)


def _write_oasis_str(text: str) -> bytes:
    raw = text.encode("ascii")
    return _write_oasis_uint(len(raw)) + raw


def _write_oasis_real(val: float) -> bytes:
    # Type 7: IEEE 8-byte little-endian double
    return bytes([7]) + struct.pack("<d", float(val))


def _write_oasis_point_list(deltas: Sequence[tuple[int, int]]) -> bytes:
    # Type 4: general signed (dx, dy) pairs
    out = bytearray([4])
    out.extend(_write_oasis_uint(len(deltas)))
    for dx, dy in deltas:
        out.extend(_write_oasis_sint(dx))
        out.extend(_write_oasis_sint(dy))
    return bytes(out)


class _OasisReader:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def eof(self) -> bool:
        return self.pos >= len(self.buf)

    def read_u8(self) -> int:
        if self.pos >= len(self.buf):
            raise ValueError("Unexpected EOF reading OASIS byte")
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def read_uint(self) -> int:
        val = 0
        shift = 0
        for _ in range(10):
            b = self.read_u8()
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val
            shift += 7
        raise ValueError("OASIS LEB128 unsigned integer overflow (>10 bytes)")

    def read_sint(self) -> int:
        u = self.read_uint()
        mag = u >> 1
        return -mag if (u & 1) else mag

    def read_str(self) -> str:
        n = self.read_uint()
        if self.pos + n > len(self.buf):
            raise ValueError("Unexpected EOF reading OASIS string")
        s = self.buf[self.pos : self.pos + n].decode("ascii", errors="replace")
        self.pos += n
        return s

    def read_real(self) -> float:
        rtype = self.read_u8()
        if rtype == 0:
            return float(self.read_uint())
        if rtype == 1:
            return -float(self.read_uint())
        if rtype == 2:
            d = self.read_uint()
            return 1.0 / float(d) if d else 0.0
        if rtype == 3:
            d = self.read_uint()
            return -1.0 / float(d) if d else 0.0
        if rtype == 4:
            n, d = self.read_uint(), self.read_uint()
            return float(n) / float(d) if d else 0.0
        if rtype == 5:
            n, d = self.read_uint(), self.read_uint()
            return -float(n) / float(d) if d else 0.0
        if rtype == 6:
            if self.pos + 4 > len(self.buf):
                raise ValueError("Unexpected EOF reading OASIS float32")
            val_f = struct.unpack("<f", self.buf[self.pos : self.pos + 4])[0]
            self.pos += 4
            return float(val_f)
        if rtype == 7:
            if self.pos + 8 > len(self.buf):
                raise ValueError("Unexpected EOF reading OASIS float64")
            val_d = struct.unpack("<d", self.buf[self.pos : self.pos + 8])[0]
            self.pos += 8
            return float(val_d)
        raise ValueError(f"Unsupported OASIS real type {rtype}")

    def read_point_list(self) -> list[tuple[int, int]]:
        ptype = self.read_u8()
        count = self.read_uint()
        pts: list[tuple[int, int]] = [(0, 0)]
        cx, cy = 0, 0
        if ptype == 0:  # Manhattan horizontal-first
            for i in range(count):
                d = self.read_sint()
                if i % 2 == 0:
                    cx += d
                else:
                    cy += d
                pts.append((cx, cy))
        elif ptype == 1:  # Manhattan vertical-first
            for i in range(count):
                d = self.read_sint()
                if i % 2 == 0:
                    cy += d
                else:
                    cx += d
                pts.append((cx, cy))
        elif ptype == 4:  # General (dx, dy) signed deltas
            for _ in range(count):
                dx = self.read_sint()
                dy = self.read_sint()
                cx += dx
                cy += dy
                pts.append((cx, cy))
        else:
            raise ValueError(f"Unsupported OASIS point-list type {ptype}")
        return pts

    def read_repetition(self) -> list[tuple[int, int]]:
        rtype = self.read_u8()
        if rtype == 0:
            return [(0, 0)]
        if rtype == 1:  # Regular 2D grid
            nx = self.read_uint() + 2
            ny = self.read_uint() + 2
            dx = self.read_uint()
            dy = self.read_uint()
            return [(ix * dx, iy * dy) for ix in range(nx) for iy in range(ny)]
        if rtype == 2:  # X-row
            nx = self.read_uint() + 2
            dx = self.read_uint()
            return [(ix * dx, 0) for ix in range(nx)]
        if rtype == 3:  # Y-col
            ny = self.read_uint() + 2
            dy = self.read_uint()
            return [(0, iy * dy) for iy in range(ny)]
        raise ValueError(f"Unsupported OASIS repetition type {rtype}")


def write_oasis_subset(
    out_path: str | Path,
    cells: Mapping[str, Mapping[str, Any]],
    *,
    dbu_per_um: float = 1000.0,
) -> Path:
    """Write a valid SEMI P39 OASIS binary subset stream for round-trip testing.

    Each entry `cells[cell_name]` supports optional keys:
    - `"rectangles"`: list of `(layer, x_m, z_m, width_m, height_m)`
    - `"polygons"`: list of `(layer, [(x0, z0), ...])` in meters
    - `"paths"`: list of dicts (`layer`, `pts`, `width_m`)
    - `"placements"`: list of dicts (`cell`, `xy`, optional `reflect_x`, `mag`, `angle_deg`)
    """
    dbu_m = 1e-6 / float(dbu_per_um)
    buf = bytearray(_OASIS_MAGIC)
    # Record 1: START (version="1.0", unit=dbu_per_um, offset_flag=0 + 12 zero offsets)
    buf.append(1)
    buf.extend(_write_oasis_str("1.0"))
    buf.extend(_write_oasis_real(float(dbu_per_um)))
    buf.extend(_write_oasis_uint(0))
    for _ in range(12):
        buf.extend(_write_oasis_uint(0))

    # Register CELLNAMEs (record 4: explicit ref_num)
    cell_ids: dict[str, int] = {}
    for idx, cname in enumerate(cells.keys()):
        cell_ids[cname] = idx
        buf.append(4)
        buf.extend(_write_oasis_str(cname))
        buf.extend(_write_oasis_uint(idx))

    for cname, spec in cells.items():
        # Record 13: CELL by ref-num
        buf.append(13)
        buf.extend(_write_oasis_uint(cell_ids[cname]))

        for layer, xm, zm, wm, hm in spec.get("rectangles", []):
            # Record 20: RECTANGLE (info: W, H, X, Y, D, L present -> 0b0111_1011 = 0x7B)
            buf.append(20)
            buf.append(0x7B)
            buf.extend(_write_oasis_uint(int(layer)))
            buf.extend(_write_oasis_uint(0))
            buf.extend(_write_oasis_uint(max(int(round(float(wm) / dbu_m)), 1)))
            buf.extend(_write_oasis_uint(max(int(round(float(hm) / dbu_m)), 1)))
            buf.extend(_write_oasis_sint(int(round(float(xm) / dbu_m))))
            buf.extend(_write_oasis_sint(int(round(float(zm) / dbu_m))))

        for layer, poly in spec.get("polygons", []):
            pts = list(poly)
            if len(pts) < 3:
                continue
            if pts[0] == pts[-1]:
                pts.pop()
            ix0 = int(round(float(pts[0][0]) / dbu_m))
            iz0 = int(round(float(pts[0][1]) / dbu_m))
            deltas: list[tuple[int, int]] = []
            px, pz = ix0, iz0
            for xv, zv in pts[1:]:
                nx_i, nz_i = int(round(float(xv) / dbu_m)), int(round(float(zv) / dbu_m))
                deltas.append((nx_i - px, nz_i - pz))
                px, pz = nx_i, nz_i
            # Record 21: POLYGON (info: P, X, Y, D, L -> 0b0011_1011 = 0x3B)
            buf.append(21)
            buf.append(0x3B)
            buf.extend(_write_oasis_uint(int(layer)))
            buf.extend(_write_oasis_uint(0))
            buf.extend(_write_oasis_point_list(deltas))
            buf.extend(_write_oasis_sint(ix0))
            buf.extend(_write_oasis_sint(iz0))

        for pth in spec.get("paths", []):
            pts_p = list(pth["pts"])
            if len(pts_p) < 2:
                continue
            ix0 = int(round(float(pts_p[0][0]) / dbu_m))
            iz0 = int(round(float(pts_p[0][1]) / dbu_m))
            deltas_p: list[tuple[int, int]] = []
            px, pz = ix0, iz0
            for xv, zv in pts_p[1:]:
                nx_i, nz_i = int(round(float(xv) / dbu_m)), int(round(float(zv) / dbu_m))
                deltas_p.append((nx_i - px, nz_i - pz))
                px, pz = nx_i, nz_i
            hw_dbu = max(int(round(0.5 * float(pth["width_m"]) / dbu_m)), 1)
            # Record 22: PATH (info: W, P, X, Y, D, L -> 0b0111_1011 = 0x7B)
            buf.append(22)
            buf.append(0x7B)
            buf.extend(_write_oasis_uint(int(pth["layer"])))
            buf.extend(_write_oasis_uint(0))
            buf.extend(_write_oasis_uint(hw_dbu))
            buf.extend(_write_oasis_point_list(deltas_p))
            buf.extend(_write_oasis_sint(ix0))
            buf.extend(_write_oasis_sint(iz0))

        for pl in spec.get("placements", []):
            target = str(pl["cell"])
            tx, tz = pl.get("xy", (0.0, 0.0))
            refl = bool(pl.get("reflect_x", False))
            mag = float(pl.get("mag", 1.0))
            ang = float(pl.get("angle_deg", 0.0))
            # Record 18: PLACEMENT with arbitrary mag/angle
            # info bits: 7=C(explicit cell), 6=N(0=ref_num, 1=str), 5=X, 4=Y, 3=R(0), 2=M, 1=A, 0=F
            use_name = target not in cell_ids
            info = 0x80 | (0x40 if use_name else 0) | 0x20 | 0x10
            if mag != 1.0:
                info |= 0x04
            if ang != 0.0:
                info |= 0x02
            if refl:
                info |= 0x01
            buf.append(18)
            buf.append(info)
            if use_name:
                buf.extend(_write_oasis_str(target))
            else:
                buf.extend(_write_oasis_uint(cell_ids[target]))
            if mag != 1.0:
                buf.extend(_write_oasis_real(mag))
            if ang != 0.0:
                buf.extend(_write_oasis_real(ang))
            buf.extend(_write_oasis_sint(int(round(float(tx) / dbu_m))))
            buf.extend(_write_oasis_sint(int(round(float(tz) / dbu_m))))

    # Record 2: END (256-byte zero padding string, validation_scheme=0)
    buf.append(2)
    buf.extend(_write_oasis_uint(0))
    buf.append(0)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(buf))
    return p


def import_oasis_to_layout_ir(
    oasis_path: str | Path,
    layer_y_map: dict[int, float],
    layers: list[StackupLayer],
    *,
    name: str = "oasis_import",
    margin_x_m: float = 0.0,
    top_cell: str | None = None,
    max_hierarchy_depth: int = 32,
    max_expanded_instances: int = 100_000,
) -> LayoutDesignIR:
    """Parse SEMI P39 OASIS binary subset (START/CELL/RECTANGLE/POLYGON/PATH/PLACEMENT/END)."""
    raw = Path(oasis_path).read_bytes()
    if not raw.startswith(_OASIS_MAGIC):
        raise ValueError("Invalid OASIS file: missing %SEMI-OASIS\\r\\n magic header")
    rd = _OasisReader(raw)
    rd.pos = len(_OASIS_MAGIC)

    dbu_m = 1e-9
    cell_names: dict[int, str] = {}
    implicit_cell_id = 0
    cells: dict[str, _CellDef] = {}
    cur_cell: _CellDef | None = None

    # Modal variables reset at each CELL record
    m_layer = 0
    m_x = 0
    m_y = 0
    m_w = 0
    m_h = 0
    m_hw = 0
    m_pts: list[tuple[int, int]] = [(0, 0)]
    m_place_cell = ""
    m_place_x = 0
    m_place_y = 0

    def _reset_modal() -> None:
        nonlocal m_layer, m_x, m_y, m_w, m_h, m_hw, m_pts, m_place_cell, m_place_x, m_place_y
        m_layer = 0
        m_x = 0
        m_y = 0
        m_w = 0
        m_h = 0
        m_hw = 0
        m_pts = [(0, 0)]
        m_place_cell = ""
        m_place_x = 0
        m_place_y = 0

    while not rd.eof():
        rec_id = rd.read_u8()
        if rec_id == 0:  # PAD
            continue
        if rec_id == 1:  # START
            _ver = rd.read_str()
            unit_per_um = rd.read_real()
            if unit_per_um > 0.0:
                dbu_m = 1e-6 / unit_per_um
            off_flag = rd.read_uint()
            if off_flag == 0:
                for _ in range(12):
                    _ = rd.read_uint()
        elif rec_id == 2:  # END
            break
        elif rec_id == 3:  # CELLNAME implicit
            cname = rd.read_str()
            cell_names[implicit_cell_id] = cname
            implicit_cell_id += 1
        elif rec_id == 4:  # CELLNAME explicit
            cname = rd.read_str()
            ref_num = rd.read_uint()
            cell_names[ref_num] = cname
        elif rec_id == 13:  # CELL by ref-num
            ref_num = rd.read_uint()
            cname = cell_names.get(ref_num, f"CELL_{ref_num}")
            cur_cell = cells.setdefault(cname, _CellDef(name=cname))
            _reset_modal()
        elif rec_id == 14:  # CELL by name
            cname = rd.read_str()
            cur_cell = cells.setdefault(cname, _CellDef(name=cname))
            _reset_modal()
        elif rec_id == 20 and cur_cell is not None:  # RECTANGLE
            info = rd.read_u8()
            if info & 0x01:
                m_layer = rd.read_uint()
            if info & 0x02:
                _dt = rd.read_uint()
            if info & 0x40:
                m_w = rd.read_uint()
            if info & 0x20:
                m_h = rd.read_uint()
            elif info & 0x80:
                m_h = m_w
            if info & 0x10:
                m_x = rd.read_sint()
            if info & 0x08:
                m_y = rd.read_sint()
            reps = rd.read_repetition() if (info & 0x04) else [(0, 0)]
            for rdx, rdy in reps:
                x0 = (m_x + rdx) * dbu_m
                z0 = (m_y + rdy) * dbu_m
                x1 = x0 + m_w * dbu_m
                z1 = z0 + m_h * dbu_m
                cur_cell.boundaries.append(
                    _CellBoundary(layer=m_layer, pts=[(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
                )
        elif rec_id == 21 and cur_cell is not None:  # POLYGON
            info = rd.read_u8()
            if info & 0x01:
                m_layer = rd.read_uint()
            if info & 0x02:
                _dt = rd.read_uint()
            if info & 0x20:
                m_pts = rd.read_point_list()
            if info & 0x10:
                m_x = rd.read_sint()
            if info & 0x08:
                m_y = rd.read_sint()
            reps = rd.read_repetition() if (info & 0x04) else [(0, 0)]
            for rdx, rdy in reps:
                pts_m = [((m_x + rdx + dx) * dbu_m, (m_y + rdy + dy) * dbu_m) for dx, dy in m_pts]
                cur_cell.boundaries.append(_CellBoundary(layer=m_layer, pts=pts_m))
        elif rec_id == 22 and cur_cell is not None:  # PATH
            info = rd.read_u8()
            if info & 0x01:
                m_layer = rd.read_uint()
            if info & 0x02:
                _dt = rd.read_uint()
            if info & 0x40:
                m_hw = rd.read_uint()
            ext_bgn = 0
            ext_end = 0
            pathtype = 0
            if info & 0x80:
                es = rd.read_u8()
                s_code = (es >> 2) & 0x03
                e_code = es & 0x03
                if s_code == 3:
                    ext_bgn = rd.read_sint()
                    pathtype = 4
                elif s_code == 2:
                    ext_bgn = m_hw
                    pathtype = 4
                if e_code == 3:
                    ext_end = rd.read_sint()
                    pathtype = 4
                elif e_code == 2:
                    ext_end = m_hw
                    pathtype = 4
            if info & 0x20:
                m_pts = rd.read_point_list()
            if info & 0x10:
                m_x = rd.read_sint()
            if info & 0x08:
                m_y = rd.read_sint()
            reps = rd.read_repetition() if (info & 0x04) else [(0, 0)]
            for rdx, rdy in reps:
                pts_m = [((m_x + rdx + dx) * dbu_m, (m_y + rdy + dy) * dbu_m) for dx, dy in m_pts]
                cur_cell.paths.append(
                    _CellPath(
                        layer=m_layer,
                        pts=pts_m,
                        width_m=2.0 * m_hw * dbu_m,
                        pathtype=pathtype,
                        bgn_ext_m=ext_bgn * dbu_m,
                        end_ext_m=ext_end * dbu_m,
                    )
                )
        elif rec_id in (17, 18) and cur_cell is not None:  # PLACEMENT
            info = rd.read_u8()
            if info & 0x80:
                if info & 0x40:
                    m_place_cell = rd.read_str()
                else:
                    ref_n = rd.read_uint()
                    m_place_cell = cell_names.get(ref_n, f"CELL_{ref_n}")
            mag = 1.0
            angle_deg = 0.0
            if rec_id == 17:
                rot_idx = (info >> 1) & 0x03
                angle_deg = 90.0 * rot_idx
                refl = bool(info & 0x01)
                if info & 0x20:
                    m_place_x = rd.read_sint()
                if info & 0x10:
                    m_place_y = rd.read_sint()
                reps = rd.read_repetition() if (info & 0x08) else [(0, 0)]
            else:
                if info & 0x04:
                    mag = rd.read_real()
                if info & 0x02:
                    angle_deg = rd.read_real()
                refl = bool(info & 0x01)
                if info & 0x20:
                    m_place_x = rd.read_sint()
                if info & 0x10:
                    m_place_y = rd.read_sint()
                reps = rd.read_repetition() if (info & 0x08) else [(0, 0)]
            for rdx, rdy in reps:
                tf = _make_affine(
                    (m_place_x + rdx) * dbu_m,
                    (m_place_y + rdy) * dbu_m,
                    reflect_x=refl,
                    mag=mag,
                    angle_deg=angle_deg,
                )
                cur_cell.refs.append(_CellRef(sname=m_place_cell, tf=tf))
        else:
            raise ValueError(f"Unsupported OASIS record ID {rec_id} at offset {rd.pos - 1}")

    return _expand_hierarchy_to_layout_ir(
        cells,
        layer_y_map,
        layers,
        name=name,
        prefix="oasis",
        margin_x_m=margin_x_m,
        top_cell=top_cell,
        max_hierarchy_depth=max_hierarchy_depth,
        max_expanded_instances=max_expanded_instances,
    )


# ---------------------------------------------------------------------------
# Full KiCad `.kicad_pcb` depth-guarded S-expression AST parser
# ---------------------------------------------------------------------------


def parse_kicad_sexpr(text: str, *, max_depth: int = 128) -> list[Any]:
    """Iterative, depth-guarded pure-stdlib S-expression AST parser for KiCad files."""
    n = len(text)
    i = 0
    stack: list[list[Any]] = [[]]

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            if len(stack) > max_depth:
                raise ValueError(f"KiCad S-expression nesting depth exceeds limit ({max_depth})")
            new_list: list[Any] = []
            stack[-1].append(new_list)
            stack.append(new_list)
            i += 1
            continue
        if ch == ")":
            if len(stack) <= 1:
                raise ValueError("Unbalanced ')' in KiCad S-expression")
            stack.pop()
            i += 1
            continue
        if ch == '"':
            i += 1
            chars: list[str] = []
            closed = False
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    chars.append(text[i + 1])
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    closed = True
                    break
                chars.append(c)
                i += 1
            if not closed:
                raise ValueError("Unterminated quoted string in KiCad S-expression")
            stack[-1].append("".join(chars))
            continue
        start = i
        while i < n and text[i] not in ' \t\r\n();"':
            i += 1
        stack[-1].append(text[start:i])

    if len(stack) != 1:
        raise ValueError("Unclosed '(' in KiCad S-expression")
    return stack[0]


def _sexpr_find(node: list[Any], tag: str) -> list[Any] | None:
    for item in node[1:]:
        if isinstance(item, list) and item and item[0] == tag:
            return item
    return None


def _sexpr_find_all(node: list[Any], tag: str) -> list[list[Any]]:
    return [item for item in node[1:] if isinstance(item, list) and item and item[0] == tag]


def _match_kicad_layers(layer_tokens: Sequence[str], layer_y_map: Mapping[str, float]) -> list[str]:
    matched: list[str] = []
    for tok in layer_tokens:
        if tok == "*.Cu":
            for k in layer_y_map:
                if k not in matched:
                    matched.append(k)
        elif tok in layer_y_map and tok not in matched:
            matched.append(tok)
    return matched


def _pad_shape_polygon_local(
    shape: str,
    sx: float,
    sy: float,
    *,
    pad_node: list[Any] | None = None,
    n_circle: int = 16,
) -> list[tuple[float, float]]:
    """Build local polygon for KiCad pad shapes: rect/circle/oval/roundrect/chamfered/trapezoid."""
    hx = 0.5 * sx
    hy = 0.5 * sy
    if shape in ("circle", "oval"):
        return [
            (
                hx * math.cos(2.0 * math.pi * k / float(n_circle)),
                hy * math.sin(2.0 * math.pi * k / float(n_circle)),
            )
            for k in range(n_circle)
        ]
    if shape == "roundrect":
        rr = 0.25
        if pad_node is not None:
            rr_node = _sexpr_find(pad_node, "roundrect_rratio")
            if rr_node and len(rr_node) >= 2:
                try:
                    rr = max(0.0, min(0.5, float(rr_node[1])))
                except ValueError:
                    rr = 0.25
        r_c = rr * min(sx, sy)
        if r_c <= 1e-9:
            return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        ring: list[tuple[float, float]] = []
        n_q = 4
        corners = [
            (hx - r_c, hy - r_c, 0.0),
            (-hx + r_c, hy - r_c, 0.5 * math.pi),
            (-hx + r_c, -hy + r_c, math.pi),
            (hx - r_c, -hy + r_c, 1.5 * math.pi),
        ]
        for ccx, ccy, a0 in corners:
            for k in range(n_q + 1):
                th = a0 + 0.5 * math.pi * (k / float(n_q))
                ring.append((ccx + r_c * math.cos(th), ccy + r_c * math.sin(th)))
        return ring
    if shape == "chamfered_rect":
        cr = 0.2
        if pad_node is not None:
            cr_node = _sexpr_find(pad_node, "chamfer_ratio")
            if cr_node and len(cr_node) >= 2:
                try:
                    cr = max(0.0, min(0.49, float(cr_node[1])))
                except ValueError:
                    cr = 0.2
        c = cr * min(sx, sy)
        return [
            (-hx + c, -hy),
            (hx - c, -hy),
            (hx, -hy + c),
            (hx, hy - c),
            (hx - c, hy),
            (-hx + c, hy),
            (-hx, hy - c),
            (-hx, -hy + c),
        ]
    if shape == "trapezoid":
        dx_d, dy_d = 0.0, 0.0
        if pad_node is not None:
            rd = _sexpr_find(pad_node, "rect_delta")
            if rd and len(rd) >= 3:
                try:
                    dx_d = 0.5 * float(rd[1]) * 1e-3
                    dy_d = 0.5 * float(rd[2]) * 1e-3
                except ValueError:
                    dx_d, dy_d = 0.0, 0.0
        return [
            (-hx - dx_d, -hy - dy_d),
            (hx + dx_d, -hy + dy_d),
            (hx - dx_d, hy + dy_d),
            (-hx + dx_d, hy - dy_d),
        ]
    return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]


def _parse_kicad_smd_value(refdes: str, val_str: str) -> tuple[str, float] | None:
    """Parse 2-terminal SMD value (`100`, `100R`, `4k7`, `4.7nH`, `2.2pF`) -> `(kind, SI)`."""
    import re

    ref_u = refdes.strip().upper()
    if not ref_u:
        return None
    if ref_u.startswith("R"):
        kind = "R"
    elif ref_u.startswith("L"):
        kind = "L"
    elif ref_u.startswith("C"):
        kind = "C"
    else:
        return None

    s = val_str.strip().replace("Ω", "").replace("Ohm", "").replace("OHM", "").replace("ohm", "")
    s = s.replace(" ", "")
    if not s or s.upper() in ("DNP", "DNI", "NC", "NM", "NP", "OPEN", "SHORT"):
        return None

    # Handle European shorthand like 4k7, 100R, 2p2, 4n7, 1u0
    scale_map = {
        "f": 1e-15,
        "p": 1e-12,
        "n": 1e-9,
        "u": 1e-6,
        "µ": 1e-6,
        "m": 1e-3,
        "R": 1.0,
        "r": 1.0,
        "k": 1e3,
        "K": 1e3,
        "M": 1e6,
        "G": 1e9,
    }
    m_eu = re.fullmatch(r"(\d+)([fpnuµmrRkKMG])(\d*)(?:[HhFf])?", s)
    if m_eu:
        whole, suf, frac = m_eu.group(1), m_eu.group(2), m_eu.group(3)
        num = float(f"{whole}.{frac}" if frac else whole)
        val = num * scale_map[suf]
        return (kind, val) if val > 0.0 else None

    m_std = re.fullmatch(r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)([fpnuµmkKMG])?(?:[HhFfRr])?", s)
    if m_std:
        num = float(m_std.group(1))
        suf = m_std.group(2)
        mult = scale_map[suf] if suf else (1.0 if kind == "R" else (1e-9 if kind == "L" else 1e-12))
        val = num * mult
        return (kind, val) if val > 0.0 else None
    return None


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


def _extract_kicad_stackup_auto(
    body: list[Any],
) -> tuple[dict[str, float], list[StackupLayer]]:
    """Infer `(layer_y_map, layers)` automatically from KiCad `stackup` or `layers`."""
    cu_names: list[str] = []
    dielectric_specs: list[tuple[float, float, float]] = []  # (thickness_m, eps_r, tan_d)

    setup = None
    for item in body:
        if isinstance(item, list) and item and item[0] == "setup":
            setup = item
            break
    stackup = _sexpr_find(setup, "stackup") if setup is not None else None
    if stackup is not None:
        cu_stack_entries: list[tuple[str, float]] = []
        cur_y = 0.0
        # Walk stackup layers from bottom to top (KiCad lists top-to-bottom -> reverse)
        st_layers = _sexpr_find_all(stackup, "layer")
        diel_layers: list[StackupLayer] = []
        layer_y: dict[str, float] = {}
        tag_id = 1
        for sl in reversed(st_layers):
            if len(sl) < 2:
                continue
            lname = str(sl[1])
            ltype_n = _sexpr_find(sl, "type")
            ltype = str(ltype_n[1]).lower() if (ltype_n and len(ltype_n) >= 2) else ""
            th_n = _sexpr_find(sl, "thickness")
            th_m = float(th_n[1]) * 1e-3 if (th_n and len(th_n) >= 2) else 0.0
            if "copper" in ltype or lname.endswith(".Cu"):
                layer_y[lname] = cur_y
                cu_stack_entries.append((lname, cur_y))
            elif "core" in ltype or "prepreg" in ltype:
                er_n = _sexpr_find(sl, "epsilon_r")
                td_n = _sexpr_find(sl, "loss_tangent")
                er = float(er_n[1]) if (er_n and len(er_n) >= 2) else 4.4
                td = float(td_n[1]) if (td_n and len(td_n) >= 2) else 0.02
                th_eff = th_m if th_m > 1e-6 else 0.8e-3
                diel_layers.append(
                    StackupLayer(
                        name=f"diel_{tag_id}",
                        y_bot_m=cur_y,
                        y_top_m=cur_y + th_eff,
                        eps_r=er,
                        tan_delta=td,
                        tag=tag_id,
                    )
                )
                cur_y += th_eff
                tag_id += 1
        if layer_y and diel_layers:
            air_h = max(3.0e-3, 2.0 * cur_y)
            diel_layers.append(
                StackupLayer(
                    name="air",
                    y_bot_m=cur_y,
                    y_top_m=cur_y + air_h,
                    eps_r=1.0,
                    tan_delta=0.0,
                    tag=tag_id,
                )
            )
            return layer_y, diel_layers

    # Fallback: read `(layers ...)` section to discover copper layer count (2L/4L)
    for item in body:
        if isinstance(item, list) and item and item[0] == "layers":
            for entry in item[1:]:
                if isinstance(entry, list) and len(entry) >= 2:
                    nm = str(entry[1])
                    if nm.endswith(".Cu"):
                        cu_names.append(nm)
            break
    if not cu_names:
        cu_names = ["F.Cu", "B.Cu"]

    n_cu = len(cu_names)
    total_sub = 1.6e-3
    if n_cu == 2:
        layer_y = {cu_names[-1]: 0.0, cu_names[0]: total_sub}
        diels = [
            StackupLayer("substrate", 0.0, total_sub, eps_r=4.4, tan_delta=0.02, tag=1),
            StackupLayer("air", total_sub, total_sub + 3.2e-3, eps_r=1.0, tan_delta=0.0, tag=2),
        ]
    else:
        step = total_sub / float(n_cu - 1)
        layer_y = {nm: (n_cu - 1 - idx) * step for idx, nm in enumerate(cu_names)}
        diels = [
            StackupLayer(
                f"sub_{k + 1}", k * step, (k + 1) * step, eps_r=4.4, tan_delta=0.02, tag=k + 1
            )
            for k in range(n_cu - 1)
        ]
        diels.append(
            StackupLayer("air", total_sub, total_sub + 3.2e-3, eps_r=1.0, tan_delta=0.0, tag=n_cu)
        )
    _ = dielectric_specs
    return layer_y, diels


def _is_gnd_net_name(name: str) -> bool:
    u = name.strip().upper()
    if not u:
        return False
    if u in ("GND", "AGND", "DGND", "PGND", "RF_GND", "RFGND", "VSS", "GNDREF", "0"):
        return True
    return "GND" in u or u.startswith("VSS")


def import_kicad_pcb_to_layout_ir(
    pcb_path: str | Path,
    layer_y_map: dict[str, float] | None = None,
    layers: list[StackupLayer] | None = None,
    *,
    name: str = "kicad_import",
    margin_x_m: float = 0.0,
    via_y_span: tuple[float, float] | None = None,
    max_sexpr_depth: int = 128,
    clean_boolean: bool | None = None,
    via_clearance_m: float = 0.15e-3,
    simplify_tol_m: float = 0.0,
) -> LayoutDesignIR:
    """Parse KiCad `.kicad_pcb` (v5 `module` & v6–v10 `footprint`) into cleaned `LayoutDesignIR`.

    Implements full `V2-05` + `ENH-01` dirty-layout ingestion:
    - Retains `(net id "name")` across segments, arcs, zones, pads, and vias;
    - Round-cap segment & 3-point arc expansion (zero V-notches at arc-segment joints);
    - All KiCad pad shapes (`rect`/`circle`/`oval`/`roundrect`/`chamfered_rect`/`trapezoid`/
      `custom`) plus board-level `gr_poly`/`gr_circle`/`gr_line` & `(keepout ...)` regions;
    - Per-`(layer, net)` `i_overlay` `i64` integer boolean `Union` with keyhole hole decomposition,
      keepout subtraction, and automatic non-same-net via clearance antipads (`Difference`);
    - `ENH-01`: 2-terminal SMD `R`/`L`/`C` lumped impedance recognition;
    - Net-aware GND reference pairing & automatic port placement (`ir.ports` / `layout_ports.json`).
    """
    text = Path(pcb_path).read_text(encoding="utf-8")
    ast_roots = parse_kicad_sexpr(text, max_depth=max_sexpr_depth)
    if not ast_roots:
        return LayoutDesignIR(
            name=name, x_span_m=0.01, z_span_m=0.01, layers=list(layers) if layers else []
        )

    body: list[Any] = []
    for node in ast_roots:
        if isinstance(node, list) and node and node[0] == "kicad_pcb":
            body.extend(node[1:])
        else:
            body.append(node)

    use_clean_boolean = (layer_y_map is None) if clean_boolean is None else bool(clean_boolean)
    if layer_y_map is None or layers is None:
        auto_map, auto_layers = _extract_kicad_stackup_auto(body)
        if layer_y_map is None:
            layer_y_map = auto_map
        if layers is None:
            layers = auto_layers

    # 1. Parse net table `(net <id> "<name>")`
    net_id_to_name: dict[str, str] = {}
    for item in body:
        if isinstance(item, list) and len(item) >= 3 and item[0] == "net":
            net_id_to_name[str(item[1])] = str(item[2])

    def _resolve_net(node: list[Any]) -> str:
        n_node = _sexpr_find(node, "net")
        if not n_node or len(n_node) < 2:
            return ""
        if len(n_node) >= 3:
            return str(n_node[2])
        nid = str(n_node[1])
        return net_id_to_name.get(nid, nid)

    # Raw geometry buckets keyed by `(layer_name, net_name)` for per-net integer boolean Union
    raw_by_layer_net: dict[tuple[str, str], list[list[tuple[float, float]]]] = {}
    unfilled_zones: list[tuple[str, str, float, list[tuple[float, float]]]] = []
    raw_traces_legacy: list[TraceRect] = []
    raw_polys_legacy: list[TracePoly] = []
    keepouts_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    vias: list[ViaCyl] = []
    lumped_elements: list[LumpedElement] = []
    trace_segments: list[TraceSegmentRef] = []
    component_pads: dict[str, list[dict[str, Any]]] = {}
    seg_file_counter = 0
    # Track connector & signal pads for automatic net-aware port placement
    connector_pads: list[dict[str, Any]] = []
    all_pads_meta: list[dict[str, Any]] = []
    xs: list[float] = []
    zs: list[float] = []

    y_lo = min(ly.y_bot_m for ly in layers)
    y_hi = max(ly.y_top_m for ly in layers)
    default_via_y0 = float(via_y_span[0]) if via_y_span is not None else y_lo
    default_via_y1 = float(via_y_span[1]) if via_y_span is not None else y_hi

    def _add_poly(layer_nm: str, net_nm: str, ring: list[tuple[float, float]]) -> None:
        if len(ring) < 3:
            return
        raw_by_layer_net.setdefault((layer_nm, net_nm), []).append(ring)
        xs.extend(c[0] for c in ring)
        zs.extend(c[1] for c in ring)

    for item in body:
        if not isinstance(item, list) or not item:
            continue
        head = item[0]

        if head == "segment":
            cur_seg_idx = seg_file_counter
            seg_file_counter += 1
            st = _sexpr_find(item, "start")
            en = _sexpr_find(item, "end")
            wd = _sexpr_find(item, "width")
            ly = _sexpr_find(item, "layer")
            if (
                not (st and en and wd and ly)
                or len(st) < 3
                or len(en) < 3
                or len(wd) < 2
                or len(ly) < 2
            ):
                continue
            layer_nm = str(ly[1])
            if layer_nm not in layer_y_map:
                continue
            net_nm = _resolve_net(item)
            sx_mm, sz_mm = float(st[1]), float(st[2])
            ex_mm, ez_mm = float(en[1]), float(en[2])
            w_mm = float(wd[1])
            x0, z0 = sx_mm * 1e-3, sz_mm * 1e-3
            x1, z1 = ex_mm * 1e-3, ez_mm * 1e-3
            width = w_mm * 1e-3
            trace_segments.append(
                TraceSegmentRef(
                    seg_id=f"seg_{cur_seg_idx}_{layer_nm}",
                    index_in_file=cur_seg_idx,
                    start_mm=(sx_mm, sz_mm),
                    end_mm=(ex_mm, ez_mm),
                    width_mm=w_mm,
                    layer_name=layer_nm,
                    net=net_nm,
                    local_start_xz_m=(x0, z0),
                    local_end_xz_m=(x1, z1),
                )
            )
            if use_clean_boolean:
                cap_poly = _build_round_cap_segment_poly(x0, z0, x1, z1, width, n_cap=5)
                _add_poly(layer_nm, net_nm, cap_poly)
            else:
                half_w = 0.5 * width
                ym = float(layer_y_map[layer_nm])
                if abs(x1 - x0) <= 1e-12 or abs(z1 - z0) <= 1e-12:
                    rx0, rx1 = min(x0, x1), max(x0, x1)
                    rz0, rz1 = min(z0, z1), max(z0, z1)
                    if abs(x1 - x0) <= 1e-12:
                        rx0 -= half_w
                        rx1 += half_w
                    else:
                        rz0 -= half_w
                        rz1 += half_w
                    raw_traces_legacy.append(
                        TraceRect(
                            name=f"seg_{len(raw_traces_legacy)}",
                            x_min_m=rx0,
                            x_max_m=rx1,
                            z_min_m=rz0,
                            z_max_m=rz1,
                            y_m=ym,
                            net=net_nm,
                            layer_name=layer_nm,
                        )
                    )
                    xs.extend([rx0, rx1])
                    zs.extend([rz0, rz1])
                else:
                    dx, dz = x1 - x0, z1 - z0
                    seg_len = math.hypot(dx, dz)
                    nx_p, nz_p = (-dz / seg_len) * half_w, (dx / seg_len) * half_w
                    diag_ring = [
                        (x0 + nx_p, z0 + nz_p),
                        (x1 + nx_p, z1 + nz_p),
                        (x1 - nx_p, z1 - nz_p),
                        (x0 - nx_p, z0 - nz_p),
                    ]
                    raw_polys_legacy.append(
                        TracePoly(
                            name=f"seg_diag_{len(raw_polys_legacy)}",
                            vertices_xz_m=diag_ring,
                            y_m=ym,
                            net=net_nm,
                            layer_name=layer_nm,
                        )
                    )
                    xs.extend(c[0] for c in diag_ring)
                    zs.extend(c[1] for c in diag_ring)

        elif head in ("arc", "gr_arc"):
            st = _sexpr_find(item, "start")
            md = _sexpr_find(item, "mid")
            en = _sexpr_find(item, "end")
            ly = _sexpr_find(item, "layer")
            wd = _sexpr_find(item, "width")
            if wd is None:
                stroke = _sexpr_find(item, "stroke")
                if stroke is not None:
                    wd = _sexpr_find(stroke, "width")
            if not (st and md and en and ly and wd):
                continue
            layer_nm = str(ly[1])
            if layer_nm not in layer_y_map:
                continue
            net_nm = _resolve_net(item)
            p0 = (float(st[1]) * 1e-3, float(st[2]) * 1e-3)
            pm = (float(md[1]) * 1e-3, float(md[2]) * 1e-3)
            p1 = (float(en[1]) * 1e-3, float(en[2]) * 1e-3)
            width = float(wd[1]) * 1e-3
            arc_pts = _discretize_3pt_arc(p0, pm, p1)
            from rfauto_helm import _helm_core

            exp_fn = getattr(_helm_core, "expand_round_cap_path_rs", None)
            if exp_fn is not None and len(arc_pts) >= 2:
                arc_shapes = exp_fn(
                    [[float(p[0]), float(p[1])] for p in arc_pts], float(width), 4, 1.0e-9
                )
                for sh in arc_shapes:
                    o_pts = sh["outer"].tolist()
                    if len(o_pts) >= 3:
                        ring_a = [(float(pt[0]), float(pt[1])) for pt in o_pts]
                        if use_clean_boolean:
                            _add_poly(layer_nm, net_nm, ring_a)
                        else:
                            raw_polys_legacy.append(
                                TracePoly(
                                    name=f"arc_{len(raw_polys_legacy)}",
                                    vertices_xz_m=ring_a,
                                    y_m=float(layer_y_map[layer_nm]),
                                    net=net_nm,
                                    layer_name=layer_nm,
                                )
                            )
                            xs.extend(c[0] for c in ring_a)
                            zs.extend(c[1] for c in ring_a)
            else:
                for seg_i in range(len(arc_pts) - 1):
                    a_p, b_p = arc_pts[seg_i], arc_pts[seg_i + 1]
                    r_seg = _build_round_cap_segment_poly(
                        a_p[0], a_p[1], b_p[0], b_p[1], width, n_cap=4
                    )
                    if use_clean_boolean:
                        _add_poly(layer_nm, net_nm, r_seg)
                    else:
                        raw_polys_legacy.append(
                            TracePoly(
                                name=f"arc_{len(raw_polys_legacy)}",
                                vertices_xz_m=r_seg,
                                y_m=float(layer_y_map[layer_nm]),
                                net=net_nm,
                                layer_name=layer_nm,
                            )
                        )
                        xs.extend(c[0] for c in r_seg)
                        zs.extend(c[1] for c in r_seg)

        elif head == "gr_poly":
            ly = _sexpr_find(item, "layer")
            pts_node = _sexpr_find(item, "pts")
            if not (ly and pts_node) or len(ly) < 2:
                continue
            layer_nm = str(ly[1])
            if layer_nm not in layer_y_map:
                continue
            ring_gp = [
                (float(xy[1]) * 1e-3, float(xy[2]) * 1e-3)
                for xy in _sexpr_find_all(pts_node, "xy")
                if len(xy) >= 3
            ]
            _add_poly(layer_nm, "", ring_gp)

        elif head == "gr_circle":
            ly = _sexpr_find(item, "layer")
            cen = _sexpr_find(item, "center")
            en = _sexpr_find(item, "end")
            if not (ly and cen and en) or len(ly) < 2 or len(cen) < 3 or len(en) < 3:
                continue
            layer_nm = str(ly[1])
            if layer_nm not in layer_y_map:
                continue
            cx_c, cz_c = float(cen[1]) * 1e-3, float(cen[2]) * 1e-3
            ex_c, ez_c = float(en[1]) * 1e-3, float(en[2]) * 1e-3
            rad_c = math.hypot(ex_c - cx_c, ez_c - cz_c)
            if rad_c > 1e-9:
                ring_gc = [
                    (
                        cx_c + rad_c * math.cos(2.0 * math.pi * k / 16.0),
                        cz_c + rad_c * math.sin(2.0 * math.pi * k / 16.0),
                    )
                    for k in range(16)
                ]
                _add_poly(layer_nm, "", ring_gc)

        elif head == "gr_line":
            ly = _sexpr_find(item, "layer")
            st = _sexpr_find(item, "start")
            en = _sexpr_find(item, "end")
            wd = _sexpr_find(item, "width")
            if wd is None:
                stroke = _sexpr_find(item, "stroke")
                if stroke is not None:
                    wd = _sexpr_find(stroke, "width")
            if not (ly and st and en and wd) or len(ly) < 2:
                continue
            layer_nm = str(ly[1])
            if layer_nm not in layer_y_map:
                continue
            _add_poly(
                layer_nm,
                "",
                _build_round_cap_segment_poly(
                    float(st[1]) * 1e-3,
                    float(st[2]) * 1e-3,
                    float(en[1]) * 1e-3,
                    float(en[2]) * 1e-3,
                    float(wd[1]) * 1e-3,
                    n_cap=4,
                ),
            )

        elif head == "zone":
            z_layer_node = _sexpr_find(item, "layer")
            z_layers_node = _sexpr_find(item, "layers")
            z_default_layers: list[str] = []
            if z_layer_node and len(z_layer_node) >= 2:
                z_default_layers.append(str(z_layer_node[1]))
            if z_layers_node and len(z_layers_node) >= 2:
                z_default_layers.extend(str(tok) for tok in z_layers_node[1:])
            z_matched = _match_kicad_layers(z_default_layers, layer_y_map)
            z_net_name_node = _sexpr_find(item, "net_name")
            z_net = (
                str(z_net_name_node[1])
                if (z_net_name_node and len(z_net_name_node) >= 2)
                else _resolve_net(item)
            )
            ko_node = _sexpr_find(item, "keepout")
            if ko_node is not None:
                # Keepout region: check copperpour/tracks/vias exclusion
                poly_node = _sexpr_find(item, "polygon")
                pts_node = _sexpr_find(poly_node, "pts") if poly_node is not None else None
                if pts_node is not None:
                    ring_ko = [
                        (float(xy[1]) * 1e-3, float(xy[2]) * 1e-3)
                        for xy in _sexpr_find_all(pts_node, "xy")
                        if len(xy) >= 3
                    ]
                    if len(ring_ko) >= 3:
                        for lm in z_matched:
                            keepouts_by_layer.setdefault(lm, []).append(ring_ko)
                continue

            filled_nodes = _sexpr_find_all(item, "filled_polygon")
            if filled_nodes:
                for fp in filled_nodes:
                    fp_ly = _sexpr_find(fp, "layer")
                    layer_nm = (
                        str(fp_ly[1])
                        if (fp_ly and len(fp_ly) >= 2)
                        else (z_matched[0] if z_matched else "")
                    )
                    if layer_nm not in layer_y_map:
                        continue
                    pts_node = _sexpr_find(fp, "pts")
                    if pts_node is None:
                        continue
                    ring_z = [
                        (float(xy[1]) * 1e-3, float(xy[2]) * 1e-3)
                        for xy in _sexpr_find_all(pts_node, "xy")
                        if len(xy) >= 3
                    ]
                    _add_poly(layer_nm, z_net, ring_z)
            else:
                # Unfilled KiCad `(zone ... (polygon (pts ...)))`: queue for i_overlay copper-pour
                # boolean fill subtracting keepouts, non-same-net via antipads, & trace clearances!
                z_clear_m = max(float(via_clearance_m), 0.25e-3)
                cp_node = _sexpr_find(item, "connect_pads")
                if cp_node is not None:
                    import contextlib

                    cl_node = _sexpr_find(cp_node, "clearance")
                    if cl_node is not None and len(cl_node) >= 2:
                        with contextlib.suppress(ValueError):
                            z_clear_m = max(float(cl_node[1]) * 1e-3, 50.0e-6)
                for poly_node in _sexpr_find_all(item, "polygon"):
                    pts_node = _sexpr_find(poly_node, "pts")
                    if pts_node is None:
                        continue
                    ring_u = [
                        (float(xy[1]) * 1e-3, float(xy[2]) * 1e-3)
                        for xy in _sexpr_find_all(pts_node, "xy")
                        if len(xy) >= 3
                    ]
                    if len(ring_u) >= 3:
                        for lm in z_matched:
                            unfilled_zones.append((lm, z_net, z_clear_m, ring_u))
                            xs.extend(c[0] for c in ring_u)
                            zs.extend(c[1] for c in ring_u)

        elif head in ("footprint", "module"):
            fp_lib_name = str(item[1]) if len(item) >= 2 and isinstance(item[1], str) else ""
            fp_at = _sexpr_find(item, "at")
            fx = float(fp_at[1]) * 1e-3 if (fp_at and len(fp_at) >= 3) else 0.0
            fz = float(fp_at[2]) * 1e-3 if (fp_at and len(fp_at) >= 3) else 0.0
            frot = float(fp_at[3]) if (fp_at and len(fp_at) >= 4) else 0.0
            fp_tf = _make_affine(fx, fz, angle_deg=-frot)

            # Extract reference & value from both KiCad 5 `fp_text` and KiCad 6+ `property`
            refdes = ""
            fp_value = ""
            for fpt in _sexpr_find_all(item, "fp_text"):
                if len(fpt) >= 3:
                    kind_t = str(fpt[1]).lower()
                    if kind_t == "reference":
                        refdes = str(fpt[2])
                    elif kind_t == "value":
                        fp_value = str(fpt[2])
            for prop in _sexpr_find_all(item, "property"):
                if len(prop) >= 3:
                    pname = str(prop[1]).lower()
                    if pname == "reference":
                        refdes = str(prop[2])
                    elif pname == "value":
                        fp_value = str(prop[2])

            fp_pads_rec: list[dict[str, Any]] = []
            for pad in _sexpr_find_all(item, "pad"):
                if len(pad) < 4:
                    continue
                pad_num = str(pad[1])
                pad_type = str(pad[2])
                pad_shape = str(pad[3])
                p_at = _sexpr_find(pad, "at")
                p_sz = _sexpr_find(pad, "size")
                p_ly = _sexpr_find(pad, "layers")
                if not (p_at and p_sz) or len(p_at) < 3 or len(p_sz) < 3:
                    continue
                px_l = float(p_at[1]) * 1e-3
                pz_l = float(p_at[2]) * 1e-3
                prot = float(p_at[3]) if len(p_at) >= 4 else frot
                sx = float(p_sz[1]) * 1e-3
                sy = float(p_sz[2]) * 1e-3
                gx, gz = _apply_affine_pts(fp_tf, [(px_l, pz_l)])[0]
                pad_net = _resolve_net(pad)

                ly_tokens = [str(tok) for tok in p_ly[1:]] if p_ly is not None else []
                matched_layers = _match_kicad_layers(ly_tokens, layer_y_map)
                pad_tf = _make_affine(gx, gz, angle_deg=-prot)

                pad_rings_local: list[list[tuple[float, float]]] = []
                if pad_shape == "custom":
                    prims = _sexpr_find(pad, "primitives")
                    if prims is not None:
                        for gp in _sexpr_find_all(prims, "gr_poly"):
                            pn = _sexpr_find(gp, "pts")
                            if pn is not None:
                                r_c = [
                                    (float(xy[1]) * 1e-3, float(xy[2]) * 1e-3)
                                    for xy in _sexpr_find_all(pn, "xy")
                                    if len(xy) >= 3
                                ]
                                if len(r_c) >= 3:
                                    pad_rings_local.append(r_c)
                        for gl in _sexpr_find_all(prims, "gr_line"):
                            s_n, e_n, w_n = (
                                _sexpr_find(gl, "start"),
                                _sexpr_find(gl, "end"),
                                _sexpr_find(gl, "width"),
                            )
                            if s_n and e_n and w_n:
                                pad_rings_local.append(
                                    _build_round_cap_segment_poly(
                                        float(s_n[1]) * 1e-3,
                                        float(s_n[2]) * 1e-3,
                                        float(e_n[1]) * 1e-3,
                                        float(e_n[2]) * 1e-3,
                                        float(w_n[1]) * 1e-3,
                                        n_cap=4,
                                    )
                                )
                        for gc in _sexpr_find_all(prims, "gr_circle"):
                            c_n, e_n = _sexpr_find(gc, "center"), _sexpr_find(gc, "end")
                            if c_n and e_n:
                                cx0, cz0 = float(c_n[1]) * 1e-3, float(c_n[2]) * 1e-3
                                rc0 = math.hypot(
                                    float(e_n[1]) * 1e-3 - cx0, float(e_n[2]) * 1e-3 - cz0
                                )
                                if rc0 > 1e-9:
                                    pad_rings_local.append(
                                        [
                                            (
                                                cx0 + rc0 * math.cos(2.0 * math.pi * k / 12.0),
                                                cz0 + rc0 * math.sin(2.0 * math.pi * k / 12.0),
                                            )
                                            for k in range(12)
                                        ]
                                    )
                if not pad_rings_local:
                    pad_rings_local.append(
                        _pad_shape_polygon_local(pad_shape, sx, sy, pad_node=pad)
                    )

                for local_ring in pad_rings_local:
                    glob_ring = _apply_affine_pts(pad_tf, local_ring)
                    for lm in matched_layers:
                        if use_clean_boolean:
                            _add_poly(lm, pad_net, list(glob_ring))
                        elif pad_shape == "rect" and abs(prot % 90.0) <= 1e-6:
                            rxs = [pt[0] for pt in glob_ring]
                            rzs = [pt[1] for pt in glob_ring]
                            raw_traces_legacy.append(
                                TraceRect(
                                    name=f"pad_{refdes or 'fp'}_{pad_num}",
                                    x_min_m=min(rxs),
                                    x_max_m=max(rxs),
                                    z_min_m=min(rzs),
                                    z_max_m=max(rzs),
                                    y_m=float(layer_y_map[lm]),
                                    net=pad_net,
                                    layer_name=lm,
                                )
                            )
                            xs.extend([min(rxs), max(rxs)])
                            zs.extend([min(rzs), max(rzs)])
                        else:
                            raw_polys_legacy.append(
                                TracePoly(
                                    name=f"pad_{refdes or 'fp'}_{pad_num}_{lm}",
                                    vertices_xz_m=list(glob_ring),
                                    y_m=float(layer_y_map[lm]),
                                    net=pad_net,
                                    layer_name=lm,
                                )
                            )
                            xs.extend(pt[0] for pt in glob_ring)
                            zs.extend(pt[1] for pt in glob_ring)

                if matched_layers:
                    p_rec = {
                        "refdes": refdes,
                        "fp_lib": fp_lib_name,
                        "fp_val": fp_value,
                        "pad_num": pad_num,
                        "net": pad_net,
                        "xz": (gx, gz),
                        "size": (sx, sy),
                        "layer": matched_layers[0],
                        "y_m": float(layer_y_map[matched_layers[0]]),
                    }
                    fp_pads_rec.append(p_rec)
                    all_pads_meta.append(p_rec)

                # Plated through-hole pad barrel -> ViaCyl (retaining net!)
                if pad_type == "thru_hole":
                    drill_node = _sexpr_find(pad, "drill")
                    drill_m = 0.0
                    if drill_node and len(drill_node) >= 2:
                        if str(drill_node[1]) == "oval" and len(drill_node) >= 4:
                            drill_m = min(float(drill_node[2]), float(drill_node[3])) * 1e-3
                        else:
                            try:
                                drill_m = float(drill_node[1]) * 1e-3
                            except ValueError:
                                drill_m = 0.0
                    if drill_m > 1e-9:
                        rad_d = 0.5 * drill_m
                        ly_ys = [float(layer_y_map[lm]) for lm in matched_layers]
                        vy0 = min(ly_ys) if len(set(ly_ys)) >= 2 else default_via_y0
                        vy1 = max(ly_ys) if len(set(ly_ys)) >= 2 else default_via_y1
                        vias.append(
                            ViaCyl(
                                name=f"pad_via_{refdes}_{pad_num}_{len(vias)}",
                                x_m=gx,
                                z_m=gz,
                                y_bot_m=vy0,
                                y_top_m=vy1,
                                radius_m=rad_d,
                                n_sides=16,
                                net=pad_net,
                            )
                        )
                        xs.extend([gx - rad_d, gx + rad_d])
                        zs.extend([gz - rad_d, gz + rad_d])

            # ENH-01 + v2.2.0 N-port: record ordered pads for >=2-pin footprints & 2-pin R/L/C
            uniq_pads: dict[str, dict[str, Any]] = {}
            for pr in fp_pads_rec:
                uniq_pads.setdefault(pr["pad_num"], pr)
            if refdes and len(uniq_pads) >= 2:
                ordered_pads = sorted(
                    uniq_pads.values(),
                    key=lambda p: (
                        0 if str(p["pad_num"]).isdigit() else 1,
                        int(p["pad_num"]) if str(p["pad_num"]).isdigit() else 0,
                        str(p["pad_num"]),
                    ),
                )
                component_pads[refdes] = ordered_pads
            if len(uniq_pads) == 2:
                parsed_rlc = _parse_kicad_smd_value(refdes, fp_value)
                if parsed_rlc is not None:
                    p_list = list(uniq_pads.values())
                    kind_rlc, val_si = parsed_rlc
                    lumped_elements.append(
                        LumpedElement(
                            name=refdes,
                            kind=kind_rlc,
                            value_si=val_si,
                            pad1_xz_m=p_list[0]["xz"],
                            pad2_xz_m=p_list[1]["xz"],
                            y_m=float(p_list[0]["y_m"]),
                            net1=str(p_list[0]["net"]),
                            net2=str(p_list[1]["net"]),
                            width_m=float(max(min(p_list[0]["size"]), 0.2e-3)),
                            layer_name=str(p_list[0]["layer"]),
                        )
                    )

            # Check if footprint is an RF / coaxial / edge connector for auto-port placement
            ref_u = refdes.upper()
            lib_u = (fp_lib_name + " " + fp_value).upper()
            is_rf_conn = (
                ref_u.startswith(("J", "P", "SMA", "ANT", "CON", "RF"))
                or any(k in lib_u for k in ("SMA", "U.FL", "UFL", "COAX", "BNC", "SMP", "EDGE"))
            )
            if is_rf_conn and fp_pads_rec:
                connector_pads.extend(fp_pads_rec)

        elif head == "via":
            v_at = _sexpr_find(item, "at")
            v_sz = _sexpr_find(item, "size")
            v_dr = _sexpr_find(item, "drill")
            v_ly = _sexpr_find(item, "layers")
            if not (v_at and v_sz and v_dr) or len(v_at) < 3:
                continue
            xv = float(v_at[1]) * 1e-3
            zv = float(v_at[2]) * 1e-3
            size_m = float(v_sz[1]) * 1e-3
            drill_m = float(v_dr[1]) * 1e-3
            rad = 0.5 * max(drill_m, 0.5 * size_m)
            v_net = _resolve_net(item)

            vy0, vy1 = default_via_y0, default_via_y1
            if v_ly is not None and len(v_ly) >= 3:
                matched_ys = [
                    float(layer_y_map[str(tok)])
                    for tok in v_ly[1:]
                    if str(tok) in layer_y_map
                ]
                if len(matched_ys) >= 2 and (max(matched_ys) - min(matched_ys)) > 1e-12:
                    vy0 = min(matched_ys)
                    vy1 = max(matched_ys)

            vias.append(
                ViaCyl(
                    name=f"via_{len(vias)}",
                    x_m=xv,
                    z_m=zv,
                    y_bot_m=vy0,
                    y_top_m=vy1,
                    radius_m=rad,
                    n_sides=16,
                    net=v_net,
                )
            )
            xs.extend([xv - rad, xv + rad])
            zs.extend([zv - rad, zv + rad])

    # Normalize coordinates to [margin_x_m, x_span - margin_x_m] x [0, z_span]
    mx = max(float(margin_x_m), 0.0)
    x_off = (min(xs) - mx) if xs else 0.0
    z_off = min(zs) if zs else 0.0
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = (max(zs) - z_off) if zs else 0.01

    def _shift_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(vx - x_off, vz - z_off) for vx, vz in ring]

    for vv in vias:
        vv.x_m -= x_off
        vv.z_m -= z_off
    for le in lumped_elements:
        le.pad1_xz_m = (le.pad1_xz_m[0] - x_off, le.pad1_xz_m[1] - z_off)
        le.pad2_xz_m = (le.pad2_xz_m[0] - x_off, le.pad2_xz_m[1] - z_off)
    for ts in trace_segments:
        ts.local_start_xz_m = (ts.local_start_xz_m[0] - x_off, ts.local_start_xz_m[1] - z_off)
        ts.local_end_xz_m = (ts.local_end_xz_m[0] - x_off, ts.local_end_xz_m[1] - z_off)
    for pr in all_pads_meta:
        pr["xz"] = (pr["xz"][0] - x_off, pr["xz"][1] - z_off)

    # 2. V2-05: Per-(layer, net) i_overlay i64 exact boolean Union + Keepout/Antipad Difference!
    traces_out: list[TraceRect] = []
    trace_polys: list[TracePoly] = []
    antipads: list[CircularAntipad] = []
    keepouts_out: list[KeepoutPoly] = []
    seen_antipads: set[tuple[int, int, int]] = set()

    if not use_clean_boolean:
        for tr_l in raw_traces_legacy:
            traces_out.append(
                TraceRect(
                    name=tr_l.name,
                    x_min_m=tr_l.x_min_m - x_off,
                    x_max_m=tr_l.x_max_m - x_off,
                    z_min_m=tr_l.z_min_m - z_off,
                    z_max_m=tr_l.z_max_m - z_off,
                    y_m=tr_l.y_m,
                    net=tr_l.net,
                    layer_name=tr_l.layer_name,
                )
            )
        for tp_l in raw_polys_legacy:
            trace_polys.append(
                TracePoly(
                    name=tp_l.name,
                    vertices_xz_m=_shift_ring(list(tp_l.vertices_xz_m)),
                    y_m=tp_l.y_m,
                    net=tp_l.net,
                    layer_name=tp_l.layer_name,
                )
            )

    for lm, ko_list in keepouts_by_layer.items():
        ym = float(layer_y_map[lm])
        for idx_k, ring_ko in enumerate(ko_list):
            keepouts_out.append(
                KeepoutPoly(
                    name=f"keepout_{lm}_{idx_k}",
                    vertices_xz_m=_shift_ring(ring_ko),
                    y_m=ym,
                    layer_name=lm,
                )
            )

    from rfauto_helm import _helm_core

    clean_fn = getattr(_helm_core, "clean_layout_polygons_rs", None)
    eff_clear = max(float(via_clearance_m), 50.0e-6)

    # 2a. Fill any unfilled KiCad `(zone ...)` blocks via `i_overlay` boolean Difference against
    #     same-layer other-net segments/pads expanded by zone clearance + keepouts!
    if unfilled_zones:
        for uz_layer, uz_net, uz_clear, uz_ring in unfilled_zones:
            if uz_layer not in layer_y_map:
                continue
            uz_shifted = _shift_ring(uz_ring)
            if len(uz_shifted) < 3:
                continue
            if use_clean_boolean and clean_fn is not None:
                uz_x0 = min(p[0] for p in uz_shifted)
                uz_x1 = max(p[0] for p in uz_shifted)
                uz_z0 = min(p[1] for p in uz_shifted)
                uz_z1 = max(p[1] for p in uz_shifted)
                uz_clips: list[list[tuple[float, float]]] = [
                    _shift_ring(ko_r) for ko_r in keepouts_by_layer.get(uz_layer, ())
                ]
                for ts_c in trace_segments:
                    if ts_c.layer_name != uz_layer:
                        continue
                    if uz_net and ts_c.net == uz_net:
                        continue
                    sx_c, sz_c = ts_c.local_start_xz_m
                    ex_c, ez_c = ts_c.local_end_xz_m
                    rad_c = 0.5 * (ts_c.width_mm * 1e-3) + uz_clear
                    if (
                        max(sx_c, ex_c) + rad_c < uz_x0
                        or min(sx_c, ex_c) - rad_c > uz_x1
                        or max(sz_c, ez_c) + rad_c < uz_z0
                        or min(sz_c, ez_c) - rad_c > uz_z1
                    ):
                        continue
                    uz_clips.append(
                        _build_round_cap_segment_poly(
                            sx_c, sz_c, ex_c, ez_c, 2.0 * rad_c, n_cap=4
                        )
                    )
                for pm_c in all_pads_meta:
                    if pm_c["layer"] != uz_layer:
                        continue
                    if uz_net and pm_c["net"] == uz_net:
                        continue
                    px_c, pz_c = pm_c["xz"]
                    hx_c = 0.5 * float(pm_c["size"][0]) + uz_clear
                    hz_c = 0.5 * float(pm_c["size"][1]) + uz_clear
                    if (
                        px_c + hx_c < uz_x0
                        or px_c - hx_c > uz_x1
                        or pz_c + hz_c < uz_z0
                        or pz_c - hz_c > uz_z1
                    ):
                        continue
                    uz_clips.append(
                        [
                            (px_c - hx_c, pz_c - hz_c),
                            (px_c + hx_c, pz_c - hz_c),
                            (px_c + hx_c, pz_c + hz_c),
                            (px_c - hx_c, pz_c + hz_c),
                        ]
                    )
                uz_subj_arg = [[[float(p[0]), float(p[1])] for p in uz_shifted]]
                uz_clip_arg = (
                    [[[float(p[0]), float(p[1])] for p in r] for r in uz_clips]
                    if uz_clips
                    else None
                )
                poured_shapes = clean_fn(
                    uz_subj_arg, uz_clip_arg, 1.0e-9, 1.0e-12, float(simplify_tol_m)
                )
                ym_uz = float(layer_y_map[uz_layer])
                for idx_uz, sh_uz in enumerate(poured_shapes):
                    o_uz = sh_uz["outer"].tolist()
                    if len(o_uz) < 3:
                        continue
                    # Also subtract piercing non-same-net via antipads on this layer!
                    v_clips_uz: list[list[list[float]]] = []
                    ox0 = min(float(pt[0]) for pt in o_uz)
                    ox1 = max(float(pt[0]) for pt in o_uz)
                    oz0 = min(float(pt[1]) for pt in o_uz)
                    oz1 = max(float(pt[1]) for pt in o_uz)
                    for vv in vias:
                        if not (vv.y_bot_m - 1e-9 <= ym_uz <= vv.y_top_m + 1e-9):
                            continue
                        if uz_net and vv.net and vv.net == uz_net:
                            continue
                        if not (uz_net or vv.net):
                            continue
                        r_ap = vv.radius_m + eff_clear
                        if (
                            vv.x_m + r_ap < ox0
                            or vv.x_m - r_ap > ox1
                            or vv.z_m + r_ap < oz0
                            or vv.z_m - r_ap > oz1
                        ):
                            continue
                        v_clips_uz.append(
                            [
                                [
                                    float(vv.x_m + r_ap * math.cos(2.0 * math.pi * k / 12.0)),
                                    float(vv.z_m + r_ap * math.sin(2.0 * math.pi * k / 12.0)),
                                ]
                                for k in range(12)
                            ]
                        )
                    holes_existing = [
                        [[float(pt[0]), float(pt[1])] for pt in h.tolist()]
                        for h in sh_uz["holes"]
                        if len(h.tolist()) >= 3
                    ]
                    if v_clips_uz:
                        sh_uz2 = clean_fn(
                            [[[float(pt[0]), float(pt[1])] for pt in o_uz]],
                            holes_existing + v_clips_uz,
                            1.0e-9,
                            1.0e-12,
                            float(simplify_tol_m),
                        )
                        for sub_idx_uz, sub_sh in enumerate(sh_uz2):
                            so_pts = sub_sh["outer"].tolist()
                            if len(so_pts) >= 3:
                                sh_holes = [
                                    [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                                    for hh in sub_sh["holes"]
                                    if len(hh.tolist()) >= 3
                                ]
                                zn_sub = (
                                    f"zone_fill_{uz_layer}_{uz_net or 'unnet'}_"
                                    f"{idx_uz}_{sub_idx_uz}"
                                )
                                trace_polys.append(
                                    TracePoly(
                                        name=zn_sub,
                                        vertices_xz_m=[
                                            (float(pt[0]), float(pt[1])) for pt in so_pts
                                        ],
                                        y_m=ym_uz,
                                        cutouts_xz_m=sh_holes,
                                        net=uz_net,
                                        layer_name=uz_layer,
                                    )
                                )
                    else:
                        trace_polys.append(
                            TracePoly(
                                name=f"zone_fill_{uz_layer}_{uz_net or 'unnet'}_{idx_uz}",
                                vertices_xz_m=[(float(pt[0]), float(pt[1])) for pt in o_uz],
                                y_m=ym_uz,
                                cutouts_xz_m=[
                                    [(float(pt[0]), float(pt[1])) for pt in hh]
                                    for hh in holes_existing
                                ],
                                net=uz_net,
                                layer_name=uz_layer,
                            )
                        )
            else:
                raw_by_layer_net.setdefault((uz_layer, uz_net), []).append(uz_ring)

    for (layer_nm, net_nm), raw_rings in raw_by_layer_net.items():
        ym = float(layer_y_map[layer_nm])
        shifted_subjs = [_shift_ring(r) for r in raw_rings if len(r) >= 3]
        if not shifted_subjs:
            continue

        # Build clip polygons for this (layer, net): keepouts + non-same-net piercing via antipads!
        clips: list[list[tuple[float, float]]] = [
            _shift_ring(ko_r) for ko_r in keepouts_by_layer.get(layer_nm, ())
        ]
        # Bounding box of this (layer, net) copper to skip distant vias quickly
        lx0 = min(p[0] for r in shifted_subjs for p in r)
        lx1 = max(p[0] for r in shifted_subjs for p in r)
        lz0 = min(p[1] for r in shifted_subjs for p in r)
        lz1 = max(p[1] for r in shifted_subjs for p in r)

        for vv in vias:
            # Does via pierce plane `ym` AND belong to a different net?
            if not (vv.y_bot_m - 1e-9 <= ym <= vv.y_top_m + 1e-9):
                continue
            if net_nm and vv.net and vv.net == net_nm:
                continue
            if not (net_nm or vv.net):
                continue
            r_ap = vv.radius_m + eff_clear
            if (
                vv.x_m + r_ap < lx0
                or vv.x_m - r_ap > lx1
                or vv.z_m + r_ap < lz0
                or vv.z_m - r_ap > lz1
            ):
                continue
            ap_ring = [
                (
                    vv.x_m + r_ap * math.cos(2.0 * math.pi * k / 12.0),
                    vv.z_m + r_ap * math.sin(2.0 * math.pi * k / 12.0),
                )
                for k in range(12)
            ]
            clips.append(ap_ring)
            ap_key = (int(round(vv.x_m * 1e6)), int(round(vv.z_m * 1e6)), int(round(ym * 1e6)))
            if ap_key not in seen_antipads:
                seen_antipads.add(ap_key)
                antipads.append(
                    CircularAntipad(
                        name=f"antipad_{vv.name}_{layer_nm}",
                        x_m=vv.x_m,
                        z_m=vv.z_m,
                        y_m=ym,
                        radius_m=r_ap,
                        n_sides=12,
                    )
                )

        if use_clean_boolean and clean_fn is not None:
            subj_arg = [[[float(p[0]), float(p[1])] for p in r] for r in shifted_subjs]
            clip_arg = (
                [[[float(p[0]), float(p[1])] for p in r] for r in clips] if clips else None
            )
            cleaned_shapes = clean_fn(
                subj_arg, clip_arg, 1.0e-9, 1.0e-12, float(simplify_tol_m)
            )
            for idx_s, sh in enumerate(cleaned_shapes):
                outer_pts = sh["outer"].tolist()
                if len(outer_pts) < 3:
                    continue
                holes_list = [
                    [(float(pt[0]), float(pt[1])) for pt in h.tolist()]
                    for h in sh["holes"]
                    if len(h.tolist()) >= 3
                ]
                trace_polys.append(
                    TracePoly(
                        name=f"clean_{layer_nm}_{net_nm or 'unnet'}_{idx_s}",
                        vertices_xz_m=[(float(pt[0]), float(pt[1])) for pt in outer_pts],
                        y_m=ym,
                        cutouts_xz_m=holes_list,
                        net=net_nm,
                        layer_name=layer_nm,
                    )
                )
        else:
            for idx_s, r in enumerate(shifted_subjs):
                trace_polys.append(
                    TracePoly(
                        name=f"raw_{layer_nm}_{net_nm or 'unnet'}_{idx_s}",
                        vertices_xz_m=r,
                        y_m=ym,
                        net=net_nm,
                        layer_name=layer_nm,
                    )
                )

    # 3. Net-aware GND reference identification & automatic port placement (`layout_ports.json`)
    def _poly_area(pts_r: list[tuple[float, float]]) -> float:
        s = 0.0
        n_r = len(pts_r)
        for i_r in range(n_r):
            x_a, z_a = pts_r[i_r]
            x_b, z_b = pts_r[(i_r + 1) % n_r]
            s += x_a * z_b - x_b * z_a
        return 0.5 * abs(s)

    net_areas: dict[str, float] = {}
    for tp in trace_polys:
        if tp.net:
            net_areas[tp.net] = net_areas.get(tp.net, 0.0) + _poly_area(tp.vertices_xz_m)

    gnd_nets = {nm for nm in net_areas if _is_gnd_net_name(nm)}
    if not gnd_nets and net_areas:
        # Largest copper pour net is reference ground plane
        gnd_nets = {max(net_areas, key=lambda k: net_areas[k])}
    primary_gnd = sorted(gnd_nets)[0] if gnd_nets else "GND"

    gnd_pad_coords = [p["xz"] for p in all_pads_meta if p["net"] in gnd_nets]

    def _nearest_gnd_pt(sig_xz: tuple[float, float]) -> tuple[float, float]:
        if gnd_pad_coords:
            return min(
                gnd_pad_coords,
                key=lambda g: (g[0] - sig_xz[0]) ** 2 + (g[1] - sig_xz[1]) ** 2,
            )
        return (sig_xz[0], max(0.0, sig_xz[1] - 0.5e-3))

    ports: list[AutoPortSpec] = []
    used_conn_refs: set[tuple[str, str]] = set()
    # Priority A: RF connector footprints (`J*`, `SMA*`, `U.FL*`, `ANT*`) with signal + GND pad pair
    by_conn: dict[str, list[dict[str, Any]]] = {}
    for cp in connector_pads:
        by_conn.setdefault(str(cp["refdes"] or f"conn_{len(by_conn)}"), []).append(cp)

    for cname, cpads in sorted(by_conn.items()):
        sig_c = [p for p in cpads if p["net"] and p["net"] not in gnd_nets]
        gnd_c = [p for p in cpads if p["net"] in gnd_nets]
        if not sig_c:
            # Single-pin antenna / feed pad with unnamed or non-GND net
            sig_c = [p for p in cpads if p["net"] not in gnd_nets][:1]
        for sp in sig_c:
            key_c = (cname, str(sp["net"]))
            if key_c in used_conn_refs:
                continue
            used_conn_refs.add(key_c)
            s_xz = sp["xz"]
            if gnd_c:
                g_pad = min(
                    gnd_c, key=lambda g: (g["xz"][0] - s_xz[0]) ** 2 + (g["xz"][1] - s_xz[1]) ** 2
                )
                g_xz = g_pad["xz"]
                g_net = str(g_pad["net"] or primary_gnd)
            else:
                g_xz = _nearest_gnd_pt(s_xz)
                g_net = primary_gnd
            ports.append(
                AutoPortSpec(
                    port_id=len(ports) + 1,
                    name=f"P{len(ports) + 1}_{cname}",
                    signal_net=str(sp["net"] or f"SIG_{cname}"),
                    ref_gnd_net=g_net,
                    signal_xz_m=s_xz,
                    ref_gnd_xz_m=g_xz,
                    y_m=float(sp["y_m"]),
                    z0_ohm=50.0,
                    source="auto_connector",
                    layer_name=str(sp["layer"]),
                )
            )

    # Priority B: Fallback to signal-net trace extreme endpoints if no RF connectors found
    if not ports:
        sig_polys = [tp for tp in trace_polys if tp.net not in gnd_nets]
        if not sig_polys:
            sig_polys = trace_polys
        if sig_polys:
            best_sig = max(sig_polys, key=lambda tp: _poly_area(tp.vertices_xz_m))
            v_min_z = min(best_sig.vertices_xz_m, key=lambda p: p[1])
            v_max_z = max(best_sig.vertices_xz_m, key=lambda p: p[1])
            ports.append(
                AutoPortSpec(
                    port_id=1,
                    name="P1_auto_launch",
                    signal_net=best_sig.net or "SIG",
                    ref_gnd_net=primary_gnd,
                    signal_xz_m=v_min_z,
                    ref_gnd_xz_m=_nearest_gnd_pt(v_min_z),
                    y_m=float(best_sig.y_m),
                    z0_ohm=50.0,
                    source="auto_edge_launch",
                    layer_name=best_sig.layer_name,
                )
            )
            if math.hypot(v_max_z[0] - v_min_z[0], v_max_z[1] - v_min_z[1]) > 1e-4:
                ports.append(
                    AutoPortSpec(
                        port_id=2,
                        name="P2_auto_launch",
                        signal_net=best_sig.net or "SIG",
                        ref_gnd_net=primary_gnd,
                        signal_xz_m=v_max_z,
                        ref_gnd_xz_m=_nearest_gnd_pt(v_max_z),
                        y_m=float(best_sig.y_m),
                        z0_ohm=50.0,
                        source="auto_edge_launch",
                        layer_name=best_sig.layer_name,
                    )
                )

    return LayoutDesignIR(
        name=name,
        x_span_m=max(x_span, 1e-6),
        z_span_m=max(z_span, 1e-6),
        layers=list(layers),
        traces=traces_out,
        vias=vias,
        trace_polys=trace_polys,
        antipads=antipads,
        keepouts=keepouts_out,
        lumped_elements=lumped_elements,
        ports=ports,
        trace_segments=trace_segments,
        component_pads={
            rk: [
                {
                    "pad_num": str(p["pad_num"]),
                    "xz": (float(p["xz"][0]), float(p["xz"][1])),
                    "y_m": float(p["y_m"]),
                    "net": str(p["net"]),
                    "layer": str(p["layer"]),
                }
                for p in plist
            ]
            for rk, plist in component_pads.items()
        },
    )


def _ipc_local_tag(tag: str) -> str:
    """Strip optional `{http://webstds.ipc.org/2581...}` XML namespace prefix."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _ipc_parse_polygon_elem(elem: Any, unit_scale: float) -> list[tuple[float, float]]:
    """Parse an IPC-2581 `<Polygon>` (`<PolyBegin>` + `<PolyStepSegment>`/`<PolyStepCurve>`)."""
    pts: list[tuple[float, float]] = []
    for ch in elem:
        ct = _ipc_local_tag(ch.tag)
        if ct in ("PolyBegin", "PolyStepSegment"):
            if "x" in ch.attrib and "y" in ch.attrib:
                pts.append(
                    (float(ch.attrib["x"]) * unit_scale, float(ch.attrib["y"]) * unit_scale)
                )
        elif ct == "PolyStepCurve":
            if not pts or "x" not in ch.attrib or "y" not in ch.attrib:
                continue
            ex = float(ch.attrib["x"]) * unit_scale
            ez = float(ch.attrib["y"]) * unit_scale
            cx = float(ch.attrib.get("centerX", 0.0)) * unit_scale
            cz = float(ch.attrib.get("centerY", 0.0)) * unit_scale
            cw = str(ch.attrib.get("clockwise", "false")).strip().lower() in ("true", "1", "yes")
            sx, sz = pts[-1]
            r = math.hypot(sx - cx, sz - cz)
            if r <= 1e-12:
                pts.append((ex, ez))
                continue
            a0 = math.atan2(sz - cz, sx - cx)
            a1 = math.atan2(ez - cz, ex - cx)
            da = a1 - a0
            if cw:
                if da >= -1e-9:
                    da -= 2.0 * math.pi
            else:
                if da <= 1e-9:
                    da += 2.0 * math.pi
            n_st = max(4, min(24, int(math.ceil(abs(da) / (math.pi / 12.0)))))
            for k in range(1, n_st + 1):
                ak = a0 + da * (float(k) / float(n_st))
                pts.append((cx + r * math.cos(ak), cz + r * math.sin(ak)))
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-12:
        pts.pop()
    return pts


def _ipc_parse_standard_primitive(
    prim_elem: Any, unit_scale: float
) -> list[tuple[float, float]]:
    """Convert an IPC-2581 `<Circle>`, `<RectCenter>`, `<Oval>`, or `<Contour>` to a 2D polygon."""
    ptag = _ipc_local_tag(prim_elem.tag)
    if ptag == "Circle":
        diam = float(prim_elem.attrib.get("diameter", 0.0)) * unit_scale
        rad = 0.5 * diam
        if rad <= 1e-12:
            return []
        return [
            (
                rad * math.cos(2.0 * math.pi * k / 16.0),
                rad * math.sin(2.0 * math.pi * k / 16.0),
            )
            for k in range(16)
        ]
    if ptag in ("RectCenter", "RectCap"):
        w = float(prim_elem.attrib.get("width", 0.0)) * unit_scale
        h = float(prim_elem.attrib.get("height", 0.0)) * unit_scale
        if w <= 1e-12 or h <= 1e-12:
            return []
        return [(-0.5 * w, -0.5 * h), (0.5 * w, -0.5 * h), (0.5 * w, 0.5 * h), (-0.5 * w, 0.5 * h)]
    if ptag == "RectCorner":
        x0 = float(prim_elem.attrib.get("lowerLeftX", 0.0)) * unit_scale
        z0 = float(prim_elem.attrib.get("lowerLeftY", 0.0)) * unit_scale
        x1 = float(prim_elem.attrib.get("upperRightX", 0.0)) * unit_scale
        z1 = float(prim_elem.attrib.get("upperRightY", 0.0)) * unit_scale
        if abs(x1 - x0) <= 1e-12 or abs(z1 - z0) <= 1e-12:
            return []
        return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    if ptag == "Oval":
        w = float(prim_elem.attrib.get("width", 0.0)) * unit_scale
        h = float(prim_elem.attrib.get("height", 0.0)) * unit_scale
        if w <= 1e-12 or h <= 1e-12:
            return []
        return _pad_shape_polygon_local("oval", w, h)
    if ptag == "Polygon":
        return _ipc_parse_polygon_elem(prim_elem, unit_scale)
    if ptag == "Contour":
        for sub in prim_elem:
            if _ipc_local_tag(sub.tag) == "Polygon":
                return _ipc_parse_polygon_elem(sub, unit_scale)
    return []


def import_ipc2581_to_layout_ir(
    xml_path: str | Path,
    *,
    layer_y_map: Mapping[str, float] | None = None,
    layers: Sequence[StackupLayer] | None = None,
    via_y_span: tuple[float, float] | None = None,
    via_clearance_m: float = 150.0e-6,
    simplify_tol_m: float = 2.0e-6,
    clean_boolean: bool = True,
    name: str = "ipc2581_import",
    margin_x_m: float = 0.5e-3,
) -> LayoutDesignIR:
    """Clean-room IPC-2581 Rev B / Rev C XML PCB importer (`V2.2.0`, 100% Apache-2.0 stdlib).

    Supports:
    - IPC-2581B and IPC-2581C XML schemas (`http://webstds.ipc.org/2581*` or unnamespaced) with
      defused DTD/ENTITY bomb guard;
    - `<CadHeader units="MILLIMETER|MICRON|INCH|MIL"/>`, `<DictionaryStandard>`, and
      `<DictionaryLineDesc>`;
    - Automatic `<Stackup>` extraction (`<StackupGroup>`/`<StackupLayer>`/`<Spec>` dielectric
      permittivity & loss tangent + top air cavity, bottom ground mapped to `y = 0` PEC plane);
    - `<Step>` -> `<LayerFeature>` -> `<Set net="...">` (`<Line>`, `<Arc>`, `<Pad>`, `<Contour>`
      with `<Polygon>` + `<Cutout>` holes, `<Hole>` plated vias) and `<Component>` R/L/C lumped
      SMDs, N-port `component_pads`, and RF connector (`J*`/`SMA*`/`U.FL*`/`ANT*`) auto-ports;
    - Per-`(layer, net)` `i_overlay` `i64` exact boolean Union + Keepout/Cutout/Antipad Difference.
    """
    import xml.etree.ElementTree as ET

    xp = Path(xml_path)
    if not xp.is_file():
        raise FileNotFoundError(f"IPC-2581 XML file not found: {xp}")
    xml_text = xp.read_text(encoding="utf-8", errors="replace")
    # Strict XXE / entity-expansion guard before stdlib ElementTree parse
    upper_head = xml_text[:16384].upper()
    if "<!ENTITY" in upper_head or "<!DOCTYPE" in upper_head:
        raise ValueError(
            "IPC-2581 importer rejects XML files containing DOCTYPE or ENTITY declarations"
        )

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid IPC-2581 XML in {xp}: {exc}") from exc

    if _ipc_local_tag(root.tag) != "IPC-2581":
        raise ValueError(f"Expected root <IPC-2581>, got <{_ipc_local_tag(root.tag)}>")

    # 1. Units from <CadHeader units="..."> (default MILLIMETER)
    unit_map = {
        "MILLIMETER": 1.0e-3,
        "MM": 1.0e-3,
        "MICRON": 1.0e-6,
        "UM": 1.0e-6,
        "METER": 1.0,
        "INCH": 0.0254,
        "MIL": 2.54e-5,
    }
    unit_scale = 1.0e-3
    for el in root.iter():
        if _ipc_local_tag(el.tag) == "CadHeader":
            u_str = str(el.attrib.get("units", "MILLIMETER")).strip().upper()
            unit_scale = unit_map.get(u_str, 1.0e-3)
            break

    # 2. Parse <DictionaryStandard>, <DictionaryLineDesc>, and <Spec> dielectric properties
    std_prims: dict[str, list[tuple[float, float]]] = {}
    line_widths: dict[str, float] = {}
    spec_props: dict[str, dict[str, float]] = {}

    for el in root.iter():
        lt = _ipc_local_tag(el.tag)
        if lt == "EntryStandard" and "id" in el.attrib:
            eid = str(el.attrib["id"])
            for sub in el:
                poly_p = _ipc_parse_standard_primitive(sub, unit_scale)
                if len(poly_p) >= 3:
                    std_prims[eid] = poly_p
                    break
        elif lt == "EntryLineDesc" and "id" in el.attrib:
            eid = str(el.attrib["id"])
            for sub in el:
                if _ipc_local_tag(sub.tag) == "LineDesc" and "lineWidth" in sub.attrib:
                    line_widths[eid] = float(sub.attrib["lineWidth"]) * unit_scale
                    break
        elif lt == "Spec" and "name" in el.attrib:
            sname = str(el.attrib["name"])
            pdict: dict[str, float] = {}
            for sub in el.iter():
                st = _ipc_local_tag(sub.tag)
                if st in ("Dielectric", "Property"):
                    ptype = str(
                        sub.attrib.get("type", sub.attrib.get("name", ""))
                    ).strip().upper()
                    val_s = sub.attrib.get("value", sub.attrib.get("val"))
                    if val_s is not None:
                        try:
                            vf = float(val_s)
                        except ValueError:
                            continue
                        if (
                            "DIELECTRIC" in ptype
                            or "PERMITTIVITY" in ptype
                            or ptype in ("ER", "EPS_R", "DK")
                        ):
                            pdict["eps_r"] = vf
                        elif "LOSS" in ptype or "TANGENT" in ptype or ptype in ("DF", "TAN_DELTA"):
                            pdict["tan_delta"] = vf
            if pdict:
                spec_props[sname] = pdict

    # 3. Extract <Layer> catalog and <Stackup> if layer_y_map / layers not overridden
    cad_layer_funcs: dict[str, str] = {}
    cad_copper_order: list[str] = []
    for el in root.iter():
        if _ipc_local_tag(el.tag) == "Layer" and "name" in el.attrib:
            lnm = str(el.attrib["name"])
            lfn = str(el.attrib.get("layerFunction", "")).strip().upper()
            cad_layer_funcs[lnm] = lfn
            if any(k in lfn for k in ("CONDUCTOR", "SIGNAL", "PLANE", "MIXED")):
                cad_copper_order.append(lnm)

    if layer_y_map is None or layers is None:
        raw_stack_items: list[dict[str, Any]] = []
        for el in root.iter():
            if _ipc_local_tag(el.tag) == "StackupLayer":
                ref_nm = str(el.attrib.get("layerOrGroupRef", el.attrib.get("name", "")))
                th_m = float(el.attrib.get("thickness", 0.0)) * unit_scale
                lfn = cad_layer_funcs.get(
                    ref_nm, str(el.attrib.get("layerFunction", "")).strip().upper()
                )
                sref = ""
                for sub in el:
                    if _ipc_local_tag(sub.tag) == "SpecRef" and "id" in sub.attrib:
                        sref = str(sub.attrib["id"])
                        break
                sp_d = spec_props.get(sref, {})
                er_v = float(
                    el.attrib.get(
                        "erg",
                        el.attrib.get("epsR", el.attrib.get("eps_r", sp_d.get("eps_r", 4.2))),
                    )
                )
                td_v = float(
                    el.attrib.get(
                        "lossTangent",
                        el.attrib.get("tanDelta", sp_d.get("tan_delta", 0.015)),
                    )
                )
                is_cu = any(k in lfn for k in ("CONDUCTOR", "SIGNAL", "PLANE", "MIXED")) or (
                    not lfn and ref_nm in cad_copper_order
                )
                is_diel = ("DIEL" in lfn or "CORE" in lfn or "PREPREG" in lfn) or (
                    not is_cu and th_m > 1e-6
                )
                raw_stack_items.append(
                    {
                        "name": ref_nm,
                        "is_cu": is_cu,
                        "is_diel": is_diel,
                        "th_m": th_m,
                        "eps_r": er_v,
                        "tan_delta": td_v,
                    }
                )

        # IPC-2581 stackups list Top -> Bottom; reverse so Bottom ground sits at y = 0.0!
        if raw_stack_items:
            rev_items = list(reversed(raw_stack_items))
            cur_y = 0.0
            auto_layers: list[StackupLayer] = []
            auto_map: dict[str, float] = {}
            tag_i = 1
            for it in rev_items:
                if it["is_cu"]:
                    auto_map[str(it["name"])] = cur_y
                elif it["is_diel"] and float(it["th_m"]) > 1e-7:
                    th = float(it["th_m"])
                    auto_layers.append(
                        StackupLayer(
                            name=str(it["name"] or f"diel_{tag_i}"),
                            y_bot_m=cur_y,
                            y_top_m=cur_y + th,
                            eps_r=max(float(it["eps_r"]), 1.0),
                            tan_delta=max(float(it["tan_delta"]), 0.0),
                            tag=tag_i,
                        )
                    )
                    cur_y += th
                    tag_i += 1
            if not auto_layers:
                auto_layers.append(
                    StackupLayer("substrate", 0.0, 0.508e-3, eps_r=3.48, tan_delta=0.0037, tag=1)
                )
                cur_y = 0.508e-3
                if len(auto_map) == 1:
                    only_k = next(iter(auto_map))
                    auto_map[only_k] = cur_y
            air_h = max(3.0 * cur_y, 1.5e-3)
            auto_layers.append(
                StackupLayer("air_top", cur_y, cur_y + air_h, eps_r=1.0, tan_delta=0.0, tag=tag_i)
            )
        else:
            auto_layers = [
                StackupLayer("substrate", 0.0, 0.508e-3, eps_r=3.48, tan_delta=0.0037, tag=1),
                StackupLayer("air_top", 0.508e-3, 2.508e-3, eps_r=1.0, tan_delta=0.0, tag=2),
            ]
            if len(cad_copper_order) >= 2:
                auto_map = {cad_copper_order[-1]: 0.0, cad_copper_order[0]: 0.508e-3}
                for idx_m, mid_nm in enumerate(cad_copper_order[1:-1], start=1):
                    auto_map[mid_nm] = 0.508e-3 * (
                        1.0 - float(idx_m) / float(len(cad_copper_order) - 1)
                    )
            elif len(cad_copper_order) == 1:
                auto_map = {cad_copper_order[0]: 0.508e-3}
            else:
                auto_map = {"TOP": 0.508e-3, "BOT": 0.0}

        if layer_y_map is None:
            layer_y_map = auto_map
        if layers is None:
            layers = auto_layers

    assert layer_y_map is not None and layers is not None
    y_lo = min(ly.y_bot_m for ly in layers)
    sub_top_y = max(
        (ly.y_top_m for ly in layers if ly.eps_r > 1.01),
        default=layers[0].y_top_m,
    )
    default_via_y0 = float(via_y_span[0]) if via_y_span is not None else y_lo
    default_via_y1 = float(via_y_span[1]) if via_y_span is not None else sub_top_y

    raw_by_layer_net: dict[tuple[str, str], list[list[tuple[float, float]]]] = {}
    cutouts_by_layer_net: dict[tuple[str, str], list[list[tuple[float, float]]]] = {}
    keepouts_by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    vias: list[ViaCyl] = []
    lumped_elements: list[LumpedElement] = []
    trace_segments: list[TraceSegmentRef] = []
    comp_meta: dict[str, dict[str, str]] = {}
    comp_pin_pads: dict[str, dict[str, dict[str, Any]]] = {}
    connector_pads: list[dict[str, Any]] = []
    all_pads_meta: list[dict[str, Any]] = []
    xs: list[float] = []
    zs: list[float] = []
    seg_counter = 0

    def _add_ipc_poly(layer_nm: str, net_nm: str, ring: list[tuple[float, float]]) -> None:
        if len(ring) < 3:
            return
        raw_by_layer_net.setdefault((layer_nm, net_nm), []).append(ring)
        xs.extend(c[0] for c in ring)
        zs.extend(c[1] for c in ring)

    # First pass over <Step>: collect <Component> metadata & top-level <Hole> vias
    step_elems = [el for el in root.iter() if _ipc_local_tag(el.tag) == "Step"]
    active_steps = step_elems[:1] if step_elems else [root]

    for step_el in active_steps:
        for ch in step_el:
            ct = _ipc_local_tag(ch.tag)
            if ct == "Component":
                rdes = str(ch.attrib.get("refDes", ch.attrib.get("name", ""))).strip()
                if not rdes:
                    continue
                part_s = str(ch.attrib.get("part", ch.attrib.get("packageRef", "")))
                val_s = str(ch.attrib.get("value", ""))
                ly_s = str(ch.attrib.get("layerRef", ""))
                for sub in ch.iter():
                    if _ipc_local_tag(sub.tag) == "Property" and "value" in sub.attrib:
                        val_s = val_s or str(sub.attrib["value"])
                comp_meta[rdes] = {"part": part_s, "value": val_s, "layer": ly_s}
            elif ct == "Hole":
                pst = str(ch.attrib.get("platingStatus", "PLATED")).strip().upper()
                if "NON" in pst or pst == "UNPLATED":
                    continue
                hx = float(ch.attrib.get("x", 0.0)) * unit_scale
                hz = float(ch.attrib.get("y", 0.0)) * unit_scale
                hd = float(ch.attrib.get("diameter", 0.0)) * unit_scale
                if hd > 1e-9:
                    rad_h = 0.5 * hd
                    vias.append(
                        ViaCyl(
                            name=str(ch.attrib.get("name", f"via_{len(vias)}")),
                            x_m=hx,
                            z_m=hz,
                            y_bot_m=default_via_y0,
                            y_top_m=default_via_y1,
                            radius_m=rad_h,
                            n_sides=16,
                            net=str(ch.attrib.get("net", "")),
                        )
                    )
                    xs.extend([hx - rad_h, hx + rad_h])
                    zs.extend([hz - rad_h, hz + rad_h])

        # Second pass: <LayerFeature layerRef="..."> -> <Set net="...">
        for lf in step_el.iter():
            if _ipc_local_tag(lf.tag) != "LayerFeature":
                continue
            layer_nm = str(lf.attrib.get("layerRef", ""))
            if layer_nm not in layer_y_map:
                continue
            ym_lf = float(layer_y_map[layer_nm])
            for set_el in lf:
                if _ipc_local_tag(set_el.tag) != "Set":
                    continue
                net_nm = str(set_el.attrib.get("net", ""))
                if net_nm.upper() in ("N/C", "NC", "NONE", "NO_NET"):
                    net_nm = ""
                for feat_parent in [set_el] + [
                    s for s in set_el if _ipc_local_tag(s.tag) == "Features"
                ]:
                    for feat in feat_parent:
                        ft = _ipc_local_tag(feat.tag)
                        if ft == "Features":
                            continue
                        if ft == "Line":
                            sx = float(feat.attrib.get("startX", 0.0)) * unit_scale
                            sz = float(feat.attrib.get("startY", 0.0)) * unit_scale
                            ex = float(feat.attrib.get("endX", 0.0)) * unit_scale
                            ez = float(feat.attrib.get("endY", 0.0)) * unit_scale
                            lw = float(feat.attrib.get("lineWidth", 0.0)) * unit_scale
                            for sub in feat:
                                st = _ipc_local_tag(sub.tag)
                                if st == "LineDesc" and "lineWidth" in sub.attrib:
                                    lw = float(sub.attrib["lineWidth"]) * unit_scale
                                elif st == "LineDescRef" and "id" in sub.attrib:
                                    lw = line_widths.get(str(sub.attrib["id"]), lw)
                            if lw <= 1e-9:
                                lw = 0.2e-3
                            trace_segments.append(
                                TraceSegmentRef(
                                    seg_id=f"ipc_seg_{seg_counter}_{layer_nm}",
                                    index_in_file=seg_counter,
                                    start_mm=(sx * 1e3, sz * 1e3),
                                    end_mm=(ex * 1e3, ez * 1e3),
                                    width_mm=lw * 1e3,
                                    layer_name=layer_nm,
                                    net=net_nm,
                                    local_start_xz_m=(sx, sz),
                                    local_end_xz_m=(ex, ez),
                                )
                            )
                            seg_counter += 1
                            _add_ipc_poly(
                                layer_nm,
                                net_nm,
                                _build_round_cap_segment_poly(sx, sz, ex, ez, lw, n_cap=5),
                            )
                        elif ft == "Arc":
                            sx = float(feat.attrib.get("startX", 0.0)) * unit_scale
                            sz = float(feat.attrib.get("startY", 0.0)) * unit_scale
                            ex = float(feat.attrib.get("endX", 0.0)) * unit_scale
                            ez = float(feat.attrib.get("endY", 0.0)) * unit_scale
                            cx = float(feat.attrib.get("centerX", 0.0)) * unit_scale
                            cz = float(feat.attrib.get("centerY", 0.0)) * unit_scale
                            cw = str(feat.attrib.get("clockwise", "false")).lower() in (
                                "true",
                                "1",
                            )
                            lw = float(feat.attrib.get("lineWidth", 0.0)) * unit_scale
                            for sub in feat:
                                st = _ipc_local_tag(sub.tag)
                                if st == "LineDesc" and "lineWidth" in sub.attrib:
                                    lw = float(sub.attrib["lineWidth"]) * unit_scale
                                elif st == "LineDescRef" and "id" in sub.attrib:
                                    lw = line_widths.get(str(sub.attrib["id"]), lw)
                            if lw <= 1e-9:
                                lw = 0.2e-3
                            rad_a = math.hypot(sx - cx, sz - cz)
                            if rad_a > 1e-12:
                                a0 = math.atan2(sz - cz, sx - cx)
                                a1 = math.atan2(ez - cz, ex - cx)
                                da = a1 - a0
                                if cw and da >= -1e-9:
                                    da -= 2.0 * math.pi
                                elif (not cw) and da <= 1e-9:
                                    da += 2.0 * math.pi
                                am = a0 + 0.5 * da
                                pm = (cx + rad_a * math.cos(am), cz + rad_a * math.sin(am))
                                arc_pts = _discretize_3pt_arc((sx, sz), pm, (ex, ez))
                                for ai in range(len(arc_pts) - 1):
                                    _add_ipc_poly(
                                        layer_nm,
                                        net_nm,
                                        _build_round_cap_segment_poly(
                                            arc_pts[ai][0],
                                            arc_pts[ai][1],
                                            arc_pts[ai + 1][0],
                                            arc_pts[ai + 1][1],
                                            lw,
                                            n_cap=4,
                                        ),
                                    )
                        elif ft == "Pad":
                            px = float(feat.attrib.get("x", 0.0)) * unit_scale
                            pz = float(feat.attrib.get("y", 0.0)) * unit_scale
                            rot = float(feat.attrib.get("rotation", 0.0))
                            local_ring: list[tuple[float, float]] = []
                            pin_comp = ""
                            pin_num = ""
                            for sub in feat:
                                st = _ipc_local_tag(sub.tag)
                                if st == "Location":
                                    px = float(sub.attrib.get("x", px / unit_scale)) * unit_scale
                                    pz = float(sub.attrib.get("y", pz / unit_scale)) * unit_scale
                                elif st == "Xform" and "rotation" in sub.attrib:
                                    rot = float(sub.attrib["rotation"])
                                elif st == "StandardPrimitiveRef" and "id" in sub.attrib:
                                    local_ring = list(std_prims.get(str(sub.attrib["id"]), ()))
                                elif st == "PinRef":
                                    pin_comp = str(sub.attrib.get("componentRef", "")).strip()
                                    pin_num = str(sub.attrib.get("pin", "")).strip()
                                else:
                                    cand_p = _ipc_parse_standard_primitive(sub, unit_scale)
                                    if len(cand_p) >= 3:
                                        local_ring = cand_p
                            if not local_ring:
                                local_ring = [
                                    (-0.25e-3, -0.25e-3),
                                    (0.25e-3, -0.25e-3),
                                    (0.25e-3, 0.25e-3),
                                    (-0.25e-3, 0.25e-3),
                                ]
                            ptf = _make_affine(px, pz, angle_deg=rot)
                            glob_ring = _apply_affine_pts(ptf, local_ring)
                            _add_ipc_poly(layer_nm, net_nm, list(glob_ring))
                            rxs = [pt[0] for pt in glob_ring]
                            rzs = [pt[1] for pt in glob_ring]
                            p_rec: dict[str, Any] = {
                                "refdes": pin_comp,
                                "fp_lib": comp_meta.get(pin_comp, {}).get("part", ""),
                                "fp_val": comp_meta.get(pin_comp, {}).get("value", ""),
                                "pad_num": pin_num or str(len(all_pads_meta) + 1),
                                "net": net_nm,
                                "xz": (px, pz),
                                "size": (max(rxs) - min(rxs), max(rzs) - min(rzs)),
                                "layer": layer_nm,
                                "y_m": ym_lf,
                            }
                            all_pads_meta.append(p_rec)
                            if pin_comp:
                                comp_pin_pads.setdefault(pin_comp, {}).setdefault(
                                    p_rec["pad_num"], p_rec
                                )
                        elif ft in ("Contour", "Polygon"):
                            outer_p: list[tuple[float, float]] = []
                            if ft == "Polygon":
                                outer_p = _ipc_parse_polygon_elem(feat, unit_scale)
                            else:
                                for sub in feat:
                                    st = _ipc_local_tag(sub.tag)
                                    if st == "Polygon":
                                        outer_p = _ipc_parse_polygon_elem(sub, unit_scale)
                                    elif st == "Cutout":
                                        co_p = _ipc_parse_polygon_elem(sub, unit_scale)
                                        if not co_p:
                                            for csub in sub:
                                                if _ipc_local_tag(csub.tag) == "Polygon":
                                                    co_p = _ipc_parse_polygon_elem(
                                                        csub, unit_scale
                                                    )
                                                    break
                                        if len(co_p) >= 3:
                                            cutouts_by_layer_net.setdefault(
                                                (layer_nm, net_nm), []
                                            ).append(co_p)
                            if len(outer_p) >= 3:
                                _add_ipc_poly(layer_nm, net_nm, outer_p)
                        elif ft == "Hole":
                            pst = str(feat.attrib.get("platingStatus", "PLATED")).strip().upper()
                            if "NON" not in pst and pst != "UNPLATED":
                                hx = float(feat.attrib.get("x", 0.0)) * unit_scale
                                hz = float(feat.attrib.get("y", 0.0)) * unit_scale
                                hd = float(feat.attrib.get("diameter", 0.0)) * unit_scale
                                if hd > 1e-9:
                                    rad_h = 0.5 * hd
                                    vias.append(
                                        ViaCyl(
                                            name=f"via_{len(vias)}",
                                            x_m=hx,
                                            z_m=hz,
                                            y_bot_m=default_via_y0,
                                            y_top_m=default_via_y1,
                                            radius_m=rad_h,
                                            n_sides=16,
                                            net=net_nm,
                                        )
                                    )
                                    xs.extend([hx - rad_h, hx + rad_h])
                                    zs.extend([hz - rad_h, hz + rad_h])

    # Classify components -> 2-terminal R/L/C LumpedElements, N-port component_pads, RF connectors
    component_pads_ipc: dict[str, list[dict[str, Any]]] = {}
    for rdes, pin_map in comp_pin_pads.items():
        cinfo = comp_meta.get(rdes, {})
        ordered_p = sorted(
            pin_map.values(),
            key=lambda p: (
                0 if str(p["pad_num"]).isdigit() else 1,
                int(p["pad_num"]) if str(p["pad_num"]).isdigit() else 0,
                str(p["pad_num"]),
            ),
        )
        if len(ordered_p) >= 2:
            component_pads_ipc[rdes] = ordered_p
        if len(ordered_p) == 2:
            val_str = cinfo.get("value") or cinfo.get("part") or ""
            parsed_rlc = _parse_kicad_smd_value(rdes, val_str)
            if parsed_rlc is not None:
                kd_rlc, val_si = parsed_rlc
                lumped_elements.append(
                    LumpedElement(
                        name=rdes,
                        kind=kd_rlc,
                        value_si=val_si,
                        pad1_xz_m=ordered_p[0]["xz"],
                        pad2_xz_m=ordered_p[1]["xz"],
                        y_m=float(ordered_p[0]["y_m"]),
                        net1=str(ordered_p[0]["net"]),
                        net2=str(ordered_p[1]["net"]),
                        width_m=float(max(min(ordered_p[0]["size"]), 0.2e-3)),
                        layer_name=str(ordered_p[0]["layer"]),
                    )
                )
        ref_u = rdes.upper()
        lib_u = (cinfo.get("part", "") + " " + cinfo.get("value", "")).upper()
        if ref_u.startswith(("J", "P", "SMA", "ANT", "CON", "RF")) or any(
            k in lib_u for k in ("SMA", "U.FL", "UFL", "COAX", "BNC", "SMP", "EDGE")
        ):
            connector_pads.extend(ordered_p)

    mx = max(float(margin_x_m), 0.0)
    x_off = (min(xs) - mx) if xs else 0.0
    z_off = min(zs) if zs else 0.0
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = (max(zs) - z_off) if zs else 0.01

    def _shift_ipc(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(vx - x_off, vz - z_off) for vx, vz in ring]

    for vv in vias:
        vv.x_m -= x_off
        vv.z_m -= z_off
    for le in lumped_elements:
        le.pad1_xz_m = (le.pad1_xz_m[0] - x_off, le.pad1_xz_m[1] - z_off)
        le.pad2_xz_m = (le.pad2_xz_m[0] - x_off, le.pad2_xz_m[1] - z_off)
    for ts in trace_segments:
        ts.local_start_xz_m = (ts.local_start_xz_m[0] - x_off, ts.local_start_xz_m[1] - z_off)
        ts.local_end_xz_m = (ts.local_end_xz_m[0] - x_off, ts.local_end_xz_m[1] - z_off)
    for pr in all_pads_meta:
        pr["xz"] = (pr["xz"][0] - x_off, pr["xz"][1] - z_off)

    from rfauto_helm import _helm_core

    clean_fn = getattr(_helm_core, "clean_layout_polygons_rs", None)
    eff_clear = max(float(via_clearance_m), 50.0e-6)
    trace_polys: list[TracePoly] = []
    antipads: list[CircularAntipad] = []
    seen_antipads: set[tuple[int, int, int]] = set()

    for (layer_nm, net_nm), raw_rings in raw_by_layer_net.items():
        ym = float(layer_y_map[layer_nm])
        shifted_subjs = [_shift_ipc(r) for r in raw_rings if len(r) >= 3]
        if not shifted_subjs:
            continue
        clips: list[list[tuple[float, float]]] = [
            _shift_ipc(ko_r) for ko_r in keepouts_by_layer.get(layer_nm, ())
        ] + [_shift_ipc(co_r) for co_r in cutouts_by_layer_net.get((layer_nm, net_nm), ())]

        lx0 = min(p[0] for r in shifted_subjs for p in r)
        lx1 = max(p[0] for r in shifted_subjs for p in r)
        lz0 = min(p[1] for r in shifted_subjs for p in r)
        lz1 = max(p[1] for r in shifted_subjs for p in r)
        for vv in vias:
            if not (vv.y_bot_m - 1e-9 <= ym <= vv.y_top_m + 1e-9):
                continue
            if net_nm and vv.net and vv.net == net_nm:
                continue
            if not (net_nm or vv.net):
                continue
            r_ap = vv.radius_m + eff_clear
            if (
                vv.x_m + r_ap < lx0
                or vv.x_m - r_ap > lx1
                or vv.z_m + r_ap < lz0
                or vv.z_m - r_ap > lz1
            ):
                continue
            clips.append(
                [
                    (
                        vv.x_m + r_ap * math.cos(2.0 * math.pi * k / 12.0),
                        vv.z_m + r_ap * math.sin(2.0 * math.pi * k / 12.0),
                    )
                    for k in range(12)
                ]
            )
            ap_key = (int(round(vv.x_m * 1e6)), int(round(vv.z_m * 1e6)), int(round(ym * 1e6)))
            if ap_key not in seen_antipads:
                seen_antipads.add(ap_key)
                antipads.append(
                    CircularAntipad(
                        name=f"antipad_{vv.name}_{layer_nm}",
                        x_m=vv.x_m,
                        z_m=vv.z_m,
                        y_m=ym,
                        radius_m=r_ap,
                        n_sides=12,
                    )
                )

        if clean_boolean and clean_fn is not None:
            subj_arg = [[[float(p[0]), float(p[1])] for p in r] for r in shifted_subjs]
            clip_arg = (
                [[[float(p[0]), float(p[1])] for p in r] for r in clips] if clips else None
            )
            cleaned_shapes = clean_fn(
                subj_arg, clip_arg, 1.0e-9, 1.0e-12, float(simplify_tol_m)
            )
            for idx_s, sh in enumerate(cleaned_shapes):
                o_pts = sh["outer"].tolist()
                if len(o_pts) < 3:
                    continue
                h_list = [
                    [(float(pt[0]), float(pt[1])) for pt in h.tolist()]
                    for h in sh["holes"]
                    if len(h.tolist()) >= 3
                ]
                trace_polys.append(
                    TracePoly(
                        name=f"clean_{layer_nm}_{net_nm or 'unnet'}_{idx_s}",
                        vertices_xz_m=[(float(pt[0]), float(pt[1])) for pt in o_pts],
                        y_m=ym,
                        cutouts_xz_m=h_list,
                        net=net_nm,
                        layer_name=layer_nm,
                    )
                )
        else:
            for idx_s, r in enumerate(shifted_subjs):
                trace_polys.append(
                    TracePoly(
                        name=f"raw_{layer_nm}_{net_nm or 'unnet'}_{idx_s}",
                        vertices_xz_m=r,
                        y_m=ym,
                        net=net_nm,
                        layer_name=layer_nm,
                    )
                )

    def _ipc_poly_area(pts_r: list[tuple[float, float]]) -> float:
        s = 0.0
        n_r = len(pts_r)
        for i_r in range(n_r):
            xa, za = pts_r[i_r]
            xb, zb = pts_r[(i_r + 1) % n_r]
            s += xa * zb - xb * za
        return 0.5 * abs(s)

    net_areas: dict[str, float] = {}
    for tp in trace_polys:
        if tp.net:
            net_areas[tp.net] = net_areas.get(tp.net, 0.0) + _ipc_poly_area(tp.vertices_xz_m)
    gnd_nets = {nm for nm in net_areas if _is_gnd_net_name(nm)}
    if not gnd_nets and net_areas:
        gnd_nets = {max(net_areas, key=lambda k: net_areas[k])}
    primary_gnd = sorted(gnd_nets)[0] if gnd_nets else "GND"
    gnd_pad_coords = [p["xz"] for p in all_pads_meta if p["net"] in gnd_nets]

    def _ipc_nearest_gnd(sig_xz: tuple[float, float]) -> tuple[float, float]:
        if gnd_pad_coords:
            return min(
                gnd_pad_coords,
                key=lambda g: (g[0] - sig_xz[0]) ** 2 + (g[1] - sig_xz[1]) ** 2,
            )
        return (sig_xz[0], max(0.0, sig_xz[1] - 0.5e-3))

    ports: list[AutoPortSpec] = []
    used_conn: set[tuple[str, str]] = set()
    by_conn: dict[str, list[dict[str, Any]]] = {}
    for cp in connector_pads:
        by_conn.setdefault(str(cp["refdes"] or f"conn_{len(by_conn)}"), []).append(cp)

    for cname, cpads in sorted(by_conn.items()):
        sig_c = [p for p in cpads if p["net"] and p["net"] not in gnd_nets]
        gnd_c = [p for p in cpads if p["net"] in gnd_nets]
        if not sig_c:
            sig_c = [p for p in cpads if p["net"] not in gnd_nets][:1]
        for sp in sig_c:
            key_c = (cname, str(sp["net"]))
            if key_c in used_conn:
                continue
            used_conn.add(key_c)
            s_xz = sp["xz"]
            if gnd_c:
                g_pad = min(
                    gnd_c, key=lambda g: (g["xz"][0] - s_xz[0]) ** 2 + (g["xz"][1] - s_xz[1]) ** 2
                )
                g_xz = g_pad["xz"]
                g_net = str(g_pad["net"] or primary_gnd)
            else:
                g_xz = _ipc_nearest_gnd(s_xz)
                g_net = primary_gnd
            ports.append(
                AutoPortSpec(
                    port_id=len(ports) + 1,
                    name=f"P{len(ports) + 1}_{cname}",
                    signal_net=str(sp["net"] or f"SIG_{cname}"),
                    ref_gnd_net=g_net,
                    signal_xz_m=s_xz,
                    ref_gnd_xz_m=g_xz,
                    y_m=float(sp["y_m"]),
                    z0_ohm=50.0,
                    source="auto_connector",
                    layer_name=str(sp["layer"]),
                )
            )

    if not ports:
        sig_polys = [tp for tp in trace_polys if tp.net not in gnd_nets] or trace_polys
        if sig_polys:
            best_sig = max(sig_polys, key=lambda tp: _ipc_poly_area(tp.vertices_xz_m))
            v_min_z = min(best_sig.vertices_xz_m, key=lambda p: p[1])
            v_max_z = max(best_sig.vertices_xz_m, key=lambda p: p[1])
            ports.append(
                AutoPortSpec(
                    port_id=1,
                    name="P1_auto_launch",
                    signal_net=best_sig.net or "SIG",
                    ref_gnd_net=primary_gnd,
                    signal_xz_m=v_min_z,
                    ref_gnd_xz_m=_ipc_nearest_gnd(v_min_z),
                    y_m=float(best_sig.y_m),
                    z0_ohm=50.0,
                    source="auto_edge_launch",
                    layer_name=best_sig.layer_name,
                )
            )
            if math.hypot(v_max_z[0] - v_min_z[0], v_max_z[1] - v_min_z[1]) > 1e-4:
                ports.append(
                    AutoPortSpec(
                        port_id=2,
                        name="P2_auto_launch",
                        signal_net=best_sig.net or "SIG",
                        ref_gnd_net=primary_gnd,
                        signal_xz_m=v_max_z,
                        ref_gnd_xz_m=_ipc_nearest_gnd(v_max_z),
                        y_m=float(best_sig.y_m),
                        z0_ohm=50.0,
                        source="auto_edge_launch",
                        layer_name=best_sig.layer_name,
                    )
                )

    return LayoutDesignIR(
        name=name,
        x_span_m=max(x_span, 1e-6),
        z_span_m=max(z_span, 1e-6),
        layers=list(layers),
        traces=[],
        vias=vias,
        trace_polys=trace_polys,
        antipads=antipads,
        keepouts=[],
        lumped_elements=lumped_elements,
        ports=ports,
        trace_segments=trace_segments,
        component_pads={
            rk: [
                {
                    "pad_num": str(p["pad_num"]),
                    "xz": (float(p["xz"][0]), float(p["xz"][1])),
                    "y_m": float(p["y_m"]),
                    "net": str(p["net"]),
                    "layer": str(p["layer"]),
                }
                for p in plist
            ]
            for rk, plist in component_pads_ipc.items()
        },
    )


def apply_kicad_layout_patch(
    src_pcb: str | Path,
    patch: Mapping[str, Any] | str | Path,
    dst_pcb: str | Path,
) -> dict[str, Any]:
    """Apply a structured DRC-bounded edge-sensitivity patch onto a COPY of a `.kicad_pcb`.

    Never mutates `src_pcb`. Updates matching `(segment ...)` blocks `(width ...)`, `(start ...)`,
    and `(end ...)` cleanly in-place inside the output text, then verifies S-expression syntax
    validity via :func:`parse_kicad_sexpr`.
    """
    import json
    import re

    src_path = Path(src_pcb).resolve()
    dst_path = Path(dst_pcb).resolve()
    if src_path == dst_path:
        raise ValueError("apply_kicad_layout_patch refuses to overwrite src_pcb in-place")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source KiCad PCB not found: {src_path}")

    if isinstance(patch, (str, Path)):
        patch_obj = json.loads(Path(patch).read_text(encoding="utf-8"))
    else:
        patch_obj = dict(patch)
    edits_list = list(patch_obj.get("segment_patches", []))
    by_idx: dict[int, Mapping[str, Any]] = {
        int(e["index_in_file"]): e for e in edits_list if "index_in_file" in e
    }
    min_w_mm = float(patch_obj.get("min_trace_width_mm", 0.1))

    text = src_path.read_text(encoding="utf-8", errors="replace")
    # Locate top-level `(segment ...)` spans with exact parenthesis balance
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2 and text.startswith("(segment", i):
                end_tok = i + 8
                if end_tok < n and text[end_tok] in " \t\r\n(":
                    start_pos = i
                    d_loc = 1
                    j = i + 1
                    in_s2 = False
                    while j < n and d_loc > 0:
                        c2 = text[j]
                        if in_s2:
                            if c2 == "\\" and j + 1 < n:
                                j += 2
                                continue
                            if c2 == '"':
                                in_s2 = False
                            j += 1
                            continue
                        if c2 == '"':
                            in_s2 = True
                        elif c2 == "(":
                            d_loc += 1
                        elif c2 == ")":
                            d_loc -= 1
                        j += 1
                    spans.append((start_pos, j))
                    depth -= 1
                    i = j
                    continue
        elif ch == ")":
            depth = max(0, depth - 1)
        i += 1

    # Rewrite patched spans from right to left so character offsets remain exact
    out_text = text
    n_applied = 0
    applied_ids: list[str] = []
    for seg_idx in sorted(by_idx.keys(), reverse=True):
        if not (0 <= seg_idx < len(spans)):
            continue
        ep = by_idx[seg_idx]
        s0, s1 = spans[seg_idx]
        blk = out_text[s0:s1]
        changed = False

        if ep.get("new_width_mm") is not None:
            new_w = max(float(ep["new_width_mm"]), min_w_mm)
            blk_new, cnt = re.subn(
                r"\(width\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\)",
                f"(width {new_w:.6f})",
                blk,
                count=1,
            )
            if cnt > 0:
                blk = blk_new
                changed = True
        if ep.get("new_start_mm") is not None:
            nx0, nz0 = float(ep["new_start_mm"][0]), float(ep["new_start_mm"][1])
            blk_new, cnt = re.subn(
                r"\(start\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\)",
                f"(start {nx0:.6f} {nz0:.6f})",
                blk,
                count=1,
            )
            if cnt > 0:
                blk = blk_new
                changed = True
        if ep.get("new_end_mm") is not None:
            nx1, nz1 = float(ep["new_end_mm"][0]), float(ep["new_end_mm"][1])
            blk_new, cnt = re.subn(
                r"\(end\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\)",
                f"(end {nx1:.6f} {nz1:.6f})",
                blk,
                count=1,
            )
            if cnt > 0:
                blk = blk_new
                changed = True

        if changed:
            out_text = out_text[:s0] + blk + out_text[s1:]
            n_applied += 1
            applied_ids.append(str(ep.get("seg_id", f"seg_{seg_idx}")))

    # Strict validation: verify patched file still parses cleanly as KiCad S-expression!
    parse_kicad_sexpr(out_text)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(out_text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    return {
        "ok": True,
        "src_pcb": str(src_path),
        "dst_pcb": str(dst_path),
        "n_segments_in_file": len(spans),
        "n_patches_requested": len(by_idx),
        "n_patches_applied": n_applied,
        "applied_seg_ids": sorted(applied_ids),
    }


__all__ = [
    "apply_kicad_layout_patch",
    "import_gdsii_to_layout_ir",
    "import_ipc2581_to_layout_ir",
    "import_kicad_pcb_to_layout_ir",
    "import_oasis_to_layout_ir",
    "parse_kicad_sexpr",
    "write_gdsii_hierarchical",
    "write_gdsii_polygons",
    "write_gdsii_rectangles",
    "write_oasis_subset",
]
