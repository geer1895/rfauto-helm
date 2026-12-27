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

import ast
import json
import math
import re
import struct
import zipfile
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
from rfauto_helm.io.text_io import decode_text_bytes, read_text_bom_safe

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
        source_meta={
            "format": "gdsii" if prefix == "gds" else str(prefix),
            "x_offset_m": float(x_off),
            "z_offset_m": float(z_off),
            "margin_x_m": float(mx),
        },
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


# SEMI P39 / ISO/IEC 25434 §7.4 8-direction table: E, N, W, S, NE, NW, SW, SE
_OASIS_DIR8: tuple[tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
)


def _write_oasis_gdelta(dx: int, dy: int) -> bytes:
    """Encode a single `(dx, dy)` step as ISO/IEC 25434 §7.4 `g-delta` (Form 1 or Form 2)."""
    ix, iy = int(dx), int(dy)
    if iy == 0:
        dir3, mag = (0, ix) if ix >= 0 else (2, -ix)
        return _write_oasis_uint((mag << 4) | (dir3 << 1))
    if ix == 0:
        dir3, mag = (1, iy) if iy > 0 else (3, -iy)
        return _write_oasis_uint((mag << 4) | (dir3 << 1))
    if abs(ix) == abs(iy):
        mag = abs(ix)
        if ix > 0 and iy > 0:
            dir3 = 4
        elif ix < 0 and iy > 0:
            dir3 = 5
        elif ix < 0 and iy < 0:
            dir3 = 6
        else:
            dir3 = 7
        return _write_oasis_uint((mag << 4) | (dir3 << 1))
    # Form 2 (`bit 0 = 1`): first uint packs `(|dx| << 2) | (sign_x << 1) | 1`, second is sint(dy)
    u1 = (abs(ix) << 2) | (0x02 if ix < 0 else 0x00) | 0x01
    return _write_oasis_uint(u1) + _write_oasis_sint(iy)


def _write_oasis_point_list(deltas: Sequence[tuple[int, int]]) -> bytes:
    # Type 4: ISO/IEC 25434 §7.6 `g-delta` point-list
    out = bytearray([4])
    out.extend(_write_oasis_uint(len(deltas)))
    for dx, dy in deltas:
        out.extend(_write_oasis_gdelta(dx, dy))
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

    def read_gdelta(self) -> tuple[int, int]:
        """Decode an ISO/IEC 25434 §7.4 `g-delta` displacement `(dx, dy)`."""
        u = self.read_uint()
        if (u & 1) == 0:
            dir3 = (u >> 1) & 0x07
            mag = u >> 4
            ux, uy = _OASIS_DIR8[dir3]
            return ux * mag, uy * mag
        mag_x = u >> 2
        dx = -mag_x if (u & 2) else mag_x
        dy = self.read_sint()
        return dx, dy

    def read_point_list(self) -> list[tuple[int, int]]:
        ptype = self.read_u8()
        count = self.read_uint()
        pts: list[tuple[int, int]] = [(0, 0)]
        cx, cy = 0, 0
        if ptype == 0:  # 1-delta Manhattan horizontal-first
            for i in range(count):
                d = self.read_sint()
                if i % 2 == 0:
                    cx += d
                else:
                    cy += d
                pts.append((cx, cy))
        elif ptype == 1:  # 1-delta Manhattan vertical-first
            for i in range(count):
                d = self.read_sint()
                if i % 2 == 0:
                    cy += d
                else:
                    cx += d
                pts.append((cx, cy))
        elif ptype == 2:  # 2-delta 4-direction Manhattan
            for _ in range(count):
                u = self.read_uint()
                ux, uy = _OASIS_DIR8[u & 0x03]
                mag = u >> 2
                cx += ux * mag
                cy += uy * mag
                pts.append((cx, cy))
        elif ptype == 3:  # 3-delta 8-direction octilinear
            for _ in range(count):
                u = self.read_uint()
                ux, uy = _OASIS_DIR8[u & 0x07]
                mag = u >> 3
                cx += ux * mag
                cy += uy * mag
                pts.append((cx, cy))
        elif ptype == 4:  # ISO/IEC 25434 g-delta first-difference
            for _ in range(count):
                dx, dy = self.read_gdelta()
                cx += dx
                cy += dy
                pts.append((cx, cy))
        elif ptype == 5:  # ISO/IEC 25434 g-delta second-difference (double-delta)
            vx, vy = 0, 0
            for _ in range(count):
                ddx, ddy = self.read_gdelta()
                vx += ddx
                vy += ddy
                cx += vx
                cy += vy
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
    xy_relative = False

    def _reset_modal() -> None:
        nonlocal m_layer, m_x, m_y, m_w, m_h, m_hw, m_pts, m_place_cell, m_place_x, m_place_y
        nonlocal xy_relative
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
        xy_relative = False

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
        elif rec_id == 15:  # XYABSOLUTE
            xy_relative = False
        elif rec_id == 16:  # XYRELATIVE
            xy_relative = True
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
                sx = rd.read_sint()
                m_x = (m_x + sx) if xy_relative else sx
            if info & 0x08:
                sy = rd.read_sint()
                m_y = (m_y + sy) if xy_relative else sy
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
                sx = rd.read_sint()
                m_x = (m_x + sx) if xy_relative else sx
            if info & 0x08:
                sy = rd.read_sint()
                m_y = (m_y + sy) if xy_relative else sy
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
                sx = rd.read_sint()
                m_x = (m_x + sx) if xy_relative else sx
            if info & 0x08:
                sy = rd.read_sint()
                m_y = (m_y + sy) if xy_relative else sy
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
                    spx = rd.read_sint()
                    m_place_x = (m_place_x + spx) if xy_relative else spx
                if info & 0x10:
                    spy = rd.read_sint()
                    m_place_y = (m_place_y + spy) if xy_relative else spy
                reps = rd.read_repetition() if (info & 0x08) else [(0, 0)]
            else:
                if info & 0x04:
                    mag = rd.read_real()
                if info & 0x02:
                    angle_deg = rd.read_real()
                refl = bool(info & 0x01)
                if info & 0x20:
                    spx = rd.read_sint()
                    m_place_x = (m_place_x + spx) if xy_relative else spx
                if info & 0x10:
                    spy = rd.read_sint()
                    m_place_y = (m_place_y + spy) if xy_relative else spy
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
    text = read_text_bom_safe(pcb_path)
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

    use_clean_boolean = True if clean_boolean is None else bool(clean_boolean)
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
            cap_poly = _build_round_cap_segment_poly(x0, z0, x1, z1, width, n_cap=5)
            _add_poly(layer_nm, net_nm, cap_poly)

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
                        _add_poly(layer_nm, net_nm, ring_a)
            else:
                for seg_i in range(len(arc_pts) - 1):
                    a_p, b_p = arc_pts[seg_i], arc_pts[seg_i + 1]
                    r_seg = _build_round_cap_segment_poly(
                        a_p[0], a_p[1], b_p[0], b_p[1], width, n_cap=4
                    )
                    _add_poly(layer_nm, net_nm, r_seg)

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
                        _add_poly(lm, pad_net, list(glob_ring))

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
            cleaned_shapes = list(
                clean_fn(subj_arg, clip_arg, 1.0e-9, 1.0e-12, float(simplify_tol_m))
            )
            if len(cleaned_shapes) > 1:
                raw_centroids = [
                    (
                        sum(p[0] for p in r) / float(len(r)),
                        sum(p[1] for p in r) / float(len(r)),
                    )
                    for r in shifted_subjs
                ]

                def _first_src_order(
                    sh_item: Mapping[str, Any],
                    c_list: list[tuple[float, float]] = raw_centroids,
                ) -> int:
                    o_l = [(float(pt[0]), float(pt[1])) for pt in sh_item["outer"].tolist()]
                    if len(o_l) < 3:
                        return len(c_list)
                    for r_idx, (rcx, rcz) in enumerate(c_list):
                        if _point_in_ring_2d(rcx, rcz, o_l):
                            return r_idx
                    return len(c_list)

                cleaned_shapes.sort(key=_first_src_order)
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
        source_meta={
            "format": "kicad_pcb",
            "x_offset_m": float(x_off),
            "z_offset_m": float(z_off),
            "margin_x_m": float(mx),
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
    xml_text = read_text_bom_safe(xp, errors="replace")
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
            cleaned_shapes = list(
                clean_fn(subj_arg, clip_arg, 1.0e-9, 1.0e-12, float(simplify_tol_m))
            )
            if len(cleaned_shapes) > 1:
                raw_centroids = [
                    (
                        sum(p[0] for p in r) / float(len(r)),
                        sum(p[1] for p in r) / float(len(r)),
                    )
                    for r in shifted_subjs
                ]

                def _first_src_order(
                    sh_item: Mapping[str, Any],
                    c_list: list[tuple[float, float]] = raw_centroids,
                ) -> int:
                    o_l = [(float(pt[0]), float(pt[1])) for pt in sh_item["outer"].tolist()]
                    if len(o_l) < 3:
                        return len(c_list)
                    for r_idx, (rcx, rcz) in enumerate(c_list):
                        if _point_in_ring_2d(rcx, rcz, o_l):
                            return r_idx
                    return len(c_list)

                cleaned_shapes.sort(key=_first_src_order)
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
        source_meta={
            "format": "ipc2581",
            "x_offset_m": float(x_off),
            "z_offset_m": float(z_off),
            "margin_x_m": float(mx),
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
    src_path = Path(src_pcb).resolve()
    dst_path = Path(dst_pcb).resolve()
    if src_path == dst_path:
        raise ValueError("apply_kicad_layout_patch refuses to overwrite src_pcb in-place")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source KiCad PCB not found: {src_path}")

    if isinstance(patch, (str, Path)):
        patch_obj = json.loads(read_text_bom_safe(patch))
    else:
        patch_obj = dict(patch)
    edits_list = list(patch_obj.get("segment_patches", []))
    by_idx: dict[int, Mapping[str, Any]] = {
        int(e["index_in_file"]): e for e in edits_list if "index_in_file" in e
    }
    min_w_mm = float(patch_obj.get("min_trace_width_mm", 0.1))

    text = read_text_bom_safe(src_path, errors="replace")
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


# ---------------------------------------------------------------------------
# Clean-Room Gerber RS-274X / X2, Excellon Drill, ASCII DXF & CAM Equivalence
# ---------------------------------------------------------------------------

_GERBER_COORD_RE = re.compile(r"([XYIJ])([+-]?\d*\.?\d+)")
_GERBER_DCODE_RE = re.compile(r"D0*([1-9]\d*|0)")
_GERBER_GCODE_RE = re.compile(r"G0*(\d+)")
_GERBER_VAR_RE = re.compile(r"\$(\d+)")
_GERBER_MUL_X_RE = re.compile(r"(?<=[\d\.\)])\s*[xX]\s*(?=[\d\.\(\-+])")

_GERBER_COPPER_EXTS = {
    ".gbr",
    ".gtl",
    ".gbl",
    ".g1",
    ".g2",
    ".g3",
    ".g4",
    ".g5",
    ".g6",
    ".g7",
    ".g8",
    ".gp1",
    ".gp2",
    ".gp3",
    ".gp4",
    ".pho",
    ".art",
}
_GERBER_NON_COPPER_EXTS = {
    ".gts",
    ".gbs",
    ".gto",
    ".gbo",
    ".gtp",
    ".gbp",
    ".gm1",
    ".gml",
    ".gko",
    ".gd1",
    ".gg1",
}
_EXCELLON_EXTS = {".drl", ".xln", ".exc", ".ncd"}


def _eval_gerber_macro_expr(expr: str, params: Mapping[int, float]) -> float:
    """Evaluate a Gerber `%AM` arithmetic expression safely via `ast` (zero `eval()`)."""
    s = expr.strip()
    if not s:
        return 0.0

    def _sub_var(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return repr(float(params.get(idx, 0.0)))

    s = _GERBER_VAR_RE.sub(_sub_var, s)
    s = _GERBER_MUL_X_RE.sub("*", s)
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Gerber aperture macro expression {expr!r}") from exc

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            v = _walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            lv = _walk(node.left)
            rv = _walk(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return lv / rv if abs(rv) > 1e-30 else 0.0
        raise ValueError(f"Disallowed AST node in Gerber macro expression: {type(node).__name__}")

    return _walk(tree)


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


def _convex_hull_2d(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Monotone-chain CCW 2D convex hull for rectangular-aperture linear stroke Minkowski sum."""
    uniq = sorted({(round(float(x), 12), round(float(z), 12)) for x, z in pts})
    if len(uniq) <= 2:
        return list(uniq)

    def _cross(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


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


def _obround_stadium_local(w_m: float, h_m: float, n_cap: int = 8) -> list[tuple[float, float]]:
    if abs(w_m - h_m) <= 1e-12:
        return _circle_ring_2d(0.0, 0.0, 0.5 * w_m, n_sides=2 * n_cap)
    if w_m > h_m:
        dx = 0.5 * (w_m - h_m)
        return _build_round_cap_segment_poly(-dx, 0.0, dx, 0.0, h_m, n_cap=n_cap)
    dz = 0.5 * (h_m - w_m)
    return _build_round_cap_segment_poly(0.0, -dz, 0.0, dz, w_m, n_cap=n_cap)


def _rotate_translate_pts(
    pts: Sequence[tuple[float, float]],
    *,
    rot_deg: float = 0.0,
    tx: float = 0.0,
    tz: float = 0.0,
    scale: float = 1.0,
    mirror_x: bool = False,
    mirror_z: bool = False,
) -> list[tuple[float, float]]:
    rad = math.radians(rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    out: list[tuple[float, float]] = []
    for x0, z0 in pts:
        xs = (-x0 if mirror_x else x0) * scale
        zs = (-z0 if mirror_z else z0) * scale
        xr = c * xs - s * zs + tx
        zr = s * xs + c * zs + tz
        out.append((xr, zr))
    if mirror_x ^ mirror_z:
        out.reverse()
    return out


def _sample_gerber_arc(
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    i_off: float,
    j_off: float,
    *,
    cw: bool,
    quad_mode: str,
) -> list[tuple[float, float]]:
    """Discretize a Gerber RS-274X `G02`/`G03` circular arc supporting both `G74` and `G75`."""
    chord = math.hypot(x1 - x0, z1 - z0)
    if quad_mode == "G74":
        # RS-274X single-quadrant mode: start == end is a 0-degree degenerate arc, NOT a circle.
        if chord <= 1e-12:
            return [(x0, z0)]
        ia = abs(i_off)
        ja = abs(j_off)
        best_cand: tuple[float, float, float, float, float] | None = None
        best_err = float("inf")
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cx_c = x0 + sx * ia
                cz_c = z0 + sz * ja
                r0 = math.hypot(x0 - cx_c, z0 - cz_c)
                r1 = math.hypot(x1 - cx_c, z1 - cz_c)
                if r0 <= 1e-12 or r1 <= 1e-12:
                    continue
                a0 = math.atan2(z0 - cz_c, x0 - cx_c)
                a1 = math.atan2(z1 - cz_c, x1 - cx_c)
                da = a1 - a0
                if cw:
                    while da > 0.0:
                        da -= 2.0 * math.pi
                else:
                    while da < 0.0:
                        da += 2.0 * math.pi
                if 0.0 < abs(da) <= 0.5 * math.pi + 0.12:
                    err = abs(r1 - r0)
                    if err < best_err:
                        best_err = err
                        best_cand = (cx_c, cz_c, r0, r1, da)
        if best_cand is None:
            return [(x0, z0), (x1, z1)]
        cx, cz, r0, r1, da = best_cand
        a0 = math.atan2(z0 - cz, x0 - cx)
    else:
        # G75 multi-quadrant mode: signed (I, J) center offset; start == end is full 360° circle.
        cx = x0 + i_off
        cz = z0 + j_off
        r0 = math.hypot(x0 - cx, z0 - cz)
        r1 = math.hypot(x1 - cx, z1 - cz)
        if r0 <= 1e-12:
            return [(x0, z0), (x1, z1)]
        a0 = math.atan2(z0 - cz, x0 - cx)
        if chord <= 1e-12:
            da = -2.0 * math.pi if cw else 2.0 * math.pi
            r1 = r0
        else:
            a1 = math.atan2(z1 - cz, x1 - cx)
            da = a1 - a0
            if cw:
                if da >= -1e-12:
                    da -= 2.0 * math.pi
            else:
                if da <= 1e-12:
                    da += 2.0 * math.pi

    n_steps = max(8, min(96, int(math.ceil(abs(da) / (math.pi / 24.0)))))
    pts = [(x0, z0)]
    for k in range(1, n_steps):
        t = float(k) / float(n_steps)
        ak = a0 + t * da
        rk = (1.0 - t) * r0 + t * r1
        pts.append((cx + rk * math.cos(ak), cz + rk * math.sin(ak)))
    pts.append((x1, z1))
    return pts


@dataclass(slots=True)
class _GerberAperture:
    code: int
    kind: str
    stroke_w_m: float
    rect_wh_m: tuple[float, float] | None
    outers: list[list[tuple[float, float]]]
    holes: list[list[tuple[float, float]]]
    aper_func: str = ""


def _build_gerber_macro_aperture(
    code: int,
    macro_lines: Sequence[str],
    call_args: Sequence[float],
    unit_scale: float,
    aper_func: str,
) -> _GerberAperture:
    """Evaluate a Gerber `%AM` macro body into exact `(outers, holes)` via `i_overlay`."""
    from rfauto_helm import _helm_core

    clean_fn = _helm_core.clean_layout_polygons_rs
    params: dict[int, float] = {idx + 1: float(val) for idx, val in enumerate(call_args)}
    cur_outers: list[list[tuple[float, float]]] = []
    cur_holes: list[list[tuple[float, float]]] = []

    def _apply_exposure(
        exp_on: bool,
        add_rings: Sequence[list[tuple[float, float]]],
        sub_rings: Sequence[list[tuple[float, float]]] = (),
    ) -> None:
        nonlocal cur_outers, cur_holes
        valid_add = [r for r in add_rings if len(r) >= 3]
        valid_sub = [r for r in sub_rings if len(r) >= 3]
        if not valid_add:
            return
        if exp_on:
            subj = [
                *[[[float(p[0]), float(p[1])] for p in r] for r in cur_outers],
                *[[[float(p[0]), float(p[1])] for p in r] for r in valid_add],
            ]
            clips = [
                *[[[float(p[0]), float(p[1])] for p in h] for h in cur_holes],
                *[[[float(p[0]), float(p[1])] for p in h] for h in valid_sub],
            ]
        else:
            if not cur_outers:
                return
            subj = [[[float(p[0]), float(p[1])] for p in r] for r in cur_outers]
            clips = [
                *[[[float(p[0]), float(p[1])] for p in h] for h in cur_holes],
                *[[[float(p[0]), float(p[1])] for p in r] for r in valid_add],
            ]
        shapes = clean_fn(subj, clips if clips else None, 1.0e-9, 1.0e-14, 0.0)
        cur_outers = [
            [(float(pt[0]), float(pt[1])) for pt in sh["outer"].tolist()]
            for sh in shapes
            if len(sh["outer"]) >= 3
        ]
        cur_holes = [
            [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
            for sh in shapes
            for hh in sh["holes"]
            if len(hh) >= 3
        ]

    for raw_stmt in macro_lines:
        stmt = raw_stmt.strip()
        if not stmt or stmt.startswith("0 ") or stmt == "0":
            continue
        if stmt.startswith("$") and "=" in stmt:
            lhs, rhs = stmt.split("=", 1)
            v_idx = int(lhs.strip()[1:])
            params[v_idx] = _eval_gerber_macro_expr(rhs, params)
            continue
        toks = [_eval_gerber_macro_expr(tok, params) for tok in stmt.split(",") if tok.strip()]
        if not toks:
            continue
        pcode = int(round(toks[0]))
        if pcode == 1 and len(toks) >= 4:  # Circle: 1,exp,diam,cx,cy[,rot]
            exp_on = toks[1] >= 0.5
            rad = 0.5 * abs(toks[2]) * unit_scale
            cx = toks[3] * unit_scale
            cz = (toks[4] if len(toks) >= 5 else 0.0) * unit_scale
            rot = toks[5] if len(toks) >= 6 else 0.0
            if rad > 1e-12:
                ring = _rotate_translate_pts(_circle_ring_2d(cx, cz, rad, 24), rot_deg=rot)
                _apply_exposure(exp_on, [ring])
        elif pcode in (2, 20) and len(toks) >= 7:  # Vector line: 20,exp,w,sx,sy,ex,ey,rot
            exp_on = toks[1] >= 0.5
            w = abs(toks[2]) * unit_scale
            sx, sz = toks[3] * unit_scale, toks[4] * unit_scale
            ex, ez = toks[5] * unit_scale, toks[6] * unit_scale
            rot = toks[7] if len(toks) >= 8 else 0.0
            dx, dz = ex - sx, ez - sz
            elen = math.hypot(dx, dz)
            if elen > 1e-12 and w > 1e-12:
                nx_p, nz_p = -0.5 * w * dz / elen, 0.5 * w * dx / elen
                rect = [
                    (sx + nx_p, sz + nz_p),
                    (ex + nx_p, ez + nz_p),
                    (ex - nx_p, ez - nz_p),
                    (sx - nx_p, sz - nz_p),
                ]
                _apply_exposure(exp_on, [_rotate_translate_pts(rect, rot_deg=rot)])
        elif pcode == 21 and len(toks) >= 6:  # Center line: 21,exp,w,h,cx,cy[,rot]
            exp_on = toks[1] >= 0.5
            hw = 0.5 * abs(toks[2]) * unit_scale
            hh = 0.5 * abs(toks[3]) * unit_scale
            cx, cz = toks[4] * unit_scale, toks[5] * unit_scale
            rot = toks[6] if len(toks) >= 7 else 0.0
            if hw > 1e-12 and hh > 1e-12:
                rect = [
                    (cx - hw, cz - hh),
                    (cx + hw, cz - hh),
                    (cx + hw, cz + hh),
                    (cx - hw, cz + hh),
                ]
                _apply_exposure(exp_on, [_rotate_translate_pts(rect, rot_deg=rot)])
        elif pcode == 4 and len(toks) >= 9:  # Outline: 4,exp,n_pts,x0,y0,...,rot
            exp_on = toks[1] >= 0.5
            n_pts = int(round(toks[2]))
            end_idx = 3 + 2 * (n_pts + 1)
            coords_flat = toks[3 : min(len(toks), end_idx)]
            pts = [
                (coords_flat[k] * unit_scale, coords_flat[k + 1] * unit_scale)
                for k in range(0, len(coords_flat) - 1, 2)
            ]
            if (
                len(pts) >= 2
                and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-12
            ):
                pts.pop()
            rot = toks[end_idx] if len(toks) > end_idx else 0.0
            if len(pts) >= 3:
                _apply_exposure(exp_on, [_rotate_translate_pts(pts, rot_deg=rot)])
        elif pcode == 5 and len(toks) >= 6:  # Polygon: 5,exp,n_verts,cx,cy,diam[,rot]
            exp_on = toks[1] >= 0.5
            nv = max(3, int(round(toks[2])))
            cx, cz = toks[3] * unit_scale, toks[4] * unit_scale
            rad = 0.5 * abs(toks[5]) * unit_scale
            rot = toks[6] if len(toks) >= 7 else 0.0
            if rad > 1e-12:
                ring = [
                    (
                        cx + rad * math.cos(math.radians(rot) + 2.0 * math.pi * k / float(nv)),
                        cz + rad * math.sin(math.radians(rot) + 2.0 * math.pi * k / float(nv)),
                    )
                    for k in range(nv)
                ]
                _apply_exposure(exp_on, [ring])
        elif pcode == 7 and len(toks) >= 6:  # Thermal: 7,cx,cy,outer_d,inner_d,gap_t[,rot]
            cx, cz = toks[1] * unit_scale, toks[2] * unit_scale
            r_out = 0.5 * abs(toks[3]) * unit_scale
            r_in = 0.5 * abs(toks[4]) * unit_scale
            hg = 0.5 * abs(toks[5]) * unit_scale
            rot = toks[6] if len(toks) >= 7 else 0.0
            if r_out > r_in + 1e-12:
                outer_c = _circle_ring_2d(0.0, 0.0, r_out, 24)
                inner_c = _circle_ring_2d(0.0, 0.0, r_in, 20)
                bar_h = [
                    (-r_out * 1.1, -hg),
                    (r_out * 1.1, -hg),
                    (r_out * 1.1, hg),
                    (-r_out * 1.1, hg),
                ]
                bar_v = [
                    (-hg, -r_out * 1.1),
                    (hg, -r_out * 1.1),
                    (hg, r_out * 1.1),
                    (-hg, r_out * 1.1),
                ]
                sub_t = [
                    _rotate_translate_pts(inner_c, rot_deg=rot, tx=cx, tz=cz),
                    _rotate_translate_pts(bar_h, rot_deg=rot, tx=cx, tz=cz),
                    _rotate_translate_pts(bar_v, rot_deg=rot, tx=cx, tz=cz),
                ]
                add_t = [_rotate_translate_pts(outer_c, rot_deg=rot, tx=cx, tz=cz)]
                _apply_exposure(True, add_t, sub_t)

    all_xs = [p[0] for r in cur_outers for p in r]
    stroke_w = (max(all_xs) - min(all_xs)) if all_xs else 0.2e-3
    return _GerberAperture(
        code=code,
        kind="MACRO",
        stroke_w_m=max(stroke_w, 1e-6),
        rect_wh_m=None,
        outers=cur_outers,
        holes=cur_holes,
        aper_func=aper_func,
    )


def parse_gerber_rs274x_layer(
    text: str,
    *,
    layer_name: str = "F.Cu",
    simplify_tol_m: float = 1.0e-6,
) -> dict[str, Any]:
    """Clean-room raster-free Gerber RS-274X / X2 vector polygon reconstructor (`v2.3.0`).

    Supports `%FSLAX`/`%FST`/`%FSLI`, `%MOMM`/`%MOIN` (`G70`/`G71`), `%ADD` (`C`/`R`/`O`/`P`) and
    `%AM` macro evaluation, sequential `%LPD*%` dark union & `%LPC*%` clear antipad subtraction via
    Rust `i_overlay`, `G01` linear & `G02`/`G03` (`G74` 4-candidate & `G75` multi-quadrant) arcs,
    `G36`/`G37` contour regions, `%SR` step-and-repeat, and X2 `%TF`/`%TA`/`%TO` attributes.
    """
    from rfauto_helm import _helm_core

    clean_fn = _helm_core.clean_layout_polygons_rs
    exp_path_fn = getattr(_helm_core, "expand_round_cap_path_rs", None)

    unit_scale = 1.0e-3  # default mm
    omit_trailing = False
    incremental = False
    x_int, x_dec = 2, 4
    y_int, y_dec = 2, 4

    apertures: dict[int, _GerberAperture] = {}
    macros: dict[str, list[str]] = {}
    file_attrs: dict[str, str] = {}
    cur_ta_aper_func = ""
    cur_obj_net = ""
    cur_obj_comp = ""
    cur_obj_pin = ""

    polarity_dark = True
    mirror_x = False
    mirror_z = False
    odd_mirror_seen = False
    rot_deg = 0.0
    scale_ap = 1.0
    sf_a, sf_b = 1.0, 1.0
    of_a, of_b = 0.0, 0.0

    cur_x = 0.0
    cur_z = 0.0
    interp_mode = "G01"
    quad_mode = "G75"
    cur_ap_code: int | None = None
    cur_d_modal = 1
    in_region = False
    region_contours: list[list[tuple[float, float]]] = []
    cur_contour: list[tuple[float, float]] = []

    sr_active = False
    sr_nx, sr_ny = 1, 1
    sr_dx, sr_dz = 0.0, 0.0
    sr_ops: list[tuple[bool, list[list[tuple[float, float]]], list[list[tuple[float, float]]]]] = []

    # Sequential polarity state: `live_shapes` as `(outer, holes)` pairs + pending dark/clear
    live_shapes: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    pending_dark_outers: list[list[tuple[float, float]]] = []
    pending_dark_holes: list[list[tuple[float, float]]] = []
    pending_clears: list[list[tuple[float, float]]] = []

    net_seeds: list[tuple[float, float, str]] = []
    flashed_pads: list[dict[str, Any]] = []

    def _flush_polarity(force_final: bool = False) -> None:
        nonlocal live_shapes, pending_dark_outers, pending_dark_holes, pending_clears
        if pending_dark_outers:
            old_outers = [[[float(p[0]), float(p[1])] for p in o_r] for o_r, _ in live_shapes]
            old_holes = [
                [[float(p[0]), float(p[1])] for p in h_r]
                for _, hs in live_shapes
                for h_r in hs
            ]
            new_outers = [
                [[float(p[0]), float(p[1])] for p in r] for r in pending_dark_outers
            ]
            new_holes = [
                [[float(p[0]), float(p[1])] for p in h] for h in pending_dark_holes
            ]
            if old_holes:
                rem_holes = clean_fn(old_holes, new_outers, 1.0e-9, 1.0e-13, 0.0)
                still_clear = [
                    sh["outer"].tolist() for sh in rem_holes if len(sh["outer"]) >= 3
                ]
                restored_islands = [
                    hh.tolist()
                    for sh in rem_holes
                    for hh in sh["holes"]
                    if len(hh) >= 3
                ]
            else:
                still_clear = []
                restored_islands = []
            tol_s = float(simplify_tol_m) if (force_final and not pending_clears) else 0.0
            base_clips = [*still_clear, *new_holes]
            shapes_all = list(
                clean_fn(
                    [*old_outers, *new_outers],
                    base_clips if base_clips else None,
                    1.0e-9,
                    1.0e-13,
                    tol_s,
                )
            )
            if restored_islands:
                shapes_all.extend(
                    clean_fn(
                        restored_islands,
                        new_holes if new_holes else None,
                        1.0e-9,
                        1.0e-13,
                        tol_s,
                    )
                )
            live_shapes = [
                (
                    [(float(pt[0]), float(pt[1])) for pt in sh["outer"].tolist()],
                    [
                        [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                        for hh in sh["holes"]
                        if len(hh) >= 3
                    ],
                )
                for sh in shapes_all
                if len(sh["outer"]) >= 3
            ]
            pending_dark_outers = []
            pending_dark_holes = []
        if pending_clears:
            if live_shapes:
                clr_f = [[[float(p[0]), float(p[1])] for p in c] for c in pending_clears]
                tol_s = float(simplify_tol_m) if force_final else 0.0
                next_live: list[
                    tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]
                ] = []
                for o_r, hs in live_shapes:
                    o_f = [[[float(p[0]), float(p[1])] for p in o_r]]
                    h_f = [*[[[float(p[0]), float(p[1])] for p in h_r] for h_r in hs], *clr_f]
                    sh_c = clean_fn(o_f, h_f, 1.0e-9, 1.0e-13, tol_s)
                    for sh in sh_c:
                        if len(sh["outer"]) >= 3:
                            next_live.append(
                                (
                                    [
                                        (float(pt[0]), float(pt[1]))
                                        for pt in sh["outer"].tolist()
                                    ],
                                    [
                                        [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                                        for hh in sh["holes"]
                                        if len(hh) >= 3
                                    ],
                                )
                            )
                live_shapes = next_live
            pending_clears = []

    def _emit_shape(
        is_dark: bool,
        outers_add: Sequence[list[tuple[float, float]]],
        holes_add: Sequence[list[tuple[float, float]]] = (),
        *,
        record_sr: bool = True,
    ) -> None:
        valid_o = [r for r in outers_add if len(r) >= 3]
        valid_h = [h for h in holes_add if len(h) >= 3]
        if not valid_o:
            return
        if sr_active and record_sr:
            sr_ops.append((is_dark, valid_o, valid_h))
            return
        if is_dark:
            if pending_clears:
                _flush_polarity(force_final=False)
            pending_dark_outers.extend(valid_o)
            pending_dark_holes.extend(valid_h)
            if valid_h:
                # Immediately subtract aperture-intrinsic holes before later overlapping darks!
                _flush_polarity(force_final=False)
        else:
            if pending_dark_outers:
                _flush_polarity(force_final=False)
            pending_clears.extend(valid_o)

    def _flush_sr_block() -> None:
        nonlocal sr_active, sr_ops
        if not sr_ops:
            sr_active = False
            return
        ops_copy = list(sr_ops)
        sr_ops = []
        sr_active = False
        for ix in range(max(1, sr_nx)):
            for iz in range(max(1, sr_ny)):
                ox = float(ix) * sr_dx
                oz = float(iz) * sr_dz
                for is_d, o_list, h_list in ops_copy:
                    sh_o = [[(px + ox, pz + oz) for px, pz in r] for r in o_list]
                    sh_h = [[(px + ox, pz + oz) for px, pz in h] for h in h_list]
                    _emit_shape(is_d, sh_o, sh_h, record_sr=False)

    def _parse_coord(raw: str, n_int: int, n_dec: int, axis_scale: float) -> float:
        s = raw.strip()
        if not s:
            return 0.0
        if "." in s:
            return float(s) * unit_scale * axis_scale
        sign = -1.0 if s.startswith("-") else 1.0
        digits = s.lstrip("+-")
        if not digits:
            return 0.0
        if omit_trailing:
            digits = digits.ljust(n_int + n_dec, "0")
        return sign * (int(digits) / (10.0**n_dec)) * unit_scale * axis_scale

    def _parse_standard_aperture(code: int, body_str: str) -> _GerberAperture:
        if "," in body_str:
            atype, mod_str = body_str.split(",", 1)
        else:
            atype, mod_str = body_str, ""
        atype = atype.strip()
        mods = (
            [float(x) for x in re.split(r"[xX]", mod_str.strip()) if x.strip()]
            if mod_str
            else []
        )
        if atype == "C":
            d = (mods[0] if mods else 0.2) * unit_scale
            hd = (mods[1] * unit_scale) if len(mods) >= 2 else 0.0
            outers = [_circle_ring_2d(0.0, 0.0, max(0.5 * d, 1e-7), 24)]
            holes = [_circle_ring_2d(0.0, 0.0, 0.5 * hd, 16)] if hd > 1e-9 else []
            return _GerberAperture(code, "C", max(d, 1e-6), None, outers, holes, cur_ta_aper_func)
        if atype == "R":
            w = (mods[0] if mods else 0.2) * unit_scale
            h = (mods[1] if len(mods) >= 2 else (mods[0] if mods else 0.2)) * unit_scale
            hd = (mods[2] * unit_scale) if len(mods) >= 3 else 0.0
            hw, hh = 0.5 * w, 0.5 * h
            outers = [[(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]]
            holes = [_circle_ring_2d(0.0, 0.0, 0.5 * hd, 16)] if hd > 1e-9 else []
            return _GerberAperture(
                code, "R", max(min(w, h), 1e-6), (w, h), outers, holes, cur_ta_aper_func
            )
        if atype == "O":
            w = (mods[0] if mods else 0.2) * unit_scale
            h = (mods[1] if len(mods) >= 2 else (mods[0] if mods else 0.2)) * unit_scale
            hd = (mods[2] * unit_scale) if len(mods) >= 3 else 0.0
            outers = [_obround_stadium_local(w, h, n_cap=8)]
            holes = [_circle_ring_2d(0.0, 0.0, 0.5 * hd, 16)] if hd > 1e-9 else []
            return _GerberAperture(
                code, "O", max(min(w, h), 1e-6), None, outers, holes, cur_ta_aper_func
            )
        if atype == "P":
            od = (mods[0] if mods else 0.4) * unit_scale
            nv = max(3, int(round(mods[1]))) if len(mods) >= 2 else 6
            rot = mods[2] if len(mods) >= 3 else 0.0
            hd = (mods[3] * unit_scale) if len(mods) >= 4 else 0.0
            rad = 0.5 * od
            ring = [
                (
                    rad * math.cos(math.radians(rot) + 2.0 * math.pi * k / float(nv)),
                    rad * math.sin(math.radians(rot) + 2.0 * math.pi * k / float(nv)),
                )
                for k in range(nv)
            ]
            holes = [_circle_ring_2d(0.0, 0.0, 0.5 * hd, 16)] if hd > 1e-9 else []
            return _GerberAperture(code, "P", max(od, 1e-6), None, [ring], holes, cur_ta_aper_func)
        if atype in macros:
            return _build_gerber_macro_aperture(
                code, macros[atype], mods, unit_scale, cur_ta_aper_func
            )
        d_fb = (mods[0] if mods else 0.2) * unit_scale
        return _GerberAperture(
            code,
            "C",
            max(d_fb, 1e-6),
            None,
            [_circle_ring_2d(0.0, 0.0, max(0.5 * d_fb, 1e-7), 20)],
            [],
            cur_ta_aper_func,
        )

    def _finalize_region() -> None:
        nonlocal region_contours, cur_contour
        if len(cur_contour) >= 3:
            region_contours.append(cur_contour)
        cur_contour = []
        valid_c = []
        for rc in region_contours:
            rc_clean = list(rc)
            if (
                len(rc_clean) >= 2
                and math.hypot(rc_clean[0][0] - rc_clean[-1][0], rc_clean[0][1] - rc_clean[-1][1])
                <= 1e-12
            ):
                rc_clean.pop()
            if len(rc_clean) >= 3:
                valid_c.append(rc_clean)
        region_contours = []
        if not valid_c:
            return
        if len(valid_c) == 1:
            ring_one = valid_c[0]
            _emit_shape(polarity_dark, [ring_one])
            if polarity_dark and cur_obj_net:
                pt_in = _guaranteed_interior_point_2d(ring_one, [])
                net_seeds.append((pt_in[0], pt_in[1], cur_obj_net))
            return
        # Multi-contour G36..G37 region: classify primary winding vs cutout holes by signed area
        areas = [_signed_ring_area(c) for c in valid_c]
        dom_idx = max(range(len(areas)), key=lambda idx: abs(areas[idx]))
        dom_sign = 1.0 if areas[dom_idx] >= 0.0 else -1.0
        outers_r: list[list[tuple[float, float]]] = []
        holes_r: list[list[tuple[float, float]]] = []
        for c_ring, a_val in zip(valid_c, areas, strict=True):
            if abs(a_val) <= 1e-16:
                continue
            if a_val * dom_sign > 0.0:
                outers_r.append(c_ring)
            else:
                holes_r.append(c_ring)
        _emit_shape(polarity_dark, outers_r, holes_r)
        if polarity_dark and cur_obj_net and outers_r:
            pt_in = _guaranteed_interior_point_2d(outers_r[0], holes_r)
            net_seeds.append((pt_in[0], pt_in[1], cur_obj_net))

    def _process_ext_block(ext_raw: str) -> None:
        nonlocal unit_scale, omit_trailing, incremental, x_int, x_dec, y_int, y_dec
        nonlocal polarity_dark, mirror_x, mirror_z, odd_mirror_seen, rot_deg, scale_ap
        nonlocal sf_a, sf_b, of_a, of_b, cur_ta_aper_func, cur_obj_net, cur_obj_comp, cur_obj_pin
        nonlocal sr_active, sr_nx, sr_ny, sr_dx, sr_dz

        stripped = ext_raw.strip()
        if not stripped:
            return
        if stripped.startswith("AM"):
            parts = [p.strip() for p in stripped.split("*") if p.strip()]
            if parts:
                mname = parts[0][2:].strip()
                macros[mname] = parts[1:]
            return

        for sub in stripped.split("*"):
            cmd = sub.strip()
            if not cmd:
                continue
            if cmd.startswith("FS"):
                omit_trailing = "T" in cmd[2:5]
                incremental = "I" in cmd[2:5]
                mx_fs = re.search(r"X(\d)(\d)", cmd)
                my_fs = re.search(r"Y(\d)(\d)", cmd)
                if mx_fs:
                    x_int, x_dec = int(mx_fs.group(1)), int(mx_fs.group(2))
                if my_fs:
                    y_int, y_dec = int(my_fs.group(1)), int(my_fs.group(2))
            elif cmd.startswith("MO"):
                u_tok = cmd[2:].strip().upper()
                if u_tok.startswith("IN"):
                    unit_scale = 0.0254
                elif u_tok.startswith("MM"):
                    unit_scale = 1.0e-3
            elif cmd.startswith("ADD"):
                m_add = re.match(r"ADD0*(\d+)(.+)", cmd, re.DOTALL)
                if m_add:
                    acode = int(m_add.group(1))
                    apertures[acode] = _parse_standard_aperture(acode, m_add.group(2).strip())
            elif cmd.startswith("LP"):
                pol_c = cmd[2:].strip().upper()
                if pol_c.startswith("C"):
                    polarity_dark = False
                elif pol_c.startswith("D"):
                    polarity_dark = True
            elif cmd.startswith("LM"):
                lm_tok = cmd[2:].strip().upper()
                mirror_x = "X" in lm_tok
                mirror_z = "Y" in lm_tok
                if mirror_x ^ mirror_z:
                    odd_mirror_seen = True
            elif cmd.startswith("MI"):
                ma = re.search(r"A([01])", cmd)
                mb = re.search(r"B([01])", cmd)
                if ma:
                    mirror_x = ma.group(1) == "1"
                if mb:
                    mirror_z = mb.group(1) == "1"
                if mirror_x ^ mirror_z:
                    odd_mirror_seen = True
            elif cmd.startswith("LR"):
                rot_deg = float(cmd[2:].strip() or 0.0)
            elif cmd.startswith("LS"):
                scale_ap = max(float(cmd[2:].strip() or 1.0), 1e-6)
            elif cmd.startswith("SF"):
                ma = re.search(r"A([+-]?\d*\.?\d+)", cmd)
                mb = re.search(r"B([+-]?\d*\.?\d+)", cmd)
                if ma:
                    sf_a = float(ma.group(1))
                if mb:
                    sf_b = float(mb.group(1))
            elif cmd.startswith("OF"):
                ma = re.search(r"A([+-]?\d*\.?\d+)", cmd)
                mb = re.search(r"B([+-]?\d*\.?\d+)", cmd)
                if ma:
                    of_a = float(ma.group(1)) * unit_scale
                if mb:
                    of_b = float(mb.group(1)) * unit_scale
            elif cmd.startswith("SR"):
                _flush_sr_block()
                rest = cmd[2:].strip()
                if rest:
                    mx_s = re.search(r"X(\d+)", rest)
                    my_s = re.search(r"Y(\d+)", rest)
                    mi_s = re.search(r"I([+-]?\d*\.?\d+)", rest)
                    mj_s = re.search(r"J([+-]?\d*\.?\d+)", rest)
                    sr_nx = int(mx_s.group(1)) if mx_s else 1
                    sr_ny = int(my_s.group(1)) if my_s else 1
                    sr_dx = float(mi_s.group(1)) * unit_scale if mi_s else 0.0
                    sr_dz = float(mj_s.group(1)) * unit_scale if mj_s else 0.0
                    if sr_nx > 1 or sr_ny > 1:
                        sr_active = True
            elif cmd.startswith("TF."):
                kv = cmd[3:].split(",")
                if kv:
                    file_attrs[kv[0].strip()] = ",".join(x.strip() for x in kv[1:])
            elif cmd.startswith("TA."):
                kv = cmd[3:].split(",")
                if kv and kv[0].strip() == "AperFunction":
                    cur_ta_aper_func = ",".join(x.strip() for x in kv[1:])
            elif cmd.startswith("TO."):
                kv = cmd[3:].split(",")
                if kv:
                    tkey = kv[0].strip()
                    if tkey == "N" and len(kv) >= 2:
                        cur_obj_net = kv[1].strip()
                        if cur_obj_net.upper() in ("N/C", "NC", "NONE", ""):
                            cur_obj_net = ""
                    elif tkey == "C" and len(kv) >= 2:
                        cur_obj_comp = kv[1].strip()
                    elif tkey == "P" and len(kv) >= 3:
                        cur_obj_comp = kv[1].strip()
                        cur_obj_pin = kv[2].strip()
            elif cmd.startswith("TD"):
                td_target = cmd[2:].strip()
                if not td_target:
                    cur_ta_aper_func = ""
                    cur_obj_net = ""
                    cur_obj_comp = ""
                    cur_obj_pin = ""
                elif ".N" in td_target:
                    cur_obj_net = ""
                elif ".P" in td_target or ".C" in td_target:
                    cur_obj_comp = ""
                    cur_obj_pin = ""
                elif "AperFunction" in td_target:
                    cur_ta_aper_func = ""

    def _process_data_block(raw_blk: str) -> bool:
        """Process one `*`-terminated Gerber command block; returns False on `M02`/`M00` EOF."""
        nonlocal unit_scale, incremental, cur_x, cur_z, interp_mode, quad_mode
        nonlocal cur_ap_code, cur_d_modal, in_region, cur_contour

        blk = raw_blk.strip()
        if not blk or blk.startswith("G04") or blk.startswith("G4"):
            return True
        if blk in ("M02", "M00", "M2", "M0"):
            if in_region:
                in_region = False
                _finalize_region()
            return False

        # Scan G-codes inside block
        for gm in _GERBER_GCODE_RE.finditer(blk):
            gnum = int(gm.group(1))
            if gnum == 1:
                interp_mode = "G01"
            elif gnum == 2:
                interp_mode = "G02"
            elif gnum == 3:
                interp_mode = "G03"
            elif gnum == 36:
                if not in_region:
                    in_region = True
                    region_contours = []
                    cur_contour = []
            elif gnum == 37:
                if in_region:
                    in_region = False
                    _finalize_region()
            elif gnum == 70:
                unit_scale = 0.0254
            elif gnum == 71:
                unit_scale = 1.0e-3
            elif gnum == 74:
                quad_mode = "G74"
            elif gnum == 75:
                quad_mode = "G75"
            elif gnum == 90:
                incremental = False
            elif gnum == 91:
                incremental = True

        # Parse coordinate words X, Y, I, J
        has_xy = False
        next_x, next_z = cur_x, cur_z
        i_val, j_val = 0.0, 0.0
        for cm in _GERBER_COORD_RE.finditer(blk):
            axis = cm.group(1)
            val_str = cm.group(2)
            if axis == "X":
                has_xy = True
                v = _parse_coord(val_str, x_int, x_dec, sf_a)
                next_x = (cur_x + v) if incremental else (v + of_a)
            elif axis == "Y":
                has_xy = True
                v = _parse_coord(val_str, y_int, y_dec, sf_b)
                next_z = (cur_z + v) if incremental else (v + of_b)
            elif axis == "I":
                i_val = _parse_coord(val_str, x_int, x_dec, abs(sf_a))
            elif axis == "J":
                j_val = _parse_coord(val_str, y_int, y_dec, abs(sf_b))

        # Parse D-code(s)
        d_codes = [int(dm.group(1)) for dm in _GERBER_DCODE_RE.finditer(blk)]
        op_d: int | None = None
        for dc in d_codes:
            if dc >= 10:
                cur_ap_code = dc
            elif dc in (1, 2, 3):
                op_d = dc
                cur_d_modal = dc
        if op_d is None and has_xy:
            op_d = cur_d_modal

        if op_d == 2:
            if in_region:
                if len(cur_contour) >= 3:
                    region_contours.append(cur_contour)
                cur_contour = [(next_x, next_z)]
            cur_x, cur_z = next_x, next_z
        elif op_d == 1:
            if in_region:
                if not cur_contour:
                    cur_contour = [(cur_x, cur_z)]
                if interp_mode == "G01":
                    cur_contour.append((next_x, next_z))
                else:
                    arc_pts = _sample_gerber_arc(
                        cur_x,
                        cur_z,
                        next_x,
                        next_z,
                        i_val,
                        j_val,
                        cw=(interp_mode == "G02"),
                        quad_mode=quad_mode,
                    )
                    cur_contour.extend(arc_pts[1:])
            else:
                ap = apertures.get(cur_ap_code or -1)
                w_eff = (ap.stroke_w_m * scale_ap) if ap is not None else (0.2e-3 * scale_ap)
                if interp_mode == "G01":
                    if ap is not None and ap.rect_wh_m is not None and abs(rot_deg) <= 1e-9:
                        rw = ap.rect_wh_m[0] * scale_ap
                        rh = ap.rect_wh_m[1] * scale_ap
                        hw, hh = 0.5 * rw, 0.5 * rh
                        hull = _convex_hull_2d(
                            [
                                (cur_x - hw, cur_z - hh),
                                (cur_x + hw, cur_z - hh),
                                (cur_x + hw, cur_z + hh),
                                (cur_x - hw, cur_z + hh),
                                (next_x - hw, next_z - hh),
                                (next_x + hw, next_z - hh),
                                (next_x + hw, next_z + hh),
                                (next_x - hw, next_z + hh),
                            ]
                        )
                        _emit_shape(polarity_dark, [hull])
                    else:
                        seg_p = _build_round_cap_segment_poly(
                            cur_x, cur_z, next_x, next_z, max(w_eff, 1e-6), n_cap=6
                        )
                        _emit_shape(polarity_dark, [seg_p])
                    if polarity_dark and cur_obj_net:
                        net_seeds.append(
                            (0.5 * (cur_x + next_x), 0.5 * (cur_z + next_z), cur_obj_net)
                        )
                else:
                    arc_pts = _sample_gerber_arc(
                        cur_x,
                        cur_z,
                        next_x,
                        next_z,
                        i_val,
                        j_val,
                        cw=(interp_mode == "G02"),
                        quad_mode=quad_mode,
                    )
                    if len(arc_pts) == 1:
                        _emit_shape(
                            polarity_dark,
                            [
                                _circle_ring_2d(
                                    arc_pts[0][0], arc_pts[0][1], 0.5 * max(w_eff, 1e-6), 16
                                )
                            ],
                        )
                    elif exp_path_fn is not None and len(arc_pts) >= 2:
                        shs = exp_path_fn(
                            [[float(p[0]), float(p[1])] for p in arc_pts],
                            float(max(w_eff, 1e-6)),
                            6,
                            1.0e-9,
                        )
                        o_arc = [
                            [(float(pt[0]), float(pt[1])) for pt in sh["outer"].tolist()]
                            for sh in shs
                            if len(sh["outer"]) >= 3
                        ]
                        h_arc = [
                            [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                            for sh in shs
                            for hh in sh["holes"]
                            if len(hh) >= 3
                        ]
                        _emit_shape(polarity_dark, o_arc, h_arc)
                    else:
                        for k_a in range(len(arc_pts) - 1):
                            _emit_shape(
                                polarity_dark,
                                [
                                    _build_round_cap_segment_poly(
                                        arc_pts[k_a][0],
                                        arc_pts[k_a][1],
                                        arc_pts[k_a + 1][0],
                                        arc_pts[k_a + 1][1],
                                        max(w_eff, 1e-6),
                                        n_cap=5,
                                    )
                                ],
                            )
                    if polarity_dark and cur_obj_net and arc_pts:
                        mid_a = arc_pts[len(arc_pts) // 2]
                        net_seeds.append((mid_a[0], mid_a[1], cur_obj_net))
            cur_x, cur_z = next_x, next_z
        elif op_d == 3:
            ap = apertures.get(cur_ap_code or -1)
            if ap is not None and ap.outers:
                fl_o = [
                    _rotate_translate_pts(
                        r,
                        rot_deg=rot_deg,
                        tx=next_x,
                        tz=next_z,
                        scale=scale_ap,
                        mirror_x=mirror_x,
                        mirror_z=mirror_z,
                    )
                    for r in ap.outers
                ]
                fl_h = [
                    _rotate_translate_pts(
                        h,
                        rot_deg=rot_deg,
                        tx=next_x,
                        tz=next_z,
                        scale=scale_ap,
                        mirror_x=mirror_x,
                        mirror_z=mirror_z,
                    )
                    for h in ap.holes
                ]
                _emit_shape(polarity_dark, fl_o, fl_h)
                if polarity_dark:
                    if cur_obj_net:
                        net_seeds.append((next_x, next_z, cur_obj_net))
                    af_u = ap.aper_func.upper()
                    if cur_obj_comp or "PAD" in af_u:
                        rxs = [p[0] for r in fl_o for p in r]
                        rzs = [p[1] for r in fl_o for p in r]
                        flashed_pads.append(
                            {
                                "refdes": cur_obj_comp,
                                "pad_num": cur_obj_pin or str(len(flashed_pads) + 1),
                                "net": cur_obj_net,
                                "xz": (next_x, next_z),
                                "size": (max(rxs) - min(rxs), max(rzs) - min(rzs)),
                                "layer": layer_name,
                                "aper_func": ap.aper_func,
                            }
                        )
            cur_x, cur_z = next_x, next_z
        return True

    # Single-pass sequential stream scan preserving exact `%...%` and `...*` interleaving
    n_txt = len(text)
    pos = 0
    while pos < n_txt:
        while pos < n_txt and text[pos] in " \t\r\n":
            pos += 1
        if pos >= n_txt:
            break
        if text[pos] == "%":
            end_pct = text.find("%", pos + 1)
            if end_pct < 0:
                _process_ext_block(text[pos + 1 :])
                break
            _process_ext_block(text[pos + 1 : end_pct])
            pos = end_pct + 1
        else:
            next_star = text.find("*", pos)
            next_pct = text.find("%", pos)
            if next_star >= 0 and (next_pct < 0 or next_star < next_pct):
                cont = _process_data_block(text[pos:next_star])
                pos = next_star + 1
                if not cont:
                    break
            elif next_pct >= 0:
                cont = _process_data_block(text[pos:next_pct])
                pos = next_pct
                if not cont:
                    break
            else:
                _process_data_block(text[pos:])
                break

    if in_region:
        in_region = False
        _finalize_region()
    if sr_active:
        _flush_sr_block()
    _flush_polarity(force_final=True)

    # Reconstruct `(outer, enclosed_holes, net_name)` shapes from `live_shapes`
    shapes_out: list[dict[str, Any]] = []
    for o_ring, h_list in live_shapes:
        net_found = ""
        for sx_n, sz_n, s_net in net_seeds:
            if s_net and _point_in_shape_2d(sx_n, sz_n, o_ring, h_list):
                net_found = s_net
                break
        shapes_out.append({"outer": o_ring, "holes": h_list, "net": net_found})

    return {
        "layer_name": layer_name,
        "file_attrs": file_attrs,
        "unit_scale": unit_scale,
        "odd_mirror_directive": odd_mirror_seen,
        "shapes": shapes_out,
        "flashed_pads": flashed_pads,
    }


def parse_excellon_drill_file(text: str, *, filename: str = "") -> dict[str, Any]:
    """Clean-room Excellon NC drill & routed-slot (`G85` / `M15`..`M16`) parser (`v2.3.0`)."""
    unit_scale = 1.0e-3  # default metric mm
    zero_mode = "TZ"  # TZ: trailing zeros kept (omit leading); LZ: leading zeros kept
    n_int, n_dec = 3, 3
    format_explicit = False

    fname_u = filename.upper()
    plated = "NPTH" not in fname_u and "NONPLATED" not in fname_u
    backdrill = "BACKDRILL" in fname_u or "BDRILL" in fname_u
    layer_span: tuple[int, int] | None = None

    tools_diam_m: dict[int, float] = {}
    cur_tool: int | None = None
    cur_x = 0.0
    cur_z = 0.0
    in_route_plunge = False

    hits: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []

    def _parse_exc_num(raw: str) -> float:
        s = raw.strip()
        if not s:
            return 0.0
        if "." in s:
            return float(s) * unit_scale
        sign = -1.0 if s.startswith("-") else 1.0
        digits = s.lstrip("+-")
        if not digits:
            return 0.0
        if zero_mode == "LZ":
            digits = digits.ljust(n_int + n_dec, "0")
        return sign * (int(digits) / (10.0**n_dec)) * unit_scale

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(";"):
            u_cmt = line.upper()
            m_fmt = re.search(r"FILE_FORMAT\s*=\s*(\d+)\s*:\s*(\d+)", u_cmt)
            if not m_fmt:
                m_fmt = re.search(r"FORMAT\s*=\s*\{\s*(\d+)\s*:\s*(\d+)", u_cmt)
            if m_fmt:
                n_int, n_dec = int(m_fmt.group(1)), int(m_fmt.group(2))
                format_explicit = True
            if "TF.FILEFUNCTION" in u_cmt:
                after = line.split("FileFunction", 1)[-1].lstrip(",: ")
                toks_f = [t.strip() for t in after.split(",") if t.strip()]
                if toks_f:
                    role0 = toks_f[0].upper()
                    if "NONPLATED" in role0 or role0 == "NPTH":
                        plated = False
                    elif "PLATED" in role0 or role0 == "PTH":
                        plated = True
                    if "BACKDRILL" in u_cmt:
                        backdrill = True
                    nums = [int(t) for t in toks_f[1:3] if t.isdigit()]
                    if len(nums) == 2:
                        layer_span = (nums[0], nums[1])
            continue

        u = line.upper()
        if u in ("M48", "%", "M95", "G90", "G05"):
            continue
        if u in ("M30", "M00"):
            break
        if u.startswith(("INCH", "M72")):
            unit_scale = 0.0254
            if not format_explicit:
                n_int, n_dec = 2, 4
            if "LZ" in u:
                zero_mode = "LZ"
            elif "TZ" in u:
                zero_mode = "TZ"
            continue
        if u.startswith(("METRIC", "M71")):
            unit_scale = 1.0e-3
            if not format_explicit:
                n_int, n_dec = 3, 3
            if "LZ" in u:
                zero_mode = "LZ"
            elif "TZ" in u:
                zero_mode = "TZ"
            m_dec = re.search(r"0+\.(0+)", u)
            if m_dec and not format_explicit:
                n_dec = len(m_dec.group(1))
            continue
        if u == "M15":
            in_route_plunge = True
            continue
        if u == "M16":
            in_route_plunge = False
            continue

        # Tool definition `T01C0.300` (with optional F/S parameters) or tool selection `T01`
        m_tdef = re.match(r"^T0*(\d+).*?C([+-]?\d*\.?\d+)", u)
        if m_tdef:
            tid = int(m_tdef.group(1))
            tools_diam_m[tid] = float(m_tdef.group(2)) * unit_scale
            cur_tool = tid
            continue
        m_tsel = re.match(r"^T0*(\d+)$", u)
        if m_tsel:
            tid = int(m_tsel.group(1))
            cur_tool = None if tid == 0 else tid
            continue

        # Inline G85 routed slot: `X10.0Y5.0G85X12.0Y5.0`
        if "G85" in u:
            p_start, p_end = u.split("G85", 1)
            mx0 = re.search(r"X([+-]?\d*\.?\d+)", p_start)
            my0 = re.search(r"Y([+-]?\d*\.?\d+)", p_start)
            mx1 = re.search(r"X([+-]?\d*\.?\d+)", p_end)
            my1 = re.search(r"Y([+-]?\d*\.?\d+)", p_end)
            sx = _parse_exc_num(mx0.group(1)) if mx0 else cur_x
            sz = _parse_exc_num(my0.group(1)) if my0 else cur_z
            ex = _parse_exc_num(mx1.group(1)) if mx1 else sx
            ez = _parse_exc_num(my1.group(1)) if my1 else sz
            diam = tools_diam_m.get(cur_tool or -1, 0.3e-3)
            slots.append(
                {
                    "x0_m": sx,
                    "z0_m": sz,
                    "x1_m": ex,
                    "z1_m": ez,
                    "diam_m": diam,
                    "plated": plated,
                    "layer_span": layer_span,
                }
            )
            cur_x, cur_z = ex, ez
            continue

        # Routed G00 / G01 moves or standard X/Y drill hits
        is_g00 = u.startswith("G00")
        is_g01 = u.startswith("G01")
        mx = re.search(r"X([+-]?\d*\.?\d+)", u)
        my = re.search(r"Y([+-]?\d*\.?\d+)", u)
        if mx or my:
            nx = _parse_exc_num(mx.group(1)) if mx else cur_x
            nz = _parse_exc_num(my.group(1)) if my else cur_z
            diam = tools_diam_m.get(cur_tool or -1, 0.3e-3)
            if is_g00:
                cur_x, cur_z = nx, nz
            elif is_g01 or in_route_plunge:
                if in_route_plunge and math.hypot(nx - cur_x, nz - cur_z) > 1e-12:
                    slots.append(
                        {
                            "x0_m": cur_x,
                            "z0_m": cur_z,
                            "x1_m": nx,
                            "z1_m": nz,
                            "diam_m": diam,
                            "plated": plated,
                            "layer_span": layer_span,
                        }
                    )
                cur_x, cur_z = nx, nz
            else:
                hits.append(
                    {
                        "x_m": nx,
                        "z_m": nz,
                        "diam_m": diam,
                        "plated": plated,
                        "backdrill": backdrill,
                        "layer_span": layer_span,
                    }
                )
                cur_x, cur_z = nx, nz

    return {
        "plated": plated,
        "backdrill": backdrill,
        "layer_span": layer_span,
        "tools_diam_m": tools_diam_m,
        "hits": hits,
        "slots": slots,
    }


def _resolve_cam_stackup_spec(
    stackup_spec: Mapping[str, Any] | str | Path | None,
    discovered_cu_names: Sequence[str],
) -> tuple[dict[str, float], list[StackupLayer], dict[str, Any]]:
    """Build `(layer_y_map, stackup_layers, spec_dict)` for Gerber/CAM/DXF imports."""
    spec_d: dict[str, Any] = {}
    if isinstance(stackup_spec, (str, Path)):
        sp_path = Path(stackup_spec)
        if not sp_path.is_file():
            raise FileNotFoundError(f"Stackup spec JSON not found: {sp_path}")
        spec_d = json.loads(read_text_bom_safe(sp_path))
    elif isinstance(stackup_spec, Mapping):
        spec_d = dict(stackup_spec)

    layers_out: list[StackupLayer] = []
    if "layers" in spec_d and isinstance(spec_d["layers"], list) and spec_d["layers"]:
        cur_y = 0.0
        for idx, ld in enumerate(spec_d["layers"], start=1):
            if "y_bot_m" in ld and "y_top_m" in ld:
                yb, yt = float(ld["y_bot_m"]), float(ld["y_top_m"])
                cur_y = max(cur_y, yt)
            else:
                th = float(
                    ld.get(
                        "thickness_m",
                        float(ld.get("thickness_mm", 0.508)) * 1.0e-3,
                    )
                )
                yb, yt = cur_y, cur_y + th
                cur_y = yt
            layers_out.append(
                StackupLayer(
                    name=str(ld.get("name", f"diel_{idx}")),
                    y_bot_m=yb,
                    y_top_m=yt,
                    eps_r=max(float(ld.get("eps_r", ld.get("er", 3.48))), 1.0),
                    tan_delta=max(float(ld.get("tan_delta", ld.get("tan_d", 0.0037))), 0.0),
                    tag=int(ld.get("tag", idx)),
                )
            )
        if not any(ly.eps_r <= 1.01 for ly in layers_out) and len(layers_out) >= 1:
            top_y = max(ly.y_top_m for ly in layers_out)
            layers_out.append(
                StackupLayer(
                    name="air_top",
                    y_bot_m=top_y,
                    y_top_m=top_y + max(3.0 * top_y, 1.5e-3),
                    eps_r=1.0,
                    tan_delta=0.0,
                    tag=len(layers_out) + 1,
                )
            )

    sub_diels = [ly for ly in layers_out if ly.eps_r > 1.01]
    if not layers_out:
        n_cu = max(len(discovered_cu_names), 1)
        n_diel = max(n_cu - 1, 1)
        total_h = 0.508e-3 if n_diel == 1 else 0.508e-3 * float(n_diel)
        dh = total_h / float(n_diel)
        for i_d in range(n_diel):
            layers_out.append(
                StackupLayer(
                    name=f"substrate_{i_d + 1}",
                    y_bot_m=i_d * dh,
                    y_top_m=(i_d + 1) * dh,
                    eps_r=3.48,
                    tan_delta=0.0037,
                    tag=i_d + 1,
                )
            )
        layers_out.append(
            StackupLayer(
                name="air_top",
                y_bot_m=total_h,
                y_top_m=total_h + max(3.0 * total_h, 1.5e-3),
                eps_r=1.0,
                tan_delta=0.0,
                tag=n_diel + 1,
            )
        )
        sub_diels = [ly for ly in layers_out if ly.eps_r > 1.01]

    # Candidate dielectric interface planes sorted Top -> Bottom
    iface_ys = sorted(
        {round(ly.y_bot_m, 12) for ly in sub_diels}
        | {round(ly.y_top_m, 12) for ly in sub_diels},
        reverse=True,
    )
    if not iface_ys:
        iface_ys = [0.508e-3, 0.0]

    layer_y_map: dict[str, float] = {}
    if "layer_y_map" in spec_d and isinstance(spec_d["layer_y_map"], Mapping):
        for k, v in spec_d["layer_y_map"].items():
            layer_y_map[str(k)] = float(v)
    for idx_c, nm in enumerate(discovered_cu_names):
        if nm in layer_y_map:
            continue
        if len(discovered_cu_names) == 1:
            layer_y_map[nm] = iface_ys[0]
        elif idx_c < len(iface_ys):
            layer_y_map[nm] = iface_ys[idx_c]
        else:
            frac = float(idx_c) / float(max(len(discovered_cu_names) - 1, 1))
            layer_y_map[nm] = iface_ys[0] * (1.0 - frac) + iface_ys[-1] * frac

    return layer_y_map, layers_out, spec_d


_GERBER_NON_COPPER_TOKENS: frozenset[str] = frozenset(
    {
        "BOARD",
        "OUTLINE",
        "PROFILE",
        "EDGE",
        "CUTS",
        "MILL",
        "ROUT",
        "ROUTE",
        "SILK",
        "SILKSCREEN",
        "LEGEND",
        "SOLDERMASK",
        "MASK",
        "PASTE",
        "COURTYARD",
        "CRTYD",
        "FAB",
        "DIM",
        "DIMENSION",
        "DIMENSIONS",
        "MECH",
        "MECHANICAL",
        "NOTE",
        "NOTES",
        "DRAWING",
        "ASSEMBLY",
        "ASSY",
        "DOC",
        "KEEPOUT",
        "FRAME",
        "TITLE",
        "BORDER",
        "CUTOUT",
        "CAVITY",
        "DRILL",
        "NPTH",
    }
)


def _classify_gerber_cam_file(
    fname: str, parsed_header_text: str
) -> tuple[str, int, str]:
    """Classify `(kind, top_to_bot_rank, canonical_layer_name)` for a CAM file."""
    base = Path(fname).name
    ext = Path(fname).suffix.lower()
    stem_u = Path(fname).stem.upper()

    m_tf = re.search(r"%TF\.FileFunction,([^%*]+)\*%", parsed_header_text, re.IGNORECASE)
    if m_tf:
        toks = [t.strip() for t in m_tf.group(1).split(",") if t.strip()]
        role = toks[0].upper() if toks else ""
        if role == "COPPER":
            lnum = 1
            pos_u = ""
            for t in toks[1:]:
                tu = t.upper()
                if tu.startswith("L") and tu[1:].isdigit():
                    lnum = int(tu[1:])
                elif tu in ("TOP", "BOT", "INR", "INNER", "BOTTOM"):
                    pos_u = tu
            if pos_u == "TOP" or lnum == 1:
                return ("copper", 1, "F.Cu")
            if pos_u in ("BOT", "BOTTOM"):
                return ("copper", 999 + lnum, "B.Cu")
            return ("copper", lnum, f"In{max(lnum - 1, 1)}.Cu")
        if role in ("PLATED", "NONPLATED"):
            return ("drill", 0, base)
        if role == "PROFILE":
            return ("profile", 0, "Edge.Cuts")
        return ("non_copper", 0, base)

    if ext in _EXCELLON_EXTS or parsed_header_text.lstrip().startswith("M48"):
        return ("drill", 0, base)
    if ext in _GERBER_NON_COPPER_EXTS:
        return ("profile" if ext in (".gm1", ".gml", ".gko") else "non_copper", 0, base)

    stem_toks = [t for t in re.split(r"[_\-.\s]+", stem_u) if t]
    stem_toks_alpha = [re.sub(r"\d+$", "", t) for t in stem_toks]
    if any(
        tag in stem_u
        for tag in ("EDGE_CUTS", "EDGE.CUTS", "OUTLINE", "PROFILE", "SOLDERMASK", "SILKSCREEN")
    ) or any(
        t in _GERBER_NON_COPPER_TOKENS or ta in _GERBER_NON_COPPER_TOKENS
        for t, ta in zip(stem_toks, stem_toks_alpha, strict=True)
    ):
        is_prof = any(t in stem_u for t in ("EDGE_CUTS", "EDGE.CUTS", "OUTLINE", "PROFILE")) or (
            any(t in ("BOARD", "EDGE", "CUTS") for t in stem_toks)
        )
        return ("profile" if is_prof else "non_copper", 0, base)

    if ext == ".gtl" or any(t in stem_toks for t in ("TOP", "L1")) or any(
        t in stem_u for t in ("F_CU", "F.CU")
    ):
        return ("copper", 1, "F.Cu")
    if ext == ".gbl" or any(t in stem_toks for t in ("BOT", "BOTTOM")) or any(
        t in stem_u for t in ("B_CU", "B.CU")
    ):
        return ("copper", 999, "B.Cu")
    m_in = re.search(r"(?:^|[_\-.\s])(?:IN|INNER|G|GP|L)(\d+)(?:$|[_\-.\s])", stem_u)
    if m_in:
        idx_i = int(m_in.group(1))
        return ("copper", idx_i + 1, f"In{idx_i}.Cu")
    if ext in _GERBER_COPPER_EXTS or "%ADD" in parsed_header_text or "%FS" in parsed_header_text:
        return ("copper", 50, Path(fname).stem)
    return ("ignore", 0, base)


def _auto_ports_and_finalize_cam_ir(
    *,
    name: str,
    fmt_tag: str,
    layers: Sequence[StackupLayer],
    layer_y_map: Mapping[str, float],
    raw_shapes_by_layer: Mapping[str, Sequence[Mapping[str, Any]]],
    vias: list[ViaCyl],
    antipads_raw: list[CircularAntipad],
    flashed_pads: list[dict[str, Any]],
    spec_dict: Mapping[str, Any],
    margin_x_m: float,
    odd_mirror_directive: bool = False,
    extra_meta: Mapping[str, Any] | None = None,
) -> LayoutDesignIR:
    """Shift coordinates into `[margin_x_m, x_span - margin_x_m] x [0, z_span]` & build ports."""
    xs: list[float] = []
    zs: list[float] = []
    for sh_list in raw_shapes_by_layer.values():
        for sh in sh_list:
            for px, pz in sh["outer"]:
                xs.append(float(px))
                zs.append(float(pz))
    for vv in vias:
        xs.extend([vv.x_m - vv.radius_m, vv.x_m + vv.radius_m])
        zs.extend([vv.z_m - vv.radius_m, vv.z_m + vv.radius_m])

    mx = max(float(margin_x_m), 0.0)
    x_off = (min(xs) - mx) if xs else 0.0
    z_off = min(zs) if zs else 0.0
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = (max(zs) - z_off) if zs else 0.01

    for vv in vias:
        vv.x_m -= x_off
        vv.z_m -= z_off
    for ap in antipads_raw:
        ap.x_m -= x_off
        ap.z_m -= z_off
    for fp in flashed_pads:
        fp["xz"] = (float(fp["xz"][0]) - x_off, float(fp["xz"][1]) - z_off)

    trace_polys: list[TracePoly] = []
    for layer_nm, sh_list in raw_shapes_by_layer.items():
        if layer_nm not in layer_y_map:
            continue
        ym = float(layer_y_map[layer_nm])
        for idx_s, sh in enumerate(sh_list):
            o_sh = [(float(px) - x_off, float(pz) - z_off) for px, pz in sh["outer"]]
            if len(o_sh) < 3:
                continue
            h_sh = [
                [(float(hx) - x_off, float(hz) - z_off) for hx, hz in h_r]
                for h_r in sh.get("holes", ())
                if len(h_r) >= 3
            ]
            net_nm = str(sh.get("net", ""))
            trace_polys.append(
                TracePoly(
                    name=f"{fmt_tag}_{layer_nm}_{idx_s}",
                    vertices_xz_m=o_sh,
                    y_m=ym,
                    cutouts_xz_m=h_sh,
                    net=net_nm,
                    layer_name=layer_nm,
                )
            )

    # Identify ground net / largest reference copper pour for auto-ports
    net_areas: dict[str, float] = {}
    for tp in trace_polys:
        area_tp = abs(_signed_ring_area(tp.vertices_xz_m))
        if tp.net:
            net_areas[tp.net] = net_areas.get(tp.net, 0.0) + area_tp
    gnd_nets = {nm for nm in net_areas if _is_gnd_net_name(nm)}
    if not gnd_nets and net_areas and len(net_areas) >= 2:
        gnd_nets = {max(net_areas, key=lambda k: net_areas[k])}
    primary_gnd = sorted(gnd_nets)[0] if gnd_nets else "GND"

    ports: list[AutoPortSpec] = []
    spec_ports = spec_dict.get("ports", [])
    if isinstance(spec_ports, list) and spec_ports:
        for idx_p, pd in enumerate(spec_ports, start=1):
            if "signal_xz_mm" in pd:
                s_xz = (
                    float(pd["signal_xz_mm"][0]) * 1e-3 - x_off,
                    float(pd["signal_xz_mm"][1]) * 1e-3 - z_off,
                )
            else:
                s_xz = (
                    float(pd["signal_xz_m"][0]) - x_off,
                    float(pd["signal_xz_m"][1]) - z_off,
                )
            if "ref_gnd_xz_mm" in pd:
                g_xz = (
                    float(pd["ref_gnd_xz_mm"][0]) * 1e-3 - x_off,
                    float(pd["ref_gnd_xz_mm"][1]) * 1e-3 - z_off,
                )
            elif "ref_gnd_xz_m" in pd:
                g_xz = (
                    float(pd["ref_gnd_xz_m"][0]) - x_off,
                    float(pd["ref_gnd_xz_m"][1]) - z_off,
                )
            else:
                g_xz = (s_xz[0], max(0.0, s_xz[1] - 0.5e-3))
            lnm_p = str(pd.get("layer_name", next(iter(layer_y_map), "F.Cu")))
            ym_p = float(pd.get("y_m", layer_y_map.get(lnm_p, 0.508e-3)))
            ports.append(
                AutoPortSpec(
                    port_id=int(pd.get("port_id", idx_p)),
                    name=str(pd.get("name", f"P{idx_p}")),
                    signal_net=str(pd.get("signal_net", f"SIG_{idx_p}")),
                    ref_gnd_net=str(pd.get("ref_gnd_net", primary_gnd)),
                    signal_xz_m=s_xz,
                    ref_gnd_xz_m=g_xz,
                    y_m=ym_p,
                    z0_ohm=float(pd.get("z0_ohm", 50.0)),
                    source="stackup_spec",
                    layer_name=lnm_p,
                )
            )

    # X2 connector flashed pads fallback
    if not ports and flashed_pads:
        by_c: dict[str, list[dict[str, Any]]] = {}
        for fp in flashed_pads:
            rdes = str(fp.get("refdes", "")).strip()
            if rdes.upper().startswith(("J", "P", "SMA", "ANT", "CON", "RF")):
                by_c.setdefault(rdes, []).append(fp)
        for cname, cpads in sorted(by_c.items()):
            sig_c = [p for p in cpads if p.get("net") not in gnd_nets][:1]
            gnd_c = [p for p in cpads if p.get("net") in gnd_nets]
            for sp in sig_c:
                s_xz = sp["xz"]
                g_xz = (
                    min(
                        gnd_c,
                        key=lambda g: (g["xz"][0] - s_xz[0]) ** 2 + (g["xz"][1] - s_xz[1]) ** 2,
                    )["xz"]
                    if gnd_c
                    else (s_xz[0], max(0.0, s_xz[1] - 0.5e-3))
                )
                lnm_p = str(sp.get("layer", next(iter(layer_y_map), "F.Cu")))
                ports.append(
                    AutoPortSpec(
                        port_id=len(ports) + 1,
                        name=f"P{len(ports) + 1}_{cname}",
                        signal_net=str(sp.get("net") or f"SIG_{cname}"),
                        ref_gnd_net=primary_gnd,
                        signal_xz_m=s_xz,
                        ref_gnd_xz_m=g_xz,
                        y_m=float(layer_y_map.get(lnm_p, 0.508e-3)),
                        z0_ohm=50.0,
                        source="gerber_x2_connector",
                        layer_name=lnm_p,
                    )
                )

    # Signal trace endpoint launch fallback (prefer top signal layer `y > 0` when multiple layers)
    if not ports and trace_polys:
        top_y = max(tp.y_m for tp in trace_polys)
        min_y = min(tp.y_m for tp in trace_polys)
        cand_polys = [
            tp
            for tp in trace_polys
            if tp.net not in gnd_nets and (top_y <= min_y + 1e-12 or tp.y_m > min_y + 1e-12)
        ]
        if not cand_polys:
            cand_polys = [tp for tp in trace_polys if tp.net not in gnd_nets] or trace_polys
        best_sig = max(cand_polys, key=lambda tp: abs(_signed_ring_area(tp.vertices_xz_m)))
        # Choose extreme endpoints along the longer span axis (X or Z)
        bxs = [p[0] for p in best_sig.vertices_xz_m]
        bzs = [p[1] for p in best_sig.vertices_xz_m]
        if (max(bxs) - min(bxs)) >= (max(bzs) - min(bzs)):
            v_p1 = min(best_sig.vertices_xz_m, key=lambda p: p[0])
            v_p2 = max(best_sig.vertices_xz_m, key=lambda p: p[0])
        else:
            v_p1 = min(best_sig.vertices_xz_m, key=lambda p: p[1])
            v_p2 = max(best_sig.vertices_xz_m, key=lambda p: p[1])
        ports.append(
            AutoPortSpec(
                port_id=1,
                name="P1_auto_launch",
                signal_net=best_sig.net or "SIG",
                ref_gnd_net=primary_gnd,
                signal_xz_m=v_p1,
                ref_gnd_xz_m=(v_p1[0], max(0.0, v_p1[1] - 0.5e-3)),
                y_m=float(best_sig.y_m),
                z0_ohm=50.0,
                source="auto_edge_launch",
                layer_name=best_sig.layer_name,
            )
        )
        if math.hypot(v_p2[0] - v_p1[0], v_p2[1] - v_p1[1]) > 1e-4:
            ports.append(
                AutoPortSpec(
                    port_id=2,
                    name="P2_auto_launch",
                    signal_net=best_sig.net or "SIG",
                    ref_gnd_net=primary_gnd,
                    signal_xz_m=v_p2,
                    ref_gnd_xz_m=(v_p2[0], max(0.0, v_p2[1] - 0.5e-3)),
                    y_m=float(best_sig.y_m),
                    z0_ohm=50.0,
                    source="auto_edge_launch",
                    layer_name=best_sig.layer_name,
                )
            )

    comp_pads_out: dict[str, list[dict[str, Any]]] = {}
    for fp in flashed_pads:
        rdes = str(fp.get("refdes", "")).strip()
        if rdes:
            lnm_c = str(fp.get("layer", ""))
            comp_pads_out.setdefault(rdes, []).append(
                {
                    "pad_num": str(fp.get("pad_num", "1")),
                    "xz": (float(fp["xz"][0]), float(fp["xz"][1])),
                    "y_m": float(layer_y_map.get(lnm_c, 0.0)),
                    "net": str(fp.get("net", "")),
                    "layer": lnm_c,
                }
            )

    meta: dict[str, Any] = {
        "format": fmt_tag,
        "x_offset_m": float(x_off),
        "z_offset_m": float(z_off),
        "margin_x_m": float(mx),
        "odd_mirror_directive": bool(odd_mirror_directive),
        "copper_layers": list(raw_shapes_by_layer.keys()),
    }
    if extra_meta:
        meta.update(extra_meta)

    return LayoutDesignIR(
        name=name,
        x_span_m=max(x_span, 1e-6),
        z_span_m=max(z_span, 1e-6),
        layers=list(layers),
        traces=[],
        vias=vias,
        trace_polys=trace_polys,
        antipads=antipads_raw,
        keepouts=[],
        lumped_elements=[],
        ports=ports,
        trace_segments=[],
        component_pads=comp_pads_out,
        source_meta=meta,
    )


def import_gerber_cam_job_to_layout_ir(
    cam_path_or_dir: str | Path,
    *,
    stackup_spec: Mapping[str, Any] | str | Path | None = None,
    copper_layers: Sequence[str] | None = None,
    simplify_tol_m: float = 1.0e-6,
    name: str | None = None,
    margin_x_m: float = 0.5e-3,
) -> LayoutDesignIR:
    """Import a Gerber RS-274X/X2 + Excellon `.drl` CAM directory, `.zip`, or single `.gbr` file.

    Zero rasterization: reconstructs exact copper polygons + holes via `i_overlay` `i64` booleans,
    parses optional `.gbrjob` dielectric stackup metadata, attaches plated drill barrels & `G85`
    routed slots, and subtracts non-plated drill cutouts across copper layers.
    """
    from rfauto_helm import _helm_core

    clean_fn = _helm_core.clean_layout_polygons_rs
    target = Path(cam_path_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Gerber/CAM path not found: {target}")

    raw_files: dict[str, str] = {}
    if target.is_dir():
        for fp in sorted(target.iterdir()):
            if fp.is_file() and fp.stat().st_size <= 64 * 1024 * 1024:
                raw_files[fp.name] = read_text_bom_safe(fp, errors="replace")
    elif target.suffix.lower() == ".zip":
        total_uncomp = 0
        with zipfile.ZipFile(target, "r") as zf:
            infos = zf.infolist()
            if len(infos) > 192:
                raise ValueError("CAM .zip archive exceeds 192-file safety limit")
            for zinfo in sorted(infos, key=lambda zi: zi.filename):
                if zinfo.is_dir():
                    continue
                rel_p = Path(zinfo.filename)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ValueError(f"Unsafe path in CAM .zip archive: {zinfo.filename!r}")
                total_uncomp += zinfo.file_size
                if total_uncomp > 64 * 1024 * 1024:
                    raise ValueError("CAM .zip uncompressed payload exceeds 64 MB safety limit")
                data = zf.read(zinfo)
                raw_files[rel_p.name] = decode_text_bytes(data, errors="replace")
    else:
        raw_files[target.name] = read_text_bom_safe(target, errors="replace")

    # Optional `.gbrjob` JSON stackup & file mapping auto-discovery
    gbrjob_spec: dict[str, Any] = {}
    file_to_layer_job: dict[str, str] = {}
    for fname, content in raw_files.items():
        if fname.lower().endswith(".gbrjob"):
            try:
                jobj = json.loads(content)
            except json.JSONDecodeError:
                continue
            diels_j: list[dict[str, Any]] = []
            for ms in jobj.get("MaterialStackup", []):
                if str(ms.get("Type", "")).upper() == "DIELECTRIC":
                    diels_j.append(
                        {
                            "name": str(ms.get("Name", f"diel_{len(diels_j) + 1}")),
                            "thickness_mm": float(ms.get("Thickness", 0.508)),
                            "eps_r": float(
                                ms.get("EpsilonR", ms.get("DielectricConstant", 3.48))
                            ),
                            "tan_delta": float(ms.get("LossTangent", 0.0037)),
                        }
                    )
            if diels_j:
                # `.gbrjob` lists Top -> Bottom; reverse to Bottom -> Top for `y = 0` at bottom
                gbrjob_spec["layers"] = list(reversed(diels_j))
            for fa in jobj.get("FilesAttributes", []):
                p_attr = str(fa.get("Path", ""))
                ff_attr = str(fa.get("FileFunction", ""))
                if p_attr and ff_attr.upper().startswith("COPPER"):
                    toks = [t.strip() for t in ff_attr.split(",")]
                    if any(t.upper() == "TOP" for t in toks):
                        file_to_layer_job[Path(p_attr).name] = "F.Cu"
                    elif any(t.upper() in ("BOT", "BOTTOM") for t in toks):
                        file_to_layer_job[Path(p_attr).name] = "B.Cu"
                    else:
                        for t in toks:
                            if t.upper().startswith("L") and t[1:].isdigit():
                                file_to_layer_job[Path(p_attr).name] = (
                                    f"In{max(int(t[1:]) - 1, 1)}.Cu"
                                )

    # Override file_to_layer from user stackup_spec if supplied
    user_file_map: dict[str, str] = {}
    if isinstance(stackup_spec, Mapping) and isinstance(
        stackup_spec.get("file_to_layer"), Mapping
    ):
        user_file_map = {str(k): str(v) for k, v in stackup_spec["file_to_layer"].items()}
    elif isinstance(stackup_spec, (str, Path)) and Path(stackup_spec).is_file():
        loaded_sp = json.loads(read_text_bom_safe(stackup_spec))
        if isinstance(loaded_sp.get("file_to_layer"), Mapping):
            user_file_map = {str(k): str(v) for k, v in loaded_sp["file_to_layer"].items()}

    explicit_cu_upper = (
        {s.strip().upper() for s in copper_layers if str(s).strip()}
        if copper_layers is not None
        else None
    )
    copper_entries: list[tuple[int, str, str, str]] = []  # (rank, layer_name, fname, text)
    drill_entries: list[tuple[str, str]] = []
    ignored_non_copper: list[str] = []
    for fname, content in raw_files.items():
        if fname.lower().endswith(".gbrjob"):
            continue
        f_stem_u = Path(fname).stem.upper()
        f_name_u = fname.upper()
        if explicit_cu_upper is not None and (
            f_name_u in explicit_cu_upper or f_stem_u in explicit_cu_upper
        ):
            mapped_lnm = user_file_map.get(fname, file_to_layer_job.get(fname, Path(fname).stem))
            copper_entries.append((len(copper_entries) + 1, mapped_lnm, fname, content))
            continue
        if fname in user_file_map:
            lnm_u = user_file_map[fname]
            if explicit_cu_upper is not None and lnm_u.upper() not in explicit_cu_upper:
                ignored_non_copper.append(fname)
                continue
            copper_entries.append((len(copper_entries) + 1, lnm_u, fname, content))
            continue
        kind, rank, lnm = _classify_gerber_cam_file(fname, content[:4096])
        if fname in file_to_layer_job:
            kind = "copper"
            lnm = file_to_layer_job[fname]
        if kind == "copper":
            if explicit_cu_upper is not None and lnm.upper() not in explicit_cu_upper:
                ignored_non_copper.append(fname)
                continue
            copper_entries.append((rank, lnm, fname, content))
        elif kind == "drill":
            drill_entries.append((fname, content))
        elif kind in ("non_copper", "profile"):
            ignored_non_copper.append(fname)

    if not copper_entries:
        hint = (
            f"; ignored non-copper files: {sorted(ignored_non_copper)}"
            if ignored_non_copper
            else ""
        )
        raise ValueError(
            f"No Gerber copper layers found in {target}{hint} "
            "(override explicitly with --copper-layers)"
        )

    copper_entries.sort(key=lambda item: (item[0], item[2]))
    # Ensure unique layer names in Top -> Bottom order
    ordered_cu_names: list[str] = []
    resolved_cu: list[tuple[str, str, str]] = []
    seen_lnm: set[str] = set()
    for _, lnm, fname, content in copper_entries:
        eff_lnm = lnm if lnm not in seen_lnm else f"{lnm}_{Path(fname).stem}"
        seen_lnm.add(eff_lnm)
        ordered_cu_names.append(eff_lnm)
        resolved_cu.append((eff_lnm, fname, content))

    eff_spec = stackup_spec if stackup_spec is not None else (gbrjob_spec or None)
    layer_y_map, layers_out, spec_d = _resolve_cam_stackup_spec(eff_spec, ordered_cu_names)

    raw_shapes_by_layer: dict[str, list[dict[str, Any]]] = {}
    flashed_pads_all: list[dict[str, Any]] = []
    odd_mirror_any = False

    for lnm, _fname, content in resolved_cu:
        parsed_g = parse_gerber_rs274x_layer(
            content, layer_name=lnm, simplify_tol_m=simplify_tol_m
        )
        raw_shapes_by_layer[lnm] = list(parsed_g["shapes"])
        flashed_pads_all.extend(parsed_g["flashed_pads"])
        if parsed_g["odd_mirror_directive"]:
            odd_mirror_any = True

    # Parse Excellon drill files -> attach PTH vias/slots & subtract NPTH cutouts
    cu_ys_top_to_bot = [float(layer_y_map[nm]) for nm in ordered_cu_names]
    y_min_cu = min(cu_ys_top_to_bot) if cu_ys_top_to_bot else 0.0
    y_max_cu = max(cu_ys_top_to_bot) if cu_ys_top_to_bot else 0.508e-3
    if y_max_cu <= y_min_cu + 1e-12:
        y_min_cu = 0.0
        y_max_cu = max((ly.y_top_m for ly in layers_out if ly.eps_r > 1.01), default=0.508e-3)

    vias: list[ViaCyl] = []
    antipads_out: list[CircularAntipad] = []
    npth_cutout_rings: list[list[tuple[float, float]]] = []

    def _span_to_y(span: tuple[int, int] | None) -> tuple[float, float]:
        if span is not None and len(cu_ys_top_to_bot) >= 2:
            i0 = min(max(span[0] - 1, 0), len(cu_ys_top_to_bot) - 1)
            i1 = min(max(span[1] - 1, 0), len(cu_ys_top_to_bot) - 1)
            y0, y1 = min(cu_ys_top_to_bot[i0], cu_ys_top_to_bot[i1]), max(
                cu_ys_top_to_bot[i0], cu_ys_top_to_bot[i1]
            )
            if y1 > y0 + 1e-12:
                return (y0, y1)
        return (y_min_cu, y_max_cu)

    for dfname, dcontent in drill_entries:
        parsed_d = parse_excellon_drill_file(dcontent, filename=dfname)
        for hit in parsed_d["hits"]:
            rad = 0.5 * max(float(hit["diam_m"]), 1e-6)
            hx, hz = float(hit["x_m"]), float(hit["z_m"])
            if hit["plated"]:
                vy0, vy1 = _span_to_y(hit["layer_span"])
                vias.append(
                    ViaCyl(
                        name=f"via_{len(vias)}",
                        x_m=hx,
                        z_m=hz,
                        y_bot_m=vy0,
                        y_top_m=vy1,
                        radius_m=rad,
                        n_sides=16,
                        net="",
                    )
                )
            else:
                npth_cutout_rings.append(_circle_ring_2d(hx, hz, rad, 16))
                for lnm_ap in ordered_cu_names:
                    antipads_out.append(
                        CircularAntipad(
                            name=f"npth_{len(antipads_out)}_{lnm_ap}",
                            x_m=hx,
                            z_m=hz,
                            y_m=float(layer_y_map[lnm_ap]),
                            radius_m=rad,
                            n_sides=16,
                        )
                    )
        for sl in parsed_d["slots"]:
            sx, sz = float(sl["x0_m"]), float(sl["z0_m"])
            ex, ez = float(sl["x1_m"]), float(sl["z1_m"])
            diam_s = max(float(sl["diam_m"]), 1e-6)
            slot_ring = _build_round_cap_segment_poly(sx, sz, ex, ez, diam_s, n_cap=8)
            if sl["plated"]:
                vy0, vy1 = _span_to_y(sl["layer_span"])
                # Sample plated slot barrel with end + midpoint via cylinders and annular copper
                for t_s in (0.0, 0.5, 1.0):
                    vias.append(
                        ViaCyl(
                            name=f"slot_via_{len(vias)}",
                            x_m=sx + t_s * (ex - sx),
                            z_m=sz + t_s * (ez - sz),
                            y_bot_m=vy0,
                            y_top_m=vy1,
                            radius_m=0.5 * diam_s,
                            n_sides=16,
                            net="",
                        )
                    )
            else:
                npth_cutout_rings.append(slot_ring)

    # Subtract NPTH drill holes / milled slots from every copper layer via `i_overlay`
    if npth_cutout_rings:
        clips_np = [[[float(p[0]), float(p[1])] for p in r] for r in npth_cutout_rings]
        for lnm, sh_list in list(raw_shapes_by_layer.items()):
            if not sh_list:
                continue
            new_sh_list: list[dict[str, Any]] = []
            for sh in sh_list:
                subj_sh = [[[float(p[0]), float(p[1])] for p in sh["outer"]]]
                h_sh = [[[float(p[0]), float(p[1])] for p in h] for h in sh.get("holes", ())]
                res = clean_fn(subj_sh, h_sh + clips_np, 1.0e-9, 1.0e-13, float(simplify_tol_m))
                for r_sh in res:
                    if len(r_sh["outer"]) >= 3:
                        new_sh_list.append(
                            {
                                "outer": [
                                    (float(pt[0]), float(pt[1])) for pt in r_sh["outer"].tolist()
                                ],
                                "holes": [
                                    [(float(pt[0]), float(pt[1])) for pt in hh.tolist()]
                                    for hh in r_sh["holes"]
                                    if len(hh) >= 3
                                ],
                                "net": sh.get("net", ""),
                            }
                        )
            raw_shapes_by_layer[lnm] = new_sh_list

    return _auto_ports_and_finalize_cam_ir(
        name=name or target.stem,
        fmt_tag="gerber_cam",
        layers=layers_out,
        layer_y_map=layer_y_map,
        raw_shapes_by_layer=raw_shapes_by_layer,
        vias=vias,
        antipads_raw=antipads_out,
        flashed_pads=flashed_pads_all,
        spec_dict=spec_d,
        margin_x_m=margin_x_m,
        odd_mirror_directive=odd_mirror_any,
        extra_meta={
            "n_drill_files": len(drill_entries),
            "ignored_non_copper_layers": sorted(ignored_non_copper),
        },
    )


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


def load_any_layout_or_cam_to_ir(
    layout_path_or_dir: str | Path,
    *,
    layer_y_map: Mapping[Any, float] | None = None,
    layers: Sequence[StackupLayer] | None = None,
    stackup_spec: Mapping[str, Any] | str | Path | None = None,
    copper_layers: Sequence[str] | None = None,
    name: str | None = None,
    margin_x_m: float | None = None,
    clean_boolean: bool | None = None,
    simplify_tol_m: float | None = None,
) -> LayoutDesignIR:
    """Unified clean-room loader for KiCad, IPC-2581, Gerber/CAM, DXF, GDSII, OASIS, or JSON."""
    lp = Path(layout_path_or_dir)
    if not lp.exists():
        raise FileNotFoundError(f"Layout or CAM path not found: {lp}")
    if lp.is_dir():
        return import_gerber_cam_job_to_layout_ir(
            lp,
            stackup_spec=stackup_spec,
            copper_layers=copper_layers,
            simplify_tol_m=1.0e-6 if simplify_tol_m is None else float(simplify_tol_m),
            name=name,
            margin_x_m=0.5e-3 if margin_x_m is None else float(margin_x_m),
        )
    suf = lp.suffix.lower()
    if suf == ".zip" or suf in _GERBER_COPPER_EXTS:
        return import_gerber_cam_job_to_layout_ir(
            lp,
            stackup_spec=stackup_spec,
            copper_layers=copper_layers,
            simplify_tol_m=1.0e-6 if simplify_tol_m is None else float(simplify_tol_m),
            name=name,
            margin_x_m=0.5e-3 if margin_x_m is None else float(margin_x_m),
        )
    if suf == ".dxf":
        return import_dxf_to_layout_ir(
            lp,
            stackup_spec=stackup_spec,
            copper_layers=copper_layers,
            simplify_tol_m=1.0e-6 if simplify_tol_m is None else float(simplify_tol_m),
            name=name,
            margin_x_m=0.5e-3 if margin_x_m is None else float(margin_x_m),
        )

    sp_dict: dict[str, Any] = {}
    if isinstance(stackup_spec, Mapping):
        sp_dict = dict(stackup_spec)
    elif isinstance(stackup_spec, (str, Path)) and Path(stackup_spec).is_file():
        loaded_sp = json.loads(read_text_bom_safe(stackup_spec))
        if isinstance(loaded_sp, Mapping):
            sp_dict = dict(loaded_sp)

    eff_layers_from_spec: list[StackupLayer] | None = None
    if layers is not None:
        eff_layers_from_spec = list(layers)
    elif isinstance(sp_dict.get("layers"), list) and sp_dict["layers"]:
        eff_layers_from_spec = [
            StackupLayer(
                name=str(ld.get("name", f"diel_{idx_s}")),
                y_bot_m=float(ld.get("y_bot_m", 0.0)),
                y_top_m=float(ld.get("y_top_m", float(ld.get("thickness_mm", 0.508)) * 1e-3)),
                eps_r=float(ld.get("eps_r", 3.48)),
                tan_delta=float(ld.get("tan_delta", 0.0037)),
                tag=int(ld.get("tag", idx_s + 1)),
            )
            for idx_s, ld in enumerate(sp_dict["layers"])
            if isinstance(ld, Mapping)
        ]
    eff_map_raw = (
        layer_y_map
        if layer_y_map is not None
        else (
            sp_dict.get("layer_y_map")
            if isinstance(sp_dict.get("layer_y_map"), Mapping)
            else None
        )
    )
    eff_margin = (
        float(margin_x_m)
        if margin_x_m is not None
        else (float(sp_dict["margin_x_m"]) if "margin_x_m" in sp_dict else None)
    )

    if suf == ".kicad_pcb":
        kc_map = {str(k): float(v) for k, v in eff_map_raw.items()} if eff_map_raw else None
        return import_kicad_pcb_to_layout_ir(
            lp,
            kc_map,
            eff_layers_from_spec,
            name=name or lp.stem,
            margin_x_m=0.0 if eff_margin is None else eff_margin,
            clean_boolean=clean_boolean,
            simplify_tol_m=0.0 if simplify_tol_m is None else float(simplify_tol_m),
        )
    if suf in (".xml", ".cvg", ".ipc2581"):
        ipc_map = {str(k): float(v) for k, v in eff_map_raw.items()} if eff_map_raw else None
        return import_ipc2581_to_layout_ir(
            lp,
            layer_y_map=ipc_map,
            layers=eff_layers_from_spec,
            name=name or lp.stem,
            margin_x_m=0.5e-3 if eff_margin is None else eff_margin,
            clean_boolean=True if clean_boolean is None else bool(clean_boolean),
            simplify_tol_m=2.0e-6 if simplify_tol_m is None else float(simplify_tol_m),
        )
    if suf in (".gds", ".gdsii"):
        eff_layers = (
            eff_layers_from_spec
            if eff_layers_from_spec is not None
            else [
                StackupLayer("sub", 0.0, 0.508e-3, eps_r=3.48, tan_delta=0.0037, tag=1),
                StackupLayer("air", 0.508e-3, 1.508e-3, eps_r=1.0, tan_delta=0.0, tag=2),
            ]
        )
        gds_map = (
            {int(k): float(v) for k, v in eff_map_raw.items()}
            if eff_map_raw is not None
            else {1: 0.508e-3, 2: 0.0}
        )
        return import_gdsii_to_layout_ir(
            lp,
            gds_map,
            eff_layers,
            name=name or lp.stem,
            margin_x_m=0.0 if eff_margin is None else eff_margin,
        )
    if suf in (".oas", ".oasis"):
        eff_layers = (
            eff_layers_from_spec
            if eff_layers_from_spec is not None
            else [
                StackupLayer("sub", 0.0, 0.508e-3, eps_r=3.48, tan_delta=0.0037, tag=1),
                StackupLayer("air", 0.508e-3, 1.508e-3, eps_r=1.0, tan_delta=0.0, tag=2),
            ]
        )
        oas_map = (
            {int(k): float(v) for k, v in eff_map_raw.items()}
            if eff_map_raw is not None
            else {1: 0.508e-3, 2: 0.0}
        )
        return import_oasis_to_layout_ir(
            lp,
            oas_map,
            eff_layers,
            name=name or lp.stem,
            margin_x_m=0.0 if eff_margin is None else eff_margin,
        )
    if suf == ".json":
        ir = LayoutDesignIR.from_json(read_text_bom_safe(lp))
        if not ir.source_meta:
            ir.source_meta = {"format": "layout_ir_json", "x_offset_m": 0.0, "z_offset_m": 0.0}
        return ir
    raise ValueError(
        f"Unsupported layout/CAM format {suf!r} (expected CAM dir/.zip/.gbr/.gtl/.gbl/.pho, "
        f".dxf, .kicad_pcb, .xml/.ipc2581, .gds, .oas, or LayoutDesignIR .json)"
    )


def _extract_ir_copper_layers_world(
    ir: LayoutDesignIR,
) -> tuple[
    list[dict[str, Any]],
    tuple[float, float, float, float],
    float,
    float,
]:
    """Extract canonical bottom-to-top copper layers + world-coordinate `(outers, holes)`."""
    x_off = float(ir.source_meta.get("x_offset_m", 0.0))
    z_off = float(ir.source_meta.get("z_offset_m", 0.0))

    # Group by rounded `y_m` (1 nm resolution) so equivalent planes across CAD vs CAM pair cleanly
    by_y: dict[int, dict[str, Any]] = {}

    # Also register any declared copper layers from `source_meta["copper_layers"]` even if empty
    declared_cu = ir.source_meta.get("copper_layers")
    if isinstance(declared_cu, list):
        # Map declared layer names to y_m if any polygon exists
        pass

    for tr in ir.traces:
        yk = int(round(float(tr.y_m) * 1.0e9))
        ent = by_y.setdefault(
            yk, {"y_m": float(tr.y_m), "names": set(), "outers": [], "holes": [], "polys": []}
        )
        if tr.layer_name:
            ent["names"].add(tr.layer_name)
        ring = [
            (tr.x_min_m + x_off, tr.z_min_m + z_off),
            (tr.x_max_m + x_off, tr.z_min_m + z_off),
            (tr.x_max_m + x_off, tr.z_max_m + z_off),
            (tr.x_min_m + x_off, tr.z_max_m + z_off),
        ]
        ent["outers"].append(ring)
        ent["polys"].append((ring, [], tr.net))

    for tp in ir.trace_polys:
        yk = int(round(float(tp.y_m) * 1.0e9))
        ent = by_y.setdefault(
            yk, {"y_m": float(tp.y_m), "names": set(), "outers": [], "holes": [], "polys": []}
        )
        if tp.layer_name:
            ent["names"].add(tp.layer_name)
        o_w = [(px + x_off, pz + z_off) for px, pz in tp.vertices_xz_m]
        h_w = [
            [(hx + x_off, hz + z_off) for hx, hz in hr]
            for hr in tp.cutouts_xz_m
            if len(hr) >= 3
        ]
        ent["outers"].append(o_w)
        ent["holes"].extend(h_w)
        ent["polys"].append((o_w, h_w, tp.net))

    ordered = [by_y[k] for k in sorted(by_y.keys())]
    for idx_l, ent in enumerate(ordered):
        names_sorted = sorted(ent["names"])
        ent["layer_name"] = names_sorted[0] if names_sorted else f"L{idx_l + 1}"

    all_xs = [p[0] for ent in ordered for r in ent["outers"] for p in r]
    all_zs = [p[1] for ent in ordered for r in ent["outers"] for p in r]
    if all_xs and all_zs:
        bbox = (min(all_xs), max(all_xs), min(all_zs), max(all_zs))
    else:
        bbox = (0.0, 0.0, 0.0, 0.0)
    return ordered, bbox, x_off, z_off


def verify_cam_layout_equivalence(
    ref_layout: LayoutDesignIR | str | Path,
    cand_cam: LayoutDesignIR | str | Path,
    *,
    stackup_spec: Mapping[str, Any] | str | Path | None = None,
    copper_layers: Sequence[str] | None = None,
    tol_hausdorff_um: float = 5.0,
    tol_xor_ratio: float = 1.0e-3,
    align_origin: str = "auto",
) -> dict[str, Any]:
    """Verify exact CAD-vs-CAM geometric & multi-layer DC net connectivity equivalence (`v2.3.0`).

    Performs 5 clean-room verification checks using Rust `i_overlay` `i64` exact booleans:
    1. Copper layer count parity (`layer_count_match`);
    2. Un-margined copper scale / unit factor check (`25.4x` inch-vs-mm, `1000x` um-vs-mm);
    3. Chirality / mirror-flip orientation check (`det = +1` vs `det = -1` X/Z reflection);
    4. Per-layer exact `i_overlay` `OverlayRule::Xor` area + exact boundary Hausdorff `µm`;
    5. Multi-layer plated-via DC net connectivity isomorphism (`shorts`, `opens`, `port_swaps`).
    """
    from rfauto_helm import _helm_core

    xor_fn = _helm_core.polygon_xor_and_hausdorff_rs
    lvs_fn = _helm_core.extract_dc_net_connectivity_rs

    ref_label = ref_layout.name if isinstance(ref_layout, LayoutDesignIR) else str(ref_layout)
    cand_label = cand_cam.name if isinstance(cand_cam, LayoutDesignIR) else str(cand_cam)

    ref_ir = (
        ref_layout
        if isinstance(ref_layout, LayoutDesignIR)
        else load_any_layout_or_cam_to_ir(ref_layout, stackup_spec=stackup_spec)
    )
    eff_cand_spec = stackup_spec
    if eff_cand_spec is None and not isinstance(cand_cam, LayoutDesignIR):
        eff_cand_spec = {
            "layers": [
                {
                    "name": ly.name,
                    "y_bot_m": ly.y_bot_m,
                    "y_top_m": ly.y_top_m,
                    "eps_r": ly.eps_r,
                    "tan_delta": ly.tan_delta,
                    "tag": ly.tag,
                }
                for ly in ref_ir.layers
            ]
        }
    cand_ir = (
        cand_cam
        if isinstance(cand_cam, LayoutDesignIR)
        else load_any_layout_or_cam_to_ir(
            cand_cam, stackup_spec=eff_cand_spec, copper_layers=copper_layers
        )
    )

    ref_layers, ref_bbox, ref_xoff, ref_zoff = _extract_ir_copper_layers_world(ref_ir)
    cand_layers, cand_bbox, cand_xoff, cand_zoff = _extract_ir_copper_layers_world(cand_ir)

    n_ref_cu = len(ref_layers)
    if isinstance(cand_ir.source_meta.get("copper_layers"), list):
        n_cand_declared = len(cand_ir.source_meta["copper_layers"])
        n_cand_cu = max(len(cand_layers), n_cand_declared)
    else:
        n_cand_cu = len(cand_layers)

    failure_reasons: list[str] = []
    layer_count_match = n_ref_cu == n_cand_cu
    if not layer_count_match:
        failure_reasons.append("layer_count_mismatch")

    ref_dx = max(ref_bbox[1] - ref_bbox[0], 1e-12)
    ref_dz = max(ref_bbox[3] - ref_bbox[2], 1e-12)
    cand_dx = max(cand_bbox[1] - cand_bbox[0], 1e-12)
    cand_dz = max(cand_bbox[3] - cand_bbox[2], 1e-12)
    scale_x = cand_dx / ref_dx
    scale_z = cand_dz / ref_dz

    known_unit_factors = (25.4, 1.0 / 25.4, 1000.0, 1.0e-3, 10.0, 0.1, 100.0, 0.01, 0.0254)
    suspected_unit_factor: float | None = None
    for uf in known_unit_factors:
        if abs(scale_x - uf) / uf <= 0.05 and abs(scale_z - uf) / uf <= 0.05:
            suspected_unit_factor = round(uf, 6)
            break

    tol_h_m = float(tol_hausdorff_um) * 1.0e-6
    scale_tol_x = max(0.02, 6.0 * tol_h_m / max(ref_dx, 1e-6))
    scale_tol_z = max(0.02, 6.0 * tol_h_m / max(ref_dz, 1e-6))
    scale_match = (
        suspected_unit_factor is None
        and abs(scale_x - 1.0) <= scale_tol_x
        and abs(scale_z - 1.0) <= scale_tol_z
    )
    if not scale_match:
        failure_reasons.append(
            "unit_scale_mismatch" if suspected_unit_factor is not None else "scale_mismatch"
        )

    # Coordinate origin alignment: keep exact world frame unless sheet origins differ by > 5 mm
    # or `ref_ir` had no recorded world offset (`format == "layout_ir_json"`).
    ref_cx = 0.5 * (ref_bbox[0] + ref_bbox[1])
    ref_cz = 0.5 * (ref_bbox[2] + ref_bbox[3])
    cand_cx = 0.5 * (cand_bbox[0] + cand_bbox[1])
    cand_cz = 0.5 * (cand_bbox[2] + cand_bbox[3])
    world_delta = math.hypot(cand_cx - ref_cx, cand_cz - ref_cz)
    use_bbox_align = align_origin == "bbox_center" or (
        align_origin == "auto"
        and (
            world_delta > 5.0e-3
            or ref_ir.source_meta.get("format") == "layout_ir_json"
            or cand_ir.source_meta.get("format") == "layout_ir_json"
        )
    )
    shift_cand_x = (ref_cx - cand_cx) if use_bbox_align else 0.0
    shift_cand_z = (ref_cz - cand_cz) if use_bbox_align else 0.0

    def _shift_rings(
        rings: Sequence[Sequence[tuple[float, float]]], dx_s: float, dz_s: float
    ) -> list[list[list[float]]]:
        return [[[float(px + dx_s), float(pz + dz_s)] for px, pz in r] for r in rings]

    def _mirror_rings(
        rings: Sequence[Sequence[Sequence[float]]], axis: str, cx_m: float, cz_m: float
    ) -> list[list[list[float]]]:
        out_m: list[list[list[float]]] = []
        for r in rings:
            if axis == "x":
                mr = [[2.0 * cx_m - pt[0], pt[1]] for pt in reversed(r)]
            else:
                mr = [[pt[0], 2.0 * cz_m - pt[1]] for pt in reversed(r)]
            out_m.append(mr)
        return out_m

    n_pairs = min(len(ref_layers), len(cand_layers))
    per_layer_reports: list[dict[str, Any]] = []
    max_hausdorff_um = 0.0
    max_xor_ratio = 0.0
    total_xor_area_m2 = 0.0
    total_ref_area_m2 = 0.0

    paired_arrays: list[
        tuple[
            list[list[list[float]]],
            list[list[list[float]]],
            list[list[list[float]]],
            list[list[list[float]]],
        ]
    ] = []

    for li in range(n_pairs):
        rl = ref_layers[li]
        cl = cand_layers[li]
        r_out = _shift_rings(rl["outers"], 0.0, 0.0)
        r_hol = _shift_rings(rl["holes"], 0.0, 0.0)
        c_out = _shift_rings(cl["outers"], shift_cand_x, shift_cand_z)
        c_hol = _shift_rings(cl["holes"], shift_cand_x, shift_cand_z)
        paired_arrays.append((r_out, r_hol, c_out, c_hol))

        res_l = xor_fn(r_out, c_out, r_hol, c_hol, 1.0e-9, 8, 25.0e-6)
        h_um = float(res_l["hausdorff_um"])
        x_rat = float(res_l["xor_ratio"])
        x_area = float(res_l["xor_area_m2"])
        max_hausdorff_um = max(max_hausdorff_um, h_um)
        max_xor_ratio = max(max_xor_ratio, x_rat)
        total_xor_area_m2 += x_area
        total_ref_area_m2 += float(res_l["ref_area_m2"])
        per_layer_reports.append(
            {
                "layer_index": li,
                "ref_layer": str(rl["layer_name"]),
                "cand_layer": str(cl["layer_name"]),
                "ref_area_m2": float(res_l["ref_area_m2"]),
                "cand_area_m2": float(res_l["cand_area_m2"]),
                "xor_area_m2": x_area,
                "xor_ratio": x_rat,
                "hausdorff_um": h_um,
                "directed_ref_to_cand_um": float(res_l["directed_ref_to_cand_um"]),
                "directed_cand_to_ref_um": float(res_l["directed_cand_to_ref_um"]),
                "empty_layer_mismatch": bool(res_l["empty_layer_mismatch"]),
                "top_islands": list(res_l["top_islands"]),
                "passed": (
                    not bool(res_l["empty_layer_mismatch"])
                    and h_um <= float(tol_hausdorff_um)
                    and x_rat <= float(tol_xor_ratio)
                ),
            }
        )

    # Chirality / mirror-flip orientation detection (`det = +1` vs `det = -1`)
    chirality_preserved = not bool(cand_ir.source_meta.get("odd_mirror_directive", False))
    mirror_axis: str | None = "x" if not chirality_preserved else None
    if chirality_preserved and scale_match and total_xor_area_m2 > 1e-14 and paired_arrays:
        for ax_try in ("x", "z"):
            refl_xor_sum = 0.0
            for r_out, r_hol, c_out, c_hol in paired_arrays:
                mc_out = _mirror_rings(c_out, ax_try, ref_cx, ref_cz)
                mc_hol = _mirror_rings(c_hol, ax_try, ref_cx, ref_cz)
                res_m = xor_fn(r_out, mc_out, r_hol, mc_hol, 1.0e-9, 1, 25.0e-6)
                refl_xor_sum += float(res_m["xor_area_m2"])
            if (
                refl_xor_sum <= 0.20 * total_xor_area_m2
                and refl_xor_sum <= 0.05 * max(total_ref_area_m2, 1e-12)
            ):
                chirality_preserved = False
                mirror_axis = ax_try
                break

    chirality_det = 1.0 if chirality_preserved else -1.0
    if not chirality_preserved:
        failure_reasons.append("chirality_mirror_flip")
    if any(bool(lr["empty_layer_mismatch"]) for lr in per_layer_reports):
        failure_reasons.append("empty_copper_layer")
    if max_hausdorff_um > float(tol_hausdorff_um):
        failure_reasons.append("hausdorff_exceeded")
    if max_xor_ratio > float(tol_xor_ratio):
        failure_reasons.append("xor_area_exceeded")

    # 5. Multi-layer plated-via DC net connectivity LVS isomorphism
    def _y_to_layer_idx(ym: float, layers_list: Sequence[Mapping[str, Any]]) -> int:
        if not layers_list:
            return 0
        return min(
            range(len(layers_list)),
            key=lambda idx_k: abs(float(layers_list[idx_k]["y_m"]) - ym),
        )

    # Collect probe terminals `(x_world, z_world, layer_idx, label, is_port_sig)` from `ref_ir`
    probes: list[tuple[float, float, int, str, bool]] = []
    if n_pairs >= 1:
        for p_spec in ref_ir.ports:
            l_idx = min(_y_to_layer_idx(p_spec.y_m, ref_layers), n_pairs - 1)
            sx_w = p_spec.signal_xz_m[0] + ref_xoff
            sz_w = p_spec.signal_xz_m[1] + ref_zoff
            probes.append((sx_w, sz_w, l_idx, f"{p_spec.name}.sig", True))
            gx_w = p_spec.ref_gnd_xz_m[0] + ref_xoff
            gz_w = p_spec.ref_gnd_xz_m[1] + ref_zoff
            # Only add ref_gnd probe if it actually lands on copper in `ref_ir`
            for o_r, h_r, _ in ref_layers[l_idx]["polys"]:
                if _point_in_shape_2d(gx_w, gz_w, o_r, h_r):
                    probes.append((gx_w, gz_w, l_idx, f"{p_spec.name}.gnd", False))
                    break
        for rdes, plist in sorted(ref_ir.component_pads.items()):
            for pd in plist:
                l_idx = min(_y_to_layer_idx(float(pd["y_m"]), ref_layers), n_pairs - 1)
                px_w = float(pd["xz"][0]) + ref_xoff
                pz_w = float(pd["xz"][1]) + ref_zoff
                probes.append((px_w, pz_w, l_idx, f"{rdes}.{pd['pad_num']}", False))
        # Always include 1 guaranteed interior probe per `ref` copper polygon so padless traces
        # and via-stitched multi-layer transitions are LVS-verified end-to-end!
        for li in range(n_pairs):
            for pi_idx, (o_r, h_r, net_r) in enumerate(ref_layers[li]["polys"]):
                ipt = _guaranteed_interior_point_2d(o_r, h_r)
                lbl = f"L{li + 1}_poly{pi_idx}" + (f"({net_r})" if net_r else "")
                probes.append((ipt[0], ipt[1], li, lbl, False))

    def _run_lvs_side(
        ir_side: LayoutDesignIR,
        layers_side: Sequence[Mapping[str, Any]],
        xoff_side: float,
        zoff_side: float,
        dx_align: float,
        dz_align: float,
    ) -> dict[str, Any]:
        p_outers: list[list[list[float]]] = []
        p_holes: list[list[list[list[float]]]] = []
        p_lidx: list[int] = []
        for li in range(min(len(layers_side), n_pairs)):
            for o_r, h_r, _ in layers_side[li]["polys"]:
                p_outers.append([[float(x + dx_align), float(z + dz_align)] for x, z in o_r])
                p_holes.append(
                    [[[float(x + dx_align), float(z + dz_align)] for x, z in hr] for hr in h_r]
                )
                p_lidx.append(li)
        vias_rows: list[list[float]] = []
        for vv in ir_side.vias:
            if not layers_side:
                continue
            pierced = [
                idx_l
                for idx_l in range(min(len(layers_side), n_pairs))
                if vv.y_bot_m - 1e-6 <= float(layers_side[idx_l]["y_m"]) <= vv.y_top_m + 1e-6
            ]
            if not pierced:
                pierced = [0, min(len(layers_side), n_pairs) - 1]
            vias_rows.append(
                [
                    float(vv.x_m + xoff_side + dx_align),
                    float(vv.z_m + zoff_side + dz_align),
                    float(max(vv.radius_m, 1e-6)),
                    float(min(pierced)),
                    float(max(pierced)),
                ]
            )
        terms_rows = [[float(pr[0]), float(pr[1]), float(pr[2])] for pr in probes]
        term_names = [f"T{ti}:{pr[3]}" for ti, pr in enumerate(probes)]
        lvs_res = dict(
            lvs_fn(
                p_outers,
                p_lidx,
                p_holes,
                None,
                vias_rows,
                None,
                terms_rows,
                term_names,
                None,
                1.0e-7,
            )
        )
        tc_map = dict(lvs_res["terminal_to_component"])
        lvs_res["terminal_component_ids"] = [int(tc_map.get(nm, -1)) for nm in term_names]
        return lvs_res

    if n_pairs >= 1:
        lvs_ref = _run_lvs_side(ref_ir, ref_layers, ref_xoff, ref_zoff, 0.0, 0.0)
        lvs_cand = _run_lvs_side(
            cand_ir, cand_layers, cand_xoff, cand_zoff, shift_cand_x, shift_cand_z
        )
        ref_tc: list[int] = [int(c) for c in lvs_ref["terminal_component_ids"]]
        cand_tc: list[int] = [int(c) for c in lvs_cand["terminal_component_ids"]]
    else:
        lvs_ref = {"n_components": 0, "floating_island_ids": []}
        lvs_cand = {"n_components": 0, "floating_island_ids": []}
        ref_tc = []
        cand_tc = []

    opens_list: list[dict[str, Any]] = []
    shorts_list: list[dict[str, Any]] = []
    port_swaps_list: list[dict[str, Any]] = []

    # Group terminals by reference connected component
    ref_comp_to_tids: dict[int, list[int]] = {}
    for tid, rc in enumerate(ref_tc):
        if rc >= 0:
            ref_comp_to_tids.setdefault(rc, []).append(tid)

    # Check OPENS: a reference connected component splits into >=2 cand components or misses copper
    for rc, tids in sorted(ref_comp_to_tids.items()):
        cand_cset = {cand_tc[t] for t in tids}
        if -1 in cand_cset or len(cand_cset) > 1:
            opens_list.append(
                {
                    "ref_component_id": rc,
                    "terminals": [probes[t][3] for t in tids],
                    "cand_component_ids": [cand_tc[t] for t in tids],
                }
            )

    # Check SHORTS: a candidate connected component merges >=2 distinct reference components
    cand_comp_to_ref_comps: dict[int, dict[int, list[str]]] = {}
    for tid, cc in enumerate(cand_tc):
        rc = ref_tc[tid]
        if cc >= 0 and rc >= 0:
            cand_comp_to_ref_comps.setdefault(cc, {}).setdefault(rc, []).append(probes[tid][3])
    for cc, rc_map in sorted(cand_comp_to_ref_comps.items()):
        if len(rc_map) > 1:
            shorts_list.append(
                {
                    "cand_component_id": cc,
                    "merged_ref_components": sorted(rc_map.keys()),
                    "terminals_by_ref_net": {str(k): v for k, v in sorted(rc_map.items())},
                }
            )

    # Check PORT SWAPS: port signal terminal connects to another port's reference body net
    port_tids = [i for i, pr in enumerate(probes) if pr[4] and ref_tc[i] >= 0]
    non_port_tids = [i for i, pr in enumerate(probes) if (not pr[4]) and ref_tc[i] >= 0]
    for pt_a in port_tids:
        for pt_b in port_tids:
            if pt_a >= pt_b or ref_tc[pt_a] == ref_tc[pt_b]:
                continue
            # Check if pt_a and pt_b swapped connectivity across their internal net bodies
            b_body = [t for t in non_port_tids if ref_tc[t] == ref_tc[pt_b]]
            a_body = [t for t in non_port_tids if ref_tc[t] == ref_tc[pt_a]]
            if (
                b_body
                and a_body
                and cand_tc[pt_a] >= 0
                and all(cand_tc[t] == cand_tc[pt_a] for t in b_body)
                and all(cand_tc[t] == cand_tc[pt_b] for t in a_body)
            ):
                port_swaps_list.append(
                    {"port_a": probes[pt_a][3], "port_b": probes[pt_b][3]}
                )

    ref_floating = len(lvs_ref.get("floating_island_ids", []))
    cand_floating = len(lvs_cand.get("floating_island_ids", []))
    extra_floating = max(0, cand_floating - ref_floating)

    lvs_passed = (
        layer_count_match
        and not opens_list
        and not shorts_list
        and not port_swaps_list
        and extra_floating == 0
    )
    if opens_list:
        failure_reasons.append("dc_lvs_open")
    if shorts_list:
        failure_reasons.append("dc_lvs_short")
    if port_swaps_list:
        failure_reasons.append("dc_lvs_port_swap")
    if extra_floating > 0:
        failure_reasons.append("dc_lvs_floating_copper_island")

    passed = (
        layer_count_match
        and scale_match
        and chirality_preserved
        and all(bool(lr["passed"]) for lr in per_layer_reports)
        and lvs_passed
    )

    dev_x = abs(float(scale_x) - 1.0)
    dev_z = abs(float(scale_z) - 1.0)
    scale_factor = float(scale_x) if dev_x >= dev_z else float(scale_z)
    scale_tol = (
        max(0.02, abs(scale_factor - 1.0) + 1.0e-6) if scale_match else 1.0e-6
    )
    geometric_equiv_spec: dict[str, Any] = {
        "expected_layer_count": max(1, int(n_ref_cu)),
        "actual_layer_count": int(n_cand_cu),
        "scale_factor": scale_factor,
        "scale_tol": scale_tol,
        "chirality_det": float(chirality_det),
        "hausdorff_um": float(max_hausdorff_um),
        "max_hausdorff_um": float(tol_hausdorff_um),
        "xor_ratio": min(float(max_xor_ratio), 1.0),
        "max_xor_ratio": min(float(tol_xor_ratio), 1.0),
    }

    return {
        "schema_version": "1.0",
        "passed": bool(passed),
        "status": "PASS" if passed else "FAIL",
        "ref_path": ref_label,
        "cand_path": cand_label,
        "ref_format": str(ref_ir.source_meta.get("format", "unknown")),
        "cand_format": str(cand_ir.source_meta.get("format", "unknown")),
        "ref_copper_layers": n_ref_cu,
        "cand_copper_layers": n_cand_cu,
        "layer_count_match": bool(layer_count_match),
        "scale_x": float(scale_x),
        "scale_z": float(scale_z),
        "scale_match": bool(scale_match),
        "suspected_unit_factor": suspected_unit_factor,
        "chirality_determinant": float(chirality_det),
        "chirality_preserved": bool(chirality_preserved),
        "mirror_axis": mirror_axis,
        "origin_aligned": bool(use_bbox_align),
        "tol_hausdorff_um": float(tol_hausdorff_um),
        "tol_xor_ratio": float(tol_xor_ratio),
        "max_hausdorff_um": float(max_hausdorff_um),
        "max_xor_ratio": float(max_xor_ratio),
        "total_xor_area_m2": float(total_xor_area_m2),
        "layers": per_layer_reports,
        "dc_lvs": {
            "passed": bool(lvs_passed),
            "ref_n_components": int(lvs_ref.get("n_components", 0)),
            "cand_n_components": int(lvs_cand.get("n_components", 0)),
            "n_terminals_checked": len(probes),
            "shorts": shorts_list,
            "opens": opens_list,
            "port_swaps": port_swaps_list,
            "ref_floating_islands": ref_floating,
            "cand_floating_islands": cand_floating,
            "extra_floating_islands": extra_floating,
        },
        "failure_reasons": failure_reasons,
        "geometric_equiv_spec": geometric_equiv_spec,
    }


__all__ = [
    "apply_kicad_layout_patch",
    "import_dxf_to_layout_ir",
    "import_gdsii_to_layout_ir",
    "import_gerber_cam_job_to_layout_ir",
    "import_ipc2581_to_layout_ir",
    "import_kicad_pcb_to_layout_ir",
    "import_oasis_to_layout_ir",
    "load_any_layout_or_cam_to_ir",
    "parse_excellon_drill_file",
    "parse_gerber_rs274x_layer",
    "parse_kicad_sexpr",
    "verify_cam_layout_equivalence",
    "write_gdsii_hierarchical",
    "write_gdsii_polygons",
    "write_gdsii_rectangles",
    "write_oasis_subset",
]
