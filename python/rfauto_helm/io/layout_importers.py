"""Opt-in pure-stdlib GDSII binary and KiCad `.kicad_pcb` S-expression Layout IR importers.

Zero third-party CAD / GPL dependencies: parses rectangle boundaries from GDSII streams
and `(segment ...)` / `(via ...)` primitives from KiCad `.kicad_pcb` text into the neutral
Apache-2.0 `LayoutDesignIR`.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Sequence
from pathlib import Path

from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    TracePoly,
    TraceRect,
    ViaCyl,
)


def _gds_record(rec_type: int, data_type: int, payload: bytes = b"") -> bytes:
    total = 4 + len(payload)
    return struct.pack(">HBB", total, rec_type, data_type) + payload


def _gds_str(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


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
        _gds_record(0x03, 0x05, struct.pack(">2d", 1.0 / dbu_per_unit, dbu_m)),  # UNITS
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
        _gds_record(0x03, 0x05, struct.pack(">2d", 1.0 / dbu_per_unit, dbu_m)),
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


def _parse_gds_real8(raw8: bytes) -> float:
    """Decode IBM/GDSII 8-byte floating-point value (base-16 exponent, bias 64)."""
    b0 = raw8[0]
    sign = -1.0 if (b0 & 0x80) else 1.0
    exp = (b0 & 0x7F) - 64
    mant = int.from_bytes(raw8[1:8], "big")
    if mant == 0:
        return 0.0
    return sign * (mant / float(1 << 56)) * (16.0**exp)


def import_gdsii_to_layout_ir(
    gds_path: str | Path,
    layer_y_map: dict[int, float],
    layers: list[StackupLayer],
    *,
    name: str = "gdsii_import",
    default_dbu_m: float = 1e-9,
    margin_x_m: float = 0.0,
) -> LayoutDesignIR:
    """Parse binary GDSII `BOUNDARY` records into a clean-room `LayoutDesignIR`."""
    raw = Path(gds_path).read_bytes()
    pos = 0
    in_boundary = False
    cur_layer = 0
    dbu_m = float(default_dbu_m)
    traces: list[TraceRect] = []
    trace_polys: list[TracePoly] = []
    xs: list[float] = []
    zs: list[float] = []

    while pos + 4 <= len(raw):
        length, rec_type, data_type = struct.unpack(">HBB", raw[pos : pos + 4])
        if length < 4 or pos + length > len(raw):
            break
        payload = raw[pos + 4 : pos + length]
        pos += length
        if rec_type == 0x03 and data_type == 0x05 and len(payload) == 16:
            try:
                cand = struct.unpack(">d", payload[8:16])[0]
                if 1e-13 <= cand <= 1e-3:
                    dbu_m = cand
                else:
                    cand_ibm = _parse_gds_real8(payload[8:16])
                    if 1e-13 <= cand_ibm <= 1e-3:
                        dbu_m = cand_ibm
            except struct.error:
                pass
        elif rec_type == 0x08:
            in_boundary = True
            cur_layer = 0
        elif rec_type == 0x0D and in_boundary and len(payload) == 2:
            cur_layer = int(struct.unpack(">H", payload)[0])
        elif rec_type == 0x10 and in_boundary and len(payload) >= 16:
            n_ints = len(payload) // 4
            ints = struct.unpack(f">{n_ints}i", payload[: n_ints * 4])
            px = [ints[i] * dbu_m for i in range(0, n_ints, 2)]
            pz = [ints[i] * dbu_m for i in range(1, n_ints, 2)]
            if cur_layer in layer_y_map and px and pz:
                ring = list(zip(px, pz, strict=True))
                if (
                    len(ring) >= 2
                    and abs(ring[0][0] - ring[-1][0]) + abs(ring[0][1] - ring[-1][1]) <= 1e-12
                ):
                    ring.pop()
                x0, x1 = min(px), max(px)
                z0, z1 = min(pz), max(pz)
                if _is_axis_aligned_rect(ring):
                    traces.append(
                        TraceRect(
                            name=f"gds_L{cur_layer}_{len(traces)}",
                            x_min_m=x0,
                            x_max_m=x1,
                            z_min_m=z0,
                            z_max_m=z1,
                            y_m=float(layer_y_map[cur_layer]),
                        )
                    )
                elif len(ring) >= 3:
                    trace_polys.append(
                        TracePoly(
                            name=f"gds_poly_L{cur_layer}_{len(trace_polys)}",
                            vertices_xz_m=ring,
                            y_m=float(layer_y_map[cur_layer]),
                        )
                    )
                xs.extend([x0, x1])
                zs.extend([z0, z1])
        elif rec_type == 0x11:
            in_boundary = False

    mx = max(float(margin_x_m), 0.0)
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = max(zs) - min(zs) if zs else 0.01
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


_SEG_RE = re.compile(
    r"\(segment\s+\(start\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)\s+"
    r"\(end\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)\s+"
    r"\(width\s+([-\d.eE+]+)\)\s+\(layer\s+\"([^\"]+)\"\)",
    re.DOTALL,
)
_VIA_RE = re.compile(
    r"\(via\s+\(at\s+([-\d.eE+]+)\s+([-\d.eE+]+)\)\s+"
    r"\(size\s+([-\d.eE+]+)\)\s+\(drill\s+([-\d.eE+]+)\)",
    re.DOTALL,
)


def import_kicad_pcb_to_layout_ir(
    pcb_path: str | Path,
    layer_y_map: dict[str, float],
    layers: list[StackupLayer],
    *,
    name: str = "kicad_import",
    margin_x_m: float = 0.0,
    via_y_span: tuple[float, float] | None = None,
) -> LayoutDesignIR:
    """Parse KiCad `.kicad_pcb` `(segment ...)` and `(via ...)` into `LayoutDesignIR`."""
    text = Path(pcb_path).read_text(encoding="utf-8")
    traces: list[TraceRect] = []
    trace_polys: list[TracePoly] = []
    vias: list[ViaCyl] = []
    xs: list[float] = []
    zs: list[float] = []

    y_lo = min(ly.y_bot_m for ly in layers)
    y_hi = max(ly.y_top_m for ly in layers)
    via_y0 = float(via_y_span[0]) if via_y_span is not None else y_lo
    via_y1 = float(via_y_span[1]) if via_y_span is not None else y_hi

    for m in _SEG_RE.finditer(text):
        x0, z0, x1, z1, width = (float(m.group(i)) * 1e-3 for i in range(1, 6))
        layer_nm = m.group(6)
        if layer_nm not in layer_y_map:
            continue
        hw = 0.5 * width
        dx = x1 - x0
        dz = z1 - z0
        seg_len = math.hypot(dx, dz)
        if abs(dx) <= 1e-12 or abs(dz) <= 1e-12 or seg_len <= 1e-12:
            xmin, xmax = min(x0, x1) - hw, max(x0, x1) + hw
            zmin, zmax = min(z0, z1) - hw, max(z0, z1) + hw
            traces.append(
                TraceRect(
                    name=f"seg_{layer_nm}_{len(traces)}",
                    x_min_m=xmin,
                    x_max_m=xmax,
                    z_min_m=zmin,
                    z_max_m=zmax,
                    y_m=float(layer_y_map[layer_nm]),
                )
            )
            xs.extend([xmin, xmax])
            zs.extend([zmin, zmax])
        else:
            # Angled trace segment (e.g. 45-deg mitered bend) -> oriented 4-corner TracePoly
            tx, tz = dx / seg_len, dz / seg_len
            nx_v, nz_v = -tz, tx
            corners = [
                (x0 - hw * tx - hw * nx_v, z0 - hw * tz - hw * nz_v),
                (x1 + hw * tx - hw * nx_v, z1 + hw * tz - hw * nz_v),
                (x1 + hw * tx + hw * nx_v, z1 + hw * tz + hw * nz_v),
                (x0 - hw * tx + hw * nx_v, z0 - hw * tz + hw * nz_v),
            ]
            trace_polys.append(
                TracePoly(
                    name=f"seg_poly_{layer_nm}_{len(trace_polys)}",
                    vertices_xz_m=corners,
                    y_m=float(layer_y_map[layer_nm]),
                )
            )
            xs.extend(c[0] for c in corners)
            zs.extend(c[1] for c in corners)

    for m in _VIA_RE.finditer(text):
        xv, zv, size_m, drill_m = (float(m.group(i)) * 1e-3 for i in range(1, 5))
        rad = 0.5 * max(drill_m, 0.5 * size_m)
        vias.append(
            ViaCyl(
                name=f"via_{len(vias)}",
                x_m=xv,
                z_m=zv,
                y_bot_m=via_y0,
                y_top_m=via_y1,
                radius_m=rad,
                n_sides=16,
            )
        )
        xs.extend([xv - rad, xv + rad])
        zs.extend([zv - rad, zv + rad])

    mx = max(float(margin_x_m), 0.0)
    x_off = (min(xs) - mx) if xs else 0.0
    z_off = min(zs) if zs else 0.0
    x_span = (max(xs) - min(xs) + 2.0 * mx) if xs else 0.01
    z_span = (max(zs) - z_off) if zs else 0.01
    for tr in traces:
        tr.x_min_m -= x_off
        tr.x_max_m -= x_off
        tr.z_min_m -= z_off
        tr.z_max_m -= z_off
    for tp in trace_polys:
        tp.vertices_xz_m = [(vx - x_off, vz - z_off) for vx, vz in tp.vertices_xz_m]
    for vv in vias:
        vv.x_m -= x_off
        vv.z_m -= z_off

    return LayoutDesignIR(
        name=name,
        x_span_m=max(x_span, 1e-6),
        z_span_m=max(z_span, 1e-6),
        layers=list(layers),
        traces=traces,
        vias=vias,
        trace_polys=trace_polys,
    )


__all__ = [
    "import_gdsii_to_layout_ir",
    "import_kicad_pcb_to_layout_ir",
    "write_gdsii_polygons",
    "write_gdsii_rectangles",
]
