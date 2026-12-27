"""Test-only binary GDSII and SEMI P39 OASIS subset stream writers (moved from production)."""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_OASIS_MAGIC = b"%SEMI-OASIS\r\n"


def _gds_record(rec_type: int, data_type: int, payload: bytes = b"") -> bytes:
    return struct.pack(">HBB", 4 + len(payload), rec_type, data_type) + payload


def _gds_str(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


def _encode_gds_real8(val: float) -> bytes:
    """Encode a finite IEEE float64 into IBM System/360 excess-64 base-16 GDSII real8."""
    v = float(val)
    if v == 0.0:
        return b"\x00" * 8
    sign_bit = 0x80 if v < 0.0 else 0
    av = abs(v)
    exp2 = math.floor(math.log2(av)) + 1
    exp16 = math.ceil(exp2 / 4)
    av *= 16.0 ** (-exp16)
    while av >= 1.0:
        av /= 16.0
        exp16 += 1
    while av < (1.0 / 16.0):
        av *= 16.0
        exp16 -= 1
    biased = exp16 + 64
    if not (0 <= biased <= 127):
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
    """Write a clean-room hierarchical GDSII binary stream supporting BOUNDARY/PATH/SREF/AREF."""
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
    return bytes([7]) + struct.pack("<d", float(val))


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
    u1 = (abs(ix) << 2) | (0x02 if ix < 0 else 0x00) | 0x01
    return _write_oasis_uint(u1) + _write_oasis_sint(iy)


def _write_oasis_point_list(deltas: Sequence[tuple[int, int]]) -> bytes:
    out = bytearray([4])
    out.extend(_write_oasis_uint(len(deltas)))
    for dx, dy in deltas:
        out.extend(_write_oasis_gdelta(dx, dy))
    return bytes(out)


def write_oasis_subset(
    out_path: str | Path,
    cells: Mapping[str, Mapping[str, Any]],
    *,
    dbu_per_um: float = 1000.0,
) -> Path:
    """Write a valid SEMI P39 OASIS binary subset stream for round-trip testing."""
    dbu_m = 1e-6 / float(dbu_per_um)
    buf = bytearray(_OASIS_MAGIC)
    buf.append(1)
    buf.extend(_write_oasis_str("1.0"))
    buf.extend(_write_oasis_real(float(dbu_per_um)))
    buf.extend(_write_oasis_uint(0))
    for _ in range(12):
        buf.extend(_write_oasis_uint(0))

    cell_ids: dict[str, int] = {}
    for idx, cname in enumerate(cells.keys()):
        cell_ids[cname] = idx
        buf.append(4)
        buf.extend(_write_oasis_str(cname))
        buf.extend(_write_oasis_uint(idx))

    for cname, spec in cells.items():
        buf.append(13)
        buf.extend(_write_oasis_uint(cell_ids[cname]))

        for layer, xm, zm, wm, hm in spec.get("rectangles", []):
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

    buf.append(2)
    buf.extend(_write_oasis_uint(0))
    buf.append(0)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(buf))
    return p
