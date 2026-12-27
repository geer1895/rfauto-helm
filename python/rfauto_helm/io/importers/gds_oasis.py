"""Pure-stdlib hierarchical GDSII and SEMI P39 OASIS subset importers/writers."""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_helm.io.importers.common import (
    _CellBoundary,
    _CellDef,
    _CellPath,
    _CellRef,
    _expand_hierarchy_to_layout_ir,
    _make_affine,
)
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
)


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

