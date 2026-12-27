"""Pure-stdlib hierarchical GDSII and SEMI P39 OASIS subset importers/writers."""

from __future__ import annotations

import struct
from pathlib import Path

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

