"""Clean-room ISO-10303-21 (STEP AP214/AP203) 3D B-Rep topology importer (Wave W19 / C-370-1).

100% Apache-2.0 pure Python + NumPy implementation with ZERO GPL ``CGAL`` and ZERO
LGPL ``OpenCASCADE`` (OCCT) code. Parses the ISO-10303-21 entity graph:
  - ``CARTESIAN_POINT``, ``DIRECTION``, ``AXIS2_PLACEMENT_3D``, ``VERTEX_POINT``
  - ``LINE``, ``VECTOR``, ``CIRCLE``, ``EDGE_CURVE``, ``ORIENTED_EDGE``
  - ``EDGE_LOOP``, ``FACE_OUTER_BOUND``, ``FACE_BOUND``
  - ``PLANE``, ``CYLINDRICAL_SURFACE``, ``SPHERICAL_SURFACE``
  - ``ADVANCED_FACE``, ``CLOSED_SHELL``, ``MANIFOLD_SOLID_BREP``

Reconstructs an outward-oriented closed surface triangle mesh alongside extracted
analytic surface primitives (planes, cylinders, spheres) and strict topological
validation (dangling references, open/non-manifold edges, Euler characteristic,
and signed volume). Raises ``StepImportError`` on malformed, non-closed, or
dangling-reference STEP payloads.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class StepImportError(ValueError):
    """Raised when an ISO-10303-21 STEP payload is malformed, open, or has dangling refs."""


@dataclass(slots=True)
class StepEntity:
    """Single parsed ISO-10303-21 DATA entity."""

    eid: int
    etype: str
    args: list[Any]
    raw: str


_SI_PREFIX_TO_METERS: dict[str, float] = {
    "MILLI": 1.0e-3,
    "MICRO": 1.0e-6,
    "CENTI": 1.0e-2,
    "DECI": 1.0e-1,
    "KILO": 1.0e3,
    "NANO": 1.0e-9,
}


def _strip_step_comments(text: str) -> str:
    """Strip ISO-10303-21 ``/* ... */`` block comments outside string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                in_str = False
            i += 1
            continue
        if ch == "'":
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end < 0:
                raise StepImportError("Unterminated /* comment in STEP payload")
            i = end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level(arg_str: str) -> list[str]:
    """Split a STEP argument list on top-level commas, respecting quotes & nested parens."""
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str = False
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if in_str:
            cur.append(ch)
            if ch == "'":
                if i + 1 < n and arg_str[i + 1] == "'":
                    cur.append("'")
                    i += 2
                    continue
                in_str = False
            i += 1
            continue
        if ch == "'":
            in_str = True
            cur.append(ch)
        elif ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise StepImportError(f"Unbalanced parentheses in STEP arguments: {arg_str!r}")
            cur.append(ch)
        elif ch == "," and depth == 0:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if depth != 0 or in_str:
        raise StepImportError(f"Unclosed parentheses or string in STEP arguments: {arg_str!r}")
    tail = "".join(cur).strip()
    if tail or items:
        items.append(tail)
    return items


def _parse_step_value(token: str) -> Any:
    """Parse a single STEP token into Python primitive, tuple, or ``('#ref', id)``."""
    s = token.strip()
    if not s or s == "$":
        return None
    if s == "*":
        return "*"
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    if s.startswith("#") and s[1:].isdigit():
        return ("#ref", int(s[1:]))
    if s == ".T.":
        return True
    if s == ".F.":
        return False
    if s.startswith(".") and s.endswith(".") and len(s) >= 2:
        return s[1:-1].upper()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if not inner:
            return ()
        return tuple(_parse_step_value(part) for part in _split_top_level(inner))
    # Numeric literal (strictly reject NaN / Inf)
    low = s.lower()
    if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"):
        raise StepImportError(f"Non-finite STEP numeric literal: {s!r}")
    try:
        if any(c in s for c in (".", "e", "E")):
            val = float(s)
            if not math.isfinite(val):
                raise StepImportError(f"Non-finite STEP float: {s!r}")
            return val
        return int(s)
    except ValueError:
        return s


def _split_statements(data_section: str) -> list[str]:
    """Split DATA section into semicolon-terminated entity statements respecting quotes."""
    stmts: list[str] = []
    cur: list[str] = []
    in_str = False
    i = 0
    n = len(data_section)
    while i < n:
        ch = data_section[i]
        if in_str:
            cur.append(ch)
            if ch == "'":
                if i + 1 < n and data_section[i + 1] == "'":
                    cur.append("'")
                    i += 2
                    continue
                in_str = False
            i += 1
            continue
        if ch == "'":
            in_str = True
            cur.append(ch)
        elif ch == ";":
            stmt = "".join(cur).strip()
            if stmt:
                stmts.append(stmt)
            cur = []
        else:
            cur.append(ch)
        i += 1
    if in_str:
        raise StepImportError("Unterminated string literal in STEP DATA section")
    return stmts


def _collect_refs_in_value(val: Any, out: set[int]) -> None:
    if isinstance(val, tuple):
        if len(val) == 2 and val[0] == "#ref" and isinstance(val[1], int):
            out.add(val[1])
            return
        for item in val:
            _collect_refs_in_value(item, out)
    elif isinstance(val, list):
        for item in val:
            _collect_refs_in_value(item, out)


def parse_step_entities(step_text: str) -> dict[str, Any]:
    """Parse ISO-10303-21 STEP ASCII text into a validated entity dictionary."""
    clean = _strip_step_comments(step_text)
    if "ISO-10303-21;" not in clean or "END-ISO-10303-21;" not in clean:
        raise StepImportError("Missing ISO-10303-21 header/footer markers")
    if re.search(r"\b(?:NaN|INF|Infinity)\b", clean, flags=re.IGNORECASE):
        raise StepImportError("Non-finite numeric token detected in STEP text")

    m_data = re.search(r"DATA\s*;(.*?)ENDSEC\s*;", clean, flags=re.DOTALL | re.IGNORECASE)
    if m_data is None:
        raise StepImportError("Missing DATA; ... ENDSEC; section in STEP text")

    data_body = m_data.group(1)
    entities: dict[int, StepEntity] = {}
    referenced_ids: set[int] = set()
    unit_scale_to_m = 1.0e-3  # Default AP214 mechanical unit = mm unless SI_UNIT states otherwise
    unit_name = "MILLI_METRE"

    for stmt in _split_statements(data_body):
        m_ent = re.match(r"^#(\d+)\s*=\s*(.+)$", stmt, flags=re.DOTALL)
        if not m_ent:
            raise StepImportError(f"Malformed STEP DATA statement: {stmt[:80]!r}")
        eid = int(m_ent.group(1))
        rhs = m_ent.group(2).strip()

        # Complex entity instance: (LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))
        if rhs.startswith("(") and rhs.endswith(")"):
            for r in re.findall(r"#(\d+)", rhs):
                referenced_ids.add(int(r))
            m_si = re.search(
                r"SI_UNIT\s*\(\s*(\.[A-Z]+\.|\$)\s*,\s*\.METRE\.\s*\)",
                rhs,
                flags=re.IGNORECASE,
            )
            if m_si:
                pref = m_si.group(1).strip(".").upper()
                if pref == "$":
                    unit_scale_to_m = 1.0
                    unit_name = "METRE"
                elif pref in _SI_PREFIX_TO_METERS:
                    unit_scale_to_m = _SI_PREFIX_TO_METERS[pref]
                    unit_name = f"{pref}_METRE"
            entities[eid] = StepEntity(eid=eid, etype="COMPLEX_ENTITY", args=[], raw=rhs)
            continue

        m_call = re.match(r"^([A-Z0-9_]+)\s*\((.*)\)$", rhs, flags=re.DOTALL | re.IGNORECASE)
        if not m_call:
            raise StepImportError(f"Unrecognized STEP entity syntax at #{eid}: {rhs[:80]!r}")
        etype = m_call.group(1).upper()
        arg_tokens = _split_top_level(m_call.group(2).strip())
        parsed_args = [_parse_step_value(tok) for tok in arg_tokens] if arg_tokens else []
        _collect_refs_in_value(parsed_args, referenced_ids)

        if etype == "SI_UNIT" and len(parsed_args) >= 2 and parsed_args[1] == "METRE":
            pref = parsed_args[0]
            if pref is None:
                unit_scale_to_m = 1.0
                unit_name = "METRE"
            elif isinstance(pref, str) and pref in _SI_PREFIX_TO_METERS:
                unit_scale_to_m = _SI_PREFIX_TO_METERS[pref]
                unit_name = f"{pref}_METRE"

        entities[eid] = StepEntity(eid=eid, etype=etype, args=parsed_args, raw=rhs)

    dangling_refs = sorted(referenced_ids - set(entities.keys()))
    if dangling_refs:
        raise StepImportError(f"STEP payload has dangling entity references: {dangling_refs[:10]}")
    if not entities:
        raise StepImportError("STEP DATA section contains zero entities")

    return {
        "entities": entities,
        "dangling_refs": dangling_refs,
        "unit_scale_to_m": unit_scale_to_m,
        "unit_name": unit_name,
    }


def _deref(
    entities: dict[int, StepEntity], val: Any, expected_types: tuple[str, ...] | None = None
) -> StepEntity:
    if not (isinstance(val, tuple) and len(val) == 2 and val[0] == "#ref"):
        raise StepImportError(f"Expected entity reference, got {val!r}")
    eid = int(val[1])
    if eid not in entities:
        raise StepImportError(f"Dangling STEP reference #{eid}")
    ent = entities[eid]
    if expected_types is not None and ent.etype not in expected_types:
        raise StepImportError(
            f"Entity #{eid} has type {ent.etype!r}, expected one of {expected_types}"
        )
    return ent


def _as_vec3(val: Any, context: str) -> np.ndarray:
    if not (isinstance(val, tuple) and len(val) == 3):
        raise StepImportError(f"Expected 3-tuple coordinates for {context}, got {val!r}")
    arr = np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise StepImportError(f"Non-finite 3D coordinates in {context}")
    return arr


def _extract_axis2(entities: dict[int, StepEntity], ref_val: Any) -> dict[str, Any]:
    ax = _deref(entities, ref_val, ("AXIS2_PLACEMENT_3D",))
    if len(ax.args) < 2:
        raise StepImportError(f"Invalid AXIS2_PLACEMENT_3D #{ax.eid}")
    loc_ent = _deref(entities, ax.args[1], ("CARTESIAN_POINT",))
    origin = _as_vec3(loc_ent.args[1], f"CARTESIAN_POINT #{loc_ent.eid}")
    if len(ax.args) >= 3 and ax.args[2] is not None:
        axis_ent = _deref(entities, ax.args[2], ("DIRECTION",))
        axis_v = _as_vec3(axis_ent.args[1], f"DIRECTION #{axis_ent.eid}")
        axis_norm = float(np.linalg.norm(axis_v))
        axis_v = axis_v / axis_norm if axis_norm > 1.0e-15 else np.array([0.0, 0.0, 1.0])
    else:
        axis_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if len(ax.args) >= 4 and ax.args[3] is not None:
        ref_ent = _deref(entities, ax.args[3], ("DIRECTION",))
        ref_v = _as_vec3(ref_ent.args[1], f"DIRECTION #{ref_ent.eid}")
        ref_norm = float(np.linalg.norm(ref_v))
        ref_v = ref_v / ref_norm if ref_norm > 1.0e-15 else np.array([1.0, 0.0, 0.0])
    else:
        ref_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return {"origin": origin, "axis": axis_v, "ref_dir": ref_v}


def _surface_to_primitive(
    entities: dict[int, StepEntity],
    surf_ref: Any,
    unit_scale_to_m: float,
) -> dict[str, Any]:
    ent = _deref(entities, surf_ref, ("PLANE", "CYLINDRICAL_SURFACE", "SPHERICAL_SURFACE"))
    ax2 = _extract_axis2(entities, ent.args[1])
    origin_native = ax2["origin"]
    origin_m = origin_native * unit_scale_to_m
    axis = ax2["axis"]

    if ent.etype == "PLANE":
        return {
            "eid": ent.eid,
            "kind": "plane",
            "origin_native": origin_native.tolist(),
            "origin_m": origin_m.tolist(),
            "normal": axis.tolist(),
            "curved_snap_spec": None,
        }

    radius_native = float(ent.args[2])
    if radius_native <= 0.0:
        raise StepImportError(f"Non-positive radius on {ent.etype} #{ent.eid}: {radius_native}")
    radius_m = radius_native * unit_scale_to_m

    if ent.etype == "CYLINDRICAL_SURFACE":
        # Map axis-aligned cylinder directly to curved_snap.py spec
        abs_ax = np.abs(axis)
        snap_spec: tuple[str, list[float]] | None = None
        tol_m = max(1.0e-4 * radius_m, 1.0e-6)
        if abs_ax[2] > 0.999:
            snap_spec = ("cylinder_z", [float(origin_m[0]), float(origin_m[1]), radius_m, tol_m])
        elif abs_ax[1] > 0.999:
            snap_spec = ("cylinder_y", [float(origin_m[0]), float(origin_m[2]), radius_m, tol_m])
        elif abs_ax[0] > 0.999:
            snap_spec = ("cylinder_x", [float(origin_m[1]), float(origin_m[2]), radius_m, tol_m])
        return {
            "eid": ent.eid,
            "kind": "cylinder",
            "origin_native": origin_native.tolist(),
            "origin_m": origin_m.tolist(),
            "axis": axis.tolist(),
            "radius_native": radius_native,
            "radius_m": radius_m,
            "curved_snap_spec": snap_spec,
        }

    # SPHERICAL_SURFACE
    tol_m = max(1.0e-4 * radius_m, 1.0e-6)
    snap_spec_s = (
        "sphere",
        [float(origin_m[0]), float(origin_m[1]), float(origin_m[2]), radius_m, tol_m],
    )
    return {
        "eid": ent.eid,
        "kind": "sphere",
        "origin_native": origin_native.tolist(),
        "origin_m": origin_m.tolist(),
        "radius_native": radius_native,
        "radius_m": radius_m,
        "curved_snap_spec": snap_spec_s,
    }


def _triangulate_loop_3d(loop_vids: list[int], verts: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate a planar/convex or simple 3D polygon loop preserving loop winding."""
    m = len(loop_vids)
    if m < 3:
        raise StepImportError(f"Face loop has fewer than 3 vertices ({m})")
    if m == 3:
        return [(loop_vids[0], loop_vids[1], loop_vids[2])]

    # Project onto Newell average plane and perform clean-room ear clipping
    pts = verts[np.asarray(loop_vids, dtype=np.int64)]
    normal = np.zeros(3, dtype=np.float64)
    for i in range(m):
        p_cur = pts[i]
        p_nxt = pts[(i + 1) % m]
        normal[0] += (p_cur[1] - p_nxt[1]) * (p_cur[2] + p_nxt[2])
        normal[1] += (p_cur[2] - p_nxt[2]) * (p_cur[0] + p_nxt[0])
        normal[2] += (p_cur[0] - p_nxt[0]) * (p_cur[1] + p_nxt[1])
    n_norm = float(np.linalg.norm(normal))
    if n_norm <= 1.0e-18:
        # Degenerate normal -> fan fallback
        return [(loop_vids[0], loop_vids[i], loop_vids[i + 1]) for i in range(1, m - 1)]
    n_hat = normal / n_norm

    ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(n_hat, ref)
    u_ax /= float(np.linalg.norm(u_ax))
    v_ax = np.cross(n_hat, u_ax)
    pts2 = np.column_stack([(pts - pts[0]) @ u_ax, (pts - pts[0]) @ v_ax])

    # Ear clipping preserving CCW winding in projected (u, v)
    def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def _in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        c1 = _cross2(a, b, p)
        c2 = _cross2(b, c, p)
        c3 = _cross2(c, a, p)
        return c1 >= -1.0e-12 and c2 >= -1.0e-12 and c3 >= -1.0e-12

    idx = list(range(m))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < m * m:
        guard += 1
        clipped = False
        k_len = len(idx)
        for i in range(k_len):
            ip, ic, inx = idx[(i - 1) % k_len], idx[i], idx[(i + 1) % k_len]
            pa, pb, pc = pts2[ip], pts2[ic], pts2[inx]
            if _cross2(pa, pb, pc) <= 1.0e-14:
                continue
            blocked = any(_in_tri(pts2[j], pa, pb, pc) for j in idx if j not in (ip, ic, inx))
            if not blocked:
                tris.append((loop_vids[ip], loop_vids[ic], loop_vids[inx]))
                idx.pop(i)
                clipped = True
                break
        if not clipped:
            break
    if len(idx) == 3:
        tris.append((loop_vids[idx[0]], loop_vids[idx[1]], loop_vids[idx[2]]))
    elif len(idx) > 3:
        for i in range(1, len(idx) - 1):
            tris.append((loop_vids[idx[0]], loop_vids[idx[i]], loop_vids[idx[i + 1]]))
    return tris


def import_step_brep(
    step_text: str,
    *,
    require_watertight: bool = True,
    auto_orient_outward: bool = False,
) -> dict[str, Any]:
    """Import an ISO-10303-21 STEP AP214/AP203 B-Rep string into a validated 3D surface mesh.

    Returns
    -------
    dict with keys:
      - ``vertices_native``: ``(V, 3)`` float64 in native STEP units (typically mm)
      - ``vertices_m``: ``(V, 3)`` float64 in SI meters
      - ``triangles``: ``(T, 3)`` int64 consistently oriented surface triangles
      - ``face_surface_indices``: ``(T,)`` int64 mapping each triangle to its analytic surface
      - ``analytic_surfaces``: list of extracted surface primitive dicts (plane/cylinder/sphere)
      - ``curved_snap_specs``: deduplicated list of ``(kind, params)`` specs for ``curved_snap``
      - ``unit_scale_to_m``, ``unit_name``, ``solid_names``
      - ``watertight``, ``n_open_edges``, ``n_nonmanifold_edges``, ``euler_characteristic``
      - ``volume_native``, ``volume_m3``, ``bbox_min_native``, ``bbox_max_native``,
        ``bbox_min_m``, ``bbox_max_m``, ``dangling_refs``, ``n_entities``
    """
    parsed = parse_step_entities(step_text)
    entities: dict[int, StepEntity] = parsed["entities"]
    unit_scale: float = float(parsed["unit_scale_to_m"])

    # Locate MANIFOLD_SOLID_BREP solids (or fallback CLOSED_SHELLs)
    solids = [e for e in entities.values() if e.etype == "MANIFOLD_SOLID_BREP"]
    shell_refs: list[tuple[str, Any]] = []
    if solids:
        for s_ent in solids:
            if len(s_ent.args) < 2:
                raise StepImportError(f"Malformed MANIFOLD_SOLID_BREP #{s_ent.eid}")
            shell_refs.append((str(s_ent.args[0] or f"solid_{s_ent.eid}"), s_ent.args[1]))
    else:
        shells = [e for e in entities.values() if e.etype == "CLOSED_SHELL"]
        if not shells:
            raise StepImportError("STEP payload contains no MANIFOLD_SOLID_BREP or CLOSED_SHELL")
        for sh in shells:
            shell_refs.append((str(sh.args[0] or f"shell_{sh.eid}"), ("#ref", sh.eid)))

    # Map unique VERTEX_POINT (or identical CARTESIAN_POINT coords) to contiguous vertex indices
    vp_to_vid: dict[int, int] = {}
    coord_key_to_vid: dict[tuple[float, float, float], int] = {}
    verts_list: list[np.ndarray] = []

    def _get_vid(vp_ref: Any) -> int:
        vp_ent = _deref(entities, vp_ref, ("VERTEX_POINT",))
        if vp_ent.eid in vp_to_vid:
            return vp_to_vid[vp_ent.eid]
        cp_ent = _deref(entities, vp_ent.args[1], ("CARTESIAN_POINT",))
        xyz = _as_vec3(cp_ent.args[1], f"CARTESIAN_POINT #{cp_ent.eid}")
        # Preserve exact float64 coordinates while merging exact-coordinate duplicate VERTEX_POINTs
        ckey = (round(float(xyz[0]), 12), round(float(xyz[1]), 12), round(float(xyz[2]), 12))
        if ckey in coord_key_to_vid:
            vid = coord_key_to_vid[ckey]
        else:
            vid = len(verts_list)
            verts_list.append(xyz)
            coord_key_to_vid[ckey] = vid
        vp_to_vid[vp_ent.eid] = vid
        return vid

    tris_list: list[tuple[int, int, int]] = []
    face_surf_ids: list[int] = []
    analytic_surfaces: list[dict[str, Any]] = []
    surf_eid_to_idx: dict[int, int] = {}
    curved_snap_specs: list[tuple[str, list[float]]] = []
    seen_snap: set[tuple[str, tuple[float, ...]]] = set()
    solid_names: list[str] = []

    for s_name, sh_ref in shell_refs:
        solid_names.append(s_name)
        sh_ent = _deref(entities, sh_ref, ("CLOSED_SHELL",))
        if len(sh_ent.args) < 2 or not isinstance(sh_ent.args[1], tuple) or not sh_ent.args[1]:
            raise StepImportError(f"CLOSED_SHELL #{sh_ent.eid} has no faces")

        for face_ref in sh_ent.args[1]:
            f_ent = _deref(entities, face_ref, ("ADVANCED_FACE",))
            if len(f_ent.args) < 4:
                raise StepImportError(f"Malformed ADVANCED_FACE #{f_ent.eid}")
            bounds_tuple = f_ent.args[1]
            surf_ref = f_ent.args[2]
            face_same_sense = bool(f_ent.args[3])

            surf_ent = _deref(
                entities, surf_ref, ("PLANE", "CYLINDRICAL_SURFACE", "SPHERICAL_SURFACE")
            )
            if surf_ent.eid not in surf_eid_to_idx:
                prim = _surface_to_primitive(entities, surf_ref, unit_scale)
                surf_eid_to_idx[surf_ent.eid] = len(analytic_surfaces)
                analytic_surfaces.append(prim)
                sp = prim.get("curved_snap_spec")
                if sp is not None:
                    s_key = (sp[0], tuple(round(x, 9) for x in sp[1]))
                    if s_key not in seen_snap:
                        seen_snap.add(s_key)
                        curved_snap_specs.append(sp)
            s_idx = surf_eid_to_idx[surf_ent.eid]

            if not isinstance(bounds_tuple, tuple) or not bounds_tuple:
                raise StepImportError(f"ADVANCED_FACE #{f_ent.eid} has no bounds")

            # Locate outer bound (prefer FACE_OUTER_BOUND, else first FACE_BOUND)
            outer_ent: StepEntity | None = None
            for b_ref in bounds_tuple:
                b_ent = _deref(entities, b_ref, ("FACE_OUTER_BOUND", "FACE_BOUND"))
                if b_ent.etype == "FACE_OUTER_BOUND":
                    outer_ent = b_ent
                    break
            if outer_ent is None:
                outer_ent = _deref(entities, bounds_tuple[0], ("FACE_OUTER_BOUND", "FACE_BOUND"))

            bound_orient = bool(outer_ent.args[2]) if len(outer_ent.args) >= 3 else True
            loop_ent = _deref(entities, outer_ent.args[1], ("EDGE_LOOP",))
            oe_refs = loop_ent.args[1]
            if not isinstance(oe_refs, tuple) or len(oe_refs) < 3:
                raise StepImportError(f"EDGE_LOOP #{loop_ent.eid} requires >= 3 oriented edges")

            directed_edges: list[tuple[int, int]] = []
            for oe_ref in oe_refs:
                oe_ent = _deref(entities, oe_ref, ("ORIENTED_EDGE",))
                if len(oe_ent.args) < 5:
                    raise StepImportError(f"Malformed ORIENTED_EDGE #{oe_ent.eid}")
                ec_ent = _deref(entities, oe_ent.args[3], ("EDGE_CURVE",))
                oe_orient = bool(oe_ent.args[4])
                v_start = _get_vid(ec_ent.args[1])
                v_end = _get_vid(ec_ent.args[2])
                if oe_orient:
                    directed_edges.append((v_start, v_end))
                else:
                    directed_edges.append((v_end, v_start))

            # Verify strict closed loop connectivity
            for idx_e in range(len(directed_edges)):
                _u0, v0 = directed_edges[idx_e]
                u1, _v1 = directed_edges[(idx_e + 1) % len(directed_edges)]
                if v0 != u1:
                    raise StepImportError(
                        f"Discontinuous EDGE_LOOP #{loop_ent.eid} on face #{f_ent.eid}: "
                        f"edge {idx_e} ends at v{v0} != next start v{u1}"
                    )

            loop_vids = [u for u, _v in directed_edges]
            if bound_orient != face_same_sense:
                loop_vids = [loop_vids[0], *reversed(loop_vids[1:])]

            verts_arr_tmp = np.asarray(verts_list, dtype=np.float64)
            face_tris = _triangulate_loop_3d(loop_vids, verts_arr_tmp)
            for tri in face_tris:
                tris_list.append(tri)
                face_surf_ids.append(s_idx)

    if not verts_list or not tris_list:
        raise StepImportError("STEP import produced an empty mesh")

    verts_native = np.ascontiguousarray(np.asarray(verts_list, dtype=np.float64))
    tris = np.ascontiguousarray(np.asarray(tris_list, dtype=np.int64))

    # Topological edge closure & manifold audit
    dir_counts: dict[tuple[int, int], int] = {}
    undir_edges: set[tuple[int, int]] = set()
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            dir_counts[(u, v)] = dir_counts.get((u, v), 0) + 1
            undir_edges.add((u, v) if u < v else (v, u))

    n_open = 0
    n_nonmanifold = 0
    for u, v in undir_edges:
        c_fwd = dir_counts.get((u, v), 0)
        c_rev = dir_counts.get((v, u), 0)
        if c_fwd + c_rev == 1:
            n_open += 1
        elif not (c_fwd == 1 and c_rev == 1):
            n_nonmanifold += 1

    watertight = (n_open == 0) and (n_nonmanifold == 0) and (len(tris) >= 4)
    if require_watertight and not watertight:
        raise StepImportError(
            f"STEP solid is not a closed watertight manifold "
            f"(n_open_edges={n_open}, n_nonmanifold_edges={n_nonmanifold})"
        )

    # Exact signed volume via divergence theorem V = (1/6) sum v0 . (v1 x v2)
    p0 = verts_native[tris[:, 0]]
    p1 = verts_native[tris[:, 1]]
    p2 = verts_native[tris[:, 2]]
    vol_native = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
    if auto_orient_outward and vol_native < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
        vol_native = -vol_native

    euler_chi = int(len(verts_native) - len(undir_edges) + len(tris))
    verts_m = verts_native * unit_scale
    vol_m3 = vol_native * (unit_scale**3)

    return {
        "vertices_native": verts_native,
        "vertices_m": verts_m,
        "triangles": tris,
        "face_surface_indices": np.asarray(face_surf_ids, dtype=np.int64),
        "analytic_surfaces": analytic_surfaces,
        "curved_snap_specs": curved_snap_specs,
        "unit_scale_to_m": unit_scale,
        "unit_name": parsed["unit_name"],
        "solid_names": solid_names,
        "watertight": watertight,
        "n_open_edges": n_open,
        "n_nonmanifold_edges": n_nonmanifold,
        "euler_characteristic": euler_chi,
        "volume_native": vol_native,
        "volume_m3": vol_m3,
        "bbox_min_native": verts_native.min(axis=0).tolist(),
        "bbox_max_native": verts_native.max(axis=0).tolist(),
        "bbox_min_m": verts_m.min(axis=0).tolist(),
        "bbox_max_m": verts_m.max(axis=0).tolist(),
        "dangling_refs": parsed["dangling_refs"],
        "n_entities": len(entities),
    }


def import_step_brep_file(
    step_path: str | Path,
    *,
    require_watertight: bool = True,
    auto_orient_outward: bool = False,
) -> dict[str, Any]:
    """Read and import an ISO-10303-21 STEP AP214/AP203 ``.step`` file from disk."""
    p = Path(step_path)
    if not p.is_file():
        raise StepImportError(f"STEP file not found: {p}")
    text = p.read_text(encoding="utf-8")
    res = import_step_brep(
        text,
        require_watertight=require_watertight,
        auto_orient_outward=auto_orient_outward,
    )
    res["source_path"] = str(p)
    return res


def export_analytic_cylinder_step_sample(
    out_path: str | Path,
    *,
    center_mm: tuple[float, float] = (0.0, 0.0),
    z_span_mm: tuple[float, float] = (0.0, 10.0),
    radius_mm: float = 3.0,
    n_segments: int = 16,
    part_name: str = "analytic_cylinder_post",
) -> dict[str, Any]:
    """Generate a clean-room AP214 ``.step`` cylinder carrying ``CYLINDRICAL_SURFACE`` metadata."""
    n_seg = max(8, int(n_segments))
    cx, cy = float(center_mm[0]), float(center_mm[1])
    z0, z1 = float(z_span_mm[0]), float(z_span_mm[1])
    r = float(radius_mm)
    if r <= 0.0 or z1 <= z0:
        raise ValueError("Require radius_mm > 0 and z1 > z0")

    lines: list[str] = []
    eid = 0

    def _emit(expr: str) -> int:
        nonlocal eid
        eid += 1
        lines.append(f"#{eid}={expr};")
        return eid

    u_len = _emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    u_ang = _emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    u_sa = _emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))")
    unc = _emit(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-6),#{u_len},"
        "'distance_accuracy_value','confusion accuracy')"
    )
    _emit(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sa}))"
        f"REPRESENTATION_CONTEXT('Context3D','3D Context'))"
    )

    # Vertices: 0..n_seg-1 bottom ring, n_seg..2*n_seg-1 top ring
    verts: list[np.ndarray] = []
    vp_ids: list[int] = []
    for k in range(n_seg):
        ang = 2.0 * math.pi * k / n_seg
        x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
        verts.append(np.array([x, y, z0], dtype=np.float64))
        cp = _emit(f"CARTESIAN_POINT('B{k}',({x:.10G},{y:.10G},{z0:.10G}))")
        vp_ids.append(_emit(f"VERTEX_POINT('VPB{k}',#{cp})"))
    for k in range(n_seg):
        ang = 2.0 * math.pi * k / n_seg
        x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
        verts.append(np.array([x, y, z1], dtype=np.float64))
        cp = _emit(f"CARTESIAN_POINT('T{k}',({x:.10G},{y:.10G},{z1:.10G}))")
        vp_ids.append(_emit(f"VERTEX_POINT('VPT{k}',#{cp})"))

    # Shared analytic CYLINDRICAL_SURFACE + bottom/top PLANE
    cp_cyl = _emit(f"CARTESIAN_POINT('',({cx:.10G},{cy:.10G},{z0:.10G}))")
    dir_z = _emit("DIRECTION('',(0.,0.,1.))")
    dir_nz = _emit("DIRECTION('',(0.,0.,-1.))")
    dir_x = _emit("DIRECTION('',(1.,0.,0.))")
    ax_cyl = _emit(f"AXIS2_PLACEMENT_3D('',#{cp_cyl},#{dir_z},#{dir_x})")
    cyl_surf = _emit(f"CYLINDRICAL_SURFACE('BARREL',#{ax_cyl},{r:.10G})")
    ax_bot = _emit(f"AXIS2_PLACEMENT_3D('',#{cp_cyl},#{dir_nz},#{dir_x})")
    plane_bot = _emit(f"PLANE('BOT',#{ax_bot})")
    cp_top = _emit(f"CARTESIAN_POINT('',({cx:.10G},{cy:.10G},{z1:.10G}))")
    ax_top = _emit(f"AXIS2_PLACEMENT_3D('',#{cp_top},#{dir_z},#{dir_x})")
    plane_top = _emit(f"PLANE('TOP',#{ax_top})")

    # Build unique edge curves for all barrel quads and cap polygons
    edge_map: dict[tuple[int, int], tuple[int, int, int]] = {}

    def _edge_curve(u: int, v: int) -> tuple[int, str]:
        key = (u, v) if u < v else (v, u)
        if key not in edge_map:
            pu, pv = verts[u], verts[v]
            dv = pv - pu
            ln = float(np.linalg.norm(dv))
            dh = dv / ln
            cp_e = _emit(f"CARTESIAN_POINT('',({pu[0]:.10G},{pu[1]:.10G},{pu[2]:.10G}))")
            de = _emit(f"DIRECTION('',({dh[0]:.10G},{dh[1]:.10G},{dh[2]:.10G}))")
            ve = _emit(f"VECTOR('',#{de},{ln:.10G})")
            le = _emit(f"LINE('',#{cp_e},#{ve})")
            ec = _emit(f"EDGE_CURVE('',#{vp_ids[u]},#{vp_ids[v]},#{le},.T.)")
            edge_map[key] = (ec, u, v)
        ec, eu, _ev = edge_map[key]
        return ec, (".T." if u == eu else ".F.")

    def _make_face(name: str, loop_ids: list[int], surf_id: int) -> int:
        oes: list[int] = []
        m = len(loop_ids)
        for i in range(m):
            ec, sense = _edge_curve(loop_ids[i], loop_ids[(i + 1) % m])
            oes.append(_emit(f"ORIENTED_EDGE('',*,*,#{ec},{sense})"))
        oe_str = ",".join(f"#{x}" for x in oes)
        el = _emit(f"EDGE_LOOP('',({oe_str}))")
        fob = _emit(f"FACE_OUTER_BOUND('',#{el},.T.)")
        return _emit(f"ADVANCED_FACE('{name}',(#{fob}),#{surf_id},.T.)")

    face_ids: list[int] = []
    # Bottom cap (clockwise in XY so normal points -z outward)
    bot_loop = [0, *list(range(n_seg - 1, 0, -1))]
    face_ids.append(_make_face("F_BOT", bot_loop, plane_bot))
    # Top cap (CCW in XY so normal points +z outward)
    top_loop = [n_seg + k for k in range(n_seg)]
    face_ids.append(_make_face("F_TOP", top_loop, plane_top))
    # Barrel quads attached to CYLINDRICAL_SURFACE
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        face_ids.append(_make_face(f"F_BARREL_{k}", [k, kn, n_seg + kn, n_seg + k], cyl_surf))

    f_str = ",".join(f"#{fid}" for fid in face_ids)
    shell = _emit(f"CLOSED_SHELL('',({f_str}))")
    _emit(f"MANIFOLD_SOLID_BREP('{part_name}',#{shell})")

    step_text = "\n".join(
        [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_DESCRIPTION(('rfauto-helm analytic cylinder AP214 sample'),'2;1');",
            f"FILE_NAME('{part_name}.step','2026-12-23T00:00:00',('rfauto-helm'),('rfauto-helm'),'rfauto-helm','rfauto-helm','');",
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;",
            "DATA;",
            *lines,
            "ENDSEC;",
            "END-ISO-10303-21;",
            "",
        ]
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(step_text.encode("utf-8"))
    return {"path": str(out), "n_entities": eid, "radius_mm": r, "height_mm": z1 - z0}
