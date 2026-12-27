"""Pure-stdlib Gerber RS-274X/X2, Excellon drill, and CAM job importer."""

from __future__ import annotations

import ast
import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rfauto_helm.io.importers.common import (
    _build_round_cap_segment_poly,
    _circle_ring_2d,
    _guaranteed_interior_point_2d,
    _is_gnd_net_name,
    _point_in_shape_2d,
    _signed_ring_area,
)
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    CircularAntipad,
    LayoutDesignIR,
    StackupLayer,
    TracePoly,
    ViaCyl,
)
from rfauto_helm.io.text_io import decode_text_bytes, read_text_bom_safe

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

