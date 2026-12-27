"""Pure-stdlib KiCad `.kicad_pcb` S-expression AST importer and edge patcher."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_helm.io.importers.common import (
    _apply_affine_pts,
    _build_round_cap_segment_poly,
    _discretize_3pt_arc,
    _is_gnd_net_name,
    _make_affine,
    _point_in_ring_2d,
)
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
from rfauto_helm.io.text_io import read_text_bom_safe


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

