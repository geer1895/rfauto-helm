"""Pure-stdlib IPC-2581 Rev B/C XML stackup and layout importer."""

from __future__ import annotations

import math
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
from rfauto_helm.io.importers.kicad import (
    _pad_shape_polygon_local,
    _parse_kicad_smd_value,
)
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    CircularAntipad,
    LayoutDesignIR,
    LumpedElement,
    StackupLayer,
    TracePoly,
    TraceSegmentRef,
    ViaCyl,
)
from rfauto_helm.io.text_io import read_text_bom_safe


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

