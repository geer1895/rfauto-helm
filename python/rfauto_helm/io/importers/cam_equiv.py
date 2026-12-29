"""Unified layout/CAM dispatch and CAD-vs-CAM equivalence verifier."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_helm.io.importers.common import (
    _guaranteed_interior_point_2d,
    _point_in_shape_2d,
)
from rfauto_helm.io.importers.dxf import import_dxf_to_layout_ir
from rfauto_helm.io.importers.gds_oasis import (
    import_gdsii_to_layout_ir,
    import_oasis_to_layout_ir,
)
from rfauto_helm.io.importers.gerber import (
    _GERBER_COPPER_EXTS,
    import_gerber_cam_job_to_layout_ir,
)
from rfauto_helm.io.importers.ipc2581 import import_ipc2581_to_layout_ir
from rfauto_helm.io.importers.kicad import import_kicad_pcb_to_layout_ir
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
)
from rfauto_helm.io.text_io import read_text_bom_safe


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
        if eff_layers_from_spec is not None:
            ir.layers = list(eff_layers_from_spec)
        elif ("eps_r" in sp_dict or "tan_delta" in sp_dict) and ir.layers:
            updated_layers: list[StackupLayer] = []
            for ly in ir.layers:
                if float(ly.eps_r) > 1.01:
                    updated_layers.append(
                        StackupLayer(
                            name=ly.name,
                            y_bot_m=ly.y_bot_m,
                            y_top_m=ly.y_top_m,
                            eps_r=float(sp_dict.get("eps_r", ly.eps_r)),
                            tan_delta=float(sp_dict.get("tan_delta", ly.tan_delta)),
                            tag=ly.tag,
                        )
                    )
                else:
                    updated_layers.append(ly)
            ir.layers = updated_layers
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

