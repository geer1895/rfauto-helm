"""Opt-in clean-room neutral multi-layer Layout IR (`LayoutDesignIR`).

Zero embedded CAD kernel and zero ``import gmsh``: serializes multi-layer PCB/SISL/package
stackups to/from JSON, builds a lightweight graded tagged mesh dict directly for
``build_general_3d_fem_from_tagged_mesh``, and exports a neutral Gmsh ``.geo`` script for
optional external high-quality unstructured meshing.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.rf_mesher import (
    _build_rect_2d_triangulation,
    _extrude_dompierre_fast,
    _generate_graded_box_fast,
    apply_hilbert_tet_order,
)


@dataclass(slots=True)
class StackupLayer:
    """Horizontal dielectric/air layer spanning ``[y_bot_m, y_top_m]``."""

    name: str
    y_bot_m: float
    y_top_m: float
    eps_r: float = 1.0
    tan_delta: float = 0.0
    tag: int = 1


@dataclass(slots=True)
class TraceRect:
    """Zero-thickness PEC metal rectangle on horizontal plane ``y = y_m``."""

    name: str
    x_min_m: float
    x_max_m: float
    z_min_m: float
    z_max_m: float
    y_m: float


@dataclass(slots=True)
class ViaCyl:
    """Vertical PEC shorting via centered at ``(x_m, z_m)`` from ``y_bot_m`` to ``y_top_m``."""

    name: str
    x_m: float
    z_m: float
    y_bot_m: float
    y_top_m: float
    radius_m: float


@dataclass(slots=True)
class LayoutDesignIR:
    """Neutral Apache-2.0 multi-layer RF/package layout representation."""

    name: str
    x_span_m: float
    z_span_m: float
    layers: list[StackupLayer] = field(default_factory=list)
    traces: list[TraceRect] = field(default_factory=list)
    vias: list[ViaCyl] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> LayoutDesignIR:
        raw = json.loads(text)
        return cls(
            name=str(raw["name"]),
            x_span_m=float(raw["x_span_m"]),
            z_span_m=float(raw["z_span_m"]),
            layers=[StackupLayer(**d) for d in raw.get("layers", [])],
            traces=[TraceRect(**d) for d in raw.get("traces", [])],
            vias=[ViaCyl(**d) for d in raw.get("vias", [])],
        )


def _mesh_layout_ir_unified(
    ir: LayoutDesignIR,
    *,
    copper_thickness_m: float = 0.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    hilbert_order: bool = True,
) -> dict[str, Any]:
    """Unified Dompierre-extruded 3D RF layout mesher with real `ViaCyl` metal wall meshing.

    Handles both zero-thickness traces (`copper_thickness_m == 0`) and finite thin-copper
    (`17-35 um`) traces plus arbitrary vertical `ViaCyl` columns hollowed out with conforming
    metal wall surface tags (`tag = 15`, `"via_metal"`), zero hanging nodes, and zero slivers.
    """
    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = float(sorted_layers[0].y_bot_m)
    y_hi = float(sorted_layers[-1].y_top_m)
    t_cu = max(float(copper_thickness_m), 0.0)

    x_pts: set[float] = {0.0, float(ir.x_span_m)}
    z_pts: set[float] = {0.0, float(ir.z_span_m)}
    y_pts: set[float] = {y_lo, y_hi}
    for ly in sorted_layers:
        y_pts.update(
            np.linspace(
                float(ly.y_bot_m), float(ly.y_top_m), max(1, int(ny_per_layer)) + 1
            ).tolist()
        )
    for tr in ir.traces:
        x_pts.update([float(tr.x_min_m), float(tr.x_max_m)])
        z_pts.update([float(tr.z_min_m), float(tr.z_max_m)])
        y_pts.add(float(tr.y_m))
        if t_cu > 0.0 and float(tr.y_m) + t_cu < y_hi - 1e-12:
            y_pts.add(float(tr.y_m) + t_cu)

    # Equal-area square-prism bounding coordinates for every vertical `ViaCyl` metal column
    via_boxes: list[tuple[float, float, float, float, float, float]] = []
    half_eq_factor = float(np.sqrt(np.pi) * 0.5)
    for vv in ir.vias:
        r_eq = max(float(vv.radius_m) * half_eq_factor, 1e-6)
        vx0 = max(0.0, float(vv.x_m) - r_eq)
        vx1 = min(float(ir.x_span_m), float(vv.x_m) + r_eq)
        vz0 = max(0.0, float(vv.z_m) - r_eq)
        vz1 = min(float(ir.z_span_m), float(vv.z_m) + r_eq)
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vx1 > vx0 + 1e-12 and vz1 > vz0 + 1e-12 and vy1 > vy0 + 1e-12:
            via_boxes.append((vx0, vx1, vy0, vy1, vz0, vz1))
            x_pts.update([vx0, vx1])
            z_pts.update([vz0, vz1])
            y_pts.update([vy0, vy1])

    def _dedupe_coords(vals: np.ndarray, tol_c: float = 1e-11) -> np.ndarray:
        s = np.sort(np.asarray(vals, dtype=np.float64))
        keep = [float(s[0])]
        for v in s[1:]:
            if float(v) - keep[-1] > tol_c:
                keep.append(float(v))
        return np.asarray(keep, dtype=np.float64)

    xs = _dedupe_coords(
        np.concatenate(
            [np.array(sorted(x_pts)), np.linspace(0.0, float(ir.x_span_m), max(nx, 2) + 1)]
        )
    )
    zs = _dedupe_coords(
        np.concatenate(
            [np.array(sorted(z_pts)), np.linspace(0.0, float(ir.z_span_m), max(nz, 2) + 1)]
        )
    )
    ys = _dedupe_coords(np.array(sorted(y_pts), dtype=np.float64))

    try:
        uv_2d, base_tris = _build_rect_2d_triangulation(xs, zs, mirror_symmetric=True)
        verts, all_tets, _ = _extrude_dompierre_fast(uv_2d, base_tris, ys, extrude_axis=1)
    except ImportError:
        verts, all_tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)

    centroids = verts[all_tets].mean(axis=1)
    n_all = int(all_tets.shape[0])
    is_cu = np.zeros(n_all, dtype=bool)
    if t_cu > 0.0:
        for tr in ir.traces:
            y_t = min(float(tr.y_m) + t_cu, y_hi)
            is_cu |= (
                (centroids[:, 0] >= float(tr.x_min_m))
                & (centroids[:, 0] <= float(tr.x_max_m))
                & (centroids[:, 1] >= float(tr.y_m))
                & (centroids[:, 1] <= y_t)
                & (centroids[:, 2] >= float(tr.z_min_m))
                & (centroids[:, 2] <= float(tr.z_max_m))
            )

    is_via = np.zeros(n_all, dtype=bool)
    for vx0, vx1, vy0, vy1, vz0, vz1 in via_boxes:
        is_via |= (
            (centroids[:, 0] >= vx0)
            & (centroids[:, 0] <= vx1)
            & (centroids[:, 1] >= vy0)
            & (centroids[:, 1] <= vy1)
            & (centroids[:, 2] >= vz0)
            & (centroids[:, 2] <= vz1)
        )

    is_metal = is_cu | is_via
    has_hollow = bool(np.any(is_metal))

    kept_idx = np.flatnonzero(~is_metal)
    tets = all_tets[kept_idx]
    yc = centroids[kept_idx, 1]
    tet_tags = np.full(tets.shape[0], int(sorted_layers[0].tag), dtype=np.int64)
    for ly in sorted_layers:
        tet_tags[(yc >= float(ly.y_bot_m)) & (yc <= float(ly.y_top_m))] = int(ly.tag)

    tol = 1e-9 * max(float(ir.x_span_m), float(ir.z_span_m), abs(y_hi - y_lo), 1e-3)
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_tr: set[tuple[int, int, int]] = set()

    if has_hollow:
        face_adj: dict[tuple[int, int, int], list[tuple[int, list[int]]]] = defaultdict(list)
        for e in range(n_all):
            nd = all_tets[e]
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                sk = sorted(tri)
                face_adj[(sk[0], sk[1], sk[2])].append((e, tri))

        for key, entries in face_adj.items():
            if len(entries) == 2:
                (e0, t0_v), (e1, _t1_v) = entries
                m0, m1 = bool(is_metal[e0]), bool(is_metal[e1])
                if m0 != m1:
                    em = e0 if m0 else e1
                    tris_list.append(t0_v)
                    tags_list.append(15 if bool(is_via[em]) else 13)
                elif (not m0) and t_cu == 0.0 and ir.traces:
                    pt = verts[t0_v]
                    for tr in ir.traces:
                        if (
                            np.all(np.abs(pt[:, 1] - float(tr.y_m)) <= tol)
                            and np.all(pt[:, 0] >= float(tr.x_min_m) - tol)
                            and np.all(pt[:, 0] <= float(tr.x_max_m) + tol)
                            and np.all(pt[:, 2] >= float(tr.z_min_m) - tol)
                            and np.all(pt[:, 2] <= float(tr.z_max_m) + tol)
                        ):
                            if key not in seen_tr:
                                seen_tr.add(key)
                                tris_list.append(t0_v)
                                tags_list.append(13)
                            break
            elif len(entries) == 1:
                e0, t0_v = entries[0]
                if is_metal[e0]:
                    continue
                pt = verts[t0_v]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(11)
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(12)
                elif (
                    np.all(np.abs(pt[:, 0]) <= tol)
                    or np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_lo) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_hi) <= tol)
                ):
                    tris_list.append(t0_v)
                    tags_list.append(10)
    else:
        for e in range(tets.shape[0]):
            nd = tets[e]
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                pt = verts[tri]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(11)
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(tri)
                    tags_list.append(12)
                elif (
                    np.all(np.abs(pt[:, 0]) <= tol)
                    or np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_lo) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_hi) <= tol)
                ):
                    tris_list.append(tri)
                    tags_list.append(10)
                else:
                    for tr in ir.traces:
                        if (
                            np.all(np.abs(pt[:, 1] - float(tr.y_m)) <= tol)
                            and np.all(pt[:, 0] >= float(tr.x_min_m) - tol)
                            and np.all(pt[:, 0] <= float(tr.x_max_m) + tol)
                            and np.all(pt[:, 2] >= float(tr.z_min_m) - tol)
                            and np.all(pt[:, 2] <= float(tr.z_max_m) + tol)
                        ):
                            sk = sorted(tri)
                            key = (sk[0], sk[1], sk[2])
                            if key not in seen_tr:
                                seen_tr.add(key)
                                tris_list.append(tri)
                                tags_list.append(13)
                            break

    vol_names = {int(ly.tag): str(ly.name) for ly in sorted_layers}
    surf_names: dict[int, str] = {
        10: "outer_pec",
        11: "port1",
        12: "port2",
        13: "signal_trace",
        15: "via_metal",
    }
    geom_spec = asdict(ir)
    geom_spec["archetype"] = "layout_ir"
    geom_spec["copper_thickness_m"] = t_cu
    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
        "volume_names": vol_names,
        "surface_names": surf_names,
        "geometry_spec": geom_spec,
        "n_vias_meshed": len(via_boxes),
    }
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)
    return mesh


def build_tagged_mesh_from_layout_ir(
    ir: LayoutDesignIR,
    *,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
) -> dict[str, Any]:
    """Build a conforming Dompierre 3D mesh (with `ViaCyl` metal walls) from `LayoutDesignIR`."""
    return _mesh_layout_ir_unified(
        ir, copper_thickness_m=0.0, nx=nx, nz=nz, ny_per_layer=ny_per_layer
    )


def export_layout_ir_to_gmsh_geo(ir: LayoutDesignIR, out_path: str | Path) -> Path:
    """Export a neutral OpenCASCADE Gmsh ``.geo`` script without importing ``gmsh``."""
    lines = [
        f'// Neutral Gmsh .geo exported by rfauto-helm LayoutDesignIR: {ir.name}',
        'SetFactory("OpenCASCADE");',
    ]
    for idx, ly in enumerate(ir.layers, start=1):
        dy = ly.y_top_m - ly.y_bot_m
        lines.append(
            f"Box({idx}) = {{0, {ly.y_bot_m:.12g}, 0, {ir.x_span_m:.12g}, {dy:.12g}, "
            f"{ir.z_span_m:.12g}}};"
        )
        lines.append(f'Physical Volume("{ly.name}", {ly.tag}) = {{{idx}}};')
    for idx, tr in enumerate(ir.traces, start=1):
        dx = tr.x_max_m - tr.x_min_m
        dz = tr.z_max_m - tr.z_min_m
        lines.append(
            f"Rectangle({100 + idx}) = {{{tr.x_min_m:.12g}, {tr.y_m:.12g}, {tr.z_min_m:.12g}, "
            f"{dx:.12g}, {dz:.12g}}};"
        )
    for idx, v in enumerate(ir.vias, start=1):
        dy = v.y_top_m - v.y_bot_m
        lines.append(
            f"Cylinder({200 + idx}) = {{{v.x_m:.12g}, {v.y_bot_m:.12g}, {v.z_m:.12g}, "
            f"0, {dy:.12g}, 0, {v.radius_m:.12g}}};"
        )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def gdsfactory_stackup_to_layout_ir(
    stackup: dict[str, Any],
    *,
    name: str = "gdsfactory_import",
) -> LayoutDesignIR:
    """Convert a gdsfactory-compatible layer-stackup JSON dict into neutral `LayoutDesignIR`."""
    layers: list[StackupLayer] = []
    for idx, raw_ly in enumerate(stackup.get("layers", []), start=1):
        zmin = float(raw_ly.get("zmin_m", float(raw_ly.get("zmin_um", 0.0)) * 1e-6))
        thick = float(raw_ly.get("thickness_m", float(raw_ly.get("thickness_um", 0.0)) * 1e-6))
        layers.append(
            StackupLayer(
                name=str(raw_ly.get("name", f"layer_{idx}")),
                y_bot_m=zmin,
                y_top_m=zmin + max(thick, 1e-9),
                eps_r=float(raw_ly.get("eps_r", 1.0)),
                tan_delta=float(raw_ly.get("tan_delta", 0.0)),
                tag=int(raw_ly.get("tag", idx)),
            )
        )
    traces = [
        TraceRect(
            name=str(tr.get("name", f"tr_{i}")),
            x_min_m=float(tr["x_min_m"]),
            x_max_m=float(tr["x_max_m"]),
            z_min_m=float(tr["z_min_m"]),
            z_max_m=float(tr["z_max_m"]),
            y_m=float(tr["y_m"]),
        )
        for i, tr in enumerate(stackup.get("traces", []))
    ]
    vias = [
        ViaCyl(
            name=str(v.get("name", f"via_{i}")),
            x_m=float(v["x_m"]),
            z_m=float(v["z_m"]),
            y_bot_m=float(v["y_bot_m"]),
            y_top_m=float(v["y_top_m"]),
            radius_m=float(v["radius_m"]),
        )
        for i, v in enumerate(stackup.get("vias", []))
    ]
    return LayoutDesignIR(
        name=name,
        x_span_m=float(stackup["x_span_m"]),
        z_span_m=float(stackup["z_span_m"]),
        layers=layers,
        traces=traces,
        vias=vias,
    )


def extrude_layout_ir_to_3d_tagged_mesh(
    ir: LayoutDesignIR,
    *,
    copper_thickness_um: float = 35.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
) -> dict[str, Any]:
    """Build a Dompierre 3D tagged mesh with finite solid copper traces and `ViaCyl` walls."""
    t_cu = max(float(copper_thickness_um) * 1e-6, 0.0)
    return _mesh_layout_ir_unified(
        ir,
        copper_thickness_m=t_cu,
        nx=nx,
        nz=nz,
        ny_per_layer=ny_per_layer,
    )


def build_layout_3d_system(
    ir: LayoutDesignIR,
    *,
    copper_thickness_um: float = 17.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    mode_freq_hz: float = 5.0e9,
    port_freq_range_hz: tuple[float, float] | None = None,
    sibc_sigma: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build `(General3DPortSystem, tagged_mesh)` directly from `LayoutDesignIR` via `rf_mesher`."""
    from rfauto_helm.fem.mesh_solver_3d import (
        BoundarySpec,
        MaterialSpec,
        build_general_3d_fem_from_tagged_mesh,
    )

    mesh = extrude_layout_ir_to_3d_tagged_mesh(
        ir,
        copper_thickness_um=copper_thickness_um,
        nx=nx,
        nz=nz,
        ny_per_layer=ny_per_layer,
    )
    mats = {
        int(ly.tag): MaterialSpec(eps_r=float(ly.eps_r), tan_delta=float(ly.tan_delta))
        for ly in ir.layers
    }
    metal_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(sibc_sigma))
        if sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    bcs: dict[int, BoundarySpec] = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        13: metal_bc,
    }
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    if bool(np.any(tri_tags == 15)):
        bcs[15] = metal_bc

    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name=ir.name,
        mode_freq_hz=float(mode_freq_hz),
        port_freq_range_hz=port_freq_range_hz,
    )
    return sys_em, mesh


__all__ = [
    "LayoutDesignIR",
    "StackupLayer",
    "TraceRect",
    "ViaCyl",
    "build_layout_3d_system",
    "build_tagged_mesh_from_layout_ir",
    "export_layout_ir_to_gmsh_geo",
    "extrude_layout_ir_to_3d_tagged_mesh",
    "gdsfactory_stackup_to_layout_ir",
]
