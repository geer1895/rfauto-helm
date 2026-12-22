"""Opt-in clean-room neutral multi-layer Layout IR (`LayoutDesignIR`).

Zero embedded CAD kernel and zero ``import gmsh``: serializes multi-layer PCB/SISL/package
stackups to/from JSON, builds a lightweight graded tagged mesh dict directly for
``build_general_3d_fem_from_tagged_mesh``, and exports a neutral Gmsh ``.geo`` script for
optional external high-quality unstructured meshing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box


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


def build_tagged_mesh_from_layout_ir(
    ir: LayoutDesignIR,
    *,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
) -> dict[str, Any]:
    """Build a lightweight structured tagged tet mesh directly from ``LayoutDesignIR``."""
    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = sorted_layers[0].y_bot_m
    y_hi = sorted_layers[-1].y_top_m

    x_pts = {0.0, float(ir.x_span_m)}
    z_pts = {0.0, float(ir.z_span_m)}
    for tr in ir.traces:
        x_pts.update([float(tr.x_min_m), float(tr.x_max_m)])
        z_pts.update([float(tr.z_min_m), float(tr.z_max_m)])
    # Ensure minimum refinement resolution
    xs = np.unique(np.concatenate([np.array(sorted(x_pts)), np.linspace(0.0, ir.x_span_m, nx + 1)]))
    zs = np.unique(np.concatenate([np.array(sorted(z_pts)), np.linspace(0.0, ir.z_span_m, nz + 1)]))
    y_segs = [
        np.linspace(ly.y_bot_m, ly.y_top_m, max(1, ny_per_layer) + 1)[:-1]
        for ly in sorted_layers
    ]
    y_segs.append(np.array([y_hi], dtype=np.float64))
    ys = np.unique(np.concatenate(y_segs))

    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    yc = verts[tets, 1].mean(axis=1)
    tet_tags = np.full(tets.shape[0], sorted_layers[0].tag, dtype=np.int64)
    for ly in sorted_layers:
        mask = (yc >= ly.y_bot_m) & (yc <= ly.y_top_m)
        tet_tags[mask] = int(ly.tag)

    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_tr: set[tuple[int, int, int]] = set()
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pt[:, 2] - ir.z_span_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - ir.x_span_m) <= tol)
                or np.all(np.abs(pt[:, 1] - y_lo) <= tol)
                or np.all(np.abs(pt[:, 1] - y_hi) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(10)
            else:
                for tr in ir.traces:
                    if (
                        np.all(np.abs(pt[:, 1] - tr.y_m) <= tol)
                        and np.all(pt[:, 0] >= tr.x_min_m - tol)
                        and np.all(pt[:, 0] <= tr.x_max_m + tol)
                        and np.all(pt[:, 2] >= tr.z_min_m - tol)
                        and np.all(pt[:, 2] <= tr.z_max_m + tol)
                    ):
                        key = tuple(sorted(tri))
                        if key not in seen_tr:
                            seen_tr.add((key[0], key[1], key[2]))
                            tris_list.append(tri)
                            tags_list.append(13)
                        break

    return {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }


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
    """Build a 3D tagged mesh extruding every trace into finite solid copper."""
    t_cu = max(float(copper_thickness_um) * 1e-6, 0.0)
    if t_cu <= 0.0 or not ir.traces:
        return build_tagged_mesh_from_layout_ir(ir, nx=nx, nz=nz, ny_per_layer=ny_per_layer)

    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = sorted_layers[0].y_bot_m
    y_hi = sorted_layers[-1].y_top_m

    x_pts = {0.0, float(ir.x_span_m)}
    z_pts = {0.0, float(ir.z_span_m)}
    y_pts = {float(y_lo), float(y_hi)}
    for ly in sorted_layers:
        y_pts.update(np.linspace(ly.y_bot_m, ly.y_top_m, max(1, ny_per_layer) + 1).tolist())
    for tr in ir.traces:
        x_pts.update([float(tr.x_min_m), float(tr.x_max_m)])
        z_pts.update([float(tr.z_min_m), float(tr.z_max_m)])
        y_pts.add(float(tr.y_m))
        if tr.y_m + t_cu < y_hi - 1e-9:
            y_pts.add(float(tr.y_m + t_cu))

    xs = np.unique(np.concatenate([np.array(sorted(x_pts)), np.linspace(0.0, ir.x_span_m, nx + 1)]))
    zs = np.unique(np.concatenate([np.array(sorted(z_pts)), np.linspace(0.0, ir.z_span_m, nz + 1)]))
    ys = np.unique(np.array(sorted(y_pts), dtype=np.float64))

    from collections import defaultdict

    verts, all_tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    centroids = verts[all_tets].mean(axis=1)
    n_all = int(all_tets.shape[0])
    is_cu = np.zeros(n_all, dtype=bool)
    for tr in ir.traces:
        y_t = min(tr.y_m + t_cu, y_hi)
        in_tr = (
            (centroids[:, 0] >= tr.x_min_m)
            & (centroids[:, 0] <= tr.x_max_m)
            & (centroids[:, 1] >= tr.y_m)
            & (centroids[:, 1] <= y_t)
            & (centroids[:, 2] >= tr.z_min_m)
            & (centroids[:, 2] <= tr.z_max_m)
        )
        is_cu |= in_tr

    # Face-adjacency over ALL original tets so hollowed-out copper (solve_inside=False)
    # exposes tag-13 SIBC walls only between kept dielectric/air tets and removed copper tets.
    face_adj: dict[tuple[int, int, int], list[tuple[int, list[int]]]] = defaultdict(list)
    for e in range(n_all):
        nd = all_tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            key = tuple(sorted(tri))
            face_adj[(key[0], key[1], key[2])].append((e, tri))

    kept_idx = np.flatnonzero(~is_cu)
    tets = all_tets[kept_idx]
    yc = centroids[kept_idx, 1]
    tet_tags = np.full(tets.shape[0], sorted_layers[0].tag, dtype=np.int64)
    for ly in sorted_layers:
        tet_tags[(yc >= ly.y_bot_m) & (yc <= ly.y_top_m)] = int(ly.tag)

    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    for entries in face_adj.values():
        if len(entries) == 2:
            (e0, t0_v), (e1, _t1_v) = entries
            if bool(is_cu[e0]) != bool(is_cu[e1]):
                tris_list.append(t0_v)
                tags_list.append(13)
        elif len(entries) == 1:
            e0, t0_v = entries[0]
            if is_cu[e0]:
                # Drop outer boundary faces belonging to hollowed-out copper (incl. port faces).
                continue
            pt = verts[t0_v]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris_list.append(t0_v)
                tags_list.append(11)
            elif np.all(np.abs(pt[:, 2] - ir.z_span_m) <= tol):
                tris_list.append(t0_v)
                tags_list.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - ir.x_span_m) <= tol)
                or np.all(np.abs(pt[:, 1] - y_lo) <= tol)
                or np.all(np.abs(pt[:, 1] - y_hi) <= tol)
            ):
                tris_list.append(t0_v)
                tags_list.append(10)

    return {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }


__all__ = [
    "LayoutDesignIR",
    "StackupLayer",
    "TraceRect",
    "ViaCyl",
    "build_tagged_mesh_from_layout_ir",
    "export_layout_ir_to_gmsh_geo",
    "extrude_layout_ir_to_3d_tagged_mesh",
    "gdsfactory_stackup_to_layout_ir",
]
