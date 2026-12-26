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


def _regular_polygon_xz(
    cx: float,
    cz: float,
    radius_m: float,
    n_sides: int,
    x_span: float,
    z_span: float,
) -> list[tuple[float, float]]:
    """Build a closed CCW regular polygon approximating a circle in `[0, x_span]x[0, z_span]`."""
    m = max(int(n_sides), 12)
    r = max(float(radius_m), 1e-6)
    ang = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False, dtype=np.float64)
    xs = np.clip(float(cx) + r * np.cos(ang), 0.0, float(x_span))
    zs = np.clip(float(cz) + r * np.sin(ang), 0.0, float(z_span))
    return [(float(xs[i]), float(zs[i])) for i in range(m)]


def _points_in_polygon_2d(pts: np.ndarray, poly: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test for `(M, 2)` interior centroids."""
    n_v = len(poly)
    if n_v < 3 or pts.shape[0] == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    px = pts[:, 0]
    pz = pts[:, 1]
    inside = np.zeros(pts.shape[0], dtype=bool)
    x_prev, z_prev = float(poly[-1][0]), float(poly[-1][1])
    for x_cur, z_cur in poly:
        xc, zc = float(x_cur), float(z_cur)
        cond = (zc > pz) != (z_prev > pz)
        if np.any(cond):
            denom = (z_prev - zc) if abs(z_prev - zc) > 1e-30 else 1e-30
            x_int = xc + (pz[cond] - zc) * (x_prev - xc) / denom
            inside[cond] ^= px[cond] < x_int
        x_prev, z_prev = xc, zc
    return inside


def _build_pslg_triangulation(
    ir: LayoutDesignIR,
    *,
    nx: int,
    nz: int,
    min_angle_deg: float = 20.0,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    list[tuple[list[tuple[float, float]], float, float]],
    list[tuple[list[tuple[float, float]], float]],
]:
    """Build 2D `(x, z)` PSLG from `LayoutDesignIR` and run pure-Rust `spade` CDT + Ruppert."""
    from rfauto_helm import _helm_core

    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    pts: list[tuple[float, float]] = []
    segs: list[tuple[int, int]] = []

    def _add_loop(loop_pts: list[tuple[float, float]]) -> None:
        clean: list[tuple[float, float]] = []
        for x, z in loop_pts:
            xc = min(max(float(x), 0.0), x_span)
            zc = min(max(float(z), 0.0), z_span)
            if not clean or (abs(xc - clean[-1][0]) + abs(zc - clean[-1][1]) > 1e-12):
                clean.append((xc, zc))
        if (
            len(clean) >= 2
            and abs(clean[0][0] - clean[-1][0]) + abs(clean[0][1] - clean[-1][1]) <= 1e-12
        ):
            clean.pop()
        if len(clean) < 3:
            return
        base = len(pts)
        pts.extend(clean)
        m = len(clean)
        for k in range(m):
            segs.append((base + k, base + ((k + 1) % m)))

    # 1. Outer rectangular boundary subdivided along X and Z for clean port/wall sampling
    n_bx = max(int(nx), 2)
    n_bz = max(int(nz), 2)
    bx = np.linspace(0.0, x_span, n_bx + 1, dtype=np.float64)
    bz = np.linspace(0.0, z_span, n_bz + 1, dtype=np.float64)
    outer_loop: list[tuple[float, float]] = []
    outer_loop.extend((float(x), 0.0) for x in bx[:-1])
    outer_loop.extend((x_span, float(z)) for z in bz[:-1])
    outer_loop.extend((float(x), z_span) for x in bx[:0:-1])
    outer_loop.extend((0.0, float(z)) for z in bz[:0:-1])
    _add_loop(outer_loop)

    # 2. Axis-aligned rectangular traces
    for tr in ir.traces:
        x0 = min(max(float(tr.x_min_m), 0.0), x_span)
        x1 = min(max(float(tr.x_max_m), 0.0), x_span)
        z0 = min(max(float(tr.z_min_m), 0.0), z_span)
        z1 = min(max(float(tr.z_max_m), 0.0), z_span)
        if x1 > x0 + 1e-12 and z1 > z0 + 1e-12:
            _add_loop([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])

    # 3. Arbitrary simple polygon traces (45-deg miters, diagonals, cutouts)
    for tp in ir.trace_polys:
        if len(tp.vertices_xz_m) >= 3:
            _add_loop(list(tp.vertices_xz_m))
        for hole in tp.cutouts_xz_m:
            if len(hole) >= 3:
                _add_loop(list(hole))

    # 4. Circular antipads (true >=12-sided regular polygons)
    antipad_polys: list[tuple[list[tuple[float, float]], float]] = []
    for ap in ir.antipads:
        poly_ap = _regular_polygon_xz(ap.x_m, ap.z_m, ap.radius_m, ap.n_sides, x_span, z_span)
        _add_loop(poly_ap)
        antipad_polys.append((poly_ap, float(ap.y_m)))

    # 5. True cylindrical vias (n_sides >= 12, default 16, retiring square-prism approx)
    y_lo = min(float(ly.y_bot_m) for ly in ir.layers)
    y_hi = max(float(ly.y_top_m) for ly in ir.layers)
    via_polys: list[tuple[list[tuple[float, float]], float, float]] = []
    for vv in ir.vias:
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vy1 > vy0 + 1e-12 and float(vv.radius_m) > 1e-12:
            poly_v = _regular_polygon_xz(vv.x_m, vv.z_m, vv.radius_m, vv.n_sides, x_span, z_span)
            _add_loop(poly_v)
            via_polys.append((poly_v, vy0, vy1))

    max_area = (x_span / max(int(nx), 2)) * (z_span / max(int(nz), 2)) * 0.75
    cdt_out = _helm_core.triangulate_pslg_2d_rs(
        np.asarray(pts, dtype=np.float64),
        np.asarray(segs, dtype=np.int64),
        float(min_angle_deg),
        float(max_area),
        None,
        0,
        False,
        bool(use_voronoi_lfs),
        float(lfs_scale),
    )
    uv_2d = np.asarray(cdt_out["uv_verts"], dtype=np.float64)
    base_tris = np.asarray(cdt_out["tris"], dtype=np.int64)
    cdt_stats: dict[str, Any] = {
        "refinement_complete": bool(cdt_out["refinement_complete"]),
        "min_tri_angle_deg": float(cdt_out["min_tri_angle_deg"]),
        "max_tri_area": float(cdt_out["max_tri_area"]),
        "n_2d_vertices": int(uv_2d.shape[0]),
        "n_2d_tris": int(base_tris.shape[0]),
        "use_voronoi_lfs": bool(use_voronoi_lfs),
    }
    if "voronoi_lfs" in cdt_out:
        cdt_stats["voronoi_lfs"] = {k: float(v) for k, v in dict(cdt_out["voronoi_lfs"]).items()}
    return uv_2d, base_tris, cdt_stats, via_polys, antipad_polys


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
    net: str = ""
    layer_name: str = ""


@dataclass(slots=True)
class TracePoly:
    """Arbitrary simple 2D polygon PEC metal trace on horizontal plane ``y = y_m``."""

    name: str
    vertices_xz_m: list[tuple[float, float]]
    y_m: float
    cutouts_xz_m: list[list[tuple[float, float]]] = field(default_factory=list)
    net: str = ""
    layer_name: str = ""


@dataclass(slots=True)
class KeepoutPoly:
    """Copper keepout exclusion polygon on horizontal plane ``y = y_m``."""

    name: str
    vertices_xz_m: list[tuple[float, float]]
    y_m: float
    layer_name: str = ""


@dataclass(slots=True)
class CircularAntipad:
    """Circular clearance cutout centered at ``(x_m, z_m)`` on plane ``y = y_m``."""

    name: str
    x_m: float
    z_m: float
    y_m: float
    radius_m: float
    n_sides: int = 16


@dataclass(slots=True)
class ViaCyl:
    """Vertical PEC shorting via centered at ``(x_m, z_m)`` from ``y_bot_m`` to ``y_top_m``."""

    name: str
    x_m: float
    z_m: float
    y_bot_m: float
    y_top_m: float
    radius_m: float
    n_sides: int = 16
    net: str = ""


@dataclass(slots=True)
class LumpedElement:
    """2-terminal passive SMD lumped impedance element (`R`, `L`, `C`) (`ENH-01`)."""

    name: str
    kind: str  # "R", "L", or "C"
    value_si: float  # Ohms (R), Henries (L), or Farads (C)
    pad1_xz_m: tuple[float, float]
    pad2_xz_m: tuple[float, float]
    y_m: float
    net1: str = ""
    net2: str = ""
    width_m: float = 0.5e-3
    layer_name: str = ""


@dataclass(slots=True)
class AutoPortSpec:
    """Net-aware automatic RF excitation port paired with its nearest GND reference (`V2-05`)."""

    port_id: int
    name: str
    signal_net: str
    ref_gnd_net: str
    signal_xz_m: tuple[float, float]
    ref_gnd_xz_m: tuple[float, float]
    y_m: float
    z0_ohm: float = 50.0
    source: str = "auto_connector"
    layer_name: str = ""


@dataclass(slots=True)
class TraceSegmentRef:
    """Source KiCad `(segment ...)` metadata for differentiable layout edge-sensitivity patching."""

    seg_id: str
    index_in_file: int
    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    width_mm: float
    layer_name: str
    net: str = ""
    local_start_xz_m: tuple[float, float] = (0.0, 0.0)
    local_end_xz_m: tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class LayoutDesignIR:
    """Neutral Apache-2.0 multi-layer RF/package layout representation."""

    name: str
    x_span_m: float
    z_span_m: float
    layers: list[StackupLayer] = field(default_factory=list)
    traces: list[TraceRect] = field(default_factory=list)
    vias: list[ViaCyl] = field(default_factory=list)
    trace_polys: list[TracePoly] = field(default_factory=list)
    antipads: list[CircularAntipad] = field(default_factory=list)
    keepouts: list[KeepoutPoly] = field(default_factory=list)
    lumped_elements: list[LumpedElement] = field(default_factory=list)
    ports: list[AutoPortSpec] = field(default_factory=list)
    trace_segments: list[TraceSegmentRef] = field(default_factory=list)
    component_pads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    source_meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def layout_ports_receipt(self) -> dict[str, Any]:
        """Format a `.rfpack.zip`-compatible `layout_ports.json` (`schema_version = "1.0"`)."""
        return {
            "schema_version": "1.0",
            "source_method": "net_aware_auto_port_v205",
            "layout_name": str(self.name),
            "x_span_m": float(self.x_span_m),
            "z_span_m": float(self.z_span_m),
            "n_ports": len(self.ports),
            "n_lumped_elements": len(self.lumped_elements),
            "n_antipads": len(self.antipads),
            "n_vias": len(self.vias),
            "ports": [asdict(p) for p in self.ports],
            "lumped_elements": [asdict(le) for le in self.lumped_elements],
            "derived": True,
            "is_health_verdict": False,
        }

    @classmethod
    def from_json(cls, text: str) -> LayoutDesignIR:
        raw = json.loads(text)
        trace_polys: list[TracePoly] = []
        for d in raw.get("trace_polys", []):
            verts_xz = [(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])]
            cutouts_xz = [
                [(float(p[0]), float(p[1])) for p in hole] for hole in d.get("cutouts_xz_m", [])
            ]
            trace_polys.append(
                TracePoly(
                    name=str(d["name"]),
                    vertices_xz_m=verts_xz,
                    y_m=float(d["y_m"]),
                    cutouts_xz_m=cutouts_xz,
                    net=str(d.get("net", "")),
                    layer_name=str(d.get("layer_name", "")),
                )
            )
        antipads = [
            CircularAntipad(
                name=str(d["name"]),
                x_m=float(d["x_m"]),
                z_m=float(d["z_m"]),
                y_m=float(d["y_m"]),
                radius_m=float(d["radius_m"]),
                n_sides=int(d.get("n_sides", 16)),
            )
            for d in raw.get("antipads", [])
        ]
        vias = [
            ViaCyl(
                name=str(d["name"]),
                x_m=float(d["x_m"]),
                z_m=float(d["z_m"]),
                y_bot_m=float(d["y_bot_m"]),
                y_top_m=float(d["y_top_m"]),
                radius_m=float(d["radius_m"]),
                n_sides=int(d.get("n_sides", 16)),
                net=str(d.get("net", "")),
            )
            for d in raw.get("vias", [])
        ]
        keepouts = [
            KeepoutPoly(
                name=str(d["name"]),
                vertices_xz_m=[(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])],
                y_m=float(d["y_m"]),
                layer_name=str(d.get("layer_name", "")),
            )
            for d in raw.get("keepouts", [])
        ]
        lumped = [
            LumpedElement(
                name=str(d["name"]),
                kind=str(d["kind"]),
                value_si=float(d["value_si"]),
                pad1_xz_m=(float(d["pad1_xz_m"][0]), float(d["pad1_xz_m"][1])),
                pad2_xz_m=(float(d["pad2_xz_m"][0]), float(d["pad2_xz_m"][1])),
                y_m=float(d["y_m"]),
                net1=str(d.get("net1", "")),
                net2=str(d.get("net2", "")),
                width_m=float(d.get("width_m", 0.5e-3)),
                layer_name=str(d.get("layer_name", "")),
            )
            for d in raw.get("lumped_elements", [])
        ]
        ports = [
            AutoPortSpec(
                port_id=int(d["port_id"]),
                name=str(d["name"]),
                signal_net=str(d["signal_net"]),
                ref_gnd_net=str(d["ref_gnd_net"]),
                signal_xz_m=(float(d["signal_xz_m"][0]), float(d["signal_xz_m"][1])),
                ref_gnd_xz_m=(float(d["ref_gnd_xz_m"][0]), float(d["ref_gnd_xz_m"][1])),
                y_m=float(d["y_m"]),
                z0_ohm=float(d.get("z0_ohm", 50.0)),
                source=str(d.get("source", "auto_connector")),
                layer_name=str(d.get("layer_name", "")),
            )
            for d in raw.get("ports", [])
        ]
        trace_segments = [
            TraceSegmentRef(
                seg_id=str(d["seg_id"]),
                index_in_file=int(d["index_in_file"]),
                start_mm=(float(d["start_mm"][0]), float(d["start_mm"][1])),
                end_mm=(float(d["end_mm"][0]), float(d["end_mm"][1])),
                width_mm=float(d["width_mm"]),
                layer_name=str(d["layer_name"]),
                net=str(d.get("net", "")),
                local_start_xz_m=(
                    float(d.get("local_start_xz_m", [0.0, 0.0])[0]),
                    float(d.get("local_start_xz_m", [0.0, 0.0])[1]),
                ),
                local_end_xz_m=(
                    float(d.get("local_end_xz_m", [0.0, 0.0])[0]),
                    float(d.get("local_end_xz_m", [0.0, 0.0])[1]),
                ),
            )
            for d in raw.get("trace_segments", [])
        ]
        comp_pads_raw = raw.get("component_pads", {})
        comp_pads: dict[str, list[dict[str, Any]]] = {}
        if isinstance(comp_pads_raw, dict):
            for rk, plist in comp_pads_raw.items():
                if isinstance(plist, list):
                    comp_pads[str(rk)] = [dict(p) for p in plist if isinstance(p, dict)]
        src_meta_raw = raw.get("source_meta", {})
        src_meta = dict(src_meta_raw) if isinstance(src_meta_raw, dict) else {}
        return cls(
            name=str(raw["name"]),
            x_span_m=float(raw["x_span_m"]),
            z_span_m=float(raw["z_span_m"]),
            layers=[StackupLayer(**d) for d in raw.get("layers", [])],
            traces=[TraceRect(**d) for d in raw.get("traces", [])],
            vias=vias,
            trace_polys=trace_polys,
            antipads=antipads,
            keepouts=keepouts,
            lumped_elements=lumped,
            ports=ports,
            trace_segments=trace_segments,
            component_pads=comp_pads,
            source_meta=src_meta,
        )


def _resolve_3d_port_axis(ir: LayoutDesignIR) -> tuple[str, int, int]:
    """Determine waveport boundary axis and `(lo_face_tag, hi_face_tag)` from `ir.ports`.

    Returns ``("z", 11, 12)`` or ``("x", 11, 12)`` (swapping `11`/`12` if port 0 is on the
    high-coordinate face). Raises ``ValueError`` if 2 ports do not sit on opposite outer
    board edges instead of silently placing waveports on empty orthogonal walls.
    """
    if len(ir.ports) == 0:
        return "z", 11, 12
    if len(ir.ports) != 2:
        raise ValueError(
            f"3D layout_ir solver supports only 0 or 2 ports, got {len(ir.ports)} ports "
            f"on {ir.name!r}. Refusing to silently downgrade to a 2-port waveguide box; "
            "use `rfauto-helm solve-board --layout-file <path>` for N-port layouts."
        )
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)
    tol_x = max(1.0e-5, 0.02 * x_span)
    tol_z = max(1.0e-5, 0.02 * z_span)
    x0, z0 = float(ir.ports[0].signal_xz_m[0]), float(ir.ports[0].signal_xz_m[1])
    x1, z1 = float(ir.ports[1].signal_xz_m[0]), float(ir.ports[1].signal_xz_m[1])

    p0_z_lo = abs(z0) <= tol_z
    p0_z_hi = abs(z0 - z_span) <= tol_z
    p1_z_lo = abs(z1) <= tol_z
    p1_z_hi = abs(z1 - z_span) <= tol_z
    if p0_z_lo and p1_z_hi:
        return "z", 11, 12
    if p0_z_hi and p1_z_lo:
        return "z", 12, 11

    p0_x_lo = abs(x0) <= tol_x
    p0_x_hi = abs(x0 - x_span) <= tol_x
    p1_x_lo = abs(x1) <= tol_x
    p1_x_hi = abs(x1 - x_span) <= tol_x
    if p0_x_lo and p1_x_hi:
        return "x", 11, 12
    if p0_x_hi and p1_x_lo:
        return "x", 12, 11

    raise ValueError(
        f"3D layout_ir solver requires 2 ports on opposite outer board boundaries "
        f"(x=0/x={x_span:.6g}m or z=0/z={z_span:.6g}m), got ports at "
        f"({x0:.6g}, {z0:.6g})m and ({x1:.6g}, {z1:.6g})m on {ir.name!r}. "
        "Use `rfauto-helm solve-board --layout-file <path>` for interior or arbitrary ports."
    )


def _mesh_layout_ir_unified(
    ir: LayoutDesignIR,
    *,
    copper_thickness_m: float = 0.0,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    hilbert_order: bool = True,
    use_cdt: bool | None = None,
    min_angle_deg: float = 20.0,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
) -> dict[str, Any]:
    """Unified Dompierre-extruded 3D RF layout mesher with pure-Rust `spade` 2D CDT + Ruppert.

    Automatically uses pure-Rust `spade` 2D Constrained Delaunay Triangulation + Ruppert quality
    refinement whenever arbitrary polygons (`TracePoly`), `CircularAntipad`, or true cylindrical
    `ViaCyl` (`n_sides >= 12`, default `16`) are present, and parity-alternating rectilinear grids
    for pure rectangular layouts. Produces zero hanging nodes, zero slivers, and `det(J) > 0`.
    """
    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = float(sorted_layers[0].y_bot_m)
    y_hi = float(sorted_layers[-1].y_top_m)
    t_cu = max(float(copper_thickness_m), 0.0)
    tol = 1e-9 * max(float(ir.x_span_m), float(ir.z_span_m), abs(y_hi - y_lo), 1e-3)

    y_pts: set[float] = {y_lo, y_hi}
    for ly in sorted_layers:
        y_pts.update(
            np.linspace(
                float(ly.y_bot_m), float(ly.y_top_m), max(1, int(ny_per_layer)) + 1
            ).tolist()
        )
    for tr in ir.traces:
        y_pts.add(float(tr.y_m))
        if t_cu > 0.0 and float(tr.y_m) + t_cu < y_hi - 1e-12:
            y_pts.add(float(tr.y_m) + t_cu)
    for tp in ir.trace_polys:
        y_pts.add(float(tp.y_m))
        if t_cu > 0.0 and float(tp.y_m) + t_cu < y_hi - 1e-12:
            y_pts.add(float(tp.y_m) + t_cu)
    for ap in ir.antipads:
        y_pts.add(float(ap.y_m))
    for vv in ir.vias:
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vy1 > vy0 + 1e-12:
            y_pts.update([vy0, vy1])

    def _dedupe_coords(vals: np.ndarray, tol_c: float = 1e-11) -> np.ndarray:
        s = np.sort(np.asarray(vals, dtype=np.float64))
        keep = [float(s[0])]
        for v in s[1:]:
            if float(v) - keep[-1] > tol_c:
                keep.append(float(v))
        return np.asarray(keep, dtype=np.float64)

    ys = _dedupe_coords(np.array(sorted(y_pts), dtype=np.float64))
    need_cdt = (
        bool(ir.vias or ir.trace_polys or ir.antipads or use_voronoi_lfs)
        if use_cdt is None
        else bool(use_cdt)
    )

    cdt_stats: dict[str, Any] | None = None
    via_polys: list[tuple[list[tuple[float, float]], float, float]] = []
    antipad_polys: list[tuple[list[tuple[float, float]], float]] = []
    mesher_backend = "rect_dompierre"

    if need_cdt:
        uv_2d, base_tris, cdt_stats, via_polys, antipad_polys = _build_pslg_triangulation(
            ir,
            nx=nx,
            nz=nz,
            min_angle_deg=min_angle_deg,
            use_voronoi_lfs=use_voronoi_lfs,
            lfs_scale=lfs_scale,
        )
        verts, all_tets, _ = _extrude_dompierre_fast(uv_2d, base_tris, ys, extrude_axis=1)
        mesher_backend = "spade_cdt_dompierre"
    else:
        x_pts: set[float] = {0.0, float(ir.x_span_m)}
        z_pts: set[float] = {0.0, float(ir.z_span_m)}
        for tr in ir.traces:
            x_pts.update([float(tr.x_min_m), float(tr.x_max_m)])
            z_pts.update([float(tr.z_min_m), float(tr.z_max_m)])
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
        try:
            uv_2d, base_tris = _build_rect_2d_triangulation(xs, zs, mirror_symmetric=True)
            verts, all_tets, _ = _extrude_dompierre_fast(uv_2d, base_tris, ys, extrude_axis=1)
        except ImportError:
            verts, all_tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)
            mesher_backend = "graded_box_kuhn"

    centroids = verts[all_tets].mean(axis=1)
    cen_xz = centroids[:, [0, 2]]
    n_all = int(all_tets.shape[0])

    # Precompute antipad masks on 3D centroids (matching exact CDT polygon boundary)
    def _in_antipad_at_y(pts_xz: np.ndarray, y_plane: float) -> np.ndarray:
        if not antipad_polys or pts_xz.shape[0] == 0:
            return np.zeros(pts_xz.shape[0], dtype=bool)
        mask = np.zeros(pts_xz.shape[0], dtype=bool)
        for poly_ap, ay in antipad_polys:
            if abs(ay - y_plane) <= max(tol, 1e-9):
                mask |= _points_in_polygon_2d(pts_xz, poly_ap)
        return mask

    def _in_trace_plane_2d(pts_xz: np.ndarray, y_plane: float) -> np.ndarray:
        if pts_xz.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        in_tr = np.zeros(pts_xz.shape[0], dtype=bool)
        for tr in ir.traces:
            if abs(float(tr.y_m) - y_plane) <= max(tol, 1e-9):
                in_tr |= (
                    (pts_xz[:, 0] >= float(tr.x_min_m))
                    & (pts_xz[:, 0] <= float(tr.x_max_m))
                    & (pts_xz[:, 1] >= float(tr.z_min_m))
                    & (pts_xz[:, 1] <= float(tr.z_max_m))
                )
        for tp in ir.trace_polys:
            if abs(float(tp.y_m) - y_plane) <= max(tol, 1e-9):
                m_poly = _points_in_polygon_2d(pts_xz, tp.vertices_xz_m)
                for hole in tp.cutouts_xz_m:
                    m_poly &= ~_points_in_polygon_2d(pts_xz, hole)
                in_tr |= m_poly
        if antipad_polys:
            in_tr &= ~_in_antipad_at_y(pts_xz, y_plane)
        return in_tr

    is_cu = np.zeros(n_all, dtype=bool)
    trace_y_planes = sorted(
        {float(tr.y_m) for tr in ir.traces} | {float(tp.y_m) for tp in ir.trace_polys}
    )
    if t_cu > 0.0 and trace_y_planes:
        for yp in trace_y_planes:
            y_t = min(yp + t_cu, y_hi)
            y_band = (centroids[:, 1] >= yp) & (centroids[:, 1] <= y_t)
            if np.any(y_band):
                idx_b = np.flatnonzero(y_band)
                in_tr_b = _in_trace_plane_2d(cen_xz[idx_b], yp)
                is_cu[idx_b[in_tr_b]] = True

    is_via = np.zeros(n_all, dtype=bool)
    for poly_v, vy0, vy1 in via_polys:
        y_band = (centroids[:, 1] >= vy0) & (centroids[:, 1] <= vy1)
        if np.any(y_band):
            idx_b = np.flatnonzero(y_band)
            in_v = _points_in_polygon_2d(cen_xz[idx_b], poly_v)
            is_via[idx_b[in_v]] = True

    is_metal = is_cu | is_via
    has_hollow = bool(np.any(is_metal))

    kept_idx = np.flatnonzero(~is_metal)
    tets = all_tets[kept_idx]
    yc = centroids[kept_idx, 1]
    tet_tags = np.full(tets.shape[0], int(sorted_layers[0].tag), dtype=np.int64)
    for ly in sorted_layers:
        tet_tags[(yc >= float(ly.y_bot_m)) & (yc <= float(ly.y_top_m))] = int(ly.tag)

    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_tr: set[tuple[int, int, int]] = set()

    def _is_antipad_face(pt: np.ndarray, y_plane: float) -> bool:
        if not antipad_polys:
            return False
        fc_xz = np.array([[float(np.mean(pt[:, 0])), float(np.mean(pt[:, 2]))]], dtype=np.float64)
        return bool(_in_antipad_at_y(fc_xz, y_plane)[0])

    def _is_sheet_trace_face(pt: np.ndarray) -> bool:
        if not trace_y_planes:
            return False
        for yp in trace_y_planes:
            if np.all(np.abs(pt[:, 1] - yp) <= tol):
                fc_xz = np.array(
                    [[float(np.mean(pt[:, 0])), float(np.mean(pt[:, 2]))]], dtype=np.float64
                )
                if bool(_in_trace_plane_2d(fc_xz, yp)[0]):
                    return True
        return False

    port_axis, tag_lo, tag_hi = _resolve_3d_port_axis(ir)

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
                elif (not m0) and t_cu == 0.0 and trace_y_planes:
                    pt = verts[t0_v]
                    if _is_sheet_trace_face(pt) and key not in seen_tr:
                        seen_tr.add(key)
                        tris_list.append(t0_v)
                        tags_list.append(13)
            elif len(entries) == 1:
                e0, t0_v = entries[0]
                if is_metal[e0]:
                    continue
                pt = verts[t0_v]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(tag_lo if port_axis == "z" else 10)
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(tag_hi if port_axis == "z" else 10)
                elif np.all(np.abs(pt[:, 1] - y_lo) <= tol):
                    if not _is_antipad_face(pt, y_lo):
                        tris_list.append(t0_v)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 1] - y_hi) <= tol):
                    if not _is_antipad_face(pt, y_hi):
                        tris_list.append(t0_v)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 0]) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(tag_lo if port_axis == "x" else 10)
                elif np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol):
                    tris_list.append(t0_v)
                    tags_list.append(tag_hi if port_axis == "x" else 10)
    else:
        for e in range(tets.shape[0]):
            nd = tets[e]
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                pt = verts[tri]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(tag_lo if port_axis == "z" else 10)
                elif np.all(np.abs(pt[:, 2] - float(ir.z_span_m)) <= tol):
                    tris_list.append(tri)
                    tags_list.append(tag_hi if port_axis == "z" else 10)
                elif np.all(np.abs(pt[:, 1] - y_lo) <= tol):
                    if not _is_antipad_face(pt, y_lo):
                        tris_list.append(tri)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 1] - y_hi) <= tol):
                    if not _is_antipad_face(pt, y_hi):
                        tris_list.append(tri)
                        tags_list.append(10)
                elif np.all(np.abs(pt[:, 0]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(tag_lo if port_axis == "x" else 10)
                elif np.all(np.abs(pt[:, 0] - float(ir.x_span_m)) <= tol):
                    tris_list.append(tri)
                    tags_list.append(tag_hi if port_axis == "x" else 10)
                elif _is_sheet_trace_face(pt):
                    sk = sorted(tri)
                    key = (sk[0], sk[1], sk[2])
                    if key not in seen_tr:
                        seen_tr.add(key)
                        tris_list.append(tri)
                        tags_list.append(13)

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
    geom_spec["mesher_backend"] = mesher_backend
    if cdt_stats is not None:
        geom_spec["cdt_stats"] = cdt_stats
    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
        "volume_names": vol_names,
        "surface_names": surf_names,
        "geometry_spec": geom_spec,
        "mesher_backend": mesher_backend,
        "cdt_stats": cdt_stats,
        "n_vias_meshed": len(via_polys),
        "n_trace_polys_meshed": len(ir.trace_polys),
        "n_antipads_meshed": len(antipad_polys),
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
        sid = 100 + idx
        lines.append(
            f"Rectangle({sid}) = {{{tr.x_min_m:.12g}, {tr.y_m:.12g}, {tr.z_min_m:.12g}, "
            f"{dx:.12g}, {dz:.12g}}};"
        )
        # Rotate default OpenCASCADE X-Y Rectangle by +Pi/2 around +X into horizontal X-Z plane
        lines.append(
            f"Rotate {{{{1, 0, 0}}, {{{tr.x_min_m:.12g}, {tr.y_m:.12g}, {tr.z_min_m:.12g}}}, "
            f"Pi/2}} {{ Surface{{{sid}}}; }}"
        )
    for idx, v in enumerate(ir.vias, start=1):
        dy = v.y_top_m - v.y_bot_m
        lines.append(
            f"Cylinder({200 + idx}) = {{{v.x_m:.12g}, {v.y_bot_m:.12g}, {v.z_m:.12g}, "
            f"0, {dy:.12g}, 0, {v.radius_m:.12g}}};"
        )
    pt_id = 1000
    line_id = 2000
    for idx, tp in enumerate(ir.trace_polys, start=1):
        if len(tp.vertices_xz_m) >= 3:
            p_ids: list[int] = []
            for vx, vz in tp.vertices_xz_m:
                pt_id += 1
                lines.append(f"Point({pt_id}) = {{{vx:.12g}, {tp.y_m:.12g}, {vz:.12g}}};")
                p_ids.append(pt_id)
            l_ids: list[int] = []
            for k in range(len(p_ids)):
                line_id += 1
                lines.append(f"Line({line_id}) = {{{p_ids[k]}, {p_ids[(k + 1) % len(p_ids)]}}};")
                l_ids.append(line_id)
            lines.append(f"Curve Loop({300 + idx}) = {{{', '.join(map(str, l_ids))}}};")
            lines.append(f"Plane Surface({300 + idx}) = {{{300 + idx}}};")
    for idx, ap in enumerate(ir.antipads, start=1):
        did = 400 + idx
        lines.append(
            f"Disk({did}) = {{{ap.x_m:.12g}, {ap.y_m:.12g}, {ap.z_m:.12g}, "
            f"{ap.radius_m:.12g}, {ap.radius_m:.12g}}};"
        )
        # Rotate default OpenCASCADE X-Y Disk by +Pi/2 around +X into horizontal X-Z plane
        lines.append(
            f"Rotate {{{{1, 0, 0}}, {{{ap.x_m:.12g}, {ap.y_m:.12g}, {ap.z_m:.12g}}}, "
            f"Pi/2}} {{ Surface{{{did}}}; }}"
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
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
) -> dict[str, Any]:
    """Build a Dompierre 3D tagged mesh with finite solid copper traces and `ViaCyl` walls."""
    cu_um = float(copper_thickness_um)
    if not np.isfinite(cu_um) or cu_um < 0.0:
        raise ValueError(
            f"copper_thickness_um must be finite and >= 0, got {copper_thickness_um!r}"
        )
    t_cu = cu_um * 1e-6
    return _mesh_layout_ir_unified(
        ir,
        copper_thickness_m=t_cu,
        nx=nx,
        nz=nz,
        ny_per_layer=ny_per_layer,
        use_voronoi_lfs=use_voronoi_lfs,
        lfs_scale=lfs_scale,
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
    z_ref_ohm: float | str | None = None,
    mesher: str = "spade",
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Build `(General3DPortSystem, tagged_mesh)` directly from `LayoutDesignIR`.

    Uses `mesher="spade"` (clean-room Rust `spade` 2D CDT + Dompierre conforming extrusion).
    """
    from rfauto_helm.fem.mesh_solver_3d import (
        BoundarySpec,
        MaterialSpec,
        build_general_3d_fem_from_tagged_mesh,
    )

    if len(ir.ports) not in (0, 2):
        raise ValueError(
            f"3D layout_ir solver supports only 0 or 2 ports, got {len(ir.ports)} ports "
            f"on {ir.name!r}. Refusing to silently downgrade to a 2-port waveguide box; "
            "use `rfauto-helm solve-board --layout-file <path>` for N-port layouts."
        )
    if mesher != "spade":
        raise ValueError(f"Unsupported mesher {mesher!r}; expected 'spade'")
    z_ref_p0: float | None = None
    z_ref_p1: float | None = None
    if isinstance(z_ref_ohm, str):
        if z_ref_ohm.strip().lower() != "modal":
            raise ValueError(
                f"Invalid z_ref_ohm {z_ref_ohm!r}; expected positive float, 'modal', or None"
            )
    elif z_ref_ohm is not None:
        zr = float(z_ref_ohm)
        if not np.isfinite(zr) or zr <= 0.0:
            raise ValueError(f"z_ref_ohm must be finite and positive, got {z_ref_ohm!r}")
        z_ref_p0 = zr
        z_ref_p1 = zr
    elif len(ir.ports) == 2:
        p0_z = float(ir.ports[0].z0_ohm)
        p1_z = float(ir.ports[1].z0_ohm)
        z_ref_p0 = p0_z if np.isfinite(p0_z) and p0_z > 0.0 else None
        z_ref_p1 = p1_z if np.isfinite(p1_z) and p1_z > 0.0 else None
    mesh = extrude_layout_ir_to_3d_tagged_mesh(
        ir,
        copper_thickness_um=copper_thickness_um,
        nx=nx,
        nz=nz,
        ny_per_layer=ny_per_layer,
        use_voronoi_lfs=use_voronoi_lfs,
        lfs_scale=lfs_scale,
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
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref_p0, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref_p1, port_axis_dir=(0.0, 1.0, 0.0)
        ),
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
    "AutoPortSpec",
    "CircularAntipad",
    "KeepoutPoly",
    "LayoutDesignIR",
    "LumpedElement",
    "StackupLayer",
    "TracePoly",
    "TraceRect",
    "ViaCyl",
    "build_layout_3d_system",
    "build_tagged_mesh_from_layout_ir",
    "export_layout_ir_to_gmsh_geo",
    "extrude_layout_ir_to_3d_tagged_mesh",
    "gdsfactory_stackup_to_layout_ir",
]
