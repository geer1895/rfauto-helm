"""Autonomous clean-room RF tetrahedral mesher (`rf_mesher`) wrapping Rust `rf_mesher.rs`.

Zero GPL/AGPL dependencies (no Gmsh/Netgen/TetGen linkage) and 100% compatible with
`build_general_3d_fem_from_tagged_mesh` (`mesh_solver_3d.py`).
Supports all 4 canonical RF archetypes:
1. Rectangular waveguide / inductive-iris cavity (`mesh_rect_waveguide_iris`)
2. Multilayer 17-35 um thin-copper microstrip / suspended stripline (`mesh_multilayer_microstrip`)
3. CFD butterfly O-Grid coaxial line / package via (`mesh_coax_ogrid`)
4. 3D microstrip rectangular patch antenna + Huygens box / cavity (`mesh_rect_patch_antenna`)
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.fem.mesh_gold_ref import audit_tet_mesh_reference
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    General3DPortSystem,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.rf_geometry import (
    CoaxOGridSpec,
    MultilayerMicrostripSpec,
    RectPatchAntennaSpec,
    RectWaveguideIrisSpec,
    compute_rf_graded_coords,
)


def _generate_graded_box_fast(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    *,
    mirror_symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate graded box mesh via Rust `generate_graded_box_tet_mesh_rs` with Python fallback."""
    xa = np.ascontiguousarray(xs, dtype=np.float64)
    ya = np.ascontiguousarray(ys, dtype=np.float64)
    za = np.ascontiguousarray(zs, dtype=np.float64)
    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "generate_graded_box_tet_mesh_rs", None)
        if fn is not None:
            out = fn(xa, ya, za, bool(mirror_symmetric))
            return np.asarray(out["vertices"], dtype=np.float64), np.asarray(
                out["tets"], dtype=np.int64
            )
    except ImportError:
        pass
    return build_graded_tet_box(xa, ya, za, mirror_symmetric=mirror_symmetric)


def _extrude_dompierre_fast(
    uv_verts: np.ndarray,
    base_tris: np.ndarray,
    levels: np.ndarray,
    *,
    layer_tags: np.ndarray | None = None,
    extrude_axis: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrude 2D triangulation via Rust Dompierre (1999) prism-to-3-tet kernel."""
    from rfauto_helm import _helm_core

    lt_arg = np.ascontiguousarray(layer_tags, dtype=np.int64) if layer_tags is not None else None
    out = _helm_core.extrude_tri_mesh_dompierre_rs(
        np.ascontiguousarray(uv_verts, dtype=np.float64),
        np.ascontiguousarray(base_tris, dtype=np.int64),
        np.ascontiguousarray(levels, dtype=np.float64),
        lt_arg,
        int(extrude_axis),
    )
    return (
        np.asarray(out["vertices"], dtype=np.float64),
        np.asarray(out["tets"], dtype=np.int64),
        np.asarray(out["tet_tags"], dtype=np.int64),
    )


def apply_hilbert_tet_order(mesh: dict[str, Any]) -> dict[str, Any]:
    """Reorder tetrahedra (and `tet_tags`) along a 3D Hilbert curve for cache locality."""
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    if tets.shape[0] <= 1:
        return mesh
    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "hilbert_order_points", None)
        if fn is None:
            return mesh
        cens = np.ascontiguousarray(verts[tets].mean(axis=1), dtype=np.float64)
        perm = np.asarray(fn(cens), dtype=np.int64)
    except ImportError:
        return mesh
    out = dict(mesh)
    out["tets"] = np.ascontiguousarray(tets[perm], dtype=np.int64)
    if "tet_tags" in mesh:
        out["tet_tags"] = np.ascontiguousarray(
            np.asarray(mesh["tet_tags"], dtype=np.int64)[perm], dtype=np.int64
        )
    return out


def compute_voronoi_lfs_sizing(
    points: np.ndarray,
    segments: np.ndarray,
    *,
    h_min: float | None = None,
    h_max: float | None = None,
    lfs_scale: float = 1.0,
) -> dict[str, Any]:
    """Compute `O(N^2)` half-gap + incident-circumradius sizing for a 2D PSLG (`ABS-012`).

    Combines half-distances to non-incident constrained PSLG segments (`0.5 * d_seg`, `O(N*M)`)
    with circumradii of incident interior `spade 2.15` CDT triangles (NOT Amenta-Bern medial
    axis / pole distance) so narrow slits/gaps/corners receive dense target edge sizes while
    far-field boundaries remain coarse.
    """
    from rfauto_helm import _helm_core

    pts = np.ascontiguousarray(points, dtype=np.float64)
    segs = np.ascontiguousarray(segments, dtype=np.int64)
    res = _helm_core.compute_voronoi_lfs_sizing_rs(
        pts, segs, h_min, h_max, float(lfs_scale)
    )
    return {
        "lfs_per_vertex": np.asarray(res["lfs_per_vertex"], dtype=np.float64),
        "h_target_per_vertex": np.asarray(res["h_target_per_vertex"], dtype=np.float64),
        "voronoi_medial_points": np.asarray(res["voronoi_medial_points"], dtype=np.float64),
        "n_voronoi_medial_pts": int(res["n_voronoi_medial_pts"]),
        "min_lfs": float(res["min_lfs"]),
        "max_lfs": float(res["max_lfs"]),
        "median_lfs": float(res["median_lfs"]),
        "min_h_target": float(res["min_h_target"]),
        "max_h_target": float(res["max_h_target"]),
    }


def generate_delaunay_3d_mesh(
    points: np.ndarray,
    *,
    surface_tris: np.ndarray | None = None,
    surface_tags: np.ndarray | None = None,
    improve_quality: bool = True,
    min_dihedral_target_deg: float = 22.0,
    volume_names: dict[int, str] | None = None,
    surface_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Generate a 3D tetrahedral mesh via clean-room parallel Rust Delaunay / CDT-3D (`V2-06`).

    Uses 3D Hilbert SFC bucketing, lock-free multi-round `rayon` insertion, exact Shewchuk
    predicates (`robust 1.2`), CDT-3D boundary recovery, and 2-3/3-2/SPR sliver removal.
    """
    from rfauto_helm import _helm_core

    pts = np.ascontiguousarray(points, dtype=np.float64)
    st = None if surface_tris is None else np.ascontiguousarray(surface_tris, dtype=np.int64)
    tg = None if surface_tags is None else np.ascontiguousarray(surface_tags, dtype=np.int64)
    raw = _helm_core.tetrahedralize_3d_delaunay_rs(
        pts, st, tg, bool(improve_quality), float(min_dihedral_target_deg)
    )
    tets = np.asarray(raw["tets"], dtype=np.int64)
    return {
        "vertices": np.asarray(raw["vertices"], dtype=np.float64),
        "tets": tets,
        "tet_tags": np.ones(tets.shape[0], dtype=np.int64),
        "tris": np.asarray(raw["surface_tris"], dtype=np.int64),
        "tri_tags": np.asarray(raw["surface_tags"], dtype=np.int64),
        "volume_names": dict(volume_names) if volume_names else {1: "domain"},
        "surface_names": dict(surface_names) if surface_names else {10: "boundary"},
        "mesher_backend": "parallel_delaunay_3d_rs",
        "delaunay_stats": {
            "n_tets": int(raw["n_tets"]),
            "n_vertices": int(raw["n_vertices"]),
            "min_dihedral_deg": float(raw["min_dihedral_deg"]),
            "max_dihedral_deg": float(raw["max_dihedral_deg"]),
            "n_inverted": int(raw["n_inverted"]),
            "n_flips": int(raw["n_flips"]),
            "n_spr_removals": int(raw["n_spr_removals"]),
            "n_parallel_inserted": int(raw["n_parallel_inserted"]),
            "n_deferred_inserted": int(raw["n_deferred_inserted"]),
            "wall_time_ms": float(raw["wall_time_ms"]),
        },
    }


def triangulate_pslg_2d(
    points: np.ndarray,
    segments: np.ndarray,
    *,
    min_angle_deg: float = 22.0,
    max_area: float | None = None,
    min_area: float | None = None,
    max_additional_vertices: int = 8000,
    exclude_outer_faces: bool = False,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
) -> dict[str, Any]:
    """Triangulate a 2D PSLG via pure-Rust `spade` CDT + optional Voronoi LFS Step-0 grading."""
    from rfauto_helm import _helm_core

    pts = np.ascontiguousarray(points, dtype=np.float64)
    segs = np.ascontiguousarray(segments, dtype=np.int64)
    raw = _helm_core.triangulate_pslg_2d_rs(
        pts,
        segs,
        float(min_angle_deg),
        max_area,
        min_area,
        int(max_additional_vertices),
        bool(exclude_outer_faces),
        bool(use_voronoi_lfs),
        float(lfs_scale),
    )
    out: dict[str, Any] = {
        "uv_verts": np.asarray(raw["uv_verts"], dtype=np.float64),
        "tris": np.asarray(raw["tris"], dtype=np.int64),
        "refinement_complete": bool(raw["refinement_complete"]),
        "min_tri_angle_deg": float(raw["min_tri_angle_deg"]),
        "max_tri_area": float(raw["max_tri_area"]),
    }
    if "voronoi_lfs" in raw:
        out["voronoi_lfs"] = {k: float(v) for k, v in dict(raw["voronoi_lfs"]).items()}
    return out


def audit_tet_mesh_quality(
    mesh: dict[str, Any],
    *,
    f_max_hz: float | None = None,
    max_eps_r: float = 1.0,
) -> dict[str, Any]:
    """Run Rust `audit_tet_mesh_quality_rs` (or Python FP64 reference fallback) on a mesh dict."""
    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tris = (
        np.ascontiguousarray(mesh["tris"], dtype=np.int64)
        if "tris" in mesh and mesh["tris"] is not None and len(mesh["tris"]) > 0
        else None
    )
    tri_tags = (
        np.ascontiguousarray(mesh["tri_tags"], dtype=np.int64)
        if "tri_tags" in mesh and mesh["tri_tags"] is not None and len(mesh["tri_tags"]) > 0
        else None
    )
    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "audit_tet_mesh_quality_rs", None)
        if fn is not None:
            res = dict(fn(verts, tets, tris, tri_tags, f_max_hz, float(max_eps_r)))
            res["surface_areas_by_tag"] = {
                int(k): float(v) for k, v in dict(res.get("surface_areas_by_tag", {})).items()
            }
            res["hints"] = [str(h) for h in res.get("hints", [])]
            return res
    except ImportError:
        pass
    rep = audit_tet_mesh_reference(verts, tets, tris=tris, tri_tags=tri_tags)
    d = rep.to_dict()
    d["hints"] = list(rep.warnings)
    return d


def _build_rect_2d_triangulation(
    us: np.ndarray, vs: np.ndarray, *, mirror_symmetric: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Build a conforming 2D triangulation on rectilinear `(us, vs)` grid."""
    nu = int(us.size - 1)
    nv = int(vs.size - 1)
    gu, gv = np.meshgrid(us, vs, indexing="ij")
    uv = np.column_stack([gu.ravel(), gv.ravel()]).astype(np.float64)
    nv1 = nv + 1

    def vid(iu: int, iv: int) -> int:
        return iu * nv1 + iv

    tris: list[list[int]] = []
    for iu in range(nu):
        for iv in range(nv):
            a = vid(iu, iv)
            b = vid(iu + 1, iv)
            c = vid(iu + 1, iv + 1)
            d = vid(iu, iv + 1)
            flip = mirror_symmetric and ((iu + iv) % 2 == 1)
            if not flip:
                tris.append([a, b, c])
                tris.append([a, c, d])
            else:
                tris.append([a, b, d])
                tris.append([b, c, d])
    return uv, np.asarray(tris, dtype=np.int64)


def mesh_rect_waveguide_iris(
    spec: RectWaveguideIrisSpec,
    *,
    hilbert_order: bool = True,
) -> tuple[dict[str, Any], dict[int, MaterialSpec], dict[int, BoundarySpec]]:
    """Archetype 1: Rectangular waveguide or inductive-iris cavity with mirror-symmetric mesh."""
    a_m = float(spec.a_m)
    b_m = float(spec.b_m)
    L_m = float(spec.length_m)

    if spec.iris_positions_z_m:
        x_lo = 0.5 * (a_m - float(spec.iris_gap_m))
        x_hi = 0.5 * (a_m + float(spec.iris_gap_m))
        nx_side = max(1, spec.nx // 4)
        nx_gap = max(2, spec.nx - 2 * nx_side)
        if nx_gap % 2 == 1:
            nx_gap += 1
        xs = np.concatenate(
            [
                np.linspace(0.0, x_lo, nx_side + 1)[:-1],
                np.linspace(x_lo, x_hi, nx_gap + 1)[:-1],
                np.linspace(x_hi, a_m, nx_side + 1),
            ]
        )
        z_anchors = (
            [0.0]
            + sorted(float(z) for z in spec.iris_positions_z_m if 0.0 < z < L_m)
            + [L_m]
        )
        zs = compute_rf_graded_coords(
            z_anchors,
            h_max_m=L_m / max(spec.nz, 2),
            min_cells_per_span=2,
            force_even_total=True,
        )
    else:
        nx_e = spec.nx if spec.nx % 2 == 0 else spec.nx + 1
        nz_e = spec.nz if spec.nz % 2 == 0 else spec.nz + 1
        xs = np.linspace(0.0, a_m, max(2, nx_e) + 1)
        zs = np.linspace(0.0, L_m, max(2, nz_e) + 1)
    ny_e = spec.ny if spec.ny % 2 == 0 else spec.ny + 1
    ys = np.linspace(0.0, b_m, max(2, ny_e) + 1)

    verts, tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)

    tol = 1e-9 * max(a_m, b_m, L_m, 1e-3)
    x_lo = 0.5 * (a_m - float(spec.iris_gap_m))
    x_hi = 0.5 * (a_m + float(spec.iris_gap_m))
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_iris: set[tuple[int, int, int]] = set()

    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pt[:, 2] - L_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - a_m) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - b_m) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(10)
            elif spec.iris_positions_z_m:
                for z_ir in spec.iris_positions_z_m:
                    if np.all(np.abs(pt[:, 2] - float(z_ir)) <= tol) and (
                        np.all(pt[:, 0] <= x_lo + tol) or np.all(pt[:, 0] >= x_hi - tol)
                    ):
                        sk = sorted(tri)
                        key = (sk[0], sk[1], sk[2])
                        if key not in seen_iris:
                            seen_iris.add(key)
                            tris_list.append(tri)
                            tags_list.append(13)
                        break

    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
        "volume_names": {1: "waveguide_interior"},
        "surface_names": {10: "pec_walls", 11: "port1", 12: "port2", 13: "iris"},
        "geometry_spec": spec.to_dict(),
    }
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)

    wall_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(spec.sibc_sigma))
        if spec.sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    mats = {1: MaterialSpec(eps_r=float(spec.eps_r), tan_delta=float(spec.tan_delta))}
    z_ref = float(spec.z_ref_ohm) if spec.z_ref_ohm is not None else None
    bcs: dict[int, BoundarySpec] = {
        10: wall_bc,
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref, port_axis_dir=(0.0, 1.0, 0.0)
        ),
    }
    if seen_iris:
        bcs[13] = wall_bc
    return mesh, mats, bcs


def mesh_multilayer_microstrip(
    spec: MultilayerMicrostripSpec,
    *,
    hilbert_order: bool = True,
) -> tuple[dict[str, Any], dict[int, MaterialSpec], dict[int, BoundarySpec]]:
    """Archetype 2: Multilayer 17-35 um thin-copper microstrip / suspended stripline
    using Dompierre (1999) conforming prism-to-3-tet extrusion (zero slivers)."""
    x_l = -0.5 * float(spec.w_trace_m)
    x_r = 0.5 * float(spec.w_trace_m)
    x_half = float(spec.x_half_m)
    L_m = float(spec.length_m)
    t_cu = max(float(spec.copper_thickness_m), 0.0)

    # Edge-clustered symmetric X coordinates resolving trace edges cleanly
    d_side = x_half - 0.5 * float(spec.w_trace_m)
    side_offs = d_side * (np.linspace(0.0, 1.0, max(spec.nx_side, 2) + 1) ** 2.0)
    x_left = x_l - side_offs[::-1]
    x_right = x_r + side_offs
    nx_tr = max(spec.nx_trace, 2)
    if nx_tr % 2 == 1:
        nx_tr += 1
    xs = np.concatenate([x_left[:-1], np.linspace(x_l, x_r, nx_tr + 1)[:-1], x_right])
    zs = np.linspace(0.0, L_m, max(spec.nz, 2) + 1)

    # Vertical Y levels through bottom air (optional), multilayer substrates, thin copper, top air
    y_cur = 0.0
    y_levels_list: list[float] = [0.0]
    slab_tags_list: list[int] = []
    mats: dict[int, MaterialSpec] = {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)}
    vol_names: dict[int, str] = {1: "air"}

    if spec.air_h_bot_m > 0.0:
        n_b = max(spec.ny_air_bot, 1)
        y_b = np.linspace(y_cur, y_cur + float(spec.air_h_bot_m), n_b + 1)[1:]
        y_levels_list.extend(y_b.tolist())
        slab_tags_list.extend([1] * n_b)
        y_cur += float(spec.air_h_bot_m)

    y_sub_bot = y_cur
    if spec.extra_sub_layers:
        for ly in spec.extra_sub_layers:
            n_s = max(int(ly.n_sublayers), 1)
            ys_l = np.linspace(y_cur, y_cur + float(ly.thickness_m), n_s + 1)[1:]
            y_levels_list.extend(ys_l.tolist())
            slab_tags_list.extend([int(ly.tag)] * n_s)
            mats[int(ly.tag)] = MaterialSpec(eps_r=float(ly.eps_r), tan_delta=float(ly.tan_delta))
            vol_names[int(ly.tag)] = str(ly.name)
            y_cur += float(ly.thickness_m)
    else:
        n_s = max(spec.ny_sub, 1)
        ys_s = np.linspace(y_cur, y_cur + float(spec.sub_h_m), n_s + 1)[1:]
        y_levels_list.extend(ys_s.tolist())
        slab_tags_list.extend([2] * n_s)
        mats[2] = MaterialSpec(eps_r=float(spec.eps_r_sub), tan_delta=float(spec.tan_delta_sub))
        vol_names[2] = "substrate"
        y_cur += float(spec.sub_h_m)

    y_sub_top = y_cur
    y_cu_top = y_sub_top + t_cu
    if t_cu > 0.0:
        # Thin copper slab: 1 Dompierre layer of exact thickness `t_cu` (zero slivers!)
        y_levels_list.append(y_cu_top)
        slab_tags_list.append(1)  # air outside trace; copper tets hollowed out below
        y_cur = y_cu_top

    n_top = max(spec.ny_air_top, 2)
    y_air_t = y_cur + float(spec.air_h_top_m) * (np.linspace(0.0, 1.0, n_top + 1)[1:] ** 1.8)
    y_levels_list.extend(y_air_t.tolist())
    slab_tags_list.extend([1] * n_top)
    y_top = float(y_levels_list[-1])

    uv_2d, base_tris = _build_rect_2d_triangulation(xs, zs, mirror_symmetric=True)
    verts, all_tets, all_tags = _extrude_dompierre_fast(
        uv_2d,
        base_tris,
        np.asarray(y_levels_list, dtype=np.float64),
        layer_tags=np.asarray(slab_tags_list, dtype=np.int64),
        extrude_axis=1,
    )

    tol = 1e-9 * max(x_half, y_top, L_m, 1e-3)
    tris_list: list[list[int]] = []
    tags_list: list[int] = []

    if t_cu > 0.0:
        cens = verts[all_tets].mean(axis=1)
        is_cu = (
            (cens[:, 0] >= x_l)
            & (cens[:, 0] <= x_r)
            & (cens[:, 1] >= y_sub_top)
            & (cens[:, 1] <= y_cu_top)
        )
        face_adj: dict[tuple[int, int, int], list[tuple[int, list[int]]]] = defaultdict(list)
        for e in range(all_tets.shape[0]):
            nd = all_tets[e]
            for ia, ib, ic in LOCAL_FACES:
                tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
                sk = sorted(tri)
                face_adj[(sk[0], sk[1], sk[2])].append((e, tri))

        kept = np.flatnonzero(~is_cu)
        tets = all_tets[kept]
        tet_tags = all_tags[kept]

        for entries in face_adj.values():
            if len(entries) == 2:
                (e0, t0), (e1, _) = entries
                if bool(is_cu[e0]) != bool(is_cu[e1]):
                    tris_list.append(t0)
                    tags_list.append(13)
            elif len(entries) == 1:
                e0, t0 = entries[0]
                if is_cu[e0]:
                    continue
                pt = verts[t0]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(t0)
                    tags_list.append(11)
                elif np.all(np.abs(pt[:, 2] - L_m) <= tol):
                    tris_list.append(t0)
                    tags_list.append(12)
                elif np.all(np.abs(pt[:, 1]) <= tol):
                    tris_list.append(t0)
                    tags_list.append(10)
                elif (
                    np.all(np.abs(pt[:, 0] + x_half) <= tol)
                    or np.all(np.abs(pt[:, 0] - x_half) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_top) <= tol)
                ):
                    tris_list.append(t0)
                    tags_list.append(14)
    else:
        tets = all_tets
        tet_tags = all_tags
        seen_strip: set[tuple[int, int, int]] = set()
        for e in range(tets.shape[0]):
            nd = tets[e]
            for ia, ib, ic in LOCAL_FACES:
                tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
                pt = verts[tri]
                if np.all(np.abs(pt[:, 2]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(11)
                elif np.all(np.abs(pt[:, 2] - L_m) <= tol):
                    tris_list.append(tri)
                    tags_list.append(12)
                elif np.all(np.abs(pt[:, 1]) <= tol):
                    tris_list.append(tri)
                    tags_list.append(10)
                elif (
                    np.all(np.abs(pt[:, 0] + x_half) <= tol)
                    or np.all(np.abs(pt[:, 0] - x_half) <= tol)
                    or np.all(np.abs(pt[:, 1] - y_top) <= tol)
                ):
                    tris_list.append(tri)
                    tags_list.append(14)
                elif (
                    np.all(np.abs(pt[:, 1] - y_sub_top) <= tol)
                    and np.all(pt[:, 0] >= x_l - tol)
                    and np.all(pt[:, 0] <= x_r + tol)
                ):
                    sk = sorted(tri)
                    key = (sk[0], sk[1], sk[2])
                    if key not in seen_strip:
                        seen_strip.add(key)
                        tris_list.append(tri)
                        tags_list.append(13)

    del y_sub_bot
    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
        "volume_names": vol_names,
        "surface_names": {
            10: "ground_pec",
            11: "port1",
            12: "port2",
            13: "signal_trace",
            14: "outer_walls",
        },
        "geometry_spec": spec.to_dict(),
    }
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)

    strip_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(spec.sibc_sigma))
        if spec.sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    z_ref = float(spec.z_ref_ohm) if spec.z_ref_ohm is not None else None
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: strip_bc,
        14: BoundarySpec(kind=spec.side_top_bc),
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref, port_axis_dir=(0.0, 1.0, 0.0)
        ),
    }
    return mesh, mats, bcs


def mesh_coax_ogrid(
    spec: CoaxOGridSpec,
    *,
    hilbert_order: bool = True,
    curved_p2: bool = False,
) -> tuple[dict[str, Any], dict[int, MaterialSpec], dict[int, BoundarySpec]]:
    """Archetype 3: CFD butterfly O-Grid coaxial line / package via via Rust kernel."""
    from rfauto_helm import _helm_core

    n_z_eff = int(spec.n_z)
    if curved_p2 and n_z_eff >= 6:
        dr = (float(spec.r_outer_m) - float(spec.r_inner_m)) / float(max(int(spec.n_radial), 1))
        d_theta = 0.5 * math.pi / float(max(int(spec.n_theta_per_quad), 1))
        r_mid = 0.5 * (float(spec.r_inner_m) + float(spec.r_outer_m))
        h_t = max(min(dr, r_mid * d_theta), 1.0e-9)
        dz = float(spec.length_m) / float(max(n_z_eff, 1))
        if dz / h_t > 10.0:
            n_z_target = int(math.ceil(float(spec.length_m) / (10.0 * h_t)))
            n_z_eff = max(n_z_eff, min(n_z_target, 32))

    raw = _helm_core.generate_coax_ogrid_tet_mesh_rs(
        float(spec.r_inner_m),
        float(spec.r_outer_m),
        float(spec.length_m),
        int(spec.n_radial),
        int(spec.n_theta_per_quad),
        n_z_eff,
        float(spec.radial_grading),
        bool(spec.include_center_post),
        float(spec.r_core_frac),
    )
    verts = np.asarray(raw["vertices"], dtype=np.float64)
    tets = np.asarray(raw["tets"], dtype=np.int64)
    tet_tags = np.asarray(raw["tet_tags"], dtype=np.int64)
    tris = np.asarray(raw["tris"], dtype=np.int64)
    tri_tags = np.asarray(raw["tri_tags"], dtype=np.int64)

    # Remove interior center-post metal tets (tag 2) so no spurious air cavity is meshed inside
    # the solid center conductor; tag 13 (inner_conductor) remains owned by dielectric tets (tag 1).
    if spec.include_center_post:
        keep_tet_mask = tet_tags != 2
        tets = np.ascontiguousarray(tets[keep_tet_mask], dtype=np.int64)
        tet_tags = np.ascontiguousarray(tet_tags[keep_tet_mask], dtype=np.int64)
        keep_tri_mask = (tri_tags != 14) & (tri_tags != 15)
        tris = np.ascontiguousarray(tris[keep_tri_mask], dtype=np.int64)
        tri_tags = np.ascontiguousarray(tri_tags[keep_tri_mask], dtype=np.int64)
        used_verts = np.unique(tets.ravel())
        if used_verts.size < verts.shape[0]:
            remap = np.full(verts.shape[0], -1, dtype=np.int64)
            remap[used_verts] = np.arange(used_verts.size, dtype=np.int64)
            verts = np.ascontiguousarray(verts[used_verts], dtype=np.float64)
            tets = np.ascontiguousarray(remap[tets], dtype=np.int64)
            tris = np.ascontiguousarray(remap[tris], dtype=np.int64)

    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": tris,
        "tri_tags": tri_tags,
        "volume_names": {1: "coax_dielectric"},
        "surface_names": {
            10: "outer_shield",
            11: "port1",
            12: "port2",
            13: "inner_conductor",
        },
        "geometry_spec": spec.to_dict(),
    }
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)

    cond_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(spec.sibc_sigma))
        if spec.sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    mats = {
        1: MaterialSpec(eps_r=float(spec.eps_r), tan_delta=float(spec.tan_delta)),
    }
    z_ref = float(spec.z_ref_ohm) if spec.z_ref_ohm is not None else None
    bcs: dict[int, BoundarySpec] = {
        10: cond_bc,
        13: cond_bc,
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref, port_axis_dir=(1.0, 0.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref, port_axis_dir=(1.0, 0.0, 0.0)
        ),
    }
    return mesh, mats, bcs


def mesh_rect_patch_antenna(
    spec: RectPatchAntennaSpec,
    *,
    hilbert_order: bool = True,
) -> tuple[dict[str, Any], dict[int, MaterialSpec], dict[int, BoundarySpec]]:
    """Archetype 4: 3D microstrip rectangular patch antenna (open ABC/UPML + enclosed Huygens
    NTFF box) or shielded patch resonator cavity variant (`enclosure_kind='cavity'`)."""
    L = float(spec.patch_length_m)
    W = float(spec.patch_width_m)
    h = float(spec.sub_h_m)
    t_cu = max(float(spec.copper_thickness_m), 0.0)
    x_p0, x_p1 = -0.5 * L, 0.5 * L
    y_p0, y_p1 = -0.5 * W, 0.5 * W
    x_f = spec.resolved_feed_x_m()
    y_f0, y_f1 = -0.5 * float(spec.feed_width_m), 0.5 * float(spec.feed_width_m)

    x_s0, x_s1 = x_p0 - float(spec.sub_margin_m), x_p1 + float(spec.sub_margin_m)
    y_s0, y_s1 = y_p0 - float(spec.sub_margin_m), y_p1 + float(spec.sub_margin_m)

    is_cavity = spec.enclosure_kind == "cavity"
    air_xy = 0.0 if is_cavity else float(spec.air_margin_xy_m)
    air_bot = 0.0 if is_cavity else float(spec.air_bot_m)
    x_a0, x_a1 = x_s0 - air_xy, x_s1 + air_xy
    y_a0, y_a1 = y_s0 - air_xy, y_s1 + air_xy
    z_bot = -air_bot
    z_gnd = 0.0
    z_sub = h
    z_cu = h + t_cu
    z_top = z_cu + float(spec.air_top_m)

    # X grid: preserves outer airbox, substrate edges, patch edges (with fringing-edge
    # clustering `~0.6*h` on both sides of +/-L/2!), and exact feed plane `x_f`
    d_fringe_x = min(0.6 * h, 0.12 * L, 0.35 * float(spec.sub_margin_m))
    x_anchors: list[float] = [x_s0, x_p0, x_f, x_p1, x_s1]
    if d_fringe_x > 1e-6:
        if x_p0 - d_fringe_x > x_s0 + 1e-6:
            x_anchors.append(x_p0 - d_fringe_x)
        if x_p0 + d_fringe_x < x_f - 1e-6:
            x_anchors.append(x_p0 + d_fringe_x)
        if x_p1 - d_fringe_x > x_f + 1e-6:
            x_anchors.append(x_p1 - d_fringe_x)
        if x_p1 + d_fringe_x < x_s1 - 1e-6:
            x_anchors.append(x_p1 + d_fringe_x)
    if not is_cavity and spec.enclosure_kind != "febi":
        x_anchors.extend([x_a0, x_a1])
    x_anchors_sorted = sorted({round(v, 11): v for v in x_anchors}.values())
    # Cluster cells near radiating edges x_p0 and x_p1
    x_edge_idx = {
        idx
        for idx, xv in enumerate(x_anchors_sorted)
        if abs(xv - x_p0) <= 1e-9 or abs(xv - x_p1) <= 1e-9
    }
    xs_core = compute_rf_graded_coords(
        x_anchors_sorted,
        h_max_m=max(
            L / max(spec.n_patch_x, 2), float(spec.air_margin_xy_m) / max(spec.n_air_xy, 2)
        ),
        h_edge_m=max(d_fringe_x, 1e-4),
        grading_ratio=1.6,
        min_cells_per_span=1,
        cluster_indices=x_edge_idx,
    )
    if spec.enclosure_kind == "febi":
        n_ax = max(int(spec.n_air_xy), 1)
        xs = np.unique(
            np.concatenate(
                [
                    np.linspace(x_a0, x_s0, n_ax + 1)[:-1],
                    xs_core,
                    np.linspace(x_s1, x_a1, n_ax + 1)[1:],
                ]
            )
        )
    else:
        xs = xs_core

    # Y grid: strictly symmetric about `y = 0` with fringing clustering at +/-W/2!
    d_fringe_y = min(0.8 * h, 0.12 * W, 0.35 * float(spec.sub_margin_m))
    y_pos_anchors: list[float] = [0.0, y_f1, y_p1, y_s1]
    if d_fringe_y > 1e-6 and y_p1 + d_fringe_y < y_s1 - 1e-6:
        y_pos_anchors.append(y_p1 + d_fringe_y)
    if not is_cavity and spec.enclosure_kind != "febi":
        y_pos_anchors.append(y_a1)
    y_pos_sorted = sorted({round(v, 11): v for v in y_pos_anchors}.values())
    y_edge_idx = {idx for idx, yv in enumerate(y_pos_sorted) if abs(yv - y_p1) <= 1e-9}
    y_pos_core = compute_rf_graded_coords(
        y_pos_sorted,
        h_max_m=max(
            W / max(spec.n_patch_y, 2), float(spec.air_margin_xy_m) / max(spec.n_air_xy, 2)
        ),
        h_edge_m=max(d_fringe_y, 1e-4),
        grading_ratio=1.6,
        min_cells_per_span=1,
        cluster_indices=y_edge_idx,
    )
    if spec.enclosure_kind == "febi":
        n_ay = max(int(spec.n_air_xy), 1)
        y_pos = np.unique(np.concatenate([y_pos_core, np.linspace(y_s1, y_a1, n_ay + 1)[1:]]))
    else:
        y_pos = y_pos_core
    ys = np.unique(np.concatenate([-y_pos[:0:-1], y_pos]))

    # Z grid: optional air below finite ground, substrate, optional thin copper,
    # edge-clustered air layer right above patch `z_cu + 0.7*h`, graded to `z_top`
    z_parts = []
    if not is_cavity and air_bot > 0.0:
        n_ab = max(spec.n_air_bot, 1)
        z_parts.append(np.linspace(z_bot, z_gnd, n_ab + 1)[:-1])
    z_parts.append(np.linspace(z_gnd, z_sub, max(spec.n_sub_z, 1) + 1)[:-1])
    if t_cu > 0.0:
        z_parts.append(np.array([z_sub], dtype=np.float64))
    if spec.enclosure_kind == "febi":
        n_at_fb = max(int(spec.n_air_top), 1)
        d_fringe_z = min(0.7 * h, 0.35 * float(spec.air_top_m))
        if n_at_fb == 1:
            z_air_up = np.array([z_cu, z_top], dtype=np.float64)
        elif n_at_fb == 2 and d_fringe_z > 1e-6:
            z_air_up = np.array([z_cu, z_cu + d_fringe_z, z_top], dtype=np.float64)
        else:
            z_air_up = np.linspace(z_cu, z_top, n_at_fb + 1, dtype=np.float64)
    else:
        n_at = max(spec.n_air_top, 3)
        d_fringe_z = min(0.7 * h, 0.2 * float(spec.air_top_m))
        z_air_anchors = [z_cu, z_cu + d_fringe_z, z_top] if d_fringe_z > 1e-6 else [z_cu, z_top]
        z_air_up = compute_rf_graded_coords(
            z_air_anchors,
            h_max_m=float(spec.air_top_m) / float(max(n_at - 1, 2)),
            h_edge_m=max(d_fringe_z, 1e-4),
            grading_ratio=1.8,
            min_cells_per_span=1,
            cluster_indices={0},
        )
    z_parts.append(z_air_up)
    zs = np.unique(np.concatenate(z_parts))

    # Kuhn hex-to-6-tet box with mirror_symmetric=True mirrors lateral diagonals across y = 0
    # (since ys has strictly even cell count symmetric about y = 0), preserving exact H-plane
    # mirror symmetry (`detect_symmetry_involutions() > 0`) for 2x DOF folding!
    verts, all_tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)

    cens = verts[all_tets].mean(axis=1)
    tol = 1e-9 * max(abs(x_a1 - x_a0), abs(y_a1 - y_a0), abs(z_top - z_bot), 1e-3)

    # Hollow out finite copper patch tets when `copper_thickness_m > 0`
    if t_cu > 0.0:
        is_cu = (
            (cens[:, 0] >= x_p0)
            & (cens[:, 0] <= x_p1)
            & (cens[:, 1] >= y_p0)
            & (cens[:, 1] <= y_p1)
            & (cens[:, 2] >= z_sub)
            & (cens[:, 2] <= z_cu)
        )
    else:
        is_cu = np.zeros(all_tets.shape[0], dtype=bool)

    kept_idx = np.flatnonzero(~is_cu)
    tets = all_tets[kept_idx]
    cens_k = cens[kept_idx]

    # Volume tags: 1 = air, 2 = dielectric substrate, 3 = optional UPML outer shell
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)
    in_sub = (
        (cens_k[:, 0] >= x_s0)
        & (cens_k[:, 0] <= x_s1)
        & (cens_k[:, 1] >= y_s0)
        & (cens_k[:, 1] <= y_s1)
        & (cens_k[:, 2] >= z_gnd)
        & (cens_k[:, 2] <= z_sub)
    )
    tet_tags[in_sub] = 2

    # Closed free-space Huygens NTFF box planes (strictly inside air around substrate/ground!)
    x_h0 = float(xs[1]) if (not is_cavity and xs[1] < x_s0 - tol) else float(xs[0])
    x_h1 = float(xs[-2]) if (not is_cavity and xs[-2] > x_s1 + tol) else float(xs[-1])
    y_h0 = float(ys[1]) if (not is_cavity and ys[1] < y_s0 - tol) else float(ys[0])
    y_h1 = float(ys[-2]) if (not is_cavity and ys[-2] > y_s1 + tol) else float(ys[-1])
    z_h0 = (
        float(zs[1])
        if (not is_cavity and zs.size >= 4 and zs[1] < z_gnd - tol)
        else float(zs[0])
    )
    z_h1 = float(zs[-2]) if (not is_cavity and zs[-2] > z_cu + tol) else float(zs[-1])

    # Optional UPML outer layer outside the Huygens box
    upml_layers: tuple[tuple[int, float, float], ...] = ()
    if spec.enclosure_kind == "upml" and not is_cavity:
        in_upml = (
            (cens_k[:, 0] < x_h0)
            | (cens_k[:, 0] > x_h1)
            | (cens_k[:, 1] < y_h0)
            | (cens_k[:, 1] > y_h1)
            | (cens_k[:, 2] < z_h0)
            | (cens_k[:, 2] > z_h1)
        )
        tet_tags[in_upml] = 3
        upml_layers = (
            (0, x_h0, x_a0),
            (0, x_h1, x_a1),
            (1, y_h0, y_a0),
            (1, y_h1, y_a1),
            (2, z_h0, z_bot),
            (2, z_h1, z_top),
        )

    # Vectorized extraction of tagged triangles (outer walls, ground, patch, probe port, Huygens)
    tri_parts: list[np.ndarray] = []
    tag_parts: list[np.ndarray] = []
    opp_local = np.array(
        [[v for v in range(4) if v not in lf][0] for lf in LOCAL_FACES], dtype=np.int64
    )

    if t_cu > 0.0 and all_tets.shape[0] > 0:
        af = all_tets[:, LOCAL_FACES].reshape(-1, 3).copy()
        af_opp = all_tets[:, opp_local].reshape(-1)
        af_owner = np.repeat(np.arange(all_tets.shape[0], dtype=np.int64), 4)
        af_s = np.sort(af, axis=1)
        ord_i = np.lexsort((af_s[:, 2], af_s[:, 1], af_s[:, 0]))
        af_so = af_s[ord_i]
        same_pair = np.all(af_so[:-1] == af_so[1:], axis=1)
        cu_diff = is_cu[af_owner[ord_i[:-1]]] != is_cu[af_owner[ord_i[1:]]]
        pair_pos = np.flatnonzero(same_pair & cu_diff)
        if pair_pos.size > 0:
            i0 = ord_i[pair_pos]
            i1 = ord_i[pair_pos + 1]
            keep_face_idx = np.where(~is_cu[af_owner[i0]], i0, i1)
            cu_tris = af[keep_face_idx].copy()
            cu_pts = verts[cu_tris]
            cu_nrm = np.cross(cu_pts[:, 1] - cu_pts[:, 0], cu_pts[:, 2] - cu_pts[:, 0])
            cu_inw = (
                np.einsum("ij,ij->i", cu_nrm, cu_pts[:, 0] - verts[af_opp[keep_face_idx]]) < 0.0
            )
            if bool(np.any(cu_inw)):
                cu_tris[cu_inw, 1], cu_tris[cu_inw, 2] = (
                    cu_tris[cu_inw, 2].copy(),
                    cu_tris[cu_inw, 1].copy(),
                )
            tri_parts.append(cu_tris)
            tag_parts.append(np.full(cu_tris.shape[0], 13, dtype=np.int64))

    faces = tets[:, LOCAL_FACES].reshape(-1, 3).copy()
    opp_v = tets[:, opp_local].reshape(-1)
    pts = verts[faces]
    f_nrm = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    f_inw = np.einsum("ij,ij->i", f_nrm, pts[:, 0] - verts[opp_v]) < 0.0
    if bool(np.any(f_inw)):
        faces[f_inw, 1], faces[f_inw, 2] = (
            faces[f_inw, 2].copy(),
            faces[f_inw, 1].copy(),
        )
        pts = verts[faces]
    px = pts[:, :, 0]
    py = pts[:, :, 1]
    pz = pts[:, :, 2]

    def _unique_masked_faces(mask_1d: np.ndarray) -> np.ndarray:
        idx_m = np.flatnonzero(mask_1d)
        if idx_m.size == 0:
            return np.zeros((0, 3), dtype=np.int64)
        sub_f = faces[idx_m]
        _, first_i = np.unique(np.sort(sub_f, axis=1), axis=0, return_index=True)
        return sub_f[np.sort(first_i)]

    on_outer = (
        np.all(np.abs(px - x_a0) <= tol, axis=1)
        | np.all(np.abs(px - x_a1) <= tol, axis=1)
        | np.all(np.abs(py - y_a0) <= tol, axis=1)
        | np.all(np.abs(py - y_a1) <= tol, axis=1)
        | np.all(np.abs(pz - z_bot) <= tol, axis=1)
        | np.all(np.abs(pz - z_top) <= tol, axis=1)
    )
    outer_idx = np.flatnonzero(on_outer)
    if outer_idx.size > 0:
        tri_parts.append(faces[outer_idx])
        tag_parts.append(
            np.full(outer_idx.size, 10 if is_cavity else 14, dtype=np.int64)
        )

    if not is_cavity:
        m_gnd = (
            np.all(np.abs(pz - z_gnd) <= tol, axis=1)
            & np.all(px >= x_s0 - tol, axis=1)
            & np.all(px <= x_s1 + tol, axis=1)
            & np.all(py >= y_s0 - tol, axis=1)
            & np.all(py <= y_s1 + tol, axis=1)
        )
        gnd_tris = _unique_masked_faces(m_gnd)
        if gnd_tris.shape[0] > 0:
            tri_parts.append(gnd_tris)
            tag_parts.append(np.full(gnd_tris.shape[0], 10, dtype=np.int64))

    if t_cu == 0.0:
        m_patch = (
            np.all(np.abs(pz - z_sub) <= tol, axis=1)
            & np.all(px >= x_p0 - tol, axis=1)
            & np.all(px <= x_p1 + tol, axis=1)
            & np.all(py >= y_p0 - tol, axis=1)
            & np.all(py <= y_p1 + tol, axis=1)
        )
        patch_tris = _unique_masked_faces(m_patch)
        if patch_tris.shape[0] > 0:
            tri_parts.append(patch_tris)
            tag_parts.append(np.full(patch_tris.shape[0], 13, dtype=np.int64))

    m_port = (
        np.all(np.abs(px - x_f) <= tol, axis=1)
        & np.all(py >= y_f0 - tol, axis=1)
        & np.all(py <= y_f1 + tol, axis=1)
        & np.all(pz >= z_gnd - tol, axis=1)
        & np.all(pz <= z_sub + tol, axis=1)
    )
    port_tris = _unique_masked_faces(m_port)
    if port_tris.shape[0] > 0:
        tri_parts.append(port_tris)
        tag_parts.append(np.full(port_tris.shape[0], 11, dtype=np.int64))

    if not is_cavity:
        in_hx = np.all(px >= x_h0 - tol, axis=1) & np.all(px <= x_h1 + tol, axis=1)
        in_hy = np.all(py >= y_h0 - tol, axis=1) & np.all(py <= y_h1 + tol, axis=1)
        in_hz = np.all(pz >= z_h0 - tol, axis=1) & np.all(pz <= z_h1 + tol, axis=1)
        on_hx = (
            np.all(np.abs(px - x_h0) <= tol, axis=1)
            | np.all(np.abs(px - x_h1) <= tol, axis=1)
        ) & in_hy & in_hz
        on_hy = (
            np.all(np.abs(py - y_h0) <= tol, axis=1)
            | np.all(np.abs(py - y_h1) <= tol, axis=1)
        ) & in_hx & in_hz
        on_hz = (
            np.all(np.abs(pz - z_h0) <= tol, axis=1)
            | np.all(np.abs(pz - z_h1) <= tol, axis=1)
        ) & in_hx & in_hy
        huygens_arr = _unique_masked_faces(on_hx | on_hy | on_hz)
        if huygens_arr.shape[0] > 0:
            hbox_c = np.array(
                [0.5 * (x_h0 + x_h1), 0.5 * (y_h0 + y_h1), 0.5 * (z_h0 + z_h1)],
                dtype=np.float64,
            )
            h_pts = verts[huygens_arr]
            h_nrm = np.cross(h_pts[:, 1] - h_pts[:, 0], h_pts[:, 2] - h_pts[:, 0])
            h_inw = np.einsum("ij,ij->i", h_nrm, h_pts[:, 0] - hbox_c[np.newaxis, :]) < 0.0
            if bool(np.any(h_inw)):
                huygens_arr = huygens_arr.copy()
                huygens_arr[h_inw, 1], huygens_arr[h_inw, 2] = (
                    huygens_arr[h_inw, 2].copy(),
                    huygens_arr[h_inw, 1].copy(),
                )
    else:
        huygens_arr = np.zeros((0, 3), dtype=np.int64)

    tris_arr = (
        np.vstack(tri_parts).astype(np.int64, copy=False)
        if tri_parts
        else np.zeros((0, 3), dtype=np.int64)
    )
    tags_arr = (
        np.concatenate(tag_parts).astype(np.int64, copy=False)
        if tag_parts
        else np.zeros(0, dtype=np.int64)
    )

    mesh: dict[str, Any] = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": tris_arr,
        "tri_tags": tags_arr,
        "huygens_tris": huygens_arr,
        "huygens_box_center": np.array(
            [0.5 * (x_h0 + x_h1), 0.5 * (y_h0 + y_h1), 0.5 * (z_h0 + z_h1)], dtype=np.float64
        ),
        "volume_names": {1: "air", 2: "substrate", 3: "upml"},
        "surface_names": {
            10: "ground_pec" if not is_cavity else "cavity_pec",
            11: "lumped_probe_port",
            13: "copper_patch",
            14: "outer_radiation_boundary",
        },
        "geometry_spec": spec.to_dict(),
    }
    if hilbert_order:
        mesh = apply_hilbert_tet_order(mesh)

    mats: dict[int, MaterialSpec] = {
        1: MaterialSpec(eps_r=1.0, tan_delta=0.0),
        2: MaterialSpec(eps_r=float(spec.eps_r), tan_delta=float(spec.tan_delta)),
    }
    if upml_layers:
        mats[3] = MaterialSpec(
            eps_r=1.0,
            tan_delta=0.0,
            upml_layers=upml_layers,
            upml_mode="legacy",
            upml_alpha=3.0,
        )

    patch_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(spec.sibc_sigma))
        if spec.sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    bcs: dict[int, BoundarySpec] = {
        10: BoundarySpec(kind="pec"),
        13: patch_bc,
        11: BoundarySpec(
            kind="lumped_port",
            port_index=0,
            z_ref_ohm=float(spec.z_ref_ohm),
            port_axis_dir=(0.0, 0.0, 1.0),
            lumped_width_m=float(spec.feed_width_m),
            lumped_height_m=float(spec.sub_h_m),
        ),
    }
    if not is_cavity:
        bcs[14] = BoundarySpec(kind="febi" if spec.enclosure_kind == "febi" else "abc")
    return mesh, mats, bcs


def build_rf_system_from_spec(
    spec: RectWaveguideIrisSpec | MultilayerMicrostripSpec | CoaxOGridSpec | RectPatchAntennaSpec,
    *,
    mode_freq_hz: float = 10.0e9,
    port_freq_range_hz: tuple[float, float] | None = None,
    hilbert_order: bool = True,
    curved_p2: bool = False,
    order_mode: str = "2",
) -> tuple[General3DPortSystem, dict[str, Any]]:
    """Generate mesh + build `General3DPortSystem` directly from any of the 4 RF archetype specs."""
    if isinstance(spec, RectWaveguideIrisSpec):
        mesh, mats, bcs = mesh_rect_waveguide_iris(spec, hilbert_order=hilbert_order)
    elif isinstance(spec, MultilayerMicrostripSpec):
        mesh, mats, bcs = mesh_multilayer_microstrip(spec, hilbert_order=hilbert_order)
    elif isinstance(spec, CoaxOGridSpec):
        mesh, mats, bcs = mesh_coax_ogrid(
            spec, hilbert_order=hilbert_order, curved_p2=curved_p2
        )
    elif isinstance(spec, RectPatchAntennaSpec):
        mesh, mats, bcs = mesh_rect_patch_antenna(spec, hilbert_order=hilbert_order)
    else:
        raise TypeError(f"Unsupported RF geometry spec: {type(spec).__name__}")

    use_curved = False
    if curved_p2 and isinstance(spec, CoaxOGridSpec):
        from rfauto_helm.fem.curved_tet_p2 import (
            AnalyticCylinderSpec,
            curve_p2_mesh_analytic_cylinders,
        )

        # Runs strictly AFTER apply_hilbert_tet_order(mesh) inside mesh_coax_ogrid
        cyls = [
            AnalyticCylinderSpec(
                center=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                radius_m=float(spec.r_inner_m),
                axial_min=0.0,
                axial_max=float(spec.length_m),
                surface_tags=(13,),
                name="coax_inner",
            ),
            AnalyticCylinderSpec(
                center=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                radius_m=float(spec.r_outer_m),
                axial_min=0.0,
                axial_max=float(spec.length_m),
                surface_tags=(10,),
                name="coax_outer",
            ),
        ]
        curve_p2_mesh_analytic_cylinders(mesh, cyls, min_det_ratio=0.25)
        mesh["coax_analytic_port"] = {
            "center_xy": (0.0, 0.0),
            "r_inner_m": float(spec.r_inner_m),
            "r_outer_m": float(spec.r_outer_m),
            "axis_idx": (0, 1),
            "eps_r": float(spec.eps_r),
        }
        use_curved = True

    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name=spec.name,
        mode_freq_hz=float(mode_freq_hz),
        port_freq_range_hz=port_freq_range_hz,
        curved_geometry=use_curved,
        order_mode=order_mode,  # type: ignore[arg-type]
    )
    return sys_em, mesh


def write_tagged_gmsh_msh(mesh: dict[str, Any], out_path: str | Path) -> Path:
    """Export a tagged tetrahedral + boundary-triangle mesh to clean Gmsh v4.1 ASCII `.msh`.

    Strictly round-trips through pure-Rust `read_tagged_gmsh_msh` with zero external Gmsh binary.
    """
    from pathlib import Path as _Path

    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64).ravel()
    tris = np.asarray(mesh.get("tris", np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
    tri_tags = np.asarray(
        mesh.get("tri_tags", np.zeros((0,), dtype=np.int64)), dtype=np.int64
    ).ravel()
    vol_names = {int(k): str(v) for k, v in dict(mesh.get("volume_names", {})).items()}
    surf_names = {int(k): str(v) for k, v in dict(mesh.get("surface_names", {})).items()}

    unique_surf_tags = sorted({int(x) for x in tri_tags.tolist()}) if tri_tags.size > 0 else []
    unique_vol_tags = sorted({int(x) for x in tet_tags.tolist()}) if tet_tags.size > 0 else []

    bmin = np.min(verts, axis=0) if verts.shape[0] > 0 else np.zeros(3)
    bmax = np.max(verts, axis=0) if verts.shape[0] > 0 else np.zeros(3)

    lines: list[str] = [
        "$MeshFormat",
        "4.1 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(unique_surf_tags) + len(unique_vol_tags)),
    ]
    for st in unique_surf_tags:
        lines.append(f'2 {st} "{surf_names.get(st, f"surface_{st}")}"')
    for vt in unique_vol_tags:
        lines.append(f'3 {vt} "{vol_names.get(vt, f"volume_{vt}")}"')
    lines.append("$EndPhysicalNames")

    # One entity per unique physical tag (entity_tag == physical_tag)
    lines.extend(
        [
            "$Entities",
            f"0 0 {len(unique_surf_tags)} {len(unique_vol_tags)}",
        ]
    )
    bb = (
        f"{bmin[0]:.12g} {bmin[1]:.12g} {bmin[2]:.12g} "
        f"{bmax[0]:.12g} {bmax[1]:.12g} {bmax[2]:.12g}"
    )
    for st in unique_surf_tags:
        lines.append(f"{st} {bb} 1 {st} 0")
    for vt in unique_vol_tags:
        lines.append(f"{vt} {bb} 1 {vt} 0")
    lines.append("$EndEntities")

    n_v = int(verts.shape[0])
    node_ent = unique_vol_tags[0] if unique_vol_tags else 1
    lines.extend(
        [
            "$Nodes",
            f"1 {n_v} 1 {n_v}",
            f"3 {node_ent} 0 {n_v}",
        ]
    )
    lines.extend(str(i + 1) for i in range(n_v))
    for i in range(n_v):
        lines.append(f"{verts[i, 0]:.16g} {verts[i, 1]:.16g} {verts[i, 2]:.16g}")
    lines.append("$EndNodes")

    surf_blocks: list[tuple[int, np.ndarray]] = [
        (st, tris[tri_tags == st]) for st in unique_surf_tags
    ]
    vol_blocks: list[tuple[int, np.ndarray]] = [
        (vt, tets[tet_tags == vt]) for vt in unique_vol_tags
    ]
    n_blocks = len(surf_blocks) + len(vol_blocks)
    n_elems = int(tris.shape[0] + tets.shape[0])
    lines.extend(
        [
            "$Elements",
            f"{n_blocks} {n_elems} 1 {max(n_elems, 1)}",
        ]
    )
    eid = 1
    for st, arr in surf_blocks:
        lines.append(f"2 {st} 2 {arr.shape[0]}")
        for row in arr:
            lines.append(f"{eid} {int(row[0]) + 1} {int(row[1]) + 1} {int(row[2]) + 1}")
            eid += 1
    for vt, arr in vol_blocks:
        lines.append(f"3 {vt} 4 {arr.shape[0]}")
        for row in arr:
            lines.append(
                f"{eid} {int(row[0]) + 1} {int(row[1]) + 1} {int(row[2]) + 1} {int(row[3]) + 1}"
            )
            eid += 1
    lines.append("$EndElements")

    target = _Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def audit_external_mesh_and_ports(
    mesh: dict[str, Any],
    materials_by_tag: Mapping[int, Any] | None = None,
    boundaries_by_tag: Mapping[int, Any] | None = None,
    *,
    f_max_hz: float | None = None,
) -> dict[str, Any]:
    """Audit an external tagged tetrahedral mesh and its port/boundary assignments.

    Reports per-`tet_tag` volume and element counts, untagged exterior boundary faces
    (which silently become PMC in Maxwell weak form!), worst/degenerate tet coordinates
    and shortest edge coordinates, port triangle counts/planarity/conductor islands, and
    unit-scale sanity warnings.
    """
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(
        mesh.get("tet_tags", np.ones(tets.shape[0], dtype=np.int64)), dtype=np.int64
    )
    tris = np.asarray(mesh.get("tris", np.empty((0, 3), dtype=np.int64)), dtype=np.int64)
    tri_tags = np.asarray(mesh.get("tri_tags", np.empty(0, dtype=np.int64)), dtype=np.int64)
    mats = dict(materials_by_tag or {})
    bcs = dict(boundaries_by_tag or {})
    warnings_out: list[str] = []

    # 1. Per-tet_tag volume & element counts + worst tet / shortest edge coordinates
    n_t = int(tets.shape[0])
    p0 = verts[tets[:, 0]]
    e1 = verts[tets[:, 1]] - p0
    e2 = verts[tets[:, 2]] - p0
    e3 = verts[tets[:, 3]] - p0
    vols = np.abs(np.einsum("ij,ij->i", e1, np.cross(e2, e3))) / 6.0

    per_tag: dict[str, dict[str, Any]] = {}
    for tg in sorted(int(x) for x in np.unique(tet_tags)):
        m = tet_tags == tg
        tv_idx = np.unique(tets[m])
        tv_pts = verts[tv_idx]
        tbb_min = tv_pts.min(axis=0)
        tbb_max = tv_pts.max(axis=0)
        tbb_span_mm = (tbb_max - tbb_min) * 1.0e3
        thickness_mm = float(np.min(tbb_span_mm))
        vol_m3 = float(np.sum(vols[m]))
        thin_warn = bool(thickness_mm > 0.0 and thickness_mm < 0.05)
        cnt_tg = int(np.count_nonzero(m))
        per_tag[str(tg)] = {
            "count": cnt_tg,
            "tet_count": cnt_tg,
            "volume_m3": vol_m3,
            "volume_mm3": vol_m3 * 1.0e9,
            "bbox_min_mm": [float(v) for v in (tbb_min * 1.0e3)],
            "bbox_max_mm": [float(v) for v in (tbb_max * 1.0e3)],
            "bbox_thickness_mm": thickness_mm,
            "thin_layer_warning": thin_warn,
            "has_material": bool(tg in mats),
        }
        if mats and tg not in mats:
            warnings_out.append(
                f"Volume tag {tg} has {cnt_tg} tets but no material entry "
                "(defaults to vacuum eps_r=1.0)."
            )
        if thin_warn:
            warnings_out.append(
                f"Volume tag {tg} has thin bounding-box thickness {thickness_mm:.4f} mm "
                "(< 0.05 mm); verify mesh resolution across the layer."
            )

    min_vol_idx = int(np.argmin(vols)) if n_t > 0 else -1
    worst_tet_centroid = (
        [float(v) for v in verts[tets[min_vol_idx]].mean(axis=0)] if min_vol_idx >= 0 else None
    )
    n_degenerate = int(np.count_nonzero(vols <= 1e-30))
    if n_degenerate > 0:
        warnings_out.append(f"Detected {n_degenerate} degenerate zero-volume tetrahedra.")

    # Vectorized exact minimum dihedral angle across all 6 edges of every tet
    worst_dihedral_deg = 180.0
    worst_dihedral_tet_idx = -1
    worst_dihedral_centroid_m: list[float] | None = None
    if n_t > 0:
        tv = verts[tets]  # (N_t, 4, 3)
        # Outward-ish unnormalized face normals opposite vertices 0, 1, 2, 3
        fn0 = np.cross(tv[:, 2] - tv[:, 1], tv[:, 3] - tv[:, 1])
        fn1 = np.cross(tv[:, 3] - tv[:, 0], tv[:, 2] - tv[:, 0])
        fn2 = np.cross(tv[:, 1] - tv[:, 0], tv[:, 3] - tv[:, 0])
        fn3 = np.cross(tv[:, 2] - tv[:, 0], tv[:, 1] - tv[:, 0])
        # Orient normals consistently outward using dot with opposite vector
        fns = [fn0, fn1, fn2, fn3]
        for fi_n in range(4):
            opp = tv[:, fi_n] - tv[:, (fi_n + 1) % 4]
            sgn_n = np.where(np.einsum("ij,ij->i", fns[fi_n], opp) > 0.0, -1.0, 1.0)
            fns[fi_n] = fns[fi_n] * sgn_n[:, np.newaxis]
            nm = np.maximum(np.linalg.norm(fns[fi_n], axis=1), 1.0e-30)
            fns[fi_n] = fns[fi_n] / nm[:, np.newaxis]
        tet_min_deg = np.full(n_t, 180.0, dtype=np.float64)
        for fa, fb in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            cos_int = np.clip(-np.einsum("ij,ij->i", fns[fa], fns[fb]), -1.0, 1.0)
            ang_deg = np.degrees(np.arccos(cos_int))
            tet_min_deg = np.minimum(tet_min_deg, ang_deg)
        worst_dihedral_tet_idx = int(np.argmin(tet_min_deg))
        worst_dihedral_deg = float(tet_min_deg[worst_dihedral_tet_idx])
        worst_dihedral_centroid_m = [
            float(v) for v in tv[worst_dihedral_tet_idx].mean(axis=0)
        ]

    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    best_elen = float("inf")
    shortest_edge_coords: list[list[float]] | None = None
    shortest_edge_midpoint: list[float] | None = None
    for a, b in pairs:
        diff = verts[tets[:, b]] - verts[tets[:, a]]
        elens = np.linalg.norm(diff, axis=1)
        if elens.size > 0:
            loc_i = int(np.argmin(elens))
            lv = float(elens[loc_i])
            if lv < best_elen:
                best_elen = lv
                ua = int(tets[loc_i, a])
                ub = int(tets[loc_i, b])
                pa = verts[ua]
                pb = verts[ub]
                shortest_edge_coords = [
                    [float(v) for v in pa],
                    [float(v) for v in pb],
                ]
                shortest_edge_midpoint = [float(v) for v in (0.5 * (pa + pb))]

    # 2. Unit-scale heuristic check
    bb_min = verts.min(axis=0) if verts.size > 0 else np.zeros(3)
    bb_max = verts.max(axis=0) if verts.size > 0 else np.zeros(3)
    bb_span = bb_max - bb_min
    max_span = float(np.max(bb_span)) if bb_span.size > 0 else 0.0
    if max_span > 5.0:
        warnings_out.append(
            f"Bounding box max span is {max_span:.3g} m (> 5 m); verify mesh units are SI meters "
            "(not mm/um)."
        )
    elif 0.0 < max_span < 1.0e-5:
        warnings_out.append(
            f"Bounding box max span is {max_span:.3e} m (< 10 um); verify mesh units are SI meters."
        )

    # 3. Detect untagged exterior boundary faces (silent PMC warning!)
    def _tri_key(i0: int, i1: int, i2: int) -> tuple[int, int, int]:
        s = sorted((i0, i1, i2))
        return (s[0], s[1], s[2])

    face_count: dict[tuple[int, int, int], int] = {}
    for row in tets:
        a, b, c, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        for f in (
            _tri_key(a, b, c),
            _tri_key(a, b, d),
            _tri_key(a, c, d),
            _tri_key(b, c, d),
        ):
            face_count[f] = face_count.get(f, 0) + 1
    ext_faces = {f for f, cnt in face_count.items() if cnt == 1}
    tagged_face_map: dict[tuple[int, int, int], int] = {}
    for idx_f in range(tris.shape[0]):
        r = tris[idx_f]
        tagged_face_map[_tri_key(int(r[0]), int(r[1]), int(r[2]))] = int(tri_tags[idx_f])
    untagged_ext = sum(1 for f in ext_faces if f not in tagged_face_map)
    unassigned_bc_ext = sum(
        1 for f in ext_faces if (f in tagged_face_map and tagged_face_map[f] not in bcs)
    )
    if untagged_ext > 0:
        warnings_out.append(
            f"{untagged_ext} exterior boundary faces have NO surface tag "
            "(they silently act as natural PMC walls in Maxwell weak form)."
        )
    if bcs and unassigned_bc_ext > 0:
        warnings_out.append(
            f"{unassigned_bc_ext} tagged exterior faces have no BC entry in ports.json "
            "(they silently act as natural PMC walls)."
        )

    # 3b. Per-surface-tag stats & zero-triangle BC checks
    surfaces_by_tag: dict[str, dict[str, Any]] = {}
    if tris.shape[0] > 0 and tri_tags.size == tris.shape[0]:
        tri_areas = 0.5 * np.linalg.norm(
            np.cross(
                verts[tris[:, 1]] - verts[tris[:, 0]],
                verts[tris[:, 2]] - verts[tris[:, 0]],
            ),
            axis=1,
        )
        for stg in sorted(int(x) for x in np.unique(tri_tags)):
            sm = tri_tags == stg
            area_m2 = float(np.sum(tri_areas[sm]))
            bc_spec = bcs.get(stg)
            bc_kind = None if bc_spec is None else str(getattr(bc_spec, "kind", "")).lower()
            surfaces_by_tag[str(stg)] = {
                "tri_count": int(np.count_nonzero(sm)),
                "area_m2": area_m2,
                "area_mm2": area_m2 * 1.0e6,
                "has_bc": bool(bc_spec is not None),
                "bc_kind": bc_kind,
            }
    for tg, spec in sorted(bcs.items()):
        kind_s = str(getattr(spec, "kind", "")).lower()
        t_cnt = int(np.count_nonzero(tri_tags == int(tg))) if tri_tags.size > 0 else 0
        if str(int(tg)) not in surfaces_by_tag:
            surfaces_by_tag[str(int(tg))] = {
                "tri_count": 0,
                "area_m2": 0.0,
                "area_mm2": 0.0,
                "has_bc": True,
                "bc_kind": kind_s,
            }
        if t_cnt == 0 and kind_s in (
            "lumped_rlc",
            "sibc",
            "abc",
            "febi",
            "waveport",
            "lumped_port",
        ):
            warnings_out.append(
                f"Boundary tag {tg} (kind={kind_s!r}) is bound to ZERO triangles."
            )

    # 4. Port diagnostics (triangle count, planarity residual, conductor islands)
    cond_tags = {
        int(tg)
        for tg, spec in bcs.items()
        if str(getattr(spec, "kind", "")).lower() in ("pec", "sibc")
    }
    open_bc_tags = {
        int(tg)
        for tg, spec in bcs.items()
        if str(getattr(spec, "kind", "")).lower() in ("abc", "pmc", "febi")
    }
    cond_edges: set[tuple[int, int]] = set()
    open_bc_edges: set[tuple[int, int]] = set()
    if tris.shape[0] > 0:
        for idx_f in range(tris.shape[0]):
            tt = int(tri_tags[idx_f])
            is_cond = tt in cond_tags
            is_open = tt in open_bc_tags
            if not (is_cond or is_open):
                continue
            r = tris[idx_f]
            for u, v in (
                (int(r[0]), int(r[1])),
                (int(r[1]), int(r[2])),
                (int(r[2]), int(r[0])),
            ):
                ke = (u, v) if u < v else (v, u)
                if is_cond:
                    cond_edges.add(ke)
                if is_open:
                    open_bc_edges.add(ke)

    ports_audit: list[dict[str, Any]] = []
    for tg, spec in sorted(bcs.items()):
        kind_s = str(getattr(spec, "kind", "")).lower()
        if kind_s not in ("waveport", "lumped_port"):
            continue
        p_tris = tris[tri_tags == int(tg)]
        n_pt = int(p_tris.shape[0])
        planarity_err = 0.0
        n_islands = 0
        if n_pt > 0:
            p_vids = np.unique(p_tris)
            pts_p = verts[p_vids]
            cen_p = pts_p.mean(axis=0)
            if pts_p.shape[0] >= 3:
                _, _, vh = np.linalg.svd(pts_p - cen_p, full_matrices=False)
                n_hat = vh[-1]
                planarity_err = float(np.max(np.abs((pts_p - cen_p) @ n_hat)))
            if planarity_err > 1e-6 * max(max_span, 1.0):
                warnings_out.append(
                    f"Port surface tag {tg} deviates from planarity by {planarity_err:.3e} m."
                )
            # Count connected PEC/SIBC vertex islands touching port (ignore open ABC/PMC rim)
            adj_p: dict[int, set[int]] = {}
            p_edge_cnt: dict[tuple[int, int], int] = {}
            for r in p_tris:
                for u, v in (
                    (int(r[0]), int(r[1])),
                    (int(r[1]), int(r[2])),
                    (int(r[2]), int(r[0])),
                ):
                    ke = (u, v) if u < v else (v, u)
                    p_edge_cnt[ke] = p_edge_cnt.get(ke, 0) + 1
            for ke, cnt in p_edge_cnt.items():
                if ke in cond_edges or (cnt == 1 and ke not in open_bc_edges):
                    adj_p.setdefault(ke[0], set()).add(ke[1])
                    adj_p.setdefault(ke[1], set()).add(ke[0])
            seen_v: set[int] = set()
            for sv in sorted(adj_p):
                if sv in seen_v:
                    continue
                n_islands += 1
                stk = [sv]
                while stk:
                    cur = stk.pop()
                    if cur in seen_v:
                        continue
                    seen_v.add(cur)
                    stk.extend(nb for nb in adj_p.get(cur, ()) if nb not in seen_v)
        ports_audit.append(
            {
                "surface_tag": int(tg),
                "kind": kind_s,
                "port_index": int(getattr(spec, "port_index", 0) or 0),
                "n_tris": n_pt,
                "planarity_max_err_m": planarity_err,
                "n_conductor_islands": n_islands,
            }
        )

    qa_basic = audit_tet_mesh_quality(
        mesh,
        f_max_hz=float(f_max_hz) if (f_max_hz is not None and f_max_hz > 0.0) else 10.0e9,
        max_eps_r=max(
            (float(getattr(m, "eps_r", 1.0)) for m in mats.values()),
            default=1.0,
        ),
    )
    return {
        "n_vertices": int(verts.shape[0]),
        "n_tets": n_t,
        "n_tris": int(tris.shape[0]),
        "bbox_min_m": [float(v) for v in bb_min],
        "bbox_max_m": [float(v) for v in bb_max],
        "max_span_m": max_span,
        "volumes_by_tag": per_tag,
        "surfaces_by_tag": surfaces_by_tag,
        "n_exterior_faces": len(ext_faces),
        "n_untagged_exterior_faces": int(untagged_ext),
        "untagged_exterior_face_count": int(untagged_ext),
        "n_unassigned_bc_exterior_faces": int(unassigned_bc_ext),
        "n_degenerate_tets": n_degenerate,
        "min_tet_volume_m3": float(vols[min_vol_idx]) if min_vol_idx >= 0 else 0.0,
        "worst_tet_centroid_m": worst_tet_centroid,
        "worst_dihedral_deg": float(worst_dihedral_deg) if n_t > 0 else 0.0,
        "worst_dihedral_tet_idx": worst_dihedral_tet_idx,
        "worst_dihedral_centroid_m": worst_dihedral_centroid_m,
        "shortest_edge_m": float(best_elen) if math.isfinite(best_elen) else 0.0,
        "shortest_edge_midpoint_m": shortest_edge_midpoint,
        "shortest_edge_coords_m": shortest_edge_coords,
        "ports": ports_audit,
        "mesh_quality": qa_basic,
        "warnings": warnings_out,
    }


audit_tagged_mesh = audit_external_mesh_and_ports


__all__ = [
    "apply_hilbert_tet_order",
    "audit_external_mesh_and_ports",
    "audit_tagged_mesh",
    "audit_tet_mesh_quality",
    "build_rf_system_from_spec",
    "compute_voronoi_lfs_sizing",
    "mesh_coax_ogrid",
    "mesh_multilayer_microstrip",
    "mesh_rect_patch_antenna",
    "mesh_rect_waveguide_iris",
    "triangulate_pslg_2d",
    "write_tagged_gmsh_msh",
]
