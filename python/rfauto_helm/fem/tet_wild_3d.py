"""Clean-room Apache-2.0 Python wrapper & FP64 golden reference for `tet_wild_3d.rs`.

Provides:
1. Pure-NumPy FP64 Van Oosterom-Strackee (1983) Generalized Winding Number (GWN) golden reference
   (`compute_gwn_gold_ref`) and `rayon`-parallel Rust dispatcher (`compute_gwn`).
2. Clean-room 3D surface-mesh builders (`make_box_surface_mesh`, `make_cylinder_surface_mesh`,
   `make_prism_surface_mesh`, `merge_surface_meshes`) for watertight, non-watertight, and
   multi-material boolean composite domains.
3. `tetrahedralize_surface_wild`: wraps `_helm_core.tetrahedralize_surface_wild_rs` to produce
   standard `tagged_mesh` dictionaries (`n_inverted == 0`, `n_hanging_nodes == 0`) directly
   consumable by `build_general_3d_fem_from_tagged_mesh`.
4. `mesh_layout_ir_tet_wild`: routes `LayoutDesignIR` (GDSII / OASIS / KiCad) directly into the
   3D `tet_wild_3d` pipeline with multi-layer dielectric tags, PEC trace tags, and via walls.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES

if TYPE_CHECKING:
    from rfauto_helm.io.layout_ir import LayoutDesignIR


def compute_gwn_gold_ref(
    query_pts: np.ndarray,
    surf_verts: np.ndarray,
    surf_tris: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy FP64 golden reference for exact Van Oosterom-Strackee (1983) GWN.

    For each query point `p`, computes:
        tan(Omega_t(p) / 2) = det(a, b, c) / (|a||b||c| + (a.b)|c| + (b.c)|a| + (c.a)|b|)
        w(p) = (1 / 4pi) * sum_t Omega_t(p)
    where `a = v0 - p`, `b = v1 - p`, `c = v2 - p`.
    """
    q = np.ascontiguousarray(query_pts, dtype=np.float64)
    v = np.ascontiguousarray(surf_verts, dtype=np.float64)
    t = np.ascontiguousarray(surf_tris, dtype=np.int64)
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("query_pts must have shape (Nq, 3)")
    if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3:
        raise ValueError("surf_verts must be (Nv, 3) and surf_tris must be (Nf, 3)")
    if q.shape[0] == 0 or t.shape[0] == 0:
        return np.zeros(q.shape[0], dtype=np.float64)

    v0 = v[t[:, 0]]  # (Nf, 3)
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    out = np.zeros(q.shape[0], dtype=np.float64)
    inv_4pi = 1.0 / (4.0 * math.pi)

    # Chunk over query points to keep memory bounded while staying exact in FP64
    chunk = 256
    for s in range(0, q.shape[0], chunk):
        e = min(s + chunk, q.shape[0])
        qc = q[s:e, None, :]  # (B, 1, 3)
        a = v0[None, :, :] - qc  # (B, Nf, 3)
        b = v1[None, :, :] - qc
        c = v2[None, :, :] - qc
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        valid = (la > 1e-30) & (lb > 1e-30) & (lc > 1e-30)
        bxc = np.cross(b, c)
        num = np.einsum("ijk,ijk->ij", a, bxc)
        ab = np.einsum("ijk,ijk->ij", a, b)
        bc = np.einsum("ijk,ijk->ij", b, c)
        ca = np.einsum("ijk,ijk->ij", c, a)
        den = la * lb * lc + ab * lc + bc * la + ca * lb
        nz = valid & ~((num == 0.0) & (den == 0.0))
        omega = np.zeros_like(num)
        omega[nz] = 2.0 * np.arctan2(num[nz], den[nz])
        out[s:e] = np.sum(omega, axis=1) * inv_4pi
    return out


def compute_gwn(
    query_pts: np.ndarray,
    surf_verts: np.ndarray,
    surf_tris: np.ndarray,
    *,
    use_rust: bool = True,
) -> np.ndarray:
    """Compute Generalized Winding Number via `rayon`-parallel Rust core or FP64 gold ref."""
    q = np.ascontiguousarray(query_pts, dtype=np.float64)
    v = np.ascontiguousarray(surf_verts, dtype=np.float64)
    t = np.ascontiguousarray(surf_tris, dtype=np.int64)
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "compute_gwn_rs", None)
            if fn is not None:
                return np.asarray(fn(q, v, t), dtype=np.float64)
        except ImportError:
            pass
    return compute_gwn_gold_ref(q, v, t)


def make_box_surface_mesh(
    lo: Sequence[float],
    hi: Sequence[float],
    *,
    region_id: int = 1,
    tri_tags_by_face: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an outward-oriented watertight triangulated box `(verts, tris, region_ids, tri_tags)`.

    Default physical face tags:
    - `z_min` (`11`, port1), `z_max` (`12`, port2)
    - `x_min`, `x_max`, `y_min`, `y_max` (`10`, outer_pec)
    """
    x0, y0, z0 = (float(lo[0]), float(lo[1]), float(lo[2]))
    x1, y1, z1 = (float(hi[0]), float(hi[1]), float(hi[2]))
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        raise ValueError("Box bounds require hi > lo along all three axes")

    fmap = {
        "z_min": 11,
        "z_max": 12,
        "y_min": 10,
        "y_max": 10,
        "x_min": 10,
        "x_max": 10,
    }
    if tri_tags_by_face:
        fmap.update({k: int(v) for k, v in tri_tags_by_face.items()})

    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 3, 2],
            [0, 2, 1],  # z_min
            [4, 5, 6],
            [4, 6, 7],  # z_max
            [0, 1, 5],
            [0, 5, 4],  # y_min
            [3, 7, 6],
            [3, 6, 2],  # y_max
            [0, 4, 7],
            [0, 7, 3],  # x_min
            [1, 2, 6],
            [1, 6, 5],  # x_max
        ],
        dtype=np.int64,
    )
    tri_tags = np.array(
        [
            fmap["z_min"],
            fmap["z_min"],
            fmap["z_max"],
            fmap["z_max"],
            fmap["y_min"],
            fmap["y_min"],
            fmap["y_max"],
            fmap["y_max"],
            fmap["x_min"],
            fmap["x_min"],
            fmap["x_max"],
            fmap["x_max"],
        ],
        dtype=np.int64,
    )
    region_ids = np.full(tris.shape[0], int(region_id), dtype=np.int64)
    return verts, tris, region_ids, tri_tags


def make_cylinder_surface_mesh(
    center: Sequence[float],
    span: tuple[float, float],
    radius_m: float,
    *,
    axis: str = "y",
    n_segments: int = 24,
    region_id: int = 2,
    barrel_tag: int = 20,
    cap_bot_tag: int | None = None,
    cap_top_tag: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an outward-oriented watertight triangulated cylinder along `y` or `z`.

    - For `axis="y"`, `center = (cx, cz)` and `span = (y_min, y_max)`.
    - For `axis="z"`, `center = (cx, cy)` and `span = (z_min, z_max)`.
    """
    n_seg = max(int(n_segments), 8)
    r = float(radius_m)
    a0, a1 = float(span[0]), float(span[1])
    if r <= 0.0 or a1 <= a0:
        raise ValueError("Cylinder requires radius_m > 0 and span[1] > span[0]")
    c0, c1 = float(center[0]), float(center[1])

    def _pt(u: float, v: float, ax_v: float) -> list[float]:
        if axis == "y":
            return [u, ax_v, v]
        if axis == "z":
            return [u, v, ax_v]
        raise ValueError(f"Unsupported cylinder axis {axis!r}; expected 'y' or 'z'")

    verts_list: list[list[float]] = [_pt(c0, c1, a0), _pt(c0, c1, a1)]
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    for th in ang:
        verts_list.append(_pt(c0 + r * math.cos(float(th)), c1 + r * math.sin(float(th)), a0))
    for th in ang:
        verts_list.append(_pt(c0 + r * math.cos(float(th)), c1 + r * math.sin(float(th)), a1))

    verts = np.asarray(verts_list, dtype=np.float64)
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    cb_tag = int(barrel_tag if cap_bot_tag is None else cap_bot_tag)
    ct_tag = int(barrel_tag if cap_top_tag is None else cap_top_tag)
    b0 = 2
    t0 = 2 + n_seg

    for i in range(n_seg):
        j = (i + 1) % n_seg
        bi, bj = b0 + i, b0 + j
        ti, tj = t0 + i, t0 + j
        if axis == "y":
            # Outward normals: bottom cap -y, top cap +y, barrel radially outward
            tris_list.append([0, bi, bj])
            tags_list.append(cb_tag)
            tris_list.append([1, tj, ti])
            tags_list.append(ct_tag)
            tris_list.append([bi, ti, tj])
            tags_list.append(int(barrel_tag))
            tris_list.append([bi, tj, bj])
            tags_list.append(int(barrel_tag))
        else:
            # axis == "z": right-handed (x, y, z) -> bottom cap -z, top cap +z, barrel outward
            tris_list.append([0, bj, bi])
            tags_list.append(cb_tag)
            tris_list.append([1, ti, tj])
            tags_list.append(ct_tag)
            tris_list.append([bi, bj, tj])
            tags_list.append(int(barrel_tag))
            tris_list.append([bi, tj, ti])
            tags_list.append(int(barrel_tag))

    tris = np.asarray(tris_list, dtype=np.int64)
    tri_tags = np.asarray(tags_list, dtype=np.int64)
    region_ids = np.full(tris.shape[0], int(region_id), dtype=np.int64)
    return verts, tris, region_ids, tri_tags


def _triangulate_simple_polygon_2d(
    pts: Sequence[tuple[float, float]],
) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D polygon returning CCW index triples."""
    n = len(pts)
    if n < 3:
        return []
    # Compute signed area in (x, z)
    area2 = 0.0
    for i in range(n):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % n]
        area2 += x0 * z1 - x1 * z0
    idx = list(range(n))
    if area2 < 0.0:
        idx.reverse()

    def _cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _pt_in_tri(
        p: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        c1 = _cross2(a, b, p)
        c2 = _cross2(b, c, p)
        c3 = _cross2(c, a, p)
        return (c1 >= -1e-15) and (c2 >= -1e-15) and (c3 >= -1e-15)

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * n + 8:
        guard += 1
        ear_found = False
        m = len(idx)
        for k in range(m):
            ip = idx[(k - 1) % m]
            ic = idx[k]
            inxt = idx[(k + 1) % m]
            pa, pb, pc = pts[ip], pts[ic], pts[inxt]
            if _cross2(pa, pb, pc) <= 1e-18:
                continue
            blocked = False
            for j in idx:
                if j in (ip, ic, inxt):
                    continue
                if _pt_in_tri(pts[j], pa, pb, pc):
                    blocked = True
                    break
            if not blocked:
                tris.append((ip, ic, inxt))
                idx.pop(k)
                ear_found = True
                break
        if not ear_found:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def make_prism_surface_mesh(
    poly_xz: Sequence[tuple[float, float]],
    y_span: tuple[float, float],
    *,
    region_id: int = 2,
    tri_tag: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an outward-oriented closed 3D triangulated prism from a 2D `(x, z)` polygon."""
    ring = [(float(x), float(z)) for x, z in poly_xz]
    if len(ring) >= 2 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) <= 1e-12:
        ring.pop()
    n = len(ring)
    y0, y1 = float(y_span[0]), float(y_span[1])
    if n < 3 or y1 <= y0:
        raise ValueError("Prism requires >= 3 polygon vertices and y_span[1] > y_span[0]")

    # Ensure CCW in (x, z)
    area2 = sum(
        ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n)
    )
    if area2 < 0.0:
        ring.reverse()

    cap_tris = _triangulate_simple_polygon_2d(ring)
    verts_list = [[x, y0, z] for x, z in ring] + [[x, y1, z] for x, z in ring]
    tris_list: list[list[int]] = []
    # Note: in right-handed (x, y, z), (x_edge x z_edge) points in -y!
    # So CCW in (x, z) gives normal (0, -1, 0) -> outward for bottom cap y=y0!
    for a, b, c in cap_tris:
        tris_list.append([a, b, c])
        tris_list.append([n + a, n + c, n + b])
    for i in range(n):
        j = (i + 1) % n
        # Side normal for CCW ring in (x, z) points radially outward when ordered [i, n+i, n+j]
        tris_list.append([i, n + i, n + j])
        tris_list.append([i, n + j, j])

    verts = np.asarray(verts_list, dtype=np.float64)
    tris = np.asarray(tris_list, dtype=np.int64)
    region_ids = np.full(tris.shape[0], int(region_id), dtype=np.int64)
    tri_tags = np.full(tris.shape[0], int(tri_tag), dtype=np.int64)
    return verts, tris, region_ids, tri_tags


def merge_surface_meshes(
    parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate multiple `(verts, tris, region_ids, tri_tags)` surface meshes."""
    if not parts:
        raise ValueError("merge_surface_meshes requires at least one part")
    vs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    rs: list[np.ndarray] = []
    tgs: list[np.ndarray] = []
    v_off = 0
    for v, t, r, tg in parts:
        va = np.ascontiguousarray(v, dtype=np.float64)
        ta = np.ascontiguousarray(t, dtype=np.int64) + v_off
        ra = np.ascontiguousarray(r, dtype=np.int64)
        tga = np.ascontiguousarray(tg, dtype=np.int64)
        vs.append(va)
        ts.append(ta)
        rs.append(ra)
        tgs.append(tga)
        v_off += int(va.shape[0])
    return (
        np.vstack(vs),
        np.vstack(ts),
        np.concatenate(rs),
        np.concatenate(tgs),
    )


def tetrahedralize_surface_wild(
    surf_verts: np.ndarray,
    surf_tris: np.ndarray,
    *,
    surf_region_ids: np.ndarray | None = None,
    surf_tri_tags: np.ndarray | None = None,
    grid_res: tuple[int, int, int] = (6, 6, 6),
    envelope_eps: float | None = None,
    n_refine_levels: int = 1,
    gwn_threshold: float = 0.5,
    pad_fraction: float = 0.05,
    boolean_mode: str = "union_priority",
    region_priority: Sequence[int] | None = None,
    smooth_iters: int = 2,
    min_dihedral_guard_deg: float = 5.0,
    extra_x: np.ndarray | None = None,
    extra_y: np.ndarray | None = None,
    extra_z: np.ndarray | None = None,
    volume_names: dict[int, str] | None = None,
    surface_names: dict[int, str] | None = None,
    hilbert_order: bool = True,
) -> dict[str, Any]:
    """Run clean-room Rust `tet_wild_3d` GWN + envelope-constrained 3D tetrahedralization.

    Returns a standard `tagged_mesh` dictionary directly consumable by
    `build_general_3d_fem_from_tagged_mesh` and `audit_tet_mesh_quality`.
    """
    from rfauto_helm import _helm_core

    sv = np.ascontiguousarray(surf_verts, dtype=np.float64)
    st = np.ascontiguousarray(surf_tris, dtype=np.int64)
    rid = (
        np.ascontiguousarray(surf_region_ids, dtype=np.int64)
        if surf_region_ids is not None
        else None
    )
    ttg = (
        np.ascontiguousarray(surf_tri_tags, dtype=np.int64) if surf_tri_tags is not None else None
    )
    ex = np.ascontiguousarray(extra_x, dtype=np.float64) if extra_x is not None else None
    ey = np.ascontiguousarray(extra_y, dtype=np.float64) if extra_y is not None else None
    ez = np.ascontiguousarray(extra_z, dtype=np.float64) if extra_z is not None else None
    rp = [int(x) for x in region_priority] if region_priority is not None else None

    raw = dict(
        _helm_core.tetrahedralize_surface_wild_rs(
            sv,
            st,
            rid,
            ttg,
            (int(grid_res[0]), int(grid_res[1]), int(grid_res[2])),
            float(envelope_eps) if envelope_eps is not None else None,
            int(n_refine_levels),
            float(gwn_threshold),
            float(pad_fraction),
            str(boolean_mode),
            rp,
            int(smooth_iters),
            float(min_dihedral_guard_deg),
            ex,
            ey,
            ez,
        )
    )
    tet_tags = np.asarray(raw["tet_tags"], dtype=np.int64)
    tri_tags = np.asarray(raw["tri_tags"], dtype=np.int64)
    vnames = (
        dict(volume_names)
        if volume_names is not None
        else {int(tg): f"region_{int(tg)}" for tg in np.unique(tet_tags)}
    )
    snames = (
        dict(surface_names)
        if surface_names is not None
        else {int(tg): f"surf_{int(tg)}" for tg in np.unique(tri_tags)}
    )
    mesh: dict[str, Any] = {
        "vertices": np.asarray(raw["vertices"], dtype=np.float64),
        "tets": np.asarray(raw["tets"], dtype=np.int64),
        "tet_tags": tet_tags,
        "tris": np.asarray(raw["tris"], dtype=np.int64),
        "tri_tags": tri_tags,
        "volume_names": vnames,
        "surface_names": snames,
        "n_inverted": int(raw["n_inverted"]),
        "n_degenerate": int(raw["n_degenerate"]),
        "n_hanging_nodes": int(raw["n_hanging_nodes"]),
        "n_nonmanifold_faces": int(raw["n_nonmanifold_faces"]),
        "min_det": float(raw["min_det"]),
        "min_dihedral_deg": float(raw["min_dihedral_deg"]),
        "max_aspect_ratio": float(raw["max_aspect_ratio"]),
        "total_volume_m3": float(raw["total_volume_m3"]),
        "envelope_eps": float(raw["envelope_eps"]),
        "max_envelope_error_m": float(raw["max_envelope_error_m"]),
        "within_envelope_fraction": float(raw["within_envelope_fraction"]),
        "envelope_satisfied": bool(raw["envelope_satisfied"]),
        "n_vertices_snapped": int(raw["n_vertices_snapped"]),
        "mesher_backend": str(raw["mesher_backend"]),
    }
    if hilbert_order:
        from rfauto_helm.fem.rf_mesher import apply_hilbert_tet_order

        mesh = apply_hilbert_tet_order(mesh)
    return mesh


def _points_in_poly_2d(pts_xz: np.ndarray, poly: Sequence[tuple[float, float]]) -> np.ndarray:
    n_v = len(poly)
    if n_v < 3 or pts_xz.shape[0] == 0:
        return np.zeros(pts_xz.shape[0], dtype=bool)
    px = pts_xz[:, 0]
    pz = pts_xz[:, 1]
    inside = np.zeros(pts_xz.shape[0], dtype=bool)
    xp, zp = float(poly[-1][0]), float(poly[-1][1])
    for xc_f, zc_f in poly:
        xc, zc = float(xc_f), float(zc_f)
        cond = (zc > pz) != (zp > pz)
        if np.any(cond):
            denom = (zp - zc) if abs(zp - zc) > 1e-30 else 1e-30
            x_int = xc + (pz[cond] - zc) * (xp - xc) / denom
            inside[cond] ^= px[cond] < x_int
        xp, zp = xc, zc
    return inside


def mesh_layout_ir_tet_wild(
    ir: LayoutDesignIR,
    *,
    nx: int = 4,
    nz: int = 6,
    ny_per_layer: int = 1,
    n_refine_levels: int = 1,
    envelope_eps: float | None = None,
    hilbert_order: bool = True,
) -> dict[str, Any]:
    """Mesh a neutral `LayoutDesignIR` through clean-room 3D `tet_wild_3d.rs`.

    Constructs multi-material stackup box surfaces (plus cylindrical via exclusions when present),
    runs GWN + floating-point envelope tetrahedralization, and tags PEC signal traces (`13`),
    via walls (`15`), outer walls (`10`), and waveports (`11`/`12`) with zero inversions and
    zero hanging nodes.
    """
    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    y_lo = float(sorted_layers[0].y_bot_m)
    y_hi = float(sorted_layers[-1].y_top_m)
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    prio: list[int] = []
    extra_y_set: set[float] = {y_lo, y_hi}
    extra_x_set: set[float] = {0.0, x_span}
    extra_z_set: set[float] = {0.0, z_span}

    for ly in sorted_layers:
        parts.append(
            make_box_surface_mesh(
                [0.0, float(ly.y_bot_m), 0.0],
                [x_span, float(ly.y_top_m), z_span],
                region_id=int(ly.tag),
                tri_tags_by_face={
                    "z_min": 11,
                    "z_max": 12,
                    "x_min": 10,
                    "x_max": 10,
                    "y_min": 10,
                    "y_max": 10,
                },
            )
        )
        prio.append(int(ly.tag))
        for yv in np.linspace(float(ly.y_bot_m), float(ly.y_top_m), max(int(ny_per_layer), 1) + 1):
            extra_y_set.add(float(yv))

    for tr in ir.traces:
        extra_x_set.update([float(tr.x_min_m), float(tr.x_max_m)])
        extra_z_set.update([float(tr.z_min_m), float(tr.z_max_m)])
        extra_y_set.add(float(tr.y_m))
    for tp in ir.trace_polys:
        extra_y_set.add(float(tp.y_m))
        for vx, vz in tp.vertices_xz_m:
            extra_x_set.add(min(max(float(vx), 0.0), x_span))
            extra_z_set.add(min(max(float(vz), 0.0), z_span))

    # Optional cylindrical vias represented as negative metal region tag (900) carved cleanly
    via_region_id = 900
    has_vias = False
    for vv in ir.vias:
        vy0 = max(y_lo, float(vv.y_bot_m))
        vy1 = min(y_hi, float(vv.y_top_m))
        if vy1 > vy0 + 1e-12 and float(vv.radius_m) > 1e-12:
            parts.append(
                make_cylinder_surface_mesh(
                    (float(vv.x_m), float(vv.z_m)),
                    (vy0, vy1),
                    float(vv.radius_m),
                    axis="y",
                    n_segments=max(int(vv.n_sides), 12),
                    region_id=via_region_id,
                    barrel_tag=15,
                )
            )
            extra_y_set.update([vy0, vy1])
            has_vias = True
    if has_vias:
        prio.append(via_region_id)

    sv, st, sr, stg = merge_surface_meshes(parts)
    ny_tot = max(len(sorted_layers) * max(int(ny_per_layer), 1), 2)
    mesh = tetrahedralize_surface_wild(
        sv,
        st,
        surf_region_ids=sr,
        surf_tri_tags=stg,
        grid_res=(max(int(nx), 2), ny_tot, max(int(nz), 2)),
        envelope_eps=envelope_eps,
        n_refine_levels=int(n_refine_levels) if has_vias else 0,
        gwn_threshold=0.5,
        pad_fraction=0.0,
        boolean_mode="union_priority",
        region_priority=prio,
        smooth_iters=1 if has_vias else 0,
        extra_x=np.array(sorted(extra_x_set), dtype=np.float64),
        extra_y=np.array(sorted(extra_y_set), dtype=np.float64),
        extra_z=np.array(sorted(extra_z_set), dtype=np.float64),
        volume_names={int(ly.tag): str(ly.name) for ly in sorted_layers},
        surface_names={
            10: "outer_pec",
            11: "port1",
            12: "port2",
            13: "signal_trace",
            15: "via_metal",
        },
        hilbert_order=False,
    )

    # Carve out metal via tetrahedra (region 900) so via walls become clean PEC boundary tag 15
    verts = mesh["vertices"]
    tets = mesh["tets"]
    tet_tags = mesh["tet_tags"]
    tris_arr = mesh["tris"]
    tri_tags_arr = mesh["tri_tags"]
    if has_vias and bool(np.any(tet_tags == via_region_id)):
        keep_mask = tet_tags != via_region_id
        kept_tets = tets[keep_mask]
        kept_tags = tet_tags[keep_mask]
        # Keep only surface triangles owned by at least one kept dielectric tet
        owned_faces: set[tuple[int, int, int]] = set()
        for nd in kept_tets:
            for a, b, c in LOCAL_FACES:
                s = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
                owned_faces.add((s[0], s[1], s[2]))
        f_keep = [
            i
            for i in range(tris_arr.shape[0])
            if tuple(sorted((int(tris_arr[i, 0]), int(tris_arr[i, 1]), int(tris_arr[i, 2]))))
            in owned_faces
        ]
        tets = kept_tets
        tet_tags = kept_tags
        tris_arr = tris_arr[f_keep] if f_keep else np.zeros((0, 3), dtype=np.int64)
        tri_tags_arr = tri_tags_arr[f_keep] if f_keep else np.zeros(0, dtype=np.int64)

    # Tag zero-thickness planar PEC trace faces (`tag=13`) on matching horizontal planes
    tol = 1e-8 * max(x_span, z_span, abs(y_hi - y_lo), 1e-3)
    trace_planes = sorted(
        {float(tr.y_m) for tr in ir.traces} | {float(tp.y_m) for tp in ir.trace_polys}
    )
    extra_tris: list[list[int]] = []
    extra_tags: list[int] = []
    if trace_planes:
        seen: set[tuple[int, int, int]] = set()
        for row in tris_arr:
            s = sorted((int(row[0]), int(row[1]), int(row[2])))
            seen.add((s[0], s[1], s[2]))
        for nd in tets:
            for a, b, c in LOCAL_FACES:
                tri = [int(nd[a]), int(nd[b]), int(nd[c])]
                sk = sorted(tri)
                key = (sk[0], sk[1], sk[2])
                if key in seen:
                    continue
                pt = verts[tri]
                for yp in trace_planes:
                    if np.all(np.abs(pt[:, 1] - yp) <= tol):
                        cx = float(np.mean(pt[:, 0]))
                        cz = float(np.mean(pt[:, 2]))
                        hit = False
                        for tr in ir.traces:
                            if (
                                abs(float(tr.y_m) - yp) <= tol
                                and float(tr.x_min_m) - tol <= cx <= float(tr.x_max_m) + tol
                                and float(tr.z_min_m) - tol <= cz <= float(tr.z_max_m) + tol
                            ):
                                hit = True
                                break
                        if not hit:
                            q_xz = np.array([[cx, cz]], dtype=np.float64)
                            for tp in ir.trace_polys:
                                if abs(float(tp.y_m) - yp) <= tol and bool(
                                    _points_in_poly_2d(q_xz, tp.vertices_xz_m)[0]
                                ):
                                    hit = True
                                    break
                        if hit:
                            seen.add(key)
                            extra_tris.append(tri)
                            extra_tags.append(13)
                            break

    if extra_tris:
        tris_arr = (
            np.vstack([tris_arr, np.asarray(extra_tris, dtype=np.int64)])
            if tris_arr.shape[0] > 0
            else np.asarray(extra_tris, dtype=np.int64)
        )
        tri_tags_arr = np.concatenate([tri_tags_arr, np.asarray(extra_tags, dtype=np.int64)])

    mesh["tets"] = tets
    mesh["tet_tags"] = tet_tags
    mesh["tris"] = tris_arr
    mesh["tri_tags"] = tri_tags_arr
    mesh["geometry_spec"] = {
        "archetype": "layout_ir",
        "name": ir.name,
        "mesher_backend": "tet_wild_3d_rs",
    }
    if hilbert_order:
        from rfauto_helm.fem.rf_mesher import apply_hilbert_tet_order

        mesh = apply_hilbert_tet_order(mesh)
    return mesh


__all__ = [
    "compute_gwn",
    "compute_gwn_gold_ref",
    "make_box_surface_mesh",
    "make_cylinder_surface_mesh",
    "make_prism_surface_mesh",
    "merge_surface_meshes",
    "mesh_layout_ir_tet_wild",
    "tetrahedralize_surface_wild",
]
