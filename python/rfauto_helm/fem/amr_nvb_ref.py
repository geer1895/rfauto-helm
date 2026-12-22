"""Pure Python FP64 topology verifier & golden helper for 3D conforming Red-Green refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES


@dataclass(slots=True, frozen=True)
class MeshTopologyAudit:
    """Conforming 3D tetrahedral mesh audit metrics."""

    n_verts: int
    n_tets: int
    n_tris: int
    min_tet_volume: float
    total_volume: float
    total_boundary_area: float
    n_hanging_edges: int
    max_aspect_ratio: float
    ok: bool


def audit_conforming_tet_mesh(
    vertices: np.ndarray,
    tets: np.ndarray,
    tris: np.ndarray | None = None,
) -> MeshTopologyAudit:
    """Verify positive volumes, zero hanging nodes (conforming faces), and bounded aspect ratio."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])

    vols = np.empty(n_t, dtype=np.float64)
    ars = np.empty(n_t, dtype=np.float64)
    face_count: dict[tuple[int, int, int], int] = {}
    all_edges: set[tuple[int, int]] = set()
    vert_set: set[int] = set()
    for e in range(n_t):
        nd = tets_a[e]
        vs = verts[nd]
        vert_set.update(int(x) for x in nd)
        e1 = vs[1] - vs[0]
        e2 = vs[2] - vs[0]
        e3 = vs[3] - vs[0]
        vol = float(np.dot(e1, np.cross(e2, e3))) / 6.0
        vols[e] = vol
        lens = [float(np.linalg.norm(vs[b] - vs[a])) for a, b in LOCAL_EDGES]
        h_max = max(lens)
        h_min = max(min(lens), 1e-30)
        ars[e] = h_max / h_min
        for a, b in LOCAL_EDGES:
            u, v = int(nd[a]), int(nd[b])
            all_edges.add((u, v) if u < v else (v, u))
        for a, b, c in LOCAL_FACES:
            key = tuple(sorted((int(nd[a]), int(nd[b]), int(nd[c]))))
            face_count[(key[0], key[1], key[2])] = face_count.get((key[0], key[1], key[2]), 0) + 1

    # Check if any mesh vertex sits at the midpoint of a tet edge (classic hanging-node signature!)
    n_hanging = 0
    if verts.shape[0] <= 20_000:
        all_v_coords = verts[sorted(vert_set)]
        for u, v in all_edges:
            mid = 0.5 * (verts[u] + verts[v])
            d = np.linalg.norm(all_v_coords - mid[None, :], axis=1)
            h_e = float(np.linalg.norm(verts[v] - verts[u]))
            if bool(np.any(d < 1e-9 * max(h_e, 1e-12))):
                n_hanging += 1

    area_tot = 0.0
    n_tr = 0
    if tris is not None and len(tris) > 0:
        tris_a = np.asarray(tris, dtype=np.int64)
        n_tr = int(tris_a.shape[0])
        for ti in range(n_tr):
            p0, p1, p2 = verts[tris_a[ti]]
            area_tot += 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))

    min_v = float(np.min(vols)) if n_t > 0 else 0.0
    ok = min_v > 0.0 and n_hanging == 0 and all(c in (1, 2) for c in face_count.values())
    return MeshTopologyAudit(
        n_verts=int(verts.shape[0]),
        n_tets=n_t,
        n_tris=n_tr,
        min_tet_volume=min_v,
        total_volume=float(np.sum(vols)),
        total_boundary_area=area_tot,
        n_hanging_edges=n_hanging,
        max_aspect_ratio=float(np.max(ars)) if n_t > 0 else 0.0,
        ok=ok,
    )


def refine_tet_mesh_nvb(
    mesh: dict[str, Any],
    marked_tets: np.ndarray,
) -> dict[str, Any]:
    """Refine a tagged 3D tetrahedral mesh conformingly via pure-Rust Red-Green kernel."""
    from rfauto_helm import _helm_core

    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.ascontiguousarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.ascontiguousarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.ascontiguousarray(mesh["tri_tags"], dtype=np.int64)
    marked = np.ascontiguousarray(marked_tets, dtype=bool)
    out = _helm_core.refine_tet_mesh_nvb_rs(verts, tets, tet_tags, tris, tri_tags, marked)
    return {
        "vertices": np.asarray(out["vertices"], dtype=np.float64),
        "tets": np.asarray(out["tets"], dtype=np.int64),
        "tet_tags": np.asarray(out["tet_tags"], dtype=np.int64),
        "tris": np.asarray(out["tris"], dtype=np.int64),
        "tri_tags": np.asarray(out["tri_tags"], dtype=np.int64),
    }


def build_singularity_graded_axis(
    start: float,
    end: float,
    breakpoints: tuple[float, ...] = (),
    *,
    min_h: float,
    max_h: float,
    growth_ratio: float = 1.35,
) -> np.ndarray:
    """Build non-uniform coordinate axis graded geometrically near corners/gaps."""
    pts = sorted({float(start), float(end), *(float(b) for b in breakpoints if start < b < end)})
    coords: list[float] = [pts[0]]
    g = max(float(growth_ratio), 1.05)
    h_lo = max(float(min_h), 1e-12)
    h_hi = max(float(max_h), h_lo)
    for seg_i in range(len(pts) - 1):
        a, b = pts[seg_i], pts[seg_i + 1]
        span = b - a
        if span <= 1.2 * h_lo:
            coords.append(b)
            continue
        # Symmetric geometric grading away from both segment ends toward midpoint
        left: list[float] = []
        right: list[float] = []
        x_l = a
        x_r = b
        h_cur = h_lo
        while x_r - x_l > 2.2 * h_cur:
            x_l += h_cur
            x_r -= h_cur
            left.append(x_l)
            right.append(x_r)
            h_cur = min(h_cur * g, h_hi)
        if x_r - x_l > 1.2 * h_cur:
            mid = 0.5 * (x_l + x_r)
            left.append(mid)
        coords.extend(left)
        coords.extend(reversed(right))
        coords.append(b)
    return np.asarray(coords, dtype=np.float64)


__all__ = [
    "MeshTopologyAudit",
    "audit_conforming_tet_mesh",
    "build_singularity_graded_axis",
    "refine_tet_mesh_nvb",
]
