"""Opt-in 10-node isoparametric curved quadratic tetrahedron (`P2` geometry) for `p=2` Nedelec.

Inspired by NGSolve / AWS Palace curved elements: eliminates octagonal geometric discretization
error on circular vias, coaxial lines, and cylindrical cavities using exact spatially varying
covariant Piola pullbacks `E = J^{-T} E_hat` and `curl E = (1/det J) J curl_hat E_hat`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

# 11-point Keast degree-4 symmetric quadrature rule on the reference tetrahedron
_KEAST_11_PTS = np.array(
    [
        [0.25, 0.25, 0.25, 0.25],
        [11.0 / 14.0, 1.0 / 14.0, 1.0 / 14.0, 1.0 / 14.0],
        [1.0 / 14.0, 11.0 / 14.0, 1.0 / 14.0, 1.0 / 14.0],
        [1.0 / 14.0, 1.0 / 14.0, 11.0 / 14.0, 1.0 / 14.0],
        [1.0 / 14.0, 1.0 / 14.0, 1.0 / 14.0, 11.0 / 14.0],
        [
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
        ],
        [
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
        ],
        [
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
        ],
        [
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
        ],
        [
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
        ],
        [
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 - np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
            0.25 * (1.0 + np.sqrt(5.0 / 14.0)),
        ],
    ],
    dtype=np.float64,
)
_KEAST_11_WTS = 6.0 * np.array(
    [-74.0 / 5625.0] + [343.0 / 45000.0] * 4 + [56.0 / 2250.0] * 6, dtype=np.float64
)


def build_p2_curved_geometry_nodes(
    vertices: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Upgrade a 4-node linear tet mesh to a 10-node quadratic `P2` geometry mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    n_v = int(verts.shape[0])
    n_t = int(tets_a.shape[0])
    edge_mid: dict[tuple[int, int], int] = {}
    mid_coords: list[np.ndarray] = []
    tets10 = np.empty((n_t, 10), dtype=np.int64)
    tets10[:, :4] = tets_a

    for e in range(n_t):
        nd = tets_a[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u, v = int(nd[a]), int(nd[b])
            key = (u, v) if u < v else (v, u)
            mid_id = edge_mid.get(key)
            if mid_id is None:
                mid_id = n_v + len(mid_coords)
                edge_mid[key] = mid_id
                mid_coords.append(0.5 * (verts[u] + verts[v]))
            tets10[e, 4 + loc] = mid_id

    if mid_coords:
        verts10 = np.vstack([verts, np.asarray(mid_coords, dtype=np.float64)])
    else:
        verts10 = verts.copy()
    return verts10, tets10


def curve_cylindrical_surface_nodes(
    verts10: np.ndarray,
    center_xy: tuple[float, float],
    radius_m: float,
    *,
    tol_rel: float = 0.08,
    tets10: np.ndarray | None = None,
    boundary_tris: np.ndarray | None = None,
    axis: int = 2,
) -> int:
    """Project `P2` boundary mid-edge nodes lying on a circular cylinder wall onto exact radius.

    When `boundary_tris` or `tets10` is supplied, strictly restricts projection to mid-edge nodes
    lying on exterior/tagged boundary faces — NEVER distorting interior tet edges (`V2-07`).
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r = float(radius_m)
    ax0, ax1 = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))

    candidate_nodes: set[int] | None = None
    if tets10 is not None:
        t10 = np.asarray(tets10, dtype=np.int64)
        b_edges: set[tuple[int, int]] = set()
        if boundary_tris is not None:
            btr = np.asarray(boundary_tris, dtype=np.int64)
            for row in btr:
                a, b, c = int(row[0]), int(row[1]), int(row[2])
                for u, v in ((a, b), (b, c), (c, a)):
                    b_edges.add((u, v) if u < v else (v, u))
        else:
            # Extract exterior boundary faces (count == 1) directly from tets10[:, :4]
            face_cnt: dict[tuple[int, int, int], int] = {}
            for row in t10[:, :4]:
                for fa, fb, fc in LOCAL_FACES:
                    vals = sorted((int(row[fa]), int(row[fb]), int(row[fc])))
                    fk = (vals[0], vals[1], vals[2])
                    face_cnt[fk] = face_cnt.get(fk, 0) + 1
            for fk, cnt in face_cnt.items():
                if cnt == 1:
                    a, b, c = fk
                    for u, v in ((a, b), (b, c), (c, a)):
                        b_edges.add((u, v) if u < v else (v, u))

        candidate_nodes = set()
        for row in t10:
            for loc, (ea, eb) in enumerate(LOCAL_EDGES):
                u, v = int(row[ea]), int(row[eb])
                ek = (u, v) if u < v else (v, u)
                if ek in b_edges:
                    candidate_nodes.add(int(row[4 + loc]))

    indices = sorted(candidate_nodes) if candidate_nodes is not None else range(verts10.shape[0])
    moved = 0
    for i in indices:
        dx = float(verts10[i, ax0]) - cx
        dy = float(verts10[i, ax1]) - cy
        rho = float(np.hypot(dx, dy))
        if rho > 1e-18 and abs(rho - r) <= tol_rel * r:
            scale = r / rho
            verts10[i, ax0] = cx + dx * scale
            verts10[i, ax1] = cy + dy * scale
            moved += 1
    return moved


def _taubin_circle_fit_2d(uv: np.ndarray) -> tuple[float, float, float, float]:
    """Algebraic Taubin 2D circle fit returning `(uc, vc, radius, rms_rel)`."""
    n = int(uv.shape[0])
    if n < 4:
        return 0.0, 0.0, 0.0, float("inf")
    mu = uv.mean(axis=0)
    x = uv[:, 0] - mu[0]
    y = uv[:, 1] - mu[1]
    z = x * x + y * y
    z_mean = float(np.mean(z))
    if z_mean <= 1e-30:
        return float(mu[0]), float(mu[1]), 0.0, float("inf")
    z0 = (z - z_mean) / (2.0 * np.sqrt(z_mean))
    design = np.column_stack([z0, x, y])
    _, _, vt = np.linalg.svd(design, full_matrices=False)
    a_vec = vt[-1]
    a0 = float(a_vec[0]) / (2.0 * np.sqrt(z_mean))
    if abs(a0) <= 1e-18:
        return float(mu[0]), float(mu[1]), 0.0, float("inf")
    uc_loc = -float(a_vec[1]) / (2.0 * a0)
    vc_loc = -float(a_vec[2]) / (2.0 * a0)
    r_sq = uc_loc * uc_loc + vc_loc * vc_loc + z_mean
    if r_sq <= 1e-30:
        return float(mu[0]), float(mu[1]), 0.0, float("inf")
    rad = float(np.sqrt(r_sq))
    uc = float(mu[0]) + uc_loc
    vc = float(mu[1]) + vc_loc
    dists = np.hypot(uv[:, 0] - uc, uv[:, 1] - vc)
    rms_rel = float(np.sqrt(np.mean((dists - rad) ** 2)) / max(rad, 1e-18))
    return uc, vc, rad, rms_rel


def _orthonormal_basis_from_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-30)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, ref)
    e1 /= max(float(np.linalg.norm(e1)), 1e-30)
    e2 = np.cross(a, e1)
    return a, e1, e2


def fit_boundary_planes_and_cylinders(
    vertices: np.ndarray,
    tris: np.ndarray,
    tri_tags: np.ndarray,
    *,
    plane_tol_rel: float = 2.0e-3,
    cyl_tol_rel: float = 2.5e-2,
    ransac_pairs: int = 32,
) -> dict[int, dict[str, Any]]:
    """Classify each tagged boundary patch as a `plane`, `cylinder`, or `general` (`V2-07`).

    Strictly scoped to planes + circular cylinders via SVD planarity check followed by
    normal-cross RANSAC + algebraic Taubin circle fitting.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int64)
    tg = np.asarray(tri_tags, dtype=np.int64)
    out: dict[int, dict[str, Any]] = {}

    for tag_val in sorted({int(x) for x in tg.tolist()}):
        idx_t = np.flatnonzero(tg == tag_val)
        if idx_t.size < 2:
            out[tag_val] = {"kind": "general", "n_tris": int(idx_t.size)}
            continue
        patch_tris = tr[idx_t]
        v_ids = np.unique(patch_tris.ravel())
        pts = verts[v_ids]
        if pts.shape[0] < 4:
            out[tag_val] = {"kind": "plane", "n_tris": int(idx_t.size), "rms_rel": 0.0}
            continue

        mu = pts.mean(axis=0)
        centered = pts - mu
        span = float(np.max(np.linalg.norm(centered, axis=1)))
        if span <= 1e-18:
            out[tag_val] = {"kind": "general", "n_tris": int(idx_t.size)}
            continue

        # 1. Plane check via SVD
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        n_plane = vt[-1]
        plane_rms = float(np.sqrt(np.mean((centered @ n_plane) ** 2)) / span)
        if plane_rms <= plane_tol_rel:
            out[tag_val] = {
                "kind": "plane",
                "origin": mu.tolist(),
                "normal": n_plane.tolist(),
                "rms_rel": plane_rms,
                "n_tris": int(idx_t.size),
            }
            continue

        # 2. Circular cylinder check: candidate axes from coordinate axes + PCA + normal cross pairs
        cand_axes: list[np.ndarray] = [
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            vt[0],
            vt[1],
            vt[2],
        ]
        # Compute triangle unit normals for RANSAC axis hypothesis generation
        p0 = verts[patch_tris[:, 0]]
        p1 = verts[patch_tris[:, 1]]
        p2 = verts[patch_tris[:, 2]]
        nrms = np.cross(p1 - p0, p2 - p0)
        nlen = np.linalg.norm(nrms, axis=1, keepdims=True)
        valid_n = (nlen[:, 0] > 1e-24)
        nrms = nrms[valid_n] / nlen[valid_n]
        if nrms.shape[0] >= 2:
            m_n = int(nrms.shape[0])
            step = max(1, m_n // max(1, int(np.sqrt(ransac_pairs))))
            for i0 in range(0, m_n, step):
                for i1 in range(i0 + step, m_n, step):
                    c = np.cross(nrms[i0], nrms[i1])
                    cn = float(np.linalg.norm(c))
                    if cn > 0.15:
                        cand_axes.append(c / cn)
                    if len(cand_axes) >= 6 + ransac_pairs:
                        break
                if len(cand_axes) >= 6 + ransac_pairs:
                    break

        best_cyl: dict[str, Any] | None = None
        best_rms = float("inf")
        for ax in cand_axes:
            a_hat, e1, e2 = _orthonormal_basis_from_axis(ax)
            uv = np.column_stack([centered @ e1, centered @ e2])
            uc, vc, rad, rms_rel = _taubin_circle_fit_2d(uv)
            if not np.isfinite(rms_rel) or rad <= 1e-12 or rad > 20.0 * span:
                continue
            # Require angular arc span >= 30 deg so flat/near-flat strips aren't misclassified
            angs = np.unwrap(np.sort(np.arctan2(uv[:, 1] - vc, uv[:, 0] - uc)))
            ang_span = float(angs[-1] - angs[0]) if angs.size >= 2 else 0.0
            if ang_span < np.radians(30.0):
                continue
            if rms_rel < best_rms:
                best_rms = rms_rel
                center_3d = mu + uc * e1 + vc * e2
                best_cyl = {
                    "kind": "cylinder",
                    "axis": a_hat.tolist(),
                    "center": center_3d.tolist(),
                    "radius_m": float(rad),
                    "rms_rel": float(rms_rel),
                    "n_tris": int(idx_t.size),
                }

        if best_cyl is not None and best_rms <= cyl_tol_rel:
            out[tag_val] = best_cyl
        else:
            out[tag_val] = {"kind": "general", "n_tris": int(idx_t.size), "rms_rel": best_rms}
    return out


def _eval_tet10_min_keast_det_ratio(
    verts10: np.ndarray, tets10: np.ndarray, elem_ids: np.ndarray
) -> float:
    """Compute minimum `det(J(q)) / det_lin` across all 11 Keast points on selected curved tets."""
    dN = _p2_geom_grad_shape(_KEAST_11_PTS)
    min_ratio = float("inf")
    for e in elem_ids:
        coords = verts10[tets10[int(e)]]
        det_lin = float(
            np.dot(coords[1] - coords[0], np.cross(coords[2] - coords[0], coords[3] - coords[0]))
        )
        if abs(det_lin) <= 1e-36:
            return -1.0
        for q in range(11):
            J = coords.T @ dN[q]
            det_j = float(np.linalg.det(J))
            ratio = det_j / det_lin
            if ratio < min_ratio:
                min_ratio = ratio
    return min_ratio


def curve_p2_mesh_boundary_cylinders_and_planes(
    vertices: np.ndarray,
    tets: np.ndarray,
    tris: np.ndarray,
    tri_tags: np.ndarray,
    *,
    min_det_ratio: float = 0.25,
    strict_positive_det: bool = True,
) -> dict[str, Any]:
    """Upgrade a linear tet mesh to boundary-only curved `P2` on fitted cylinders (`V2-07`).

    1. Fits planes & circular cylinders per tagged patch (`fit_boundary_planes_and_cylinders`);
    2. Projects ONLY boundary-face mid-edge nodes belonging to `"cylinder"` patches onto exact
       cylinder radii (NEVER touches interior edges during boundary projection!);
    3. Applies elastic/CBF interior-edge relaxation + bisection verifying `det(J) > 0` at ALL 11
       Keast quadrature points (and runs Rust `assemble_curved_nedelec_p2_csr` sign check).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    tr = np.asarray(tris, dtype=np.int64)
    tg = np.asarray(tri_tags, dtype=np.int64)

    verts10, tets10 = build_p2_curved_geometry_nodes(verts, tets_a)
    verts10_lin = verts10.copy()
    patches = fit_boundary_planes_and_cylinders(verts, tr, tg)

    # Map undirected corner edge (u, v) -> mid-edge node ID + incident tets
    edge_to_mid: dict[tuple[int, int], int] = {}
    mid_to_tets: dict[int, list[int]] = {}
    for e in range(tets10.shape[0]):
        row = tets10[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u, v = int(row[a]), int(row[b])
            ek = (u, v) if u < v else (v, u)
            mid_id = int(row[4 + loc])
            edge_to_mid[ek] = mid_id
            mid_to_tets.setdefault(mid_id, []).append(e)

    # Identify strictly boundary-face edges on fitted cylinder patches (skip plane-only edges)
    plane_edges: set[tuple[int, int]] = set()
    cyl_edge_targets: dict[tuple[int, int], np.ndarray] = {}
    for tag_val, pinfo in patches.items():
        if pinfo.get("kind") == "plane":
            for row in tr[tg == tag_val]:
                a, b, c = int(row[0]), int(row[1]), int(row[2])
                for u, v in ((a, b), (b, c), (c, a)):
                    plane_edges.add((u, v) if u < v else (v, u))

    for tag_val, pinfo in patches.items():
        if pinfo.get("kind") != "cylinder":
            continue
        ax = np.asarray(pinfo["axis"], dtype=np.float64)
        ax /= max(float(np.linalg.norm(ax)), 1e-30)
        cen = np.asarray(pinfo["center"], dtype=np.float64)
        rad = float(pinfo["radius_m"])
        for row in tr[tg == tag_val]:
            a, b, c = int(row[0]), int(row[1]), int(row[2])
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                if ek not in edge_to_mid:
                    continue
                mid_id = edge_to_mid[ek]
                pm = verts10_lin[mid_id]
                rel = pm - cen
                axial = float(np.dot(rel, ax)) * ax
                radial = rel - axial
                rho = float(np.linalg.norm(radial))
                if rho > 1e-18:
                    # Keep endcap-cylinder shared circle edges curved (lie on both plane & cyl)
                    cyl_edge_targets[ek] = cen + axial + radial * (rad / rho)

    # Project ONLY boundary-face cylinder mid-edge nodes, guarded by per-tet 11-pt Keast det(J)
    curved_mids: list[int] = []
    affected_tets_set: set[int] = set()
    for ek, p_target in cyl_edge_targets.items():
        mid_id = edge_to_mid[ek]
        verts10[mid_id] = p_target
        curved_mids.append(mid_id)
        affected_tets_set.update(mid_to_tets.get(mid_id, ()))

    affected_tets = np.array(sorted(affected_tets_set), dtype=np.int64)
    n_relaxed = 0
    min_ratio = (
        _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)
        if affected_tets.size > 0
        else 1.0
    )

    # Elastic/CBF guard: if any curved tet dips below `min_det_ratio`, relax adjacent interior
    # mid-edge nodes first, then damp boundary curvature via CBF bisection if still needed!
    if affected_tets.size > 0 and min_ratio < min_det_ratio:
        curved_set = set(curved_mids)
        b_all_mids = {
            edge_to_mid[ek]
            for row in tr
            for ek in (
                (min(int(row[0]), int(row[1])), max(int(row[0]), int(row[1]))),
                (min(int(row[1]), int(row[2])), max(int(row[1]), int(row[2]))),
                (min(int(row[2]), int(row[0])), max(int(row[2]), int(row[0]))),
            )
            if ek in edge_to_mid
        }
        # Elastic propagation: shift interior mid-edges of affected tets by average boundary disp
        for e in affected_tets:
            row = tets10[int(e)]
            disps = [
                verts10[int(row[4 + loc])] - verts10_lin[int(row[4 + loc])]
                for loc in range(6)
                if int(row[4 + loc]) in curved_set
            ]
            if not disps:
                continue
            avg_d = 0.25 * np.mean(disps, axis=0)
            for loc in range(6):
                mid_id = int(row[4 + loc])
                if mid_id not in b_all_mids:
                    verts10[mid_id] = verts10_lin[mid_id] + avg_d
                    n_relaxed += 1
        min_ratio = _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)

        # CBF bisection damping if any badly skewed element still violates min_det_ratio
        if min_ratio < min_det_ratio:
            disp_full = verts10 - verts10_lin
            lo_a, hi_a = 0.0, 1.0
            for _ in range(16):
                mid_a = 0.5 * (lo_a + hi_a)
                v_try = verts10_lin + mid_a * disp_full
                mr = _eval_tet10_min_keast_det_ratio(v_try, tets10, affected_tets)
                if mr >= min_det_ratio:
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            verts10 = verts10_lin + lo_a * disp_full
            min_ratio = _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)

    # Hard verification through Rust 11-point Keast Jacobian guard when strict_positive_det=True
    if strict_positive_det and tets10.shape[0] > 0:
        assemble_curved_p2_nedelec_csr(verts10, tets10, strict_positive_det=True, use_rust=True)

    return {
        "verts10": verts10,
        "tets10": tets10,
        "patches": patches,
        "n_curved_boundary_midedges": len(curved_mids),
        "n_interior_midedges_projected": 0,
        "n_relaxed_interior_midedges": n_relaxed,
        "min_keast_det_ratio": float(min_ratio),
        "all_keast_positive": bool(min_ratio > 0.0),
    }


def _ref_p2_tet_basis_and_curl(
    bary: np.ndarray,
    nodes4: np.ndarray,
    signs_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 20 hierarchical `p=2` H(curl) basis functions & curls on reference tet."""
    # Reference tet gradients of barycentric coordinates L_0, L_1, L_2, L_3
    g_ref = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n_q = int(bary.shape[0])
    phi = np.zeros((20, n_q, 3), dtype=np.float64)
    curl_p = np.zeros((20, n_q, 3), dtype=np.float64)
    for loc, (a, b) in enumerate(LOCAL_EDGES):
        s = float(signs_edge[loc])
        phi[loc] = s * (bary[:, a : a + 1] * g_ref[b] - bary[:, b : b + 1] * g_ref[a])
        curl_p[loc] = 2.0 * s * np.cross(g_ref[a], g_ref[b])
        i0, i1 = (a, b) if int(nodes4[a]) < int(nodes4[b]) else (b, a)
        phi[6 + loc] = bary[:, i0 : i0 + 1] * g_ref[i1] + bary[:, i1 : i1 + 1] * g_ref[i0]
    for fl, (a, b, c) in enumerate(LOCAL_FACES):
        i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nodes4[k]))
        l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
        g0, g1, g2 = g_ref[i0], g_ref[i1], g_ref[i2]
        t1 = l1 * g2 - l2 * g1
        t2 = l2 * g0 - l0 * g2
        phi[12 + 2 * fl] = l0 * t1
        curl_p[12 + 2 * fl] = np.cross(g0, t1) + 2.0 * l0 * np.cross(g1, g2)
        phi[12 + 2 * fl + 1] = l1 * t2
        curl_p[12 + 2 * fl + 1] = np.cross(g1, t2) + 2.0 * l1 * np.cross(g2, g0)
    return phi, curl_p


def _p2_geom_grad_shape(bary: np.ndarray) -> np.ndarray:
    """Gradients wrt `(xi, eta, zeta)` of the 10-node `P2` tet shape functions: `(n_q, 10, 3)`."""
    g_ref = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    n_q = int(bary.shape[0])
    dN = np.zeros((n_q, 10, 3), dtype=np.float64)
    for k in range(4):
        dN[:, k, :] = (4.0 * bary[:, k : k + 1] - 1.0) * g_ref[k]
    for loc, (a, b) in enumerate(LOCAL_EDGES):
        dN[:, 4 + loc, :] = 4.0 * (bary[:, b : b + 1] * g_ref[a] + bary[:, a : a + 1] * g_ref[b])
    return dN


def assemble_curved_p2_nedelec_csr(
    verts10: np.ndarray,
    tets10: np.ndarray,
    *,
    eps_r: float | complex | np.ndarray = 1.0,
    inv_mu_r: float | complex | np.ndarray = 1.0,
    strict_positive_det: bool = False,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    """Assemble exact isoparametric curved 10-node `p=2` Nedelec `(K, M)` via Piola mapping.

    Dispatches to `rayon`-parallel Rust `_helm_core.assemble_curved_nedelec_p2_csr` by default
    (`<= 1e-13` parity vs the pure-Python 11-point Keast FP64 golden reference).
    """
    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    n_t = int(t10.shape[0])
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(t10[:, :4])

    eps_arr = (
        np.full((n_t, 3), eps_r, dtype=np.complex128)
        if np.ndim(eps_r) == 0
        else (
            np.broadcast_to(
                np.asarray(eps_r, dtype=np.complex128)[:, np.newaxis], (n_t, 3)
            ).copy()
            if np.ndim(eps_r) == 1
            else np.asarray(eps_r, dtype=np.complex128)
        )
    )
    imu_arr = (
        np.full((n_t, 3), inv_mu_r, dtype=np.complex128)
        if np.ndim(inv_mu_r) == 0
        else (
            np.broadcast_to(
                np.asarray(inv_mu_r, dtype=np.complex128)[:, np.newaxis], (n_t, 3)
            ).copy()
            if np.ndim(inv_mu_r) == 1
            else np.asarray(inv_mu_r, dtype=np.complex128)
        )
    )

    if use_rust and n_t > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_curved_nedelec_p2_csr", None)
            if rs_fn is not None:
                out = rs_fn(
                    np.ascontiguousarray(v10, dtype=np.float64),
                    np.ascontiguousarray(t10, dtype=np.int64),
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    int(n_dofs),
                    np.ascontiguousarray(eps_arr.real, dtype=np.float64),
                    np.ascontiguousarray(eps_arr.imag, dtype=np.float64),
                    np.ascontiguousarray(imu_arr.real, dtype=np.float64),
                    np.ascontiguousarray(imu_arr.imag, dtype=np.float64),
                    bool(strict_positive_det),
                )
                K_rs = sparse.csr_matrix(
                    (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                M_rs = sparse.csr_matrix(
                    (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                return K_rs, M_rs, elem_dofs, elem_signs, n_dofs
        except ImportError:
            pass

    dN = _p2_geom_grad_shape(_KEAST_11_PTS)  # (11, 10, 3)
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    k_rows, k_cols, k_vals, m_vals = [], [], [], []

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]  # (10, 3)
        e1 = coords[1] - coords[0]
        e2 = coords[2] - coords[0]
        e3 = coords[3] - coords[0]
        det_lin = float(np.dot(e1, np.cross(e2, e3)))
        phi_hat, curl_hat = _ref_p2_tet_basis_and_curl(_KEAST_11_PTS, nd[:4], elem_signs[e])
        K_loc = np.zeros((20, 20), dtype=np.complex128)
        M_loc = np.zeros((20, 20), dtype=np.complex128)
        for q in range(len(_KEAST_11_WTS)):
            # Jacobian J[phys_i, ref_j] = sum_k coords[k, i] * dN[q, k, j]
            J = coords.T @ dN[q]  # (3, 3)
            det_j = float(np.linalg.det(J))
            abs_det = abs(det_j)
            if abs_det <= 1e-30 or det_j * det_lin <= 0.0:
                raise ValueError(f"Inverted or degenerate curved tet {e} (det J={det_j})")
            if strict_positive_det and det_j <= 0.0:
                raise ValueError(f"Negative det J={det_j} in curved tet {e}")
            J_inv_T = np.linalg.inv(J).T
            wq = float(_KEAST_11_WTS[q]) * (abs_det / 6.0)
            phi_p = phi_hat[:, q, :] @ J_inv_T.T
            curl_p = (curl_hat[:, q, :] @ J.T) / det_j
            # Strictly non-conjugate bilinear form (zero conjugation for lossy/PML tensors)
            K_loc += wq * ((curl_p * imu_arr[e]) @ curl_p.T)
            M_loc += wq * ((phi_p * eps_arr[e]) @ phi_p.T)

        gd = elem_dofs[e]
        k_rows.append(gd[ii_f])
        k_cols.append(gd[jj_f])
        k_vals.append(K_loc.ravel())
        m_vals.append(M_loc.ravel())

    K = sparse.csr_matrix(
        (np.concatenate(k_vals), (np.concatenate(k_rows), np.concatenate(k_cols))),
        shape=(n_dofs, n_dofs),
        dtype=np.complex128,
    )
    M = sparse.csr_matrix(
        (np.concatenate(m_vals), (np.concatenate(k_rows), np.concatenate(k_cols))),
        shape=(n_dofs, n_dofs),
        dtype=np.complex128,
    )
    K.sum_duplicates()
    M.sum_duplicates()
    return K, M, elem_dofs, elem_signs, n_dofs


def assemble_curved_surface_mass_p2(
    verts10: np.ndarray,
    tets10: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    n_dofs: int,
    tri_to_tet: dict[tuple[int, int, int], int],
    target_tris: np.ndarray,
    *,
    weight_scalar: float = 1.0,
    tri_weights: np.ndarray | None = None,
    pol_dir: tuple[float, float, float] | np.ndarray | None = None,
    emit_lumped_rhs: bool = False,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray | None, float]:
    """Assemble tangential `p=2` surface mass `M_s` on curved 6-node quadratic boundary faces."""
    from rfauto_helm.fem.waveport_2d_fem import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS

    n_tt = int(target_tris.shape[0])
    if n_tt == 0:
        b_empty = np.zeros(n_dofs, dtype=np.complex128) if emit_lumped_rhs else None
        return sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128), b_empty, 0.0

    owners = np.empty(n_tt, dtype=np.int64)
    for ti in range(n_tt):
        sg = sorted((int(target_tris[ti, 0]), int(target_tris[ti, 1]), int(target_tris[ti, 2])))
        owners[ti] = tri_to_tet.get((sg[0], sg[1], sg[2]), -1)

    pol_u: np.ndarray | None = None
    if pol_dir is not None:
        pv = np.asarray(pol_dir, dtype=np.float64).ravel()
        pn = float(np.linalg.norm(pv))
        if pn > 1e-18:
            pol_u = pv / pn

    if use_rust:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_curved_surface_mass_p2_rs", None)
            if rs_fn is not None:
                tw_rs = (
                    np.ascontiguousarray(tri_weights, dtype=np.float64)
                    if tri_weights is not None
                    else None
                )
                pol_rs = (
                    [float(pol_u[0]), float(pol_u[1]), float(pol_u[2])]
                    if pol_u is not None
                    else None
                )
                out = rs_fn(
                    np.ascontiguousarray(verts10, dtype=np.float64),
                    np.ascontiguousarray(tets10, dtype=np.int64),
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    int(n_dofs),
                    np.ascontiguousarray(target_tris, dtype=np.int64),
                    owners,
                    float(weight_scalar),
                    tw_rs,
                    pol_rs,
                    bool(emit_lumped_rhs),
                )
                M_rs = sparse.csr_matrix(
                    (out["val_re"] + 1j * out["val_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                b_rs = (
                    np.asarray(out["b_re"], dtype=np.complex128)
                    if emit_lumped_rhs
                    else None
                )
                return M_rs, b_rs, float(out["total_curved_area"])
        except ImportError:
            pass

    # Pure-Python 7-pt Dunavant curved surface Jacobian golden reference
    face_edge_idx = ((0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5))
    pts = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    wts = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)

    def _surf_jac(p6: np.ndarray, l_pt: np.ndarray) -> tuple[np.ndarray, float]:
        l0, l1, l2 = float(l_pt[0]), float(l_pt[1]), float(l_pt[2])
        du = np.array(
            [-(4.0 * l0 - 1.0), 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), -4.0 * l2, 4.0 * l2]
        )
        dv = np.array(
            [-(4.0 * l0 - 1.0), 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * (l0 - l2), 4.0 * l1]
        )
        tu = du @ p6
        tv = dv @ p6
        nv = np.cross(tu, tv)
        nl = float(np.linalg.norm(nv))
        if nl <= 1e-24:
            return np.array([0.0, 0.0, 1.0]), 0.0
        return nv / nl, 0.5 * nl

    total_area = 0.0
    for ti in range(n_tt):
        e = int(owners[ti])
        if e < 0:
            continue
        nd = tets10[e]
        gset = {int(target_tris[ti, 0]), int(target_tris[ti, 1]), int(target_tris[ti, 2])}
        for fl, (fa, fb, fc) in enumerate(LOCAL_FACES):
            if {int(nd[fa]), int(nd[fb]), int(nd[fc])} == gset:
                fe = face_edge_idx[fl]
                p6 = verts10[
                    [nd[fa], nd[fb], nd[fc], nd[4 + fe[0]], nd[4 + fe[1]], nd[4 + fe[2]]]
                ]
                for q in range(7):
                    _, dsh = _surf_jac(p6, pts[q])
                    total_area += float(wts[q]) * dsh
                break

    b_scale = (
        float(np.sqrt(max(float(weight_scalar), 1e-30) / total_area))
        if emit_lumped_rhs and total_area > 1e-24
        else 0.0
    )
    b_vec = np.zeros(n_dofs, dtype=np.complex128) if emit_lumped_rhs else None
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    for ti in range(n_tt):
        e = int(owners[ti])
        if e < 0:
            continue
        nd = tets10[e]
        coords = verts10[nd]
        gset = {int(target_tris[ti, 0]), int(target_tris[ti, 1]), int(target_tris[ti, 2])}
        fl_found = -1
        for fl, (fa, fb, fc) in enumerate(LOCAL_FACES):
            if {int(nd[fa]), int(nd[fb]), int(nd[fc])} == gset:
                fl_found = fl
                break
        if fl_found < 0:
            continue
        fa, fb, fc = LOCAL_FACES[fl_found]
        fe = face_edge_idx[fl_found]
        p6 = coords[[fa, fb, fc, 4 + fe[0], 4 + fe[1], 4 + fe[2]]]
        bary = np.zeros((7, 4), dtype=np.float64)
        bary[:, fa] = pts[:, 0]
        bary[:, fb] = pts[:, 1]
        bary[:, fc] = pts[:, 2]
        dN_f = _p2_geom_grad_shape(bary)
        phi_hat, _ = _ref_p2_tet_basis_and_curl(bary, nd[:4], elem_signs[e])
        loc_map = [
            fe[0],
            fe[1],
            fe[2],
            6 + fe[0],
            6 + fe[1],
            6 + fe[2],
            12 + 2 * fl_found,
            12 + 2 * fl_found + 1,
        ]
        fdofs = elem_dofs[e, loc_map]
        tw = float(tri_weights[ti]) if tri_weights is not None else 1.0
        m8 = np.zeros((8, 8), dtype=np.float64)
        for q in range(7):
            nrm, dsh = _surf_jac(p6, pts[q])
            if dsh <= 1e-24:
                continue
            J = coords.T @ dN_f[q]
            if abs(float(np.linalg.det(J))) <= 1e-30:
                continue
            J_inv_T = np.linalg.inv(J).T
            phi_p = phi_hat[loc_map, q, :] @ J_inv_T.T
            phi_t = phi_p - (phi_p @ nrm)[:, np.newaxis] * nrm[np.newaxis, :]
            w_area = float(wts[q]) * dsh
            wq = w_area * float(weight_scalar) * tw
            if pol_u is not None:
                pt = pol_u - float(np.dot(pol_u, nrm)) * nrm
                pn = float(np.linalg.norm(pt))
                if pn > 1e-12:
                    pt = pt / pn
                ps = phi_t @ pt
                m8 += wq * np.outer(ps, ps)
                if b_vec is not None and b_scale > 0.0:
                    b_vec[fdofs] += w_area * b_scale * ps
            else:
                m8 += wq * (phi_t @ phi_t.T)
                if b_vec is not None and b_scale > 0.0:
                    ref_d = (
                        np.array([0.0, 1.0, 0.0])
                        if abs(nrm[1]) < 0.9
                        else np.array([1.0, 0.0, 0.0])
                    )
                    pt = ref_d - float(np.dot(ref_d, nrm)) * nrm
                    pt = pt / max(float(np.linalg.norm(pt)), 1e-30)
                    b_vec[fdofs] += w_area * b_scale * (phi_t @ pt)
        for i in range(8):
            for j in range(8):
                if m8[i, j] != 0.0:
                    rows.append(int(fdofs[i]))
                    cols.append(int(fdofs[j]))
                    vals.append(complex(m8[i, j]))
    M_s = sparse.csr_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.complex128)
    M_s.sum_duplicates()
    return M_s, b_vec, total_area


def upgrade_tagged_mesh_to_curved_cylinders(
    mesh: dict[str, object],
    cylinders: list[tuple[tuple[float, float], float]],
    *,
    tol_rel: float = 0.08,
) -> dict[str, object]:
    """Return a shallow copy of `mesh` upgraded with curved `verts10`/`tets10` on cylinder walls."""
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    v10, t10 = build_p2_curved_geometry_nodes(verts, tets)
    total_moved = 0
    for center_xy, rad in cylinders:
        total_moved += curve_cylindrical_surface_nodes(v10, center_xy, rad, tol_rel=tol_rel)
    out = dict(mesh)
    out["verts10"] = v10
    out["tets10"] = t10
    out["n_curved_nodes_moved"] = total_moved
    return out


def _norm_c9(arr: np.ndarray, n_t: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.complex128)
    if a.shape == (3, 3) or a.shape == (9,):
        a = np.broadcast_to(a.reshape(1, 9), (n_t, 9)).copy()
    elif a.shape == (n_t, 3, 3):
        a = a.reshape(n_t, 9).copy()
    elif a.shape != (n_t, 9):
        raise ValueError(f"{name} must have shape (n_tets, 9), (n_tets, 3, 3), or (3, 3)")
    return np.ascontiguousarray(a, dtype=np.complex128)


def assemble_curved_p2_nedelec_full_tensor_csr(
    verts10: np.ndarray,
    tets10: np.ndarray,
    *,
    eps_tensor: np.ndarray,
    inv_mu_tensor: np.ndarray,
    xi_tensor: np.ndarray | None = None,
    zeta_tensor: np.ndarray | None = None,
    strict_positive_det: bool = False,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    """Assemble curved 10-node `P2` `p=2` Nedelec `(K, M, C)` with full 9-scalar non-reciprocal
    or bianisotropic tensors via 11-pt Keast quadrature (Rust `rayon` + FP64 Python gold ref).
    """
    v10 = np.ascontiguousarray(verts10, dtype=np.float64)
    t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    n_t = int(t10.shape[0])
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(t10[:, :4])

    eps9 = _norm_c9(eps_tensor, n_t, "eps_tensor")
    imu9 = _norm_c9(inv_mu_tensor, n_t, "inv_mu_tensor")
    xi9 = _norm_c9(xi_tensor, n_t, "xi_tensor") if xi_tensor is not None else None
    zeta9 = _norm_c9(zeta_tensor, n_t, "zeta_tensor") if zeta_tensor is not None else None

    if use_rust and n_t > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_curved_nedelec_p2_full_tensor_csr", None)
            if rs_fn is not None:
                out = rs_fn(
                    v10,
                    t10,
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    int(n_dofs),
                    np.ascontiguousarray(eps9.real, dtype=np.float64),
                    np.ascontiguousarray(eps9.imag, dtype=np.float64),
                    np.ascontiguousarray(imu9.real, dtype=np.float64),
                    np.ascontiguousarray(imu9.imag, dtype=np.float64),
                    None if xi9 is None else np.ascontiguousarray(xi9.real, dtype=np.float64),
                    None if xi9 is None else np.ascontiguousarray(xi9.imag, dtype=np.float64),
                    None if zeta9 is None else np.ascontiguousarray(zeta9.real, dtype=np.float64),
                    None if zeta9 is None else np.ascontiguousarray(zeta9.imag, dtype=np.float64),
                    bool(strict_positive_det),
                )
                K_rs = sparse.csr_matrix(
                    (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                M_rs = sparse.csr_matrix(
                    (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                C_rs = sparse.csr_matrix(
                    (out["c_re"] + 1j * out["c_im"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                return K_rs, M_rs, C_rs, elem_dofs, elem_signs, n_dofs
        except ImportError:
            pass

    # Pure-NumPy FP64 11-pt Keast golden reference (strictly non-conjugate bilinear)
    dN = _p2_geom_grad_shape(_KEAST_11_PTS)
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    k_rows: list[np.ndarray] = []
    k_cols: list[np.ndarray] = []
    k_vals: list[np.ndarray] = []
    m_vals: list[np.ndarray] = []
    c_vals: list[np.ndarray] = []

    eps_33 = eps9.reshape(n_t, 3, 3)
    imu_33 = imu9.reshape(n_t, 3, 3)
    has_me = xi9 is not None or zeta9 is not None
    xi_33 = (
        xi9.reshape(n_t, 3, 3) if xi9 is not None else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )
    zeta_33 = (
        zeta9.reshape(n_t, 3, 3)
        if zeta9 is not None
        else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]
        e1 = coords[1] - coords[0]
        e2 = coords[2] - coords[0]
        e3 = coords[3] - coords[0]
        det_lin = float(np.dot(e1, np.cross(e2, e3)))
        phi_hat, curl_hat = _ref_p2_tet_basis_and_curl(_KEAST_11_PTS, nd[:4], elem_signs[e])
        imu_e = imu_33[e]
        if has_me:
            q1_e = imu_e @ zeta_33[e]
            q2_e = xi_33[e] @ imu_e
            eps_eff_e = eps_33[e] - (xi_33[e] @ q1_e)
        else:
            q1_e = np.zeros((3, 3), dtype=np.complex128)
            q2_e = np.zeros((3, 3), dtype=np.complex128)
            eps_eff_e = eps_33[e]

        K_loc = np.zeros((20, 20), dtype=np.complex128)
        M_loc = np.zeros((20, 20), dtype=np.complex128)
        C_loc = np.zeros((20, 20), dtype=np.complex128)
        for q in range(len(_KEAST_11_WTS)):
            J = coords.T @ dN[q]
            det_j = float(np.linalg.det(J))
            abs_det = abs(det_j)
            if abs_det <= 1e-30 or det_j * det_lin <= 0.0:
                raise ValueError(f"Inverted or degenerate curved tet {e} (det J={det_j})")
            if strict_positive_det and det_j <= 0.0:
                raise ValueError(f"Negative det J={det_j} in curved tet {e}")
            J_inv_T = np.linalg.inv(J).T
            wq = float(_KEAST_11_WTS[q]) * (abs_det / 6.0)
            phi_p = phi_hat[:, q, :] @ J_inv_T.T
            curl_p = (curl_hat[:, q, :] @ J.T) / det_j
            K_loc += wq * (curl_p @ imu_e @ curl_p.T)
            M_loc += wq * (phi_p @ eps_eff_e @ phi_p.T)
            if has_me:
                C_loc += wq * (curl_p @ q1_e @ phi_p.T - phi_p @ q2_e @ curl_p.T)

        gd = elem_dofs[e]
        k_rows.append(gd[ii_f])
        k_cols.append(gd[jj_f])
        k_vals.append(K_loc.ravel())
        m_vals.append(M_loc.ravel())
        c_vals.append(C_loc.ravel())

    r_all = np.concatenate(k_rows)
    c_all = np.concatenate(k_cols)
    K = sparse.csr_matrix(
        (np.concatenate(k_vals), (r_all, c_all)), shape=(n_dofs, n_dofs), dtype=np.complex128
    )
    M = sparse.csr_matrix(
        (np.concatenate(m_vals), (r_all, c_all)), shape=(n_dofs, n_dofs), dtype=np.complex128
    )
    C = sparse.csr_matrix(
        (np.concatenate(c_vals), (r_all, c_all)), shape=(n_dofs, n_dofs), dtype=np.complex128
    )
    K.sum_duplicates()
    M.sum_duplicates()
    C.sum_duplicates()
    return K, M, C, elem_dofs, elem_signs, n_dofs


@dataclass(slots=True, frozen=True)
class AnalyticCylinderSpec:
    """Exact analytical circular cylinder descriptor for curved `P2` edge projection."""

    center: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius_m: float
    axial_min: float = -float("inf")
    axial_max: float = float("inf")
    surface_tags: tuple[int, ...] = ()
    radial_tol_rel: float = 0.08
    name: str = ""


def _count_keast_inversions(verts10: np.ndarray, tets10: np.ndarray, elem_ids: np.ndarray) -> int:
    """Count curved tets with any non-positive `det(J(q)) / det_lin` across 11 Keast points."""
    dN = _p2_geom_grad_shape(_KEAST_11_PTS)
    n_inv = 0
    for e in elem_ids:
        coords = verts10[tets10[int(e)]]
        det_lin = float(
            np.dot(coords[1] - coords[0], np.cross(coords[2] - coords[0], coords[3] - coords[0]))
        )
        if abs(det_lin) <= 1e-36:
            n_inv += 1
            continue
        for q in range(11):
            det_j = float(np.linalg.det(coords.T @ dN[q]))
            if det_j / det_lin <= 0.0:
                n_inv += 1
                break
    return n_inv


def curve_p2_mesh_analytic_cylinders(
    mesh: dict[str, Any],
    cylinders: list[AnalyticCylinderSpec],
    *,
    min_det_ratio: float = 0.25,
) -> dict[str, Any]:
    """Upgrade a Hilbert-ordered linear tet mesh to curved `P2` on exact analytic cylinders.

    1. Projects lateral boundary edge midpoints radially onto exact circles
       (explicitly skipping opposite-diameter chords so `rho_mid` never collapses);
    2. Runs two-stage interior midpoint relaxation + 16-step CBF bisection damping so all
       11 Keast quadrature points satisfy `det(J_K) / det_lin >= min_det_ratio` (`n_inverted == 0`);
    3. Attaches `mesh["verts10"]`, `mesh["tets10"]`, and `mesh["curved_p2_stats"]`.

    MUST be called AFTER `apply_hilbert_tet_order(mesh)`.
    """
    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets_a = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tris = np.asarray(mesh.get("tris", np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
    tri_tags = np.asarray(mesh.get("tri_tags", np.zeros((0,), dtype=np.int64)), dtype=np.int64)

    verts10, tets10 = build_p2_curved_geometry_nodes(verts, tets_a)
    verts10_lin = verts10.copy()

    edge_to_mid: dict[tuple[int, int], int] = {}
    mid_to_tets: dict[int, list[int]] = {}
    for e in range(tets10.shape[0]):
        row = tets10[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u, v = int(row[a]), int(row[b])
            ek = (u, v) if u < v else (v, u)
            mid_id = int(row[4 + loc])
            edge_to_mid[ek] = mid_id
            mid_to_tets.setdefault(mid_id, []).append(e)

    # All boundary edges across tagged tris (or exterior faces if tris absent)
    all_b_edges: set[tuple[int, int]] = set()
    if tris.shape[0] > 0:
        for row in tris:
            a, b, c = int(row[0]), int(row[1]), int(row[2])
            for u, v in ((a, b), (b, c), (c, a)):
                all_b_edges.add((u, v) if u < v else (v, u))
    else:
        face_cnt: dict[tuple[int, int, int], int] = {}
        for row in tets_a:
            for fa, fb, fc in LOCAL_FACES:
                vals = sorted((int(row[fa]), int(row[fb]), int(row[fc])))
                fk = (vals[0], vals[1], vals[2])
                face_cnt[fk] = face_cnt.get(fk, 0) + 1
        for fk, cnt in face_cnt.items():
            if cnt == 1:
                a, b, c = fk
                for u, v in ((a, b), (b, c), (c, a)):
                    all_b_edges.add((u, v) if u < v else (v, u))

    all_b_mids = {edge_to_mid[ek] for ek in all_b_edges if ek in edge_to_mid}

    curved_mids_set: set[int] = set()
    affected_tets_set: set[int] = set()
    n_skipped_chords = 0
    best_dist_by_mid: dict[int, float] = {}

    for cyl in cylinders:
        rad = float(cyl.radius_m)
        if rad <= 0.0:
            continue
        ax = np.asarray(cyl.axis, dtype=np.float64)
        ax_n = float(np.linalg.norm(ax))
        if ax_n <= 1e-18:
            continue
        ax = ax / ax_n
        cen = np.asarray(cyl.center, dtype=np.float64)
        tol_r = float(cyl.radial_tol_rel) * rad
        tol_ax = max(tol_r, 1e-7)

        if cyl.surface_tags and tris.shape[0] > 0 and tri_tags.size == tris.shape[0]:
            sel = np.isin(tri_tags, list(cyl.surface_tags))
            cand_tris = tris[sel]
            cand_edges: set[tuple[int, int]] = set()
            for row in cand_tris:
                a, b, c = int(row[0]), int(row[1]), int(row[2])
                for u, v in ((a, b), (b, c), (c, a)):
                    cand_edges.add((u, v) if u < v else (v, u))
        else:
            cand_edges = all_b_edges

        for ek in cand_edges:
            cyl_mid_opt = edge_to_mid.get(ek)
            if cyl_mid_opt is None:
                continue
            cyl_mid_id = int(cyl_mid_opt)
            u, v = ek
            ru = verts[u] - cen
            rv = verts[v] - cen
            au = float(np.dot(ru, ax))
            av = float(np.dot(rv, ax))
            if (
                au < cyl.axial_min - tol_ax
                or au > cyl.axial_max + tol_ax
                or av < cyl.axial_min - tol_ax
                or av > cyl.axial_max + tol_ax
            ):
                continue
            ru_p = ru - au * ax
            rv_p = rv - av * ax
            rho_u = float(np.linalg.norm(ru_p))
            rho_v = float(np.linalg.norm(rv_p))
            if abs(rho_u - rad) > tol_r or abs(rho_v - rad) > tol_r:
                continue
            # Skip opposite-diameter chords (endpoints ~180 deg apart across the cylinder)
            if float(np.dot(ru_p, rv_p)) < -0.95 * (rad * rad):
                n_skipped_chords += 1
                continue
            rm_p = 0.5 * (ru_p + rv_p)
            rho_m = float(np.linalg.norm(rm_p))
            if rho_m < 0.25 * rad:
                n_skipped_chords += 1
                continue
            am = 0.5 * (au + av)
            p_target = cen + am * ax + rm_p * (rad / rho_m)
            # If a mid-edge matches multiple cylinders (e.g. shared tag 15), assign to closest
            err_r = abs(rho_u - rad) + abs(rho_v - rad)
            prev_err = best_dist_by_mid.get(cyl_mid_id)
            if prev_err is not None and err_r >= prev_err:
                continue
            best_dist_by_mid[cyl_mid_id] = err_r
            verts10[cyl_mid_id] = p_target
            curved_mids_set.add(cyl_mid_id)
            affected_tets_set.update(mid_to_tets.get(cyl_mid_id, ()))

    affected_tets = np.array(sorted(affected_tets_set), dtype=np.int64)
    n_relaxed = 0
    cbf_alpha = 1.0
    min_ratio = (
        _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)
        if affected_tets.size > 0
        else 1.0
    )

    if affected_tets.size > 0 and min_ratio < min_det_ratio:
        # Two-stage interior midpoint relaxation (weights 0.25 then 0.50)
        for relax_w in (0.25, 0.50):
            for e in affected_tets:
                row = tets10[int(e)]
                disps = [
                    verts10[int(row[4 + loc])] - verts10_lin[int(row[4 + loc])]
                    for loc in range(6)
                    if int(row[4 + loc]) in curved_mids_set
                ]
                if not disps:
                    continue
                avg_d = relax_w * np.mean(disps, axis=0)
                for loc in range(6):
                    mid_id = int(row[4 + loc])
                    if mid_id not in all_b_mids:
                        verts10[mid_id] = verts10_lin[mid_id] + avg_d
                        n_relaxed += 1
            min_ratio = _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)
            if min_ratio >= min_det_ratio:
                break

        # 16-step CBF bisection damping guaranteeing all 11 Keast points >= min_det_ratio
        if min_ratio < min_det_ratio:
            disp_full = verts10 - verts10_lin
            lo_a, hi_a = 0.0, 1.0
            for _ in range(16):
                mid_a = 0.5 * (lo_a + hi_a)
                v_try = verts10_lin + mid_a * disp_full
                if _eval_tet10_min_keast_det_ratio(v_try, tets10, affected_tets) >= min_det_ratio:
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            cbf_alpha = float(lo_a)
            verts10 = verts10_lin + cbf_alpha * disp_full
            min_ratio = _eval_tet10_min_keast_det_ratio(verts10, tets10, affected_tets)

    n_inv = (
        _count_keast_inversions(verts10, tets10, affected_tets)
        if affected_tets.size > 0
        else 0
    )
    stats = {
        "enabled": True,
        "n_cylinders": len(cylinders),
        "n_curved_midedges": len(curved_mids_set),
        "n_skipped_diameter_chords": int(n_skipped_chords),
        "n_affected_tets": int(affected_tets.size),
        "n_relaxed_interior_midedges": int(n_relaxed),
        "cbf_alpha": float(cbf_alpha),
        "min_keast_det_ratio": float(min_ratio),
        "n_inverted": int(n_inv),
        "all_keast_positive": bool(n_inv == 0 and min_ratio > 0.0),
    }
    mesh["verts10"] = verts10
    mesh["tets10"] = tets10
    mesh["curved_p2_stats"] = stats
    return stats


__all__ = [
    "AnalyticCylinderSpec",
    "assemble_curved_p2_nedelec_csr",
    "assemble_curved_p2_nedelec_full_tensor_csr",
    "assemble_curved_surface_mass_p2",
    "build_p2_curved_geometry_nodes",
    "curve_cylindrical_surface_nodes",
    "curve_p2_mesh_analytic_cylinders",
    "curve_p2_mesh_boundary_cylinders_and_planes",
    "fit_boundary_planes_and_cylinders",
    "upgrade_tagged_mesh_to_curved_cylinders",
]
