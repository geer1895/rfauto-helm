"""Opt-in 10-node isoparametric curved quadratic tetrahedron (`P2` geometry) for `p=2` Nedelec.

Inspired by NGSolve / AWS Palace curved elements: eliminates octagonal geometric discretization
error on circular vias, coaxial lines, and cylindrical cavities using exact spatially varying
covariant Piola pullbacks `E = J^{-T} E_hat` and `curl E = (1/det J) J curl_hat E_hat`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_p3 import _KEAST_11_PTS, _KEAST_11_WTS
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES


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
) -> int:
    """Project `P2` mid-edge nodes lying near a circular cylinder wall onto exact radius."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r = float(radius_m)
    moved = 0
    for i in range(verts10.shape[0]):
        dx = float(verts10[i, 0]) - cx
        dy = float(verts10[i, 1]) - cy
        rho = float(np.hypot(dx, dy))
        if rho > 1e-18 and abs(rho - r) <= tol_rel * r:
            scale = r / rho
            verts10[i, 0] = cx + dx * scale
            verts10[i, 1] = cy + dy * scale
            moved += 1
    return moved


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
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    """Assemble exact isoparametric curved 10-node `p=2` Nedelec `(K, M)` via Piola mapping."""
    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    n_t = int(t10.shape[0])
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(t10[:, :4])

    eps_v = (
        np.full(n_t, eps_r, dtype=np.complex128)
        if np.ndim(eps_r) == 0
        else np.asarray(eps_r, dtype=np.complex128)
    )
    imu_v = (
        np.full(n_t, inv_mu_r, dtype=np.complex128)
        if np.ndim(inv_mu_r) == 0
        else np.asarray(inv_mu_r, dtype=np.complex128)
    )

    dN = _p2_geom_grad_shape(_KEAST_11_PTS)  # (11, 10, 3)
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    k_rows, k_cols, k_vals, m_vals = [], [], [], []

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]  # (10, 3)
        phi_hat, curl_hat = _ref_p2_tet_basis_and_curl(_KEAST_11_PTS, nd[:4], elem_signs[e])
        K_loc = np.zeros((20, 20), dtype=np.float64)
        M_loc = np.zeros((20, 20), dtype=np.float64)
        for q in range(len(_KEAST_11_WTS)):
            # Jacobian J[phys_i, ref_j] = sum_k coords[k, i] * dN[q, k, j]
            J = coords.T @ dN[q]  # (3, 3)
            det_j = float(np.linalg.det(J))
            abs_det = abs(det_j)
            if abs_det <= 1e-30:
                raise ValueError(f"Inverted or degenerate curved tet {e} (det J={det_j})")
            J_inv_T = np.linalg.inv(J).T
            wq = float(_KEAST_11_WTS[q]) * (abs_det / 6.0)
            phi_p = phi_hat[:, q, :] @ J_inv_T.T
            curl_p = (curl_hat[:, q, :] @ J.T) / det_j
            K_loc += wq * (curl_p @ curl_p.T)
            M_loc += wq * (phi_p @ phi_p.T)

        gd = elem_dofs[e]
        k_rows.append(gd[ii_f])
        k_cols.append(gd[jj_f])
        k_vals.append((imu_v[e] * K_loc).ravel())
        m_vals.append((eps_v[e] * M_loc).ravel())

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


__all__ = [
    "assemble_curved_p2_nedelec_csr",
    "build_p2_curved_geometry_nodes",
    "curve_cylindrical_surface_nodes",
]
