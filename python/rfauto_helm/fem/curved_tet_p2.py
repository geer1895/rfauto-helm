"""Opt-in 10-node isoparametric curved quadratic tetrahedron (`P2` geometry) for `p=2` Nedelec.

Inspired by NGSolve / AWS Palace curved elements: eliminates octagonal geometric discretization
error on circular vias, coaxial lines, and cylindrical cavities using exact spatially varying
covariant Piola pullbacks `E = J^{-T} E_hat` and `curl E = (1/det J) J curl_hat E_hat`.
"""

from __future__ import annotations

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


__all__ = [
    "assemble_curved_p2_nedelec_csr",
    "assemble_curved_p2_nedelec_full_tensor_csr",
    "assemble_curved_surface_mass_p2",
    "build_p2_curved_geometry_nodes",
    "curve_cylindrical_surface_nodes",
    "upgrade_tagged_mesh_to_curved_cylinders",
]
