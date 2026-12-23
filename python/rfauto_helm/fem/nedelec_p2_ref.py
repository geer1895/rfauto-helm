"""Pure NumPy/SciPy FP64 golden reference for 3D hierarchical p=2 Nedelec (20-DOF tet) elements.

Space `N_2(K)` (first kind, second order, 20 DOFs per tetrahedron):
- DOFs  0..6 : 6 order-1 Whitney edge modes `w_ab^(0) = l_a grad(l_b) - l_b grad(l_a)`
               (oriented globally `u < v`, sign `+1/-1` from local edge orientation).
- DOFs  6..12: 6 order-2 gradient edge modes `w_uv^(1) = l_u grad(l_v) + l_v grad(l_u)`
               (canonically ordered globally `u < v`, sign always `+1`, curl = 0!).
- DOFs 12..20: 8 order-2 face modes (2 per face, face vertices sorted globally `i < j < k`,
               sign always `+1`):
               `f_1 = l_i (l_j grad(l_k) - l_k grad(l_j))`
               `f_2 = l_j (l_k grad(l_i) - l_i grad(l_k))`

Uses a 36-point all-positive-weight Duffy-Gauss-Legendre (4x3x3) quadrature rule on the
reference tetrahedron, which integrates ALL degree-4 barycentric polynomials to machine
precision (in u: deg 4+2=6 <= 7; in v: deg 4+1=5 <= 5; in w: deg 4 <= 5). Iron Rule 10.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

LOCAL_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 1, 3),
    (0, 2, 3),
    (1, 2, 3),
)


def tet_duffy_gauss_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Return 36-point `(bary[36, 4], weights[36])` exact for all degree-4 polynomials."""
    t4, w4 = np.polynomial.legendre.leggauss(4)
    pts_u, wts_u = 0.5 * (t4 + 1.0), 0.5 * w4
    t3, w3 = np.polynomial.legendre.leggauss(3)
    pts_vw, wts_vw = 0.5 * (t3 + 1.0), 0.5 * w3

    bary = np.empty((36, 4), dtype=np.float64)
    weights = np.empty(36, dtype=np.float64)
    idx = 0
    for u, wu in zip(pts_u, wts_u, strict=True):
        omu = 1.0 - u
        for v, wv in zip(pts_vw, wts_vw, strict=True):
            omv = 1.0 - v
            for w, ww in zip(pts_vw, wts_vw, strict=True):
                l1 = u
                l2 = omu * v
                l3 = omu * omv * w
                l0 = 1.0 - l1 - l2 - l3
                bary[idx, 0] = l0
                bary[idx, 1] = l1
                bary[idx, 2] = l2
                bary[idx, 3] = l3
                weights[idx] = 6.0 * wu * wv * ww * (omu * omu) * omv
                idx += 1
    return bary, weights


def extract_tet_p2_dofs_reference(
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pure-Python FP64 golden reference for 20-DOF p=2 Nedelec topology extraction.

    Returns `(edges, faces, elem_dofs, elem_signs, n_dofs)`:
    - `edges`: `(n_edges, 2)` sorted global vertex pairs `u < v`.
    - `faces`: `(n_faces, 3)` sorted global vertex triples `i < j < k`.
    - `elem_dofs`: `(n_tets, 20)` int64 global DOF indices.
    - `elem_signs`: `(n_tets, 20)` float64 orientation signs (`+1/-1` on `0..6`, `+1` on `6..20`).
    - `n_dofs`: total global DOFs `2 * n_edges + 2 * n_faces`.
    """
    tets_arr = np.asarray(tets, dtype=np.int64)
    n_tets = int(tets_arr.shape[0])

    edge_map: dict[tuple[int, int], int] = {}
    face_map: dict[tuple[int, int, int], int] = {}
    elem_dofs_raw = np.empty((n_tets, 20), dtype=np.int64)
    elem_signs = np.ones((n_tets, 20), dtype=np.float64)

    for e in range(n_tets):
        nodes = tets_arr[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u, v = int(nodes[a]), int(nodes[b])
            if u < v:
                key_e = (u, v)
                sgn = 1.0
            else:
                key_e = (v, u)
                sgn = -1.0
            eid = edge_map.get(key_e)
            if eid is None:
                eid = len(edge_map)
                edge_map[key_e] = eid
            elem_dofs_raw[e, loc] = eid
            elem_dofs_raw[e, 6 + loc] = eid  # offset by n_edges below
            elem_signs[e, loc] = sgn
            elem_signs[e, 6 + loc] = 1.0

        for f_loc, (a, b, c) in enumerate(LOCAL_FACES):
            sv = sorted((int(nodes[a]), int(nodes[b]), int(nodes[c])))
            key_f = (sv[0], sv[1], sv[2])
            fid = face_map.get(key_f)
            if fid is None:
                fid = len(face_map)
                face_map[key_f] = fid
            elem_dofs_raw[e, 12 + 2 * f_loc] = fid
            elem_dofs_raw[e, 12 + 2 * f_loc + 1] = fid

    n_edges = len(edge_map)
    n_faces = len(face_map)
    elem_dofs = elem_dofs_raw.copy()
    elem_dofs[:, 6:12] += n_edges
    elem_dofs[:, 12:20] *= 2
    elem_dofs[:, 12:20] += 2 * n_edges
    # Second basis mode on each face gets +1
    elem_dofs[:, 13:20:2] += 1

    edges = np.array(list(edge_map.keys()), dtype=np.int64)
    faces = np.array(list(face_map.keys()), dtype=np.int64)
    return edges, faces, elem_dofs, elem_signs, 2 * n_edges + 2 * n_faces


def extract_tet_p2_dofs(
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract canonically numbered 20-DOF p=2 Nedelec topology (Rust accelerated)."""
    tets_arr = np.ascontiguousarray(tets, dtype=np.int64)
    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "extract_tet_p2_dofs_rs", None)
        if fn is not None:
            out = fn(tets_arr)
            return (
                np.asarray(out["edges"], dtype=np.int64),
                np.asarray(out["faces"], dtype=np.int64),
                np.asarray(out["elem_dofs"], dtype=np.int64),
                np.asarray(out["elem_signs"], dtype=np.float64),
                int(out["n_dofs"]),
            )
    except ImportError:
        pass
    return extract_tet_p2_dofs_reference(tets_arr)


def assemble_nedelec_p2_ref(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    eps_r: np.ndarray | None = None,
    inv_mu_r: np.ndarray | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, int]:
    """Assemble complex-symmetric `(K, M, n_dofs)` for 3D hierarchical p=2 Nedelec tets."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_arr = np.asarray(tets, dtype=np.int64)
    n_tets = int(tets_arr.shape[0])
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets_arr)

    eps_arr = (
        np.ones(n_tets, dtype=np.complex128)
        if eps_r is None
        else np.asarray(eps_r, dtype=np.complex128)
    )
    imu_arr = (
        np.ones(n_tets, dtype=np.complex128)
        if inv_mu_r is None
        else np.asarray(inv_mu_r, dtype=np.complex128)
    )

    bary, w_ref = tet_duffy_gauss_quadrature()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    k_vals: list[np.ndarray] = []
    m_vals: list[np.ndarray] = []

    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f = ii.ravel()
    jj_f = jj.ravel()

    for e in range(n_tets):
        nodes = tets_arr[e]
        v = verts[nodes]  # (4, 3)
        # Solve [1, x, y, z] * [a, gx, gy, gz] = I_4 for barycentric gradients
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        vol = abs(float(np.linalg.det(mat))) / 6.0
        coeffs = np.linalg.inv(mat)  # column i holds [a_i, grad_l_i]
        grad_l = coeffs[1:, :].T  # (4, 3): grad_l[i]

        # Basis values and curls at all 36 quadrature points: (20, 36, 3)
        n_q = int(w_ref.size)
        phi = np.zeros((20, n_q, 3), dtype=np.float64)
        curl_phi = np.zeros((20, n_q, 3), dtype=np.float64)

        # 6 order-1 edge modes (oriented locally a->b, then multiplied by elem_signs)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            sgn = elem_signs[e, loc]
            phi[loc] = sgn * (
                bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a]
            )
            curl_phi[loc] = sgn * 2.0 * np.cross(grad_l[a], grad_l[b])

        # 6 order-2 gradient edge modes (sorted globally u < v => local endpoints sorted by gid)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            phi[6 + loc] = bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
            # curl of gradient mode is identically 0

        # 8 order-2 face modes (face vertices sorted globally i < j < k)
        for f_loc, (a, b, c) in enumerate(LOCAL_FACES):
            trip = sorted((a, b, c), key=lambda idx_l: int(nodes[idx_l]))
            i0, i1, i2 = trip[0], trip[1], trip[2]
            l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            idx1 = 12 + 2 * f_loc
            idx2 = idx1 + 1

            phi[idx1] = l0 * (l1 * g2 - l2 * g1)
            curl_phi[idx1] = np.cross(g0, l1 * g2 - l2 * g1) + 2.0 * l0 * np.cross(g1, g2)

            phi[idx2] = l1 * (l2 * g0 - l0 * g2)
            curl_phi[idx2] = np.cross(g1, l2 * g0 - l0 * g2) + 2.0 * l1 * np.cross(g2, g0)

        wq = w_ref * vol
        # Assemble local 20x20 matrices using vectorized einsum
        Ke = np.einsum("q,iqc,jqc->ij", wq, curl_phi, curl_phi, optimize=True) * imu_arr[e]
        Me = np.einsum("q,iqc,jqc->ij", wq, phi, phi, optimize=True) * eps_arr[e]

        gdofs = elem_dofs[e]
        rows.append(gdofs[ii_f])
        cols.append(gdofs[jj_f])
        k_vals.append(Ke.ravel())
        m_vals.append(Me.ravel())

    r_all = np.concatenate(rows)
    c_all = np.concatenate(cols)
    K = sparse.csr_matrix((np.concatenate(k_vals), (r_all, c_all)), shape=(n_dofs, n_dofs))
    M = sparse.csr_matrix((np.concatenate(m_vals), (r_all, c_all)), shape=(n_dofs, n_dofs))
    K.sum_duplicates()
    M.sum_duplicates()
    return K, M, n_dofs


def assemble_nedelec_p2_tet_aniso_reference(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    eps_diag: np.ndarray,
    inv_mu_diag: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, int]:
    """FP64 golden reference for diagonal anisotropic complex 3D p=2 Nedelec assembly."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_arr = np.asarray(tets, dtype=np.int64)
    n_tets = int(tets_arr.shape[0])
    eps_arr = np.asarray(eps_diag, dtype=np.complex128)
    imu_arr = np.asarray(inv_mu_diag, dtype=np.complex128)
    if eps_arr.shape != (n_tets, 3) or imu_arr.shape != (n_tets, 3):
        raise ValueError("eps_diag and inv_mu_diag must have shape (n_tets, 3)")
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets_arr)
    bary, w_ref = tet_duffy_gauss_quadrature()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    k_vals: list[np.ndarray] = []
    m_vals: list[np.ndarray] = []
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f = ii.ravel()
    jj_f = jj.ravel()

    for e in range(n_tets):
        nodes = tets_arr[e]
        v = verts[nodes]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        n_q = int(w_ref.size)
        phi = np.zeros((20, n_q, 3), dtype=np.float64)
        curl_phi = np.zeros((20, n_q, 3), dtype=np.float64)

        for loc, (a, b) in enumerate(LOCAL_EDGES):
            sgn = elem_signs[e, loc]
            phi[loc] = sgn * (bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a])
            curl_phi[loc] = sgn * 2.0 * np.cross(grad_l[a], grad_l[b])
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            phi[6 + loc] = bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
        for f_loc, (a, b, c) in enumerate(LOCAL_FACES):
            trip = sorted((a, b, c), key=lambda idx_l: int(nodes[idx_l]))
            i0, i1, i2 = trip[0], trip[1], trip[2]
            l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            idx1 = 12 + 2 * f_loc
            phi[idx1] = l0 * (l1 * g2 - l2 * g1)
            curl_phi[idx1] = np.cross(g0, l1 * g2 - l2 * g1) + 2.0 * l0 * np.cross(g1, g2)
            phi[idx1 + 1] = l1 * (l2 * g0 - l0 * g2)
            curl_phi[idx1 + 1] = np.cross(g1, l2 * g0 - l0 * g2) + 2.0 * l1 * np.cross(g2, g0)

        wq = w_ref * vol
        Ke = np.einsum("q,c,iqc,jqc->ij", wq, imu_arr[e], curl_phi, curl_phi, optimize=True)
        Me = np.einsum("q,c,iqc,jqc->ij", wq, eps_arr[e], phi, phi, optimize=True)
        gdofs = elem_dofs[e]
        rows.append(gdofs[ii_f])
        cols.append(gdofs[jj_f])
        k_vals.append(Ke.ravel())
        m_vals.append(Me.ravel())

    r_all = np.concatenate(rows)
    c_all = np.concatenate(cols)
    K = sparse.csr_matrix((np.concatenate(k_vals), (r_all, c_all)), shape=(n_dofs, n_dofs))
    M = sparse.csr_matrix((np.concatenate(m_vals), (r_all, c_all)), shape=(n_dofs, n_dofs))
    K.sum_duplicates()
    M.sum_duplicates()
    return K, M, n_dofs


def _normalize_tensor9(arr: np.ndarray, n_tets: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.complex128)
    if a.shape == (3, 3) or a.shape == (9,):
        a = np.broadcast_to(a.reshape(1, 9), (n_tets, 9)).copy()
    elif a.shape == (n_tets, 3, 3):
        a = a.reshape(n_tets, 9).copy()
    elif a.shape != (n_tets, 9):
        raise ValueError(f"{name} must have shape (n_tets, 9), (n_tets, 3, 3), or (3, 3)")
    return np.ascontiguousarray(a, dtype=np.complex128)


def assemble_nedelec_p2_full_tensor_reference(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    eps_tensor: np.ndarray,
    inv_mu_tensor: np.ndarray,
    xi_tensor: np.ndarray | None = None,
    zeta_tensor: np.ndarray | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, int]:
    """Pure-NumPy FP64 golden reference for 9-scalar non-reciprocal / bianisotropic 3D p=2 FEM.

    Returns `(K, M, C, n_dofs)` in strictly non-conjugate bilinear weak form:
    `A(omega) = K + j * k0 * C - k0^2 * M`, where `M` uses `eps_eff = eps - xi @ inv_mu @ zeta`
    and `C = int [(curl u)^T (inv_mu @ zeta) v - u^T (xi @ inv_mu) (curl v)] dV`.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_arr = np.asarray(tets, dtype=np.int64)
    n_tets = int(tets_arr.shape[0])
    eps9 = _normalize_tensor9(eps_tensor, n_tets, "eps_tensor").reshape(n_tets, 3, 3)
    imu9 = _normalize_tensor9(inv_mu_tensor, n_tets, "inv_mu_tensor").reshape(n_tets, 3, 3)
    has_me = xi_tensor is not None or zeta_tensor is not None
    xi9 = (
        _normalize_tensor9(xi_tensor, n_tets, "xi_tensor").reshape(n_tets, 3, 3)
        if xi_tensor is not None
        else np.zeros((n_tets, 3, 3), dtype=np.complex128)
    )
    zeta9 = (
        _normalize_tensor9(zeta_tensor, n_tets, "zeta_tensor").reshape(n_tets, 3, 3)
        if zeta_tensor is not None
        else np.zeros((n_tets, 3, 3), dtype=np.complex128)
    )
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets_arr)
    bary, w_ref = tet_duffy_gauss_quadrature()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    k_vals: list[np.ndarray] = []
    m_vals: list[np.ndarray] = []
    c_vals: list[np.ndarray] = []
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f = ii.ravel()
    jj_f = jj.ravel()

    for e in range(n_tets):
        nodes = tets_arr[e]
        v = verts[nodes]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        n_q = int(w_ref.size)
        phi = np.zeros((20, n_q, 3), dtype=np.float64)
        curl_phi = np.zeros((20, n_q, 3), dtype=np.float64)

        for loc, (a, b) in enumerate(LOCAL_EDGES):
            sgn = elem_signs[e, loc]
            phi[loc] = sgn * (bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a])
            curl_phi[loc] = sgn * 2.0 * np.cross(grad_l[a], grad_l[b])
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            phi[6 + loc] = bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
        for f_loc, (a, b, c) in enumerate(LOCAL_FACES):
            trip = sorted((a, b, c), key=lambda idx_l: int(nodes[idx_l]))
            i0, i1, i2 = trip[0], trip[1], trip[2]
            l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            idx1 = 12 + 2 * f_loc
            phi[idx1] = l0 * (l1 * g2 - l2 * g1)
            curl_phi[idx1] = np.cross(g0, l1 * g2 - l2 * g1) + 2.0 * l0 * np.cross(g1, g2)
            phi[idx1 + 1] = l1 * (l2 * g0 - l0 * g2)
            curl_phi[idx1 + 1] = np.cross(g1, l2 * g0 - l0 * g2) + 2.0 * l1 * np.cross(g2, g0)

        wq = w_ref * vol
        imu_e = imu9[e]
        if has_me:
            q1_e = imu_e @ zeta9[e]
            q2_e = xi9[e] @ imu_e
            eps_eff_e = eps9[e] - (xi9[e] @ q1_e)
            Ce = np.einsum(
                "q,ab,iqa,jqb->ij", wq, q1_e, curl_phi, phi, optimize=True
            ) - np.einsum("q,ab,iqa,jqb->ij", wq, q2_e, phi, curl_phi, optimize=True)
        else:
            eps_eff_e = eps9[e]
            Ce = np.zeros((20, 20), dtype=np.complex128)
        Ke = np.einsum("q,ab,iqa,jqb->ij", wq, imu_e, curl_phi, curl_phi, optimize=True)
        Me = np.einsum("q,ab,iqa,jqb->ij", wq, eps_eff_e, phi, phi, optimize=True)
        gdofs = elem_dofs[e]
        rows.append(gdofs[ii_f])
        cols.append(gdofs[jj_f])
        k_vals.append(Ke.ravel())
        m_vals.append(Me.ravel())
        c_vals.append(Ce.ravel())

    r_all = np.concatenate(rows)
    c_all = np.concatenate(cols)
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
    return K, M, C, n_dofs


def assemble_nedelec_p2_full_tensor_csr(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    eps_tensor: np.ndarray,
    inv_mu_tensor: np.ndarray,
    xi_tensor: np.ndarray | None = None,
    zeta_tensor: np.ndarray | None = None,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, int]:
    """Assemble 9-scalar non-reciprocal / bianisotropic 3D p=2 `(K, M, C, n_dofs)` via Rust."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tets_arr = np.ascontiguousarray(tets, dtype=np.int64)
    n_tets = int(tets_arr.shape[0])
    eps9 = _normalize_tensor9(eps_tensor, n_tets, "eps_tensor")
    imu9 = _normalize_tensor9(inv_mu_tensor, n_tets, "inv_mu_tensor")
    xi9 = _normalize_tensor9(xi_tensor, n_tets, "xi_tensor") if xi_tensor is not None else None
    zeta9 = (
        _normalize_tensor9(zeta_tensor, n_tets, "zeta_tensor") if zeta_tensor is not None else None
    )

    if use_rust and n_tets > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_nedelec_p2_tet_full_tensor_csr", None)
            if rs_fn is not None:
                _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets_arr)
                out = rs_fn(
                    verts,
                    tets_arr,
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
                return K_rs, M_rs, C_rs, int(n_dofs)
        except ImportError:
            pass
    return assemble_nedelec_p2_full_tensor_reference(
        verts,
        tets_arr,
        eps_tensor=eps9,
        inv_mu_tensor=imu9,
        xi_tensor=xi9,
        zeta_tensor=zeta9,
    )


__all__ = [
    "LOCAL_FACES",
    "assemble_nedelec_p2_full_tensor_csr",
    "assemble_nedelec_p2_full_tensor_reference",
    "assemble_nedelec_p2_ref",
    "assemble_nedelec_p2_tet_aniso_reference",
    "extract_tet_p2_dofs",
    "tet_duffy_gauss_quadrature",
]
