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


__all__ = [
    "LOCAL_FACES",
    "assemble_nedelec_p2_ref",
    "assemble_nedelec_p2_tet_aniso_reference",
    "extract_tet_p2_dofs",
    "tet_duffy_gauss_quadrature",
]
