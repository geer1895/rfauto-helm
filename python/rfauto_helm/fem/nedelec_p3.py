"""Opt-in hierarchical `p=3` Nedelec H(curl) tetrahedron with element static condensation.

Inspired by the NGSolve Schoberl-Zaglmayr hierarchical basis:
- Splits local 45-DOF Nedelec-I `p=3` space into:
  * 6 order-1 Whitney edge modes
  * 6 order-2 gradient edge modes (`grad(L_a L_b)`)
  * 6 order-3 gradient edge modes (`grad(L_a L_b (L_a - L_b))`)
  * 8 order-2 face modes (2 per face, matching existing `p=2` trace!)
  * 12 order-3 face modes (3 per face: 1 rotational + 2 gradient-like face bubbles)
  * 7 -> 6 linearly independent pure tetrahedron interior bubbles (`L_i L_j L_k grad L_l` family)
- Eliminates ALL interior bubble DOFs locally at the element level via exact Schur complement
  `A_cc = A_ee - A_ei A_ii^{-1} A_ie`, keeping global sparse matrix free of volume bubbles
  while delivering higher-order dispersion accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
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


@dataclass(slots=True)
class CondensedP3Operator:
    """Statically condensed global `p=3` H(curl) operator + bubble recovery caches."""

    A_condensed: sparse.csr_matrix
    n_skeleton_dofs: int
    n_interior_bubbles_eliminated: int
    elem_skel_dofs: np.ndarray
    bubble_inv: list[np.ndarray] | np.ndarray
    bubble_aie: list[np.ndarray] | np.ndarray
    backend: str = "python_ref"

    def recover_interior_bubbles(self, x_skeleton: np.ndarray) -> list[np.ndarray]:
        """Exact post-solve recovery `x_i = -A_ii^{-1} A_ie x_e` for each tetrahedron."""
        xs = np.asarray(x_skeleton, dtype=np.complex128).ravel()
        out: list[np.ndarray] = []
        for e in range(self.elem_skel_dofs.shape[0]):
            xe = xs[self.elem_skel_dofs[e]]
            out.append(-(self.bubble_inv[e] @ (self.bubble_aie[e] @ xe)))
        return out


def _eval_p3_basis_and_curl(
    bary: np.ndarray,
    grad_l: np.ndarray,
    nodes: np.ndarray,
    signs_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 38 skeleton + 6 pure-interior hierarchical `p=3` H(curl) basis functions."""
    n_q = int(bary.shape[0])
    n_skel = 38  # 6 (e1) + 6 (e2) + 6 (e3) + 8 (f2) + 12 (f3)
    n_bub = 6
    n_loc = n_skel + n_bub
    phi = np.zeros((n_loc, n_q, 3), dtype=np.float64)
    curl_p = np.zeros((n_loc, n_q, 3), dtype=np.float64)

    # 1. Edge modes (6 + 6 + 6 = 18)
    for loc, (a, b) in enumerate(LOCAL_EDGES):
        s = float(signs_edge[loc])
        la, lb = bary[:, a : a + 1], bary[:, b : b + 1]
        ga, gb = grad_l[a], grad_l[b]
        # Order-1 Whitney
        phi[loc] = s * (la * gb - lb * ga)
        curl_p[loc] = 2.0 * s * np.cross(ga, gb)
        # Order-2 gradient edge bubble: grad(L_i L_j)
        i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
        l0, l1 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1]
        g0, g1 = grad_l[i0], grad_l[i1]
        phi[6 + loc] = l0 * g1 + l1 * g0
        # Order-3 gradient edge bubble: grad(L_0 L_1 (L_0 - L_1))
        phi[12 + loc] = (2.0 * l0 * l1 - l1 * l1) * g0 + (l0 * l0 - 2.0 * l0 * l1) * g1

    # 2. Face modes (8 order-2 + 12 order-3 = 20)
    for fl, (a, b, c) in enumerate(LOCAL_FACES):
        i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nodes[k]))
        l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
        g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
        t1 = l1 * g2 - l2 * g1
        t2 = l2 * g0 - l0 * g2
        g12 = np.cross(g1, g2)
        g20 = np.cross(g2, g0)
        g01 = np.cross(g0, g1)

        # Order-2 face modes
        idx2 = 18 + 2 * fl
        phi[idx2] = l0 * t1
        curl_p[idx2] = np.cross(g0, t1) + 2.0 * l0 * g12
        phi[idx2 + 1] = l1 * t2
        curl_p[idx2 + 1] = np.cross(g1, t2) + 2.0 * l1 * g20

        # Order-3 face modes (1 gradient bubble + 2 scaled rotational)
        idx3 = 26 + 3 * fl
        phi[idx3] = (l1 * l2) * g0 + (l0 * l2) * g1 + (l0 * l1) * g2  # grad(L0 L1 L2)
        phi[idx3 + 1] = (l0 * l0) * t1
        curl_p[idx3 + 1] = 2.0 * l0 * np.cross(g0, t1) + 2.0 * (l0 * l0) * g12
        phi[idx3 + 2] = (l1 * l1) * t2
        curl_p[idx3 + 2] = 2.0 * l1 * np.cross(g1, t2) + 2.0 * (l1 * l1) * g20
        del g01

    # 3. 6 pure tetrahedron-interior bubbles (vanish tangentially on ALL 4 faces!)
    l0, l1, l2, l3 = bary[:, 0:1], bary[:, 1:2], bary[:, 2:3], bary[:, 3:4]
    g0, g1, g2, g3 = grad_l[0], grad_l[1], grad_l[2], grad_l[3]
    # 4 face-vanishing vector bubbles `s * g` (curl = grad(s) x g) + 2 pure interior bubbles
    bub_specs = [
        (l1 * l2 * l3, g0, l2 * l3 * g1 + l1 * l3 * g2 + l1 * l2 * g3),
        (l0 * l2 * l3, g1, l2 * l3 * g0 + l0 * l3 * g2 + l0 * l2 * g3),
        (l0 * l1 * l3, g2, l1 * l3 * g0 + l0 * l3 * g1 + l0 * l1 * g3),
        (l0 * l1 * l2, g3, l1 * l2 * g0 + l0 * l2 * g1 + l0 * l1 * g2),
    ]
    for bi, (scal, vec, gscal) in enumerate(bub_specs):
        phi[n_skel + bi] = scal * vec
        curl_p[n_skel + bi] = np.cross(gscal, vec)
    g_prod = (
        l1 * l2 * l3 * g0
        + l0 * l2 * l3 * g1
        + l0 * l1 * l3 * g2
        + l0 * l1 * l2 * g3
    )
    phi[n_skel + 4] = (l0 * l1 * l2 * l3) * (g0 - g1)
    curl_p[n_skel + 4] = np.cross(g_prod, g0 - g1)
    phi[n_skel + 5] = (l0 * l1 * l2 * l3) * (g1 - g2)
    curl_p[n_skel + 5] = np.cross(g_prod, g1 - g2)

    return phi, curl_p


def extract_tet_p3_skeleton_dofs(
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract global skeleton DOF map (`38` DOFs/tet; 6 interior bubbles condensed out)."""
    tets_a = np.asarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    edge_map: dict[tuple[int, int], int] = {}
    face_map: dict[tuple[int, int, int], int] = {}
    elem_edges = np.empty((n_t, 6), dtype=np.int64)
    elem_signs = np.empty((n_t, 6), dtype=np.float64)
    elem_faces = np.empty((n_t, 4), dtype=np.int64)

    for e in range(n_t):
        nd = tets_a[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u, v = int(nd[a]), int(nd[b])
            if u < v:
                key, sgn = (u, v), 1.0
            else:
                key, sgn = (v, u), -1.0
            eid = edge_map.get(key)
            if eid is None:
                eid = len(edge_map)
                edge_map[key] = eid
            elem_edges[e, loc] = eid
            elem_signs[e, loc] = sgn
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            fkey = (sf[0], sf[1], sf[2])
            fid = face_map.get(fkey)
            if fid is None:
                fid = len(face_map)
                face_map[fkey] = fid
            elem_faces[e, fl] = fid

    n_e = len(edge_map)
    n_f = len(face_map)
    n_skel_total = 3 * n_e + 5 * n_f
    elem_dofs = np.empty((n_t, 38), dtype=np.int64)
    elem_dofs[:, 0:6] = elem_edges
    elem_dofs[:, 6:12] = n_e + elem_edges
    elem_dofs[:, 12:18] = 2 * n_e + elem_edges
    for fl in range(4):
        base2 = 3 * n_e + 2 * elem_faces[:, fl]
        elem_dofs[:, 18 + 2 * fl] = base2
        elem_dofs[:, 18 + 2 * fl + 1] = base2 + 1
        base3 = 3 * n_e + 2 * n_f + 3 * elem_faces[:, fl]
        elem_dofs[:, 26 + 3 * fl] = base3
        elem_dofs[:, 26 + 3 * fl + 1] = base3 + 1
        elem_dofs[:, 26 + 3 * fl + 2] = base3 + 2

    edges_arr = np.asarray(list(edge_map.keys()), dtype=np.int64)
    faces_arr = np.asarray(list(face_map.keys()), dtype=np.int64)
    return edges_arr, faces_arr, elem_dofs, elem_signs, n_skel_total


def assemble_nedelec_p3_condensed_ref(
    vertices: np.ndarray,
    tets: np.ndarray,
    k0: float,
    *,
    eps_r: float | complex | np.ndarray = 1.0,
    inv_mu_r: float | complex | np.ndarray = 1.0,
) -> CondensedP3Operator:
    """Pure-Python FP64 golden reference for statically condensed 3D `p=3` H(curl) operator."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    _, _, elem_dofs, elem_signs, n_skel = extract_tet_p3_skeleton_dofs(tets_a)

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

    k0_sq = float(k0) ** 2
    ii, jj = np.meshgrid(np.arange(38), np.arange(38), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    bub_inv: list[np.ndarray] = []
    bub_aie: list[np.ndarray] = []

    for e in range(n_t):
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        phi, curl_p = _eval_p3_basis_and_curl(_KEAST_11_PTS, grad_l, nd, elem_signs[e])
        wq = _KEAST_11_WTS * vol
        K_loc = np.einsum("q,iqc,jqc->ij", wq, curl_p, curl_p, optimize=True)
        M_loc = np.einsum("q,iqc,jqc->ij", wq, phi, phi, optimize=True)
        A_loc = imu_v[e] * K_loc - (k0_sq * eps_v[e]) * M_loc

        A_ee = A_loc[:38, :38]
        A_ei = A_loc[:38, 38:]
        A_ie = A_loc[38:, :38]
        A_ii = A_loc[38:, 38:]
        # Exact element-level Schur complement eliminating 6 pure-interior bubbles
        try:
            A_ii_inv = np.linalg.inv(A_ii)
        except np.linalg.LinAlgError:
            A_ii_inv = np.linalg.pinv(A_ii, rcond=1e-12)
        A_cc = A_ee - (A_ei @ (A_ii_inv @ A_ie))
        bub_inv.append(A_ii_inv)
        bub_aie.append(A_ie)

        gd = elem_dofs[e]
        rows.append(gd[ii_f])
        cols.append(gd[jj_f])
        vals.append(A_cc.ravel())

    A_glob = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_skel, n_skel),
        dtype=np.complex128,
    )
    A_glob.sum_duplicates()
    return CondensedP3Operator(
        A_condensed=A_glob,
        n_skeleton_dofs=n_skel,
        n_interior_bubbles_eliminated=6 * n_t,
        elem_skel_dofs=elem_dofs,
        bubble_inv=bub_inv,
        bubble_aie=bub_aie,
        backend="python_ref",
    )


def assemble_nedelec_p3_condensed(
    vertices: np.ndarray,
    tets: np.ndarray,
    k0: float,
    *,
    eps_r: float | complex | np.ndarray = 1.0,
    inv_mu_r: float | complex | np.ndarray = 1.0,
    use_rust: bool = True,
) -> CondensedP3Operator:
    """Assemble statically condensed 3D `p=3` H(curl) operator `K - k0^2 M`.

    Delegates element quadrature and `6x6` interior-bubble Schur static condensation to
    GIL-free `rayon`-parallel Rust (`_helm_core.assemble_nedelec_p3_condensed_rs`) when
    available, matching `assemble_nedelec_p3_condensed_ref` to `<= 1e-12` (zero `.vdot(`).
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tets_a = np.ascontiguousarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    if use_rust and n_t > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_nedelec_p3_condensed_rs", None)
            if rs_fn is not None:
                _, _, elem_dofs, elem_signs, n_skel = extract_tet_p3_skeleton_dofs(tets_a)
                eps_v = (
                    np.full(n_t, eps_r, dtype=np.complex128)
                    if np.ndim(eps_r) == 0
                    else np.ascontiguousarray(eps_r, dtype=np.complex128).ravel()
                )
                imu_v = (
                    np.full(n_t, inv_mu_r, dtype=np.complex128)
                    if np.ndim(inv_mu_r) == 0
                    else np.ascontiguousarray(inv_mu_r, dtype=np.complex128).ravel()
                )
                res_rs = rs_fn(
                    verts,
                    tets_a,
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    np.ascontiguousarray(eps_v.real, dtype=np.float64),
                    np.ascontiguousarray(eps_v.imag, dtype=np.float64),
                    np.ascontiguousarray(imu_v.real, dtype=np.float64),
                    np.ascontiguousarray(imu_v.imag, dtype=np.float64),
                    float(k0),
                    int(n_skel),
                )
                A_glob = sparse.csr_matrix(
                    (
                        res_rs["val_re"] + 1j * res_rs["val_im"],
                        res_rs["indices"],
                        res_rs["indptr"],
                    ),
                    shape=(n_skel, n_skel),
                    dtype=np.complex128,
                )
                bub_inv = np.asarray(
                    res_rs["bubble_inv_re"] + 1j * res_rs["bubble_inv_im"],
                    dtype=np.complex128,
                )
                bub_aie = np.asarray(
                    res_rs["bubble_aie_re"] + 1j * res_rs["bubble_aie_im"],
                    dtype=np.complex128,
                )
                return CondensedP3Operator(
                    A_condensed=A_glob,
                    n_skeleton_dofs=n_skel,
                    n_interior_bubbles_eliminated=6 * n_t,
                    elem_skel_dofs=elem_dofs,
                    bubble_inv=bub_inv,
                    bubble_aie=bub_aie,
                    backend="rust_rayon",
                )
        except ImportError:
            pass

    return assemble_nedelec_p3_condensed_ref(
        verts, tets_a, k0, eps_r=eps_r, inv_mu_r=inv_mu_r
    )


__all__ = [
    "CondensedP3Operator",
    "assemble_nedelec_p3_condensed",
    "assemble_nedelec_p3_condensed_ref",
    "extract_tet_p3_skeleton_dofs",
]
