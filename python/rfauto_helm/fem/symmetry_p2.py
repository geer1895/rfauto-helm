"""Exact algebraic 1/2/3-plane mirror symmetry folding for 3D hierarchical `p=2` Nedelec FEM.

Generalizes Iron Rule 7 to 20-DOF second-order Nedelec elements (`order-1 edges`,
`order-2 gradient edges`, and `2`-DOF `order-2` face modes) plus trailing bordered waveport
scalar DOFs. Every candidate involution `S_m` is verified algebraically:
1. Exact involution: `||S_m^2 - I||_F <= 1e-12` and mutual commutativity `S_a S_b == S_b S_a`.
2. Hard operator invariance across EVERY semi-affine component `A_q`:
   `||S_m^T A_q S_m - A_q||_F / max(||A_q||_F, 1e-30) <= tol` (default `1e-10`).
   This automatically rejects unstructured meshes, asymmetric materials, non-symmetric BCs,
   and non-reciprocal ferrites (`A != A^T`) with zero silent error.
3. Supports arbitrary asymmetric multi-port excitations via exact parity decomposition
   `c^T A^{-1} b = sum_sigma (Q_sigma^T c)^T (Q_sigma^T A Q_sigma)^{-1} (Q_sigma^T b)`.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs


def _face_basis_coeffs(i0: int, i1: int, i2: int) -> np.ndarray:
    """Return `(3, 2)` coefficients of `(f_1, f_2)` in `(l_0 l_1 g_2, l_1 l_2 g_0, l_0 l_2 g_1)`."""
    # Map unordered pair {a, b} -> gradient index k in {0, 1, 2} where {a, b, k} = {0, 1, 2}.
    # Basis: e_0 = l_0 l_1 g_2 (k=2), e_1 = l_1 l_2 g_0 (k=0), e_2 = l_0 l_2 g_1 (k=1).
    grad_to_e = {2: 0, 0: 1, 1: 2}
    mat = np.zeros((3, 2), dtype=np.float64)
    # f_1 = l_i0 * (l_i1 g_i2 - l_i2 g_i1)
    mat[grad_to_e[i2], 0] += 1.0
    mat[grad_to_e[i1], 0] -= 1.0
    # f_2 = l_i1 * (l_i2 g_i0 - l_i0 g_i2)
    mat[grad_to_e[i0], 1] += 1.0
    mat[grad_to_e[i2], 1] -= 1.0
    return mat


def _build_face_perm_transforms() -> dict[tuple[int, int, int], np.ndarray]:
    """Precompute exact `2x2` integer matrix `T_pi` for all 6 permutations of `(0, 1, 2)`."""
    base = _face_basis_coeffs(0, 1, 2)  # (3, 2)
    out: dict[tuple[int, int, int], np.ndarray] = {}
    for perm in itertools.permutations((0, 1, 2)):
        p3 = (perm[0], perm[1], perm[2])
        rhs = _face_basis_coeffs(p3[0], p3[1], p3[2])  # (3, 2)
        t_mat, _, _, _ = np.linalg.lstsq(base, rhs, rcond=None)
        t_int = np.rint(t_mat)
        if not np.allclose(base @ t_int, rhs, atol=1e-12):
            raise RuntimeError(f"Non-integer face transform for permutation {p3}")
        out[p3] = t_int
    return out


_FACE_PERM_TF: dict[tuple[int, int, int], np.ndarray] = _build_face_perm_transforms()


def _quant_key(pt: np.ndarray, inv_tol: float) -> tuple[int, int, int]:
    return (
        int(round(float(pt[0]) * inv_tol)),
        int(round(float(pt[1]) * inv_tol)),
        int(round(float(pt[2]) * inv_tol)),
    )


def build_p2_mirror_involution(
    vertices: np.ndarray,
    tets: np.ndarray,
    free_dofs: np.ndarray,
    axis: int,
    center: float,
    *,
    B_field: np.ndarray | None = None,
    n_ports: int = 0,
    edges: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    tol: float | None = None,
) -> sparse.csr_matrix | None:
    """Construct exact `p=2` mirror involution `S_m` on free (+ optional port) DOFs.

    Returns `None` cleanly if the mesh vertices, PEC mask, or waveport modes are not invariant
    under reflection across `coord[axis] == center`.
    """
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2; got {axis}")
    verts = np.asarray(vertices, dtype=np.float64)
    n_verts = int(verts.shape[0])
    if n_verts == 0:
        return None
    span = float(np.max(verts[:, axis]) - np.min(verts[:, axis]))
    # Scale tolerance cleanly to device span (avoids forcing 0.1 um on mm devices).
    eff_tol = float(tol) if tol is not None else max(1e-7 * max(span, 1e-6), 1e-12)
    inv_tol = 1.0 / eff_tol

    # Vectorized quantized vertex mirror lookup (< 1 ms on 60k+ DOFs)
    qv = np.rint(verts * inv_tol).astype(np.int64)
    mp_verts = verts.copy()
    mp_verts[:, axis] = 2.0 * float(center) - mp_verts[:, axis]
    qm = np.rint(mp_verts * inv_tol).astype(np.int64)

    ord_v = np.lexsort((qv[:, 2], qv[:, 1], qv[:, 0]))
    qv_sorted = np.ascontiguousarray(qv[ord_v])
    dt_v3 = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    qv_view = qv_sorted.view(dt_v3).ravel()
    qm_view = np.ascontiguousarray(qm).view(dt_v3).ravel()
    pos_v = np.searchsorted(qv_view, qm_view)
    if bool(np.any(pos_v >= n_verts)) or not np.array_equal(qv_sorted[pos_v], qm):
        return None
    v_mirror = ord_v[pos_v]

    if edges is None or faces is None:
        edges_arr, faces_arr, _, _, _ = extract_tet_p2_dofs(tets)
    else:
        edges_arr = np.asarray(edges, dtype=np.int64)
        faces_arr = np.asarray(faces, dtype=np.int64)
    n_edges = int(edges_arr.shape[0])
    n_faces = int(faces_arr.shape[0])

    free_arr = np.asarray(free_dofs, dtype=np.int64)
    n_field = int(free_arr.size)
    n_total_dofs = 2 * n_edges + 2 * n_faces
    g2f = np.full(n_total_dofs, -1, dtype=np.int64)
    g2f[free_arr] = np.arange(n_field, dtype=np.int64)

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    if n_edges > 0:
        f0_all = g2f[:n_edges]
        fg_all = g2f[n_edges : 2 * n_edges]
        act_e = np.flatnonzero((f0_all >= 0) | (fg_all >= 0))
        if act_e.size > 0:
            e_keys = (edges_arr[:, 0].astype(np.int64) << 32) | edges_arr[:, 1].astype(np.int64)
            e_ord = np.argsort(e_keys)
            e_sorted = e_keys[e_ord]

            u_m = v_mirror[edges_arr[act_e, 0]]
            v_m = v_mirror[edges_arr[act_e, 1]]
            sgn_e = np.where(u_m < v_m, 1.0, -1.0)
            lo_e = np.minimum(u_m, v_m)
            hi_e = np.maximum(u_m, v_m)
            mk_e = (lo_e.astype(np.int64) << 32) | hi_e.astype(np.int64)
            pos_e = np.searchsorted(e_sorted, mk_e)
            if bool(np.any(pos_e >= n_edges)) or not np.array_equal(e_sorted[pos_e], mk_e):
                return None
            te_act = e_ord[pos_e]

            m0 = f0_all[act_e] >= 0
            if bool(np.any(m0)):
                tf0 = f0_all[te_act[m0]]
                if bool(np.any(tf0 < 0)):
                    return None
                row_parts.append(tf0)
                col_parts.append(f0_all[act_e[m0]])
                val_parts.append(sgn_e[m0])

            mg = fg_all[act_e] >= 0
            if bool(np.any(mg)):
                tfg = fg_all[te_act[mg]]
                if bool(np.any(tfg < 0)):
                    return None
                row_parts.append(tfg)
                col_parts.append(fg_all[act_e[mg]])
                val_parts.append(np.ones(int(np.count_nonzero(mg)), dtype=np.float64))

    if n_faces > 0:
        fs0_all = g2f[2 * n_edges :: 2]
        fs1_all = g2f[2 * n_edges + 1 :: 2]
        act_f = np.flatnonzero((fs0_all >= 0) | (fs1_all >= 0))
        if act_f.size > 0:
            if bool(np.any(fs0_all[act_f] < 0)) or bool(np.any(fs1_all[act_f] < 0)):
                return None
            f_keys = (
                (faces_arr[:, 0].astype(np.int64) << 42)
                | (faces_arr[:, 1].astype(np.int64) << 21)
                | faces_arr[:, 2].astype(np.int64)
            )
            f_ord = np.argsort(f_keys)
            f_sorted = f_keys[f_ord]

            m_nodes = v_mirror[faces_arr[act_f]]
            t_sorted = np.sort(m_nodes, axis=1)
            mk_f = (
                (t_sorted[:, 0].astype(np.int64) << 42)
                | (t_sorted[:, 1].astype(np.int64) << 21)
                | t_sorted[:, 2].astype(np.int64)
            )
            pos_f = np.searchsorted(f_sorted, mk_f)
            if bool(np.any(pos_f >= n_faces)) or not np.array_equal(f_sorted[pos_f], mk_f):
                return None
            tf_act = f_ord[pos_f]
            ft0 = fs0_all[tf_act]
            ft1 = fs1_all[tf_act]
            if bool(np.any(ft0 < 0)) or bool(np.any(ft1 < 0)):
                return None

            p0 = (m_nodes[:, 0] > m_nodes[:, 1]).astype(np.int64) + (
                m_nodes[:, 0] > m_nodes[:, 2]
            ).astype(np.int64)
            p1 = (m_nodes[:, 1] > m_nodes[:, 0]).astype(np.int64) + (
                m_nodes[:, 1] > m_nodes[:, 2]
            ).astype(np.int64)
            p2 = 3 - p0 - p1
            perm_idx = p0 * 2 + (p1 > p2).astype(np.int64)
            tf_lut = np.stack(
                [
                    _FACE_PERM_TF[(0, 1, 2)],
                    _FACE_PERM_TF[(0, 2, 1)],
                    _FACE_PERM_TF[(1, 0, 2)],
                    _FACE_PERM_TF[(1, 2, 0)],
                    _FACE_PERM_TF[(2, 0, 1)],
                    _FACE_PERM_TF[(2, 1, 0)],
                ],
                axis=0,
            )  # (6, 2, 2)
            t_mats = tf_lut[perm_idx]  # (M_f, 2, 2)
            fs0_a = fs0_all[act_f]
            fs1_a = fs1_all[act_f]
            tgt_cols = (fs0_a, fs1_a)
            tgt_rows = (ft0, ft1)
            for r_loc in range(2):
                for c_loc in range(2):
                    vij = t_mats[:, r_loc, c_loc]
                    nz_m = vij != 0.0
                    if bool(np.any(nz_m)):
                        row_parts.append(tgt_rows[r_loc][nz_m])
                        col_parts.append(tgt_cols[c_loc][nz_m])
                        val_parts.append(vij[nz_m])

    n_aug = n_field + max(0, int(n_ports))
    rows_arr = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int64)
    cols_arr = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int64)
    vals_arr = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float64)
    S_field = sparse.csr_matrix(
        (vals_arr.astype(np.float64, copy=False), (rows_arr, cols_arr)),
        shape=(n_field, n_field),
    )

    if n_ports > 0:
        if B_field is None or B_field.shape != (n_field, n_ports):
            return None
        used_targets: set[int] = set()
        p_rows: list[int] = []
        p_cols: list[int] = []
        p_vals: list[float] = []
        for p in range(n_ports):
            bp = B_field[:, p]
            bn = float(np.linalg.norm(bp))
            if bn <= 1e-30:
                return None
            # Port RHS is a dual functional b_p[i] = int phi_i . g_p dS, so invariance
            # S_m^T P_g S_m == P_g requires S_field^T @ B_field[:, p] == +/- B_field[:, q].
            w = S_field.T @ bp
            matched: tuple[int, float] | None = None
            for q in range(n_ports):
                if q in used_targets:
                    continue
                bq = B_field[:, q]
                if float(np.linalg.norm(w - bq)) <= 1e-8 * bn:
                    matched = (q, 1.0)
                    break
                if float(np.linalg.norm(w + bq)) <= 1e-8 * bn:
                    matched = (q, -1.0)
                    break
            if matched is None:
                return None
            used_targets.add(matched[0])
            p_rows.append(n_field + matched[0])
            p_cols.append(n_field + p)
            p_vals.append(matched[1])
        coo_f = S_field.tocoo()
        all_r = np.concatenate([coo_f.row, np.asarray(p_rows, dtype=np.int32)])
        all_c = np.concatenate([coo_f.col, np.asarray(p_cols, dtype=np.int32)])
        all_v = np.concatenate([coo_f.data, np.asarray(p_vals, dtype=np.float64)])
        S_m = sparse.csr_matrix((all_v, (all_r, all_c)), shape=(n_aug, n_aug))
    else:
        S_m = S_field

    S_m.sum_duplicates()
    return S_m


def _csr_rel_diff_norm(A: sparse.spmatrix, B: sparse.spmatrix) -> float:
    diff = (A - B).tocsr()
    if diff.nnz == 0:
        return 0.0
    dn = float(np.linalg.norm(diff.data))
    bn = float(np.linalg.norm(B.data)) if B.nnz > 0 else 0.0
    return dn / max(bn, 1e-30)


def _as_real_csr_if_possible(mat: sparse.spmatrix) -> sparse.csr_matrix:
    """Return a zero-imaginary `float64` CSR view/copy when `mat` has no imaginary part."""
    c_csr = mat.tocsr()
    if c_csr.nnz == 0:
        return sparse.csr_matrix(c_csr.shape, dtype=np.float64)
    if np.iscomplexobj(c_csr.data) and not bool(np.any(np.asarray(c_csr.data).imag != 0.0)):
        return sparse.csr_matrix(
            (np.ascontiguousarray(c_csr.data.real, dtype=np.float64), c_csr.indices, c_csr.indptr),
            shape=c_csr.shape,
        )
    return c_csr


def verify_involution_invariance(
    S_m: sparse.csr_matrix,
    components: Sequence[sparse.spmatrix],
    *,
    tol: float = 1e-10,
) -> bool:
    """Hard algebraic gate verifying `S_m^2 == I` and `S_m^T A_q S_m == A_q` for all `A_q`."""
    n = int(S_m.shape[0])
    s2 = (S_m @ S_m).tocsr()
    eye = sparse.eye(n, format="csr", dtype=np.float64)
    if _csr_rel_diff_norm(s2, eye) > 1e-11:
        return False
    S_t = S_m.T.tocsr()
    is_orth_sym = _csr_rel_diff_norm(S_t, S_m) <= 1e-11
    for comp in components:
        c_csr = _as_real_csr_if_possible(comp)
        if c_csr.nnz == 0:
            continue
        if is_orth_sym:
            # Since S_m^T == S_m and S_m^2 == I, ||S_m^T A S_m - A||_F == ||S_m A - A S_m||_F
            if _csr_rel_diff_norm((S_m @ c_csr).tocsr(), (c_csr @ S_m).tocsr()) > tol:
                return False
        else:
            transformed = (S_t @ c_csr @ S_m).tocsr()
            if _csr_rel_diff_norm(transformed, c_csr) > tol:
                return False
    return True


def detect_valid_p2_mirror_involutions(
    vertices: np.ndarray,
    tets: np.ndarray,
    free_dofs: np.ndarray,
    components: Sequence[sparse.spmatrix],
    *,
    B_field: np.ndarray | None = None,
    n_ports: int = 0,
    edges: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    tol: float = 1e-10,
    axes: Sequence[int] = (0, 1, 2),
) -> list[sparse.csr_matrix]:
    """Detect all mutually commuting, algebraically verified orthogonal mirror planes."""
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.size == 0 or not components:
        return []
    if edges is None or faces is None:
        edges_arr, faces_arr, _, _, _ = extract_tet_p2_dofs(tets)
    else:
        edges_arr, faces_arr = edges, faces

    valid: list[sparse.csr_matrix] = []
    for ax in axes:
        center = 0.5 * (float(np.min(verts[:, ax])) + float(np.max(verts[:, ax])))
        cand = build_p2_mirror_involution(
            verts,
            tets,
            free_dofs,
            ax,
            center,
            B_field=B_field,
            n_ports=n_ports,
            edges=edges_arr,
            faces=faces_arr,
        )
        if cand is None:
            continue
        if not verify_involution_invariance(cand, components, tol=tol):
            continue
        # Verify mutual commutativity with already accepted involutions
        if all(_csr_rel_diff_norm((cand @ s).tocsr(), (s @ cand).tocsr()) <= 1e-11 for s in valid):
            valid.append(cand)
    return valid


@dataclass(slots=True)
class ParitySubspace:
    """One decoupled complex-symmetric parity sector `(Q_sigma, A_q_sigma, b_sigma, c_sigma)`."""

    parity: tuple[int, ...]
    Q: sparse.csc_matrix
    components: list[sparse.csr_matrix]
    B: np.ndarray
    C: np.ndarray

    @property
    def n_red(self) -> int:
        return int(self.Q.shape[1])


def _extract_local_submatrix(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    orbit: np.ndarray,
    g2l: dict[int, int],
) -> np.ndarray:
    k = int(orbit.size)
    loc = np.zeros((k, k), dtype=np.float64)
    for r_loc, g_row in enumerate(orbit):
        s, e = int(indptr[g_row]), int(indptr[g_row + 1])
        for p in range(s, e):
            c_loc = g2l.get(int(indices[p]))
            if c_loc is not None:
                loc[r_loc, c_loc] = data[p]
    return loc


def _projector_basis_mgs2(p_sig: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Deterministic 2-pass MGS orthonormal basis for a real symmetric orthogonal projector."""
    k = int(p_sig.shape[0])
    basis: list[np.ndarray] = []
    for j in range(k):
        v = np.array(p_sig[:, j], dtype=np.float64, copy=True)
        if float(np.linalg.norm(v)) <= tol:
            continue
        for _ in range(2):
            for q in basis:
                v -= float(np.dot(q, v)) * q
        nrm = float(np.linalg.norm(v))
        if nrm <= tol:
            continue
        v /= nrm
        nz = np.flatnonzero(np.abs(v) > 1e-12)
        if nz.size > 0 and v[int(nz[0])] < 0.0:
            v = -v
        basis.append(v)
    if not basis:
        return np.zeros((k, 0), dtype=np.float64)
    q_mat = np.column_stack(basis)
    gram_err = float(np.max(np.abs(q_mat.T @ q_mat - np.eye(q_mat.shape[1]))))
    if gram_err > 1e-10:
        raise ValueError(f"symmetry_p2 MGS2 basis lost orthonormality: max_err={gram_err:.3e}")
    return q_mat


def build_general_parity_subspaces(
    components: Sequence[sparse.spmatrix],
    B_all: np.ndarray,
    C_all: np.ndarray,
    involutions: Sequence[sparse.csr_matrix],
    *,
    invariance_tol: float = 1e-10,
    skip_unexcited: bool = False,
    excited_cols: Sequence[int] | None = None,
    already_verified: bool = False,
) -> list[ParitySubspace] | None:
    """Decompose `(components, B_all, C_all)` into `2^d` exact decoupled parity subspaces.

    Returns `None` if any involution fails algebraic invariance or commutativity.
    When `skip_unexcited=True`, parity sectors whose projected excitation `Q_sigma^T B` or
    observation `Q_sigma^T C` vanishes skip the `Q_sigma^T A_q Q_sigma` triple sparse products.
    """
    d = len(involutions)
    if d == 0:
        return None
    n = int(components[0].shape[0])
    s_list = [s.tocsr() for s in involutions]
    for idx_i, s_i in enumerate(s_list):
        if s_i.shape != (n, n):
            return None
        if not already_verified:
            if not verify_involution_invariance(s_i, components, tol=invariance_tol):
                return None
            for s_j in s_list[idx_i + 1 :]:
                if _csr_rel_diff_norm((s_i @ s_j).tocsr(), (s_j @ s_i).tocsr()) > 1e-11:
                    return None

    parities = list(itertools.product((1, -1), repeat=d))
    n_par = len(parities)
    scale = 1.0 / float(n_par)

    q_rows_parts: list[list[np.ndarray]] = [[] for _ in range(n_par)]
    q_cols_parts: list[list[np.ndarray]] = [[] for _ in range(n_par)]
    q_vals_parts: list[list[np.ndarray]] = [[] for _ in range(n_par)]
    col_cnt = [0] * n_par

    # Fast vectorized path for d == 1 monomial (1-entry row & column) DOFs (>60% of p=2 DOFs)
    handled_mask = np.zeros(n, dtype=bool)
    if d == 1:
        s0 = s_list[0]
        s0_t = s0.T.tocsr()
        row_nnz = np.diff(s0.indptr)
        col_nnz = np.diff(s0_t.indptr)
        mono = (row_nnz == 1) & (col_nnz == 1)
        if bool(np.any(mono)):
            mono_idx = np.flatnonzero(mono)
            ptr_m = s0.indptr[mono_idx]
            partner = s0.indices[ptr_m]
            val_m = s0.data[ptr_m]
            # Verify partner is also monomial so the 1- or 2-DOF orbit is closed
            closed = mono[partner]
            mono_idx = mono_idx[closed]
            partner = partner[closed]
            val_m = val_m[closed]
            handled_mask[mono_idx] = True

            fixed_p = mono_idx[ (partner == mono_idx) & (val_m > 0.0) ]
            fixed_n = mono_idx[ (partner == mono_idx) & (val_m < 0.0) ]
            pair_m = mono_idx < partner
            i_pair = mono_idx[pair_m]
            j_pair = partner[pair_m]
            sgn_pair = np.where(val_m[pair_m] >= 0.0, 1.0, -1.0)
            inv_sq2 = float(1.0 / np.sqrt(2.0))

            # Parity 0: (+1,) even sector
            if fixed_p.size > 0:
                c0 = col_cnt[0]
                q_rows_parts[0].append(fixed_p.astype(np.int64))
                q_cols_parts[0].append(np.arange(c0, c0 + fixed_p.size, dtype=np.int64))
                q_vals_parts[0].append(np.ones(fixed_p.size, dtype=np.float64))
                col_cnt[0] += int(fixed_p.size)
            if i_pair.size > 0:
                c0 = col_cnt[0]
                cols_p = np.arange(c0, c0 + i_pair.size, dtype=np.int64)
                q_rows_parts[0].append(np.concatenate([i_pair, j_pair]).astype(np.int64))
                q_cols_parts[0].append(np.concatenate([cols_p, cols_p]))
                q_vals_parts[0].append(
                    np.concatenate(
                        [np.full(i_pair.size, inv_sq2, dtype=np.float64), inv_sq2 * sgn_pair]
                    )
                )
                col_cnt[0] += int(i_pair.size)

            # Parity 1: (-1,) odd sector
            if fixed_n.size > 0:
                c1 = col_cnt[1]
                q_rows_parts[1].append(fixed_n.astype(np.int64))
                q_cols_parts[1].append(np.arange(c1, c1 + fixed_n.size, dtype=np.int64))
                q_vals_parts[1].append(np.ones(fixed_n.size, dtype=np.float64))
                col_cnt[1] += int(fixed_n.size)
            if i_pair.size > 0:
                c1 = col_cnt[1]
                cols_p = np.arange(c1, c1 + i_pair.size, dtype=np.int64)
                q_rows_parts[1].append(np.concatenate([i_pair, j_pair]).astype(np.int64))
                q_cols_parts[1].append(np.concatenate([cols_p, cols_p]))
                q_vals_parts[1].append(
                    np.concatenate(
                        [np.full(i_pair.size, inv_sq2, dtype=np.float64), -inv_sq2 * sgn_pair]
                    )
                )
                col_cnt[1] += int(i_pair.size)

    rem_dofs = np.flatnonzero(~handled_mask)
    if rem_dofs.size > 0:
        # Partition remaining (coupled face or multi-plane) DOFs into small orbits (size <= 16)
        adj_full = sparse.csr_matrix((n, n), dtype=np.float64)
        for s_m in s_list:
            adj_full = adj_full + np.abs(s_m) + np.abs(s_m.T)
        adj_rem = adj_full[rem_dofs, :][:, rem_dofs].tocsr()
        _, labels_rem = connected_components(adj_rem, directed=False)
        order_r = np.argsort(labels_rem, kind="mergesort")
        sorted_labels = labels_rem[order_r]
        splits = np.flatnonzero(np.diff(sorted_labels)) + 1
        orbits = [rem_dofs[sub] for sub in np.split(order_r, splits)]

        s_raw = [(s.indptr, s.indices, s.data) for s in s_list]
        basis_cache: dict[tuple[bytes, ...], list[np.ndarray]] = {}
        rem_rows: list[list[int]] = [[] for _ in range(n_par)]
        rem_cols: list[list[int]] = [[] for _ in range(n_par)]
        rem_vals: list[list[float]] = [[] for _ in range(n_par)]

        for orb in orbits:
            k = int(orb.size)
            g2l = {int(g): loc for loc, g in enumerate(orb)}
            loc_s = [_extract_local_submatrix(ip, ix, dt, orb, g2l) for ip, ix, dt in s_raw]
            key = tuple(np.rint(m).astype(np.int8).tobytes() for m in loc_s)
            cached = basis_cache.get(key)
            if cached is None:
                group_mats: list[tuple[tuple[int, ...], np.ndarray]] = []
                for bits in itertools.product((0, 1), repeat=d):
                    mat_g = np.eye(k, dtype=np.float64)
                    for m_idx, bit in enumerate(bits):
                        if bit:
                            mat_g = mat_g @ loc_s[m_idx]
                    group_mats.append((bits, mat_g))
                cached = []
                for sigma in parities:
                    p_sig = np.zeros((k, k), dtype=np.float64)
                    for bits, mat_g in group_mats:
                        chi = 1.0
                        for m_idx, bit in enumerate(bits):
                            if bit:
                                chi *= float(sigma[m_idx])
                        p_sig += chi * mat_g
                    p_sig *= scale
                    cached.append(_projector_basis_mgs2(p_sig, tol=1e-6))
                basis_cache[key] = cached

            for p_idx, blk in enumerate(cached):
                nc = int(blk.shape[1])
                if nc == 0:
                    continue
                base_c = col_cnt[p_idx]
                rr, cc = np.nonzero(np.abs(blk) > 1e-15)
                rem_rows[p_idx].extend(orb[rr].tolist())
                rem_cols[p_idx].extend((base_c + cc).tolist())
                rem_vals[p_idx].extend(blk[rr, cc].tolist())
                col_cnt[p_idx] = base_c + nc

        for p_idx in range(n_par):
            if rem_rows[p_idx]:
                q_rows_parts[p_idx].append(np.asarray(rem_rows[p_idx], dtype=np.int64))
                q_cols_parts[p_idx].append(np.asarray(rem_cols[p_idx], dtype=np.int64))
                q_vals_parts[p_idx].append(np.asarray(rem_vals[p_idx], dtype=np.float64))

    exc_idx = list(excited_cols) if excited_cols is not None else list(range(B_all.shape[1]))
    b_scale = max(float(np.max(np.abs(B_all[:, exc_idx]))), 1e-30) if exc_idx else 1.0
    c_scale = max(float(np.max(np.abs(C_all))), 1e-30)
    comps_csr = [_as_real_csr_if_possible(c) for c in components]
    subspaces: list[ParitySubspace] = []
    for p_idx, sigma in enumerate(parities):
        nr = col_cnt[p_idx]
        if nr == 0:
            continue
        qr = np.concatenate(q_rows_parts[p_idx])
        qc = np.concatenate(q_cols_parts[p_idx])
        qv_arr = np.concatenate(q_vals_parts[p_idx])
        Q_sig = sparse.csc_matrix((qv_arr, (qr, qc)), shape=(n, nr), dtype=np.float64)
        Q_t = Q_sig.T.tocsr()
        B_sig = np.ascontiguousarray(Q_t @ B_all, dtype=np.complex128)
        C_sig = np.ascontiguousarray(Q_t @ C_all, dtype=np.complex128)
        if skip_unexcited and (
            float(np.max(np.abs(B_sig[:, exc_idx]))) <= 1e-11 * b_scale
            or float(np.max(np.abs(C_sig))) <= 1e-11 * c_scale
        ):
            sub_comps: list[sparse.csr_matrix] = []
            Q_keep = sparse.csc_matrix((n, nr), dtype=np.float64)
        else:
            sub_comps = [(Q_t @ comp @ Q_sig).tocsr() for comp in comps_csr]
            Q_keep = Q_sig
        subspaces.append(
            ParitySubspace(parity=sigma, Q=Q_keep, components=sub_comps, B=B_sig, C=C_sig)
        )
    return subspaces


__all__ = [
    "ParitySubspace",
    "build_general_parity_subspaces",
    "build_p2_mirror_involution",
    "detect_valid_p2_mirror_involutions",
    "verify_involution_invariance",
]
