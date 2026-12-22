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

    v_lookup: dict[tuple[int, int, int], int] = {}
    for idx in range(n_verts):
        v_lookup[_quant_key(verts[idx], inv_tol)] = idx

    v_mirror = np.empty(n_verts, dtype=np.int64)
    for idx in range(n_verts):
        mp = verts[idx].copy()
        mp[axis] = 2.0 * float(center) - mp[axis]
        tgt = v_lookup.get(_quant_key(mp, inv_tol))
        if tgt is None:
            return None
        v_mirror[idx] = tgt

    if edges is None or faces is None:
        edges_arr, faces_arr, _, _, _ = extract_tet_p2_dofs(tets)
    else:
        edges_arr = np.asarray(edges, dtype=np.int64)
        faces_arr = np.asarray(faces, dtype=np.int64)
    n_edges = int(edges_arr.shape[0])
    n_faces = int(faces_arr.shape[0])

    edge_lookup = {(int(edges_arr[i, 0]), int(edges_arr[i, 1])): i for i in range(n_edges)}
    face_lookup = {
        (int(faces_arr[i, 0]), int(faces_arr[i, 1]), int(faces_arr[i, 2])): i
        for i in range(n_faces)
    }

    free_arr = np.asarray(free_dofs, dtype=np.int64)
    n_field = int(free_arr.size)
    n_total_dofs = 2 * n_edges + 2 * n_faces
    g2f = np.full(n_total_dofs, -1, dtype=np.int64)
    g2f[free_arr] = np.arange(n_field, dtype=np.int64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for ei in range(n_edges):
        f0 = int(g2f[ei])
        fg = int(g2f[n_edges + ei])
        if f0 < 0 and fg < 0:
            continue
        u = int(v_mirror[int(edges_arr[ei, 0])])
        v = int(v_mirror[int(edges_arr[ei, 1])])
        if u < v:
            key_t = (u, v)
            sgn_e = 1.0
        else:
            key_t = (v, u)
            sgn_e = -1.0
        te = edge_lookup.get(key_t)
        if te is None:
            return None
        if f0 >= 0:
            tf0 = int(g2f[te])
            if tf0 < 0:
                return None
            # Column ei maps to row tf0 with sign sgn_e
            rows.append(tf0)
            cols.append(f0)
            vals.append(sgn_e)
        if fg >= 0:
            tfg = int(g2f[n_edges + te])
            if tfg < 0:
                return None
            # Order-2 gradient edge mode l_u grad(l_v) + l_v grad(l_u) is ALWAYS +1
            rows.append(tfg)
            cols.append(fg)
            vals.append(1.0)

    for fi in range(n_faces):
        g_src0 = 2 * n_edges + 2 * fi
        fs0 = int(g2f[g_src0])
        fs1 = int(g2f[g_src0 + 1])
        if fs0 < 0 and fs1 < 0:
            continue
        m_nodes = (
            int(v_mirror[int(faces_arr[fi, 0])]),
            int(v_mirror[int(faces_arr[fi, 1])]),
            int(v_mirror[int(faces_arr[fi, 2])]),
        )
        t_sorted = tuple(sorted(m_nodes))
        tf_id = face_lookup.get((t_sorted[0], t_sorted[1], t_sorted[2]))
        if tf_id is None:
            return None
        g_tgt0 = 2 * n_edges + 2 * tf_id
        ft0 = int(g2f[g_tgt0])
        ft1 = int(g2f[g_tgt0 + 1])
        if ft0 < 0 or ft1 < 0:
            return None
        pos_map = {t_sorted[0]: 0, t_sorted[1]: 1, t_sorted[2]: 2}
        perm = (pos_map[m_nodes[0]], pos_map[m_nodes[1]], pos_map[m_nodes[2]])
        t_mat = _FACE_PERM_TF[perm]
        src_pair = (fs0, fs1)
        tgt_pair = (ft0, ft1)
        for c_loc in range(2):
            if src_pair[c_loc] < 0:
                return None
            for r_loc in range(2):
                v_ij = float(t_mat[r_loc, c_loc])
                if v_ij != 0.0:
                    rows.append(tgt_pair[r_loc])
                    cols.append(src_pair[c_loc])
                    vals.append(v_ij)

    n_aug = n_field + max(0, int(n_ports))
    S_field = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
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
    for comp in components:
        c_csr = comp.tocsr()
        if c_csr.nnz == 0:
            continue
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


def build_general_parity_subspaces(
    components: Sequence[sparse.spmatrix],
    B_all: np.ndarray,
    C_all: np.ndarray,
    involutions: Sequence[sparse.csr_matrix],
    *,
    invariance_tol: float = 1e-10,
) -> list[ParitySubspace] | None:
    """Decompose `(components, B_all, C_all)` into `2^d` exact decoupled parity subspaces.

    Returns `None` if any involution fails algebraic invariance or commutativity.
    """
    d = len(involutions)
    if d == 0:
        return None
    n = int(components[0].shape[0])
    s_list = [s.tocsr() for s in involutions]
    for idx_i, s_i in enumerate(s_list):
        if s_i.shape != (n, n):
            return None
        if not verify_involution_invariance(s_i, components, tol=invariance_tol):
            return None
        for s_j in s_list[idx_i + 1 :]:
            if _csr_rel_diff_norm((s_i @ s_j).tocsr(), (s_j @ s_i).tocsr()) > 1e-11:
                return None

    # Build undirected adjacency of all involutions to partition DOFs into tiny orbits (size <= 16)
    adj = sparse.csr_matrix((n, n), dtype=np.float64)
    for s_m in s_list:
        adj = adj + np.abs(s_m) + np.abs(s_m.T)
    n_orbits, labels = connected_components(adj, directed=False)
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    splits = np.flatnonzero(np.diff(sorted_labels)) + 1
    orbits = np.split(order, splits)

    s_raw = [(s.indptr, s.indices, s.data) for s in s_list]
    parities = list(itertools.product((1, -1), repeat=d))
    n_par = len(parities)
    scale = 1.0 / float(n_par)

    q_rows: list[list[int]] = [[] for _ in range(n_par)]
    q_cols: list[list[int]] = [[] for _ in range(n_par)]
    q_vals: list[list[float]] = [[] for _ in range(n_par)]
    col_cnt = [0] * n_par

    # Cache SVD basis of oblique projectors keyed by exact local S_m pattern
    basis_cache: dict[tuple[bytes, ...], list[np.ndarray]] = {}

    for orb in orbits:
        k = int(orb.size)
        g2l = {int(g): loc for loc, g in enumerate(orb)}
        loc_s = [_extract_local_submatrix(ip, ix, dt, orb, g2l) for ip, ix, dt in s_raw]
        key = tuple(np.rint(m).astype(np.int8).tobytes() for m in loc_s)
        cached = basis_cache.get(key)
        if cached is None:
            # Generate all 2^d group elements S_g = prod_m S_m^{g_m}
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
                u_mat, sv, _ = np.linalg.svd(p_sig, full_matrices=False)
                keep = sv > 1e-6
                if np.any(keep):
                    cached.append(u_mat[:, keep])
                else:
                    cached.append(np.zeros((k, 0), dtype=np.float64))
            basis_cache[key] = cached

        for p_idx, blk in enumerate(cached):
            nc = int(blk.shape[1])
            if nc == 0:
                continue
            base_c = col_cnt[p_idx]
            rr, cc = np.nonzero(np.abs(blk) > 1e-15)
            q_rows[p_idx].extend(orb[rr].tolist())
            q_cols[p_idx].extend((base_c + cc).tolist())
            q_vals[p_idx].extend(blk[rr, cc].tolist())
            col_cnt[p_idx] = base_c + nc

    comps_csr = [c.tocsr() for c in components]
    subspaces: list[ParitySubspace] = []
    for p_idx, sigma in enumerate(parities):
        nr = col_cnt[p_idx]
        if nr == 0:
            continue
        Q_sig = sparse.csc_matrix(
            (q_vals[p_idx], (q_rows[p_idx], q_cols[p_idx])),
            shape=(n, nr),
            dtype=np.float64,
        )
        Q_t = Q_sig.T.tocsr()
        sub_comps = [(Q_t @ comp @ Q_sig).tocsr() for comp in comps_csr]
        B_sig = np.ascontiguousarray(Q_t @ B_all, dtype=np.complex128)
        C_sig = np.ascontiguousarray(Q_t @ C_all, dtype=np.complex128)
        subspaces.append(
            ParitySubspace(parity=sigma, Q=Q_sig, components=sub_comps, B=B_sig, C=C_sig)
        )
    return subspaces


__all__ = [
    "ParitySubspace",
    "build_general_parity_subspaces",
    "build_p2_mirror_involution",
    "detect_valid_p2_mirror_involutions",
    "verify_involution_invariance",
]
