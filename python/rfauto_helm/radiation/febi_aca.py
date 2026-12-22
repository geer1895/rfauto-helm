"""ACA Block Low-Rank 3D FE-BI Exterior Radiation Operator (`rfauto-helm v1.1.0`).

Accelerates the dense O(N^2) free-space EFIE boundary-integral radiation operator
(`febi_3d.assemble_febi_radiation_operator`) via:
1. Spatial octree / AABB geometric clustering of closed radiation/Huygens surface triangles;
2. Strong/standard geometric admissibility `min(diam_X, diam_Y) <= eta * dist(X, Y)`;
3. On-demand partial-pivoting Adaptive Cross Approximation (ACA, `tol <= 1e-6`) with optional
   QR-SVD recompression (never instantiates the full dense `N x N` matrix);
4. Exact complex-symmetric upper-block storage (`Z_bi^T == Z_bi`, Iron Rule 1: strictly
   non-conjugate transpose `.T`, NEVER `.conj().T`!), halving both memory and build time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM


@dataclass(slots=True)
class _OctreeNode:
    node_id: int
    indices: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    diam: float
    children: tuple[_OctreeNode, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass(slots=True)
class _DenseBlock:
    rows: np.ndarray
    cols: np.ndarray
    data: np.ndarray
    is_diag: bool


@dataclass(slots=True)
class _LowRankBlock:
    rows: np.ndarray
    cols: np.ndarray
    U: np.ndarray  # (m, r)
    V: np.ndarray  # (r, n) such that B ~ U @ V (non-conjugate!)
    is_diag: bool


@dataclass(slots=True, frozen=True)
class FEBIACACompressionStats:
    """Memory compression and block-structure ledger for `FEBIACAOperator`."""

    n_tris: int
    dense_entries: int
    stored_entries: int
    compression_ratio: float
    memory_savings_pct: float
    n_dense_blocks: int
    n_low_rank_blocks: int
    max_rank: int
    mean_rank: float
    tol: float
    eta: float
    leaf_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_octree(
    centers: np.ndarray,
    indices: np.ndarray,
    *,
    leaf_size: int,
    counter: list[int],
) -> _OctreeNode:
    pts = centers[indices]
    bmin = np.min(pts, axis=0)
    bmax = np.max(pts, axis=0)
    diam = float(np.linalg.norm(bmax - bmin))
    nid = counter[0]
    counter[0] += 1

    if indices.size <= leaf_size or diam <= 1e-15:
        return _OctreeNode(nid, indices, bmin, bmax, diam, ())

    # Adaptive spatial AABB/octree partitioning: split along the widest AABB axis at the
    # geometric midpoint (falling back to median if unbalanced) when the cluster is elongated,
    # or into spatial octants when roughly cubic and large enough (> 4 * leaf_size) so leaves
    # stay well-proportioned and parent clusters maximize admissible low-rank block sizes.
    ext = bmax - bmin
    max_ext = float(np.max(ext))
    groups: list[np.ndarray] = []
    if indices.size >= 4 * leaf_size and float(np.min(ext)) > 0.35 * max_ext:
        mid = 0.5 * (bmin + bmax)
        bits = (
            (pts[:, 0] >= mid[0]).astype(np.int8)
            | ((pts[:, 1] >= mid[1]).astype(np.int8) << 1)
            | ((pts[:, 2] >= mid[2]).astype(np.int8) << 2)
        )
        for code in range(8):
            sel = indices[bits == code]
            if sel.size > 0:
                groups.append(sel)

    if len(groups) <= 1:
        axis = int(np.argmax(ext))
        mid_a = 0.5 * (bmin[axis] + bmax[axis])
        left = indices[pts[:, axis] < mid_a]
        right = indices[pts[:, axis] >= mid_a]
        if left.size == 0 or right.size == 0:
            order = np.argsort(pts[:, axis], kind="mergesort")
            half = indices.size // 2
            if half == 0 or half == indices.size:
                return _OctreeNode(nid, indices, bmin, bmax, diam, ())
            groups = [indices[order[:half]], indices[order[half:]]]
        else:
            groups = [left, right]

    children = tuple(
        _build_octree(centers, g, leaf_size=leaf_size, counter=counter) for g in groups
    )
    return _OctreeNode(nid, indices, bmin, bmax, diam, children)


def _aabb_distance(a: _OctreeNode, b: _OctreeNode) -> float:
    gap = np.maximum(0.0, np.maximum(a.bbox_min - b.bbox_max, b.bbox_min - a.bbox_max))
    return float(np.linalg.norm(gap))


def _eval_efie_block(
    centers: np.ndarray,
    areas: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    k0: float,
    scale: complex,
    same_block: bool,
) -> np.ndarray:
    """Evaluate exact EFIE submatrix `(len(rows), len(cols))` matching `febi_3d.py`."""
    c_r = centers[rows]
    c_c = centers[cols]
    diff = c_r[:, None, :] - c_c[None, :, :]
    dist = np.linalg.norm(diff, axis=2)

    with np.errstate(divide="ignore", invalid="ignore"):
        g_mat = np.exp(-1j * k0 * dist) / (4.0 * np.pi * dist)

    if same_block:
        a_r = areas[rows]
        a_eq = np.sqrt(np.maximum(a_r, 1e-30) / np.pi)
        if abs(k0) > 1e-12:
            g_self = (1.0 - np.exp(-1j * k0 * a_eq)) / (2j * k0 * np.maximum(a_r, 1e-30))
        else:
            g_self = (0.5 * a_eq / np.maximum(a_r, 1e-30)).astype(np.complex128)
        np.fill_diagonal(g_mat, g_self)
    else:
        # Handle any shared index defensively if blocks overlap (should never happen for disjoint)
        zero_m = dist <= 1e-30
        if bool(np.any(zero_m)):
            ri, ci = np.nonzero(zero_m)
            a_hit = areas[rows[ri]]
            a_eq = np.sqrt(np.maximum(a_hit, 1e-30) / np.pi)
            if abs(k0) > 1e-12:
                g_mat[ri, ci] = (1.0 - np.exp(-1j * k0 * a_eq)) / (
                    2j * k0 * np.maximum(a_hit, 1e-30)
                )
            else:
                g_mat[ri, ci] = 0.5 * a_eq / np.maximum(a_hit, 1e-30)

    Z_blk = scale * (areas[rows, None] * g_mat * areas[None, cols])
    if same_block:
        Z_blk = 0.5 * (Z_blk + Z_blk.T)
    return np.asarray(Z_blk, dtype=np.complex128)


def _aca_partial_pivot(
    centers: np.ndarray,
    areas: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    k0: float,
    scale: complex,
    *,
    tol: float,
    recompress: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Partial-pivoting ACA returning `(U, V)` with `B ~ U @ V`, or `None` if dense is smaller."""
    m = int(rows.size)
    n = int(cols.size)
    max_r = min(m, n)
    if max_r == 0:
        return np.zeros((m, 0), dtype=np.complex128), np.zeros((0, n), dtype=np.complex128)

    c_r = centers[rows]
    c_c = centers[cols]
    a_r = areas[rows]
    a_c = areas[cols]

    def eval_row(i_loc: int) -> np.ndarray:
        dist = np.linalg.norm(c_r[i_loc] - c_c, axis=1)
        g = np.exp(-1j * k0 * dist) / (4.0 * np.pi * dist)
        return np.asarray(scale * a_r[i_loc] * a_c * g, dtype=np.complex128)

    def eval_col(j_loc: int) -> np.ndarray:
        dist = np.linalg.norm(c_r - c_c[j_loc], axis=1)
        g = np.exp(-1j * k0 * dist) / (4.0 * np.pi * dist)
        return np.asarray(scale * a_r * a_c[j_loc] * g, dtype=np.complex128)

    U_cols: list[np.ndarray] = []
    V_rows: list[np.ndarray] = []
    used_rows = np.zeros(m, dtype=bool)
    used_cols = np.zeros(n, dtype=bool)

    norm_sq = 0.0
    i_cur = 0
    # Allow slight ACA oversampling before QR-SVD recompression trims back to true numerical rank
    rank_breakeven = (m * n) // max(m + n, 1)
    aca_cap = min(max_r, max(rank_breakeven + 6, int(1.5 * rank_breakeven) + 2))
    aca_tol = float(tol) * 0.5

    for _ in range(aca_cap):
        # Find an unused row with nonzero residual
        r_vec: np.ndarray | None = None
        j_piv = -1
        for _attempt in range(m):
            if used_rows[i_cur]:
                rem = np.flatnonzero(~used_rows)
                if rem.size == 0:
                    break
                i_cur = int(rem[0])
            used_rows[i_cur] = True
            row_val = eval_row(i_cur)
            for u_p, v_p in zip(U_cols, V_rows, strict=True):
                row_val -= u_p[i_cur] * v_p
            # Mask already-used columns when selecting pivot
            abs_r = np.abs(row_val)
            abs_r[used_cols] = -1.0
            j_cand = int(np.argmax(abs_r))
            if abs_r[j_cand] > 1e-16 * max(np.sqrt(norm_sq), 1e-30):
                r_vec = row_val
                j_piv = j_cand
                break
            rem = np.flatnonzero(~used_rows)
            if rem.size == 0:
                break
            i_cur = int(rem[0])

        if r_vec is None or j_piv < 0:
            break

        used_cols[j_piv] = True
        v_k = r_vec / r_vec[j_piv]

        col_val = eval_col(j_piv)
        for u_p, v_p in zip(U_cols, V_rows, strict=True):
            col_val -= v_p[j_piv] * u_p
        u_k = col_val

        nu = float(np.linalg.norm(u_k))
        nv = float(np.linalg.norm(v_k))
        step_norm = nu * nv

        cross = 0.0
        for u_p, v_p in zip(U_cols, V_rows, strict=True):
            # Euclidean Frobenius inner product for norm tracking
            cross += float(np.real(np.sum(np.conj(u_p) * u_k) * np.sum(np.conj(v_p) * v_k)))
        norm_sq = max(norm_sq + step_norm * step_norm + 2.0 * cross, 0.0)

        U_cols.append(u_k)
        V_rows.append(v_k)

        if len(U_cols) >= 1 and step_norm <= aca_tol * np.sqrt(max(norm_sq, 1e-60)):
            break

        # Choose next pivot row maximizing |u_k| among unused rows
        abs_u = np.abs(u_k)
        abs_u[used_rows] = -1.0
        next_i = int(np.argmax(abs_u))
        if abs_u[next_i] < 0.0:
            break
        i_cur = next_i

    if not U_cols:
        return np.zeros((m, 0), dtype=np.complex128), np.zeros((0, n), dtype=np.complex128)

    U_mat = np.column_stack(U_cols)  # (m, k)
    V_mat = np.vstack(V_rows)  # (k, n)

    if recompress and U_mat.shape[1] > 1:
        q_u, r_u = np.linalg.qr(U_mat, mode="reduced")
        q_v, r_v = np.linalg.qr(V_mat.T, mode="reduced")
        # U @ V = q_u @ (r_u @ r_v.T) @ q_v.T  (non-conjugate!)
        core = r_u @ r_v.T
        w_s, sig, vh_s = np.linalg.svd(core, full_matrices=False)
        sig_norm = float(np.linalg.norm(sig))
        if sig_norm > 0.0:
            # Keep smallest rank r whose Frobenius tail <= tol * ||sig||_2
            tail_sq = np.cumsum(sig[::-1] ** 2)[::-1]
            keep = 1
            for r_try in range(1, sig.size + 1):
                tail = float(np.sqrt(tail_sq[r_try])) if r_try < sig.size else 0.0
                if tail <= float(tol) * sig_norm:
                    keep = r_try
                    break
                keep = r_try
            U_mat = (q_u @ w_s[:, :keep]) * sig[np.newaxis, :keep]
            V_mat = vh_s[:keep, :] @ q_v.T

    if U_mat.shape[1] * (m + n) >= m * n:
        return None
    return np.ascontiguousarray(U_mat, dtype=np.complex128), np.ascontiguousarray(
        V_mat, dtype=np.complex128
    )


class FEBIACAOperator:
    """Block low-rank H-matrix FE-BI exterior radiation operator with exact complex symmetry."""

    def __init__(
        self,
        vertices: np.ndarray,
        tris: np.ndarray,
        k0: float,
        *,
        tol: float = 1e-6,
        eta: float = 0.8,
        leaf_size: int = 24,
        recompress: bool = True,
    ) -> None:
        if tol <= 0.0:
            raise ValueError(f"ACA tolerance tol must be > 0, got {tol}")
        if eta <= 0.0:
            raise ValueError(f"Admissibility parameter eta must be > 0, got {eta}")

        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        tris_a = np.ascontiguousarray(tris, dtype=np.int64)
        self.n_tris = int(tris_a.shape[0])
        self.k0 = float(k0)
        self.tol = float(tol)
        self.eta = float(eta)
        self.leaf_size = max(4, int(leaf_size))

        self.centers = verts[tris_a].mean(axis=1)
        e1 = verts[tris_a[:, 1]] - verts[tris_a[:, 0]]
        e2 = verts[tris_a[:, 2]] - verts[tris_a[:, 0]]
        self.areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        self._scale = complex(1j * self.k0 * ETA0_OHM)

        self._dense_blocks: list[_DenseBlock] = []
        self._low_rank_blocks: list[_LowRankBlock] = []

        if self.n_tris > 0:
            counter = [0]
            root = _build_octree(
                self.centers,
                np.arange(self.n_tris, dtype=np.int64),
                leaf_size=self.leaf_size,
                counter=counter,
            )
            self._build_block_tree(root, root, recompress=recompress)

    def _build_block_tree(
        self,
        nx: _OctreeNode,
        ny: _OctreeNode,
        *,
        recompress: bool,
    ) -> None:
        # Upper-triangular cluster pairs only (`nx.node_id <= ny.node_id`) for exact symmetry!
        if nx.node_id > ny.node_id:
            return
        same = nx.node_id == ny.node_id
        dist = 0.0 if same else _aabb_distance(nx, ny)
        admissible = (not same) and (dist > 0.0) and (min(nx.diam, ny.diam) <= self.eta * dist)

        if admissible:
            lr = _aca_partial_pivot(
                self.centers,
                self.areas,
                nx.indices,
                ny.indices,
                self.k0,
                self._scale,
                tol=self.tol,
                recompress=recompress,
            )
            if lr is not None:
                U_mat, V_mat = lr
                self._low_rank_blocks.append(
                    _LowRankBlock(nx.indices, ny.indices, U_mat, V_mat, is_diag=False)
                )
                return
            # Fallback to dense if rank did not beat m*n
            blk = _eval_efie_block(
                self.centers, self.areas, nx.indices, ny.indices, self.k0, self._scale, False
            )
            self._dense_blocks.append(_DenseBlock(nx.indices, ny.indices, blk, is_diag=False))
            return

        if nx.is_leaf and ny.is_leaf:
            blk = _eval_efie_block(
                self.centers, self.areas, nx.indices, ny.indices, self.k0, self._scale, same
            )
            self._dense_blocks.append(_DenseBlock(nx.indices, ny.indices, blk, is_diag=same))
            return

        if same:
            # Recurse on upper-triangular child pairs (ci <= cj)
            ch = nx.children
            for i in range(len(ch)):
                for j in range(i, len(ch)):
                    self._build_block_tree(ch[i], ch[j], recompress=recompress)
        elif not nx.is_leaf and (ny.is_leaf or nx.diam >= ny.diam):
            for cx in nx.children:
                if cx.node_id <= ny.node_id:
                    self._build_block_tree(cx, ny, recompress=recompress)
                else:
                    self._build_block_tree(ny, cx, recompress=recompress)
        else:
            for cy in ny.children:
                if nx.node_id <= cy.node_id:
                    self._build_block_tree(nx, cy, recompress=recompress)
                else:
                    self._build_block_tree(cy, nx, recompress=recompress)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Compute `Z_bi @ x` (or `Z_bi @ X` for 2D matrix `X`) exploiting exact symmetry."""
        x_arr = np.asarray(x, dtype=np.complex128)
        is_1d = x_arr.ndim == 1
        X = x_arr[:, np.newaxis] if is_1d else x_arr
        if X.shape[0] != self.n_tris:
            raise ValueError(f"Expected vector length {self.n_tris}, got {X.shape[0]}")

        Y = np.zeros_like(X, dtype=np.complex128)
        for blk in self._dense_blocks:
            Y[blk.rows] += blk.data @ X[blk.cols]
            if not blk.is_diag:
                # Strict non-conjugate transpose `.T` (Iron Rule 1: Z_bi^T == Z_bi!)
                Y[blk.cols] += blk.data.T @ X[blk.rows]

        for lrb in self._low_rank_blocks:
            if lrb.U.shape[1] == 0:
                continue
            Y[lrb.rows] += lrb.U @ (lrb.V @ X[lrb.cols])
            if not lrb.is_diag:
                # Strict non-conjugate transpose `(U @ V)^T = V^T @ U^T`
                Y[lrb.cols] += lrb.V.T @ (lrb.U.T @ X[lrb.rows])

        return Y[:, 0] if is_1d else Y

    def rmatvec(self, x: np.ndarray) -> np.ndarray:
        """Strict non-conjugate transpose matvec `Z_bi^T @ x == Z_bi @ x` (Iron Rule 1)."""
        return self.matvec(x)

    def as_linear_operator(self) -> LinearOperator:
        """Wrap as a `scipy.sparse.linalg.LinearOperator` for iterative FE-BI Krylov coupling."""
        return LinearOperator(
            shape=(self.n_tris, self.n_tris),
            matvec=self.matvec,
            matmat=self.matvec,
            rmatvec=self.rmatvec,
            dtype=np.complex128,
        )

    def to_dense(self) -> np.ndarray:
        """Reconstruct full dense `(n_tris, n_tris)` matrix (for small-mesh validation)."""
        Z = np.zeros((self.n_tris, self.n_tris), dtype=np.complex128)
        for blk in self._dense_blocks:
            Z[np.ix_(blk.rows, blk.cols)] += blk.data
            if not blk.is_diag:
                Z[np.ix_(blk.cols, blk.rows)] += blk.data.T
        for lrb in self._low_rank_blocks:
            if lrb.U.shape[1] == 0:
                continue
            approx = lrb.U @ lrb.V
            Z[np.ix_(lrb.rows, lrb.cols)] += approx
            if not lrb.is_diag:
                Z[np.ix_(lrb.cols, lrb.rows)] += approx.T
        return Z

    def compression_stats(self) -> FEBIACACompressionStats:
        """Report exact stored complex entries vs dense `N^2` storage."""
        dense_entries = self.n_tris * self.n_tris
        stored_dense = sum(int(b.data.size) for b in self._dense_blocks)
        ranks = [int(b.U.shape[1]) for b in self._low_rank_blocks]
        stored_lr = sum(int(b.U.size + b.V.size) for b in self._low_rank_blocks)
        stored_total = stored_dense + stored_lr
        comp_ratio = (dense_entries / stored_total) if stored_total > 0 else 1.0
        savings_pct = (1.0 - stored_total / dense_entries) * 100.0 if dense_entries > 0 else 0.0
        return FEBIACACompressionStats(
            n_tris=self.n_tris,
            dense_entries=dense_entries,
            stored_entries=stored_total,
            compression_ratio=float(comp_ratio),
            memory_savings_pct=float(savings_pct),
            n_dense_blocks=len(self._dense_blocks),
            n_low_rank_blocks=len(self._low_rank_blocks),
            max_rank=max(ranks) if ranks else 0,
            mean_rank=(float(sum(ranks)) / float(len(ranks))) if ranks else 0.0,
            tol=self.tol,
            eta=self.eta,
            leaf_size=self.leaf_size,
        )


def build_febi_aca_operator(
    vertices: np.ndarray,
    tris: np.ndarray,
    k0: float,
    *,
    tol: float = 1e-6,
    eta: float = 0.8,
    leaf_size: int = 24,
    recompress: bool = True,
) -> FEBIACAOperator:
    """Convenience constructor matching `febi_3d.assemble_febi_radiation_operator` signature."""
    return FEBIACAOperator(
        vertices,
        tris,
        k0,
        tol=tol,
        eta=eta,
        leaf_size=leaf_size,
        recompress=recompress,
    )


__all__ = [
    "FEBIACACompressionStats",
    "FEBIACAOperator",
    "build_febi_aca_operator",
]
