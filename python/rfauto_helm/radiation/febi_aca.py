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

from collections import OrderedDict, defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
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


# ---------------------------------------------------------------------------
# Full-Vector Tangential RWG / Nedelec EFIE & MFIE/CFIE (`rfauto-helm v1.5.0`)
# ---------------------------------------------------------------------------

_DUN7_BARY = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ],
    dtype=np.float64,
)
_DUN7_WT = np.array(
    [
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ],
    dtype=np.float64,
)
_DUN3_BARY = np.array(
    [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ],
    dtype=np.float64,
)
_DUN3_WT = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
_SUB_TRI_VERTS = np.array(
    [
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
        [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]],
        [[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]],
        [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]],
    ],
    dtype=np.float64,
)


@dataclass(slots=True)
class RWGMeshTopology:
    """Consistently outward-oriented surface triangulation & canonical RWG edge topology.

    For every shared boundary edge ``(a, b)`` with ``a < b``, ``edge_tri_pos`` traverses
    ``(a -> b)`` CCW around its outward normal ``n_hat`` and ``edge_tri_neg`` traverses
    ``(b -> a)`` CCW, guaranteeing the exact pointwise Nedelec-RWG duality:
        ``w_m(r) x n_hat(r) == (1 / ell_m) * f_m(r)`` everywhere on the surface!
    """

    vertices: np.ndarray  # (N_v, 3) float64
    tris: np.ndarray  # (N_t, 3) int64 outward CCW
    normals: np.ndarray  # (N_t, 3) float64 outward unit normals
    areas: np.ndarray  # (N_t,) float64
    edges: np.ndarray  # (N_e, 2) int64 canonical (a < b)
    edge_tri_pos: np.ndarray  # (N_e,) int64
    edge_tri_neg: np.ndarray  # (N_e,) int64 (-1 if open edge)
    edge_free_pos: np.ndarray  # (N_e,) int64
    edge_free_neg: np.ndarray  # (N_e,) int64 (-1 if open edge)
    edge_lengths: np.ndarray  # (N_e,) float64
    edge_centers: np.ndarray  # (N_e, 3) float64
    is_closed: bool

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])


def _orient_surface_outward(
    vertices: np.ndarray,
    tris: np.ndarray,
    outward_center: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Orient all triangles consistently so unit normals point strictly outward."""
    n_t = int(tris.shape[0])
    if n_t == 0:
        return np.zeros((0, 3), dtype=np.int64), False
    oriented = np.asarray(tris, dtype=np.int64).copy()

    # Build undirected edge -> list of (tri_idx, directed_edge_a, directed_edge_b)
    edge_adj: dict[tuple[int, int], list[int]] = defaultdict(list)
    for t in range(n_t):
        v0, v1, v2 = int(oriented[t, 0]), int(oriented[t, 1]), int(oriented[t, 2])
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            key = (a, b) if a < b else (b, a)
            edge_adj[key].append(t)

    is_closed = all(len(v) == 2 for v in edge_adj.values())

    # BFS flood-fill consistent edge orientation per connected component
    visited = np.zeros(n_t, dtype=bool)
    for start in range(n_t):
        if visited[start]:
            continue
        comp_tris: list[int] = [start]
        visited[start] = True
        q: deque[int] = deque([start])
        while q:
            cur = q.popleft()
            c0, c1, c2 = int(oriented[cur, 0]), int(oriented[cur, 1]), int(oriented[cur, 2])
            dir_edges = ((c0, c1), (c1, c2), (c2, c0))
            for a, b in dir_edges:
                key = (a, b) if a < b else (b, a)
                for nbr in edge_adj[key]:
                    if visited[nbr]:
                        continue
                    # Neighbor must traverse shared edge in OPPOSITE direction (b -> a)
                    n0, n1, n2 = (
                        int(oriented[nbr, 0]),
                        int(oriented[nbr, 1]),
                        int(oriented[nbr, 2]),
                    )
                    nbr_dirs = ((n0, n1), (n1, n2), (n2, n0))
                    if (a, b) in nbr_dirs:
                        oriented[nbr, 1], oriented[nbr, 2] = oriented[nbr, 2], oriented[nbr, 1]
                    visited[nbr] = True
                    comp_tris.append(nbr)
                    q.append(nbr)

        # Ensure outward orientation for this connected component
        idx_c = np.asarray(comp_tris, dtype=np.int64)
        p0 = vertices[oriented[idx_c, 0]]
        p1 = vertices[oriented[idx_c, 1]]
        p2 = vertices[oriented[idx_c, 2]]
        if is_closed:
            signed_vol = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
            if signed_vol < 0.0:
                oriented[idx_c, 1], oriented[idx_c, 2] = (
                    oriented[idx_c, 2].copy(),
                    oriented[idx_c, 1].copy(),
                )
        else:
            ref_c = (
                np.asarray(outward_center, dtype=np.float64).ravel()
                if outward_center is not None
                else np.mean(vertices[oriented[idx_c].ravel()], axis=0)
            )
            nrms = np.cross(p1 - p0, p2 - p0)
            cens = (p0 + p1 + p2) / 3.0
            dot_sum = float(np.sum(np.einsum("ij,ij->i", nrms, cens - ref_c[np.newaxis, :])))
            if dot_sum < 0.0:
                oriented[idx_c, 1], oriented[idx_c, 2] = (
                    oriented[idx_c, 2].copy(),
                    oriented[idx_c, 1].copy(),
                )

    return np.ascontiguousarray(oriented, dtype=np.int64), is_closed


def extract_rwg_topology(
    vertices: np.ndarray,
    tris: np.ndarray,
    *,
    outward_center: np.ndarray | None = None,
    interior_only: bool = True,
) -> RWGMeshTopology:
    """Build consistently outward-oriented surface triangulation and canonical RWG edges."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris_raw = np.ascontiguousarray(tris, dtype=np.int64)
    tris_ccw, is_closed = _orient_surface_outward(verts, tris_raw, outward_center=outward_center)

    e01 = verts[tris_ccw[:, 1]] - verts[tris_ccw[:, 0]]
    e02 = verts[tris_ccw[:, 2]] - verts[tris_ccw[:, 0]]
    nvec = np.cross(e01, e02)
    nlen = np.maximum(np.linalg.norm(nvec, axis=1), 1e-30)
    normals = nvec / nlen[:, np.newaxis]
    areas = 0.5 * nlen

    # Map canonical undirected edge (a < b) -> list of (tri_idx, free_vert, is_ccw_ab)
    edge_map: dict[tuple[int, int], list[tuple[int, int, bool]]] = defaultdict(list)
    for t in range(tris_ccw.shape[0]):
        v0, v1, v2 = int(tris_ccw[t, 0]), int(tris_ccw[t, 1]), int(tris_ccw[t, 2])
        for a, b, opp in ((v0, v1, v2), (v1, v2, v0), (v2, v0, v1)):
            if a < b:
                edge_map[(a, b)].append((t, opp, True))
            else:
                edge_map[(b, a)].append((t, opp, False))

    edges_l: list[tuple[int, int]] = []
    t_pos_l: list[int] = []
    t_neg_l: list[int] = []
    f_pos_l: list[int] = []
    f_neg_l: list[int] = []
    for key in sorted(edge_map.keys()):
        entries = edge_map[key]
        if interior_only and len(entries) != 2:
            continue
        pos_e = [e for e in entries if e[2]]
        neg_e = [e for e in entries if not e[2]]
        if pos_e and neg_e:
            tp, fp, _ = pos_e[0]
            tn, fn, _ = neg_e[0]
        elif len(entries) == 2:
            tp, fp, _ = entries[0]
            tn, fn, _ = entries[1]
        else:
            tp, fp, _ = entries[0]
            tn, fn = -1, -1
        edges_l.append(key)
        t_pos_l.append(tp)
        t_neg_l.append(tn)
        f_pos_l.append(fp)
        f_neg_l.append(fn)

    edges_arr = (
        np.asarray(edges_l, dtype=np.int64) if edges_l else np.zeros((0, 2), dtype=np.int64)
    )
    if edges_arr.shape[0] > 0:
        pa = verts[edges_arr[:, 0]]
        pb = verts[edges_arr[:, 1]]
        lengths = np.linalg.norm(pb - pa, axis=1)
        centers = 0.5 * (pa + pb)
    else:
        lengths = np.zeros(0, dtype=np.float64)
        centers = np.zeros((0, 3), dtype=np.float64)

    return RWGMeshTopology(
        vertices=verts,
        tris=tris_ccw,
        normals=np.ascontiguousarray(normals, dtype=np.float64),
        areas=np.ascontiguousarray(areas, dtype=np.float64),
        edges=np.ascontiguousarray(edges_arr, dtype=np.int64),
        edge_tri_pos=np.ascontiguousarray(t_pos_l, dtype=np.int64),
        edge_tri_neg=np.ascontiguousarray(t_neg_l, dtype=np.int64),
        edge_free_pos=np.ascontiguousarray(f_pos_l, dtype=np.int64),
        edge_free_neg=np.ascontiguousarray(f_neg_l, dtype=np.int64),
        edge_lengths=np.ascontiguousarray(lengths, dtype=np.float64),
        edge_centers=np.ascontiguousarray(centers, dtype=np.float64),
        is_closed=is_closed,
    )


def wilton_tri_potentials_gold(
    r: np.ndarray,
    tri_verts: np.ndarray,
    n_hat: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Pure NumPy FP64 golden reference for Wilton et al. (1984) closed-form triangle potentials.

    Computes exact ``I0 = int_T (1 / |r - r'|) dS'`` and ``I1 = int_T ((r' - r_proj) / R) dS'``.
    """
    rv = np.asarray(r, dtype=np.float64)
    p = np.asarray(tri_verts, dtype=np.float64)
    nh = np.asarray(n_hat, dtype=np.float64)
    d = float(np.dot(rv - p[0], nh))
    abs_d = abs(d)
    d_sq = d * d
    r_proj = rv - d * nh

    i0 = 0.0
    i1 = np.zeros(3, dtype=np.float64)
    for ei in range(3):
        a = p[ei]
        b = p[(ei + 1) % 3]
        evec = b - a
        ell = float(np.linalg.norm(evec))
        if ell <= 1e-18:
            continue
        s_hat = evec / ell
        u_hat = np.cross(s_hat, nh)
        ra = a - r_proj
        rb = b - r_proj
        s_m = float(np.dot(ra, s_hat))
        s_p = float(np.dot(rb, s_hat))
        p0 = float(np.dot(ra, u_hat))
        r0_sq = p0 * p0 + d_sq
        r_m = float(np.sqrt(s_m * s_m + r0_sq))
        r_p = float(np.sqrt(s_p * s_p + r0_sq))
        if r0_sq <= 1e-30 * ell * ell:
            f2 = 0.0
        elif s_p >= 0.0 and s_m >= 0.0:
            f2 = float(np.log((r_p + s_p) / max(r_m + s_m, 1e-300)))
        elif s_p <= 0.0 and s_m <= 0.0:
            f2 = float(np.log((r_m - s_m) / max(r_p - s_p, 1e-300)))
        else:
            f2 = float(np.log(max(r_p + s_p, 1e-300) * max(r_m - s_m, 1e-300) / max(r0_sq, 1e-300)))
        if abs_d <= 1e-15 * ell or abs(p0) <= 1e-15 * ell:
            beta = 0.0
        else:
            beta = float(
                np.arctan((p0 * s_p) / (r0_sq + abs_d * r_p))
                - np.arctan((p0 * s_m) / (r0_sq + abs_d * r_m))
            )
        i0 += p0 * f2 - abs_d * beta
        f3 = 0.5 * (s_p * r_p - s_m * r_m + r0_sq * f2)
        i1 += f3 * u_hat
    return i0, i1, r_proj


def assemble_rwg_efie_mfie_gold_ref(
    topo: RWGMeshTopology,
    k0: float,
    *,
    rows: np.ndarray | None = None,
    cols: np.ndarray | None = None,
    near_ratio: float = 1.5,
    compute_k: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy/SciPy FP64 golden reference for full-vector tangential RWG EFIE `L` & MFIE `K`.

    Strictly non-conjugate complex symmetric (`L^T = L`, `K^T = K`, Iron Rule 1).
    """
    n_e = topo.n_edges
    r_idx = np.arange(n_e, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    c_idx = np.arange(n_e, dtype=np.int64) if cols is None else np.asarray(cols, dtype=np.int64)
    m_len, n_len = int(r_idx.size), int(c_idx.size)
    L_out = np.zeros((m_len, n_len), dtype=np.complex128)
    K_out = np.zeros((m_len, n_len), dtype=np.complex128)

    verts = topo.vertices
    tris = topo.tris
    n_t = int(tris.shape[0])
    tri_p = verts[tris]  # (n_t, 3, 3)
    tri_c = tri_p.mean(axis=1)
    tri_h = np.maximum(
        np.linalg.norm(tri_p[:, 1] - tri_p[:, 0], axis=1),
        np.maximum(
            np.linalg.norm(tri_p[:, 2] - tri_p[:, 0], axis=1),
            np.linalg.norm(tri_p[:, 2] - tri_p[:, 1], axis=1),
        ),
    )
    pts7 = np.einsum("qb,tbc->tqc", _DUN7_BARY, tri_p)
    pts3 = np.einsum("qb,tbc->tqc", _DUN3_BARY, tri_p)
    sub_bary = np.einsum("qb,sbc->sqc", _DUN3_BARY, _SUB_TRI_VERTS).reshape(12, 3)
    pts12 = np.einsum("qb,tbc->tqc", sub_bary, tri_p)
    vsets = [set(int(x) for x in tris[t]) for t in range(n_t)]

    inv_4pi = 1.0 / (4.0 * np.pi)
    k = float(k0)
    jk0 = 1j * k
    inv_jk0 = -1j / max(k, 1e-30)

    def _coplanar(tm: int, tn: int) -> bool:
        if float(np.linalg.norm(np.cross(topo.normals[tm], topo.normals[tn]))) > 1e-11:
            return False
        href = max(float(tri_h[tm]), float(tri_h[tn]), 1e-12)
        return abs(float(np.dot(tri_c[tn] - tri_p[tm, 0], topo.normals[tm]))) <= 1e-11 * href

    def _eval_half(
        tm: int, vm: np.ndarray, sm_ell: float, tn: int, vn: np.ndarray, sn_ell: float
    ) -> tuple[complex, complex]:
        same = tm == tn
        shared = 3 if same else len(vsets[tm].intersection(vsets[tn]))
        href = max(float(tri_h[tm]), float(tri_h[tn]), 1e-12)
        cdist = float(np.linalg.norm(tri_c[tm] - tri_c[tn]))
        is_near = same or shared > 0 or cdist <= float(near_ratio) * href

        coeff_sc = sm_ell * sn_ell
        coeff_vec = 0.25 * coeff_sc
        i_vec = 0.0 + 0.0j
        i_sc = 0.0 + 0.0j
        k_acc = 0.0 + 0.0j

        if is_near:

            def _wilton_dir(
                to: int, vo: np.ndarray, ti: int, vi: np.ndarray
            ) -> tuple[float, float]:
                inv_a = 1.0 / max(float(topo.areas[ti]), 1e-30)
                iv = 0.0
                isc = 0.0
                for p_i in range(7):
                    rp = pts7[to, p_i]
                    wp = float(_DUN7_WT[p_i])
                    w0, w1, r_proj = wilton_tri_potentials_gold(rp, tri_p[ti], topo.normals[ti])
                    j_sc = w0 * inv_4pi
                    j_vec = (w1 + (r_proj - vi) * w0) * inv_4pi
                    iv += wp * float(np.dot(rp - vo, j_vec))
                    isc += wp * j_sc
                return iv * inv_a, isc * inv_a

            same_vert = same and bool(np.all(np.abs(vm - vn) <= 1e-15 * href))
            if same_vert:
                iv_s, isc_s = _wilton_dir(tm, vm, tn, vn)
            else:
                iv1, isc1 = _wilton_dir(tm, vm, tn, vn)
                iv2, isc2 = _wilton_dir(tn, vn, tm, vm)
                iv_s, isc_s = 0.5 * (iv1 + iv2), 0.5 * (isc1 + isc2)
            i_vec += iv_s
            i_sc += isc_s

            diff = pts7[tm, :, None, :] - pts7[tn, None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            small = dist <= 1e-14 * href
            safe_d = np.where(small, 1.0, dist)
            g_sm = np.where(
                small,
                (-0.5 * k * k * dist * inv_4pi) - 1j * k * inv_4pi,
                (np.exp(-1j * k * safe_d) - 1.0) * inv_4pi / safe_d,
            )
            w_mat = np.outer(_DUN7_WT, _DUN7_WT)
            dm = pts7[tm] - vm[None, :]
            dn = pts7[tn] - vn[None, :]
            dots = dm @ dn.T
            i_vec += complex(np.sum(w_mat * dots * g_sm))
            i_sc += complex(np.sum(w_mat * g_sm))

            if compute_k and (not same) and (not _coplanar(tm, tn)):
                if shared > 0:
                    p_m, p_n = pts12[tm], pts12[tn]
                    w_k = np.full((12, 12), 1.0 / 144.0, dtype=np.float64)
                else:
                    p_m, p_n = pts7[tm], pts7[tn]
                    w_k = w_mat
                df = p_m[:, None, :] - p_n[None, :, :]
                r_k = np.linalg.norm(df, axis=2)
                valid = r_k > 1e-15 * href
                rk_s = np.where(valid, r_k, 1.0)
                dm_k = p_m - vm[None, :]
                dn_k = p_n - vn[None, :]
                cr = np.cross(df, dn_k[None, :, :])
                triple = np.einsum("ic,ijc->ij", dm_k, cr)
                fac = np.where(
                    valid,
                    (1.0 + 1j * k * rk_s) * np.exp(-1j * k * rk_s) * inv_4pi / (rk_s**3),
                    0.0,
                )
                k_acc += complex(np.sum(w_k * triple * fac))
        else:
            df = pts3[tm, :, None, :] - pts3[tn, None, :, :]
            r_f = np.linalg.norm(df, axis=2)
            g_f = np.exp(-1j * k * r_f) * inv_4pi / r_f
            w_f = np.outer(_DUN3_WT, _DUN3_WT)
            dm_f = pts3[tm] - vm[None, :]
            dn_f = pts3[tn] - vn[None, :]
            i_vec += complex(np.sum(w_f * (dm_f @ dn_f.T) * g_f))
            i_sc += complex(np.sum(w_f * g_f))
            if compute_k and not _coplanar(tm, tn):
                cr = np.cross(df, dn_f[None, :, :])
                triple = np.einsum("ic,ijc->ij", dm_f, cr)
                fac = (1.0 + 1j * k * r_f) * g_f / (r_f * r_f)
                k_acc += complex(np.sum(w_f * triple * fac))

        return jk0 * (i_vec * coeff_vec) + inv_jk0 * (i_sc * coeff_sc), k_acc * coeff_vec

    for ii, m_idx_e in enumerate(r_idx):
        m = int(m_idx_e)
        ell_m = float(topo.edge_lengths[m])
        m_halves: list[tuple[int, np.ndarray, float]] = [
            (int(topo.edge_tri_pos[m]), verts[int(topo.edge_free_pos[m])], ell_m)
        ]
        if int(topo.edge_tri_neg[m]) >= 0:
            m_halves.append(
                (int(topo.edge_tri_neg[m]), verts[int(topo.edge_free_neg[m])], -ell_m)
            )
        for jj, n_idx_e in enumerate(c_idx):
            n = int(n_idx_e)
            ell_n = float(topo.edge_lengths[n])
            n_halves: list[tuple[int, np.ndarray, float]] = [
                (int(topo.edge_tri_pos[n]), verts[int(topo.edge_free_pos[n])], ell_n)
            ]
            if int(topo.edge_tri_neg[n]) >= 0:
                n_halves.append(
                    (int(topo.edge_tri_neg[n]), verts[int(topo.edge_free_neg[n])], -ell_n)
                )
            lt, kt = 0.0 + 0.0j, 0.0 + 0.0j
            for tm, vm, sm in m_halves:
                for tn, vn, sn in n_halves:
                    lp, kp = _eval_half(tm, vm, sm, tn, vn, sn)
                    lt += lp
                    kt += kp
            L_out[ii, jj] = lt
            K_out[ii, jj] = kt
    return L_out, K_out


def assemble_rwg_gram_matrices(
    topo: RWGMeshTopology,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble exact sparse RWG surface Gram matrices `(M_rwg, G_cross)`:

    - ``M_rwg[m, n] = int_Gamma (f_m . f_n) dS`` (real symmetric SPD)
    - ``G_cross[m, n] = int_Gamma (f_m . (n_hat x f_n)) dS`` (real skew-symmetric `G^T = -G`)
    """
    n_e = topo.n_edges
    if n_e == 0:
        z = sparse.csr_matrix((0, 0), dtype=np.float64)
        return z, z

    # Map triangle index -> list of (edge_id, free_vert_pos, sign * ell_m / (2 * A_t))
    tri_to_edges: dict[int, list[tuple[int, np.ndarray, float]]] = defaultdict(list)
    verts = topo.vertices
    for m in range(n_e):
        ell = float(topo.edge_lengths[m])
        tp = int(topo.edge_tri_pos[m])
        tri_to_edges[tp].append(
            (m, verts[int(topo.edge_free_pos[m])], ell / (2.0 * max(float(topo.areas[tp]), 1e-30)))
        )
        tn = int(topo.edge_tri_neg[m])
        if tn >= 0:
            tri_to_edges[tn].append(
                (
                    m,
                    verts[int(topo.edge_free_neg[m])],
                    -ell / (2.0 * max(float(topo.areas[tn]), 1e-30)),
                )
            )

    rows_m: list[int] = []
    cols_m: list[int] = []
    vals_m: list[float] = []
    vals_g: list[float] = []

    for t, items in tri_to_edges.items():
        p = verts[topo.tris[t]]
        area = float(topo.areas[t])
        nh = topo.normals[t]
        pts = _DUN3_BARY @ p  # (3, 3) degree-2 exact for linear x linear RWG!
        wq = _DUN3_WT * area
        f_vals = [sc * (pts - fv[None, :]) for _, fv, sc in items]
        nf_vals = [np.cross(nh[None, :], fv) for fv in f_vals]
        for a_i, (em, _, _) in enumerate(items):
            fa = f_vals[a_i]
            for b_i, (en, _, _) in enumerate(items):
                fb = f_vals[b_i]
                nfb = nf_vals[b_i]
                m_val = float(np.sum(wq * np.einsum("qc,qc->q", fa, fb)))
                g_val = float(np.sum(wq * np.einsum("qc,qc->q", fa, nfb)))
                rows_m.append(em)
                cols_m.append(en)
                vals_m.append(m_val)
                vals_g.append(g_val)

    M_rwg = sparse.csr_matrix((vals_m, (rows_m, cols_m)), shape=(n_e, n_e), dtype=np.float64)
    G_cross = sparse.csr_matrix((vals_g, (rows_m, cols_m)), shape=(n_e, n_e), dtype=np.float64)
    M_rwg.sum_duplicates()
    G_cross.sum_duplicates()
    M_rwg = 0.5 * (M_rwg + M_rwg.T)
    G_cross = 0.5 * (G_cross - G_cross.T)
    return M_rwg.tocsr(), G_cross.tocsr()


class RWGFEBIACAOperator:
    """Full-vector tangential RWG/Nedelec EFIE & MFIE/CFIE operator backed by Rust `rayon`
    octree ACA / H2-style nested cluster bases (strictly complex-symmetric, zero `.vdot`).
    """

    def __init__(
        self,
        topo: RWGMeshTopology,
        k0: float,
        *,
        tol: float = 1e-5,
        eta: float = 0.8,
        leaf_size: int = 24,
        near_ratio: float = 1.5,
        build_k: bool = True,
        enable_h2: bool = True,
        use_rust: bool = True,
    ) -> None:
        self.topo = topo
        self.n_edges = topo.n_edges
        self.k0 = float(k0)
        self.tol = float(tol)
        self.eta = float(eta)
        self.leaf_size = max(4, int(leaf_size))
        self.near_ratio = float(near_ratio)
        self.build_k = bool(build_k)
        self.enable_h2 = bool(enable_h2)

        self._rs_op: Any = None
        self._dense_l_py: np.ndarray | None = None
        self._dense_k_py: np.ndarray | None = None
        self._gram_cache: tuple[sparse.csr_matrix, sparse.csr_matrix] | None = None

        if use_rust and self.n_edges > 0:
            try:
                from rfauto_helm import _helm_core

                cls_rs = getattr(_helm_core, "RwgFebiAcaOperatorRs", None)
                if cls_rs is not None:
                    self._rs_op = cls_rs(
                        topo.vertices,
                        topo.tris,
                        topo.edge_tri_pos,
                        topo.edge_tri_neg,
                        topo.edge_free_pos,
                        topo.edge_free_neg,
                        topo.edge_lengths,
                        topo.edge_centers,
                        self.k0,
                        self.tol,
                        self.eta,
                        self.leaf_size,
                        self.near_ratio,
                        self.build_k,
                        self.enable_h2,
                    )
            except ImportError:
                self._rs_op = None

        if self._rs_op is None and self.n_edges > 0:
            self._dense_l_py, self._dense_k_py = assemble_rwg_efie_mfie_gold_ref(
                topo, self.k0, near_ratio=self.near_ratio, compute_k=self.build_k
            )

    @property
    def backend(self) -> str:
        return "rust_rayon_aca_h2" if self._rs_op is not None else "python_fp64_fallback"

    def gram_matrices(self) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        if self._gram_cache is None:
            self._gram_cache = assemble_rwg_gram_matrices(self.topo)
        return self._gram_cache

    def matvec_L(self, x: np.ndarray) -> np.ndarray:
        """Compute `L @ x` (`Z_EFIE = eta0 * L`, strictly complex-symmetric `L^T = L`)."""
        xv = np.asarray(x, dtype=np.complex128).ravel()
        if self.n_edges == 0:
            return np.zeros(0, dtype=np.complex128)
        if self._rs_op is not None:
            yr, yi = self._rs_op.matvec_l(
                np.ascontiguousarray(xv.real, dtype=np.float64),
                np.ascontiguousarray(xv.imag, dtype=np.float64),
            )
            return np.asarray(yr, dtype=np.float64) + 1j * np.asarray(yi, dtype=np.float64)
        assert self._dense_l_py is not None
        return np.asarray(self._dense_l_py @ xv, dtype=np.complex128)

    def matvec_K(self, x: np.ndarray) -> np.ndarray:
        """Compute `K @ x` (MFIE principal-value double-layer operator, `K^T = K`)."""
        xv = np.asarray(x, dtype=np.complex128).ravel()
        if self.n_edges == 0:
            return np.zeros(0, dtype=np.complex128)
        if self._rs_op is not None:
            yr, yi = self._rs_op.matvec_k(
                np.ascontiguousarray(xv.real, dtype=np.float64),
                np.ascontiguousarray(xv.imag, dtype=np.float64),
            )
            return np.asarray(yr, dtype=np.float64) + 1j * np.asarray(yi, dtype=np.float64)
        assert self._dense_k_py is not None
        return np.asarray(self._dense_k_py @ xv, dtype=np.complex128)

    def matvec_cfie(self, x: np.ndarray, *, alpha: float = 0.5) -> np.ndarray:
        """Compute exterior CFIE `alpha*eta0*L*x + (1-alpha)*eta0*(0.5*G_x - K)*x`."""
        a = float(alpha)
        if not (0.0 < a <= 1.0):
            raise ValueError(f"CFIE combination alpha must be in (0, 1], got {alpha}")
        lx = self.matvec_L(x)
        if a >= 1.0 - 1e-15:
            return ETA0_OHM * lx
        _, g_cross = self.gram_matrices()
        kx = self.matvec_K(x)
        return ETA0_OHM * (a * lx + (1.0 - a) * (0.5 * (g_cross @ x) - kx))

    def to_dense_L(self) -> np.ndarray:
        if self.n_edges == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        if self._rs_op is not None:
            lr, li = self._rs_op.to_dense_l()
            return np.asarray(lr, dtype=np.float64) + 1j * np.asarray(li, dtype=np.float64)
        assert self._dense_l_py is not None
        return self._dense_l_py.copy()

    def to_dense_K(self) -> np.ndarray:
        if self.n_edges == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        if self._rs_op is not None:
            kr, ki = self._rs_op.to_dense_k()
            return np.asarray(kr, dtype=np.float64) + 1j * np.asarray(ki, dtype=np.float64)
        assert self._dense_k_py is not None
        return self._dense_k_py.copy()

    def compression_stats(self) -> dict[str, Any]:
        if self._rs_op is not None:
            d = dict(self._rs_op.compression_stats())
            d["backend"] = self.backend
            return d
        n = self.n_edges
        return {
            "n_edges": n,
            "k0": self.k0,
            "dense_entries": n * n,
            "stored_entries": n * n,
            "compression_ratio": 1.0,
            "memory_savings_pct": 0.0,
            "n_dense_blocks": 1 if n > 0 else 0,
            "n_low_rank_blocks": 0,
            "max_rank": 0,
            "mean_rank": 0.0,
            "h2_nested_active": False,
            "n_h2_bases": 0,
            "has_k": self.build_k,
            "tol": self.tol,
            "eta": self.eta,
            "leaf_size": self.leaf_size,
            "backend": self.backend,
        }

    def as_linear_operator_L(self) -> LinearOperator:
        return LinearOperator(
            shape=(self.n_edges, self.n_edges),
            matvec=self.matvec_L,
            rmatvec=self.matvec_L,
            dtype=np.complex128,
        )

    def as_linear_operator_cfie(self, *, alpha: float = 0.5) -> LinearOperator:
        return LinearOperator(
            shape=(self.n_edges, self.n_edges),
            matvec=lambda v: self.matvec_cfie(v, alpha=alpha),
            dtype=np.complex128,
        )

    def assemble_symmetric_febi_admittance(
        self,
        *,
        active_edges: np.ndarray | None = None,
        return_l_lu: bool = False,
    ) -> Any:
        """Assemble exact complex-symmetric Jin-Sheng exterior DtN admittance in `p=1` edge DOFs:

            ``Y_FEBI^(e) = j * k0 * D_ell^{-1} (L + Q^T L^{-1} Q) D_ell^{-1}``

        where ``Q = 0.5 * G_cross - K``. Reduces identically to ``+j * k0 * M_ABC`` in the
        plane-wave limit and satisfies exact non-conjugate complex symmetry ``Y^T == Y``.
        Uses multi-threaded LAPACK ``lu_factor`` + ``lu_solve`` (10x faster than single-threaded
        ``assume_a="sym"`` ``zsysv``) and optionally returns the cached ``lu_L`` pair.
        """
        if self.n_edges == 0:
            empty = np.zeros((0, 0), dtype=np.complex128)
            return (empty, None) if return_l_lu else empty
        L_mat = self.to_dense_L()
        K_mat = self.to_dense_K() if self.build_k else np.zeros_like(L_mat)
        _, G_cross = self.gram_matrices()
        Q_mat = 0.5 * G_cross.toarray().astype(np.complex128) - K_mat
        if active_edges is not None:
            act = np.asarray(active_edges, dtype=np.int64)
            L_sub = L_mat[np.ix_(act, act)]
            Q_sub = Q_mat[np.ix_(act, act)]
            inv_ell = 1.0 / np.maximum(self.topo.edge_lengths[act], 1e-30)
        else:
            L_sub = L_mat
            Q_sub = Q_mat
            inv_ell = 1.0 / np.maximum(self.topo.edge_lengths, 1e-30)

        # Multi-threaded LU factor + solve (10x faster than single-threaded zsysv!)
        lu_L = linalg.lu_factor(L_sub, check_finite=False)
        W_mat = linalg.lu_solve(lu_L, Q_sub, check_finite=False)
        Y_m = (1j * self.k0) * (L_sub + Q_sub.T @ W_mat)
        Y_e = (inv_ell[:, np.newaxis] * Y_m) * inv_ell[np.newaxis, :]
        # Enforce exact floating-point symmetry (never alters real/imag passivity sign)
        Y_e = 0.5 * (Y_e + Y_e.T)
        Y_out = np.ascontiguousarray(Y_e, dtype=np.complex128)
        return (Y_out, lu_L) if return_l_lu else Y_out


class FEBIBoundaryCoupler:
    """Couples a full-vector RWG FE-BI exterior operator into a 3D `p=2` Nedelec FEM system.

    Uses the exact ``L^2``-orthogonal ``p=2 -> p=1`` boundary trace decomposition:
        ``Y_total(f) = R^T Y_FEBI^(e)(f) R + j * k0 * S_perp``
    where ``R = [I, M_11^{-1} M_12]`` projects ``p=2`` surface DOFs orthogonally onto ``p=1``
    RWG edges and ``S_perp = M_22 - M_21 M_11^{-1} M_12 >= 0`` passively terminates the
    orthogonal high-order ``p=2`` complement.

    Provides BOTH:
    - Fast sparse-ABC-preconditioned GMRES (`solve_coupled`) using Rust `rayon` ACA/H2 matvecs
      (zero dense fill-in in the 3D volume LU, scales to large FE-BI surfaces);
    - Optional sparse-assembled `assemble_boundary_csr(freq_hz)` for direct-solver sweeps.
    """

    def __init__(
        self,
        topo: RWGMeshTopology,
        active_rwg_edges: np.ndarray,
        b_p1_free_dofs: np.ndarray,
        M_febi_surf_free: sparse.csr_matrix,
        n_aug: int,
        *,
        tol: float = 1e-5,
        eta: float = 0.8,
        leaf_size: int = 24,
        enable_h2: bool = True,
    ) -> None:
        self.topo = topo
        self.active_rwg_edges = np.ascontiguousarray(active_rwg_edges, dtype=np.int64)
        self.b_p1_dofs = np.ascontiguousarray(b_p1_free_dofs, dtype=np.int64)
        self.M_abc_equiv = M_febi_surf_free.tocsr()
        self.n_aug = int(n_aug)
        self.tol = float(tol)
        self.eta = float(eta)
        self.leaf_size = int(leaf_size)
        self.enable_h2 = bool(enable_h2)

        # Partition surface free DOFs into p=1 RWG edges (`b_p1`) and complementary p=2 (`b_ho`)
        touched = np.unique(self.M_abc_equiv.nonzero()[0]).astype(np.int64)
        p1_set = set(self.b_p1_dofs.tolist())
        self.b_ho_dofs = np.asarray(
            [int(d) for d in touched if int(d) not in p1_set], dtype=np.int64
        )
        self.b_all_dofs = np.concatenate([self.b_p1_dofs, self.b_ho_dofs])

        # Precompute exact L^2-orthogonal p=2 -> p=1 projection R_12 = M_11^{-1} M_12 & S_22
        self._M11 = self.M_abc_equiv[self.b_p1_dofs, :][:, self.b_p1_dofs].tocsc()
        self._M12 = self.M_abc_equiv[self.b_p1_dofs, :][:, self.b_ho_dofs].tocsc()
        self._M22 = self.M_abc_equiv[self.b_ho_dofs, :][:, self.b_ho_dofs].tocsc()
        if self.b_p1_dofs.size > 0:
            m11_r = self._M11.real.tocsc()
            m11_i32 = sparse.csc_matrix(
                (
                    np.ascontiguousarray(m11_r.data, dtype=np.float64),
                    np.ascontiguousarray(m11_r.indices, dtype=np.int32),
                    np.ascontiguousarray(m11_r.indptr, dtype=np.int32),
                ),
                shape=m11_r.shape,
            )
            self._M11_lu: Any = sparse.linalg.splu(m11_i32)
        else:
            self._M11_lu = None

        # Precompute sparse-friendly projection R_12 = M_11^{-1} M_12 (up to 4000 p=1 DOFs)
        # and Schur complement S_22 = M_22 - M_21 M_11^{-1} M_12 (keep dense S_22 <= 1500).
        self._R12_dense: np.ndarray | None = None
        self._S22_dense: np.ndarray | None = None
        if self.b_p1_dofs.size > 0 and self.b_ho_dofs.size > 0 and self.b_p1_dofs.size <= 4000:
            m12_d = self._M12.real.toarray()
            r12 = self._M11_lu.solve(m12_d) if self._M11_lu is not None else np.zeros_like(m12_d)
            self._R12_dense = np.ascontiguousarray(r12, dtype=np.float64)
            if self.b_p1_dofs.size <= 1500:
                s22 = self._M22.real.toarray() - (m12_d.T @ r12)
                s22 = 0.5 * (s22 + s22.T)
                self._S22_dense = np.ascontiguousarray(s22, dtype=np.float64)

        self.max_cached_freqs: int = 2
        self._op_cache: OrderedDict[int, RWGFEBIACAOperator] = OrderedDict()
        self._l_lu_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._y11_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._csr_cache: OrderedDict[int, sparse.csr_matrix] = OrderedDict()
        self._M12_T_csc: sparse.csc_matrix = self._M12.T.tocsc()
        self._inv_ell_act = 1.0 / np.maximum(
            self.topo.edge_lengths[self.active_rwg_edges], 1e-30
        )
        self._all_edges_active = (
            self.active_rwg_edges.size == self.topo.n_edges
            and bool(np.array_equal(self.active_rwg_edges, np.arange(self.topo.n_edges)))
        )
        self._dense_lu_threshold: int = 4000
        self.last_aca_stats: dict[str, Any] = {}

    def apply_U_T(self, v_or_V: np.ndarray) -> np.ndarray:
        """Apply exact Woodbury restriction ``U^T = [I_{n1}, M_{11}^{-1} M_{12}]`` to 1D or 2D."""
        arr = np.asarray(v_or_V, dtype=np.complex128)
        v1 = arr[self.b_p1_dofs]
        if self.b_ho_dofs.size == 0:
            return v1.copy()
        if self._R12_dense is not None:
            return np.asarray(v1 + self._R12_dense @ arr[self.b_ho_dofs], dtype=np.complex128)
        assert self._M11_lu is not None
        rhs12 = self._M12 @ arr[self.b_ho_dofs]
        corr = self._M11_lu.solve(rhs12.real) + 1j * self._M11_lu.solve(rhs12.imag)
        return np.asarray(v1 + corr, dtype=np.complex128)

    def apply_U(self, u: np.ndarray) -> np.ndarray:
        """Apply exact Woodbury prolongation ``U = [I_{n1}; M_{12}^T M_{11}^{-1}]`` to `(n1,)`."""
        uv = np.asarray(u, dtype=np.complex128).ravel()
        out = np.zeros(self.n_aug, dtype=np.complex128)
        out[self.b_p1_dofs] = uv
        if self.b_ho_dofs.size > 0:
            if self._R12_dense is not None:
                out[self.b_ho_dofs] = self._R12_dense.T @ uv
            else:
                assert self._M11_lu is not None
                z = self._M11_lu.solve(uv.real) + 1j * self._M11_lu.solve(uv.imag)
                out[self.b_ho_dofs] = self._M12_T_csc @ z
        return out

    def build_U_chunk(self, c0: int, c1: int) -> np.ndarray:
        """Build F-contiguous `(n_aug, c1 - c0)` complex128 slice of Woodbury factor ``U``."""
        n1 = int(self.b_p1_dofs.size)
        s0 = max(0, int(c0))
        s1 = min(n1, int(c1))
        m = s1 - s0
        U_blk = np.zeros((self.n_aug, m), dtype=np.complex128, order="F")
        if m <= 0:
            return U_blk
        U_blk[self.b_p1_dofs[s0:s1], np.arange(m)] = 1.0
        if self.b_ho_dofs.size > 0:
            if self._R12_dense is not None:
                U_blk[self.b_ho_dofs, :] = self._R12_dense[s0:s1, :].T
            else:
                assert self._M11_lu is not None
                e_blk = np.zeros((n1, m), dtype=np.float64)
                e_blk[s0:s1, :] = np.eye(m, dtype=np.float64)
                z_blk = self._M11_lu.solve(e_blk)
                U_blk[self.b_ho_dofs, :] = self._M12_T_csc @ z_blk
        return U_blk

    def clear_caches(self) -> None:
        """Release all bounded per-frequency FE-BI caches."""
        self._op_cache.clear()
        self._l_lu_cache.clear()
        self._y11_cache.clear()
        self._csr_cache.clear()

    def _lru_get(self, cache: OrderedDict[int, Any], key: int) -> Any:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val

    def _lru_set(self, cache: OrderedDict[int, Any], key: int, val: Any) -> None:
        limit = max(1, int(self.max_cached_freqs))
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)

    def build_sparse_W_m11(self) -> sparse.csc_matrix:
        """Build exact sparse `(n_aug, n1)` matrix `W = U M_11 = [M_11; M_12^T]` (complex128)."""
        n1 = int(self.b_p1_dofs.size)
        if n1 == 0:
            return sparse.csc_matrix((self.n_aug, 0), dtype=np.complex128)
        m11_coo = self._M11.tocoo()
        rows_l: list[np.ndarray] = [self.b_p1_dofs[m11_coo.row]]
        cols_l: list[np.ndarray] = [m11_coo.col.astype(np.int64, copy=False)]
        vals_l: list[np.ndarray] = [m11_coo.data.astype(np.complex128, copy=False)]
        if self.b_ho_dofs.size > 0 and self._M12_T_csc.nnz > 0:
            m12t_coo = self._M12_T_csc.tocoo()
            rows_l.append(self.b_ho_dofs[m12t_coo.row])
            cols_l.append(m12t_coo.col.astype(np.int64, copy=False))
            vals_l.append(m12t_coo.data.astype(np.complex128, copy=False))
        w_mat = sparse.coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(self.n_aug, n1),
            dtype=np.complex128,
        ).tocsc()
        w_mat.sum_duplicates()
        w_mat.sort_indices()
        return w_mat

    def apply_delta_y11(self, freq_hz: float, u: np.ndarray) -> np.ndarray:
        """Apply ``Delta Y_11(f) @ u = (Y_11(f) - j k0 M_11) @ u`` using cached dense/ACA."""
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        key = self._freq_key(freq_hz)
        y11_cached = self._lru_get(self._y11_cache, key)
        if y11_cached is not None:
            return np.asarray(
                y11_cached @ u - (1j * k0) * (self._M11 @ u),
                dtype=np.complex128,
            )
        return np.asarray(
            self._apply_y11_hmat(freq_hz, u) - (1j * k0) * (self._M11 @ u),
            dtype=np.complex128,
        )

    def get_delta_y11_dense(self, freq_hz: float) -> np.ndarray:
        """Return dense ``Delta Y_11(f) = Y_11(f) - j k0 M_11`` (caching `lu_L` for matvecs)."""
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        y11 = self.get_y11(freq_hz)
        return np.asarray(y11 - (1j * k0) * self._M11.toarray(), dtype=np.complex128)

    def _freq_key(self, freq_hz: float) -> int:
        return int(round(float(freq_hz)))

    def get_operator(self, freq_hz: float) -> RWGFEBIACAOperator:
        key = self._freq_key(freq_hz)
        op = self._lru_get(self._op_cache, key)
        if op is None:
            k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
            op = RWGFEBIACAOperator(
                self.topo,
                k0,
                tol=self.tol,
                eta=self.eta,
                leaf_size=self.leaf_size,
                build_k=True,
                enable_h2=self.enable_h2,
            )
            self._lru_set(self._op_cache, key, op)
            self.last_aca_stats = op.compression_stats()
        return op

    def get_y11(self, freq_hz: float) -> np.ndarray:
        key = self._freq_key(freq_hz)
        y11 = self._lru_get(self._y11_cache, key)
        if y11 is None:
            op = self.get_operator(freq_hz)
            y11, lu_L = op.assemble_symmetric_febi_admittance(
                active_edges=self.active_rwg_edges, return_l_lu=True
            )
            self._lru_set(self._y11_cache, key, y11)
            if lu_L is not None:
                self._lru_set(self._l_lu_cache, key, lu_L)
        return y11

    def _apply_y11_hmat(self, freq_hz: float, u1: np.ndarray) -> np.ndarray:
        """Apply exact ``Y_11(f) @ u1 = j k0 D_ell^{-1} (L + Q^T L^{-1} Q) D_ell^{-1} u1``
        using the Rust `rayon` ACA/H2 operator (`matvec_L` & `matvec_K`) directly!
        """
        key = self._freq_key(freq_hz)
        op = self.get_operator(freq_hz)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        _, g_cross = op.gram_matrices()

        m_act = self._inv_ell_act * u1
        if self._all_edges_active:
            m_full = m_act
        else:
            m_full = np.zeros(op.n_edges, dtype=np.complex128)
            m_full[self.active_rwg_edges] = m_act

        # L @ m_full via Rust rayon H-matrix!
        lm_full = op.matvec_L(m_full)
        # Q @ m_full = (0.5 G_cross - K) @ m_full via sparse G_cross + Rust rayon H-matrix K!
        qm_full = 0.5 * (g_cross @ m_full) - op.matvec_K(m_full)
        qm_act = qm_full if self._all_edges_active else qm_full[self.active_rwg_edges]

        # Solve L_act @ w = qm_act (cached LAPACK LU for n_act <= threshold, else H-matrix GMRES)
        n_act = int(self.active_rwg_edges.size)
        if n_act <= self._dense_lu_threshold:
            lu_pair = self._lru_get(self._l_lu_cache, key)
            if lu_pair is None:
                l_dense = op.to_dense_L()
                l_sub = (
                    l_dense
                    if self._all_edges_active
                    else l_dense[np.ix_(self.active_rwg_edges, self.active_rwg_edges)]
                )
                lu_pair = linalg.lu_factor(l_sub, check_finite=False)
                self._lru_set(self._l_lu_cache, key, lu_pair)
            w_act = np.asarray(
                linalg.lu_solve(lu_pair, qm_act, check_finite=False), dtype=np.complex128
            )
        else:
            from scipy.sparse.linalg import gmres

            if self._all_edges_active:
                l_linop = op.as_linear_operator_L()
            else:
                def _mv_act(v_act: np.ndarray) -> np.ndarray:
                    v_f = np.zeros(op.n_edges, dtype=np.complex128)
                    v_f[self.active_rwg_edges] = v_act
                    return op.matvec_L(v_f)[self.active_rwg_edges]

                l_linop = LinearOperator(
                    shape=(n_act, n_act),
                    matvec=_mv_act,
                    rmatvec=_mv_act,
                    dtype=np.complex128,
                )
            w_act_res, gmres_info = gmres(
                l_linop, qm_act, rtol=1e-10, atol=0.0, maxiter=max(200, n_act)
            )
            if gmres_info != 0:
                raise RuntimeError(
                    f"FE-BI H-matrix GMRES failed to converge on L_act "
                    f"(info={gmres_info}, n_act={n_act})"
                )
            w_act = np.asarray(w_act_res, dtype=np.complex128)

        if self._all_edges_active:
            w_full = w_act
        else:
            w_full = np.zeros(op.n_edges, dtype=np.complex128)
            w_full[self.active_rwg_edges] = w_act

        # Q^T @ w_full = (-0.5 G_cross - K) @ w_full (since G_cross^T = -G_cross and K^T = K!)
        qtw_full = -0.5 * (g_cross @ w_full) - op.matvec_K(w_full)
        tot_full = lm_full + qtw_full
        tot_act = tot_full if self._all_edges_active else tot_full[self.active_rwg_edges]
        return np.asarray((1j * k0) * (self._inv_ell_act * tot_act), dtype=np.complex128)

    def apply_boundary_matvec(self, freq_hz: float, x: np.ndarray) -> np.ndarray:
        """Apply exact ``Y_total(f) @ x`` without assembling a dense global boundary block."""
        xv = np.asarray(x, dtype=np.complex128).ravel()
        out = np.zeros(self.n_aug, dtype=np.complex128)
        if self.b_p1_dofs.size == 0:
            return out
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        x1 = xv[self.b_p1_dofs]
        x2 = xv[self.b_ho_dofs] if self.b_ho_dofs.size > 0 else np.zeros(0, dtype=np.complex128)

        # Project p=2 -> p=1: u1 = x1 + M_11^{-1} M_12 x2
        if self.b_ho_dofs.size > 0:
            if self._R12_dense is not None:
                u1 = x1 + self._R12_dense @ x2
            else:
                assert self._M11_lu is not None
                rhs_12 = self._M12 @ x2
                u1 = x1 + (
                    self._M11_lu.solve(rhs_12.real) + 1j * self._M11_lu.solve(rhs_12.imag)
                )
        else:
            u1 = x1

        # Apply exact Jin-Sheng FE-BI admittance via Rust rayon ACA/H2 operator!
        w1 = self._apply_y11_hmat(freq_hz, u1)
        out[self.b_p1_dofs] += w1

        # Adjoint projection R^T w1 + orthogonal high-order passive complement j k0 S_22 x2
        if self.b_ho_dofs.size > 0:
            if self._R12_dense is not None and self._S22_dense is not None:
                out[self.b_ho_dofs] += (self._R12_dense.T @ w1) + (1j * k0) * (
                    self._S22_dense @ x2
                )
            else:
                assert self._M11_lu is not None
                z1 = self._M11_lu.solve(w1.real) + 1j * self._M11_lu.solve(w1.imag)
                out[self.b_ho_dofs] += self._M12.T @ z1
                rhs_12 = self._M12 @ x2
                r12_x2 = self._M11_lu.solve(rhs_12.real) + 1j * self._M11_lu.solve(rhs_12.imag)
                out[self.b_ho_dofs] += (1j * k0) * (self._M22 @ x2 - self._M12.T @ r12_x2)
        return out

    def assemble_boundary_csr(self, freq_hz: float) -> sparse.csr_matrix:
        """Assemble exact ``Y_total(f)`` as a global `(n_aug, n_aug)` complex-symmetric CSR."""
        key = self._freq_key(freq_hz)
        cached = self._lru_get(self._csr_cache, key)
        if cached is not None:
            return cached
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        y11 = self.get_y11(freq_hz)
        n1 = int(self.b_p1_dofs.size)
        n2 = int(self.b_ho_dofs.size)
        if n2 > 0:
            if self._R12_dense is not None and self._S22_dense is not None:
                r12_use = self._R12_dense
                s22_use = self._S22_dense
            else:
                # P0-32: Never silently drop p=2 high-order boundary DOFs into a reflecting PMC!
                assert self._M11_lu is not None
                m12_d = self._M12.real.toarray()
                r12_use = np.ascontiguousarray(self._M11_lu.solve(m12_d), dtype=np.float64)
                s22_raw = self._M22.real.toarray() - (m12_d.T @ r12_use)
                s22_use = np.ascontiguousarray(0.5 * (s22_raw + s22_raw.T), dtype=np.float64)
            y12 = y11 @ r12_use
            y22 = (r12_use.T @ y12) + (1j * k0) * s22_use
            Y_blk = np.empty((n1 + n2, n1 + n2), dtype=np.complex128)
            Y_blk[:n1, :n1] = y11
            Y_blk[:n1, n1:] = y12
            Y_blk[n1:, :n1] = y12.T
            Y_blk[n1:, n1:] = 0.5 * (y22 + y22.T)
            dofs = self.b_all_dofs
        else:
            Y_blk = y11
            dofs = self.b_p1_dofs

        # Scatter non-negligible entries into global CSR
        max_abs = float(np.max(np.abs(Y_blk))) if Y_blk.size > 0 else 0.0
        nz_r, nz_c = np.nonzero(np.abs(Y_blk) > 1e-16 * max(max_abs, 1e-30))
        mat = sparse.csr_matrix(
            (Y_blk[nz_r, nz_c], (dofs[nz_r], dofs[nz_c])),
            shape=(self.n_aug, self.n_aug),
            dtype=np.complex128,
        )
        mat.sum_duplicates()
        self._lru_set(self._csr_cache, key, mat)
        return mat


__all__ = [
    "FEBIACACompressionStats",
    "FEBIACAOperator",
    "FEBIBoundaryCoupler",
    "RWGFEBIACAOperator",
    "RWGMeshTopology",
    "assemble_rwg_efie_mfie_gold_ref",
    "assemble_rwg_gram_matrices",
    "build_febi_aca_operator",
    "extract_rwg_topology",
    "wilton_tri_potentials_gold",
]
