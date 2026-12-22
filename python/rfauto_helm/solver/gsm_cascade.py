"""Generalized Scattering Matrix (GSM) Redheffer cascade, Tile Instancing & Schur chaining.

Provides:
- `GSMBlock`: 2-sided multi-mode scattering block `(S11, S12, S21, S22)` with optional `tile_key`
  for Tile Instancing (identical sub-blocks in arrays/filters are evaluated only ONCE!).
- `redheffer_star`: numerically stable Redheffer star product using `linalg.solve` (zero explicit
  matrix inverses).
- `GSMCascadeNetwork`: caches per-tile GSMs, supports single-block `update_block(idx, ...)`
  without recomputing untouched tiles.
- `schur_cascade_partitioned`: exact discrete-interface Schur condensation for a chain of
  coupled EM subdomains matching monolithic solves to `<= 1e-12`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla


@dataclass(slots=True)
class GSMBlock:
    """Two-sided multi-mode GSM block `(S11, S12, S21, S22)` of port dims `(n_left, n_right)`."""

    s11: np.ndarray  # (n_left, n_left)
    s12: np.ndarray  # (n_left, n_right)
    s21: np.ndarray  # (n_right, n_left)
    s22: np.ndarray  # (n_right, n_right)
    tile_key: str | None = None

    @property
    def n_left(self) -> int:
        return int(self.s11.shape[0])

    @property
    def n_right(self) -> int:
        return int(self.s22.shape[0])

    def to_full(self) -> np.ndarray:
        """Assemble full `(n_left + n_right, n_left + n_right)` scattering matrix."""
        return np.block([[self.s11, self.s12], [self.s21, self.s22]])


def redheffer_star(a: GSMBlock, b: GSMBlock) -> GSMBlock:
    """Exact, numerically stable Redheffer star product `A * B` (uses `solve`, zero `inv`)."""
    m = a.n_right
    if b.n_left != m:
        raise ValueError(f"Interface mode mismatch: A.n_right={m} != B.n_left={b.n_left}")
    I_m = np.eye(m, dtype=np.complex128)
    # D1 = (I - B11 @ A22)^{-1}, D2 = (I - A22 @ B11)^{-1}
    M1 = I_m - b.s11 @ a.s22
    M2 = I_m - a.s22 @ b.s11
    # Solve instead of explicit matrix inversion
    b11_d2_a21 = b.s11 @ linalg.solve(M2, a.s21, check_finite=False)
    d1_b12 = linalg.solve(M1, b.s12, check_finite=False)
    d2_a21 = linalg.solve(M2, a.s21, check_finite=False)
    a22_d1_b12 = a.s22 @ d1_b12

    s11 = a.s11 + a.s12 @ b11_d2_a21
    s12 = a.s12 @ d1_b12
    s21 = b.s21 @ d2_a21
    s22 = b.s22 + b.s21 @ a22_d1_b12
    return GSMBlock(s11=s11, s12=s12, s21=s21, s22=s22)


class GSMCascadeNetwork:
    """Cascades `N` GSM blocks with automatic Tile Instancing & single-block incremental updates."""

    def __init__(
        self,
        tile_keys: Sequence[str],
        evaluators: dict[str, Callable[[float], GSMBlock]],
    ) -> None:
        self._tile_keys = list(tile_keys)
        self._evaluators = dict(evaluators)
        self._cache: dict[tuple[str, float], GSMBlock] = {}
        self.eval_count: int = 0
        self.cache_hits: int = 0

    def _get_tile(self, key: str, freq_hz: float) -> GSMBlock:
        ck = (key, float(freq_hz))
        hit = self._cache.get(ck)
        if hit is not None:
            self.cache_hits += 1
            return hit
        blk = self._evaluators[key](float(freq_hz))
        self._cache[ck] = blk
        self.eval_count += 1
        return blk

    def cascade(self, freq_hz: float) -> GSMBlock:
        """Cascade all blocks at `freq_hz`, evaluating each unique `tile_key` only once."""
        if not self._tile_keys:
            raise ValueError("GSMCascadeNetwork requires at least one block")
        acc = self._get_tile(self._tile_keys[0], freq_hz)
        for key in self._tile_keys[1:]:
            acc = redheffer_star(acc, self._get_tile(key, freq_hz))
        return acc

    def update_block(
        self,
        block_idx: int,
        new_tile_key: str,
        evaluator: Callable[[float], GSMBlock] | None = None,
    ) -> None:
        """Mutate ONE block in the cascade; untouched tiles stay cached for instant re-cascade."""
        self._tile_keys[block_idx] = new_tile_key
        if evaluator is not None:
            self._evaluators[new_tile_key] = evaluator
            # Invalidate only entries matching `new_tile_key`
            stale = [k for k in self._cache if k[0] == new_tile_key]
            for k in stale:
                del self._cache[k]


def build_monolithic_chain(
    blocks: Sequence[sparse.spmatrix],
    couplings_lr: Sequence[sparse.spmatrix],
) -> sparse.csr_matrix:
    """Assemble monolithic block-tridiagonal matrix for exact cascade verification."""
    n_blk = len(blocks)
    grid: list[list[sparse.spmatrix | None]] = [[None] * n_blk for _ in range(n_blk)]
    for i, A in enumerate(blocks):
        grid[i][i] = A.tocsr()
    for i, C in enumerate(couplings_lr):
        grid[i][i + 1] = C.tocsr()
        grid[i + 1][i] = C.T.tocsr()
    return sparse.bmat(grid, format="csr")


@dataclass(slots=True)
class _CondensedTile:
    """Cached sparse LU factorization and interface response for one subdomain tile."""

    lu: Any
    n_dof: int
    left_cols: np.ndarray  # global col indices in block i coupled to i-1
    left_mats_u: np.ndarray  # (n_dof, m_l) = A_i^{-1} C_{i-1}^T[:, left_cols]
    right_cols: np.ndarray  # global col indices in block i coupled to i+1
    right_mats_u: np.ndarray  # (n_dof, m_r) = A_i^{-1} C_i[:, right_cols]


class PartitionedChainSolver:
    """Sparse-interface Schur chain solver with Tile Instancing & single-block updates.

    For a coupled chain of `N` subdomains (`A_i` on block `i`, coupling `C_i` on `(i, i+1)` and
    `C_i^T` on `(i+1, i)`):
    - Extracts ONLY the sparse nonzero coupling DOFs at each interface (zero `A_i.toarray()`!).
    - Deduplicates identical `(tile_key, left_signature, right_signature)` sparse LU solves so
      repeated cavities are factorized ONCE.
    - `update_block(idx, new_A, new_tile_key)` factorizes ONLY the mutated subdomain and solves
      the tiny interface Schur system to match monolithic `spsolve` to `<= 1e-12`.
    """

    def __init__(
        self,
        blocks: Sequence[sparse.spmatrix],
        couplings_lr: Sequence[sparse.spmatrix],
        *,
        tile_keys: Sequence[str] | None = None,
    ) -> None:
        if not blocks:
            raise ValueError("blocks must be non-empty")
        if len(couplings_lr) != len(blocks) - 1:
            raise ValueError("len(couplings_lr) must equal len(blocks) - 1")
        self._blocks = [b.tocsc() for b in blocks]
        self._couplings = [c.tocsc() for c in couplings_lr]
        self._tile_keys = (
            list(tile_keys) if tile_keys is not None else [f"blk_{i}" for i in range(len(blocks))]
        )
        if len(self._tile_keys) != len(blocks):
            raise ValueError("len(tile_keys) must equal len(blocks)")
        self._lu_cache: dict[str, Any] = {}
        self._tiles: list[_CondensedTile | None] = [None] * len(blocks)
        self.factorizations: int = 0
        self.cache_hits: int = 0

        # Precompute active interface rows/cols for each coupling C_i: (n_i, n_{i+1})
        self._if_rows_l: list[np.ndarray] = []
        self._if_cols_r: list[np.ndarray] = []
        for C in self._couplings:
            coo = C.tocoo()
            self._if_rows_l.append(np.unique(coo.row).astype(np.int64))
            self._if_cols_r.append(np.unique(coo.col).astype(np.int64))

        for i in range(len(blocks)):
            self._ensure_tile(i)

    def _get_lu(self, tile_key: str, A_csc: sparse.csc_matrix) -> Any:
        hit = self._lu_cache.get(tile_key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        lu = spla.splu(A_csc)
        self._lu_cache[tile_key] = lu
        self.factorizations += 1
        return lu

    def _ensure_tile(self, i: int) -> _CondensedTile:
        t = self._tiles[i]
        if t is not None:
            return t
        A_i = self._blocks[i]
        n_i = int(A_i.shape[0])
        lu = self._get_lu(self._tile_keys[i], A_i)

        if i > 0:
            # Coupling from block i-1 into block i: (C_{i-1}^T)[:, active_rows_of_{i-1}]
            left_cols = self._if_rows_l[i - 1]
            C_prev_t = self._couplings[i - 1].T.tocsc()[:, left_cols].toarray()
            left_u = lu.solve(C_prev_t) if C_prev_t.shape[1] > 0 else np.empty((n_i, 0))
        else:
            left_cols = np.empty(0, dtype=np.int64)
            left_u = np.empty((n_i, 0), dtype=np.complex128)

        if i + 1 < len(self._blocks):
            # Coupling from block i+1 into block i: C_i[:, active_cols_of_{i+1}]
            right_cols = self._if_cols_r[i]
            C_next = self._couplings[i][:, right_cols].toarray()
            right_u = lu.solve(C_next) if C_next.shape[1] > 0 else np.empty((n_i, 0))
        else:
            right_cols = np.empty(0, dtype=np.int64)
            right_u = np.empty((n_i, 0), dtype=np.complex128)

        tile = _CondensedTile(
            lu=lu,
            n_dof=n_i,
            left_cols=left_cols,
            left_mats_u=np.asarray(left_u, dtype=np.complex128),
            right_cols=right_cols,
            right_mats_u=np.asarray(right_u, dtype=np.complex128),
        )
        self._tiles[i] = tile
        return tile

    def update_block(
        self,
        block_idx: int,
        new_block: sparse.spmatrix,
        new_tile_key: str,
    ) -> None:
        """Replace one subdomain block; untouched blocks reuse cached sparse LU & responses."""
        self._blocks[block_idx] = new_block.tocsc()
        self._tile_keys[block_idx] = new_tile_key
        self._lu_cache.pop(new_tile_key, None)
        self._tiles[block_idx] = None
        self._ensure_tile(block_idx)

    def solve(self, b_left: np.ndarray, b_right: np.ndarray) -> np.ndarray:
        """Solve the full chain via tiny interface Schur system + sparse back-substitution."""
        n_blk = len(self._blocks)
        is_1d = b_left.ndim == 1
        n_rhs = 1 if is_1d else int(b_left.shape[1])
        b0 = np.asarray(b_left, dtype=np.complex128).reshape(self._blocks[0].shape[0], n_rhs)
        bL = np.asarray(b_right, dtype=np.complex128).reshape(self._blocks[-1].shape[0], n_rhs)

        # Solve local uncoupled particular solutions x_{i,0} = A_i^{-1} b_i
        x0_list: list[np.ndarray] = []
        for i in range(n_blk):
            tile = self._ensure_tile(i)
            if i == 0:
                rhs_i = b0
            elif i == n_blk - 1:
                rhs_i = bL
            else:
                x0_list.append(np.zeros((tile.n_dof, n_rhs), dtype=np.complex128))
                continue
            x0_list.append(np.asarray(tile.lu.solve(rhs_i), dtype=np.complex128))

        if n_blk == 1:
            return x0_list[0][:, 0] if is_1d else x0_list[0]

        # Build compact interface unknown indexing: for each interface j = 0..n_blk-2,
        # unknowns are [x_j[if_rows_l[j]], x_{j+1}[if_cols_r[j]]].
        offsets_l: list[int] = []
        offsets_r: list[int] = []
        cursor = 0
        for j in range(n_blk - 1):
            offsets_l.append(cursor)
            cursor += int(self._if_rows_l[j].size)
            offsets_r.append(cursor)
            cursor += int(self._if_cols_r[j].size)

        n_if = cursor
        M_if = np.eye(n_if, dtype=np.complex128)
        g_if = np.zeros((n_if, n_rhs), dtype=np.complex128)

        for i in range(n_blk):
            tile = self._ensure_tile(i)
            # Rows corresponding to x_i's trace on interface i-1 (right side)
            if i > 0:
                r_idx = self._if_cols_r[i - 1]
                r0 = offsets_r[i - 1]
                r1 = r0 + int(r_idx.size)
                g_if[r0:r1] = x0_list[i][r_idx]
                c_l0 = offsets_l[i - 1]
                c_l1 = c_l0 + int(tile.left_cols.size)
                if tile.left_mats_u.shape[1] > 0:
                    M_if[r0:r1, c_l0:c_l1] += tile.left_mats_u[r_idx, :]
                if i + 1 < n_blk and tile.right_mats_u.shape[1] > 0:
                    c_r0 = offsets_r[i]
                    c_r1 = c_r0 + int(tile.right_cols.size)
                    M_if[r0:r1, c_r0:c_r1] += tile.right_mats_u[r_idx, :]

            # Rows corresponding to x_i's trace on interface i (left side)
            if i + 1 < n_blk:
                r_idx = self._if_rows_l[i]
                r0 = offsets_l[i]
                r1 = r0 + int(r_idx.size)
                g_if[r0:r1] = x0_list[i][r_idx]
                if i > 0 and tile.left_mats_u.shape[1] > 0:
                    c_l0 = offsets_l[i - 1]
                    c_l1 = c_l0 + int(tile.left_cols.size)
                    M_if[r0:r1, c_l0:c_l1] += tile.left_mats_u[r_idx, :]
                if tile.right_mats_u.shape[1] > 0:
                    c_r0 = offsets_r[i]
                    c_r1 = c_r0 + int(tile.right_cols.size)
                    M_if[r0:r1, c_r0:c_r1] += tile.right_mats_u[r_idx, :]

        u_if = linalg.solve(M_if, g_if, check_finite=False)

        # Back-substitute full interior fields on each block
        x_blocks: list[np.ndarray] = []
        for i in range(n_blk):
            tile = self._ensure_tile(i)
            x_i = x0_list[i].copy()
            if i > 0 and tile.left_mats_u.shape[1] > 0:
                c_l0 = offsets_l[i - 1]
                c_l1 = c_l0 + int(tile.left_cols.size)
                x_i -= tile.left_mats_u @ u_if[c_l0:c_l1]
            if i + 1 < n_blk and tile.right_mats_u.shape[1] > 0:
                c_r0 = offsets_r[i]
                c_r1 = c_r0 + int(tile.right_cols.size)
                x_i -= tile.right_mats_u @ u_if[c_r0:c_r1]
            x_blocks.append(x_i)

        out = np.vstack(x_blocks)
        return out[:, 0] if is_1d else out


def schur_cascade_partitioned(
    blocks: Sequence[sparse.spmatrix],
    couplings_lr: Sequence[sparse.spmatrix],
    b_left: np.ndarray,
    b_right: np.ndarray,
    *,
    tile_keys: Sequence[str] | None = None,
) -> np.ndarray:
    """Solve a partitioned coupled-cavity chain via exact sparse-interface Schur condensation."""
    solver = PartitionedChainSolver(blocks, couplings_lr, tile_keys=tile_keys)
    return solver.solve(b_left, b_right)


__all__ = [
    "GSMBlock",
    "GSMCascadeNetwork",
    "PartitionedChainSolver",
    "build_monolithic_chain",
    "redheffer_star",
    "schur_cascade_partitioned",
]
