"""Symmetric diagonal & multi-step Ruiz equilibration for high-contrast FEM matrices."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _csr_row_inf_norm_values(
    abs_data: np.ndarray, indptr: np.ndarray, n: int
) -> np.ndarray:
    """Vectorized CSR row infinity norm `max_j |A_ij|` with zero dense conversion."""
    out = np.zeros(n, dtype=np.float64)
    if abs_data.size == 0 or n == 0:
        return out
    counts = np.diff(indptr)
    non_empty = counts > 0
    if bool(np.all(non_empty)):
        return np.maximum.reduceat(abs_data, indptr[:-1])
    if bool(np.any(non_empty)):
        out[non_empty] = np.maximum.reduceat(abs_data, indptr[:-1][non_empty])
    return out


def csr_dynamic_range_ratio(A: sparse.spmatrix, eps: float = 1e-30) -> float:
    """Compute pre-equilibration row-infinity dynamic range `max(r) / max(min_pos(r), eps)`."""
    A_csr = A.tocsr()
    n = int(A_csr.shape[0])
    if n == 0 or A_csr.nnz == 0:
        return 1.0
    row_inf = _csr_row_inf_norm_values(np.abs(A_csr.data), A_csr.indptr, n)
    pos_mask = np.isfinite(row_inf) & (row_inf > eps)
    if not bool(np.any(pos_mask)):
        return 1.0
    r_pos = row_inf[pos_mask]
    return float(np.max(r_pos) / max(float(np.min(r_pos)), float(eps)))


def symmetric_diagonal_equilibrate(
    A: sparse.spmatrix,
    eps: float = 1e-30,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Apply symmetric diagonal scaling A_eq = D A D where D_ii = 1 / sqrt(|A_ii|).

    Preserves complex symmetry (A^T = A => A_eq^T = A_eq) while compressing 10^5-10^6
    thin-foil dynamic range before complex64 anchor factorization.
    Uses vectorized CSR coefficient scaling (zero sparse matrix multiplication overhead).
    """
    A_csr = A.tocsr()
    if A_csr.ndim != 2 or A_csr.shape[0] != A_csr.shape[1]:
        raise ValueError(
            f"symmetric_diagonal_equilibrate requires square matrix, got {A_csr.shape}"
        )
    n = int(A_csr.shape[0])
    if n == 0:
        return A_csr.copy(), np.empty(0, dtype=np.float64)
    diag = np.abs(A_csr.diagonal())
    if bool(np.any(diag <= eps)) or not bool(np.all(np.isfinite(diag))):
        row_inf = _csr_row_inf_norm_values(np.abs(A_csr.data), A_csr.indptr, n)
        valid_diag = np.isfinite(diag) & (diag > eps)
        fallback = np.where(np.isfinite(row_inf) & (row_inf > eps), row_inf, 1.0)
        scale_ref = np.where(valid_diag, diag, fallback)
    else:
        scale_ref = diag
    # Bound diagonal scaling factors inside safe complex64/float32 dynamic range (~1e-18..1e18)
    scale_ref = np.clip(scale_ref, 1.0e-36, 1.0e36)
    d = (1.0 / np.sqrt(scale_ref)).astype(np.float64, copy=False)
    row_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(A_csr.indptr))
    new_data = A_csr.data * (d[row_ids] * d[A_csr.indices])
    A_eq = sparse.csr_matrix(
        (new_data, A_csr.indices.copy(), A_csr.indptr.copy()),
        shape=A_csr.shape,
    )
    return A_eq, d


def symmetric_ruiz_equilibrate(
    A: sparse.spmatrix,
    n_iters: int = 4,
    eps: float = 1e-30,
) -> tuple[sparse.csr_matrix, np.ndarray, float]:
    """Multi-step symmetric Ruiz infinity-norm equilibration ``A_eq = D A D``.

    Uses purely vectorized CSR row-infinity norms (zero dense conversion) and strictly
    preserves complex symmetry ``A^T = A => A_eq^T = A_eq``. Returns ``(A_eq, d_scale, dyn_ratio)``
    where ``dyn_ratio`` is the pre-equilibration row-infinity dynamic range ratio
    ``max(row_inf) / max(min_pos(row_inf), eps)``.
    """
    A_csr = A.tocsr()
    if A_csr.ndim != 2 or A_csr.shape[0] != A_csr.shape[1]:
        raise ValueError(
            f"symmetric_ruiz_equilibrate requires square matrix, got {A_csr.shape}"
        )
    n = int(A_csr.shape[0])
    if n == 0:
        return A_csr.copy(), np.empty(0, dtype=np.float64), 1.0
    if A_csr.nnz == 0:
        return A_csr.copy(), np.ones(n, dtype=np.float64), 1.0

    abs_data = np.abs(A_csr.data).astype(np.float64, copy=True)
    row_inf0 = _csr_row_inf_norm_values(abs_data, A_csr.indptr, n)
    pos_mask0 = np.isfinite(row_inf0) & (row_inf0 > eps)
    if bool(np.any(pos_mask0)):
        r_pos0 = row_inf0[pos_mask0]
        dyn_ratio = float(np.max(r_pos0) / max(float(np.min(r_pos0)), float(eps)))
    else:
        dyn_ratio = 1.0

    row_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(A_csr.indptr))
    col_ids = A_csr.indices
    d = np.ones(n, dtype=np.float64)
    n_steps = max(int(n_iters), 0)
    for step in range(n_steps):
        r_inf = row_inf0 if step == 0 else _csr_row_inf_norm_values(abs_data, A_csr.indptr, n)
        valid = np.isfinite(r_inf) & (r_inf > eps)
        scale_ref = np.where(valid, r_inf, 1.0)
        scale_ref = np.clip(scale_ref, 1.0e-36, 1.0e36)
        step_d = 1.0 / np.sqrt(scale_ref)
        d_cand = d * step_d
        # Clamp cumulative scaling within safe complex64/float64 bounds [1e-18, 1e18]
        d_clamped = np.clip(d_cand, 1.0e-18, 1.0e18)
        eff_step = d_clamped / d
        d = d_clamped
        if step + 1 < n_steps:
            abs_data *= eff_step[row_ids] * eff_step[col_ids]

    new_data = A_csr.data * (d[row_ids] * d[col_ids])
    A_eq = sparse.csr_matrix(
        (new_data, A_csr.indices.copy(), A_csr.indptr.copy()),
        shape=A_csr.shape,
    )
    return A_eq, d, dyn_ratio
