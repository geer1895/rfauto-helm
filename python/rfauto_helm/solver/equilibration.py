"""Symmetric diagonal equilibration D_r A D_c for high-contrast thin-copper FEM matrices."""

from __future__ import annotations

import numpy as np
from scipy import sparse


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
        row_inf = np.asarray(np.abs(A_csr).max(axis=1).toarray()).ravel()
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
