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
    n = int(A_csr.shape[0])
    diag = np.abs(A_csr.diagonal())
    if bool(np.any(diag <= eps)):
        row_inf = np.asarray(np.abs(A_csr).max(axis=1).toarray()).ravel()
        scale_ref = np.where(diag > eps, diag, np.maximum(row_inf, 1.0))
    else:
        scale_ref = diag
    d = (1.0 / np.sqrt(scale_ref)).astype(np.float64, copy=False)
    row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(A_csr.indptr))
    new_data = A_csr.data * (d[row_ids] * d[A_csr.indices])
    A_eq = sparse.csr_matrix(
        (new_data, A_csr.indices.copy(), A_csr.indptr.copy()),
        shape=A_csr.shape,
    )
    return A_eq, d
