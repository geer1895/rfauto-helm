"""Exact full-term reciprocal & non-reciprocal adjoint sensitivity engine (Iron Rules 1 & 9).

Formula (strictly non-conjugate bilinear transpose, NEVER `.vdot` or Hermitian conjugate):
    dS_{ji} / dtheta = (dC_j^T / dtheta) X_i + Y_j^T (dB_i / dtheta - (dA / dtheta) X_i)
where:
- For reciprocal systems (`A^T = A`), `Y_j = X_j` (zero extra linear solve!).
- For non-reciprocal systems (`A^T != A`), `Y_j` MUST satisfy the transposed adjoint `A^T Y = C`.
- Explicitly includes port excitation & observation derivative terms `dB_dtheta`, `dC_dtheta`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import check_complex_symmetry


def compute_s_sensitivities(
    A: sparse.spmatrix | np.ndarray,
    B: np.ndarray,
    C_obs: np.ndarray,
    X_fwd: np.ndarray,
    dA_dtheta: sparse.spmatrix | np.ndarray,
    *,
    dB_dtheta: np.ndarray | None = None,
    dC_dtheta: np.ndarray | None = None,
    Y_adj: np.ndarray | None = None,
    is_complex_symmetric: bool | None = None,
    symmetry_tol: float = 1e-12,
) -> np.ndarray:
    """Compute exact `(n_obs, n_exc)` sensitivity matrix `dS / dtheta`."""
    B_mat = np.asarray(B, dtype=np.complex128)
    C_mat = np.asarray(C_obs, dtype=np.complex128)
    X_mat = np.asarray(X_fwd, dtype=np.complex128)
    if B_mat.ndim == 1:
        B_mat = B_mat[:, np.newaxis]
    if C_mat.ndim == 1:
        C_mat = C_mat[:, np.newaxis]
    if X_mat.ndim == 1:
        X_mat = X_mat[:, np.newaxis]

    if is_complex_symmetric is None:
        is_sym, _ = check_complex_symmetry(A, tol=symmetry_tol)
    else:
        is_sym = bool(is_complex_symmetric)

    if Y_adj is not None:
        Y_mat = np.asarray(Y_adj, dtype=np.complex128)
        if Y_mat.ndim == 1:
            Y_mat = Y_mat[:, np.newaxis]
    elif is_sym and B_mat.shape == C_mat.shape and np.allclose(B_mat, C_mat, atol=1e-14):
        # Free reciprocal adjoint!
        Y_mat = X_mat
    else:
        # Explicit transposed adjoint solve A^T Y = C (NEVER A^H!)
        if sparse.issparse(A):
            A_sp: sparse.spmatrix = A
            Y_raw = spla.spsolve(A_sp.T.tocsc(), C_mat)
        else:
            Y_raw = np.linalg.solve(np.asarray(A).T, C_mat)
        Y_mat = np.asarray(Y_raw, dtype=np.complex128)
        if Y_mat.ndim == 1:
            Y_mat = Y_mat[:, np.newaxis]

    residual_deriv = -(dA_dtheta @ X_mat)
    if dB_dtheta is not None:
        dB_mat = np.asarray(dB_dtheta, dtype=np.complex128)
        if dB_mat.ndim == 1:
            dB_mat = dB_mat[:, np.newaxis]
        residual_deriv = residual_deriv + dB_mat

    # Non-conjugate bilinear reaction: Y^T (dB - dA X)
    dS = Y_mat.T @ residual_deriv
    if dC_dtheta is not None:
        dC_mat = np.asarray(dC_dtheta, dtype=np.complex128)
        if dC_mat.ndim == 1:
            dC_mat = dC_mat[:, np.newaxis]
        dS = dS + (dC_mat.T @ X_mat)
    return np.asarray(dS, dtype=np.complex128)


__all__ = ["compute_s_sensitivities"]
