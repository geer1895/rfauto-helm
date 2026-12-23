"""Exact full-term reciprocal & non-reciprocal adjoint sensitivity engine (Iron Rules 1 & 9).

Formula (strictly non-conjugate bilinear transpose, NEVER `.vdot` or Hermitian conjugate):
    dS_{ji} / dtheta = (dC_j^T / dtheta) X_i + Y_j^T (dB_i / dtheta - (dA / dtheta) X_i)
where:
- Reciprocity is ALWAYS verified via `||A - A^T||_F / ||A||_F <= symmetry_tol` (`1e-12`).
- For genuinely reciprocal systems (`A^T = A` and `B == C`), `Y_j = X_j` (zero extra solve).
- For non-reciprocal systems (`||A - A^T||_F / ||A||_F > symmetry_tol`, e.g. Polder ferrite),
  the reciprocal shortcut is UNCONDITIONALLY disabled and `Y_j` is explicitly solved via the
  non-conjugate transposed adjoint equation `A^T Y = C` (NEVER `A^H Y = C`!).
- Explicitly includes port excitation & observation derivative terms `dB_dtheta`, `dC_dtheta`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import check_complex_symmetry


def compute_s_sensitivities_audited(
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
) -> dict[str, Any]:
    """Compute exact `(n_obs, n_exc)` `dS / dtheta` plus full non-reciprocal audit metadata."""
    B_mat = np.asarray(B, dtype=np.complex128)
    C_mat = np.asarray(C_obs, dtype=np.complex128)
    X_mat = np.asarray(X_fwd, dtype=np.complex128)
    if B_mat.ndim == 1:
        B_mat = B_mat[:, np.newaxis]
    if C_mat.ndim == 1:
        C_mat = C_mat[:, np.newaxis]
    if X_mat.ndim == 1:
        X_mat = X_mat[:, np.newaxis]

    # Iron Rule 1 (W10 hard guard): ALWAYS verify actual ||A - A^T||_F / ||A||_F!
    # A caller passing is_complex_symmetric=True on a non-reciprocal matrix CANNOT override this.
    actual_is_sym, rel_asym = check_complex_symmetry(A, tol=symmetry_tol)
    is_sym = actual_is_sym if is_complex_symmetric is None else (
        actual_is_sym and bool(is_complex_symmetric)
    )

    used_transposed_solve = False
    used_reciprocal_shortcut = False
    if Y_adj is not None:
        Y_mat = np.asarray(Y_adj, dtype=np.complex128)
        if Y_mat.ndim == 1:
            Y_mat = Y_mat[:, np.newaxis]
    elif is_sym and B_mat.shape == C_mat.shape and np.allclose(B_mat, C_mat, atol=1e-14):
        # Free reciprocal adjoint (verified A^T == A and B == C)!
        Y_mat = X_mat
        used_reciprocal_shortcut = True
    else:
        # Explicit non-conjugate transposed adjoint solve A^T Y = C (NEVER A^H!)
        if sparse.issparse(A):
            A_sp: sparse.spmatrix = A
            Y_raw = spla.spsolve(A_sp.T.tocsc(), C_mat)
        else:
            Y_raw = np.linalg.solve(np.asarray(A).T, C_mat)
        Y_mat = np.asarray(Y_raw, dtype=np.complex128)
        if Y_mat.ndim == 1:
            Y_mat = Y_mat[:, np.newaxis]
        used_transposed_solve = True

    residual_deriv = -(dA_dtheta @ X_mat)
    if dB_dtheta is not None:
        dB_mat = np.asarray(dB_dtheta, dtype=np.complex128)
        if dB_mat.ndim == 1:
            dB_mat = dB_mat[:, np.newaxis]
        residual_deriv = residual_deriv + dB_mat

    # Strictly non-conjugate bilinear reaction: Y^T (dB - dA X)
    dS = Y_mat.T @ residual_deriv
    if dC_dtheta is not None:
        dC_mat = np.asarray(dC_dtheta, dtype=np.complex128)
        if dC_mat.ndim == 1:
            dC_mat = dC_mat[:, np.newaxis]
        dS = dS + (dC_mat.T @ X_mat)

    return {
        "dS": np.asarray(dS, dtype=np.complex128),
        "is_reciprocal": bool(actual_is_sym),
        "rel_asymmetry": float(rel_asym),
        "used_reciprocal_shortcut": used_reciprocal_shortcut,
        "used_transposed_adjoint": used_transposed_solve,
        "Y_adj": Y_mat,
    }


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
    res = compute_s_sensitivities_audited(
        A,
        B,
        C_obs,
        X_fwd,
        dA_dtheta,
        dB_dtheta=dB_dtheta,
        dC_dtheta=dC_dtheta,
        Y_adj=Y_adj,
        is_complex_symmetric=is_complex_symmetric,
        symmetry_tol=symmetry_tol,
    )
    return np.asarray(res["dS"], dtype=np.complex128)


__all__ = ["compute_s_sensitivities", "compute_s_sensitivities_audited"]
