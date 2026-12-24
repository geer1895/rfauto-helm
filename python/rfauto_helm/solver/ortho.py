"""Adaptive 3-tier BLAS-3 orthogonalization: CholeskyQR2 -> Shifted CholeskyQR3 -> QR fallback.

Iron Rule 5: Strictly preserves upper-triangular Hessenberg flag structure (0% lower-triangle
leakage) and machine orthogonality (~1e-15) up to kappa ~ 1e12-1e15. Muon / Newton-Schulz is
permanently banned.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.linalg import blas


def _gram_hermitian(X_f: np.ndarray) -> np.ndarray:
    """Zero-copy BLAS-3 Hermitian Gram matrix `X^H X` (no `.conj()` temporary allocation!)."""
    return np.asarray(blas.zgemm(1.0, X_f, X_f, trans_a=2), dtype=np.complex128)


def _chol_qr_step(X: np.ndarray, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Single (optionally shifted) CholeskyQR step using zero-copy BLAS-3 `zgemm`."""
    X_f = X if X.flags.f_contiguous else np.asfortranarray(X, dtype=np.complex128)
    G = _gram_hermitian(X_f)
    if shift > 0.0:
        G = G + shift * np.eye(G.shape[0], dtype=G.dtype)
    R = linalg.cholesky(G, lower=False, check_finite=False)
    Q = linalg.solve_triangular(R.T, X_f.T, lower=True, check_finite=False).T
    return np.asfortranarray(Q, dtype=np.complex128), R


def adaptive_cholesky_qr(
    A: np.ndarray,
    orth_tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute thin complex QR factorization A = Q R via CholeskyQR2 -> Shifted CholeskyQR3 -> QR.

    Returns (Q, R, method_used) where Q^H Q = I and R is upper triangular.
    """
    X = np.asfortranarray(A, dtype=np.complex128)
    n, k = X.shape
    if k == 0:
        return np.empty((n, 0), dtype=np.complex128), np.empty((0, 0), dtype=np.complex128), "empty"
    if k > n:
        raise ValueError(f"Expected tall-skinny matrix n >= k, got {(n, k)}")

    eye_k = np.eye(k, dtype=np.complex128)
    # Overflow/underflow-safe max-abs scaling (never squares entries like ||X||_F on ~1e200!)
    scale = float(np.max(np.abs(X)))
    if not np.isfinite(scale) or scale == 0.0:
        Q_hh, R_hh = linalg.qr(X, mode="economic", check_finite=False)
        return Q_hh, R_hh, "householder_qr"
    X_s = np.asfortranarray(X / scale, dtype=np.complex128)

    # Tier 1: CholeskyQR2 (4 tall-skinny BLAS-3 ops, covers kappa <= ~1e7-1e8)
    try:
        Q1, R1 = _chol_qr_step(X_s, shift=0.0)
        Q2, R2 = _chol_qr_step(Q1, shift=0.0)
        orth_err = float(np.linalg.norm(_gram_hermitian(Q2) - eye_k, ord="fro"))
        if np.isfinite(orth_err) and orth_err <= orth_tol:
            return Q2, (R2 @ R1) * scale, "cholesky_qr2"
    except linalg.LinAlgError:
        pass

    # Tier 2: Shifted CholeskyQR3 (6 BLAS-3 ops, stable up to kappa ~ 1e12-1e15)
    try:
        u = np.finfo(np.float64).eps
        norm_s = float(np.linalg.norm(X_s, ord="fro"))
        # Fukaya et al. safe shift on overflow-safe rescaled X_s
        shift = max(11.0 * (n * k + k * (k + 1)) * u * (norm_s**2), 1e-300)
        Q0, _R0 = _chol_qr_step(X_s, shift=shift)
        Q1, _R1 = _chol_qr_step(Q0, shift=0.0)
        Q2, _R2 = _chol_qr_step(Q1, shift=0.0)
        orth_err = float(np.linalg.norm(_gram_hermitian(Q2) - eye_k, ord="fro"))
        if np.isfinite(orth_err) and orth_err <= orth_tol:
            # Recover exact upper-triangular R = Q2^H X (zero lower-triangle leakage via triu)
            R_exact = np.triu(blas.zgemm(1.0, Q2, X_s, trans_a=2)) * scale
            return Q2, R_exact, "shifted_cholesky_qr3"
    except linalg.LinAlgError:
        pass

    # Tier 3: Householder QR fallback for rank-deficient / extreme cases
    Q_hh, R_hh = linalg.qr(X_s, mode="economic", check_finite=False)
    return Q_hh, R_hh * scale, "householder_qr"
