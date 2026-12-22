"""Non-conjugate bilinear reaction products & complex-symmetry detection (Iron Rule 1).

High-frequency Maxwell/Helmholtz FEM/FDFD matrices with PML or dielectric loss are
complex-symmetric (A^T = A != A^H), NOT Hermitian. All variational functionals,
reciprocal adjoint gradients, and port reaction integrals MUST use `bilin_dot`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def bilin_dot(u: np.ndarray, v: np.ndarray) -> complex:
    """Compute strict non-conjugate bilinear inner product u^T v = sum(u_i * v_i).

    NEVER conjugates `u` or `v`. Raises ValueError on shape mismatch.
    """
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"Shape mismatch in bilin_dot: {u_arr.shape} vs {v_arr.shape}")
    return complex(np.sum(u_arr * v_arr, dtype=np.complex128))


def bilin_batch_dot(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Compute column-wise non-conjugate bilinear matrix U^T V without conjugation."""
    U_arr = np.asarray(U, dtype=np.complex128)
    V_arr = np.asarray(V, dtype=np.complex128)
    return U_arr.T @ V_arr


def check_complex_symmetry(
    A: sparse.spmatrix | np.ndarray, tol: float = 1e-12
) -> tuple[bool, float]:
    """Detect complex symmetry A^T = A (reciprocity) vs. non-reciprocal systems (e.g., ferrite).

    Returns
    -------
    is_symmetric : bool
        True iff ||A - A^T||_F / ||A||_F <= tol.
    rel_asymmetry : float
        Relative Frobenius asymmetry ratio.
    """
    if sparse.issparse(A):
        norm_a = float(sparse.linalg.norm(A, ord="fro"))
        if norm_a == 0.0:
            return True, 0.0
        diff = A - A.T
        rel_asym = float(sparse.linalg.norm(diff, ord="fro")) / norm_a
    else:
        arr = np.asarray(A)
        norm_a = float(np.linalg.norm(arr, ord="fro"))
        if norm_a == 0.0:
            return True, 0.0
        rel_asym = float(np.linalg.norm(arr - arr.T, ord="fro")) / norm_a
    return rel_asym <= tol, rel_asym
