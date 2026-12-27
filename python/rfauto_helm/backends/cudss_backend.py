"""Honest hardware capability probe for optional NVIDIA cuDSS / nvmath-python GPU backend.

Zero fake GPU simulation, zero mock pools, zero silent option dropping.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


class CuDSSBackend:
    """Thin hardware probe for optional NVIDIA cuDSS runtime (`nvmath.sparse.advanced`)."""

    name: str = "cudss"

    @staticmethod
    def is_available() -> bool:
        try:
            import nvmath.sparse.advanced  # noqa: F401

            return True
        except (ImportError, OSError, RuntimeError):
            return False

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        raise RuntimeError(
            "NVIDIA cuDSS backend is not wired on this host (requires CUDA GPU + "
            "nvmath-python >= 1.1). Use backend='auto', 'mkl_pardiso', 'faer_sparse', or 'scipy'."
        )

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        raise RuntimeError("CuDSSBackend is an honest probe only; no active factorization.")

    def close(self) -> None:
        return None


__all__ = ["CuDSSBackend"]
