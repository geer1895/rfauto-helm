"""Zero-dependency CPU fallback backend using SciPy SuperLU."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


class SciPyFallbackBackend:
    name: str = "scipy"

    def __init__(self) -> None:
        self._lu: spla.SuperLU | None = None
        self._dtype: np.dtype = np.dtype(np.complex128)

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        del is_complex_symmetric  # SuperLU solves general LU
        self._dtype = np.dtype(np.complex64 if precision == "complex64" else np.complex128)
        A_csc = A.tocsc().astype(self._dtype, copy=False)
        self._lu = spla.splu(A_csc)

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if self._lu is None:
            raise RuntimeError("factorize() must be called before solve().")
        rhs = np.asarray(B, dtype=self._dtype)
        trans = "T" if transpose else "N"  # Strict non-conjugate transpose ("T", never "H")
        return self._lu.solve(rhs, trans=trans).astype(np.complex128, copy=False)
