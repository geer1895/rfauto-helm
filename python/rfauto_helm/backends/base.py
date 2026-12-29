"""Unified LinearBackend Protocol and Fortran column-major safety assertions."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from scipy import sparse


def assert_fortran_rhs(B: np.ndarray) -> np.ndarray:
    """Iron Rule 4: Enforce column-major layout (CUDSS_LAYOUT_COL_MAJOR) for multi-RHS arrays.

    Prevents cuDSS 1.0 from returning CUDSS_STATUS_SUCCESS while silently producing wrong
    solutions (relative error ~1.613) on C-contiguous 2D RHS inputs.
    """
    arr = np.asarray(B)
    if arr.ndim == 2 and not arr.flags.f_contiguous:
        raise ValueError(
            "Iron Rule 4 violation: multi-RHS matrix B must be Fortran column-major "
            "(B.flags.f_contiguous == True). Convert explicitly with np.asfortranarray(B)."
        )
    return arr


@runtime_checkable
class LinearBackend(Protocol):
    """Minimal contract for direct anchor factorization backends."""

    name: str

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None: ...

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray: ...

    def close(self) -> None: ...
