"""Pure-Rust MIT `faer` multi-threaded sparse LU backend with symbolic factorization reuse.

Works portably across Intel, AMD, Apple Silicon (M1-M4), and ARM64 servers with zero
external MKL or OpenMP dependency. Strictly honors Iron Rule 1 (`transpose=True` solves
non-conjugate `A^T x = b` via `Conj::No`, NEVER `A^H x = b`).
"""

from __future__ import annotations

import threading

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs


def _is_faer_available() -> bool:
    try:
        from rfauto_helm import _helm_core

        return hasattr(_helm_core, "FaerSparseSymbolicPool")
    except ImportError:
        return False


class FaerPoolSlot:
    """Lightweight handle pointing to one factorized slot inside `FaerSymbolicPool`."""

    name: str = "faer_sparse"

    def __init__(self, pool: FaerSymbolicPool, slot_id: int) -> None:
        self._pool = pool
        self._slot_id = int(slot_id)

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex128",
    ) -> None:
        del A, is_complex_symmetric, precision
        raise RuntimeError("FaerPoolSlot is pre-factorized; use pool.factorize_values().")

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        return self._pool.solve_slot(self._slot_id, B, transpose=transpose)


class FaerSymbolicPool:
    """Reusable pure-Rust `faer` CSC symbolic LU factorization pool."""

    def __init__(
        self,
        nrows: int,
        ncols: int,
        col_ptr: np.ndarray,
        row_idx: np.ndarray,
        *,
        precision: str = "complex128",
        max_live_slots: int = 2,
    ) -> None:
        from rfauto_helm import _helm_core

        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._precision = precision
        self._max_live_slots = max(1, int(max_live_slots))
        self._lock = threading.Lock()
        self._closed = False
        self._pool = _helm_core.FaerSparseSymbolicPool(
            self._nrows,
            self._ncols,
            np.ascontiguousarray(col_ptr, dtype=np.int64),
            np.ascontiguousarray(row_idx, dtype=np.int64),
            precision,
            self._max_live_slots,
        )

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def max_live_slots(self) -> int:
        return self._max_live_slots

    @property
    def n_slots(self) -> int:
        with self._lock:
            return 0 if self._closed else int(self._pool.n_slots)

    @property
    def n_live_slots(self) -> int:
        with self._lock:
            return 0 if self._closed else int(self._pool.n_live_slots)

    @property
    def n_evictions(self) -> int:
        with self._lock:
            return 0 if self._closed else int(self._pool.n_evictions)

    @property
    def n_refactorizations(self) -> int:
        with self._lock:
            return 0 if self._closed else int(self._pool.n_refactorizations)

    def has_capacity(self) -> bool:
        return not self._closed

    def factorize_values(self, csc_data: np.ndarray) -> FaerPoolSlot:
        arr = np.asarray(csc_data, dtype=np.complex128)
        vr = np.ascontiguousarray(arr.real, dtype=np.float64)
        vi = np.ascontiguousarray(arr.imag, dtype=np.float64)
        with self._lock:
            if self._closed:
                raise RuntimeError("FaerSymbolicPool is closed.")
            slot_id = int(self._pool.factorize_slot(vr, vi))
        return FaerPoolSlot(self, slot_id)

    def solve_slot(self, slot_id: int, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        is_1d = np.ndim(B) == 1
        if not is_1d:
            assert_fortran_rhs(B)
            b_2d = np.asarray(B, dtype=np.complex128)
        else:
            b_2d = np.asarray(B, dtype=np.complex128)[:, np.newaxis]
        br = np.ascontiguousarray(b_2d.real, dtype=np.float64)
        bi = np.ascontiguousarray(b_2d.imag, dtype=np.float64)
        with self._lock:
            if self._closed:
                raise RuntimeError("FaerSymbolicPool is closed.")
            xr, xi = self._pool.solve_slot(int(slot_id), br, bi, bool(transpose))
        out = np.asarray(xr + 1j * xi, dtype=np.complex128)
        return out[:, 0] if is_1d else np.asfortranarray(out)

    def clear_slots(self) -> None:
        """Drop factorized numerical slots while preserving the cached symbolic LU analysis."""
        with self._lock:
            if not self._closed:
                self._pool.clear()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._pool.clear()
                self._closed = True

    def __enter__(self) -> FaerSymbolicPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class FaerSparseBackend:
    """Single-matrix `LinearBackend` adapter for pure-Rust `faer` sparse LU."""

    name: str = "faer_sparse"

    def __init__(self) -> None:
        self._pool: FaerSymbolicPool | None = None
        self._slot: FaerPoolSlot | None = None

    @staticmethod
    def is_available() -> bool:
        return _is_faer_available()

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex128",
    ) -> None:
        del is_complex_symmetric
        if self._pool is not None:
            self._pool.close()
        A_csc = A.tocsc()
        A_csc.sum_duplicates()
        A_csc.sort_indices()
        self._pool = FaerSymbolicPool(
            int(A_csc.shape[0]),
            int(A_csc.shape[1]),
            A_csc.indptr,
            A_csc.indices,
            precision=precision,
        )
        self._slot = self._pool.factorize_values(A_csc.data)

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if self._slot is None:
            raise RuntimeError("factorize() must be called before solve().")
        return self._slot.solve(B, transpose=transpose)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
            self._slot = None


__all__ = ["FaerPoolSlot", "FaerSparseBackend", "FaerSymbolicPool"]
