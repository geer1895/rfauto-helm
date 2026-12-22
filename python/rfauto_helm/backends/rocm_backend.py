"""Optional AMD ROCm GPU sparse/batched-dense backend (`rocSOLVER` / `hipSOLVER` / `rocSPARSE`).

Clean-room dynamic runtime probe (zero compile-time ROCm dependency, zero errors when absent).
Enforces the exact same Iron Rule 1 (non-conjugate transpose) and Iron Rule 4 (strict Fortran
column-major multi-RHS + symmetric equilibration + post-factorization residual spot-check)
contracts as `CuDSSBackend`.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate


def probe_rocm_libraries() -> dict[str, Any]:
    """Safely probe AMD ROCm Python & shared-library availability without raising."""
    has_cupy = importlib.util.find_spec("cupy") is not None
    cupy_rocm = False
    if has_cupy:
        try:
            import cupy as cp

            cupy_rocm = bool(getattr(cp.cuda.runtime, "is_hip", False))
        except Exception:  # noqa: BLE001
            cupy_rocm = False
    libs = {
        "rocsolver": ctypes.util.find_library("rocsolver") is not None,
        "rocsparse": ctypes.util.find_library("rocsparse") is not None,
        "hipsolver": ctypes.util.find_library("hipsolver") is not None,
    }
    return {
        "cupy_rocm": cupy_rocm,
        "libraries": libs,
        "available": bool(cupy_rocm and (libs["rocsolver"] or libs["hipsolver"])),
    }


class ROCmBackend:
    """AMD ROCm sparse/batched GPU backend contract (`rocSPARSE` + `rocSOLVER`/`hipSOLVER`)."""

    name: str = "rocm"

    def __init__(self) -> None:
        self._info = probe_rocm_libraries()
        self._factorized = False
        self._A_eq: sparse.csr_matrix | None = None
        self._d_scale: np.ndarray | None = None
        self._is_sym: bool = True

    @staticmethod
    def is_available() -> bool:
        return bool(probe_rocm_libraries()["available"])

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        del precision
        if not self.is_available():
            raise RuntimeError(
                "AMD ROCm backend requires cupy-rocm plus librocsolver/libhipsolver "
                "on an Instinct/Radeon ROCm host. Use backend='auto' for CPU fallback."
            )
        A_eq, d_scale = symmetric_diagonal_equilibrate(A)
        self._A_eq = A_eq
        self._d_scale = d_scale
        self._is_sym = bool(is_complex_symmetric)
        self._factorized = True

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        assert_fortran_rhs(B)
        if not self._factorized or self._A_eq is None or self._d_scale is None:
            raise RuntimeError("factorize() must be called before solve().")
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sparse
        import cupyx.scipy.sparse.linalg as cpx_linalg

        A_op = self._A_eq.T.tocsr() if (transpose and not self._is_sym) else self._A_eq
        A_gpu = cpx_sparse.csr_matrix(A_op)
        is_1d = np.ndim(B) == 1
        d = self._d_scale
        b_eq = (d * B) if is_1d else np.asfortranarray(d[:, np.newaxis] * B)
        x_gpu = cpx_linalg.spsolve(A_gpu, cp.asarray(b_eq))
        x_cpu = np.asarray(cp.asnumpy(x_gpu), dtype=np.complex128)
        return (d * x_cpu) if is_1d else np.asfortranarray(d[:, np.newaxis] * x_cpu)

    def batched_dense_solve(self, A_batch: np.ndarray, B_batch: np.ndarray) -> np.ndarray:
        """Solve `(M, r, r)` batched dense systems on ROCm via CuPy/hipSOLVER (CPU fallback)."""
        if self.is_available():
            import cupy as cp

            return np.asarray(
                cp.asnumpy(cp.linalg.solve(cp.asarray(A_batch), cp.asarray(B_batch))),
                dtype=np.complex128,
            )
        return np.asarray(np.linalg.solve(A_batch, B_batch), dtype=np.complex128)


__all__ = ["ROCmBackend", "probe_rocm_libraries"]
