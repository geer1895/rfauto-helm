"""Clean-room dynamic `libloading` probe & persistent-handle wrapper for BSD-3 STRUMPACK.

Strictly honest: reports `available=False, interface_only=True` when `libstrumpack` is absent.
ZERO CPU-as-GPU spoofing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs


def probe_strumpack_rocm(lib_path: str | None = None) -> dict[str, Any]:
    """Safely probe dynamic `libstrumpack` non-MPI C API availability via Rust `_helm_core`."""
    try:
        from rfauto_helm import _helm_core

        if hasattr(_helm_core, "probe_strumpack_rocm_rs"):
            return dict(_helm_core.probe_strumpack_rocm_rs(lib_path=lib_path))
    except ImportError:
        pass
    return {
        "available": False,
        "interface_only": True,
        "library_path": None,
        "has_gpu_symbol": False,
        "target_arch": "gfx1201",
        "compression_mode": "STRUMPACK_BLR_c32_with_c128_gmres_ir",
        "reason": "_helm_core extension is not installed; STRUMPACK probe unavailable.",
    }


class StrumpackROCmBackend:
    """Dynamic-FFI LinearBackend reusing a persistent STRUMPACK ROCm/HIP factorization handle."""

    name: str = "strumpack_rocm"

    def __init__(
        self,
        *,
        lib_path: str | None = None,
        blr_rel_tol: float = 1.0e-4,
        enable_gpu: bool = True,
        ruiz_sweeps: int = 8,
        tol_backward: float = 1.0e-10,
        max_ir_iters: int = 12,
    ) -> None:
        self._lib_path = lib_path
        self._blr_rel_tol = float(blr_rel_tol)
        self._enable_gpu = bool(enable_gpu)
        self._ruiz_sweeps = int(ruiz_sweeps)
        self._tol_backward = float(tol_backward)
        self._max_ir_iters = int(max_ir_iters)
        self._handle: Any = None
        self._dim: int = 0

    @staticmethod
    def is_available(lib_path: str | None = None) -> bool:
        return bool(probe_strumpack_rocm(lib_path=lib_path)["available"])

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        _ = precision
        info = probe_strumpack_rocm(lib_path=self._lib_path)
        if not info["available"]:
            raise RuntimeError(
                f"STRUMPACK ROCm backend is unavailable ({info['reason']}); "
                "refusing CPU-as-GPU fake. Use backend='auto' for CPU fallback."
            )
        if not is_complex_symmetric:
            raise ValueError(
                "StrumpackROCmBackend requires a complex-symmetric matrix (A^T == A)."
            )
        self.close()
        mat = sparse.triu(A.tocsc(), format="csc").astype(np.complex128)
        mat.sort_indices()
        from rfauto_helm import _helm_core

        self._handle = _helm_core.StrumpackRocmFactorHandle(
            int(mat.shape[0]),
            np.ascontiguousarray(mat.indptr, dtype=np.int64),
            np.ascontiguousarray(mat.indices, dtype=np.int64),
            np.ascontiguousarray(mat.data.real, dtype=np.float64),
            np.ascontiguousarray(mat.data.imag, dtype=np.float64),
            lib_path=self._lib_path,
            blr_rel_tol=self._blr_rel_tol,
            enable_gpu=self._enable_gpu,
            ruiz_sweeps=self._ruiz_sweeps,
            tol_backward=self._tol_backward,
            max_ir_iters=self._max_ir_iters,
        )
        self._dim = int(mat.shape[0])

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        _ = transpose
        if self._handle is None:
            raise RuntimeError("StrumpackROCmBackend.factorize() must be called before solve().")
        b_arr = np.asarray(B, dtype=np.complex128)
        is_1d = b_arr.ndim == 1
        b_2d = b_arr[:, np.newaxis] if is_1d else assert_fortran_rhs(b_arr)
        res = self._handle.solve(
            np.ascontiguousarray(b_2d.real, dtype=np.float64),
            np.ascontiguousarray(b_2d.imag, dtype=np.float64),
        )
        rel_err = float(res.get("rel_backward_error_inf", 0.0))
        if not bool(res.get("converged", rel_err <= self._tol_backward)):
            raise RuntimeError(
                f"STRUMPACK outer FP64 IR did not converge: rel_backward_error_inf="
                f"{rel_err:.3e} > tol_backward={self._tol_backward:.3e}"
            )
        x = np.asarray(res["x_re"], dtype=np.float64) + 1j * np.asarray(
            res["x_im"], dtype=np.float64
        )
        return x[:, 0] if is_1d else np.asfortranarray(x)

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None
                self._dim = 0

    def __enter__(self) -> StrumpackROCmBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["StrumpackROCmBackend", "probe_strumpack_rocm"]
