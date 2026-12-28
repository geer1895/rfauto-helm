"""Clean-room dynamic `libloading` probe & wrapper for BSD-3 STRUMPACK (ROCm-HIP / CPU).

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
            info = dict(_helm_core.probe_strumpack_rocm_rs(lib_path=lib_path))
            return info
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
    """Honest dynamic-FFI LinearBackend wrapper for optional BSD-3 STRUMPACK ROCm/HIP."""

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
        self._upper_csc: sparse.csc_matrix | None = None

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
        mat = sparse.triu(A.tocsc(), format="csc").astype(np.complex128)
        mat.sort_indices()
        self._upper_csc = mat

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        _ = transpose
        b_arr = np.asarray(B, dtype=np.complex128)
        is_1d = b_arr.ndim == 1
        b_2d = b_arr[:, np.newaxis] if is_1d else assert_fortran_rhs(b_arr)
        info = probe_strumpack_rocm(lib_path=self._lib_path)
        if not info["available"]:
            raise RuntimeError(
                f"STRUMPACK ROCm backend is unavailable ({info['reason']}); "
                "refusing CPU-as-GPU fake."
            )
        if self._upper_csc is None:
            raise RuntimeError("StrumpackROCmBackend.factorize() must be called before solve().")
        from rfauto_helm import _helm_core

        a = self._upper_csc
        res = _helm_core.solve_strumpack_rocm_csc_rs(
            int(a.shape[0]),
            np.ascontiguousarray(a.indptr, dtype=np.int64),
            np.ascontiguousarray(a.indices, dtype=np.int64),
            np.ascontiguousarray(a.data.real, dtype=np.float64),
            np.ascontiguousarray(a.data.imag, dtype=np.float64),
            np.ascontiguousarray(b_2d.real, dtype=np.float64),
            np.ascontiguousarray(b_2d.imag, dtype=np.float64),
            lib_path=self._lib_path,
            blr_rel_tol=self._blr_rel_tol,
            enable_gpu=self._enable_gpu,
            ruiz_sweeps=self._ruiz_sweeps,
            tol_backward=self._tol_backward,
            max_ir_iters=self._max_ir_iters,
        )
        x = np.asarray(res["x_re"], dtype=np.float64) + 1j * np.asarray(
            res["x_im"], dtype=np.float64
        )
        return x[:, 0] if is_1d else np.asfortranarray(x)

    def close(self) -> None:
        self._upper_csc = None


__all__ = ["StrumpackROCmBackend", "probe_strumpack_rocm"]
