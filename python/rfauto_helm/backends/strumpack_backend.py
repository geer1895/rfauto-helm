"""Clean-room dynamic `libloading` probe & persistent-handle wrapper for BSD-3 STRUMPACK.

Strictly honest: reports `available=False, interface_only=True` when `libstrumpack` is absent.
ZERO CPU-as-GPU spoofing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs

_VALID_COMPRESSIONS = ("none", "blr", "hss")
_VALID_PRECISIONS = ("complex128", "complex64")
_GPU_SOLVE_NOTE = (
    "STRUMPACK GPU triangular solve requires TPL_ENABLE_MAGMA=ON; "
    "without MAGMA, factor runs on GPU while solve runs on CPU."
)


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
        "has_disable_gpu_symbol": False,
        "target_arch": "gfx1201",
        "compression_mode": "STRUMPACK_NONE_c128_default (opt-in: blr, hss, c64_ir)",
        "default_compression": "none",
        "default_precision": "complex128",
        "supported_compressions": list(_VALID_COMPRESSIONS),
        "supported_precisions": list(_VALID_PRECISIONS),
        "gpu_solve_note": _GPU_SOLVE_NOTE,
        "reason": "_helm_core extension is not installed; STRUMPACK probe unavailable.",
    }


class StrumpackROCmBackend:
    """Dynamic-FFI LinearBackend reusing a persistent STRUMPACK ROCm/HIP factorization handle."""

    name: str = "strumpack_rocm"

    def __init__(
        self,
        *,
        lib_path: str | None = None,
        compression: str = "none",
        blr_rel_tol: float = 1.0e-4,
        enable_gpu: bool = True,
        ruiz_sweeps: int = 8,
        tol_backward: float = 1.0e-10,
        max_ir_iters: int = 12,
    ) -> None:
        comp_norm = str(compression).strip().lower()
        if comp_norm not in _VALID_COMPRESSIONS:
            raise ValueError(
                f"Unsupported STRUMPACK compression {compression!r}; "
                f"expected one of {_VALID_COMPRESSIONS}."
            )
        blr_tol = float(blr_rel_tol)
        if not math.isfinite(blr_tol) or blr_tol <= 0.0:
            raise ValueError(f"blr_rel_tol must be finite and > 0, got {blr_rel_tol!r}")
        tol_bw = float(tol_backward)
        if not math.isfinite(tol_bw) or tol_bw <= 0.0:
            raise ValueError(f"tol_backward must be finite and > 0, got {tol_backward!r}")
        max_ir = int(max_ir_iters)
        if max_ir < 1:
            raise ValueError(f"max_ir_iters must be >= 1, got {max_ir_iters!r}")

        self._lib_path = lib_path
        self._compression = comp_norm
        self._blr_rel_tol = blr_tol
        self._enable_gpu = bool(enable_gpu)
        self._ruiz_sweeps = int(ruiz_sweeps)
        self._tol_backward = tol_bw
        self._max_ir_iters = max_ir
        self._handle: Any = None
        self._dim: int = 0
        self._precision: str = "complex128"
        self.last_solve_stats: dict[str, Any] | None = None

    @staticmethod
    def is_available(lib_path: str | None = None) -> bool:
        return bool(probe_strumpack_rocm(lib_path=lib_path)["available"])

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex128",
    ) -> None:
        prec_norm = str(precision).strip().lower()
        if prec_norm not in _VALID_PRECISIONS:
            raise ValueError(
                f"Unsupported STRUMPACK precision {precision!r}; "
                f"expected one of {_VALID_PRECISIONS}."
            )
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
            compression=self._compression,
            precision=prec_norm,
        )
        self._dim = int(mat.shape[0])
        self._precision = prec_norm
        self.last_solve_stats = None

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
        rel_err = float(res.get("rel_backward_error_inf", float("nan")))
        converged = bool(
            res.get("converged", math.isfinite(rel_err) and rel_err <= self._tol_backward)
        )
        self.last_solve_stats = {
            "rel_backward_error_inf": rel_err,
            "ir_iters": int(res.get("ir_iters", 0)),
            "ir_steps": int(res.get("ir_steps", res.get("ir_iters", 0))),
            "converged": converged,
            "tol_backward": self._tol_backward,
            "compression": str(res.get("compression", self._compression)),
            "precision": str(res.get("precision", self._precision)),
            "enable_gpu_requested": bool(res.get("enable_gpu_requested", self._enable_gpu)),
            "gpu_enabled_effective": bool(res.get("gpu_enabled_effective", False)),
        }
        if not math.isfinite(rel_err) or not converged:
            raise RuntimeError(
                f"STRUMPACK outer FP64 IR did not converge: rel_backward_error_inf="
                f"{rel_err:.3e} > tol_backward={self._tol_backward:.3e} "
                f"(ir_iters={self.last_solve_stats['ir_iters']})"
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
