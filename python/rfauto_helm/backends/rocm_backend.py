"""Optional AMD ROCm GPU sparse/batched-dense backend (`rocSOLVER` / `hipSOLVER` / `rocSPARSE`).

Clean-room dynamic runtime probe (zero compile-time ROCm dependency, zero errors when absent).
Enforces the exact same Iron Rule 1 (non-conjugate transpose) and Iron Rule 4 (strict Fortran
column-major multi-RHS + symmetric equilibration + post-factorization residual spot-check)
contracts as `CuDSSBackend`, while caching uploaded GPU CSR topology & symbolic/factor handles
across repeated `solve()` and same-pattern `factorize()` calls (`v1.5.0`).
"""

from __future__ import annotations

import ctypes.util
import hashlib
import importlib.util
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.config import validate_numerical_redcard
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


def _csr_pattern_key(mat: sparse.csr_matrix) -> tuple[int, int, int, str, str]:
    c = mat.tocsr()
    h_p = hashlib.sha256(np.ascontiguousarray(c.indptr, dtype=np.int64).tobytes()).hexdigest()
    h_i = hashlib.sha256(np.ascontiguousarray(c.indices, dtype=np.int64).tobytes()).hexdigest()
    return (int(c.shape[0]), int(c.shape[1]), int(c.nnz), h_p, h_i)


class ROCmBackend:
    """AMD ROCm GPU backend (`rocSPARSE` + `rocSOLVER`/`hipSOLVER`) with cached CSR reuse."""

    name: str = "rocm"

    def __init__(
        self,
        *,
        device_factory: Callable[[], tuple[Any, Any, Any]] | None = None,
    ) -> None:
        """Optionally inject `device_factory() -> (xp, xp_sparse, xp_linalg)` for CPU CI tests."""
        self._info = probe_rocm_libraries()
        self._device_factory = device_factory
        self._factorized = False
        self._A_eq: sparse.csr_matrix | None = None
        self._d_scale: np.ndarray | None = None
        self._is_sym: bool = True
        self._dtype: np.dtype[Any] = np.dtype(np.complex128)
        self._pattern_key: tuple[int, int, int, str, str] | None = None
        self._A_gpu: Any = None
        self._A_t_gpu: Any = None
        self._factor_handle: Any = None
        self._factor_t_handle: Any = None
        self._xp_bundle: tuple[Any, Any, Any] | None = None
        # Telemetry counters verifying zero redundant CSR topology uploads on repeat solve()
        self.csr_topology_uploads: int = 0
        self.value_updates: int = 0
        self.factor_reuses: int = 0
        self.solve_calls: int = 0
        self.last_spot_check_rel_res: float = 0.0

    @staticmethod
    def is_available() -> bool:
        return bool(probe_rocm_libraries()["available"])

    def _get_device_modules(self) -> tuple[Any, Any, Any]:
        if self._xp_bundle is not None:
            return self._xp_bundle
        if self._device_factory is not None:
            self._xp_bundle = self._device_factory()
            return self._xp_bundle
        if not self.is_available():
            raise RuntimeError(
                "AMD ROCm backend requires cupy-rocm plus librocsolver/libhipsolver "
                "on an Instinct/Radeon ROCm host. Use backend='auto' for CPU fallback."
            )
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sparse
        import cupyx.scipy.sparse.linalg as cpx_linalg

        self._xp_bundle = (cp, cpx_sparse, cpx_linalg)
        return self._xp_bundle

    def _build_factor_handle(self, xp_linalg: Any, mat_gpu: Any) -> Any:
        """Build cached symbolic/numeric factorization handle (`factorized`/`splu`)."""
        fac_fn = getattr(xp_linalg, "factorized", None)
        if callable(fac_fn):
            try:
                return fac_fn(mat_gpu)
            except Exception:  # noqa: BLE001
                pass
        splu_fn = getattr(xp_linalg, "splu", None)
        if callable(splu_fn):
            try:
                return splu_fn(mat_gpu.tocsc())
            except Exception:  # noqa: BLE001
                pass
        return None

    def _solve_with_handle(
        self,
        xp: Any,
        xp_linalg: Any,
        mat_gpu: Any,
        handle: Any,
        rhs_cpu: np.ndarray,
    ) -> np.ndarray:
        rhs_dev = xp.asarray(rhs_cpu)
        if handle is not None:
            self.factor_reuses += 1
            sol_dev = handle(rhs_dev) if callable(handle) else handle.solve(rhs_dev)
        else:
            sol_dev = xp_linalg.spsolve(mat_gpu, rhs_dev)
        to_cpu = getattr(xp, "asnumpy", np.asarray)
        return np.asarray(to_cpu(sol_dev), dtype=np.complex128)

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        validate_numerical_redcard(precision, context="ROCmBackend.precision")
        xp, xp_sparse, xp_linalg = self._get_device_modules()

        self._dtype = np.dtype(np.complex64 if precision == "complex64" else np.complex128)
        A_eq, d_scale = symmetric_diagonal_equilibrate(A)
        A_fac = A_eq.astype(self._dtype, copy=False).tocsr()
        pat_key = _csr_pattern_key(A_fac)

        # Reuse already-uploaded GPU CSR topology when sparsity pattern matches!
        if self._A_gpu is not None and self._pattern_key == pat_key:
            self._A_gpu.data = xp.asarray(A_fac.data)
            self.value_updates += 1
        else:
            self._A_gpu = xp_sparse.csr_matrix(A_fac)
            self._pattern_key = pat_key
            self.csr_topology_uploads += 1

        self._A_t_gpu = None
        self._factor_t_handle = None
        self._factor_handle = self._build_factor_handle(xp_linalg, self._A_gpu)

        self._A_eq = A_eq
        self._d_scale = d_scale
        self._is_sym = bool(is_complex_symmetric)
        self._factorized = True

        # Iron Rule 4 deterministic post-factorization residual spot-check
        n = int(A_eq.shape[0])
        if n > 0:
            rng = np.random.default_rng(2026)
            b_probe = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
            x_probe = self._solve_with_handle(
                xp, xp_linalg, self._A_gpu, self._factor_handle, b_probe.astype(self._dtype)
            )
            self.last_spot_check_rel_res = float(
                np.linalg.norm(b_probe - (A_eq @ x_probe))
                / max(float(np.linalg.norm(b_probe)), 1e-30)
            )

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        is_1d = np.ndim(B) == 1
        if not is_1d:
            assert_fortran_rhs(B)
        if (
            not self._factorized
            or self._A_eq is None
            or self._d_scale is None
            or self._A_gpu is None
        ):
            raise RuntimeError("factorize() must be called before solve().")

        xp, xp_sparse, xp_linalg = self._get_device_modules()
        use_trans = bool(transpose and not self._is_sym)
        if use_trans:
            if self._A_t_gpu is None:
                A_t = self._A_eq.T.astype(self._dtype, copy=False).tocsr()
                self._A_t_gpu = xp_sparse.csr_matrix(A_t)
                self.csr_topology_uploads += 1
                self._factor_t_handle = self._build_factor_handle(xp_linalg, self._A_t_gpu)
            mat_gpu = self._A_t_gpu
            handle = self._factor_t_handle
        else:
            mat_gpu = self._A_gpu
            handle = self._factor_handle

        d = self._d_scale
        A_op = self._A_eq.T if use_trans else self._A_eq
        b_eq_fp64 = (
            np.asarray(d * B, dtype=np.complex128)
            if is_1d
            else np.asfortranarray(d[:, np.newaxis] * B, dtype=np.complex128)
        )

        def _apply_factor(rhs_fp64: np.ndarray) -> np.ndarray:
            rhs_cast = (
                rhs_fp64.astype(self._dtype, copy=False)
                if is_1d
                else np.asfortranarray(rhs_fp64.astype(self._dtype, copy=False))
            )
            if is_1d:
                return self._solve_with_handle(xp, xp_linalg, mat_gpu, handle, rhs_cast)
            nrhs = int(rhs_cast.shape[1])
            out_cols = np.empty((rhs_cast.shape[0], nrhs), dtype=np.complex128, order="F")
            try:
                x_all = self._solve_with_handle(xp, xp_linalg, mat_gpu, handle, rhs_cast)
                if x_all.shape == out_cols.shape:
                    out_cols[:, :] = x_all
                    return out_cols
            except Exception:  # noqa: BLE001
                pass
            for j in range(nrhs):
                out_cols[:, j] = self._solve_with_handle(
                    xp, xp_linalg, mat_gpu, handle, np.ascontiguousarray(rhs_cast[:, j])
                )
            return out_cols

        self.solve_calls += 1
        x_eq = _apply_factor(b_eq_fp64)

        # Iron Rule 5: when inner factor uses complex64, perform outer FP64 iterative refinement
        # so residual accuracy reaches complex128 precision without changing the factorized dtype.
        if self._dtype == np.complex64:
            b_norm = max(float(np.linalg.norm(b_eq_fp64)), 1e-30)
            for _ in range(4):
                res_fp64 = b_eq_fp64 - (A_op @ x_eq)
                if float(np.linalg.norm(res_fp64)) <= 1e-13 * b_norm:
                    break
                dx_eq = _apply_factor(res_fp64)
                x_eq = x_eq + dx_eq

        if is_1d:
            return np.asarray(d * x_eq, dtype=np.complex128)
        return np.asfortranarray(d[:, np.newaxis] * x_eq, dtype=np.complex128)

    def batched_dense_solve(self, A_batch: np.ndarray, B_batch: np.ndarray) -> np.ndarray:
        """Solve `(M, r, r)` batched dense systems on ROCm via CuPy/hipSOLVER (CPU fallback)."""
        if self._device_factory is not None or self.is_available():
            xp, _, _ = self._get_device_modules()
            to_cpu = getattr(xp, "asnumpy", np.asarray)
            return np.asarray(
                to_cpu(xp.linalg.solve(xp.asarray(A_batch), xp.asarray(B_batch))),
                dtype=np.complex128,
            )
        return np.asarray(np.linalg.solve(A_batch, B_batch), dtype=np.complex128)

    def close(self) -> None:
        self._A_gpu = None
        self._A_t_gpu = None
        self._factor_handle = None
        self._factor_t_handle = None
        self._pattern_key = None
        self._factorized = False

    def __enter__(self) -> ROCmBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def probe_strumpack_rocm(lib_path: str | None = None) -> dict[str, Any]:
    """Dynamically probe BSD-3 STRUMPACK ROCm/HIP (`gfx1201`) C-API availability (`V2-09`).

    Honest interface separation: returns `available=False, interface_only=True` when
    `libstrumpack` is absent; zero CPU-as-GPU fakes.
    """
    from rfauto_helm import _helm_core

    info = dict(_helm_core.probe_strumpack_rocm_rs(lib_path))
    return {
        "available": bool(info["available"]),
        "interface_only": bool(info["interface_only"]),
        "library_path": info["library_path"],
        "has_gpu_symbol": bool(info["has_gpu_symbol"]),
        "target_arch": str(info["target_arch"]),
        "compression_mode": str(info["compression_mode"]),
        "reason": str(info["reason"]),
    }


def solve_strumpack_rocm_csc(
    mat_sym: sparse.spmatrix,
    rhs: np.ndarray,
    *,
    lib_path: str | None = None,
    blr_rel_tol: float = 1.0e-4,
    enable_gpu: bool = True,
    ruiz_sweeps: int = 8,
    tol_backward: float = 1.0e-10,
    max_ir_iters: int = 12,
) -> dict[str, Any]:
    """Solve a complex-symmetric sparse system via dynamic STRUMPACK BLR c32 + c128 IR (`V2-09`).

    Strictly raises `RuntimeError` when `libstrumpack` is unavailable (never falls back silently).
    """
    from rfauto_helm import _helm_core

    u = sparse.triu(mat_sym, k=0, format="csc")
    u.sort_indices()
    n = int(u.shape[0])
    b = np.asarray(rhs, dtype=np.complex128)
    if b.ndim == 1:
        b = b[:, np.newaxis]
    out = _helm_core.solve_strumpack_rocm_csc_rs(
        n,
        np.ascontiguousarray(u.indptr, dtype=np.int64),
        np.ascontiguousarray(u.indices, dtype=np.int64),
        np.ascontiguousarray(u.data.real, dtype=np.float64),
        np.ascontiguousarray(u.data.imag, dtype=np.float64),
        np.ascontiguousarray(b.real, dtype=np.float64),
        np.ascontiguousarray(b.imag, dtype=np.float64),
        lib_path,
        float(blr_rel_tol),
        bool(enable_gpu),
        int(ruiz_sweeps),
        float(tol_backward),
        int(max_ir_iters),
    )
    x = np.asarray(out["x_re"], dtype=np.float64) + 1j * np.asarray(out["x_im"], dtype=np.float64)
    return {
        "x": x,
        "rel_backward_error_inf": float(out["rel_backward_error_inf"]),
        "ir_steps": int(out["ir_steps"]),
        "backend": str(out["backend"]),
    }


__all__ = [
    "ROCmBackend",
    "probe_rocm_libraries",
    "probe_strumpack_rocm",
    "solve_strumpack_rocm_csc",
]
