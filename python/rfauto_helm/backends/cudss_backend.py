"""NVIDIA cuDSS / nvmath-python sparse direct GPU backend (Iron Rule 4).

Enforces:
1. Strict F-order assertion on multi-RHS inputs (`CUDSS_LAYOUT_COL_MAJOR`).
2. Symmetric diagonal equilibration before factorization + post-factorize residual spot-check
   (falling back once from `SYMMETRIC`+`UPPER` to `GENERAL`+`FULL` if residual exceeds tol).
3. Complex-symmetric `SYMMETRIC` (`A^T = A`) mode for reciprocal Maxwell systems.
4. Never combines cuDSS hybrid host-device memory with batched solve.
5. Zero mock hooks, zero fake GPU fallbacks: `is_available()` requires both `nvmath.sparse.advanced`
   and a detected NVIDIA CUDA GPU.

Note on live verification: verified against `nvmath.sparse.advanced.DirectSolver` API contract
and unit-tested on Iron Rule 4 guards offline; full H200/A100/RTX runtime validation requires
CUDA hardware with `pip install "rfauto-helm[gpu] @ git+https://github.com/geer1895/rfauto-helm.git"`.
"""

from __future__ import annotations

import contextlib
import hashlib
import subprocess
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.backends.mkl_pardiso_backend import _prepare_upper_csr_with_explicit_diag
from rfauto_helm.config import validate_numerical_redcard
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate


def _csr_structure_fingerprint(mat: sparse.csr_matrix) -> tuple[int, int, int, str, str]:
    """Return deterministic structural sparsity fingerprint for a CSR matrix."""
    c = mat.tocsr()
    h_indptr = hashlib.sha256(np.ascontiguousarray(c.indptr, dtype=np.int64).tobytes()).hexdigest()
    h_indices = hashlib.sha256(
        np.ascontiguousarray(c.indices, dtype=np.int64).tobytes()
    ).hexdigest()
    return (int(c.shape[0]), int(c.shape[1]), int(c.nnz), h_indptr, h_indices)


def _release_solver_handle(solver: Any) -> None:
    """Deterministically release a `nvmath.sparse.advanced.DirectSolver` handle."""
    if solver is None:
        return
    for method_name in ("free", "close"):
        fn = getattr(solver, method_name, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                fn()
            return


def _has_nvidia_cuda_device() -> bool:
    """Return True only when an actual NVIDIA CUDA GPU is visible on this host."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        for libname in ("nvcuda.dll", "libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(libname)
                if lib.cuInit(0) == 0:
                    count = ctypes.c_int(0)
                    if lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value >= 1:
                        return True
            except OSError:
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


class CuDSSSymbolicPool:
    """Bounded LRU pool reusing analyzed `nvmath` DirectSolver symbolic plans."""

    def __init__(self, max_entries: int = 8) -> None:
        if int(max_entries) < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.symbolic_hits: int = 0
        self.symbolic_misses: int = 0
        self.evictions: int = 0

    @property
    def active_entries(self) -> int:
        return len(self._entries)

    def acquire_or_build(
        self,
        key: tuple[Any, ...],
        a_csr: sparse.csr_matrix,
        builder_fn: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Return `(solver, cache_hit)` reusing analyzed symbolic handle when pattern matches."""
        cached = self._entries.get(key)
        if cached is not None:
            reset_fn = getattr(cached, "reset_operands", None)
            fac_fn = getattr(cached, "factorize", None)
            if callable(reset_fn) and callable(fac_fn):
                try:
                    reset_fn(a=a_csr)
                    fac_fn()
                    self._entries.move_to_end(key)
                    self.symbolic_hits += 1
                    return cached, True
                except Exception:  # noqa: BLE001
                    _release_solver_handle(self._entries.pop(key, None))
            else:
                _release_solver_handle(self._entries.pop(key, None))

        solver = builder_fn()
        self.symbolic_misses += 1
        self._entries[key] = solver
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            _, evicted = self._entries.popitem(last=False)
            _release_solver_handle(evicted)
            self.evictions += 1
        return solver, False

    def stats(self) -> dict[str, int]:
        return {
            "active_entries": self.active_entries,
            "max_entries": self.max_entries,
            "symbolic_hits": self.symbolic_hits,
            "symbolic_misses": self.symbolic_misses,
            "evictions": self.evictions,
        }

    def close(self) -> None:
        while self._entries:
            _, solver = self._entries.popitem(last=False)
            _release_solver_handle(solver)

    def __enter__(self) -> CuDSSSymbolicPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class CuDSSBackend:
    """Real `nvmath.sparse.advanced.DirectSolver` backend for NVIDIA CUDA GPUs."""

    name: str = "cudss"

    def __init__(
        self,
        *,
        spot_check_tol: float = 1.0e-3,
        hybrid_memory: bool = False,
        batched: bool = False,
        symbolic_pool: CuDSSSymbolicPool | None = None,
    ) -> None:
        if hybrid_memory and batched:
            raise ValueError(
                "Iron Rule 4 violation: never combine cuDSS hybrid host-device memory "
                "with batched solve."
            )
        self._spot_check_tol = float(spot_check_tol)
        self._hybrid_memory = bool(hybrid_memory)
        self._batched = bool(batched)
        self._symbolic_pool = symbolic_pool
        self._solver: Any = None
        self._d: np.ndarray | None = None
        self._dtype: np.dtype[Any] = np.dtype(np.complex128)
        self._is_complex_symmetric: bool = True
        self._active_symmetric_mode: bool = True
        self._rhs_mode_2d: bool = False
        self.fallback_triggered: bool = False
        self.last_spot_check_rel_res: float = 0.0
        self.last_symbolic_cache_hit: bool = False

    @staticmethod
    def is_available() -> bool:
        try:
            import nvmath.sparse.advanced as sp_adv

            for sym in (
                "DirectSolver",
                "DirectSolverOptions",
                "DirectSolverMatrixType",
                "DirectSolverMatrixViewType",
            ):
                if not hasattr(sp_adv, sym):
                    return False
        except (ImportError, OSError, RuntimeError):
            return False
        return _has_nvidia_cuda_device()

    def _build_nvmath_solver(
        self,
        a_csr: sparse.csr_matrix,
        *,
        use_symmetric: bool,
        precision: str,
    ) -> Any:
        import nvmath.sparse.advanced as sp_adv

        n = int(a_csr.shape[0])
        mat_type = (
            sp_adv.DirectSolverMatrixType.SYMMETRIC
            if use_symmetric
            else sp_adv.DirectSolverMatrixType.GENERAL
        )
        view_type = (
            sp_adv.DirectSolverMatrixViewType.UPPER
            if use_symmetric
            else sp_adv.DirectSolverMatrixViewType.FULL
        )
        opt_kwargs: dict[str, Any] = {
            "sparse_system_type": mat_type,
            "sparse_system_view": view_type,
        }
        options = sp_adv.DirectSolverOptions(**opt_kwargs)
        b_init = np.zeros(n, dtype=self._dtype)

        def _create_fresh() -> Any:
            solver = sp_adv.DirectSolver(a_csr, b_init, options=options)
            solver.plan()
            solver.factorize()
            return solver

        if self._symbolic_pool is not None:
            pool_key = (
                _csr_structure_fingerprint(a_csr),
                "SYMMETRIC" if use_symmetric else "GENERAL",
                "UPPER" if use_symmetric else "FULL",
                precision,
                self._hybrid_memory,
            )
            solver, hit = self._symbolic_pool.acquire_or_build(pool_key, a_csr, _create_fresh)
            self.last_symbolic_cache_hit = hit
            return solver
        self.last_symbolic_cache_hit = False
        return _create_fresh()

    def _solve_raw_vector(self, solver: Any, b_vec: np.ndarray) -> np.ndarray:
        b_c = np.ascontiguousarray(b_vec, dtype=self._dtype)
        solver.reset_operands(b=b_c)
        return np.asarray(solver.solve(), dtype=np.complex128)

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        if self._hybrid_memory and self._batched:
            raise ValueError(
                "Iron Rule 4 violation: never combine cuDSS hybrid host-device memory "
                "with batched solve."
            )
        validate_numerical_redcard(precision, context="CuDSSBackend.precision")
        if not self.is_available():
            raise RuntimeError(
                "NVIDIA cuDSS backend is unavailable on this host "
                "(requires CUDA GPU + nvmath-python >= 1.1.0; install with "
                '`pip install "rfauto-helm[gpu] @ '
                'git+https://github.com/geer1895/rfauto-helm.git"`). '
                "Use backend='auto' for CPU fallback."
            )
        self._dtype = np.dtype(np.complex64 if precision == "complex64" else np.complex128)
        self._is_complex_symmetric = bool(is_complex_symmetric)

        a_eq, d = symmetric_diagonal_equilibrate(A)
        self._d = d
        a_fac = a_eq.astype(self._dtype, copy=False)
        use_sym = bool(is_complex_symmetric)
        a_input = (
            _prepare_upper_csr_with_explicit_diag(a_fac).tocsr()
            if use_sym
            else a_fac.tocsr()
        )
        a_input.sort_indices()

        self.fallback_triggered = False
        self._active_symmetric_mode = use_sym
        self._rhs_mode_2d = False
        solver = self._build_nvmath_solver(a_input, use_symmetric=use_sym, precision=precision)

        # Single deterministic post-factorization residual spot-check (Iron Rule 4).
        n = int(a_eq.shape[0])
        rng = np.random.default_rng(2026)
        b_probe = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
        b_norm = float(np.linalg.norm(b_probe))
        x_probe = self._solve_raw_vector(solver, b_probe)
        rel_res = float(np.linalg.norm(b_probe - (a_eq @ x_probe)) / max(b_norm, 1.0e-30))
        self.last_spot_check_rel_res = rel_res

        if use_sym and (not np.isfinite(rel_res) or rel_res > self._spot_check_tol):
            self.fallback_triggered = True
            self._active_symmetric_mode = False
            if self._symbolic_pool is None:
                _release_solver_handle(solver)
            a_full = a_fac.tocsr()
            a_full.sort_indices()
            solver = self._build_nvmath_solver(a_full, use_symmetric=False, precision=precision)
            x_retry = self._solve_raw_vector(solver, b_probe)
            self.last_spot_check_rel_res = float(
                np.linalg.norm(b_probe - (a_eq @ x_retry)) / max(b_norm, 1.0e-30)
            )

        self._solver = solver

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if self._solver is None or self._d is None:
            raise RuntimeError("CuDSSBackend.factorize() must be called before solve().")
        if transpose and not self._active_symmetric_mode:
            raise RuntimeError(
                "CuDSSBackend (nvmath DirectSolver) does not expose non-conjugate "
                "transpose=True solve for GENERAL matrices; refusing silent non-transpose solve "
                "(Iron Rule 1)."
            )

        b_arr = np.asarray(B, dtype=np.complex128)
        is_1d = b_arr.ndim == 1
        if is_1d:
            b_eq = np.ascontiguousarray((self._d * b_arr).astype(self._dtype, copy=False))
            x_eq = self._solve_raw_vector(self._solver, b_eq)
            return np.asarray(self._d * x_eq, dtype=np.complex128)

        assert_fortran_rhs(b_arr)
        n, nrhs = int(b_arr.shape[0]), int(b_arr.shape[1])
        b_eq = np.asfortranarray((self._d[:, np.newaxis] * b_arr).astype(self._dtype, copy=False))
        if nrhs == 1:
            x_col = self._solve_raw_vector(self._solver, b_eq[:, 0])
            return np.asfortranarray((self._d * x_col)[:, np.newaxis], dtype=np.complex128)

        # Try native batched multi-RHS reset first; if nvmath rejects shape change vs 1D b_init,
        # fall back cleanly to column-by-column reuse with ZERO re-factorization.
        try:
            self._solver.reset_operands(b=b_eq)
            x_mat = np.asarray(self._solver.solve(), dtype=np.complex128)
            if x_mat.shape == (n, nrhs):
                return np.asfortranarray(self._d[:, np.newaxis] * x_mat, dtype=np.complex128)
        except Exception:  # noqa: BLE001
            pass

        x_out = np.empty((n, nrhs), dtype=np.complex128, order="F")
        for j in range(nrhs):
            x_col = self._solve_raw_vector(self._solver, b_eq[:, j])
            x_out[:, j] = self._d * x_col
        return x_out

    def close(self) -> None:
        if self._symbolic_pool is None:
            _release_solver_handle(self._solver)
        self._solver = None
        self._d = None

    def __enter__(self) -> CuDSSBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["CuDSSBackend", "CuDSSSymbolicPool"]
