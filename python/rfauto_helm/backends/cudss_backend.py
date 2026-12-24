"""NVIDIA cuDSS 1.0 / nvmath-python 1.1+ GPU anchor backend (Iron Rule 4).

Enforces:
1. Strict F-order assertion on multi-RHS inputs (`CUDSS_LAYOUT_COL_MAJOR`).
2. Symmetric diagonal equilibration before factorization + post-factorize residual spot-check.
3. Complex-symmetric `SYMMETRIC` (A^T = A) mode for reciprocal Maxwell systems.
4. Never combines cuDSS hybrid host-device memory with batched solve.
5. Real option passthrough (`ozaki2_fp64_emulation`, `hybrid_memory_mode`, `matching_algorithm`,
   `precision`) guarded by `validate_numerical_redcard` (Blacklist #3: lossless CRT Ozaki-II
   allowed; lossy FP8/INT8 LU strictly forbidden) + persistent LRU `CuDSSSymbolicPool`.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.config import validate_numerical_redcard
from rfauto_helm.hardware.router import is_low_fp64_tensor_gpu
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
    """Best-effort deterministic cleanup of a cuDSS / nvmath DirectSolver handle."""
    if solver is None:
        return
    for method_name in ("free", "close"):
        fn = getattr(solver, method_name, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                fn()
            return


class CuDSSSymbolicPool:
    """Persistent LRU pool reusing analyzed cuDSS / nvmath symbolic plans across sweeps & morphs."""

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
        A_fac: sparse.csr_matrix,
        builder_fn: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Return `(solver, cache_hit)` reusing analyzed symbolic handle when pattern matches."""
        cached = self._entries.get(key)
        if cached is not None:
            reset_fn = getattr(cached, "reset_operands", None)
            fac_fn = getattr(cached, "factorize", None)
            if callable(reset_fn) and callable(fac_fn):
                try:
                    reset_fn(a=A_fac)
                    fac_fn()
                    self._entries.move_to_end(key)
                    self.symbolic_hits += 1
                    return cached, True
                except Exception:  # noqa: BLE001
                    _release_solver_handle(self._entries.pop(key, None))
            else:
                # Mock or handle without reset_operands: evict stale entry and rebuild cleanly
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
    name: str = "cudss"

    def __init__(
        self,
        *,
        solver_factory: Callable[..., Any] | None = None,
        spot_check_tol: float = 1e-3,
        hybrid_memory: bool = False,
        batched: bool = False,
        ozaki2_fp64_emulation: Literal["auto", "force_on", "off"] = "auto",
        gpu_name: str | None = None,
        symbolic_pool: CuDSSSymbolicPool | None = None,
    ) -> None:
        if hybrid_memory and batched:
            raise ValueError(
                "Iron Rule 4 violation: never combine cuDSS hybrid host-device memory "
                "with batched solve."
            )
        if ozaki2_fp64_emulation not in ("auto", "force_on", "off"):
            raise ValueError(
                f"Unsupported ozaki2_fp64_emulation {ozaki2_fp64_emulation!r}; "
                "expected 'auto', 'force_on', or 'off'."
            )
        self._solver_factory = solver_factory
        self._spot_check_tol = float(spot_check_tol)
        self._hybrid_memory = bool(hybrid_memory)
        self._batched = bool(batched)
        self._ozaki2_policy: Literal["auto", "force_on", "off"] = ozaki2_fp64_emulation
        self._gpu_name = gpu_name
        self.ozaki2_active: bool = (
            True
            if ozaki2_fp64_emulation == "force_on"
            else (False if ozaki2_fp64_emulation == "off" else is_low_fp64_tensor_gpu(gpu_name))
        )
        self._symbolic_pool = symbolic_pool
        self._solver: Any = None
        self._d: np.ndarray | None = None
        self._dtype: np.dtype[Any] = np.dtype(np.complex64)
        self._is_complex_symmetric: bool = True
        self.fallback_triggered: bool = False
        self.last_spot_check_rel_res: float = 0.0
        self.active_matching_algorithm: str = "default"
        self.last_options: dict[str, Any] = {}
        self.applied_options: dict[str, Any] = {}
        self.last_symbolic_cache_hit: bool = False

    @staticmethod
    def is_available() -> bool:
        try:
            import nvmath.sparse.advanced  # noqa: F401

            return True
        except (ImportError, OSError, RuntimeError):
            return False

    def _instantiate_nvmath_solver(
        self,
        sp_adv: Any,
        A_eq: sparse.csr_matrix,
        nvmath_options: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Pass full options to `nvmath.sparse.advanced.DirectSolver` with version negotiation."""
        try:
            solver = sp_adv.DirectSolver(A_eq, options=dict(nvmath_options))
            return solver, dict(nvmath_options)
        except (TypeError, ValueError):
            # Progressive negotiation for older nvmath releases that accept a subset of keys
            negotiated = dict(nvmath_options)
            for opt_key in (
                "cublas_emulation_mode",
                "ozaki2_fp64_emulation",
                "precision",
                "matching_algorithm",
                "hybrid_memory_mode",
            ):
                if opt_key not in negotiated:
                    continue
                negotiated.pop(opt_key)
                try:
                    solver = sp_adv.DirectSolver(A_eq, options=dict(negotiated))
                    return solver, dict(negotiated)
                except (TypeError, ValueError):
                    continue
            minimal = {"sparse_system_type": nvmath_options["sparse_system_type"]}
            solver = sp_adv.DirectSolver(A_eq, options=minimal)
            return solver, minimal

    def _build_solver(
        self,
        A_eq: sparse.csr_matrix,
        *,
        is_complex_symmetric: bool,
        precision: str,
        matching_algorithm: str,
    ) -> Any:
        matrix_type = "SYMMETRIC" if is_complex_symmetric else "GENERAL"
        validate_numerical_redcard(precision, context="CuDSSBackend.precision")
        validate_numerical_redcard(
            matching_algorithm, context="CuDSSBackend.matching_algorithm"
        )
        options: dict[str, Any] = {
            "matrix_type": matrix_type,
            "sparse_system_type": matrix_type,
            "hybrid_memory_mode": self._hybrid_memory,
            "matching_algorithm": matching_algorithm,
            "precision": precision,
            "ozaki2_fp64_emulation": self.ozaki2_active,
        }
        if self.ozaki2_active:
            options["cublas_emulation_mode"] = "ozaki2_crt_fp64"
        self.last_options = dict(options)

        def _create_fresh() -> Any:
            if self._solver_factory is not None:
                self.applied_options = dict(options)
                return self._solver_factory(A_eq, options=dict(options))

            import nvmath.sparse.advanced as sp_adv

            nvmath_opts = {k: v for k, v in options.items() if k != "matrix_type"}
            solver, accepted = self._instantiate_nvmath_solver(sp_adv, A_eq, nvmath_opts)
            self.applied_options = accepted
            solver.plan()
            solver.factorize()
            return solver

        if self._symbolic_pool is not None:
            pool_key = (
                _csr_structure_fingerprint(A_eq),
                matrix_type,
                precision,
                self._hybrid_memory,
                self.ozaki2_active,
                matching_algorithm,
            )
            solver, hit = self._symbolic_pool.acquire_or_build(pool_key, A_eq, _create_fresh)
            self.last_symbolic_cache_hit = hit
            if hit:
                self.applied_options = dict(options)
            return solver

        self.last_symbolic_cache_hit = False
        return _create_fresh()

    def _call_raw_solve(self, solver: Any, rhs: np.ndarray, *, transpose: bool) -> np.ndarray:
        try:
            return np.asarray(solver.solve(rhs, transpose=transpose), dtype=np.complex128)
        except TypeError as exc:
            # P0-5: NEVER silently drop transpose=True onto A x = b (Iron Rule 1 violation!).
            if transpose:
                raise RuntimeError(
                    "cuDSS solver backend does not support transpose=True; "
                    "refusing silent non-transpose solve (Iron Rule 1)."
                ) from exc
            return np.asarray(solver.solve(rhs), dtype=np.complex128)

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
        self._dtype = np.dtype(np.complex64 if precision == "complex64" else np.complex128)
        self._is_complex_symmetric = bool(is_complex_symmetric)

        A_eq, d = symmetric_diagonal_equilibrate(A)
        self._d = d
        A_fac = A_eq.astype(self._dtype, copy=False)

        self.fallback_triggered = False
        self.active_matching_algorithm = "default"
        solver = self._build_solver(
            A_fac,
            is_complex_symmetric=self._is_complex_symmetric,
            precision=precision,
            matching_algorithm="default",
        )

        # Single deterministic post-factorization residual spot-check (Iron Rule 4).
        n = int(A_eq.shape[0])
        rng = np.random.default_rng(2026)
        b_probe = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
        b_probe_norm = float(np.linalg.norm(b_probe))
        x_probe = self._call_raw_solve(
            solver, b_probe.astype(self._dtype, copy=False), transpose=False
        )
        rel_res = float(np.linalg.norm(b_probe - (A_eq @ x_probe)) / max(b_probe_norm, 1e-30))
        self.last_spot_check_rel_res = rel_res

        if not np.isfinite(rel_res) or rel_res > self._spot_check_tol:
            self.fallback_triggered = True
            self.active_matching_algorithm = "ALG_1"
            if self._symbolic_pool is None:
                _release = getattr(solver, "close", None) or getattr(solver, "free", None)
                if callable(_release):
                    _release()
            solver = self._build_solver(
                A_fac,
                is_complex_symmetric=self._is_complex_symmetric,
                precision=precision,
                matching_algorithm="ALG_1",
            )
            x_retry = self._call_raw_solve(
                solver, b_probe.astype(self._dtype, copy=False), transpose=False
            )
            self.last_spot_check_rel_res = float(
                np.linalg.norm(b_probe - (A_eq @ x_retry)) / max(b_probe_norm, 1e-30)
            )

        self._solver = solver

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if self._solver is None or self._d is None:
            raise RuntimeError("factorize() must be called before solve().")

        is_1d = np.ndim(B) == 1
        if not is_1d:
            assert_fortran_rhs(B)
            b_eq = np.asfortranarray((self._d[:, np.newaxis] * B).astype(self._dtype, copy=False))
        else:
            b_eq = np.ascontiguousarray((self._d * B).astype(self._dtype, copy=False))

        use_trans = bool(transpose and not self._is_complex_symmetric)
        x_eq = self._call_raw_solve(self._solver, b_eq, transpose=use_trans)

        if not is_1d:
            return np.asfortranarray(self._d[:, np.newaxis] * x_eq, dtype=np.complex128)
        return np.asarray(self._d * x_eq, dtype=np.complex128)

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
