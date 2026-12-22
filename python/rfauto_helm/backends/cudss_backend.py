"""NVIDIA cuDSS 1.0 / nvmath-python 1.1+ GPU anchor backend (Iron Rule 4).

Enforces:
1. Strict F-order assertion on multi-RHS inputs (`CUDSS_LAYOUT_COL_MAJOR`).
2. Symmetric diagonal equilibration before factorization + post-factorize residual spot-check.
3. Complex-symmetric `SYMMETRIC` (A^T = A) mode for reciprocal Maxwell systems.
4. Never combines cuDSS hybrid host-device memory with batched solve.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.config import validate_numerical_redcard
from rfauto_helm.hardware.router import is_low_fp64_tensor_gpu
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate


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
        self._solver: Any = None
        self._d: np.ndarray | None = None
        self._dtype: np.dtype[Any] = np.dtype(np.complex64)
        self._is_complex_symmetric: bool = True
        self.fallback_triggered: bool = False
        self.last_spot_check_rel_res: float = 0.0
        self.active_matching_algorithm: str = "default"
        self.last_options: dict[str, Any] = {}

    @staticmethod
    def is_available() -> bool:
        try:
            import nvmath.sparse.advanced  # noqa: F401

            return True
        except (ImportError, OSError, RuntimeError):
            return False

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
        options: dict[str, Any] = {
            "matrix_type": matrix_type,
            "hybrid_memory_mode": self._hybrid_memory,
            "matching_algorithm": matching_algorithm,
            "precision": precision,
            "ozaki2_fp64_emulation": self.ozaki2_active,
        }
        if self.ozaki2_active:
            options["cublas_emulation_mode"] = "ozaki2_crt_fp64"
        self.last_options = dict(options)
        if self._solver_factory is not None:
            return self._solver_factory(A_eq, options=options)

        import nvmath.sparse.advanced as sp_adv

        solver = sp_adv.DirectSolver(
            A_eq,
            options={"sparse_system_type": matrix_type},
        )
        solver.plan()
        solver.factorize()
        return solver

    def _call_raw_solve(self, solver: Any, rhs: np.ndarray, *, transpose: bool) -> np.ndarray:
        try:
            return np.asarray(solver.solve(rhs, transpose=transpose), dtype=np.complex128)
        except TypeError:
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
