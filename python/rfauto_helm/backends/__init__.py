"""Progressive sparse linear solver backends (SciPy / faer / MKL PARDISO / ROCm / cuDSS)."""

from __future__ import annotations

from rfauto_helm.backends.base import LinearBackend, assert_fortran_rhs
from rfauto_helm.backends.cudss_backend import CuDSSBackend
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend, MKLPardisoBackend
from rfauto_helm.backends.rocm_backend import ROCmBackend
from rfauto_helm.backends.scipy_fallback import SciPyFallbackBackend


def select_backend(name: str = "auto") -> LinearBackend:
    """Select an available sparse direct anchor backend with graceful portable fallback."""
    if name == "cudss":
        if not CuDSSBackend.is_available():
            raise RuntimeError("Requested backend 'cudss' is not available in this environment.")
        return CuDSSBackend()
    if name == "rocm":
        if not ROCmBackend.is_available():
            raise RuntimeError("Requested backend 'rocm' is not available in this environment.")
        return ROCmBackend()
    if name == "mkl_pardiso_64":
        return MKLPardiso64Backend()
    if name == "mkl_pardiso_64_ooc":
        return MKLPardiso64Backend(ooc_mode=2)
    if name == "mkl_pardiso":
        if not MKLPardisoBackend.is_available():
            raise RuntimeError(
                "Requested backend 'mkl_pardiso' is not available in this environment."
            )
        return MKLPardisoBackend()
    if name == "faer_sparse":
        if not FaerSparseBackend.is_available():
            raise RuntimeError(
                "Requested backend 'faer_sparse' is not available in this environment."
            )
        return FaerSparseBackend()
    if name == "scipy":
        return SciPyFallbackBackend()
    if name == "auto":
        if CuDSSBackend.is_available():
            return CuDSSBackend()
        if MKLPardisoBackend.is_available():
            return MKLPardisoBackend()
        if FaerSparseBackend.is_available():
            return FaerSparseBackend()
        return SciPyFallbackBackend()
    raise ValueError(f"Unknown backend name: {name!r}")


__all__ = [
    "CuDSSBackend",
    "FaerSparseBackend",
    "LinearBackend",
    "MKLPardiso64Backend",
    "MKLPardisoBackend",
    "ROCmBackend",
    "SciPyFallbackBackend",
    "assert_fortran_rhs",
    "select_backend",
]
