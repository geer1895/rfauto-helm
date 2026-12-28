"""Progressive sparse linear solver backends (lazy `entry_points`-backed registry).

Strictly zero eager imports of optional GPU/MKL/STRUMPACK modules at package import time.
All public backend classes remain 100% accessible via lazy module-level ``__getattr__``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from rfauto_helm.backends.base import LinearBackend, assert_fortran_rhs
from rfauto_helm.backends.registry import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendRegistry,
    BackendSpec,
    backend_registry,
)

if TYPE_CHECKING:
    from rfauto_helm.backends.cudss_backend import CuDSSBackend
    from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
    from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend, MKLPardisoBackend
    from rfauto_helm.backends.rocm_backend import ROCmBackend
    from rfauto_helm.backends.scipy_fallback import SciPyFallbackBackend
    from rfauto_helm.backends.strumpack_backend import StrumpackROCmBackend

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CuDSSBackend": ("rfauto_helm.backends.cudss_backend", "CuDSSBackend"),
    "FaerSparseBackend": ("rfauto_helm.backends.faer_sparse_backend", "FaerSparseBackend"),
    "MKLPardiso64Backend": ("rfauto_helm.backends.mkl_pardiso_backend", "MKLPardiso64Backend"),
    "MKLPardisoBackend": ("rfauto_helm.backends.mkl_pardiso_backend", "MKLPardisoBackend"),
    "ROCmBackend": ("rfauto_helm.backends.rocm_backend", "ROCmBackend"),
    "SciPyFallbackBackend": ("rfauto_helm.backends.scipy_fallback", "SciPyFallbackBackend"),
    "StrumpackROCmBackend": ("rfauto_helm.backends.strumpack_backend", "StrumpackROCmBackend"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr_name = target
    mod = importlib.import_module(mod_path)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def select_backend(name: str = "auto") -> LinearBackend:
    """Select an available sparse direct anchor backend via the lazy `backend_registry`."""
    return backend_registry.select(name)


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRegistry",
    "BackendSpec",
    "CuDSSBackend",
    "FaerSparseBackend",
    "LinearBackend",
    "MKLPardiso64Backend",
    "MKLPardisoBackend",
    "ROCmBackend",
    "SciPyFallbackBackend",
    "StrumpackROCmBackend",
    "assert_fortran_rhs",
    "backend_registry",
    "select_backend",
]
