"""Honest hardware capability probe for optional AMD ROCm GPU runtime.

Zero fake GPU simulation, zero mock device factories.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
from typing import Any

import numpy as np
from scipy import sparse


def probe_rocm_libraries() -> dict[str, Any]:
    """Safely probe AMD ROCm Python and shared-library availability without raising."""
    cupy_rocm = False
    if importlib.util.find_spec("cupy") is not None:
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
    """Thin hardware probe for optional AMD ROCm runtime (`cupy-rocm` + `rocSOLVER`)."""

    name: str = "rocm"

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
        raise RuntimeError(
            "AMD ROCm backend is not wired on this host (requires Instinct/Radeon ROCm GPU + "
            "cupy-rocm + librocsolver/libhipsolver). Use backend='auto' for CPU fallback."
        )

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        raise RuntimeError("ROCmBackend is an honest probe only; no active factorization.")

    def close(self) -> None:
        return None


__all__ = ["ROCmBackend", "probe_rocm_libraries"]
