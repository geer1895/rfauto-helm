"""Honest hardware capability probe for optional AMD ROCm GPU runtime.

Zero fake GPU simulation, zero mock device factories.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
import subprocess
from typing import Any

import numpy as np
from scipy import sparse


def _detect_amd_gpu() -> str | None:
    """Safely detect AMD Radeon/Instinct GPU name via `rocm-smi` or `rocminfo` (2s timeout)."""
    for cmd in (
        ["rocm-smi", "--showproductname", "--csv"],
        ["rocminfo"],
    ):
        try:
            out = subprocess.check_output(
                cmd,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            if not out:
                continue
            if cmd[0] == "rocm-smi":
                for line in out.splitlines():
                    low = line.lower()
                    if line.strip() and "device" not in low and "card" in low:
                        parts = [p.strip() for p in line.split(",") if p.strip()]
                        if len(parts) >= 2:
                            return parts[1]
            else:
                for line in out.splitlines():
                    s = line.strip()
                    if s.startswith("Marketing Name:") or s.startswith("Name:"):
                        val = s.split(":", 1)[1].strip()
                        low_v = val.lower()
                        if val and ("amd" in low_v or "radeon" in low_v or "gfx" in low_v):
                            return val
        except Exception:  # noqa: BLE001
            continue
    return None


def probe_rocm_libraries() -> dict[str, Any]:
    """Safely probe AMD ROCm Python, shared-library, and GPU visibility without raising."""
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
    amd_gpu_name = _detect_amd_gpu()
    return {
        "cupy_rocm": cupy_rocm,
        "libraries": libs,
        "amd_gpu_name": amd_gpu_name,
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
            "AMD ROCm backend is an honest probe only (rocSOLVER lacks general complex-symmetric "
            "multifrontal sparse direct LU). For AMD GPU acceleration, build BSD-3 STRUMPACK "
            "with HIP/ROCm and set RFAUTO_HELM_STRUMPACK_LIB, or use backend='auto' for CPU."
        )

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        raise RuntimeError("ROCmBackend is an honest probe only; no active factorization.")

    def close(self) -> None:
        return None


__all__ = ["ROCmBackend", "probe_rocm_libraries"]
