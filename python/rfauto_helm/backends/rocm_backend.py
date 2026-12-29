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


def _detect_amd_gpu_windows_hip() -> str | None:
    """Detect AMD GPU name via driver-shipped HIP runtime (`amdhip64*.dll`) on Windows."""
    import ctypes
    import sys

    if sys.platform != "win32":
        return None
    for dll_name in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
        try:
            lib = ctypes.WinDLL(dll_name)
            hip_init = lib.hipInit
            hip_init.argtypes = [ctypes.c_uint]
            hip_init.restype = ctypes.c_int
            if hip_init(0) != 0:
                continue
            count = ctypes.c_int(0)
            hip_cnt = lib.hipGetDeviceCount
            hip_cnt.argtypes = [ctypes.POINTER(ctypes.c_int)]
            hip_cnt.restype = ctypes.c_int
            if hip_cnt(ctypes.byref(count)) != 0 or count.value <= 0:
                continue
            buf = ctypes.create_string_buffer(256)
            hip_name = lib.hipDeviceGetName
            hip_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            hip_name.restype = ctypes.c_int
            if hip_name(buf, len(buf), 0) == 0:
                name = buf.value.decode("utf-8", errors="ignore").strip()
                if name:
                    return name
        except Exception:  # noqa: BLE001
            continue
    return None


def _detect_amd_gpu_windows_cim() -> str | None:
    """Fallback AMD display adapter detection on Windows via PowerShell CIM (2s timeout)."""
    import sys

    if sys.platform != "win32":
        return None
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name)",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        for line in out.splitlines():
            s = line.strip()
            low = s.lower()
            if s and ("amd" in low or "radeon" in low or "instinct" in low):
                return s
    except Exception:  # noqa: BLE001
        pass
    return None


def _parse_rocminfo_gpu_name(text: str) -> str | None:
    """Extract Marketing Name / Name strictly from `Device Type: GPU` agents in `rocminfo`."""
    in_gpu_agent = False
    pending_name: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Agent ") or s.startswith("*******"):
            if in_gpu_agent and pending_name:
                return pending_name
            in_gpu_agent = False
            pending_name = None
            continue
        if s.startswith("Device Type:"):
            dtype = s.split(":", 1)[1].strip().upper()
            in_gpu_agent = dtype == "GPU"
            if not in_gpu_agent:
                pending_name = None
            continue
        if s.startswith("Marketing Name:") or s.startswith("Name:"):
            val = s.split(":", 1)[1].strip()
            low_v = val.lower()
            if val and any(tok in low_v for tok in ("amd", "radeon", "instinct", "gfx")):
                if in_gpu_agent:
                    return val
                pending_name = pending_name or val
    if in_gpu_agent and pending_name:
        return pending_name
    return None


def _detect_amd_gpu() -> str | None:
    """Safely detect AMD Radeon/Instinct GPU name on Linux (`rocm-smi`/`rocminfo`) or Windows."""
    import sys

    if sys.platform == "win32":
        hip_name = _detect_amd_gpu_windows_hip()
        if hip_name:
            return hip_name
        cim_name = _detect_amd_gpu_windows_cim()
        if cim_name:
            return cim_name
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
                gpu_name = _parse_rocminfo_gpu_name(out)
                if gpu_name:
                    return gpu_name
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
