"""Portable cross-vendor hardware & accelerator capability detection (zero machine hardcoding)."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any


@dataclass(slots=True, frozen=True)
class HardwareProfile:
    """Detected host CPU, SIMD ISA, accelerator, and sparse-backend capability envelope."""

    os_name: str
    arch: str
    cpu_vendor: str
    cpu_brand: str
    physical_cores: int
    logical_cores: int
    isa_tier: str
    avx512f: bool
    avx2: bool
    neon: bool
    nvidia_gpu: str | None
    amd_rocm_gpu: bool
    apple_silicon: bool
    available_backends: tuple[str, ...]
    recommended_backend: str
    recommended_precision: str
    recommended_subspace_workers: int
    amd_gpu_name: str | None = None
    backend_guidance: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["available_backends"] = list(self.available_backends)
        d["backend_guidance"] = list(self.backend_guidance)
        return d


def _detect_cpu_brand_and_vendor(os_name: str, arch: str) -> tuple[str, str]:
    brand = ""
    if os_name == "Windows":
        with contextlib.suppress(Exception):
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    brand = val.strip()
    if not brand and os_name == "Windows":
        with contextlib.suppress(Exception):
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | "
                    "Select-Object -First 1 -ExpandProperty Name)",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                brand = out
    if not brand:
        brand = platform.processor() or ""
    if os_name == "Darwin" and not brand:
        with contextlib.suppress(Exception):
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
    elif os_name == "Linux" and not brand:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        brand = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass

    low = brand.lower()
    if "amd" in low or "ryzen" in low or "epyc" in low:
        vendor = "AMD"
    elif "intel" in low or "xeon" in low or "core" in low:
        vendor = "Intel"
    elif "apple" in low or (os_name == "Darwin" and "arm" in arch.lower()):
        vendor = "Apple"
    elif "arm" in arch.lower() or "aarch64" in arch.lower():
        vendor = "ARM"
    else:
        vendor = "Unknown"
    return vendor, brand


def _detect_nvidia_gpu() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def _detect_physical_cores(os_name: str, logical: int) -> int:
    """Detect exact physical core count without assuming 2-way SMT/hyperthreading."""
    if os_name == "Windows":
        with contextlib.suppress(Exception):
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetLogicalProcessorInformationEx.argtypes = [
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.DWORD),
            ]
            k32.GetLogicalProcessorInformationEx.restype = wintypes.BOOL
            rel_core = 0  # RelationProcessorCore
            needed = wintypes.DWORD(0)
            k32.GetLogicalProcessorInformationEx(rel_core, None, ctypes.byref(needed))
            if needed.value > 0:
                buf = ctypes.create_string_buffer(needed.value)
                ok = k32.GetLogicalProcessorInformationEx(
                    rel_core, ctypes.byref(buf), ctypes.byref(needed)
                )
                if ok:
                    raw = buf.raw[: needed.value]
                    off = 0
                    cores = 0
                    while off + 8 <= len(raw):
                        rel = int.from_bytes(raw[off : off + 4], "little")
                        rec_size = int.from_bytes(raw[off + 4 : off + 8], "little")
                        if rec_size <= 0 or off + rec_size > len(raw):
                            break
                        if rel == rel_core:
                            cores += 1
                        off += rec_size
                    if cores >= 1:
                        return min(cores, logical)
    elif os_name == "Darwin":
        with contextlib.suppress(Exception):
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            val = int(out)
            if val >= 1:
                return min(val, logical)
    elif os_name == "Linux":
        with contextlib.suppress(Exception):
            pairs: set[tuple[str, str]] = set()
            phys_id = "0"
            core_id: str | None = None
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        if core_id is not None:
                            pairs.add((phys_id, core_id))
                        phys_id = "0"
                        core_id = None
                    elif stripped.lower().startswith("physical id"):
                        phys_id = stripped.split(":", 1)[1].strip()
                    elif stripped.lower().startswith("core id"):
                        core_id = stripped.split(":", 1)[1].strip()
            if core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return min(len(pairs), logical)
    return logical


@lru_cache(maxsize=1)
def detect_hardware_profile() -> HardwareProfile:
    """Probe CPU vendor, ISA tier, GPU accelerators, and available sparse backends once."""
    os_name = platform.system()
    arch = platform.machine()
    vendor, brand = _detect_cpu_brand_and_vendor(os_name, arch)
    logical = max(os.cpu_count() or 1, 1)
    physical = _detect_physical_cores(os_name, logical)

    isa_tier = "scalar"
    avx512f = False
    avx2 = False
    neon = False
    has_rust_faer = False
    try:
        from rfauto_helm import _helm_core

        if hasattr(_helm_core, "cpu_isa_info"):
            info = _helm_core.cpu_isa_info()
            isa_tier = str(info.get("active_tier", "scalar"))
            avx512f = bool(info.get("avx512f", False))
            avx2 = bool(info.get("avx2", False))
            neon = bool(info.get("neon", False))
        has_rust_faer = hasattr(_helm_core, "FaerSparseSymbolicPool")
    except ImportError:
        pass

    nvidia_gpu = _detect_nvidia_gpu()
    apple_silicon = bool(
        os_name == "Darwin" and ("arm" in arch.lower() or "aarch64" in arch.lower())
    )

    from rfauto_helm.backends.cudss_backend import CuDSSBackend
    from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend
    from rfauto_helm.backends.rocm_backend import probe_rocm_libraries
    from rfauto_helm.backends.strumpack_backend import StrumpackROCmBackend

    rocm_info = probe_rocm_libraries()
    rocm_ok = bool(rocm_info["available"])
    amd_gpu_name: str | None = rocm_info.get("amd_gpu_name")

    avail: list[str] = []
    if CuDSSBackend.is_available():
        avail.append("cudss")
    if rocm_ok:
        avail.append("rocm")
    if StrumpackROCmBackend.is_available():
        avail.append("strumpack_rocm")
    if MKLPardisoBackend.is_available():
        avail.append("mkl_pardiso")
    if has_rust_faer:
        avail.append("faer_sparse")
    avail.append("scipy")

    # Universal portable recommendation (zero hardcoded host assumptions;
    # measured on RX 9070 XT gfx1201: CPU MKL Pardiso still beats STRUMPACK-HIP
    # by 1.8x-7.3x up to 359k DOF, while STRUMPACK-HIP beats faer_sparse by 4x-18x).
    if "cudss" in avail:
        rec_backend = "cudss"
        rec_prec = "complex64"
    elif "mkl_pardiso" in avail:
        rec_backend = "mkl_pardiso"
        rec_prec = "complex128"
    elif "strumpack_rocm" in avail:
        rec_backend = "strumpack_rocm"
        rec_prec = "complex128"
    elif "faer_sparse" in avail:
        rec_backend = "faer_sparse"
        rec_prec = "complex128"
    else:
        rec_backend = "scipy"
        rec_prec = "complex128"

    guidance: list[str] = []
    if "mkl_pardiso" not in avail and arch.lower() in ("amd64", "x86_64"):
        guidance.append(
            "Install optional Intel oneMKL for 2x-6x faster 3D p=2 sweeps (up to 9.4x on "
            "60k+ DOF) and 3x-6x lower RAM vs pure-Rust faer_sparse: "
            'pip install "rfauto-helm[cpu-mkl] @ <wheel_or_git_url>"'
        )
    if nvidia_gpu and "cudss" not in avail:
        guidance.append(
            f"Detected NVIDIA GPU ({nvidia_gpu}) without cuDSS runtime; install "
            'pip install "rfauto-helm[gpu] @ <wheel_or_git_url>" '
            "(nvmath-python >= 1.1.0) to enable GPU direct LU."
        )
    if amd_gpu_name and "strumpack_rocm" not in avail:
        guidance.append(
            f"Detected AMD GPU ({amd_gpu_name}); rocm backend is probe-only (rocSOLVER lacks "
            "complex-symmetric sparse direct LU). Note: CPU [cpu-mkl] remains 1.8x-7.3x faster "
            "than STRUMPACK-HIP up to 359k DOF; STRUMPACK-HIP (default compression='none', "
            "precision='complex128'; GPU solve requires TPL_ENABLE_MAGMA=ON) speeds up 60k-359k+ "
            "DOF by 4x-18x vs faer_sparse when RFAUTO_HELM_STRUMPACK_LIB is set."
        )

    rec_workers = min(max(physical // 2, 1), 4) if physical >= 4 else 1

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_vendor=vendor,
        cpu_brand=brand,
        physical_cores=physical,
        logical_cores=logical,
        isa_tier=isa_tier,
        avx512f=avx512f,
        avx2=avx2,
        neon=neon,
        nvidia_gpu=nvidia_gpu,
        amd_rocm_gpu=rocm_ok,
        apple_silicon=apple_silicon,
        available_backends=tuple(avail),
        recommended_backend=rec_backend,
        recommended_precision=rec_prec,
        recommended_subspace_workers=rec_workers,
        amd_gpu_name=amd_gpu_name,
        backend_guidance=tuple(guidance),
    )


__all__ = ["HardwareProfile", "detect_hardware_profile"]
