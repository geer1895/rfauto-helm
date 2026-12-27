"""BOM-safe text decoding and cross-platform process peak RSS telemetry."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

_BOM_UTF32_LE = b"\xff\xfe\x00\x00"
_BOM_UTF32_BE = b"\x00\x00\xfe\xff"
_BOM_UTF8 = b"\xef\xbb\xbf"
_BOM_UTF16_LE = b"\xff\xfe"
_BOM_UTF16_BE = b"\xfe\xff"


def decode_text_bytes(raw: bytes, *, errors: str = "strict") -> str:
    """Decode raw bytes respecting UTF-32/UTF-16/UTF-8 BOMs, with GB18030/CP1252 fallback."""
    if raw.startswith(_BOM_UTF32_LE):
        return raw[4:].decode("utf-32-le", errors=errors)
    if raw.startswith(_BOM_UTF32_BE):
        return raw[4:].decode("utf-32-be", errors=errors)
    if raw.startswith(_BOM_UTF8):
        return raw[3:].decode("utf-8", errors=errors)
    if raw.startswith(_BOM_UTF16_LE):
        return raw[2:].decode("utf-16-le", errors=errors)
    if raw.startswith(_BOM_UTF16_BE):
        return raw[2:].decode("utf-16-be", errors=errors)
    if errors == "strict":
        return raw.decode("utf-8", errors="strict")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        for enc in ("gb18030", "cp1252"):
            try:
                return raw.decode(enc, errors="strict")
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors=errors)


def read_text_bom_safe(path: str | Path, *, errors: str = "strict") -> str:
    """Read a text file handling UTF-32/UTF-16/UTF-8-SIG/UTF-8 encodings cleanly."""
    return decode_text_bytes(Path(path).read_bytes(), errors=errors)


def get_peak_rss_mb() -> float:
    """Return current process peak resident set size (working set) in MiB."""
    if sys.platform == "win32":
        try:

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()

            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32]
            fn.restype = ctypes.c_int
            ok = fn(handle, ctypes.byref(counters), counters.cb)
            if ok and counters.PeakWorkingSetSize > 0:
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:  # noqa: BLE001
            return 0.0
        return 0.0

    try:
        import resource

        ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if ru_maxrss <= 0.0:
            return 0.0
        if sys.platform == "darwin":
            return ru_maxrss / (1024.0 * 1024.0)
        return ru_maxrss / 1024.0
    except Exception:  # noqa: BLE001
        return 0.0


__all__ = [
    "decode_text_bytes",
    "get_peak_rss_mb",
    "read_text_bom_safe",
]
