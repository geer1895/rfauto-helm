"""Pre-flight peak RAM estimator for 3D/2.5D frequency-domain EM solves.

Uses stdlib OS probes (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux) with
zero external dependencies so CLI and Python callers can detect OOM risk and select OOC /
backend / basis caps before running a large sparse LDL^T factorization.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass(slots=True, frozen=True)
class MemoryEstimate:
    """Estimated peak RAM breakdown and advisory risk level for a sparse EM sweep."""

    n_dofs: int
    nnz: int
    est_factor_mb: float
    est_rb_mb: float
    est_operator_mb: float
    est_peak_total_mb: float
    available_ram_mb: float
    risk_level: Literal["low", "moderate", "high", "critical"]
    recommendations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_dofs": int(self.n_dofs),
            "nnz": int(self.nnz),
            "est_factor_mb": float(self.est_factor_mb),
            "est_rb_mb": float(self.est_rb_mb),
            "est_operator_mb": float(self.est_operator_mb),
            "est_peak_total_mb": float(self.est_peak_total_mb),
            "available_ram_mb": float(self.available_ram_mb),
            "risk_level": self.risk_level,
            "recommendations": list(self.recommendations),
        }


def _detect_available_ram_mb() -> float:
    """Query currently available physical RAM in MiB via OS stdlib (0.0 if unavailable)."""
    try:
        if sys.platform == "win32":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / (1024.0 * 1024.0)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def estimate_peak_memory(
    n_dofs: int,
    nnz: int = 0,
    *,
    n_components: int = 4,
    max_reduced_basis: int = 48,
    n_live_slots: int = 2,
    precision: str = "complex128",
    is_complex_symmetric: bool = True,
    available_ram_mb: float | None = None,
    ooc_enabled: bool = False,
) -> MemoryEstimate:
    """Estimate peak RAM footprint (MiB) for a 3D/2.5D semi-affine sparse FEM sweep.

    Uses standard 3D nested-dissection fill-in scaling (`O(N^(4/3))`) calibrated against
    empirical complex-symmetric `p=2` Nedelec LDL^T factors.
    """
    n = max(int(n_dofs), 0)
    nz = max(int(nnz), n * 18) if nnz <= 0 and n > 0 else max(int(nnz), 0)
    n_q = max(int(n_components), 1)
    r_max = max(int(max_reduced_basis), 2)
    slots = max(int(n_live_slots), 1)
    bytes_per_val = 8.0 if precision == "complex64" else 16.0
    sym_scale = 0.55 if is_complex_symmetric else 1.0
    mib = 1024.0 * 1024.0

    # Sparse semi-affine operator storage: CSR values (re/im) + int32/int64 indices
    est_operator_mb = (nz * (n_q * 8.0 + 12.0) + n * 64.0) / mib

    # 3D nested-dissection fill-in estimate: nnz(L) ~ C * N^(4/3) (capped reasonably for tiny N)
    if n > 0:
        fill_nnz = max(float(nz) * 4.0, 12.0 * (float(n) ** (4.0 / 3.0)) * sym_scale)
        # Keep in-core overhead factor of ~1.35x for workspace/supernode buffers
        factor_bytes = fill_nnz * (bytes_per_val + 4.0) * slots * 1.35
        if ooc_enabled:
            factor_bytes *= 0.35
        est_factor_mb = factor_bytes / mib
    else:
        est_factor_mb = 0.0

    # Reduced basis slabs (V + W + incremental QR residual basis Q_res)
    n_basis_vecs = r_max * (1 if is_complex_symmetric else 2) + min(r_max * 2, 128)
    est_rb_mb = (float(n) * float(n_basis_vecs) * 16.0) / mib

    est_peak_total_mb = est_operator_mb + est_factor_mb + est_rb_mb
    avail_mb = (
        float(available_ram_mb)
        if available_ram_mb is not None
        else _detect_available_ram_mb()
    )

    recs: list[str] = []
    if avail_mb <= 0.0:
        if est_peak_total_mb > 16384.0:
            risk: Literal["low", "moderate", "high", "critical"] = "high"
        elif est_peak_total_mb > 4096.0:
            risk = "moderate"
        else:
            risk = "low"
    else:
        ratio = est_peak_total_mb / avail_mb
        if ratio >= 0.90:
            risk = "critical"
        elif ratio >= 0.65:
            risk = "high"
        elif ratio >= 0.35:
            risk = "moderate"
        else:
            risk = "low"

    if risk in ("high", "critical"):
        if not ooc_enabled:
            recs.append(
                "Enable Out-of-Core factorization (--backend mkl_pardiso_64_ooc --ooc) "
                "or lower --ooc-max-core-mb."
            )
        if precision == "complex128":
            recs.append("Try --anchor-precision auto or complex64 with outer FP64 IR.")
        if r_max > 24:
            recs.append("Reduce max_reduced_basis to <= 24 to shrink slab memory.")
        recs.append("Consider coarsening the mesh or enabling PEC/PMC symmetry folding.")
    elif risk == "moderate":
        recs.append("Monitor peak RSS; consider --anchor-precision auto on tighter machines.")

    return MemoryEstimate(
        n_dofs=n,
        nnz=nz,
        est_factor_mb=round(est_factor_mb, 3),
        est_rb_mb=round(est_rb_mb, 3),
        est_operator_mb=round(est_operator_mb, 3),
        est_peak_total_mb=round(est_peak_total_mb, 3),
        available_ram_mb=round(avail_mb, 3),
        risk_level=risk,
        recommendations=tuple(recs),
    )


__all__ = ["MemoryEstimate", "estimate_peak_memory"]
