"""Zero-exploration runtime execution router adapting cleanly to any CPU/GPU host."""

from __future__ import annotations

from dataclasses import dataclass

from rfauto_helm.config import SolverConfig
from rfauto_helm.hardware.profile import HardwareProfile, detect_hardware_profile


@dataclass(slots=True, frozen=True)
class RuntimePlan:
    """Concrete portable execution plan resolved from host hardware + user config."""

    backend_name: str
    anchor_precision: str
    parallel_subspaces: bool
    subspace_workers: int
    reason: str
    ozaki2_fp64_emulation: bool = False
    ozaki2_reason: str = ""


def is_low_fp64_tensor_gpu(gpu_name: str | None) -> bool:
    """Return True for NVIDIA GPUs with low native FP64 (1:64) but high Tensor Core throughput
    (e.g., GeForce RTX 40/50, Ada L4/L40/L40S, RTX PRO Blackwell, B40/GB10) where CUDA 13.4+
    cuBLAS Ozaki-II CRT exact FP64 emulation unlocks lossless FP64 supernode speedups.
    Returns False for full-FP64 datacenter GPUs (A100/H100/H200/B100/B200/GB200).
    """
    if not gpu_name:
        return False
    low = gpu_name.strip().lower()
    # Native high-FP64 datacenter GPUs do not need Ozaki-II emulation by default
    native_fp64_tokens = ("a100", "h100", "h200", "b100", "b200", "gb200", "v100", "mi250", "mi300")
    if any(tok in low for tok in native_fp64_tokens):
        return False
    low_fp64_tokens = (
        "rtx",
        "geforce",
        "l40",
        "l4",
        "ada",
        "blackwell",
        "b40",
        "gb10",
        "t4",
        "a10",
        "a40",
    )
    return any(tok in low for tok in low_fp64_tokens)


def resolve_runtime_plan(
    config: SolverConfig,
    *,
    n_dof: int = 0,
    n_subspaces: int = 1,
    profile: HardwareProfile | None = None,
) -> RuntimePlan:
    """Resolve portable `(backend, precision, concurrency, ozaki2)` honoring overrides first."""
    prof = profile or detect_hardware_profile()

    if config.backend == "auto":
        backend = prof.recommended_backend
        reason = f"auto({prof.cpu_vendor}/{prof.isa_tier})"
    else:
        backend = config.backend
        reason = f"explicit({config.backend})"

    oz_policy = config.ozaki2_fp64_emulation
    oz_active = False
    oz_reason = "off"
    if backend == "cudss":
        if oz_policy == "force_on":
            oz_active = True
            oz_reason = "forced_crt_fp64_tensor_core(cuda>=13.4_cublas)"
        elif oz_policy == "auto" and is_low_fp64_tensor_gpu(prof.nvidia_gpu):
            oz_active = True
            oz_reason = f"auto_low_fp64_tensor_gpu({prof.nvidia_gpu})_crt_fp64_emulation"
        else:
            oz_active = False
            oz_reason = "native_fp64_or_disabled"
    else:
        oz_active = False
        oz_reason = "cpu_fallback_native_fp64"

    raw_prec = config.anchor_precision
    if raw_prec == "auto":
        if backend == "cudss" and oz_active:
            # Ozaki-II CRT emulation delivers exact FP64 via Tensor Cores on RTX/Blackwell
            prec = "complex128"
            reason += "+gpu_ozaki2_crt_fp64"
        elif backend in ("cudss", "rocm"):
            prec = "complex64"
            reason += "+gpu_fp32_ir"
        elif n_dof >= 40_000:
            # Large 3D systems: factorization dominates triangular solve -> guarded complex64 + IR
            prec = "complex64"
            reason += "+large3d_fp32_ir"
        else:
            # 2D/2.5D CPU: direct FP64 eliminates 2-3 IR solves (~1.69x faster & exact)
            prec = "complex128"
            reason += "+cpu_fp64_direct"
    else:
        prec = raw_prec

    par_sub = bool(config.enable_parallel_subspaces and n_subspaces >= 2 and n_dof >= 4096)
    workers = min(n_subspaces, prof.recommended_subspace_workers) if par_sub else 1
    return RuntimePlan(
        backend_name=backend,
        anchor_precision=prec,
        parallel_subspaces=par_sub,
        subspace_workers=workers,
        reason=reason,
        ozaki2_fp64_emulation=oz_active,
        ozaki2_reason=oz_reason,
    )


__all__ = ["RuntimePlan", "is_low_fp64_tensor_gpu", "resolve_runtime_plan"]
