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


def resolve_runtime_plan(
    config: SolverConfig,
    *,
    n_dof: int = 0,
    n_subspaces: int = 1,
    profile: HardwareProfile | None = None,
) -> RuntimePlan:
    """Resolve portable `(backend, precision, concurrency)` honoring explicit overrides first."""
    prof = profile or detect_hardware_profile()

    if config.backend == "auto":
        backend = prof.recommended_backend
        reason = f"auto({prof.cpu_vendor}/{prof.isa_tier})"
    else:
        backend = config.backend
        reason = f"explicit({config.backend})"

    raw_prec = config.anchor_precision
    if raw_prec == "auto":
        if backend in ("cudss", "rocm"):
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
    )


__all__ = ["RuntimePlan", "resolve_runtime_plan"]
