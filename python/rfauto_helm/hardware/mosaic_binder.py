"""Mosaic-inspired deterministic roofline cost-model operator-to-kernel binder (`v2.2.0`).

Replaces ad-hoc platform `if/else` trees with a declarative registry of `KernelCandidate`
specifications evaluated against `OperatorSpec` and dynamically probed `BackendCapability`
profiles. Strictly enforces all 21 numerical red-card bans via `validate_numerical_redcard`,
the 32-bit `2.14e9 nnz` indexing ceiling (`pardiso` -> `pardiso_64` / `faer_sparse`), and
host memory budgets (escalating to Out-of-Core `pardiso_64` OOC when fill-in exceeds RAM).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from rfauto_helm.config import validate_numerical_redcard
from rfauto_helm.hardware.profile import HardwareProfile, detect_hardware_profile

OpKind = Literal["spmv", "spmm", "direct_lu", "iterative_krylov", "bilin_contract"]

I32_NNZ_LIMIT: int = 2_147_483_647

# Extended 21-item red-card tokens enforced in addition to config.FORBIDDEN_NUMERICAL_ALGORITHMS
_EXTENDED_REDCARD_TOKENS: frozenset[str] = frozenset(
    {
        "muon",
        "newton_schulz_krylov",
        "mod_spatial_freeze",
        "blockwise_mxfp8",
        "schwinger",
        "complex_detour",
        "pole_tracking",
        "coarse_to_fine",
        "sgmres",
        "tci_sweep",
        "restir_yield",
        "binary_pce",
        "paged_matrix_cow",
        "think_time",
        "contextual_bandit",
        "loop_behind",
        "physics_nix",
        "walk_on_spheres",
        "wos",
        "dapo",
        "rlvr",
        "mcts_elim",
        "egg",
        "egglog",
        "subspace_jepa",
        "wp_tape",
    }
)


def _enforce_all_redcards(token: str, *, context: str) -> None:
    """Enforce `config.validate_numerical_redcard` plus all 21 red-card architecture bans."""
    if not token:
        return
    validate_numerical_redcard(token, context=context)
    norm = str(token).strip().lower().replace("-", "_").replace(" ", "_")
    if norm in _EXTENDED_REDCARD_TOKENS:
        raise ValueError(
            f"Red-card architecture violation in {context}: {token!r} is permanently blacklisted "
            "(AGENTS.md 21-item numerical red-card list)."
        )


@dataclass(slots=True, frozen=True)
class OperatorSpec:
    """Platform-independent description of a sparse linear algebra / EM operator invocation."""

    op_kind: OpKind
    n_dof: int
    nnz: int
    n_rhs: int = 1
    is_complex_symmetric: bool = True
    precision_mode: str = "complex128"
    memory_budget_bytes: int = 24 * 1024**3
    block_density: float = 0.0
    row_nnz_cv: float = 0.25
    algorithm_hint: str = ""
    require_ooc: bool = False

    def __post_init__(self) -> None:
        if self.n_dof < 0 or self.nnz < 0 or self.n_rhs < 1:
            raise ValueError(
                f"Invalid OperatorSpec dimensions: n_dof={self.n_dof}, nnz={self.nnz}, "
                f"n_rhs={self.n_rhs}"
            )
        _enforce_all_redcards(self.precision_mode, context="OperatorSpec.precision_mode")
        _enforce_all_redcards(self.algorithm_hint, context="OperatorSpec.algorithm_hint")


@dataclass(slots=True, frozen=True)
class BackendCapability:
    """Detected hardware & software kernel capability envelope."""

    name: str
    available: bool
    peak_gflops_fp64: float
    mem_bandwidth_gbs: float
    max_memory_bytes: int
    supports_i64_index: bool
    supports_ooc: bool
    supports_ops: tuple[OpKind, ...]
    preferred_sparse_format: str = "csr"
    notes: str = ""


@dataclass(slots=True, frozen=True)
class CandidateEvaluation:
    """Result of scoring one registered `KernelCandidate` against an `OperatorSpec`."""

    backend_name: str
    sparse_format: str
    feasible: bool
    estimated_time_s: float
    estimated_memory_bytes: int
    arithmetic_intensity: float
    ooc_enabled: bool
    use_i64_index: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CostEvaluator = Callable[[OperatorSpec, BackendCapability], CandidateEvaluation]


@dataclass(slots=True, frozen=True)
class KernelCandidate:
    """Declarative registry entry pairing a backend name with its deterministic cost model."""

    backend_name: str
    supported_ops: tuple[OpKind, ...]
    evaluator: CostEvaluator


@dataclass(slots=True, frozen=True)
class BindingDecision:
    """Explainable operator-to-kernel binding output from `MosaicOperatorBinder`."""

    op_kind: OpKind
    selected_backend: str
    selected_format: str
    estimated_time_s: float
    estimated_memory_bytes: int
    arithmetic_intensity_flops_per_byte: float
    ooc_enabled: bool
    use_i64_index: bool
    reason: str
    fallback_chain: tuple[str, ...]
    ranked_candidates: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_kind": self.op_kind,
            "selected_backend": self.selected_backend,
            "selected_format": self.selected_format,
            "estimated_time_s": self.estimated_time_s,
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "arithmetic_intensity_flops_per_byte": self.arithmetic_intensity_flops_per_byte,
            "ooc_enabled": self.ooc_enabled,
            "use_i64_index": self.use_i64_index,
            "reason": self.reason,
            "fallback_chain": list(self.fallback_chain),
            "ranked_candidates": list(self.ranked_candidates),
        }


def _estimate_spmv_spmm_work(op: OperatorSpec) -> tuple[float, float, int]:
    """Return `(flops, bytes_moved, working_set_bytes)` for complex128 SpMV/SpMM/bilin."""
    # Complex multiply-add = 8 FLOPs per nnz per RHS
    nrhs = max(1, int(op.n_rhs))
    flops = float(max(op.nnz, 1)) * 8.0 * float(nrhs)
    if op.op_kind == "bilin_contract":
        flops += float(max(op.n_dof, 1)) * 8.0 * float(nrhs)
    elif op.op_kind == "iterative_krylov":
        # Assume ~20 Krylov iterations amortized cost estimate
        flops *= 20.0
    # Matrix values (16 B complex128 + 8 B index) + X/Y vectors (16 B * nrhs * 2)
    mat_bytes = int(op.nnz) * 24 + int(op.n_dof + 1) * 8
    vec_bytes = int(op.n_dof) * 16 * nrhs * 2
    bytes_moved = float(mat_bytes + vec_bytes)
    if op.op_kind == "iterative_krylov":
        bytes_moved *= 20.0
    return flops, max(bytes_moved, 1.0), mat_bytes + vec_bytes


def _estimate_direct_lu_work(op: OperatorSpec) -> tuple[float, int]:
    """Estimate complex128 sparse direct LU FLOPs and peak factor bytes (3D FEM scaling)."""
    n = max(int(op.n_dof), 1)
    nnz = max(int(op.nnz), n)
    # 3D nested-dissection sparse fill-in approximation: nnz_L ~ 4 * nnz * (n^(1/3) / 6)
    fill_factor = max(2.5, (float(n) ** (1.0 / 3.0)) * 0.65)
    if op.is_complex_symmetric:
        fill_factor *= 0.58  # LDL^T upper triangle saves ~42% factor memory & FLOPs
    nnz_factor = float(nnz) * fill_factor
    flops = max(8.0 * nnz_factor * (float(n) ** (1.0 / 3.0)), 8.0 * float(nnz))
    bytes_per_entry = 12 if op.precision_mode == "complex64" else 24
    est_mem = int(nnz_factor * bytes_per_entry + n * 64 * max(op.n_rhs, 1))
    return flops, est_mem


def _eval_sparse_kernel(
    op: OperatorSpec,
    cap: BackendCapability,
    *,
    fmt: str,
    efficiency: float,
    overhead_s: float,
) -> CandidateEvaluation:
    flops, bytes_moved, working_bytes = _estimate_spmv_spmm_work(op)
    ai = flops / bytes_moved
    if not cap.available:
        return CandidateEvaluation(
            cap.name, fmt, False, float("inf"), working_bytes, ai, False, cap.supports_i64_index,
            "backend_unavailable",
        )
    if op.nnz > I32_NNZ_LIMIT and not cap.supports_i64_index:
        return CandidateEvaluation(
            cap.name, fmt, False, float("inf"), working_bytes, ai, False, False,
            "exceeds_i32_nnz_limit",
        )
    if working_bytes > min(op.memory_budget_bytes, cap.max_memory_bytes):
        return CandidateEvaluation(
            cap.name, fmt, False, float("inf"), working_bytes, ai, False, cap.supports_i64_index,
            "exceeds_memory_budget",
        )

    # Format-specific bandwidth / locality factor
    fmt_factor = 1.0
    if fmt == "bcsr":
        # Padding waste penalizes BCSR when matrix lacks dense block structure
        fmt_factor = 1.65 if op.block_density < 0.65 else 0.72
    elif fmt == "sell_c_sigma":
        if op.n_dof >= 16 and (op.n_rhs >= 2 or op.row_nnz_cv >= 0.15 or op.n_dof >= 64):
            fmt_factor = 0.78
        else:
            fmt_factor = 1.15
    elif fmt == "csr":
        fmt_factor = 1.0

    t_compute = flops / max(cap.peak_gflops_fp64 * 1e9 * efficiency, 1.0)
    t_mem = (bytes_moved * fmt_factor) / max(cap.mem_bandwidth_gbs * 1e9 * efficiency, 1.0)
    est_t = overhead_s + max(t_compute, t_mem)
    return CandidateEvaluation(
        backend_name=cap.name,
        sparse_format=fmt,
        feasible=True,
        estimated_time_s=est_t,
        estimated_memory_bytes=working_bytes,
        arithmetic_intensity=ai,
        ooc_enabled=False,
        use_i64_index=cap.supports_i64_index,
        reason=f"roofline_{fmt}(ai={ai:.2f},fmt_fac={fmt_factor:.2f})",
    )


def _eval_direct_lu_kernel(
    op: OperatorSpec,
    cap: BackendCapability,
    *,
    efficiency: float,
    overhead_s: float,
    ooc_mode: bool = False,
) -> CandidateEvaluation:
    flops, est_mem = _estimate_direct_lu_work(op)
    bytes_moved = max(float(est_mem) * 2.0, 1.0)
    ai = flops / bytes_moved
    if not cap.available:
        return CandidateEvaluation(
            cap.name, cap.preferred_sparse_format, False, float("inf"), est_mem, ai, ooc_mode,
            cap.supports_i64_index, "backend_unavailable",
        )
    if op.nnz > I32_NNZ_LIMIT and not cap.supports_i64_index:
        return CandidateEvaluation(
            cap.name, cap.preferred_sparse_format, False, float("inf"), est_mem, ai, ooc_mode,
            False, "exceeds_i32_nnz_limit_requires_pardiso_64_or_i64",
        )
    if op.require_ooc and not ooc_mode:
        return CandidateEvaluation(
            cap.name, cap.preferred_sparse_format, False, float("inf"), est_mem, ai, False,
            cap.supports_i64_index, "caller_requires_ooc",
        )

    eff_budget = min(op.memory_budget_bytes, cap.max_memory_bytes)
    if not ooc_mode and est_mem > eff_budget:
        return CandidateEvaluation(
            cap.name, cap.preferred_sparse_format, False, float("inf"), est_mem, ai, False,
            cap.supports_i64_index, "in_core_exceeds_memory_budget_use_ooc_or_iterative",
        )
    if ooc_mode and not cap.supports_ooc:
        return CandidateEvaluation(
            cap.name, cap.preferred_sparse_format, False, float("inf"), est_mem, ai, False,
            cap.supports_i64_index, "ooc_unsupported",
        )

    t_compute = flops / max(cap.peak_gflops_fp64 * 1e9 * efficiency, 1.0)
    t_mem = bytes_moved / max(cap.mem_bandwidth_gbs * 1e9 * efficiency, 1.0)
    # Out-of-core incurs NVMe/SSD spill penalty (modeled as 3.5x memory-bandwidth tax)
    ooc_tax = 3.5 if ooc_mode else 1.0
    est_t = overhead_s + max(t_compute, t_mem * ooc_tax)
    core_mem = min(est_mem, eff_budget) if ooc_mode else est_mem
    tag = "ooc_disk_spill" if ooc_mode else "in_core"
    idx_tag = "i64" if cap.supports_i64_index else "i32"
    return CandidateEvaluation(
        backend_name=cap.name,
        sparse_format=cap.preferred_sparse_format,
        feasible=True,
        estimated_time_s=est_t,
        estimated_memory_bytes=core_mem,
        arithmetic_intensity=ai,
        ooc_enabled=ooc_mode,
        use_i64_index=cap.supports_i64_index,
        reason=f"direct_lu_{tag}_{idx_tag}(ai={ai:.2f},mem_mb={est_mem / 1e6:.1f})",
    )


def probe_backend_capabilities(
    profile: HardwareProfile | None = None,
) -> dict[str, BackendCapability]:
    """Dynamically probe live host capabilities for every Mosaic binder backend."""
    prof = profile or detect_hardware_profile()
    cores = max(int(prof.physical_cores), 1)
    # Conservative portable FP64 roofline envelope derived from detected ISA tier
    isa_mult = 16.0 if prof.avx512f else (8.0 if prof.avx2 else (4.0 if prof.neon else 2.0))
    cpu_peak_gflops = cores * 3.0 * isa_mult
    cpu_bw_gbs = 55.0 if cores >= 8 else 32.0
    host_ram = 28 * 1024**3

    has_rust_sparse = False
    has_faer = "faer_sparse" in prof.available_backends
    has_mkl = "mkl_pardiso" in prof.available_backends
    has_mkl_64 = False
    try:
        from rfauto_helm import _helm_core

        has_rust_sparse = hasattr(_helm_core, "SparseTensorIrRs")
    except ImportError:
        pass

    if has_mkl:
        try:
            from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend

            has_mkl_64 = MKLPardisoBackend.has_pardiso_64()
        except Exception:  # noqa: BLE001
            has_mkl_64 = False

    has_cudss = "cudss" in prof.available_backends
    has_rocm = "rocm" in prof.available_backends
    has_cusparse = bool(prof.nvidia_gpu and importlib.util.find_spec("cupy") is not None)
    has_triton = bool(
        (prof.nvidia_gpu or has_rocm) and importlib.util.find_spec("triton") is not None
    )

    sparse_ops: tuple[OpKind, ...] = ("spmv", "spmm", "bilin_contract", "iterative_krylov")
    return {
        "rust_sell_c_sigma": BackendCapability(
            name="rust_sell_c_sigma",
            available=has_rust_sparse,
            peak_gflops_fp64=cpu_peak_gflops,
            mem_bandwidth_gbs=cpu_bw_gbs * 1.15,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=sparse_ops,
            preferred_sparse_format="sell_c_sigma",
            notes="Pure-Rust rayon SELL-C-sigma split-SoA",
        ),
        "rust_bcsr": BackendCapability(
            name="rust_bcsr",
            available=has_rust_sparse,
            peak_gflops_fp64=cpu_peak_gflops,
            mem_bandwidth_gbs=cpu_bw_gbs * 1.10,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=sparse_ops,
            preferred_sparse_format="bcsr",
            notes="Pure-Rust rayon BCSR split-SoA",
        ),
        "rust_csr": BackendCapability(
            name="rust_csr",
            available=has_rust_sparse,
            peak_gflops_fp64=cpu_peak_gflops,
            mem_bandwidth_gbs=cpu_bw_gbs,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=sparse_ops,
            preferred_sparse_format="csr",
            notes="Pure-Rust rayon CSR split-SoA",
        ),
        "scipy_csr": BackendCapability(
            name="scipy_csr",
            available=True,
            peak_gflops_fp64=cpu_peak_gflops * 0.25,
            mem_bandwidth_gbs=cpu_bw_gbs * 0.55,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=sparse_ops,
            preferred_sparse_format="csr",
            notes="Portable SciPy CSR fallback",
        ),
        "mkl_pardiso_64": BackendCapability(
            name="mkl_pardiso_64",
            available=has_mkl_64,
            peak_gflops_fp64=cpu_peak_gflops * 0.95,
            mem_bandwidth_gbs=cpu_bw_gbs * 1.05,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csr",
            notes="Intel oneMKL pardiso_64 (i64, in-core)",
        ),
        "mkl_pardiso_64_ooc": BackendCapability(
            name="mkl_pardiso_64_ooc",
            available=has_mkl_64,
            peak_gflops_fp64=cpu_peak_gflops * 0.90,
            mem_bandwidth_gbs=cpu_bw_gbs,
            max_memory_bytes=256 * 1024**3,
            supports_i64_index=True,
            supports_ooc=True,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csr",
            notes="Intel oneMKL pardiso_64 Out-of-Core (iparm[59]=2)",
        ),
        "mkl_pardiso": BackendCapability(
            name="mkl_pardiso",
            available=has_mkl,
            peak_gflops_fp64=cpu_peak_gflops * 0.92,
            mem_bandwidth_gbs=cpu_bw_gbs,
            max_memory_bytes=host_ram,
            supports_i64_index=False,
            supports_ooc=False,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csr",
            notes="Intel oneMKL 32-bit pardiso (nnz <= 2.14e9)",
        ),
        "faer_sparse": BackendCapability(
            name="faer_sparse",
            available=has_faer,
            peak_gflops_fp64=cpu_peak_gflops * 0.60,
            mem_bandwidth_gbs=cpu_bw_gbs * 0.85,
            max_memory_bytes=host_ram,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csc",
            notes="Pure-Rust MIT faer sparse LU (zero OpenMP)",
        ),
        "scipy_superlu": BackendCapability(
            name="scipy_superlu",
            available=True,
            peak_gflops_fp64=cpu_peak_gflops * 0.15,
            mem_bandwidth_gbs=cpu_bw_gbs * 0.40,
            max_memory_bytes=host_ram,
            supports_i64_index=False,
            supports_ooc=False,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csc",
            notes="Portable SciPy SuperLU fallback",
        ),
        "cudss": BackendCapability(
            name="cudss",
            available=has_cudss,
            peak_gflops_fp64=3500.0,
            mem_bandwidth_gbs=900.0,
            max_memory_bytes=24 * 1024**3,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=("direct_lu",),
            preferred_sparse_format="csr",
            notes="NVIDIA cuDSS 1.0 sparse direct GPU solver",
        ),
        "cusparse": BackendCapability(
            name="cusparse",
            available=has_cusparse,
            peak_gflops_fp64=3500.0,
            mem_bandwidth_gbs=900.0,
            max_memory_bytes=24 * 1024**3,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=sparse_ops,
            preferred_sparse_format="csr",
            notes="NVIDIA cuSPARSE GPU sparse linear algebra",
        ),
        "rocm": BackendCapability(
            name="rocm",
            available=has_rocm,
            peak_gflops_fp64=3000.0,
            mem_bandwidth_gbs=800.0,
            max_memory_bytes=24 * 1024**3,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=("direct_lu", *sparse_ops),
            preferred_sparse_format="csr",
            notes="AMD ROCm rocSOLVER / rocSPARSE GPU backend",
        ),
        "triton": BackendCapability(
            name="triton",
            available=has_triton,
            peak_gflops_fp64=2500.0,
            mem_bandwidth_gbs=850.0,
            max_memory_bytes=24 * 1024**3,
            supports_i64_index=True,
            supports_ooc=False,
            supports_ops=("spmv", "spmm", "bilin_contract"),
            preferred_sparse_format="sell_c_sigma",
            notes="Optional GPU Triton fused sparse kernel",
        ),
    }


def _default_candidates() -> list[KernelCandidate]:
    sparse_ops: tuple[OpKind, ...] = ("spmv", "spmm", "bilin_contract", "iterative_krylov")
    return [
        KernelCandidate(
            "rust_sell_c_sigma",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="sell_c_sigma", efficiency=0.82, overhead_s=1.5e-5
            ),
        ),
        KernelCandidate(
            "rust_bcsr",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="bcsr", efficiency=0.80, overhead_s=1.5e-5
            ),
        ),
        KernelCandidate(
            "rust_csr",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="csr", efficiency=0.76, overhead_s=1.0e-5
            ),
        ),
        KernelCandidate(
            "scipy_csr",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="csr", efficiency=0.45, overhead_s=4.0e-5
            ),
        ),
        KernelCandidate(
            "cusparse",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="csr", efficiency=0.78, overhead_s=3.5e-4
            ),
        ),
        KernelCandidate(
            "triton",
            ("spmv", "spmm", "bilin_contract"),
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="sell_c_sigma", efficiency=0.80, overhead_s=4.0e-4
            ),
        ),
        KernelCandidate(
            "rocm",
            sparse_ops,
            lambda op, cap: _eval_sparse_kernel(
                op, cap, fmt="csr", efficiency=0.75, overhead_s=3.5e-4
            ),
        ),
        KernelCandidate(
            "cudss",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.78, overhead_s=1.5e-3, ooc_mode=False
            ),
        ),
        KernelCandidate(
            "rocm",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.72, overhead_s=1.8e-3, ooc_mode=False
            ),
        ),
        KernelCandidate(
            "mkl_pardiso_64",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.82, overhead_s=4.0e-4, ooc_mode=False
            ),
        ),
        KernelCandidate(
            "mkl_pardiso",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.80, overhead_s=4.5e-4, ooc_mode=False
            ),
        ),
        KernelCandidate(
            "mkl_pardiso_64_ooc",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.75, overhead_s=2.5e-3, ooc_mode=True
            ),
        ),
        KernelCandidate(
            "faer_sparse",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.70, overhead_s=3.0e-4, ooc_mode=False
            ),
        ),
        KernelCandidate(
            "scipy_superlu",
            ("direct_lu",),
            lambda op, cap: _eval_direct_lu_kernel(
                op, cap, efficiency=0.35, overhead_s=8.0e-4, ooc_mode=False
            ),
        ),
    ]


class MosaicOperatorBinder:
    """Declarative cost-model binder mapping `OperatorSpec` -> optimal `BindingDecision`."""

    def __init__(self, candidates: list[KernelCandidate] | None = None) -> None:
        self._candidates: list[KernelCandidate] = (
            list(candidates) if candidates is not None else _default_candidates()
        )

    def register_candidate(self, candidate: KernelCandidate) -> None:
        """Register an additional operator kernel candidate (extensible plugin hook)."""
        self._candidates.append(candidate)

    def list_candidates(self, op_kind: OpKind | None = None) -> tuple[str, ...]:
        if op_kind is None:
            return tuple(c.backend_name for c in self._candidates)
        return tuple(c.backend_name for c in self._candidates if op_kind in c.supported_ops)

    def bind(
        self,
        op: OperatorSpec,
        capabilities: Mapping[str, BackendCapability] | None = None,
    ) -> BindingDecision:
        """Select the minimum-cost feasible kernel for `op` with deterministic tie-breaking."""
        _enforce_all_redcards(op.precision_mode, context="MosaicOperatorBinder.precision_mode")
        _enforce_all_redcards(op.algorithm_hint, context="MosaicOperatorBinder.algorithm_hint")

        caps = capabilities if capabilities is not None else probe_backend_capabilities()
        evals: list[CandidateEvaluation] = []
        for cand in self._candidates:
            if op.op_kind not in cand.supported_ops:
                continue
            cap = caps.get(cand.backend_name)
            if cap is None:
                continue
            evals.append(cand.evaluator(op, cap))

        feasible = [e for e in evals if e.feasible]
        feasible.sort(key=lambda e: (e.estimated_time_s, e.backend_name))
        infeasible = [e for e in evals if not e.feasible]
        ranked = feasible + infeasible

        if not feasible:
            reasons = "; ".join(f"{e.backend_name}:{e.reason}" for e in infeasible[:6])
            raise RuntimeError(
                f"No feasible backend available for op={op.op_kind!r} "
                f"(n_dof={op.n_dof}, nnz={op.nnz}): {reasons}"
            )

        best = feasible[0]
        return BindingDecision(
            op_kind=op.op_kind,
            selected_backend=best.backend_name,
            selected_format=best.sparse_format,
            estimated_time_s=best.estimated_time_s,
            estimated_memory_bytes=best.estimated_memory_bytes,
            arithmetic_intensity_flops_per_byte=best.arithmetic_intensity,
            ooc_enabled=best.ooc_enabled,
            use_i64_index=best.use_i64_index,
            reason=best.reason,
            fallback_chain=tuple(e.backend_name for e in feasible[1:]),
            ranked_candidates=tuple(e.to_dict() for e in ranked),
        )


DEFAULT_MOSAIC_BINDER = MosaicOperatorBinder()


def bind_operator(
    op: OperatorSpec,
    capabilities: Mapping[str, BackendCapability] | None = None,
) -> BindingDecision:
    """Bind an `OperatorSpec` using the default `MosaicOperatorBinder` registry."""
    return DEFAULT_MOSAIC_BINDER.bind(op, capabilities=capabilities)


__all__ = [
    "DEFAULT_MOSAIC_BINDER",
    "I32_NNZ_LIMIT",
    "BackendCapability",
    "BindingDecision",
    "CandidateEvaluation",
    "KernelCandidate",
    "MosaicOperatorBinder",
    "OpKind",
    "OperatorSpec",
    "bind_operator",
    "probe_backend_capabilities",
]
