"""Configuration dataclasses with strict numerical guardrails and end-to-end accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal


def coerce_bool(val: Any, *, field: str = "") -> bool:
    """Strictly parse boolean flags from external JSON/YAML dicts (rejects `'false'`->`True`!)."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val == 1:
            return True
        if val == 0:
            return False
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off", ""):
            return False
    ctx = f" for field {field!r}" if field else ""
    raise ValueError(f"Expected boolean value{ctx}, got {val!r}")


@dataclass(slots=True)
class GateConfig:
    """Dual-Absolute Gate parameters for Roussopoulos variational verification (Iron Rule 2)."""

    tau_abs: float = 1e-3  # -60 dB complex absolute S-parameter error ceiling
    tau_res: float = 2e-2  # Global field relative residual anti-cancellation fuse
    symmetry_tol: float = 1e-12  # ||A - A^T||_F / ||A||_F threshold for reciprocity

    def __post_init__(self) -> None:
        if self.tau_abs <= 0.0 or self.tau_res <= 0.0:
            raise ValueError("Gate tolerances tau_abs and tau_res must be strictly positive.")


@dataclass(slots=True)
class RooflineConfig:
    """Deterministic Roofline Hysteresis FSM configuration (Iron Rule 6)."""

    gamma: float = 0.65
    stall_rho: float = 0.92
    stall_patience: int = 3
    hysteresis_trips: int = 2
    passthrough_window: int = 3


# Permanent numerical red-card bans enforced at runtime & in CI (see AGENTS.md & docs/FIDELITY.md)
FORBIDDEN_NUMERICAL_ALGORITHMS: frozenset[str] = frozenset(
    {
        "fp8",
        "mxfp8",
        "int8",
        "fp8_lu",
        "int8_lu",
        "mxfp8_lu",
        "gauss_3m",
        "gauss3m",
        "alphaevolve_48m",
        "alphaevolve_48_mult",
        "laser_omega",
        "strassen_sparse_fem",
    }
)


def validate_numerical_redcard(token: str, *, context: str = "configuration") -> None:
    """Reject permanently red-carded algorithms (FP8/INT8 LU, Gauss 3M, laser-omega/48m)."""
    norm = str(token).strip().lower().replace("-", "_").replace(" ", "_")
    if norm in FORBIDDEN_NUMERICAL_ALGORITHMS:
        raise ValueError(
            f"Red-card numerical violation in {context}: {token!r} is permanently banned "
            "(lossy FP8/INT8 LU, Gauss 3M in outer FP64/high-Q, and laser-omega/AlphaEvolve "
            "48-mult in sparse FEM loops are forbidden; use exact FP64 / Ozaki-II CRT emulation)."
        )


@dataclass(slots=True)
class SolverConfig:
    """Top-level runtime solver configuration (Iron Rules 4 & 5)."""

    backend: Literal[
        "auto",
        "cudss",
        "rocm",
        "strumpack_rocm",
        "mkl_pardiso",
        "mkl_pardiso_64",
        "mkl_pardiso_64_ooc",
        "faer_sparse",
        "scipy",
    ] = "auto"
    anchor_precision: Literal["auto", "complex64", "complex128"] = "auto"
    ozaki2_fp64_emulation: Literal["auto", "force_on", "off"] = "auto"
    ooc_mode: Literal[0, 1, 2] = 0
    ooc_max_core_mb: int = 2000
    ooc_dir: str | None = None
    outer_tol: float = 1e-10
    max_restart_m: int = 40  # Hard-capped <= 40 to bound FP64 Krylov VRAM
    recycle_k: int = 16  # Hard-capped <= 16
    enable_symmetry_folding: bool = True
    enable_parallel_subspaces: bool = True
    enable_reduced_basis: bool = True
    enable_mla_latent: bool = True
    enable_srht_prescreen: bool = False
    hermite_order: int = 1
    speculative_k: int = 1
    max_reduced_basis: int = 48
    max_anchors: int | None = None
    deterministic: bool = False
    gate: GateConfig = field(default_factory=GateConfig)
    roofline: RooflineConfig = field(default_factory=RooflineConfig)

    def __post_init__(self) -> None:
        validate_numerical_redcard(self.backend, context="SolverConfig.backend")
        validate_numerical_redcard(self.anchor_precision, context="SolverConfig.anchor_precision")
        if self.backend not in (
            "auto",
            "cudss",
            "rocm",
            "strumpack_rocm",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
        ):
            raise ValueError(
                f"Unsupported backend {self.backend!r}; expected one of "
                "'auto', 'cudss', 'rocm', 'strumpack_rocm', 'mkl_pardiso', 'mkl_pardiso_64', "
                "'mkl_pardiso_64_ooc', 'faer_sparse', 'scipy'."
            )
        if self.ooc_mode not in (0, 1, 2):
            raise ValueError(f"ooc_mode must be 0, 1, or 2; got {self.ooc_mode!r}")
        if int(self.ooc_max_core_mb) < 16:
            raise ValueError(f"ooc_max_core_mb must be >= 16, got {self.ooc_max_core_mb!r}")
        if self.anchor_precision not in ("auto", "complex64", "complex128"):
            raise ValueError(
                f"Unsupported anchor_precision {self.anchor_precision!r}; "
                "expected 'auto', 'complex64', or 'complex128'."
            )
        if self.ozaki2_fp64_emulation not in ("auto", "force_on", "off"):
            raise ValueError(
                f"Unsupported ozaki2_fp64_emulation {self.ozaki2_fp64_emulation!r}; "
                "expected 'auto', 'force_on', or 'off'."
            )
        if not math.isfinite(self.outer_tol) or self.outer_tol <= 0.0:
            raise ValueError("outer_tol must be finite and strictly positive.")
        if self.max_reduced_basis < 2:
            raise ValueError("max_reduced_basis must be >= 2.")
        if self.max_anchors is not None and self.max_anchors < 1:
            raise ValueError("max_anchors must be >= 1 when specified.")
        if self.max_restart_m > 40 or self.max_restart_m < 2:
            raise ValueError("Iron Rule 5: max_restart_m must satisfy 2 <= m <= 40.")
        if self.recycle_k > 16 or self.recycle_k < 0:
            raise ValueError("Iron Rule 5: recycle_k must satisfy 0 <= k <= 16.")
        if self.hermite_order < 0 or self.hermite_order > 2:
            raise ValueError("hermite_order must be 0, 1, or 2.")
        if self.speculative_k < 1 or self.speculative_k > 4:
            raise ValueError("speculative_k must be in 1..4.")

    @classmethod
    def high_accuracy(cls, **kwargs: Any) -> SolverConfig:
        """Return a signoff-grade SolverConfig targeting <= -100 dB sweep accuracy."""
        defaults: dict[str, Any] = {
            "hermite_order": 2,
            "outer_tol": 1e-11,
            "gate": GateConfig(tau_abs=1e-5, tau_res=5e-3),
        }
        defaults.update(kwargs)
        return cls(**defaults)


@dataclass(slots=True)
class SweepAccounting:
    """Zero-concealment end-to-end wall-time and accuracy ledger (Iron Rule 10)."""

    t_load_s: float = 0.0
    t_assemble_s: float = 0.0
    t_template_setup_s: float = 0.0
    t_symmetry_fold_s: float = 0.0
    t_equilibrate_s: float = 0.0
    t_anchor_factor_s: float = 0.0
    t_anchor_solve_s: float = 0.0
    t_hermite_s: float = 0.0
    t_rb_update_s: float = 0.0
    t_pole_scan_s: float = 0.0
    t_draft_s: float = 0.0
    t_verify_s: float = 0.0
    t_iter_s: float = 0.0
    t_fallback_solve_s: float = 0.0
    t_postprocess_s: float = 0.0
    t_sweep_only_s: float = 0.0
    t_adjoint_s: float = 0.0
    t_farfield_s: float = 0.0
    t_io_s: float = 0.0
    t_thread_cpu_s: float = 0.0
    t_unaccounted_s: float = 0.0
    t_total_e2e_s: float = 0.0

    n_freqs: int = 0
    n_anchors: int = 0
    n_variational_skips: int = 0
    n_iter_converged: int = 0
    n_fsm_fuses: int = 0
    n_passthroughs: int = 0
    n_fp64_promotions: int = 0
    n_subspaces: int = 1

    max_rel_residual: float = 0.0
    max_var_correction: float = 0.0
    e_max_db: float | None = None
    peak_rss_mb: float = 0.0
    backend_name: str = ""
    is_complex_symmetric: bool = True

    @property
    def anchor_ratio(self) -> float:
        return (self.n_anchors / self.n_freqs) if self.n_freqs > 0 else 0.0

    def finalize_e2e_wall_time(self, t_start_perf: float) -> float:
        """Close the wall-time ledger against `t_start_perf` with zero omitted stages."""
        import time as _time

        real_e2e = max(0.0, float(_time.perf_counter() - t_start_perf))
        if self.t_sweep_only_s == 0.0 and self.t_total_e2e_s > 0.0:
            self.t_sweep_only_s = float(self.t_total_e2e_s)
        stage_sum = (
            float(self.t_load_s)
            + float(self.t_sweep_only_s)
            + float(self.t_adjoint_s)
            + float(self.t_farfield_s)
            + float(self.t_io_s)
        )
        self.t_total_e2e_s = max(real_e2e, stage_sum)
        sub_sum = (
            float(self.t_assemble_s)
            + float(self.t_template_setup_s)
            + float(self.t_symmetry_fold_s)
            + float(self.t_equilibrate_s)
            + float(self.t_anchor_factor_s)
            + float(self.t_anchor_solve_s)
            + float(self.t_hermite_s)
            + float(self.t_rb_update_s)
            + float(self.t_pole_scan_s)
            + float(self.t_draft_s)
            + float(self.t_verify_s)
            + float(self.t_iter_s)
            + float(self.t_fallback_solve_s)
            + float(self.t_postprocess_s)
            + float(self.t_load_s)
            + float(self.t_adjoint_s)
            + float(self.t_farfield_s)
            + float(self.t_io_s)
        )
        self.t_unaccounted_s = max(0.0, float(self.t_total_e2e_s) - sub_sum)
        return self.t_total_e2e_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_load_s": self.t_load_s,
            "t_assemble_s": self.t_assemble_s,
            "t_template_setup_s": self.t_template_setup_s,
            "t_symmetry_fold_s": self.t_symmetry_fold_s,
            "t_equilibrate_s": self.t_equilibrate_s,
            "t_anchor_factor_s": self.t_anchor_factor_s,
            "t_anchor_solve_s": self.t_anchor_solve_s,
            "t_hermite_s": self.t_hermite_s,
            "t_rb_update_s": self.t_rb_update_s,
            "t_pole_scan_s": self.t_pole_scan_s,
            "t_draft_s": self.t_draft_s,
            "t_verify_s": self.t_verify_s,
            "t_iter_s": self.t_iter_s,
            "t_fallback_solve_s": self.t_fallback_solve_s,
            "t_postprocess_s": self.t_postprocess_s,
            "t_sweep_only_s": self.t_sweep_only_s,
            "t_adjoint_s": self.t_adjoint_s,
            "t_farfield_s": self.t_farfield_s,
            "t_io_s": self.t_io_s,
            "t_thread_cpu_s": self.t_thread_cpu_s,
            "t_unaccounted_s": self.t_unaccounted_s,
            "t_total_e2e_s": self.t_total_e2e_s,
            "n_freqs": self.n_freqs,
            "n_anchors": self.n_anchors,
            "anchor_ratio": self.anchor_ratio,
            "n_variational_skips": self.n_variational_skips,
            "n_iter_converged": self.n_iter_converged,
            "n_fsm_fuses": self.n_fsm_fuses,
            "n_passthroughs": self.n_passthroughs,
            "n_fp64_promotions": self.n_fp64_promotions,
            "n_subspaces": self.n_subspaces,
            "max_rel_residual": self.max_rel_residual,
            "max_var_correction": self.max_var_correction,
            "e_max_db": self.e_max_db,
            "peak_rss_mb": self.peak_rss_mb,
            "backend_name": self.backend_name,
            "is_complex_symmetric": self.is_complex_symmetric,
        }
