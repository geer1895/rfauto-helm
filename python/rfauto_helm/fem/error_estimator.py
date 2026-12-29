"""Solver-side `H(curl)` a posteriori error estimation, AMR & cascading DWR loops.

Strictly decoupled from mesh generation (zero `import gmsh`, zero CAD coupling): consumes a
solved 3D `p=2` Nedelec field vector, delegates parallel face-jump estimation to Rust
`compute_hcurl_error_indicators_p2`, and drives conforming NVB refinement via Rust
`refine_tet_mesh_nvb_rs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class CascadicDWRResult:
    """Result of `p=1 -> p=2` Cascadic Nested Refinement + Reciprocal DWR (`ABS-014`)."""

    sys_p2: Any
    mesh_refined: dict[str, Any]
    receipt: Any
    accounting: Any
    n_tets_coarse: int
    n_tets_refined: int
    n_dofs_p1: int
    n_dofs_p2_coarse: int
    n_dofs_p2_refined: int
    dwr_marked_count: int
    is_reciprocal_zero_extra_lu: bool
    extra_adjoint_lu_count: int
    t_p1_screen_ms: float
    t_nvb_refine_ms: float
    t_p2_signoff_ms: float
    eta_dwr_coarse: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_tets_coarse": int(self.n_tets_coarse),
            "n_tets_refined": int(self.n_tets_refined),
            "n_dofs_p1": int(self.n_dofs_p1),
            "n_dofs_p2_coarse": int(self.n_dofs_p2_coarse),
            "n_dofs_p2_refined": int(self.n_dofs_p2_refined),
            "dwr_marked_count": int(self.dwr_marked_count),
            "is_reciprocal_zero_extra_lu": bool(self.is_reciprocal_zero_extra_lu),
            "extra_adjoint_lu_count": int(self.extra_adjoint_lu_count),
            "t_p1_screen_ms": float(self.t_p1_screen_ms),
            "t_nvb_refine_ms": float(self.t_nvb_refine_ms),
            "t_p2_signoff_ms": float(self.t_p2_signoff_ms),
        }


def run_cascadic_p1_to_p2_dwr(
    mesh_coarse: dict[str, Any],
    materials_by_tag: dict[int, Any],
    boundaries_by_tag: dict[int, Any],
    freqs_hz: np.ndarray,
    *,
    name: str = "cascadic_dwr",
    dorfler_theta: float = 0.40,
    max_marked_frac: float = 0.35,
    screen_freq_hz: float | None = None,
    port_weights: np.ndarray | None = None,
    config: Any | None = None,
    source: str | None = None,
) -> CascadicDWRResult:
    """Execute `p=1` coarse screening -> Reciprocal DWR -> Rust NVB -> `p=2` signoff (`ABS-014`).

    Strictly obeys Iron Law 1:
    - Verifies complex symmetry `||A_1 - A_1^T||_F / ||A_1||_F <= 1e-12`;
    - On reciprocal systems (`A^T = A`), reuses `Y_1 = X_1 @ w` with **ZERO extra sparse LU**;
    - Computes element-wise hierarchical `p=2` dual-weighted residual strictly via
      unconjugated `bilin_dot` (ZERO `.vdot(`!) combined with Rust `H(curl)` face-jump DWR;
    - Refines conformingly via Rust `refine_tet_mesh_nvb` (`refine_tet_mesh_nvb_rs`),
      preserving `det(J) > 0`, zero hanging nodes, and exact volume/surface tag inheritance.
    """
    import time

    from rfauto_helm.backends import select_backend
    from rfauto_helm.config import GateConfig, SolverConfig
    from rfauto_helm.fem.amr_nvb_ref import refine_tet_mesh_nvb
    from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
    from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
    from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry
    from rfauto_helm.solver.sweep_engine import run_frequency_sweep

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size < 2:
        raise ValueError("freqs_hz must have at least 2 frequency points")
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])
    f_screen = float(screen_freq_hz) if screen_freq_hz is not None else 0.5 * (f_lo + f_hi)

    # 1. Coarse p=1 conformal screening + Reciprocal DWR (zero extra LU on A^T == A!)
    t0 = time.perf_counter()
    sys_coarse_p2 = build_general_3d_fem_from_tagged_mesh(
        mesh_coarse,
        materials_by_tag,
        boundaries_by_tag,
        name=f"{name}_coarse",
        mode_freq_hz=f_screen,
        port_freq_range_hz=(f_lo, f_hi),
    )
    hyb_p1 = build_hybrid_p1_p2_subsystem(
        sys_coarse_p2,
        np.array([], dtype=np.int64),
        keep_port_p2=True,
    )
    sys_p1 = hyb_p1.system
    a_p1 = sys_p1.assemble(f_screen)
    is_sym, _ = check_complex_symmetry(a_p1, tol=1.0e-12)

    bk_choice = str(getattr(config, "backend", "auto")) if config is not None else "auto"
    bk = select_backend(bk_choice)
    bk.factorize(a_p1, is_complex_symmetric=is_sym, precision="complex128")
    b_p1 = np.asfortranarray(sys_p1.B, dtype=np.complex128)
    x_p1 = np.asarray(bk.solve(b_p1, transpose=False), dtype=np.complex128)
    if x_p1.ndim == 1:
        x_p1 = x_p1[:, np.newaxis]

    n_ports = int(sys_p1.n_ports)
    if port_weights is None:
        w_p = np.ones(n_ports, dtype=np.complex128) / max(float(np.sqrt(max(n_ports, 1))), 1.0)
    else:
        w_p = np.asarray(port_weights, dtype=np.complex128).ravel()
        if w_p.size != n_ports:
            w_p = np.ones(n_ports, dtype=np.complex128)

    extra_adj_lu = 0
    if is_sym:
        # Reciprocal A^T == A: dual field for port functional c = B w is Y_1 = X_1 @ w (ZERO LU!)
        y_p1_vec = x_p1 @ w_p
    else:
        rhs_adj = b_p1 @ w_p
        y_p1_vec = np.asarray(bk.solve(rhs_adj, transpose=True), dtype=np.complex128).ravel()
        extra_adj_lu = 1
    bk.close()

    x_p1_vec = x_p1 @ w_p

    # Lift p=1 solution & dual field into coarse p=2 free & full DOF spaces
    x_p2_free = np.zeros(sys_coarse_p2.n_free_dofs, dtype=np.complex128)
    y_p2_free = np.zeros(sys_coarse_p2.n_free_dofs, dtype=np.complex128)
    x_p2_free[hyb_p1.keep_aug_dofs] = x_p1_vec
    y_p2_free[hyb_p1.keep_aug_dofs] = y_p1_vec

    # Hierarchical p=1 -> p=2 element-wise bilinear DWR residual (strictly bilin_dot, ZERO .vdot!)
    a_p2_coarse = sys_coarse_p2.assemble(f_screen)
    b_p2_vec = np.asarray(sys_coarse_p2.B @ w_p, dtype=np.complex128)
    r_p2 = b_p2_vec - (a_p2_coarse @ x_p2_free)
    r_adj_p2 = r_p2 if is_sym else (b_p2_vec - (a_p2_coarse.T @ y_p2_free))
    diag_p2 = a_p2_coarse.diagonal()
    safe_diag = np.where(np.abs(diag_p2) > 1.0e-18, diag_p2, 1.0 + 0.0j)
    z_hi_est = r_adj_p2 / safe_diag
    # Zero out p=1 DOFs so we measure strictly the uncaptured order-2 hierarchical enrichment
    z_hi_est[hyb_p1.keep_aug_dofs] = 0.0
    r_hi = r_p2.copy()
    r_hi[hyb_p1.keep_aug_dofs] = 0.0

    # Map free DOF indices -> local element hierarchical DWR via bilin_dot
    n_field_tot = int(sys_coarse_p2.n_total_dofs)
    r_hi_full = np.zeros(n_field_tot, dtype=np.complex128)
    z_hi_full = np.zeros(n_field_tot, dtype=np.complex128)
    r_hi_full[sys_coarse_p2.free_dofs] = r_hi[: sys_coarse_p2.n_field_free_dofs]
    z_hi_full[sys_coarse_p2.free_dofs] = z_hi_est[: sys_coarse_p2.n_field_free_dofs]

    n_tets_c = int(sys_coarse_p2.n_tets)
    eta_hier = np.zeros(n_tets_c, dtype=np.float64)
    for e in range(n_tets_c):
        hi_ids = sys_coarse_p2.elem_dofs[e, 6:]
        eta_hier[e] = abs(bilin_dot(z_hi_full[hi_ids], r_hi_full[hi_ids]))

    # Combine with Rust interior-face H(curl) Reciprocal DWR indicator on the p=1 lifted fields
    from rfauto_helm import _helm_core

    sol_p_full = sys_coarse_p2.expand_full_field(x_p2_free)
    sol_a_full = sys_coarse_p2.expand_full_field(y_p2_free)
    eps_3 = (
        np.broadcast_to(
            np.asarray(sys_coarse_p2.eps_diag, dtype=np.complex128)[:, np.newaxis],
            (n_tets_c, 3),
        )
        if np.ndim(sys_coarse_p2.eps_diag) == 1
        else np.asarray(sys_coarse_p2.eps_diag, dtype=np.complex128)
    )
    imu_3 = (
        np.broadcast_to(
            np.asarray(sys_coarse_p2.inv_mu_diag, dtype=np.complex128)[:, np.newaxis],
            (n_tets_c, 3),
        )
        if np.ndim(sys_coarse_p2.inv_mu_diag) == 1
        else np.asarray(sys_coarse_p2.inv_mu_diag, dtype=np.complex128)
    )
    verts_c = np.ascontiguousarray(sys_coarse_p2.vertices, dtype=np.float64)
    tets_c = np.ascontiguousarray(sys_coarse_p2.tets, dtype=np.int64)
    ed_c = np.ascontiguousarray(sys_coarse_p2.elem_dofs, dtype=np.int64)
    es_c = np.ascontiguousarray(sys_coarse_p2.elem_signs, dtype=np.float64)
    er_c = np.ascontiguousarray(eps_3.real, dtype=np.float64)
    ei_c = np.ascontiguousarray(eps_3.imag, dtype=np.float64)
    ir_c = np.ascontiguousarray(imu_3.real, dtype=np.float64)
    ii_c = np.ascontiguousarray(imu_3.imag, dtype=np.float64)
    out_p = _helm_core.compute_hcurl_error_indicators_p2(
        verts_c, tets_c, ed_c, es_c, er_c, ei_c, ir_c, ii_c,
        np.ascontiguousarray(sol_p_full.real, dtype=np.float64),
        np.ascontiguousarray(sol_p_full.imag, dtype=np.float64),
        float(f_screen),
    )
    out_a = _helm_core.compute_hcurl_error_indicators_p2(
        verts_c, tets_c, ed_c, es_c, er_c, ei_c, ir_c, ii_c,
        np.ascontiguousarray(sol_a_full.real, dtype=np.float64),
        np.ascontiguousarray(sol_a_full.imag, dtype=np.float64),
        float(f_screen),
    )
    eta_face = np.sqrt(
        np.maximum(np.asarray(out_p["eta_tet"], dtype=np.float64), 0.0)
        * np.maximum(np.asarray(out_a["eta_tet"], dtype=np.float64), 0.0)
    )
    h_scale = float(np.max(eta_hier))
    f_scale = float(np.max(eta_face))
    eta_dwr = (
        (eta_hier / h_scale if h_scale > 1.0e-30 else np.zeros(n_tets_c))
        + (eta_face / f_scale if f_scale > 1.0e-30 else np.zeros(n_tets_c))
    )

    # Dorfler bulk marking capped at max_marked_frac
    eta_sq = eta_dwr * eta_dwr
    tot_sq = float(np.sum(eta_sq))
    marked = np.zeros(n_tets_c, dtype=bool)
    if tot_sq > 1.0e-30:
        order = np.argsort(-eta_sq)
        cum = np.cumsum(eta_sq[order])
        cutoff = int(np.searchsorted(cum, float(dorfler_theta) * tot_sq)) + 1
        max_k = max(1, int(round(float(max_marked_frac) * n_tets_c)))
        marked[order[: min(cutoff, max_k, n_tets_c)]] = True
    else:
        marked[: max(1, min(4, n_tets_c))] = True
    t_p1_ms = (time.perf_counter() - t0) * 1.0e3

    # 2. Pure-Rust conforming Red-Green / NVB tetrahedral refinement
    t1 = time.perf_counter()
    mesh_ref = refine_tet_mesh_nvb(mesh_coarse, marked)
    t_nvb_ms = (time.perf_counter() - t1) * 1.0e3

    # 3. Full p=2 signoff sweep on DWR-refined mesh
    t2 = time.perf_counter()
    sys_p2_ref = build_general_3d_fem_from_tagged_mesh(
        mesh_ref,
        materials_by_tag,
        boundaries_by_tag,
        name=f"{name}_p2_refined",
        mode_freq_hz=f_screen,
        port_freq_range_hz=(f_lo, f_hi),
    )
    cfg = (
        config
        if config is not None
        else SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    )
    rec, acc = run_frequency_sweep(
        freqs,
        sys_p2_ref.assemble,
        sys_p2_ref.B,
        port_z=sys_p2_ref.port_z_refs,
        config=cfg,
        semi_affine_components=sys_p2_ref.semi_affine_components,
        coeff_fn=sys_p2_ref.coeff_fn,
        s_postprocess_fn=sys_p2_ref.s_postprocess,
        s_error_scale_fn=sys_p2_ref.s_error_scale,
        source=source or f"rfauto-helm:cascadic_dwr:{name}",
    )
    t_p2_ms = (time.perf_counter() - t2) * 1.0e3

    return CascadicDWRResult(
        sys_p2=sys_p2_ref,
        mesh_refined=mesh_ref,
        receipt=rec,
        accounting=acc,
        n_tets_coarse=n_tets_c,
        n_tets_refined=int(mesh_ref["tets"].shape[0]),
        n_dofs_p1=int(sys_p1.n_free_dofs),
        n_dofs_p2_coarse=int(sys_coarse_p2.n_free_dofs),
        n_dofs_p2_refined=int(sys_p2_ref.n_free_dofs),
        dwr_marked_count=int(np.sum(marked)),
        is_reciprocal_zero_extra_lu=bool(is_sym),
        extra_adjoint_lu_count=extra_adj_lu,
        t_p1_screen_ms=t_p1_ms,
        t_nvb_refine_ms=t_nvb_ms,
        t_p2_signoff_ms=t_p2_ms,
        eta_dwr_coarse=eta_dwr,
    )


@dataclass(slots=True)
class AdaptiveMaxDeltaSResult:
    """Result of multi-pass `MaxDeltaS` 3D adaptive `H(curl)` mesh refinement loop."""

    sys_p2: Any
    mesh_refined: dict[str, Any]
    receipt: Any
    accounting: Any
    converged: bool
    n_passes: int
    max_delta_s_target: float
    final_delta_s: float | None
    pass_history: list[dict[str, Any]]
    stopped_reason: str = "max_passes_reached"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "converged": bool(self.converged),
            "stopped_reason": self.stopped_reason,
            "n_passes": int(self.n_passes),
            "max_delta_s_target": float(self.max_delta_s_target),
            "final_delta_s": (
                None if self.final_delta_s is None else float(self.final_delta_s)
            ),
            "n_tets_final": int(self.mesh_refined["tets"].shape[0]),
            "n_dofs_final": int(self.sys_p2.n_free_dofs),
            "passes": list(self.pass_history),
        }


def run_adaptive_max_delta_s_3d(
    mesh_initial: dict[str, Any],
    materials_by_tag: dict[int, Any],
    boundaries_by_tag: dict[int, Any],
    freqs_hz: np.ndarray,
    *,
    name: str = "adaptive_amr",
    max_delta_s: float = 0.02,
    max_passes: int = 4,
    dorfler_theta: float = 0.35,
    max_marked_frac: float = 0.30,
    adapt_freq_hz: float | None = None,
    adapt_freqs_hz: list[float] | tuple[float, ...] | np.ndarray | None = None,
    max_dofs: int | None = None,
    max_memory_gb: float | None = None,
    config: Any | None = None,
    source: str | None = None,
) -> AdaptiveMaxDeltaSResult:
    """Multi-pass `MaxDeltaS` 3D adaptive `p=2` convergence loop via Rust `H(curl)` + NVB.

    - Checks all excited ports (fixes Port-0 blind spot) by taking `max` over ports.
    - Evaluates `H(curl)` residual error across `adapt_freqs_hz` (default `[f_lo, f_mid, f_hi]`).
    - Intermediate passes sweep a compact `check_freqs_hz` subset (<= 5 pts), then runs ONE
      final full-band sweep on `freqs_hz` after convergence or reaching a safety cap.
    - Honors `config.backend` via `select_backend(...)` (never hard-codes `FaerSparseBackend`).
    """
    import time

    from rfauto_helm import _helm_core
    from rfauto_helm.backends import select_backend
    from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend
    from rfauto_helm.config import GateConfig, SolverConfig
    from rfauto_helm.fem.amr_nvb_ref import refine_tet_mesh_nvb
    from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
    from rfauto_helm.solver.memory_estimator import estimate_peak_memory
    from rfauto_helm.solver.sweep_engine import run_frequency_sweep

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size < 2:
        raise ValueError("freqs_hz must have at least 2 frequency points")
    if max_delta_s <= 0.0 or not np.isfinite(max_delta_s):
        raise ValueError(f"max_delta_s must be finite and > 0, got {max_delta_s!r}")
    if max_passes < 1:
        raise ValueError(f"max_passes must be >= 1, got {max_passes!r}")

    f_lo, f_hi = float(freqs[0]), float(freqs[-1])
    f_mid = 0.5 * (f_lo + f_hi)
    if adapt_freqs_hz is not None:
        adapt_list = [float(f) for f in np.asarray(adapt_freqs_hz, dtype=np.float64).ravel()[:3]]
        if not adapt_list:
            adapt_list = [f_mid]
    elif adapt_freq_hz is not None:
        adapt_list = [float(adapt_freq_hz)]
    else:
        adapt_list = (
            [f_lo, f_mid, f_hi]
            if freqs.size >= 3 and f_hi > f_lo
            else [f_mid]
        )
    f_mode_ref = float(adapt_list[len(adapt_list) // 2])

    # Compact check frequency grid (<= 5 pts) for intermediate passes
    if freqs.size <= 5:
        check_freqs = freqs.copy()
    else:
        c_idx = np.unique(np.linspace(0, freqs.size - 1, 5).round().astype(np.int64))
        check_freqs = freqs[c_idx]

    cfg = (
        config
        if config is not None
        else SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    )

    def _make_backend() -> Any:
        bname = str(getattr(cfg, "backend", "auto"))
        if bname in ("mkl_pardiso_64", "mkl_pardiso_64_ooc"):
            eff_ooc = 2 if bname == "mkl_pardiso_64_ooc" else int(getattr(cfg, "ooc_mode", 0))
            return MKLPardiso64Backend(
                ooc_mode=eff_ooc,
                ooc_dir=getattr(cfg, "ooc_dir", None),
                ooc_max_core_mb=int(getattr(cfg, "ooc_max_core_mb", 2000)),
            )
        return select_backend(bname)

    cur_mesh = mesh_initial
    prev_s: np.ndarray | None = None
    history: list[dict[str, Any]] = []
    converged = False
    stopped_reason = "max_passes_reached"
    final_ds: float | None = None
    sys_p2: Any = None
    rec: Any = None
    acc: Any = None

    for p_idx in range(1, int(max_passes) + 1):
        t0 = time.perf_counter()
        sys_p2 = build_general_3d_fem_from_tagged_mesh(
            cur_mesh,
            materials_by_tag,
            boundaries_by_tag,
            name=f"{name}_pass{p_idx}",
            mode_freq_hz=f_mode_ref,
            port_freq_range_hz=(f_lo, f_hi),
        )
        n_dofs_cur = int(sys_p2.n_free_dofs)
        rec, acc = run_frequency_sweep(
            check_freqs,
            sys_p2.assemble,
            sys_p2.B,
            port_z=sys_p2.port_z_refs,
            config=cfg,
            semi_affine_components=sys_p2.semi_affine_components,
            coeff_fn=sys_p2.coeff_fn,
            s_postprocess_fn=sys_p2.s_postprocess,
            s_error_scale_fn=sys_p2.s_error_scale,
            source=source or f"rfauto-helm:amr:{name}:p{p_idx}",
        )
        cur_s = np.asarray(rec.s_params.s_matrix, dtype=np.complex128)
        delta_s: float | None = None
        if prev_s is not None:
            delta_s = float(np.max(np.abs(cur_s - prev_s)))
            final_ds = delta_s
        pass_ms = (time.perf_counter() - t0) * 1.0e3
        history.append(
            {
                "pass": p_idx,
                "n_tets": int(cur_mesh["tets"].shape[0]),
                "n_free_dofs": n_dofs_cur,
                "delta_s": delta_s,
                "n_check_freqs": int(check_freqs.size),
                "pass_ms": float(pass_ms),
            }
        )
        if delta_s is not None and delta_s <= float(max_delta_s):
            converged = True
            stopped_reason = "converged"
            break
        prev_s = cur_s
        if p_idx >= int(max_passes):
            stopped_reason = "max_passes_reached"
            break
        if max_dofs is not None and n_dofs_cur >= int(max_dofs):
            stopped_reason = "max_dofs_cap"
            break
        if max_memory_gb is not None:
            mem_est = estimate_peak_memory(
                n_dofs_cur,
                nnz=int(sys_p2.K.nnz),
                n_components=len(sys_p2.semi_affine_components),
                max_reduced_basis=int(getattr(cfg, "max_reduced_basis", 48)),
                ooc_enabled=bool(getattr(cfg, "ooc_mode", 0) > 0),
            )
            if mem_est.est_peak_total_mb / 1024.0 >= float(max_memory_gb):
                stopped_reason = "max_memory_cap"
                break

        # Compute H(curl) residual indicator across ALL ports & adapt_freqs_hz
        n_tets = int(sys_p2.n_tets)
        eps_3 = (
            np.broadcast_to(
                np.asarray(sys_p2.eps_diag, dtype=np.complex128)[:, np.newaxis],
                (n_tets, 3),
            )
            if np.ndim(sys_p2.eps_diag) == 1
            else np.asarray(sys_p2.eps_diag, dtype=np.complex128)
        )
        imu_3 = (
            np.broadcast_to(
                np.asarray(sys_p2.inv_mu_diag, dtype=np.complex128)[:, np.newaxis],
                (n_tets, 3),
            )
            if np.ndim(sys_p2.inv_mu_diag) == 1
            else np.asarray(sys_p2.inv_mu_diag, dtype=np.complex128)
        )
        verts_c = np.ascontiguousarray(sys_p2.vertices, dtype=np.float64)
        tets_c = np.ascontiguousarray(sys_p2.tets, dtype=np.int64)
        ed_c = np.ascontiguousarray(sys_p2.elem_dofs, dtype=np.int64)
        es_c = np.ascontiguousarray(sys_p2.elem_signs, dtype=np.float64)
        er_c = np.ascontiguousarray(eps_3.real, dtype=np.float64)
        ei_c = np.ascontiguousarray(eps_3.imag, dtype=np.float64)
        ir_c = np.ascontiguousarray(imu_3.real, dtype=np.float64)
        ii_c = np.ascontiguousarray(imu_3.imag, dtype=np.float64)

        eta_max = np.zeros(n_tets, dtype=np.float64)
        b_rhs_f = np.asfortranarray(sys_p2.B, dtype=np.complex128)
        n_ports_rhs = int(b_rhs_f.shape[1]) if b_rhs_f.ndim == 2 else 1

        for f_a in adapt_list:
            a_mat = sys_p2.assemble(float(f_a))
            bk = _make_backend()
            try:
                bk.factorize(a_mat, is_complex_symmetric=True, precision="complex128")
                x_all = np.asarray(bk.solve(b_rhs_f), dtype=np.complex128)
            finally:
                close_fn = getattr(bk, "close", None)
                if callable(close_fn):
                    close_fn()
            if x_all.ndim == 1:
                x_all = x_all[:, np.newaxis]
            for pi in range(min(n_ports_rhs, int(x_all.shape[1]))):
                sol_full = sys_p2.expand_full_field(x_all[:, pi])
                out_ind = _helm_core.compute_hcurl_error_indicators_p2(
                    verts_c,
                    tets_c,
                    ed_c,
                    es_c,
                    er_c,
                    ei_c,
                    ir_c,
                    ii_c,
                    np.ascontiguousarray(sol_full.real, dtype=np.float64),
                    np.ascontiguousarray(sol_full.imag, dtype=np.float64),
                    float(f_a),
                )
                eta_p = np.maximum(np.asarray(out_ind["eta_tet"], dtype=np.float64), 0.0)
                eta_max = np.maximum(eta_max, eta_p)

        eta_sq = eta_max * eta_max
        tot_sq = float(np.sum(eta_sq))
        marked = np.zeros(n_tets, dtype=bool)
        if tot_sq > 1.0e-30:
            order = np.argsort(-eta_sq)
            cutoff = int(np.searchsorted(np.cumsum(eta_sq[order]), float(dorfler_theta) * tot_sq))
            max_k = max(1, int(round(float(max_marked_frac) * n_tets)))
            marked[order[: min(cutoff + 1, max_k, n_tets)]] = True
        else:
            marked[: max(1, min(4, n_tets))] = True
        history[-1]["marked_tets"] = int(np.sum(marked))
        cur_mesh = refine_tet_mesh_nvb(cur_mesh, marked)

    # Final full-band sweep ONLY when freqs_hz differs from intermediate check_freqs
    if sys_p2 is not None and (
        freqs.size != check_freqs.size or not np.allclose(freqs, check_freqs)
    ):
        rec, acc = run_frequency_sweep(
            freqs,
            sys_p2.assemble,
            sys_p2.B,
            port_z=sys_p2.port_z_refs,
            config=cfg,
            semi_affine_components=sys_p2.semi_affine_components,
            coeff_fn=sys_p2.coeff_fn,
            s_postprocess_fn=sys_p2.s_postprocess,
            s_error_scale_fn=sys_p2.s_error_scale,
            source=source or f"rfauto-helm:amr:{name}:final",
        )

    return AdaptiveMaxDeltaSResult(
        sys_p2=sys_p2,
        mesh_refined=cur_mesh,
        receipt=rec,
        accounting=acc,
        converged=converged,
        n_passes=len(history),
        max_delta_s_target=float(max_delta_s),
        final_delta_s=final_ds,
        pass_history=history,
        stopped_reason=stopped_reason,
    )


__all__ = [
    "AdaptiveMaxDeltaSResult",
    "CascadicDWRResult",
    "run_adaptive_max_delta_s_3d",
    "run_cascadic_p1_to_p2_dwr",
]
