"""Solver-side `H(curl)` a posteriori error estimation, wavelength guardrails & Gmsh `.pos` export.

Strictly decoupled from mesh generation (zero `import gmsh`, zero CAD coupling): consumes a
solved 3D `p=2` Nedelec field vector, delegates parallel face-jump estimation to Rust
`compute_hcurl_error_indicators_p2`, flags under-resolved wavelength regions, and exports a
neutral scalar background size field (`.pos`) for optional external remeshing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class MeshFidelityReport:
    """Solver-side mesh adequacy & localized error summary."""

    n_tets: int
    freq_hz: float
    max_h_over_lambda: float
    under_resolved_tet_count: int
    rel_global_eta: float
    eta_tet: np.ndarray
    h_max: np.ndarray
    h_over_lambda: np.ndarray
    centroids: np.ndarray
    dorfler_marked_tets: np.ndarray
    target_h_per_tet: np.ndarray
    warnings: list[str]


def compute_hcurl_error_indicators_p2_ref(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol: np.ndarray,
    k0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure NumPy/SciPy FP64 golden reference for `compute_hcurl_error_indicators_p2`."""
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

    verts = np.asarray(vertices, dtype=np.float64)
    tets_arr = np.asarray(tets, dtype=np.int64)
    dofs = np.asarray(elem_dofs, dtype=np.int64)
    signs = np.asarray(elem_signs, dtype=np.float64)
    eps = np.asarray(eps_diag, dtype=np.complex128)
    imu = np.asarray(inv_mu_diag, dtype=np.complex128)
    sol_c = np.asarray(sol, dtype=np.complex128).ravel()
    n_tets = int(tets_arr.shape[0])

    centroids = verts[tets_arr].mean(axis=1)
    h_max = np.zeros(n_tets, dtype=np.float64)
    h_over_lambda = np.zeros(n_tets, dtype=np.float64)
    face_map: dict[
        tuple[int, int, int], list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]]
    ] = {}
    tot_energy = 0.0

    def _eval(
        v: np.ndarray, nodes: np.ndarray, sgn_e: np.ndarray, w: np.ndarray, bary: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        grad_l = np.linalg.inv(mat)[1:, :].T
        ev = np.zeros(3, dtype=np.complex128)
        cev = np.zeros(3, dtype=np.complex128)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            s = sgn_e[loc]
            ev += w[loc] * s * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
            cev += w[loc] * s * 2.0 * np.cross(grad_l[a], grad_l[b])
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            ev += w[6 + loc] * (bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0])
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nodes[k]))
            l0, l1, l2 = bary[i0], bary[i1], bary[i2]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            t1 = l1 * g2 - l2 * g1
            ev += w[12 + 2 * fl] * (l0 * t1)
            cev += w[12 + 2 * fl] * (np.cross(g0, t1) + 2.0 * l0 * np.cross(g1, g2))
            t2 = l2 * g0 - l0 * g2
            ev += w[12 + 2 * fl + 1] * (l1 * t2)
            cev += w[12 + 2 * fl + 1] * (np.cross(g1, t2) + 2.0 * l1 * np.cross(g2, g0))
        return ev, cev

    for e in range(n_tets):
        nodes = tets_arr[e]
        v = verts[nodes]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        vol = abs(float(np.linalg.det(mat))) / 6.0
        h_max[e] = max(float(np.linalg.norm(v[b] - v[a])) for a, b in LOCAL_EDGES)
        eps_abs = max(float(np.max(np.abs(eps[e]))), 1.0)
        h_over_lambda[e] = h_max[e] * float(k0) * np.sqrt(eps_abs) / (2.0 * np.pi)
        w = np.where(
            (dofs[e] >= 0) & (dofs[e] < sol_c.size),
            sol_c[np.clip(dofs[e], 0, sol_c.size - 1)],
            0.0,
        )
        ev_c, cev_c = _eval(v, nodes, signs[e], w, np.full(4, 0.25))
        tot_energy += float(np.sum(np.abs(cev_c) ** 2 + (k0**2) * np.abs(ev_c) ** 2) * vol)
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nodes[a]), int(nodes[b]), int(nodes[c])))
            key = (sf[0], sf[1], sf[2])
            bary = np.zeros(4, dtype=np.float64)
            bary[[a, b, c]] = 1.0 / 3.0
            ev, cev = _eval(v, nodes, signs[e], w, bary)
            nv = np.cross(v[b] - v[a], v[c] - v[a])
            nl = float(np.linalg.norm(nv))
            area = 0.5 * nl
            nrm = nv / nl if nl > 1e-30 else np.array([0.0, 0.0, 1.0])
            face_map.setdefault(key, []).append((e, area, nrm, imu[e] * cev, eps[e] * ev))

    eta_sq = np.zeros(n_tets, dtype=np.float64)
    for samps in face_map.values():
        if len(samps) != 2:
            continue
        e0, area, nrm, h0, d0 = samps[0]
        e1, _, _, h1, d1 = samps[1]
        jh = np.cross(nrm, h0 - h1)
        dd = np.dot(nrm, d0 - d1)
        contrib = (
            0.5
            * np.sqrt(area)
            * area
            * (float(np.sum(np.abs(jh) ** 2)) + (k0**2) * float(abs(dd) ** 2))
        )
        eta_sq[e0] += contrib
        eta_sq[e1] += contrib
    eta = np.sqrt(eta_sq)
    rel = float(np.sqrt(np.sum(eta_sq) / tot_energy)) if tot_energy > 1e-30 else 0.0
    return eta, h_max, h_over_lambda, centroids, rel


def assess_mesh_fidelity_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol_full: np.ndarray,
    freq_hz: float,
    *,
    h_lambda_warn: float = 0.25,
    dorfler_theta: float = 0.5,
    refine_factor: float = 0.55,
    min_h: float | None = None,
    pec_tris: np.ndarray | None = None,
    high_order_quad: bool = False,
) -> MeshFidelityReport:
    """Compute Rust-accelerated `H(curl)` error indicators, wavelength warnings & target sizes."""
    from rfauto_helm import _helm_core
    from rfauto_helm.fem.analytical_gold import C0_M_PER_S

    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    eps_c = np.ascontiguousarray(eps_diag, dtype=np.complex128)
    imu_c = np.ascontiguousarray(inv_mu_diag, dtype=np.complex128)
    sol_c = np.ascontiguousarray(sol_full, dtype=np.complex128).ravel()
    pec_arr = (
        np.ascontiguousarray(pec_tris, dtype=np.int64)
        if pec_tris is not None and np.asarray(pec_tris).size > 0
        else None
    )
    out = _helm_core.compute_hcurl_error_indicators_p2(
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(tets, dtype=np.int64),
        np.ascontiguousarray(elem_dofs, dtype=np.int64),
        np.ascontiguousarray(elem_signs[:, :6], dtype=np.float64),
        np.ascontiguousarray(eps_c.real, dtype=np.float64),
        np.ascontiguousarray(eps_c.imag, dtype=np.float64),
        np.ascontiguousarray(imu_c.real, dtype=np.float64),
        np.ascontiguousarray(imu_c.imag, dtype=np.float64),
        np.ascontiguousarray(sol_c.real, dtype=np.float64),
        np.ascontiguousarray(sol_c.imag, dtype=np.float64),
        float(k0),
        pec_arr,
        bool(high_order_quad),
    )
    eta = np.asarray(out["eta_tet"], dtype=np.float64)
    h_max = np.asarray(out["h_max"], dtype=np.float64)
    h_lam = np.asarray(out["h_over_lambda"], dtype=np.float64)
    centroids = np.asarray(out["centroids"], dtype=np.float64)
    rel_eta = float(out["rel_global_eta"])

    # Dorfler bulk marking: select smallest set of highest-error tets carrying `theta` of sum(eta^2)
    eta_sq = eta * eta
    tot_sq = float(np.sum(eta_sq))
    marked = np.zeros(eta.size, dtype=bool)
    if tot_sq > 1e-30:
        order = np.argsort(-eta_sq)
        cum = np.cumsum(eta_sq[order])
        cutoff = int(np.searchsorted(cum, float(dorfler_theta) * tot_sq)) + 1
        marked[order[: min(cutoff, eta.size)]] = True

    # Also mark strictly under-resolved wavelength elements
    under_mask = h_lam > float(h_lambda_warn)
    under_count = int(np.sum(under_mask))
    refine_mask = marked | under_mask

    h_floor = float(min_h) if min_h is not None else 0.1 * float(np.min(h_max))
    # Use 0.72 * h_max (effective circumradius/mean-edge scale) on unmarked tets so external
    # PostView background fields strictly refine monotonically instead of coarsening!
    h_keep = 0.72 * h_max
    target_h = np.where(refine_mask, np.maximum(h_max * float(refine_factor), h_floor), h_keep)

    warnings: list[str] = []
    max_hl = float(np.max(h_lam)) if h_lam.size else 0.0
    if under_count > 0:
        warnings.append(
            f"UNDER_RESOLVED_WAVELENGTH: {under_count}/{eta.size} tets exceed "
            f"h/lambda > {h_lambda_warn:.2f} (worst={max_hl:.3f} at {freq_hz / 1e9:.2f} GHz)"
        )
    if rel_eta > 0.25:
        warnings.append(
            f"HIGH_FIELD_JUMP: relative interior-face jump eta={rel_eta:.3f} > 0.25; "
            "consider refining near marked corners/interfaces"
        )
    return MeshFidelityReport(
        n_tets=int(eta.size),
        freq_hz=float(freq_hz),
        max_h_over_lambda=max_hl,
        under_resolved_tet_count=under_count,
        rel_global_eta=rel_eta,
        eta_tet=eta,
        h_max=h_max,
        h_over_lambda=h_lam,
        centroids=centroids,
        dorfler_marked_tets=marked,
        target_h_per_tet=target_h,
        warnings=warnings,
    )


def export_gmsh_pos_size_field(
    centroids: np.ndarray,
    target_h: np.ndarray,
    out_path: str | Path,
    *,
    view_name: str = "helm_target_h",
) -> Path:
    """Write a neutral Gmsh `.pos` scalar background point-view for external remeshing."""
    c_arr = np.asarray(centroids, dtype=np.float64)
    h_arr = np.asarray(target_h, dtype=np.float64).ravel()
    if c_arr.shape[0] != h_arr.size or c_arr.shape[1] != 3:
        raise ValueError("centroids must be (n, 3) and target_h must have length n")
    lines = [f'View "{view_name}" {{']
    for i in range(h_arr.size):
        x, y, z = c_arr[i]
        lines.append(f"  SP({x:.10g}, {y:.10g}, {z:.10g}){{{h_arr[i]:.10g}}};")
    lines.append("};")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def assess_mesh_fidelity_p2_dwr(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol_primal_full: np.ndarray,
    sol_adjoint_full: np.ndarray,
    freq_hz: float,
    *,
    h_lambda_warn: float = 0.25,
    dorfler_theta: float = 0.5,
    refine_factor: float = 0.52,
    min_h: float | None = None,
) -> MeshFidelityReport:
    """Opt-in Goal-Oriented Dual-Weighted Residual (DWR) error estimator for external AMR.

    Weights primal `H(curl)` face-jump indicators by the adjoint field jump indicators
    `eta_dwr = sqrt(eta_p * eta_a)` so refinement concentrates on regions that directly drive
    the target S-parameter / resonance functional.
    """
    rep_p = assess_mesh_fidelity_p2(
        vertices,
        tets,
        elem_dofs,
        elem_signs,
        eps_diag,
        inv_mu_diag,
        sol_primal_full,
        freq_hz,
        h_lambda_warn=h_lambda_warn,
        dorfler_theta=dorfler_theta,
        refine_factor=refine_factor,
        min_h=min_h,
    )
    rep_a = assess_mesh_fidelity_p2(
        vertices,
        tets,
        elem_dofs,
        elem_signs,
        eps_diag,
        inv_mu_diag,
        sol_adjoint_full,
        freq_hz,
        h_lambda_warn=h_lambda_warn,
        dorfler_theta=dorfler_theta,
        refine_factor=refine_factor,
        min_h=min_h,
    )
    eta_dwr = np.sqrt(np.maximum(rep_p.eta_tet * rep_a.eta_tet, 0.0))
    eta_sq = eta_dwr * eta_dwr
    tot_sq = float(np.sum(eta_sq))
    marked = np.zeros(eta_dwr.size, dtype=bool)
    if tot_sq > 1e-30:
        order = np.argsort(-eta_sq)
        cum = np.cumsum(eta_sq[order])
        cutoff = int(np.searchsorted(cum, float(dorfler_theta) * tot_sq)) + 1
        marked[order[: min(cutoff, eta_dwr.size)]] = True
    under_mask = rep_p.h_over_lambda > float(h_lambda_warn)
    refine_mask = marked | under_mask
    h_floor = float(min_h) if min_h is not None else 0.1 * float(np.min(rep_p.h_max))
    target_h = np.where(
        refine_mask, np.maximum(rep_p.h_max * float(refine_factor), h_floor), 0.72 * rep_p.h_max
    )
    return MeshFidelityReport(
        n_tets=rep_p.n_tets,
        freq_hz=rep_p.freq_hz,
        max_h_over_lambda=rep_p.max_h_over_lambda,
        under_resolved_tet_count=rep_p.under_resolved_tet_count,
        rel_global_eta=rep_p.rel_global_eta,
        eta_tet=eta_dwr,
        h_max=rep_p.h_max,
        h_over_lambda=rep_p.h_over_lambda,
        centroids=rep_p.centroids,
        dorfler_marked_tets=marked,
        target_h_per_tet=target_h,
        warnings=list(rep_p.warnings),
    )


def compute_p2_hierarchical_energy_ratio(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    sol_full: np.ndarray,
) -> float:
    """Compute fraction of electric-field energy carried by order-2 hierarchical `p=2` DOFs.

    Zero-extra-solve universal mesh-adequacy self-audit: values close to 0 mean order-1 Whitney
    modes already capture most of the field energy; larger values indicate steep gradients where
    mesh refinement or higher order matters most.
    """
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

    verts = np.asarray(vertices, dtype=np.float64)
    tets_arr = np.asarray(tets, dtype=np.int64)
    dofs = np.asarray(elem_dofs, dtype=np.int64)
    signs = np.asarray(elem_signs, dtype=np.float64)
    eps = np.asarray(eps_diag, dtype=np.complex128)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
    bary = np.full(4, 0.25, dtype=np.float64)

    e_hi = 0.0
    e_tot = 0.0
    n_s = sol_c.size
    for e in range(int(tets_arr.shape[0])):
        nodes = tets_arr[e]
        v = verts[nodes]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = v
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        gd = dofs[e]
        w = np.where((gd >= 0) & (gd < n_s), sol_c[np.clip(gd, 0, max(n_s - 1, 0))], 0.0)
        ev1 = np.zeros(3, dtype=np.complex128)
        ev2 = np.zeros(3, dtype=np.complex128)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            ev1 += w[loc] * signs[e, loc] * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            ev2 += w[6 + loc] * (bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0])
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nodes[k]))
            l0, l1, l2 = bary[i0], bary[i1], bary[i2]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            ev2 += w[12 + 2 * fl] * (l0 * (l1 * g2 - l2 * g1))
            ev2 += w[12 + 2 * fl + 1] * (l1 * (l2 * g0 - l0 * g2))
        wt = np.maximum(np.abs(eps[e]), 1e-12) * vol
        e_hi += float(np.sum(wt * (np.abs(ev2) ** 2)))
        e_tot += float(np.sum(wt * (np.abs(ev1 + ev2) ** 2)))
    if e_tot <= 1e-30:
        return 0.0
    return float(min(e_hi / e_tot, 10.0))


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

    from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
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

    bk = FaerSparseBackend()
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
    sol_p_full = sys_coarse_p2.expand_full_field(x_p2_free)
    sol_a_full = sys_coarse_p2.expand_full_field(y_p2_free)
    rep_face = assess_mesh_fidelity_p2_dwr(
        sys_coarse_p2.vertices,
        sys_coarse_p2.tets,
        sys_coarse_p2.elem_dofs,
        sys_coarse_p2.elem_signs,
        sys_coarse_p2.eps_diag,
        sys_coarse_p2.inv_mu_diag,
        sol_p_full,
        sol_a_full,
        f_screen,
        dorfler_theta=dorfler_theta,
    )
    h_scale = float(np.max(eta_hier))
    f_scale = float(np.max(rep_face.eta_tet))
    eta_dwr = (
        (eta_hier / h_scale if h_scale > 1.0e-30 else np.zeros(n_tets_c))
        + (rep_face.eta_tet / f_scale if f_scale > 1.0e-30 else np.zeros(n_tets_c))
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


__all__ = [
    "CascadicDWRResult",
    "MeshFidelityReport",
    "assess_mesh_fidelity_p2",
    "assess_mesh_fidelity_p2_dwr",
    "compute_hcurl_error_indicators_p2_ref",
    "compute_p2_hierarchical_energy_ratio",
    "export_gmsh_pos_size_field",
    "run_cascadic_p1_to_p2_dwr",
]
