"""External-mesher Adaptive Mesh Refinement (AMR) protocol driver (zero mesher coupling).

Coordinates the classic `Solve -> Estimate -> Export .pos Size Field -> External Remesh` loop
until adjacent passes satisfy `max |S^(k) - S^(k-1)| <= max_delta_s` or `max_passes` is reached.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.amr_nvb_ref import refine_tet_mesh_nvb
from rfauto_helm.fem.error_estimator import MeshFidelityReport, export_gmsh_pos_size_field
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    General3DPortSystem,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep
from rfauto_helm.spi import SolveReceipt


@dataclass(slots=True)
class AMRConfig:
    """HFSS-style `MaxDeltaS` adaptive 3D mesh refinement configuration."""

    max_delta_s: float = 0.01
    min_converged_passes: int = 2
    max_passes: int = 5
    refine_fraction: float = 0.25
    max_dofs: int = 200_000
    h_lambda_warn: float = 0.25
    sample_freqs_hz: tuple[float, ...] | None = None


@dataclass(slots=True)
class AdaptiveSolveResult:
    """Result returned by `solve_adaptive_3d` including final mesh & convergence history."""

    receipt: SolveReceipt
    converged: bool
    passes: list[AMRPassRecord]
    final_mesh: dict[str, Any]
    final_system: General3DPortSystem
    warnings: list[str]


@dataclass(slots=True)
class AMRPassRecord:
    """Telemetry recorded for a single external AMR pass."""

    pass_idx: int
    n_tets: int
    n_free_dofs: int
    delta_s: float | None
    rel_global_eta: float
    max_h_over_lambda: float
    wall_s: float
    pos_path: str | None


@dataclass(slots=True)
class AMRResult:
    """Final converged (or max-pass) external AMR result."""

    converged: bool
    passes: list[AMRPassRecord]
    final_s_matrix: np.ndarray
    final_report: MeshFidelityReport | None


def run_external_amr_loop(
    remesh_fn: Callable[[int, Path | None], Any],
    solve_pass_fn: Callable[[Any], tuple[np.ndarray, MeshFidelityReport | None, int, int, float]],
    *,
    work_dir: str | Path,
    max_delta_s: float = 0.005,
    max_passes: int = 5,
) -> AMRResult:
    """Execute a clean-room external AMR loop exchanging only neutral `.pos` metric files.

    Parameters
    ----------
    remesh_fn:
        External callback `(pass_idx, prev_pos_path_or_None) -> mesh_handle`.
    solve_pass_fn:
        Solver callback `(mesh_handle) -> (S_matrix, fidelity_report, n_tets, n_free_dofs, wall_s)`.
    """
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    records: list[AMRPassRecord] = []
    prev_s: np.ndarray | None = None
    prev_pos: Path | None = None
    final_s = np.empty((0, 0, 0), dtype=np.complex128)
    final_rep: MeshFidelityReport | None = None
    converged = False

    for p_idx in range(1, max_passes + 1):
        mesh_handle = remesh_fn(p_idx, prev_pos)
        S_cur, rep, n_tets, n_dofs, wall_s = solve_pass_fn(mesh_handle)
        final_s = np.asarray(S_cur, dtype=np.complex128)
        final_rep = rep

        delta_s: float | None = None
        if prev_s is not None and prev_s.shape == final_s.shape:
            delta_s = float(np.max(np.abs(final_s - prev_s)))

        pos_path: Path | None = None
        if rep is not None and p_idx < max_passes:
            pos_path = wd / f"amr_size_pass{p_idx}.pos"
            export_gmsh_pos_size_field(rep.centroids, rep.target_h_per_tet, pos_path)

        records.append(
            AMRPassRecord(
                pass_idx=p_idx,
                n_tets=int(n_tets),
                n_free_dofs=int(n_dofs),
                delta_s=delta_s,
                rel_global_eta=float(rep.rel_global_eta) if rep is not None else 0.0,
                max_h_over_lambda=float(rep.max_h_over_lambda) if rep is not None else 0.0,
                wall_s=float(wall_s),
                pos_path=str(pos_path) if pos_path is not None else None,
            )
        )
        if delta_s is not None and delta_s <= float(max_delta_s):
            converged = True
            break
        prev_s = final_s
        prev_pos = pos_path

    return AMRResult(
        converged=converged,
        passes=records,
        final_s_matrix=final_s,
        final_report=final_rep,
    )


def solve_adaptive_3d(
    mesh: dict[str, Any],
    materials_by_tag: dict[int, MaterialSpec],
    boundaries_by_tag: dict[int, BoundarySpec],
    freqs_hz: np.ndarray,
    *,
    name: str = "adaptive_3d_fem",
    mode_freq_hz: float | None = None,
    amr_config: AMRConfig | None = None,
    solver_config: SolverConfig | None = None,
) -> AdaptiveSolveResult:
    """Run built-in conforming 3D AMR with `MaxDeltaS` convergence and transparent warnings."""
    import time

    from rfauto_helm import _helm_core
    from rfauto_helm.fem.analytical_gold import C0_M_PER_S

    acfg = amr_config or AMRConfig()
    scfg = solver_config or SolverConfig()
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    f_lo, f_hi = float(freqs[0]), float(freqs[-1])
    f_mode = float(mode_freq_hz) if mode_freq_hz is not None else 0.5 * (f_lo + f_hi)

    if acfg.sample_freqs_hz is not None and len(acfg.sample_freqs_hz) > 0:
        probe_freqs = np.asarray(acfg.sample_freqs_hz, dtype=np.float64)
    elif freqs.size <= 7:
        probe_freqs = freqs.copy()
    else:
        ids = sorted({0, freqs.size // 4, freqs.size // 2, (3 * freqs.size) // 4, freqs.size - 1})
        probe_freqs = freqs[ids]

    cur_mesh = {k: np.array(v, copy=True) for k, v in mesh.items()}
    prev_s: np.ndarray | None = None
    passes: list[AMRPassRecord] = []
    warnings: list[str] = []
    converged = False
    consec_ok = 0
    sys_cur: General3DPortSystem | None = None

    for p_idx in range(1, max(1, int(acfg.max_passes)) + 1):
        t0 = time.perf_counter()
        sys_cur = build_general_3d_fem_from_tagged_mesh(
            cur_mesh,
            materials_by_tag,
            boundaries_by_tag,
            name=name,
            mode_freq_hz=f_mode,
            port_freq_range_hz=(f_lo, f_hi),
        )
        # Solve on probe frequencies for fast DeltaS monitoring
        rec_p, _ = run_frequency_sweep(
            probe_freqs,
            sys_cur.assemble,
            sys_cur.B,
            port_z=sys_cur.port_z_refs,
            semi_affine_components=sys_cur.semi_affine_components,
            coeff_fn=sys_cur.coeff_fn,
            s_postprocess_fn=sys_cur.s_postprocess,
            s_error_scale_fn=sys_cur.s_error_scale,
            config=scfg,
        )
        s_cur = rec_p.s_params.s_matrix
        delta_s: float | None = None
        if prev_s is not None and prev_s.shape == s_cur.shape:
            delta_s = float(np.max(np.abs(s_cur - prev_s)))
            if delta_s <= float(acfg.max_delta_s):
                consec_ok += 1
            else:
                consec_ok = 0
        else:
            consec_ok = 0

        # Evaluate field-based H(curl) error indicator at mid probe frequency (PEC sheets masked!)
        f_err = float(probe_freqs[len(probe_freqs) // 2])
        k0_err = 2.0 * np.pi * f_err / C0_M_PER_S
        A_err = sys_cur.assemble(f_err).tocsc()
        from scipy.sparse import linalg as spla

        sol_x = (
            spla.spsolve(A_err, sys_cur.B[:, 0])
            if sys_cur.B.shape[1] > 0
            else np.zeros(A_err.shape[0])
        )
        sol_full = sys_cur.expand_full_field(sol_x)
        pec_tags = [t for t, b in boundaries_by_tag.items() if b.kind in ("pec", "sibc")]
        tri_tags = np.asarray(cur_mesh["tri_tags"], dtype=np.int64)
        pec_tris = np.ascontiguousarray(
            cur_mesh["tris"][np.isin(tri_tags, pec_tags)], dtype=np.int64
        )
        err_out = _helm_core.compute_hcurl_error_indicators_p2(
            np.ascontiguousarray(cur_mesh["vertices"], dtype=np.float64),
            np.ascontiguousarray(cur_mesh["tets"], dtype=np.int64),
            np.ascontiguousarray(sys_cur.elem_dofs, dtype=np.int64),
            np.ascontiguousarray(sys_cur.elem_signs[:, :6], dtype=np.float64),
            np.ascontiguousarray(sys_cur.eps_diag.real, dtype=np.float64),
            np.ascontiguousarray(sys_cur.eps_diag.imag, dtype=np.float64),
            np.ascontiguousarray(sys_cur.inv_mu_diag.real, dtype=np.float64),
            np.ascontiguousarray(sys_cur.inv_mu_diag.imag, dtype=np.float64),
            np.ascontiguousarray(sol_full.real, dtype=np.float64),
            np.ascontiguousarray(sol_full.imag, dtype=np.float64),
            float(k0_err),
            pec_tris if pec_tris.shape[0] > 0 else None,
            True,
        )
        eta = np.asarray(err_out["eta_tet"], dtype=np.float64)
        h_lam = np.asarray(err_out["h_over_lambda"], dtype=np.float64)
        rel_eta = float(err_out["rel_global_eta"])
        max_hl = float(np.max(h_lam)) if h_lam.size > 0 else 0.0
        wall_s = time.perf_counter() - t0

        passes.append(
            AMRPassRecord(
                pass_idx=p_idx,
                n_tets=int(cur_mesh["tets"].shape[0]),
                n_free_dofs=int(sys_cur.n_free_dofs),
                delta_s=delta_s,
                rel_global_eta=rel_eta,
                max_h_over_lambda=max_hl,
                wall_s=wall_s,
                pos_path=None,
            )
        )
        prev_s = s_cur

        if consec_ok >= max(1, int(acfg.min_converged_passes)):
            converged = True
            break
        if p_idx >= int(acfg.max_passes):
            break
        if int(sys_cur.n_free_dofs) >= int(acfg.max_dofs):
            warnings.append(
                f"AMR stopped early: n_free_dofs={sys_cur.n_free_dofs} >= max_dofs={acfg.max_dofs}"
            )
            break

        # Mark top `refine_fraction` tetrahedra by combined error & h/lambda violation
        n_t = int(eta.size)
        n_mark = max(1, int(np.ceil(float(acfg.refine_fraction) * n_t)))
        top_ids = np.argsort(-eta)[:n_mark]
        marked = np.zeros(n_t, dtype=bool)
        marked[top_ids] = True
        marked |= h_lam > float(acfg.h_lambda_warn)
        cur_mesh = refine_tet_mesh_nvb(cur_mesh, marked)

    assert sys_cur is not None
    if not converged:
        warnings.append(
            f"AMR did not reach max_delta_s={acfg.max_delta_s:.4g} in {len(passes)} passes."
        )
    if passes and passes[-1].max_h_over_lambda > float(acfg.h_lambda_warn):
        warnings.append(
            f"Mesh resolution warning: max h/lambda={passes[-1].max_h_over_lambda:.3f} > "
            f"{acfg.h_lambda_warn:.3f}."
        )

    # Final full-band sweep on the converged/final mesh
    final_rec, _ = run_frequency_sweep(
        freqs,
        sys_cur.assemble,
        sys_cur.B,
        port_z=sys_cur.port_z_refs,
        semi_affine_components=sys_cur.semi_affine_components,
        coeff_fn=sys_cur.coeff_fn,
        s_postprocess_fn=sys_cur.s_postprocess,
        s_error_scale_fn=sys_cur.s_error_scale,
        config=scfg,
    )
    conv_dict = dict(final_rec.convergence)
    conv_dict["amr_converged"] = converged
    conv_dict["amr_passes"] = len(passes)
    conv_dict["last_max_delta_s"] = passes[-1].delta_s if passes else None
    if isinstance(conv_dict.get("accuracy_certificate"), dict):
        cert_d = dict(conv_dict["accuracy_certificate"])
        cert_d["amr_passes"] = len(passes)
        cert_d["last_max_delta_s"] = passes[-1].delta_s if passes else None
        conv_dict["accuracy_certificate"] = cert_d
    all_warnings = list(final_rec.warnings) + warnings
    wrapped_rec = SolveReceipt(
        engine_identity=final_rec.engine_identity,
        ir_hash=final_rec.ir_hash,
        s_params=final_rec.s_params,
        measured_mask=final_rec.measured_mask,
        convergence=conv_dict,
        artifacts=final_rec.artifacts,
        warnings=all_warnings,
    )
    return AdaptiveSolveResult(
        receipt=wrapped_rec,
        converged=converged,
        passes=passes,
        final_mesh=cur_mesh,
        final_system=sys_cur,
        warnings=all_warnings,
    )


__all__ = [
    "AMRConfig",
    "AMRPassRecord",
    "AMRResult",
    "AdaptiveSolveResult",
    "run_external_amr_loop",
    "solve_adaptive_3d",
]
