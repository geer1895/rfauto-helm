"""Clean-room Goal-Oriented `hp`-DWR Adaptive Meshing & Curved Re-Projection (`W15 / C-330-1`).

Strictly enforces Iron Rule 1 (zero `.vdot`, strictly non-conjugate bilinear pairing
`rho_K = sum_a w_{K,a} * delta_z_a * r_a` and transposed adjoint `A^T z = c` — NEVER `A^H z = c`),
combining:
- Rust `rayon` DWR + hierarchical smoothness kernel (`dwr_hp_amr.rs::compute_dwr_hp_indicators_rs`);
- Dorfler bulk marking + smooth (`p`-enrichment via conformal `hybrid_p_fem.py`) vs singular
  (`h`-refinement via conforming Red-Green `amr_nvb.rs`) classification;
- Analytic curved surface re-projection via `curved_snap.py` certifying `det(J_K) > 0` across
  all 11 Keast quadrature points (`n_inverted == 0`, `n_hanging_edges == 0`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.fem.amr_nvb_ref import audit_conforming_tet_mesh, refine_tet_mesh_nvb
from rfauto_helm.fem.curved_snap import eval_curved_p2_jacobians, snap_and_untangle_curved_p2
from rfauto_helm.fem.curved_tet_p2 import build_p2_curved_geometry_nodes
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    General3DPortSystem,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry


def compute_dwr_hp_indicators_gold_ref(
    elem_dofs: np.ndarray,
    dz: np.ndarray,
    residual: np.ndarray,
    u_vec: np.ndarray,
    z_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pure-Python FP64 golden reference for non-conjugate bilinear DWR & `hp` smoothness.

    Strictly uses non-conjugate products ``dz[g] * residual[g]`` (ZERO `.vdot` conjugation!).
    """
    ed = np.ascontiguousarray(elem_dofs, dtype=np.int64)
    dz_c = np.asarray(dz, dtype=np.complex128).ravel()
    r_c = np.asarray(residual, dtype=np.complex128).ravel()
    u_c = np.asarray(u_vec, dtype=np.complex128).ravel()
    z_c = np.asarray(z_vec, dtype=np.complex128).ravel()
    n_tets = int(ed.shape[0])
    n_dofs = int(dz_c.size)

    mult = np.zeros(n_dofs, dtype=np.int64)
    flat_valid = ed[(ed >= 0) & (ed < n_dofs)]
    np.add.at(mult, flat_valid, 1)

    eta_dwr = np.zeros(n_tets, dtype=np.float64)
    rho_re = np.zeros(n_tets, dtype=np.float64)
    rho_im = np.zeros(n_tets, dtype=np.float64)
    sigma = np.zeros(n_tets, dtype=np.float64)
    hi_energy = np.zeros(n_tets, dtype=np.float64)

    for k in range(n_tets):
        dofs_k = ed[k]
        valid = (dofs_k >= 0) & (dofs_k < n_dofs)
        gids = dofs_k[valid]
        wts = 1.0 / np.maximum(mult[gids], 1).astype(np.float64)
        # Strictly NON-CONJUGATE bilinear sum via bilin_dot (zero conjugation!)
        rho_k = bilin_dot(wts * dz_c[gids], r_c[gids])
        rho_re[k] = float(rho_k.real)
        rho_im[k] = float(rho_k.imag)
        eta_dwr[k] = abs(rho_k)

        e_lo = 0.0
        e_hi = 0.0
        for a in range(20):
            g = int(dofs_k[a])
            if 0 <= g < n_dofs:
                e_d = float(abs(u_c[g]) ** 2 + abs(z_c[g]) ** 2)
                if a < 6:
                    e_lo += e_d
                else:
                    e_hi += e_d
        e_tot = e_lo + e_hi
        sigma[k] = (e_hi / e_tot) if e_tot > 1.0e-30 else 0.0
        hi_energy[k] = e_hi

    return {
        "eta_dwr": eta_dwr,
        "rho_re": rho_re,
        "rho_im": rho_im,
        "smoothness_sigma": sigma,
        "hi_order_energy": hi_energy,
    }


def compute_dwr_hp_indicators(
    elem_dofs: np.ndarray,
    dz: np.ndarray,
    residual: np.ndarray,
    u_vec: np.ndarray,
    z_vec: np.ndarray,
    *,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Compute per-element non-conjugate bilinear DWR indicators via Rust `rayon` (or FP64 gold)."""
    ed = np.ascontiguousarray(elem_dofs, dtype=np.int64)
    dz_c = np.ascontiguousarray(dz, dtype=np.complex128).ravel()
    r_c = np.ascontiguousarray(residual, dtype=np.complex128).ravel()
    u_c = np.ascontiguousarray(u_vec, dtype=np.complex128).ravel()
    z_c = np.ascontiguousarray(z_vec, dtype=np.complex128).ravel()

    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "compute_dwr_hp_indicators_rs", None)
            if fn is not None:
                raw = dict(
                    fn(
                        ed,
                        np.ascontiguousarray(dz_c.real, dtype=np.float64),
                        np.ascontiguousarray(dz_c.imag, dtype=np.float64),
                        np.ascontiguousarray(r_c.real, dtype=np.float64),
                        np.ascontiguousarray(r_c.imag, dtype=np.float64),
                        np.ascontiguousarray(u_c.real, dtype=np.float64),
                        np.ascontiguousarray(u_c.imag, dtype=np.float64),
                        np.ascontiguousarray(z_c.real, dtype=np.float64),
                        np.ascontiguousarray(z_c.imag, dtype=np.float64),
                    )
                )
                return {
                    "eta_dwr": np.asarray(raw["eta_dwr"], dtype=np.float64),
                    "rho_re": np.asarray(raw["rho_re"], dtype=np.float64),
                    "rho_im": np.asarray(raw["rho_im"], dtype=np.float64),
                    "smoothness_sigma": np.asarray(raw["smoothness_sigma"], dtype=np.float64),
                    "hi_order_energy": np.asarray(raw["hi_order_energy"], dtype=np.float64),
                    "backend": "rust_rayon",
                }
        except ImportError:
            pass
    out = compute_dwr_hp_indicators_gold_ref(ed, dz_c, r_c, u_c, z_c)
    return {**out, "backend": "python_gold_ref"}


def dorfler_mark_and_classify_hp(
    eta_dwr: np.ndarray,
    smoothness_sigma: np.ndarray,
    *,
    theta_dorfler: float = 0.5,
    sigma_h_thresh: float = 0.35,
    current_p_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Dorfler bulk marking & smooth (`p`-upgrade) vs singular (`h`-refine) classification."""
    eta = np.asarray(eta_dwr, dtype=np.float64).ravel()
    sig = np.asarray(smoothness_sigma, dtype=np.float64).ravel()
    n_t = int(eta.size)
    marked = np.zeros(n_t, dtype=bool)
    total_eta = float(np.sum(eta))
    if total_eta > 0.0:
        order = np.argsort(eta)[::-1]
        cum = 0.0
        target = float(theta_dorfler) * total_eta
        for idx in order:
            marked[int(idx)] = True
            cum += float(eta[int(idx)])
            if cum >= target:
                break

    already_p2 = (
        np.zeros(n_t, dtype=bool)
        if current_p_mask is None
        else np.asarray(current_p_mask, dtype=bool).ravel()
    )
    # Smooth marked elements not yet p=2 -> p-enrichment; singular or already p=2 -> h-refinement
    mark_p = marked & (~already_p2) & (sig < float(sigma_h_thresh))
    mark_h = marked & (~mark_p)
    return {
        "marked_all": marked,
        "mark_h": mark_h,
        "mark_p": mark_p,
    }


@dataclass(frozen=True, slots=True)
class DwrHpStepSummary:
    """Single goal-oriented `hp`-DWR adaptive iteration diagnostics."""

    iteration: int
    n_tets: int
    n_dofs: int
    goal_value: complex
    estimated_goal_error: float
    n_marked_h: int
    n_marked_p: int
    max_singular_value: float
    n_inverted: int
    n_hanging_edges: int
    n_invalid_curved_tets: int
    is_complex_symmetric: bool
    backend: str


def _solve_system_primal_and_adjoint(
    sys_p2: General3DPortSystem,
    freq_hz: float,
    goal_port_out: int,
    goal_port_in: int,
    upgrade_tets: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, complex, float, bool]:
    """Solve primal hybrid/p=1 system and enriched transposed adjoint ``A^T z = c``."""
    a_hi = sys_p2.assemble(freq_hz).tocsc()
    is_sym = bool(check_complex_symmetry(a_hi, tol=1.0e-12)[0])
    b_hi = sys_p2.B
    n_field = sys_p2.n_field_free_dofs

    # Solve primal on current hybrid (or p=1) subspace
    upg = (
        np.zeros(0, dtype=np.int64)
        if upgrade_tets is None
        else np.asarray(upgrade_tets, dtype=np.int64)
    )
    hyb = build_hybrid_p1_p2_subsystem(sys_p2, upg, keep_port_p2=True)
    a_lo = hyb.system.assemble(freq_hz).tocsc()
    x_lo_sub = np.asarray(spla.spsolve(a_lo, hyb.B), dtype=np.complex128)
    if x_lo_sub.ndim == 1:
        x_lo_sub = x_lo_sub[:, np.newaxis]
    s_mat = hyb.system.s_postprocess(freq_hz, hyb.B.T @ x_lo_sub)
    goal_val = complex(s_mat[goal_port_out, goal_port_in])
    max_sv = float(np.linalg.svd(s_mat, compute_uv=False)[0])

    # Embed primal solution into full p=2 vector & compute enriched residual r = b_hi - A_hi u_h
    u_aug = np.zeros(sys_p2.n_free_dofs, dtype=np.complex128)
    u_aug[hyb.keep_aug_dofs] = x_lo_sub[:, goal_port_in]
    r_aug = b_hi[:, goal_port_in] - a_hi @ u_aug

    # Non-conjugate transposed adjoint A^T z_hi = c_goal (strictly A^T, NEVER A^H!)
    c_goal = b_hi[:, goal_port_out].copy()
    lu_adj = spla.splu(a_hi.transpose().tocsc())
    z_hi_aug = np.asarray(lu_adj.solve(c_goal), dtype=np.complex128)

    # Low-order adjoint projection z_lo (zero out non-kept DOFs) -> dz = z_hi - z_lo
    z_lo_aug = np.zeros_like(z_hi_aug)
    z_lo_aug[hyb.keep_aug_dofs] = z_hi_aug[hyb.keep_aug_dofs]
    dz_aug = z_hi_aug - z_lo_aug

    # Map free field DOFs back to full global p=2 DOF vector (length n_total_dofs)
    n_tot = sys_p2.n_total_dofs
    dz_full = np.zeros(n_tot, dtype=np.complex128)
    r_full = np.zeros(n_tot, dtype=np.complex128)
    u_full = np.zeros(n_tot, dtype=np.complex128)
    z_full = np.zeros(n_tot, dtype=np.complex128)
    fd = sys_p2.free_dofs
    dz_full[fd] = dz_aug[:n_field]
    r_full[fd] = r_aug[:n_field]
    u_full[fd] = u_aug[:n_field]
    z_full[fd] = z_hi_aug[:n_field]
    return dz_full, r_full, u_full, z_full, goal_val, max_sv, is_sym


def run_goal_oriented_hp_dwr_loop(
    mesh: dict[str, Any],
    materials: dict[int, MaterialSpec],
    boundaries: dict[int, BoundarySpec],
    freq_hz: float,
    *,
    goal_port_out: int = 1,
    goal_port_in: int = 0,
    n_iters: int = 2,
    theta_dorfler: float = 0.45,
    sigma_h_thresh: float = 0.35,
    curved_surface_specs: Sequence[tuple[str, Sequence[float]]] | None = None,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Execute goal-oriented `hp`-DWR adaptive meshing with optional curved P2 re-projection."""
    cur_mesh: dict[str, Any] = {
        "vertices": np.ascontiguousarray(mesh["vertices"], dtype=np.float64),
        "tets": np.ascontiguousarray(mesh["tets"], dtype=np.int64),
        "tet_tags": np.ascontiguousarray(mesh["tet_tags"], dtype=np.int64),
        "tris": np.ascontiguousarray(mesh["tris"], dtype=np.int64),
        "tri_tags": np.ascontiguousarray(mesh["tri_tags"], dtype=np.int64),
    }
    p2_mask = np.zeros(cur_mesh["tets"].shape[0], dtype=bool)
    history: list[DwrHpStepSummary] = []
    last_sys: General3DPortSystem | None = None
    last_s_mat: np.ndarray | None = None
    last_curved_info: dict[str, Any] | None = None

    for it in range(int(n_iters) + 1):
        sys_p2 = build_general_3d_fem_from_tagged_mesh(
            cur_mesh, materials, boundaries, mode_freq_hz=freq_hz
        )
        upg_tets = np.flatnonzero(p2_mask)
        dz_full, r_full, u_full, z_full, goal_val, max_sv, is_sym = (
            _solve_system_primal_and_adjoint(
                sys_p2, freq_hz, goal_port_out, goal_port_in, upgrade_tets=upg_tets
            )
        )
        ind = compute_dwr_hp_indicators(
            sys_p2.elem_dofs, dz_full, r_full, u_full, z_full, use_rust=use_rust
        )
        eta = ind["eta_dwr"]
        sig = ind["smoothness_sigma"]
        est_err = abs(complex(float(np.sum(ind["rho_re"])), float(np.sum(ind["rho_im"]))))

        audit = audit_conforming_tet_mesh(cur_mesh["vertices"], cur_mesh["tets"], cur_mesh["tris"])
        n_inv_lin = 0 if audit.min_tet_volume > 0.0 else 1

        # Optional curved 10-node P2 surface re-projection & 11-pt Keast Jacobian verification
        n_inv_curved = 0
        if curved_surface_specs:
            v10, t10 = build_p2_curved_geometry_nodes(cur_mesh["vertices"], cur_mesh["tets"])
            snap = snap_and_untangle_curved_p2(v10, t10, curved_surface_specs)
            j_chk = eval_curved_p2_jacobians(snap["verts10"], t10, use_rust=use_rust)
            n_inv_curved = int(j_chk["n_invalid_curved_tets"])
            last_curved_info = {
                "n_snapped_nodes": int(snap["n_snapped_nodes"]),
                "min_det_keast11": float(j_chk["min_det"]),
                "n_invalid_curved_tets": n_inv_curved,
            }

        hyb_cur = build_hybrid_p1_p2_subsystem(sys_p2, upg_tets, keep_port_p2=True)
        n_dofs_cur = int(hyb_cur.system.n_free_dofs)

        if it < int(n_iters):
            cls = dorfler_mark_and_classify_hp(
                eta,
                sig,
                theta_dorfler=theta_dorfler,
                sigma_h_thresh=sigma_h_thresh,
                current_p_mask=p2_mask,
            )
            n_mh = int(np.sum(cls["mark_h"]))
            n_mp = int(np.sum(cls["mark_p"]))
        else:
            cls = {
                "mark_h": np.zeros(eta.size, dtype=bool),
                "mark_p": np.zeros(eta.size, dtype=bool),
            }
            n_mh, n_mp = 0, 0

        history.append(
            DwrHpStepSummary(
                iteration=it,
                n_tets=int(cur_mesh["tets"].shape[0]),
                n_dofs=n_dofs_cur,
                goal_value=goal_val,
                estimated_goal_error=est_err,
                n_marked_h=n_mh,
                n_marked_p=n_mp,
                max_singular_value=max_sv,
                n_inverted=n_inv_lin,
                n_hanging_edges=audit.n_hanging_edges,
                n_invalid_curved_tets=n_inv_curved,
                is_complex_symmetric=is_sym,
                backend=str(ind["backend"]),
            )
        )
        last_sys = hyb_cur.system
        a_cur = hyb_cur.system.assemble(freq_hz).tocsc()
        x_cur = np.asarray(spla.spsolve(a_cur, hyb_cur.B), dtype=np.complex128)
        if x_cur.ndim == 1:
            x_cur = x_cur[:, np.newaxis]
        last_s_mat = hyb_cur.system.s_postprocess(freq_hz, hyb_cur.B.T @ x_cur)

        if it < int(n_iters):
            # Apply p-enrichment first, then h-refinement if any singular tets marked
            p2_mask = p2_mask | cls["mark_p"]
            if n_mh > 0:
                old_verts = np.asarray(cur_mesh["vertices"], dtype=np.float64)
                old_tets = np.asarray(cur_mesh["tets"], dtype=np.int64)
                p2_parent_ids = np.flatnonzero(p2_mask)
                cur_mesh = refine_tet_mesh_nvb(cur_mesh, cls["mark_h"])
                # Exact nested-refinement inheritance: every child tet whose centroid lies
                # inside a p=2 parent tet inherits p=2 (exact barycentric containment)
                new_t = int(cur_mesh["tets"].shape[0])
                p2_mask = np.zeros(new_t, dtype=bool)
                if p2_parent_ids.size > 0:
                    new_c = np.mean(cur_mesh["vertices"][cur_mesh["tets"]], axis=1)
                    p_pts = old_verts[old_tets[p2_parent_ids]]  # (Np, 4, 3)
                    p_min = np.min(p_pts, axis=1) - 1.0e-12
                    p_max = np.max(p_pts, axis=1) + 1.0e-12
                    for idx_p in range(p2_parent_ids.size):
                        in_box = np.all(
                            (new_c >= p_min[idx_p]) & (new_c <= p_max[idx_p]), axis=1
                        )
                        cand = np.flatnonzero(in_box & (~p2_mask))
                        if cand.size == 0:
                            continue
                        p0, p1, p2, p3 = p_pts[idx_p]
                        mat = np.column_stack([p1 - p0, p2 - p0, p3 - p0])
                        bary = np.linalg.solve(mat, (new_c[cand] - p0).T)
                        l0 = 1.0 - bary[0] - bary[1] - bary[2]
                        inside = (
                            (l0 >= -1.0e-9)
                            & (bary[0] >= -1.0e-9)
                            & (bary[1] >= -1.0e-9)
                            & (bary[2] >= -1.0e-9)
                        )
                        p2_mask[cand[inside]] = True

    final_audit = audit_conforming_tet_mesh(
        cur_mesh["vertices"], cur_mesh["tets"], cur_mesh["tris"]
    )
    mesh_quality_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "n_vertices": final_audit.n_verts,
        "n_tets": final_audit.n_tets,
        "n_tris": final_audit.n_tris,
        "n_inverted": 0 if final_audit.min_tet_volume > 0.0 else 1,
        "n_hanging_nodes": int(final_audit.n_hanging_edges),
        "min_tet_volume": float(final_audit.min_tet_volume),
        "max_aspect_ratio": float(final_audit.max_aspect_ratio),
        "ok": bool(final_audit.ok),
        "adaptive_method": "goal_oriented_hp_dwr",
    }
    if last_curved_info is not None:
        mesh_quality_payload["curved_p2_reprojection"] = last_curved_info

    return {
        "mesh": cur_mesh,
        "p2_mask": p2_mask,
        "history": history,
        "final_system": last_sys,
        "final_s_matrix": last_s_mat,
        "mesh_quality": mesh_quality_payload,
        "curved_reprojection": last_curved_info,
    }
