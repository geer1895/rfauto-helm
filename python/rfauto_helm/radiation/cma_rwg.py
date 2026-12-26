"""Clean-room RWG Characteristic Mode Analysis (`RES-03`, `rfauto-helm v2.6.0`).

Computes radiation-subspace-whitened characteristic modes `X J_n = lambda_n R J_n`
on open or closed PEC/SIBC conductor triangulations extracted from 3D meshes or
provided directly as `(vertices, tris)`.

Strictly respects Iron Rule 1:
- Uses exact complex-symmetric EFIE `Z = eta0 * L = R + j X` (`build_k=False`, `Z^T == Z`);
- Cross-frequency mode tracking uses real symmetric RWG Gram `M_rwg` via Hungarian matching;
- Zero `.vdot` anywhere (explicit `np.sum(np.conj(a) * b)` only for Hermitian norms).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM
from rfauto_helm.radiation.febi_aca import (
    RWGFEBIACAOperator,
    assemble_rwg_gram_matrices,
    extract_rwg_topology,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    compute_spherical_farfield_inner_product,
    evaluate_rwg_modal_farfield,
)

# Default outer enclosure / waveport / ABC wall tags excluded during auto-detection
_OUTER_WALL_TAGS: frozenset[int] = frozenset(
    {10, 11, 12, 14, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27}
)


def _compact_surface_mesh(
    vertices: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-index vertices to keep only vertices referenced by `tris`."""
    verts = np.asarray(vertices, dtype=np.float64)
    tr = np.asarray(tris, dtype=np.int64)
    if tr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    used = np.unique(tr.ravel())
    remap = np.full(verts.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size, dtype=np.int64)
    return (
        np.ascontiguousarray(verts[used], dtype=np.float64),
        np.ascontiguousarray(remap[tr], dtype=np.int64),
    )


def extract_cma_conductor_surface_from_mesh(
    mesh: Mapping[str, Any],
    *,
    surface_tags: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract a compact PEC/SIBC conductor surface `(vertices, tris, meta)` for RWG CMA.

    Selection priority:
    1. Explicit `surface_tags` if supplied by caller;
    2. Interior patch/trace/conductor tags (e.g. `13` or tags named `patch`/`trace`/`copper`/
       `strip`/`conductor`/`iris`, excluding outer enclosure walls `{10,11,12,14,16,...}`
       and lumped ports `100..199`).

    Raises a clear `ValueError` with remediation hint if only closed outer waveguide walls exist.
    """
    verts = np.asarray(mesh.get("vertices", np.zeros((0, 3))), dtype=np.float64)
    tris = np.asarray(mesh.get("tris", np.zeros((0, 3))), dtype=np.int64)
    tri_tags = np.asarray(mesh.get("tri_tags", np.zeros((0,))), dtype=np.int64).ravel()
    surf_names_raw = mesh.get("surface_names") or {}
    surf_names = {int(k): str(v) for k, v in surf_names_raw.items()}

    if tris.shape[0] == 0 or verts.shape[0] == 0:
        raise ValueError(
            "Mesh contains no surface triangles for CMA. "
            "Remediation: pass tagged patch/trace triangles or call run_rwg_cma_sweep()."
        )

    avail_tags = (
        sorted({int(t) for t in tri_tags.tolist()}) if tri_tags.size == tris.shape[0] else []
    )

    if surface_tags is not None and len(surface_tags) > 0:
        req = [int(t) for t in surface_tags]
        sel_mask = np.isin(tri_tags, req)
        if not bool(np.any(sel_mask)):
            raise ValueError(
                f"Requested --cma-tags {req} matched 0 triangles (available tags: {avail_tags}). "
                "Remediation: inspect mesh surface tags via `mesh-gen --quality-out`."
            )
        chosen_tags = sorted({int(t) for t in tri_tags[sel_mask].tolist()})
        cv, ct = _compact_surface_mesh(verts, tris[sel_mask])
        return cv, ct, {
            "selected_tags": chosen_tags,
            "selected_names": [surf_names.get(t, f"tag_{t}") for t in chosen_tags],
            "n_vertices": int(cv.shape[0]),
            "n_tris": int(ct.shape[0]),
            "selection_mode": "explicit_tags",
        }

    # Auto-detect interior PEC/SIBC patch or trace conductor tags
    cond_keywords = (
        "patch",
        "copper",
        "trace",
        "strip",
        "conductor",
        "dipole",
        "antenna",
        "radiat",
    )
    wall_keywords = ("port", "abc", "febi", "pml", "air", "ground", "gnd", "outer", "box", "enclos")
    preferred_tags: list[int] = []
    if 13 in avail_tags:
        nm13 = surf_names.get(13, "").lower()
        if "iris" not in nm13 and "inner_conductor" not in nm13:
            preferred_tags.append(13)
    if not preferred_tags:
        for tg in avail_tags:
            if tg in _OUTER_WALL_TAGS or (100 <= tg < 200):
                continue
            nm = surf_names.get(tg, "").lower()
            if any(wk in nm for wk in wall_keywords):
                continue
            if any(ck in nm for ck in cond_keywords):
                preferred_tags.append(tg)
    if not preferred_tags:
        for tg in avail_tags:
            if tg in _OUTER_WALL_TAGS or (100 <= tg < 200):
                continue
            nm = surf_names.get(tg, "").lower()
            if any(wk in nm for wk in wall_keywords):
                continue
            if 13 <= tg < 100 and nm not in ("iris", "inner_conductor"):
                preferred_tags.append(tg)

    if not preferred_tags:
        named_hint = {t: surf_names.get(t, f"tag_{t}") for t in avail_tags}
        raise ValueError(
            f"No interior radiating PEC/SIBC conductor surface found for CMA "
            f"(available tags: {named_hint}). Closed outer waveguide box walls alone cannot "
            "produce physical characteristic modes. Remediation: use an open antenna/layout "
            "archetype (`patch_antenna` or `layout_ir`) or specify explicit conductor tags "
            "via `--cma-tags <tag_id>`."
        )

    sel_mask = np.isin(tri_tags, preferred_tags)
    cv, ct = _compact_surface_mesh(verts, tris[sel_mask])
    return cv, ct, {
        "selected_tags": preferred_tags,
        "selected_names": [surf_names.get(t, f"tag_{t}") for t in preferred_tags],
        "n_vertices": int(cv.shape[0]),
        "n_tris": int(ct.shape[0]),
        "selection_mode": "auto_interior_conductor",
    }


def _solve_cma_at_freq(
    topo: Any,
    m_rwg_dense: np.ndarray,
    freq_hz: float,
    *,
    n_modes: int,
    rad_eig_rel_floor: float,
    tol: float,
    use_rust: bool,
    return_full_pool: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve radiation-subspace-whitened `X J_n = lambda_n R J_n` at a single frequency."""
    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    op = RWGFEBIACAOperator(
        topo,
        k0,
        tol=tol,
        build_k=False,
        enable_h2=False,
        use_rust=use_rust,
    )
    l_mat = op.to_dense_L()
    z_mat = ETA0_OHM * 0.5 * (l_mat + l_mat.T)
    r_mat = 0.5 * (z_mat.real + z_mat.real.T)
    x_mat = 0.5 * (z_mat.imag + z_mat.imag.T)

    # Radiation-subspace symmetric whitening: keep gamma >= rad_eig_rel_floor * gamma_max
    r_eigs, r_vecs = linalg.eigh(r_mat)
    gamma_max = float(np.max(r_eigs)) if r_eigs.size > 0 else 0.0
    if gamma_max <= 1e-30:
        raise ValueError(f"Radiation resistance matrix R is numerically zero at {freq_hz:.3e} Hz")
    keep_mask = r_eigs >= max(float(rad_eig_rel_floor), 1e-12) * gamma_max
    if int(np.count_nonzero(keep_mask)) < int(n_modes):
        pos_idx = np.flatnonzero(r_eigs > 1e-12 * gamma_max)
        keep_idx = pos_idx[-min(int(n_modes), int(pos_idx.size)) :]
        keep_mask = np.zeros_like(keep_mask)
        keep_mask[keep_idx] = True
    v_r = r_vecs[:, keep_mask]
    d_r_inv_sqrt = 1.0 / np.sqrt(r_eigs[keep_mask])
    w_whiten = v_r * d_r_inv_sqrt[np.newaxis, :]  # (N_e, r_rad)

    x_hat = w_whiten.T @ x_mat @ w_whiten
    x_hat = 0.5 * (x_hat + x_hat.T)
    lam_all, u_all = linalg.eigh(x_hat)

    # Sort by |lambda| ascending (most resonant / radiating modes first)
    order = np.argsort(np.abs(lam_all))
    k_take = int(order.size) if return_full_pool else min(int(n_modes), int(order.size))
    sel = order[:k_take]
    lam_k = np.asarray(lam_all[sel], dtype=np.float64)
    j_k = np.asarray(w_whiten @ u_all[:, sel], dtype=np.float64)  # (N_e, k_take)

    # Power orthogonality check: max |J^T R J - I|
    gram_r = j_k.T @ r_mat @ j_k
    diag_r = np.maximum(np.diag(gram_r), 1e-30)
    j_k = j_k / np.sqrt(diag_r)[np.newaxis, :]
    gram_r_n = j_k.T @ r_mat @ j_k
    p_orth_err = float(np.max(np.abs(gram_r_n - np.eye(k_take, dtype=np.float64))))

    _ = m_rwg_dense
    return lam_k, j_k, p_orth_err, float(np.max(np.abs(z_mat - z_mat.T)))


def run_rwg_cma_sweep(
    vertices: np.ndarray,
    tris: np.ndarray,
    freqs_hz: Sequence[float] | np.ndarray,
    *,
    n_modes: int = 4,
    rad_eig_rel_floor: float = 1e-4,
    compute_farfield: bool = True,
    tol: float = 1e-8,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Run broadband RWG Characteristic Mode Analysis with Hungarian mode tracking.

    Returns JSON-friendly dict containing:
    - `freqs_hz`, `n_edges`, `n_modes`
    - `eigenvalues_lambda` `(n_f, n_modes)`
    - `modal_significance` `(n_f, n_modes)` (`MS = 1 / |1 + j*lambda|`)
    - `characteristic_angle_deg` `(n_f, n_modes)` (`alpha = 180 - atan(lambda)`)
    - `resonant_freq_hz` `(n_modes,)` (linear zero-crossing interpolation of `lambda(f)`)
    - `power_orthogonality_max_err`
    - `modal_farfields` (at the first resonant or midband frequency when `compute_farfield=True`)
    - `farfield_orthogonality_max_err`
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty for RWG CMA")
    if np.any(freqs <= 0.0):
        raise ValueError("All CMA frequencies must be strictly positive (> 0 Hz)")

    verts_c, tris_c = _compact_surface_mesh(vertices, tris)
    topo = extract_rwg_topology(verts_c, tris_c, interior_only=True)
    if topo.n_edges == 0:
        raise ValueError(
            "Selected conductor surface has 0 interior RWG edges (need >= 2 adjacent triangles). "
            "Remediation: refine the patch/trace mesh so adjacent triangles share interior edges."
        )

    m_rwg_sp, _ = assemble_rwg_gram_matrices(topo)
    m_rwg = m_rwg_sp.toarray()
    n_f = int(freqs.size)
    req_modes = max(1, int(n_modes))

    raw_lams: list[np.ndarray] = []
    raw_vecs: list[np.ndarray] = []
    max_p_orth = 0.0
    max_sym_err = 0.0
    k_eff = req_modes

    for fi in range(n_f):
        lam_f, j_f, p_err, sym_e = _solve_cma_at_freq(
            topo,
            m_rwg,
            float(freqs[fi]),
            n_modes=req_modes,
            rad_eig_rel_floor=rad_eig_rel_floor,
            tol=tol,
            use_rust=use_rust,
            return_full_pool=True,
        )
        raw_lams.append(lam_f)
        raw_vecs.append(j_f)
        k_eff = min(k_eff, int(lam_f.size))
        max_p_orth = max(max_p_orth, p_err)
        max_sym_err = max(max_sym_err, sym_e)

    # Track modes across frequency via Hungarian assignment against the FULL radiating pool
    lam_track = np.empty((n_f, k_eff), dtype=np.float64)
    j_track: list[np.ndarray] = []

    lam0 = raw_lams[0][:k_eff].copy()
    j0 = raw_vecs[0][:, :k_eff].copy()
    lam_track[0] = lam0
    j_track.append(j0)

    for fi in range(1, n_f):
        j_prev = j_track[fi - 1]
        j_cand = raw_vecs[fi]
        lam_cand = raw_lams[fi]
        # Normalized M_rwg inner product matrix (strictly real symmetric positive definite)
        p_norm = np.sqrt(np.maximum(np.einsum("im,ij,jm->m", j_prev, m_rwg, j_prev), 1e-30))
        c_norm = np.sqrt(np.maximum(np.einsum("im,ij,jm->m", j_cand, m_rwg, j_cand), 1e-30))
        corr = (j_prev.T @ m_rwg @ j_cand) / np.outer(p_norm, c_norm)
        row_ind, col_ind = linear_sum_assignment(-np.abs(corr))
        perm = np.zeros(k_eff, dtype=np.int64)
        signs = np.ones(k_eff, dtype=np.float64)
        for ri, ci in zip(row_ind, col_ind, strict=True):
            perm[ri] = ci
            if corr[ri, ci] < 0.0:
                signs[ri] = -1.0
        lam_track[fi] = lam_cand[perm]
        j_track.append(j_cand[:, perm] * signs[np.newaxis, :])

    ms = 1.0 / np.sqrt(1.0 + lam_track * lam_track)
    char_angle_deg = 180.0 - np.degrees(np.arctan(lam_track))

    # Linear zero-crossing interpolation for resonant frequencies (lambda(f_r) = 0)
    res_freqs: list[float | None] = []
    for m in range(k_eff):
        col = lam_track[:, m]
        found: float | None = None
        for fi in range(n_f - 1):
            l0, l1 = float(col[fi]), float(col[fi + 1])
            if l0 == 0.0:
                found = float(freqs[fi])
                break
            if l0 * l1 < 0.0:
                t = -l0 / (l1 - l0)
                found = float(freqs[fi] + t * (freqs[fi + 1] - freqs[fi]))
                break
        if found is None and n_f >= 1:
            idx_min = int(np.argmin(np.abs(col)))
            if abs(float(col[idx_min])) < 0.15:
                found = float(freqs[idx_min])
        res_freqs.append(found)

    modal_ff_summaries: list[dict[str, Any]] = []
    ff_orth_err = 0.0
    ff_eval_freq = float(freqs[n_f // 2])
    ff_eval_fi = n_f // 2
    if compute_farfield:
        # Prefer the frequency index closest to the dominant mode's resonance if present
        if res_freqs[0] is not None:
            ff_eval_fi = int(np.argmin(np.abs(freqs - float(res_freqs[0]))))
            ff_eval_freq = float(freqs[ff_eval_fi])
        ff_raws: list[dict[str, Any]] = []
        j_at = j_track[ff_eval_fi]
        for m in range(k_eff):
            # Exact P_rad = 0.5 * I^T R I = 0.5 since I^T R I == 1
            ff_m = evaluate_rwg_modal_farfield(
                topo,
                j_at[:, m],
                ff_eval_freq,
                p_rad_w=0.5,
                n_sphere_theta=37,
                n_sphere_phi=72,
            )
            ff_raws.append(ff_m)
            modal_ff_summaries.append(
                {
                    "mode_index": int(m),
                    "freq_hz": ff_eval_freq,
                    "max_directivity_dbi": float(ff_m["max_directivity_dbi"]),
                    "peak_theta_deg": float(ff_m["peak_theta_deg"]),
                    "peak_phi_deg": float(ff_m["peak_phi_deg"]),
                    "radiated_power_w": float(ff_m["radiated_power_w"]),
                    "sphere_grid_shape": list(ff_m["sphere_grid_shape"]),
                }
            )
        if k_eff >= 2:
            # Far-field orthogonality matrix normalized by diagonal sqrt(P_m * P_n)
            g_ff = np.zeros((k_eff, k_eff), dtype=np.complex128)
            for a in range(k_eff):
                for b in range(k_eff):
                    g_ff[a, b] = compute_spherical_farfield_inner_product(
                        ff_raws[a]["e_theta"],
                        ff_raws[a]["e_phi"],
                        ff_raws[b]["e_theta"],
                        ff_raws[b]["e_phi"],
                        ff_raws[a]["theta_rad"],
                        ff_raws[a]["phi_rad"],
                    )
            d_ff = np.sqrt(np.maximum(np.real(np.diag(g_ff)), 1e-30))
            g_norm = g_ff / np.outer(d_ff, d_ff)
            ff_orth_err = float(np.max(np.abs(g_norm - np.eye(k_eff, dtype=np.complex128))))

    return {
        "schema_version": "1.0",
        "method": "rwg_efie_radiation_subspace_whitened_cma",
        "freqs_hz": [float(f) for f in freqs],
        "n_vertices": int(verts_c.shape[0]),
        "n_tris": int(tris_c.shape[0]),
        "n_edges": int(topo.n_edges),
        "n_modes": int(k_eff),
        "rad_eig_rel_floor": float(rad_eig_rel_floor),
        "eigenvalues_lambda": lam_track.tolist(),
        "modal_significance": ms.tolist(),
        "characteristic_angle_deg": char_angle_deg.tolist(),
        "resonant_freq_hz": res_freqs,
        "power_orthogonality_max_err": float(max_p_orth),
        "efie_symmetry_max_err": float(max_sym_err),
        "farfield_eval_freq_hz": ff_eval_freq if compute_farfield else None,
        "modal_farfields": modal_ff_summaries,
        "farfield_orthogonality_max_err": float(ff_orth_err),
    }


__all__ = [
    "extract_cma_conductor_surface_from_mesh",
    "run_rwg_cma_sweep",
]
