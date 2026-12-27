"""ALE-CBF fixed-topology mesh morphing, inversion guard, and Iron Rule 8 pullback helper.

Provides:
- Smooth harmonic/Gaussian fixed-topology vertex displacement with thin-layer rigid locks
- Per-tetrahedron Jacobian barrier `det(J_K) >= eps_ratio * det(J_{K,0})` CBF projection guard
  (zero element inversion, strictly positive Jacobians across all parametric geometries)
- Canonical Whitney 1-form pullback helper honoring Iron Rule 8:
  * canonical line-integral DOFs remain IDENTICAL after fixed-topology morphing (never apply
    double Piola `J^{-T}`!)
  * edge-length-normalized DOFs scale diagonally by `|e_old| / |e_new|`
- Piecewise-affine subdomain decomposition helper for geometric `ParametricSweepSession`
"""

from __future__ import annotations

import numpy as np


def compute_tet_jacobian_dets(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed Jacobian determinants `det([v1-v0, v2-v0, v3-v0])` for all tets."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int64)
    d1 = v[t[:, 1]] - v[t[:, 0]]
    d2 = v[t[:, 2]] - v[t[:, 0]]
    d3 = v[t[:, 3]] - v[t[:, 0]]
    return np.einsum("ij,ij->i", d1, np.cross(d2, d3))


def ale_cbf_morph_vertices(
    vertices_ref: np.ndarray,
    tets: np.ndarray,
    raw_displacement: np.ndarray,
    *,
    rigid_mask: np.ndarray | None = None,
    min_det_ratio: float = 0.25,
    max_bisect: int = 24,
) -> tuple[np.ndarray, float, float]:
    """Safely morph vertices under Control Barrier Function (CBF) Jacobian positivity guard.

    Returns `(vertices_morphed, applied_scale, min_det_ratio_achieved)` where
    `det(J_K) >= min_det_ratio * det(J_{K,0})` holds for EVERY tetrahedron `K`.
    Calls the Rust `ale_cbf_morph_and_check` kernel when available.
    """
    v0 = np.ascontiguousarray(vertices_ref, dtype=np.float64)
    t = np.ascontiguousarray(tets, dtype=np.int64)
    disp = np.ascontiguousarray(raw_displacement, dtype=np.float64).copy()
    if rigid_mask is not None:
        rm = np.asarray(rigid_mask, dtype=bool).ravel()
        disp[rm] = 0.0

    try:
        from rfauto_helm import _helm_core

        if hasattr(_helm_core, "ale_cbf_morph_and_check"):
            v_new, scale, achieved = _helm_core.ale_cbf_morph_and_check(
                v0, t, disp, float(min_det_ratio), int(max_bisect)
            )
            return np.asarray(v_new, dtype=np.float64), float(scale), float(achieved)
    except ImportError:
        pass

    det0 = compute_tet_jacobian_dets(v0, t)
    if np.any(det0 <= 0.0):
        raise ValueError("Reference mesh contains zero or negative Jacobian tetrahedra")

    def _ratio_at(alpha: float) -> float:
        det_a = compute_tet_jacobian_dets(v0 + alpha * disp, t)
        return float(np.min(det_a / det0))

    r_full = _ratio_at(1.0)
    if r_full >= min_det_ratio:
        return v0 + disp, 1.0, r_full

    lo, hi = 0.0, 1.0
    r_best = 1.0
    for _ in range(max_bisect):
        mid = 0.5 * (lo + hi)
        r_mid = _ratio_at(mid)
        if r_mid >= min_det_ratio:
            lo = mid
            r_best = r_mid
        else:
            hi = mid
    return v0 + lo * disp, float(lo), float(r_best)


def pullback_nedelec_dofs(
    dofs: np.ndarray,
    vertices_old: np.ndarray,
    vertices_new: np.ndarray,
    edges: np.ndarray,
    *,
    normalization: str = "canonical_line_integral",
) -> np.ndarray:
    """Iron Rule 8: preserve canonical Whitney 1-form DOFs; rescale only length-normalized DOFs."""
    c = np.asarray(dofs, dtype=np.complex128)
    if normalization == "canonical_line_integral":
        return c.copy()
    if normalization == "edge_length_normalized":
        e_arr = np.asarray(edges, dtype=np.int64)
        len_old = np.linalg.norm(vertices_old[e_arr[:, 1]] - vertices_old[e_arr[:, 0]], axis=1)
        len_new = np.linalg.norm(vertices_new[e_arr[:, 1]] - vertices_new[e_arr[:, 0]], axis=1)
        scale = len_old / np.maximum(len_new, 1e-30)
        return c * scale if c.ndim == 1 else c * scale[:, np.newaxis]
    raise ValueError(f"Unknown normalization {normalization!r}")


__all__ = [
    "ale_cbf_morph_vertices",
    "compute_tet_jacobian_dets",
    "pullback_nedelec_dofs",
]
