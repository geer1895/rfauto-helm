"""Clean-room Apache-2.0 Barrier/Winslow curved P2 snapping & untangling wrapper + FP64 gold ref.

Wraps `crates/helm_core/src/curved_snap.rs` and integrates directly with `curved_tet_p2.py`
(`curved_p2.rs`) to guarantee `det(J_K(xi_q)) > 0` at all 11 Keast quadrature points across
every curved 10-node isoparametric P2 tetrahedron.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rfauto_helm.fem.curved_tet_p2 import _p2_geom_grad_shape, build_p2_curved_geometry_nodes
from rfauto_helm.fem.nedelec_p3 import _KEAST_11_PTS


def eval_curved_p2_jacobians_gold_ref(
    verts10: np.ndarray,
    tets10: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Pure-NumPy FP64 golden reference for 10-node P2 Jacobian determinants at all 11 Keast pts."""
    v10 = np.ascontiguousarray(verts10, dtype=np.float64)
    t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    if v10.ndim != 2 or v10.shape[1] != 3 or t10.ndim != 2 or t10.shape[1] != 10:
        raise ValueError("Expected verts10 (Nv, 3) and tets10 (Nt, 10)")
    n_t = int(t10.shape[0])
    if n_t == 0:
        return np.zeros((0, 11), dtype=np.float64), 0.0, 0
    dn = _p2_geom_grad_shape(_KEAST_11_PTS)  # (11, 10, 3)
    dets = np.empty((n_t, 11), dtype=np.float64)
    n_invalid = 0
    for e in range(n_t):
        pts = v10[t10[e]]  # (10, 3)
        # J[q] = pts.T @ dn[q] -> (3, 3)
        j_all = np.einsum("ai,qaj->qij", pts, dn)
        d_row = np.linalg.det(j_all)
        dets[e] = d_row
        if float(np.min(d_row)) <= 0.0 or not bool(np.all(np.isfinite(d_row))):
            n_invalid += 1
    return dets, float(np.min(dets)), n_invalid


def eval_curved_p2_jacobians(
    verts10: np.ndarray,
    tets10: np.ndarray,
    *,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Evaluate all 11 Keast quadrature Jacobian determinants via Rust `rayon` or FP64 gold ref."""
    v10 = np.ascontiguousarray(verts10, dtype=np.float64)
    t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "eval_curved_p2_jacobians_rs", None)
            if fn is not None:
                raw = dict(fn(v10, t10))
                return {
                    "dets": np.asarray(raw["dets"], dtype=np.float64),
                    "min_det": float(raw["min_det"]),
                    "n_invalid_curved_tets": int(raw["n_invalid_curved_tets"]),
                }
        except ImportError:
            pass
    dets, min_det, n_inv = eval_curved_p2_jacobians_gold_ref(v10, t10)
    return {"dets": dets, "min_det": min_det, "n_invalid_curved_tets": n_inv}


def snap_and_untangle_curved_p2(
    verts10: np.ndarray,
    tets10: np.ndarray,
    surface_specs: Sequence[tuple[str, Sequence[float]]],
    *,
    custom_targets: Sequence[tuple[int, Sequence[float]]] | None = None,
    winslow_iters: int = 10,
    barrier_iters: int = 20,
    min_det_ratio: float = 0.01,
) -> dict[str, Any]:
    """Snap P2 boundary edge midpoints onto analytic curved surfaces & untangle via Winslow+Barrier.

    Supported `surface_specs` tuples `(kind, params)`:
    - `("cylinder_z", [cx, cy, radius, tol])`
    - `("cylinder_y", [cx, cz, radius, tol])`
    - `("cylinder_x", [cy, cz, radius, tol])`
    - `("sphere", [cx, cy, cz, radius, tol])`
    - `("torus_z", [cx, cy, cz, major_r, minor_r, tol])`
    """
    from rfauto_helm import _helm_core

    specs_norm = [(str(k), [float(x) for x in p]) for k, p in surface_specs]
    ct_ids = None
    ct_coords = None
    if custom_targets:
        ct_ids = np.array([int(nid) for nid, _ in custom_targets], dtype=np.int64)
        ct_coords = np.array(
            [[float(c[0]), float(c[1]), float(c[2])] for _, c in custom_targets], dtype=np.float64
        )
    raw = dict(
        _helm_core.snap_and_untangle_curved_p2_rs(
            np.ascontiguousarray(verts10, dtype=np.float64),
            np.ascontiguousarray(tets10, dtype=np.int64),
            specs_norm,
            ct_ids,
            ct_coords,
            int(winslow_iters),
            int(barrier_iters),
            float(min_det_ratio),
        )
    )
    return {
        "verts10": np.asarray(raw["verts10"], dtype=np.float64),
        "n_snapped_nodes": int(raw["n_snapped_nodes"]),
        "n_invalid_before_untangle": int(raw["n_invalid_before_untangle"]),
        "n_invalid_after_untangle": int(raw["n_invalid_after_untangle"]),
        "min_det_before": float(raw["min_det_before"]),
        "min_det_after": float(raw["min_det_after"]),
        "n_winslow_iters": int(raw["n_winslow_iters"]),
        "n_barrier_iters": int(raw["n_barrier_iters"]),
        "n_backoff_tets": int(raw["n_backoff_tets"]),
        "min_backoff_alpha": float(raw["min_backoff_alpha"]),
    }


def upgrade_and_snap_curved_mesh(
    mesh: dict[str, Any],
    surface_specs: Sequence[tuple[str, Sequence[float]]],
    *,
    winslow_iters: int = 10,
    barrier_iters: int = 20,
    min_det_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Upgrade linear tet mesh dict to 10-node P2 and snap/untangle onto curved RF surfaces."""
    v10, t10 = build_p2_curved_geometry_nodes(
        np.asarray(mesh["vertices"], dtype=np.float64),
        np.asarray(mesh["tets"], dtype=np.int64),
    )
    report = snap_and_untangle_curved_p2(
        v10,
        t10,
        surface_specs,
        winslow_iters=winslow_iters,
        barrier_iters=barrier_iters,
        min_det_ratio=min_det_ratio,
    )
    return report["verts10"], t10, report


__all__ = [
    "eval_curved_p2_jacobians",
    "eval_curved_p2_jacobians_gold_ref",
    "snap_and_untangle_curved_p2",
    "upgrade_and_snap_curved_mesh",
]
