"""Clean-room Apache-2.0 Riemannian metric-tensor anisotropic 3D remesher wrapper & FP64 gold ref.

Wraps `crates/helm_core/src/aniso_remesh_3d.rs` (zero LGPL/GPL code, zero OpenMP) and provides:
1. `build_spd_metric_from_sizes` & `build_boundary_layer_metric` for 3x3 SPD Riemannian metrics;
2. `compute_metric_edge_lengths_gold_ref`: pure-NumPy FP64 logarithmic-mean `L_M(e)` golden ref;
3. `compute_metric_edge_lengths` & `anisotropic_remesh_3d`: Rust `rayon` dispatchers with
   `n_inverted == 0`, `n_hanging_nodes == 0` audit metrics.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def build_spd_metric_from_sizes(
    h1: float,
    h2: float,
    h3: float,
    *,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Build packed 6-component SPD metric `[mxx, mxy, mxz, myy, myz, mzz]` from sizes `(h1,h2,h3)`.

    Constructs `M = R diag(1/h1^2, 1/h2^2, 1/h3^2) R^T`.
    """
    if h1 <= 0.0 or h2 <= 0.0 or h3 <= 0.0:
        raise ValueError("Metric principal target sizes must be strictly positive")
    diag_l = np.diag([1.0 / (float(h1) ** 2), 1.0 / (float(h2) ** 2), 1.0 / (float(h3) ** 2)])
    if rotation is None:
        m = diag_l
    else:
        r = np.asarray(rotation, dtype=np.float64)
        if r.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        m = r @ diag_l @ r.T
    return np.array([m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2]], dtype=np.float64)


def build_boundary_layer_metric(
    vertices: np.ndarray,
    *,
    hx: float,
    hy: float,
    hz_wall: float,
    hz_bulk: float,
    wall_z: float = 0.0,
    decay_len: float = 0.0005,
) -> np.ndarray:
    """Build smooth per-vertex anisotropic boundary-layer SPD metrics `(Nv, 6)` near `wall_z`."""
    verts = np.asarray(vertices, dtype=np.float64)
    n_v = int(verts.shape[0])
    out = np.zeros((n_v, 6), dtype=np.float64)
    inv_hx2 = 1.0 / (float(hx) ** 2)
    inv_hy2 = 1.0 / (float(hy) ** 2)
    dl = max(float(decay_len), 1e-12)
    for i in range(n_v):
        dz = abs(float(verts[i, 2]) - float(wall_z))
        blend = 1.0 - math.exp(-dz / dl)
        hz = float(hz_wall) + blend * (float(hz_bulk) - float(hz_wall))
        out[i, 0] = inv_hx2
        out[i, 3] = inv_hy2
        out[i, 5] = 1.0 / (hz * hz)
    return out


def compute_metric_edge_lengths_gold_ref(
    vertices: np.ndarray,
    edges: np.ndarray,
    metrics: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy FP64 golden reference for logarithmic-mean Riemannian edge length `L_M(e)`."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    e = np.ascontiguousarray(edges, dtype=np.int64)
    m = np.ascontiguousarray(metrics, dtype=np.float64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or e.ndim != 2
        or e.shape[1] != 2
        or m.shape != (v.shape[0], 6)
    ):
        raise ValueError("Expected vertices (Nv,3), edges (Ne,2), metrics (Nv,6)")

    def _unpack(m6: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [m6[0], m6[1], m6[2]],
                [m6[1], m6[3], m6[4]],
                [m6[2], m6[4], m6[5]],
            ],
            dtype=np.float64,
        )

    out = np.empty(e.shape[0], dtype=np.float64)
    for k in range(e.shape[0]):
        u, w = int(e[k, 0]), int(e[k, 1])
        ev = v[w] - v[u]
        m0 = _unpack(m[u])
        m1 = _unpack(m[w])
        l0 = math.sqrt(max(float(ev @ m0 @ ev), 0.0))
        l1 = math.sqrt(max(float(ev @ m1 @ ev), 0.0))
        a, b = (l0, l1) if l0 <= l1 else (l1, l0)
        if a <= 1e-30:
            out[k] = 0.5 * (a + b)
        else:
            r = (b - a) / a
            if r <= 1e-4:
                out[k] = a * (
                    1.0 + r * (0.5 + r * (-1.0 / 12.0 + r * (1.0 / 24.0 - r * (19.0 / 720.0))))
                )
            else:
                out[k] = (b - a) / math.log1p(r)
    return out


def compute_metric_edge_lengths(
    vertices: np.ndarray,
    edges: np.ndarray,
    metrics: np.ndarray,
    *,
    use_rust: bool = True,
) -> np.ndarray:
    """Compute Riemannian logarithmic-mean edge lengths via Rust `rayon` or FP64 gold ref."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    e = np.ascontiguousarray(edges, dtype=np.int64)
    m = np.ascontiguousarray(metrics, dtype=np.float64)
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "compute_metric_edge_lengths_rs", None)
            if fn is not None:
                return np.asarray(fn(v, e, m), dtype=np.float64)
        except ImportError:
            pass
    return compute_metric_edge_lengths_gold_ref(v, e, m)


def anisotropic_remesh_3d(
    vertices: np.ndarray,
    tets: np.ndarray,
    tet_tags: np.ndarray,
    metrics: np.ndarray,
    *,
    n_passes: int = 4,
    l_split: float = math.sqrt(2.0),
    l_collapse: float = 1.0 / math.sqrt(2.0),
    max_tets: int = 50_000,
) -> dict[str, Any]:
    """Run clean-room Rust `anisotropic_remesh_3d_rs` Riemannian metric-tensor remeshing."""
    from rfauto_helm import _helm_core

    raw = dict(
        _helm_core.anisotropic_remesh_3d_rs(
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(tets, dtype=np.int64),
            np.ascontiguousarray(tet_tags, dtype=np.int64),
            np.ascontiguousarray(metrics, dtype=np.float64),
            int(n_passes),
            float(l_split),
            float(l_collapse),
            int(max_tets),
        )
    )
    return {
        "vertices": np.asarray(raw["vertices"], dtype=np.float64),
        "tets": np.asarray(raw["tets"], dtype=np.int64),
        "tet_tags": np.asarray(raw["tet_tags"], dtype=np.int64),
        "metrics": np.asarray(raw["metrics"], dtype=np.float64),
        "n_inverted": int(raw["n_inverted"]),
        "n_degenerate": int(raw["n_degenerate"]),
        "n_hanging_nodes": int(raw["n_hanging_nodes"]),
        "n_nonmanifold_faces": int(raw["n_nonmanifold_faces"]),
        "edge_length_min_m": float(raw["edge_length_min_m"]),
        "edge_length_max_m": float(raw["edge_length_max_m"]),
        "edge_length_mean_m": float(raw["edge_length_mean_m"]),
        "fraction_in_target_band": float(raw["fraction_in_target_band"]),
        "splits": int(raw["splits"]),
        "collapses": int(raw["collapses"]),
        "swaps": int(raw["swaps"]),
        "relocations": int(raw["relocations"]),
    }


__all__ = [
    "anisotropic_remesh_3d",
    "build_boundary_layer_metric",
    "build_spd_metric_from_sizes",
    "compute_metric_edge_lengths",
    "compute_metric_edge_lengths_gold_ref",
]
