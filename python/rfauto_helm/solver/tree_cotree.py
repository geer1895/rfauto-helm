"""Clean-room Rust Tree-Cotree spanning forest and exact discrete cohomology `H^1` extraction."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_tree_cotree_gauge(
    n_vertices: int,
    edges: np.ndarray,
    *,
    tets: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    pec_vertices: np.ndarray | None = None,
    pec_edges: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract clean-room Rust Tree-Cotree spanning forest & exact discrete cohomology `H^1`.

    Calls `_helm_core.compute_tree_cotree_gauge_rs` (zero Gmsh/GPL, zero OpenMP) to partition
    free edges into `tree_edge_indices` and `cotree_edge_indices` (`gauge_kept_edges`), compute
    the exact first Betti number `beta_1`, and return exact signed 1-cocycle thick cuts
    (`cohomology_cut_edges`, `cohomology_cocycle_vals`) satisfying `d_1 * h_k == 0`.
    """
    from rfauto_helm import _helm_core

    edges_a = np.ascontiguousarray(edges, dtype=np.int64)
    tets_a = None if tets is None else np.ascontiguousarray(tets, dtype=np.int64)
    faces_a = None if faces is None else np.ascontiguousarray(faces, dtype=np.int64)
    pv_a = None if pec_vertices is None else np.ascontiguousarray(pec_vertices, dtype=np.int64)
    pe_a = None if pec_edges is None else np.ascontiguousarray(pec_edges, dtype=np.int64)
    raw = _helm_core.compute_tree_cotree_gauge_rs(
        int(n_vertices),
        edges_a,
        tets=tets_a,
        faces=faces_a,
        pec_vertices=pv_a,
        pec_edges=pe_a,
    )
    return {
        "tree_edge_indices": np.asarray(raw["tree_edge_indices"], dtype=np.int64),
        "cotree_edge_indices": np.asarray(raw["cotree_edge_indices"], dtype=np.int64),
        "gauge_kept_edges": np.asarray(raw["gauge_kept_edges"], dtype=np.int64),
        "beta_1": int(raw["beta_1"]),
        "n_components": int(raw["n_components"]),
        "n_pec_components": int(raw["n_pec_components"]),
        "n_free_edges": int(raw["n_free_edges"]),
        "n_free_vertices": int(raw["n_free_vertices"]),
        "n_faces": int(raw["n_faces"]),
        "rank_d0": int(raw["rank_d0"]),
        "rank_d1": int(raw["rank_d1"]),
        "cohomology_cut_edges": [
            [int(e) for e in cut] for cut in raw["cohomology_cut_edges"]
        ],
        "cohomology_cocycle_vals": [
            [float(v) for v in vals] for vals in raw["cohomology_cocycle_vals"]
        ],
        "wall_time_ms": float(raw["wall_time_ms"]),
    }


__all__ = ["compute_tree_cotree_gauge"]
