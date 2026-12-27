"""Pure Python FP64 topology verifier & golden helper for 3D conforming Red-Green refinement."""

from __future__ import annotations

from typing import Any

import numpy as np


def refine_tet_mesh_nvb(
    mesh: dict[str, Any],
    marked_tets: np.ndarray,
) -> dict[str, Any]:
    """Refine a tagged 3D tetrahedral mesh conformingly via pure-Rust Red-Green kernel."""
    from rfauto_helm import _helm_core

    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.ascontiguousarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.ascontiguousarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.ascontiguousarray(mesh["tri_tags"], dtype=np.int64)
    marked = np.ascontiguousarray(marked_tets, dtype=bool)
    out = _helm_core.refine_tet_mesh_nvb_rs(verts, tets, tet_tags, tris, tri_tags, marked)
    return {
        "vertices": np.asarray(out["vertices"], dtype=np.float64),
        "tets": np.asarray(out["tets"], dtype=np.int64),
        "tet_tags": np.asarray(out["tet_tags"], dtype=np.int64),
        "tris": np.asarray(out["tris"], dtype=np.int64),
        "tri_tags": np.asarray(out["tri_tags"], dtype=np.int64),
    }


__all__ = [
    "refine_tet_mesh_nvb",
]
