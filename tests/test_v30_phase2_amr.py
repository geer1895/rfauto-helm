"""v3.0 Phase 2 verification gate (T-44): pure-Rust 3D conforming AMR & MaxDeltaS loop."""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.fem.amr_nvb_ref import (
    audit_conforming_tet_mesh,
    build_singularity_graded_axis,
    refine_tet_mesh_nvb,
)
from rfauto_helm.fem.amr_protocol import AMRConfig, solve_adaptive_3d
from rfauto_helm.fem.mesh_solver_3d import BoundarySpec, MaterialSpec
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box


def _make_wr90_box_mesh(nx: int = 2, ny: int = 1, nz: int = 2) -> dict[str, np.ndarray]:
    a_m, b_m, l_m = 0.02286, 0.01016, 0.020
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, a_m, nx + 1),
        np.linspace(0.0, b_m, ny + 1),
        np.linspace(0.0, l_m, nz + 1),
        mirror_symmetric=True,
    )
    tol = 1e-9
    tris, tags = [], []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris.append(tri)
                tags.append(11)
            elif np.all(np.abs(pt[:, 2] - l_m) <= tol):
                tris.append(tri)
                tags.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - a_m) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - b_m) <= tol)
            ):
                tris.append(tri)
                tags.append(10)
    return {
        "vertices": verts,
        "tets": tets,
        "tet_tags": np.ones(tets.shape[0], dtype=np.int64),
        "tris": np.asarray(tris, dtype=np.int64),
        "tri_tags": np.asarray(tags, dtype=np.int64),
    }


def test_t44_rust_conforming_amr_topology_and_max_delta_s() -> None:
    """T-44: Zero hanging nodes, exact volume/area conservation across 2 AMR levels, MaxDeltaS."""
    mesh0 = _make_wr90_box_mesh(nx=2, ny=1, nz=2)
    aud0 = audit_conforming_tet_mesh(mesh0["vertices"], mesh0["tets"], mesh0["tris"])
    assert aud0.ok

    # Pass 1: refine arbitrary asymmetric subset of tets
    rng = np.random.default_rng(42)
    marked1 = rng.random(mesh0["tets"].shape[0]) < 0.35
    if not np.any(marked1):
        marked1[0] = True
    mesh1 = refine_tet_mesh_nvb(mesh0, marked1)
    aud1 = audit_conforming_tet_mesh(mesh1["vertices"], mesh1["tets"], mesh1["tris"])
    assert aud1.ok
    assert aud1.n_tets > aud0.n_tets
    assert aud1.n_hanging_edges == 0
    assert np.isclose(aud1.total_volume, aud0.total_volume, rtol=1e-12)
    assert np.isclose(aud1.total_boundary_area, aud0.total_boundary_area, rtol=1e-12)

    # Pass 2: refine another random subset recursively
    marked2 = rng.random(mesh1["tets"].shape[0]) < 0.25
    marked2[0] = True
    mesh2 = refine_tet_mesh_nvb(mesh1, marked2)
    aud2 = audit_conforming_tet_mesh(mesh2["vertices"], mesh2["tets"], mesh2["tris"])
    assert aud2.ok
    assert aud2.n_tets > aud1.n_tets
    assert aud2.n_hanging_edges == 0
    assert np.isclose(aud2.total_volume, aud0.total_volume, rtol=1e-12)
    assert np.isclose(aud2.total_boundary_area, aud0.total_boundary_area, rtol=1e-12)
    # All boundary tags preserved
    assert set(np.unique(mesh2["tri_tags"])) == {10, 11, 12}

    # Singularity-graded axis generator checks
    ax = build_singularity_graded_axis(
        0.0, 0.010, breakpoints=(0.004, 0.006), min_h=0.0002, max_h=0.002, growth_ratio=1.4
    )
    assert np.all(np.diff(ax) > 0.0)
    assert np.isclose(ax[0], 0.0) and np.isclose(ax[-1], 0.010)
    assert 0.004 in ax and 0.006 in ax

    # Built-in MaxDeltaS AMR loop on WR-90 reaches tight convergence cleanly
    res = solve_adaptive_3d(
        mesh0,
        {1: MaterialSpec(eps_r=1.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
            12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        },
        np.linspace(9.0e9, 11.0e9, 5),
        amr_config=AMRConfig(
            max_delta_s=0.02, min_converged_passes=1, max_passes=3, refine_fraction=0.25
        ),
    )
    assert res.converged
    assert len(res.passes) >= 2
    assert res.passes[-1].delta_s is not None and res.passes[-1].delta_s <= 0.02
    assert res.receipt.convergence["amr_converged"] is True
    # Physical WR-90 check: |S21| ~ 1, |S11| << 1
    s_mat = res.receipt.s_params.s_matrix
    assert float(np.min(np.abs(s_mat[:, 1, 0]))) > 0.99
    assert float(np.max(np.abs(s_mat[:, 0, 0]))) < 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
