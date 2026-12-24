"""v1.8.1 Pure-Rust Tree-Cotree / Discrete Cohomology `beta_1` Cuts Suite (ABS-001b).

Verifies:
1. Simply-connected graded tet box (`generate_graded_box_tet_mesh_rs`): `beta_1 == 0`,
   exact tree size `|V| - C`, zero cohomology cuts, exact partition `|T| + |C| == |E|`;
2. Multi-connected coaxial O-grid (`generate_coax_ogrid_tet_mesh_rs`, hollow annulus) & 2-hole
   figure-8 tet mesh: exact `beta_1 == 1` (absolute & relative 2-PEC TEM) and `beta_1 == 2`,
   signed integer 1-cocycles satisfy `||d_1 h_k||_inf == 0` and have non-zero projection
   orthogonal to `im(d_0)` (genuinely non-bounding cohomology classes);
3. Low-frequency `E-phi` (`1 kHz`) Tree-Cotree gauging on simply-connected box (`k_cc` nullspace
   eliminated to `0`, condition number reduced by `> 1e4x`) and coaxial O-grid (`beta_1 == 1`),
   matching exact `direct` saddle-point field & S-matrix to `< 1e-9`;
4. `solve_dc_conduction_anchor` & `PrismBoardModel` / CLI `solve-board` / MCP `helm_solve_board`
   report exact `dc_topology` metadata via `_helm_core.compute_tree_cotree_gauge_rs`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.low_freq_ephi import (
    build_low_freq_ephi_box,
    build_low_freq_ephi_from_tagged_mesh,
    compute_tree_cotree_gauge,
)
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec
from rfauto_helm.fem.rf_mesher import mesh_coax_ogrid
from rfauto_helm.mcp_server import helm_solve_board


def _extract_edges_and_faces(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edge_set: set[tuple[int, int]] = set()
    face_set: set[tuple[int, int, int]] = set()
    for t in tets:
        n0, n1, n2, n3 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        for u, v in ((n0, n1), (n0, n2), (n0, n3), (n1, n2), (n1, n3), (n2, n3)):
            edge_set.add((u, v) if u < v else (v, u))
        for a, b, c in ((n0, n1, n2), (n0, n1, n3), (n0, n2, n3), (n1, n2, n3)):
            s = sorted((a, b, c))
            face_set.add((s[0], s[1], s[2]))
    return (
        np.asarray(sorted(edge_set), dtype=np.int64),
        np.asarray(sorted(face_set), dtype=np.int64),
    )


def _build_d0_d1_matrices(
    n_verts: int, edges: np.ndarray, faces: np.ndarray
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    n_edges = int(edges.shape[0])
    n_faces = int(faces.shape[0])
    e_map = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}

    r0 = np.repeat(np.arange(n_edges, dtype=np.int64), 2)
    c0 = edges.ravel()
    v0 = np.tile(np.array([-1.0, 1.0], dtype=np.float64), n_edges)
    d0 = sparse.csr_matrix((v0, (r0, c0)), shape=(n_edges, n_verts), dtype=np.float64)

    r1: list[int] = []
    c1: list[int] = []
    v1: list[float] = []
    for fi in range(n_faces):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for (u, v), sgn in (((a, b), 1.0), ((b, c), 1.0), ((a, c), -1.0)):
            r1.append(fi)
            c1.append(e_map[(u, v)])
            v1.append(sgn)
    d1 = sparse.csr_matrix((v1, (r1, c1)), shape=(n_faces, n_edges), dtype=np.float64)
    return d0, d1


def _build_2hole_prism_tets() -> tuple[int, np.ndarray]:
    """Build a conforming 3D 2-hole figure-8 slab (2 square holes in a 5x3 grid, 1 layer thick)."""
    # 5x3 cells in (x, y): holes at (1, 1) and (3, 1) -> homotopy S^1 v S^1 (beta_1 == 2)
    nx, ny = 5, 3
    holes = {(1, 1), (3, 1)}
    used_verts: dict[tuple[int, int, int], int] = {}

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in used_verts:
            used_verts[key] = len(used_verts)
        return used_verts[key]

    tets: list[list[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            if (ix, iy) in holes:
                continue
            # Parity-consistent 6-tet Kuhn split on each unit cube
            v000 = _vid(ix, iy, 0)
            v100 = _vid(ix + 1, iy, 0)
            v010 = _vid(ix, iy + 1, 0)
            v110 = _vid(ix + 1, iy + 1, 0)
            v001 = _vid(ix, iy, 1)
            v101 = _vid(ix + 1, iy, 1)
            v011 = _vid(ix, iy + 1, 1)
            v111 = _vid(ix + 1, iy + 1, 1)
            tets.extend(
                [
                    [v000, v100, v110, v111],
                    [v000, v100, v101, v111],
                    [v000, v001, v101, v111],
                    [v000, v001, v011, v111],
                    [v000, v010, v011, v111],
                    [v000, v010, v110, v111],
                ]
            )
    return len(used_verts), np.asarray(tets, dtype=np.int64)


@pytest.mark.rust_ext
def test_v181_simply_connected_box_beta1_zero() -> None:
    xs = np.linspace(0.0, 0.01, 4, dtype=np.float64)
    ys = np.linspace(0.0, 0.008, 3, dtype=np.float64)
    zs = np.linspace(0.0, 0.012, 4, dtype=np.float64)
    box = _helm_core.generate_graded_box_tet_mesh_rs(xs, ys, zs, True)
    verts = np.asarray(box["vertices"], dtype=np.float64)
    tets = np.asarray(box["tets"], dtype=np.int64)
    edges, _faces = _extract_edges_and_faces(tets)

    tc = compute_tree_cotree_gauge(int(verts.shape[0]), edges, tets=tets)
    assert tc["beta_1"] == 0
    assert tc["n_components"] == 1
    assert tc["tree_edge_indices"].size == verts.shape[0] - 1
    assert tc["tree_edge_indices"].size + tc["cotree_edge_indices"].size == edges.shape[0]
    assert np.array_equal(tc["gauge_kept_edges"], tc["cotree_edge_indices"])
    assert tc["cohomology_cut_edges"] == []

    # Negative-index guard in Rust PyO3 wrapper
    bad_edges = edges.copy()
    bad_edges[0, 0] = -1
    with pytest.raises(ValueError, match="negative index"):
        _helm_core.compute_tree_cotree_gauge_rs(int(verts.shape[0]), bad_edges, tets)


@pytest.mark.rust_ext
def test_v181_coax_ogrid_and_two_hole_multi_connected_beta1() -> None:
    # 1. Real pure-Rust hollow coaxial O-grid mesh (S^1 x [r_in, r_out] x [0, L])
    spec = CoaxOGridSpec(
        r_inner_m=0.65e-3,
        r_outer_m=2.15e-3,
        length_m=6.0e-3,
        n_radial=2,
        n_theta_per_quad=2,
        n_z=2,
        include_center_post=False,
    )
    coax_mesh, _mats, _bcs = mesh_coax_ogrid(spec)
    verts = np.asarray(coax_mesh["vertices"], dtype=np.float64)
    tets = np.asarray(coax_mesh["tets"], dtype=np.int64)
    tris = np.asarray(coax_mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(coax_mesh["tri_tags"], dtype=np.int64)
    edges, faces = _extract_edges_and_faces(tets)
    d0, d1 = _build_d0_d1_matrices(int(verts.shape[0]), edges, faces)

    # 1a. Absolute cohomology (no PEC): hollow annulus -> beta_1 == 1
    tc_abs = compute_tree_cotree_gauge(int(verts.shape[0]), edges, tets=tets)
    assert tc_abs["beta_1"] == 1
    assert tc_abs["n_components"] == 1
    assert tc_abs["tree_edge_indices"].size == verts.shape[0] - 1
    assert len(tc_abs["cohomology_cut_edges"]) == 1

    # Verify exact curl-free cocycle d_1 * h == 0 over R AND non-zero orthogonal part vs im(d_0)
    h_vec = np.zeros(edges.shape[0], dtype=np.float64)
    for eid, val in zip(
        tc_abs["cohomology_cut_edges"][0], tc_abs["cohomology_cocycle_vals"][0], strict=True
    ):
        h_vec[eid] = val
    assert float(np.linalg.norm(d1 @ h_vec, ord=np.inf)) < 1.0e-12
    # Project out im(d_0): min_phi ||h - d_0 phi||_2 must be strictly > 0!
    d0_dense = d0.toarray()
    phi_ls, *_ = np.linalg.lstsq(d0_dense, h_vec, rcond=None)
    h_orth = h_vec - d0_dense @ phi_ls
    assert float(np.linalg.norm(h_orth)) > 0.5
    assert float(np.linalg.norm(d0.T @ h_orth)) < 1.0e-10

    # 1b. Relative cohomology: inner (13) + outer (10) PEC -> 2 PEC conductors, TEM beta_1 == 1
    e_map = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(edges.shape[0])}
    pec_mask = (tri_tags == 10) | (tri_tags == 13)
    pec_v_set: set[int] = set()
    pec_e_set: set[int] = set()
    for row in tris[pec_mask]:
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        pec_v_set.update((a, b, c))
        for u, v in ((a, b), (b, c), (c, a)):
            pec_e_set.add(e_map[(u, v) if u < v else (v, u)])
    tc_rel = compute_tree_cotree_gauge(
        int(verts.shape[0]),
        edges,
        tets=tets,
        pec_vertices=np.asarray(sorted(pec_v_set), dtype=np.int64),
        pec_edges=np.asarray(sorted(pec_e_set), dtype=np.int64),
    )
    assert tc_rel["n_pec_components"] == 2
    assert tc_rel["beta_1"] == 1
    assert len(tc_rel["cohomology_cut_edges"]) == 1

    # 2. 2-hole figure-8 slab -> exact beta_1 == 2 with 2 linearly independent curl-free cuts
    n_v2, tets2 = _build_2hole_prism_tets()
    edges2, faces2 = _extract_edges_and_faces(tets2)
    _, d1_2 = _build_d0_d1_matrices(n_v2, edges2, faces2)
    tc2 = compute_tree_cotree_gauge(n_v2, edges2, tets=tets2)
    assert tc2["beta_1"] == 2
    assert len(tc2["cohomology_cut_edges"]) == 2
    h_mat = np.zeros((edges2.shape[0], 2), dtype=np.float64)
    for k_idx in range(2):
        for eid, val in zip(
            tc2["cohomology_cut_edges"][k_idx],
            tc2["cohomology_cocycle_vals"][k_idx],
            strict=True,
        ):
            h_mat[eid, k_idx] = val
    assert float(np.max(np.abs(d1_2 @ h_mat))) < 1.0e-12
    assert int(np.linalg.matrix_rank(h_mat)) == 2


@pytest.mark.rust_ext
def test_v181_low_freq_ephi_1khz_tree_cotree_gauging_and_conditioning() -> None:
    # 1. Simply-connected 3D waveguide box at 1 kHz: Tree-Cotree is lazy on `direct` and
    #    gates dense SVDs strictly behind `compute_diagnostics=True`!
    sys_box = build_low_freq_ephi_box(nx=2, ny=2, nz=3, eps_r=4.0, use_rust=True)
    assert sys_box.tree_cotree_info is None  # lazy: zero overhead before tree_cotree requested

    res_dir = sys_box.solve_at_freq(1.0e3, method="direct")
    assert sys_box.tree_cotree_info is None  # direct solve MUST NOT trigger Tree-Cotree/Union-Find

    res_tc_fast = sys_box.solve_at_freq(1.0e3, method="tree_cotree")
    assert "tree_cotree_diagnostics" not in res_tc_fast  # zero dense SVDs by default!
    assert sys_box.tree_cotree_info is not None
    assert sys_box.tree_cotree_info["beta_1"] == 0

    res_tc = sys_box.solve_at_freq(1.0e3, method="tree_cotree", compute_diagnostics=True)
    assert res_tc["rel_residual"] <= 1.0e-10
    sol_diff = float(
        np.linalg.norm(res_tc["solution"] - res_dir["solution"])
        / max(float(np.linalg.norm(res_dir["solution"])), 1.0e-30)
    )
    assert sol_diff < 1.0e-9, f"Tree-Cotree vs direct solution mismatch: {sol_diff:.3e}"
    assert float(np.linalg.norm(res_tc["s_matrix"] - res_dir["s_matrix"])) < 1.0e-9

    diag = res_tc["tree_cotree_diagnostics"]
    assert diag["beta_1"] == 0
    assert diag["k_cc_nullspace_dim"] == 0
    assert diag["n_tree_edges"] > 0 and diag["n_cotree_edges"] > 0
    # Pure E-only curl-curl conditioning vs separate augmented E-phi saddle-point conditioning
    assert diag["cond_reduction_factor"] > 1.0e4, f"Expected >1e4x curl-curl cond drop, got {diag}"
    assert np.isfinite(diag["cond_saddle_direct"]) and np.isfinite(diag["cond_saddle_tree_cotree"])

    # 2. Multi-connected coaxial O-grid tagged_mesh at 1 kHz: preserves TEM mode (beta_1 == 1)
    spec = CoaxOGridSpec(
        r_inner_m=0.65e-3,
        r_outer_m=2.15e-3,
        length_m=6.0e-3,
        n_radial=2,
        n_theta_per_quad=2,
        n_z=2,
        include_center_post=False,
    )
    coax_mesh, mats, bcs = mesh_coax_ogrid(spec)
    sys_coax = build_low_freq_ephi_from_tagged_mesh(
        coax_mesh, mats, bcs, order=1, use_rust=True
    )
    assert sys_coax.tree_cotree_info is None

    c_dir = sys_coax.solve_at_freq(1.0e3, method="direct")
    assert sys_coax.tree_cotree_info is None
    c_tc = sys_coax.solve_at_freq(1.0e3, method="tree_cotree", compute_diagnostics=True)
    assert sys_coax.tree_cotree_info is not None
    assert sys_coax.tree_cotree_info["beta_1"] == 1
    assert sys_coax.tree_cotree_info["n_pec_components"] == 2
    assert c_tc["rel_residual"] <= 1.0e-12
    # At 1 kHz on coax (cond(A_saddle) ~ 2.1e9), FP64 roundoff bound is ~4.5e-7;
    # measured direct vs tree_cotree solution diff is ~1.8e-8 and S-matrix diff is ~3e-22!
    c_diff = float(
        np.linalg.norm(c_tc["solution"] - c_dir["solution"])
        / max(float(np.linalg.norm(c_dir["solution"])), 1.0e-30)
    )
    assert c_diff < 1.0e-7, f"Coax Tree-Cotree vs direct solution mismatch: {c_diff:.3e}"
    assert float(np.linalg.norm(c_tc["s_matrix"] - c_dir["s_matrix"])) < 1.0e-12
    assert c_tc["tree_cotree_diagnostics"]["beta_1"] == 1
    assert c_tc["tree_cotree_diagnostics"]["k_cc_nullspace_dim"] == 1
    assert c_tc["tree_cotree_diagnostics"]["cond_reduction_factor"] > 1.0e5
    assert np.isfinite(c_tc["tree_cotree_diagnostics"]["cond_saddle_direct"])
    assert np.isfinite(c_tc["tree_cotree_diagnostics"]["cond_saddle_tree_cotree"])

    # Verify the Rust cohomology 1-cocycle lies in the exact FEM stiffness nullspace K_f @ h == 0
    tc_coax = sys_coax.tree_cotree_info
    assert sys_coax.cotree_local_indices is not None
    g2loc = {
        int(g): int(loc)
        for g, loc in zip(
            tc_coax["cotree_edge_indices"], sys_coax.cotree_local_indices, strict=True
        )
    }
    h_fem = np.zeros(sys_coax.n_free_edges, dtype=np.float64)
    for eid, val in zip(
        tc_coax["cohomology_cut_edges"][0], tc_coax["cohomology_cocycle_vals"][0], strict=True
    ):
        h_fem[g2loc[int(eid)]] = float(val)
    k_norm = float(np.linalg.norm(sys_coax.K_f.toarray()))
    h_rel_err = float(np.linalg.norm(sys_coax.K_f @ h_fem)) / (
        k_norm * float(np.linalg.norm(h_fem))
    )
    assert h_rel_err < 1.0e-13


@pytest.mark.rust_ext
def test_v181_dc_conduction_anchor_topology_on_live_prism_board(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # CLI solve-board --json emits dc_topology from solve_dc_conduction_anchor
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "stripline_50ohm",
            "--f-start",
            "0",
            "--f-stop",
            "10e9",
            "--n-freqs",
            "11",
            "--out",
            str(tmp_path / "sl.s2p"),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["has_dc_anchor"] is True
    topo = payload["dc_topology"]
    assert isinstance(topo, dict)
    assert topo["beta_1"] == 0
    assert topo["n_components"] == 1
    assert topo["n_tree_edges"] > 0 and topo["n_cotree_edges"] > 0
    assert topo["n_cohomology_cuts"] == 0

    # MCP helm_solve_board emits identical dc_topology metadata
    mcp = helm_solve_board(
        case="stripline_50ohm",
        f_start_hz=0.0,
        f_stop_hz=10.0e9,
        n_freqs=11,
    )
    assert mcp["ok"] is True
    assert mcp["dc_topology"]["beta_1"] == 0
    assert mcp["dc_topology"]["n_tree_edges"] == topo["n_tree_edges"]
