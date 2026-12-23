"""Wave W9 (`2.6.0` / `C-260-1`) tests:
1. Clean-room Riemannian metric-tensor anisotropic 3D remesher (`aniso_remesh_3d.rs`);
2. Barrier/Winslow curved P2 snapping & 11-pt Keast `det(J) > 0` guard (`curved_snap.rs`);
3. Conformal Mixed H(curl) element family (Tet + Hex + Prism + Pyramid) & mandatory `17 um`
   thin-copper microstrip benchmark (`mixed_hcurl.rs`).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.fem.aniso_remesh_3d import (
    anisotropic_remesh_3d,
    build_boundary_layer_metric,
    build_spd_metric_from_sizes,
    compute_metric_edge_lengths,
    compute_metric_edge_lengths_gold_ref,
)
from rfauto_helm.fem.curved_snap import (
    eval_curved_p2_jacobians,
    eval_curved_p2_jacobians_gold_ref,
    snap_and_untangle_curved_p2,
    upgrade_and_snap_curved_mesh,
)
from rfauto_helm.fem.curved_tet_p2 import build_p2_curved_geometry_nodes
from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
from rfauto_helm.fem.mixed_hcurl import (
    assemble_mixed_hcurl_csr,
    assemble_mixed_hcurl_local,
    audit_mixed_mesh_conformity,
    local_hex_hcurl_gold_ref,
    local_prism_hcurl_gold_ref,
    local_pyramid_hcurl_gold_ref,
    local_tet_hcurl_gold_ref,
    run_17um_microstrip_mixed_vs_tet_benchmark,
)
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_coax_ogrid, mesh_rect_waveguide_iris
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep


def test_aniso_remesh_spd_validation_and_metric_edge_length_gold_parity() -> None:
    """Rust `rayon` L_M(e) matches pure-NumPy FP64 gold to <= 1e-13 & rejects non-SPD metrics."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.004, b_m=0.004, length_m=0.004, nx=2, ny=2, nz=2)
    )
    verts = mesh["vertices"]
    tets = mesh["tets"]
    tags = mesh["tet_tags"]

    rng = np.random.default_rng(2026)
    metrics = np.zeros((len(verts), 6), dtype=np.float64)
    for i in range(len(verts)):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        metrics[i] = build_spd_metric_from_sizes(
            0.0004 * (1 + (i % 3)), 0.0012, 0.0025, rotation=q
        )
    # Include near-equal metric pairs to verify cancellation-free ln_1p + Taylor branch
    metrics[1] = metrics[0] * (1.0 + 1.0e-5)
    metrics[2] = metrics[0] * (1.0 + 1.0e-12)

    edges = np.array(
        sorted(
            {
                tuple(sorted((int(tet[a]), int(tet[b]))))
                for tet in tets
                for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            }
        ),
        dtype=np.int64,
    )
    lm_rs = compute_metric_edge_lengths(verts, edges, metrics, use_rust=True)
    lm_gold = compute_metric_edge_lengths_gold_ref(verts, edges, metrics)
    rel_err = float(np.max(np.abs(lm_rs - lm_gold)) / np.max(np.abs(lm_gold)))
    assert rel_err <= 1.0e-13

    # Non-SPD metric tensor must raise ValueError cleanly (no panic)
    bad_metrics = metrics.copy()
    bad_metrics[0] = np.array([1.0, 2.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)  # det < 0
    with pytest.raises(ValueError, match="SPD"):
        anisotropic_remesh_3d(verts, tets, tags, bad_metrics, n_passes=1)


def test_aniso_remesh_boundary_layer_converges_zero_inverted_zero_hanging() -> None:
    """20:1 boundary-layer anisotropic remesh converges L_M(e) to unit metric with 0 inv/hang."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.004, b_m=0.004, length_m=0.004, nx=2, ny=2, nz=2)
    )
    verts = mesh["vertices"]
    tets = mesh["tets"]
    tags = mesh["tet_tags"]

    edges_before = np.array(
        sorted(
            {
                tuple(sorted((int(tet[a]), int(tet[b]))))
                for tet in tets
                for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            }
        ),
        dtype=np.int64,
    )
    # 20:1 anisotropy near z=0 wall (hx=hy=2.0mm, hz_wall=0.10mm, hz_bulk=2.0mm)
    bl_metrics = build_boundary_layer_metric(
        verts,
        hx=0.0020,
        hy=0.0020,
        hz_wall=0.00010,
        hz_bulk=0.0020,
        wall_z=0.0,
        decay_len=0.0015,
    )
    lm_before = compute_metric_edge_lengths(verts, edges_before, bl_metrics)
    res = anisotropic_remesh_3d(verts, tets, tags, bl_metrics, n_passes=6, max_tets=12_000)

    assert res["n_inverted"] == 0
    assert res["n_degenerate"] == 0
    assert res["n_hanging_nodes"] == 0
    assert res["n_nonmanifold_faces"] == 0
    assert res["splits"] > 0
    assert res["relocations"] > 0
    assert res["edge_length_max_m"] < 0.6 * float(np.max(lm_before))
    assert 0.70 <= res["edge_length_mean_m"] <= 1.45
    assert abs(res["edge_length_mean_m"] - 1.0) < abs(float(np.mean(lm_before)) - 1.0)

    # Also verify target-band [1/sqrt(2), sqrt(2)] fraction increases on coarse anisotropic slab
    coarse_metrics = np.tile(
        build_spd_metric_from_sizes(0.0014, 0.0014, 0.0006), (len(verts), 1)
    )
    lm_c0 = compute_metric_edge_lengths(verts, edges_before, coarse_metrics)
    frac_c0 = float(np.mean((lm_c0 >= 1.0 / math.sqrt(2.0)) & (lm_c0 <= math.sqrt(2.0))))
    res_c = anisotropic_remesh_3d(verts, tets, tags, coarse_metrics, n_passes=5, max_tets=8_000)
    assert res_c["n_inverted"] == 0
    assert res_c["n_hanging_nodes"] == 0
    assert res_c["fraction_in_target_band"] > frac_c0


def test_curved_snap_keast11_jacobian_gold_parity_and_untangling() -> None:
    """All 11 Keast det(J) match FP64 gold to <= 1e-13; tangled curved P2 untangles to 0 invalid."""
    coax_mesh, _, _ = mesh_coax_ogrid(
        CoaxOGridSpec(
            r_inner_m=0.001,
            r_outer_m=0.0033,
            length_m=0.010,
            n_radial=2,
            n_theta_per_quad=2,
            n_z=3,
        )
    )
    v10_raw, t10 = build_p2_curved_geometry_nodes(coax_mesh["vertices"], coax_mesh["tets"])

    # Snap onto inner & outer analytic cylinders and check 11-pt Keast parity on curved mesh
    snap_rep = snap_and_untangle_curved_p2(
        v10_raw,
        t10,
        [
            ("cylinder_z", [0.0, 0.0, 0.001, 1.0e-4]),
            ("cylinder_z", [0.0, 0.0, 0.0033, 1.0e-4]),
        ],
        winslow_iters=10,
        barrier_iters=20,
        min_det_ratio=0.05,
    )
    assert snap_rep["n_snapped_nodes"] > 0
    assert snap_rep["n_invalid_after_untangle"] == 0
    assert snap_rep["min_det_after"] > 0.0

    v10_curved = snap_rep["verts10"]
    jac_rs = eval_curved_p2_jacobians(v10_curved, t10, use_rust=True)
    dets_gold, min_det_gold, n_inv_gold = eval_curved_p2_jacobians_gold_ref(v10_curved, t10)
    rel_err = float(np.max(np.abs(jac_rs["dets"] - dets_gold)) / np.max(np.abs(dets_gold)))
    assert rel_err <= 1.0e-13
    assert jac_rs["n_invalid_curved_tets"] == 0
    assert n_inv_gold == 0
    assert min_det_gold > 0.0

    # Force severe tangling via custom mid-edge displacement and verify Barrier+Winslow untangles
    mid_id = len(coax_mesh["vertices"])
    tangled_rep = snap_and_untangle_curved_p2(
        v10_raw,
        t10,
        [],
        custom_targets=[(mid_id, v10_raw[mid_id] + np.array([0.0025, 0.0025, 0.0]))],
        winslow_iters=8,
        barrier_iters=20,
        min_det_ratio=0.05,
    )
    assert tangled_rep["n_invalid_before_untangle"] > 0
    assert tangled_rep["min_det_before"] < 0.0
    assert tangled_rep["n_invalid_after_untangle"] == 0
    assert tangled_rep["min_det_after"] > 0.0

    # Verify sphere projection spec works with positive Keast Jacobians on a spherical octant tet
    r_sph = 0.005
    s_verts = np.array(
        [[0.0, 0.0, 0.0], [r_sph, 0.0, 0.0], [0.0, r_sph, 0.0], [0.0, 0.0, r_sph]],
        dtype=np.float64,
    )
    s_tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    sv10, st10 = build_p2_curved_geometry_nodes(s_verts, s_tets)
    sph_rep = snap_and_untangle_curved_p2(
        sv10,
        st10,
        [("sphere", [0.0, 0.0, 0.0, r_sph, 1.0e-3])],
        winslow_iters=6,
        barrier_iters=15,
        min_det_ratio=0.05,
    )
    assert sph_rep["n_snapped_nodes"] == 3
    assert sph_rep["n_invalid_after_untangle"] == 0
    assert sph_rep["min_det_after"] > 0.0


def test_curved_snap_coax_end_to_end_curved_p2_passive_em_solve() -> None:
    """Snapped curved P2 coax feeds directly into `curved_p2.rs` with strict passivity."""
    coax_mesh, coax_mats, coax_bcs = mesh_coax_ogrid(
        CoaxOGridSpec(
            r_inner_m=0.001,
            r_outer_m=0.0033,
            length_m=0.010,
            n_radial=2,
            n_theta_per_quad=2,
            n_z=3,
        )
    )
    v_snapped, t10_c, snap_rep = upgrade_and_snap_curved_mesh(
        coax_mesh,
        [
            ("cylinder_z", [0.0, 0.0, 0.001, 1.0e-4]),
            ("cylinder_z", [0.0, 0.0, 0.0033, 1.0e-4]),
        ],
        winslow_iters=10,
        barrier_iters=20,
        min_det_ratio=0.05,
    )
    assert snap_rep["n_invalid_after_untangle"] == 0
    assert snap_rep["min_det_after"] > 0.0

    coax_curved = dict(coax_mesh)
    coax_curved["p2_nodes"] = v_snapped
    coax_curved["p2_tets"] = t10_c
    sys3d = build_general_3d_fem_from_tagged_mesh(
        coax_curved, coax_mats, coax_bcs, curved_geometry=True
    )
    rec, _ = run_unified_frequency_sweep(
        method="direct_anchor", target=sys3d, freqs_hz=np.array([10.0e9], dtype=np.float64)
    )
    s_mat = rec.s_params.s_matrix[0]
    sigma_max = float(np.linalg.svd(s_mat, compute_uv=False)[0])
    recip_err = float(abs(s_mat[0, 1] - s_mat[1, 0]))
    assert sigma_max <= 1.0 + 1.0e-4
    assert abs(s_mat[0, 0]) < 1.0e-2
    assert abs(s_mat[1, 0]) > 0.99
    assert recip_err < 1.0e-12


def test_mixed_hcurl_all_four_elements_gold_parity_and_conformity_guard() -> None:
    """All 4 H(curl) elements (Tet/Hex/Prism/Pyramid) match FP64 gold to <= 1e-13 & catch T-junc."""
    cases = [
        (
            "tet",
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0012, 0.0001, 0.0],
                    [0.0002, 0.0011, 0.0001],
                    [0.0001, 0.0002, 0.0009],
                ],
                dtype=np.float64,
            ),
            local_tet_hcurl_gold_ref,
        ),
        (
            "hex",
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0010, 0.0001, 0.0],
                    [0.0011, 0.0012, 0.0001],
                    [0.0, 0.0010, 0.0],
                    [0.0001, 0.0, 0.0008],
                    [0.0012, 0.0001, 0.0009],
                    [0.0011, 0.0011, 0.0010],
                    [0.0, 0.0011, 0.00085],
                ],
                dtype=np.float64,
            ),
            local_hex_hcurl_gold_ref,
        ),
        (
            "prism",
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0011, 0.0001, 0.0],
                    [0.0002, 0.0012, 0.0],
                    [0.0001, 0.0, 0.0009],
                    [0.0012, 0.0001, 0.00095],
                    [0.0002, 0.0011, 0.00085],
                ],
                dtype=np.float64,
            ),
            local_prism_hcurl_gold_ref,
        ),
        (
            "pyramid",
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0010, 0.0, 0.0],
                    [0.0011, 0.0011, 0.0],
                    [0.0, 0.0010, 0.0],
                    [0.0004, 0.0005, 0.0009],
                ],
                dtype=np.float64,
            ),
            local_pyramid_hcurl_gold_ref,
        ),
    ]
    for kind, coords, gold_fn in cases:
        kr, mr = assemble_mixed_hcurl_local(kind, coords, use_rust=True)
        kg, mg = gold_fn(coords)
        ek = float(np.linalg.norm(kr - kg) / np.linalg.norm(kg))
        em = float(np.linalg.norm(mr - mg) / np.linalg.norm(mg))
        assert ek <= 1.0e-13, f"{kind} K_e rel err {ek}"
        assert em <= 1.0e-13, f"{kind} M_e rel err {em}"

    # Verify global complex-symmetric CSR assembly with lossy complex eps_r across all 4 types
    verts_nc = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 0.5, 2.0],
        ],
        dtype=np.float64,
    )
    # Conformal Hex + Pyramid sharing quad (4,5,6,7)
    hex_ok = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    pyr_ok = np.array([[4, 5, 6, 7, 8]], dtype=np.int64)
    qa_ok = audit_mixed_mesh_conformity(verts_nc, hexes=hex_ok, pyramids=pyr_ok)
    assert qa_ok["is_conformal"] is True
    assert qa_ok["n_hanging_nodes"] == 0
    asm_ok = assemble_mixed_hcurl_csr(
        verts_nc,
        hexes=hex_ok,
        pyramids=pyr_ok,
        hex_eps=np.array([3.5 - 0.1j], dtype=np.complex128),
        pyr_eps=np.array([1.2 - 0.05j], dtype=np.complex128),
    )
    assert asm_ok["symmetry_err"] <= 1.0e-14

    # Negative test: Hex directly touching 2 Tets on quad (4,5,6,7) WITHOUT a Pyramid -> must fail!
    tets_bad = np.array([[4, 5, 6, 8], [4, 6, 7, 8]], dtype=np.int64)
    qa_bad = audit_mixed_mesh_conformity(verts_nc, hexes=hex_ok, tets=tets_bad)
    assert qa_bad["n_quad_tri_mismatches"] == 1
    assert qa_bad["n_hanging_nodes"] >= 1
    assert qa_bad["is_conformal"] is False


def test_mixed_hcurl_17um_thin_copper_microstrip_vs_pure_tet_benchmark() -> None:
    """Mandatory 17 um thin-copper microstrip benchmark: Mixed beats Pure-Tet on DOFs, AR & cond."""
    bm = run_17um_microstrip_mixed_vs_tet_benchmark(freq_hz=5.0e9, nz=4)

    counts = bm["mixed_element_counts"]
    assert counts["hex"] > 0
    assert counts["prism"] > 0
    assert counts["pyramid"] > 0
    assert counts["tet"] > 0

    assert bm["mixed_conformity"]["is_conformal"] is True
    assert bm["mixed_conformity"]["n_inverted"] == 0
    assert bm["mixed_conformity"]["n_hanging_nodes"] == 0
    assert bm["mixed_conformity"]["n_nonmanifold_faces"] == 0
    assert bm["mixed_conformity"]["n_quad_tri_mismatches"] == 0
    assert bm["tet_conformity"]["is_conformal"] is True

    assert bm["mixed_free_dofs"] < bm["tet_free_dofs"]
    assert bm["dof_reduction_pct"] >= 30.0
    assert bm["mixed_max_aspect_ratio"] < bm["tet_max_aspect_ratio"]
    assert bm["mixed_cond_2"] < bm["tet_cond_2"]
    assert bm["cond_improvement_x"] >= 1.5
    assert bm["mixed_symmetry_err"] <= 1.0e-14
    assert bm["mixed_sigma_max"] <= 1.0 + 1.0e-4
    assert bm["tet_sigma_max"] <= 1.0 + 1.0e-4
    assert bm["mixed_reciprocity_err"] < 1.0e-10


def test_v260_version_alignment_and_w9_hygiene() -> None:
    """Verify Python/Rust >= 2.6 alignment, zero .vdot(, and zero Windows drive literals in W9."""
    from rfauto_helm.cli import _normalize_version_pep440

    parts = [int(p) for p in rfauto_helm.__version__.split(".")[:2]]
    assert tuple(parts) >= (2, 6)
    assert _normalize_version_pep440(str(_helm_core.core_version())) == _normalize_version_pep440(
        rfauto_helm.__version__
    )

    repo_root = Path(__file__).resolve().parents[1]
    w9_files = [
        repo_root / "crates" / "helm_core" / "src" / "aniso_remesh_3d.rs",
        repo_root / "crates" / "helm_core" / "src" / "curved_snap.rs",
        repo_root / "crates" / "helm_core" / "src" / "mixed_hcurl.rs",
        repo_root / "python" / "rfauto_helm" / "fem" / "aniso_remesh_3d.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "curved_snap.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "mixed_hcurl.py",
    ]
    drive_re = re.compile(r"[A-Za-z]:\\")
    for p in w9_files:
        txt = p.read_text(encoding="utf-8")
        assert ".vdot(" not in txt, f"Forbidden .vdot( found in {p.name}"
        assert drive_re.search(txt) is None, f"Windows drive literal found in {p.name}"
