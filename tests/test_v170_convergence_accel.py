"""v1.7.0 Pure-Math & Geometry Convergence Acceleration Verification Suite.

Covers the surviving Wave-1 deliverables (`ABS-013` pruned in v1.8.1 red-team pass):
1. `ABS-012`: `O(N^2)` half-gap + incident-circumradius Step-0 sizing (Rust `spade`);
2. `ABS-014`: `p=1 -> p=2` Cascadic Nested Refinement + Reciprocal DWR (zero extra LU on `A^T=A`,
   strict `bilin_dot`, Rust NVB refinement, CLI `solve-geom --cascadic-dwr`);
3. `ABS-010` + `ABS-005`: Cancellation-free affine `r x r` Gram exact full-order residual
   (`< 1e-11` vs direct SpMM), Loewner/passivity-breach anchor selection, fixed-topology
   `prefix_v_real` Krylov reuse, and fast pre-flight probe preventing stale-prefix slowdowns;
4. `ABS-004`: Zero-extra-solve reciprocal adjoint region sensitivity attribution ranking
   (exact sum consistency `< 1e-11`, 5-pt central FD `< 1e-6`, CLI + MCP wiring);
5. `ABS-008`: High-Q complex-frequency artificial damping homotopy strictly annealing to `alpha=0`
   with consistent damped adjoint and mandatory real-frequency Poynting signoff (`< 1e-4`);
6. `ABS-006` + `ABS-009`: 2.5D DRC + Rust ALE-CBF projection guard (`det_ratio >= 0.25`) and
   `±15 um` 3-corner etch Minimax verified on 3 fresh meshes (`corner_manifest.json`);
7. `solver_hints.json` anchor seeding + Iron-Law-9 wide-window FSI early-kill on `solve-board`
   and `run_unified_frequency_sweep("prism_krylov", ...)`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.error_estimator import run_cascadic_p1_to_p2_dwr
from rfauto_helm.fem.prism_board_solver import (
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_stripline_50ohm,
    evaluate_and_optimize_etch_corners,
    project_2p5d_drc_and_ale_cbf,
    run_board_case,
)
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import (
    audit_tet_mesh_quality,
    compute_voronoi_lfs_sizing,
    mesh_rect_waveguide_iris,
    triangulate_pslg_2d,
)
from rfauto_helm.io.layout_importers import write_gdsii_hierarchical
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.mcp_server import helm_solve_board
from rfauto_helm.solver.affine_rational_krylov import (
    AffineGramResidualCertifier,
    select_next_anchor_loewner_passivity,
)
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep


@pytest.mark.rust_ext
def test_abs012_voronoi_lfs_narrow_slit_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Narrow 0.10mm slit between two parallel coupled traces in a 10mm x 10mm box
    pts = np.array(
        [
            [0.0, 0.0],
            [0.010, 0.0],
            [0.010, 0.010],
            [0.0, 0.010],
            [0.00395, 0.002],
            [0.00495, 0.002],
            [0.00495, 0.008],
            [0.00395, 0.008],
            [0.00505, 0.002],
            [0.00605, 0.002],
            [0.00605, 0.008],
            [0.00505, 0.008],
        ],
        dtype=np.float64,
    )
    segs = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [8, 9],
            [9, 10],
            [10, 11],
            [11, 8],
        ],
        dtype=np.int64,
    )
    lfs = compute_voronoi_lfs_sizing(pts, segs, h_min=4.0e-5, h_max=2.5e-3)
    assert lfs["n_voronoi_medial_pts"] > 0
    assert lfs["lfs_per_vertex"][5] <= 1.2e-4
    assert lfs["lfs_per_vertex"][0] > 8.0 * lfs["lfs_per_vertex"][5]

    tri_lfs = triangulate_pslg_2d(
        pts, segs, min_angle_deg=22.0, max_area=3.0e-6, use_voronoi_lfs=True
    )
    assert "voronoi_lfs" in tri_lfs
    assert tri_lfs["min_tri_angle_deg"] >= 18.0

    uv = tri_lfs["uv_verts"]
    tris = tri_lfs["tris"]
    p0, p1, p2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )
    cens = (p0 + p1 + p2) / 3.0
    slit_mask = (
        (np.abs(cens[:, 0] - 0.005) < 2.0e-4) & (cens[:, 1] >= 0.002) & (cens[:, 1] <= 0.008)
    )
    far_mask = (cens[:, 0] < 0.0015) | (cens[:, 0] > 0.0085)
    assert bool(np.any(slit_mask)) and bool(np.any(far_mask))
    assert float(np.mean(areas[far_mask])) > 5.0 * float(np.mean(areas[slit_mask]))

    # 2. Board microstrip & CLI mesh-gen --use-voronoi-lfs
    mod_lfs = build_prism_microstrip_50ohm(use_snap_cdt=True, use_voronoi_lfs=True)
    assert mod_lfs.snap_meta.get("use_voronoi_lfs") is True
    assert "voronoi_lfs" in mod_lfs.snap_meta
    assert mod_lfs.snap_meta["min_angle_deg"] >= 20.0

    gds_path = tmp_path / "slit_layout.gds"
    write_gdsii_hierarchical(
        gds_path,
        {
            "TOP": {
                "boundaries": [
                    (1, [(0.0010, 0.0), (0.0020, 0.0), (0.0020, 0.0060), (0.0010, 0.0060)])
                ]
            }
        },
    )
    rc_mg = cli_main(["mesh-gen", "--layout-file", str(gds_path), "--use-voronoi-lfs", "--json"])
    assert rc_mg == 0
    mg_out = json.loads(capsys.readouterr().out)
    assert mg_out["ok"] is True
    assert mg_out["mesh_quality"]["n_inverted"] == 0
    assert mg_out["voronoi_lfs"] is not None
    assert mg_out["voronoi_lfs"]["min_lfs"] > 0.0

    # Non-layout archetype with --use-voronoi-lfs must NOT emit dummy 4-corner bbox theater!
    rc_box = cli_main(["mesh-gen", "--archetype", "coax_ogrid", "--use-voronoi-lfs", "--json"])
    assert rc_box == 0
    box_out = json.loads(capsys.readouterr().out)
    assert box_out["voronoi_lfs"] is None


@pytest.mark.rust_ext
def test_abs014_cascadic_p1_to_p2_reciprocal_dwr_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = RectWaveguideIrisSpec(
        name="wr90_iris_dwr",
        a_m=0.02286,
        b_m=0.01016,
        length_m=0.024,
        iris_positions_z_m=(0.012,),
        iris_gap_m=0.012,
        nx=4,
        ny=2,
        nz=4,
    )
    mesh_c, mats_c, bcs_c = mesh_rect_waveguide_iris(spec)
    freqs = np.linspace(8.5e9, 11.5e9, 7, dtype=np.float64)

    res = run_cascadic_p1_to_p2_dwr(
        mesh_c,
        mats_c,
        bcs_c,
        freqs,
        name="wr90_iris_dwr",
        dorfler_theta=0.35,
        max_marked_frac=0.25,
    )
    assert res.is_reciprocal_zero_extra_lu is True
    assert res.extra_adjoint_lu_count == 0
    assert res.n_dofs_p1 < res.n_dofs_p2_coarse
    assert res.dwr_marked_count > 0
    assert res.n_tets_refined > res.n_tets_coarse

    qa_ref = audit_tet_mesh_quality(res.mesh_refined, f_max_hz=11.5e9, max_eps_r=1.0)
    assert qa_ref["n_inverted"] == 0
    assert qa_ref["n_hanging_nodes"] == 0

    s_mat = res.receipt.s_params.s_matrix
    max_sv = float(np.max(np.linalg.svd(s_mat, compute_uv=False)))
    max_recip = float(np.max(np.abs(s_mat[:, 0, 1] - s_mat[:, 1, 0])))
    assert max_sv <= 1.0 + 1.0e-4
    assert max_recip <= 1.0e-7

    # CLI solve-geom --cascadic-dwr end-to-end
    spec_path = tmp_path / "wg_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "rect_waveguide_iris",
                "a_m": 0.02286,
                "b_m": 0.01016,
                "length_m": 0.024,
                "iris_positions_z_m": [0.012],
                "iris_gap_m": 0.012,
                "nx": 4,
                "ny": 2,
                "nz": 4,
            }
        ),
        encoding="utf-8",
    )
    out_s2p = tmp_path / "dwr_out.s2p"
    rc = cli_main(
        [
            "solve-geom",
            "--spec",
            str(spec_path),
            "--f-start",
            "8.5e9",
            "--f-stop",
            "11.5e9",
            "--n-freqs",
            "5",
            "--cascadic-dwr",
            "--out",
            str(out_s2p),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["cascadic_dwr"]["extra_adjoint_lu_count"] == 0
    assert payload["cascadic_dwr"]["n_tets_refined"] > payload["cascadic_dwr"]["n_tets_coarse"]
    assert out_s2p.is_file()


@pytest.mark.rust_ext
def test_abs010_gram_exact_residual_loewner_and_abs005_prefix_reuse() -> None:
    model, vel = build_prism_coupled_filter()
    freqs = np.linspace(0.0, 15.0e9, 31, dtype=np.float64)
    sw1 = model.sweep_affine_krylov(freqs, max_anchors=8, min_anchors=4)
    assert sw1.poynting_audit.passed is True
    assert sw1.gram_residual_max <= 1.0e-4

    # 1. Exact r x r Gram / QR residual vs full-order SpMM parity (< 1e-11!)
    cert = AffineGramResidualCertifier(
        model.affine_blocks,
        sw1.v_real,
        port_mode_vecs=model.port_mode_mat,
    )
    assert cert.gram_blocks.shape == (
        len(model.affine_blocks),
        len(model.affine_blocks),
        sw1.v_real.shape[1],
        sw1.v_real.shape[1],
    )
    max_gram_diff = 0.0
    for k in range(1, freqs.size, 3):
        f_k = float(freqs[k])
        c_vec, _ = model.eval_affine_coeffs(f_k)
        xh = sw1.x_hat_batch[k]
        res_gram = cert.eval_rel_residual(c_vec, xh, port_amps=model.port_amp_at(f_k))

        a_full, _ = model.assemble_at(f_k)
        b_full = model.port_rhs_at(f_k)
        x_full = sw1.v_real @ xh
        res_spmm = float(
            np.linalg.norm(b_full - a_full @ x_full) / max(float(np.linalg.norm(b_full)), 1.0e-30)
        )
        max_gram_diff = max(max_gram_diff, abs(res_gram - res_spmm))
    assert max_gram_diff < 1.0e-11, f"Gram residual vs SpMM diff too large: {max_gram_diff}"

    # 2. Synthetic passivity-breach prioritization in Loewner selector
    rf_idx = np.arange(1, 11, dtype=np.int64)
    f_syn = np.linspace(0.0, 10.0e9, 11, dtype=np.float64)
    s_syn = np.zeros((11, 2, 2), dtype=np.complex128)
    s_syn[:, 0, 1] = 0.9
    s_syn[:, 1, 0] = 0.9
    s_syn[6, 0, 1] = 1.08  # artificial passivity breach at index 6
    s_syn[6, 1, 0] = 1.08
    rel_syn = np.full(10, 5.0e-4, dtype=np.float64)
    rel_syn[2] = 9.0e-4  # higher residual at index 3, but index 6 breaches passivity!
    pick_idx, _, reason = select_next_anchor_loewner_passivity(
        f_syn, rf_idx, {1, 10}, s_syn, rel_syn, tol_residual=1.0e-4
    )
    assert pick_idx == 6
    assert reason == "passivity_breach"

    # 3. ABS-005 Fixed-topology prefix V_real reuse:
    #    (a) Material/dielectric update on fixed mesh (stripline eps_r 3.48 -> 3.55)
    st1 = build_prism_stripline_50ohm(eps_r=3.48)
    st2 = build_prism_stripline_50ohm(eps_r=3.55)
    sw_st1 = st1.sweep_affine_krylov(freqs, max_anchors=8, min_anchors=4)
    sw_st2 = st2.sweep_affine_krylov(
        freqs, max_anchors=8, min_anchors=4, prefix_v_real=sw_st1.v_real
    )
    assert sw_st2.poynting_audit.passed is True
    assert sw_st2.gram_residual_max <= 1.0e-4
    assert sw_st2.prefix_hit_rate >= 0.5
    assert sw_st2.n_factorizations < sw_st1.n_factorizations
    assert sw_st2.saved_factorizations > 0

    #    (b) Multi-step geometric morph trajectory p0 -> p1 (+10 um) -> p2 (+5 um line search):
    #        step p1 cleanly discards stale p0 prefix via pre-flight probe; then p2 reuses the
    #        explicit two-step archive [V(p0), V(p1)] for high hit rate and saved factorizations!
    model_p1 = model.build_deformed_copy(model.verts_2d_m + 10.0e-6 * vel, name_suffix="_p1")
    sw_p1 = model_p1.sweep_affine_krylov(
        freqs, max_anchors=8, min_anchors=4, prefix_v_real=sw1.v_real
    )
    assert sw_p1.poynting_audit.passed is True
    assert sw_p1.prefix_hit_rate == 0.0  # stale p0 prefix rejected by pre-flight probe!
    archive_v = np.hstack([sw1.v_real, sw_p1.v_real])
    model_p2 = model.build_deformed_copy(model.verts_2d_m + 5.0e-6 * vel, name_suffix="_p2")
    sw_p2 = model_p2.sweep_affine_krylov(
        freqs, max_anchors=8, min_anchors=4, prefix_v_real=archive_v
    )
    assert sw_p2.poynting_audit.passed is True
    assert sw_p2.gram_residual_max <= 1.0e-4
    assert sw_p2.has_dc_anchor is True
    assert sw_p2.dc_topology is not None
    assert sw_p2.prefix_hit_rate >= 0.65
    assert sw_p2.n_factorizations < sw1.n_factorizations
    assert sw_p2.saved_factorizations >= 2

    #    (c) High-Dk shifted silicon coupled filter (eps_r 11.9 -> 12.05, 41 freqs):
    #        stale prefix MUST be discarded by fast pre-flight probe without a 2x slowdown!
    freqs_si = np.linspace(0.0, 20.0e9, 41, dtype=np.float64)
    si0, _ = build_prism_coupled_filter(eps_r=11.9)
    si1, _ = build_prism_coupled_filter(eps_r=12.05)
    sw_si0 = si0.sweep_affine_krylov(freqs_si, max_anchors=8, min_anchors=4)
    t_c0 = time.perf_counter()
    sw_si_cold = si1.sweep_affine_krylov(freqs_si, max_anchors=8, min_anchors=4)
    t_si_cold = (time.perf_counter() - t_c0) * 1.0e3
    t_w0 = time.perf_counter()
    sw_si_warm = si1.sweep_affine_krylov(
        freqs_si, max_anchors=8, min_anchors=4, prefix_v_real=sw_si0.v_real
    )
    t_si_warm = (time.perf_counter() - t_w0) * 1.0e3
    assert sw_si_cold.poynting_audit.passed is True
    assert sw_si_warm.poynting_audit.passed is True
    assert sw_si_warm.has_dc_anchor is True
    assert sw_si_warm.dc_topology is not None
    assert sw_si_warm.prefix_hit_rate == 0.0
    assert t_si_warm < 1.5 * max(t_si_cold, 1.0), (
        f"Stale prefix caused slowdown: warm={t_si_warm:.1f}ms vs cold={t_si_cold:.1f}ms"
    )

    # Verify accuracy of prefix-reused sweep against fresh direct Ruiz solve at mid frequency
    f_chk = float(freqs[freqs.size // 2])
    ref_direct = model_p2.solve_direct_ruiz(f_chk, precision="c64_direct")
    err_s = float(np.linalg.norm(sw_p2.s_matrices[freqs.size // 2] - ref_direct["s"]))
    assert err_s < 1.0e-4


@pytest.mark.rust_ext
def test_abs004_zero_extra_solve_sensitivity_attribution_and_fd(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, vel = build_prism_coupled_filter()
    f_eval = 10.0e9
    direct = model.solve_direct_ruiz(f_eval, precision="c64_direct")
    attr = model.compute_sensitivity_attribution(f_eval, direct["x"], vel, top_k=12)

    assert attr["method"] == "reciprocal adjoint region sensitivity attribution ranking"
    assert attr["n_extra_solves"] == 0
    assert attr["sum_consistency_err"] < 1.0e-11
    assert len(attr["ranked_regions"]) >= 2
    assert len(attr["layer_attributions"]) >= 2
    # Check strictly non-increasing ranking order
    norms = [r["frobenius_norm"] for r in attr["ranked_regions"]]
    assert norms == sorted(norms, reverse=True)

    # 5-point central finite difference parity against full solves (< 1e-6!)
    h = 2.0e-6
    s_m2 = model.build_deformed_copy(model.verts_2d_m - 2.0 * h * vel).solve_direct_ruiz(
        f_eval, precision="c64_direct"
    )["s"]
    s_m1 = model.build_deformed_copy(model.verts_2d_m - h * vel).solve_direct_ruiz(
        f_eval, precision="c64_direct"
    )["s"]
    s_p1 = model.build_deformed_copy(model.verts_2d_m + h * vel).solve_direct_ruiz(
        f_eval, precision="c64_direct"
    )["s"]
    s_p2 = model.build_deformed_copy(model.verts_2d_m + 2.0 * h * vel).solve_direct_ruiz(
        f_eval, precision="c64_direct"
    )["s"]
    ds_fd5 = (-s_p2 + 8.0 * s_p1 - 8.0 * s_m1 + s_m2) / (12.0 * h)
    ds_adj = np.asarray(attr["dS_dp_total_re"], dtype=np.float64) + 1j * np.asarray(
        attr["dS_dp_total_im"], dtype=np.float64
    )
    rel_err = float(np.linalg.norm(ds_adj - ds_fd5) / max(float(np.linalg.norm(ds_fd5)), 1.0e-30))
    assert rel_err < 1.0e-6, f"Adjoint vs 5-pt FD mismatch: {rel_err}"

    # CLI --sensitivity-map & MCP helm_solve_board wiring
    sens_json = tmp_path / "sens_map.json"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--f-start",
            "2e9",
            "--f-stop",
            "12e9",
            "--n-freqs",
            "11",
            "--sensitivity-map",
            str(sens_json),
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert sens_json.is_file()
    saved_sens = json.loads(sens_json.read_text(encoding="utf-8"))
    assert saved_sens["n_extra_solves"] == 0
    assert saved_sens["sum_consistency_err"] < 1.0e-11

    mcp_out = helm_solve_board(
        case="coupled_filter",
        f_start_hz=2.0e9,
        f_stop_hz=12.0e9,
        n_freqs=11,
        compute_sensitivity_map=True,
    )
    assert mcp_out["ok"] is True
    assert mcp_out["sensitivity_map"]["n_extra_solves"] == 0
    assert len(mcp_out["sensitivity_map"]["top_regions"]) >= 1


@pytest.mark.rust_ext
def test_abs008_homotopy_damping_and_abs006_drc_guard(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model, vel = build_prism_coupled_filter()

    # 1. ABS-006: Oversized illegal step that would invert elements & collapse coupling gap!
    illegal_disp = -10.0 * 0.0005 * vel  # tries to shrink 0.5mm gap by 5mm!
    proj = project_2p5d_drc_and_ale_cbf(
        model.verts_2d_m,
        model.tris,
        illegal_disp,
        coupling_gap_m=0.0005,
        coupling_gap_rate=-1.0,
        min_space_m=1.0e-4,
        min_det_ratio=0.25,
    )
    assert proj["step_scale_total"] < 1.0
    assert proj["drc_legal"] is True
    assert proj["n_inverted"] == 0
    assert proj["min_det_ratio"] >= 0.25 - 1.0e-9

    # 2. ABS-008: Homotopy complex-frequency damping strictly annealing to alpha = 0.0
    freqs = np.linspace(4.0e9, 14.0e9, 15, dtype=np.float64)
    hom = model.optimize_with_homotopy_damping(
        freqs,
        vel,
        homotopy_alpha_schedule=(1.5e9, 0.5e9, 0.0),
        coupling_gap_m=0.0005,
        max_anchors=6,
    )
    assert hom["final_alpha_rad_s"] == 0.0
    assert hom["final_real_freq_poynting_passed"] is True
    assert hom["final_poynting_residual"] < 1.0e-4
    assert hom["drc_all_legal"] is True
    assert hom["min_det_ratio"] >= 0.25 - 1.0e-9
    assert len(hom["stages"]) == 3
    assert any(bool(s["accepted"]) for s in hom["stages"])
    assert hom["final_objective_s11_l2"] < hom["initial_objective_s11_l2"]

    # CLI --optimize --homotopy-alpha wiring
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--f-start",
            "4e9",
            "--f-stop",
            "14e9",
            "--n-freqs",
            "11",
            "--optimize",
            "--homotopy-alpha",
            "1.5e9",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["homotopy_optimization"]["final_alpha_rad_s"] == 0.0
    assert out["homotopy_optimization"]["final_real_freq_poynting_passed"] is True


@pytest.mark.rust_ext
def test_abs009_etch_corners_minimax_and_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    freqs = np.linspace(2.0e9, 12.0e9, 11, dtype=np.float64)
    etch_dir = tmp_path / "etch_corners_api"
    res = evaluate_and_optimize_etch_corners(
        "coupled_filter",
        freqs,
        delta_um=15.0,
        out_dir=etch_dir,
        optimize_steps=2,
        max_anchors=5,
    )
    assert res["independent_meshes_verified"] == 3
    assert res["all_corners_poynting_passed"] is True
    assert any(bool(h.get("accepted")) for h in res["history"][1:])
    assert res["final_worst_corner_s11"] < res["baseline_worst_corner_s11"]
    assert (etch_dir / "corner_manifest.json").is_file()
    assert (etch_dir / "nominal.s2p").is_file()
    assert (etch_dir / "corner_minus.s2p").is_file()
    assert (etch_dir / "corner_plus.s2p").is_file()

    manifest = json.loads((etch_dir / "corner_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["nominal_path"] == "nominal.s2p"
    assert len(manifest["corners"]) == 2
    sp_nom = read_touchstone(etch_dir / "nominal.s2p")
    assert sp_nom.s_matrix.shape == (11, 2, 2)

    # CLI --etch-corners-um wiring
    cli_etch_dir = tmp_path / "etch_corners_cli"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--f-start",
            "2e9",
            "--f-stop",
            "12e9",
            "--n-freqs",
            "9",
            "--etch-corners-um",
            "15",
            "--etch-out-dir",
            str(cli_etch_dir),
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["etch_corners"]["independent_meshes_verified"] == 3
    assert (cli_etch_dir / "corner_manifest.json").is_file()


@pytest.mark.rust_ext
def test_solver_hints_and_wide_window_fsi_on_solve_board_and_unified_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hints_path = tmp_path / "solver_hints.json"
    hints_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed_anchors_hz": [5.0e9, 10.0e9],
                "suggested_tol_rel": 1.0e-4,
            }
        ),
        encoding="utf-8",
    )
    # Permissive wide-window passband mask (should NOT prune stripline_50ohm through-line!)
    mask_pass = tmp_path / "mask_pass.json"
    mask_pass.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "fsi_window_hz": 2.0e9,
                "bands": [
                    {
                        "id": "thru_s21",
                        "f_min_hz": 4.0e9,
                        "f_max_hz": 8.0e9,
                        "port_out": 2,
                        "port_in": 1,
                        "op": ">=",
                        "limit_db": -3.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Impossible mask (S21 >= +5 dB on passive line -> must flag should_prune=True!)
    mask_fail = tmp_path / "mask_fail.json"
    mask_fail.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "fsi_window_hz": 2.0e9,
                "bands": [
                    {
                        "id": "impossible_gain",
                        "f_min_hz": 4.0e9,
                        "f_max_hz": 8.0e9,
                        "port_out": 2,
                        "port_in": 1,
                        "op": ">=",
                        "limit_db": 5.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "solve-board",
            "--case",
            "stripline_50ohm",
            "--f-start",
            "0",
            "--f-stop",
            "12e9",
            "--n-freqs",
            "13",
            "--solver-hints",
            str(hints_path),
            "--contract-mask",
            str(mask_pass),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["fsi_early_kill"]["should_prune"] is False
    assert out["fsi_early_kill"]["shift_invariant"] is True
    assert "electrostatic_prior" not in out

    # Unified sweep dispatch with solver_hints + failing contract_mask
    mod = build_prism_stripline_50ohm()
    freqs = np.linspace(0.0, 12.0e9, 13, dtype=np.float64)
    rec, _acc = run_unified_frequency_sweep(
        "prism_krylov",
        freqs,
        mod,
        solver_hints=str(hints_path),
        contract_mask=str(mask_fail),
    )
    assert rec.convergence["fsi_early_kill"]["should_prune"] is True
    assert 5.0e9 in rec.convergence["anchor_freqs_hz"]
    assert 10.0e9 in rec.convergence["anchor_freqs_hz"]

    # Direct run_board_case check
    res_dir = run_board_case(
        "stripline_50ohm",
        freqs,
        solver_hints=hints_path,
        contract_mask=mask_pass,
    )
    assert res_dir["fsi_early_kill"]["should_prune"] is False
    assert res_dir["sweep"].gram_residual_max <= 1.0e-4
