"""Regression tests for v2.7.0: IO-01 non-ASCII paths, EM-01 slab rank-truncated RB & honest
SweepAccounting timing, EM-01/EM-02 external .msh multi-port & DC fixes, and CLI/config hardening.

All data is 100% synthetic and anonymous.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.cli import _build_cli_spec_schemas, main
from rfauto_helm.config import GateConfig, SolverConfig, SweepAccounting, coerce_bool
from rfauto_helm.fem.mesh_solver_3d import _fit_port_dispersion_from_assembly
from rfauto_helm.fem.rf_mesher import audit_external_mesh_and_ports, mesh_coax_ogrid
from rfauto_helm.fem.smd_schur_cascade import (
    load_vendor_snp_interpolated,
    terminate_lumped_ports,
)
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    _select_ground_and_signal_islands,
    _solve_port_at_freq,
    compute_port_modal_impedance,
)
from rfauto_helm.io.neutral_contract import (
    read_matrix_market,
    read_sparse_hdf5,
    write_matrix_market,
    write_sparse_hdf5,
    write_touchstone,
)
from rfauto_helm.solver.piecewise_hb import load_em_network_from_touchstone, run_hb_case
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis, _IncrementalQRBasis
from rfauto_helm.solver.sweep_engine import run_frequency_sweep
from rfauto_helm.spi import SParamData


def test_v270_version_sync() -> None:
    assert __version__ == "2.16.1"


def test_io01_chinese_path_mtx_hdf5_and_bom_msh(tmp_path: Path) -> None:
    cdir = tmp_path / "测试路径_射频网格" / "子目录_算例"
    cdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(270)
    A = sparse.random(12, 12, density=0.35, format="csr", random_state=rng)
    A = A + 1j * sparse.random(12, 12, density=0.25, format="csr", random_state=rng)
    A = (A + A.T).tocsr()
    rhs = np.asfortranarray(
        rng.standard_normal((12, 2)) + 1j * rng.standard_normal((12, 2))
    )

    mtx_p = write_matrix_market(cdir / "矩阵_测试.mtx", A)
    A_rd = read_matrix_market(mtx_p)
    np.testing.assert_allclose(A_rd.toarray(), A.toarray(), rtol=1e-13, atol=1e-13)

    h5py = pytest.importorskip("h5py")
    assert h5py is not None
    h5_p = write_sparse_hdf5(cdir / "稀疏矩阵_测试.h5", A, rhs, metadata={"case": "synth"})
    A_h5, rhs_h5 = read_sparse_hdf5(h5_p)
    np.testing.assert_allclose(A_h5.toarray(), A.toarray(), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rhs_h5, rhs, rtol=1e-13, atol=1e-13)

    # UTF-8 BOM-prefixed Gmsh v4.1 ASCII .msh parsing via Rust core
    from rfauto_helm import _helm_core

    msh_txt = (
        "\ufeff"
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$PhysicalNames\n2\n2 10 \"pec\"\n3 1 \"air\"\n$EndPhysicalNames\n"
        "$Entities\n0 0 1 1\n"
        "10 0 0 0 1 1 1 1 10 0\n"
        "1 0 0 0 1 1 1 1 1 0\n"
        "$EndEntities\n"
        "$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n"
        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n"
        "$Elements\n2 2 1 2\n"
        "2 10 2 1\n1 1 2 3\n"
        "3 1 4 1\n2 1 2 3 4\n$EndElements\n"
    )
    msh_p = cdir / "带BOM网格.msh"
    msh_p.write_bytes(msh_txt.encode("utf-8"))
    parsed = _helm_core.read_gmsh_v41_tagged_mesh(str(msh_p))
    assert parsed["vertices"].shape == (4, 3)
    assert parsed["tets"].shape == (1, 4)
    assert int(parsed["tet_tags"][0]) == 1


def test_em01_slab_rb_rank_truncation_and_honest_accounting() -> None:
    # Verify exact rank truncation drops duplicate columns in slab QR basis
    rng = np.random.default_rng(7)
    n_dof = 300
    qr = _IncrementalQRBasis(n_dof, 2, max_r=32, slab_cols=16)
    u0 = rng.standard_normal((n_dof, 3)) + 1j * rng.standard_normal((n_dof, 3))
    # Deliberately inject exact linear duplicates
    u_dup = np.hstack([u0, 2.5 * u0[:, :2]])
    qr.append_block([u_dup, -0.5 * u_dup])
    assert qr.s == 3  # 10 raw columns -> exactly rank 3!
    Q = qr.get_Q()
    np.testing.assert_allclose(Q.conj().T @ Q, np.eye(3), atol=1e-13)

    # Synthetic semi-affine complex-symmetric cavity with real-valued CSR K, M
    n = 80
    diag_k = np.full(n, 2.0, dtype=np.float64)
    off_k = np.full(n - 1, -1.0, dtype=np.float64)
    K = sparse.diags([off_k, diag_k, off_k], [-1, 0, 1], format="csr")
    M = sparse.eye(n, format="csr", dtype=np.float64)
    D = sparse.diags(np.linspace(0.05, 0.25, n), 0, format="csr", dtype=np.float64)
    comps = [K, M, D]

    def coeff_fn(f_hz: float) -> list[complex]:
        w = 2.0 * math.pi * f_hz * 1e-9
        return [1.0 + 0.0j, complex(-(0.02 * w) ** 2, 0.0), complex(0.0, 0.015 * w)]

    def assemble(f_hz: float) -> sparse.csr_matrix:
        c = coeff_fn(f_hz)
        return (c[0] * K + c[1] * M + c[2] * D).tocsr()

    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    freqs = np.linspace(1.0e9, 4.0e9, 41)

    rb = SemiAffineReducedBasis(comps, is_complex_symmetric=True, max_basis=32)
    rb.seed_excitation_basis(B)
    for fi in (0, 20, 40):
        A_f = assemble(float(freqs[fi]))
        X_f = sparse.linalg.spsolve(A_f.tocsc(), B)
        rb.add_snapshots(np.asarray(X_f))
    c_mat = np.asarray([coeff_fn(float(f)) for f in freqs], dtype=np.complex128)
    # Prime RHS cache, then add more snapshots to exercise incremental RHS cache update!
    pred_init = rb.predict_roussopoulos_r2_batch(c_mat, B)
    assert pred_init is not None
    for fi in (10, 30):
        A_f = assemble(float(freqs[fi]))
        X_f = sparse.linalg.spsolve(A_f.tocsc(), B)
        rb.add_snapshots(np.asarray(X_f))
    pred_out = rb.predict_roussopoulos_r2_batch(c_mat, B)
    assert pred_out is not None
    S_pred, rel_b, var_b, valid_b = pred_out
    assert bool(np.all(valid_b))
    S_ref = np.empty_like(S_pred)
    for fi, f_hz in enumerate(freqs):
        A_f = assemble(float(f_hz))
        X_ref = sparse.linalg.spsolve(A_f.tocsc(), B)
        S_ref[fi] = B.T @ X_ref
    # Verify exact anchor interpolation (< -240 dB) and incremental RHS cache consistency
    for ai in (0, 10, 20, 30, 40):
        assert float(np.max(np.abs(S_pred[ai] - S_ref[ai]))) < 1e-12
        assert float(rel_b[ai]) < 1e-12
    rb._invalidate_rhs_caches()
    pred_fresh = rb.predict_roussopoulos_r2_batch(c_mat, B)
    assert pred_fresh is not None
    np.testing.assert_allclose(S_pred, pred_fresh[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rel_b, pred_fresh[1], rtol=1e-11, atol=1e-12)

    # Full sweep with SweepAccounting new fields populated honestly
    cfg = SolverConfig(
        backend="scipy",
        hermite_order=1,
        outer_tol=1e-11,
        gate=GateConfig(tau_abs=1e-6, tau_res=5e-3),
    )
    rec, acc = run_frequency_sweep(
        freqs,
        assemble,
        B,
        config=cfg,
        semi_affine_components=comps,
        coeff_fn=coeff_fn,
    )
    assert isinstance(acc, SweepAccounting)
    d_acc = acc.to_dict()
    for field_name in (
        "t_template_setup_s",
        "t_anchor_solve_s",
        "t_hermite_s",
        "t_rb_update_s",
        "t_pole_scan_s",
        "t_postprocess_s",
    ):
        assert field_name in d_acc
        assert float(d_acc[field_name]) >= 0.0
    assert d_acc["t_template_setup_s"] > 0.0
    assert d_acc["t_anchor_solve_s"] > 0.0
    e_sweep = float(np.max(np.abs(rec.s_params.s_matrix - S_ref)))
    assert e_sweep < 1e-5  # < -100 dB!


def test_em01_dc_port_dispersion_and_coax_polarity_and_island_selection() -> None:
    from rfauto_helm.fem.rf_geometry import CoaxOGridSpec

    spec = CoaxOGridSpec(
        r_inner_m=0.00065,
        r_outer_m=0.00215,
        length_m=0.006,
        eps_r=2.2,
        n_radial=2,
        n_theta_per_quad=4,
        n_z=3,
    )
    mesh, mats, bcs = mesh_coax_ogrid(spec)
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    p1_tris = tris[tri_tags == 11]

    pec_edges: set[tuple[int, int]] = set()
    for r in tris[np.isin(tri_tags, [10, 13])]:
        for u, v in ((int(r[0]), int(r[1])), (int(r[1]), int(r[2])), (int(r[2]), int(r[0]))):
            pec_edges.add((u, v) if u < v else (v, u))

    # Build inhomogeneous dielectric perturbation to trigger multi-point dispersion fit
    tri_eps = np.full(p1_tris.shape[0], 2.2, dtype=np.complex128)
    tri_eps[: max(1, p1_tris.shape[0] // 4)] = 3.0
    asm = _build_port_2d_assembly(verts, p1_tris, tri_eps_r=tri_eps, pec_edge_set_global=pec_edges)

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always", RuntimeWarning)
        modes, _ = _solve_port_at_freq(asm, 5.0e9, n_modes=1, align_dir=None)
        disp = _fit_port_dispersion_from_assembly(
            asm,
            modes,
            5.0e9,
            None,
            (0.0, 10.0e9),  # Includes 0.0 Hz DC!
            use_fast_sparse=False,
        )
    bad_warns = [
        str(w.message) for w in w_list if "invalid value encountered in divide" in str(w.message)
    ]
    assert not bad_warns
    assert len(disp) == 1
    assert np.isfinite(np.real(disp[0].eval_eps_eff(0.0)))
    assert float(np.real(disp[0].eval_eps_eff(0.0))) > 1.0

    # Topological ground vs signal island selection & polarity consistency under arbitrary offset
    verts_off = verts + np.array([0.012, -0.007, 0.003])
    asm_off = _build_port_2d_assembly(
        verts_off, p1_tris, tri_eps_r=np.full(p1_tris.shape[0], 2.2), pec_edge_set_global=pec_edges
    )
    modes_off, _ = _solve_port_at_freq(asm_off, 5.0e9, n_modes=1, align_dir=None)
    assert len(modes_off) == 1
    zinfo = compute_port_modal_impedance(asm_off, modes_off[0][0])
    assert zinfo.n_conductor_islands == 2
    assert zinfo.z_pi_ohm is not None and zinfo.z_pv_ohm is not None and zinfo.z_vi_ohm is not None
    assert zinfo.z_consistency_rel is not None and math.isfinite(zinfo.z_consistency_rel)

    # Ensure outer rim island is picked as ground regardless of vertex count
    from rfauto_helm.fem.waveport_2d_fem import _find_pec_conductor_islands

    islands = _find_pec_conductor_islands(asm_off)
    gnd, sig = _select_ground_and_signal_islands(asm_off, islands)
    cen_uv = asm_off.uv.mean(axis=0)
    r_gnd = float(np.mean(np.linalg.norm(asm_off.uv[sorted(gnd)] - cen_uv, axis=1)))
    r_sig = float(np.mean(np.linalg.norm(asm_off.uv[sorted(sig)] - cen_uv, axis=1)))
    assert r_gnd > r_sig

    # Verify audit_external_mesh_and_ports flags untagged exterior faces
    audit_ok = audit_external_mesh_and_ports(mesh, mats, bcs, f_max_hz=10.0e9)
    assert audit_ok["n_untagged_exterior_faces"] == 0
    assert len(audit_ok["ports"]) == 2
    mesh_missing = dict(mesh)
    keep_t = tri_tags != 10
    mesh_missing["tris"] = tris[keep_t]
    mesh_missing["tri_tags"] = tri_tags[keep_t]
    audit_warn = audit_external_mesh_and_ports(mesh_missing, mats, bcs, f_max_hz=10.0e9)
    assert audit_warn["n_untagged_exterior_faces"] > 0
    assert any("PMC" in msg for msg in audit_warn["warnings"])


def test_em02_terminate_lumped_ports_analytical_parity() -> None:
    # Ideal 3-port matched power divider / symmetric star junction where port 2 is terminated
    freqs = np.array([1.0e9, 2.0e9, 5.0e9], dtype=np.float64)
    # Ideal 3-port parallel tee: Y = 0 between p0-p1-p2 ideal node -> S_ii=-1/3, S_ij=2/3
    s_tee = np.full((3, 3), 2.0 / 3.0, dtype=np.complex128)
    np.fill_diagonal(s_tee, -1.0 / 3.0)
    s_batch = np.broadcast_to(s_tee, (freqs.size, 3, 3)).copy()
    sp3 = SParamData(
        freqs_hz=freqs,
        s_matrix=s_batch,
        port_z=np.array([50.0, 50.0, 50.0]),
        source="synth_tee",
    )

    # Terminate port 2 with open -> ideal 2-port thru (S11=0, S21=1)
    sp_open = terminate_lumped_ports(sp3, {2: "open"})
    assert sp_open.s_matrix.shape == (3, 2, 2)
    np.testing.assert_allclose(sp_open.s_matrix[:, 0, 0], 0.0, atol=1e-13)
    np.testing.assert_allclose(sp_open.s_matrix[:, 1, 0], 1.0, atol=1e-13)

    # Terminate port 2 with short -> S11=-1, S21=0
    sp_short = terminate_lumped_ports(sp3, {2: "short"})
    np.testing.assert_allclose(sp_short.s_matrix[:, 0, 0], -1.0, atol=1e-13)
    np.testing.assert_allclose(sp_short.s_matrix[:, 1, 0], 0.0, atol=1e-13)

    # Terminate port 2 with shunt 50 Ohm R -> S11 = -1/3, S21 = 2/3
    sp_r = terminate_lumped_ports(sp3, {2: {"kind": "r", "r_ohm": 50.0}})
    np.testing.assert_allclose(sp_r.s_matrix[:, 0, 0], -1.0 / 3.0, atol=1e-13)
    np.testing.assert_allclose(sp_r.s_matrix[:, 1, 0], 2.0 / 3.0, atol=1e-13)

    # Terminate port 2 with parallel RLC and verify against exact analytical Y_load formula
    r_v, l_v, c_v = 100.0, 2.0e-9, 1.0e-12
    sp_prlc = terminate_lumped_ports(
        sp3, {2: {"kind": "parallel_rlc", "r_ohm": r_v, "l_h": l_v, "c_f": c_v}}
    )
    w = 2.0 * math.pi * freqs
    y_l = (1.0 / r_v) + 1j * w * c_v + 1.0 / (1j * w * l_v)
    y0 = 1.0 / 50.0
    s11_exp = -y_l / (2.0 * y0 + y_l)
    s21_exp = (2.0 * y0) / (2.0 * y0 + y_l)
    np.testing.assert_allclose(sp_prlc.s_matrix[:, 0, 0], s11_exp, atol=1e-13)
    np.testing.assert_allclose(sp_prlc.s_matrix[:, 1, 0], s21_exp, atol=1e-13)


def test_hf_extrapolation_coerce_bool_and_cli_json_hygiene(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. hf_extrapolated warning & monotonic check
    f_src = np.array([1.0e9, 2.0e9, 3.0e9], dtype=np.float64)
    s_src = np.zeros((3, 2, 2), dtype=np.complex128)
    s_src[:, 0, 1] = 0.9
    s_src[:, 1, 0] = 0.9
    ts_p = write_touchstone(
        tmp_path / "bandlimited.s2p",
        SParamData(
            freqs_hz=f_src,
            s_matrix=s_src,
            port_z=np.array([50.0, 50.0]),
            source="synth_bandlimited",
        ),
    )
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always", RuntimeWarning)
        load_vendor_snp_interpolated(ts_p, np.array([1.5e9, 5.0e9]))
    assert any("hf_extrapolated=True" in str(w.message) for w in w_list)

    with warnings.catch_warnings(record=True) as w_hb:
        warnings.simplefilter("always", RuntimeWarning)
        load_em_network_from_touchstone(ts_p, np.array([0.0, 2.0e9, 6.0e9]))
    assert any("hf_extrapolated=True" in str(w.message) for w in w_hb)

    hb_out = run_hb_case(
        "diode_mixer_match",
        f0_hz=2.0e9,
        n_harmonics=2,
        pin_dbm=0.0,
        em_s_params=(f_src, s_src),
        compute_adjoint=False,
    )
    assert hb_out["em_snp_hf_extrapolated"] is True

    # 2. coerce_bool & SolverConfig validation
    assert coerce_bool("false", field="flag") is False
    assert coerce_bool("true", field="flag") is True
    assert coerce_bool(0, field="flag") is False
    assert coerce_bool(1, field="flag") is True
    with pytest.raises(ValueError):
        coerce_bool("maybe", field="flag")
    with pytest.raises(ValueError):
        SolverConfig(outer_tol=0.0)
    with pytest.raises(ValueError):
        SolverConfig(max_reduced_basis=1)
    with pytest.raises(ValueError):
        SolverConfig(max_anchors=0)
    with pytest.raises(ValueError):
        SolverConfig(backend="bogus_backend")  # type: ignore[arg-type]

    # 3. CLI --help --json returns ok=True, exit_code=0
    rc_help = main(["--help", "--json"])
    assert rc_help == 0
    help_payload = json.loads(capsys.readouterr().out)
    assert help_payload["ok"] is True
    assert help_payload["exit_code"] == 0
    assert help_payload["engine_version"] == "2.16.1"

    # 4. schema --target mesh & arbitrary-N layout_ir schema
    rc_sch = main(["schema", "--target", "mesh"])
    assert rc_sch == 0
    sch_payload = json.loads(capsys.readouterr().out)
    assert sch_payload["target"] == "mesh"
    assert "lumped_rlc" in sch_payload["json_schema"]["properties"]
    all_schemas = _build_cli_spec_schemas()
    layout_ir_def = all_schemas["geom"]["json_schema"]["$defs"]["layout_ir"]["properties"]
    assert "maxItems" not in layout_ir_def["ports"]
    assert "lumped_elements" in layout_ir_def
    assert "backdrill_vias" not in layout_ir_def
    assert "backdrill_y_bot_m" in layout_ir_def["vias"]["items"]["properties"]
    assert "dielectric_cutouts" in layout_ir_def

    # 5. solve-mesh rejects port id < 1
    msh_p = tmp_path / "min.msh"
    msh_p.write_text(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$PhysicalNames\n2\n2 10 \"pec\"\n3 1 \"air\"\n$EndPhysicalNames\n"
        "$Entities\n0 0 1 1\n10 0 0 0 1 1 1 1 10 0\n1 0 0 0 1 1 1 1 1 0\n$EndEntities\n"
        "$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n"
        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n"
        "$Elements\n2 2 1 2\n2 10 2 1\n1 1 2 3\n3 1 4 1\n2 1 2 3 4\n$EndElements\n",
        encoding="utf-8",
    )
    ports_bad = tmp_path / "ports_bad.json"
    ports_bad.write_text(
        json.dumps(
            {
                "materials": {"1": {"eps_r": 1.0}},
                "ports": [{"id": 0, "surface_tag": 10}],
            }
        ),
        encoding="utf-8",
    )
    rc_bad = main(
        [
            "solve-mesh",
            str(msh_p),
            "--ports",
            str(ports_bad),
            "--f-start",
            "1e9",
            "--f-stop",
            "2e9",
            "--n-freqs",
            "3",
            "--out",
            str(tmp_path / "out.s1p"),
            "--json",
        ]
    )
    assert rc_bad == 2
