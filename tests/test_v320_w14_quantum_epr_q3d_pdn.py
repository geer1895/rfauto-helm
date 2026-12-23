"""W14 (v3.2.0 / C-320-1): Cryogenic superconducting EPR/BBQ & 3D Q3D / PDN / IR-Drop."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.quantum.superconducting_epr import (
    E_CHARGE,
    H_PLANCK,
    HBAR,
    SUPERCONDUCTOR_MATERIALS,
    compute_interface_tls_epr,
    compute_kinetic_inductance_frequency_shift,
    compute_quantum_epr_bbq,
    eval_bcs_gap_j,
    eval_kinetic_inductance_sheet,
    eval_mattis_bardeen_surface_impedance,
)
from rfauto_helm.sipi.q3d_pdn import (
    EPS_0,
    assemble_q3d_potential_matrix_gold_ref,
    build_coupled_traces_geometry,
    build_parallel_plate_geometry,
    build_planar_plane_mesh_2d,
    evaluate_q3d_pdn_signoff,
    extract_q3d_rlcg,
    solve_planar_dc_ir_drop,
)
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_w14_mattis_bardeen_kinetic_inductance_and_passivity() -> None:
    for name, mat in SUPERCONDUCTOR_MATERIALS.items():
        delta0 = eval_bcs_gap_j(0.0, mat)
        assert abs(delta0 - mat.delta_0_j()) / mat.delta_0_j() < 1.0e-15

        # Exact T -> 0+ limit: L_k,sq(0) = hbar * R_sq / (pi * Delta_0) (< 1e-12)
        lk_exact = (HBAR * mat.r_sq_normal_ohm) / (math.pi * delta0)
        lk_zero = eval_kinetic_inductance_sheet(0.0, mat)
        lk_1mk = eval_kinetic_inductance_sheet(1.0e-3, mat)
        assert abs(lk_zero - lk_exact) / lk_exact < 1.0e-14
        assert abs(lk_1mk - lk_exact) / lk_exact < 1.0e-12

        # Strict monotonic increase as T approaches T_c from below
        temps = np.linspace(0.15 * mat.t_c_k, 0.95 * mat.t_c_k, 9)
        lks = [eval_kinetic_inductance_sheet(float(t), mat) for t in temps]
        for a, b in zip(lks, lks[1:], strict=False):
            assert b > a, f"L_k(T) must rise monotonically for {name}"

        # Strict passivity Re(Z_s) >= 0 across sub-gap, high-T, above-gap & normal states
        mb_cold = eval_mattis_bardeen_surface_impedance(5.0e9, 0.015, mat)
        mb_mid = eval_mattis_bardeen_surface_impedance(5.0e9, 0.7 * mat.t_c_k, mat)
        mb_norm = eval_mattis_bardeen_surface_impedance(5.0e9, 1.2 * mat.t_c_k, mat)
        mb_above_gap = eval_mattis_bardeen_surface_impedance(5.0 * delta0 / H_PLANCK, 0.015, mat)
        for res in (mb_cold, mb_mid, mb_norm, mb_above_gap):
            assert res.is_passive and res.r_s_ohm >= 0.0 and math.isfinite(res.x_s_ohm)
        assert mb_cold.is_superconducting and not mb_norm.is_superconducting
        assert mb_norm.r_s_ohm >= mat.r_sq_normal_ohm * 0.99

        # Kinetic inductance frequency shift is negative as temperature rises
        shift = compute_kinetic_inductance_frequency_shift(
            6.5e9, 0.65 * mat.t_c_k, mat, l_geom_sq_h=0.4e-9
        )
        assert 0.0 < shift["alpha_k"] < 1.0
        assert shift["f_t_hz"] < shift["f0_hz"]


def test_w14_three_interface_tls_epr_3d_fem_and_cpw() -> None:
    # Mode A: Analytical CPW boundary-continuity TLS EPR
    tls_cpw = compute_interface_tls_epr(5.0, w_um=10.0, s_um=6.0, eps_sub=11.45)
    for p in (tls_cpw.p_sub, tls_cpw.p_ms, tls_cpw.p_ma, tls_cpw.p_sa, tls_cpw.p_air):
        assert 0.0 <= p <= 1.0
    assert tls_cpw.sum_p <= 1.0 + 1.0e-12
    assert tls_cpw.p_ms > tls_cpw.p_ma > 0.0 and tls_cpw.p_sa > 0.0
    assert tls_cpw.q_tls > 1.0e4 and tls_cpw.t1_tls_us > 1.0

    # Mode B: Real 3D p=2 FEM field extraction -> 3-interface TLS EPR
    spec = RectWaveguideIrisSpec(a_m=22.86e-3, b_m=10.16e-3, length_m=14.0e-3, nx=4, ny=2, nz=4)
    mesh, _, _ = mesh_rect_waveguide_iris(spec, hilbert_order=False)
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    _, _, elem_dofs, elem_signs, n_dofs_full = extract_tet_p2_dofs(tets)

    f0 = 10.0e9
    sys_3d = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=9.8, tan_delta=1.0e-6)},
        {
            10: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        },
        mode_freq_hz=f0,
    )
    a_mat = sys_3d.assemble(f0).tocsc()
    x_sol = np.asarray(spla.spsolve(a_mat, sys_3d.B), dtype=np.complex128)
    sol_full = np.zeros(n_dofs_full, dtype=np.complex128)
    sol_full[sys_3d.free_dofs] = x_sol[: sys_3d.free_dofs.size, 0]

    tls_3d = compute_interface_tls_epr(
        10.0,
        vertices=verts,
        tets=tets,
        tet_tags=tet_tags,
        elem_dofs=elem_dofs,
        elem_signs=elem_signs,
        eps_r_by_tag={1: 9.8},
        sol_full=sol_full,
        tris=tris,
        tri_tags=tri_tags,
        substrate_tags=(1,),
        ms_tri_tags=(10,),
        ma_tri_tags=(11,),
        sa_tri_tags=(12,),
    )
    assert tls_3d.source == "3d_p2_fem_interface_tls"
    for p in (tls_3d.p_sub, tls_3d.p_ms, tls_3d.p_ma, tls_3d.p_sa, tls_3d.p_air):
        assert 0.0 <= p <= 1.0
    assert abs(tls_3d.sum_p - 1.0) < 1.0e-12
    assert tls_3d.p_ms > 0.0 and tls_3d.q_tls > 0.0 and tls_3d.t1_tls_us > 0.0


def test_w14_epr_bbq_transmon_exact_limit_and_rfpack_export(tmp_path: Path) -> None:
    # 1. Exact single-mode Transmon limit: p_qj = 1 => |alpha_q| = E_C / h (< 1e-12)
    c_sigma_f = 80.0e-15
    f_q_hz = 5.0e9
    l_j_h = 1.0 / ((2.0 * math.pi * f_q_hz) ** 2 * c_sigma_f)
    e_c_mhz = (E_CHARGE * E_CHARGE / (2.0 * H_PLANCK * c_sigma_f)) * 1.0e-6

    res_single = compute_quantum_epr_bbq(
        modes_ghz=[5.0],
        epr_matrix=[[1.0]],
        l_j_nh=l_j_h * 1.0e9,
        f_r_ghz=7.0,
        g_mhz=80.0,
        kappa_mhz=1.0,
    )
    alpha_err = abs(abs(res_single.anharmonicity_mhz[0]) - e_c_mhz) / e_c_mhz
    assert alpha_err < 1.0e-12, f"Single-mode Transmon |alpha| != E_C/h: rel_err={alpha_err}"
    assert abs(res_single.anharmonicity_mhz[0] + 2.0 * res_single.self_kerr_mhz[0]) < 1.0e-12

    # 2. Coupled 2-mode qubit + readout cavity with TLS & Foster sum-rule validation
    tls = compute_interface_tls_epr(5.0, w_um=10.0, s_um=6.0, eps_sub=11.45)
    res_2m = compute_quantum_epr_bbq(
        modes_ghz=[5.0, 7.0],
        epr_matrix=[[0.985], [0.015]],
        l_j_nh=l_j_h * 1.0e9,
        g_mhz=80.0,
        kappa_mhz=1.0,
        purcell_filter_factor=1.0,
        temperature_mk=15.0,
        superconductor="aluminum",
        tls_result=tls,
    )
    expected_purcell_us = (2000.0 / 80.0) ** 2 / (2.0 * math.pi * 1.0)
    assert abs(res_2m.purcell_t1_us - expected_purcell_us) / expected_purcell_us < 1.0e-12
    assert abs(res_2m.n_crit - 156.25) < 1.0e-12
    assert res_2m.chi_mhz < 0.0 and res_2m.chi_matrix_mhz[0][1] > 0.0

    # Foster sum rule violation (> 1) must raise cleanly
    with pytest.raises(ValueError, match="Foster"):
        compute_quantum_epr_bbq([5.0, 7.0], [[0.8], [0.4]], l_j_nh=10.0)

    # 3. Direct export into .rfpack.zip and SHA-256 verified reload
    payload = res_2m.to_quantum_epr_payload()
    for req_key in (
        "schema_version",
        "modes_ghz",
        "epr_matrix",
        "chi_mhz",
        "purcell_t1_us",
        "derived",
    ):
        assert req_key in payload
    assert payload["schema_version"] == "1.0" and payload["derived"] is True

    freqs = np.linspace(4.5e9, 7.5e9, 5)
    s_id = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_id[:, 1, 0] = s_id[:, 0, 1] = 0.99
    sp = SParamData(
        freqs_hz=freqs, s_matrix=s_id, port_z=np.array([50.0, 50.0]), source="w14_q_test"
    )
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm", version=rfauto_helm.__version__, engine="quantum_epr"
        ),
        ir_hash="w14_quantum_epr",
        s_params=sp,
        convergence={"accuracy_certificate": {"schema_version": "3.0"}},
    )
    pack_path = tmp_path / "transmon_readout_w14.rfpack.zip"
    export_rfpack(pack_path, rec, quantum_epr=payload)
    loaded = load_rfpack(pack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    q_load = loaded["files"]["quantum_epr"]
    assert q_load["derived"] is True
    assert abs(q_load["purcell_t1_us"] - expected_purcell_us) < 1.0e-9
    assert q_load["tls_epr_interfaces"]["p_ms"] > 0.0


def test_w14_q3d_rust_vs_fp64_gold_and_parallel_plate_coupled_traces() -> None:
    # 1. Parallel-plate capacitor: Rust rayon vs pure-NumPy FP64 gold (<= 1e-13)
    v_pp, t_pp, c_pp = build_parallel_plate_geometry(10.0e-3, 10.0e-3, 0.5e-3, nx=3, ny=3)
    p_gold = assemble_q3d_potential_matrix_gold_ref(v_pp, t_pp, eps_r=4.0)
    p_rust = np.asarray(
        _helm_core.assemble_q3d_potential_matrix_rs(v_pp, t_pp, 4.0, None), dtype=np.float64
    )
    rel_p = float(np.linalg.norm(p_rust - p_gold) / np.linalg.norm(p_gold))
    assert rel_p <= 1.0e-13, f"Q3D potential matrix Rust vs gold mismatch: {rel_p}"

    r_rust = extract_q3d_rlcg(v_pp, t_pp, c_pp, 2, eps_r=4.0, use_rust=True)
    r_gold = extract_q3d_rlcg(v_pp, t_pp, c_pp, 2, eps_r=4.0, use_rust=False)
    rel_c = float(
        np.linalg.norm(r_rust.c_matrix_f - r_gold.c_matrix_f) / np.linalg.norm(r_gold.c_matrix_f)
    )
    rel_l = float(
        np.linalg.norm(r_rust.l_matrix_h - r_gold.l_matrix_h) / np.linalg.norm(r_gold.l_matrix_h)
    )
    assert r_rust.backend == "rust_rayon"
    assert rel_c <= 1.0e-13 and rel_l <= 1.0e-13
    assert r_rust.c_is_spd and r_rust.l_is_spd and r_rust.max_sym_err <= 1.0e-22
    assert r_rust.c_matrix_f[0, 1] < 0.0

    # Parallel-plate ideal C = eps_0 * eps_r * A / d; fringing shrinks as W/d grows
    c_ideal_1 = EPS_0 * 4.0 * (10.0e-3 * 10.0e-3) / 0.5e-3
    ratio_1 = float(-r_rust.c_matrix_f[0, 1]) / c_ideal_1
    assert 0.90 < ratio_1 < 1.30

    v_wide, t_wide, c_wide = build_parallel_plate_geometry(20.0e-3, 20.0e-3, 0.25e-3, nx=4, ny=4)
    r_wide = extract_q3d_rlcg(v_wide, t_wide, c_wide, 2, eps_r=4.0, use_rust=True)
    c_ideal_2 = EPS_0 * 4.0 * (20.0e-3 * 20.0e-3) / 0.25e-3
    ratio_2 = float(-r_wide.c_matrix_f[0, 1]) / c_ideal_2
    assert abs(ratio_2 - 1.0) < abs(ratio_1 - 1.0)

    # 2. Two coupled microstrip traces over exact image ground plane (z = 0)
    v_tr, t_tr, c_tr = build_coupled_traces_geometry(
        length_m=10.0e-3,
        trace_width_m=0.8e-3,
        spacing_m=0.4e-3,
        height_m=0.5e-3,
        n_traces=2,
        nx=4,
        ny=2,
    )
    p_tr_gold = assemble_q3d_potential_matrix_gold_ref(v_tr, t_tr, eps_r=3.5, ground_plane_z=0.0)
    p_tr_rust = np.asarray(
        _helm_core.assemble_q3d_potential_matrix_rs(v_tr, t_tr, 3.5, 0.0), dtype=np.float64
    )
    rel_p_img = float(np.linalg.norm(p_tr_rust - p_tr_gold) / np.linalg.norm(p_tr_gold))
    assert rel_p_img <= 1.0e-13

    tr_res = extract_q3d_rlcg(
        v_tr,
        t_tr,
        c_tr,
        2,
        eps_r=3.5,
        tan_delta=0.004,
        ground_plane_z=0.0,
        length_m=10.0e-3,
        conductor_width_m=0.8e-3,
    )
    assert tr_res.c_is_spd and tr_res.l_is_spd and tr_res.c_matrix_f[0, 1] < 0.0
    r_1g, g_1g = tr_res.eval_r_g_at_freq(1.0e9)
    assert float(r_1g[0, 0]) > float(tr_res.r_dc_ohm[0, 0])
    assert float(g_1g[0, 0]) > 0.0
    z0_mat = tr_res.characteristic_impedance_ohm()
    assert 20.0 < float(z0_mat[0, 0]) < 120.0


def test_w14_planar_dc_ir_drop_1d_exact_and_broadband_pdn_rfpack(tmp_path: Path) -> None:
    # 1. Exact 1D uniform sheet strip DC IR-Drop: Delta_V = I * R_sq * L / W (< 1e-12)
    length_m = 40.0e-3
    width_m = 10.0e-3
    sigma = 5.8e7
    thick = 35.0e-6
    i_load = 5.0
    v2, t2 = build_planar_plane_mesh_2d(length_m, width_m, nx=16, ny=6)
    vrm_nodes = np.where(np.isclose(v2[:, 0], 0.0, atol=1.0e-12))[0]
    load_nodes = np.where(np.isclose(v2[:, 0], length_m, atol=1.0e-12))[0]
    order_y = np.argsort(v2[load_nodes, 1])
    ln_sorted = load_nodes[order_y]
    wts = np.ones(ln_sorted.size, dtype=np.float64)
    wts[0] = 0.5
    wts[-1] = 0.5
    sinks = np.zeros(v2.shape[0], dtype=np.float64)
    sinks[ln_sorted] = i_load * (wts / float(np.sum(wts)))

    ir_rust = solve_planar_dc_ir_drop(
        v2,
        t2,
        v_dd_v=1.0,
        sigma_s_per_m=sigma,
        copper_thickness_m=thick,
        vrm_nodes=vrm_nodes,
        sink_currents_a=sinks,
    )
    r_sq = 1.0 / (sigma * thick)
    dv_exact_mv = (i_load * r_sq * (length_m / width_m)) * 1.0e3
    rel_ir_err = abs(ir_rust.ir_drop_max_mv - dv_exact_mv) / dv_exact_mv
    assert ir_rust.backend == "rust_rayon"
    assert rel_ir_err < 1.0e-12, f"1D IR-Drop error vs exact analytic: {rel_ir_err}"

    # 2. Broadband PDN signoff (PASS & FAIL) + strictly passive .s2p + .rfpack.zip export
    freqs = np.geomspace(1.0e5, 2.0e8, 300)
    pdn_pass = evaluate_q3d_pdn_signoff(
        freqs,
        v_dd_v=1.0,
        ripple_frac=0.05,
        delta_i_max_a=0.5,  # z_target = 0.10 Ohm
        i_dc_load_a=2.0,
        ir_drop_limit_mv=25.0,
    )
    assert pdn_pass.status == "PASS"
    assert pdn_pass.margin_ohm >= 0.0 and pdn_pass.ir_drop_margin_mv >= 0.0
    assert pdn_pass.max_singular_value <= 1.0 + 1.0e-12
    assert len(pdn_pass.anti_resonances) >= 1

    # Tight target impedance or high IR-drop must honestly FAIL (zero clamping)
    pdn_fail_z = evaluate_q3d_pdn_signoff(
        freqs, z_target_ohm=0.001, i_dc_load_a=2.0, ir_drop_limit_mv=25.0
    )
    assert pdn_fail_z.status == "FAIL" and pdn_fail_z.margin_ohm < 0.0

    pdn_fail_ir = evaluate_q3d_pdn_signoff(
        freqs, z_target_ohm=0.20, i_dc_load_a=50.0, ir_drop_limit_mv=5.0
    )
    assert pdn_fail_ir.status == "FAIL" and pdn_fail_ir.ir_drop_margin_mv < 0.0

    # Export strictly passive Shunt-Thru .s2p and §15.1 pdn_signoff.json into .rfpack.zip
    s2p_path = tmp_path / "pdn_shunt_thru.s2p"
    write_touchstone(s2p_path, pdn_pass.s_params)
    assert s2p_path.exists() and s2p_path.stat().st_size > 500

    pack_path = tmp_path / "pdn_signoff_w14.rfpack.zip"
    export_rfpack(
        pack_path,
        pdn_pass.receipt,
        touchstone_path=s2p_path,
        pdn_signoff=pdn_pass.to_pdn_signoff_payload(),
    )
    loaded = load_rfpack(pack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    p_load = loaded["files"]["pdn_signoff"]
    assert p_load["source"] == "3d_q3d_pdn_ir_drop"
    assert p_load["status"] == "PASS"
    assert p_load["ir_drop_max_mv"] > 0.0 and p_load["r_dc_mohm"] > 0.0
    assert p_load["rlcg_summary"]["c_is_spd"] is True


def test_w14_version_320_and_static_hygiene() -> None:
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(rfauto_helm.__version__) == _normalize_version_pep440(
        str(_helm_core.core_version())
    )

    repo_root = Path(__file__).resolve().parents[1]
    audit_files = [
        repo_root / "python" / "rfauto_helm" / "quantum" / "__init__.py",
        repo_root / "python" / "rfauto_helm" / "quantum" / "superconducting_epr.py",
        repo_root / "python" / "rfauto_helm" / "sipi" / "q3d_pdn.py",
        Path(__file__).resolve(),
    ]
    for p in audit_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                raise AssertionError(f"Forbidden .vdot reference in {p.name}:{node.lineno}")
        for ch in ("C", "D", "E"):
            drive = f"{ch}:" + chr(92)
            assert drive not in src, f"Forbidden Windows drive literal {drive} in {p.name}"
