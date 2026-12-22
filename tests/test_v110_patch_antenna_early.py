"""M2 Early 3D Patch Antenna & 4-Archetype Autonomous RF Mesher Verification Benchmark.

Validates:
1. Canonical 10 GHz 3D rectangular microstrip patch antenna (RO4350B er=3.48, h=0.762mm):
   - Zero inverted tets, zero hanging nodes, exact volume conservation
   - Clear S11 resonance dip (`min|S11|_dB < -10 dB`)
   - `f0_FEM` within `< 6%` of Balanis/Hammerstad cavity-model analytical formula
   - Strict passivity (`max|S11| <= 1.0 + 1e-5`, zero clamping!)
   - 7-point Dunavant Huygens NTFF far-field: broadside main lobe near `theta = 0 deg`,
     `D0 in [4.0, 10.5] dBi`, positive efficiency, E/H plane cuts
   - 4x4 phased-array beam steering via `ArrayTileBeamformer`
2. 50-Ohm O-Grid coaxial line TEM (`|S21| ~ 1`, `|S11| << -30 dB`, 2-plane mirror symmetry)
3. 17 um thin-copper multilayer microstrip (`n_inverted == 0`, realistic `eps_eff`, low S11)
4. Rectangular waveguide & inductive-iris cavity (3-plane mirror symmetry)
"""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.mesh_gold_ref import (
    audit_tet_mesh_reference,
    design_rect_patch_cavity,
    patch_antenna_cavity_reference,
)
from rfauto_helm.fem.rf_geometry import (
    CoaxOGridSpec,
    MultilayerMicrostripSpec,
    RectPatchAntennaSpec,
    RectWaveguideIrisSpec,
)
from rfauto_helm.fem.rf_mesher import (
    audit_tet_mesh_quality,
    build_rf_system_from_spec,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    ArrayTileBeamformer,
    compute_radiation_efficiency_and_gain,
    evaluate_huygens_farfield,
    extract_huygens_currents_p2,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep

pytestmark = pytest.mark.rust_ext


def test_m2_patch_antenna_3d_resonance_farfield_and_4x4_array() -> None:
    """Canonical 10 GHz RO4350B & RT5880 3D patch antennas: S11, Balanis f0, NTFF, 4x4."""
    des = design_rect_patch_cavity(10.0e9, eps_r=3.48, sub_height_m=0.000762, z_target_ohm=50.0)
    # 50-Ohm probe-feed inset on finite-ground lossy RO4350B (~0.28*L)
    inset_m = 0.28 * des.patch_length_m
    spec = RectPatchAntennaSpec(
        patch_length_m=des.patch_length_m,
        patch_width_m=des.patch_width_m,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0040,
        air_margin_xy_m=0.0080,
        air_top_m=0.0095,
        air_bot_m=0.0040,
        feed_inset_from_edge_m=inset_m,
        feed_width_m=0.0008,
        z_ref_ohm=50.0,
        n_patch_x=4,
        n_patch_y=4,
        n_sub_z=1,
        n_air_xy=2,
        n_air_top=3,
        n_air_bot=1,
    )
    sys_em, mesh = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.8e9, 10.8e9)
    )

    # 1. Mesh quality audit (Rust + FP64 reference)
    qa = audit_tet_mesh_quality(mesh, f_max_hz=10.8e9, max_eps_r=3.48)
    assert qa["passed"]
    assert qa["n_inverted"] == 0
    assert qa["n_hanging_nodes"] == 0
    assert qa["is_conformal"]

    # 2. Full-wave 3D p=2 frequency sweep across [8.8, 10.8] GHz
    freqs = np.linspace(8.8e9, 10.8e9, 41, dtype=np.float64)
    cfg = SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    s11 = rec.s_params.s_matrix[:, 0, 0]
    s11_mag = np.abs(s11)
    s11_db = 20.0 * np.log10(np.maximum(s11_mag, 1e-15))

    # Strict passivity (ZERO silent clamping!)
    max_s11 = float(np.max(s11_mag))
    assert max_s11 <= 1.0 + 1e-5, f"Passivity violation: max|S11|={max_s11:.6f}"

    # Clear physical resonance dip near Balanis f0
    idx_min = int(np.argmin(s11_db))
    f0_fem = float(freqs[idx_min])
    min_s11_db = float(s11_db[idx_min])
    ref = patch_antenna_cavity_reference(
        spec.patch_length_m, spec.patch_width_m, spec.sub_h_m, spec.eps_r, feed_inset_m=inset_m
    )
    f0_err_pct = 100.0 * abs(f0_fem - ref.f0_hz) / ref.f0_hz
    assert min_s11_db < -15.0, (
        f"Weak patch resonance: min|S11|={min_s11_db:.2f} dB at {f0_fem * 1e-9:.3f} GHz"
    )
    assert f0_err_pct < 6.0, (
        f"f0_FEM={f0_fem * 1e-9:.3f} GHz differs by {f0_err_pct:.2f}% "
        f"from Balanis {ref.f0_hz * 1e-9:.3f} GHz"
    )

    # 3. Solve field at f0_FEM via pure-Rust FaerSparseBackend and extract 7-pt Dunavant NTFF
    bk = FaerSparseBackend()
    bk.factorize(sys_em.assemble(f0_fem), is_complex_symmetric=True, precision="complex128")
    x_free = np.asarray(bk.solve(sys_em.B[:, 0]), dtype=np.complex128)
    bk.close()
    sol_full = sys_em.expand_full_field(x_free)
    h_tris = mesh["huygens_tris"]
    assert h_tris.shape[0] > 0

    pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
        sys_em.vertices,
        sys_em.tets,
        sys_em.elem_dofs,
        sys_em.elem_signs,
        sys_em.inv_mu_diag,
        sol_full,
        h_tris,
        f0_fem,
        quadrature_order=7,
        outward_center=mesh["huygens_box_center"],
    )
    # E-plane cut (phi = 0, theta in [-90, 90] deg) & H-plane cut (phi = pi/2)
    th_cut = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 91, dtype=np.float64)
    th_abs = np.abs(th_cut)
    ph_e = np.where(th_cut >= 0.0, 0.0, np.pi)
    ph_h = np.where(th_cut >= 0.0, 0.5 * np.pi, 1.5 * np.pi)
    ff_e = evaluate_huygens_farfield(pos, nrm, wts, e_t, h_t, f0_fem, th_abs, ph_e)
    ff_h = evaluate_huygens_farfield(pos, nrm, wts, e_t, h_t, f0_fem, th_abs, ph_h)

    # Broadside main lobe near theta = 0 deg & realistic patch directivity D0 in [4.0, 10.5] dBi
    peak_e_deg = float(np.degrees(th_cut[int(np.argmax(ff_e.directivity_dbi))]))
    peak_h_deg = float(np.degrees(th_cut[int(np.argmax(ff_h.directivity_dbi))]))
    assert abs(peak_e_deg) <= 10.0, f"E-plane peak tilted to {peak_e_deg:.1f} deg"
    assert abs(peak_h_deg) <= 10.0, f"H-plane peak tilted to {peak_h_deg:.1f} deg"
    d0_dbi = max(ff_e.max_directivity_dbi, ff_h.max_directivity_dbi)
    assert 4.0 <= d0_dbi <= 10.5, f"Unphysical patch directivity D0={d0_dbi:.2f} dBi"
    assert ff_e.radiated_power_w > 0.0

    # Realized gain & efficiency helper check
    eta_rad, gain_e_dbi = compute_radiation_efficiency_and_gain(
        ff_e,
        accepted_power_w=ff_e.radiated_power_w / 0.90,
        reflection_coeff_mag=float(s11_mag[idx_min]),
    )
    assert 0.0 < eta_rad <= 1.0
    assert float(np.max(gain_e_dbi)) > 4.0

    # 4. Feed patch pattern into 4x4 phased-array beamformer (`ArrayTileBeamformer`)
    lam0 = 299_792_458.0 / f0_fem
    d_sp = 0.5 * lam0
    gx, gy = np.meshgrid(np.arange(4) * d_sp, np.arange(4) * d_sp, indexing="ij")
    elem_pos = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(16, dtype=np.float64)])
    scan_th = np.radians(25.0)
    scan_ph = 0.0
    w_steer = ArrayTileBeamformer.steering_weights(elem_pos, scan_th, scan_ph, f0_fem)
    S_arr = np.eye(16, dtype=np.complex128) * s11[idx_min]
    gamma_act = ArrayTileBeamformer.active_scan_reflection(
        S_arr, elem_pos, scan_th, scan_ph, f0_fem
    )
    assert np.allclose(np.abs(gamma_act), abs(s11[idx_min]), atol=1e-10)
    k0 = 2.0 * np.pi / lam0
    r_hat = np.column_stack(
        [np.sin(th_abs) * np.cos(ph_e), np.sin(th_abs) * np.sin(ph_e), np.cos(th_abs)]
    )
    af = np.exp(1j * k0 * (r_hat @ elem_pos.T)) @ w_steer
    pat_4x4 = (np.abs(ff_e.e_theta) ** 2 + np.abs(ff_e.e_phi) ** 2) * (np.abs(af) ** 2)
    steered_peak_deg = float(np.degrees(th_cut[int(np.argmax(pat_4x4))]))
    assert 15.0 <= steered_peak_deg <= 32.0, (
        f"4x4 steered peak at {steered_peak_deg:.1f} deg (target 25 deg)"
    )
    assert acc.n_freqs == 41

    # 5. Mesh-refinement convergence verification on canonical 10 GHz RT/duroid 5880 patch
    des_rt = design_rect_patch_cavity(10.0e9, eps_r=2.20, sub_height_m=0.000787, z_target_ohm=50.0)
    f0_levels: list[float] = []
    for nx_p, ny_p, nz_s in ((4, 4, 1), (6, 6, 2)):
        sp_rt = RectPatchAntennaSpec(
            patch_length_m=des_rt.patch_length_m,
            patch_width_m=des_rt.patch_width_m,
            sub_h_m=0.000787,
            eps_r=2.20,
            tan_delta=0.0009,
            sub_margin_m=0.0040,
            air_margin_xy_m=0.0080,
            air_top_m=0.0095,
            air_bot_m=0.0040,
            feed_inset_from_edge_m=0.27 * des_rt.patch_length_m,
            feed_width_m=0.0008,
            n_patch_x=nx_p,
            n_patch_y=ny_p,
            n_sub_z=nz_s,
        )
        se_rt, _ = build_rf_system_from_spec(sp_rt, mode_freq_hz=10.0e9)
        rc_rt, _ = run_frequency_sweep(
            freqs,
            se_rt.assemble,
            se_rt.B,
            config=cfg,
            semi_affine_components=se_rt.semi_affine_components,
            coeff_fn=se_rt.coeff_fn,
            s_postprocess_fn=se_rt.s_postprocess,
            s_error_scale_fn=se_rt.s_error_scale,
        )
        s_rt = rc_rt.s_params.s_matrix[:, 0, 0]
        assert float(np.max(np.abs(s_rt))) <= 1.0 + 1e-5
        s_rt_db = 20.0 * np.log10(np.maximum(np.abs(s_rt), 1e-15))
        im_rt = int(np.argmin(s_rt_db))
        assert float(s_rt_db[im_rt]) < -15.0
        f0_levels.append(float(freqs[im_rt]))
    # Refined mesh converges monotonically closer to Balanis 10.0 GHz cavity formula
    err_coarse = abs(f0_levels[0] - des_rt.f0_hz) / des_rt.f0_hz
    err_refined = abs(f0_levels[1] - des_rt.f0_hz) / des_rt.f0_hz
    assert err_refined <= err_coarse + 1e-12
    assert err_refined < 0.05


def test_m2_coax_ogrid_50ohm_tem_and_symmetry() -> None:
    """Archetype 3: 50-Ohm PTFE O-Grid coax achieves TEM |S21|~1, |S11|<<-30 dB, 2-plane sym."""
    spec = CoaxOGridSpec(
        r_inner_m=0.00050,
        r_outer_m=0.001675,
        length_m=0.012,
        eps_r=2.1,
        tan_delta=0.0,
        n_radial=3,
        n_theta_per_quad=4,
        n_z=6,
    )
    sys_em, mesh = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(5.0e9, 15.0e9)
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=15.0e9, max_eps_r=2.1)
    assert qa["passed"]
    assert qa["n_inverted"] == 0
    assert qa["n_hanging_nodes"] == 0

    # Verify exact 2-plane mirror symmetry (x=0, y=0) on coax O-Grid
    invs = sys_em.detect_symmetry_involutions(axes=(0, 1))
    assert len(invs) >= 2, f"Expected 2-plane symmetry on coax O-Grid, got {len(invs)}"

    freqs = np.linspace(5.0e9, 15.0e9, 11, dtype=np.float64)
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    S = rec.s_params.s_matrix
    max_s11_db = float(20.0 * np.log10(max(float(np.max(np.abs(S[:, 0, 0]))), 1e-15)))
    min_s21 = float(np.min(np.abs(S[:, 1, 0])))
    assert max_s11_db < -30.0, f"Coax TEM |S11|={max_s11_db:.2f} dB (expected << -30 dB)"
    assert min_s21 > 0.999, f"Coax TEM |S21|={min_s21:.6f}"


def test_m2_17um_thin_copper_multilayer_microstrip_and_iris_wg() -> None:
    """Archetypes 2 & 1: 17 um thin-copper microstrip & mirror-symmetric waveguide."""
    # Archetype 2: 17 um thin-copper microstrip via Dompierre extrusion
    ms_spec = MultilayerMicrostripSpec(
        w_trace_m=0.001113,
        sub_h_m=0.000508,
        length_m=0.012,
        copper_thickness_m=17.0e-6,
        eps_r_sub=3.66,
        tan_delta_sub=0.0037,
        x_half_m=0.0050,
        air_h_top_m=0.0030,
        nx_side=2,
        nx_trace=2,
        ny_sub=2,
        ny_air_top=2,
        nz=6,
    )
    sys_ms, mesh_ms = build_rf_system_from_spec(
        ms_spec, mode_freq_hz=5.0e9, port_freq_range_hz=(2.0e9, 8.0e9)
    )
    qa_ms = audit_tet_mesh_quality(mesh_ms, f_max_hz=8.0e9, max_eps_r=3.66)
    assert qa_ms["passed"]
    assert qa_ms["n_inverted"] == 0
    assert qa_ms["n_hanging_nodes"] == 0
    eps_eff = float(np.real(sys_ms.port_eps_eff[0]))
    assert 2.2 <= eps_eff <= 3.3, f"Unrealistic RO4350B microstrip eps_eff={eps_eff:.3f}"

    freqs_ms = np.linspace(2.0e9, 8.0e9, 7, dtype=np.float64)
    rec_ms, _ = run_frequency_sweep(
        freqs_ms,
        sys_ms.assemble,
        sys_ms.B,
        semi_affine_components=sys_ms.semi_affine_components,
        coeff_fn=sys_ms.coeff_fn,
        s_postprocess_fn=sys_ms.s_postprocess,
        s_error_scale_fn=sys_ms.s_error_scale,
    )
    S_ms = rec_ms.s_params.s_matrix
    assert float(np.max(np.abs(S_ms[:, 0, 0]))) < 0.05
    assert float(np.min(np.abs(S_ms[:, 1, 0]))) > 0.95

    # Archetype 1: WR-90 waveguide with exact 3-plane mirror symmetry
    wg_spec = RectWaveguideIrisSpec(a_m=0.02286, b_m=0.01016, length_m=0.030, nx=2, ny=2, nz=4)
    sys_wg, mesh_wg = build_rf_system_from_spec(
        wg_spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.2e9, 12.4e9)
    )
    rep_wg = audit_tet_mesh_reference(
        mesh_wg["vertices"],
        mesh_wg["tets"],
        expected_volume_m3=0.02286 * 0.01016 * 0.030,
        tris=mesh_wg["tris"],
        tri_tags=mesh_wg["tri_tags"],
        expected_port_areas_m2={11: 0.02286 * 0.01016, 12: 0.02286 * 0.01016},
    )
    assert rep_wg.passed
    assert rep_wg.volume_error_rel is not None and rep_wg.volume_error_rel <= 1e-12
    assert rep_wg.port_area_errors_rel is not None
    assert all(err <= 1e-12 for err in rep_wg.port_area_errors_rel.values())
    invs_wg = sys_wg.detect_symmetry_involutions(axes=(0, 1, 2))
    assert len(invs_wg) == 3, f"Expected 3-plane symmetry on WR-90 box, got {len(invs_wg)}"
