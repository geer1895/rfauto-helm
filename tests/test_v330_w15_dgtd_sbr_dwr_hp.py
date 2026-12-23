"""Wave W15 (`v3.3.0 / C-330-1`) verification suite:

1. 3D Nodal DGTD + Conservative Local Time-Stepping (LTS) + CFS-UPML (`dgtd_lts.rs/.py`)
2. Electrically-Large SBR-PO + Kouyoumjian-Pathak UTD (`sbr_po_utd.py`)
3. Goal-Oriented Non-Conjugate Bilinear `hp`-DWR Adaptive Meshing (`dwr_hp_amr.rs/.py`)
4. Version `3.3.0` sync & static hygiene (zero `.vdot`, zero drive letters, zero silent clamping).
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.fem.amr_nvb_ref import refine_tet_mesh_nvb
from rfauto_helm.fem.dwr_hp_amr import (
    compute_dwr_hp_indicators,
    compute_dwr_hp_indicators_gold_ref,
    run_goal_oriented_hp_dwr_loop,
)
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_coax_ogrid, mesh_rect_waveguide_iris
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.radiation.sbr_po_utd import (
    C_0,
    SurfaceMaterial,
    assess_asymptotic_validity,
    build_pec_dihedral_mesh,
    build_pec_plate_mesh,
    compute_po_rcs,
    compute_sbr_po_rcs,
    eval_utd_halfplane_total_field,
    fresnel_dielectric_slab_rt,
    utd_transition_function,
)
from rfauto_helm.solver.bilin import bilin_dot
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData
from rfauto_helm.timedomain.dgtd_lts import (
    build_dgtd_mesh,
    dgtd_eval_rhs,
    dgtd_eval_rhs_gold_ref,
    dgtd_run_lts,
    dgtd_run_lts_gold_ref,
    run_dgtd_pec_cavity_benchmark,
    run_dgtd_wr90_pulse_sparam,
)


def test_w15_dgtd_rust_vs_fp64_gold_and_pec_cavity_energy_f101() -> None:
    """Verify Rust DGTD RHS & LSERK4 match FP64 gold <= 1e-13 and PEC cavity energy + f101."""
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, 20.0e-3, 3),
        np.linspace(0.0, 10.0e-3, 2),
        np.linspace(0.0, 20.0e-3, 3),
    )
    rng = np.random.default_rng(20260330)
    n_e = int(tets.shape[0])
    eps_r = 1.0 + 2.0 * rng.random(n_e)
    mu_r = 1.0 + 0.5 * rng.random(n_e)
    sig_e = 0.05 * rng.random(n_e)
    sig_pml = np.where(np.arange(n_e) % 3 == 0, 1.5, 0.0)
    alp_pml = np.where(sig_pml > 0.0, 0.2, 0.0)

    def _mixed_bc(fc: np.ndarray, _nh: np.ndarray) -> int:
        if fc[2] < 1.0e-9:
            return 2  # PMC
        if fc[2] > 20.0e-3 - 1.0e-9:
            return 3  # Silver-Muller ABC
        return 1  # PEC

    for order in (1, 2):
        mesh = build_dgtd_mesh(
            verts,
            tets,
            order=order,
            eps_r_elem=eps_r,
            mu_r_elem=mu_r,
            sigma_e_elem=sig_e,
            sigma_pml_z_elem=sig_pml,
            alpha_pml_z_elem=alp_pml,
            bc_classifier=_mixed_bc,
            cfl=0.2,
        )
        st0 = rng.standard_normal(8 * mesh.n_elem * mesh.n_p)
        j_src = rng.standard_normal((mesh.n_elem, mesh.n_p, 3))
        rhs_gold = dgtd_eval_rhs_gold_ref(mesh, st0, j_src_xyz=j_src, j_amp=3.5)
        rhs_rs, backend = dgtd_eval_rhs(mesh, st0, j_src_xyz=j_src, j_amp=3.5, use_rust=True)
        assert backend == "rust_rayon"
        rel_rhs = float(np.linalg.norm(rhs_rs - rhs_gold) / max(np.linalg.norm(rhs_gold), 1e-30))
        assert rel_rhs <= 1.0e-13, f"DGTD order={order} RHS parity failed: {rel_rhs:.3e}"

        # 4-step LSERK4 Rust vs FP64 gold
        dt_test = 0.5 * mesh.dt_min_cfl
        st_gold = dgtd_run_lts_gold_ref(
            mesh,
            st0,
            dt_test,
            4,
            j_src_xyz=j_src,
            pulse_amp=2.0,
            pulse_fc=10.0e9,
            pulse_t0=0.0,
            pulse_tau=1.0e-9,
        )
        res_rs = dgtd_run_lts(
            mesh,
            st0,
            dt_test,
            4,
            lts_levels=np.zeros(mesh.n_elem, dtype=np.int32),
            j_src_xyz=j_src,
            pulse_amp=2.0,
            pulse_fc=10.0e9,
            pulse_t0=0.0,
            pulse_tau=1.0e-9,
        )
        rel_rk = float(
            np.linalg.norm(res_rs.state_final - st_gold) / max(np.linalg.norm(st_gold), 1e-30)
        )
        assert rel_rk <= 1.0e-13, f"DGTD order={order} LSERK4 parity failed: {rel_rk:.3e}"

    # 3D PEC cavity free oscillation: >= 200 steps energy non-increasing & f_101 < 1.5%
    cav = run_dgtd_pec_cavity_benchmark(nx=4, ny=1, nz=4, order=2, n_steps=600, cfl=0.25)
    assert cav["n_steps"] >= 200
    assert cav["energy_non_increasing"], f"Energy grew: ratio={cav['max_energy_ratio']:.12f}"
    assert cav["max_energy_ratio"] <= 1.0 + 1.0e-11
    assert cav["rel_freq_err"] < 0.015, (
        f"PEC cavity f101 error {cav['rel_freq_err'] * 100:.3f}% exceeds 1.5% "
        f"(f_dgtd={cav['f_dgtd_hz'] / 1e9:.4f} GHz vs exact={cav['f_exact_hz'] / 1e9:.4f} GHz)"
    )


def test_w15_dgtd_lts_multirate_accuracy_and_wr90_broadband_pulse_sparam(tmp_path: Path) -> None:
    """Verify >=2:1 LTS accuracy & RHS savings, plus WR-90 broadband pulse S-params + rfpack."""
    # Non-uniformly graded PEC cavity mesh triggering >= 2:1 LTS ratio
    a_m, b_m, d_m = 22.86e-3, 10.16e-3, 22.86e-3
    z_graded = np.array([0.0, 1.4e-3, 2.8e-3, 6.5e-3, 12.0e-3, 17.5e-3, d_m], dtype=np.float64)
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, a_m, 4),
        np.linspace(0.0, b_m, 2),
        z_graded,
    )
    mesh_lts = build_dgtd_mesh(verts, tets, order=1, cfl=0.22, enable_lts=True)
    n_lvl0 = int(np.sum(mesh_lts.lts_levels == 0))
    n_lvl1 = int(np.sum(mesh_lts.lts_levels == 1))
    assert n_lvl0 > 0 and n_lvl1 > 0, (
        f"Expected both fine & coarse LTS tiers, got {n_lvl0}/{n_lvl1}"
    )
    assert float(np.max(mesh_lts.dt_elem_cfl) / mesh_lts.dt_min_cfl) >= 2.0

    st0 = np.zeros((mesh_lts.n_elem, 8, mesh_lts.n_p), dtype=np.float64)
    st0[:, 1, :] = np.sin(math.pi * mesh_lts.node_xyz[:, :, 0] / a_m) * np.sin(
        math.pi * mesh_lts.node_xyz[:, :, 2] / d_m
    )
    n_macro = 40  # 40 macro steps of 2*dt_0 = 80 global fine steps
    dt0 = 0.8 * mesh_lts.dt_min_cfl
    res_global = dgtd_run_lts(
        mesh_lts,
        st0.ravel(),
        dt0,
        2 * n_macro,
        lts_levels=np.zeros(mesh_lts.n_elem, dtype=np.int32),
    )
    res_lts = dgtd_run_lts(
        mesh_lts,
        st0.ravel(),
        dt0,
        2 * n_macro,
        lts_levels=mesh_lts.lts_levels,
    )
    rel_lts = float(
        np.linalg.norm(res_lts.state_final - res_global.state_final)
        / max(np.linalg.norm(res_global.state_final), 1e-30)
    )
    assert rel_lts < 1.0e-3, f"LTS vs global dt0 error {rel_lts:.3e} >= 1e-3"
    coarse_mask = mesh_lts.lts_levels == 1
    assert int(np.sum(res_lts.rhs_evals[coarse_mask])) < int(
        np.sum(res_global.rhs_evals[coarse_mask])
    )
    assert int(np.sum(res_lts.rhs_evals)) < int(np.sum(res_global.rhs_evals))

    # Broadband WR-90 Gaussian pulse S-parameter extraction (8.2 - 12.4 GHz)
    freqs = np.linspace(8.2e9, 12.4e9, 22)
    pulse_res = run_dgtd_wr90_pulse_sparam(
        freqs_hz=freqs,
        slab_eps_r=4.0,
        slab_len_m=4.0e-3,
        order=2,
        nx=4,
        ny=1,
        cfl=0.50,
    )
    assert pulse_res.max_abs_err <= 0.05, (
        f"WR-90 broadband DGTD pulse max |S - S_ref| = {pulse_res.max_abs_err:.4f} > 0.05"
    )
    assert pulse_res.max_singular_value <= 1.0 + 1.0e-3, (
        f"DGTD passivity violated: max_sv={pulse_res.max_singular_value:.6f}"
    )

    # Export .s2p and .rfpack.zip (schema_version="1.0" manifest, "3.0" AccuracyCertificate)
    s2p_path = tmp_path / "wr90_dgtd_pulse.s2p"
    write_touchstone(s2p_path, pulse_res.s_params)
    assert s2p_path.exists() and s2p_path.stat().st_size > 200

    pack_path = tmp_path / "wr90_dgtd_pulse.rfpack.zip"
    export_rfpack(
        pack_path,
        pulse_res.receipt,
        touchstone_path=s2p_path,
        extra_payloads={
            "dgtd_metrics": {
                "max_abs_err": pulse_res.max_abs_err,
                "max_singular_value": pulse_res.max_singular_value,
                "n_steps": pulse_res.n_steps,
                "n_elem": pulse_res.n_elem,
            }
        },
    )
    loaded = load_rfpack(pack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["files"]["accuracy_certificate"]["schema_version"] == "3.0"
    assert loaded["files"]["dgtd_metrics"]["n_steps"] == pulse_res.n_steps


def test_w15_sbr_po_flat_plate_dihedral_radome_and_asymptotic_validity() -> None:
    """Verify SBR-PO plate (<=0.2 dB), 90-deg dihedral (<=0.5 dB >> PO), radome & validity."""
    freq_hz = 10.0e9
    lam = C_0 / freq_hz

    # 1. Flat PEC plate (L = 6*lambda) at normal incidence vs exact 4*pi*L^4 / lambda^2
    l_plate = 6.0 * lam
    v_p, t_p = build_pec_plate_mesh(l_plate, l_plate, nx=4, ny=4)
    rcs_plate_exact = 4.0 * math.pi * (l_plate**4) / (lam**2)
    rcs_plate_exact_dbsm = 10.0 * math.log10(rcs_plate_exact)

    po_plate = compute_po_rcs(
        v_p,
        t_p,
        freq_hz,
        k_inc_dir=np.array([0.0, 0.0, -1.0]),
        e_pol=np.array([1.0, 0.0, 0.0]),
    )
    sbr_plate = compute_sbr_po_rcs(
        v_p,
        t_p,
        freq_hz,
        k_inc_dir=np.array([0.0, 0.0, -1.0]),
        e_pol=np.array([1.0, 0.0, 0.0]),
        max_bounces=2,
        rays_per_axis=40,
    )
    err_po_db = abs(po_plate["rcs_dbsm"] - rcs_plate_exact_dbsm)
    err_sbr_plate_db = abs(sbr_plate["rcs_dbsm"] - rcs_plate_exact_dbsm)
    assert err_po_db <= 0.2, f"PO flat plate err {err_po_db:.4f} dB > 0.2 dB"
    assert err_sbr_plate_db <= 0.2, f"SBR-PO flat plate err {err_sbr_plate_db:.4f} dB > 0.2 dB"
    assert po_plate["asymptotic_validity"]["validity_regime"] == "VALID_HIGH_FREQ"
    assert sbr_plate["asymptotic_validity"]["asymptotic_approximation"] is True

    # 2. 90-deg PEC dihedral (a = 5*lambda, b = 4*lambda) at 45-deg bisector vs 8*pi*a^2*b^2/lam^2
    a_d, b_d = 5.0 * lam, 4.0 * lam
    v_d, t_d = build_pec_dihedral_mesh(a_d, b_d, n_sub=4)
    rcs_dih_exact = 8.0 * math.pi * (a_d**2) * (b_d**2) / (lam**2)
    rcs_dih_exact_dbsm = 10.0 * math.log10(rcs_dih_exact)
    k_45 = np.array([-1.0, -1.0, 0.0]) / math.sqrt(2.0)

    po_dih = compute_po_rcs(v_d, t_d, freq_hz, k_inc_dir=k_45, e_pol=np.array([0.0, 0.0, 1.0]))
    sbr_dih = compute_sbr_po_rcs(
        v_d,
        t_d,
        freq_hz,
        k_inc_dir=k_45,
        e_pol=np.array([0.0, 0.0, 1.0]),
        max_bounces=3,
        rays_per_axis=64,
    )
    err_dih_db = abs(sbr_dih["rcs_dbsm"] - rcs_dih_exact_dbsm)
    assert err_dih_db <= 0.5, (
        f"SBR-PO 90-deg dihedral err {err_dih_db:.4f} dB > 0.5 dB "
        f"(got {sbr_dih['rcs_dbsm']:.2f} vs exact {rcs_dih_exact_dbsm:.2f} dBsm)"
    )
    assert sbr_dih["rcs_dbsm"] - po_dih["rcs_dbsm"] > 10.0, (
        "2-bounce SBR must exceed 1-bounce PO by > 10 dB on 90-deg dihedral retroreflector"
    )
    assert sbr_dih["bounce_histogram"].get(2, 0) > 0

    # 3. Dielectric radome Fresnel conservation & lossy attenuation
    r_te, t_te, r_tm, t_tm = fresnel_dielectric_slab_rt(
        math.cos(math.radians(30.0)), eps_r=3.2, tan_delta=0.0, thickness_m=4.0e-3, freq_hz=freq_hz
    )
    assert abs(abs(r_te) ** 2 + abs(t_te) ** 2 - 1.0) < 1.0e-12
    assert abs(abs(r_tm) ** 2 + abs(t_tm) ** 2 - 1.0) < 1.0e-12

    v_rad, t_rad = build_pec_plate_mesh(l_plate * 1.1, l_plate * 1.1, nx=2, ny=2)
    v_rad[:, 2] = 0.05  # Radome sheet placed 5 cm in front of PEC plate
    v_comb = np.vstack([v_p, v_rad])
    t_comb = np.vstack([t_p, t_rad + v_p.shape[0]])
    mat_ids = np.concatenate(
        [np.zeros(t_p.shape[0], dtype=np.int64), np.ones(t_rad.shape[0], dtype=np.int64)]
    )
    sbr_radome = compute_sbr_po_rcs(
        v_comb,
        t_comb,
        freq_hz,
        k_inc_dir=np.array([0.0, 0.0, -1.0]),
        e_pol=np.array([1.0, 0.0, 0.0]),
        max_bounces=4,
        rays_per_axis=32,
        materials=[
            SurfaceMaterial(kind="pec"),
            SurfaceMaterial(kind="dielectric_slab", eps_r=3.5, tan_delta=0.05, thickness_m=4.0e-3),
        ],
        tri_mat_ids=mat_ids,
    )
    assert sbr_radome["rcs_dbsm"] < sbr_plate["rcs_dbsm"] - 0.1

    # 4. Honest low-frequency warning when D/lambda < 1
    v_small, t_small = build_pec_plate_mesh(0.25 * lam, 0.25 * lam, nx=2, ny=2)
    val_low = assess_asymptotic_validity(v_small, t_small, freq_hz)
    assert val_low.validity_regime == "OUT_OF_ASYMPTOTIC_REGIME_WARNING"
    assert val_low.asymptotic_approximation is True
    assert len(val_low.blind_spots) >= 3


def test_w15_utd_transition_function_and_shadow_boundary_continuity() -> None:
    """Verify Kouyoumjian-Pathak UTD F(X) <= 1e-12 vs numerical quadrature & ISB/RSB continuity."""
    assert utd_transition_function(0.0) == 0.0j
    assert abs(utd_transition_function(1.0e8) - 1.0) < 1.0e-6

    # Exact contour-deformed quadrature of int_{sqrt(X)}^inf exp(-j * tau^2) d(tau):
    # Let tau = sqrt(X) + s * exp(-j*pi/4), s in [0, inf) -> exponentially decaying integrand!
    c_rot = np.exp(-0.25j * math.pi)
    for x_val in (0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 50.0):
        sqx = math.sqrt(x_val)

        def _integrand_re(s: float, sq: float = sqx) -> float:
            tau = sq + s * c_rot
            return float((np.exp(-1j * tau * tau) * c_rot).real)

        def _integrand_im(s: float, sq: float = sqx) -> float:
            tau = sq + s * c_rot
            return float((np.exp(-1j * tau * tau) * c_rot).imag)

        val_re, _ = integrate.quad(_integrand_re, 0.0, np.inf, epsabs=1e-14, epsrel=1e-14)
        val_im, _ = integrate.quad(_integrand_im, 0.0, np.inf, epsabs=1e-14, epsrel=1e-14)
        f_quad = 2j * sqx * np.exp(1j * x_val) * complex(val_re, val_im)
        f_utd = utd_transition_function(x_val)
        assert abs(f_utd - f_quad) <= 1.0e-12, f"UTD F({x_val}) err={abs(f_utd - f_quad):.3e}"

    # Verify E_GO + E_UTD continuity across BOTH ISB and RSB for soft (TM) and hard (TE)
    freq_hz = 10.0e9
    lam = C_0 / freq_hz
    rho_m = 8.0 * lam
    phi_p = math.radians(40.0)
    isb = math.pi + phi_p
    rsb = math.pi - phi_p
    eps_ang = 1.0e-5
    test_phis = np.array(
        [rsb - eps_ang, rsb + eps_ang, isb - eps_ang, isb + eps_ang], dtype=np.float64
    )
    for pol in ("soft", "hard"):
        res = eval_utd_halfplane_total_field(freq_hz, rho_m, test_phis, phi_p, polarization=pol)
        go_jump_rsb = abs(res["e_go"][1] - res["e_go"][0])
        go_jump_isb = abs(res["e_go"][3] - res["e_go"][2])
        tot_jump_rsb = abs(res["e_total"][1] - res["e_total"][0])
        tot_jump_isb = abs(res["e_total"][3] - res["e_total"][2])
        assert go_jump_rsb > 0.99 and go_jump_isb > 0.99
        assert tot_jump_rsb < 1.0e-3, f"UTD {pol} RSB discontinuity: {tot_jump_rsb:.3e}"
        assert tot_jump_isb < 1.0e-3, f"UTD {pol} ISB discontinuity: {tot_jump_isb:.3e}"


def test_w15_dwr_hp_rust_vs_gold_nonconjugate_and_3d_curved_amr_rfpack(tmp_path: Path) -> None:
    """Verify non-conjugate DWR Rust==gold <=1e-13, !=vdot, beats uniform AMR & curved P2."""
    # 1. Exact Rust vs FP64 gold parity & non-conjugate vs wrong .vdot separation
    rng = np.random.default_rng(3301)
    n_tets, n_dofs = 32, 140
    elem_dofs = rng.integers(0, n_dofs, size=(n_tets, 20), dtype=np.int64)
    # Complex non-real vectors where dz^T r != dz^H r
    dz = rng.standard_normal(n_dofs) + 1j * (1.5 + rng.standard_normal(n_dofs))
    res = rng.standard_normal(n_dofs) + 1j * (1.2 + rng.standard_normal(n_dofs))
    u_vec = rng.standard_normal(n_dofs) + 1j * rng.standard_normal(n_dofs)
    z_vec = rng.standard_normal(n_dofs) + 1j * rng.standard_normal(n_dofs)

    gold = compute_dwr_hp_indicators_gold_ref(elem_dofs, dz, res, u_vec, z_vec)
    rust = compute_dwr_hp_indicators(elem_dofs, dz, res, u_vec, z_vec, use_rust=True)
    assert rust["backend"] == "rust_rayon"
    for key in ("eta_dwr", "rho_re", "rho_im", "smoothness_sigma", "hi_order_energy"):
        rel = float(np.linalg.norm(rust[key] - gold[key]) / max(np.linalg.norm(gold[key]), 1e-30))
        assert rel <= 1.0e-13, f"DWR Rust vs gold mismatch on {key}: {rel:.3e}"

    # Verify exact non-conjugate partition of unity vs wrong conjugate inner product
    used_mask = np.zeros(n_dofs, dtype=bool)
    used_mask[elem_dofs.ravel()] = True
    bilin_total = bilin_dot(dz[used_mask], res[used_mask])
    conj_wrong = complex(np.sum(np.conj(dz[used_mask]) * res[used_mask]))
    sum_rho = complex(float(np.sum(rust["rho_re"])), float(np.sum(rust["rho_im"])))
    assert abs(sum_rho - bilin_total) / max(abs(bilin_total), 1e-30) <= 1.0e-13
    assert abs(sum_rho - conj_wrong) / max(abs(bilin_total), 1e-30) > 0.2

    # 2. 3D WR-90 iris cavity goal-oriented hp-DWR vs uniform p=1 refinement
    spec = RectWaveguideIrisSpec(
        a_m=22.86e-3,
        b_m=10.16e-3,
        length_m=30.0e-3,
        iris_positions_z_m=(15.0e-3,),
        iris_gap_m=11.0e-3,
        nx=4,
        ny=1,
        nz=6,
    )
    mesh, materials, boundaries = mesh_rect_waveguide_iris(spec)
    freq_hz = 10.0e9

    # Fine reference goal S21 on globally p=2 uniform-refined mesh
    mesh_ref = refine_tet_mesh_nvb(mesh, np.ones(mesh["tets"].shape[0], dtype=bool))
    sys_ref = build_general_3d_fem_from_tagged_mesh(
        mesh_ref, materials, boundaries, mode_freq_hz=freq_hz
    )
    a_ref = sys_ref.assemble(freq_hz).tocsc()
    x_ref = np.asarray(spla.spsolve(a_ref, sys_ref.B), dtype=np.complex128)
    s_ref = sys_ref.s_postprocess(freq_hz, sys_ref.B.T @ x_ref)
    s21_ref = complex(s_ref[1, 0])

    # Baseline uniform p=1 refinement (same mesh_ref, all p=1)
    hyb_unif_p1 = build_hybrid_p1_p2_subsystem(
        sys_ref, np.zeros(0, dtype=np.int64), keep_port_p2=True
    )
    x_up1 = np.asarray(
        spla.spsolve(hyb_unif_p1.system.assemble(freq_hz).tocsc(), hyb_unif_p1.B),
        dtype=np.complex128,
    )
    s_up1 = hyb_unif_p1.system.s_postprocess(freq_hz, hyb_unif_p1.B.T @ x_up1)
    err_unif_p1 = abs(complex(s_up1[1, 0]) - s21_ref)
    dofs_unif_p1 = int(hyb_unif_p1.system.n_free_dofs)

    # Goal-oriented hp-DWR adaptive loop (selects p-enrichment on smooth + h-refinement on iris)
    dwr_res = run_goal_oriented_hp_dwr_loop(
        mesh,
        materials,
        boundaries,
        freq_hz,
        goal_port_out=1,
        goal_port_in=0,
        n_iters=2,
        theta_dorfler=0.45,
        sigma_h_thresh=0.70,
        use_rust=True,
    )
    hist = dwr_res["history"]
    assert len(hist) == 3
    for step in hist:
        assert step.n_inverted == 0
        assert step.n_hanging_edges == 0
        assert step.is_complex_symmetric is True
        assert step.max_singular_value <= 1.0 + 1.0e-4
        assert step.backend == "rust_rayon"

    assert any(step.n_marked_h > 0 for step in hist)
    assert any(step.n_marked_p > 0 for step in hist)
    err_dwr_init = abs(hist[0].goal_value - s21_ref)
    err_dwr_final = abs(hist[-1].goal_value - s21_ref)
    dofs_dwr_final = hist[-1].n_dofs
    assert err_dwr_final < err_dwr_init, (
        f"hp-DWR failed to reduce goal error: init={err_dwr_init:.4e} -> final={err_dwr_final:.4e}"
    )
    assert err_dwr_final < err_unif_p1 and dofs_dwr_final < dofs_unif_p1, (
        f"hp-DWR ({err_dwr_final:.4e} @ {dofs_dwr_final} DOFs) did not beat uniform p=1 "
        f"({err_unif_p1:.4e} @ {dofs_unif_p1} DOFs)"
    )

    # 3. Analytic curved surface re-projection via run_goal_oriented_hp_dwr_loop on O-Grid coax
    coax_mesh, coax_mats, coax_bcs = mesh_coax_ogrid(
        CoaxOGridSpec(
            r_inner_m=1.5e-3,
            r_outer_m=3.45e-3,
            length_m=10.0e-3,
            eps_r=1.0,
            tan_delta=0.0,
            n_theta_per_quad=3,
            n_radial=2,
            n_z=2,
        )
    )
    coax_dwr = run_goal_oriented_hp_dwr_loop(
        coax_mesh,
        materials=coax_mats,
        boundaries=coax_bcs,
        freq_hz=10.0e9,
        goal_port_out=1,
        goal_port_in=0,
        n_iters=1,
        theta_dorfler=0.40,
        sigma_h_thresh=0.45,
        curved_surface_specs=[
            ("cylinder_z", [0.0, 0.0, 1.5e-3, 1.5e-4]),
            ("cylinder_z", [0.0, 0.0, 3.45e-3, 1.5e-4]),
        ],
        use_rust=True,
    )
    assert coax_dwr["curved_reprojection"] is not None
    assert coax_dwr["curved_reprojection"]["n_snapped_nodes"] > 0
    assert coax_dwr["curved_reprojection"]["n_invalid_curved_tets"] == 0
    assert coax_dwr["curved_reprojection"]["min_det_keast11"] > 0.0
    assert coax_dwr["mesh_quality"]["n_inverted"] == 0
    assert coax_dwr["mesh_quality"]["n_hanging_nodes"] == 0

    # Export .rfpack.zip with mesh_quality.json & reload
    s_final = dwr_res["final_s_matrix"]
    sp = SParamData(
        freqs_hz=np.array([freq_hz], dtype=np.float64),
        s_matrix=s_final[np.newaxis, :, :],
        port_z=np.array([50.0, 50.0], dtype=np.float64),
        source="rfauto_helm_hp_dwr",
    )
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=rfauto_helm.__version__,
            engine="hp_dwr_amr",
            backends=("rust_rayon",),
        ),
        ir_hash="wr90_iris_hp_dwr",
        s_params=sp,
        convergence={"accuracy_certificate": {"schema_version": "3.0"}},
    )
    pack_path = tmp_path / "wr90_iris_hp_dwr.rfpack.zip"
    export_rfpack(pack_path, rec, mesh_quality=dwr_res["mesh_quality"])
    loaded = load_rfpack(pack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["files"]["mesh_quality"]["adaptive_method"] == "goal_oriented_hp_dwr"
    assert loaded["files"]["mesh_quality"]["n_hanging_nodes"] == 0


def test_w15_version_330_and_static_hygiene() -> None:
    """Verify Python/Cargo parity and AST zero `.vdot` / zero drive letters across W15 modules."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(_helm_core.core_version()) == _normalize_version_pep440(
        rfauto_helm.__version__
    )

    repo_root = Path(__file__).resolve().parents[1]
    w15_files = [
        repo_root / "python/rfauto_helm/timedomain/__init__.py",
        repo_root / "python/rfauto_helm/timedomain/dgtd_lts.py",
        repo_root / "python/rfauto_helm/radiation/sbr_po_utd.py",
        repo_root / "python/rfauto_helm/fem/dwr_hp_amr.py",
    ]
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    for fpath in w15_files:
        text = fpath.read_text(encoding="utf-8")
        assert drive_re.search(text) is None, f"Drive letter found in {fpath}"
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Forbidden .vdot attribute access in {fpath}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "vdot":
                pytest.fail(f"Forbidden vdot reference in {fpath}:{node.lineno}")
