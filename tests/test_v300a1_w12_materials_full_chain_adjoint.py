"""W12 (v3.0.0a1 / C-300-A1): MaterialSpec dispersion/Gradient SIBC & 6-link adjoints."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core, cli
from rfauto_helm.active.circuit_cosim import (
    HarmonicBalanceSolver,
    MultiPortHarmonicBalanceSolver,
)
from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_csr,
    assemble_curved_p2_nedelec_full_tensor_csr,
    build_p2_curved_geometry_nodes,
    curve_cylindrical_surface_nodes,
)
from rfauto_helm.fem.materials import (
    CausalHurayConductor,
    GradientRoughnessConductor,
    validate_material_passivity_causality,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_p3 import (
    assemble_nedelec_p3_condensed,
    assemble_nedelec_p3_condensed_full_tensor,
    extract_tet_p3_skeleton_dofs,
)
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.operators.dispersive import (
    DebyeModel,
    DjordjevicSarkarModel,
    DrudeModel,
    LorentzModel,
)
from rfauto_helm.fem.operators.sibc import HuraySIBC, LeontovichSIBC
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM
from rfauto_helm.multiphysics.electro_thermal import (
    project_em_losses_p2_to_thermal,
    solve_steady_state_thermal,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    evaluate_huygens_farfield,
    extract_huygens_currents_p2,
)
from rfauto_helm.solver.full_chain_adjoint import (
    assemble_huygens_farfield_operators_p2,
    compute_curved_p2_adjoint,
    compute_electro_thermal_adjoint,
    compute_farfield_directivity_adjoint,
    compute_harmonic_balance_adjoint,
    compute_multiport_hb_adjoint,
    compute_p3_condensed_adjoint,
    compute_port_excitation_adjoint,
    compute_sibc_conductor_adjoint,
)


def _solve_2port_s_at_freq(sys_3d, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    A = sys_3d.assemble(freq_hz).tocsc()
    X = np.asarray(spla.spsolve(A, sys_3d.B), dtype=np.complex128)
    if X.ndim == 1:
        X = X[:, np.newaxis]
    s_raw = sys_3d.B.T @ X
    return X, sys_3d.s_postprocess(freq_hz, s_raw)


def _build_small_wg_mesh() -> dict[str, object]:
    spec = RectWaveguideIrisSpec(
        a_m=22.86e-3,
        b_m=10.16e-3,
        length_m=16.0e-3,
        nx=4,
        ny=2,
        nz=4,
    )
    mesh, _, _ = mesh_rect_waveguide_iris(spec, hilbert_order=False)
    return mesh


# ---------------------------------------------------------------------------
# 1. Material Dispersion & Gradient Roughness SIBC Library + 3D Sweep Tests
# ---------------------------------------------------------------------------


def test_w12_gradient_roughness_and_passivity_auditor() -> None:
    freqs = np.linspace(2.0e9, 40.0e9, 25)
    smooth = LeontovichSIBC(sigma_s_per_m=5.8e7)
    grad0 = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=0.0)
    grad_tiny = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=1.0e-14)

    for f in (5.0e9, 10.0e9, 28.0e9):
        z_ref = smooth.eval_zs(f)
        z0 = grad0.eval_surface_impedance(f)
        zt = grad_tiny.eval_surface_impedance(f)
        assert abs(z0 - z_ref) / abs(z_ref) < 1e-6
        assert abs(zt - z_ref) / abs(z_ref) < 1e-6

    # Monotonic surface resistance increase & strict passivity vs rq_m at 10 GHz
    rq_vals = [0.0, 0.25e-6, 0.6e-6, 1.2e-6, 2.0e-6]
    rs_vals = []
    for rq in rq_vals:
        gm = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=rq)
        zs = gm.eval_surface_impedance(10.0e9)
        assert zs.real > 0.0 and zs.imag > 0.0
        rs_vals.append(zs.real)
    for i in range(len(rs_vals) - 1):
        assert rs_vals[i + 1] > rs_vals[i]

    # Validate all 4 dispersion models + all roughness models pass strict passivity/causality
    passive_models = [
        DjordjevicSarkarModel(eps_r_ref=3.6, tan_d_ref=0.008, f_ref_hz=10.0e9),
        DebyeModel(eps_inf=2.4, delta_eps=0.5, tau_s=8.0e-12),
        LorentzModel(eps_inf=2.2, delta_eps=0.35, f0_hz=18.0e9, gamma_hz=2.5e9),
        DrudeModel(eps_inf=4.0, fp_hz=6.0e9, gamma_hz=12.0e9),
        CausalHurayConductor(
            sigma_s_per_m=5.8e7,
            huray_radius_m=0.5e-6,
            huray_n_spheres=14.0,
            huray_tile_area_m2=25.0e-12,
        ),
        GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=0.8e-6),
        HuraySIBC(sigma_s_per_m=5.8e7, snowball_radii_m=(0.5e-6,), snowball_counts=(12,)),
        LeontovichSIBC(sigma_s_per_m=5.8e7),
    ]
    for m in passive_models:
        rep = validate_material_passivity_causality(m, freqs)
        assert rep["ok"], f"{type(m).__name__} failed passivity check: {rep}"
        assert rep["violations"] == []

    # Active / negative-loss negative controls MUST be rejected without clamping
    bad_models = [
        MaterialSpec(eps_r=3.5, tan_delta=-0.01),
        DebyeModel(eps_inf=2.4, delta_eps=-0.2, tau_s=5.0e-12),
        LorentzModel(eps_inf=2.2, delta_eps=0.3, f0_hz=15.0e9, gamma_hz=-1.0e9),
        GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=-0.5e-6),
    ]
    for bm in bad_models:
        rep_bad = validate_material_passivity_causality(bm, freqs)
        assert not rep_bad["ok"], f"Expected non-passive rejection for {bm}"
        assert len(rep_bad["violations"]) >= 1


def test_w12_3d_dispersive_and_gradient_sibc_waveguide_sweeps() -> None:
    mesh = _build_small_wg_mesh()
    freqs = [8.5e9, 10.0e9, 11.5e9]

    # Verify ALL 4 dispersion models wired into MaterialSpec -> 3D p=2 sweep remain strictly passive
    disp_cases = [
        ("ds", DjordjevicSarkarModel(eps_r_ref=1.35, tan_d_ref=0.012, f_ref_hz=10.0e9)),
        ("debye", DebyeModel(eps_inf=1.15, delta_eps=0.25, tau_s=12.0e-12)),
        ("lorentz", LorentzModel(eps_inf=1.10, delta_eps=0.18, f0_hz=22.0e9, gamma_hz=3.0e9)),
        ("drude_dict", {"kind": "drude", "eps_inf": 2.2, "fp_hz": 3.5e9, "gamma_hz": 12.0e9}),
    ]
    for label, dmod in disp_cases:
        mats = {1: MaterialSpec(dispersion_model=dmod)}
        bcs = {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        }
        sys_d = build_general_3d_fem_from_tagged_mesh(
            mesh, mats, bcs, name=f"wg_{label}", mode_freq_hz=10.0e9
        )
        assert len(sys_d.disp_groups) == 1
        for f in freqs:
            _, s_mat = _solve_2port_s_at_freq(sys_d, f)
            smax = float(np.linalg.svd(s_mat, compute_uv=False)[0])
            assert smax <= 1.0 + 1e-4, f"{label} non-passive at {f}: sigma_max={smax}"
            assert abs(s_mat[1, 0]) < 0.9995, f"{label} expected dielectric attenuation"

    # Verify Gradient SIBC roughness monotonic conductor loss in 3D p=2 waveguide
    il_db_list = []
    for rq in (0.0, 0.5e-6, 1.5e-6):
        grad_c = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=rq)
        mats_s = {1: MaterialSpec(eps_r=1.0, roughness_model=grad_c)}
        # Leave BoundarySpec.roughness_model=None to also verify MaterialSpec.roughness_model!
        bcs_s = {
            10: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        }
        sys_s = build_general_3d_fem_from_tagged_mesh(
            mesh, mats_s, bcs_s, name=f"wg_grad_{rq}", mode_freq_hz=10.0e9
        )
        _, s_mat = _solve_2port_s_at_freq(sys_s, 10.0e9)
        smax = float(np.linalg.svd(s_mat, compute_uv=False)[0])
        assert smax <= 1.0 + 1e-4
        il_db = float(-20.0 * np.log10(max(abs(s_mat[1, 0]), 1e-30)))
        il_db_list.append(il_db)
    assert il_db_list[0] > 0.0
    assert il_db_list[1] > il_db_list[0]
    assert il_db_list[2] > il_db_list[1]


# ---------------------------------------------------------------------------
# 2. Link 1: Port Excitation & Observation Derivative Adjoint (dB, dC, dD)
# ---------------------------------------------------------------------------


def test_w12_chain1_port_excitation_observation_adjoint() -> None:
    mesh = _build_small_wg_mesh()
    mats = {1: MaterialSpec(eps_r=1.2, tan_delta=0.01)}
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0),
        12: BoundarySpec(kind="waveport", port_index=1),
    }
    sys_wg = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=10.0e9)
    f0 = 10.0e9
    A0 = sys_wg.assemble(f0).tocsr()
    B0 = sys_wg.B.copy()
    M0 = sys_wg.M.copy()

    # Smooth parameter theta perturbs BOTH interior permittivity AND port modal profile/scale
    rng = np.random.default_rng(1201)
    dB_dir = (rng.standard_normal(B0.shape) + 0.3j * rng.standard_normal(B0.shape)) * (
        0.15 * float(np.linalg.norm(B0)) / np.sqrt(B0.size)
    )
    dC_dir = (rng.standard_normal(B0.shape) - 0.25j * rng.standard_normal(B0.shape)) * (
        0.15 * float(np.linalg.norm(B0)) / np.sqrt(B0.size)
    )
    k0 = 2.0 * np.pi * f0 / C0_M_PER_S
    beta0 = complex(sys_wg._port_betas_at(f0)[0])
    d_beta = 0.08 * beta0

    def _eval_s(theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        A_t = (A0 - (k0**2) * theta * M0).tocsc()
        B_t = B0 + theta * dB_dir
        C_t = B0 + theta * dC_dir
        X_t = np.asarray(spla.spsolve(A_t, B_t), dtype=np.complex128)
        scale_t = 2.0j * (beta0 + theta * d_beta)
        D_t = -np.eye(2, dtype=np.complex128) + (0.05j * theta) * np.eye(2, dtype=np.complex128)
        S_t = D_t + scale_t * (C_t.T @ X_t)
        return A_t, B_t, X_t, S_t

    _, _, X0, _ = _eval_s(0.0)
    h = 1e-6
    _, _, _, Sp = _eval_s(+h)
    _, _, _, Sm = _eval_s(-h)
    dS_fd = (Sp - Sm) / (2.0 * h)

    res = compute_port_excitation_adjoint(
        A0,
        B0,
        B0,
        X0,
        -(k0**2) * M0,
        dB_dtheta=dB_dir,
        dC_dtheta=dC_dir,
        dD_dtheta=0.05j * np.eye(2, dtype=np.complex128),
        obs_scale=2.0j * beta0,
        d_obs_scale_dtheta=2.0j * d_beta,
    )
    rel_err = float(np.linalg.norm(res["dS"] - dS_fd) / np.linalg.norm(dS_fd))
    omit_err = float(np.linalg.norm(res["dS_without_port_terms"] - dS_fd) / np.linalg.norm(dS_fd))
    assert rel_err < 1e-8, f"Chain 1 port adjoint error too large: {rel_err}"
    assert omit_err > 1e-2, f"Negative control should fail when omitting dB/dC: {omit_err}"


# ---------------------------------------------------------------------------
# 3. Link 2A & 2B: Curved P2 Geometry + p=3 Unsymmetric Static Condensation
# ---------------------------------------------------------------------------


def test_w12_chain2a_curved_p2_geometry_adjoint() -> None:
    verts, tets = build_graded_tet_box(
        np.linspace(-4e-3, 4e-3, 3),
        np.linspace(-4e-3, 4e-3, 3),
        np.linspace(0.0, 6e-3, 3),
    )
    v10_base, t10 = build_p2_curved_geometry_nodes(verts, tets)
    curve_cylindrical_surface_nodes(v10_base, (0.0, 0.0), 4.0e-3, tol_rel=0.35)
    # Smooth radial curved-node perturbation velocity dv10 (ONLY curved mid-edge nodes moved!)
    dv10 = np.zeros_like(v10_base)
    n_corner = verts.shape[0]
    for i in range(n_corner, v10_base.shape[0]):
        rho = float(np.hypot(v10_base[i, 0], v10_base[i, 1]))
        if rho > 1e-6:
            dv10[i, 0] = v10_base[i, 0] / rho
            dv10[i, 1] = v10_base[i, 1] / rho

    _, _, _, _, n_dofs = extract_tet_p2_dofs(t10[:, :4])
    free_dofs = np.arange(0, n_dofs, dtype=np.int64)
    # Non-reciprocal gyrotropic ferrite tensor + loss to simultaneously test A^T != A!
    eps_t = np.diag([2.5 - 0.12j, 2.5 - 0.12j, 2.5 - 0.12j])
    imu_t = np.array(
        [[1.0, 0.22j, 0.0], [-0.22j, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128
    )
    k0 = 2.0 * np.pi * 12.0e9 / C0_M_PER_S
    rng = np.random.default_rng(1202)
    B = rng.standard_normal((n_dofs, 2)) + 0.2j * rng.standard_normal((n_dofs, 2))
    C = rng.standard_normal((n_dofs, 2)) - 0.1j * rng.standard_normal((n_dofs, 2))

    def _eval_curved(theta: float) -> tuple[object, np.ndarray, np.ndarray]:
        v_cur = v10_base + theta * dv10
        K, M, _, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
            v_cur, t10, eps_tensor=eps_t, inv_mu_tensor=imu_t, use_rust=True
        )
        A = (K - (k0**2) * M).tocsc()
        X = np.asarray(spla.spsolve(A, B), dtype=np.complex128)
        return A, X, C.T @ X

    A0, X0, _ = _eval_curved(0.0)
    h = 1e-7
    _, _, Sp = _eval_curved(+h)
    _, _, Sm = _eval_curved(-h)
    dS_fd = (Sp - Sm) / (2.0 * h)

    res = compute_curved_p2_adjoint(
        v10_base,
        t10,
        k0,
        free_dofs,
        A0,
        B,
        C,
        X0,
        d_verts10=dv10,
        eps_tensor=eps_t,
        inv_mu_tensor=imu_t,
    )
    assert not res["is_reciprocal"]
    assert res["used_transposed_adjoint"]
    rel_err = float(np.linalg.norm(res["dS"] - dS_fd) / np.linalg.norm(dS_fd))
    assert rel_err < 1e-7, f"Chain 2A curved P2 adjoint error: {rel_err}"

    # Also verify isotropic curved P2 path
    K_iso, M_iso, _, _, _ = assemble_curved_p2_nedelec_csr(
        v10_base, t10, eps_r=2.2 - 0.05j, inv_mu_r=1.0, use_rust=True
    )
    A_iso = (K_iso - (k0**2) * M_iso).tocsc()
    X_iso = np.asarray(spla.spsolve(A_iso, B), dtype=np.complex128)
    Kp, Mp, _, _, _ = assemble_curved_p2_nedelec_csr(
        v10_base + h * dv10, t10, eps_r=2.2 - 0.05j, inv_mu_r=1.0, use_rust=True
    )
    Km, Mm, _, _, _ = assemble_curved_p2_nedelec_csr(
        v10_base - h * dv10, t10, eps_r=2.2 - 0.05j, inv_mu_r=1.0, use_rust=True
    )
    Sp_i = B.T @ np.asarray(spla.spsolve((Kp - (k0**2) * Mp).tocsc(), B), dtype=np.complex128)
    Sm_i = B.T @ np.asarray(spla.spsolve((Km - (k0**2) * Mm).tocsc(), B), dtype=np.complex128)
    dS_iso_fd = (Sp_i - Sm_i) / (2.0 * h)
    res_iso = compute_curved_p2_adjoint(
        v10_base, t10, k0, free_dofs, A_iso, B, B, X_iso, d_verts10=dv10, eps_tensor=2.2 - 0.05j
    )
    assert res_iso["is_reciprocal"] and res_iso["used_reciprocal_shortcut"]
    rel_err_iso = float(np.linalg.norm(res_iso["dS"] - dS_iso_fd) / np.linalg.norm(dS_iso_fd))
    assert rel_err_iso < 1e-7


def test_w12_chain2b_p3_static_condensation_adjoint_reciprocal_and_ferrite() -> None:
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, 8e-3, 2),
        np.linspace(0.0, 6e-3, 2),
        np.linspace(0.0, 7e-3, 2),
    )
    k0 = 2.0 * np.pi * 11.0e9 / C0_M_PER_S
    # Interior / stretch vertex perturbation velocity
    dverts = np.zeros_like(verts)
    dverts[:, 2] = verts[:, 2] / 7e-3  # axial stretch

    # Apply physical sidewall PEC BCs on x={0, 8mm} and y={0, 6mm}
    edges, faces, _, _, n_s = extract_tet_p3_skeleton_dofs(tets)
    tol = 1e-9
    n_e, n_f = len(edges), len(faces)
    pec_set: set[int] = set()
    for i, (a, b) in enumerate(edges):
        xa, xb = float(verts[a, 0]), float(verts[b, 0])
        ya, yb = float(verts[a, 1]), float(verts[b, 1])
        on_wall = (
            (xa < tol and xb < tol)
            or (xa > 8e-3 - tol and xb > 8e-3 - tol)
            or (ya < tol and yb < tol)
            or (ya > 6e-3 - tol and yb > 6e-3 - tol)
        )
        if on_wall:
            pec_set.update([i, n_e + i, 2 * n_e + i])
    for i, (a, b, c) in enumerate(faces):
        pts_f = verts[[a, b, c]]
        on_wall = (
            float(pts_f[:, 0].max()) < tol
            or float(pts_f[:, 0].min()) > 8e-3 - tol
            or float(pts_f[:, 1].max()) < tol
            or float(pts_f[:, 1].min()) > 6e-3 - tol
        )
        if on_wall:
            pec_set.update(
                [
                    3 * n_e + 2 * i,
                    3 * n_e + 2 * i + 1,
                    3 * n_e + 2 * n_f + 3 * i,
                    3 * n_e + 2 * n_f + 3 * i + 1,
                    3 * n_e + 2 * n_f + 3 * i + 2,
                ]
            )
    free_dofs = np.array([i for i in range(n_s) if i not in pec_set], dtype=np.int64)
    n_free = int(free_dofs.size)

    # (a) Reciprocal p=3 geometry perturbation
    op0 = assemble_nedelec_p3_condensed(verts, tets, k0, eps_r=2.4 - 0.15j, use_rust=True)
    A0_f = op0.A_condensed[free_dofs, :][:, free_dofs].tocsc()
    rng = np.random.default_rng(1203)
    B = rng.standard_normal((n_free, 2)) + 0.15j * rng.standard_normal((n_free, 2))
    X0 = np.asarray(spla.spsolve(A0_f, B), dtype=np.complex128)

    h = 1e-7
    opp = assemble_nedelec_p3_condensed(
        verts + h * dverts, tets, k0, eps_r=2.4 - 0.15j, use_rust=True
    )
    opm = assemble_nedelec_p3_condensed(
        verts - h * dverts, tets, k0, eps_r=2.4 - 0.15j, use_rust=True
    )
    Ap_f = opp.A_condensed[free_dofs, :][:, free_dofs].tocsc()
    Am_f = opm.A_condensed[free_dofs, :][:, free_dofs].tocsc()
    Sp = B.T @ np.asarray(spla.spsolve(Ap_f, B), dtype=np.complex128)
    Sm = B.T @ np.asarray(spla.spsolve(Am_f, B), dtype=np.complex128)
    dS_fd = (Sp - Sm) / (2.0 * h)

    res_rec = compute_p3_condensed_adjoint(
        verts, tets, k0, free_dofs, A0_f, B, B, X0,
        eps_tensor=2.4 - 0.15j, d_vertices=dverts,
    )
    assert res_rec["is_reciprocal"] and res_rec["used_reciprocal_shortcut"]
    rel_rec = float(np.linalg.norm(res_rec["dS"] - dS_fd) / np.linalg.norm(dS_fd))
    assert rel_rec < 1e-7, f"Chain 2B reciprocal p=3 adjoint err: {rel_rec}"

    # (b) Non-reciprocal Polder ferrite p=3 unsymmetric Schur complement adjoint
    eps_f = np.diag([3.0 - 0.18j, 3.0 - 0.18j, 3.0 - 0.18j])
    imu_f = np.array(
        [[1.0, 0.35j, 0.0], [-0.35j, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128
    )
    d_imu_f = np.array(
        [[0.0, 1.0j, 0.0], [-1.0j, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.complex128
    )
    opf0 = assemble_nedelec_p3_condensed_full_tensor(
        verts, tets, k0, eps_tensor=eps_f, inv_mu_tensor=imu_f, use_rust=True
    )
    Af0 = opf0.A_condensed[free_dofs, :][:, free_dofs].tocsc()
    Xf0 = np.asarray(spla.spsolve(Af0, B), dtype=np.complex128)
    hf = 1e-6
    opfp = assemble_nedelec_p3_condensed_full_tensor(
        verts, tets, k0, eps_tensor=eps_f, inv_mu_tensor=imu_f + hf * d_imu_f, use_rust=True
    )
    opfm = assemble_nedelec_p3_condensed_full_tensor(
        verts, tets, k0, eps_tensor=eps_f, inv_mu_tensor=imu_f - hf * d_imu_f, use_rust=True
    )
    Spf = B.T @ np.asarray(
        spla.spsolve(opfp.A_condensed[free_dofs, :][:, free_dofs].tocsc(), B),
        dtype=np.complex128,
    )
    Smf = B.T @ np.asarray(
        spla.spsolve(opfm.A_condensed[free_dofs, :][:, free_dofs].tocsc(), B),
        dtype=np.complex128,
    )
    dSf_fd = (Spf - Smf) / (2.0 * hf)

    res_nr = compute_p3_condensed_adjoint(
        verts, tets, k0, free_dofs, Af0, B, B, Xf0,
        eps_tensor=eps_f, inv_mu_tensor=imu_f, d_inv_mu_tensor=d_imu_f,
    )
    assert not res_nr["is_reciprocal"]
    assert res_nr["used_transposed_adjoint"]
    rel_nr = float(np.linalg.norm(res_nr["dS"] - dSf_fd) / np.linalg.norm(dSf_fd))
    assert rel_nr < 1e-7, f"Chain 2B non-reciprocal ferrite p=3 adjoint err: {rel_nr}"

    # Negative control: wrongly assuming reciprocal Y = X on non-reciprocal p=3 MUST fail!
    dS_wrong = -(Xf0.T @ (res_nr["dA_free"] @ Xf0))
    wrong_err = float(np.linalg.norm(dS_wrong - dSf_fd) / np.linalg.norm(dSf_fd))
    assert wrong_err > 1e-2, f"Expected reciprocal shortcut to fail on ferrite p=3: {wrong_err}"


# ---------------------------------------------------------------------------
# 4. Link 3: SIBC Conductor Surface-Impedance Adjoint (Gradient & Huray)
# ---------------------------------------------------------------------------


def test_w12_chain3_sibc_conductor_adjoints() -> None:
    mesh = _build_small_wg_mesh()
    f0 = 10.0e9
    mats = {1: MaterialSpec(eps_r=1.0)}

    def _build_and_solve(cond_model):
        bcs = {
            10: BoundarySpec(kind="sibc", roughness_model=cond_model),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        }
        sys_s = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=f0)
        X, S = _solve_2port_s_at_freq(sys_s, f0)
        return sys_s, X, S

    # (a) GradientRoughnessConductor: dS/dsigma and dS/dRq
    sig0, rq0 = 5.8e7, 0.8e-6
    gm0 = GradientRoughnessConductor(sigma_s_per_m=sig0, rq_m=rq0)
    sys_g, X_g, _ = _build_and_solve(gm0)
    A_g = sys_g.assemble(f0)
    M_sibc_g = sys_g.sibc_groups[0][1]
    betas = sys_g._port_betas_at(f0)
    obs_sc = 2.0j * betas

    # dS / d(sigma_s_per_m)
    hs = sig0 * 1e-4
    _, _, Sp_s = _build_and_solve(GradientRoughnessConductor(sigma_s_per_m=sig0 + hs, rq_m=rq0))
    _, _, Sm_s = _build_and_solve(GradientRoughnessConductor(sigma_s_per_m=sig0 - hs, rq_m=rq0))
    dS_sig_fd = (Sp_s - Sm_s) / (2.0 * hs)
    res_sig = compute_sibc_conductor_adjoint(
        A_g, M_sibc_g, sys_g.B, sys_g.B, X_g, gm0, f0, "sigma_s_per_m", obs_scale=obs_sc
    )
    err_sig = float(np.linalg.norm(res_sig["dS"] - dS_sig_fd) / np.linalg.norm(dS_sig_fd))
    assert err_sig < 1e-6, f"Gradient dS/dsigma error: {err_sig}"

    # dS / d(rq_m)
    hr = rq0 * 1e-4
    _, _, Sp_r = _build_and_solve(GradientRoughnessConductor(sigma_s_per_m=sig0, rq_m=rq0 + hr))
    _, _, Sm_r = _build_and_solve(GradientRoughnessConductor(sigma_s_per_m=sig0, rq_m=rq0 - hr))
    dS_rq_fd = (Sp_r - Sm_r) / (2.0 * hr)
    res_rq = compute_sibc_conductor_adjoint(
        A_g, M_sibc_g, sys_g.B, sys_g.B, X_g, gm0, f0, "rq_m", obs_scale=obs_sc
    )
    err_rq = float(np.linalg.norm(res_rq["dS"] - dS_rq_fd) / np.linalg.norm(dS_rq_fd))
    assert err_rq < 1e-6, f"Gradient dS/dRq error: {err_rq}"

    # (b) CausalHurayConductor: dS/d(huray_radius_m) and dS/d(sigma_s_per_m)
    a0 = 0.55e-6
    hm0 = CausalHurayConductor(
        sigma_s_per_m=sig0, huray_radius_m=a0, huray_n_spheres=14.0, huray_tile_area_m2=25.0e-12
    )
    sys_h, X_h, _ = _build_and_solve(hm0)
    A_h = sys_h.assemble(f0)
    M_sibc_h = sys_h.sibc_groups[0][1]
    ha = a0 * 1e-4
    _, _, Sp_a = _build_and_solve(
        CausalHurayConductor(
            sigma_s_per_m=sig0,
            huray_radius_m=a0 + ha,
            huray_n_spheres=14.0,
            huray_tile_area_m2=25.0e-12,
        )
    )
    _, _, Sm_a = _build_and_solve(
        CausalHurayConductor(
            sigma_s_per_m=sig0,
            huray_radius_m=a0 - ha,
            huray_n_spheres=14.0,
            huray_tile_area_m2=25.0e-12,
        )
    )
    dS_a_fd = (Sp_a - Sm_a) / (2.0 * ha)
    res_a = compute_sibc_conductor_adjoint(
        A_h, M_sibc_h, sys_h.B, sys_h.B, X_h, hm0, f0, "huray_radius_m", obs_scale=obs_sc
    )
    err_a = float(np.linalg.norm(res_a["dS"] - dS_a_fd) / np.linalg.norm(dS_a_fd))
    assert err_a < 1e-6, f"Huray dS/da error: {err_a}"


# ---------------------------------------------------------------------------
# 5. Link 4: Far-Field Radiation Intensity & Directivity Adjoint (Huygens NTFF)
# ---------------------------------------------------------------------------


def test_w12_chain4_farfield_directivity_adjoint() -> None:
    # Compact 3x3x3 open-boundary ABC + closed Huygens radiating resonator (162 tets, <0.5s)
    xs = np.array([-8.0e-3, -2.5e-3, 2.5e-3, 8.0e-3], dtype=np.float64)
    ys = np.array([-8.0e-3, -2.5e-3, 2.5e-3, 8.0e-3], dtype=np.float64)
    zs = np.array([-8.0e-3, -2.5e-3, 2.5e-3, 8.0e-3], dtype=np.float64)
    verts, tets = build_graded_tet_box(xs, ys, zs)
    cens = verts[tets].mean(axis=1)
    # Off-center dielectric resonator block (tag=2) inside airbox (tag=1) breaks symmetry
    in_diel = (
        (cens[:, 0] >= -2.5e-3)
        & (cens[:, 0] <= 2.5e-3)
        & (cens[:, 1] >= -2.5e-3)
        & (cens[:, 1] <= 2.5e-3)
        & (cens[:, 2] >= -2.5e-3)
        & (cens[:, 2] <= 2.5e-3)
    )
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)
    tet_tags[in_diel] = 2

    tol = 1e-9
    abc_tris: list[list[int]] = []
    port_tris: list[list[int]] = []
    seen_port: set[tuple[int, int, int]] = set()
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            on_outer = (
                np.all(np.abs(pt[:, 0] + 8.0e-3) <= tol)
                or np.all(np.abs(pt[:, 0] - 8.0e-3) <= tol)
                or np.all(np.abs(pt[:, 1] + 8.0e-3) <= tol)
                or np.all(np.abs(pt[:, 1] - 8.0e-3) <= tol)
                or np.all(np.abs(pt[:, 2] + 8.0e-3) <= tol)
                or np.all(np.abs(pt[:, 2] - 8.0e-3) <= tol)
            )
            if on_outer:
                abc_tris.append(tri)
            elif (
                np.all(np.abs(pt[:, 0] + 2.5e-3) <= tol)
                and np.all(pt[:, 1] >= -2.5e-3 - tol)
                and np.all(pt[:, 1] <= 2.5e-3 + tol)
                and np.all(pt[:, 2] >= -2.5e-3 - tol)
                and np.all(pt[:, 2] <= 2.5e-3 + tol)
            ):
                sk = tuple(sorted(tri))
                if sk not in seen_port:
                    seen_port.add(sk)
                    port_tris.append(tri)

    tris_all = np.asarray(abc_tris + port_tris, dtype=np.int64)
    tri_tags = np.asarray([14] * len(abc_tris) + [11] * len(port_tris), dtype=np.int64)
    huygens_tris = np.asarray(abc_tris, dtype=np.int64)
    huygens_cen = np.zeros(3, dtype=np.float64)
    assert huygens_tris.shape[0] > 0 and len(port_tris) > 0

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": tris_all,
        "tri_tags": tri_tags,
    }
    mats = {
        1: MaterialSpec(eps_r=1.0),
        2: MaterialSpec(eps_r=3.2, tan_delta=0.02),
    }
    bcs = {
        11: BoundarySpec(
            kind="lumped_port",
            port_index=0,
            z_ref_ohm=50.0,
            lumped_width_m=5.0e-3,
            lumped_height_m=5.0e-3,
            port_axis_dir=(0.0, 0.0, 1.0),
        ),
        14: BoundarySpec(kind="abc"),
    }
    f0 = 10.0e9
    k0 = 2.0 * np.pi * f0 / C0_M_PER_S
    sys_p = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=f0)

    # Gauss-Legendre sphere quadrature (cos(theta) in [-1, 1], uniform phi)
    n_th, n_ph = 6, 8
    mu_gl, w_gl = np.polynomial.legendre.leggauss(n_th)
    th_1d = np.arccos(mu_gl)
    ph_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    dphi = 2.0 * np.pi / n_ph
    th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
    w_om = np.repeat(w_gl * dphi, n_ph)
    th_flat = th_g.ravel()
    ph_flat = ph_g.ravel()
    # Include an off-axis target direction so directivity sensitivity wrt substrate eps_r is rich
    target_idx = 1

    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    _, _, elem_dofs, elem_signs, n_dofs_full = extract_tet_p2_dofs(tets)
    imu_diag = np.ones((tets.shape[0], 3), dtype=np.complex128)

    ff_ops = assemble_huygens_farfield_operators_p2(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        imu_diag,
        sys_p.free_dofs,
        huygens_tris,
        f0,
        th_flat,
        ph_flat,
        quadrature_order=7,
        outward_center=huygens_cen,
    )
    L_th, L_ph = ff_ops["L_theta"], ff_ops["L_phi"]

    # Verify linear operator (L_th, L_ph) matches Huygens extraction + NTFF evaluation
    A0 = sys_p.assemble(f0).tocsc()
    X0 = np.asarray(spla.spsolve(A0, sys_p.B[:, 0]), dtype=np.complex128).ravel()
    sol_full = np.zeros(n_dofs_full, dtype=np.complex128)
    sol_full[sys_p.free_dofs] = X0[: sys_p.free_dofs.size]
    pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        imu_diag,
        sol_full,
        huygens_tris,
        f0,
        quadrature_order=7,
        outward_center=huygens_cen,
    )
    ff_ref = evaluate_huygens_farfield(pos, nrm, wts, e_t, h_t, f0, th_flat, ph_flat)
    e_th_err = np.linalg.norm(L_th @ X0 - ff_ref.e_theta) / max(
        float(np.linalg.norm(ff_ref.e_theta)), 1e-30
    )
    e_ph_err = np.linalg.norm(L_ph @ X0 - ff_ref.e_phi) / max(
        float(np.linalg.norm(ff_ref.e_phi)), 1e-30
    )
    assert float(e_th_err) < 1e-12
    assert float(e_ph_err) < 1e-12

    # Build exact unit substrate mass matrix M_sub_free for d(eps_sub) perturbation
    sub_mask = (tet_tags == 2).astype(np.float64)
    ed_sub = np.repeat(sub_mask[:, np.newaxis], 3, axis=1)
    o_sub = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        np.ascontiguousarray(verts),
        np.ascontiguousarray(tets),
        np.ascontiguousarray(elem_dofs, dtype=np.int64),
        np.ascontiguousarray(elem_signs, dtype=np.float64),
        int(n_dofs_full),
        np.ascontiguousarray(ed_sub, dtype=np.float64),
        np.zeros_like(ed_sub),
        np.zeros_like(ed_sub),
        np.zeros_like(ed_sub),
    )
    from scipy import sparse

    M_sub_full = sparse.csr_matrix(
        (o_sub["m_re"] + 1j * o_sub["m_im"], o_sub["indices"], o_sub["indptr"]),
        shape=(n_dofs_full, n_dofs_full),
    )
    M_sub_free = M_sub_full[sys_p.free_dofs, :][:, sys_p.free_dofs].tocsr()
    dA_deps = -(k0**2) * M_sub_free

    adj_ff = compute_farfield_directivity_adjoint(
        A0, X0, dA_deps, L_th, L_ph, w_om, target_idx
    )

    def _eval_ff_metrics(d_eps: float) -> tuple[float, float, float]:
        At = (A0 + d_eps * dA_deps).tocsc()
        Xt = np.asarray(spla.spsolve(At, sys_p.B[:, 0]), dtype=np.complex128).ravel()
        eth = L_th @ Xt
        eph = L_ph @ Xt
        u = (np.abs(eth) ** 2 + np.abs(eph) ** 2) / (2.0 * ETA0_OHM)
        p_rad = float(np.sum(w_om * u))
        d_lin = float(4.0 * np.pi * u[target_idx] / p_rad)
        d_dbi = float(10.0 * np.log10(d_lin))
        return float(u[target_idx]), d_lin, d_dbi

    h = 1e-5
    up, dlp, ddbp = _eval_ff_metrics(+h)
    um, dlm, ddbm = _eval_ff_metrics(-h)
    du_fd = (up - um) / (2.0 * h)
    ddl_fd = (dlp - dlm) / (2.0 * h)
    ddbi_fd = (ddbp - ddbm) / (2.0 * h)

    err_u = abs(adj_ff["d_u_target_dtheta"] - du_fd) / max(abs(du_fd), 1e-30)
    err_dl = abs(adj_ff["d_directivity_linear_dtheta"] - ddl_fd) / max(abs(ddl_fd), 1e-30)
    err_dbi = abs(adj_ff["d_directivity_dbi_dtheta"] - ddbi_fd) / max(abs(ddbi_fd), 1e-30)
    assert err_u < 1e-7, f"Chain 4 dU/deps err={err_u}"
    assert err_dl < 1e-7, f"Chain 4 dD_lin/deps err={err_dl}"
    assert err_dbi < 1e-7, f"Chain 4 dD_dBi/deps err={err_dbi}"


# ---------------------------------------------------------------------------
# 6. Link 5: Steady-State Coupled Electro-Thermal Adjoint
# ---------------------------------------------------------------------------


def test_w12_chain5_electro_thermal_coupled_adjoint() -> None:
    mesh = _build_small_wg_mesh()
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    _, _, elem_dofs, elem_signs, n_dofs_full = extract_tet_p2_dofs(tets)

    f0 = 10.0e9
    k0 = 2.0 * np.pi * f0 / C0_M_PER_S
    eps_re0 = 1.6
    eps_loss0 = 0.08  # -Im(eps_r)
    k_th0 = np.full(tets.shape[0], 1.5, dtype=np.float64)
    h_conv0 = 35.0
    p_scale = 2.0e6
    beta_lse = 0.2

    # Dirichlet heatsink on z = 0 port face + Robin convection on PEC sidewalls
    dir_nodes = np.unique(tris[tri_tags == 11].ravel())
    conv_tris = tris[tri_tags == 10]

    def _build_sys_and_eval(eps_re: float, eps_loss: float, k_th_val: float, h_c: float):
        mats = {1: MaterialSpec(eps_r=eps_re, tan_delta=eps_loss / eps_re)}
        bcs = {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        }
        sys_t = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=f0)
        A = sys_t.assemble(f0).tocsc()
        X = np.asarray(spla.spsolve(A, sys_t.B[:, 0]), dtype=np.complex128).ravel()
        sol_full = np.zeros(n_dofs_full, dtype=np.complex128)
        sol_full[sys_t.free_dofs] = X[: sys_t.free_dofs.size]
        eps_diag = np.full((tets.shape[0], 3), complex(eps_re, -eps_loss), dtype=np.complex128)
        imu_diag = np.ones((tets.shape[0], 3), dtype=np.complex128)
        losses = project_em_losses_p2_to_thermal(
            verts, tets, elem_dofs, elem_signs, eps_diag, imu_diag, sol_full, f0,
            field_power_scale=p_scale,
        )
        T_n, _ = solve_steady_state_thermal(
            verts, tets, np.full(tets.shape[0], k_th_val), losses["q_vol_w_per_m3"],
            dirichlet_nodes=dir_nodes, t_ambient_c=25.0, conv_tris=conv_tris, h_conv=h_c,
        )
        tmax = float(np.max(T_n))
        j_lse = tmax + float(np.log(np.sum(np.exp(beta_lse * (T_n - tmax))))) / beta_lse
        return sys_t, A, X, eps_diag, j_lse

    sys0, A0, X0, eps_d0, j0 = _build_sys_and_eval(eps_re0, eps_loss0, 1.5, h_conv0)
    # Unit volume mass matrix M_unit_free for dA/d(eps_re) and dA/d(eps_loss)
    M_unit_free = sys0.M / complex(eps_re0, -eps_loss0)

    # (a) Pure coupled EM->Thermal path: theta = Re(eps_r) (direct thermal term == 0!)
    h_er = 1e-5
    # Keep port mode fixed at baseline so only volume eps_r varies (matches dA = -k0^2 M_unit)
    def _eval_j_fixed_ports(d_er: float, d_el: float, d_kt: float, d_hc: float) -> float:
        At = (A0 - (k0**2) * complex(d_er, -d_el) * M_unit_free).tocsc()
        Xt = np.asarray(spla.spsolve(At, sys0.B[:, 0]), dtype=np.complex128).ravel()
        sol_f = np.zeros(n_dofs_full, dtype=np.complex128)
        sol_f[sys0.free_dofs] = Xt[: sys0.free_dofs.size]
        ed_val = complex(eps_re0 + d_er, -(eps_loss0 + d_el))
        ed = np.full((tets.shape[0], 3), ed_val, dtype=np.complex128)
        losses = project_em_losses_p2_to_thermal(
            verts, tets, elem_dofs, elem_signs, ed, np.ones_like(ed), sol_f, f0,
            field_power_scale=p_scale,
        )
        T_n, _ = solve_steady_state_thermal(
            verts, tets, np.full(tets.shape[0], 1.5 + d_kt), losses["q_vol_w_per_m3"],
            dirichlet_nodes=dir_nodes, t_ambient_c=25.0, conv_tris=conv_tris, h_conv=h_conv0 + d_hc,
        )
        tmax = float(np.max(T_n))
        return tmax + float(np.log(np.sum(np.exp(beta_lse * (T_n - tmax))))) / beta_lse

    dj_er_fd = (
        _eval_j_fixed_ports(+h_er, 0.0, 0.0, 0.0) - _eval_j_fixed_ports(-h_er, 0.0, 0.0, 0.0)
    ) / (2.0 * h_er)
    adj_er = compute_electro_thermal_adjoint(
        verts, tets, elem_dofs, elem_signs, sys0.free_dofs, A0, X0, eps_d0, f0, k_th0,
        dA_em_free=-(k0**2) * M_unit_free,
        dirichlet_nodes=dir_nodes, conv_tris=conv_tris, h_conv=h_conv0,
        field_power_scale=p_scale, objective="logsumexp_hotspot", hotspot_beta=beta_lse,
    )
    assert abs(adj_er["objective_value"] - j0) < 1e-12
    assert abs(adj_er["direct_thermal_term"]) == 0.0
    err_er = abs(adj_er["dJ_dtheta"] - dj_er_fd) / max(abs(dj_er_fd), 1e-12)
    assert err_er < 1e-7, f"Chain 5 coupled dJ/d(eps_re) err={err_er}"

    # (b) Simultaneous direct loss + coupled EM attenuation path: theta = eps_loss = -Im(eps_r)
    h_el = 1e-5
    dj_el_fd = (
        _eval_j_fixed_ports(0.0, +h_el, 0.0, 0.0) - _eval_j_fixed_ports(0.0, -h_el, 0.0, 0.0)
    ) / (2.0 * h_el)
    adj_el = compute_electro_thermal_adjoint(
        verts, tets, elem_dofs, elem_signs, sys0.free_dofs, A0, X0, eps_d0, f0, k_th0,
        dA_em_free=+(1j * k0**2) * M_unit_free,
        d_eps_loss_diag=np.ones((tets.shape[0], 3), dtype=np.float64),
        dirichlet_nodes=dir_nodes, conv_tris=conv_tris, h_conv=h_conv0,
        field_power_scale=p_scale, objective="logsumexp_hotspot", hotspot_beta=beta_lse,
    )
    assert adj_el["direct_thermal_term"] > 0.0
    assert adj_el["coupled_em_term"] != 0.0
    err_el = abs(adj_el["dJ_dtheta"] - dj_el_fd) / max(abs(dj_el_fd), 1e-12)
    assert err_el < 1e-7, f"Chain 5 coupled dJ/d(eps_loss) err={err_el}"

    # (c) Direct thermal conduction + Robin convection path: theta = (k_th, h_conv)
    h_kt = 1e-4
    dj_kt_fd = (
        _eval_j_fixed_ports(0.0, 0.0, +h_kt, 0.0) - _eval_j_fixed_ports(0.0, 0.0, -h_kt, 0.0)
    ) / (2.0 * h_kt)
    adj_kt = compute_electro_thermal_adjoint(
        verts, tets, elem_dofs, elem_signs, sys0.free_dofs, A0, X0, eps_d0, f0, k_th0,
        d_k_thermal=np.ones(tets.shape[0], dtype=np.float64),
        dirichlet_nodes=dir_nodes, conv_tris=conv_tris, h_conv=h_conv0,
        field_power_scale=p_scale, objective="logsumexp_hotspot", hotspot_beta=beta_lse,
    )
    err_kt = abs(adj_kt["dJ_dtheta"] - dj_kt_fd) / max(abs(dj_kt_fd), 1e-12)
    assert err_kt < 1e-7, f"Chain 5 dJ/d(k_th) err={err_kt}"


# ---------------------------------------------------------------------------
# 7. Link 6: Harmonic Balance Nonlinear Steady-State Adjoint (Zero FD Jacobian)
# ---------------------------------------------------------------------------


def test_w12_chain6_harmonic_balance_nonlinear_adjoint() -> None:
    def _i_nl(v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Smooth cubic + quadratic saturating nonlinear diode/PA conductance
        i_t = 0.012 * v_t + 0.008 * (v_t**2) + 0.025 * (v_t**3)
        g_t = 0.012 + 0.016 * v_t + 0.075 * (v_t**2)
        return i_t, g_t

    def _q_nl(v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Smooth nonlinear varactor charge Q(v) = c0 * (v + 0.15 * tanh(v))
        c0 = 0.4e-12
        th = np.tanh(v_t)
        q_t = c0 * (v_t + 0.15 * th)
        c_t = c0 * (1.0 + 0.15 * (1.0 - th**2))
        return q_t, c_t

    hb = HarmonicBalanceSolver(f0_hz=5.0e9, n_harmonics=5, i_nl_fn=_i_nl, q_nl_fn=_q_nl)
    Y_em = np.array(
        [0.05 + 0.0j, 0.022 + 0.006j, 0.018 - 0.009j, 0.025 + 0.004j, 0.02 + 0.0j, 0.02 + 0.0j],
        dtype=np.complex128,
    )
    I_src = np.array([0.004 + 0.0j, 0.065 + 0.012j, 0.0j, 0.0j, 0.0j, 0.0j], dtype=np.complex128)
    sol0 = hb.solve(Y_em, I_src, tol=1e-13)
    assert sol0.converged

    # (a) d(P_out_w) / d(Re Y_em[1]) — includes BOTH direct term and implicit HB adjoint term!
    dY1 = np.zeros_like(Y_em)
    dY1[1] = 1.0 + 0.0j
    adj_p = compute_harmonic_balance_adjoint(
        hb, sol0.v_harmonics, Y_em, I_src, dy_em_dtheta=dY1, objective="p_out_w"
    )
    assert adj_p["jacobian_mode"] == "analytic_conversion_matrix"
    h = 1e-6
    sp = hb.solve(Y_em + h * dY1, I_src, v_init=sol0.v_harmonics, tol=1e-13)
    sm = hb.solve(Y_em - h * dY1, I_src, v_init=sol0.v_harmonics, tol=1e-13)
    p_p = 0.5 * float((Y_em[1].real + h) * (abs(sp.v_harmonics[1]) ** 2))
    p_m = 0.5 * float((Y_em[1].real - h) * (abs(sm.v_harmonics[1]) ** 2))
    dp_fd = (p_p - p_m) / (2.0 * h)
    err_p = abs(adj_p["dphi_dtheta"] - dp_fd) / max(abs(dp_fd), 1e-12)
    assert err_p < 1e-7, f"Chain 6 HB dP_out/dG1 err={err_p}"

    # (b) d(HD3_dbc) / d(Im Y_em[1]) — pure nonlinear 3rd-harmonic distortion sensitivity!
    dY1_im = np.zeros_like(Y_em)
    dY1_im[1] = 1.0j
    adj_hd3 = compute_harmonic_balance_adjoint(
        hb, sol0.v_harmonics, Y_em, I_src, dy_em_dtheta=dY1_im, objective="hd3_dbc"
    )
    sp3 = hb.solve(Y_em + h * dY1_im, I_src, v_init=sol0.v_harmonics, tol=1e-13)
    sm3 = hb.solve(Y_em - h * dY1_im, I_src, v_init=sol0.v_harmonics, tol=1e-13)
    dhd3_fd = (sp3.hd3_dbc - sm3.hd3_dbc) / (2.0 * h)
    err_hd3 = abs(adj_hd3["dphi_dtheta"] - dhd3_fd) / max(abs(dhd3_fd), 1e-12)
    assert err_hd3 < 1e-7, f"Chain 6 HB dHD3/dB1 err={err_hd3}"

    # (c) Multi-port 2-port analytic conversion-matrix HB adjoint
    def _i_nl_2p(v_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_pts = v_pt.shape[1]
        v0, v1 = v_pt[0], v_pt[1]
        i_out = np.zeros((2, n_pts), dtype=np.float64)
        g_out = np.zeros((2, 2, n_pts), dtype=np.float64)
        i_out[0] = 0.015 * v0 + 0.01 * (v0**3)
        g_out[0, 0] = 0.015 + 0.03 * (v0**2)
        # Transconductance g_m with tanh compression into port 1
        th0 = np.tanh(1.5 * v0)
        i_out[1] = 0.04 * th0 + 0.01 * v1 + 0.006 * (v1**3)
        g_out[1, 0] = 0.06 * (1.0 - th0**2)
        g_out[1, 1] = 0.01 + 0.018 * (v1**2)
        return i_out, g_out

    mhb = MultiPortHarmonicBalanceSolver(f0_hz=5.0e9, n_ports=2, n_harmonics=3, i_nl_fn=_i_nl_2p)
    Y_2p = np.zeros((4, 2, 2), dtype=np.complex128)
    for hh in range(4):
        Y_2p[hh] = np.array(
            [[0.02 + 0.002j * hh, -0.001], [-0.001, 0.02 + 0.003j * hh]], dtype=np.complex128
        )
    I_2p = np.zeros((2, 4), dtype=np.complex128)
    I_2p[0, 1] = 0.05 + 0.0j
    msol0 = mhb.solve(Y_2p, I_2p, tol=1e-13)
    assert msol0.converged

    dY_2p = np.zeros_like(Y_2p)
    dY_2p[1, 1, 1] = 1.0 + 0.0j
    madj = compute_multiport_hb_adjoint(
        mhb, msol0.v_harmonics, Y_2p, I_2p, dy_em_dtheta=dY_2p, port_index=1, harmonic_index=1
    )
    msp = mhb.solve(Y_2p + h * dY_2p, I_2p, v_init=msol0.v_harmonics, tol=1e-13)
    msm = mhb.solve(Y_2p - h * dY_2p, I_2p, v_init=msol0.v_harmonics, tol=1e-13)
    dphi_mp_fd = (abs(msp.v_harmonics[1, 1]) ** 2 - abs(msm.v_harmonics[1, 1]) ** 2) / (2.0 * h)
    err_mp = abs(madj["dphi_dtheta"] - dphi_mp_fd) / max(abs(dphi_mp_fd), 1e-12)
    assert err_mp < 1e-7, f"Chain 6 multi-port HB err={err_mp}"


# ---------------------------------------------------------------------------
# 8. Version Alignment, Zero AST .vdot, Zero Windows Drive Literals
# ---------------------------------------------------------------------------


def test_w12_version_alignment_and_static_hygiene() -> None:
    py_ver = cli._normalize_version_pep440(rfauto_helm.__version__)
    rust_ver = cli._normalize_version_pep440(str(_helm_core.core_version()))
    assert py_ver == rust_ver
    assert int(py_ver.split(".")[0]) >= 3

    repo_root = Path(__file__).resolve().parents[1]
    audit_files = [
        repo_root / "python" / "rfauto_helm" / "solver" / "full_chain_adjoint.py",
        repo_root / "python" / "rfauto_helm" / "solver" / "adjoint.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "materials.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "operators" / "dispersive.py",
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
