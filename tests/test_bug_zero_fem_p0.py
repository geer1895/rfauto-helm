"""Operation Bug-Zero Batch 2A: non-circular regression tests for FEM, Materials,
Waveports, Meshing, and Blind-Spot P0/P1 invariants (P0-11 .. P0-27 + guards)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.devices.package_via_diff import build_differential_via_4port
from rfauto_helm.fem.devices.patch_array_fss import build_patch_array_fss
from rfauto_helm.fem.error_estimator import assess_mesh_fidelity_p2
from rfauto_helm.fem.fdfd_2p5d import _assemble_2p5d_system
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.low_freq_ephi import build_low_freq_ephi_from_tagged_mesh
from rfauto_helm.fem.materials import CausalHurayConductor, GradientRoughnessConductor
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_graded_tet_box,
    build_microstrip_3d_fem,
    build_sisl_line_3d_fem,
)
from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
from rfauto_helm.fem.operators.dispersive import DjordjevicSarkarModel
from rfauto_helm.fem.operators.floquet import FloquetPeriodicOperator
from rfauto_helm.fem.operators.ports_ext import LumpedPortOperator
from rfauto_helm.fem.operators.post_physics import (
    compute_power_loss_density,
    extract_complex_eigenmodes_qu,
)
from rfauto_helm.fem.prism_board_solver import (
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_waveguide_cavity,
    project_2p5d_drc_and_ale_cbf,
)
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec
from rfauto_helm.fem.rf_mesher import mesh_coax_ogrid
from rfauto_helm.fem.waveguide_3d_ports import _assemble_port_operators
from rfauto_helm.fem.waveport_2d import (
    WaveportReducedBasis,
    _build_2d_te_operators,
    solve_rectangular_waveport_2d,
)
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    solve_waveport_2d_p3_fem,
)
from rfauto_helm.solver.contract_mask import (
    apply_solver_hints,
    evaluate_fsi_early_kill,
    load_contract_mask,
)
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate
from rfauto_helm.solver.opt_bridge import CertifiedOptimizationGuard
from rfauto_helm.solver.ortho import adaptive_cholesky_qr
from rfauto_helm.solver.piecewise_hb import run_hb_case
from rfauto_helm.solver.radix_cache import RadixOperatorTree

C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi


def _boundary_tris_of_tet_mesh(tets: np.ndarray) -> np.ndarray:
    local_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    face_counts: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
    for row in tets:
        nd = [int(v) for v in row]
        for a, b, c in local_faces:
            raw = (nd[a], nd[b], nd[c])
            key = tuple(sorted(raw))
            k3 = (key[0], key[1], key[2])
            cnt, _ = face_counts.get(k3, (0, raw))
            face_counts[k3] = (cnt + 1, raw)
    btris = [raw for cnt, raw in face_counts.values() if cnt == 1]
    return np.asarray(btris, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. P0-11: Canonical face vertex ordering in 3-pt Dunavant jump + pec_tris
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_11_error_est_high_order_quad_canonical_face_and_pec_tris() -> None:
    xs = np.linspace(0.0, 0.012, 3)
    ys = np.linspace(0.0, 0.008, 3)
    zs = np.linspace(0.0, 0.010, 3)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    edges, _faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    btris = _boundary_tris_of_tet_mesh(tets)

    # Smooth exact Nedelec p=1/p=2 linear field E(r) = a + b x r (curl E = 2b = const).
    # All interior tangential & normal jumps vanish identically; only unsorted Dunavant
    # points across shared faces can create spurious O(1) interior face jumps!
    a_vec = np.array([0.3, -0.5, 0.8], dtype=np.complex128)
    b_vec = np.array([1.2, -0.7, 0.9], dtype=np.complex128)
    e_full = np.zeros(n_dofs, dtype=np.complex128)
    for ei in range(edges.shape[0]):
        p0 = verts[int(edges[ei, 0])]
        p1 = verts[int(edges[ei, 1])]
        mid = 0.5 * (p0 + p1)
        e_mid = a_vec + np.cross(b_vec, mid)
        e_full[ei] = complex(np.dot(e_mid, p1 - p0))

    eps_diag = np.ones((tets.shape[0], 3), dtype=np.complex128)
    imu_diag = np.ones((tets.shape[0], 3), dtype=np.complex128)
    # Use tiny k0 so residual is dominated purely by interior face jumps
    rep = assess_mesh_fidelity_p2(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        eps_diag,
        imu_diag,
        e_full,
        freq_hz=1.0,
        pec_tris=btris,
        high_order_quad=True,
    )
    eta = rep.eta_tet
    assert float(np.max(eta)) < 1.0e-10, f"Spurious interior face jump: max eta={np.max(eta):.3e}"

    # Bounds guard on tets vertex indices
    bad_tets = tets.copy()
    bad_tets[0, 0] = verts.shape[0] + 5
    with pytest.raises(ValueError, match="out-of-range"):
        _helm_core.compute_hcurl_error_indicators_p2(
            verts,
            bad_tets,
            elem_dofs,
            elem_signs,
            eps_diag.real.copy(),
            eps_diag.imag.copy(),
            imu_diag.real.copy(),
            imu_diag.imag.copy(),
            e_full.real.copy(),
            e_full.imag.copy(),
            1.0e-6,
            btris,
            True,
        )


# ---------------------------------------------------------------------------
# 2. P0-12: Low-freq E-Phi S-matrix sign, order=1 tangent, ephi_asm PEC sync
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_12_ephi_s_sign_pec_short_and_tree_cotree_pec_sync() -> None:
    xs = np.linspace(0.0, 0.004, 3)
    ys = np.linspace(0.0, 0.004, 3)
    zs = np.linspace(0.0, 0.004, 3)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)

    # 1. ephi_asm.rs: passing pec_vertices without pec_edges must induce identical PEC edges
    pec_verts = np.flatnonzero(np.abs(verts[:, 2]) < 1.0e-12).astype(np.int64)
    edges, _faces, _edofs, _esigns, _nd = extract_tet_p2_dofs(tets)
    v_set = set(int(v) for v in pec_verts)
    explicit_pec_edges = np.array(
        [
            i
            for i in range(edges.shape[0])
            if int(edges[i, 0]) in v_set and int(edges[i, 1]) in v_set
        ],
        dtype=np.int64,
    )
    tc_from_verts = _helm_core.compute_tree_cotree_gauge_rs(
        int(verts.shape[0]), edges, tets, None, pec_verts, None
    )
    tc_explicit = _helm_core.compute_tree_cotree_gauge_rs(
        int(verts.shape[0]), edges, tets, None, pec_verts, explicit_pec_edges
    )
    assert int(tc_from_verts["n_free_edges"]) == int(tc_explicit["n_free_edges"])
    assert int(tc_from_verts["rank_d0"]) == int(tc_explicit["rank_d0"])
    assert np.array_equal(tc_from_verts["cotree_edge_indices"], tc_explicit["cotree_edge_indices"])

    # 2. Electrically tiny PEC-backed cavity (short circuit at z=4mm): low-freq S11 must be ~ -1!
    btris = _boundary_tris_of_tet_mesh(tets)
    tri_tags = np.full(btris.shape[0], 10, dtype=np.int64)
    for ti, row in enumerate(btris):
        pts = verts[row]
        if np.all(np.abs(pts[:, 2]) <= 1.0e-9):
            tri_tags[ti] = 11
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": np.ones(tets.shape[0], dtype=np.int64),
        "tris": btris,
        "tri_tags": tri_tags,
    }
    mats = {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)}
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(
            kind="lumped_port",
            port_index=0,
            z_ref_ohm=50.0,
            lumped_height_m=0.004,
            lumped_width_m=0.004,
            port_axis_dir=(1.0, 0.0, 0.0),
        ),
    }
    ephi_sys = build_low_freq_ephi_from_tagged_mesh(mesh, mats, bcs, order=1)
    res = ephi_sys.solve_at_freq(1.0e6)
    s11 = complex(res["s_matrix"][0, 0])
    assert s11.real < -0.9, f"PEC-shorted cavity at 1 MHz must reflect S11 ~ -1, got {s11}"
    assert abs(s11) <= 1.0 + 1.0e-6


# ---------------------------------------------------------------------------
# 3. P0-13 & P0-14: Causal Huray Im(K_H) > 0 & GradientRoughness de-embedding
# ---------------------------------------------------------------------------


def test_p0_13_and_p0_14_causal_huray_and_gradient_roughness_deembed() -> None:
    # P0-13: Under e^{+jwt}, causal Huray roughness is inductive -> Im(K_H) > 0!
    huray = CausalHurayConductor(
        sigma_s_per_m=5.8e7,
        huray_radius_m=0.5e-6,
        huray_n_spheres=14.0,
        huray_tile_area_m2=1.0e-11,
    )
    for f_hz in (1.0e9, 10.0e9, 40.0e9):
        delta_f = huray.skin_depth_m(f_hz)
        z0_f = complex(1.0, 1.0) / (5.8e7 * delta_f)
        zs = huray.eval_surface_impedance(f_hz)
        kh = zs / z0_f
        assert kh.real > 1.0
        assert kh.imag > 0.0, f"Causal Huray must have Im(K_H) > 0 under e^(+jwt), got {kh}"
        assert zs.real > 0.0 and zs.imag > 0.0

    # P0-14: GradientRoughnessConductor smooth limit & de-embedded physical reactance
    gr_smooth = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=1.0e-9, n_layers=64)
    f_test = 20.0e9
    zs_smooth = gr_smooth.eval_surface_impedance(f_test)
    delta = math.sqrt(2.0 / (2.0 * math.pi * f_test * MU0 * 5.8e7))
    z0_leontovich = complex(1.0, 1.0) / (5.8e7 * delta)
    rel_smooth = abs(zs_smooth - z0_leontovich) / abs(z0_leontovich)
    assert rel_smooth < 5.0e-3, (
        f"Smooth gradient roughness must match Leontovich: rel={rel_smooth:.3e}"
    )

    gr_rough = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=1.0e-6, n_layers=80)
    zs_rough = gr_rough.eval_surface_impedance(10.0e9)
    delta_10 = math.sqrt(2.0 / (2.0 * math.pi * 10.0e9 * MU0 * 5.8e7))
    z0_10 = complex(1.0, 1.0) / (5.8e7 * delta_10)
    # Without vacuum de-embedding, fake air-slab reactance +j*w*mu0*(5.5*rq) is ~+0.43 Ohm!
    # Exact de-embedding back to x=0 keeps Re(Zs) > Re(Z0) > 0 and removes the air-slab bias.
    assert zs_rough.real > z0_10.real
    assert abs(zs_rough.imag) < 0.15, f"Un-deembedded air reactance leaked: Zs={zs_rough}"


# ---------------------------------------------------------------------------
# 4 & 5. P0-15 (ParametricMorphSession no double-count) & P0-16 (hybrid_p_fem)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_15_and_p0_16_dispersive_cfs_pml_morph_and_hybrid_propagation() -> None:
    xs = np.linspace(0.0, 0.012, 3)
    ys = np.linspace(0.0, 0.006, 3)
    zs = np.linspace(0.0, 0.018, 5)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    zc = verts[tets, 2].mean(axis=1)
    tet_tags = np.where(zc > 0.0135, 2, 1).astype(np.int64)

    btris = _boundary_tris_of_tet_mesh(tets)
    tri_tags = np.full(btris.shape[0], 10, dtype=np.int64)
    for ti, row in enumerate(btris):
        pts = verts[row]
        if np.all(np.abs(pts[:, 2]) <= 1.0e-9):
            tri_tags[ti] = 11
        elif np.all(np.abs(pts[:, 2] - 0.018) <= 1.0e-9):
            tri_tags[ti] = 12
        elif np.all(np.abs(pts[:, 1] - 0.006) <= 1.0e-9):
            tri_tags[ti] = 13

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": btris,
        "tri_tags": tri_tags,
    }
    ds = DjordjevicSarkarModel(eps_r_ref=3.5, tan_d_ref=0.015, f_ref_hz=10.0e9)
    mats = {
        1: MaterialSpec(eps_r=3.5, dispersion_model=ds),
        2: MaterialSpec(
            eps_r=3.5,
            dispersion_model=ds,
            upml_layers=((2, 0.0135, 0.018),),
            upml_alpha=2.0,
            upml_mode="cfs_eim",
        ),
    }
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7, huray_radius_m=0.5e-6),
        11: BoundarySpec(
            kind="lumped_port",
            port_index=0,
            z_ref_ohm=50.0,
            lumped_height_m=0.006,
            lumped_width_m=0.012,
            port_axis_dir=(0.0, 1.0, 0.0),
            deembed_length_m=0.001,
        ),
        12: BoundarySpec(kind="pec"),
    }
    sys_obj = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name="disp_cfs_morph_test",
        mode_freq_hz=10.0e9,
        port_freq_range_hz=(8.0e9, 12.0e9),
    )
    assert len(sys_obj.disp_groups) >= 1
    assert len(sys_obj.pml_eim_components) >= 2
    assert len(sys_obj.sibc_groups) >= 1

    # P0-15: ParametricMorphSession at theta=0 must match direct solve to < 1e-11 (no double-count!)
    freqs = np.array([9.0e9, 11.0e9], dtype=np.float64)
    a0 = sys_obj.assemble(float(freqs[0]))
    x0 = sparse.linalg.spsolve(a0.tocsc(), sys_obj.B)
    if x0.ndim == 1:
        x0 = x0[:, np.newaxis]
    s_direct_0 = sys_obj.s_postprocess(float(freqs[0]), sys_obj.B.T @ x0)

    # Build morpher with rigid exterior vertices and one interior driven vertex
    rigid_mask = np.zeros(verts.shape[0], dtype=bool)
    rigid_mask[np.unique(btris.ravel())] = True
    driven_mask = np.zeros(verts.shape[0], dtype=bool)
    free_v = np.flatnonzero(~rigid_mask)
    if free_v.size > 0:
        driven_mask[int(free_v[0])] = True
    morpher = HarmonicALEMorpher(verts, tets, rigid_mask=rigid_mask)
    morpher.add_mode("dummy", driven_mask, np.array([1.0, 0.0, 0.0]))
    with ParametricMorphSession(
        sys_obj, morpher, backend="faer", max_slots=1, solver_mode="direct"
    ) as sess:
        s_morph = sess.evaluate(freqs, np.array([0.0]), compute_gradients=False).s_matrix
    err_theta0 = float(np.max(np.abs(s_morph[0] - s_direct_0)))
    assert err_theta0 < 1.0e-11, f"Double-counting in ParametricMorphSession: err={err_theta0:.3e}"

    # Verify iterative pool reset clears stale _iter_precond_slots cleanly (_max_slots >= 4)
    with ParametricMorphSession(
        sys_obj, morpher, backend="faer", max_slots=4, solver_mode="iterative"
    ) as sess_it:
        for f_step in (8.5e9, 9.0e9, 9.5e9, 10.0e9, 10.5e9):
            sess_it.evaluate(np.array([f_step]), np.array([0.0]), compute_gradients=False)
        assert len(sess_it._iter_precond_slots) == 1
        # Subsequent evaluation at evicted frequency re-factorizes cleanly without stale slot crash
        res_ev = sess_it.evaluate(np.array([8.5e9]), np.array([0.0]), compute_gradients=False)
        assert bool(np.all(np.isfinite(res_ev.s_matrix)))

    # P0-16: hybrid_p_fem must propagate disp_groups, pml_eim_components, sibc_groups, port flags!
    hyb = build_hybrid_p1_p2_subsystem(sys_obj, np.arange(sys_obj.n_tets, dtype=np.int64))
    assert len(hyb.system.disp_groups) == len(sys_obj.disp_groups)
    assert len(hyb.system.pml_eim_components) == len(sys_obj.pml_eim_components)
    assert len(hyb.system.sibc_groups) == len(sys_obj.sibc_groups)
    assert hyb.system.port_is_lumped == sys_obj.port_is_lumped
    assert hyb.system.port_deembed_m == sys_obj.port_deembed_m
    assert hyb.system.port_renorm_enabled == sys_obj.port_renorm_enabled
    ah0 = hyb.system.assemble(float(freqs[0]))
    xh0 = sparse.linalg.spsolve(ah0.tocsc(), hyb.B)
    if xh0.ndim == 1:
        xh0 = xh0[:, np.newaxis]
    s_hyb_0 = hyb.system.s_postprocess(float(freqs[0]), hyb.B.T @ xh0)
    assert float(np.max(np.abs(s_hyb_0 - s_direct_0))) < 1.0e-11

    # P0-25: lumped_port (n_aux == 0) detect_symmetry_involutions must not mismatch shape!
    invs = sys_obj.detect_symmetry_involutions()
    for inv in invs:
        assert inv.shape == (sys_obj.n_free_dofs, sys_obj.n_free_dofs)


# ---------------------------------------------------------------------------
# 6. P0-17: Dielectric waveport_2d gamma + waveport_2d_fem outer_rim_bc & p=3
# ---------------------------------------------------------------------------


def test_p0_17_waveport_2d_dielectric_gamma_and_fem_outer_rim_pec() -> None:
    a, b, er, f_hz = 0.02286, 0.01016, 4.0, 10.0e9
    k0 = 2.0 * math.pi * f_hz / C0
    beta_exact = math.sqrt(er * (k0**2) - (math.pi / a) ** 2)

    eps_grid = np.full(14 * 6, er, dtype=np.complex128)
    wp = solve_rectangular_waveport_2d(
        a, b, nx=14, ny=6, freq_hz=f_hz, eps_r_grid=eps_grid, n_modes=1
    )
    beta_num = float(np.imag(wp.gamma[0]))
    rel_err = abs(beta_num - beta_exact) / beta_exact
    assert rel_err < 0.02, (
        f"Dielectric waveport beta err={rel_err:.4f} (got {beta_num}, exact {beta_exact})"
    )
    assert abs(float(wp.kc[0]) - (math.pi / a)) / (math.pi / a) < 0.02

    k_t, m_t = _build_2d_te_operators(a, b, 14, 6, eps_r_grid=eps_grid)
    rb = WaveportReducedBasis(k_t, m_t, wp.modes)
    beta_rb = float(np.imag(rb.evaluate(f_hz, n_modes=1).gamma[0]))
    assert abs(beta_rb - beta_exact) / beta_exact < 0.02

    # waveport_2d_fem: outer_rim_bc="pec" must remain PEC even when pec_edge_set_global is given!
    xs = np.linspace(0.0, 0.010, 5)
    ys = np.linspace(0.0, 0.005, 3)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    tris_l: list[list[int]] = []
    nx_p = xs.size
    for iy in range(ys.size - 1):
        for ix in range(nx_p - 1):
            n00 = iy * nx_p + ix
            n10 = n00 + 1
            n01 = n00 + nx_p
            n11 = n01 + 1
            tris_l.append([n00, n10, n11])
            tris_l.append([n00, n11, n01])
    tris = np.asarray(tris_l, dtype=np.int64)
    # Pass an interior dummy edge as pec_edge_set_global: outer rim MUST STILL be PEC!
    dummy_interior_edge = {(nx_p + 1, nx_p + 2)}
    asm_with = _build_port_2d_assembly(
        verts,
        tris,
        pec_edge_set_global=dummy_interior_edge,
        outer_rim_bc="pec",
    )
    asm_abc = _build_port_2d_assembly(
        verts,
        tris,
        pec_edge_set_global=dummy_interior_edge,
        outer_rim_bc="abc",
    )
    assert asm_with.free_s.size < asm_abc.free_s.size

    # p=3 zero-mean polarity fallback produces deterministic finite unit-normalized mode
    modes_p3 = solve_waveport_2d_p3_fem(verts, tris, freq_hz=20.0e9, n_modes=2)
    assert len(modes_p3) == 2
    assert all(np.isfinite(m.beta) for m, _ in modes_p3)


# ---------------------------------------------------------------------------
# 7 & 8. P0-18 (Floquet Bloch sign) & P0-19 (LumpedPortOperator L/W)
# ---------------------------------------------------------------------------


def test_p0_18_floquet_bloch_phase_sign_and_p0_19_lumped_port_aspect() -> None:
    op = FloquetPeriodicOperator(
        n_dof=4,
        master_dofs=np.array([0, 1], dtype=np.int64),
        slave_dofs=np.array([2, 3], dtype=np.int64),
        period_vec_m=(0.015, 0.0),
        coupling_weight=1.0e4,
    )
    f_hz = 10.0e9
    theta_rad = math.radians(37.0)
    p_mat = op.build_matrix(f_hz, theta_rad=theta_rad)
    ph_bloch = op.bloch_phase(f_hz, theta_rad=theta_rad)
    # True Bloch state: E_slave = exp(-j k_t . a) * E_master -> zero penalty!
    v_true = np.array([1.0 + 0.2j, -0.4 + 0.7j, 0.0, 0.0], dtype=np.complex128)
    v_true[2:] = ph_bloch * v_true[:2]
    assert float(np.linalg.norm(p_mat @ v_true)) < 1.0e-10

    # Conjugated wrong-sign state must be penalized strongly!
    v_wrong = np.array([1.0 + 0.2j, -0.4 + 0.7j, 0.0, 0.0], dtype=np.complex128)
    v_wrong[2:] = np.conj(ph_bloch) * v_wrong[:2]
    assert float(np.linalg.norm(p_mat @ v_wrong)) > 1.0e3

    # P0-19: LumpedPortOperator scales as gap_length_m / gap_width_m (L/W, NOT W/L!)
    lp1 = LumpedPortOperator(
        n_dof=3,
        port_dofs=np.array([0, 1], dtype=np.int64),
        z0_ohm=50.0,
        gap_length_m=1.0e-3,
        gap_width_m=1.0e-3,
    )
    lp2 = LumpedPortOperator(
        n_dof=3,
        port_dofs=np.array([0, 1], dtype=np.int64),
        z0_ohm=50.0,
        gap_length_m=2.0e-3,
        gap_width_m=1.0e-3,
    )
    m1, _ = lp1.build_matrix_and_rhs()
    m2, _ = lp2.build_matrix_and_rhs()
    ratio = float(np.real(m2[0, 0] / m1[0, 0]))
    assert abs(ratio - 2.0) < 1.0e-12, f"LumpedPortOperator must scale as L/W=2.0, got {ratio}"


# ---------------------------------------------------------------------------
# 9. P0-20: Signed det check in prism_2p5d + bounds guards in Rust kernels
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_20_signed_prism_jacobian_and_rust_bounds_guards() -> None:
    # Inverted triangle in assemble_prism_buffer_ring_delta_rs must FAIL (not return ratio=+1!)
    verts_ref = np.array([[0.0, 0.0], [1.0e-3, 0.0], [0.0, 1.0e-3]], dtype=np.float64)
    verts_inv = np.array([[0.0, 0.0], [0.0, 1.0e-3], [1.0e-3, 0.0]], dtype=np.float64)
    tris = np.array([[0, 1, 2]], dtype=np.int64)
    z_planes = np.array([0.0, 0.5e-3], dtype=np.float64)
    layer_pz = np.array([1], dtype=np.int64)
    raw = _helm_core.assemble_prism_2p5d_rs(verts_ref, tris, z_planes, layer_pz, None, None)
    with pytest.raises((ValueError, RuntimeError), match="Inverted|inverted|degenerate"):
        _helm_core.assemble_prism_buffer_ring_delta_rs(
            verts_ref,
            verts_inv,
            tris,
            np.array([0], dtype=np.int64),
            z_planes,
            layer_pz,
            np.array([1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            1.0,
            raw["prism_dofs"],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    # Thermal degenerate zero-volume tet -> finite output (no NaN/Inf!)
    v_deg = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64
    )
    t_deg = np.array([[0, 1, 2, 3]], dtype=np.int64)
    th_out = _helm_core.assemble_thermal_tet_p1_csr(
        v_deg, t_deg, np.array([1.0]), np.array([1.0])
    )
    assert bool(np.all(np.isfinite(th_out["data"])))
    assert bool(np.all(np.isfinite(th_out["rhs"])))

    # Negative/OOB index rejection across Rust kernels
    t_bad = np.array([[-1, 1, 2, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        _helm_core.assemble_thermal_tet_p1_csr(
            v_deg, t_bad, np.array([1.0]), np.array([1.0])
        )
    with pytest.raises(ValueError):
        _helm_core.audit_tet_mesh_quality_rs(v_deg, t_bad)
    with pytest.raises(ValueError):
        _helm_core.refine_tet_mesh_nvb_rs(
            v_deg,
            t_bad,
            np.array([1], dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.array([True], dtype=bool),
        )


# ---------------------------------------------------------------------------
# 10 & 11. P0-21 (signed DRC step) & P0-22 (real copper connectivity DC S)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_21_signed_drc_and_p0_22_dc_s_matrix_and_hb_bias() -> None:
    cf, vel = build_prism_coupled_filter()

    # P0-21: Shrinking gap with positive coupling_gap_rate=+1.0 MUST clamp beta_drc < 1.0!
    proj_shrink = project_2p5d_drc_and_ale_cbf(
        cf.verts_2d_m,
        cf.tris,
        -0.00045 * vel,
        coupling_gap_m=0.0005,
        coupling_gap_rate=1.0,
        min_space_m=1.0e-4,
    )
    assert proj_shrink["step_scale_drc"] < 0.95
    assert proj_shrink["drc_legal"] is True

    # Widening gap with positive coupling_gap_rate=+1.0 must NOT trigger min_space clamp!
    proj_widen = project_2p5d_drc_and_ale_cbf(
        cf.verts_2d_m,
        cf.tris,
        +0.0002 * vel,
        coupling_gap_m=0.0005,
        coupling_gap_rate=1.0,
        min_space_m=1.0e-4,
    )
    assert proj_widen["step_scale_drc"] == pytest.approx(1.0, abs=1.0e-12)

    # P0-22: Disconnected coupled_filter -> DC open S = +I
    s_dc_cf = cf.dc_s_matrix()
    assert np.allclose(s_dc_cf, np.eye(2, dtype=np.complex128), atol=1.0e-12)

    # Hollow waveguide_prism -> below cutoff at DC -> S = -I
    wg = build_prism_waveguide_cavity()
    s_dc_wg = wg.dc_s_matrix()
    assert np.allclose(s_dc_wg, -np.eye(2, dtype=np.complex128), atol=1.0e-12)

    # Connected microstrip_50ohm -> DC resistance scales inversely with actual trace width!
    ms1 = build_prism_microstrip_50ohm(trace_width_m=0.0010, use_snap_cdt=False)
    ms2 = build_prism_microstrip_50ohm(trace_width_m=0.0020, use_snap_cdt=False)
    s1 = ms1.dc_s_matrix()
    s2 = ms2.dc_s_matrix()
    assert abs(s1[1, 0]) > 0.99 and abs(s2[1, 0]) > 0.99
    r1 = float(np.real(2.0 * 50.0 * s1[0, 0] / (1.0 - s1[0, 0])))
    r2 = float(np.real(2.0 * 50.0 * s2[0, 0] / (1.0 - s2[0, 0])))
    assert abs((r1 / r2) - 2.0) < 0.05, f"Expected R_dc(1mm)/R_dc(2mm)~2.0, got {r1 / r2:.3f}"

    # Verify piecewise_hb still biases DC cleanly via real bias-tee even with S_cf(0) = +I
    hb_out = run_hb_case("diode_mixer_match", f0_hz=3.5e9, n_harmonics=3, pin_dbm=6.0)
    assert hb_out["converged"] is True
    assert hb_out["metrics"]["i_dc_a"][0] > 1.0e-3


# ---------------------------------------------------------------------------
# 12 & 13. P0-23, P0-24, P0-26, P0-27
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_p0_23_p0_24_p0_26_p0_27_fem_builders_and_fss() -> None:
    # P0-24: Solid copper strip tets excluded in microstrip & SISL; coax center-post air excluded
    ms = build_microstrip_3d_fem(
        w_trace_m=0.001,
        sub_h_m=0.0005,
        length_m=0.006,
        copper_thickness_m=35.0e-6,
        nx_side=2,
        nx_trace=2,
        ny_sub=1,
        ny_air=2,
        nz=4,
    )
    xc_m = ms.vertices[ms.tets, 0].mean(axis=1)
    yc_m = ms.vertices[ms.tets, 1].mean(axis=1)
    in_cu_m = (xc_m > -0.0005) & (xc_m < 0.0005) & (yc_m > 0.0005) & (yc_m < 0.000535)
    assert not bool(np.any(in_cu_m)), (
        "Interior air tets leaked inside finite-thickness microstrip copper!"
    )

    sisl, _ = build_sisl_line_3d_fem(
        copper_thickness_m=35.0e-6,
        nx_side=2,
        nx_trace=2,
        ny_air_bot=1,
        ny_sub=1,
        ny_air_top=1,
        nz=4,
    )
    x_l = 0.5 * (0.0022 - 0.00090)
    x_r = x_l + 0.00090
    y_sub_t = 0.000683 + 0.000254
    xc_s = sisl.vertices[sisl.tets, 0].mean(axis=1)
    yc_s = sisl.vertices[sisl.tets, 1].mean(axis=1)
    in_cu_s = (xc_s > x_l) & (xc_s < x_r) & (yc_s > y_sub_t) & (yc_s < y_sub_t + 35.0e-6)
    assert not bool(np.any(in_cu_s)), (
        "Interior air tets leaked inside finite-thickness SISL copper!"
    )

    coax_mesh, coax_mats, _ = mesh_coax_ogrid(
        CoaxOGridSpec(include_center_post=True, n_radial=2, n_theta_per_quad=2, n_z=3)
    )
    assert not bool(np.any(coax_mesh["tet_tags"] == 2))
    assert 2 not in coax_mats

    # P0-23: Reversed port_index order with enable_affine_pod_ports=True stays aligned!
    xs = np.linspace(-0.003, 0.003, 5)
    ys = np.array([0.0, 0.0005, 0.0025])
    zs = np.linspace(0.0, 0.006, 4)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    yc = verts[tets, 1].mean(axis=1)
    tet_tags = np.where(yc < 0.0005, 2, 1).astype(np.int64)
    btris = _boundary_tris_of_tet_mesh(tets)
    tris_all = list(btris)
    tags_all = []
    for row in btris:
        pts = verts[row]
        if np.all(np.abs(pts[:, 2]) <= 1.0e-9):
            tags_all.append(11)
        elif np.all(np.abs(pts[:, 2] - 0.006) <= 1.0e-9):
            tags_all.append(12)
        else:
            tags_all.append(10)
    # Add center strip PEC face on y=0.0005
    local_f = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    seen_s: set[tuple[int, int, int]] = set()
    for row in tets:
        for a, b, c in local_f:
            tri = [int(row[a]), int(row[b]), int(row[c])]
            pts = verts[tri]
            if (
                np.all(np.abs(pts[:, 1] - 0.0005) <= 1.0e-9)
                and np.all(pts[:, 0] >= -0.0015 - 1e-9)
                and np.all(pts[:, 0] <= 0.0015 + 1e-9)
            ):
                k3 = tuple(sorted(tri))
                if k3 not in seen_s:
                    seen_s.add((k3[0], k3[1], k3[2]))
                    tris_all.append(np.asarray(tri, dtype=np.int64))
                    tags_all.append(13)
    mesh_p = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_all, dtype=np.int64),
        "tri_tags": np.asarray(tags_all, dtype=np.int64),
    }
    mats_p = {1: MaterialSpec(eps_r=1.0), 2: MaterialSpec(eps_r=3.66)}
    bcs_norm = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    bcs_rev = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    sys_n = build_general_3d_fem_from_tagged_mesh(
        mesh_p, mats_p, bcs_norm, mode_freq_hz=5.0e9, port_freq_range_hz=(2.0e9, 8.0e9),
        enable_affine_pod_ports=True,
    )
    sys_r = build_general_3d_fem_from_tagged_mesh(
        mesh_p, mats_p, bcs_rev, mode_freq_hz=5.0e9, port_freq_range_hz=(2.0e9, 8.0e9),
        enable_affine_pod_ports=True,
    )
    an = sys_n.assemble(6.0e9)
    ar = sys_r.assemble(6.0e9)
    sn = sys_n.s_postprocess(6.0e9, sys_n.B.T @ sparse.linalg.spsolve(an.tocsc(), sys_n.B))
    sr = sys_r.s_postprocess(6.0e9, sys_r.B.T @ sparse.linalg.spsolve(ar.tocsc(), sys_r.B))
    perm = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert float(np.max(np.abs(sr - (perm @ sn @ perm)))) < 1.0e-8

    # P0-27: patch_array_fss non-square nx != ny must build valid (nx*ny, nx*ny) operators
    fss = build_patch_array_fss(nx=6, ny=4)
    assert fss.K_int.shape == (24, 24) and fss.M.shape == (24, 24)
    a_fss = fss.assemble(10.0e9)
    assert a_fss.shape == (24, 24)


# ---------------------------------------------------------------------------
# 14. Blind-Spot P0s & Critical P1 Guards
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_blind_spot_p0_batch_r2_package_via_and_guards(tmp_path: Path) -> None:
    # 1. batch_r2.rs: NaN must fail closed (never swallowed by .max(0.0)!)
    _sr, _si, _evar, _rfwd, ok_flags, _inv_norm = _helm_core.batch_roussopoulos_r2_qr_complex128(
        np.array([[float("nan"), 1.0]], dtype=np.float64),
        np.array([[0.0, 0.0]], dtype=np.float64),
        np.ones((2, 2, 2), dtype=np.float64),
        np.zeros((2, 2, 2), dtype=np.float64),
        np.ones((2, 2, 2), dtype=np.float64),
        np.zeros((2, 2, 2), dtype=np.float64),
        np.ones((2, 1), dtype=np.float64),
        np.zeros((2, 1), dtype=np.float64),
        np.ones((2, 1), dtype=np.float64),
        np.zeros((2, 1), dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        True,
    )
    assert bool(ok_flags[0]) is False

    # 2. package_via_diff.py: exact Z -> S transform & port conductance only on port DOFs
    pv = build_differential_via_4port(n_seg=6)
    f_pv = 5.0e9
    a_pv = pv.assemble(f_pv)
    # Interior nodes must NOT receive port shunt admittance from G_ports!
    n_rail = 6
    port_nodes = {0, n_rail, n_rail - 1, 2 * n_rail - 1}
    interior_nodes = [i for i in range(2 * n_rail) if i not in port_nodes]
    assert float(np.max(np.abs(pv.G_ports.diagonal()[interior_nodes]))) == 0.0
    s_se_arr, _s_mm_arr = pv.solve_sparam(np.array([f_pv], dtype=np.float64))
    x_pv = sparse.linalg.spsolve(a_pv.tocsc(), pv.B)
    z_port = pv.B.T @ x_pv
    z_norm = z_port / pv.z0_ohm
    s_ref = np.linalg.solve(z_norm + np.eye(4), z_norm - np.eye(4))
    assert float(np.max(np.abs(s_se_arr[0] - s_ref))) < 1.0e-12

    # 3. Rust bounds guards: sparse_lu_faer, topology_p2, ale_cbf, roofline_fsm, hilbert
    with pytest.raises(ValueError):
        _helm_core.FaerSparseSymbolicPool(
            2, 2, np.array([0, 1, 2], dtype=np.int64), np.array([0, 5], dtype=np.int64), "c64"
        )
    with pytest.raises(ValueError):
        _helm_core.slice_csr_submatrix_rs(
            np.array([0, 1, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([1.0, 1.0]),
            np.zeros(2),
            2,
            np.array([0, 0], dtype=np.int64),
        )
    with pytest.raises(ValueError):
        _helm_core.ale_cbf_morph_and_check(
            np.zeros((4, 3)), np.array([[0, 1, 2, 3]], dtype=np.int64), np.zeros((4, 3)), 0.0, 10
        )
    fsm = _helm_core.RooflineFsm(1.0, 0.05, 0.01, 0.65, 0.92, 3, 2)
    assert fsm.observe_step(float("nan"), 1.0e-3, 0.05) == "reanchor_now"
    with pytest.raises(ValueError):
        _helm_core.hilbert_order_points(np.array([[0.0, float("nan"), 0.0]]))

    # 4. ortho.py: extreme 1e200 & 1e-200 scaling stays accurate without overflow/underflow
    rng = np.random.default_rng(7)
    base_mat = rng.standard_normal((16, 4)) + 1j * rng.standard_normal((16, 4))
    for scale in (1.0e200, 1.0e-200):
        q_m, r_m, meth = adaptive_cholesky_qr(base_mat * scale)
        assert meth == "cholesky_qr2"
        assert float(np.linalg.norm(q_m.conj().T @ q_m - np.eye(4))) < 1.0e-12
        assert (
            float(np.linalg.norm(q_m @ (r_m / scale) - base_mat))
            / float(np.linalg.norm(base_mat))
            < 1.0e-12
        )

    # 5. contract_mask.py: finite/empty/unsorted guards
    with pytest.raises(ValueError):
        load_contract_mask(
            {"bands": [{"f_min_hz": 1e9, "f_max_hz": 2e9, "limit_db": float("nan")}]}
        )
    with pytest.raises(ValueError):
        apply_solver_hints({}, np.array([]), SolverConfig())
    mask = load_contract_mask(
        {"bands": [{"f_min_hz": 2e9, "f_max_hz": 3e9, "limit_db": -10.0, "op": "<="}]}
    )
    f_unsorted = np.array([3.0e9, 2.0e9, 2.5e9])
    s_unsorted = np.full((3, 1, 1), 0.1 + 0.0j)
    fsi = evaluate_fsi_early_kill(f_unsorted, s_unsorted, mask)
    assert fsi["should_prune"] is False

    # 6. equilibration.py: square guard & safe complex64 dynamic range cap
    with pytest.raises(ValueError):
        symmetric_diagonal_equilibrate(sparse.csr_matrix((2, 3), dtype=np.complex128))
    a_big = sparse.diags([1.0e60, 1.0e-60], format="csr", dtype=np.complex128)
    _aeq, d_eq = symmetric_diagonal_equilibrate(a_big)
    assert bool(np.all(np.isfinite(d_eq.astype(np.float32))))

    # 7. opt_bridge.py: never returns unaudited surrogate point/loss
    def _surr(x: np.ndarray) -> np.ndarray:
        return np.array([0.001 + 0.0j]) if x[0] > 0.5 else np.array([1.0 + 0.0j])

    def _exact(x: np.ndarray) -> np.ndarray:
        # True loss is WORSE at x > 0.5!
        return np.array([5.0 + 0.0j]) if x[0] > 0.5 else np.array([1.0 + 0.0j])

    guard = CertifiedOptimizationGuard(
        _surr, _exact, lambda s: float(np.abs(s[0]) ** 2), audit_interval=3, max_drift_db=-40.0
    )
    res_g = guard.run(
        np.array([0.0]),
        lambda r, _x, _tr: np.array([1.0]) if r == 1 else np.array([2.0]),
        n_rounds=2,
    )
    assert res_g.loss_final == pytest.approx(1.0, abs=1.0e-12)
    assert res_g.x_opt[0] == pytest.approx(0.0, abs=1.0e-12)

    # 8. radix_cache.py: scalar overwrite removes stale .npz orphan
    cache = RadixOperatorTree(max_entries=4, persist_dir=tmp_path)
    cache.put(["k1"], np.array([1.0, 2.0]))
    assert len(list(tmp_path.glob("*.npz"))) == 1
    cache.put(["k1"], 42.0)
    assert len(list(tmp_path.glob("*.npz"))) == 0

    # 9. post_physics.py: unstable mode has negative Q_u; vector E-field returns scalar (N,)
    k_mat = sparse.csr_matrix(np.diag([1.0, 2.0, 3.0]), dtype=np.complex128)
    m_unstable = sparse.csr_matrix(
        np.diag([1.0 + 0.1j, 1.0 + 0.1j, 1.0 + 0.1j]), dtype=np.complex128
    )
    _fr, qu_arr, _ev = extract_complex_eigenmodes_qu(
        k_mat, m_unstable, f_target_hz=1.0e8, n_modes=1
    )
    assert float(qu_arr[0]) < 0.0
    ploss_vec = compute_power_loss_density(
        np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.complex128),
        1.0e9,
        sigma_s_per_m=2.0,
    )
    assert ploss_vec.shape == (2,)
    assert np.allclose(ploss_vec, [25.0, 25.0], rtol=1.0e-12)

    # 10. dispersive.py, fdfd_2p5d.py, waveguide_3d_ports.py guards
    with pytest.raises(ValueError):
        DjordjevicSarkarModel(f_a_hz=1.0e9, f_b_hz=1.0e9).eval_eps_r(1.0e9)
    with pytest.raises(ValueError):
        _assemble_2p5d_system(
            10, 4, 0.02, 0.05, pml_cells=5, iz_port1=2, iz_port2=7, eps_grid=np.ones((10, 4))
        )

    # Sub-micron mesh: z_span = 1e-6 m -> relative tol skips interior plane z = 5e-10 m
    xs_u = np.array([0.0, 1.0e-6])
    ys_u = np.array([0.0, 1.0e-6])
    zs_u = np.array([0.0, 5.0e-10, 1.0e-6])
    v_u, t_u = build_graded_tet_box(xs_u, ys_u, zs_u)
    _e_u, _f_u, ed_u, es_u, nd_u = extract_tet_p2_dofs(t_u)
    mp_u, _bp_u = _assemble_port_operators(
        v_u,
        t_u,
        ed_u,
        es_u,
        nd_u,
        order=2,
        z_val=0.0,
        mode_eval=lambda p: np.tile([1.0, 0.0, 0.0], (p.shape[0], 1)),
    )
    # Plane z=5e-10 must NOT be lumped onto z=0 plane -> surface mass trace equals 1x port area!
    mp_single, _ = _assemble_port_operators(
        *build_graded_tet_box(xs_u, ys_u, np.array([0.0, 1.0e-6])),
        *extract_tet_p2_dofs(build_graded_tet_box(xs_u, ys_u, np.array([0.0, 1.0e-6]))[1])[2:],
        order=2,
        z_val=0.0,
        mode_eval=lambda p: np.tile([1.0, 0.0, 0.0], (p.shape[0], 1)),
    )
    assert abs(float(np.real(mp_u.sum())) - float(np.real(mp_single.sum()))) / max(
        abs(float(np.real(mp_single.sum()))), 1.0e-30
    ) < 1.0e-6
