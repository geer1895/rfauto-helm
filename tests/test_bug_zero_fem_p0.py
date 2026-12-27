"""Operation Bug-Zero Batch 2A: non-circular regression tests for FEM, Materials,
Waveports, Meshing, and Blind-Spot P0/P1 invariants (P0-11 .. P0-27 + guards)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.materials import CausalHurayConductor, GradientRoughnessConductor
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_graded_tet_box,
)
from rfauto_helm.fem.operators.dispersive import DjordjevicSarkarModel
from rfauto_helm.fem.prism_board_solver import (
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_waveguide_cavity,
    project_2p5d_drc_and_ale_cbf,
)
from rfauto_helm.solver.piecewise_hb import run_hb_case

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


# ---------------------------------------------------------------------------
# 2. P0-12: Low-freq E-Phi S-matrix sign, order=1 tangent, ephi_asm PEC sync
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 7 & 8. P0-18 (Floquet Bloch sign) & P0-19 (LumpedPortOperator L/W)
# ---------------------------------------------------------------------------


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

    # Negative/OOB index rejection across Rust kernels
    v_deg = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64
    )
    t_bad = np.array([[-1, 1, 2, 3]], dtype=np.int64)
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


# ---------------------------------------------------------------------------
# 14. Blind-Spot P0s & Critical P1 Guards
# ---------------------------------------------------------------------------
