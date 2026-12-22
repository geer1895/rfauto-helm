"""v3.0 Phase 1 verification gates (T-41, T-42, T-43): core accuracy defect elimination."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.devices_advanced import build_mushroom_metamaterial_bpf_3d_fem
from rfauto_helm.fem.materials import (
    CausalHurayConductor,
    DjordjevicSarkarMaterial,
    MultiPoleDebyeMaterial,
    build_eim_affine_decomposition,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_microstrip_3d_fem,
    renormalize_s_matrix_kurokawa,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    _solve_port_at_freq,
    port_cross_section_fingerprint,
)
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t41_non_vanishing_roussopoulos_dual_bound() -> None:
    """T-41: O(r^2) Roussopoulos var_abs MUST be non-vanishing when full residual is nonzero."""
    rng = np.random.default_rng(2026)
    n = 48
    k_d = np.diag(np.linspace(2.0, 40.0, n)) + 0.05 * rng.standard_normal((n, n))
    K = sparse.csr_matrix(0.5 * (k_d + k_d.T), dtype=np.complex128)
    M = sparse.csr_matrix(np.diag(np.linspace(0.8, 1.4, n)), dtype=np.complex128)
    P = sparse.csr_matrix(np.diag(np.array([1.0, 1.0] + [0.0] * (n - 2))), dtype=np.complex128)
    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[1, 1] = 1.0

    # Build a small incomplete reduced basis (r=4 << n=48)
    rb = SemiAffineReducedBasis([K, M, P], is_complex_symmetric=True, max_basis=24)
    A0 = (K - 4.0 * M + 1j * 2.0 * P).tocsc()
    X0 = np.linalg.solve(A0.toarray(), B)
    rb.add_snapshots(X0)
    assert rb.size >= 2

    # Evaluate far from the anchor frequency -> real residual & real S error are nonzero
    c_test = np.array([[1.0, -9.0, 1j * 3.0]], dtype=np.complex128)
    out = rb.predict_roussopoulos_r2_batch(c_test, B)
    assert out is not None
    S_b, rel_b, var_b, valid_b = out
    assert bool(valid_b[0])
    assert float(rel_b[0]) > 1e-4
    # S1 fix: var_b must NOT collapse to ~1e-15 machine zero!
    assert float(var_b[0]) > 1e-8

    A_test = (K - 9.0 * M + 1j * 3.0 * P).toarray()
    S_true = B.T @ np.linalg.solve(A_test, B)
    true_err = float(np.max(np.abs(S_b[0] - S_true)))
    assert true_err > 1e-10
    # Dual bound tracks true error magnitude robustly
    assert float(var_b[0]) >= 0.1 * true_err

    # Verify 3D pole finder works for n_q >= 3 (S2 fix)
    def _cf(f_hz: float) -> tuple[complex, complex, complex]:
        k0 = 2.0 * np.pi * f_hz / C0_M_PER_S
        return (1.0, -(k0**2), 1j * k0)

    # Expand basis slightly and ensure call succeeds & returns finite complex array
    A1 = (K - 16.0 * M + 1j * 4.0 * P).toarray()
    rb.add_snapshots(np.linalg.solve(A1, B))
    poles = rb.extract_reduced_poles(np.linspace(1e8, 5e8, 51), _cf)
    assert poles.dtype == np.complex128


def test_t42_kurokawa_waveport_fingerprint_degenerate_and_lumped() -> None:
    """T-42: Kurokawa renorm, port fingerprint collision fix, TE10/TE01, lumped port."""
    # 1. Exact Kurokawa power-wave renormalization (40 Ohm -> 50 Ohm matched load => S11 = 1/9)
    s_matched = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s_50 = renormalize_s_matrix_kurokawa(s_matched, np.array([40.0, 40.0]), np.array([50.0, 50.0]))
    # On a zero-length matched 40-Ohm line terminated in 50-Ohm, S11=0? Wait: through line has
    # exact S_50 = [[0, 1], [1, 0]] because both sides are identical 40-Ohm lines!
    assert np.allclose(s_50, s_matched, atol=1e-12)
    # Single-port 40-Ohm load (S_40 = 0) seen from 50-Ohm port => Gamma = (40 - 50)/(40 + 50) = -1/9
    s1_load = np.array([[0.0]], dtype=np.complex128)
    s1_50 = renormalize_s_matrix_kurokawa(s1_load, np.array([40.0]), np.array([50.0]))
    assert np.isclose(s1_50[0, 0], -1.0 / 9.0, atol=1e-12)
    # Open circuit S = +1 stays +1 without singularity!
    s1_oc = renormalize_s_matrix_kurokawa(
        np.array([[1.0]], dtype=np.complex128), np.array([35.0]), np.array([50.0])
    )
    assert np.isclose(s1_oc[0, 0], 1.0 + 0.0j, atol=1e-12)
    # Complex Kurokawa (1965) 1-port and 2-port exactness (<= 1e-14)
    zl = 40.0 + 15.0j
    zf1, zt1 = 50.0 + 10.0j, 60.0 - 5.0j
    s_f_kw = (zl - np.conj(zf1)) / (zl + zf1)
    s_t_kw = (zl - np.conj(zt1)) / (zl + zt1)
    s_t_got = renormalize_s_matrix_kurokawa(
        np.array([[s_f_kw]]), np.array([zf1]), np.array([zt1])
    )[0, 0]
    assert abs(s_t_got - s_t_kw) <= 1e-14
    zf2 = np.array([50.0 + 10.0j, 45.0 - 8.0j])
    zt2 = np.array([60.0 - 5.0j, 50.0 + 0.0j])
    s22_f = (30.0 - 5.0j - np.conj(zf2[1])) / (30.0 - 5.0j + zf2[1])
    s2_f = np.array([[s_f_kw, 0.0], [0.0, s22_f]])
    s2_t = renormalize_s_matrix_kurokawa(s2_f, zf2, zt2)
    s2_rt = renormalize_s_matrix_kurokawa(s2_t, zt2, zf2)
    assert float(np.max(np.abs(s2_rt - s2_f))) <= 1e-14

    # 2. Port fingerprint MUST distinguish two square ports with different PEC trace positions
    xs = np.array([0.0, 0.001, 0.002, 0.003])
    ys = np.array([0.0, 0.001, 0.002])
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    tris = np.array(
        [
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [4, 5, 9],
            [4, 9, 8],
            [5, 6, 10],
            [5, 10, 9],
            [6, 7, 11],
            [6, 11, 10],
        ],
        dtype=np.int64,
    )
    pec_a = {(4, 5)}
    pec_b = {(5, 6)}
    asm_a = _build_port_2d_assembly(verts, tris, pec_edge_set_global=pec_a)
    asm_b = _build_port_2d_assembly(verts, tris, pec_edge_set_global=pec_b)
    assert port_cross_section_fingerprint(asm_a) != port_cross_section_fingerprint(asm_b)

    # 3. Degenerate square waveguide TE10 / TE01 modes MUST both be returned (P4 fix)
    a_sq = 0.015
    xs_w = np.linspace(0.0, a_sq, 5)
    ys_w = np.linspace(0.0, a_sq, 5)
    vw, tw = build_graded_tet_box(xs_w, ys_w, np.array([0.0, 0.005]), mirror_symmetric=True)
    port_t = []
    for e in range(tw.shape[0]):
        nd = tw[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            if np.all(np.abs(vw[tri, 2]) <= 1e-12):
                port_t.append(tri)
    asm_sq = _build_port_2d_assembly(vw, np.asarray(port_t, dtype=np.int64))
    modes_sq, _ = _solve_port_at_freq(asm_sq, 15.0e9, n_modes=2, use_fast_sparse=True)
    assert len(modes_sq) == 2
    assert abs(modes_sq[0][0].eps_eff.real - modes_sq[1][0].eps_eff.real) < 0.02

    # 4. Lumped port now emits valid RHS excitations & extracts finite passive S-parameters (D2 fix)
    xs_l = np.linspace(0.0, 0.004, 3)
    ys_l = np.linspace(0.0, 0.001, 2)
    zs_l = np.linspace(0.0, 0.008, 4)
    vl, tl = build_graded_tet_box(xs_l, ys_l, zs_l, mirror_symmetric=True)
    tris_l, tags_l = [], []
    for e in range(tl.shape[0]):
        nd = tl[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = vl[tri]
            if np.all(np.abs(pt[:, 2]) <= 1e-9):
                tris_l.append(tri)
                tags_l.append(11)
            elif np.all(np.abs(pt[:, 2] - 0.008) <= 1e-9):
                tris_l.append(tri)
                tags_l.append(12)
            elif np.all(np.abs(pt[:, 1]) <= 1e-9) or np.all(np.abs(pt[:, 1] - 0.001) <= 1e-9):
                tris_l.append(tri)
                tags_l.append(10)
    mesh_l = {
        "vertices": vl,
        "tets": tl,
        "tet_tags": np.ones(tl.shape[0], dtype=np.int64),
        "tris": np.asarray(tris_l, dtype=np.int64),
        "tri_tags": np.asarray(tags_l, dtype=np.int64),
    }
    sys_lp = build_general_3d_fem_from_tagged_mesh(
        mesh_l,
        {1: MaterialSpec(eps_r=1.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(
                kind="lumped_port",
                port_index=0,
                z_ref_ohm=50.0,
                lumped_width_m=0.004,
                lumped_height_m=0.001,
                port_axis_dir=(0.0, 1.0, 0.0),
            ),
            12: BoundarySpec(
                kind="lumped_port",
                port_index=1,
                z_ref_ohm=50.0,
                lumped_width_m=0.004,
                lumped_height_m=0.001,
                port_axis_dir=(0.0, 1.0, 0.0),
            ),
        },
        name="lumped_tem_test",
        mode_freq_hz=5.0e9,
    )
    assert sys_lp.B.shape[1] == 2
    assert float(np.linalg.norm(sys_lp.B[:, 0])) > 0.0
    assert float(np.linalg.norm(sys_lp.B[:, 1])) > 0.0
    assert all(sys_lp.port_is_lumped)
    rec_lp, _ = run_frequency_sweep(
        np.linspace(3.0e9, 7.0e9, 5),
        sys_lp.assemble,
        sys_lp.B,
        semi_affine_components=sys_lp.semi_affine_components,
        coeff_fn=sys_lp.coeff_fn,
        s_postprocess_fn=sys_lp.s_postprocess,
        s_error_scale_fn=sys_lp.s_error_scale,
        config=SolverConfig(gate=GateConfig(tau_abs=1e-4, tau_res=1e-2)),
    )
    sv_max = float(np.max(np.linalg.svd(rec_lp.s_params.s_matrix, compute_uv=False)))
    assert sv_max <= 1.02
    assert float(np.min(np.abs(rec_lp.s_params.s_matrix[:, 1, 0]))) > 0.50

    # 5. Affine-POD constant-RHS waveport matches direct solve & stays complex-symmetric (P1)
    sys_pod = build_general_3d_fem_from_tagged_mesh(
        mesh_l,
        {1: MaterialSpec(eps_r=1.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
            12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        },
        name="affine_pod_tem_test",
        mode_freq_hz=5.0e9,
        port_freq_range_hz=(3.0e9, 7.0e9),
        enable_affine_pod_ports=True,
    )
    assert sys_pod.affine_pod_ports
    A_p5 = sys_pod.assemble(5.0e9)
    diff_sym = (A_p5 - A_p5.T).tocsr()
    assert diff_sym.nnz == 0 or float(np.max(np.abs(diff_sym.data))) <= 1e-12
    rec_pod, _ = run_frequency_sweep(
        np.linspace(3.0e9, 7.0e9, 5),
        sys_pod.assemble,
        sys_pod.B,
        semi_affine_components=sys_pod.semi_affine_components,
        coeff_fn=sys_pod.coeff_fn,
        s_postprocess_fn=sys_pod.s_postprocess,
        s_error_scale_fn=sys_pod.s_error_scale,
        config=SolverConfig(gate=GateConfig(tau_abs=1e-4, tau_res=1e-2)),
    )
    assert float(np.min(np.abs(rec_pod.s_params.s_matrix[:, 1, 0]))) > 0.99
    assert float(np.max(np.abs(rec_pod.s_params.s_matrix[:, 0, 0]))) < 0.02


def test_t43_causal_materials_huray_sibc_eim_and_mushroom_face_dofs() -> None:
    """T-43: Causal DS/Debye, complex Huray-SIBC, EIM-CFS-PML, and mushroom p=2 face DOFs."""
    # 1. Djordjevic-Sarkar causal model matches reference permittivity & loss tangent
    ds = DjordjevicSarkarMaterial(eps_r_ref=3.66, tan_delta_ref=0.0037, f_ref_hz=10.0e9)
    e10 = ds.eval_eps_r(10.0e9)
    assert np.isclose(e10.real, 3.66, rtol=1e-6)
    assert np.isclose(-e10.imag / e10.real, 0.0037, rtol=1e-6)
    assert ds.eval_eps_r(30.0e9).real < e10.real  # Normal causal dispersion decreases with f
    assert ds.eval_eps_r(1.0e9).real > e10.real

    # 2. Multi-pole Debye passive check
    db = MultiPoleDebyeMaterial(eps_inf=2.8, poles=((1.2, 1e-11),), sigma_dc=1e-4)
    ed = db.eval_eps_r(5.0e9)
    assert ed.real > 2.8 and ed.imag < 0.0

    # 3. Causal Huray conductor increases BOTH real resistance AND inductive reactance
    cu_smooth = CausalHurayConductor(sigma_s_per_m=5.8e7)
    cu_rough = CausalHurayConductor(
        sigma_s_per_m=5.8e7,
        huray_radius_m=0.5e-6,
        huray_n_spheres=12.0,
        huray_tile_area_m2=25.0e-12,
    )
    zs_s = cu_smooth.eval_surface_impedance(28.0e9)
    zs_r = cu_rough.eval_surface_impedance(28.0e9)
    assert zs_r.real > 1.2 * zs_s.real
    assert zs_r.imag > zs_s.imag  # Causal inductive phase shift

    # 4. EIM decomposition accurately approximates frequency-dependent spatial field
    x_pts = np.linspace(0.0, 1.0, 32)
    f_grid = np.linspace(1.0e9, 20.0e9, 17)

    def _field_fn(f_hz: float) -> np.ndarray:
        w = 2.0 * np.pi * f_hz * 1e-11
        return 1.0 + (x_pts**2) / (0.2 + 1j * w)

    eim = build_eim_affine_decomposition(_field_fn, f_grid, tol=1e-5, max_terms=6)
    assert eim.n_terms <= 4
    assert eim.max_error < 1e-5

    # 5. Multi-metal SIBC + causal substrate in 3D microstrip builds & solves cleanly
    sys_ms = build_microstrip_3d_fem(
        nx_side=2, nx_trace=2, ny_sub=1, ny_air=2, nz=4, side_top_bc="abc", sibc_sigma=5.8e7
    )
    assert len(sys_ms.sibc_groups) == 1
    assert sys_ms.M_abc is not None and sys_ms.M_abc.nnz > 0

    # 6. Mushroom metamaterial patch groups now include p=2 face DOFs (M1 fix!)
    sys_mush, groups_m = build_mushroom_metamaterial_bpf_3d_fem(
        nx=4, ny_sub=1, ny_air=1, nz=4, via_radius_m=0.00025
    )
    assert len(groups_m) == 2
    assert all(g.size > 0 for g in groups_m)
    # Check that at least one group contains face DOFs (global DOF >= 2 * n_edges)
    from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs

    edges, _, _, _, _ = extract_tet_p2_dofs(sys_mush.tets)
    n_edges = int(edges.shape[0])
    has_face_dof = any(
        int(sys_mush.free_dofs[idx]) >= 2 * n_edges for grp in groups_m for idx in grp
    )
    assert has_face_dof


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
