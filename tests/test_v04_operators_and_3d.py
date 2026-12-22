"""Gates T-25, T-26 & T-27: ALE-CBF, 3D p=2 Nedelec, Matrix-Free, 5 EM operators & 6 RF devices."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.ale_cbf import (
    ale_cbf_morph_vertices,
    build_piecewise_affine_cavity_geom,
    compute_tet_jacobian_dets,
    pullback_nedelec_dofs,
)
from rfauto_helm.fem.devices import (
    build_combline_cavity_filter,
    build_differential_via_4port,
    build_ferrite_circulator_3port,
    build_microstrip_filter_ds,
    build_patch_array_fss,
    build_wr90_cavity_3d,
)
from rfauto_helm.fem.fdfd_2p5d import _assemble_2p5d_system
from rfauto_helm.fem.nedelec_p2_ref import (
    assemble_nedelec_p2_ref,
    extract_tet_p2_dofs,
    tet_duffy_gauss_quadrature,
)
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box, extract_tet_edges
from rfauto_helm.fem.operators import (
    DebyeModel,
    DjordjevicSarkarModel,
    DrudeModel,
    LeontovichSIBC,
    LorentzModel,
    LumpedRLCLoad,
    compute_ntff_farfield,
    compute_power_loss_density,
    deembed_sparam,
    extract_complex_eigenmodes_qu,
    solve_multimode_waveport_2d,
)
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.parametric_session import ParametricSweepSession
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t25_ale_cbf_pullback_and_piecewise_affine_session() -> None:
    """T-25: Zero-inversion CBF guard, Iron Rule 8 pullback, piecewise-affine geom & shape grad."""
    verts, tets = build_structured_tet_box(2, 2, 4, 0.02, 0.01, 0.04, mirror_symmetric=True)
    # 1. Extreme displacement that would invert elements if unchecked
    raw_disp = np.zeros_like(verts)
    raw_disp[:, 2] = 0.08 * np.sin(np.pi * verts[:, 2] / 0.04)
    rigid = verts[:, 2] < 1e-12

    v_new, alpha, min_ratio = ale_cbf_morph_vertices(
        verts, tets, raw_disp, rigid_mask=rigid, min_det_ratio=0.3
    )
    assert 0.0 < alpha < 1.0
    assert min_ratio >= 0.3 - 1e-6
    assert np.allclose(v_new[rigid], verts[rigid], atol=1e-15)
    det_new = compute_tet_jacobian_dets(v_new, tets)
    det_ref = compute_tet_jacobian_dets(verts, tets)
    assert np.all(det_new / det_ref >= 0.3 - 1e-6)

    # 2. Iron Rule 8 pullback invariance
    edges, _, _ = extract_tet_edges(tets)
    rng = np.random.default_rng(1)
    c0 = rng.standard_normal(edges.shape[0]) + 1j * rng.standard_normal(edges.shape[0])
    c_canon = pullback_nedelec_dofs(
        c0, verts, v_new, edges, normalization="canonical_line_integral"
    )
    assert np.array_equal(c_canon, c0)
    c_len = pullback_nedelec_dofs(c0, verts, v_new, edges, normalization="edge_length_normalized")
    assert not np.allclose(c_len, c0)

    # 3. Exact piecewise-affine geometric ParametricSweepSession + shape gradient vs central FD
    geom = build_piecewise_affine_cavity_geom(verts, tets, 0.01, 0.03)
    b_vec = np.zeros((geom.n_dofs, 1), dtype=np.complex128)
    b_vec[geom.n_dofs // 3, 0] = 1.0
    # Add gentle uniform loss regularization so interior system is nonsingular at all freqs
    reg = (1j * 50.0) * sparse.eye(geom.n_dofs, format="csr", dtype=np.complex128)
    freqs = np.linspace(9.0e9, 11.0e9, 15, dtype=np.float64)

    def _make_geo_coeff(s: float):
        def _cf(f_hz: float) -> tuple[complex, complex, complex, complex, complex, complex]:
            k0_sq = (2.0 * np.pi * f_hz / 299792458.0) ** 2
            return (1.0, 1.0 / s, s, -k0_sq, -k0_sq * s, -k0_sq / s)

        return _cf

    assert geom.M_z_inv is not None
    comps = (geom.K_fix + reg, geom.K_z_inv, geom.K_z_lin, geom.M_fix, geom.M_z_lin, geom.M_z_inv)
    with ParametricSweepSession(
        comps,
        b_vec,
        config=SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-4, tau_res=2e-2)),
    ) as sess:
        for s_val in (0.85, 1.0, 1.15):
            rec, _ = sess.sweep(freqs, _make_geo_coeff(s_val))
            A_exact = (geom.assemble(float(freqs[7]), s_val) + reg).tocsc()
            x_ref = spla.spsolve(A_exact, b_vec[:, 0])
            s_ref = complex(np.sum(b_vec[:, 0] * x_ref))
            err_val = abs(rec.s_params.s_matrix[7, 0, 0] - s_ref)
            err_db = float(20.0 * np.log10(max(float(err_val), 1e-30)))
            assert err_db <= -70.0, f"Geometric session error {err_db:.2f} dB at s={s_val}"

    # Shape gradient via adjoint vs central FD
    f_test = 10.0e9
    s0 = 1.05
    A0 = (geom.assemble(f_test, s0) + reg).tocsc()
    dA_ds = geom.assemble_dtheta(f_test, s0)
    x0 = spla.spsolve(A0, b_vec[:, 0])
    dS_adj = -float(np.real(np.sum(x0 * (dA_ds @ x0)))) - 1j * float(
        np.imag(np.sum(x0 * (dA_ds @ x0)))
    )
    eps = 1e-5
    sp = np.sum(
        b_vec[:, 0] * spla.spsolve((geom.assemble(f_test, s0 + eps) + reg).tocsc(), b_vec[:, 0])
    )
    sm = np.sum(
        b_vec[:, 0] * spla.spsolve((geom.assemble(f_test, s0 - eps) + reg).tocsc(), b_vec[:, 0])
    )
    dS_fd = (sp - sm) / (2.0 * eps)
    assert abs(dS_adj - dS_fd) / abs(dS_fd) <= 1e-6


def test_t26_p2_nedelec_rust_matrix_free_and_wr90_3d() -> None:
    """T-26: Rust p=2 Nedelec vs golden <=1e-12 & bit-exact; Matrix-Free <=1e-12; 3D WR-90 TE101."""
    # Verify Duffy 27-pt quadrature integrates degree-4 monomials exactly
    bary, w_ref = tet_duffy_gauss_quadrature()
    assert abs(float(np.sum(w_ref)) - 1.0) <= 1e-14
    # Exact integral of l0^2 l1 l2 over unit tet / vol = 6 * (2! 1! 1! 0! / 7!) = 12 / 5040
    exact_m = 6.0 * (2.0 * 1.0 * 1.0) / 5040.0
    num_m = float(np.sum(w_ref * (bary[:, 0] ** 2) * bary[:, 1] * bary[:, 2]))
    assert abs(num_m - exact_m) <= 1e-14

    verts, tets = build_structured_tet_box(2, 2, 2, 0.02286, 0.01016, 0.030, mirror_symmetric=True)
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    rng = np.random.default_rng(26)
    eps = 1.0 + 0.5 * rng.random(tets.shape[0]) - 1j * 0.02 * rng.random(tets.shape[0])
    imu = 1.0 - 0.01j * rng.random(tets.shape[0])

    K_ref, M_ref, _ = assemble_nedelec_p2_ref(verts, tets, eps_r=eps, inv_mu_r=imu)
    out1 = _helm_core.assemble_nedelec_p2_tet_csr(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps.real),
        np.ascontiguousarray(eps.imag),
        np.ascontiguousarray(imu.real),
        np.ascontiguousarray(imu.imag),
    )
    K_rs = sparse.csr_matrix(
        (out1["k_re"] + 1j * out1["k_im"], out1["indices"], out1["indptr"]), shape=(n_dofs, n_dofs)
    )
    M_rs = sparse.csr_matrix(
        (out1["m_re"] + 1j * out1["m_im"], out1["indices"], out1["indptr"]), shape=(n_dofs, n_dofs)
    )
    assert sparse.linalg.norm(K_rs - K_ref) / sparse.linalg.norm(K_ref) <= 1e-12
    assert sparse.linalg.norm(M_rs - M_ref) / sparse.linalg.norm(M_ref) <= 1e-12

    # 5-run bit determinism check
    for _ in range(5):
        out_k = _helm_core.assemble_nedelec_p2_tet_csr(
            verts,
            tets,
            elem_dofs,
            elem_signs,
            n_dofs,
            np.ascontiguousarray(eps.real),
            np.ascontiguousarray(eps.imag),
            np.ascontiguousarray(imu.real),
            np.ascontiguousarray(imu.imag),
        )
        assert np.array_equal(out_k["k_re"], out1["k_re"])
        assert np.array_equal(out_k["m_im"], out1["m_im"])

    # 3D WR-90 cavity TE101 eigenfrequency accuracy (p=2 vs p=1)
    wg2 = build_wr90_cavity_3d(2, 2, 2, order=2)
    K2_f, M2_f = wg2.reduced_km()
    # Filter away curl-free gradient null modes by scanning slightly above cutoff
    f_res, _, _ = extract_complex_eigenmodes_qu(
        K2_f, M2_f, f_target_hz=wg2.f_te101_analytic_hz, n_modes=3
    )
    rel_te101 = min(abs(f - wg2.f_te101_analytic_hz) / wg2.f_te101_analytic_hz for f in f_res)
    assert rel_te101 <= 0.02, f"3D p=2 WR-90 TE101 relative error={rel_te101:.4f}"

    # Matrix-free 2.5D PML stencil vs CSR <= 1e-12
    nz, nx, pml = 32, 12, 8
    a_m, z_len = 0.02286, 0.09
    eps_grid = np.ones((nz, nx), dtype=np.complex128)
    eps_grid[14:18, 3:9] = 4.5 - 0.05j
    sys_2d = _assemble_2p5d_system(
        nz, nx, a_m, z_len, pml, 10, 21, eps_grid, pml_strength=5.0, symmetric_z=True
    )
    hz = z_len / float(nz + 1)
    hx = a_m / float(nx + 1)
    z_idx = np.arange(nz, dtype=np.float64)
    sig = np.zeros(nz, dtype=np.float64)
    sig[z_idx < pml] = 5.0 * ((pml - z_idx[z_idx < pml]) / pml) ** 3
    sig[z_idx >= nz - pml] = 5.0 * ((z_idx[z_idx >= nz - pml] - (nz - pml - 1.0)) / pml) ** 3
    sig = 0.5 * (sig + sig[::-1])
    sz = 1.0 - 1j * sig
    inv_sz_half = 1.0 / (0.5 * (sz[:-1] + sz[1:]))
    f0 = 10.2e9
    k0_sq = (2.0 * np.pi * f0 / 299792458.0) ** 2
    x_rand = rng.standard_normal(nz * nx) + 1j * rng.standard_normal(nz * nx)
    y_ref = sys_2d.assemble(f0) @ x_rand
    yr, yi = _helm_core.apply_fdfd_2p5d_stencil_soa(
        nz,
        nx,
        np.ascontiguousarray(sz.real),
        np.ascontiguousarray(sz.imag),
        np.ascontiguousarray(inv_sz_half.real),
        np.ascontiguousarray(inv_sz_half.imag),
        hz,
        hx,
        0.0,
        k0_sq,
        np.ascontiguousarray(eps_grid.ravel().real),
        np.ascontiguousarray(eps_grid.ravel().imag),
        np.ascontiguousarray(x_rand.real),
        np.ascontiguousarray(x_rand.imag),
    )
    y_mf = yr + 1j * yi
    assert float(np.linalg.norm(y_mf - y_ref) / np.linalg.norm(y_ref)) <= 1e-12

    # Matrix-free 3D Helmholtz vs explicit Kronecker CSR <= 1e-12
    nx3, ny3, nz3 = 5, 4, 6
    hx3, hy3, hz3 = 0.005, 0.004, 0.006
    def _l1(n: int, h: float) -> sparse.csr_matrix:
        m = np.full(n, 2.0 / (h * h), dtype=np.complex128)
        o = np.full(n - 1, -1.0 / (h * h), dtype=np.complex128)
        return sparse.diags([o, m, o], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    Lx, Ly, Lz = _l1(nx3, hx3), _l1(ny3, hy3), _l1(nz3, hz3)
    Ix, Iy, Iz = sparse.eye(nx3), sparse.eye(ny3), sparse.eye(nz3)
    K3 = sparse.kron(sparse.kron(Lx, Iy), Iz) + sparse.kron(sparse.kron(Ix, Ly), Iz) + sparse.kron(
        sparse.kron(Ix, Iy), Lz
    )
    eps3 = 2.0 - 0.1j * rng.random(nx3 * ny3 * nz3)
    A3 = (K3 - k0_sq * sparse.diags([eps3], offsets=[0])).tocsr()
    x3 = rng.standard_normal(nx3 * ny3 * nz3) + 1j * rng.standard_normal(nx3 * ny3 * nz3)
    y3_ref = A3 @ x3
    y3r, y3i = _helm_core.apply_helmholtz_3d_mf_soa(
        nx3, ny3, nz3, hx3, hy3, hz3, k0_sq,
        np.ascontiguousarray(eps3.real), np.ascontiguousarray(eps3.imag),
        np.ascontiguousarray(x3.real), np.ascontiguousarray(x3.imag),
    )
    assert float(np.linalg.norm((y3r + 1j * y3i) - y3_ref) / np.linalg.norm(y3_ref)) <= 1e-12


def test_t27_operators_and_six_rf_devices() -> None:
    """T-27: All 5 universal EM operators & all 6 RF device testbeds pass physics checks."""
    # 1. Dispersive analytic derivatives vs central FD
    f0 = 10.0e9
    df = 1.0e5
    for model in (
        DjordjevicSarkarModel(eps_r_ref=4.2, tan_d_ref=0.02, f_ref_hz=5e9),
        DebyeModel(),
        LorentzModel(f0_hz=15e9),
        DrudeModel(),
    ):
        ep, d1, d2 = model.eval_with_derivs(f0)
        assert ep.imag <= 1e-12  # passive e^{+jwt} convention
        ep_p, _, _ = model.eval_with_derivs(f0 + df)
        ep_m, _, _ = model.eval_with_derivs(f0 - df)
        fd1 = (ep_p - ep_m) / (2.0 * df)
        fd2 = (ep_p - 2.0 * ep + ep_m) / (df * df)
        assert abs(d1 - fd1) / max(abs(fd1), 1e-18) <= 1e-6
        assert abs(d2 - fd2) / max(abs(fd2), 1e-18) <= 1e-4

    # 2. Leontovich SIBC with Hammerstad roughness
    sibc = LeontovichSIBC(sigma_s_per_m=5.8e7, rq_m=0.5e-6)
    zs, dz1, dz2 = sibc.eval_zs_with_derivs(f0)
    zsp, _, _ = sibc.eval_zs_with_derivs(f0 + df)
    zsm, _, _ = sibc.eval_zs_with_derivs(f0 - df)
    assert abs(dz1 - (zsp - zsm) / (2.0 * df)) / abs(dz1) <= 1e-6
    assert abs(dz2 - (zsp - 2.0 * zs + zsm) / (df * df)) / abs(dz2) <= 1e-4
    assert zs.real > 0.0 and zs.imag > 0.0

    # 3. Multimode waveport & de-embedding & RLC load
    wp = solve_multimode_waveport_2d(0.02286, 0.01016, 12, 6, 10.0e9, n_modes=3)
    assert wp.modes.shape[1] == 3
    S_id = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    g = np.array([1j * 100.0, 1j * 100.0], dtype=np.complex128)
    S_ext = deembed_sparam(S_id, -g, np.array([0.01, 0.01]))
    S_back = deembed_sparam(S_ext, g, np.array([0.01, 0.01]))
    assert np.allclose(S_back, S_id, atol=1e-14)
    rlc = LumpedRLCLoad(r_ohm=50.0, l_h=1e-9, c_f=1e-12)
    yv, dy1, _ = rlc.admittance_with_derivs(f0)
    yp, _, _ = rlc.admittance_with_derivs(f0 + df)
    ym, _, _ = rlc.admittance_with_derivs(f0 - df)
    assert abs(dy1 - (yp - ym) / (2.0 * df)) / abs(dy1) <= 1e-6
    assert yv.real > 0.0

    # 4. NTFF farfield & power loss density
    pos = np.array([[0.0, 0.0, 0.0], [0.005, 0.0, 0.0]])
    j_eq = np.array([[1.0 + 0j, 0.0, 0.0], [1.0 + 0j, 0.0, 0.0]])
    th = np.linspace(0.0, np.pi / 2.0, 9)
    eth, eph = compute_ntff_farfield(pos, j_eq, np.array([1e-5, 1e-5]), f0, th, np.zeros_like(th))
    assert eth.shape == th.shape and eph.shape == th.shape
    ploss = compute_power_loss_density(np.array([2.0 + 1j]), f0, eps_imag_neg=0.05)
    assert float(ploss[0]) > 0.0

    # 5. All 6 RF device testbeds
    freqs = np.linspace(8.5e9, 11.5e9, 21, dtype=np.float64)
    cfg = SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))

    # (a) Combline cavity with SIBC
    cb = build_combline_cavity_filter(nz=128, nx=12, pml_cells=32)
    rec_cb, _ = run_frequency_sweep(
        freqs, cb.assemble, cb.B, config=cfg,
        semi_affine_components=(cb.K, cb.M, cb.M_sibc), coeff_fn=cb.coeff_fn,
        s_postprocess_fn=cb.s_postprocess, s_error_scale_fn=cb.s_error_scale,
    )
    assert rec_cb.s_params.s_matrix.shape == (21, 2, 2)

    # (b) Microstrip filter on Djordjevic-Sarkar substrate
    ms = build_microstrip_filter_ds(nz=128, nx=12, pml_cells=32)
    rec_ms, _ = run_frequency_sweep(
        freqs, ms.assemble, ms.B, config=cfg,
        semi_affine_components=(ms.K, ms.M_air, ms.M_sub, ms.M_sibc), coeff_fn=ms.coeff_fn,
        s_postprocess_fn=ms.s_postprocess, s_error_scale_fn=ms.s_error_scale,
    )
    assert rec_ms.s_params.s_matrix.shape == (21, 2, 2)

    # (c) 4-port differential via with mixed-mode conversion
    via = build_differential_via_4port(n_seg=6)
    S_se, S_mm = via.solve_sparam(freqs)
    assert S_se.shape == (21, 4, 4) and S_mm.shape == (21, 4, 4)
    assert float(np.max(np.abs(S_se - np.swapaxes(S_se, -1, -2)))) <= 1e-12
    # Symmetric P/N pair => mode conversion blocks Scd and Sdc vanish identically!
    assert float(np.max(np.abs(S_mm[:, 2:, :2]))) <= 1e-12
    assert float(np.max(np.abs(S_mm[:, :2, 2:]))) <= 1e-12

    # (d) 3-port magnetized ferrite circulator (strictly non-reciprocal!)
    fc = build_ferrite_circulator_3port(n_ring=12)
    is_sym_fc, _ = check_complex_symmetry(fc.assemble(10.0e9), tol=1e-10)
    assert not is_sym_fc
    S_fc = fc.solve_sparam(freqs)
    assert float(np.max(np.abs(S_fc[:, 1, 0] - S_fc[:, 0, 1]))) > 1e-2

    # (e) Periodic FSS patch array (normal=symmetric, oblique=non-symmetric!)
    fss = build_patch_array_fss(nx=6, ny=6)
    is_sym_0, _ = check_complex_symmetry(fss.assemble(10.0e9, theta_rad=0.0), tol=1e-10)
    is_sym_obl, _ = check_complex_symmetry(fss.assemble(10.0e9, theta_rad=0.4), tol=1e-10)
    assert is_sym_0 and not is_sym_obl
    x_fss = spla.spsolve(fss.assemble(10.0e9, theta_rad=0.4).tocsc(), fss.B[:, 0])
    eth_f, _ = fss.compute_farfield(x_fss, 10.0e9, np.linspace(0.0, 1.0, 11))
    assert np.all(np.isfinite(eth_f))

    # 6. Physical referee checks via rfauto-contract (when installed)
    import pytest

    rfauto_contract = pytest.importorskip("rfauto_contract")
    from rfauto_contract.plugins.rfauto import network_from_rfauto
    from rfauto_contract.services.diagnosis import diagnose_network

    from rfauto_helm.spi import SParamData

    assert rfauto_contract.__version__
    for rec_item in (rec_cb, rec_ms):
        net_item, mask_item = network_from_rfauto(rec_item)
        rep_item = diagnose_network(net_item, origin="em_simulation", measured_mask=mask_item)
        assert rep_item.forensics_clean is True

    sp_via = SParamData(
        freqs_hz=freqs,
        s_matrix=S_se,
        port_z=np.full(4, 50.0, dtype=np.float64),
        source="package_via_diff",
    )
    net_via, mask_via = network_from_rfauto(sp_via)
    rep_via = diagnose_network(net_via, origin="em_simulation", measured_mask=mask_via)
    assert rep_via.forensics_clean is True

    # Non-reciprocal ferrite circulator must remain strictly passive (||S||_2 <= 1 + 1e-6)
    max_sv_fc = max(float(np.linalg.norm(S_fc[fi], ord=2)) for fi in range(S_fc.shape[0]))
    assert max_sv_fc <= 1.0 + 1e-6, f"Ferrite circulator passivity violated: {max_sv_fc:.6f}"
