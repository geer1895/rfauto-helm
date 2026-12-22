"""Wave W5 (`rfauto-helm 1.8.0`, Contract `C-180-1`) comprehensive verification suite.

Validates all four W5 technical pillars with zero external GPU/Gmsh/GPL dependencies:
1. Rust `rayon` `p=3` 44-DOF static condensation (`crates/helm_core/src/nedelec_p3.rs`,
   `<= 1e-12` vs Python FP64 golden reference, exact complex symmetry `<= 1e-13`) +
   conformal hybrid `hp` (`p=1/2/3`, zero hanging nodes) + 2D `p=3` vector waveport
   (15 vec + 10 sca DOFs/tri, `bilin_dot` non-conjugate normalization, super-convergent vs `p=2`).
2. Multi-port analytic conversion-matrix Harmonic Balance (`MultiPortHarmonicBalanceSolver`
   coupled to 3D EM internal ports via `InternalPortNetwork.internal_port_admittance` /
   `s_to_y_multiport`): analytic Jacobian vs central FD `< 1e-9` (zero FD Jacobian), quadratic
   Newton convergence to `<= 1e-11`, PA/limiter gain & HD2/HD3 co-simulation.
3. True Grivet-Talocia / Gustavsen Hamiltonian eigenvalue-perturbation passivity enforcement
   + pure 2-terminal Foster RLGC SPICE `.subckt` synthesis (`macromodel_tdr.py`): clears ALL
   pure-imaginary eigenvalues of the bounded-real Hamiltonian with much smaller in-band distortion
   than naive global scaling, preserves exact reciprocity, and reproduces `S(f)` via nodal MNA
   to `<= 1e-8` — STRICTLY opt-in for SPICE `.subckt` export ONLY (never mutates `.sNp`!).
4. Experimental FP64-caged learned warm-start / preconditioner & SPD anisotropic mesh metric
   (`learned_caged_precond.py`, `block_gcro_dr.py`, `error_estimator.py`): guarantees outer
   FP64 `<= 1e-11` residual, 100% Blacklist #7 anti-phase warm-start rejection, honest
   `red_carded = (speedup_ratio <= 1.0)` verdicts (`DEFAULT_LEARNED_PRECOND_ENABLED is False`),
   strict SPD clamping on adversarial indefinite learned mesh metrics, and honest benchmark doc.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from rfauto_helm.active.circuit_cosim import (
    HarmonicBalanceSolver,
    InternalPortNetwork,
    MultiPortHarmonicBalanceSolver,
    s_to_y_multiport,
)
from rfauto_helm.fem.error_estimator import MeshFidelityReport, assess_anisotropic_mesh_metric_p2
from rfauto_helm.fem.hybrid_p_fem import (
    build_conformal_hp_p1_p2_p3_operator,
    select_hp_element_orders,
)
from rfauto_helm.fem.nedelec_p3 import (
    assemble_nedelec_p3_condensed,
    assemble_nedelec_p3_condensed_ref,
)
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.waveport_2d_fem import (
    _DUNAVANT_12_PTS,
    _DUNAVANT_12_WTS,
    solve_waveport_2d_fem,
    solve_waveport_2d_p3_fem,
)
from rfauto_helm.sipi.macromodel_tdr import (
    MatrixRationalMacromodel,
    audit_passivity_hamiltonian,
    enforce_passivity_hamiltonian,
    eval_foster_rlgc_subckt_freq,
    export_spice_subckt,
    fit_matrix_vector_fitting,
    macromodel_s_to_y,
    macromodel_to_state_space,
    state_space_to_macromodel,
)
from rfauto_helm.solver.block_gcro_dr import block_gcro_dr_solve
from rfauto_helm.solver.learned_caged_precond import (
    DEFAULT_LEARNED_PRECOND_ENABLED,
    AnisotropicMeshMetricField,
    compute_anisotropic_mesh_metric,
    run_honest_learned_precond_benchmark,
)

pytestmark = pytest.mark.rust_ext


def test_w5_rust_p3_static_condensation_conformal_hp_and_2d_p3_waveport() -> None:
    """Rust rayon p=3 matches FP64 gold <= 1e-12; conformal hp zero hanging; 2D p=3 beats p=2."""
    xs = np.linspace(0.0, 0.02286, 4)
    ys = np.linspace(0.0, 0.01016, 3)
    zs = np.linspace(0.0, 0.018, 4)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=False)
    k0 = 2.0 * np.pi * 10.0e9 / 299_792_458.0
    rng = np.random.default_rng(180)
    eps_r = 1.0 + 2.5 * rng.random(tets.shape[0]) - 0.04j * rng.random(tets.shape[0])
    imu_r = 1.0 - 0.01j * rng.random(tets.shape[0])

    # 1. Rust rayon p=3 static condensation vs pure-Python FP64 golden reference
    op_py = assemble_nedelec_p3_condensed_ref(verts, tets, k0, eps_r=eps_r, inv_mu_r=imu_r)
    op_rs = assemble_nedelec_p3_condensed(
        verts, tets, k0, eps_r=eps_r, inv_mu_r=imu_r, use_rust=True
    )
    assert op_rs.backend == "rust_rayon"
    assert op_rs.n_interior_bubbles_eliminated == 6 * tets.shape[0]
    assert op_rs.n_skeleton_dofs == op_py.n_skeleton_dofs

    diff_a = float(
        np.linalg.norm((op_rs.A_condensed - op_py.A_condensed).data)
        / np.linalg.norm(op_py.A_condensed.data)
    )
    sym_a = float(
        np.linalg.norm((op_rs.A_condensed - op_rs.A_condensed.T).data)
        / np.linalg.norm(op_rs.A_condensed.data)
    )
    assert diff_a <= 1e-12, f"Rust p=3 A_condensed vs gold err {diff_a:.3e}"
    assert sym_a <= 1e-13, f"Rust p=3 complex symmetry err {sym_a:.3e}"

    x_s = rng.standard_normal(op_rs.n_skeleton_dofs) + 1j * rng.standard_normal(
        op_rs.n_skeleton_dofs
    )
    b_py = np.concatenate(op_py.recover_interior_bubbles(x_s))
    b_rs = np.concatenate(op_rs.recover_interior_bubbles(x_s))
    diff_b = float(np.linalg.norm(b_rs - b_py) / np.linalg.norm(b_py))
    assert diff_b <= 1e-12, f"Rust p=3 bubble recovery err {diff_b:.3e}"

    # 2. Conformal hybrid hp (p=1 / p=2 / p=3) with zero hanging nodes
    eta_ind = np.linspace(0.0, 1.0, tets.shape[0])
    orders = select_hp_element_orders(eta_ind, p2_quantile=0.5, p3_quantile=0.85)
    assert set(orders.tolist()) == {1, 2, 3}
    hp_op = build_conformal_hp_p1_p2_p3_operator(verts, tets, k0, orders, eps_r=eps_r)
    assert hp_op.n_hanging_nodes == 0
    assert hp_op.n_p1_dofs > 0 and hp_op.n_p2_dofs > 0 and hp_op.n_p3_dofs > 0
    assert hp_op.dof_reduction_pct > 25.0
    sym_hp = float(
        np.linalg.norm((hp_op.A_hp - hp_op.A_hp.T).data) / np.linalg.norm(hp_op.A_hp.data)
    )
    assert sym_hp <= 1e-13

    # 3. 2D p=3 waveport (Dunavant-12 exactness + TE10 dispersion beating p=2 by >10x)
    for p_i in range(7):
        for p_j in range(7 - p_i):
            num = (
                float(
                    np.sum(
                        _DUNAVANT_12_WTS
                        * (_DUNAVANT_12_PTS[:, 0] ** p_i)
                        * (_DUNAVANT_12_PTS[:, 1] ** p_j)
                    )
                )
                * 0.5
            )
            ex = math.factorial(p_i) * math.factorial(p_j) / math.factorial(p_i + p_j + 2)
            assert abs(num - ex) < 1e-13

    a_wr90, b_wr90 = 0.02286, 0.01016
    xp = np.linspace(0.0, a_wr90, 3)
    yp = np.linspace(0.0, b_wr90, 2)
    pts_2d = np.array([[x, y, 0.0] for y in yp for x in xp], dtype=np.float64)
    tris_2d = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], dtype=np.int64)
    f_hz = 10.0e9
    k0_w = 2.0 * np.pi * f_hz / 299_792_458.0
    beta_exact = math.sqrt(k0_w**2 - (math.pi / a_wr90) ** 2)

    m_p2 = solve_waveport_2d_fem(pts_2d, tris_2d, f_hz, n_modes=1, use_fast_sparse=False)[0][0]
    m_p3 = solve_waveport_2d_p3_fem(pts_2d, tris_2d, f_hz, n_modes=1, use_fast_sparse=False)[0][0]
    err_p2 = abs(m_p2.beta.real - beta_exact) / beta_exact
    err_p3 = abs(m_p3.beta.real - beta_exact) / beta_exact
    assert err_p3 < 5e-5, f"2D p=3 TE10 beta error too large: {err_p3:.3e}"
    assert err_p3 < 0.1 * err_p2, f"2D p=3 ({err_p3:.3e}) did not beat p=2 ({err_p2:.3e}) by >10x"


def test_w5_multiport_analytic_conversion_matrix_hb_coupled_3d_ports() -> None:
    """Analytic conversion-matrix HB matches FD < 1e-9 & converges quadratically <= 1e-11."""
    f0 = 3.5e9
    H = 5
    P = 2

    def i_nl(v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v1, v2 = v_t[0], v_t[1]
        i1 = 0.002 * v1 + 0.005 * np.tanh(1.5 * v1)
        i2 = 0.04 * np.tanh(1.2 * v1) * (1.0 + 0.1 * v2) + 0.01 * v2 + 0.008 * (v2**3)
        n_pts = v_t.shape[1]
        g = np.zeros((2, 2, n_pts), dtype=np.float64)
        g[0, 0] = 0.002 + 0.005 * 1.5 / (np.cosh(1.5 * v1) ** 2)
        g[1, 0] = 0.04 * (1.2 / (np.cosh(1.2 * v1) ** 2)) * (1.0 + 0.1 * v2)
        g[1, 1] = 0.04 * np.tanh(1.2 * v1) * 0.1 + 0.01 + 0.024 * (v2**2)
        return np.vstack([i1, i2]), g

    def q_nl(v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v1, v2 = v_t[0], v_t[1]
        c0 = 0.4e-12
        q1 = c0 * (v1 + 0.15 * np.sin(v1))
        q2 = 0.2e-12 * (v2 + 0.1 * v1)
        n_pts = v_t.shape[1]
        c = np.zeros((2, 2, n_pts), dtype=np.float64)
        c[0, 0] = c0 * (1.0 + 0.15 * np.cos(v1))
        c[1, 0] = 0.02e-12
        c[1, 1] = 0.2e-12
        return np.vstack([q1, q2]), c

    # Build 4-port 3D EM package S-matrix (2 external RF ports + 2 internal PA ports)
    s_4p = np.zeros((H + 1, 4, 4), dtype=np.complex128)
    for h in range(H + 1):
        ph = -0.30 * h
        att = np.exp(-0.04 * h)
        # External port 0 -> internal port 2 (input match); internal port 3 -> external port 1 (out)
        s_4p[h, 0, 2] = s_4p[h, 2, 0] = 0.92 * att * np.exp(1j * ph)
        s_4p[h, 1, 3] = s_4p[h, 3, 1] = 0.90 * att * np.exp(1j * ph)
        s_4p[h, 2, 2] = 0.12 * np.exp(1j * ph)
        s_4p[h, 3, 3] = 0.14 * np.exp(1j * ph)
        s_4p[h, 2, 3] = s_4p[h, 3, 2] = 0.04 * np.exp(1j * ph)

    ipn = InternalPortNetwork(s_4p, external_ports=[0, 1], internal_ports=[2, 3])
    Y_em = ipn.internal_port_admittance(z0_ohm=50.0)
    assert Y_em.shape == (H + 1, 2, 2)
    # Direct s_to_y_multiport parity on internal 2x2 sub-block
    Y_dir = s_to_y_multiport(s_4p[:, 2:4, 2:4], z0_ohm=50.0)
    assert float(np.linalg.norm(Y_em - Y_dir)) <= 1e-13

    I_src = np.zeros((2, H + 1), dtype=np.complex128)
    I_src[0, 1] = 0.04 + 0.01j
    I_src[1, 0] = 0.02

    hb = MultiPortHarmonicBalanceSolver(f0, P, H, i_nl, q_nl)
    rng = np.random.default_rng(11)
    x_probe = rng.uniform(-0.4, 0.4, size=P * (2 * H + 1))
    _, J_an, _, _, _ = hb.eval_residual_and_analytic_jacobian(x_probe, Y_em, I_src)
    J_fd = np.empty_like(J_an)
    eps = 1e-6
    for col in range(x_probe.size):
        xp, xm = x_probe.copy(), x_probe.copy()
        xp[col] += eps
        xm[col] -= eps
        rp = hb.eval_residual(xp, Y_em, I_src)[0]
        rm = hb.eval_residual(xm, Y_em, I_src)[0]
        J_fd[:, col] = (rp - rm) / (2.0 * eps)
    jac_err = float(np.linalg.norm(J_an - J_fd) / np.linalg.norm(J_fd))
    assert jac_err < 1e-9, f"Analytic conversion-matrix Jacobian err {jac_err:.3e}"

    res = hb.solve(Y_em, I_src, tol=1e-11)
    assert res.converged is True
    assert res.jacobian_mode == "analytic_conversion_matrix"
    assert res.residual_norm <= 1e-11
    assert res.n_iters <= 12
    assert np.isfinite(res.p_out_dbm) and np.isfinite(res.hd3_dbc)

    # Also verify upgraded 1-port HarmonicBalanceSolver analytic Jacobian converges to <= 1e-11
    hb1 = HarmonicBalanceSolver(
        f0,
        H,
        i_nl_fn=lambda vt: (
            0.01 * vt + 0.02 * np.tanh(1.5 * vt),
            0.01 + 0.03 / (np.cosh(1.5 * vt) ** 2),
        ),
        q_nl_fn=lambda vt: (0.3e-12 * vt, np.full_like(vt, 0.3e-12)),
    )
    res1 = hb1.solve(Y_em[:, 0, 0], I_src[0], tol=1e-11)
    assert res1.converged is True and res1.residual_norm <= 1e-11


def test_w5_hamiltonian_eigenvalue_perturbation_and_foster_rlgc_subckt() -> None:
    """Hamiltonian perturbation clears jw eigs (< global-scale dist) & exact Foster RLGC."""
    freqs = np.linspace(0.5e9, 12.0e9, 81)
    s_true = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    tau = 65e-12
    for i, f in enumerate(freqs):
        att = np.exp(-0.04 * (f / 1e9))
        s21 = 0.94 * att * np.exp(-2j * np.pi * f * tau)
        s11 = 0.12 * np.exp(-2j * np.pi * f * 0.5 * tau)
        s_true[i] = [[s11, s21], [s21, s11]]

    mm = fit_matrix_vector_fitting(freqs, s_true, n_pole_pairs=4, n_iters=6)
    # Exact state-space round-trip verification (<= 1e-13)
    ss = macromodel_to_state_space(mm)
    mm_rt = state_space_to_macromodel(ss, mm.poles)
    assert (
        float(
            np.linalg.norm(mm_rt.eval_freq(freqs) - mm.eval_freq(freqs))
            / np.linalg.norm(mm.eval_freq(freqs))
        )
        <= 1e-13
    )

    # Inject a passivity violation to verify true Hamiltonian eigenvalue perturbation
    mm_bad = MatrixRationalMacromodel(
        poles=mm.poles.copy(), residues=mm.residues * 1.08, d_const=mm.d_const.copy(), n_ports=2
    )
    res_orig_snapshot = mm_bad.residues.copy()
    aud_bad = audit_passivity_hamiltonian(mm_bad)
    assert aud_bad.is_passive is False and aud_bad.n_imag_eigs > 0

    mm_ham, ok_ham = enforce_passivity_hamiltonian(
        mm_bad, freqs, method="hamiltonian_perturbation"
    )
    assert ok_ham is True
    # Input macromodel MUST never be mutated in-place
    assert np.array_equal(mm_bad.residues, res_orig_snapshot)

    aud_ham = audit_passivity_hamiltonian(mm_ham)
    assert aud_ham.is_passive is True and aud_ham.n_imag_eigs == 0
    assert mm_ham.max_singular_value(freqs) <= 1.0 + 1e-6

    # Gramian-weighted Hamiltonian perturbation must beat naive global scalar scaling on in-band fit
    mm_scl, ok_scl = enforce_passivity_hamiltonian(mm_bad, freqs, method="global_scaling")
    assert ok_scl is True
    s_bad = mm_bad.eval_freq(freqs)
    s_ham = mm_ham.eval_freq(freqs)
    dist_ham = float(np.linalg.norm(s_ham - s_bad) / np.linalg.norm(s_bad))
    dist_scl = float(np.linalg.norm(mm_scl.eval_freq(freqs) - s_bad) / np.linalg.norm(s_bad))
    assert dist_ham < 0.5 * dist_scl, f"Hamiltonian dist {dist_ham:.3e} >= 0.5*scale {dist_scl:.3e}"

    # Exact reciprocity preserved & state-space S->Y parity <= 1e-12
    assert float(np.linalg.norm(s_ham - np.swapaxes(s_ham, 1, 2))) <= 1e-12
    y_mod = macromodel_s_to_y(mm_ham, z0_ohm=50.0)
    y_ref = np.array([(1.0 / 50.0) * np.linalg.solve(np.eye(2) + s, np.eye(2) - s) for s in s_ham])
    assert (
        float(np.linalg.norm(y_mod.eval_freq(freqs) - y_ref) / np.linalg.norm(y_ref)) <= 1e-12
    )

    # Pure 2-terminal Foster RLGC SPICE .subckt export & exact nodal MNA parity <= 1e-8
    net_foster = export_spice_subckt(
        mm_bad,
        subckt_name="CHAN_FOSTER_W5",
        z0_ohm=50.0,
        mode="foster_rlgc",
        enforce_passivity_for_spice=True,
        check_freqs_hz=freqs,
    )
    assert ".subckt CHAN_FOSTER_W5 p1 p2 ref" in net_foster
    assert "MODE=FOSTER_RLGC" in net_foster
    assert "LAPLACE" not in net_foster
    assert ".ends CHAN_FOSTER_W5" in net_foster
    s_foster = eval_foster_rlgc_subckt_freq(net_foster, freqs)
    foster_err = float(np.linalg.norm(s_foster - s_ham) / np.linalg.norm(s_ham))
    assert foster_err <= 1e-8, f"Foster RLGC .subckt MNA parity err {foster_err:.3e}"
    # Passive check on reconstructed SPICE network
    max_sv_spice = max(
        float(np.linalg.svd(s_foster[i], compute_uv=False)[0]) for i in range(freqs.size)
    )
    assert max_sv_spice <= 1.0 + 1e-6


def test_w5_fp64_caged_learned_precond_honest_benchmark_and_spd_metric() -> None:
    """FP64 cage guarantees <=1e-11 res, rejects Blacklist #7, enforces red-cards & SPD metrics."""
    assert DEFAULT_LEARNED_PRECOND_ENABLED is False

    # 1. Verify opt-in warm_start_guard inside block_gcro_dr_solve rejects anti-phase x0
    A_diag = np.diag(np.array([4.0 + 0.2j, 5.0 - 0.1j, 6.0 + 0.3j, 7.0 - 0.2j]))
    b_vec = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.complex128)
    x_bad = -10.0 * np.ones(4, dtype=np.complex128)
    d_inv = 1.0 / np.diag(A_diag)
    res_guarded = block_gcro_dr_solve(
        A_diag,
        b_vec,
        precond=lambda v: (d_inv * v) if v.ndim == 1 else (d_inv[:, np.newaxis] * v),
        x0=x_bad,
        warm_start_guard=True,
        recycle_k=0,
        tol=1e-12,
        async_ritz=False,
    )
    assert res_guarded.converged and float(np.max(res_guarded.rel_residuals)) <= 1e-12

    # 2. Run honest end-to-end wall-clock benchmark across all 3 regimes
    report = run_honest_learned_precond_benchmark()
    assert report.default_enabled is False
    assert len(report.entries) == 3
    by_reg = {e.regime: e for e in report.entries}
    for e in report.entries:
        # Unconditional FP64 residual guarantee across EVERY regime (even red-carded ones!)
        assert e.max_rel_residual <= 1e-11, (
            f"Regime {e.regime} violated FP64 cage: {e.max_rel_residual}"
        )
        assert e.t_total_s > 0.0 and e.t_base_s > 0.0
        # Honest red-card consistency: never accept if speedup <= 1.0
        if e.speedup_ratio <= 1.0:
            assert e.red_carded is True and e.accepted is False
    # Blacklist #7 adversarial regime MUST reject 100% of bad warm starts and be red-carded
    ood = by_reg["ood_antiphase_blacklist7_guard"]
    assert ood.warm_starts_rejected == ood.n_evals
    assert ood.red_carded is True and ood.accepted is False

    # 3. Verify SPD anisotropic mesh metric + clamping of adversarial indefinite learned metric
    class _AdversarialIndefiniteMetric:
        def predict_metric_tensors(
            self,
            centroids: np.ndarray,
            eta_tet: np.ndarray,
            h_max: np.ndarray,
            field_dirs: np.ndarray | None = None,
        ) -> np.ndarray:
            _ = (eta_tet, h_max, field_dirs)
            n = int(centroids.shape[0])
            # Deliberately non-symmetric & negative eigenvalues to test SPD safety clamp!
            bad = np.array([[-1e9, 5e3, 0.0], [0.0, 1e15, 0.0], [0.0, 0.0, -50.0]])
            return np.broadcast_to(bad[np.newaxis, :, :], (n, 3, 3)).copy()

    n_t = 12
    cens = np.random.default_rng(7).random((n_t, 3))
    eta = np.linspace(0.05, 1.0, n_t)
    hm = np.full(n_t, 0.002)
    m_det = compute_anisotropic_mesh_metric(cens, eta, hm, max_anisotropy=3.5)
    assert m_det.all_spd is True and m_det.min_eigenvalue > 0.0
    assert m_det.max_anisotropy_ratio <= 3.5 + 1e-9

    m_clamped = compute_anisotropic_mesh_metric(
        cens, eta, hm, max_anisotropy=3.0, learned_metric=_AdversarialIndefiniteMetric()
    )
    assert m_clamped.all_spd is True and m_clamped.min_eigenvalue > 0.0
    assert m_clamped.max_anisotropy_ratio <= 3.0 + 1e-9

    # Also verify error_estimator.assess_anisotropic_mesh_metric_p2 bridge
    dummy_rep = MeshFidelityReport(
        n_tets=n_t,
        freq_hz=10.0e9,
        max_h_over_lambda=0.1,
        under_resolved_tet_count=0,
        rel_global_eta=0.05,
        eta_tet=eta,
        h_max=hm,
        h_over_lambda=np.full(n_t, 0.1),
        centroids=cens,
        dorfler_marked_tets=np.zeros(n_t, dtype=bool),
        target_h_per_tet=0.72 * hm,
        warnings=[],
    )
    m_via_est = assess_anisotropic_mesh_metric_p2(dummy_rep, max_anisotropy=3.0)
    assert isinstance(m_via_est, AnisotropicMeshMetricField) and m_via_est.all_spd

    # 4. Honest benchmark markdown report exists & documents red-card discipline
    doc_path = pathlib.Path(__file__).resolve().parents[1] / "docs" / "LEARNED_PRECOND_BENCHMARK.md"
    assert doc_path.is_file()
    doc_txt = doc_path.read_text(encoding="utf-8")
    assert "DEFAULT_LEARNED_PRECOND_ENABLED = False" in doc_txt
    assert "RED-CARDED" in doc_txt
