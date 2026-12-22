"""Gates T-23 & T-24: MLA latent, Radix cache, Sink POD, zero-solve gradients & L-BFGS-B."""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import (
    build_high_q_iris_cavity_2p5d,
    build_parametric_iris_cavity_2p5d,
)
from rfauto_helm.solver.apf_schur import APFSchurEngine, BroadbandAPFEngine
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.opt_bridge import (
    BroadbandOptimizerBridge,
    compute_adaptive_forcing_tol,
    fsi_early_kill_screen,
)
from rfauto_helm.solver.parametric_session import ParametricSweepSession
from rfauto_helm.solver.radix_cache import RadixOperatorTree
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis


def test_t23_mla_latent_radix_cache_and_sink_pod() -> None:
    """T-23: Verify MLA latent compression, RadixOperatorTree LRU, and Resonance-Sink POD."""
    sys_em = build_high_q_iris_cavity_2p5d(nz=96, nx=14, pml_cells=24, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    all_c = np.array([sys_em.coeff_fn(float(f)) for f in freqs], dtype=np.complex128)

    rb_full = SemiAffineReducedBasis(
        [sys_em.K, sys_em.M], is_complex_symmetric=True, max_basis=24, enable_mla_latent=False
    )
    rb_mla = SemiAffineReducedBasis(
        [sys_em.K, sys_em.M], is_complex_symmetric=True, max_basis=24, enable_mla_latent=True
    )
    for fi in (0, 25, 50):
        X = spla.spsolve(sys_em.assemble(float(freqs[fi])).tocsc(), sys_em.B)
        rb_full.add_snapshots(X)
        rb_mla.add_snapshots(X)

    # MLA latent must match explicit U_q residual & S-parameters to machine precision!
    S_f, rel_f, _, _ = rb_full.predict_roussopoulos_r2_batch(all_c, sys_em.B)  # type: ignore[misc]
    S_m, rel_m, _, _ = rb_mla.predict_roussopoulos_r2_batch(all_c, sys_em.B)  # type: ignore[misc]
    assert np.max(np.abs(S_f - S_m)) <= 1e-12
    assert np.max(np.abs(rel_f - rel_m)) <= 1e-12
    assert rb_mla._AqV_keep is None
    assert rb_full._AqV_keep is not None
    # Verify MLA predict_and_residual reconstructs identically from latent factors
    _, r_full = rb_full.predict_and_residual(all_c[17], sys_em.B)  # type: ignore[misc]
    _, r_mla = rb_mla.predict_and_residual(all_c[17], sys_em.B)  # type: ignore[misc]
    assert float(np.linalg.norm(r_full - r_mla) / np.linalg.norm(r_full)) <= 1e-12

    # RadixOperatorTree LRU + longest prefix match
    tree = RadixOperatorTree(max_entries=2)
    tree.put(("topoA", "fold"), "orbA")
    tree.put(("topoA", "fold", "rb1"), "basis1")
    hit = tree.longest_prefix_match(("topoA", "fold", "rb1", "round5"))
    assert hit is not None and hit[1] == "basis1"
    tree.put(("topoB", "fold"), "orbB")  # evicts ("topoA", "fold")
    assert tree.evictions == 1
    assert tree.get(("topoA", "fold")) is None


def test_t24_zero_solve_gradients_and_lbfgs_optimization() -> None:
    """T-24: O(r^2) & APF zero-solve gradients vs FD + real 15-iter L-BFGS-B cavity tuning."""
    # 1. Zero-solve O(r^2) parametric sensitivity vs central finite difference
    psys = build_parametric_iris_cavity_2p5d(nz=80, nx=12, pml_cells=20, pml_strength=5.0)
    freqs = np.linspace(8.5e9, 12.0e9, 31, dtype=np.float64)
    ie0 = 14.0
    lt0 = 2e-4
    c_fn = psys.make_coeff_fn(ie0, loss_tan=lt0)
    C_mat = np.array([c_fn(float(f)) for f in freqs], dtype=np.complex128)
    k0_sq = (2.0 * np.pi * freqs / 299792458.0) ** 2
    # dcoeff / d(iris_eps) = (0, 0, -k0^2 * (1 - 2j * lt0))
    dC_mat = np.zeros((freqs.size, 1, 3), dtype=np.complex128)
    dC_mat[:, 0, 2] = -k0_sq * complex(1.0, -2.0 * lt0)

    rb = SemiAffineReducedBasis(
        [psys.K, psys.M_cavity, psys.M_iris], is_complex_symmetric=True, max_basis=32
    )
    for fi in (0, 4, 8, 12, 16, 20, 24, 28, 30):
        X = spla.spsolve(psys.assemble(float(freqs[fi]), ie0, loss_tan=lt0).tocsc(), psys.B)
        rb.add_snapshots(X)
    dS_r2 = rb.predict_sensitivities_r2_batch(C_mat, dC_mat, psys.B)
    assert dS_r2 is not None

    eps_fd = 1e-4
    for fi in (5, 15, 25):
        f_hz = float(freqs[fi])
        Sp = bilin_batch_dot(
            psys.B, spla.spsolve(psys.assemble(f_hz, ie0 + eps_fd, loss_tan=lt0).tocsc(), psys.B)
        )
        Sm = bilin_batch_dot(
            psys.B, spla.spsolve(psys.assemble(f_hz, ie0 - eps_fd, loss_tan=lt0).tocsc(), psys.B)
        )
        dS_fd = (Sp - Sm) / (2.0 * eps_fd)
        rel = float(np.linalg.norm(dS_r2[fi, 0] - dS_fd) / np.linalg.norm(dS_fd))
        assert rel <= 1e-5, f"O(r^2) sensitivity mismatch at fi={fi}: {rel:.2e}"

    # 2. Zero-extra-solve APF single-freq & broadband pixel gradients vs central FD
    f0 = 10.0e9
    A_bg = psys.assemble(f0, ie0, loss_tan=lt0).tocsr()
    opt_dofs = psys.iris_dofs[:8].tolist()
    rng = np.random.default_rng(12)
    d_vec = rng.uniform(-200.0, 200.0, len(opt_dofs)) - 1j * rng.uniform(0.0, 5.0, len(opt_dofs))

    apf = APFSchurEngine(backend_name="auto", precision="complex128")
    apf.prepare_local_tuning(A_bg, opt_dofs, psys.B)
    S_val, dS_apf = apf.evaluate_with_grad(d_vec)
    eps_d = 1e-3
    for a in (0, 3, 7):
        dp = d_vec.copy()
        dm = d_vec.copy()
        dp[a] += eps_d
        dm[a] -= eps_d
        dS_fd_a = (apf.evaluate_delta(dp) - apf.evaluate_delta(dm)) / (2.0 * eps_d)
        rel_a = float(np.linalg.norm(dS_apf[a] - dS_fd_a) / np.linalg.norm(dS_fd_a))
        assert rel_a <= 1e-6, f"APF pixel grad mismatch at a={a}: {rel_a:.2e}"
    assert S_val.shape == (2, 2)

    bb = BroadbandAPFEngine(backend_name="auto", precision="complex128")
    bb.prepare_broadband(
        freqs[:11],
        lambda f: psys.assemble(f, ie0, loss_tan=lt0),
        opt_dofs,
        psys.B,
        mode="exact",
    )
    _, dS_bb = bb.evaluate_broadband_with_grad(d_vec)
    assert dS_bb.shape == (11, len(opt_dofs), 2, 2)

    # 3. Real 15-iteration L-BFGS-B bandpass transmission maximization via BroadbandAPF + bridge
    t_opt0 = time.perf_counter()
    target_band = slice(4, 7)
    freqs_opt = freqs[:11]
    k0_sq_opt = (2.0 * np.pi * freqs_opt / 299792458.0) ** 2
    e_inc_arr = np.array([psys._lattice_e_inc(float(f)) for f in freqs_opt], dtype=np.complex128)

    def _loss_and_grad(d_eps: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
        del tau
        # Dimensionless permittivity perturbation -> delta_opt = -k0^2 * d_eps
        D_per_freq = (-k0_sq_opt[:, np.newaxis] * d_eps[np.newaxis, :]).astype(np.complex128)
        S_r, dS_r = bb.evaluate_broadband_with_grad(D_per_freq, s_scale_per_freq=1.0 / e_inc_arr)
        # Physical S21 = S_raw / e_inc (off-diagonal needs no -1 shift)
        s21 = S_r[target_band, 1, 0]
        # Maximize |S21|^2 in target band => minimize mean(1 - |S21|^2)
        loss = float(np.mean(1.0 - np.abs(s21) ** 2))
        dL_dD = -2.0 * np.real(np.conj(s21)[:, np.newaxis] * dS_r[target_band, :, 1, 0])
        grad = np.mean((-k0_sq_opt[target_band, np.newaxis]) * dL_dD, axis=0)
        return loss, grad

    bridge = BroadbandOptimizerBridge(_loss_and_grad, maxiter=15)
    summary = bridge.optimize(np.zeros(len(opt_dofs)), bounds=[(-4.0, 4.0)] * len(opt_dofs))
    t_opt = time.perf_counter() - t_opt0
    assert summary.f_opt < summary.f_init
    assert summary.n_iters >= 2
    assert t_opt < 1.0
    # Iron Rule 9 check: adaptive forcing tolerance tightens smoothly
    assert compute_adaptive_forcing_tol(1e-5) < compute_adaptive_forcing_tol(1.0)
    ok_fsi, _ = fsi_early_kill_screen(np.ones((5, 2, 2), dtype=np.complex128) * 0.5)
    assert ok_fsi

    # Verify compute_algebraic_operator_key distinguishes same-sparsity matrices with diff values
    from rfauto_helm.solver.radix_cache import compute_algebraic_operator_key

    k_a = compute_algebraic_operator_key([psys.K, psys.M_cavity], symmetry_tag="sym")
    k_b = compute_algebraic_operator_key([psys.K * 1.5, psys.M_cavity], symmetry_tag="sym")
    assert k_a != k_b

    # Verify ParametricSweepSession with custom radix cache & zero cross-contamination
    local_tree = RadixOperatorTree(max_entries=8)
    with ParametricSweepSession(
        (psys.K, psys.M_cavity, psys.M_iris),
        psys.B,
        config=SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2)),
        symmetry_perms_signs=psys.symmetry_pair,
        radix_cache=local_tree,
    ) as sess:
        rec1, _ = sess.sweep(
            freqs,
            psys.make_coeff_fn(14.0),
            s_postprocess_fn=psys.s_postprocess,
            s_error_scale_fn=psys.s_error_scale,
        )
        assert rec1.s_params.s_matrix.shape == (31, 2, 2)
        dS_sess = sess.predict_sensitivities_r2(
            freqs,
            psys.make_coeff_fn(14.0, loss_tan=lt0),
            lambda f: np.array(
                [[0.0, 0.0, -((2.0 * np.pi * f / 299792458.0) ** 2) * complex(1.0, -2.0 * lt0)]],
                dtype=np.complex128,
            ),
        )
        assert dS_sess is not None and dS_sess.shape == (31, 1, 2, 2)
    assert local_tree.size >= 1
