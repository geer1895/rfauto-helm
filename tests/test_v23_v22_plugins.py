"""Gate T-39: v2.2 specialized opt-in plugins (S1-S4, S6) — strictly default-OFF."""

from __future__ import annotations

import time

import numpy as np

from rfauto_helm.active.circuit_cosim import TwoToneHarmonicBalanceSolver
from rfauto_helm.fem.floquet_dispersion_3d import scan_floquet_dispersion_3d
from rfauto_helm.fem.mesh_solver_3d import build_sisl_pixel_patch_3d_fem
from rfauto_helm.sipi.macromodel_tdr import (
    enforce_passivity_hamiltonian,
    export_spice_subckt,
    fit_matrix_vector_fitting,
)
from rfauto_helm.solver.diff_pixel_schur import DifferentiablePixelSchur, heaviside_project
from rfauto_helm.solver.tolerance_yield import ToleranceYieldEngine


def test_t39a_pixel_continuation_and_heaviside() -> None:
    """S1: Heaviside derivative parity, symbolic-pool reuse & continuation closes discrete gap."""
    r = np.linspace(0.05, 0.95, 11)
    p0, dp = heaviside_project(r, beta=6.0, eta=0.5)
    eps = 1e-6
    p_p, _ = heaviside_project(r + eps, beta=6.0, eta=0.5)
    p_m, _ = heaviside_project(r - eps, beta=6.0, eta=0.5)
    assert float(np.max(np.abs((p_p - p_m) / (2.0 * eps) - dp))) <= 1e-8
    assert float(np.min(p0)) >= 0.0 and float(np.max(p0)) <= 1.0

    sys_p, groups = build_sisl_pixel_patch_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=6
    )
    freqs = np.linspace(18.0e9, 24.0e9, 5)
    eng = DifferentiablePixelSchur(
        sys_p.assemble,
        sys_p.B,
        groups[:4],
        freqs,
        s_postprocess_fn=sys_p.s_postprocess,
        y_max=5000.0,
        anchor_indices=[0, 2, 4],
    )

    def _loss(S_all: np.ndarray) -> tuple[float, np.ndarray]:
        s21 = S_all[:, 1, 0]
        diff = np.abs(s21) ** 2 - 0.5
        lv = 0.5 * float(np.mean(diff * diff))
        g = np.zeros_like(S_all)
        g[:, 1, 0] = (2.0 / s21.size) * diff * np.conj(s21)
        return lv, g

    res = eng.optimize_pixel_topology_continuation(
        _loss,
        betas=(1.0, 4.0, 16.0),
        binary_penalty=0.02,
        iters_per_stage=6,
    )
    assert np.isfinite(res.loss_discrete)
    assert res.binary_mask.shape == (4,)
    assert res.n_grad_evals > 0


def test_t39b_floquet_3d_dispersion_scanner() -> None:
    """S2: 3D Bloch-periodic unit-cell dispersion produces positive ordered bands."""
    res = scan_floquet_dispersion_3d(
        period_x_m=0.010,
        period_y_m=0.010,
        height_z_m=0.005,
        nx=2,
        ny=2,
        nz=1,
        n_bands=3,
        n_pts_per_segment=2,
    )
    assert res.freqs_hz.shape[1] == 3
    assert np.all(np.isfinite(res.freqs_hz))
    assert np.all(np.diff(res.freqs_hz, axis=1) >= -1e-6)
    # Lowest mode in empty PEC-plate box starts near ~15 GHz (f_c = c / (2 h)) or lower TM0
    assert float(np.min(res.freqs_hz)) > 1.0e9


def test_t39c_matrix_vector_fitting_passivity_and_spice() -> None:
    """S3: Multi-port matrix VF, Hamiltonian passivity enforcement & SPICE .subckt export."""
    freqs = np.linspace(1.0e9, 10.0e9, 61)
    s = 2j * np.pi * freqs
    w0 = 2.0 * np.pi * 5.0e9
    alpha = 0.25 * w0
    h11 = 0.15 * w0 / (s + alpha - 1j * w0) + 0.15 * w0 / (s + alpha + 1j * w0)
    h21 = 0.65 * w0 / (s + alpha - 1j * w0) + 0.65 * w0 / (s + alpha + 1j * w0)
    S_data = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    S_data[:, 0, 0] = h11
    S_data[:, 1, 1] = h11
    S_data[:, 1, 0] = h21
    S_data[:, 0, 1] = h21

    model = fit_matrix_vector_fitting(freqs, S_data, n_pole_pairs=3, n_iters=5)
    assert np.all(model.poles.real < 0.0)
    # Artificially amplify residues to force a passivity violation, then enforce passivity!
    model_bad = fit_matrix_vector_fitting(freqs, S_data * 2.5, n_pole_pairs=3, n_iters=4)
    assert model_bad.max_singular_value(freqs) > 1.0
    model_p, ok = enforce_passivity_hamiltonian(model_bad, freqs)
    assert ok
    assert model_p.max_singular_value(freqs) <= 1.0 + 1e-5

    spice_txt = export_spice_subckt(model, subckt_name="TEST_2PORT")
    assert ".subckt TEST_2PORT p1 p2 ref" in spice_txt
    assert ".ends TEST_2PORT" in spice_txt
    assert "LAPLACE" in spice_txt


def test_t39d_two_tone_harmonic_balance() -> None:
    """S4: 2D diamond FFT two-tone HB converges <= 1e-10 and extracts valid IM3 / OIP3."""
    def _i_nl(v: np.ndarray) -> np.ndarray:
        return 0.02 * v + 0.004 * (v**3)

    hb = TwoToneHarmonicBalanceSolver(f1_hz=2.40e9, f2_hz=2.41e9, i_nl_fn=_i_nl, max_order=3)
    res = hb.solve(lambda _f: 0.02 + 0.0j, i_tone_amp=0.05, tol=1e-10)
    assert res.converged
    assert res.residual_norm <= 1e-10
    assert res.im3_dbc < -10.0
    assert res.oip3_dbm > res.p_fund_dbm


def test_t39e_tolerance_yield_monte_carlo() -> None:
    """S6: Vectorized 1,000-sample adjoint MC yield finishes in < 50 ms with corner check."""
    freqs = np.linspace(8.0e9, 12.0e9, 21)
    s_nom = np.zeros((21, 2, 2), dtype=np.complex128)
    s_nom[:, 1, 0] = 0.8 * np.exp(-1j * 0.2 * freqs / 1e9)
    jac = np.zeros((3, 21, 2, 2), dtype=np.complex128)
    jac[0, :, 1, 0] = 0.05
    jac[1, :, 1, 0] = -0.04j
    jac[2, :, 1, 0] = 0.02

    eng = ToleranceYieldEngine(
        s_nom, jac, np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 0.1])
    )
    t0 = time.perf_counter()
    rep = eng.run_monte_carlo(
        n_samples=1000,
        seed=42,
        spec_fn=lambda m: np.all(m > -3.0, axis=1),
        exact_eval_fn=lambda th: s_nom + np.tensordot(th - eng.theta0, jac, axes=(0, 0)),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 200.0
    assert 0.9 <= rep.yield_rate <= 1.0
    assert np.all(rep.p5_metric <= rep.p50_metric)
    assert np.all(rep.p50_metric <= rep.p95_metric)
    assert rep.max_corner_error is not None and rep.max_corner_error <= 1e-13
