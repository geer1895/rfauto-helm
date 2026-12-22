"""Gate T-35: Differentiable pixel topology, Low-Freq E-phi, Vector Fitting TDR/Eye & Huray."""

from __future__ import annotations

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.fem.low_freq_ephi import build_low_freq_ephi_box
from rfauto_helm.fem.mesh_solver_3d import build_sisl_pixel_patch_3d_fem
from rfauto_helm.fem.operators.sibc import HuraySIBC
from rfauto_helm.sipi.macromodel_tdr import (
    fit_vector_fitting,
    simulate_eye_diagram,
    simulate_tdr_tdt,
)
from rfauto_helm.solver.diff_pixel_schur import DifferentiablePixelSchur


def test_t35a_differentiable_pixel_schur_grad_vs_fd() -> None:
    """T-35a: Zero-3D-solve pixel adjoint gradient matches central finite differences <= 1e-6."""
    sisl, groups = build_sisl_pixel_patch_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=4, mode_freq_hz=28.0e9
    )
    freqs = np.array([20.0e9, 28.0e9], dtype=np.float64)
    eng = DifferentiablePixelSchur(
        sisl.assemble,
        sisl.B,
        groups,
        freqs,
        s_postprocess_fn=sisl.s_postprocess,
        y_max=5000.0,
        simp_p=1.0,
    )

    def _loss_fn(S: np.ndarray) -> tuple[float, np.ndarray]:
        # Target |S21| -> 0.9 across band: L = sum_f |S21 - 0.9|^2
        err = S[:, 1, 0] - 0.9
        loss = float(np.sum(np.abs(err) ** 2))
        dL_dS = np.zeros_like(S)
        # Re(sum 2 * conj(err) * dS)
        dL_dS[:, 1, 0] = 2.0 * np.conj(err)
        return loss, dL_dS

    rng = np.random.default_rng(11)
    rho = rng.uniform(0.2, 0.8, size=eng.n_pixels)
    _, g_adj, _ = eng.eval_continuous_with_grad(rho, _loss_fn)

    eps = 1e-5
    g_fd = np.zeros_like(rho)
    for i in range(eng.n_pixels):
        rp, rm = rho.copy(), rho.copy()
        rp[i] += eps
        rm[i] -= eps
        lp, _, _ = eng.eval_continuous_with_grad(rp, _loss_fn)
        lm, _, _ = eng.eval_continuous_with_grad(rm, _loss_fn)
        g_fd[i] = (lp - lm) / (2.0 * eps)

    rel_err = float(np.linalg.norm(g_adj - g_fd) / max(np.linalg.norm(g_fd), 1e-12))
    assert rel_err < 1e-6, f"Pixel adjoint vs FD rel_err={rel_err:.3e}"

    opt = eng.optimize_pixel_topology(_loss_fn, rho0=np.full(eng.n_pixels, 0.5), max_iters=8)
    l_init, _, _ = eng.eval_continuous_with_grad(np.full(eng.n_pixels, 0.5), _loss_fn)
    assert opt.loss_continuous <= l_init + 1e-12
    assert opt.binary_mask.shape == (eng.n_pixels,)


def test_t35b_low_freq_ephi_stability_at_1khz() -> None:
    """T-35b: Mixed E-phi FEM remains nonsingular and accurate at 1 kHz (DC limit) & 1 GHz."""
    sys_ep = build_low_freq_ephi_box(nx=2, ny=2, nz=2)
    for f_hz in (1.0e3, 1.0e6, 1.0e9):
        A = sys_ep.assemble(f_hz).tocsc()
        x = spla.spsolve(A, sys_ep.rhs_aug[:, 0])
        assert np.all(np.isfinite(x))
        res_v = A @ x - sys_ep.rhs_aug[:, 0]
        rel_res = float(np.linalg.norm(res_v) / np.linalg.norm(sys_ep.rhs_aug[:, 0]))
        assert rel_res < 1e-10, f"Low-freq E-phi failed at {f_hz} Hz: rel_res={rel_res:.3e}"


def test_t35c_vector_fitting_tdr_eye_and_huray() -> None:
    """T-35c: Passive Vector Fitting fits rational channel, runs TDR/Eye, and Huray > smooth."""
    freqs = np.linspace(100.0e6, 20.0e9, 100, dtype=np.float64)
    s = 2j * np.pi * freqs
    w1, w2 = 2.0 * np.pi * 8e9, 2.0 * np.pi * 14e9
    h_true = 1.0 / (1.0 + s / w1) * (1.0 / (1.0 + s / w2))
    model = fit_vector_fitting(freqs, h_true, n_pole_pairs=3, n_iters=6)
    assert bool(np.all(model.poles.real < 0.0))
    fit_err = float(np.max(np.abs(model.eval_freq(freqs) - h_true)))
    assert fit_err < 1e-2, f"VF fit_err={fit_err:.3e}"

    t, step_y = simulate_tdr_tdt(model, dt_s=5e-12, n_steps=200, rise_time_s=30e-12)
    assert t.size == 200 and abs(float(step_y[-1]) - 1.0) < 0.05

    eye = simulate_eye_diagram(model, bit_rate_bps=10.0e9, n_bits=48, samples_per_bit=16)
    assert float(eye["eye_height_v"]) > 0.5

    huray = HuraySIBC(thickness_m=0.5e-6)
    zs_28 = huray.eval_zs(28.0e9)
    rs_smooth = float(np.sqrt(np.pi * 28.0e9 * 4.0e-7 * np.pi / 5.8e7))
    assert huray.roughness_factor(28.0e9) > 1.05
    assert zs_28.real > rs_smooth
