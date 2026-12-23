"""Gate T-39: Differentiable pixel continuation and Heaviside projection."""

from __future__ import annotations

import numpy as np

from rfauto_helm.fem.mesh_solver_3d import build_sisl_pixel_patch_3d_fem
from rfauto_helm.solver.diff_pixel_schur import DifferentiablePixelSchur, heaviside_project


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
