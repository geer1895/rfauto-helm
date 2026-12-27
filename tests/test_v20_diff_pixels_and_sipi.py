"""Gate T-35: Differentiable pixel topology, Low-Freq E-phi, Vector Fitting TDR/Eye & Huray."""

from __future__ import annotations

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.fem.low_freq_ephi import build_low_freq_ephi_box
from rfauto_helm.fem.operators.sibc import HuraySIBC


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


def test_t35c_huray_roughness_loss() -> None:
    """T-35c: Huray snowball roughness increases mmWave surface resistance above smooth copper."""
    huray = HuraySIBC(thickness_m=0.5e-6)
    zs_28 = huray.eval_zs(28.0e9)
    rs_smooth = float(np.sqrt(np.pi * 28.0e9 * 4.0e-7 * np.pi / 5.8e7))
    assert huray.roughness_factor(28.0e9) > 1.05
    assert zs_28.real > rs_smooth
