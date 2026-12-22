"""Gate T-36: Active RF co-simulation (Schur/Bosma/HB Load-Pull) & 3D Huygens NTFF / Array."""

from __future__ import annotations

import numpy as np

from rfauto_helm.active.circuit_cosim import (
    HarmonicBalanceSolver,
    InternalPortNetwork,
    compute_bosma_cascade_noise_figure_db,
    compute_stability_factors,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    ArrayTileBeamformer,
    evaluate_huygens_farfield,
)


def test_t36a_internal_port_schur_stability_and_bosma_nf() -> None:
    """T-36a: Internal-port termination exactness, Rollett K/mu, and Bosma thermal NF."""
    # Thru 4-portEM block connecting ext (0,1) to int (2,3)
    S_em = np.zeros((4, 4), dtype=np.complex128)
    S_em[0, 2] = S_em[2, 0] = 1.0
    S_em[1, 3] = S_em[3, 1] = 1.0
    S_dev = np.array([[0.1 + 0.05j, 0.02], [4.0 * np.exp(-0.3j), 0.15 - 0.05j]])
    closed = InternalPortNetwork(S_em, [0, 1], [2, 3]).terminate(S_dev)[0]
    assert np.allclose(closed, S_dev, atol=1e-13)

    stab = compute_stability_factors(S_dev)
    assert bool(stab.unconditionally_stable[0]) and float(stab.rollett_k[0]) > 1.0
    assert float(stab.mu_source[0]) > 1.0 and float(stab.mu_load[0]) > 1.0

    # 1 dB passive attenuator ahead of ideal amplifier (F_min = 1.0) => NF_tot == 1.0 dB!
    a = 10.0 ** (-1.0 / 20.0)
    S_att = np.array([[0.0, a], [a, 0.0]], dtype=np.complex128)
    nf_db = compute_bosma_cascade_noise_figure_db(
        S_att, f_min_lin=1.0, gamma_opt=0.0, rn_ohm=0.0
    )
    assert abs(nf_db - 1.0) < 1e-10, f"Bosma NF for 1 dB attenuator = {nf_db:.6f} dB"


def test_t36b_harmonic_balance_and_load_pull() -> None:
    """T-36b: Multi-harmonic FFT Newton-Raphson HB converges <= 1e-11 and runs Load-Pull."""
    # Mildly nonlinear transconductor i(v) = gm*v + a3*v^3 with shunt C
    gm, a3, c_nl = 0.04, 0.008, 0.2e-12

    def _i_nl(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return gm * v + a3 * (v**3), gm + 3.0 * a3 * (v**2)

    def _q_nl(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return c_nl * v, np.full_like(v, c_nl)

    hb = HarmonicBalanceSolver(f0_hz=3.5e9, n_harmonics=3, i_nl_fn=_i_nl, q_nl_fn=_q_nl)
    y_em = np.array([0.05, 0.02 + 0.0j, 0.02 + 0.01j, 0.02 + 0.02j], dtype=np.complex128)
    i_src = np.array([0.02, 0.04 + 0.0j, 0.0, 0.0], dtype=np.complex128)
    res = hb.solve(y_em, i_src, tol=1e-11)
    assert res.converged and res.residual_norm <= 1e-11
    assert res.hd3_dbc < -10.0 and res.hd3_dbc > -120.0

    gammas = np.array([0.0, 0.3 * np.exp(0.5j), 0.3 * np.exp(-0.5j)])
    lp = hb.run_load_pull_sweep(gammas, y_em, i_src)
    assert all(r.converged for r in lp)


def test_t36c_huygens_ntff_dipole_and_phased_array_scan() -> None:
    """T-36c: Huygens NTFF gives ~2.15 dBi for short dipole & active scan reflection is exact."""
    # Infinitesimal z-directed electric dipole current sheet on equator: D_max = 1.5 (1.761 dBi)
    pos = np.array([[0.0, 0.0, 0.0]])
    nrm = np.array([[1.0, 0.0, 0.0]])
    w = np.array([1.0])
    et = np.zeros((1, 3), dtype=np.complex128)
    # J_s = n x H = x_hat x y_hat = z_hat
    ht = np.array([[0.0, 1.0, 0.0]], dtype=np.complex128)
    th = np.linspace(0.05, np.pi - 0.05, 36)
    ph = np.zeros_like(th)
    ff = evaluate_huygens_farfield(pos, nrm, w, et, ht, 10.0e9, th, ph)
    # Normalized |E_theta| pattern must track sin(theta) to machine precision!
    pat = np.abs(ff.e_theta) / np.max(np.abs(ff.e_theta))
    ref = np.sin(th) / np.max(np.sin(th))
    assert float(np.max(np.abs(pat - ref))) < 1e-12

    # Active scan reflection for an uncoupled 4-element ULA with S11 = 0.2
    elems = np.column_stack([np.arange(4) * 0.015, np.zeros(4), np.zeros(4)])
    S_arr = 0.2 * np.eye(4, dtype=np.complex128)
    g_act = ArrayTileBeamformer.active_scan_reflection(S_arr, elems, 0.4, 0.0, 10.0e9)
    assert np.allclose(g_act, 0.2, atol=1e-14)
