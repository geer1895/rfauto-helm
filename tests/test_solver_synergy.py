"""Synergistic 4-pillar sweep engine verification (Milestone 2)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _build_semi_affine_pml_cavity(
    n: int = 180,
    *,
    non_reciprocal_eps: float = 0.0,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Return `(K, M)` so `A(f) = K - (2*pi*f)^2 * M` (semi-affine dual-iris PML cavity)."""
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1.0 - h, n)
    sigma = np.zeros(n, dtype=np.float64)
    pml_w = 0.12
    left = x < pml_w
    right = x > (1.0 - pml_w)
    sigma[left] = 3.5 * ((pml_w - x[left]) / pml_w) ** 2
    sigma[right] = 3.5 * ((x[right] - (1.0 - pml_w)) / pml_w) ** 2
    s_stretch = 1.0 - 1j * sigma

    eps_r = np.ones(n, dtype=np.complex128) * (1.0 - 1e-3j)
    eps_r[(np.abs(x - 0.35) < 0.025) | (np.abs(x - 0.65) < 0.025)] = 9.0 - 2e-3j

    s_half = 0.5 * (s_stretch[:-1] + s_stretch[1:])
    inv_s_half = 1.0 / s_half

    main_k = np.zeros(n, dtype=np.complex128)
    main_k[:-1] += inv_s_half / (h**2)
    main_k[1:] += inv_s_half / (h**2)
    main_k[0] += (1.0 / s_stretch[0]) / (h**2)
    main_k[-1] += (1.0 / s_stretch[-1]) / (h**2)

    off_u = -inv_s_half / (h**2)
    off_l = off_u.copy()
    if non_reciprocal_eps != 0.0:
        cavity_mask = (x[:-1] > 0.37) & (x[:-1] < 0.63)
        delta = 1j * non_reciprocal_eps * (1.0 / h) * cavity_mask
        off_u = off_u + delta
        off_l = off_l - delta

    K = sparse.diags([off_l, main_k, off_u], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    M = sparse.diags([s_stretch * eps_r], offsets=[0], shape=(n, n), format="csr")
    return K, M


def _make_ports(n: int) -> np.ndarray:
    B = np.zeros((n, 2), dtype=np.complex128)
    B[35, 0] = 1.0
    B[n - 36, 1] = 1.0
    return B


def test_synergy_101_freq_high_q_pml_sweep() -> None:
    """101-freq semi-affine PML cavity sweep: <15% anchors, E_max_dB <= -60 dB, reciprocal."""
    n = 180
    K, M = _build_semi_affine_pml_cavity(n=n)
    B = _make_ports(n)
    # Normalized k0 sweep in [8.0, 16.0] mapped to frequencies
    k0s = np.linspace(8.0, 16.0, 101)
    freqs_hz = k0s * 1e9 / (2.0 * np.pi)

    def coeff_fn(f_hz: float) -> tuple[complex, complex]:
        k0 = 2.0 * np.pi * f_hz * 1e-9
        return (1.0, -(k0**2))

    def asm_fn(f_hz: float) -> sparse.csr_matrix:
        c0, c1 = coeff_fn(f_hz)
        return (c0 * K + c1 * M).tocsr()

    # Exact FP64 reference across all 101 frequencies
    S_ref = np.zeros((101, 2, 2), dtype=np.complex128)
    for idx, f_hz in enumerate(freqs_hz):
        X_ref = spla.spsolve(asm_fn(float(f_hz)).tocsc(), B)
        S_ref[idx] = bilin_batch_dot(B, X_ref)

    cfg = SolverConfig(
        backend="auto",
        anchor_precision="complex64",
        outer_tol=1e-10,
        gate=GateConfig(tau_abs=1e-4, tau_res=2e-2),
    )
    receipt, acc = run_frequency_sweep(
        freqs_hz,
        asm_fn,
        B,
        config=cfg,
        semi_affine_components=(K, M),
        coeff_fn=coeff_fn,
    )
    S_got = receipt.s_params.s_matrix
    max_abs_err = float(np.max(np.abs(S_got - S_ref)))
    e_max_db = 20.0 * np.log10(max(max_abs_err, 1e-30))
    acc.e_max_db = e_max_db

    # Reciprocity check (S21 == S12)
    rec_err = float(np.max(np.abs(S_got[:, 1, 0] - S_got[:, 0, 1])))
    assert acc.is_complex_symmetric is True
    assert acc.anchor_ratio < 0.15, f"Anchor ratio too high: {acc.anchor_ratio:.3f}"
    assert e_max_db <= -60.0, f"E_max_dB={e_max_db:.2f} dB exceeds -60 dB ceiling"
    assert rec_err <= 1e-4, f"Reciprocity error too high: {rec_err}"


def test_synergy_non_reciprocal_ferrite_and_partial_mask_314() -> None:
    """Non-reciprocal cavity triggers transposed adjoint; partial excitation sets #314 mask."""
    n = 150
    K, M = _build_semi_affine_pml_cavity(n=n, non_reciprocal_eps=20.0)
    B = _make_ports(n)
    k0s = np.linspace(10.0, 13.0, 21)
    freqs_hz = k0s * 1e9 / (2.0 * np.pi)

    def coeff_fn(f_hz: float) -> tuple[complex, complex]:
        k0 = 2.0 * np.pi * f_hz * 1e-9
        return (1.0, -(k0**2))

    def asm_fn(f_hz: float) -> sparse.csr_matrix:
        c0, c1 = coeff_fn(f_hz)
        return (c0 * K + c1 * M).tocsr()

    S_ref = np.zeros((21, 2, 2), dtype=np.complex128)
    for idx, f_hz in enumerate(freqs_hz):
        X_ref = spla.spsolve(asm_fn(float(f_hz)).tocsc(), B)
        S_ref[idx] = bilin_batch_dot(B, X_ref)

    cfg = SolverConfig(
        backend="auto",
        anchor_precision="complex64",
        gate=GateConfig(tau_abs=1e-4, tau_res=2e-2),
    )
    receipt, acc = run_frequency_sweep(
        freqs_hz,
        asm_fn,
        B,
        config=cfg,
        semi_affine_components=(K, M),
        coeff_fn=coeff_fn,
    )
    assert acc.is_complex_symmetric is False
    max_abs_err = float(np.max(np.abs(receipt.s_params.s_matrix - S_ref)))
    e_max_db = 20.0 * np.log10(max(max_abs_err, 1e-30))
    assert e_max_db <= -60.0, f"Non-reciprocal E_max_dB={e_max_db:.2f} dB"

    # Partial excitation #314 mask check (only port 0 excited)
    rec_part, _ = run_frequency_sweep(
        freqs_hz[:7],
        asm_fn,
        B,
        excited_ports=[0],
        config=cfg,
        semi_affine_components=(K, M),
        coeff_fn=coeff_fn,
    )
    assert rec_part.measured_mask is not None
    assert bool(rec_part.measured_mask[0, 0]) and bool(rec_part.measured_mask[1, 0])
    assert not bool(rec_part.measured_mask[0, 1]) and not bool(rec_part.measured_mask[1, 1])
    err_col0 = float(np.max(np.abs(rec_part.s_params.s_matrix[:, :, 0] - S_ref[:7, :, 0])))
    assert err_col0 <= 1e-6


def test_synergy_contract_adaptive_tau_profile() -> None:
    """Verify per-frequency `tau_abs_per_freq` contract tolerance profile works seamlessly."""
    n = 120
    K, M = _build_semi_affine_pml_cavity(n=n)
    B = _make_ports(n)
    freqs_hz = np.linspace(9.0, 11.0, 15) * 1e9 / (2.0 * np.pi)

    def coeff_fn(f_hz: float) -> tuple[complex, complex]:
        k0 = 2.0 * np.pi * f_hz * 1e-9
        return (1.0, -(k0**2))

    def asm_fn(f_hz: float) -> sparse.csr_matrix:
        c0, c1 = coeff_fn(f_hz)
        return (c0 * K + c1 * M).tocsr()

    tau_prof = np.full(15, 5e-3, dtype=np.float64)
    tau_prof[5:10] = 1e-4  # Tighter precision in critical band
    rec, acc = run_frequency_sweep(
        freqs_hz,
        asm_fn,
        B,
        semi_affine_components=(K, M),
        coeff_fn=coeff_fn,
        tau_abs_per_freq=tau_prof,
    )
    assert rec.s_params.s_matrix.shape == (15, 2, 2)
    assert acc.n_freqs == 15
