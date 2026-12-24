"""Post-processing EM physics: NTFF far-field, complex eigenmodes/Q_u, and power-loss density."""

from __future__ import annotations

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S


def compute_ntff_farfield(
    positions_m: np.ndarray,
    j_eq: np.ndarray,
    area_weights: np.ndarray,
    freq_hz: float,
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Near-to-far-field (NTFF) radiation integral for equivalent surface electric currents `J_eq`.

    Returns `(E_theta, E_phi)` complex far-field patterns on the grid `(theta_rad, phi_rad)`
    of identical shape `(M,)`, assuming `e^{+j omega t}` time dependence.
    """
    pos = np.asarray(positions_m, dtype=np.float64)  # (N_s, 3)
    J = np.asarray(j_eq, dtype=np.complex128)  # (N_s, 3)
    w = np.asarray(area_weights, dtype=np.float64).ravel()  # (N_s,)
    th = np.asarray(theta_rad, dtype=np.float64).ravel()
    ph = np.asarray(phi_rad, dtype=np.float64).ravel()

    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    eta0 = 376.730313668
    ct, st = np.cos(th), np.sin(th)
    cp, sp = np.cos(ph), np.sin(ph)
    r_hat = np.column_stack([st * cp, st * sp, ct])  # (M, 3)
    th_hat = np.column_stack([ct * cp, ct * sp, -st])  # (M, 3)
    ph_hat = np.column_stack([-sp, cp, np.zeros_like(cp)])  # (M, 3)

    # Phase factor exp(+j k0 r_hat . r') for surface integral N = sum_s J_s w_s exp(+j k0 r_hat.r_s)
    phase = np.exp(1j * k0 * (r_hat @ pos.T))  # (M, N_s)
    Jw = J * w[:, np.newaxis]  # (N_s, 3)
    N_vec = phase @ Jw  # (M, 3)
    scale = -1j * k0 * eta0 / (4.0 * np.pi)
    E_th = scale * np.sum(th_hat * N_vec, axis=1)
    E_ph = scale * np.sum(ph_hat * N_vec, axis=1)
    return np.asarray(E_th, dtype=np.complex128), np.asarray(E_ph, dtype=np.complex128)


def extract_complex_eigenmodes_qu(
    K: sparse.spmatrix,
    M: sparse.spmatrix,
    *,
    f_target_hz: float,
    n_modes: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift-invert eigenmode solver extracting resonant frequencies `f_0` and unloaded `Q_u`.

    Solves `K v = k^2 M v` around `sigma = (2*pi*f_target/c0)^2` and returns
    `(f_res_hz, q_unloaded, evecs)` sorted by distance to `f_target_hz`.
    """
    k0_sq = (2.0 * np.pi * float(f_target_hz) / C0_M_PER_S) ** 2
    n = int(K.shape[0])
    k_req = min(max(1, int(n_modes)), max(1, n - 2))
    if n <= 200:
        evals, evecs = linalg.eig(K.toarray(), M.toarray(), check_finite=False)
        order = np.argsort(np.abs(evals - k0_sq))[:k_req]
        evals = evals[order]
        evecs = evecs[:, order]
    else:
        evals, evecs = spla.eigs(K.tocsc(), k=k_req, M=M.tocsc(), sigma=k0_sq)
    omega = np.sqrt(evals + 0j) * C0_M_PER_S
    # Ensure positive real frequency branch while preserving signed Im(omega):
    # passive damped modes satisfy Im(omega) > 0 (Q_u > 0) under e^{+jwt};
    # unstable/active modes satisfy Im(omega) < 0 (Q_u < 0), never masked by abs().
    omega = np.where(omega.real < 0.0, -omega, omega)
    f_res = omega.real / (2.0 * np.pi)
    q_u = np.where(np.abs(omega.imag) > 1e-30, omega.real / (2.0 * omega.imag), np.inf)
    idx = np.argsort(np.abs(f_res - f_target_hz))
    return f_res[idx], q_u[idx], evecs[:, idx]


def compute_power_loss_density(
    e_field: np.ndarray,
    freq_hz: float,
    *,
    sigma_s_per_m: np.ndarray | float = 0.0,
    eps_imag_neg: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Volumetric time-average power loss density `p_loss = 0.5*(sigma + w eps0 eps'') |E|^2`."""
    eps0 = 8.8541878128e-12
    w = 2.0 * np.pi * float(freq_hz)
    e_arr = np.asarray(e_field, dtype=np.complex128)
    if e_arr.ndim >= 2 and e_arr.shape[-1] == 3:
        e2 = np.sum(np.abs(e_arr) ** 2, axis=-1)
    else:
        e2 = np.abs(e_arr) ** 2
    eff_sigma = np.asarray(sigma_s_per_m, dtype=np.float64) + w * eps0 * np.asarray(
        eps_imag_neg, dtype=np.float64
    )
    return np.asarray(0.5 * eff_sigma * e2, dtype=np.float64)


__all__ = [
    "compute_ntff_farfield",
    "compute_power_loss_density",
    "extract_complex_eigenmodes_qu",
]
