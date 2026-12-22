"""Closed-form analytical gold references for physical validation and arbitration."""

from __future__ import annotations

import numpy as np

from rfauto_helm.spi import SParamData

C0_M_PER_S = 299_792_458.0


def wr90_te10_analytical(
    freqs_hz: np.ndarray,
    length_m: float,
    *,
    a_m: float = 0.02286,
    eps_r: float = 1.0,
    loss_tan: float = 0.0,
) -> SParamData:
    """Exact closed-form TE10 S-parameters for a uniform rectangular waveguide section."""
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    kc = np.pi / float(a_m)
    omega = 2.0 * np.pi * freqs
    k0_sq = (omega / C0_M_PER_S) ** 2
    eps_c = complex(eps_r, -eps_r * loss_tan)
    gamma = np.sqrt(kc**2 - k0_sq * eps_c + 0j)
    # Choose passive decaying / forward-propagating branch: Re(gamma) >= 0, Im(gamma) >= 0
    flip = (gamma.real < -1e-15) | ((np.abs(gamma.real) <= 1e-15) & (gamma.imag < 0.0))
    gamma = np.where(flip, -gamma, gamma)

    s21 = np.exp(-gamma * float(length_m))
    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    return SParamData(
        freqs_hz=freqs,
        s_matrix=s_mat,
        port_z=np.array([50.0, 50.0], dtype=np.float64),
        source="rfauto-helm:analytical:wr90_te10",
    )


def fabry_perot_slab_analytical(
    freqs_hz: np.ndarray,
    d_m: float,
    *,
    eps_r: float = 9.0,
    loss_tan: float = 1e-3,
) -> SParamData:
    """Exact transfer-matrix S-parameters for a normal-incidence dielectric slab in air."""
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    omega = 2.0 * np.pi * freqs
    k0 = omega / C0_M_PER_S
    eps_c = complex(eps_r, -eps_r * loss_tan)
    n_c = np.sqrt(eps_c)
    gamma = 1j * k0 * n_c

    r = (1.0 - n_c) / (1.0 + n_c)
    p = np.exp(-gamma * float(d_m))
    denom = 1.0 - (r**2) * (p**2)
    s11 = r * (1.0 - p**2) / denom
    s21 = (1.0 - r**2) * p / denom

    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 1] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    return SParamData(
        freqs_hz=freqs,
        s_matrix=s_mat,
        port_z=np.array([50.0, 50.0], dtype=np.float64),
        source="rfauto-helm:analytical:fabry_perot_slab",
    )


__all__ = ["C0_M_PER_S", "fabry_perot_slab_analytical", "wr90_te10_analytical"]
