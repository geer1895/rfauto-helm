"""Causal frequency-dispersive dielectric/conductor models with exact analytic derivatives.

All models follow the `e^{+j omega t}` engineering convention used throughout `rfauto-helm`,
so passive materials satisfy `Im(eps_r(omega)) <= 0`. Every model returns
`(eps_r, deps_df, d2eps_df2)` with exact analytic frequency derivatives so Hermite order-1/2
anchor snapshots accelerate dispersive sweeps without finite-difference overhead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True, frozen=True)
class DjordjevicSarkarModel:
    """Causal wideband Djordjevic-Sarkar FR-4/substrate dispersion model.

    `eps(f) = eps_inf + (delta_eps / ln(w_b / w_a)) * ln((w_b + j w) / (w_a + j w))`
    minus optional DC conductivity term `j * sigma / (omega * eps_0)`.
    """

    eps_r_ref: float = 4.2
    tan_d_ref: float = 0.02
    f_ref_hz: float = 1.0e9
    f_a_hz: float = 1.0e4
    f_b_hz: float = 1.0e12
    sigma_dc: float = 0.0

    def _params(self) -> tuple[float, float, float, float]:
        if (
            not np.isfinite(self.f_a_hz)
            or not np.isfinite(self.f_b_hz)
            or not np.isfinite(self.f_ref_hz)
            or self.f_a_hz <= 0.0
            or self.f_b_hz <= self.f_a_hz
            or self.f_ref_hz <= 0.0
        ):
            raise ValueError(
                f"DjordjevicSarkarModel requires 0 < f_a_hz < f_b_hz and f_ref_hz > 0; "
                f"got f_a={self.f_a_hz}, f_b={self.f_b_hz}, f_ref={self.f_ref_hz}"
            )
        w_a = 2.0 * np.pi * self.f_a_hz
        w_b = 2.0 * np.pi * self.f_b_hz
        w_r = 2.0 * np.pi * self.f_ref_hz
        log_ba = float(np.log(w_b / w_a))
        if abs(log_ba) <= 1.0e-15:
            raise ValueError("DjordjevicSarkarModel requires f_b_hz strictly larger than f_a_hz")
        # Match Im(eps(w_r)) = -eps_r_ref * tan_d_ref
        l_r = np.log((w_b + 1j * w_r) / (w_a + 1j * w_r))
        im_lr = float(np.imag(l_r))
        if abs(im_lr) <= 1.0e-15:
            if self.tan_d_ref == 0.0:
                return float(self.eps_r_ref), 0.0, w_a, w_b
            raise ValueError(
                "DjordjevicSarkarModel degenerate Im(ln((w_b+jw_r)/(w_a+jw_r))) near zero"
            )
        delta_eps = float((-self.eps_r_ref * self.tan_d_ref * log_ba) / im_lr)
        eps_inf = float(self.eps_r_ref - (delta_eps / log_ba) * float(np.real(l_r)))
        return eps_inf, delta_eps / log_ba, w_a, w_b

    def eval_with_derivs(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f: float | complex = (
            complex(max(freq_hz.real, 1.0), freq_hz.imag)
            if isinstance(freq_hz, complex) and freq_hz.imag != 0.0
            else max(float(freq_hz.real), 1.0)
        )
        w = 2.0 * np.pi * f
        twopi = 2.0 * np.pi
        eps_inf, c_log, w_a, w_b = self._params()
        za = w_a + 1j * w
        zb = w_b + 1j * w
        eps = eps_inf + c_log * np.log(zb / za)
        d_dw = c_log * 1j * (1.0 / zb - 1.0 / za)
        d2_dw2 = c_log * (1.0 / (zb**2) - 1.0 / (za**2))
        if self.sigma_dc != 0.0:
            eps0 = 8.8541878128e-12
            eps += -1j * self.sigma_dc / (w * eps0)
            d_dw += 1j * self.sigma_dc / ((w**2) * eps0)
            d2_dw2 += -2j * self.sigma_dc / ((w**3) * eps0)
        return complex(eps), complex(d_dw * twopi), complex(d2_dw2 * (twopi**2))

    def eval_eps_r(self, freq_hz: float | complex) -> complex:
        """Return passive complex relative permittivity `eps_r(freq_hz)`."""
        return self.eval_with_derivs(freq_hz)[0]


@dataclass(slots=True, frozen=True)
class DebyeModel:
    """Single-pole causal Debye relaxation model: `eps_inf + d_eps / (1 + j w tau)`."""

    eps_inf: float = 2.5
    delta_eps: float = 1.8
    tau_s: float = 1.0e-11

    def eval_with_derivs(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f: float | complex = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        w = 2.0 * np.pi * f
        twopi = 2.0 * np.pi
        denom = 1.0 + 1j * w * self.tau_s
        eps = self.eps_inf + self.delta_eps / denom
        d_dw = -1j * self.delta_eps * self.tau_s / (denom**2)
        d2_dw2 = -2.0 * self.delta_eps * (self.tau_s**2) / (denom**3)
        return complex(eps), complex(d_dw * twopi), complex(d2_dw2 * (twopi**2))

    def eval_eps_r(self, freq_hz: float | complex) -> complex:
        """Return passive complex relative permittivity `eps_r(freq_hz)`."""
        return self.eval_with_derivs(freq_hz)[0]


@dataclass(slots=True, frozen=True)
class LorentzModel:
    """Single-pole causal Lorentz resonance: `eps_inf + d_eps w0^2 / (w0^2 - w^2 + j gamma w)`."""

    eps_inf: float = 1.0
    delta_eps: float = 0.5
    f0_hz: float = 10.0e9
    gamma_hz: float = 0.5e9

    def eval_with_derivs(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f: float | complex = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        twopi = 2.0 * np.pi
        w = twopi * f
        w0 = twopi * self.f0_hz
        gam = twopi * self.gamma_hz
        num = self.delta_eps * (w0**2)
        den = (w0**2) - (w**2) + 1j * gam * w
        dp = -2.0 * w + 1j * gam
        dpp = -2.0
        eps = self.eps_inf + num / den
        d_dw = -num * dp / (den**2)
        d2_dw2 = -num * (dpp * den - 2.0 * (dp**2)) / (den**3)
        return complex(eps), complex(d_dw * twopi), complex(d2_dw2 * (twopi**2))

    def eval_eps_r(self, freq_hz: float | complex) -> complex:
        """Return passive complex relative permittivity `eps_r(freq_hz)`."""
        return self.eval_with_derivs(freq_hz)[0]


@dataclass(slots=True, frozen=True)
class DrudeModel:
    """Causal Drude metal/plasma model: `eps_inf - w_p^2 / (w^2 - j gamma w)`."""

    eps_inf: float = 1.0
    fp_hz: float = 2.0e15
    gamma_hz: float = 1.0e13

    def eval_with_derivs(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f: float | complex = (
            complex(max(freq_hz.real, 1.0), freq_hz.imag)
            if isinstance(freq_hz, complex) and freq_hz.imag != 0.0
            else max(float(freq_hz.real), 1.0)
        )
        twopi = 2.0 * np.pi
        w = twopi * f
        wp = twopi * self.fp_hz
        gam = twopi * self.gamma_hz
        den = (w**2) - 1j * gam * w
        dp = 2.0 * w - 1j * gam
        dpp = 2.0
        eps = self.eps_inf - (wp**2) / den
        d_dw = (wp**2) * dp / (den**2)
        d2_dw2 = (wp**2) * (dpp * den - 2.0 * (dp**2)) / (den**3)
        return complex(eps), complex(d_dw * twopi), complex(d2_dw2 * (twopi**2))

    def eval_eps_r(self, freq_hz: float | complex) -> complex:
        """Return passive complex relative permittivity `eps_r(freq_hz)`."""
        return self.eval_with_derivs(freq_hz)[0]


__all__ = [
    "DebyeModel",
    "DjordjevicSarkarModel",
    "DrudeModel",
    "LorentzModel",
]
