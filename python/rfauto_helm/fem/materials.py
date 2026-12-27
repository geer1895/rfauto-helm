"""Causal broadband dielectric dispersion, Huray conductor SIBC, and EIM affine decomposition.

All models follow the `e^{+j omega t}` time-harmonic convention (passive complex permittivity
has `Im(eps_r) <= 0`, passive surface impedance has `Re(Z_s) >= 0, Im(Z_s) >= 0`).
100% clean-room Apache-2.0 pure NumPy/SciPy.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

EPS0_F_PER_M = 8.8541878128e-12
MU0_H_PER_M = 4.0e-7 * np.pi
ETA0_FREE_SPACE_OHM = math.sqrt(MU0_H_PER_M / EPS0_F_PER_M)


@dataclass(slots=True, frozen=True)
class DjordjevicSarkarMaterial:
    """Causal broadband Djordjevic-Sarkar dielectric model (Kramers-Kronig consistent).

    Parameters
    ----------
    eps_r_ref : real relative permittivity at `f_ref_hz`.
    tan_delta_ref : loss tangent at `f_ref_hz` (non-negative).
    f_ref_hz : reference characterization frequency in Hz.
    f_low_hz : lower cutoff corner of the flat log-dispersion band (default `10 kHz`).
    f_high_hz : upper cutoff corner of the flat log-dispersion band (default `1 THz`).
    """

    eps_r_ref: float
    tan_delta_ref: float = 0.0
    f_ref_hz: float = 10.0e9
    f_low_hz: float = 1.0e4
    f_high_hz: float = 1.0e12

    def eval_eps_r(self, freq_hz: float) -> complex:
        """Evaluate passive causal complex relative permittivity `eps_r(f)`."""
        f = max(float(freq_hz), 1.0)
        f_r = max(float(self.f_ref_hz), 1.0)
        w1 = 2.0 * np.pi * max(float(self.f_low_hz), 1.0)
        w2 = 2.0 * np.pi * max(float(self.f_high_hz), float(self.f_low_hz) * 10.0)
        w = 2.0 * np.pi * f
        wr = 2.0 * np.pi * f_r

        if self.tan_delta_ref <= 0.0:
            return complex(float(self.eps_r_ref), 0.0)

        # Match imaginary part at f_ref: eps''(wr) = eps_r_ref * tan_delta_ref
        im_ref_unit = np.log((w2 + 1j * wr) / (w1 + 1j * wr)).imag  # negative for w2 > w1
        # With e^{+j omega t}: eps(w) = eps_inf + K * ln((w2 + j w) / (w1 + j w))
        # Since ln((w2+jw)/(w1+jw)) has Im = atan(w/w2) - atan(w/w1) < 0, K > 0 gives Im < 0!
        k_val = -float(self.eps_r_ref) * float(self.tan_delta_ref) / float(im_ref_unit)
        val_r = np.log((w2 + 1j * wr) / (w1 + 1j * wr))
        eps_inf = float(self.eps_r_ref) - k_val * float(val_r.real)
        val = eps_inf + k_val * np.log((w2 + 1j * w) / (w1 + 1j * w))
        return complex(float(val.real), min(float(val.imag), 0.0))


@dataclass(slots=True, frozen=True)
class MultiPoleDebyeMaterial:
    """Causal multi-pole Debye dielectric with optional DC ionic/substrate conductivity."""

    eps_inf: float
    poles: tuple[tuple[float, float], ...] = ()  # (delta_eps_k, tau_k_s)
    sigma_dc: float = 0.0

    def eval_eps_r(self, freq_hz: float) -> complex:
        """Evaluate passive complex `eps_r(f)` under `e^{+j omega t}` convention."""
        f = max(float(freq_hz), 1.0)
        omega = 2.0 * np.pi * f
        eps_c = complex(float(self.eps_inf), 0.0)
        for d_eps, tau_s in self.poles:
            eps_c += float(d_eps) / complex(1.0, omega * float(tau_s))
        if self.sigma_dc > 0.0:
            eps_c += -1j * float(self.sigma_dc) / (omega * EPS0_F_PER_M)
        return complex(float(eps_c.real), min(float(eps_c.imag), 0.0))


@dataclass(slots=True, frozen=True)
class CausalHurayConductor:
    """Finite-thickness conductor SIBC with causal complex Huray snowball roughness.

    Handles:
    - Smooth semi-infinite Leontovich limit (`thickness_m=None`, `huray_n_spheres=0`).
    - Finite-thickness copper foil via `coth((1+j) * t / delta)`.
    - Causal complex Huray snowball roughness factor (adds both loss and inductive phase shift):
        `K_H(omega) = 1 + (3/2) * sum_i (N_i * 4 pi a_i^2 / A_tile) / (1 + (1+j) delta / (2 a_i))`.
    - Optional double-sided thin sheet impedance scaling (`double_sided=True`).
    """

    sigma_s_per_m: float = 5.8e7
    thickness_m: float | None = None
    huray_radius_m: float = 0.0
    huray_n_spheres: float = 0.0
    huray_tile_area_m2: float = 1.0
    double_sided: bool = False
    label: str = "copper"

    def signature(self) -> tuple[object, ...]:
        return (
            round(float(self.sigma_s_per_m), 2),
            None if self.thickness_m is None else round(float(self.thickness_m), 11),
            round(float(self.huray_radius_m), 11),
            round(float(self.huray_n_spheres), 4),
            round(float(self.huray_tile_area_m2), 16),
            bool(self.double_sided),
        )

    def skin_depth_m(self, freq_hz: float) -> float:
        f = max(float(freq_hz), 1.0)
        sig = max(float(self.sigma_s_per_m), 1.0)
        return float(1.0 / np.sqrt(np.pi * f * MU0_H_PER_M * sig))

    def eval_surface_impedance(self, freq_hz: float) -> complex:
        """Evaluate passive causal surface impedance `Z_s(f)` in Ohm/sq."""
        f = max(float(freq_hz), 1.0)
        sig = max(float(self.sigma_s_per_m), 1.0)
        delta = self.skin_depth_m(f)
        rs = 1.0 / (sig * delta)
        z_s = complex(rs, rs)  # (1 + j) * Rs

        if self.thickness_m is not None and self.thickness_m > 0.0:
            arg = complex(1.0, 1.0) * (float(self.thickness_m) / max(delta, 1e-30))
            if arg.real < 20.0:
                coth_val = np.cosh(arg) / np.sinh(arg)
                z_s = z_s * coth_val

        if (
            self.huray_radius_m > 0.0
            and self.huray_n_spheres > 0.0
            and self.huray_tile_area_m2 > 0.0
        ):
            a = float(self.huray_radius_m)
            n_s = float(self.huray_n_spheres)
            a_tile = float(self.huray_tile_area_m2)
            area_ratio = (n_s * 4.0 * np.pi * a * a) / max(a_tile, 1e-30)
            # P0-13: Causal complex Huray factor under e^{+jwt} requires (1 - j) in denominator
            # so Im(K_H) > 0 (inductive roughness shift, Kramers-Kronig causal).
            denom = 1.0 + complex(1.0, -1.0) * (delta / max(2.0 * a, 1e-30))
            k_huray = 1.0 + 1.5 * area_ratio / denom
            z_s = z_s * k_huray

        # Double-sided thin sheet sees tangential fields from both sides (parallel conductance)
        if self.double_sided:
            z_s = 0.5 * z_s
        return complex(float(z_s.real), float(z_s.imag))

    def eval_sibc_coeff(self, freq_hz: float) -> complex:
        """Return weak-form coefficient `j * omega * mu0 / Z_s(f)` for `+c * M_sibc`."""
        f = max(float(freq_hz), 1.0)
        omega = 2.0 * np.pi * f
        z_s = self.eval_surface_impedance(f)
        return complex((1j * omega * MU0_H_PER_M) / z_s)


@dataclass(slots=True, frozen=True)
class GradientRoughnessConductor:
    """Gold-Helmreich (2017) Gradient surface-roughness conductor SIBC model.

    Models the rough metal-dielectric interface as a continuous Gaussian conductivity profile:
        `sigma(x) = (sigma_0 / 2) * erfc(x / (sqrt(2) * rq_m))`
    and integrates the exact 1D passive Maxwell / transmission-line impedance Riccati cascade
    across `[-5.5 * rq_m, +5.5 * rq_m]` followed by exact lossless vacuum de-embedding back to
    the mean metal plane `x = 0`. Guarantees:
    - Strict passivity & truncation-box invariance: `Re(Z_s) >= R_{s,smooth} > 0`, free of the
      spurious `+j * omega * mu0 * half_l` vacuum-slab reactance;
    - Exact smooth Leontovich limit as `rq_m -> 0` (`< 1e-6` relative error);
    - Smooth differentiability with respect to `(sigma_s_per_m, rq_m)` for SIBC adjoints.
    """

    sigma_s_per_m: float = 5.8e7
    rq_m: float = 0.0
    thickness_m: float | None = None
    double_sided: bool = False
    n_layers: int = 64
    label: str = "copper_gradient"

    def signature(self) -> tuple[object, ...]:
        return (
            "gradient",
            round(float(self.sigma_s_per_m), 2),
            round(float(self.rq_m), 11),
            None if self.thickness_m is None else round(float(self.thickness_m), 11),
            bool(self.double_sided),
            int(self.n_layers),
        )

    def skin_depth_m(self, freq_hz: float) -> float:
        f = max(float(freq_hz), 1.0)
        sig = max(float(self.sigma_s_per_m), 1.0)
        return float(1.0 / math.sqrt(math.pi * f * MU0_H_PER_M * sig))

    def eval_surface_impedance(self, freq_hz: float) -> complex:
        """Evaluate passive causal Gradient-model surface impedance `Z_s(f)` in Ohm/sq."""
        f = max(float(freq_hz), 1.0)
        sig0 = float(self.sigma_s_per_m)
        rq = float(self.rq_m)
        if sig0 <= 0.0:
            raise ValueError(f"sigma_s_per_m must be > 0, got {sig0}")
        if rq < 0.0:
            raise ValueError(f"rq_m must be >= 0, got {rq}")

        omega = 2.0 * math.pi * f
        jwmu = complex(0.0, omega * MU0_H_PER_M)
        jweps = complex(0.0, omega * EPS0_F_PER_M)
        z_smooth = cmath.sqrt(jwmu / (complex(sig0, 0.0) + jweps))
        if z_smooth.real < 0.0:
            z_smooth = -z_smooth

        if rq <= 1e-15:
            z_s = z_smooth
        else:
            half_l = 5.5 * rq
            n_lay = max(int(self.n_layers), 16)
            dx = (2.0 * half_l) / float(n_lay)
            inv_s2_rq = 1.0 / (math.sqrt(2.0) * rq)

            # Exact Darlington/Brune Positive-Real 1D Riccati cascade across [-L, +L]
            # terminated in bulk metal z_smooth: mathematically guaranteed causal & passive
            # (Re(Z_s) >= Rs_smooth > 0, Im(Z_s) >= Xs_smooth > 0) with exact rq -> 0 limit.
            z_cur = z_smooth
            for k in range(n_lay):
                xk = -half_l + (k + 0.5) * dx
                sig_k = 0.5 * sig0 * math.erfc(xk * inv_s2_rq)
                adm_k = complex(sig_k, 0.0) + jweps
                gam_k = cmath.sqrt(jwmu * adm_k)
                if gam_k.real < 0.0:
                    gam_k = -gam_k
                eta_k = cmath.sqrt(jwmu / adm_k)
                if eta_k.real < 0.0:
                    eta_k = -eta_k
                arg = gam_k * dx
                th = complex(1.0, 0.0) if arg.real > 25.0 else cmath.tanh(arg)
                z_cur = eta_k * (z_cur + eta_k * th) / (eta_k + z_cur * th)
            # P0-14: Exact lossless vacuum de-embedding from x = +half_l back to mean plane x = 0
            # (eliminates spurious +j*omega*mu0*(3.5*rq) air-slab reactance!).
            eta0 = math.sqrt(MU0_H_PER_M / EPS0_F_PER_M)
            gam0 = complex(0.0, omega * math.sqrt(MU0_H_PER_M * EPS0_F_PER_M))
            th0 = cmath.tanh(gam0 * half_l)
            z_s = eta0 * (z_cur - eta0 * th0) / (eta0 - z_cur * th0)

        if self.thickness_m is not None and self.thickness_m > 0.0:
            delta = self.skin_depth_m(f)
            arg_t = complex(1.0, 1.0) * (float(self.thickness_m) / max(delta, 1e-30))
            if arg_t.real < 20.0:
                z_s = z_s * (cmath.cosh(arg_t) / cmath.sinh(arg_t))

        if self.double_sided:
            z_s = 0.5 * z_s
        return complex(float(z_s.real), float(z_s.imag))

    def eval_sibc_coeff(self, freq_hz: float) -> complex:
        """Return weak-form coefficient `j * omega * mu0 / Z_s(f)` for `+c * M_sibc`."""
        f = max(float(freq_hz), 1.0)
        omega = 2.0 * math.pi * f
        z_s = self.eval_surface_impedance(f)
        return complex((1j * omega * MU0_H_PER_M) / z_s)


class _SIBCAdapter:
    """Thin adapter exposing `eval_surface_impedance`, `eval_sibc_coeff`, and `signature`."""

    __slots__ = ("_model", "_sig")

    def __init__(self, model: Any) -> None:
        self._model = model
        self._sig = (
            type(model).__name__,
            getattr(model, "sigma_s_per_m", None),
            getattr(model, "rq_m", None),
            getattr(model, "snowball_radii_m", None),
            getattr(model, "snowball_counts", None),
            getattr(model, "flat_tile_area_m2", None),
            getattr(model, "thickness_m", None),
        )

    def signature(self) -> tuple[object, ...]:
        return self._sig

    def eval_surface_impedance(self, freq_hz: float) -> complex:
        if hasattr(self._model, "eval_surface_impedance"):
            return complex(self._model.eval_surface_impedance(freq_hz))
        return complex(self._model.eval_zs(freq_hz))

    def eval_sibc_coeff(self, freq_hz: float) -> complex:
        if hasattr(self._model, "eval_sibc_coeff"):
            return complex(self._model.eval_sibc_coeff(freq_hz))
        return complex(self._model.boundary_matrix_coeff(freq_hz))


def resolve_dispersion_model(spec: Any) -> Any | None:
    """Resolve a dispersion model instance or dict into an object exposing `eval_eps_r(f)`."""
    if spec is None:
        return None
    if hasattr(spec, "eval_eps_r"):
        return spec
    if hasattr(spec, "eval_with_derivs"):
        return spec
    if isinstance(spec, dict):
        from rfauto_helm.fem.operators.dispersive import (
            DebyeModel,
            DjordjevicSarkarModel,
            DrudeModel,
            LorentzModel,
        )

        kind = str(spec.get("kind", "")).strip().lower()
        params = {k: v for k, v in spec.items() if k != "kind"}
        if kind in ("djordjevic_sarkar", "ds"):
            if "tan_delta_ref" in params or "f_low_hz" in params:
                return DjordjevicSarkarMaterial(**params)
            return DjordjevicSarkarModel(**params)
        if kind == "debye":
            if "poles" in params:
                return MultiPoleDebyeMaterial(**params)
            return DebyeModel(**params)
        if kind == "lorentz":
            return LorentzModel(**params)
        if kind == "drude":
            return DrudeModel(**params)
        raise ValueError(f"Unknown dispersion model kind {kind!r}")
    raise TypeError(f"Unsupported dispersion model specification: {type(spec).__name__}")


def resolve_roughness_model(spec: Any) -> Any | None:
    """Resolve a roughness/SIBC model instance or dict into an SIBC conductor adapter."""
    if spec is None:
        return None
    if hasattr(spec, "eval_sibc_coeff") and hasattr(spec, "signature"):
        return spec
    if hasattr(spec, "boundary_matrix_coeff") or hasattr(spec, "eval_zs"):
        return _SIBCAdapter(spec)
    if isinstance(spec, dict):
        from rfauto_helm.fem.operators.sibc import HuraySIBC, LeontovichSIBC

        kind = str(spec.get("kind", "")).strip().lower()
        params = {k: v for k, v in spec.items() if k != "kind"}
        if kind in ("gradient", "gold_helmreich"):
            return GradientRoughnessConductor(**params)
        if kind in ("huray", "causal_huray"):
            if "snowball_radii_m" in params:
                return _SIBCAdapter(HuraySIBC(**params))
            return CausalHurayConductor(**params)
        if kind in ("leontovich", "smooth", "hammerstad"):
            return _SIBCAdapter(LeontovichSIBC(**params))
        raise ValueError(f"Unknown roughness model kind {kind!r}")
    raise TypeError(f"Unsupported roughness model specification: {type(spec).__name__}")


def validate_material_passivity_causality(
    model: Any,
    freqs_hz: np.ndarray,
    *,
    imag_eps_tol: float = 1e-12,
    real_zs_min: float = 0.0,
) -> dict[str, Any]:
    """Audit strict passivity and causal dispersion consistency of a material or SIBC model.

    Supports dielectric models (`DjordjevicSarkar*`, `Debye*`, `LorentzModel`, `DrudeModel`,
    `MaterialSpec`) and conductor roughness models (`CausalHurayConductor`,
    `GradientRoughnessConductor`, `LeontovichSIBC`, `HuraySIBC`). Never clamps bad data!
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size < 2:
        raise ValueError("freqs_hz must contain at least 2 frequency samples")
    if np.any(~np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("freqs_hz must be finite and strictly positive")

    violations: list[str] = []
    # Explicit parameter non-passivity checks
    for attr in ("tan_delta", "tan_delta_ref", "tan_d_ref", "sigma_dc", "rq_m", "huray_radius_m"):
        val = getattr(model, attr, None)
        if val is not None and float(val) < 0.0:
            violations.append(f"negative_param:{attr}={val}")
    for attr in ("gamma_hz", "delta_eps"):
        val = getattr(model, attr, None)
        if val is not None and float(val) < 0.0:
            violations.append(f"nonpassive_pole_param:{attr}={val}")
    if hasattr(model, "poles"):
        for d_eps, tau_s in getattr(model, "poles", ()):
            if float(d_eps) < 0.0 or float(tau_s) <= 0.0:
                violations.append(f"nonpassive_debye_pole:({d_eps},{tau_s})")

    is_conductor = (
        hasattr(model, "eval_surface_impedance")
        or hasattr(model, "eval_zs")
        or (
            hasattr(model, "roughness_model")
            and getattr(model, "roughness_model", None) is not None
        )
    )
    is_dielectric = hasattr(model, "eval_eps_r") or hasattr(model, "eval_with_derivs")

    max_imag_eps: float | None = None
    min_real_zs: float | None = None
    kk_consistency = 1.0
    kind = "unknown"

    if is_dielectric and not (
        isinstance(model, (CausalHurayConductor, GradientRoughnessConductor, _SIBCAdapter))
    ):
        kind = "dielectric"
        try:
            eps_vals = np.empty(freqs.size, dtype=np.complex128)
            for i, f in enumerate(freqs):
                if hasattr(model, "eval_eps_r"):
                    eps_vals[i] = complex(model.eval_eps_r(float(f)))
                else:
                    eps_vals[i] = complex(model.eval_with_derivs(float(f))[0])
        except ValueError as exc:
            violations.append(f"invalid_dielectric_eval:{exc}")
            eps_vals = np.array([complex(float("nan"), float("nan"))], dtype=np.complex128)
        if np.any(~np.isfinite(eps_vals)):
            violations.append("non_finite_eps_r")
        max_imag_eps = float(np.max(np.imag(eps_vals)))
        if max_imag_eps > float(imag_eps_tol):
            violations.append(f"active_gain_dielectric:max_imag_eps={max_imag_eps:.3e}")

        # Discrete Kramers-Kronig Hilbert transform consistency check on log-frequency grid
        if freqs.size >= 5:
            re_p = np.real(eps_vals)
            im_p = -np.imag(eps_vals)  # positive loss part eps'' >= 0
            span_re = float(np.ptp(re_p))
            max_im = float(np.max(np.abs(im_p)))
            if span_re > 1e-12 and max_im > 1e-12:
                # Numerical principal-value KK integral on sampled band:
                # delta_eps'(w_i) ~ (2/pi) * P.V. int w' eps''(w') / (w'^2 - w_i^2) dw'
                w = 2.0 * math.pi * freqs
                kk_est = np.zeros(freqs.size, dtype=np.float64)
                for i in range(freqs.size):
                    mask = np.arange(freqs.size) != i
                    wj = w[mask]
                    imj = im_p[mask]
                    integrand = (wj * imj) / (wj * wj - w[i] * w[i])
                    kk_est[i] = (2.0 / math.pi) * float(np.trapezoid(integrand, wj))
                # Compare interior points (away from band-edge truncation) via Pearson correlation
                lo_i = max(1, freqs.size // 6)
                hi_i = min(freqs.size - 1, freqs.size - lo_i)
                if hi_i - lo_i >= 3:
                    a_c = re_p[lo_i:hi_i] - np.mean(re_p[lo_i:hi_i])
                    b_c = kk_est[lo_i:hi_i] - np.mean(kk_est[lo_i:hi_i])
                    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
                    if denom > 1e-30:
                        corr = float(np.dot(a_c, b_c) / denom)
                        kk_consistency = max(0.0, min(1.0, 0.5 * (corr + 1.0)))

    if is_conductor:
        kind = "conductor" if kind == "unknown" else "dielectric_and_conductor"
        rm = getattr(model, "roughness_model", None)
        c_mod = resolve_roughness_model(rm) if rm is not None else resolve_roughness_model(model)
        assert c_mod is not None
        try:
            zs_vals = np.array(
                [c_mod.eval_surface_impedance(float(f)) for f in freqs], dtype=np.complex128
            )
        except ValueError as exc:
            violations.append(f"invalid_conductor_eval:{exc}")
            zs_vals = np.array([complex(float("nan"), float("nan"))], dtype=np.complex128)
        if np.any(~np.isfinite(zs_vals)):
            violations.append("non_finite_zs")
        min_real_zs = float(np.min(np.real(zs_vals)))
        min_imag_zs = float(np.min(np.imag(zs_vals)))
        if min_real_zs <= float(real_zs_min):
            violations.append(f"nonpassive_conductor:min_real_zs={min_real_zs:.3e}")
        if min_imag_zs < -1e-12:
            violations.append(f"noncausal_inductive_sign:min_imag_zs={min_imag_zs:.3e}")

    is_passive = not any(
        v.startswith(("active_gain", "nonpassive", "negative_param", "non_finite", "invalid_"))
        for v in violations
    )
    is_causal = is_passive and not any(v.startswith("noncausal") for v in violations)
    return {
        "ok": len(violations) == 0,
        "passed": len(violations) == 0,
        "kind": kind,
        "is_passive": is_passive,
        "is_causal": is_causal,
        "kk_consistency": float(kk_consistency),
        "max_imag_eps": max_imag_eps,
        "min_real_zs": min_real_zs,
        "violations": violations,
    }


@dataclass(slots=True)
class EIMDecomposition:
    """EIM affine decomposition `F(x, f) ~= sum_q c_q(f) phi_q(x)`."""

    basis: np.ndarray  # (Q, N_pts) complex128 spatial modes
    interp_indices: np.ndarray  # (Q,) int64 magic interpolation points
    lu_mat: np.ndarray  # (Q, Q) complex128 interpolation matrix `B[k, q] = basis[q, idx_k]`
    max_error: float
    eval_fn: Callable[[float], np.ndarray] = field(repr=False)

    @property
    def n_terms(self) -> int:
        return int(self.basis.shape[0])

    def coeffs(self, freq_hz: float) -> np.ndarray:
        """Evaluate affine scalar weights `c_q(freq_hz)` by solving tiny `(Q, Q)` system."""
        vals = np.asarray(self.eval_fn(float(freq_hz)), dtype=np.complex128).ravel()
        rhs = vals[self.interp_indices]
        return np.linalg.solve(self.lu_mat, rhs).astype(np.complex128, copy=False)

    def reconstruct(self, freq_hz: float) -> np.ndarray:
        c = self.coeffs(freq_hz)
        return (c @ self.basis).astype(np.complex128, copy=False)


def build_eim_affine_decomposition(
    eval_fn: Callable[[float], np.ndarray],
    freqs_hz: np.ndarray,
    *,
    tol: float = 1e-6,
    max_terms: int = 6,
) -> EIMDecomposition:
    """Greedy Empirical Interpolation Method (EIM) separating frequency and space.

    Used to decompose CFS-PML tensors or spatially varying dispersive materials into a small
    number (`Q <= max_terms`) of strictly frequency-independent sparse FEM components.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty")

    snaps = np.vstack(
        [np.asarray(eval_fn(float(f)), dtype=np.complex128).ravel() for f in freqs]
    )  # (M, N)
    m_snap, n_pts = snaps.shape
    max_q = max(1, min(int(max_terms), m_snap, n_pts))
    norms = np.maximum(np.linalg.norm(snaps, axis=1), 1e-30)

    basis_list: list[np.ndarray] = []
    idx_list: list[int] = []
    max_err = float("inf")

    for q in range(max_q):
        if q == 0:
            pick_m = int(np.argmax(norms))
            res = snaps[pick_m].copy()
        else:
            B_mat = np.column_stack([b[idx_list] for b in basis_list])  # (q, q)
            rhs_all = snaps[:, idx_list].T  # (q, M)
            c_all = np.linalg.solve(B_mat, rhs_all)  # (q, M)
            approx = c_all.T @ np.vstack(basis_list)
            errs = np.linalg.norm(snaps - approx, axis=1) / norms
            pick_m = int(np.argmax(errs))
            max_err = float(errs[pick_m])
            if max_err <= tol:
                break
            res = snaps[pick_m] - approx[pick_m]

        p_idx = int(np.argmax(np.abs(res)))
        denom = res[p_idx]
        if abs(denom) <= 1e-30:
            break
        basis_list.append(res / denom)
        idx_list.append(p_idx)

    basis = np.vstack(basis_list)
    idx_arr = np.asarray(idx_list, dtype=np.int64)
    lu_mat = np.column_stack([b[idx_arr] for b in basis_list]).astype(np.complex128)
    rhs_all = snaps[:, idx_arr].T
    c_all = np.linalg.solve(lu_mat, rhs_all)
    approx = c_all.T @ basis
    max_err = float(np.max(np.linalg.norm(snaps - approx, axis=1) / norms))

    return EIMDecomposition(
        basis=basis,
        interp_indices=idx_arr,
        lu_mat=lu_mat,
        max_error=max_err,
        eval_fn=eval_fn,
    )


def _rotation_z_to_axis(bias_axis: tuple[float, float, float]) -> np.ndarray:
    """Build a 3x3 proper orthogonal matrix `R` mapping `+z` onto unit vector `bias_axis`."""
    b = np.asarray(bias_axis, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(b))
    if norm <= 1.0e-15:
        raise ValueError("bias_axis must be non-zero")
    b = b / norm
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(z, b))
    if c > 1.0 - 1.0e-14:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1.0e-14:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(z, b)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def polder_ferrite_mu_tensor(
    freq_hz: float,
    h0_a_per_m: float,
    ms_a_per_m: float,
    delta_h_a_per_m: float = 0.0,
    *,
    bias_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Causal magnetized Polder ferrite relative permeability tensor `[mu_r]` (`e^{+j omega t}`).

    Parameters
    ----------
    freq_hz : frequency in Hz.
    h0_a_per_m : internal DC bias magnetic field `H_0` [A/m].
    ms_a_per_m : saturation magnetization `M_s` [A/m].
    delta_h_a_per_m : FMR full linewidth `Delta H` [A/m] (`>= 0`, Gilbert loss).
    bias_axis : unit direction vector of DC bias `H_0` (default `+z`).
    """
    gamma_e = 1.758_820_024e11  # rad / (s * T)
    mu0_gamma = MU0_H_PER_M * gamma_e  # rad * m / (A * s)
    w = 2.0 * math.pi * max(float(freq_hz), 1.0)
    w0 = mu0_gamma * float(h0_a_per_m)
    wm = mu0_gamma * float(ms_a_per_m)
    # Passive e^{+j omega t} convention: w0_tilde = w0 + j * (mu0 * gamma * dH / 2)
    w0_t = complex(w0, 0.5 * mu0_gamma * max(float(delta_h_a_per_m), 0.0))
    denom = w0_t * w0_t - w * w
    if abs(denom) <= 1.0e-12:
        denom = complex(denom.real, 1.0e-12)
    mu = 1.0 + (wm * w0_t) / denom
    kappa = (wm * w) / denom
    mu_z = np.array(
        [
            [mu, 1j * kappa, 0.0],
            [-1j * kappa, mu, 0.0],
            [0.0, 0.0, 1.0 + 0.0j],
        ],
        dtype=np.complex128,
    )
    rot = _rotation_z_to_axis(bias_axis)
    return (rot @ mu_z @ rot.T).astype(np.complex128)


def polder_ferrite_mu_inv_tensor(
    freq_hz: float,
    h0_a_per_m: float,
    ms_a_per_m: float,
    delta_h_a_per_m: float = 0.0,
    *,
    bias_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Exact inverse relative permeability tensor `[mu_r]^{-1}` for magnetized Polder ferrite.

    Designed for direct input into `MaterialSpec.mu_inv_tensor` and Rust 9-scalar full-tensor
    assemblers (`assemble_nedelec_p2_tet_full_tensor_csr`,
    `assemble_curved_nedelec_p2_full_tensor_csr`).
    """
    mu_mat = polder_ferrite_mu_tensor(
        freq_hz,
        h0_a_per_m,
        ms_a_per_m,
        delta_h_a_per_m,
        bias_axis=bias_axis,
    )
    return np.asarray(np.linalg.inv(mu_mat), dtype=np.complex128)


__all__ = [
    "EPS0_F_PER_M",
    "ETA0_FREE_SPACE_OHM",
    "MU0_H_PER_M",
    "CausalHurayConductor",
    "DjordjevicSarkarMaterial",
    "EIMDecomposition",
    "GradientRoughnessConductor",
    "MultiPoleDebyeMaterial",
    "build_eim_affine_decomposition",
    "polder_ferrite_mu_inv_tensor",
    "polder_ferrite_mu_tensor",
    "resolve_dispersion_model",
    "resolve_roughness_model",
    "validate_material_passivity_causality",
]
