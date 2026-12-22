"""Causal broadband dielectric dispersion, Huray conductor SIBC, and EIM affine decomposition.

All models follow the `e^{+j omega t}` time-harmonic convention (passive complex permittivity
has `Im(eps_r) <= 0`, passive surface impedance has `Re(Z_s) >= 0, Im(Z_s) >= 0`).
100% clean-room Apache-2.0 pure NumPy/SciPy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

EPS0_F_PER_M = 8.8541878128e-12
MU0_H_PER_M = 4.0e-7 * np.pi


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
            # Causal complex Huray factor (Bracken / Hall / Huray rational form)
            # For high frequency (delta << a), Re(K_H) -> 1 + 1.5 * area_ratio; for DC, K_H -> 1.
            denom = 1.0 + complex(1.0, 1.0) * (delta / max(2.0 * a, 1e-30))
            k_huray = 1.0 + 1.5 * area_ratio / denom
            z_s = z_s * k_huray

        # Double-sided thin sheet sees tangential fields from both sides (parallel conductance)
        if self.double_sided:
            z_s = 0.5 * z_s
        return complex(max(float(z_s.real), 1e-30), float(z_s.imag))

    def eval_sibc_coeff(self, freq_hz: float) -> complex:
        """Return weak-form coefficient `j * omega * mu0 / Z_s(f)` for `+c * M_sibc`."""
        f = max(float(freq_hz), 1.0)
        omega = 2.0 * np.pi * f
        z_s = self.eval_surface_impedance(f)
        return complex((1j * omega * MU0_H_PER_M) / z_s)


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


__all__ = [
    "EPS0_F_PER_M",
    "MU0_H_PER_M",
    "CausalHurayConductor",
    "DjordjevicSarkarMaterial",
    "EIMDecomposition",
    "MultiPoleDebyeMaterial",
    "build_eim_affine_decomposition",
]
