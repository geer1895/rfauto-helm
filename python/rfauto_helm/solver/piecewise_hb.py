"""Clean-room multi-port Piecewise Harmonic Balance (HB) & end-to-end EM layout adjoint.

Couples linear multi-port EM admittance matrices ``Y_EM(k * omega_0)`` (strictly requiring
the ``k = 0`` DC bias anchor!) from :class:`~rfauto_helm.fem.prism_board_solver.PrismBoardModel`
or user JSON specs with clean-room nonlinear device kernels in ``_helm_core.hb_kernel``:

- ``shockley_diode``: 1-port Shockley Schottky diode with SPICE-identical depletion ``C_j(V_j)``
  and optional series resistance ``R_s``;
- ``angelov_hemt``: 2-port Angelov-style tanh RF HEMT with gate Schottky clamp, exact-charge
  nonlinear ``C_gs(V_gs)`` / ``C_gd(V_gd)``, ``C_ds0``, and optional port series resistances.

Supports both single-tone (``k = 0..H``) and genuine two-tone quasi-periodic (``k1*f1 + k2*f2``,
yielding true ``2*f1 - f2`` / ``2*f2 - f1`` ``IMD3``) Harmonic Balance, solved via adaptive
two-phase Source Stepping + Damped Newton-Raphson + Residual-Guarded Type-II Anderson
Acceleration in Rust ``faer``, plus single-factorization transpose adjoint backpropagation
``J_HB^T * lambda = (dg/dX)^T`` straight to ``PrismBoardModel.compute_buffer_ring_gradient``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from rfauto_helm import _helm_core
from rfauto_helm.fem.prism_board_solver import (
    PrismBoardModel,
    build_prism_coupled_filter,
    build_prism_stripline_50ohm,
)
from rfauto_helm.io.text_io import read_text_bom_safe

LN10 = math.log(10.0)


# ---------------------------------------------------------------------------
# Default clean-room device parameter sets (100% expressible as SPICE B-sources)
# ---------------------------------------------------------------------------

DEFAULT_SHOCKLEY_DIODE_PARAMS: dict[str, float] = {
    "i_s": 5.0e-6,
    "n_ideality": 1.05,
    "v_t": 0.02585199,
    "v_crit": 0.85,
    "g_min": 0.0,
    "c_j0": 0.15e-12,
    "v_bi": 0.70,
    "m_grad": 0.50,
    "fc": 0.85,
}

DEFAULT_ANGELOV_HEMT_PARAMS: dict[str, float] = {
    "i_pk": 0.32,
    "v_pk": -0.30,
    "p1": 2.20,
    "p2": 0.0,
    "p3": 0.0,
    "alpha": 1.60,
    "lambda_ch": 0.02,
    "g_ds0": 0.0,
    "i_g_s": 1.0e-9,
    "n_g": 1.20,
    "v_t": 0.02585199,
    "v_g_crit": 0.85,
    "g_gs_min": 0.0,
    "c_gs0": 0.14e-12,
    "c_gs1": 0.04e-12,
    "beta_gs": 1.50,
    "v_gsp": -0.30,
    "c_gd0": 0.015e-12,
    "c_gd1": 0.005e-12,
    "beta_gd": 1.20,
    "v_gdp": -2.0,
    "c_ds0": 0.06e-12,
}


# ---------------------------------------------------------------------------
# Harmonic grids (1-tone uniform & 2-tone quasi-periodic diamond truncation)
# ---------------------------------------------------------------------------


def build_single_tone_grid(f0_hz: float, n_harmonics: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(freqs_hz, phase_angles)` for `k = 0..n_harmonics` with `N_t >= 4*H + 2`."""
    f0 = float(f0_hz)
    h = int(n_harmonics)
    if f0 <= 0.0:
        raise ValueError(f"f0_hz must be > 0, got {f0}")
    if h < 1:
        raise ValueError(f"n_harmonics must be >= 1, got {h}")
    k_freqs = h + 1
    min_nt = max(4 * h + 2, 16)
    n_t = 1 << (min_nt - 1).bit_length()
    freqs_hz = np.arange(k_freqs, dtype=np.float64) * f0
    k_idx = np.arange(k_freqs, dtype=np.float64)[:, np.newaxis]
    n_idx = np.arange(n_t, dtype=np.float64)[np.newaxis, :]
    phase_angles = (2.0 * math.pi / float(n_t)) * (k_idx * n_idx)
    return np.ascontiguousarray(freqs_hz), np.ascontiguousarray(phase_angles)


def build_two_tone_grid(
    f0_hz: float,
    df_hz: float,
    max_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], dict[str, int]]:
    """Build exact 2D quasi-periodic grid for `f1 = f0 - df/2`, `f2 = f0 + df/2`."""
    f0 = float(f0_hz)
    df = float(df_hz)
    order = int(max_order)
    # P0-28: Require 2*f1 - f2 = f0 - 1.5*df > 0 so im3_lo stays strictly positive (no aliasing)
    if f0 <= 0.0 or df <= 0.0 or 1.5 * df >= f0:
        raise ValueError(
            f"Invalid two-tone frequencies (require 0 < df < 2/3 f0 for positive IM3): "
            f"f0_hz={f0}, df_hz={df}"
        )
    if order < 3:
        raise ValueError(f"two-tone max_order must be >= 3 to capture IMD3, got {order}")

    f1 = f0 - 0.5 * df
    f2 = f0 + 0.5 * df
    pairs: list[tuple[int, int, float]] = [(0, 0, 0.0)]
    for k1 in range(-order, order + 1):
        for k2 in range(-order, order + 1):
            if (k1 == 0 and k2 == 0) or abs(k1) + abs(k2) > order:
                continue
            fk = k1 * f1 + k2 * f2
            if fk > 0.0:
                pairs.append((k1, k2, fk))
    pairs.sort(key=lambda item: item[2])

    m_grid = 2 * order + 4
    n_t = m_grid * m_grid
    k_freqs = len(pairs)
    freqs_hz = np.array([p[2] for p in pairs], dtype=np.float64)
    phase_angles = np.zeros((k_freqs, n_t), dtype=np.float64)

    n1 = np.repeat(np.arange(m_grid, dtype=np.float64), m_grid)
    n2 = np.tile(np.arange(m_grid, dtype=np.float64), m_grid)
    scale = 2.0 * math.pi / float(m_grid)
    for idx, (k1, k2, _fk) in enumerate(pairs):
        phase_angles[idx, :] = scale * (k1 * n1 + k2 * n2)

    hk_list = [(p[0], p[1]) for p in pairs]
    idx_map: dict[str, int] = {}
    lookup = {pair: i for i, pair in enumerate(hk_list)}
    for name, key in (
        ("dc", (0, 0)),
        ("bb_df", (-1, 1)),
        ("bb_2df", (-2, 2)),
        ("f1", (1, 0)),
        ("f2", (0, 1)),
        ("im3_lo", (2, -1)),
        ("im3_hi", (-1, 2)),
        ("h2_f1", (2, 0)),
        ("h3_f1", (3, 0)),
    ):
        if key in lookup:
            idx_map[name] = lookup[key]
    return freqs_hz, np.ascontiguousarray(phase_angles), hk_list, idx_map


# ---------------------------------------------------------------------------
# Exact S <-> Y conversions & chain-rule derivative dS/dp -> dY/dp
# ---------------------------------------------------------------------------


def yparam_to_sparam(y_mat: np.ndarray, z0_ohm: float | np.ndarray = 50.0) -> np.ndarray:
    """Convert Y-matrix `(P, P)` or `(K, P, P)` to scattering matrix `S` (`Z0`-normalized)."""
    y = np.asarray(y_mat, dtype=np.complex128)
    if y.ndim == 2:
        p = int(y.shape[0])
        z0 = (
            np.full(p, float(z0_ohm), dtype=np.float64)
            if np.ndim(z0_ohm) == 0
            else np.asarray(z0_ohm, dtype=np.float64)
        )
        sq = np.sqrt(np.maximum(z0, 1.0e-30))
        y_norm = (sq[:, np.newaxis] * y) * sq[np.newaxis, :]
        eye = np.eye(p, dtype=np.complex128)
        ipy = eye + y_norm
        try:
            return np.linalg.solve(ipy.T, (eye - y_norm).T).T
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Singular (I + Z0^{1/2} Y Z0^{1/2}) matrix in Y->S conversion."
            ) from exc
    if y.ndim == 3:
        out = np.empty_like(y)
        for k in range(y.shape[0]):
            out[k] = yparam_to_sparam(y[k], z0_ohm=z0_ohm)
        return out
    raise ValueError(f"Expected 2D or 3D Y-matrix, got shape {y.shape}")


def sparam_to_yparam(s_mat: np.ndarray, z0_ohm: float | np.ndarray = 50.0) -> np.ndarray:
    """Convert S-matrix `(P, P)` or `(K, P, P)` to `Y = Z0^{-1/2}(I-S)(I+S)^{-1}Z0^{-1/2}`."""
    s = np.asarray(s_mat, dtype=np.complex128)
    if s.ndim == 2:
        p = int(s.shape[0])
        z0 = (
            np.full(p, float(z0_ohm), dtype=np.float64)
            if np.ndim(z0_ohm) == 0
            else np.asarray(z0_ohm, dtype=np.float64)
        )
        inv_sq = 1.0 / np.sqrt(z0)
        eye = np.eye(p, dtype=np.complex128)
        ips = eye + s
        # P0-28: Reject singular (I + S) (e.g. ideal short S = -I) with explicit ValueError
        try:
            cond_ips = float(np.linalg.cond(ips))
            if not np.isfinite(cond_ips) or cond_ips > 1.0e14:
                raise ValueError(
                    f"Singular (I + S) matrix in S->Y conversion (cond={cond_ips:.3e})."
                )
            # (I - S) (I + S)^{-1} = solve((I + S)^T, (I - S)^T)^T
            y_norm = np.linalg.solve(ips.T, (eye - s).T).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular (I + S) matrix in S->Y conversion.") from exc
        return (inv_sq[:, np.newaxis] * y_norm) * inv_sq[np.newaxis, :]
    if s.ndim == 3:
        out = np.empty_like(s)
        for k in range(s.shape[0]):
            out[k] = sparam_to_yparam(s[k], z0_ohm=z0_ohm)
        return out
    raise ValueError(f"Expected 2D or 3D S-matrix, got shape {s.shape}")


def dsparam_to_dyparam(
    s_mat: np.ndarray,
    ds_dp: np.ndarray,
    z0_ohm: float | np.ndarray = 50.0,
) -> np.ndarray:
    """Chain-rule derivative `dY/dp = -2 Z0^{-1/2} (I+S)^{-1} (dS/dp) (I+S)^{-1} Z0^{-1/2}`."""
    s = np.asarray(s_mat, dtype=np.complex128)
    ds = np.asarray(ds_dp, dtype=np.complex128)
    if s.shape != ds.shape:
        raise ValueError(f"Shape mismatch: s_mat {s.shape} vs ds_dp {ds.shape}")
    if s.ndim == 2:
        p = int(s.shape[0])
        z0 = (
            np.full(p, float(z0_ohm), dtype=np.float64)
            if np.ndim(z0_ohm) == 0
            else np.asarray(z0_ohm, dtype=np.float64)
        )
        inv_sq = 1.0 / np.sqrt(z0)
        eye = np.eye(p, dtype=np.complex128)
        ips = eye + s
        try:
            cond_ips = float(np.linalg.cond(ips))
            if not np.isfinite(cond_ips) or cond_ips > 1.0e14:
                raise ValueError(
                    f"Singular (I + S) matrix in dS->dY conversion (cond={cond_ips:.3e})."
                )
            inv_ips = np.linalg.inv(ips)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular (I + S) matrix in dS->dY conversion.") from exc
        dy_norm = -2.0 * (inv_ips @ ds @ inv_ips)
        return (inv_sq[:, np.newaxis] * dy_norm) * inv_sq[np.newaxis, :]
    if s.ndim == 3:
        out = np.empty_like(s)
        for k in range(s.shape[0]):
            out[k] = dsparam_to_dyparam(s[k], ds[k], z0_ohm=z0_ohm)
        return out
    raise ValueError(f"Expected 2D or 3D S-matrix, got shape {s.shape}")


# ---------------------------------------------------------------------------
# Linear EM multi-port Schur embedding helpers (exact Y_eq, I_eq, H_L & d/dp)
# ---------------------------------------------------------------------------


def _power_dbm_to_watts(p_dbm: float) -> float:
    return 1.0e-3 * (10.0 ** (float(p_dbm) / 10.0))


def _watts_to_dbm(p_w: float) -> float:
    return 10.0 * math.log10(max(float(p_w), 1.0e-30) * 1.0e3)


def embed_2port_em_for_1port_diode(
    freqs_hz: np.ndarray,
    y_net: np.ndarray,
    *,
    pin_dbm: float,
    drive_bins: Sequence[int] = (1,),
    v_bias_dc: float = 0.25,
    z0_ohm: float = 50.0,
    r_dc_source: float = 50.0,
    r_dc_load: float = 50.0,
    dy_net_dp: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Schur-reduce a 2-port EM network driving a 1-port nonlinear diode + parallel load."""
    k_freqs = int(freqs_hz.size)
    y_n = np.asarray(y_net, dtype=np.complex128)
    if y_n.shape != (k_freqs, 2, 2):
        raise ValueError(f"Expected y_net shape ({k_freqs}, 2, 2), got {y_n.shape}")

    y_s = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_s[0] = 1.0 / float(r_dc_source)
    y_l = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_l[0] = 1.0 / float(r_dc_load)

    i_s = np.zeros(k_freqs, dtype=np.complex128)
    i_s[0] = float(v_bias_dc) / float(r_dc_source)
    p_tone_w = _power_dbm_to_watts(pin_dbm)
    i_rf_amp = math.sqrt(8.0 * p_tone_w / float(z0_ohm))
    for b in drive_bins:
        i_s[int(b)] = i_rf_amp

    y_eq = np.zeros((k_freqs, 1, 1), dtype=np.complex128)
    i_eq = np.zeros((k_freqs, 1), dtype=np.complex128)
    h_load = np.ones(k_freqs, dtype=np.complex128)
    g_load = np.real(y_l).astype(np.float64)

    a00 = y_n[:, 0, 0] + y_s
    t_inv = 1.0 / a00
    y_eq[:, 0, 0] = y_n[:, 1, 1] + y_l - y_n[:, 1, 0] * t_inv * y_n[:, 0, 1]
    i_eq[:, 0] = -y_n[:, 1, 0] * t_inv * i_s

    # When the 2-port EM matching network is DC-blocking (e.g., coupled-line filter with Y(0) == 0),
    # bias the device port at k=0 through a physical RF choke / DC bias tee (open at k >= 1).
    dc_blocked = bool(abs(y_n[0, 1, 0]) < 1.0e-12 and abs(y_n[0, 0, 1]) < 1.0e-12)
    if dc_blocked:
        g_bias_dc = 1.0 / float(r_dc_source)
        y_eq[0, 0, 0] = y_n[0, 1, 1] + y_l[0] + g_bias_dc
        i_eq[0, 0] = float(v_bias_dc) * g_bias_dc

    d_y_eq: dict[str, np.ndarray] = {}
    d_i_eq: dict[str, np.ndarray] = {}
    d_h_load: dict[str, np.ndarray] = {}
    if dy_net_dp:
        for pname, dy in dy_net_dp.items():
            dy_arr = np.asarray(dy, dtype=np.complex128)
            dy_eq_p = np.zeros((k_freqs, 1, 1), dtype=np.complex128)
            di_eq_p = np.zeros((k_freqs, 1), dtype=np.complex128)
            dy_eq_p[:, 0, 0] = (
                dy_arr[:, 1, 1]
                - dy_arr[:, 1, 0] * t_inv * y_n[:, 0, 1]
                + y_n[:, 1, 0] * (t_inv * dy_arr[:, 0, 0] * t_inv) * y_n[:, 0, 1]
                - y_n[:, 1, 0] * t_inv * dy_arr[:, 0, 1]
            )
            di_eq_p[:, 0] = (
                -dy_arr[:, 1, 0] * t_inv * i_s
                + y_n[:, 1, 0] * (t_inv * dy_arr[:, 0, 0] * t_inv) * i_s
            )
            if dc_blocked:
                dy_eq_p[0, 0, 0] = dy_arr[0, 1, 1]
                di_eq_p[0, 0] = 0.0
            d_y_eq[str(pname)] = dy_eq_p
            d_i_eq[str(pname)] = di_eq_p
            d_h_load[str(pname)] = np.zeros(k_freqs, dtype=np.complex128)

    return {
        "y_em": y_eq,
        "i_src": i_eq,
        "h_load": h_load,
        "g_load": g_load,
        "load_port": 0,
        "d_y_em": d_y_eq,
        "d_i_src": d_i_eq,
        "d_h_load": d_h_load,
        "p_in_tone_w": p_tone_w,
        "p_dc_const": 0.0,
        "p_dc_v_coeff": 0.0,
        "dp_dc_const_dp": {},
        "dp_dc_v_coeff_dp": {},
    }


def embed_2port_em_networks_for_hemt(
    freqs_hz: np.ndarray,
    y_in: np.ndarray,
    y_out: np.ndarray,
    *,
    pin_dbm: float,
    drive_bins: Sequence[int] = (1,),
    v_gg_dc: float = -0.30,
    v_dd_dc: float = 5.00,
    z0_ohm: float = 50.0,
    r_gate_bias: float = 50.0,
    r_dc_feed: float = 2.0,
    dy_in_dp: Mapping[str, np.ndarray] | None = None,
    dy_out_dp: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Schur-reduce input & output 2-port EM networks around a 2-port RF HEMT with DC anchor."""
    k_freqs = int(freqs_hz.size)
    yin = np.asarray(y_in, dtype=np.complex128)
    yout = np.asarray(y_out, dtype=np.complex128)
    if yin.shape != (k_freqs, 2, 2) or yout.shape != (k_freqs, 2, 2):
        raise ValueError("y_in and y_out must have shape (k_freqs, 2, 2)")

    # External input terminations (Port 0 of y_in): DC bias Vgg + RF source
    y_s = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_s[0] = 1.0 / float(r_gate_bias)
    i_s = np.zeros(k_freqs, dtype=np.complex128)
    i_s[0] = float(v_gg_dc) / float(r_gate_bias)
    p_tone_w = _power_dbm_to_watts(pin_dbm)
    i_rf_amp = math.sqrt(8.0 * p_tone_w / float(z0_ohm))
    for b in drive_bins:
        i_s[int(b)] = i_rf_amp

    # External output terminations (Port 1 of y_out): DC supply Vdd @ k=0, 50 Ohm load @ k>=1
    g_dc = 1.0 / float(r_dc_feed)
    y_l = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_l[0] = g_dc
    i_l = np.zeros(k_freqs, dtype=np.complex128)
    i_l[0] = float(v_dd_dc) * g_dc

    a_in = yin[:, 0, 0] + y_s
    t_in = 1.0 / a_in
    a_out = yout[:, 1, 1] + y_l
    t_out = 1.0 / a_out

    y_eq = np.zeros((k_freqs, 2, 2), dtype=np.complex128)
    i_eq = np.zeros((k_freqs, 2), dtype=np.complex128)
    y_eq[:, 0, 0] = yin[:, 1, 1] - yin[:, 1, 0] * t_in * yin[:, 0, 1]
    i_eq[:, 0] = -yin[:, 1, 0] * t_in * i_s

    y_eq[:, 1, 1] = yout[:, 0, 0] - yout[:, 0, 1] * t_out * yout[:, 1, 0]
    i_eq[:, 1] = -yout[:, 0, 1] * t_out * i_l

    h_load = -yout[:, 1, 0] * t_out
    g_load = np.real(y_l).astype(np.float64)

    # Physical RF choke / DC bias tee fallback at k=0 when an EM matching network is DC-blocking
    # (e.g., coupled-line filter with Y(0) == 0), while keeping k >= 1 RF coupling untouched.
    in_dc_blocked = bool(abs(yin[0, 1, 0]) < 1.0e-12 and abs(yin[0, 0, 1]) < 1.0e-12)
    out_dc_blocked = bool(abs(yout[0, 1, 0]) < 1.0e-12 and abs(yout[0, 0, 1]) < 1.0e-12)
    if in_dc_blocked:
        g_gate = 1.0 / float(r_gate_bias)
        y_eq[0, 0, 0] = yin[0, 1, 1] + g_gate
        i_eq[0, 0] = float(v_gg_dc) * g_gate

    if out_dc_blocked:
        y_eq[0, 1, 1] = yout[0, 0, 0] + g_dc
        i_eq[0, 1] = float(v_dd_dc) * g_dc
        h_load[0] = 0.0 + 0.0j
        p_dc_const = float(v_dd_dc * v_dd_dc * g_dc)
        p_dc_v_coeff = float(-v_dd_dc * g_dc)
        a0_out = float(g_dc)
        y10_0 = 0.0
    else:
        # Exact DC power drawn from V_dd supply through DC-connected output EM network:
        #   V_L(0) = (G_dc*V_dd - Y_out_10(0)*V_d(0)) / (Y_out_11(0) + G_dc)
        #   P_DC   = V_dd * G_dc * (V_dd - V_L(0)) = p_dc_const + p_dc_v_coeff * V_d(0)
        a0_out = float(np.real(a_out[0]))
        y10_0 = float(np.real(yout[0, 1, 0]))
        p_dc_const = float(v_dd_dc * g_dc * v_dd_dc * (1.0 - g_dc / a0_out))
        p_dc_v_coeff = float(v_dd_dc * g_dc * (y10_0 / a0_out))

    all_pnames: set[str] = set()
    if dy_in_dp:
        all_pnames.update(str(k) for k in dy_in_dp)
    if dy_out_dp:
        all_pnames.update(str(k) for k in dy_out_dp)

    d_y_eq: dict[str, np.ndarray] = {}
    d_i_eq: dict[str, np.ndarray] = {}
    d_h_load: dict[str, np.ndarray] = {}
    dp_dc_const: dict[str, float] = {}
    dp_dc_v_coeff: dict[str, float] = {}

    for pname in sorted(all_pnames):
        dy_eq_p = np.zeros((k_freqs, 2, 2), dtype=np.complex128)
        di_eq_p = np.zeros((k_freqs, 2), dtype=np.complex128)
        dh_l_p = np.zeros(k_freqs, dtype=np.complex128)
        d_const_p = 0.0
        d_coeff_p = 0.0

        if dy_in_dp and pname in dy_in_dp:
            dyi = np.asarray(dy_in_dp[pname], dtype=np.complex128)
            dy_eq_p[:, 0, 0] = (
                dyi[:, 1, 1]
                - dyi[:, 1, 0] * t_in * yin[:, 0, 1]
                + yin[:, 1, 0] * (t_in * dyi[:, 0, 0] * t_in) * yin[:, 0, 1]
                - yin[:, 1, 0] * t_in * dyi[:, 0, 1]
            )
            di_eq_p[:, 0] = (
                -dyi[:, 1, 0] * t_in * i_s
                + yin[:, 1, 0] * (t_in * dyi[:, 0, 0] * t_in) * i_s
            )
            if in_dc_blocked:
                dy_eq_p[0, 0, 0] = dyi[0, 1, 1]
                di_eq_p[0, 0] = 0.0

        if dy_out_dp and pname in dy_out_dp:
            dyo = np.asarray(dy_out_dp[pname], dtype=np.complex128)
            dy_eq_p[:, 1, 1] = (
                dyo[:, 0, 0]
                - dyo[:, 0, 1] * t_out * yout[:, 1, 0]
                + yout[:, 0, 1] * (t_out * dyo[:, 1, 1] * t_out) * yout[:, 1, 0]
                - yout[:, 0, 1] * t_out * dyo[:, 1, 0]
            )
            di_eq_p[:, 1] = (
                -dyo[:, 0, 1] * t_out * i_l
                + yout[:, 0, 1] * (t_out * dyo[:, 1, 1] * t_out) * i_l
            )
            dh_l_p = -dyo[:, 1, 0] * t_out + yout[:, 1, 0] * (t_out * dyo[:, 1, 1] * t_out)
            if out_dc_blocked:
                dy_eq_p[0, 1, 1] = dyo[0, 0, 0]
                di_eq_p[0, 1] = 0.0
                dh_l_p[0] = 0.0 + 0.0j
                d_const_p = 0.0
                d_coeff_p = 0.0
            else:
                da0 = float(np.real(dyo[0, 1, 1]))
                dy10_0 = float(np.real(dyo[0, 1, 0]))
                d_const_p = float(v_dd_dc * g_dc * v_dd_dc * (g_dc * da0 / (a0_out * a0_out)))
                d_coeff_p = float(
                    v_dd_dc * g_dc * (dy10_0 * a0_out - y10_0 * da0) / (a0_out * a0_out)
                )

        d_y_eq[pname] = dy_eq_p
        d_i_eq[pname] = di_eq_p
        d_h_load[pname] = dh_l_p
        dp_dc_const[pname] = d_const_p
        dp_dc_v_coeff[pname] = d_coeff_p

    return {
        "y_em": y_eq,
        "i_src": i_eq,
        "h_load": h_load,
        "g_load": g_load,
        "load_port": 1,
        "d_y_em": d_y_eq,
        "d_i_src": d_i_eq,
        "d_h_load": d_h_load,
        "p_in_tone_w": p_tone_w,
        "p_dc_const": p_dc_const,
        "p_dc_v_coeff": p_dc_v_coeff,
        "dp_dc_const_dp": dp_dc_const,
        "dp_dc_v_coeff_dp": dp_dc_v_coeff,
    }


# ---------------------------------------------------------------------------
# Core Rust HB wrapper + Exact single-factorization transpose adjoint
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class HBResult:
    """Converged multi-port Piecewise Harmonic Balance state and accounting."""

    freqs_hz: np.ndarray
    v_ext: np.ndarray  # complex128 (K, P)
    v_int: np.ndarray  # complex128 (K, P)
    i_nl: np.ndarray  # complex128 (K, P)
    x_vec: np.ndarray  # float64 (N,)
    residual_vec: np.ndarray  # float64 (N,)
    j_hb: np.ndarray  # float64 (N, N)
    j_nl: np.ndarray  # float64 (N, N)
    r_series: np.ndarray  # float64 (P,)
    converged: bool
    residual_norm: float
    rel_residual: float
    newton_iters: int
    anderson_accepts: int
    source_steps_taken: int
    wall_time_ms: float
    continuation_strategy: str
    has_dc_anchor: bool = True
    max_abs_lim_rhs: float = 0.0
    n_internal_nodes: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    layout_adjoint_gradients: dict[str, dict[str, float]] = field(default_factory=dict)


def inspect_osdi_library(lib_path: str | Path) -> dict[str, Any]:
    """Inspect an OSDI v0.3/v0.4 shared library's ABI version, descriptor size, and models."""
    return dict(_helm_core.inspect_osdi_library_rs(str(lib_path)))


def parse_osdi_params_arg(spec: str | Mapping[str, float] | None) -> dict[str, float]:
    """Parse `--osdi-params` from a JSON object string, `k=v,k2=v2` string, or mapping."""
    if spec is None:
        return {}
    if isinstance(spec, Mapping):
        return {str(k): float(v) for k, v in spec.items()}
    text = str(spec).strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError(
                "--osdi-params JSON must be an object mapping parameter names to floats"
            )
        return {str(k): float(v) for k, v in parsed.items()}
    out: dict[str, float] = {}
    for item in text.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --osdi-params token {tok!r}; expected key=value or JSON")
        k, v = tok.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def resolve_osdi_terminal_mapping(
    lib_path: str | Path,
    n_ext_ports: int,
    *,
    model_name: str | None = None,
    port_terminals: Sequence[int] | None = None,
    grounded_terminals: Sequence[int] | None = None,
    self_heating: bool = False,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Resolve deterministic OSDI terminal-to-HB-port and ground assignments."""
    info = inspect_osdi_library(lib_path)
    models = info["models"]
    chosen = models[0]
    if model_name:
        low = str(model_name).lower()
        matches = [m for m in models if str(m["name"]).lower() == low]
        if not matches:
            avail = [m["name"] for m in models]
            raise ValueError(f"OSDI model {model_name!r} not found; available: {avail}")
        chosen = matches[0]

    n_terms = int(chosen["num_terminals"])
    tnames = [str(t).lower() for t in chosen["terminal_names"]]
    thermal_names = {"t", "dt", "temp", "tj"}

    if port_terminals is not None:
        p_list = [int(t) for t in port_terminals]
    elif n_terms == 2:
        p_list = [0] if n_ext_ports == 1 else [0, 1]
    elif n_terms >= 3 and n_ext_ports == 2 and "g" in tnames and "d" in tnames:
        # Common-source RF convention: HB port 0 = gate, HB port 1 = drain
        p_list = [tnames.index("g"), tnames.index("d")]
    elif n_terms >= 4 and n_ext_ports == 3 and "g" in tnames and "d" in tnames:
        # Electro-thermal common-source convention: port 0 = gate, port 1 = drain, port 2 = thermal
        th_idx = chosen.get("thermal_terminal_index")
        if th_idx is None:
            for idx_t, tn in enumerate(tnames):
                if tn in thermal_names:
                    th_idx = idx_t
                    break
        if th_idx is None:
            raise ValueError(
                f"OSDI model {chosen['name']!r} has no recognizable thermal terminal "
                f"(terminals={chosen['terminal_names']}); pass explicit osdi_port_terminals"
            )
        p_list = [tnames.index("g"), tnames.index("d"), int(th_idx)]
    else:
        p_list = list(range(min(n_ext_ports, n_terms)))

    if len(p_list) != n_ext_ports:
        raise ValueError(
            f"OSDI model {chosen['name']!r} has {n_terms} terminals; "
            f"cannot map {n_ext_ports} HB ports"
        )

    if grounded_terminals is not None:
        g_list = [int(t) for t in grounded_terminals]
    else:
        used = set(p_list)
        g_list = []
        for idx in range(n_terms):
            if idx in used:
                continue
            if self_heating and idx < len(tnames) and tnames[idx] in thermal_names:
                continue
            g_list.append(idx)
    return p_list, g_list, chosen


def eval_compact_thermal_admittance(
    freqs_hz: np.ndarray,
    rth_k_per_w: float,
    *,
    cth_j_per_k: float = 1.0e-7,
    foster_stages: Sequence[tuple[float, float]] | None = None,
    topology: str = "foster",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate compact Foster/Cauer thermal network admittance `Y_th(j*omega)` & `dY_th/dR_th`.

    At DC (`omega = 0`), `Y_th(0) = 1 / R_th_total` (`Delta T = R_th * P_diss`).
    At RF harmonics (`omega > 0`), thermal capacitance `C_th` shunts fast thermal ripple
    cleanly to ambient ground (`T_amb`).
    """
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    w = 2.0 * math.pi * f
    rth = float(rth_k_per_w)
    if not math.isfinite(rth) or rth <= 0.0:
        raise ValueError(f"rth_k_per_w must be finite and > 0, got {rth_k_per_w!r}")
    cth = max(float(cth_j_per_k), 0.0)
    topo = str(topology).strip().lower()
    if topo not in ("foster", "cauer"):
        raise ValueError(
            f"Unsupported thermal network topology {topology!r}; use 'foster' or 'cauer'"
        )

    if not foster_stages:
        # Single-pole RC thermal network: Y_th(jw) = 1/R_th + j*w*C_th
        y_th_1 = ((1.0 / rth) + 1j * w * cth).astype(np.complex128)
        dy_drth_1 = np.full(f.size, -1.0 / (rth * rth), dtype=np.complex128)
        return y_th_1, dy_drth_1

    stages = [(float(r_i), max(float(c_i), 0.0)) for r_i, c_i in foster_stages]
    r_sum = sum(r_i for r_i, _ in stages)
    if r_sum <= 0.0:
        raise ValueError("Sum of thermal stage resistances must be > 0")

    if topo == "foster":
        z_th = np.zeros(f.size, dtype=np.complex128)
        dz_drth = np.zeros(f.size, dtype=np.complex128)
        for r_orig, c_i in stages:
            frac = r_orig / r_sum
            r_eff = frac * rth
            denom = 1.0 + 1j * w * r_eff * c_i
            z_th += r_eff / denom
            dz_drth += frac / (denom * denom)
        y_th_f = (1.0 / z_th).astype(np.complex128)
        dy_drth_f = (-dz_drth / (z_th * z_th)).astype(np.complex128)
        return y_th_f, dy_drth_f

    # Cauer continued-fraction ladder: junction -> C_1 || (R_1 + (C_2 || (R_2 + ...))) -> ambient
    def _eval_cauer(r_val: float) -> np.ndarray:
        sc = r_val / r_sum
        y_cur = np.full(f.size, 1.0 / max(stages[-1][0] * sc, 1e-30), dtype=np.complex128)
        y_cur = y_cur + 1j * w * stages[-1][1]
        for r_orig, c_i in reversed(stages[:-1]):
            r_eff = max(r_orig * sc, 1e-30)
            y_cur = (1j * w * c_i) + 1.0 / (r_eff + 1.0 / y_cur)
        return y_cur

    y_th_c = _eval_cauer(rth)
    eps_r = max(1.0e-6 * rth, 1.0e-9)
    dy_drth_c = (_eval_cauer(rth + eps_r) - _eval_cauer(rth - eps_r)) / (2.0 * eps_r)
    return y_th_c, dy_drth_c


def _prepare_osdi_thermal_params(
    meta: Mapping[str, Any],
    params: dict[str, float],
) -> dict[str, float]:
    """Set high internal OSDI rth0 so external Foster/Cauer network cleanly governs `dt`."""
    out = dict(params)
    pnames_low = {str(p).lower(): str(p) for p in meta.get("param_names", ())}
    existing_low = {k.lower() for k in out}
    if "shmod" in pnames_low and "shmod" not in existing_low:
        out[pnames_low["shmod"]] = 1.0
    if "rth0" in pnames_low and "rth0" not in existing_low:
        # Large internal rth0 prevents node-collapse of `dt` while contributing <= 1e-12 S!
        out[pnames_low["rth0"]] = 1.0e12
    if "cth0" in pnames_low and "cth0" not in existing_low:
        out[pnames_low["cth0"]] = 0.0
    return out


def _augment_embed_with_thermal_port(
    embed: Mapping[str, Any],
    freqs_hz: np.ndarray,
    rth_k_per_w: float,
    *,
    t_amb_c: float = 27.0,
    cth_j_per_k: float = 1.0e-7,
    foster_stages: Sequence[tuple[float, float]] | None = None,
    thermal_topology: str = "foster",
) -> dict[str, Any]:
    """Pad a P-port electrical HB embedding with trailing thermal port `P` (`Y_th(j*omega)`)."""
    out = dict(embed)
    y_old = np.asarray(embed["y_em"], dtype=np.complex128)
    i_old = np.asarray(embed["i_src"], dtype=np.complex128)
    k_freqs, n_elec, _ = y_old.shape
    n_new = n_elec + 1
    th_port = n_elec

    y_th, dy_th_drth = eval_compact_thermal_admittance(
        freqs_hz,
        rth_k_per_w,
        cth_j_per_k=cth_j_per_k,
        foster_stages=foster_stages,
        topology=thermal_topology,
    )
    y_new = np.zeros((k_freqs, n_new, n_new), dtype=np.complex128)
    y_new[:, :n_elec, :n_elec] = y_old
    y_new[:, th_port, th_port] = y_th

    i_new = np.zeros((k_freqs, n_new), dtype=np.complex128)
    i_new[:, :n_elec] = i_old

    d_y_new: dict[str, np.ndarray] = {}
    d_i_new: dict[str, np.ndarray] = {}
    d_h_new: dict[str, np.ndarray] = {
        str(k): np.asarray(v, dtype=np.complex128) for k, v in embed.get("d_h_load", {}).items()
    }
    d_g_new: dict[str, np.ndarray] = {
        str(k): np.asarray(v, dtype=np.float64) for k, v in embed.get("d_g_load", {}).items()
    }
    dp_const_new: dict[str, float] = {
        str(k): float(v) for k, v in embed.get("dp_dc_const_dp", {}).items()
    }
    dp_coeff_new: dict[str, float] = {
        str(k): float(v) for k, v in embed.get("dp_dc_v_coeff_dp", {}).items()
    }
    for pname, dym in embed.get("d_y_em", {}).items():
        dy_pad = np.zeros((k_freqs, n_new, n_new), dtype=np.complex128)
        dy_pad[:, :n_elec, :n_elec] = np.asarray(dym, dtype=np.complex128)
        d_y_new[str(pname)] = dy_pad
    for pname, dim in embed.get("d_i_src", {}).items():
        di_pad = np.zeros((k_freqs, n_new), dtype=np.complex128)
        di_pad[:, :n_elec] = np.asarray(dim, dtype=np.complex128)
        d_i_new[str(pname)] = di_pad

    # Register analytical sensitivity w.r.t. thermal resistance `rth_k_per_w`!
    dy_rth = np.zeros((k_freqs, n_new, n_new), dtype=np.complex128)
    dy_rth[:, th_port, th_port] = dy_th_drth
    d_y_new["rth_k_per_w"] = dy_rth
    d_i_new["rth_k_per_w"] = np.zeros((k_freqs, n_new), dtype=np.complex128)
    d_h_new["rth_k_per_w"] = np.zeros(k_freqs, dtype=np.complex128)
    d_g_new["rth_k_per_w"] = np.zeros(k_freqs, dtype=np.float64)
    dp_const_new["rth_k_per_w"] = 0.0
    dp_coeff_new["rth_k_per_w"] = 0.0

    out["y_em"] = y_new
    out["i_src"] = i_new
    out["d_y_em"] = d_y_new
    out["d_i_src"] = d_i_new
    out["d_h_load"] = d_h_new
    out["d_g_load"] = d_g_new
    out["dp_dc_const_dp"] = dp_const_new
    out["dp_dc_v_coeff_dp"] = dp_coeff_new
    out["thermal_port"] = th_port
    out["rth_k_per_w"] = float(rth_k_per_w)
    out["t_amb_c"] = float(t_amb_c)
    out["cth_j_per_k"] = float(cth_j_per_k)
    return out


def load_em_network_from_touchstone(
    snp_path: str | Path,
    freqs_hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Load external Touchstone `.sNp` network and interpolate `S(f)` & `Y(f)` onto `freqs_hz`."""
    from rfauto_helm.config import coerce_bool
    from rfauto_helm.io.neutral_contract import read_touchstone

    sp = read_touchstone(snp_path)
    src_f = np.asarray(sp.freqs_hz, dtype=np.float64)
    if src_f.size > 1 and not bool(np.all(np.diff(src_f) > 0.0)):
        raise ValueError(f"EM Touchstone {snp_path} frequency axis must be strictly ascending")
    src_s = np.asarray(sp.s_matrix, dtype=np.complex128)
    n_ports = int(src_s.shape[1])
    if sp.port_z.size == n_ports:
        port_z_vec = np.asarray(np.real(sp.port_z), dtype=np.float64)
    elif sp.port_z.size > 0:
        port_z_vec = np.full(n_ports, float(np.real(sp.port_z[0])), dtype=np.float64)
    else:
        port_z_vec = np.full(n_ports, 50.0, dtype=np.float64)
    if np.any(~np.isfinite(port_z_vec)) or np.any(port_z_vec <= 0.0):
        raise ValueError(f"EM Touchstone {snp_path} has invalid port_z={port_z_vec.tolist()}")
    z0_ohm = float(port_z_vec[0])
    target_f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    k_freqs = int(target_f.size)
    del coerce_bool

    s_interp = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
    for r in range(n_ports):
        for c in range(n_ports):
            re_v = np.interp(target_f, src_f, src_s[:, r, c].real)
            im_v = np.interp(target_f, src_f, src_s[:, r, c].imag)
            s_interp[:, r, c] = re_v + 1j * im_v

    dc_extrapolated = bool(src_f.size > 0 and src_f[0] > 0.0)
    hf_extrapolated = bool(
        src_f.size > 0 and target_f.size > 0 and float(np.max(target_f)) > float(src_f[-1])
    )
    if hf_extrapolated:
        import warnings as _warnings

        _warnings.warn(
            f"EM Touchstone {snp_path} clamped above {src_f[-1] / 1e9:.4f} GHz "
            f"(requested up to {float(np.max(target_f)) / 1e9:.4f} GHz; hf_extrapolated=True).",
            RuntimeWarning,
            stacklevel=2,
        )
    if k_freqs > 0 and abs(float(target_f[0])) == 0.0:
        # Enforce strictly real passive DC scattering matrix at k=0
        s_interp[0] = np.real(s_interp[0]).astype(np.complex128)

    y_interp = sparam_to_yparam(s_interp, z0_ohm=port_z_vec)
    return y_interp, s_interp, z0_ohm, dc_extrapolated


def solve_piecewise_hb(
    freqs_hz: np.ndarray,
    phase_angles: np.ndarray,
    y_em: np.ndarray,
    i_src: np.ndarray,
    *,
    device_kind: str = "angelov_hemt",
    device_params: Mapping[str, float] | None = None,
    r_series: Sequence[float] | None = None,
    v_init: np.ndarray | None = None,
    tol_rel: float = 1.0e-11,
    max_newton_iters: int = 80,
    use_source_stepping: bool = True,
    use_anderson: bool = True,
    anderson_m: int = 5,
    n_source_steps: int = 0,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
) -> HBResult:
    """Invoke pure-Rust `hb_kernel.solve_piecewise_hb_rs` with mandatory `k=0` DC anchor."""
    f_arr = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
    if f_arr.size < 2 or abs(float(f_arr[0])) > 0.0:
        raise ValueError(
            f"Mandatory k=0 DC anchor required: freqs_hz[0] must be 0.0, got {f_arr[:2]!r}"
        )
    ph = np.ascontiguousarray(phase_angles, dtype=np.float64)
    y_c = np.asarray(y_em, dtype=np.complex128)
    s_c = np.asarray(i_src, dtype=np.complex128)
    n_ports = int(y_c.shape[1])

    osdi_lib_str = str(osdi_lib) if osdi_lib is not None else None
    p_terms: list[int] | None = None
    g_terms: list[int] | None = None
    if osdi_lib_str:
        p_terms, g_terms, _meta = resolve_osdi_terminal_mapping(
            osdi_lib_str,
            n_ports,
            model_name=osdi_model,
            port_terminals=osdi_port_terminals,
            grounded_terminals=osdi_grounded_terminals,
            self_heating=osdi_self_heating,
        )
        base_params: dict[str, float] = {}
    else:
        base_params = (
            dict(DEFAULT_SHOCKLEY_DIODE_PARAMS)
            if device_kind == "shockley_diode"
            else dict(DEFAULT_ANGELOV_HEMT_PARAMS)
        )
    if device_params:
        for k, v in device_params.items():
            base_params[str(k)] = float(v)

    rs_list = [0.0] * n_ports if r_series is None else [float(r) for r in r_series]
    vi_re = None if v_init is None else np.ascontiguousarray(np.real(v_init), dtype=np.float64)
    vi_im = None if v_init is None else np.ascontiguousarray(np.imag(v_init), dtype=np.float64)

    raw = _helm_core.solve_piecewise_hb_rs(
        f_arr,
        ph,
        np.ascontiguousarray(y_c.real, dtype=np.float64),
        np.ascontiguousarray(y_c.imag, dtype=np.float64),
        np.ascontiguousarray(s_c.real, dtype=np.float64),
        np.ascontiguousarray(s_c.imag, dtype=np.float64),
        "osdi" if osdi_lib_str else str(device_kind),
        base_params,
        rs_list,
        vi_re,
        vi_im,
        float(tol_rel),
        int(max_newton_iters),
        bool(use_source_stepping),
        bool(use_anderson),
        int(anderson_m),
        int(n_source_steps),
        osdi_lib_str,
        osdi_model,
        p_terms,
        g_terms,
        float(osdi_temp_k),
    )

    v_ext = np.asarray(raw["v_ext_re"], dtype=np.float64) + 1j * np.asarray(
        raw["v_ext_im"], dtype=np.float64
    )
    v_int = np.asarray(raw["v_int_re"], dtype=np.float64) + 1j * np.asarray(
        raw["v_int_im"], dtype=np.float64
    )
    i_nl = np.asarray(raw["i_nl_re"], dtype=np.float64) + 1j * np.asarray(
        raw["i_nl_im"], dtype=np.float64
    )
    return HBResult(
        freqs_hz=f_arr,
        v_ext=v_ext,
        v_int=v_int,
        i_nl=i_nl,
        x_vec=np.asarray(raw["x_vec"], dtype=np.float64),
        residual_vec=np.asarray(raw["residual_vec"], dtype=np.float64),
        j_hb=np.asarray(raw["j_hb"], dtype=np.float64),
        j_nl=np.asarray(raw["j_nl"], dtype=np.float64),
        r_series=np.asarray(rs_list, dtype=np.float64),
        converged=bool(raw["converged"]),
        residual_norm=float(raw["residual_norm"]),
        rel_residual=float(raw["rel_residual"]),
        newton_iters=int(raw["newton_iters"]),
        anderson_accepts=int(raw["anderson_accepts"]),
        source_steps_taken=int(raw["source_steps_taken"]),
        wall_time_ms=float(raw["wall_time_ms"]),
        continuation_strategy=str(raw["continuation_strategy"]),
        has_dc_anchor=True,
        max_abs_lim_rhs=float(raw.get("max_abs_lim_rhs", 0.0)),
        n_internal_nodes=int(raw.get("n_internal_nodes", 0)),
    )


def eval_hb_residual_and_jacobian(
    freqs_hz: np.ndarray,
    phase_angles: np.ndarray,
    y_em: np.ndarray,
    i_src: np.ndarray,
    x_vec: np.ndarray,
    *,
    device_kind: str = "angelov_hemt",
    device_params: Mapping[str, float] | None = None,
    r_series: Sequence[float] | None = None,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate HB residual & exact analytical Jacobian at arbitrary state `x_vec`."""
    f_arr = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
    ph = np.ascontiguousarray(phase_angles, dtype=np.float64)
    y_c = np.asarray(y_em, dtype=np.complex128)
    s_c = np.asarray(i_src, dtype=np.complex128)
    n_ports = int(y_c.shape[1])
    osdi_lib_str = str(osdi_lib) if osdi_lib is not None else None
    p_terms: list[int] | None = None
    g_terms: list[int] | None = None
    if osdi_lib_str:
        p_terms, g_terms, _meta = resolve_osdi_terminal_mapping(
            osdi_lib_str,
            n_ports,
            model_name=osdi_model,
            port_terminals=osdi_port_terminals,
            grounded_terminals=osdi_grounded_terminals,
            self_heating=osdi_self_heating,
        )
        base_params: dict[str, float] = {}
    else:
        base_params = (
            dict(DEFAULT_SHOCKLEY_DIODE_PARAMS)
            if device_kind == "shockley_diode"
            else dict(DEFAULT_ANGELOV_HEMT_PARAMS)
        )
    if device_params:
        for k, v in device_params.items():
            base_params[str(k)] = float(v)
    rs_list = [0.0] * n_ports if r_series is None else [float(r) for r in r_series]

    raw = _helm_core.eval_hb_residual_and_jacobian_rs(
        f_arr,
        ph,
        np.ascontiguousarray(y_c.real, dtype=np.float64),
        np.ascontiguousarray(y_c.imag, dtype=np.float64),
        np.ascontiguousarray(s_c.real, dtype=np.float64),
        np.ascontiguousarray(s_c.imag, dtype=np.float64),
        "osdi" if osdi_lib_str else str(device_kind),
        base_params,
        rs_list,
        np.ascontiguousarray(x_vec, dtype=np.float64).ravel(),
        osdi_lib_str,
        osdi_model,
        p_terms,
        g_terms,
        float(osdi_temp_k),
    )
    return {
        "residual_vec": np.asarray(raw["residual_vec"], dtype=np.float64),
        "j_hb": np.asarray(raw["j_hb"], dtype=np.float64),
        "j_nl": np.asarray(raw["j_nl"], dtype=np.float64),
    }


def _pack_df_dp_vec(
    v_ext: np.ndarray,
    dy_em: np.ndarray,
    di_src: np.ndarray,
    *,
    n_tot: int | None = None,
) -> np.ndarray:
    """Pack `dF/dp = [dY_EM * V_ext - dI_src ; 0_int]` into real HB state order `(N_tot,)`."""
    k_freqs, n_ports = v_ext.shape
    n_u = 1 + 2 * (k_freqs - 1)
    size = n_ports * n_u if n_tot is None else int(n_tot)
    out = np.zeros(size, dtype=np.float64)
    # k = 0 DC (strictly real)
    dc_vec = np.real(dy_em[0] @ v_ext[0] - di_src[0])
    for p in range(n_ports):
        out[p * n_u] = float(dc_vec[p])
    for k in range(1, k_freqs):
        z = dy_em[k] @ v_ext[k] - di_src[k]
        for p in range(n_ports):
            out[p * n_u + 2 * k - 1] = float(z[p].real)
            out[p * n_u + 2 * k] = float(z[p].imag)
    return out


def _map_dg_dvext_to_dg_dx(
    dg_dvext: np.ndarray,
    j_nl: np.ndarray,
    r_series: np.ndarray,
    k_freqs: int,
) -> np.ndarray:
    """Pull back gradient from `V_ext` to intrinsic `X` via `(I + diag(R_s_full) * J_nl)^T`."""
    if not np.any(r_series != 0.0):
        return dg_dvext
    n_u = 1 + 2 * (k_freqs - 1)
    n_tot = int(dg_dvext.shape[0])
    n_nodes = n_tot // n_u
    rs_full = np.zeros(n_nodes, dtype=np.float64)
    rs_full[: r_series.size] = r_series
    rs_diag = np.repeat(rs_full, n_u)
    return np.asarray(dg_dvext + j_nl.T @ (rs_diag[:, np.newaxis] * dg_dvext), dtype=np.float64)


def _tone_power_and_grad(
    v_ext: np.ndarray,
    h_load: np.ndarray,
    g_load: np.ndarray,
    load_port: int,
    bin_idx: int,
    d_h_load_dp: Mapping[str, np.ndarray],
    d_g_load_dp: Mapping[str, np.ndarray] | None = None,
    *,
    n_tot: int | None = None,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Compute RF load power `0.5 * G_L * |H_L * V_ext|^2`, `dP_k/dV_ext`, and exact `dP_k/dp`.

    Explicitly includes both `d|H_L|^2/dp` and `dG_L/dp` (essential for Load-Pull `grad_{Gamma_L}`).
    """
    k_freqs, n_ports = v_ext.shape
    n_u = 1 + 2 * (k_freqs - 1)
    size = n_ports * n_u if n_tot is None else int(n_tot)
    v_k = complex(v_ext[bin_idx, load_port])
    hl = complex(h_load[bin_idx])
    gl = float(g_load[bin_idx])
    hl_sq = hl.real * hl.real + hl.imag * hl.imag
    v_sq = v_k.real * v_k.real + v_k.imag * v_k.imag
    p_w = 0.5 * gl * hl_sq * v_sq

    dg = np.zeros(size, dtype=np.float64)
    base = load_port * n_u
    dg[base + 2 * bin_idx - 1] = gl * hl_sq * v_k.real
    dg[base + 2 * bin_idx] = gl * hl_sq * v_k.imag

    pnames: set[str] = set(d_h_load_dp.keys())
    if d_g_load_dp:
        pnames.update(d_g_load_dp.keys())
    exp_dp: dict[str, float] = {}
    for pname in pnames:
        acc = 0.0
        if pname in d_h_load_dp:
            dhl = complex(d_h_load_dp[pname][bin_idx])
            acc += gl * v_sq * (hl.real * dhl.real + hl.imag * dhl.imag)
        if d_g_load_dp and pname in d_g_load_dp:
            dgl = float(d_g_load_dp[pname][bin_idx])
            acc += 0.5 * dgl * hl_sq * v_sq
        exp_dp[pname] = acc
    return p_w, dg, exp_dp


def compute_single_tone_metrics_and_adjoint(
    res: HBResult,
    embed: Mapping[str, Any],
    *,
    compute_adjoint: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, float]], np.ndarray | None]:
    """Compute Pout, Gain, PAE, H2/H3 and exact 1-solve transpose layout/load-pull adjoints."""
    k_freqs, n_ports = res.v_ext.shape
    n_u = 1 + 2 * (k_freqs - 1)
    n_tot = int(res.j_hb.shape[0])
    load_port = int(embed["load_port"])
    h_load = np.asarray(embed["h_load"], dtype=np.complex128)
    g_load = np.asarray(embed["g_load"], dtype=np.float64)
    d_h_load: Mapping[str, np.ndarray] = embed.get("d_h_load", {})
    d_g_load: Mapping[str, np.ndarray] = embed.get("d_g_load", {})
    p_in_w = float(embed["p_in_tone_w"])

    p1_w, dg_p1_dv, exp_p1 = _tone_power_and_grad(
        res.v_ext, h_load, g_load, load_port, 1, d_h_load, d_g_load, n_tot=n_tot
    )
    h2_w = (
        _tone_power_and_grad(res.v_ext, h_load, g_load, load_port, 2, {}, None, n_tot=n_tot)[0]
        if k_freqs > 2
        else 0.0
    )
    h3_w = (
        _tone_power_and_grad(res.v_ext, h_load, g_load, load_port, 3, {}, None, n_tot=n_tot)[0]
        if k_freqs > 3
        else 0.0
    )

    p_dc_const = float(embed.get("p_dc_const", 0.0))
    p_dc_v_coeff = float(embed.get("p_dc_v_coeff", 0.0))
    p_dc_w = p_dc_const + p_dc_v_coeff * float(res.v_ext[0, load_port].real)
    dg_pdc_dv = np.zeros(n_tot, dtype=np.float64)
    if p_dc_v_coeff != 0.0:
        dg_pdc_dv[load_port * n_u] = p_dc_v_coeff

    p_in_dbm = _watts_to_dbm(p_in_w)
    p_out_dbm = _watts_to_dbm(p1_w)
    gain_db = p_out_dbm - p_in_dbm
    pae_pct = 100.0 * (p1_w - p_in_w) / p_dc_w if p_dc_w > 1.0e-12 else 0.0

    metrics: dict[str, Any] = {
        "p_in_dbm": p_in_dbm,
        "p_out_dbm": p_out_dbm,
        "p_out_w": p1_w,
        "gain_db": gain_db,
        "p_dc_w": p_dc_w,
        "pae_pct": pae_pct,
        "h2_dbm": _watts_to_dbm(h2_w) if h2_w > 0.0 else -300.0,
        "h3_dbm": _watts_to_dbm(h3_w) if h3_w > 0.0 else -300.0,
        "v_dc_v": [float(res.v_ext[0, p].real) for p in range(n_ports)],
        "i_dc_a": [float(res.i_nl[0, p].real) for p in range(n_ports)],
    }

    th_port_raw = embed.get("thermal_port")
    th_port: int | None = int(th_port_raw) if th_port_raw is not None else None
    dg_tj_dv = np.zeros(n_tot, dtype=np.float64)
    if th_port is not None and 0 <= th_port < n_ports:
        delta_t_k = float(res.v_ext[0, th_port].real)
        t_amb_c = float(embed.get("t_amb_c", 27.0))
        metrics["delta_t_k"] = delta_t_k
        metrics["t_amb_c"] = t_amb_c
        metrics["t_j_c"] = float(t_amb_c + delta_t_k)
        metrics["rth_k_per_w"] = float(embed.get("rth_k_per_w", 0.0))
        metrics["p_diss_th_w"] = float(-res.i_nl[0, th_port].real)
        dg_tj_dv[th_port * n_u] = 1.0

    grads: dict[str, dict[str, float]] = {
        "d_pout_dbm_dp": {},
        "d_gain_db_dp": {},
        "d_pae_dp": {},
    }
    if th_port is not None:
        grads["d_tj_c_dp"] = {}
    lam_p1: np.ndarray | None = None
    d_y_em: Mapping[str, np.ndarray] = embed.get("d_y_em", {})
    d_i_src: Mapping[str, np.ndarray] = embed.get("d_i_src", {})
    if compute_adjoint:
        if abs(res.max_abs_lim_rhs) > 1.0e-15:
            raise RuntimeError(
                f"OSDI limiting residual non-zero ({res.max_abs_lim_rhs:.3e}) at convergence; "
                "refusing to compute inconsistent adjoint."
            )
        cols_list = [dg_p1_dv, dg_pdc_dv]
        if th_port is not None:
            cols_list.append(dg_tj_dv)
        dg_cols_dv = np.column_stack(cols_list)
        dg_cols_dx = _map_dg_dvext_to_dg_dx(dg_cols_dv, res.j_nl, res.r_series, k_freqs)
        # Single faer LU factorization of J_HB^T for ALL single-tone & electro-thermal metrics!
        lam_cols = np.asarray(
            _helm_core.solve_hb_adjoint_rs(
                np.ascontiguousarray(res.j_hb, dtype=np.float64),
                np.ascontiguousarray(dg_cols_dx, dtype=np.float64),
            ),
            dtype=np.float64,
        )
        lam_p1 = lam_cols[:, 0]
        lam_pdc = lam_cols[:, 1]
        lam_tj = lam_cols[:, 2] if th_port is not None else None
        dp_dc_const: Mapping[str, float] = embed.get("dp_dc_const_dp", {})
        dp_dc_coeff: Mapping[str, float] = embed.get("dp_dc_v_coeff_dp", {})

        for pname in sorted(d_y_em):
            df_dp = _pack_df_dp_vec(res.v_ext, d_y_em[pname], d_i_src[pname], n_tot=n_tot)
            # Strictly real dot product (zero .vdot)
            dp1_dp = float(exp_p1.get(pname, 0.0) - np.sum(lam_p1 * df_dp))
            dpdc_exp = float(
                dp_dc_const.get(pname, 0.0)
                + dp_dc_coeff.get(pname, 0.0) * float(res.v_ext[0, load_port].real)
            )
            dpdc_dp = float(dpdc_exp - np.sum(lam_pdc * df_dp))
            dpout_dbm_dp = (10.0 / (LN10 * max(p1_w, 1.0e-30))) * dp1_dp
            grads["d_pout_dbm_dp"][pname] = float(dpout_dbm_dp)
            grads["d_gain_db_dp"][pname] = float(dpout_dbm_dp)
            if p_dc_w > 1.0e-12:
                dpae = (100.0 / p_dc_w) * dp1_dp - (
                    100.0 * (p1_w - p_in_w) / (p_dc_w * p_dc_w)
                ) * dpdc_dp
                grads["d_pae_dp"][pname] = float(dpae)
            else:
                grads["d_pae_dp"][pname] = 0.0
            if lam_tj is not None:
                grads["d_tj_c_dp"][pname] = float(-np.sum(lam_tj * df_dp))
    return metrics, grads, lam_p1


def compute_two_tone_imd3_and_adjoint(
    res: HBResult,
    embed: Mapping[str, Any],
    idx_map: Mapping[str, int],
    *,
    compute_adjoint: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute genuine 2-tone `IMD3_dbc` (`2f1-f2`, `2f2-f1`) and exact 1-solve `dIMD3/dp`."""
    k_freqs, _n_ports = res.v_ext.shape
    n_tot = int(res.j_hb.shape[0])
    load_port = int(embed["load_port"])
    h_load = np.asarray(embed["h_load"], dtype=np.complex128)
    g_load = np.asarray(embed["g_load"], dtype=np.float64)
    d_h_load: Mapping[str, np.ndarray] = embed.get("d_h_load", {})
    d_g_load: Mapping[str, np.ndarray] = embed.get("d_g_load", {})

    pf1, dg_f1, exp_f1 = _tone_power_and_grad(
        res.v_ext, h_load, g_load, load_port, idx_map["f1"], d_h_load, d_g_load, n_tot=n_tot
    )
    pf2, dg_f2, exp_f2 = _tone_power_and_grad(
        res.v_ext, h_load, g_load, load_port, idx_map["f2"], d_h_load, d_g_load, n_tot=n_tot
    )
    pim_lo, dg_lo, exp_lo = _tone_power_and_grad(
        res.v_ext, h_load, g_load, load_port, idx_map["im3_lo"], d_h_load, d_g_load, n_tot=n_tot
    )
    pim_hi, dg_hi, exp_hi = _tone_power_and_grad(
        res.v_ext, h_load, g_load, load_port, idx_map["im3_hi"], d_h_load, d_g_load, n_tot=n_tot
    )

    p_fund = 0.5 * (pf1 + pf2)
    p_im3 = 0.5 * (pim_lo + pim_hi)
    imd3_dbc = 10.0 * math.log10(max(p_im3, 1.0e-30) / max(p_fund, 1.0e-30))
    im3_lo_dbc = 10.0 * math.log10(max(pim_lo, 1.0e-30) / max(pf1, 1.0e-30))
    im3_hi_dbc = 10.0 * math.log10(max(pim_hi, 1.0e-30) / max(pf2, 1.0e-30))
    asym_db = float(im3_hi_dbc - im3_lo_dbc)

    out_m: dict[str, Any] = {
        "imd3_dbc": float(imd3_dbc),
        "im3_lo_dbc": float(im3_lo_dbc),
        "im3_hi_dbc": float(im3_hi_dbc),
        "imd3_asymmetry_db": asym_db,
        "abs_imd3_asymmetry_db": abs(asym_db),
        "memory_asymmetry_flag": bool(abs(asym_db) > 1.0),
        "p_fund_tone_dbm": _watts_to_dbm(p_fund),
        "p_im3_tone_dbm": _watts_to_dbm(p_im3),
    }

    d_imd3_dp: dict[str, float] = {}
    d_y_em: Mapping[str, np.ndarray] = embed.get("d_y_em", {})
    d_i_src: Mapping[str, np.ndarray] = embed.get("d_i_src", {})
    if compute_adjoint and d_y_em:
        if abs(res.max_abs_lim_rhs) > 1.0e-15:
            raise RuntimeError(
                f"OSDI limiting residual non-zero ({res.max_abs_lim_rhs:.3e}) at convergence; "
                "refusing to compute inconsistent IMD3 adjoint."
            )
        dg_fund_dv = 0.5 * (dg_f1 + dg_f2)
        dg_im3_dv = 0.5 * (dg_lo + dg_hi)
        dg_cols_dx = _map_dg_dvext_to_dg_dx(
            np.column_stack([dg_fund_dv, dg_im3_dv]), res.j_nl, res.r_series, k_freqs
        )
        lam_cols = np.asarray(
            _helm_core.solve_hb_adjoint_rs(
                np.ascontiguousarray(res.j_hb, dtype=np.float64),
                np.ascontiguousarray(dg_cols_dx, dtype=np.float64),
            ),
            dtype=np.float64,
        )
        lam_f = lam_cols[:, 0]
        lam_im = lam_cols[:, 1]
        for pname in sorted(d_y_em):
            df_dp = _pack_df_dp_vec(res.v_ext, d_y_em[pname], d_i_src[pname], n_tot=n_tot)
            exp_f = 0.5 * (exp_f1.get(pname, 0.0) + exp_f2.get(pname, 0.0))
            exp_i = 0.5 * (exp_lo.get(pname, 0.0) + exp_hi.get(pname, 0.0))
            dpf_dp = float(exp_f - np.sum(lam_f * df_dp))
            dpim_dp = float(exp_i - np.sum(lam_im * df_dp))
            d_imd3_dp[pname] = float(
                (10.0 / LN10) * (dpim_dp / max(p_im3, 1.0e-30) - dpf_dp / max(p_fund, 1.0e-30))
            )
    return out_m, d_imd3_dp


# ---------------------------------------------------------------------------
# Built-in EM-coupled PrismBoardModel evaluation & P1dB implicit adjoint
# ---------------------------------------------------------------------------


def _eval_prism_y_and_dy(
    model: PrismBoardModel,
    freqs_hz: np.ndarray,
    *,
    vel: np.ndarray | None = None,
    param_name: str = "gap_shift_m",
    max_anchors: int = 8,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Solve `PrismBoardModel` at `freqs_hz` (incl. `k=0` DC) & compute `Y_EM`, `dY_EM/dp`."""
    f_arr = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
    k_freqs = int(f_arr.size)
    if k_freqs < 2 or abs(float(f_arr[0])) > 0.0:
        raise ValueError("freqs_hz must begin with 0.0 Hz DC anchor")

    # Use direct Ruiz solves at the small discrete harmonic set for full machine precision (<1e-12)
    # and exact buffer-ring adjoint consistency (while DC k=0 uses direct model.dc_s_matrix()).
    s_mats = np.zeros((k_freqs, model.n_ports, model.n_ports), dtype=np.complex128)
    s_mats[0] = model.dc_s_matrix()

    ds_mats = (
        np.zeros((k_freqs, model.n_ports, model.n_ports), dtype=np.complex128)
        if vel is not None
        else None
    )
    for k in range(1, k_freqs):
        fk = float(f_arr[k])
        sol = model.solve_direct_ruiz(fk, precision="c64_direct")
        s_mats[k] = sol["s"]
        if vel is not None and ds_mats is not None:
            grad = model.compute_buffer_ring_gradient(fk, sol["x"], vel, fd_step=1.0e-7)
            ds_mats[k] = grad["dS_dp"]

    y_mats = sparam_to_yparam(s_mats, z0_ohm=model.z0_ohms)
    dy_map: dict[str, np.ndarray] = {}
    if ds_mats is not None:
        dy_map[param_name] = dsparam_to_dyparam(s_mats, ds_mats, z0_ohm=model.z0_ohms)
    return y_mats, dy_map, s_mats


def _pack_rf_source_vec(i_src: np.ndarray, *, n_tot: int | None = None) -> np.ndarray:
    """Pack ONLY the RF (`k >= 1`) part of `i_src` into real HB state order (DC & int = 0)."""
    k_freqs, n_ports = i_src.shape
    n_u = 1 + 2 * (k_freqs - 1)
    size = n_ports * n_u if n_tot is None else int(n_tot)
    out = np.zeros(size, dtype=np.float64)
    for k in range(1, k_freqs):
        for p in range(n_ports):
            out[p * n_u + 2 * k - 1] = float(i_src[k, p].real)
            out[p * n_u + 2 * k] = float(i_src[k, p].imag)
    return out


def compute_pin_sweep_and_p1db(
    freqs_hz: np.ndarray,
    phase_angles: np.ndarray,
    embed_at_pin_fn: Any,
    *,
    device_kind: str,
    device_params: Mapping[str, float],
    r_series: Sequence[float],
    pin_sweep_dbm: Sequence[float],
    compute_adjoint: bool = False,
    tol_rel: float = 1.0e-11,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
) -> dict[str, Any]:
    """Sweep `Pin` with warm starts, locate exact `P1dB` via Brent root, & compute `dP1dB/dp`."""
    osdi_kw: dict[str, Any] = {
        "osdi_lib": osdi_lib,
        "osdi_model": osdi_model,
        "osdi_port_terminals": osdi_port_terminals,
        "osdi_grounded_terminals": osdi_grounded_terminals,
        "osdi_temp_k": osdi_temp_k,
        "osdi_self_heating": osdi_self_heating,
    }
    # 1. Small-signal reference gain G0 at Pin_small = -35 dBm
    p_small = -35.0
    emb0 = embed_at_pin_fn(p_small)
    res0 = solve_piecewise_hb(
        freqs_hz,
        phase_angles,
        emb0["y_em"],
        emb0["i_src"],
        device_kind=device_kind,
        device_params=device_params,
        r_series=r_series,
        tol_rel=tol_rel,
        **osdi_kw,
    )
    m0, g0_grads, _ = compute_single_tone_metrics_and_adjoint(
        res0, emb0, compute_adjoint=compute_adjoint
    )
    g0_db = float(m0["gain_db"])

    # 2. Power sweep with warm starts
    sweep_rows: list[dict[str, float]] = []
    v_warm: np.ndarray | None = res0.v_int
    bracket: tuple[float, float] | None = None
    prev_pin: float | None = p_small
    prev_phi: float | None = 1.0

    for pin in [float(p) for p in pin_sweep_dbm]:
        emb = embed_at_pin_fn(pin)
        res = solve_piecewise_hb(
            freqs_hz,
            phase_angles,
            emb["y_em"],
            emb["i_src"],
            device_kind=device_kind,
            device_params=device_params,
            r_series=r_series,
            v_init=v_warm,
            tol_rel=tol_rel,
            **osdi_kw,
        )
        v_warm = res.v_int
        mm, _, _ = compute_single_tone_metrics_and_adjoint(res, emb, compute_adjoint=False)
        phi = float(mm["gain_db"]) - (g0_db - 1.0)
        sweep_rows.append(
            {
                "p_in_dbm": pin,
                "p_out_dbm": float(mm["p_out_dbm"]),
                "gain_db": float(mm["gain_db"]),
                "pae_pct": float(mm["pae_pct"]),
                "compression_db": float(g0_db - mm["gain_db"]),
                "rel_residual": float(res.rel_residual),
            }
        )
        if (
            bracket is None
            and prev_pin is not None
            and prev_phi is not None
            and prev_phi > 0.0
            and phi <= 0.0
        ):
            bracket = (prev_pin, pin)
        prev_pin = pin
        prev_phi = phi

    p_in_1db: float | None = None
    p_out_1db: float | None = None
    d_pin_1db_dp: dict[str, float] = {}
    d_pout_1db_dp: dict[str, float] = {}

    if bracket is not None:
        v_cache: list[np.ndarray | None] = [res0.v_int]

        def _phi_eval(p_val: float) -> float:
            emb_b = embed_at_pin_fn(float(p_val))
            res_b = solve_piecewise_hb(
                freqs_hz,
                phase_angles,
                emb_b["y_em"],
                emb_b["i_src"],
                device_kind=device_kind,
                device_params=device_params,
                r_series=r_series,
                v_init=v_cache[0],
                tol_rel=min(tol_rel, 1.0e-12),
                **osdi_kw,
            )
            v_cache[0] = res_b.v_int
            mb, _, _ = compute_single_tone_metrics_and_adjoint(res_b, emb_b, compute_adjoint=False)
            return float(mb["gain_db"]) - (g0_db - 1.0)

        p_star = float(brentq(_phi_eval, bracket[0], bracket[1], xtol=1.0e-10, rtol=1.0e-11))
        p_in_1db = p_star
        p_out_1db = p_star + g0_db - 1.0

        if compute_adjoint:
            emb_star = embed_at_pin_fn(p_star)
            res_star = solve_piecewise_hb(
                freqs_hz,
                phase_angles,
                emb_star["y_em"],
                emb_star["i_src"],
                device_kind=device_kind,
                device_params=device_params,
                r_series=r_series,
                v_init=v_cache[0],
                tol_rel=min(tol_rel, 1.0e-12),
                **osdi_kw,
            )
            m_star, g_star, lam_p1 = compute_single_tone_metrics_and_adjoint(
                res_star, emb_star, compute_adjoint=True
            )
            assert lam_p1 is not None
            p1_w_star = float(m_star["p_out_w"])
            i_rf_vec = _pack_rf_source_vec(emb_star["i_src"], n_tot=int(res_star.j_hb.shape[0]))
            # Exact analytic dG/dPin = (lam_p1^T * I_src_rf) / (2 * P_out) - 1.0
            dg_dpin = float(np.sum(lam_p1 * i_rf_vec)) / (2.0 * max(p1_w_star, 1.0e-30)) - 1.0
            for pname, dg_dp_star in g_star["d_gain_db_dp"].items():
                dg0_dp = float(g0_grads["d_gain_db_dp"].get(pname, 0.0))
                if abs(dg_dpin) > 1.0e-15:
                    dpin = -(float(dg_dp_star) - dg0_dp) / dg_dpin
                    d_pin_1db_dp[pname] = float(dpin)
                    d_pout_1db_dp[pname] = float(dpin + dg0_dp)

    return {
        "small_signal_gain_db": g0_db,
        "p_in_1db_dbm": p_in_1db,
        "p_out_1db_dbm": p_out_1db,
        "d_pin_1db_dp": d_pin_1db_dp,
        "d_pout_1db_dp": d_pout_1db_dp,
        "sweep": sweep_rows,
    }


def parse_pin_sweep_arg(spec: str | Sequence[float] | None) -> list[float] | None:
    """Parse `--pin-sweep` string `'start:stop:step'` or comma-separated list."""
    if spec is None:
        return None
    if not isinstance(spec, str):
        return [float(x) for x in spec]
    text = spec.strip()
    if not text:
        return None
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            start, stop, step = parts[0], parts[1], 2.0
        elif len(parts) == 3:
            start, stop, step = parts
        else:
            raise ValueError(f"Invalid --pin-sweep range {spec!r}; use start:stop:step")
        if step <= 0.0 or stop < start:
            raise ValueError(f"Invalid --pin-sweep range {spec!r}")
        vals: list[float] = []
        cur = start
        while cur <= stop + 1.0e-9:
            vals.append(round(cur, 6))
            cur += step
        return vals
    return [float(p.strip()) for p in text.split(",") if p.strip()]


# ---------------------------------------------------------------------------
# High-level runner for built-in PrismBoardModel cases & generic JSON specs
# ---------------------------------------------------------------------------


def build_hb_receipt(run_out: Mapping[str, Any]) -> dict[str, Any]:
    """Format a `CONTRACT_MATRIX.md §34.1` compliant `hb_receipt.json` payload."""
    m = run_out["metrics"]
    adj = run_out.get("layout_adjoint_gradients") or {}
    receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "source_method": "piecewise_harmonic_balance_mna",
        "case": str(run_out.get("case", "custom_spec")),
        "device_kind": str(run_out["device_kind"]),
        "f0_hz": float(run_out["f0_hz"]),
        "n_harmonics": int(run_out["n_harmonics"]),
        "has_dc_anchor": True,
        "converged": bool(run_out["converged"]),
        "residual_norm": float(run_out["residual_norm"]),
        "rel_residual": float(run_out["rel_residual"]),
        "newton_iters": int(run_out["newton_iters"]),
        "anderson_accepts": int(run_out["anderson_accepts"]),
        "source_steps_taken": int(run_out["source_steps_taken"]),
        "wall_time_ms": float(run_out["wall_time_ms"]),
        "continuation_strategy": str(run_out["continuation_strategy"]),
        "metrics": {
            "p_in_dbm": float(m["p_in_dbm"]),
            "p_out_dbm": float(m["p_out_dbm"]),
            "gain_db": float(m["gain_db"]),
            "pae_pct": float(m["pae_pct"]),
            "p_dc_w": float(m["p_dc_w"]),
            "h2_dbm": float(m["h2_dbm"]),
            "h3_dbm": float(m["h3_dbm"]),
            "p1db_dbm": m.get("p1db_dbm"),
            "p_in_1db_dbm": m.get("p_in_1db_dbm"),
            "imd3_dbc": m.get("imd3_dbc"),
            **(
                {
                    "im3_lo_dbc": float(m["im3_lo_dbc"]),
                    "im3_hi_dbc": float(m["im3_hi_dbc"]),
                    "imd3_asymmetry_db": float(m["imd3_asymmetry_db"]),
                    "memory_asymmetry_flag": bool(m["memory_asymmetry_flag"]),
                }
                if m.get("imd3_asymmetry_db") is not None
                else {}
            ),
            **(
                {
                    "t_j_c": float(m["t_j_c"]),
                    "delta_t_k": float(m["delta_t_k"]),
                    "rth_k_per_w": float(m["rth_k_per_w"]),
                    "t_amb_c": float(m["t_amb_c"]),
                }
                if m.get("t_j_c") is not None
                else {}
            ),
        },
        "layout_adjoint_gradients": {
            "d_pae_dp": dict(adj.get("d_pae_dp", {})),
            "d_pout_dbm_dp": dict(adj.get("d_pout_dbm_dp", {})),
            "d_p1db_dp": dict(adj.get("d_p1db_dp", {})),
            "d_imd3_dp": dict(adj.get("d_imd3_dp", {})),
            **(
                {"d_tj_c_dp": dict(adj["d_tj_c_dp"])}
                if isinstance(adj.get("d_tj_c_dp"), Mapping) and adj["d_tj_c_dp"]
                else {}
            ),
        },
        "derived": True,
        "is_health_verdict": False,
    }
    return receipt


def _run_custom_spec(
    spec: Mapping[str, Any],
    *,
    f0_hz_override: float | None = None,
    n_harmonics_override: int | None = None,
    pin_dbm_override: float | None = None,
    pin_sweep: Sequence[float] | None = None,
    two_tone_df_hz: float | None = None,
    z_bb_ohm: float | None = None,
    compute_adjoint: bool = False,
    tol_rel: float = 1.0e-11,
    use_source_stepping: bool = True,
    use_anderson: bool = True,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_params: Mapping[str, float] | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
) -> dict[str, Any]:
    """Run Piecewise HB from an explicit JSON/dict spec (ideal for external blind checks)."""
    eff_osdi_lib = osdi_lib if osdi_lib is not None else spec.get("osdi_lib")
    eff_osdi_model = osdi_model if osdi_model is not None else spec.get("osdi_model")
    eff_p_terms = (
        osdi_port_terminals if osdi_port_terminals is not None else spec.get("osdi_port_terminals")
    )
    eff_g_terms = (
        osdi_grounded_terminals
        if osdi_grounded_terminals is not None
        else spec.get("osdi_grounded_terminals")
    )
    eff_temp_k = float(spec.get("osdi_temp_k", osdi_temp_k))
    from rfauto_helm.config import coerce_bool

    eff_sh = coerce_bool(
        spec.get("osdi_self_heating", osdi_self_heating), field="osdi_self_heating"
    )
    device_kind = "osdi" if eff_osdi_lib else str(spec.get("device_kind", "angelov_hemt"))
    device_params = dict(spec.get("device_params") or {})
    if osdi_params:
        device_params.update({str(k): float(v) for k, v in osdi_params.items()})
    f0_hz = float(
        f0_hz_override
        if f0_hz_override is not None
        else spec.get("f0_hz", float(spec.get("f0_ghz", 3.5)) * 1.0e9)
    )
    n_harm = int(
        n_harmonics_override if n_harmonics_override is not None else spec.get("n_harmonics", 5)
    )
    pin_dbm = float(
        pin_dbm_override if pin_dbm_override is not None else spec.get("pin_dbm", 10.0)
    )
    z0_ohm = float(spec.get("z0_ohm", 50.0))

    freqs_hz, phase_angles = build_single_tone_grid(f0_hz, n_harm)
    k_freqs = int(freqs_hz.size)
    s_em_nom: np.ndarray | None = None

    if "y_em_re" in spec:
        y_re = np.asarray(spec["y_em_re"], dtype=np.float64)
        y_im = np.asarray(spec.get("y_em_im", np.zeros_like(y_re)), dtype=np.float64)
        y_em = y_re + 1j * y_im
        try:
            s_cand = yparam_to_sparam(y_em, z0_ohm=z0_ohm)
            s_em_nom = s_cand if bool(np.all(np.isfinite(s_cand))) else None
        except (np.linalg.LinAlgError, ValueError):
            s_em_nom = None
    elif "s_em_re" in spec:
        s_re = np.asarray(spec["s_em_re"], dtype=np.float64)
        s_im = np.asarray(spec.get("s_em_im", np.zeros_like(s_re)), dtype=np.float64)
        s_em_nom = s_re + 1j * s_im
        y_em = sparam_to_yparam(s_em_nom, z0_ohm=z0_ohm)
    else:
        raise ValueError("Custom HB spec must provide 'y_em_re' or 's_em_re' of shape (K, P, P)")

    if y_em.ndim != 3 or y_em.shape[0] != k_freqs or y_em.shape[1] != y_em.shape[2]:
        raise ValueError(f"Expected y_em shape ({k_freqs}, P, P), got {y_em.shape}")
    n_ports = int(y_em.shape[1])
    r_series = [float(x) for x in spec.get("r_series", [0.0] * n_ports)]

    osdi_kw: dict[str, Any] = {
        "osdi_lib": eff_osdi_lib,
        "osdi_model": eff_osdi_model,
        "osdi_port_terminals": eff_p_terms,
        "osdi_grounded_terminals": eff_g_terms,
        "osdi_temp_k": eff_temp_k,
        "osdi_self_heating": eff_sh,
    }
    resolved_dev_kind = device_kind
    if eff_osdi_lib:
        _pt, _gt, meta = resolve_osdi_terminal_mapping(
            eff_osdi_lib,
            n_ports,
            model_name=eff_osdi_model,
            port_terminals=eff_p_terms,
            grounded_terminals=eff_g_terms,
            self_heating=eff_sh,
        )
        resolved_dev_kind = f"osdi:{meta['name']}"

    def _build_direct_embed(p_dbm: float) -> dict[str, Any]:
        p_w = _power_dbm_to_watts(p_dbm)
        has_custom_i_src = "i_src_re" in spec
        if has_custom_i_src:
            sr = np.asarray(spec["i_src_re"], dtype=np.float64)
            si = np.asarray(spec.get("i_src_im", np.zeros_like(sr)), dtype=np.float64)
            i_src = (sr + 1j * si).astype(np.complex128, copy=True)
            if i_src.shape != (k_freqs, n_ports):
                raise ValueError(
                    f"Expected i_src shape ({k_freqs}, {n_ports}), got {i_src.shape}"
                )
            if k_freqs > 1 and p_dbm != pin_dbm:
                amp_scale = 10.0 ** ((float(p_dbm) - float(pin_dbm)) / 20.0)
                i_src[1:, :] *= amp_scale
        else:
            i_src = np.zeros((k_freqs, n_ports), dtype=np.complex128)
            if n_ports == 1:
                v_bias = float(spec.get("v_bias_dc", 0.25))
                i_src[0, 0] = v_bias * float(y_em[0, 0, 0].real)
                i_src[1, 0] = math.sqrt(8.0 * p_w / z0_ohm)
            else:
                v_gg = float(spec.get("v_gg_dc", -0.30))
                v_dd = float(spec.get("v_dd_dc", 5.00))
                i_src[0, 0] = v_gg * float(y_em[0, 0, 0].real)
                i_src[0, 1] = v_dd * float(y_em[0, 1, 1].real)
                i_src[1, 0] = math.sqrt(8.0 * p_w / z0_ohm)

        h_l = (
            np.asarray(spec["h_load_re"], dtype=np.float64)
            + 1j * np.asarray(spec.get("h_load_im", np.zeros(k_freqs)), dtype=np.float64)
            if "h_load_re" in spec
            else np.ones(k_freqs, dtype=np.complex128)
        )
        g_l = (
            np.asarray(spec["g_load_s"], dtype=np.float64)
            if "g_load_s" in spec
            else np.full(k_freqs, 1.0 / z0_ohm, dtype=np.float64)
        )
        load_port = int(spec.get("load_port", n_ports - 1))
        has_drain_supply = n_ports >= 2 and float(y_em[0, 1, 1].real) > 1.0e-12
        g_dc_eff = float(y_em[0, 1, 1].real) if has_drain_supply else 0.0
        v_dd_eff = (
            float(i_src[0, 1].real) / g_dc_eff
            if has_drain_supply
            else float(spec.get("v_dd_dc", 5.0))
        )
        if has_drain_supply:
            p_dc_const = v_dd_eff * float(i_src[0, 1].real)
            p_dc_v_coeff = -v_dd_eff * g_dc_eff
        else:
            p_dc_const = 0.0
            p_dc_v_coeff = 0.0

        d_y_map: dict[str, np.ndarray] = {}
        d_i_map: dict[str, np.ndarray] = {}
        d_h_map: dict[str, np.ndarray] = {}
        d_g_map: dict[str, np.ndarray] = {}
        dp_dc_const_map: dict[str, float] = {}
        dp_dc_v_coeff_map: dict[str, float] = {}
        raw_di = spec.get("d_i_src_dp")
        custom_di_spec: Mapping[str, Any] = raw_di if isinstance(raw_di, Mapping) else {}
        raw_dh = spec.get("d_h_load_dp")
        custom_dh_spec: Mapping[str, Any] = raw_dh if isinstance(raw_dh, Mapping) else {}
        raw_dg = spec.get("d_g_load_dp")
        custom_dg_spec: Mapping[str, Any] = raw_dg if isinstance(raw_dg, Mapping) else {}
        if "d_y_em_dp" in spec and isinstance(spec["d_y_em_dp"], Mapping):
            for pname_raw, entry in spec["d_y_em_dp"].items():
                pname = str(pname_raw)
                dyr = np.asarray(entry["re"], dtype=np.float64)
                dyi = np.asarray(entry.get("im", np.zeros_like(dyr)), dtype=np.float64)
                dy_mat = dyr + 1j * dyi
                d_y_map[pname] = dy_mat
                if pname in custom_di_spec:
                    dir_e = custom_di_spec[pname]
                    di_r = np.asarray(dir_e["re"], dtype=np.float64)
                    di_i = np.asarray(dir_e.get("im", np.zeros_like(di_r)), dtype=np.float64)
                    di_mat = (di_r + 1j * di_i).astype(np.complex128, copy=True)
                    if k_freqs > 1 and p_dbm != pin_dbm:
                        di_mat[1:, :] *= 10.0 ** ((float(p_dbm) - float(pin_dbm)) / 20.0)
                else:
                    di_mat = np.zeros((k_freqs, n_ports), dtype=np.complex128)
                    if not has_custom_i_src:
                        if n_ports == 1:
                            v_bias = float(spec.get("v_bias_dc", 0.25))
                            di_mat[0, 0] = v_bias * float(dy_mat[0, 0, 0].real)
                        else:
                            v_gg = float(spec.get("v_gg_dc", -0.30))
                            v_dd = float(spec.get("v_dd_dc", 5.00))
                            di_mat[0, 0] = v_gg * float(dy_mat[0, 0, 0].real)
                            if n_ports >= 2:
                                di_mat[0, 1] = v_dd * float(dy_mat[0, 1, 1].real)
                d_i_map[pname] = di_mat

                if pname in custom_dh_spec:
                    dhe = custom_dh_spec[pname]
                    dh_r = np.asarray(dhe["re"], dtype=np.float64)
                    dh_i = np.asarray(dhe.get("im", np.zeros_like(dh_r)), dtype=np.float64)
                    d_h_map[pname] = dh_r + 1j * dh_i
                else:
                    d_h_map[pname] = np.zeros(k_freqs, dtype=np.complex128)

                if pname in custom_dg_spec:
                    d_g_map[pname] = np.asarray(custom_dg_spec[pname], dtype=np.float64)
                else:
                    d_g_map[pname] = np.zeros(k_freqs, dtype=np.float64)

                if has_drain_supply:
                    dg_dc = float(dy_mat[0, 1, 1].real)
                    di_dc = float(di_mat[0, 1].real)
                    dp_dc_const_map[pname] = (
                        2.0 * v_dd_eff * di_dc - (v_dd_eff * v_dd_eff) * dg_dc
                    )
                    dp_dc_v_coeff_map[pname] = -di_dc

        return {
            "y_em": y_em,
            "i_src": i_src,
            "h_load": h_l,
            "g_load": g_l,
            "load_port": load_port,
            "d_y_em": d_y_map,
            "d_i_src": d_i_map,
            "d_h_load": d_h_map,
            "d_g_load": d_g_map,
            "p_in_tone_w": p_w,
            "p_dc_const": p_dc_const,
            "p_dc_v_coeff": p_dc_v_coeff,
            "dp_dc_const_dp": dp_dc_const_map,
            "dp_dc_v_coeff_dp": dp_dc_v_coeff_map,
        }

    emb = _build_direct_embed(pin_dbm)
    custom_devices = spec.get("devices")
    if custom_devices:
        raw_m = solve_multi_device_hb(
            freqs_hz,
            phase_angles,
            emb["y_em"],
            emb["i_src"],
            custom_devices,
            r_series=r_series,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
        )
        res = HBResult(
            freqs_hz=freqs_hz,
            v_ext=raw_m["v_ext"],
            v_int=raw_m["v_int"],
            i_nl=raw_m["i_nl"],
            x_vec=np.asarray(raw_m["x_vec"], dtype=np.float64),
            residual_vec=np.asarray(raw_m["residual_vec"], dtype=np.float64),
            j_hb=np.asarray(raw_m["j_hb"], dtype=np.float64),
            j_nl=np.asarray(raw_m["j_nl"], dtype=np.float64),
            r_series=np.asarray(r_series, dtype=np.float64),
            converged=bool(raw_m["converged"]),
            residual_norm=float(raw_m["residual_norm"]),
            rel_residual=float(raw_m["rel_residual"]),
            newton_iters=int(raw_m["newton_iters"]),
            anderson_accepts=int(raw_m["anderson_accepts"]),
            source_steps_taken=int(raw_m["source_steps_taken"]),
            wall_time_ms=float(raw_m["wall_time_ms"]),
            continuation_strategy=str(raw_m["continuation_strategy"]),
            has_dc_anchor=True,
            max_abs_lim_rhs=float(raw_m.get("max_abs_lim_rhs", 0.0)),
            n_internal_nodes=int(raw_m.get("n_internal_nodes", 0)),
        )
        resolved_dev_kind = "multi_device"
    else:
        res = solve_piecewise_hb(
            freqs_hz,
            phase_angles,
            emb["y_em"],
            emb["i_src"],
            device_kind=device_kind,
            device_params=device_params,
            r_series=r_series,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            **osdi_kw,
        )
    metrics, grads, _ = compute_single_tone_metrics_and_adjoint(
        res, emb, compute_adjoint=compute_adjoint
    )
    pin_sweep_out: dict[str, Any] | None = None
    if pin_sweep:
        pin_sweep_out = compute_pin_sweep_and_p1db(
            freqs_hz,
            phase_angles,
            _build_direct_embed,
            device_kind=device_kind,
            device_params=device_params,
            r_series=r_series,
            pin_sweep_dbm=pin_sweep,
            compute_adjoint=compute_adjoint,
            tol_rel=tol_rel,
            **osdi_kw,
        )
        metrics["p1db_dbm"] = pin_sweep_out["p_out_1db_dbm"]
        metrics["p_in_1db_dbm"] = pin_sweep_out["p_in_1db_dbm"]
        grads["d_p1db_dp"] = pin_sweep_out["d_pout_1db_dp"]
    else:
        metrics["p1db_dbm"] = None
        metrics["p_in_1db_dbm"] = None
        grads["d_p1db_dp"] = {}

    eff_z_bb = (
        float(z_bb_ohm)
        if z_bb_ohm is not None
        else (float(spec["z_bb_ohm"]) if spec.get("z_bb_ohm") is not None else None)
    )
    if eff_z_bb is not None and (not math.isfinite(eff_z_bb) or eff_z_bb <= 0.0):
        raise ValueError(f"z_bb_ohm must be finite and > 0, got {eff_z_bb}")

    metrics["imd3_dbc"] = None
    grads["d_imd3_dp"] = {}
    two_tone_out: dict[str, Any] | None = None

    if two_tone_df_hz is not None and two_tone_df_hz > 0.0:
        f2, ph2, _pairs, imap = build_two_tone_grid(f0_hz, float(two_tone_df_hz), max_order=3)
        k2 = int(f2.size)
        y2 = np.zeros((k2, n_ports, n_ports), dtype=np.complex128)
        for i, fk in enumerate(f2):
            nearest = int(np.argmin(np.abs(freqs_hz - fk)))
            y2[i] = y_em[nearest]
        g_load_2 = np.full(k2, 1.0 / z0_ohm, dtype=np.float64)
        lp_bb = int(emb["load_port"])
        if eff_z_bb is not None and "bb_df" in imap:
            b_bb = imap["bb_df"]
            y2[b_bb, lp_bb, lp_bb] = complex(1.0 / eff_z_bb, 0.0)
            g_load_2[b_bb] = 1.0 / eff_z_bb
        s2 = np.zeros((k2, n_ports), dtype=np.complex128)
        s2[0] = emb["i_src"][0]
        p_tone_2 = _power_dbm_to_watts(pin_dbm)
        s2[imap["f1"], 0] = math.sqrt(8.0 * p_tone_2 / z0_ohm)
        s2[imap["f2"], 0] = math.sqrt(8.0 * p_tone_2 / z0_ohm)
        emb2 = {
            "y_em": y2,
            "i_src": s2,
            "h_load": np.ones(k2, dtype=np.complex128),
            "g_load": g_load_2,
            "load_port": lp_bb,
            "d_y_em": {},
            "d_i_src": {},
            "d_h_load": {},
            "d_g_load": {},
        }
        res2 = solve_piecewise_hb(
            f2,
            ph2,
            y2,
            s2,
            device_kind=device_kind,
            device_params=device_params,
            r_series=r_series,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            **osdi_kw,
        )
        m2, _g2 = compute_two_tone_imd3_and_adjoint(res2, emb2, imap, compute_adjoint=False)
        metrics["imd3_dbc"] = m2["imd3_dbc"]
        metrics["im3_lo_dbc"] = m2["im3_lo_dbc"]
        metrics["im3_hi_dbc"] = m2["im3_hi_dbc"]
        metrics["imd3_asymmetry_db"] = m2["imd3_asymmetry_db"]
        metrics["memory_asymmetry_flag"] = m2["memory_asymmetry_flag"]
        two_tone_out = {
            "metrics": m2,
            "z_bb_ohm": eff_z_bb,
            "converged": res2.converged,
            "rel_residual": res2.rel_residual,
            "newton_iters": res2.newton_iters,
            "wall_time_ms": res2.wall_time_ms,
        }

    out: dict[str, Any] = {
        "case": str(spec.get("name", "custom_spec")),
        "device_kind": resolved_dev_kind,
        "device_params": dict(device_params),
        "osdi_lib": str(eff_osdi_lib) if eff_osdi_lib else None,
        "osdi_model": str(eff_osdi_model) if eff_osdi_model else None,
        "osdi_port_terminals": list(eff_p_terms) if eff_p_terms is not None else None,
        "osdi_grounded_terminals": list(eff_g_terms) if eff_g_terms is not None else None,
        "osdi_temp_k": float(eff_temp_k),
        "y_em": y_em,
        "f0_hz": f0_hz,
        "n_harmonics": n_harm,
        "has_dc_anchor": True,
        "converged": res.converged,
        "residual_norm": res.residual_norm,
        "rel_residual": res.rel_residual,
        "max_abs_lim_rhs": res.max_abs_lim_rhs,
        "n_internal_nodes": res.n_internal_nodes,
        "newton_iters": res.newton_iters,
        "anderson_accepts": res.anderson_accepts,
        "source_steps_taken": res.source_steps_taken,
        "wall_time_ms": res.wall_time_ms,
        "continuation_strategy": res.continuation_strategy,
        "freqs_hz": freqs_hz,
        "s_em_nominal": s_em_nom,
        "z0_ohm": z0_ohm,
        "result": res,
        "metrics": metrics,
        "layout_adjoint_gradients": grads,
        "pin_sweep": pin_sweep_out,
        "two_tone": two_tone_out,
    }
    out["hb_receipt"] = build_hb_receipt(out)
    return out


_ALLOWED_HB_SPEC_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "case",
        "device_kind",
        "devices",
        "osdi_lib",
        "osdi_model",
        "osdi_port_terminals",
        "osdi_grounded_terminals",
        "osdi_temp_k",
        "osdi_self_heating",
        "rth_k_per_w",
        "t_amb_c",
        "cth_j_per_k",
        "thermal_topology",
        "foster_stages",
        "em_snp",
        "f0_hz",
        "f0_ghz",
        "n_harmonics",
        "pin_dbm",
        "z0_ohm",
        "z_bb_ohm",
        "r_series",
        "r_s",
        "r_dc_feed",
        "v_bias_dc",
        "v_gg_dc",
        "v_dd_dc",
        "device_params",
        "y_em_re",
        "y_em_im",
        "s_em_re",
        "s_em_im",
        "i_src_re",
        "i_src_im",
        "h_load_re",
        "h_load_im",
        "g_load_s",
        "load_port",
        "d_y_em_dp",
        "d_i_src_dp",
        "d_h_load_dp",
        "d_g_load_dp",
    }
)


def _validate_hb_spec_keys(spec_dict: Mapping[str, Any] | None) -> None:
    if not spec_dict:
        return
    unknown = sorted(str(k) for k in spec_dict if k not in _ALLOWED_HB_SPEC_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown HB spec key(s): {unknown}; allowed keys: {sorted(_ALLOWED_HB_SPEC_KEYS)}"
        )


def _resolve_eff_f0_hz(
    f0_hz: float | None,
    spec_dict: Mapping[str, Any] | None,
    default_hz: float = 3.5e9,
) -> float:
    if f0_hz is not None:
        val = float(f0_hz)
    elif spec_dict is not None and "f0_hz" in spec_dict and spec_dict["f0_hz"] is not None:
        val = float(spec_dict["f0_hz"])
    elif spec_dict is not None and "f0_ghz" in spec_dict and spec_dict["f0_ghz"] is not None:
        val = float(spec_dict["f0_ghz"]) * 1.0e9
    else:
        val = float(default_hz)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"f0_hz must be finite and > 0, got {val!r}")
    return val


def run_hb_case(
    case: str = "hemt_pa_match",
    *,
    spec: str | Path | Mapping[str, Any] | None = None,
    f0_hz: float | None = None,
    n_harmonics: int | None = None,
    pin_dbm: float | None = None,
    pin_sweep: str | Sequence[float] | None = None,
    two_tone_df_hz: float | None = None,
    z_bb_ohm: float | None = None,
    compute_adjoint: bool = False,
    tol_rel: float = 1.0e-11,
    use_source_stepping: bool = True,
    use_anderson: bool = True,
    model_override: PrismBoardModel | None = None,
    vel_override: np.ndarray | None = None,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_params: str | Mapping[str, float] | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
    em_snp: str | Path | None = None,
    em_s_params: tuple[np.ndarray, np.ndarray] | None = None,
    em_adjoint_dS_dp: Mapping[str, np.ndarray] | None = None,
    em_z0_ohm: float = 50.0,
    rth_k_per_w: float | None = None,
    t_amb_c: float | None = None,
    cth_j_per_k: float | None = None,
    foster_stages: Sequence[tuple[float, float]] | None = None,
    thermal_topology: str = "foster",
) -> dict[str, Any]:
    """Run an end-to-end EM-coupled Piecewise Harmonic Balance case (built-in, `.sNp`, or OSDI)."""
    spec_dict: dict[str, Any] | None = None
    if isinstance(spec, (str, Path)):
        spec_dict = json.loads(read_text_bom_safe(spec))
    elif isinstance(spec, Mapping):
        spec_dict = dict(spec)
    _validate_hb_spec_keys(spec_dict)

    pin_sweep_list = parse_pin_sweep_arg(pin_sweep)
    parsed_osdi_params = parse_osdi_params_arg(osdi_params)
    eff_osdi_lib = (
        osdi_lib if osdi_lib is not None else (spec_dict.get("osdi_lib") if spec_dict else None)
    )
    eff_osdi_model = (
        osdi_model
        if osdi_model is not None
        else (spec_dict.get("osdi_model") if spec_dict else None)
    )
    eff_em_snp = em_snp if em_snp is not None else (spec_dict.get("em_snp") if spec_dict else None)
    eff_p_terms = (
        osdi_port_terminals
        if osdi_port_terminals is not None
        else (spec_dict.get("osdi_port_terminals") if spec_dict else None)
    )
    eff_g_terms = (
        osdi_grounded_terminals
        if osdi_grounded_terminals is not None
        else (spec_dict.get("osdi_grounded_terminals") if spec_dict else None)
    )
    eff_rth = (
        float(rth_k_per_w)
        if rth_k_per_w is not None
        else (
            float(spec_dict["rth_k_per_w"])
            if (spec_dict and spec_dict.get("rth_k_per_w") is not None)
            else None
        )
    )
    eff_t_amb_c = (
        float(t_amb_c)
        if t_amb_c is not None
        else (
            float(spec_dict["t_amb_c"])
            if (spec_dict and spec_dict.get("t_amb_c") is not None)
            else (float(osdi_temp_k) - 273.15)
        )
    )
    eff_cth = (
        float(cth_j_per_k)
        if cth_j_per_k is not None
        else (
            float(spec_dict["cth_j_per_k"])
            if (spec_dict and spec_dict.get("cth_j_per_k") is not None)
            else 1.0e-7
        )
    )
    eff_foster = (
        [(float(a), float(b)) for a, b in foster_stages]
        if foster_stages is not None
        else (
            [(float(a), float(b)) for a, b in spec_dict["foster_stages"]]
            if (spec_dict and spec_dict.get("foster_stages"))
            else None
        )
    )
    eff_topo = str(
        spec_dict.get("thermal_topology", thermal_topology) if spec_dict else thermal_topology
    )
    thermal_active = eff_rth is not None and eff_rth > 0.0
    eff_temp_k = (
        (eff_t_amb_c + 273.15)
        if (t_amb_c is not None or thermal_active)
        else (
            float(spec_dict.get("osdi_temp_k", osdi_temp_k)) if spec_dict else float(osdi_temp_k)
        )
    )
    from rfauto_helm.config import coerce_bool

    eff_sh = bool(
        thermal_active
        or (
            coerce_bool(
                spec_dict.get("osdi_self_heating", osdi_self_heating),
                field="osdi_self_heating",
            )
            if spec_dict
            else bool(osdi_self_heating)
        )
    )

    eff_z_bb = (
        float(z_bb_ohm)
        if z_bb_ohm is not None
        else (
            float(spec_dict["z_bb_ohm"])
            if (spec_dict and spec_dict.get("z_bb_ohm") is not None)
            else None
        )
    )
    if eff_z_bb is not None and (not math.isfinite(eff_z_bb) or eff_z_bb <= 0.0):
        raise ValueError(f"z_bb_ohm must be finite and > 0, got {eff_z_bb}")

    if spec_dict is not None and ("y_em_re" in spec_dict or "s_em_re" in spec_dict):
        return _run_custom_spec(
            spec_dict,
            f0_hz_override=f0_hz,
            n_harmonics_override=n_harmonics,
            pin_dbm_override=pin_dbm,
            pin_sweep=pin_sweep_list,
            two_tone_df_hz=two_tone_df_hz,
            z_bb_ohm=eff_z_bb,
            compute_adjoint=compute_adjoint,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            osdi_lib=eff_osdi_lib,
            osdi_model=eff_osdi_model,
            osdi_params=parsed_osdi_params,
            osdi_port_terminals=eff_p_terms,
            osdi_grounded_terminals=eff_g_terms,
            osdi_temp_k=eff_temp_k,
            osdi_self_heating=eff_sh,
        )

    eff_case = str(spec_dict.get("case", case)) if spec_dict else str(case)
    if eff_case in ("doherty_pa_match", "balanced_pa_match"):
        if two_tone_df_hz is not None or z_bb_ohm is not None:
            raise ValueError(
                f"Two-tone IMD3 / baseband impedance is not supported for {eff_case!r}."
            )
        if eff_osdi_lib is not None:
            raise ValueError(
                f"OSDI compact model (--osdi-lib) is not supported for "
                f"built-in dual-PA {eff_case!r}."
            )
        if eff_em_snp is not None:
            raise ValueError(
                f"External EM Touchstone (--em-snp) is not supported for "
                f"built-in dual-PA {eff_case!r}."
            )
        if thermal_active:
            raise ValueError(
                f"Electro-thermal self-heating is not supported for built-in dual-PA {eff_case!r}."
            )
        eff_f0 = _resolve_eff_f0_hz(f0_hz, spec_dict, default_hz=3.5e9)
        eff_h = int(
            n_harmonics
            if n_harmonics is not None
            else (spec_dict.get("n_harmonics", 5) if spec_dict else 5)
        )
        eff_pin = float(
            pin_dbm
            if pin_dbm is not None
            else (spec_dict.get("pin_dbm", 10.0) if spec_dict else 10.0)
        )
        z0_d = float(spec_dict.get("z0_ohm", em_z0_ohm)) if spec_dict else float(em_z0_ohm)
        return _run_dual_pa_hb_case(
            eff_case,
            eff_f0,
            eff_h,
            eff_pin,
            z0_ohm=z0_d,
            pin_sweep=pin_sweep_list,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            spec_dict=spec_dict,
        )
    if eff_case not in ("diode_mixer_match", "hemt_pa_match"):
        raise ValueError(
            f"Unknown HB case {eff_case!r}; expected 'diode_mixer_match', 'hemt_pa_match', "
            "'doherty_pa_match', or 'balanced_pa_match'"
        )

    eff_f0 = _resolve_eff_f0_hz(f0_hz, spec_dict, default_hz=3.5e9)
    eff_h = int(
        n_harmonics
        if n_harmonics is not None
        else (spec_dict.get("n_harmonics", 5) if spec_dict else 5)
    )
    if eff_case == "diode_mixer_match" and thermal_active and not eff_osdi_lib:
        raise ValueError(
            "Electro-thermal self-heating (--rth-k-per-w) is currently supported only for "
            "2-port hemt_pa_match (angelov_hemt) or OSDI self-heating models, not 1-port "
            "diode_mixer_match."
        )
    default_pin = 10.0 if eff_case == "diode_mixer_match" else 6.0
    eff_pin = float(
        pin_dbm
        if pin_dbm is not None
        else (spec_dict.get("pin_dbm", default_pin) if spec_dict else default_pin)
    )
    dev_overrides = dict(spec_dict.get("device_params") or {}) if spec_dict else {}
    dev_overrides.update(parsed_osdi_params)

    freqs_hz, phase_angles = build_single_tone_grid(eff_f0, eff_h)

    osdi_kw: dict[str, Any] = {
        "osdi_lib": eff_osdi_lib,
        "osdi_model": eff_osdi_model,
        "osdi_port_terminals": eff_p_terms,
        "osdi_grounded_terminals": eff_g_terms,
        "osdi_temp_k": eff_temp_k,
        "osdi_self_heating": eff_sh,
    }

    # Resolve linear EM network: in-memory S(f)+dS/dp, Touchstone `.sNp`, OR built-in Prism
    dy_cf: dict[str, np.ndarray] = {}
    m_cf: PrismBoardModel | None = None
    vel_cf: np.ndarray | None = None
    snp_dc_extrap = False
    snp_hf_extrap = False
    if em_s_params is not None:
        src_f_mem = np.asarray(em_s_params[0], dtype=np.float64).ravel()
        if src_f_mem.size > 1 and not bool(np.all(np.diff(src_f_mem) > 0.0)):
            raise ValueError("In-memory em_s_params frequency axis must be strictly ascending")
        src_s_mem = np.asarray(em_s_params[1], dtype=np.complex128)
        n_p_mem = int(src_s_mem.shape[1])
        s_cf = np.zeros((freqs_hz.size, n_p_mem, n_p_mem), dtype=np.complex128)
        for rr in range(n_p_mem):
            for cc in range(n_p_mem):
                s_cf[:, rr, cc] = np.interp(freqs_hz, src_f_mem, src_s_mem[:, rr, cc].real) + (
                    1j * np.interp(freqs_hz, src_f_mem, src_s_mem[:, rr, cc].imag)
                )
        if freqs_hz.size > 0 and abs(float(freqs_hz[0])) == 0.0:
            s_cf[0] = np.real(s_cf[0]).astype(np.complex128)
        z0_em = float(em_z0_ohm)
        y_cf = sparam_to_yparam(s_cf, z0_ohm=z0_em)
        dy_cf = {}
        if em_adjoint_dS_dp:
            for pname_m, ds_arr_raw in em_adjoint_dS_dp.items():
                ds_src = np.asarray(ds_arr_raw, dtype=np.complex128)
                ds_interp = np.zeros_like(s_cf)
                for rr in range(n_p_mem):
                    for cc in range(n_p_mem):
                        ds_interp[:, rr, cc] = np.interp(
                            freqs_hz, src_f_mem, ds_src[:, rr, cc].real
                        ) + 1j * np.interp(freqs_hz, src_f_mem, ds_src[:, rr, cc].imag)
                if freqs_hz.size > 0 and abs(float(freqs_hz[0])) == 0.0:
                    ds_interp[0] = np.real(ds_interp[0]).astype(np.complex128)
                dy_cf[str(pname_m)] = dsparam_to_dyparam(s_cf, ds_interp, z0_ohm=z0_em)
        snp_dc_extrap = bool(src_f_mem.size > 0 and src_f_mem[0] > 0.0)
        snp_hf_extrap = bool(
            src_f_mem.size > 0
            and freqs_hz.size > 0
            and float(np.max(freqs_hz)) > float(src_f_mem[-1])
        )
        m_cf = None
        vel_cf = None
    elif eff_em_snp is not None:
        from rfauto_helm.io.neutral_contract import read_touchstone as _rt_hf

        _sp_hf = _rt_hf(eff_em_snp)
        _src_f_hf = np.asarray(_sp_hf.freqs_hz, dtype=np.float64).ravel()
        snp_hf_extrap = bool(
            _src_f_hf.size > 0
            and freqs_hz.size > 0
            and float(np.max(freqs_hz)) > float(_src_f_hf[-1])
        )
        y_cf, s_cf, z0_em, snp_dc_extrap = load_em_network_from_touchstone(eff_em_snp, freqs_hz)
        dy_cf = {}
        m_cf = None
        vel_cf = None
    else:
        if model_override is not None:
            m_cf = model_override
            vel_cf = vel_override
        else:
            m_cf, vel_cf = build_prism_coupled_filter()
        z0_em = float(m_cf.z0_ohms)
        param_name = "coupled_filter_gap_m"
        y_cf, dy_cf, s_cf = _eval_prism_y_and_dy(
            m_cf,
            freqs_hz,
            vel=vel_cf if compute_adjoint else None,
            param_name=param_name,
        )

    if eff_case == "diode_mixer_match":
        n_ext = 1
        if eff_osdi_lib:
            _pt, _gt, meta = resolve_osdi_terminal_mapping(
                eff_osdi_lib,
                n_ext,
                model_name=eff_osdi_model,
                port_terminals=eff_p_terms,
                grounded_terminals=eff_g_terms,
                self_heating=eff_sh,
            )
            device_kind = f"osdi:{meta['name']}"
            device_params = dict(dev_overrides)
            r_series = [float(spec_dict.get("r_s", 0.0)) if spec_dict else 0.0]
        else:
            device_kind = "shockley_diode"
            device_params = {**DEFAULT_SHOCKLEY_DIODE_PARAMS, **dev_overrides}
            r_series = [float(spec_dict.get("r_s", 4.0)) if spec_dict else 4.0]
        v_bias = float(spec_dict.get("v_bias_dc", 0.35)) if spec_dict else 0.35

        def _embed_diode_grid(
            f_grid: np.ndarray,
            y_net_g: np.ndarray,
            p_val: float,
            drive_bins: Sequence[int],
            dy_net_g: Mapping[str, np.ndarray] | None,
        ) -> dict[str, Any]:
            if y_net_g.shape[1] == 1:
                k_g = int(f_grid.size)
                p_w = _power_dbm_to_watts(p_val)
                y_l_g = np.full(k_g, 1.0 / z0_em, dtype=np.complex128)
                y_eq = y_net_g.copy()
                y_eq[:, 0, 0] += y_l_g
                i_eq = np.zeros((k_g, 1), dtype=np.complex128)
                i_eq[0, 0] = v_bias * float(y_eq[0, 0, 0].real)
                for b in drive_bins:
                    i_eq[int(b), 0] = math.sqrt(8.0 * p_w / z0_em)
                return {
                    "y_em": y_eq,
                    "i_src": i_eq,
                    "h_load": np.ones(k_g, dtype=np.complex128),
                    "g_load": np.real(y_l_g).astype(np.float64),
                    "load_port": 0,
                    "d_y_em": {},
                    "d_i_src": {},
                    "d_h_load": {},
                    "d_g_load": {},
                    "p_in_tone_w": p_w,
                    "p_dc_const": 0.0,
                    "p_dc_v_coeff": 0.0,
                    "dp_dc_const_dp": {},
                    "dp_dc_v_coeff_dp": {},
                }
            return embed_2port_em_for_1port_diode(
                f_grid,
                y_net_g,
                pin_dbm=p_val,
                drive_bins=drive_bins,
                v_bias_dc=v_bias,
                z0_ohm=z0_em,
                dy_net_dp=dy_net_g,
            )

        def _embed_diode(p_val: float) -> dict[str, Any]:
            return _embed_diode_grid(
                freqs_hz, y_cf, p_val, (1,), dy_cf if (compute_adjoint and dy_cf) else None
            )

        emb_nom = _embed_diode(eff_pin)
        res_nom = solve_piecewise_hb(
            freqs_hz,
            phase_angles,
            emb_nom["y_em"],
            emb_nom["i_src"],
            device_kind="osdi" if eff_osdi_lib else device_kind,
            device_params=device_params,
            r_series=r_series,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            **osdi_kw,
        )
        metrics, grads, _ = compute_single_tone_metrics_and_adjoint(
            res_nom, emb_nom, compute_adjoint=compute_adjoint
        )
        pin_sweep_out: dict[str, Any] | None = None
        if pin_sweep_list:
            pin_sweep_out = compute_pin_sweep_and_p1db(
                freqs_hz,
                phase_angles,
                _embed_diode,
                device_kind="osdi" if eff_osdi_lib else device_kind,
                device_params=device_params,
                r_series=r_series,
                pin_sweep_dbm=pin_sweep_list,
                compute_adjoint=compute_adjoint,
                tol_rel=tol_rel,
                **osdi_kw,
            )
            metrics["p1db_dbm"] = pin_sweep_out["p_out_1db_dbm"]
            metrics["p_in_1db_dbm"] = pin_sweep_out["p_in_1db_dbm"]
            grads["d_p1db_dp"] = pin_sweep_out["d_pout_1db_dp"]
        else:
            metrics["p1db_dbm"] = None
            metrics["p_in_1db_dbm"] = None
            grads["d_p1db_dp"] = {}

        metrics["imd3_dbc"] = None
        grads["d_imd3_dp"] = {}
        two_tone_out: dict[str, Any] | None = None
        if two_tone_df_hz is not None and two_tone_df_hz > 0.0:
            f2, ph2, _pairs, imap = build_two_tone_grid(eff_f0, float(two_tone_df_hz), max_order=3)
            if eff_em_snp is not None:
                y_cf2, _, _, _ = load_em_network_from_touchstone(eff_em_snp, f2)
                dy_cf2: dict[str, np.ndarray] = {}
            else:
                assert m_cf is not None
                y_cf2, dy_cf2, _ = _eval_prism_y_and_dy(
                    m_cf,
                    f2,
                    vel=vel_cf if compute_adjoint else None,
                    param_name="coupled_filter_gap_m",
                )
            emb2 = _embed_diode_grid(
                f2,
                y_cf2,
                eff_pin,
                (imap["f1"], imap["f2"]),
                dy_cf2 if (compute_adjoint and dy_cf2) else None,
            )
            if eff_z_bb is not None and "bb_df" in imap:
                b_bb = imap["bb_df"]
                lp_bb = int(emb2["load_port"])
                emb2["y_em"][b_bb, lp_bb, lp_bb] = complex(1.0 / eff_z_bb, 0.0)
                emb2["g_load"][b_bb] = 1.0 / eff_z_bb
            res2 = solve_piecewise_hb(
                f2,
                ph2,
                emb2["y_em"],
                emb2["i_src"],
                device_kind="osdi" if eff_osdi_lib else device_kind,
                device_params=device_params,
                r_series=r_series,
                tol_rel=tol_rel,
                use_source_stepping=use_source_stepping,
                use_anderson=use_anderson,
                **osdi_kw,
            )
            m2, g2 = compute_two_tone_imd3_and_adjoint(
                res2, emb2, imap, compute_adjoint=compute_adjoint
            )
            metrics["imd3_dbc"] = m2["imd3_dbc"]
            metrics["im3_lo_dbc"] = m2["im3_lo_dbc"]
            metrics["im3_hi_dbc"] = m2["im3_hi_dbc"]
            metrics["imd3_asymmetry_db"] = m2["imd3_asymmetry_db"]
            metrics["memory_asymmetry_flag"] = m2["memory_asymmetry_flag"]
            grads["d_imd3_dp"] = g2
            two_tone_out = {
                "metrics": m2,
                "z_bb_ohm": eff_z_bb,
                "converged": res2.converged,
                "rel_residual": res2.rel_residual,
                "newton_iters": res2.newton_iters,
                "wall_time_ms": res2.wall_time_ms,
            }

        out_d: dict[str, Any] = {
            "case": eff_case,
            "device_kind": device_kind,
            "device_params": dict(device_params),
            "osdi_lib": str(eff_osdi_lib) if eff_osdi_lib else None,
            "osdi_model": str(eff_osdi_model) if eff_osdi_model else None,
            "osdi_port_terminals": list(eff_p_terms) if eff_p_terms is not None else None,
            "osdi_grounded_terminals": list(eff_g_terms) if eff_g_terms is not None else None,
            "osdi_temp_k": float(eff_temp_k),
            "y_em": emb_nom["y_em"],
            "f0_hz": eff_f0,
            "n_harmonics": eff_h,
            "has_dc_anchor": True,
            "converged": res_nom.converged,
            "residual_norm": res_nom.residual_norm,
            "rel_residual": res_nom.rel_residual,
            "max_abs_lim_rhs": res_nom.max_abs_lim_rhs,
            "n_internal_nodes": res_nom.n_internal_nodes,
            "newton_iters": res_nom.newton_iters,
            "anderson_accepts": res_nom.anderson_accepts,
            "source_steps_taken": res_nom.source_steps_taken,
            "wall_time_ms": res_nom.wall_time_ms,
            "continuation_strategy": res_nom.continuation_strategy,
            "freqs_hz": freqs_hz,
            "s_em_nominal": s_cf,
            "z0_ohm": z0_em,
            "em_snp_dc_extrapolated": snp_dc_extrap,
            "em_snp_hf_extrapolated": snp_hf_extrap,
            "result": res_nom,
            "metrics": metrics,
            "layout_adjoint_gradients": grads,
            "pin_sweep": pin_sweep_out,
            "two_tone": two_tone_out,
        }
        out_d["hb_receipt"] = build_hb_receipt(out_d)
        return out_d

    # Case 2: hemt_pa_match (Angelov HEMT or 2/3-port electro-thermal OSDI transistor)
    n_ext = 3 if thermal_active else 2
    if eff_osdi_lib:
        _pt, _gt, meta = resolve_osdi_terminal_mapping(
            eff_osdi_lib,
            n_ext,
            model_name=eff_osdi_model,
            port_terminals=eff_p_terms,
            grounded_terminals=eff_g_terms,
            self_heating=eff_sh,
        )
        device_kind = f"osdi:{meta['name']}"
        device_params = (
            _prepare_osdi_thermal_params(meta, dict(dev_overrides))
            if thermal_active
            else dict(dev_overrides)
        )
        base_rs = (
            [float(x) for x in spec_dict["r_series"]]
            if spec_dict and "r_series" in spec_dict
            else [0.0, 0.0]
        )
        r_series = base_rs + ([0.0] if thermal_active and len(base_rs) == 2 else [])
    else:
        device_kind = "angelov_hemt"
        device_params = {**DEFAULT_ANGELOV_HEMT_PARAMS, **dev_overrides}
        if thermal_active:
            device_params["thermal_enabled"] = 1.0
        base_rs = (
            [float(x) for x in spec_dict["r_series"]]
            if spec_dict and "r_series" in spec_dict
            else [1.0, 0.5]
        )
        r_series = base_rs + ([0.0] if thermal_active and len(base_rs) == 2 else [])
    v_gg = float(spec_dict.get("v_gg_dc", -0.30)) if spec_dict else -0.30
    v_dd = float(spec_dict.get("v_dd_dc", 5.00)) if spec_dict else 5.00
    r_dc_feed = float(spec_dict.get("r_dc_feed", 2.0)) if spec_dict else 2.0

    m_in = build_prism_stripline_50ohm()
    y_in, _, _ = _eval_prism_y_and_dy(m_in, freqs_hz, vel=None)
    if y_cf.shape[1] != 2:
        raise ValueError(f"hemt_pa_match requires a 2-port EM network, got {y_cf.shape[1]}-port")

    def _embed_hemt(p_val: float) -> dict[str, Any]:
        e_base = embed_2port_em_networks_for_hemt(
            freqs_hz,
            y_in,
            y_cf,
            pin_dbm=p_val,
            drive_bins=(1,),
            v_gg_dc=v_gg,
            v_dd_dc=v_dd,
            z0_ohm=z0_em,
            r_dc_feed=r_dc_feed,
            dy_out_dp=dy_cf if (compute_adjoint and dy_cf) else None,
        )
        if thermal_active and eff_rth is not None:
            return _augment_embed_with_thermal_port(
                e_base,
                freqs_hz,
                eff_rth,
                t_amb_c=eff_t_amb_c,
                cth_j_per_k=eff_cth,
                foster_stages=eff_foster,
                thermal_topology=eff_topo,
            )
        return e_base

    emb_nom = _embed_hemt(eff_pin)
    res_nom = solve_piecewise_hb(
        freqs_hz,
        phase_angles,
        emb_nom["y_em"],
        emb_nom["i_src"],
        device_kind="osdi" if eff_osdi_lib else device_kind,
        device_params=device_params,
        r_series=r_series,
        tol_rel=tol_rel,
        use_source_stepping=use_source_stepping,
        use_anderson=use_anderson,
        **osdi_kw,
    )
    metrics, grads, _ = compute_single_tone_metrics_and_adjoint(
        res_nom, emb_nom, compute_adjoint=compute_adjoint
    )

    pin_sweep_out = None
    if pin_sweep_list:
        pin_sweep_out = compute_pin_sweep_and_p1db(
            freqs_hz,
            phase_angles,
            _embed_hemt,
            device_kind="osdi" if eff_osdi_lib else device_kind,
            device_params=device_params,
            r_series=r_series,
            pin_sweep_dbm=pin_sweep_list,
            compute_adjoint=compute_adjoint,
            tol_rel=tol_rel,
            **osdi_kw,
        )
        metrics["p1db_dbm"] = pin_sweep_out["p_out_1db_dbm"]
        metrics["p_in_1db_dbm"] = pin_sweep_out["p_in_1db_dbm"]
        grads["d_p1db_dp"] = pin_sweep_out["d_pout_1db_dp"]
    else:
        metrics["p1db_dbm"] = None
        metrics["p_in_1db_dbm"] = None
        grads["d_p1db_dp"] = {}

    metrics["imd3_dbc"] = None
    grads["d_imd3_dp"] = {}
    two_tone_out = None
    if two_tone_df_hz is not None and two_tone_df_hz > 0.0:
        f2, ph2, _pairs, imap = build_two_tone_grid(eff_f0, float(two_tone_df_hz), max_order=3)
        y_in2, _, _ = _eval_prism_y_and_dy(m_in, f2, vel=None)
        if eff_em_snp is not None:
            y_cf2, _, _, _ = load_em_network_from_touchstone(eff_em_snp, f2)
            dy_cf2 = {}
        else:
            assert m_cf is not None
            y_cf2, dy_cf2, _ = _eval_prism_y_and_dy(
                m_cf, f2, vel=vel_cf if compute_adjoint else None, param_name="coupled_filter_gap_m"
            )
        emb2 = embed_2port_em_networks_for_hemt(
            f2,
            y_in2,
            y_cf2,
            pin_dbm=eff_pin,
            drive_bins=(imap["f1"], imap["f2"]),
            v_gg_dc=v_gg,
            v_dd_dc=v_dd,
            z0_ohm=z0_em,
            r_dc_feed=r_dc_feed,
            dy_out_dp=dy_cf2 if (compute_adjoint and dy_cf2) else None,
        )
        if eff_z_bb is not None and "bb_df" in imap:
            b_bb = imap["bb_df"]
            lp_bb = int(emb2["load_port"])
            emb2["y_em"][b_bb, lp_bb, lp_bb] = complex(1.0 / eff_z_bb, 0.0)
            emb2["g_load"][b_bb] = 1.0 / eff_z_bb
        if thermal_active and eff_rth is not None:
            emb2 = _augment_embed_with_thermal_port(
                emb2,
                f2,
                eff_rth,
                t_amb_c=eff_t_amb_c,
                cth_j_per_k=eff_cth,
                foster_stages=eff_foster,
                thermal_topology=eff_topo,
            )
        res2 = solve_piecewise_hb(
            f2,
            ph2,
            emb2["y_em"],
            emb2["i_src"],
            device_kind="osdi" if eff_osdi_lib else device_kind,
            device_params=device_params,
            r_series=r_series,
            tol_rel=tol_rel,
            use_source_stepping=use_source_stepping,
            use_anderson=use_anderson,
            **osdi_kw,
        )
        m2, g2 = compute_two_tone_imd3_and_adjoint(
            res2, emb2, imap, compute_adjoint=compute_adjoint
        )
        metrics["imd3_dbc"] = m2["imd3_dbc"]
        metrics["im3_lo_dbc"] = m2["im3_lo_dbc"]
        metrics["im3_hi_dbc"] = m2["im3_hi_dbc"]
        metrics["imd3_asymmetry_db"] = m2["imd3_asymmetry_db"]
        metrics["memory_asymmetry_flag"] = m2["memory_asymmetry_flag"]
        grads["d_imd3_dp"] = g2
        two_tone_out = {
            "metrics": m2,
            "z_bb_ohm": eff_z_bb,
            "converged": res2.converged,
            "rel_residual": res2.rel_residual,
            "newton_iters": res2.newton_iters,
            "wall_time_ms": res2.wall_time_ms,
        }

    out_h: dict[str, Any] = {
        "case": eff_case,
        "device_kind": device_kind,
        "device_params": dict(device_params),
        "osdi_lib": str(eff_osdi_lib) if eff_osdi_lib else None,
        "osdi_model": str(eff_osdi_model) if eff_osdi_model else None,
        "osdi_port_terminals": list(eff_p_terms) if eff_p_terms is not None else None,
        "osdi_grounded_terminals": list(eff_g_terms) if eff_g_terms is not None else None,
        "osdi_temp_k": float(eff_temp_k),
        "y_em": emb_nom["y_em"],
        "f0_hz": eff_f0,
        "n_harmonics": eff_h,
        "has_dc_anchor": True,
        "converged": res_nom.converged,
        "residual_norm": res_nom.residual_norm,
        "rel_residual": res_nom.rel_residual,
        "max_abs_lim_rhs": res_nom.max_abs_lim_rhs,
        "n_internal_nodes": res_nom.n_internal_nodes,
        "newton_iters": res_nom.newton_iters,
        "anderson_accepts": res_nom.anderson_accepts,
        "source_steps_taken": res_nom.source_steps_taken,
        "wall_time_ms": res_nom.wall_time_ms,
        "continuation_strategy": res_nom.continuation_strategy,
        "freqs_hz": freqs_hz,
        "s_em_nominal": s_cf,
        "z0_ohm": z0_em,
        "em_snp_dc_extrapolated": snp_dc_extrap,
        "em_snp_hf_extrapolated": snp_hf_extrap,
        "result": res_nom,
        "metrics": metrics,
        "layout_adjoint_gradients": grads,
        "pin_sweep": pin_sweep_out,
        "two_tone": two_tone_out,
    }
    out_h["hb_receipt"] = build_hb_receipt(out_h)
    return out_h


# ---------------------------------------------------------------------------
# V2-02: Smith-Chart Load-Pull / Source-Pull with Tangent Continuation & Exact Adjoint
# ---------------------------------------------------------------------------


def gamma_to_admittance(gamma: complex, z0_ohm: float = 50.0) -> tuple[complex, complex, complex]:
    """Return `(Y, dY/d(Re Gamma), dY/d(Im Gamma))` for `Y = (1/Z0)*(1 - Gamma)/(1 + Gamma)`."""
    g = complex(gamma)
    denom = 1.0 + g
    if abs(denom) < 1.0e-12:
        raise ValueError(f"Singular reflection coefficient Gamma={g!r} near -1")
    inv_z0 = 1.0 / float(z0_ohm)
    y_val = inv_z0 * (1.0 - g) / denom
    dy_dre = (-2.0 * inv_z0) / (denom * denom)
    dy_dim = 1j * dy_dre
    return y_val, dy_dre, dy_dim


def gamma_to_impedance(gamma: complex, z0_ohm: float = 50.0) -> complex:
    """Convert reflection coefficient `Gamma` to load impedance `Z = Z0*(1+Gamma)/(1-Gamma)`."""
    g = complex(gamma)
    denom = 1.0 - g
    if abs(denom) < 1.0e-12:
        return complex(1.0e12, 0.0)
    return float(z0_ohm) * (1.0 + g) / denom


def generate_smith_grid(
    gamma_max: float = 0.90,
    n_rings: int = 6,
    n_angles: int = 16,
) -> np.ndarray:
    """Generate concentric Smith-chart reflection grid centered at `Gamma = 0`."""
    gmax = float(gamma_max)
    if not (0.0 < gmax < 0.995):
        raise ValueError(f"gamma_max must lie in (0, 0.995), got {gmax}")
    nr = max(1, int(n_rings))
    na = max(4, int(n_angles))
    pts: list[complex] = [0.0 + 0.0j]
    angles = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False, dtype=np.float64)
    for ring in range(1, nr + 1):
        r = gmax * (float(ring) / float(nr))
        for th in angles:
            pts.append(complex(r * math.cos(float(th)), r * math.sin(float(th))))
    return np.asarray(pts, dtype=np.complex128)


def embed_load_pull_point(
    freqs_hz: np.ndarray,
    gamma: complex,
    *,
    y_in: np.ndarray | None = None,
    y_out: np.ndarray | None = None,
    y_shunt: np.ndarray | None = None,
    pin_dbm: float = 6.0,
    drive_bins: Sequence[int] = (1,),
    tuned_bins: Sequence[int] = (1,),
    pull_mode: str = "load",
    v_gg_dc: float = -0.30,
    v_dd_dc: float = 5.00,
    z0_ohm: float = 50.0,
    r_gate_bias: float = 50.0,
    r_dc_feed: float = 2.0,
    n_ports: int = 2,
    v_bias_dc: float = 0.35,
) -> dict[str, Any]:
    """Build exact single-point Load-Pull / Source-Pull embedding with `(gamma_re, gamma_im)`
    derivatives (`d_y_em`, `d_i_src`, `d_h_load`, `d_g_load`) for 1-solve `solve_hb_adjoint_rs`."""
    if pull_mode not in ("load", "source"):
        raise ValueError(f"Unsupported pull_mode {pull_mode!r}; expected 'load' or 'source'")
    k_freqs = int(freqs_hz.size)
    p_tone_w = _power_dbm_to_watts(pin_dbm)
    y_g, dy_g_dre, dy_g_dim = gamma_to_admittance(gamma, z0_ohm=z0_ohm)
    g_g = float(y_g.real)
    dg_g_dre = float(dy_g_dre.real)
    dg_g_dim = float(dy_g_dim.real)
    if g_g <= 0.0:
        raise ValueError(f"Termination Gamma={gamma!r} has non-positive conductance G={g_g:.3e}")

    tuned_set = {int(b) for b in tuned_bins}
    drive_set = {int(b) for b in drive_bins}

    # Source admittance & available-power Norton current I_S = sqrt(8 * P_av * G_S)
    y_s = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_s[0] = 1.0 / float(r_gate_bias)
    dy_s_dre = np.zeros(k_freqs, dtype=np.complex128)
    dy_s_dim = np.zeros(k_freqs, dtype=np.complex128)
    i_s = np.zeros(k_freqs, dtype=np.complex128)
    di_s_dre = np.zeros(k_freqs, dtype=np.complex128)
    di_s_dim = np.zeros(k_freqs, dtype=np.complex128)
    i_s[0] = (float(v_bias_dc) if n_ports == 1 else float(v_gg_dc)) / float(r_gate_bias)
    for b in drive_set:
        i_s[b] = math.sqrt(8.0 * p_tone_w / float(z0_ohm))

    if pull_mode == "source":
        for b in tuned_set:
            y_s[b] = y_g
            dy_s_dre[b] = dy_g_dre
            dy_s_dim[b] = dy_g_dim
            if b in drive_set:
                is_val = math.sqrt(8.0 * p_tone_w * g_g)
                i_s[b] = is_val
                di_s_dre[b] = (is_val / (2.0 * g_g)) * dg_g_dre
                di_s_dim[b] = (is_val / (2.0 * g_g)) * dg_g_dim

    # Load admittance Y_L & conductance G_L
    g_dc = 1.0 / float(r_dc_feed)
    y_l = np.full(k_freqs, 1.0 / float(z0_ohm), dtype=np.complex128)
    y_l[0] = 1.0 / float(z0_ohm) if n_ports == 1 else g_dc
    dy_l_dre = np.zeros(k_freqs, dtype=np.complex128)
    dy_l_dim = np.zeros(k_freqs, dtype=np.complex128)
    if pull_mode == "load":
        for b in tuned_set:
            y_l[b] = y_g
            dy_l_dre[b] = dy_g_dre
            dy_l_dim[b] = dy_g_dim

    g_load = np.real(y_l).astype(np.float64)
    dg_load_dre = np.real(dy_l_dre).astype(np.float64)
    dg_load_dim = np.real(dy_l_dim).astype(np.float64)

    y_eq = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
    i_eq = np.zeros((k_freqs, n_ports), dtype=np.complex128)
    dy_eq_dre = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
    dy_eq_dim = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
    di_eq_dre = np.zeros((k_freqs, n_ports), dtype=np.complex128)
    di_eq_dim = np.zeros((k_freqs, n_ports), dtype=np.complex128)
    h_load = np.ones(k_freqs, dtype=np.complex128)
    dh_load_dre = np.zeros(k_freqs, dtype=np.complex128)
    dh_load_dim = np.zeros(k_freqs, dtype=np.complex128)

    if n_ports == 1:
        if y_out is not None:
            yn = np.asarray(y_out, dtype=np.complex128)
            a00 = yn[:, 0, 0] + y_s
            t0 = 1.0 / a00
            y_eq[:, 0, 0] = yn[:, 1, 1] + y_l - yn[:, 1, 0] * t0 * yn[:, 0, 1]
            i_eq[:, 0] = -yn[:, 1, 0] * t0 * i_s
            if pull_mode == "load":
                dy_eq_dre[:, 0, 0] = dy_l_dre
                dy_eq_dim[:, 0, 0] = dy_l_dim
            else:
                dy_eq_dre[:, 0, 0] = yn[:, 1, 0] * (t0 * dy_s_dre * t0) * yn[:, 0, 1]
                dy_eq_dim[:, 0, 0] = yn[:, 1, 0] * (t0 * dy_s_dim * t0) * yn[:, 0, 1]
                di_eq_dre[:, 0] = (
                    yn[:, 1, 0] * (t0 * dy_s_dre * t0) * i_s - yn[:, 1, 0] * t0 * di_s_dre
                )
                di_eq_dim[:, 0] = (
                    yn[:, 1, 0] * (t0 * dy_s_dim * t0) * i_s - yn[:, 1, 0] * t0 * di_s_dim
                )
            dc_blocked = bool(abs(yn[0, 1, 0]) < 1.0e-12 and abs(yn[0, 0, 1]) < 1.0e-12)
            if dc_blocked:
                g_b = 1.0 / float(r_gate_bias)
                y_eq[0, 0, 0] = yn[0, 1, 1] + y_l[0] + g_b
                i_eq[0, 0] = float(v_bias_dc) * g_b
                dy_eq_dre[0, 0, 0] = 0.0
                dy_eq_dim[0, 0, 0] = 0.0
                di_eq_dre[0, 0] = 0.0
                di_eq_dim[0, 0] = 0.0
        else:
            y_eq[:, 0, 0] = y_s + y_l
            if y_shunt is not None:
                y_eq[:, 0, 0] += np.asarray(y_shunt, dtype=np.complex128)
            i_eq[:, 0] = i_s
            dy_eq_dre[:, 0, 0] = dy_s_dre + dy_l_dre
            dy_eq_dim[:, 0, 0] = dy_s_dim + dy_l_dim
            di_eq_dre[:, 0] = di_s_dre
            di_eq_dim[:, 0] = di_s_dim
        p_dc_const = 0.0
        p_dc_v_coeff = 0.0
        load_port = 0
    else:
        # 2-port transistor: port 0 = gate (input), port 1 = drain (output)
        load_port = 1
        if y_in is not None:
            yin = np.asarray(y_in, dtype=np.complex128)
            a_in = yin[:, 0, 0] + y_s
            t_in = 1.0 / a_in
            y_eq[:, 0, 0] = yin[:, 1, 1] - yin[:, 1, 0] * t_in * yin[:, 0, 1]
            i_eq[:, 0] = -yin[:, 1, 0] * t_in * i_s
            dy_eq_dre[:, 0, 0] = yin[:, 1, 0] * (t_in * dy_s_dre * t_in) * yin[:, 0, 1]
            dy_eq_dim[:, 0, 0] = yin[:, 1, 0] * (t_in * dy_s_dim * t_in) * yin[:, 0, 1]
            di_eq_dre[:, 0] = (
                yin[:, 1, 0] * (t_in * dy_s_dre * t_in) * i_s - yin[:, 1, 0] * t_in * di_s_dre
            )
            di_eq_dim[:, 0] = (
                yin[:, 1, 0] * (t_in * dy_s_dim * t_in) * i_s - yin[:, 1, 0] * t_in * di_s_dim
            )
            if abs(yin[0, 1, 0]) < 1.0e-12 and abs(yin[0, 0, 1]) < 1.0e-12:
                g_gate = 1.0 / float(r_gate_bias)
                y_eq[0, 0, 0] = yin[0, 1, 1] + g_gate
                i_eq[0, 0] = float(v_gg_dc) * g_gate
                dy_eq_dre[0, 0, 0] = 0.0
                dy_eq_dim[0, 0, 0] = 0.0
                di_eq_dre[0, 0] = 0.0
                di_eq_dim[0, 0] = 0.0
        else:
            y_eq[:, 0, 0] = y_s
            i_eq[:, 0] = i_s
            dy_eq_dre[:, 0, 0] = dy_s_dre
            dy_eq_dim[:, 0, 0] = dy_s_dim
            di_eq_dre[:, 0] = di_s_dre
            di_eq_dim[:, 0] = di_s_dim

        i_l = np.zeros(k_freqs, dtype=np.complex128)
        i_l[0] = float(v_dd_dc) * g_dc
        if y_out is not None:
            yout = np.asarray(y_out, dtype=np.complex128)
            a_out = yout[:, 1, 1] + y_l
            t_out = 1.0 / a_out
            y_eq[:, 1, 1] = yout[:, 0, 0] - yout[:, 0, 1] * t_out * yout[:, 1, 0]
            i_eq[:, 1] = -yout[:, 0, 1] * t_out * i_l
            dy_eq_dre[:, 1, 1] = yout[:, 0, 1] * (t_out * dy_l_dre * t_out) * yout[:, 1, 0]
            dy_eq_dim[:, 1, 1] = yout[:, 0, 1] * (t_out * dy_l_dim * t_out) * yout[:, 1, 0]
            h_load = -yout[:, 1, 0] * t_out
            dh_load_dre = yout[:, 1, 0] * (t_out * dy_l_dre * t_out)
            dh_load_dim = yout[:, 1, 0] * (t_out * dy_l_dim * t_out)
            out_dc_blocked = bool(abs(yout[0, 1, 0]) < 1.0e-12 and abs(yout[0, 0, 1]) < 1.0e-12)
            if out_dc_blocked:
                y_eq[0, 1, 1] = yout[0, 0, 0] + g_dc
                i_eq[0, 1] = float(v_dd_dc) * g_dc
                h_load[0] = 0.0 + 0.0j
                dh_load_dre[0] = 0.0 + 0.0j
                dh_load_dim[0] = 0.0 + 0.0j
                p_dc_const = float(v_dd_dc * v_dd_dc * g_dc)
                p_dc_v_coeff = float(-v_dd_dc * g_dc)
            else:
                a0_out = float(np.real(a_out[0]))
                y10_0 = float(np.real(yout[0, 1, 0]))
                p_dc_const = float(v_dd_dc * g_dc * v_dd_dc * (1.0 - g_dc / a0_out))
                p_dc_v_coeff = float(v_dd_dc * g_dc * (y10_0 / a0_out))
        else:
            y_eq[:, 1, 1] = y_l
            i_eq[:, 1] = i_l
            dy_eq_dre[:, 1, 1] = dy_l_dre
            dy_eq_dim[:, 1, 1] = dy_l_dim
            p_dc_const = float(v_dd_dc * v_dd_dc * g_dc)
            p_dc_v_coeff = float(-v_dd_dc * g_dc)

    return {
        "y_em": y_eq,
        "i_src": i_eq,
        "h_load": h_load,
        "g_load": g_load,
        "load_port": load_port,
        "d_y_em": {"gamma_re": dy_eq_dre, "gamma_im": dy_eq_dim},
        "d_i_src": {"gamma_re": di_eq_dre, "gamma_im": di_eq_dim},
        "d_h_load": {"gamma_re": dh_load_dre, "gamma_im": dh_load_dim},
        "d_g_load": {"gamma_re": dg_load_dre, "gamma_im": dg_load_dim},
        "p_in_tone_w": p_tone_w,
        "p_dc_const": p_dc_const,
        "p_dc_v_coeff": p_dc_v_coeff,
        "dp_dc_const_dp": {"gamma_re": 0.0, "gamma_im": 0.0},
        "dp_dc_v_coeff_dp": {"gamma_re": 0.0, "gamma_im": 0.0},
    }


def build_load_pull_receipt(lp_out: Mapping[str, Any]) -> dict[str, Any]:
    """Format a `load_pull_receipt.json` compatible with `.rfpack.zip` and `rfauto-contract`."""
    f0_hz = float(lp_out["f0_hz"])
    f0_ghz = f0_hz * 1.0e-9
    pin_dbm = float(lp_out["pin_dbm"])
    p_in_w = _power_dbm_to_watts(pin_dbm)
    points_out: list[dict[str, Any]] = []
    states_out: list[dict[str, Any]] = []
    for raw_pt in lp_out["points"]:
        pt = dict(raw_pt)
        pt.setdefault("freq_hz", f0_hz)
        pt.setdefault("freq_ghz", f0_ghz)
        points_out.append(pt)

        pout_dbm = float(pt["p_out_dbm"])
        p_out_w = _power_dbm_to_watts(pout_dbm)
        pdc_w = float(pt.get("p_dc_w", 0.0))
        st: dict[str, Any] = {
            "freq_hz": float(pt["freq_hz"]),
            "freq_ghz": float(pt["freq_ghz"]),
            "gamma_l_re": float(pt["gamma_re"]),
            "gamma_l_im": float(pt["gamma_im"]),
            "pin_dbm": pin_dbm,
            "pout_dbm": pout_dbm,
            "pdc_w": pdc_w,
            "pdiss_w": float(pdc_w + p_in_w - p_out_w),
            "pae_pct": float(pt["pae_pct"]),
            "gain_db": float(pt["gain_db"]),
        }
        if pt.get("imd3_dbc") is not None:
            st["imd3_dbc"] = float(pt["imd3_dbc"])
        states_out.append(st)

    rec: dict[str, Any] = {
        "schema_version": "1.0",
        "source_method": "piecewise_hb_load_pull_tangent_adjoint",
        "case": str(lp_out["case"]),
        "device_kind": str(lp_out["device_kind"]),
        "pull_mode": str(lp_out["pull_mode"]),
        "f0_hz": f0_hz,
        "f0_ghz": f0_ghz,
        "n_harmonics": int(lp_out["n_harmonics"]),
        "pin_dbm": pin_dbm,
        "z0_ohm": float(lp_out["z0_ohm"]),
        "gamma_max": float(lp_out["gamma_max"]),
        "n_points": int(lp_out["n_points"]),
        "n_converged": int(lp_out["n_converged"]),
        "max_rel_residual": float(lp_out["max_rel_residual"]),
        "wall_time_ms": float(lp_out["wall_time_ms"]),
        "opt_pae": dict(lp_out["opt_pae"]),
        "opt_pout": dict(lp_out["opt_pout"]),
        "points": points_out,
        "states": states_out,
        "derived": True,
        "is_health_verdict": False,
    }
    if lp_out.get("opt_imd3") is not None:
        rec["opt_imd3"] = dict(lp_out["opt_imd3"])
    if lp_out.get("two_tone_summary") is not None:
        rec["two_tone_summary"] = dict(lp_out["two_tone_summary"])
    if lp_out.get("thermal_summary") is not None:
        rec["thermal_summary"] = dict(lp_out["thermal_summary"])
    return rec


def run_hb_load_pull(
    case: str = "hemt_pa_match",
    *,
    spec: str | Path | Mapping[str, Any] | None = None,
    f0_hz: float | None = None,
    n_harmonics: int | None = None,
    pin_dbm: float | None = None,
    pull_mode: str = "load",
    gamma_max: float = 0.90,
    n_rings: int = 6,
    n_angles: int = 16,
    gammas: Sequence[complex] | None = None,
    two_tone_df_hz: float | None = None,
    z_bb_ohm: float | None = None,
    tol_rel: float = 1.0e-11,
    osdi_lib: str | Path | None = None,
    osdi_model: str | None = None,
    osdi_params: str | Mapping[str, float] | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    osdi_self_heating: bool = False,
    em_snp: str | Path | None = None,
    use_output_network: bool = True,
    rth_k_per_w: float | None = None,
    t_amb_c: float | None = None,
    cth_j_per_k: float | None = None,
    foster_stages: Sequence[tuple[float, float]] | None = None,
    thermal_topology: str = "foster",
) -> dict[str, Any]:
    """Run Smith-chart Load-Pull / Source-Pull via outward radial-MST tangent continuation."""
    if pull_mode not in ("load", "source"):
        raise ValueError(f"Unsupported pull_mode {pull_mode!r}; expected 'load' or 'source'")

    spec_dict: dict[str, Any] | None = None
    if isinstance(spec, (str, Path)):
        spec_dict = json.loads(read_text_bom_safe(spec))
    elif isinstance(spec, Mapping):
        spec_dict = dict(spec)
    _validate_hb_spec_keys(spec_dict)

    parsed_osdi_params = parse_osdi_params_arg(osdi_params)
    eff_osdi_lib = (
        osdi_lib if osdi_lib is not None else (spec_dict.get("osdi_lib") if spec_dict else None)
    )
    eff_osdi_model = (
        osdi_model
        if osdi_model is not None
        else (spec_dict.get("osdi_model") if spec_dict else None)
    )
    eff_em_snp = em_snp if em_snp is not None else (spec_dict.get("em_snp") if spec_dict else None)
    eff_p_terms = (
        osdi_port_terminals
        if osdi_port_terminals is not None
        else (spec_dict.get("osdi_port_terminals") if spec_dict else None)
    )
    eff_g_terms = (
        osdi_grounded_terminals
        if osdi_grounded_terminals is not None
        else (spec_dict.get("osdi_grounded_terminals") if spec_dict else None)
    )
    eff_rth = (
        float(rth_k_per_w)
        if rth_k_per_w is not None
        else (
            float(spec_dict["rth_k_per_w"])
            if (spec_dict and spec_dict.get("rth_k_per_w") is not None)
            else None
        )
    )
    eff_t_amb_c = (
        float(t_amb_c)
        if t_amb_c is not None
        else (
            float(spec_dict["t_amb_c"])
            if (spec_dict and spec_dict.get("t_amb_c") is not None)
            else (float(osdi_temp_k) - 273.15)
        )
    )
    eff_cth = (
        float(cth_j_per_k)
        if cth_j_per_k is not None
        else (
            float(spec_dict["cth_j_per_k"])
            if (spec_dict and spec_dict.get("cth_j_per_k") is not None)
            else 1.0e-7
        )
    )
    eff_foster = (
        [(float(a), float(b)) for a, b in foster_stages]
        if foster_stages is not None
        else (
            [(float(a), float(b)) for a, b in spec_dict["foster_stages"]]
            if (spec_dict and spec_dict.get("foster_stages"))
            else None
        )
    )
    eff_topo = str(
        spec_dict.get("thermal_topology", thermal_topology) if spec_dict else thermal_topology
    )
    thermal_active = eff_rth is not None and eff_rth > 0.0
    eff_temp_k = (
        (eff_t_amb_c + 273.15)
        if (t_amb_c is not None or thermal_active)
        else (
            float(spec_dict.get("osdi_temp_k", osdi_temp_k)) if spec_dict else float(osdi_temp_k)
        )
    )
    from rfauto_helm.config import coerce_bool

    eff_sh = bool(
        thermal_active
        or (
            coerce_bool(
                spec_dict.get("osdi_self_heating", osdi_self_heating),
                field="osdi_self_heating",
            )
            if spec_dict
            else bool(osdi_self_heating)
        )
    )

    eff_case = str(spec_dict.get("case", case)) if spec_dict else str(case)
    eff_f0 = _resolve_eff_f0_hz(f0_hz, spec_dict, default_hz=3.5e9)
    eff_h = int(
        n_harmonics
        if n_harmonics is not None
        else (spec_dict.get("n_harmonics", 5) if spec_dict else 5)
    )
    default_pin = 10.0 if eff_case == "diode_mixer_match" else 6.0
    eff_pin = float(
        pin_dbm
        if pin_dbm is not None
        else (spec_dict.get("pin_dbm", default_pin) if spec_dict else default_pin)
    )
    z0_ohm = float(spec_dict.get("z0_ohm", 50.0)) if spec_dict else 50.0
    v_gg = float(spec_dict.get("v_gg_dc", -0.30)) if spec_dict else -0.30
    v_dd = float(spec_dict.get("v_dd_dc", 5.00)) if spec_dict else 5.00
    v_bias = float(spec_dict.get("v_bias_dc", 0.35)) if spec_dict else 0.35
    r_dc_feed = float(spec_dict.get("r_dc_feed", 2.0)) if spec_dict else 2.0
    eff_z_bb = (
        float(z_bb_ohm)
        if z_bb_ohm is not None
        else (
            float(spec_dict["z_bb_ohm"])
            if (spec_dict and spec_dict.get("z_bb_ohm") is not None)
            else None
        )
    )
    if eff_z_bb is not None and (not math.isfinite(eff_z_bb) or eff_z_bb <= 0.0):
        raise ValueError(f"z_bb_ohm must be finite and > 0, got {eff_z_bb}")
    dev_overrides = dict(spec_dict.get("device_params") or {}) if spec_dict else {}
    dev_overrides.update(parsed_osdi_params)

    freqs_hz, phase_angles = build_single_tone_grid(eff_f0, eff_h)
    gamma_arr = (
        np.asarray(list(gammas), dtype=np.complex128)
        if gammas is not None
        else generate_smith_grid(gamma_max=gamma_max, n_rings=n_rings, n_angles=n_angles)
    )
    n_pts = int(gamma_arr.size)
    if n_pts == 0:
        raise ValueError("Load-pull gamma grid must be non-empty")

    if eff_case in ("doherty_pa_match", "balanced_pa_match") or (
        spec_dict is not None and spec_dict.get("devices")
    ):
        if str(pull_mode).strip().lower() != "load":
            raise ValueError(
                f"pull_mode={pull_mode!r} is not supported for multi-device / {eff_case!r} "
                "load-pull; only pull_mode='load' is implemented."
            )
        if two_tone_df_hz is not None or z_bb_ohm is not None:
            raise ValueError(
                f"Two-tone IMD3 / baseband impedance is not supported for "
                f"multi-device / {eff_case!r} load-pull."
            )
        if eff_osdi_lib is not None or eff_em_snp is not None or thermal_active:
            raise ValueError(
                f"--osdi-lib, --em-snp, and electro-thermal self-heating are not supported for "
                f"multi-device / {eff_case!r} load-pull."
            )
        return _run_dual_pa_or_multi_load_pull(
            eff_case,
            eff_f0,
            eff_h,
            eff_pin,
            pull_mode=pull_mode,
            gamma_max=gamma_max,
            n_rings=n_rings,
            n_angles=n_angles,
            gammas=gammas,
            z0_ohm=z0_ohm,
            tol_rel=tol_rel,
            spec_dict=spec_dict,
        )

    n_elec_ports = 1 if eff_case == "diode_mixer_match" else 2
    n_ports = n_elec_ports
    if thermal_active and n_elec_ports != 2 and not eff_osdi_lib:
        raise ValueError(
            "Electro-thermal self-heating (--rth-k-per-w) is currently supported only for "
            "2-port hemt_pa_match (angelov_hemt) or OSDI self-heating models, not 1-port "
            "diode_mixer_match."
        )
    et_active = bool(thermal_active and n_elec_ports == 2)
    n_hb_ports = 3 if et_active else n_elec_ports
    s_em_nom: np.ndarray | None = None
    y_in: np.ndarray | None = None
    y_out: np.ndarray | None = None
    y_shunt: np.ndarray | None = None
    has_custom_em = spec_dict is not None and ("y_em_re" in spec_dict or "s_em_re" in spec_dict)

    if eff_em_snp is not None:
        y_snp, s_snp, z0_ohm, _ = load_em_network_from_touchstone(eff_em_snp, freqs_hz)
        s_em_nom = s_snp
        if y_snp.shape[1] == 2:
            y_out = y_snp
        elif y_snp.shape[1] == 1 and n_ports == 1:
            y_shunt = y_snp[:, 0, 0]
        if n_ports == 2:
            m_in = build_prism_stripline_50ohm()
            y_in, _, _ = _eval_prism_y_and_dy(m_in, freqs_hz, vel=None)
    elif has_custom_em:
        assert spec_dict is not None
        k_req = int(freqs_hz.size)
        if "y_em_re" in spec_dict:
            yr_lp = np.asarray(spec_dict["y_em_re"], dtype=np.float64)
            yi_lp = np.asarray(spec_dict.get("y_em_im", np.zeros_like(yr_lp)), dtype=np.float64)
            y_custom = yr_lp + 1j * yi_lp
            try:
                s_cand_lp = yparam_to_sparam(y_custom, z0_ohm=z0_ohm)
                s_em_nom = s_cand_lp if bool(np.all(np.isfinite(s_cand_lp))) else None
            except (np.linalg.LinAlgError, ValueError):
                s_em_nom = None
        else:
            sr_lp = np.asarray(spec_dict["s_em_re"], dtype=np.float64)
            si_lp = np.asarray(spec_dict.get("s_em_im", np.zeros_like(sr_lp)), dtype=np.float64)
            s_em_nom = sr_lp + 1j * si_lp
            y_custom = sparam_to_yparam(s_em_nom, z0_ohm=z0_ohm)
        if (
            y_custom.ndim != 3
            or y_custom.shape[0] != k_req
            or y_custom.shape[1] != y_custom.shape[2]
        ):
            raise ValueError(
                f"Expected custom y_em/s_em shape ({k_req}, P, P), got {y_custom.shape}"
            )
        if y_custom.shape[1] == 2:
            y_out = y_custom
        elif y_custom.shape[1] == 1 and n_ports == 1:
            y_shunt = y_custom[:, 0, 0]
        else:
            raise ValueError(
                f"Custom y_em/s_em port count {y_custom.shape[1]} is incompatible with "
                f"load-pull case {eff_case!r} (n_ports={n_ports})"
            )
    elif use_output_network:
        m_cf, _ = build_prism_coupled_filter()
        y_cf, _, s_cf = _eval_prism_y_and_dy(m_cf, freqs_hz, vel=None)
        z0_ohm = float(m_cf.z0_ohms)
        s_em_nom = s_cf
        y_out = y_cf
        if n_ports == 2:
            m_in = build_prism_stripline_50ohm()
            y_in, _, _ = _eval_prism_y_and_dy(m_in, freqs_hz, vel=None)

    osdi_lib_str = str(eff_osdi_lib) if eff_osdi_lib is not None else None
    p_terms: list[int] | None = None
    g_terms: list[int] | None = None
    if osdi_lib_str:
        p_terms, g_terms, meta = resolve_osdi_terminal_mapping(
            osdi_lib_str,
            n_hb_ports,
            model_name=eff_osdi_model,
            port_terminals=eff_p_terms,
            grounded_terminals=eff_g_terms,
            self_heating=eff_sh,
        )
        device_kind_disp = f"osdi:{meta['name']}"
        rs_device_kind = "osdi"
        device_params = (
            _prepare_osdi_thermal_params(meta, dict(dev_overrides))
            if et_active
            else dict(dev_overrides)
        )
        base_rs = (
            [float(x) for x in spec_dict["r_series"]]
            if spec_dict and "r_series" in spec_dict
            else [0.0] * n_elec_ports
        )
        r_series = base_rs + ([0.0] if et_active and len(base_rs) == 2 else [])
    elif n_ports == 1:
        device_kind_disp = "shockley_diode"
        rs_device_kind = "shockley_diode"
        device_params = {**DEFAULT_SHOCKLEY_DIODE_PARAMS, **dev_overrides}
        r_series = [float(spec_dict.get("r_s", 4.0)) if spec_dict else 4.0]
    else:
        device_kind_disp = "angelov_hemt"
        rs_device_kind = "angelov_hemt"
        device_params = {**DEFAULT_ANGELOV_HEMT_PARAMS, **dev_overrides}
        if et_active:
            device_params["thermal_enabled"] = 1.0
        base_rs = (
            [float(x) for x in spec_dict["r_series"]]
            if spec_dict and "r_series" in spec_dict
            else [1.0, 0.5]
        )
        r_series = base_rs + ([0.0] if et_active and len(base_rs) == 2 else [])

    target_port = 0 if (pull_mode == "source" or n_ports == 1) else 1
    harmonic_bins = [1]
    n_bins = len(harmonic_bins)

    # Nominal embedding at Gamma = 0 for base matrices & DC accounting
    emb0 = embed_load_pull_point(
        freqs_hz,
        0.0 + 0.0j,
        y_in=y_in,
        y_out=y_out,
        y_shunt=y_shunt,
        pin_dbm=eff_pin,
        drive_bins=(1,),
        tuned_bins=harmonic_bins,
        pull_mode=pull_mode,
        v_gg_dc=v_gg,
        v_dd_dc=v_dd,
        z0_ohm=z0_ohm,
        r_dc_feed=r_dc_feed,
        n_ports=n_ports,
        v_bias_dc=v_bias,
    )
    if et_active and eff_rth is not None:
        emb0 = _augment_embed_with_thermal_port(
            emb0,
            freqs_hz,
            eff_rth,
            t_amb_c=eff_t_amb_c,
            cth_j_per_k=eff_cth,
            foster_stages=eff_foster,
            thermal_topology=eff_topo,
        )

    yd_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    yd_im = np.zeros((n_pts, n_bins), dtype=np.float64)
    dydr_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    dydr_im = np.zeros((n_pts, n_bins), dtype=np.float64)
    dydi_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    dydi_im = np.zeros((n_pts, n_bins), dtype=np.float64)
    ip_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    ip_im = np.zeros((n_pts, n_bins), dtype=np.float64)
    didr_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    didr_im = np.zeros((n_pts, n_bins), dtype=np.float64)
    didi_re = np.zeros((n_pts, n_bins), dtype=np.float64)
    didi_im = np.zeros((n_pts, n_bins), dtype=np.float64)

    hl_arr = np.zeros(n_pts, dtype=np.complex128)
    dhl_dre_arr = np.zeros(n_pts, dtype=np.complex128)
    dhl_dim_arr = np.zeros(n_pts, dtype=np.complex128)
    gl_arr = np.zeros(n_pts, dtype=np.float64)
    dgl_dre_arr = np.zeros(n_pts, dtype=np.float64)
    dgl_dim_arr = np.zeros(n_pts, dtype=np.float64)

    for idx, g_val in enumerate(gamma_arr):
        ep = embed_load_pull_point(
            freqs_hz,
            complex(g_val),
            y_in=y_in,
            y_out=y_out,
            y_shunt=y_shunt,
            pin_dbm=eff_pin,
            drive_bins=(1,),
            tuned_bins=harmonic_bins,
            pull_mode=pull_mode,
            v_gg_dc=v_gg,
            v_dd_dc=v_dd,
            z0_ohm=z0_ohm,
            r_dc_feed=r_dc_feed,
            n_ports=n_ports,
            v_bias_dc=v_bias,
        )
        for bi, b in enumerate(harmonic_bins):
            y_v = complex(ep["y_em"][b, target_port, target_port])
            dyr = complex(ep["d_y_em"]["gamma_re"][b, target_port, target_port])
            dyi = complex(ep["d_y_em"]["gamma_im"][b, target_port, target_port])
            i_v = complex(ep["i_src"][b, target_port])
            dir_v = complex(ep["d_i_src"]["gamma_re"][b, target_port])
            dii_v = complex(ep["d_i_src"]["gamma_im"][b, target_port])
            yd_re[idx, bi], yd_im[idx, bi] = y_v.real, y_v.imag
            dydr_re[idx, bi], dydr_im[idx, bi] = dyr.real, dyr.imag
            dydi_re[idx, bi], dydi_im[idx, bi] = dyi.real, dyi.imag
            ip_re[idx, bi], ip_im[idx, bi] = i_v.real, i_v.imag
            didr_re[idx, bi], didr_im[idx, bi] = dir_v.real, dir_v.imag
            didi_re[idx, bi], didi_im[idx, bi] = dii_v.real, dii_v.imag
        hl_arr[idx] = complex(ep["h_load"][1])
        dhl_dre_arr[idx] = complex(ep["d_h_load"]["gamma_re"][1])
        dhl_dim_arr[idx] = complex(ep["d_h_load"]["gamma_im"][1])
        gl_arr[idx] = float(ep["g_load"][1])
        dgl_dre_arr[idx] = float(ep["d_g_load"]["gamma_re"][1])
        dgl_dim_arr[idx] = float(ep["d_g_load"]["gamma_im"][1])

    raw = _helm_core.solve_hb_load_pull_rs(
        freqs_hz,
        phase_angles,
        np.ascontiguousarray(emb0["y_em"].real, dtype=np.float64),
        np.ascontiguousarray(emb0["y_em"].imag, dtype=np.float64),
        np.ascontiguousarray(emb0["i_src"].real, dtype=np.float64),
        np.ascontiguousarray(emb0["i_src"].imag, dtype=np.float64),
        rs_device_kind,
        device_params,
        r_series,
        target_port,
        harmonic_bins,
        np.ascontiguousarray(gamma_arr.real, dtype=np.float64),
        np.ascontiguousarray(gamma_arr.imag, dtype=np.float64),
        yd_re,
        yd_im,
        dydr_re,
        dydr_im,
        dydi_re,
        dydi_im,
        ip_re,
        ip_im,
        didr_re,
        didr_im,
        didi_re,
        didi_im,
        float(tol_rel),
        60,
        True,
        5,
        osdi_lib_str,
        eff_osdi_model,
        p_terms,
        g_terms,
        eff_temp_k,
    )

    v_ext_all = np.asarray(raw["v_ext_re"], dtype=np.float64) + 1j * np.asarray(
        raw["v_ext_im"], dtype=np.float64
    )
    dv_dre_all = np.asarray(raw["dv_ext_dre_re"], dtype=np.float64) + 1j * np.asarray(
        raw["dv_ext_dre_im"], dtype=np.float64
    )
    dv_dim_all = np.asarray(raw["dv_ext_dim_re"], dtype=np.float64) + 1j * np.asarray(
        raw["dv_ext_dim_im"], dtype=np.float64
    )
    conv_all = [bool(c) for c in raw["converged"]]
    rres_all = np.asarray(raw["rel_residual"], dtype=np.float64)
    iters_all = np.asarray(raw["newton_iters"], dtype=np.int64)

    load_port = int(emb0["load_port"])
    p_in_w = float(emb0["p_in_tone_w"])
    p_dc_const = float(emb0["p_dc_const"])
    p_dc_v_coeff = float(emb0["p_dc_v_coeff"])

    # Optional 2-tone IMD3 Load-Pull pass on the exact same Smith grid
    imd3_vals: list[float | None] = [None] * n_pts
    im3_lo_vals: list[float | None] = [None] * n_pts
    im3_hi_vals: list[float | None] = [None] * n_pts
    imd3_asym_vals: list[float | None] = [None] * n_pts
    dimd3_dre_vals: list[float | None] = [None] * n_pts
    dimd3_dim_vals: list[float | None] = [None] * n_pts
    conv2_all: list[bool] | None = None
    rres2_all: np.ndarray | None = None
    iters2_all: np.ndarray | None = None
    wall2_ms = 0.0
    if two_tone_df_hz is not None and two_tone_df_hz > 0.0:
        f2, ph2, _pairs, imap = build_two_tone_grid(eff_f0, float(two_tone_df_hz), max_order=3)
        y_in2: np.ndarray | None = None
        y_out2: np.ndarray | None = None
        if eff_em_snp is not None:
            y_s2, _, _, _ = load_em_network_from_touchstone(eff_em_snp, f2)
            if y_s2.shape[1] == 2:
                y_out2 = y_s2
            if n_ports == 2:
                y_in2, _, _ = _eval_prism_y_and_dy(build_prism_stripline_50ohm(), f2, vel=None)
        elif use_output_network:
            m_cf2, _ = build_prism_coupled_filter()
            y_out2, _, _ = _eval_prism_y_and_dy(m_cf2, f2, vel=None)
            if n_ports == 2:
                y_in2, _, _ = _eval_prism_y_and_dy(build_prism_stripline_50ohm(), f2, vel=None)

        bins2 = [imap["f1"], imap["f2"], imap["im3_lo"], imap["im3_hi"]]
        nb2 = len(bins2)
        emb2_0 = embed_load_pull_point(
            f2,
            0.0 + 0.0j,
            y_in=y_in2,
            y_out=y_out2,
            pin_dbm=eff_pin,
            drive_bins=(imap["f1"], imap["f2"]),
            tuned_bins=bins2,
            pull_mode=pull_mode,
            v_gg_dc=v_gg,
            v_dd_dc=v_dd,
            z0_ohm=z0_ohm,
            r_dc_feed=r_dc_feed,
            n_ports=n_ports,
            v_bias_dc=v_bias,
        )
        if eff_z_bb is not None and "bb_df" in imap:
            b_bb = imap["bb_df"]
            lp_bb = int(emb2_0["load_port"])
            emb2_0["y_em"][b_bb, lp_bb, lp_bb] = complex(1.0 / eff_z_bb, 0.0)
            emb2_0["g_load"][b_bb] = 1.0 / eff_z_bb
        if et_active and eff_rth is not None:
            emb2_0 = _augment_embed_with_thermal_port(
                emb2_0,
                f2,
                eff_rth,
                t_amb_c=eff_t_amb_c,
                cth_j_per_k=eff_cth,
                foster_stages=eff_foster,
                thermal_topology=eff_topo,
            )
        yd2_r = np.zeros((n_pts, nb2), dtype=np.float64)
        yd2_i = np.zeros((n_pts, nb2), dtype=np.float64)
        dyd2r_r = np.zeros((n_pts, nb2), dtype=np.float64)
        dyd2r_i = np.zeros((n_pts, nb2), dtype=np.float64)
        dyd2i_r = np.zeros((n_pts, nb2), dtype=np.float64)
        dyd2i_i = np.zeros((n_pts, nb2), dtype=np.float64)
        ip2_r = np.zeros((n_pts, nb2), dtype=np.float64)
        ip2_i = np.zeros((n_pts, nb2), dtype=np.float64)
        did2r_r = np.zeros((n_pts, nb2), dtype=np.float64)
        did2r_i = np.zeros((n_pts, nb2), dtype=np.float64)
        did2i_r = np.zeros((n_pts, nb2), dtype=np.float64)
        did2i_i = np.zeros((n_pts, nb2), dtype=np.float64)
        ep2_list: list[dict[str, Any]] = []
        for idx, g_val in enumerate(gamma_arr):
            ep2 = embed_load_pull_point(
                f2,
                complex(g_val),
                y_in=y_in2,
                y_out=y_out2,
                pin_dbm=eff_pin,
                drive_bins=(imap["f1"], imap["f2"]),
                tuned_bins=bins2,
                pull_mode=pull_mode,
                v_gg_dc=v_gg,
                v_dd_dc=v_dd,
                z0_ohm=z0_ohm,
                r_dc_feed=r_dc_feed,
                n_ports=n_ports,
                v_bias_dc=v_bias,
            )
            if eff_z_bb is not None and "bb_df" in imap:
                b_bb = imap["bb_df"]
                lp_bb = int(ep2["load_port"])
                ep2["y_em"][b_bb, lp_bb, lp_bb] = complex(1.0 / eff_z_bb, 0.0)
                ep2["g_load"][b_bb] = 1.0 / eff_z_bb
            ep2_list.append(ep2)
            for bi, b in enumerate(bins2):
                yv = complex(ep2["y_em"][b, target_port, target_port])
                dyr = complex(ep2["d_y_em"]["gamma_re"][b, target_port, target_port])
                dyi = complex(ep2["d_y_em"]["gamma_im"][b, target_port, target_port])
                iv = complex(ep2["i_src"][b, target_port])
                dirv = complex(ep2["d_i_src"]["gamma_re"][b, target_port])
                diiv = complex(ep2["d_i_src"]["gamma_im"][b, target_port])
                yd2_r[idx, bi], yd2_i[idx, bi] = yv.real, yv.imag
                dyd2r_r[idx, bi], dyd2r_i[idx, bi] = dyr.real, dyr.imag
                dyd2i_r[idx, bi], dyd2i_i[idx, bi] = dyi.real, dyi.imag
                ip2_r[idx, bi], ip2_i[idx, bi] = iv.real, iv.imag
                did2r_r[idx, bi], did2r_i[idx, bi] = dirv.real, dirv.imag
                did2i_r[idx, bi], did2i_i[idx, bi] = diiv.real, diiv.imag

        raw2 = _helm_core.solve_hb_load_pull_rs(
            f2,
            ph2,
            np.ascontiguousarray(emb2_0["y_em"].real, dtype=np.float64),
            np.ascontiguousarray(emb2_0["y_em"].imag, dtype=np.float64),
            np.ascontiguousarray(emb2_0["i_src"].real, dtype=np.float64),
            np.ascontiguousarray(emb2_0["i_src"].imag, dtype=np.float64),
            rs_device_kind,
            device_params,
            r_series,
            target_port,
            bins2,
            np.ascontiguousarray(gamma_arr.real, dtype=np.float64),
            np.ascontiguousarray(gamma_arr.imag, dtype=np.float64),
            yd2_r,
            yd2_i,
            dyd2r_r,
            dyd2r_i,
            dyd2i_r,
            dyd2i_i,
            ip2_r,
            ip2_i,
            did2r_r,
            did2r_i,
            did2i_r,
            did2i_i,
            float(tol_rel),
            60,
            True,
            5,
            osdi_lib_str,
            eff_osdi_model,
            p_terms,
            g_terms,
            eff_temp_k,
        )
        conv2_all = [bool(c) for c in raw2["converged"]]
        rres2_all = np.asarray(raw2["rel_residual"], dtype=np.float64)
        iters2_all = np.asarray(raw2["newton_iters"], dtype=np.int64)
        wall2_ms = float(raw2["wall_time_ms"])
        v2_all = np.asarray(raw2["v_ext_re"], dtype=np.float64) + 1j * np.asarray(
            raw2["v_ext_im"], dtype=np.float64
        )
        dv2r_all = np.asarray(raw2["dv_ext_dre_re"], dtype=np.float64) + 1j * np.asarray(
            raw2["dv_ext_dre_im"], dtype=np.float64
        )
        dv2i_all = np.asarray(raw2["dv_ext_dim_re"], dtype=np.float64) + 1j * np.asarray(
            raw2["dv_ext_dim_im"], dtype=np.float64
        )

        def _tone_p_and_d(
            idx_p: int, b: int
        ) -> tuple[float, float, float]:
            ep2 = ep2_list[idx_p]
            vv = complex(v2_all[idx_p, b, load_port])
            dvr = complex(dv2r_all[idx_p, b, load_port])
            dvi = complex(dv2i_all[idx_p, b, load_port])
            hl = complex(ep2["h_load"][b])
            dhlr = complex(ep2["d_h_load"]["gamma_re"][b])
            dhli = complex(ep2["d_h_load"]["gamma_im"][b])
            gl = float(ep2["g_load"][b])
            dglr = float(ep2["d_g_load"]["gamma_re"][b])
            dgli = float(ep2["d_g_load"]["gamma_im"][b])
            hl2 = hl.real * hl.real + hl.imag * hl.imag
            v2 = vv.real * vv.real + vv.imag * vv.imag
            pw = 0.5 * gl * hl2 * v2
            dpr = (
                0.5 * dglr * hl2 * v2
                + gl * (hl.real * dhlr.real + hl.imag * dhlr.imag) * v2
                + gl * hl2 * (vv.real * dvr.real + vv.imag * dvr.imag)
            )
            dpi = (
                0.5 * dgli * hl2 * v2
                + gl * (hl.real * dhli.real + hl.imag * dhli.imag) * v2
                + gl * hl2 * (vv.real * dvi.real + vv.imag * dvi.imag)
            )
            return pw, dpr, dpi

        for idx in range(n_pts):
            pf1, dpf1_r, dpf1_i = _tone_p_and_d(idx, imap["f1"])
            pf2, dpf2_r, dpf2_i = _tone_p_and_d(idx, imap["f2"])
            pi1, dpi1_r, dpi1_i = _tone_p_and_d(idx, imap["im3_lo"])
            pi2, dpi2_r, dpi2_i = _tone_p_and_d(idx, imap["im3_hi"])
            pf = 0.5 * (pf1 + pf2)
            pim = 0.5 * (pi1 + pi2)
            im3_lo_v = float(10.0 * math.log10(max(pi1, 1.0e-30) / max(pf1, 1.0e-30)))
            im3_hi_v = float(10.0 * math.log10(max(pi2, 1.0e-30) / max(pf2, 1.0e-30)))
            imd3_vals[idx] = float(10.0 * math.log10(max(pim, 1.0e-30) / max(pf, 1.0e-30)))
            im3_lo_vals[idx] = im3_lo_v
            im3_hi_vals[idx] = im3_hi_v
            imd3_asym_vals[idx] = float(im3_hi_v - im3_lo_v)
            dpf_r = 0.5 * (dpf1_r + dpf2_r)
            dpf_i = 0.5 * (dpf1_i + dpf2_i)
            dpim_r = 0.5 * (dpi1_r + dpi2_r)
            dpim_i = 0.5 * (dpi1_i + dpi2_i)
            dimd3_dre_vals[idx] = float(
                (10.0 / LN10) * (dpim_r / max(pim, 1.0e-30) - dpf_r / max(pf, 1.0e-30))
            )
            dimd3_dim_vals[idx] = float(
                (10.0 / LN10) * (dpim_i / max(pim, 1.0e-30) - dpf_i / max(pf, 1.0e-30))
            )

    points: list[dict[str, Any]] = []
    for idx in range(n_pts):
        g_val = complex(gamma_arr[idx])
        z_val = gamma_to_impedance(g_val, z0_ohm=z0_ohm)
        v1 = complex(v_ext_all[idx, 1, load_port])
        dv1_r = complex(dv_dre_all[idx, 1, load_port])
        dv1_i = complex(dv_dim_all[idx, 1, load_port])
        hl = complex(hl_arr[idx])
        dhl_r = complex(dhl_dre_arr[idx])
        dhl_i = complex(dhl_dim_arr[idx])
        gl = float(gl_arr[idx])
        dgl_r = float(dgl_dre_arr[idx])
        dgl_i = float(dgl_dim_arr[idx])

        hl2 = hl.real * hl.real + hl.imag * hl.imag
        v1_2 = v1.real * v1.real + v1.imag * v1.imag
        p1_w = 0.5 * gl * hl2 * v1_2
        dp1_dre = (
            0.5 * dgl_r * hl2 * v1_2
            + gl * (hl.real * dhl_r.real + hl.imag * dhl_r.imag) * v1_2
            + gl * hl2 * (v1.real * dv1_r.real + v1.imag * dv1_r.imag)
        )
        dp1_dim = (
            0.5 * dgl_i * hl2 * v1_2
            + gl * (hl.real * dhl_i.real + hl.imag * dhl_i.imag) * v1_2
            + gl * hl2 * (v1.real * dv1_i.real + v1.imag * dv1_i.imag)
        )

        p_dc_w = p_dc_const + p_dc_v_coeff * float(v_ext_all[idx, 0, load_port].real)
        dp_dc_dre = p_dc_v_coeff * float(dv_dre_all[idx, 0, load_port].real)
        dp_dc_dim = p_dc_v_coeff * float(dv_dim_all[idx, 0, load_port].real)

        p_out_dbm = _watts_to_dbm(p1_w)
        gain_db = p_out_dbm - eff_pin
        pae_pct = 100.0 * (p1_w - p_in_w) / p_dc_w if p_dc_w > 1.0e-12 else 0.0
        dpout_dre = (10.0 / (LN10 * max(p1_w, 1.0e-30))) * dp1_dre
        dpout_dim = (10.0 / (LN10 * max(p1_w, 1.0e-30))) * dp1_dim
        if p_dc_w > 1.0e-12:
            dpae_dre = (100.0 / p_dc_w) * dp1_dre - (
                100.0 * (p1_w - p_in_w) / (p_dc_w * p_dc_w)
            ) * dp_dc_dre
            dpae_dim = (100.0 / p_dc_w) * dp1_dim - (
                100.0 * (p1_w - p_in_w) / (p_dc_w * p_dc_w)
            ) * dp_dc_dim
        else:
            dpae_dre = 0.0
            dpae_dim = 0.0

        pt_rec: dict[str, Any] = {
            "index": idx,
            "gamma_re": float(g_val.real),
            "gamma_im": float(g_val.imag),
            "gamma_mag": float(abs(g_val)),
            "gamma_deg": float(math.degrees(math.atan2(g_val.imag, g_val.real))),
            "z_re_ohm": float(z_val.real),
            "z_im_ohm": float(z_val.imag),
            "p_out_dbm": float(p_out_dbm),
            "gain_db": float(gain_db),
            "pae_pct": float(pae_pct),
            "p_dc_w": float(p_dc_w),
            "d_pout_dbm_dre": float(dpout_dre),
            "d_pout_dbm_dim": float(dpout_dim),
            "d_pae_dre": float(dpae_dre),
            "d_pae_dim": float(dpae_dim),
            "imd3_dbc": imd3_vals[idx],
            "im3_lo_dbc": im3_lo_vals[idx],
            "im3_hi_dbc": im3_hi_vals[idx],
            "imd3_asymmetry_db": imd3_asym_vals[idx],
            "d_imd3_dre": dimd3_dre_vals[idx],
            "d_imd3_dim": dimd3_dim_vals[idx],
            "converged": bool(conv_all[idx]),
            "rel_residual": float(rres_all[idx]),
            "newton_iters": int(iters_all[idx]),
        }
        if conv2_all is not None and rres2_all is not None and iters2_all is not None:
            pt_rec["two_tone_converged"] = bool(conv2_all[idx])
            pt_rec["two_tone_rel_residual"] = float(rres2_all[idx])
            pt_rec["two_tone_newton_iters"] = int(iters2_all[idx])
        if et_active:
            dt_k = float(v_ext_all[idx, 0, 2].real)
            pt_rec["delta_t_k"] = dt_k
            pt_rec["t_j_c"] = float(eff_t_amb_c + dt_k)
            pt_rec["d_tj_dre"] = float(dv_dre_all[idx, 0, 2].real)
            pt_rec["d_tj_dim"] = float(dv_dim_all[idx, 0, 2].real)
        points.append(pt_rec)

    conv_pts = [pt for pt in points if pt["converged"]]
    pool = conv_pts if conv_pts else points
    best_pae = max(pool, key=lambda pt: float(pt["pae_pct"]))
    best_pout = max(pool, key=lambda pt: float(pt["p_out_dbm"]))

    thermal_summary: dict[str, Any] | None = None
    if et_active and eff_rth is not None:
        tjs = [float(pt["t_j_c"]) for pt in pool]
        dts = [float(pt["delta_t_k"]) for pt in pool]
        thermal_summary = {
            "rth_k_per_w": float(eff_rth),
            "t_amb_c": float(eff_t_amb_c),
            "cth_j_per_k": float(eff_cth),
            "thermal_topology": eff_topo,
            "max_t_j_c": float(max(tjs)),
            "min_t_j_c": float(min(tjs)),
            "max_delta_t_k": float(max(dts)),
            "t_j_at_opt_pae_c": float(best_pae["t_j_c"]),
            "t_j_at_opt_pout_c": float(best_pout["t_j_c"]),
        }

    opt_pae_d: dict[str, Any] = {
        "gamma_re": best_pae["gamma_re"],
        "gamma_im": best_pae["gamma_im"],
        "z_re_ohm": best_pae["z_re_ohm"],
        "z_im_ohm": best_pae["z_im_ohm"],
        "pae_pct": best_pae["pae_pct"],
        "p_out_dbm": best_pae["p_out_dbm"],
        "gain_db": best_pae["gain_db"],
    }
    opt_pout_d: dict[str, Any] = {
        "gamma_re": best_pout["gamma_re"],
        "gamma_im": best_pout["gamma_im"],
        "z_re_ohm": best_pout["z_re_ohm"],
        "z_im_ohm": best_pout["z_im_ohm"],
        "p_out_dbm": best_pout["p_out_dbm"],
        "pae_pct": best_pout["pae_pct"],
        "gain_db": best_pout["gain_db"],
    }
    if et_active:
        opt_pae_d["t_j_c"] = best_pae["t_j_c"]
        opt_pae_d["delta_t_k"] = best_pae["delta_t_k"]
        opt_pout_d["t_j_c"] = best_pout["t_j_c"]
        opt_pout_d["delta_t_k"] = best_pout["delta_t_k"]

    opt_imd3_d: dict[str, Any] | None = None
    two_tone_summary: dict[str, Any] | None = None
    if (
        two_tone_df_hz is not None
        and two_tone_df_hz > 0.0
        and conv2_all is not None
        and rres2_all is not None
        and iters2_all is not None
    ):
        pool2 = [
            pt
            for pt in points
            if pt["converged"] and pt.get("two_tone_converged", True) and pt["imd3_dbc"] is not None
        ]
        if not pool2:
            pool2 = [pt for pt in points if pt["imd3_dbc"] is not None]
        if pool2:
            best_imd3 = min(pool2, key=lambda pt: float(pt["imd3_dbc"]))
            opt_imd3_d = {
                "gamma_re": best_imd3["gamma_re"],
                "gamma_im": best_imd3["gamma_im"],
                "z_re_ohm": best_imd3["z_re_ohm"],
                "z_im_ohm": best_imd3["z_im_ohm"],
                "imd3_dbc": best_imd3["imd3_dbc"],
                "im3_lo_dbc": best_imd3["im3_lo_dbc"],
                "im3_hi_dbc": best_imd3["im3_hi_dbc"],
                "imd3_asymmetry_db": best_imd3["imd3_asymmetry_db"],
                "p_out_dbm": best_imd3["p_out_dbm"],
                "pae_pct": best_imd3["pae_pct"],
                "gain_db": best_imd3["gain_db"],
            }
            if et_active:
                opt_imd3_d["t_j_c"] = best_imd3["t_j_c"]
                opt_imd3_d["delta_t_k"] = best_imd3["delta_t_k"]
        asym_abs = [abs(float(v)) for v in imd3_asym_vals if v is not None]
        two_tone_summary = {
            "df_hz": float(two_tone_df_hz),
            "z_bb_ohm": eff_z_bb,
            "n_points": n_pts,
            "n_converged": int(sum(1 for c in conv2_all if c)),
            "all_converged": bool(all(conv2_all)),
            "max_rel_residual": float(np.max(rres2_all)),
            "total_newton_iters": int(np.sum(iters2_all)),
            "wall_time_ms": wall2_ms,
            "max_abs_imd3_asymmetry_db": float(max(asym_abs)) if asym_abs else 0.0,
            "memory_asymmetry_detected": bool(any(a > 1.0 for a in asym_abs)),
        }

    eff_n_conv = (
        int(sum(1 for c1, c2 in zip(conv_all, conv2_all, strict=True) if c1 and c2))
        if conv2_all is not None
        else int(sum(1 for c in conv_all if c))
    )
    eff_all_conv = bool(all(conv_all) and (conv2_all is None or all(conv2_all)))
    eff_max_rres = (
        max(float(np.max(rres_all)), float(np.max(rres2_all)))
        if rres2_all is not None
        else float(np.max(rres_all))
    )
    wall1_ms = float(raw["wall_time_ms"])

    out_lp: dict[str, Any] = {
        "case": eff_case,
        "device_kind": device_kind_disp,
        "pull_mode": pull_mode,
        "f0_hz": eff_f0,
        "n_harmonics": eff_h,
        "pin_dbm": eff_pin,
        "z0_ohm": z0_ohm,
        "gamma_max": float(np.max(np.abs(gamma_arr))),
        "n_rings": int(n_rings),
        "n_angles": int(n_angles),
        "n_points": n_pts,
        "n_converged": eff_n_conv,
        "all_converged": eff_all_conv,
        "max_rel_residual": eff_max_rres,
        "max_abs_lim_rhs": float(raw["max_abs_lim_rhs"]),
        "n_internal_nodes": int(raw["n_internal_nodes"]),
        "wall_time_ms": wall1_ms + wall2_ms,
        "single_tone_wall_time_ms": wall1_ms,
        "two_tone_wall_time_ms": wall2_ms,
        "freqs_hz": freqs_hz,
        "s_em_nominal": s_em_nom,
        "thermal_summary": thermal_summary,
        "opt_pae": opt_pae_d,
        "opt_pout": opt_pout_d,
        "opt_imd3": opt_imd3_d,
        "two_tone_summary": two_tone_summary,
        "points": points,
    }
    out_lp["load_pull_receipt"] = build_load_pull_receipt(out_lp)
    return out_lp


def _build_dual_pa_network(
    case_name: str,
    freqs_hz: np.ndarray,
    pin_dbm: float,
    *,
    z0_ohm: float = 50.0,
    spec_dict: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[float], dict[str, Any]]:
    """Build 5-port (`0=G1, 1=D1, 2=G2, 3=D2, 4=RF_OUT`) network & dual Angelov HEMT specs."""
    k_freqs = int(freqs_hz.size)
    f0 = float(freqs_hz[1]) if k_freqs > 1 else 3.5e9
    n_ports = 5
    y_em = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
    i_src = np.zeros((k_freqs, n_ports), dtype=np.complex128)

    v_dd = float(spec_dict.get("v_dd_dc", 5.0)) if spec_dict else 5.0
    v_gg_main = float(spec_dict.get("v_gg_dc", -0.30)) if spec_dict else -0.30
    v_gg_aux = -0.75 if case_name == "doherty_pa_match" else v_gg_main
    r_dc_feed = float(spec_dict.get("r_dc_feed", 2.0)) if spec_dict else 2.0
    r_gate = 50.0
    g_dc = 1.0 / r_dc_feed
    g_gate = 1.0 / r_gate
    z_load_nom = 25.0 if case_name == "doherty_pa_match" else float(z0_ohm)
    g_load_nom = 1.0 / z_load_nom

    # DC bias anchor (k = 0)
    y_em[0, 0, 0] = g_gate
    y_em[0, 1, 1] = g_dc
    y_em[0, 2, 2] = g_gate
    y_em[0, 3, 3] = g_dc
    y_em[0, 4, 4] = 1.0e-3  # bleed resistor prevents floating output node at DC
    i_src[0, 0] = v_gg_main * g_gate
    i_src[0, 1] = v_dd * g_dc
    i_src[0, 2] = v_gg_aux * g_gate
    i_src[0, 3] = v_dd * g_dc

    # RF combining network (k >= 1)
    inv_z0 = 1.0 / float(z0_ohm)
    if case_name == "doherty_pa_match":
        y_c = 1.0 / 50.0
        g_aux_comb = 1.0 / 2.0
        for k in range(1, k_freqs):
            theta = 0.5 * math.pi * (float(freqs_hz[k]) / max(f0, 1.0))
            gl = complex(0.02, theta)
            coth_gl = np.cosh(gl) / np.sinh(gl)
            csch_gl = 1.0 / np.sinh(gl)
            y_em[k, 0, 0] = inv_z0
            y_em[k, 2, 2] = inv_z0
            # Quarter-wave impedance inverter between D_main (1) and RF_OUT (4)
            y_em[k, 1, 1] += y_c * coth_gl
            y_em[k, 4, 4] += y_c * coth_gl + g_load_nom
            y_em[k, 1, 4] -= y_c * csch_gl
            y_em[k, 4, 1] -= y_c * csch_gl
            # Low-loss combiner coupling between D_aux (3) and RF_OUT (4)
            y_em[k, 3, 3] += g_aux_comb
            y_em[k, 4, 4] += g_aux_comb
            y_em[k, 3, 4] -= g_aux_comb
            y_em[k, 4, 3] -= g_aux_comb
    else:
        # Balanced PA: exact frequency-dispersive 4-port 90° branch-line hybrid coupler
        # (series arms Y_s = sqrt(2)*Y0, shunt arms Y_p = Y0, theta(f) = (pi/2)*(f/f0),
        # ISO port 3 terminated in matched Z0 and Schur-reduced to ports (D1=1, D2=3, OUT=4)).
        y0_hyb = 1.0 / float(z0_ohm)
        ys_hyb = math.sqrt(2.0) * y0_hyb
        yp_hyb = y0_hyb
        idx3 = (1, 3, 4)
        for k in range(1, k_freqs):
            ratio = max(float(freqs_hz[k]) / max(f0, 1.0), 1.0e-6)
            gl_h = complex(0.002 * math.sqrt(ratio), 0.5 * math.pi * ratio)
            sh_h = np.sinh(gl_h)
            coth_h = np.cosh(gl_h) / sh_h
            csch_h = 1.0 / sh_h
            # Nodes: 0=D1, 1=D2, 2=OUT, 3=ISO
            y4 = np.zeros((4, 4), dtype=np.complex128)
            for a_n, b_n, yc in ((0, 2, ys_hyb), (1, 3, ys_hyb), (0, 1, yp_hyb), (2, 3, yp_hyb)):
                y4[a_n, a_n] += yc * coth_h
                y4[b_n, b_n] += yc * coth_h
                y4[a_n, b_n] -= yc * csch_h
                y4[b_n, a_n] -= yc * csch_h
            y_ii = y4[3, 3] + y0_hyb
            y3 = y4[:3, :3] - np.outer(y4[:3, 3], y4[3, :3]) / y_ii
            y_em[k, 0, 0] = inv_z0
            y_em[k, 2, 2] = inv_z0
            for a_i, pa in enumerate(idx3):
                for b_i, pb in enumerate(idx3):
                    y_em[k, pa, pb] += y3[a_i, b_i]
            y_em[k, 4, 4] += g_load_nom

    # Equal 3 dB split RF drive with exact quadrature phasing
    p_tot_w = _power_dbm_to_watts(pin_dbm)
    i_branch = math.sqrt(8.0 * (0.5 * p_tot_w) / float(z0_ohm))
    if k_freqs > 1:
        i_src[1, 0] = i_branch
        i_src[1, 2] = -1.0j * i_branch if case_name == "doherty_pa_match" else 1.0j * i_branch

    dev_params = dict(DEFAULT_ANGELOV_HEMT_PARAMS)
    if spec_dict and spec_dict.get("device_params"):
        dev_params.update({str(k): float(v) for k, v in spec_dict["device_params"].items()})
    devices = [
        {"device_kind": "angelov_hemt", "node_map": [0, 1], "params": dict(dev_params)},
        {"device_kind": "angelov_hemt", "node_map": [2, 3], "params": dict(dev_params)},
    ]
    r_series = (
        [float(x) for x in spec_dict["r_series"]]
        if (spec_dict and "r_series" in spec_dict and len(spec_dict["r_series"]) == n_ports)
        else [1.0, 0.5, 1.0, 0.5, 0.0]
    )
    meta = {
        "load_port": 4,
        "z_load_nom": z_load_nom,
        "g_load": np.array(
            [1.0e-3] + [g_load_nom] * max(k_freqs - 1, 0), dtype=np.float64
        ),
        "p_in_tone_w": p_tot_w,
        "p_dc_const": float(2.0 * v_dd * v_dd * g_dc),
        "v_dd": v_dd,
        "g_dc": g_dc,
    }
    return y_em, i_src, devices, r_series, meta


def _run_dual_pa_hb_case(
    case_name: str,
    f0_hz: float,
    n_harmonics: int,
    pin_dbm: float,
    *,
    z0_ohm: float = 50.0,
    pin_sweep: Sequence[float] | None = None,
    tol_rel: float = 1.0e-11,
    use_source_stepping: bool = True,
    use_anderson: bool = True,
    spec_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run built-in multi-device Doherty or Balanced PA Harmonic Balance."""
    freqs_hz, phase_angles = build_single_tone_grid(f0_hz, n_harmonics)
    y_em, i_src, devices, r_series, meta = _build_dual_pa_network(
        case_name, freqs_hz, pin_dbm, z0_ohm=z0_ohm, spec_dict=spec_dict
    )
    raw_m = solve_multi_device_hb(
        freqs_hz,
        phase_angles,
        y_em,
        i_src,
        devices,
        r_series=r_series,
        tol_rel=tol_rel,
        use_source_stepping=use_source_stepping,
        use_anderson=use_anderson,
    )
    res = HBResult(
        freqs_hz=freqs_hz,
        v_ext=raw_m["v_ext"],
        v_int=raw_m["v_int"],
        i_nl=raw_m["i_nl"],
        x_vec=np.asarray(raw_m["x_vec"], dtype=np.float64),
        residual_vec=np.asarray(raw_m["residual_vec"], dtype=np.float64),
        j_hb=np.asarray(raw_m["j_hb"], dtype=np.float64),
        j_nl=np.asarray(raw_m["j_nl"], dtype=np.float64),
        r_series=np.asarray(r_series, dtype=np.float64),
        converged=bool(raw_m["converged"]),
        residual_norm=float(raw_m["residual_norm"]),
        rel_residual=float(raw_m["rel_residual"]),
        newton_iters=int(raw_m["newton_iters"]),
        anderson_accepts=int(raw_m["anderson_accepts"]),
        source_steps_taken=int(raw_m["source_steps_taken"]),
        wall_time_ms=float(raw_m["wall_time_ms"]),
        continuation_strategy=str(raw_m["continuation_strategy"]),
        has_dc_anchor=True,
        max_abs_lim_rhs=float(raw_m.get("max_abs_lim_rhs", 0.0)),
        n_internal_nodes=int(raw_m.get("n_internal_nodes", 0)),
    )
    lp = int(meta["load_port"])
    g_l = float(meta["g_load"][1]) if freqs_hz.size > 1 else 1.0 / z0_ohm
    v1_out = complex(res.v_ext[1, lp]) if freqs_hz.size > 1 else 0.0j
    p_out_w = 0.5 * g_l * (v1_out.real * v1_out.real + v1_out.imag * v1_out.imag)
    v2_out = complex(res.v_ext[2, lp]) if freqs_hz.size > 2 else 0.0j
    v3_out = complex(res.v_ext[3, lp]) if freqs_hz.size > 3 else 0.0j
    h2_w = 0.5 * g_l * (v2_out.real * v2_out.real + v2_out.imag * v2_out.imag)
    h3_w = 0.5 * g_l * (v3_out.real * v3_out.real + v3_out.imag * v3_out.imag)
    p_in_w = float(meta["p_in_tone_w"])
    v_dd = float(meta["v_dd"])
    g_dc = float(meta["g_dc"])
    p_dc_w = float(
        meta["p_dc_const"]
        - v_dd * g_dc * (float(res.v_ext[0, 1].real) + float(res.v_ext[0, 3].real))
    )
    p_out_dbm = _watts_to_dbm(p_out_w)
    gain_db = p_out_dbm - pin_dbm
    pae_pct = 100.0 * (p_out_w - p_in_w) / p_dc_w if p_dc_w > 1e-12 else 0.0

    metrics: dict[str, Any] = {
        "p_in_dbm": float(pin_dbm),
        "p_out_dbm": float(p_out_dbm),
        "p_out_w": float(p_out_w),
        "gain_db": float(gain_db),
        "p_dc_w": float(p_dc_w),
        "pae_pct": float(pae_pct),
        "h2_dbm": _watts_to_dbm(h2_w) if h2_w > 0.0 else -300.0,
        "h3_dbm": _watts_to_dbm(h3_w) if h3_w > 0.0 else -300.0,
        "p1db_dbm": None,
        "p_in_1db_dbm": None,
        "imd3_dbc": None,
        "v_dc_v": [float(res.v_ext[0, p].real) for p in range(res.v_ext.shape[1])],
        "i_dc_a": [float(res.i_nl[0, p].real) for p in range(res.i_nl.shape[1])],
    }
    pin_sweep_out: dict[str, Any] | None = None
    if pin_sweep:
        rows = []
        v_warm: np.ndarray | None = res.v_int
        for pw in pin_sweep:
            _, i_sw, _, _, _ = _build_dual_pa_network(
                case_name, freqs_hz, float(pw), z0_ohm=z0_ohm, spec_dict=spec_dict
            )
            rm_sw = solve_multi_device_hb(
                freqs_hz, phase_angles, y_em, i_sw, devices,
                r_series=r_series, v_init=v_warm, tol_rel=tol_rel,
            )
            v_warm = rm_sw["v_int"]
            vo_sw = complex(rm_sw["v_ext"][1, lp])
            po_sw = 0.5 * g_l * (vo_sw.real**2 + vo_sw.imag**2)
            pdc_sw = float(
                meta["p_dc_const"]
                - v_dd
                * g_dc
                * (float(rm_sw["v_ext"][0, 1].real) + float(rm_sw["v_ext"][0, 3].real))
            )
            pi_sw = _power_dbm_to_watts(float(pw))
            po_dbm_sw = _watts_to_dbm(po_sw)
            rows.append(
                {
                    "p_in_dbm": float(pw),
                    "p_out_dbm": float(po_dbm_sw),
                    "gain_db": float(po_dbm_sw - float(pw)),
                    "pae_pct": float(100.0 * (po_sw - pi_sw) / pdc_sw if pdc_sw > 1e-12 else 0.0),
                    "rel_residual": float(rm_sw["rel_residual"]),
                }
            )
        pin_sweep_out = {"sweep": rows, "p_out_1db_dbm": None, "p_in_1db_dbm": None}

    try:
        s_nom = yparam_to_sparam(y_em, z0_ohm=z0_ohm)
    except (np.linalg.LinAlgError, ValueError):
        s_nom = None

    # Exact single-solve multi-device adjoint gradients for Doherty / Balanced PA
    layout_grads: dict[str, dict[str, float]] = {
        "d_pae_dp": {},
        "d_pout_dbm_dp": {},
        "d_p1db_dp": {},
        "d_imd3_dp": {},
    }
    if res.converged and freqs_hz.size > 1 and abs(res.max_abs_lim_rhs) <= 1.0e-15:
        k_freqs = int(freqs_hz.size)
        n_ports = int(res.v_ext.shape[1])
        n_u = 1 + 2 * (k_freqs - 1)
        n_tot = int(res.j_hb.shape[0])
        dg_p1_dv = np.zeros(n_tot, dtype=np.float64)
        dg_p1_dv[lp * n_u + 1] = g_l * float(v1_out.real)
        dg_p1_dv[lp * n_u + 2] = g_l * float(v1_out.imag)
        dg_pdc_dv = np.zeros(n_tot, dtype=np.float64)
        dg_pdc_dv[1 * n_u] = -v_dd * g_dc
        dg_pdc_dv[3 * n_u] = -v_dd * g_dc
        dg_cols_dx = _map_dg_dvext_to_dg_dx(
            np.column_stack([dg_p1_dv, dg_pdc_dv]), res.j_nl, res.r_series, k_freqs
        )
        lam_cols = np.asarray(
            _helm_core.solve_hb_adjoint_rs(
                np.ascontiguousarray(res.j_hb, dtype=np.float64),
                np.ascontiguousarray(dg_cols_dx, dtype=np.float64),
            ),
            dtype=np.float64,
        )
        lam_p1 = lam_cols[:, 0]
        lam_pdc = lam_cols[:, 1]
        g_gate = 1.0 / 50.0
        zero_y = np.zeros((k_freqs, n_ports, n_ports), dtype=np.complex128)
        zero_i = np.zeros((k_freqs, n_ports), dtype=np.complex128)
        d_y_load = np.zeros_like(zero_y)
        d_y_load[1:, lp, lp] = 1.0
        d_i_vgg_main = np.zeros_like(zero_i)
        d_i_vgg_main[0, 0] = g_gate
        d_i_vgg_aux = np.zeros_like(zero_i)
        d_i_vgg_aux[0, 2] = g_gate
        d_i_vdd = np.zeros_like(zero_i)
        d_i_vdd[0, 1] = g_dc
        d_i_vdd[0, 3] = g_dc
        v1_mag2 = float(v1_out.real * v1_out.real + v1_out.imag * v1_out.imag)
        v_d_sum = float(res.v_ext[0, 1].real + res.v_ext[0, 3].real)
        param_specs = [
            ("load_g_s", d_y_load, zero_i, 0.5 * v1_mag2, 0.0),
            ("v_gg_main_v", zero_y, d_i_vgg_main, 0.0, 0.0),
            ("v_gg_aux_v", zero_y, d_i_vgg_aux, 0.0, 0.0),
            ("v_dd_dc_v", zero_y, d_i_vdd, 0.0, float(4.0 * v_dd * g_dc - g_dc * v_d_sum)),
        ]
        for pname, dy_p, di_p, exp_p1, exp_pdc in param_specs:
            df_dp = _pack_df_dp_vec(res.v_ext, dy_p, di_p, n_tot=n_tot)
            dp1_dp = float(exp_p1 - np.sum(lam_p1 * df_dp))
            dpdc_dp = float(exp_pdc - np.sum(lam_pdc * df_dp))
            dpout_dbm = float((10.0 / (LN10 * max(p_out_w, 1.0e-30))) * dp1_dp)
            layout_grads["d_pout_dbm_dp"][pname] = dpout_dbm
            if p_dc_w > 1.0e-12:
                layout_grads["d_pae_dp"][pname] = float(
                    (100.0 / p_dc_w) * dp1_dp
                    - (100.0 * (p_out_w - p_in_w) / (p_dc_w * p_dc_w)) * dpdc_dp
                )
            else:
                layout_grads["d_pae_dp"][pname] = 0.0

    out: dict[str, Any] = {
        "case": case_name,
        "device_kind": "multi_device:2x_angelov_hemt",
        "devices": devices,
        "y_em": y_em,
        "f0_hz": float(f0_hz),
        "n_harmonics": int(n_harmonics),
        "has_dc_anchor": True,
        "converged": res.converged,
        "residual_norm": res.residual_norm,
        "rel_residual": res.rel_residual,
        "max_abs_lim_rhs": res.max_abs_lim_rhs,
        "n_internal_nodes": res.n_internal_nodes,
        "newton_iters": res.newton_iters,
        "anderson_accepts": res.anderson_accepts,
        "source_steps_taken": res.source_steps_taken,
        "wall_time_ms": res.wall_time_ms,
        "continuation_strategy": res.continuation_strategy,
        "freqs_hz": freqs_hz,
        "s_em_nominal": s_nom,
        "z0_ohm": float(z0_ohm),
        "load_port": lp,
        "result": res,
        "metrics": metrics,
        "layout_adjoint_gradients": layout_grads,
        "pin_sweep": pin_sweep_out,
        "two_tone": None,
    }
    out["hb_receipt"] = build_hb_receipt(out)
    return out


def _run_dual_pa_or_multi_load_pull(
    case_name: str,
    f0_hz: float,
    n_harmonics: int,
    pin_dbm: float,
    *,
    pull_mode: str = "load",
    gamma_max: float = 0.80,
    n_rings: int = 3,
    n_angles: int = 8,
    gammas: Sequence[complex] | None = None,
    z0_ohm: float = 50.0,
    tol_rel: float = 1.0e-11,
    spec_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run multi-device Load-Pull on `doherty_pa_match`, `balanced_pa_match`, or custom devices."""
    freqs_hz, phase_angles = build_single_tone_grid(f0_hz, n_harmonics)
    k_freqs = int(freqs_hz.size)
    gamma_arr = (
        np.asarray(list(gammas), dtype=np.complex128)
        if gammas is not None
        else generate_smith_grid(gamma_max=gamma_max, n_rings=n_rings, n_angles=n_angles)
    )
    n_pts = int(gamma_arr.size)

    if spec_dict is not None and spec_dict.get("devices") and (
        "y_em_re" in spec_dict or "s_em_re" in spec_dict
    ):
        if "y_em_re" in spec_dict:
            y_base = np.asarray(spec_dict["y_em_re"], dtype=np.float64) + 1j * np.asarray(
                spec_dict.get("y_em_im", np.zeros_like(spec_dict["y_em_re"])), dtype=np.float64
            )
        else:
            s_c = np.asarray(spec_dict["s_em_re"], dtype=np.float64) + 1j * np.asarray(
                spec_dict.get("s_em_im", np.zeros_like(spec_dict["s_em_re"])), dtype=np.float64
            )
            y_base = sparam_to_yparam(s_c, z0_ohm=z0_ohm)
        n_ports = int(y_base.shape[1])
        i_base = np.zeros((k_freqs, n_ports), dtype=np.complex128)
        if "i_src_re" in spec_dict:
            i_base = np.asarray(spec_dict["i_src_re"], dtype=np.float64) + 1j * np.asarray(
                spec_dict.get("i_src_im", np.zeros_like(spec_dict["i_src_re"])), dtype=np.float64
            )
        devices = [dict(d) for d in spec_dict["devices"]]
        r_series = [float(x) for x in spec_dict.get("r_series", [0.0] * n_ports)]
        target_port = int(spec_dict.get("load_port", n_ports - 1))
        z_load_nom = float(z0_ohm)
        p_in_w = _power_dbm_to_watts(pin_dbm)
        p_dc_const = 0.0
        v_dd = 0.0
        g_dc = 0.0
        dev_kind_disp = "multi_device"
    else:
        y_base, i_base, devices, r_series, meta = _build_dual_pa_network(
            case_name, freqs_hz, pin_dbm, z0_ohm=z0_ohm, spec_dict=spec_dict
        )
        target_port = int(meta["load_port"])
        z_load_nom = float(meta["z_load_nom"])
        p_in_w = float(meta["p_in_tone_w"])
        p_dc_const = float(meta["p_dc_const"])
        v_dd = float(meta["v_dd"])
        g_dc = float(meta["g_dc"])
        dev_kind_disp = "multi_device:2x_angelov_hemt"

    # Remove nominal load conductance on target_port at fundamental k=1 before sweeping Gamma_L
    y_no_load_1 = complex(y_base[1, target_port, target_port]) - (1.0 / z_load_nom)
    y_diag = np.zeros((n_pts, 1), dtype=np.complex128)
    dy_dre = np.zeros((n_pts, 1), dtype=np.complex128)
    dy_dim = np.zeros((n_pts, 1), dtype=np.complex128)
    i_port = np.full((n_pts, 1), complex(i_base[1, target_port]), dtype=np.complex128)
    di_z = np.zeros((n_pts, 1), dtype=np.complex128)
    g_l_arr = np.zeros(n_pts, dtype=np.float64)
    for idx, g_val in enumerate(gamma_arr):
        y_g, dyg_r, dyg_i = gamma_to_admittance(complex(g_val), z0_ohm=z_load_nom)
        y_diag[idx, 0] = y_no_load_1 + y_g
        dy_dre[idx, 0] = dyg_r
        dy_dim[idx, 0] = dyg_i
        g_l_arr[idx] = float(y_g.real)

    raw = _helm_core.solve_hb_load_pull_rs(
        freqs_hz,
        phase_angles,
        np.ascontiguousarray(y_base.real, dtype=np.float64),
        np.ascontiguousarray(y_base.imag, dtype=np.float64),
        np.ascontiguousarray(i_base.real, dtype=np.float64),
        np.ascontiguousarray(i_base.imag, dtype=np.float64),
        "angelov_hemt",
        {},
        r_series,
        target_port,
        [1],
        np.ascontiguousarray(gamma_arr.real, dtype=np.float64),
        np.ascontiguousarray(gamma_arr.imag, dtype=np.float64),
        np.ascontiguousarray(y_diag.real, dtype=np.float64),
        np.ascontiguousarray(y_diag.imag, dtype=np.float64),
        np.ascontiguousarray(dy_dre.real, dtype=np.float64),
        np.ascontiguousarray(dy_dre.imag, dtype=np.float64),
        np.ascontiguousarray(dy_dim.real, dtype=np.float64),
        np.ascontiguousarray(dy_dim.imag, dtype=np.float64),
        np.ascontiguousarray(i_port.real, dtype=np.float64),
        np.ascontiguousarray(i_port.imag, dtype=np.float64),
        di_z.real.copy(),
        di_z.imag.copy(),
        di_z.real.copy(),
        di_z.imag.copy(),
        float(tol_rel),
        60,
        True,
        5,
        None,
        None,
        None,
        None,
        300.15,
        devices,
    )
    v_ext_all = np.asarray(raw["v_ext_re"], dtype=np.float64) + 1j * np.asarray(
        raw["v_ext_im"], dtype=np.float64
    )
    dv_dre_all = np.asarray(raw["dv_ext_dre_re"], dtype=np.float64) + 1j * np.asarray(
        raw["dv_ext_dre_im"], dtype=np.float64
    )
    dv_dim_all = np.asarray(raw["dv_ext_dim_re"], dtype=np.float64) + 1j * np.asarray(
        raw["dv_ext_dim_im"], dtype=np.float64
    )
    conv_all = [bool(c) for c in raw["converged"]]
    rres_all = np.asarray(raw["rel_residual"], dtype=np.float64)
    iters_all = np.asarray(raw["newton_iters"], dtype=np.int64)

    points: list[dict[str, Any]] = []
    for idx in range(n_pts):
        g_val = complex(gamma_arr[idx])
        z_val = gamma_to_impedance(g_val, z0_ohm=z_load_nom)
        v1 = complex(v_ext_all[idx, 1, target_port])
        dv1_r = complex(dv_dre_all[idx, 1, target_port])
        dv1_i = complex(dv_dim_all[idx, 1, target_port])
        v1_sq = v1.real * v1.real + v1.imag * v1.imag
        p1_w = 0.5 * g_l_arr[idx] * v1_sq
        dp1_dre = 0.5 * float(dy_dre[idx, 0].real) * v1_sq + g_l_arr[idx] * (
            v1.real * dv1_r.real + v1.imag * dv1_r.imag
        )
        dp1_dim = 0.5 * float(dy_dim[idx, 0].real) * v1_sq + g_l_arr[idx] * (
            v1.real * dv1_i.real + v1.imag * dv1_i.imag
        )
        dpout_dre = float((10.0 / (LN10 * max(p1_w, 1.0e-30))) * dp1_dre)
        dpout_dim = float((10.0 / (LN10 * max(p1_w, 1.0e-30))) * dp1_dim)
        p_dc_w = (
            float(
                p_dc_const
                - v_dd
                * g_dc
                * (float(v_ext_all[idx, 0, 1].real) + float(v_ext_all[idx, 0, 3].real))
            )
            if p_dc_const > 0.0
            else 0.0
        )
        if p_dc_w > 1.0e-12:
            dpdc_dre = -v_dd * g_dc * (
                float(dv_dre_all[idx, 0, 1].real) + float(dv_dre_all[idx, 0, 3].real)
            )
            dpdc_dim = -v_dd * g_dc * (
                float(dv_dim_all[idx, 0, 1].real) + float(dv_dim_all[idx, 0, 3].real)
            )
            dpae_dre = float(
                (100.0 / p_dc_w) * dp1_dre
                - (100.0 * (p1_w - p_in_w) / (p_dc_w * p_dc_w)) * dpdc_dre
            )
            dpae_dim = float(
                (100.0 / p_dc_w) * dp1_dim
                - (100.0 * (p1_w - p_in_w) / (p_dc_w * p_dc_w)) * dpdc_dim
            )
        else:
            dpae_dre = 0.0
            dpae_dim = 0.0
        p_out_dbm = _watts_to_dbm(p1_w)
        pae_pct = 100.0 * (p1_w - p_in_w) / p_dc_w if p_dc_w > 1e-12 else 0.0
        points.append(
            {
                "index": idx,
                "gamma_re": float(g_val.real),
                "gamma_im": float(g_val.imag),
                "gamma_mag": float(abs(g_val)),
                "gamma_deg": float(math.degrees(math.atan2(g_val.imag, g_val.real))),
                "z_re_ohm": float(z_val.real),
                "z_im_ohm": float(z_val.imag),
                "p_out_dbm": float(p_out_dbm),
                "gain_db": float(p_out_dbm - pin_dbm),
                "pae_pct": float(pae_pct),
                "p_dc_w": float(p_dc_w),
                "d_pout_dbm_dre": dpout_dre,
                "d_pout_dbm_dim": dpout_dim,
                "d_pae_dre": dpae_dre,
                "d_pae_dim": dpae_dim,
                "imd3_dbc": None,
                "converged": bool(conv_all[idx]),
                "rel_residual": float(rres_all[idx]),
                "newton_iters": int(iters_all[idx]),
            }
        )
    conv_pts = [pt for pt in points if pt["converged"]] or points
    best_pae = max(conv_pts, key=lambda pt: float(pt["pae_pct"]))
    best_pout = max(conv_pts, key=lambda pt: float(pt["p_out_dbm"]))
    try:
        s_nom = yparam_to_sparam(y_base, z0_ohm=z0_ohm)
    except (np.linalg.LinAlgError, ValueError):
        s_nom = None
    out_lp: dict[str, Any] = {
        "case": case_name,
        "device_kind": dev_kind_disp,
        "pull_mode": pull_mode,
        "f0_hz": float(f0_hz),
        "n_harmonics": int(n_harmonics),
        "pin_dbm": float(pin_dbm),
        "z0_ohm": float(z_load_nom),
        "gamma_max": float(np.max(np.abs(gamma_arr))),
        "n_rings": int(n_rings),
        "n_angles": int(n_angles),
        "n_points": n_pts,
        "n_converged": int(sum(1 for c in conv_all if c)),
        "all_converged": bool(all(conv_all)),
        "max_rel_residual": float(np.max(rres_all)),
        "max_abs_lim_rhs": float(raw["max_abs_lim_rhs"]),
        "n_internal_nodes": int(raw["n_internal_nodes"]),
        "wall_time_ms": float(raw["wall_time_ms"]),
        "single_tone_wall_time_ms": float(raw["wall_time_ms"]),
        "two_tone_wall_time_ms": 0.0,
        "freqs_hz": freqs_hz,
        "s_em_nominal": s_nom,
        "thermal_summary": None,
        "opt_pae": dict(best_pae),
        "opt_pout": dict(best_pout),
        "opt_imd3": None,
        "two_tone_summary": None,
        "points": points,
    }
    out_lp["load_pull_receipt"] = build_load_pull_receipt(out_lp)
    return out_lp


def compute_hb_cyclostationary_noise(
    hb_run_out: Mapping[str, Any],
    *,
    f_ss_hz: Sequence[float] | np.ndarray | None = None,
    temp_k: float = 290.0,
    target_port: int | None = None,
    target_sideband: int = 0,
    input_port: int = 0,
    input_sideband: int = 0,
    flicker_kf: float = 0.0,
    flicker_af: float = 1.0,
) -> dict[str, Any]:
    """Compute cyclostationary PTV HB noise (`NF_SSB`, `NF_DSB`, `phase_noise_dbc_hz`, `am_noise`).

    Reuses the exact `faer` partial-pivoting LU inside `_helm_core.solve_hb_conversion_matrix_rs`.
    """
    res: HBResult = hb_run_out["result"]
    f0 = float(hb_run_out["f0_hz"])
    n_h = int(hb_run_out["n_harmonics"])
    n_sb = 2 * n_h + 1
    n_ext = int(res.v_ext.shape[1])
    z0 = float(hb_run_out.get("z0_ohm", 50.0))
    fss = (
        np.asarray(f_ss_hz, dtype=np.float64).ravel()
        if f_ss_hz is not None
        else np.array([1.0e5, 1.0e6, 1.0e7], dtype=np.float64)
    )
    n_fs = int(fss.size)
    if "y_em" in hb_run_out and hb_run_out["y_em"] is not None:
        y_base = np.asarray(hb_run_out["y_em"], dtype=np.complex128)
        y_ss = np.empty((n_fs * n_sb, n_ext, n_ext), dtype=np.complex128)
        for fi in range(n_fs):
            for ks in range(n_sb):
                k_abs = min(abs(ks - n_h), y_base.shape[0] - 1)
                y_ss[fi * n_sb + ks] = y_base[k_abs]
    else:
        y_ss = np.zeros((n_fs * n_sb, n_ext, n_ext), dtype=np.complex128)
        for idx in range(n_fs * n_sb):
            y_ss[idx] = np.eye(n_ext, dtype=np.complex128) / z0

    dev_kind = str(hb_run_out.get("device_kind", "angelov_hemt"))
    raw_dev_params = hb_run_out.get("device_params")
    dev_params_fwd: dict[str, float] = (
        {str(k): float(v) for k, v in dict(raw_dev_params).items()}
        if isinstance(raw_dev_params, Mapping)
        else {}
    )
    osdi_lib_fwd = hb_run_out.get("osdi_lib")
    osdi_model_fwd = hb_run_out.get("osdi_model")
    osdi_p_terms_fwd = hb_run_out.get("osdi_port_terminals")
    osdi_g_terms_fwd = hb_run_out.get("osdi_grounded_terminals")
    osdi_temp_k_fwd = float(hb_run_out.get("osdi_temp_k", 300.15))

    if dev_kind.startswith("multi_device"):
        dev_kind_rs = "angelov_hemt"
        devices = hb_run_out.get("devices")
        osdi_lib_fwd = None
        osdi_model_fwd = None
        osdi_p_terms_fwd = None
        osdi_g_terms_fwd = None
    elif dev_kind.startswith("osdi") or osdi_lib_fwd:
        dev_kind_rs = "osdi"
        devices = None
    else:
        dev_kind_rs = dev_kind
        devices = None

    tgt_p = (
        int(target_port)
        if target_port is not None
        else int(hb_run_out.get("load_port", max(n_ext - 1, 0)))
    )
    raw = _helm_core.solve_hb_conversion_matrix_rs(
        f0,
        n_h,
        np.ascontiguousarray(res.x_vec, dtype=np.float64),
        fss,
        np.ascontiguousarray(y_ss.real, dtype=np.float64),
        np.ascontiguousarray(y_ss.imag, dtype=np.float64),
        dev_kind_rs,
        dev_params_fwd,
        n_ext,
        str(osdi_lib_fwd) if osdi_lib_fwd else None,
        str(osdi_model_fwd) if osdi_model_fwd else None,
        [int(x) for x in osdi_p_terms_fwd] if osdi_p_terms_fwd is not None else None,
        [int(x) for x in osdi_g_terms_fwd] if osdi_g_terms_fwd is not None else None,
        osdi_temp_k_fwd,
        [dict(d) for d in devices] if devices is not None else None,
        True,
        float(temp_k),
        tgt_p,
        int(target_sideband),
        int(input_port),
        int(input_sideband),
        float(flicker_kf),
        float(flicker_af),
    )
    ndf = np.asarray(raw["ndf_re"], dtype=np.float64) + 1j * np.asarray(
        raw["ndf_im"], dtype=np.float64
    )
    out_noise: dict[str, Any] = {
        "schema_version": "1.0",
        "method": "cyclostationary_ptv_hb_noise",
        "case": str(hb_run_out.get("case", "custom_spec")),
        "f0_hz": f0,
        "temp_k": float(temp_k),
        "target_port": tgt_p,
        "target_sideband": int(target_sideband),
        "input_port": int(input_port),
        "input_sideband": int(input_sideband),
        "f_ss_hz": fss.tolist(),
        "nf_ssb_db": np.asarray(raw["nf_ssb_db"], dtype=np.float64).tolist(),
        "nf_dsb_db": np.asarray(raw["nf_dsb_db"], dtype=np.float64).tolist(),
        "conversion_gain_db": np.asarray(raw["conversion_gain_db"], dtype=np.float64).tolist(),
        "phase_noise_dbc_hz": np.asarray(raw["phase_noise_dbc_hz"], dtype=np.float64).tolist(),
        "am_noise_dbc_hz": np.asarray(raw["am_noise_dbc_hz"], dtype=np.float64).tolist(),
        "s_vv_out": np.asarray(raw["s_vv_out"], dtype=np.float64).tolist(),
        "ndf_re": ndf.real.tolist(),
        "ndf_im": ndf.imag.tolist(),
    }
    if "s_pm_out" in raw:
        out_noise["s_pm_out"] = np.asarray(raw["s_pm_out"], dtype=np.float64).tolist()
    if "s_am_out" in raw:
        out_noise["s_am_out"] = np.asarray(raw["s_am_out"], dtype=np.float64).tolist()
    return out_noise


def solve_multi_device_hb(
    freqs_hz: np.ndarray,
    phase_angles: np.ndarray,
    y_em: np.ndarray,
    i_src: np.ndarray,
    devices: Sequence[Mapping[str, Any]],
    *,
    r_series: Sequence[float] | np.ndarray | None = None,
    v_init: np.ndarray | None = None,
    tol_rel: float = 1.0e-11,
    max_newton_iters: int = 80,
    use_source_stepping: bool = True,
    use_anderson: bool = True,
    anderson_m: int = 5,
    n_source_steps: int = 0,
) -> dict[str, Any]:
    """Solve heterogeneous multi-device Piecewise HB (e.g., dual-OSDI balanced/push-pull PA)."""
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    ph = np.ascontiguousarray(np.asarray(phase_angles, dtype=np.float64))
    y_c = np.ascontiguousarray(np.asarray(y_em, dtype=np.complex128))
    s_c = np.ascontiguousarray(np.asarray(i_src, dtype=np.complex128))
    n_ext = int(y_c.shape[1])
    rs = (
        [0.0] * n_ext
        if r_series is None
        else [float(v) for v in np.asarray(r_series, dtype=np.float64).ravel()]
    )
    dev_payload = [dict(d) for d in devices]
    vr_in = np.ascontiguousarray(v_init.real, dtype=np.float64) if v_init is not None else None
    vi_in = np.ascontiguousarray(v_init.imag, dtype=np.float64) if v_init is not None else None
    raw = _helm_core.solve_multi_device_hb_rs(
        freqs,
        ph,
        np.ascontiguousarray(y_c.real, dtype=np.float64),
        np.ascontiguousarray(y_c.imag, dtype=np.float64),
        np.ascontiguousarray(s_c.real, dtype=np.float64),
        np.ascontiguousarray(s_c.imag, dtype=np.float64),
        dev_payload,
        rs,
        vr_in,
        vi_in,
        float(tol_rel),
        int(max_newton_iters),
        bool(use_source_stepping),
        bool(use_anderson),
        int(anderson_m),
        int(n_source_steps),
    )
    out = dict(raw)
    out["v_ext"] = np.asarray(raw["v_ext_re"]) + 1j * np.asarray(raw["v_ext_im"])
    out["v_int"] = np.asarray(raw["v_int_re"]) + 1j * np.asarray(raw["v_int_im"])
    out["i_nl"] = np.asarray(raw["i_nl_re"]) + 1j * np.asarray(raw["i_nl_im"])
    return out


def compute_hb_conversion_matrix(
    f0_hz: float,
    n_harmonics: int,
    x_vec: np.ndarray,
    f_ss_hz: np.ndarray,
    y_em_ss: np.ndarray,
    *,
    device_kind: str = "angelov_hemt",
    device_params: Mapping[str, float] | None = None,
    n_ext_ports: int = 1,
    osdi_lib: str | None = None,
    osdi_model: str | None = None,
    osdi_port_terminals: Sequence[int] | None = None,
    osdi_grounded_terminals: Sequence[int] | None = None,
    osdi_temp_k: float = 300.15,
    devices: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact complex two-sided HB conversion Z-matrix and Platzker NDF(f_ss)."""
    fss = np.ascontiguousarray(np.asarray(f_ss_hz, dtype=np.float64).ravel())
    yc = np.ascontiguousarray(np.asarray(y_em_ss, dtype=np.complex128))
    if yc.ndim == 4:
        # Flatten (n_fs, n_sb, P, P) -> (n_fs * n_sb, P, P)
        yc = yc.reshape(-1, yc.shape[2], yc.shape[3])
    p_map = {str(k): float(v) for k, v in (device_params or {}).items()}
    raw = _helm_core.solve_hb_conversion_matrix_rs(
        float(f0_hz),
        int(n_harmonics),
        np.ascontiguousarray(np.asarray(x_vec, dtype=np.float64).ravel()),
        fss,
        np.ascontiguousarray(yc.real, dtype=np.float64),
        np.ascontiguousarray(yc.imag, dtype=np.float64),
        str(device_kind),
        p_map,
        int(n_ext_ports),
        osdi_lib,
        osdi_model,
        [int(t) for t in osdi_port_terminals] if osdi_port_terminals is not None else None,
        [int(t) for t in osdi_grounded_terminals] if osdi_grounded_terminals is not None else None,
        float(osdi_temp_k),
        [dict(d) for d in devices] if devices is not None else None,
    )
    ndf = np.asarray(raw["ndf_re"], dtype=np.float64) + 1j * np.asarray(
        raw["ndf_im"], dtype=np.float64
    )
    z_conv = np.asarray(raw["z_conv_re"], dtype=np.float64) + 1j * np.asarray(
        raw["z_conv_im"], dtype=np.float64
    )
    return {
        "freqs_hz": fss,
        "ndf": ndf,
        "det_full": np.asarray(raw["det_full_re"]) + 1j * np.asarray(raw["det_full_im"]),
        "z_conv": z_conv,
        "n_sidebands": int(raw["n_sidebands"]),
    }


@dataclass(slots=True)
class PHDXParamsResult:
    """Poly-Harmonic Distortion (PHD / X-parameter) model extracted from exact HB Jacobian."""

    freqs_hz: np.ndarray
    z0_ohm: float
    phase_ref: complex
    x_fb: np.ndarray  # complex128 (P, H_out)
    x_s: np.ndarray  # complex128 (P, H_out, P, H_out)
    x_t: np.ndarray  # complex128 (P, H_out, P, H_out)
    a_large: np.ndarray  # complex128 (P, H_out)
    b_large: np.ndarray  # complex128 (P, H_out)
    a_jac_cond: float
    reference_port: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize strictly finite JSON-compatible PHD / X-parameter payload."""
        cond_safe = float(self.a_jac_cond) if math.isfinite(self.a_jac_cond) else 1.0e30
        n_p = int(self.x_fb.shape[0])
        n_h_bins = int(self.x_fb.shape[1])
        k_fund = 1 if n_h_bins >= 2 else 0
        ref_p = min(max(int(self.reference_port), 0), max(n_p - 1, 0))
        points_list: list[dict[str, Any]] = []
        if n_p >= 1 and n_h_bins >= 1 and self.freqs_hz.size > k_fund:
            points_list.append(
                {
                    "freq_hz": float(self.freqs_hz[k_fund]),
                    "a_mag": float(abs(self.a_large[ref_p, k_fund])),
                    "x_s": [
                        [[float(z.real), float(z.imag)] for z in row]
                        for row in self.x_s[:, k_fund, :, k_fund]
                    ],
                    "x_t": [
                        [[float(z.real), float(z.imag)] for z in row]
                        for row in self.x_t[:, k_fund, :, k_fund]
                    ],
                }
            )
        return {
            "schema_version": "1.0",
            "model_kind": "phd_x_parameters",
            "n_ports": n_p,
            "n_freq_bins": n_h_bins,
            "max_harmonic": int(n_h_bins - 1),
            "freqs_hz": [float(f) for f in self.freqs_hz[:n_h_bins]],
            "z0_ohm": float(self.z0_ohm),
            "reference_port": int(self.reference_port),
            "phase_ref_re": float(self.phase_ref.real),
            "phase_ref_im": float(self.phase_ref.imag),
            "phase_ref_deg": float(
                math.degrees(math.atan2(self.phase_ref.imag, self.phase_ref.real))
            ),
            "a_jac_cond": cond_safe,
            "a_large_re": self.a_large.real.tolist(),
            "a_large_im": self.a_large.imag.tolist(),
            "b_large_re": self.b_large.real.tolist(),
            "b_large_im": self.b_large.imag.tolist(),
            "x_fb_re": self.x_fb.real.tolist(),
            "x_fb_im": self.x_fb.imag.tolist(),
            "x_s_re": self.x_s.real.tolist(),
            "x_s_im": self.x_s.imag.tolist(),
            "x_t_re": self.x_t.real.tolist(),
            "x_t_im": self.x_t.imag.tolist(),
            "points": points_list,
        }


def extract_phd_x_parameters(
    hb_res: HBResult,
    *,
    z0_ohm: float = 50.0,
    max_harmonic: int | None = None,
) -> PHDXParamsResult:
    """Extract phase-referenced PHD / X-parameters ``(X_FB, X_S, X_T)`` from exact HB Jacobian.

    Uses the phase reference ``P = exp(j * angle(a[0, 1]))`` (falling back to ``1.0`` when
    ``|a[0, 1]| < 1e-18``) and computes the exact embedding-invariant terminal wave Jacobian
    ``M_ba = B_jac @ A_jac^{-1}`` directly from ``hb_res.j_hb`` and ``hb_res.j_nl``.
    Satisfies::

        Delta b[p, k] = sum_{q, m} (
            X_S[p, k, q, m] * P^(k - m) * Delta a[q, m]
            + X_T[p, k, q, m] * P^(k + m) * conj(Delta a[q, m])
        )
    """
    z0 = float(z0_ohm)
    if not math.isfinite(z0) or z0 <= 0.0:
        raise ValueError(f"z0_ohm must be finite and positive, got {z0_ohm!r}")
    f_arr = np.asarray(hb_res.freqs_hz, dtype=np.float64).ravel()
    v_ext = np.asarray(hb_res.v_ext, dtype=np.complex128)
    i_nl = np.asarray(hb_res.i_nl, dtype=np.complex128)
    n_k, n_ports = int(v_ext.shape[0]), int(v_ext.shape[1])
    if n_k < 1 or n_ports < 1:
        raise ValueError(f"Invalid HBResult v_ext shape: {v_ext.shape}")
    n_u = 1 + 2 * (n_k - 1)
    n_ext = n_ports * n_u
    n_tot = int(hb_res.x_vec.size)
    j_hb = np.asarray(hb_res.j_hb, dtype=np.float64)
    j_nl = np.asarray(hb_res.j_nl, dtype=np.float64)
    if j_hb.shape != (n_tot, n_tot) or j_nl.shape != (n_tot, n_tot):
        raise ValueError(
            f"HBResult Jacobian shape mismatch: j_hb={j_hb.shape}, j_nl={j_nl.shape}, N={n_tot}"
        )

    inv_2_sqrt_z0 = 1.0 / (2.0 * math.sqrt(z0))
    v_pk = v_ext.T  # (P, K)
    i_pk = i_nl.T  # (P, K)
    a_full = (v_pk + z0 * i_pk) * inv_2_sqrt_z0
    b_full = (v_pk - z0 * i_pk) * inv_2_sqrt_z0

    if n_k >= 2 and abs(a_full[0, 1]) >= 1.0e-18:
        phase_ref = complex(a_full[0, 1] / abs(a_full[0, 1]))
    else:
        phase_ref = 1.0 + 0.0j

    e_ext = np.zeros((n_tot, n_ext), dtype=np.float64)
    e_ext[:n_ext, :] = np.eye(n_ext, dtype=np.float64)
    try:
        dx_mat = np.linalg.solve(j_hb, e_ext)
    except np.linalg.LinAlgError:
        dx_mat = np.linalg.lstsq(j_hb, e_ext, rcond=None)[0]

    di_all = j_nl @ dx_mat
    dv_ext = dx_mat[:n_ext, :].copy()
    r_ser = np.asarray(hb_res.r_series, dtype=np.float64).ravel()
    for p in range(n_ports):
        rp = float(r_ser[p]) if p < r_ser.size else 0.0
        if rp != 0.0:
            s0 = p * n_u
            dv_ext[s0 : s0 + n_u, :] += rp * di_all[s0 : s0 + n_u, :]
    di_ext = di_all[:n_ext, :]

    a_jac = (dv_ext + z0 * di_ext) * inv_2_sqrt_z0
    b_jac = (dv_ext - z0 * di_ext) * inv_2_sqrt_z0
    cond_a = float(np.linalg.cond(a_jac))
    try:
        m_ba = np.linalg.solve(a_jac.T, b_jac.T).T
    except np.linalg.LinAlgError:
        m_ba = np.linalg.lstsq(a_jac.T, b_jac.T, rcond=None)[0].T

    n_h = n_k if max_harmonic is None else max(1, min(n_k, int(max_harmonic) + 1))
    p_pow = np.array([phase_ref**k for k in range(n_h)], dtype=np.complex128)
    p_neg = np.conj(p_pow)

    a_out = a_full[:, :n_h].copy()
    b_out = b_full[:, :n_h].copy()
    x_fb = b_out * p_neg[np.newaxis, :]
    x_s = np.zeros((n_ports, n_h, n_ports, n_h), dtype=np.complex128)
    x_t = np.zeros((n_ports, n_h, n_ports, n_h), dtype=np.complex128)

    for p in range(n_ports):
        pb = p * n_u
        for k in range(n_h):
            rk = pb if k == 0 else (pb + 2 * k - 1)
            ik = pb + 2 * k
            for q in range(n_ports):
                qb = q * n_u
                for m in range(n_h):
                    cm = qb if m == 0 else (qb + 2 * m - 1)
                    jm = qb + 2 * m
                    if k == 0 and m == 0:
                        x_s[p, 0, q, 0] = float(m_ba[rk, cm])
                    elif k >= 1 and m == 0:
                        alpha = complex(m_ba[rk, cm], m_ba[ik, cm])
                        x_s[p, k, q, 0] = alpha * p_neg[k]
                    elif k == 0 and m >= 1:
                        j00 = float(m_ba[rk, cm])
                        j01 = float(m_ba[rk, jm])
                        alpha = 0.5 * complex(j00, -j01)
                        beta = 0.5 * complex(j00, j01)
                        x_s[p, 0, q, m] = alpha * p_pow[m]
                        x_t[p, 0, q, m] = beta * p_neg[m]
                    else:
                        j00 = float(m_ba[rk, cm])
                        j01 = float(m_ba[rk, jm])
                        j10 = float(m_ba[ik, cm])
                        j11 = float(m_ba[ik, jm])
                        alpha = 0.5 * complex(j00 + j11, j10 - j01)
                        beta = 0.5 * complex(j00 - j11, j10 + j01)
                        x_s[p, k, q, m] = alpha * p_neg[k] * p_pow[m]
                        x_t[p, k, q, m] = beta * p_neg[k] * p_neg[m]

    return PHDXParamsResult(
        freqs_hz=f_arr[:n_h].copy(),
        z0_ohm=z0,
        phase_ref=phase_ref,
        x_fb=x_fb,
        x_s=x_s,
        x_t=x_t,
        a_large=a_out,
        b_large=b_out,
        a_jac_cond=cond_a,
        reference_port=0,
    )


def export_ndf_stability_json(
    freqs_hz: np.ndarray,
    ndf: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Write Platzker NDF data in exact ``rfauto-contract ndf-stability`` JSON schema."""
    fx = [float(f) for f in np.asarray(freqs_hz, dtype=np.float64).ravel()]
    nc = np.asarray(ndf, dtype=np.complex128).ravel()
    if len(fx) != nc.size:
        raise ValueError(f"freqs_hz length {len(fx)} != ndf length {nc.size}")
    payload = {
        "freqs_hz": fx,
        "ndf": [[float(z.real), float(z.imag)] for z in nc],
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8")
    return p


def _solve_colpitts_hemt_oscillator_hb(
    *,
    c1_f: float,
    c2_f: float,
    l_h: float,
    r_tank_ohm: float,
    r_esr_ohm: float,
    r_gg_ohm: float,
    r_dd_ohm: float,
    v_gg_v: float,
    v_dd_v: float,
    n_harmonics: int,
    f_offsets_hz: Sequence[float] | np.ndarray | None,
    temp_k: float,
    flicker_kf: float,
    flicker_af: float,
    tol_rel: float,
    max_iters: int,
    device_params: Mapping[str, float] | None,
) -> dict[str, Any]:
    """2-node Angelov HEMT Colpitts/Pierce LC oscillator via augmented HB + Demir Floquet PPV.

    Nodes: 0 = Gate, 1 = Drain.
    Tank:  AC-coupled inductor `L` (with `r_esr_ohm` series loss) between Drain and Gate,
           capacitors `C1` (Drain-Gnd) and `C2` (Gate-Gnd), tank loss `r_tank_ohm`.
    Bias:  `v_gg_v` via `r_gg_ohm` (100 nH RF choke), `v_dd_v` via `r_dd_ohm` (100 nH RF choke).
    Solves `[F_HB(V_gate, V_drain, f_osc); Im(V_drain,1)] = 0` with exact analytical Jacobian
    and computes exact 2-node Demir-Mehrotra-Roychowdhury Floquet PPV `v_1(t)`.
    """
    k_b = 1.380_649e-23
    h = max(1, int(n_harmonics))
    k_freqs = h + 1
    n_u = 1 + 2 * h
    n_tot = 2 * n_u
    n_t = max(64, 1 << int(math.ceil(math.log2(max(8 * h + 4, 32)))))
    thetas = 2.0 * math.pi * np.arange(n_t, dtype=np.float64) / float(n_t)
    cos_mat = np.column_stack([np.cos(k * thetas) for k in range(1, k_freqs)])
    sin_mat = np.column_stack([np.sin(k * thetas) for k in range(1, k_freqs)])

    p = dict(DEFAULT_ANGELOV_HEMT_PARAMS)
    p["i_pk"] = 0.08
    if device_params:
        p.update({str(k): float(v) for k, v in device_params.items()})
    i_pk = float(p["i_pk"])
    v_pk = float(p["v_pk"])
    p1 = float(p["p1"])
    alpha_h = float(p["alpha"])
    lam_ch = float(p["lambda_ch"])
    g_ds0 = float(p.get("g_ds0", 0.0))
    c_gs = float(p.get("c_gs0", 0.14e-12))
    c_gd = float(p.get("c_gd0", 0.015e-12))
    c_ds = float(p.get("c_ds0", 0.06e-12))
    i_gs = float(p.get("i_g_s", 1.0e-9))
    n_g = float(p.get("n_g", 1.20))
    v_t_th = float(p.get("v_t", 0.02585199))
    v_g_crit = float(p.get("v_g_crit", 0.85))
    c_block = 100.0e-12
    l_choke = 100.0e-9

    g_gg = 1.0 / max(float(r_gg_ohm), 1.0e-6)
    g_dd = 1.0 / max(float(r_dd_ohm), 1.0e-6)
    g_tank = 1.0 / max(float(r_tank_ohm), 1.0e-6)
    c_eq = (float(c1_f) * float(c2_f)) / max(float(c1_f) + float(c2_f), 1.0e-30)
    f0_est = 1.0 / (2.0 * math.pi * math.sqrt(max(float(l_h) * c_eq, 1.0e-36)))

    def _eval_hemt_v(
        vgs: np.ndarray, vds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dv = vgs - v_pk
        t1 = np.tanh(p1 * dv)
        t2 = np.tanh(alpha_h * vds)
        base = i_pk * (1.0 + t1)
        scale = 1.0 + lam_ch * vds
        ids = base * t2 * scale + g_ds0 * vds
        gm = i_pk * p1 * (1.0 - t1 * t1) * t2 * scale
        gds = base * (alpha_h * (1.0 - t2 * t2) * scale + lam_ch * t2) + g_ds0
        # Clamped gate Schottky diode
        inv_nvt = 1.0 / max(n_g * v_t_th, 1.0e-9)
        ig = np.empty_like(vgs)
        gg = np.empty_like(vgs)
        lo = vgs <= v_g_crit
        if np.any(lo):
            ex = np.exp(np.clip(vgs[lo] * inv_nvt, -60.0, 60.0))
            ig[lo] = i_gs * (ex - 1.0)
            gg[lo] = i_gs * inv_nvt * ex
        hi = ~lo
        if np.any(hi):
            ex_c = math.exp(min(v_g_crit * inv_nvt, 60.0))
            g_c = i_gs * inv_nvt * ex_c
            ig[hi] = i_gs * (ex_c - 1.0) + g_c * (vgs[hi] - v_g_crit)
            gg[hi] = g_c
        return ig, ids, gg, gm, gds

    def _y_net(f_hz: float) -> np.ndarray:
        y = np.zeros((2, 2), dtype=np.complex128)
        if f_hz <= 0.0:
            y[0, 0] = g_gg
            y[1, 1] = g_dd
            return y
        w = 2.0 * math.pi * float(f_hz)
        y_gb = 1.0 / (1j * w * l_choke + r_gg_ohm)
        y_db = 1.0 / (1j * w * l_choke + r_dd_ohm)
        y_l = 1.0 / (1j * w * l_h + 1.0 / (1j * w * c_block) + r_esr_ohm)
        y[0, 0] = y_gb + 1j * w * (c2_f + c_gs + c_gd) + y_l + g_tank
        y[1, 1] = y_db + 1j * w * (c1_f + c_ds + c_gd) + y_l + g_tank
        y[0, 1] = -y_l - 1j * w * c_gd
        y[1, 0] = -y_l - 1j * w * c_gd
        return y

    def _dy_net_df(f_hz: float) -> np.ndarray:
        if f_hz <= 0.0:
            return np.zeros((2, 2), dtype=np.complex128)
        df = max(1.0e-6 * f_hz, 1.0)
        return (_y_net(f_hz + df) - _y_net(f_hz - df)) / (2.0 * df)

    # Step 1: Exact DC operating point via Newton-Raphson
    vg_dc = float(v_gg_v)
    vd_dc = float(v_dd_v) * 0.5
    for _ in range(40):
        ig0, id0, gg0, gm0, gds0 = _eval_hemt_v(
            np.array([vg_dc]), np.array([vd_dc])
        )
        r0 = float(ig0[0]) + g_gg * (vg_dc - v_gg_v)
        r1 = float(id0[0]) + g_dd * (vd_dc - v_dd_v)
        if max(abs(r0), abs(r1)) < 1.0e-13:
            break
        j_dc = np.array(
            [[float(gg0[0]) + g_gg, 0.0], [float(gm0[0]), float(gds0[0]) + g_dd]],
            dtype=np.float64,
        )
        d_dc = np.linalg.solve(j_dc, -np.array([r0, r1], dtype=np.float64))
        vg_dc += float(d_dc[0])
        vd_dc = max(0.05, vd_dc + float(d_dc[1]))
    _, _, gg_op, gm_op, gds_op = _eval_hemt_v(np.array([vg_dc]), np.array([vd_dc]))
    g_dev_ss = np.array(
        [[float(gg_op[0]), 0.0], [float(gm_op[0]), float(gds_op[0])]], dtype=np.complex128
    )

    # Step 2: Exact Kurokawa startup condition scan on drain driving-point admittance Y_in(f)
    def _y_in_drain(f_hz: float) -> complex:
        yt = _y_net(f_hz) + g_dev_ss
        return complex(yt[1, 1] - yt[1, 0] * yt[0, 1] / yt[0, 0])

    scan_fs = np.linspace(0.4 * f0_est, 1.8 * f0_est, 161)
    y_in_vals = np.array([_y_in_drain(float(f)) for f in scan_fs], dtype=np.complex128)
    f_start: float | None = None
    best_neg_re = 0.0
    for i in range(scan_fs.size - 1):
        if y_in_vals[i].imag * y_in_vals[i + 1].imag <= 0.0:
            fc = float(
                brentq(
                    lambda f: float(_y_in_drain(float(f)).imag),
                    float(scan_fs[i]),
                    float(scan_fs[i + 1]),
                    xtol=1.0e-5,
                )
            )
            yc = _y_in_drain(fc)
            if yc.real < best_neg_re:
                best_neg_re = float(yc.real)
                f_start = fc
    if f_start is None:
        raise ValueError(
            "Kurokawa oscillation startup condition violated for colpitts_hemt: "
            "no negative-conductance zero-susceptance crossing found."
        )

    # Basis & DFT matrices
    basis = np.empty((n_t, n_u), dtype=np.float64)
    basis[:, 0] = 1.0
    for k in range(1, k_freqs):
        basis[:, 2 * k - 1] = cos_mat[:, k - 1]
        basis[:, 2 * k] = -sin_mat[:, k - 1]
    dft_w = np.empty((n_u, n_t), dtype=np.float64)
    dft_w[0, :] = 1.0 / float(n_t)
    for k in range(1, k_freqs):
        dft_w[2 * k - 1, :] = 2.0 * cos_mat[:, k - 1] / float(n_t)
        dft_w[2 * k, :] = -2.0 * sin_mat[:, k - 1] / float(n_t)

    def _assemble_2node(
        x_vec: np.ndarray, f_osc: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xg = x_vec[:n_u]
        xd = x_vec[n_u:]
        vg_t = basis @ xg
        vd_t = basis @ xd
        ig_t, id_t, gg_t, gm_t, gds_t = _eval_hemt_v(vg_t, vd_t)
        res = np.empty(n_tot, dtype=np.float64)
        res[:n_u] = dft_w @ ig_t
        res[n_u:] = dft_w @ id_t

        j_hb = np.zeros((n_tot, n_tot), dtype=np.float64)
        j_hb[:n_u, :n_u] = dft_w @ (gg_t[:, np.newaxis] * basis)
        j_hb[n_u:, :n_u] = dft_w @ (gm_t[:, np.newaxis] * basis)
        j_hb[n_u:, n_u:] = dft_w @ (gds_t[:, np.newaxis] * basis)
        df_dfosc = np.zeros(n_tot, dtype=np.float64)

        # DC anchor (k=0) with bias sources
        res[0] += g_gg * (xg[0] - v_gg_v)
        res[n_u] += g_dd * (xd[0] - v_dd_v)
        j_hb[0, 0] += g_gg
        j_hb[n_u, n_u] += g_dd

        for k in range(1, k_freqs):
            fk = float(k) * f_osc
            yk = _y_net(fk)
            dyk = _dy_net_df(fk) * float(k)
            vk = np.array(
                [complex(xg[2 * k - 1], xg[2 * k]), complex(xd[2 * k - 1], xd[2 * k])],
                dtype=np.complex128,
            )
            yv = yk @ vk
            dv = dyk @ vk
            for p_idx in range(2):
                off = p_idx * n_u
                res[off + 2 * k - 1] += yv[p_idx].real
                res[off + 2 * k] += yv[p_idx].imag
                df_dfosc[off + 2 * k - 1] = dv[p_idx].real
                df_dfosc[off + 2 * k] = dv[p_idx].imag
                for q_idx in range(2):
                    q_off = q_idx * n_u
                    yq = yk[p_idx, q_idx]
                    j_hb[off + 2 * k - 1, q_off + 2 * k - 1] += yq.real
                    j_hb[off + 2 * k - 1, q_off + 2 * k] -= yq.imag
                    j_hb[off + 2 * k, q_off + 2 * k - 1] += yq.imag
                    j_hb[off + 2 * k, q_off + 2 * k] += yq.real
        return res, j_hb, df_dfosc, vg_t, vd_t

    # Initial guess via exact 1st-harmonic describing-function root Re(Y_in(f_start, A_d)) = 0
    # so Newton launches directly in the limit-cycle basin instead of the trivial DC fixed point.
    yt0 = _y_net(f_start) + g_dev_ss
    ratio_gd = -yt0[0, 1] / yt0[0, 0]
    y_n0 = _y_net(f_start)
    y_load_eff = y_n0[1, 1] + y_n0[1, 0] * ratio_gd
    cos1 = cos_mat[:, 0]
    sin1 = sin_mat[:, 0]
    exp_m1 = cos1 - 1j * sin1

    def _df_re_yin(ad: float) -> float:
        vd_s = vd_dc + ad * cos1
        vg_s = vg_dc + ad * (ratio_gd.real * cos1 - ratio_gd.imag * sin1)
        _, id_s, _, _, _ = _eval_hemt_v(vg_s, vd_s)
        id1 = 2.0 * np.mean(id_s * exp_m1)
        return float((y_load_eff + id1 / max(ad, 1.0e-6)).real)

    ad_grid = np.linspace(0.1, max(2.5 * vd_dc, 2.0), 40)
    re_vals = [_df_re_yin(float(a)) for a in ad_grid]
    a_seed = 0.8 * vd_dc
    for i in range(len(ad_grid) - 1):
        if re_vals[i] < 0.0 and re_vals[i + 1] >= 0.0:
            a_seed = float(
                brentq(_df_re_yin, float(ad_grid[i]), float(ad_grid[i + 1]), xtol=1.0e-4)
            )
            break

    x = np.zeros(n_tot, dtype=np.float64)
    x[0] = vg_dc
    x[n_u] = vd_dc
    v1_g = a_seed * ratio_gd
    x[1] = v1_g.real
    x[2] = v1_g.imag
    x[n_u + 1] = a_seed
    x[n_u + 2] = 0.0
    gauge_idx = n_u + 2  # Im(V_drain, 1) = 0

    f_osc = f_start
    converged = False
    iters = 0
    rel_res = 1.0
    j_hb_fin = np.zeros((n_tot, n_tot), dtype=np.float64)
    df_dfosc_fin = np.zeros(n_tot, dtype=np.float64)
    vd_t_fin = np.zeros(n_t, dtype=np.float64)

    for it in range(1, max(1, int(max_iters)) + 1):
        iters = it
        res, j_hb, df_dfosc, _vg_t, vd_t = _assemble_2node(x, f_osc)
        j_hb_fin = j_hb
        df_dfosc_fin = df_dfosc
        vd_t_fin = vd_t
        f_aug = np.concatenate([res, [float(x[gauge_idx])]])
        scale = max(g_dd * float(np.linalg.norm(x)), 1.0e-9)
        rel_res = float(np.linalg.norm(f_aug) / scale)
        if rel_res <= float(tol_rel):
            converged = True
            break
        j_aug = np.zeros((n_tot + 1, n_tot + 1), dtype=np.float64)
        j_aug[:n_tot, :n_tot] = j_hb
        j_aug[:n_tot, n_tot] = df_dfosc * f_start
        j_aug[n_tot, gauge_idx] = 1.0
        step = np.linalg.solve(j_aug, -f_aug)
        dx = step[:n_tot]
        df_step = float(step[n_tot]) * f_start
        # Trust-region step cap keeps Angelov exponential/tanh smooth
        max_dx = float(np.max(np.abs(dx)))
        alpha = min(1.0, 0.8 / max_dx) if max_dx > 0.8 else 1.0
        cur_nrm = float(np.linalg.norm(f_aug))
        while alpha > 1.0e-4:
            x_try = x + alpha * dx
            f_try = max(0.2 * f0_est, f_osc + alpha * df_step)
            r_try, _, _, _, _ = _assemble_2node(x_try, f_try)
            f_try_aug = np.concatenate([r_try, [float(x_try[gauge_idx])]])
            if float(np.linalg.norm(f_try_aug)) < (1.0 - 1.0e-4 * alpha) * cur_nrm:
                x = x_try
                f_osc = f_try
                break
            alpha *= 0.5
        else:
            x = x + 0.1 * dx
            f_osc = max(0.2 * f0_est, f_osc + 0.1 * df_step)

    v_fund_amp = float(math.hypot(x[n_u + 1], x[n_u + 2]))
    if v_fund_amp < 0.05:
        raise RuntimeError(
            f"colpitts_hemt converged to trivial DC solution (V1={v_fund_amp:.3e} V) "
            "instead of a non-trivial limit cycle."
        )

    # Step 3: Exact 2-node Demir-Mehrotra-Roychowdhury Floquet PPV v_1(t)
    u_svd, s_svd, _vt_svd = np.linalg.svd(j_hb_fin, full_matrices=True)
    w_ppv = u_svd[:, -1].copy()
    dq_dt = df_dfosc_fin * f_osc
    pw = np.full(n_tot, 0.5, dtype=np.float64)
    pw[0] = 1.0
    pw[n_u] = 1.0
    v1_hb_raw = w_ppv / pw
    biortho = float(np.sum(pw * v1_hb_raw * dq_dt))
    if abs(biortho) <= 1.0e-30:
        raise RuntimeError("Degenerate colpitts_hemt PPV biorthogonality normalization")
    v1_hb = v1_hb_raw / biortho
    ppv_d_t = basis @ v1_hb[n_u:]
    gamma_rms_sq = float(np.mean(ppv_d_t * ppv_d_t))
    v1_dc = float(np.mean(ppv_d_t))

    s_i_white = 4.0 * k_b * max(float(temp_k), 0.0) * g_tank
    c_white = 0.5 * gamma_rms_sq * s_i_white
    f_offs = (
        np.asarray(f_offsets_hz, dtype=np.float64).ravel()
        if f_offsets_hz is not None
        else np.array([1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7], dtype=np.float64)
    )
    i_abs_mean = float(np.mean(np.abs(vd_t_fin) * g_tank))
    l_white_dbc: list[float] = []
    l_flicker_dbc: list[float] = []
    l_total_dbc: list[float] = []
    for df in f_offs:
        df_safe = max(float(df), 1.0e-3)
        lw_lin = (c_white * f_osc * f_osc) / (
            df_safe * df_safe + (math.pi * c_white * f_osc * f_osc) ** 2
        )
        lf_lin = 0.0
        if flicker_kf > 0.0 and abs(v1_dc) > 0.0:
            s_fl = float(flicker_kf) * (i_abs_mean ** float(flicker_af)) / df_safe
            lf_lin = 0.5 * (f_osc * f_osc * v1_dc * v1_dc * s_fl) / (df_safe * df_safe)
        l_white_dbc.append(float(10.0 * math.log10(max(lw_lin, 1.0e-30))))
        l_flicker_dbc.append(float(10.0 * math.log10(max(lf_lin, 1.0e-30))))
        l_total_dbc.append(float(10.0 * math.log10(max(lw_lin + lf_lin, 1.0e-30))))

    return {
        "schema_version": "1.0",
        "topology": "colpitts_hemt",
        "method": "kurokawa_autonomous_hb_demir_ppv",
        "converged": bool(converged),
        "newton_iters": int(iters),
        "rel_residual": float(rel_res),
        "f_tank_hz": float(f0_est),
        "f_startup_kurokawa_hz": float(f_start),
        "f_osc_hz": float(f_osc),
        "dc_operating_point": {"v_gs_v": vg_dc, "v_ds_v": vd_dc, "g_m_s": float(gm_op[0])},
        "v_fund_amp_v": v_fund_amp,
        "v_harmonics_gate": x[:n_u].tolist(),
        "v_harmonics_drain": x[n_u:].tolist(),
        "v_harmonics": x[n_u:].tolist(),
        "ppv_hb": v1_hb.tolist(),
        "ppv_time": ppv_d_t.tolist(),
        "ppv_dc": v1_dc,
        "ppv_rms_sq": gamma_rms_sq,
        "demir_c_white": float(c_white),
        "s_i_white_a2_hz": float(s_i_white),
        "f_offsets_hz": f_offs.tolist(),
        "phase_noise_white_dbc_hz": l_white_dbc,
        "phase_noise_flicker_dbc_hz": l_flicker_dbc,
        "phase_noise_total_dbc_hz": l_total_dbc,
        "svd_null_ratio": float(s_svd[-1] / max(s_svd[0], 1.0e-30)),
    }


def solve_autonomous_oscillator_hb(
    *,
    topology: str = "vdp_rlc",
    r_ohm: float = 100.0,
    l_h: float = 1.0e-9,
    c_f: float = 1.0e-12,
    g_neg_s: float = 0.02,
    g_cubic_s_per_v2: float = 0.01,
    g_quad_s_per_v: float = 0.0,
    n_harmonics: int = 7,
    f_offsets_hz: Sequence[float] | np.ndarray | None = None,
    temp_k: float = 290.0,
    flicker_kf: float = 0.0,
    flicker_af: float = 2.0,
    noise_current_psd_a2_hz: float | None = None,
    tol_rel: float = 1.0e-11,
    max_iters: int = 60,
    f_scan_min_hz: float | None = None,
    f_scan_max_hz: float | None = None,
    y_tank_fn: Any | None = None,
    i_nl_fn: Any | None = None,
    c1_f: float = 2.0e-12,
    c2_f: float = 2.0e-12,
    r_esr_ohm: float = 2.0,
    r_gg_ohm: float = 1000.0,
    r_dd_ohm: float = 10.0,
    v_gg_v: float = -0.35,
    v_dd_v: float = 3.0,
    device_params: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Autonomous oscillator Kurokawa startup + augmented HB + Demir Floquet PPV phase noise.

    Supported `topology` modes:
    - `"vdp_rlc"` (default, backward compatible): cubic negative-conductance parallel RLC tank.
    - `"diode_resonator"`: Shockley junction diode (`I_s*(exp(V/(n V_T))-1)`) + negative-conductance
      active resonator across a parallel RLC tank.
    - `"colpitts_hemt"`: 2-node Angelov HEMT Colpitts/Pierce LC transistor oscillator with exact
      DC bias solve, Kurokawa drain-admittance startup scan, and 2-node Demir Floquet PPV.

    Solves `[F_HB(V, f_osc); Im(V_1)] = 0` to `rel_res <= tol_rel` and computes the exact
    Demir-Mehrotra-Roychowdhury Floquet PPV `v_1(t)` and SSB phase noise `L(df)`.
    """
    topo = str(topology).strip().lower()
    if topo == "colpitts_hemt":
        return _solve_colpitts_hemt_oscillator_hb(
            c1_f=float(c1_f),
            c2_f=float(c2_f),
            l_h=float(l_h) if l_h != 1.0e-9 else 2.0e-9,
            r_tank_ohm=float(r_ohm) if r_ohm != 100.0 else 250.0,
            r_esr_ohm=float(r_esr_ohm),
            r_gg_ohm=float(r_gg_ohm),
            r_dd_ohm=float(r_dd_ohm),
            v_gg_v=float(v_gg_v),
            v_dd_v=float(v_dd_v),
            n_harmonics=int(n_harmonics),
            f_offsets_hz=f_offsets_hz,
            temp_k=float(temp_k),
            flicker_kf=float(flicker_kf),
            flicker_af=float(flicker_af),
            tol_rel=min(float(tol_rel), 1.0e-9) if tol_rel > 1.0e-9 else float(tol_rel),
            max_iters=int(max_iters),
            device_params=device_params,
        )
    if topo == "diode_resonator" and i_nl_fn is None:
        dp = dict(DEFAULT_SHOCKLEY_DIODE_PARAMS)
        if device_params:
            dp.update({str(k): float(v) for k, v in device_params.items()})
        i_s = float(dp["i_s"])
        inv_nvt = 1.0 / max(float(dp["n_ideality"]) * float(dp["v_t"]), 1.0e-9)
        v_crit = float(dp["v_crit"])
        g_neg_eff = float(g_neg_s)

        def _diode_neg_i_nl(v_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            va = np.asarray(v_arr, dtype=np.float64)
            # Symmetric anti-parallel Shockley diode limiter + negative conductance
            i_tot = -g_neg_eff * va
            g_tot = np.full_like(va, -g_neg_eff)
            for sgn in (1.0, -1.0):
                u = sgn * va
                lo = u <= v_crit
                if np.any(lo):
                    ex = np.exp(np.clip(u[lo] * inv_nvt, -60.0, 60.0))
                    i_tot[lo] += sgn * i_s * (ex - 1.0)
                    g_tot[lo] += i_s * inv_nvt * ex
                hi = ~lo
                if np.any(hi):
                    ex_c = math.exp(min(v_crit * inv_nvt, 60.0))
                    g_c = i_s * inv_nvt * ex_c
                    i_tot[hi] += sgn * (i_s * (ex_c - 1.0) + g_c * (u[hi] - v_crit))
                    g_tot[hi] += g_c
            return i_tot, g_tot

        i_nl_fn = _diode_neg_i_nl
    elif topo not in ("vdp_rlc", "diode_resonator"):
        raise ValueError(
            f"Unknown oscillator topology {topology!r}; expected "
            "'vdp_rlc', 'diode_resonator', or 'colpitts_hemt'."
        )
    k_b = 1.380_649e-23
    h = max(1, int(n_harmonics))
    k_freqs = h + 1
    n_u = 1 + 2 * h
    n_t = max(64, 1 << int(math.ceil(math.log2(max(8 * h + 4, 32)))))
    thetas = 2.0 * math.pi * np.arange(n_t, dtype=np.float64) / float(n_t)
    cos_mat = np.column_stack([np.cos(k * thetas) for k in range(1, k_freqs)])
    sin_mat = np.column_stack([np.sin(k * thetas) for k in range(1, k_freqs)])
    g_tank = 1.0 / max(float(r_ohm), 1.0e-12)
    l_val = max(float(l_h), 1.0e-18)
    c_val = max(float(c_f), 1.0e-21)
    f0_tank = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
    g_n = float(g_neg_s)
    g_q = float(g_quad_s_per_v)
    g_c = float(g_cubic_s_per_v2)

    def _y_tank(f_hz: float) -> complex:
        if y_tank_fn is not None:
            return complex(y_tank_fn(float(f_hz)))
        if f_hz <= 0.0:
            return complex(g_tank, 0.0)
        w = 2.0 * math.pi * float(f_hz)
        return complex(g_tank, w * c_val - 1.0 / (w * l_val))

    def _dy_tank_df(f_hz: float) -> complex:
        if f_hz <= 0.0:
            return 0.0j
        if y_tank_fn is not None:
            df = max(1.0e-6 * f_hz, 1.0)
            return (_y_tank(f_hz + df) - _y_tank(f_hz - df)) / (2.0 * df)
        w = 2.0 * math.pi * float(f_hz)
        return complex(0.0, 2.0 * math.pi * (c_val + 1.0 / (w * w * l_val)))

    def _eval_dev(v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if i_nl_fn is not None:
            i_t, g_t = i_nl_fn(v_t)
            return np.asarray(i_t, dtype=np.float64), np.asarray(g_t, dtype=np.float64)
        i_t = -g_n * v_t + g_q * (v_t * v_t) + g_c * (v_t * v_t * v_t)
        g_t = -g_n + 2.0 * g_q * v_t + 3.0 * g_c * (v_t * v_t)
        return i_t, g_t

    def _idft_real(x_vec: np.ndarray) -> np.ndarray:
        v = np.full(n_t, float(x_vec[0]), dtype=np.float64)
        for k in range(1, k_freqs):
            v += float(x_vec[2 * k - 1]) * cos_mat[:, k - 1]
            v -= float(x_vec[2 * k]) * sin_mat[:, k - 1]
        return v

    def _dft_real(sig_t: np.ndarray) -> np.ndarray:
        out = np.empty(n_u, dtype=np.float64)
        inv_nt = 1.0 / float(n_t)
        out[0] = float(np.sum(sig_t)) * inv_nt
        for k in range(1, k_freqs):
            out[2 * k - 1] = 2.0 * float(np.sum(sig_t * cos_mat[:, k - 1])) * inv_nt
            out[2 * k] = -2.0 * float(np.sum(sig_t * sin_mat[:, k - 1])) * inv_nt
        return out

    # Step 1: Kurokawa auxiliary-probe startup frequency scan
    f_lo = float(f_scan_min_hz) if f_scan_min_hz is not None else 0.5 * f0_tank
    f_hi = float(f_scan_max_hz) if f_scan_max_hz is not None else 1.8 * f0_tank
    scan_fs = np.linspace(f_lo, f_hi, 81)
    y_im_vals = np.array([_y_tank(float(f)).imag for f in scan_fs], dtype=np.float64)
    f_start = f0_tank
    for i in range(scan_fs.size - 1):
        if y_im_vals[i] * y_im_vals[i + 1] <= 0.0:
            f_start = float(
                brentq(
                    lambda f: float(_y_tank(float(f)).imag),
                    float(scan_fs[i]),
                    float(scan_fs[i + 1]),
                    xtol=1.0e-6,
                )
            )
            break
    g_load_start = float(_y_tank(f_start).real)
    # Describing function / startup initial amplitude
    if topo == "diode_resonator" and g_n > g_load_start:
        a_init = 0.72
    elif g_n > g_load_start and g_c > 0.0:
        a_init = math.sqrt(4.0 * (g_n - g_load_start) / (3.0 * g_c))
    else:
        raise ValueError(
            f"Kurokawa oscillation startup condition violated: g_neg={g_n} <= g_tank={g_load_start}"
        )

    # Basis matrix for analytical time-domain Jacobian assembly
    basis = np.empty((n_t, n_u), dtype=np.float64)
    basis[:, 0] = 1.0
    for k in range(1, k_freqs):
        basis[:, 2 * k - 1] = cos_mat[:, k - 1]
        basis[:, 2 * k] = -sin_mat[:, k - 1]
    dft_w = np.empty((n_u, n_t), dtype=np.float64)
    dft_w[0, :] = 1.0 / float(n_t)
    for k in range(1, k_freqs):
        dft_w[2 * k - 1, :] = 2.0 * cos_mat[:, k - 1] / float(n_t)
        dft_w[2 * k, :] = -2.0 * sin_mat[:, k - 1] / float(n_t)

    def _assemble_hb_system(
        x_vec: np.ndarray, f_osc: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_t = _idft_real(x_vec)
        i_t, g_t = _eval_dev(v_t)
        res = _dft_real(i_t)
        j_hb = dft_w @ (g_t[:, np.newaxis] * basis)
        df_dfosc = np.zeros(n_u, dtype=np.float64)

        # DC anchor (k=0)
        y0 = _y_tank(0.0).real
        res[0] += y0 * x_vec[0]
        j_hb[0, 0] += y0

        for k in range(1, k_freqs):
            fk = float(k) * f_osc
            yk = _y_tank(fk)
            dyk = _dy_tank_df(fk) * float(k)
            vk = complex(x_vec[2 * k - 1], x_vec[2 * k])
            yk_vk = yk * vk
            res[2 * k - 1] += yk_vk.real
            res[2 * k] += yk_vk.imag
            j_hb[2 * k - 1, 2 * k - 1] += yk.real
            j_hb[2 * k - 1, 2 * k] -= yk.imag
            j_hb[2 * k, 2 * k - 1] += yk.imag
            j_hb[2 * k, 2 * k] += yk.real
            d_vk = dyk * vk
            df_dfosc[2 * k - 1] = d_vk.real
            df_dfosc[2 * k] = d_vk.imag
        return res, j_hb, df_dfosc, v_t

    # Step 2: Augmented Newton-Raphson on [F_HB(V, f_osc); Im(V_1)] = 0
    x = np.zeros(n_u, dtype=np.float64)
    x[1] = a_init
    f_osc = f_start
    converged = False
    iters = 0
    rel_res = 1.0
    j_hb_fin = np.zeros((n_u, n_u), dtype=np.float64)
    df_dfosc_fin = np.zeros(n_u, dtype=np.float64)
    v_t_fin = np.zeros(n_t, dtype=np.float64)

    for it in range(1, max(1, int(max_iters)) + 1):
        iters = it
        res, j_hb, df_dfosc, v_t = _assemble_hb_system(x, f_osc)
        j_hb_fin = j_hb
        df_dfosc_fin = df_dfosc
        v_t_fin = v_t
        gauge = float(x[2])
        f_aug = np.concatenate([res, [gauge]])
        scale = max(g_tank * float(np.linalg.norm(x)), 1.0e-12)
        rel_res = float(np.linalg.norm(f_aug) / scale)
        if rel_res <= float(tol_rel):
            converged = True
            break
        # Scale frequency unknown by f_start for well-conditioned augmented Jacobian
        j_aug = np.zeros((n_u + 1, n_u + 1), dtype=np.float64)
        j_aug[:n_u, :n_u] = j_hb
        j_aug[:n_u, n_u] = df_dfosc * f_start
        j_aug[n_u, 2] = 1.0
        step = np.linalg.solve(j_aug, -f_aug)
        dx = step[:n_u]
        df_step = float(step[n_u]) * f_start

        # Armijo backtracking line search
        alpha = 1.0
        cur_nrm = float(np.linalg.norm(f_aug))
        while alpha > 1.0e-4:
            x_try = x + alpha * dx
            f_try = max(0.1 * f0_tank, f_osc + alpha * df_step)
            r_try, _, _, _ = _assemble_hb_system(x_try, f_try)
            f_try_aug = np.concatenate([r_try, [float(x_try[2])]])
            if float(np.linalg.norm(f_try_aug)) < (1.0 - 1.0e-4 * alpha) * cur_nrm:
                x = x_try
                f_osc = f_try
                break
            alpha *= 0.5
        else:
            x = x + 0.25 * dx
            f_osc = max(0.1 * f0_tank, f_osc + 0.25 * df_step)

    # Step 3: Exact Demir-Mehrotra-Roychowdhury Floquet PPV v_1(t)
    # Left null vector of un-gauged autonomous HB Jacobian J_HB^T * w = 0
    u_svd, _s_svd, _vt_svd = np.linalg.svd(j_hb_fin, full_matrices=True)
    w_ppv_hb = u_svd[:, -1].copy()
    dq_dt_hb = df_dfosc_fin * f_osc
    parseval_w = np.full(n_u, 0.5, dtype=np.float64)
    parseval_w[0] = 1.0
    v1_hb_raw = w_ppv_hb / parseval_w
    biortho = float(np.sum(parseval_w * v1_hb_raw * dq_dt_hb))
    if abs(biortho) <= 1.0e-30:
        raise RuntimeError("Degenerate autonomous PPV biorthogonality normalization")
    v1_hb = v1_hb_raw / biortho
    ppv_t = _idft_real(v1_hb)
    gamma_rms_sq = float(np.mean(ppv_t * ppv_t))
    v1_dc = float(np.mean(ppv_t))

    s_i_white = (
        float(noise_current_psd_a2_hz)
        if noise_current_psd_a2_hz is not None
        else 4.0 * k_b * max(float(temp_k), 0.0) * g_tank
    )
    c_white = 0.5 * gamma_rms_sq * s_i_white

    f_offs = (
        np.asarray(f_offsets_hz, dtype=np.float64).ravel()
        if f_offsets_hz is not None
        else np.array([1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7], dtype=np.float64)
    )
    i_t_fin, _ = _eval_dev(v_t_fin)
    i_abs_mean = float(np.mean(np.abs(i_t_fin)))
    l_white_dbc: list[float] = []
    l_flicker_dbc: list[float] = []
    l_total_dbc: list[float] = []
    for df in f_offs:
        df_safe = max(float(df), 1.0e-3)
        lw_lin = (c_white * f_osc * f_osc) / (
            df_safe * df_safe + (math.pi * c_white * f_osc * f_osc) ** 2
        )
        lf_lin = 0.0
        if flicker_kf > 0.0 and abs(v1_dc) > 0.0:
            s_fl = float(flicker_kf) * (i_abs_mean ** float(flicker_af)) / df_safe
            lf_lin = 0.5 * (f_osc * f_osc * v1_dc * v1_dc * s_fl) / (df_safe * df_safe)
        l_white_dbc.append(float(10.0 * math.log10(max(lw_lin, 1.0e-30))))
        l_flicker_dbc.append(float(10.0 * math.log10(max(lf_lin, 1.0e-30))))
        l_total_dbc.append(float(10.0 * math.log10(max(lw_lin + lf_lin, 1.0e-30))))

    v_fund_amp = float(math.hypot(x[1], x[2]))
    return {
        "schema_version": "1.0",
        "topology": topo,
        "method": "kurokawa_autonomous_hb_demir_ppv",
        "converged": bool(converged),
        "newton_iters": int(iters),
        "rel_residual": float(rel_res),
        "f_tank_hz": float(f0_tank),
        "f_startup_kurokawa_hz": float(f_start),
        "f_osc_hz": float(f_osc),
        "v_fund_amp_v": v_fund_amp,
        "v_harmonics": x.tolist(),
        "ppv_hb": v1_hb.tolist(),
        "ppv_time": ppv_t.tolist(),
        "ppv_dc": v1_dc,
        "ppv_rms_sq": gamma_rms_sq,
        "demir_c_white": float(c_white),
        "s_i_white_a2_hz": float(s_i_white),
        "f_offsets_hz": f_offs.tolist(),
        "phase_noise_white_dbc_hz": l_white_dbc,
        "phase_noise_flicker_dbc_hz": l_flicker_dbc,
        "phase_noise_total_dbc_hz": l_total_dbc,
        "svd_null_ratio": float(_s_svd[-1] / max(_s_svd[0], 1.0e-30)),
    }


__all__ = [
    "DEFAULT_ANGELOV_HEMT_PARAMS",
    "DEFAULT_SHOCKLEY_DIODE_PARAMS",
    "HBResult",
    "PHDXParamsResult",
    "build_hb_receipt",
    "build_load_pull_receipt",
    "build_single_tone_grid",
    "build_two_tone_grid",
    "compute_hb_conversion_matrix",
    "compute_hb_cyclostationary_noise",
    "compute_pin_sweep_and_p1db",
    "compute_single_tone_metrics_and_adjoint",
    "compute_two_tone_imd3_and_adjoint",
    "dsparam_to_dyparam",
    "embed_2port_em_for_1port_diode",
    "embed_2port_em_networks_for_hemt",
    "embed_load_pull_point",
    "eval_compact_thermal_admittance",
    "eval_hb_residual_and_jacobian",
    "export_ndf_stability_json",
    "extract_phd_x_parameters",
    "gamma_to_admittance",
    "gamma_to_impedance",
    "generate_smith_grid",
    "inspect_osdi_library",
    "load_em_network_from_touchstone",
    "parse_osdi_params_arg",
    "parse_pin_sweep_arg",
    "resolve_osdi_terminal_mapping",
    "run_hb_case",
    "run_hb_load_pull",
    "solve_autonomous_oscillator_hb",
    "solve_multi_device_hb",
    "solve_piecewise_hb",
    "sparam_to_yparam",
    "yparam_to_sparam",
]
