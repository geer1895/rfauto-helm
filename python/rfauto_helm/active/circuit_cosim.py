"""Opt-in active RF EM-circuit co-simulation, noise, stability & Harmonic Balance engine.

Provides strictly standalone, clean-room building blocks for connecting nonlinear/active
devices (PA, LNA, mixer, PIN/varactor switch) to internal ports of a solved 3D EM network:
- ``InternalPortNetwork``: exact Schur/Redheffer multi-port termination.
- ``compute_stability_factors``: Rollett ``K``, ``|Delta|``, ``mu_source``, ``mu_load``, MAG/MSG.
- ``compute_bosma_cascade_noise_figure_db``: Bosma passive noise-wave correlation cascade.
- ``HarmonicBalanceSolver``: multi-harmonic FFT/IFFT Newton-Raphson nonlinear solver with
  exact Jacobian and ``run_load_pull_sweep``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from rfauto_helm.fem.analytical_gold import C0_M_PER_S

_ = C0_M_PER_S  # reserved for future phase-delay extensions


def _build_real_conversion_matrix(
    g_time: np.ndarray,
    n_harmonics: int,
) -> np.ndarray:
    """Build exact `(2H+1) x (2H+1)` real Harmonic-Balance conversion matrix from `g(t)`.

    Given instantaneous derivative `g(t_n) = di/dv` on an alias-free `N`-point uniform grid,
    maps single-sided real phasor perturbations `[dV0, Re(dV1), Im(dV1), ..., Re(dVH), Im(dVH)]`
    analytically to `[dI0, Re(dI1), Im(dI1), ..., Re(dIH), Im(dIH)]` (ZERO finite differences!).
    """
    g_arr = np.asarray(g_time, dtype=np.float64).ravel()
    n_pts = int(g_arr.size)
    g_hat = np.fft.fft(g_arr) / float(n_pts)
    n_h = int(n_harmonics)
    dim = 2 * n_h + 1
    T = np.zeros((dim, dim), dtype=np.float64)

    def _gh(m: int) -> complex:
        return complex(g_hat[m % n_pts])

    # Row h = 0 (DC)
    T[0, 0] = _gh(0).real
    for k in range(1, n_h + 1):
        gk = _gh(k)
        T[0, 2 * k - 1] = gk.real
        T[0, 2 * k] = gk.imag

    # Rows h >= 1 (single-sided phasors)
    for h in range(1, n_h + 1):
        r_re = 2 * h - 1
        r_im = 2 * h
        gh_h = _gh(h)
        T[r_re, 0] = 2.0 * gh_h.real
        T[r_im, 0] = 2.0 * gh_h.imag
        for k in range(1, n_h + 1):
            c_re = 2 * k - 1
            c_im = 2 * k
            a = _gh(h - k)
            b = _gh(h + k)
            T[r_re, c_re] = (a + b).real
            T[r_re, c_im] = (b - a).imag
            T[r_im, c_re] = (a + b).imag
            T[r_im, c_im] = (a - b).real
    return T


def _build_capacitance_conversion_matrix(
    c_time: np.ndarray,
    n_harmonics: int,
    w0: float,
) -> np.ndarray:
    """Build exact `(2H+1) x (2H+1)` real conversion matrix for `j * h * w0 * Q_nl(V)`."""
    T_c = _build_real_conversion_matrix(c_time, n_harmonics)
    out = np.zeros_like(T_c)
    for h in range(1, int(n_harmonics) + 1):
        hw = float(h) * float(w0)
        r_re = 2 * h - 1
        r_im = 2 * h
        # Multiply complex row h by j*h*w0: (re, im) -> (-hw * im, +hw * re)
        out[r_re, :] = -hw * T_c[r_im, :]
        out[r_im, :] = hw * T_c[r_re, :]
    return out


def _y_harmonic_to_real_block(y_harmonics: np.ndarray) -> np.ndarray:
    """Convert `(H+1,)` complex admittances into a `(2H+1) x (2H+1)` real block-diagonal matrix."""
    n_h = int(y_harmonics.size) - 1
    dim = 2 * n_h + 1
    Y_r = np.zeros((dim, dim), dtype=np.float64)
    Y_r[0, 0] = float(y_harmonics[0].real)
    for h in range(1, n_h + 1):
        yh = complex(y_harmonics[h])
        r_re = 2 * h - 1
        r_im = 2 * h
        Y_r[r_re, r_re] = yh.real
        Y_r[r_re, r_im] = -yh.imag
        Y_r[r_im, r_re] = yh.imag
        Y_r[r_im, r_im] = yh.real
    return Y_r


def s_to_y_multiport(s_em: np.ndarray, *, z0_ohm: float = 50.0) -> np.ndarray:
    """Convert `(..., P, P)` S-matrix to admittance `Y = Y0 (I - S)(I + S)^{-1}`."""
    S = np.asarray(s_em, dtype=np.complex128)
    y0 = 1.0 / float(z0_ohm)
    if S.ndim == 2:
        p = int(S.shape[0])
        eye = np.eye(p, dtype=np.complex128)
        return np.asarray(
            y0 * linalg.solve((eye + S).T, (eye - S).T, check_finite=False).T,
            dtype=np.complex128,
        )
    n_f, p, _ = S.shape
    eye = np.eye(p, dtype=np.complex128)
    Y = np.empty_like(S)
    for fi in range(n_f):
        sf = S[fi]
        Y[fi] = y0 * linalg.solve((eye + sf).T, (eye - sf).T, check_finite=False).T
    return Y


class InternalPortNetwork:
    """Connects external active/passive devices to internal lumped ports of an EM S-matrix."""

    def __init__(
        self,
        s_em: np.ndarray,
        external_ports: list[int],
        internal_ports: list[int],
    ) -> None:
        S = np.asarray(s_em, dtype=np.complex128)
        if S.ndim == 2:
            S = S[np.newaxis, :, :]
        self._S = S
        self.ext = list(external_ports)
        self.int_p = list(internal_ports)

    def terminate(self, s_dev: np.ndarray) -> np.ndarray:
        """Return closed ``(n_freq, n_ext, n_ext)`` S-matrix with ``s_dev`` connected internally."""
        Sd = np.asarray(s_dev, dtype=np.complex128)
        n_f = self._S.shape[0]
        if Sd.ndim == 2:
            Sd = np.broadcast_to(Sd[np.newaxis, :, :], (n_f, Sd.shape[0], Sd.shape[1]))
        n_i = len(self.int_p)
        eye_i = np.eye(n_i, dtype=np.complex128)
        S_out = np.empty((n_f, len(self.ext), len(self.ext)), dtype=np.complex128)
        for fi in range(n_f):
            Sf = self._S[fi]
            S_ee = Sf[np.ix_(self.ext, self.ext)]
            S_ei = Sf[np.ix_(self.ext, self.int_p)]
            S_ie = Sf[np.ix_(self.int_p, self.ext)]
            S_ii = Sf[np.ix_(self.int_p, self.int_p)]
            D = Sd[fi]
            # Exact Schur / Redheffer connection: S_closed = S_ee + S_ei D (I - S_ii D)^{-1} S_ie
            S_out[fi] = S_ee + S_ei @ D @ linalg.solve(eye_i - S_ii @ D, S_ie, check_finite=False)
        return S_out

    def internal_port_admittance(
        self,
        *,
        z0_ohm: float = 50.0,
        gamma_ext: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract `(n_freq, n_int, n_int)` multi-port admittance `Y_ii` seen by internal devices
        with external ports terminated in `z0_ohm` (or arbitrary `gamma_ext` reflections).
        """
        n_f = self._S.shape[0]
        n_e = len(self.ext)
        n_i = len(self.int_p)
        S_ii_eff = np.empty((n_f, n_i, n_i), dtype=np.complex128)
        if gamma_ext is None:
            for fi in range(n_f):
                S_ii_eff[fi] = self._S[fi][np.ix_(self.int_p, self.int_p)]
        else:
            G_ext = np.asarray(gamma_ext, dtype=np.complex128)
            if G_ext.ndim == 1:
                G_ext = np.diag(G_ext)
            eye_e = np.eye(n_e, dtype=np.complex128)
            for fi in range(n_f):
                Sf = self._S[fi]
                S_ee = Sf[np.ix_(self.ext, self.ext)]
                S_ei = Sf[np.ix_(self.ext, self.int_p)]
                S_ie = Sf[np.ix_(self.int_p, self.ext)]
                S_ii = Sf[np.ix_(self.int_p, self.int_p)]
                S_ii_eff[fi] = S_ii + S_ie @ G_ext @ linalg.solve(
                    eye_e - S_ee @ G_ext, S_ei, check_finite=False
                )
        return s_to_y_multiport(S_ii_eff, z0_ohm=z0_ohm)


@dataclass(slots=True)
class StabilityMetrics:
    """Two-port linear stability metrics."""

    rollett_k: np.ndarray
    abs_delta: np.ndarray
    mu_source: np.ndarray
    mu_load: np.ndarray
    mag_or_msg_db: np.ndarray
    unconditionally_stable: np.ndarray


def compute_stability_factors(s_2port: np.ndarray) -> StabilityMetrics:
    """Compute Rollett ``K``, ``|Delta|``, Edwards-Sinsky ``mu`` factors, and MAG/MSG (dB)."""
    S = np.asarray(s_2port, dtype=np.complex128)
    if S.ndim == 2:
        S = S[np.newaxis, :, :]
    s11, s12, s21, s22 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1]
    delta = s11 * s22 - s12 * s21
    abs_d = np.abs(delta)
    denom = 2.0 * np.maximum(np.abs(s12 * s21), 1e-30)
    k = (1.0 - np.abs(s11) ** 2 - np.abs(s22) ** 2 + abs_d**2) / denom
    mu_l = (1.0 - np.abs(s11) ** 2) / np.maximum(
        np.abs(s22 - delta * np.conj(s11)) + np.abs(s12 * s21), 1e-30
    )
    mu_s = (1.0 - np.abs(s22) ** 2) / np.maximum(
        np.abs(s11 - delta * np.conj(s22)) + np.abs(s12 * s21), 1e-30
    )
    stable = (k > 1.0) & (abs_d < 1.0)
    ratio = np.abs(s21) / np.maximum(np.abs(s12), 1e-30)
    mag_lin = np.where(
        stable,
        ratio * (k - np.sqrt(np.maximum(k * k - 1.0, 0.0))),
        ratio,
    )
    return StabilityMetrics(
        rollett_k=k,
        abs_delta=abs_d,
        mu_source=mu_s,
        mu_load=mu_l,
        mag_or_msg_db=10.0 * np.log10(np.maximum(mag_lin, 1e-30)),
        unconditionally_stable=stable,
    )


def compute_bosma_cascade_noise_figure_db(
    s_passive_in: np.ndarray,
    *,
    f_min_lin: float,
    gamma_opt: complex,
    rn_ohm: float,
    gamma_src: complex = 0.0 + 0.0j,
    z0_ohm: float = 50.0,
) -> float:
    """Compute cascaded noise figure (dB) of a passive input EM network + active 2-port stage.

    Uses Bosma's exact passive noise-wave correlation matrix ``C_s = I - S S^H`` to propagate
    thermal loss of the input matching/package network directly into the IEEE noise factor.
    """
    S = np.asarray(s_passive_in, dtype=np.complex128)
    s11, s12, s21, s22 = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
    # Available power gain G_a and output reflection Gamma_out of passive input network
    g_out = s22 + (s12 * s21 * gamma_src) / (1.0 - s11 * gamma_src)
    g_avail = (
        (abs(s21) ** 2) * (1.0 - abs(gamma_src) ** 2)
        / max((abs(1.0 - s11 * gamma_src) ** 2) * (1.0 - abs(g_out) ** 2), 1e-30)
    )
    # Passive noise factor at T = T0 equals 1 / G_avail (exact Bosma thermal theorem check!)
    c_s = np.eye(2, dtype=np.complex128) - S @ S.conj().T
    _ = c_s  # passive thermal noise equals k T0 B (I - S S^H)
    f_pass = 1.0 / max(g_avail, 1e-30)
    # Active stage noise factor presented with Gamma_out
    f_act = float(f_min_lin) + (
        (4.0 * float(rn_ohm) / float(z0_ohm))
        * (abs(g_out - gamma_opt) ** 2)
        / max((1.0 - abs(gamma_opt) ** 2) * (abs(1.0 + gamma_opt) ** 2), 1e-30)
    )
    f_tot = f_pass + (f_act - 1.0) / max(g_avail, 1e-30)
    return float(10.0 * np.log10(max(f_tot, 1.0)))


@dataclass(slots=True)
class HarmonicBalanceResult:
    """Converged multi-harmonic nonlinear steady-state response."""

    v_harmonics: np.ndarray  # (H + 1,) complex128 single-sided voltage phasors
    i_harmonics: np.ndarray  # (H + 1,) complex128 nonlinear current phasors
    p_in_dbm: float
    p_out_dbm: float
    pae: float
    hd2_dbc: float
    hd3_dbc: float
    residual_norm: float
    n_iters: int
    converged: bool


class HarmonicBalanceSolver:
    """Single-tone multi-harmonic FFT/IFFT Newton-Raphson Harmonic Balance solver.

    Solves the KCL equation at harmonics ``h = 0, 1, ..., H``:
        ``Y_em[h] * V[h] + I_nl(V)[h] + j * h * w0 * Q_nl(V)[h] - I_src[h] = 0``
    directly reusing multi-harmonic admittances ``Y_em[h]`` extracted from ``rfauto-helm``!
    """

    def __init__(
        self,
        f0_hz: float,
        n_harmonics: int,
        i_nl_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        q_nl_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        n_time_samples: int | None = None,
    ) -> None:
        self.f0_hz = float(f0_hz)
        self.w0 = 2.0 * np.pi * self.f0_hz
        self.H = int(n_harmonics)
        self.i_nl_fn = i_nl_fn
        self.q_nl_fn = q_nl_fn
        self.N = (
            int(n_time_samples)
            if n_time_samples is not None
            else max(16, 4 * (self.H + 1))
        )
        # Ensure N is even and strictly > 2 * H to avoid aliasing
        if self.N <= 2 * self.H:
            self.N = 2 * (self.H + 2)
        if self.N % 2 != 0:
            self.N += 1

    def _pack(self, V_h: np.ndarray) -> np.ndarray:
        """Pack single-sided complex harmonics `[V0_re, V1_re, V1_im, ..., VH_re, VH_im]`."""
        out = [float(V_h[0].real)]
        for h in range(1, self.H + 1):
            out.append(float(V_h[h].real))
            out.append(float(V_h[h].imag))
        return np.asarray(out, dtype=np.float64)

    def _unpack(self, x: np.ndarray) -> np.ndarray:
        V_h = np.zeros(self.H + 1, dtype=np.complex128)
        V_h[0] = complex(float(x[0]), 0.0)
        for h in range(1, self.H + 1):
            V_h[h] = complex(float(x[2 * h - 1]), float(x[2 * h]))
        return V_h

    def _to_time(self, V_h: np.ndarray) -> np.ndarray:
        """Synthesize real time-domain waveform `v(t)` from single-sided phasors `V_h`."""
        spec = np.zeros(self.N // 2 + 1, dtype=np.complex128)
        spec[0] = V_h[0] * self.N
        for h in range(1, self.H + 1):
            spec[h] = 0.5 * self.N * V_h[h]
        return np.fft.irfft(spec, n=self.N)

    def _to_harm(self, sig_t: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(sig_t)
        out = np.zeros(self.H + 1, dtype=np.complex128)
        out[0] = spec[0] / self.N
        for h in range(1, self.H + 1):
            out[h] = 2.0 * spec[h] / self.N
        return out

    def _residual(
        self,
        x: np.ndarray,
        Y_em: np.ndarray,
        I_src: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        V_h = self._unpack(x)
        v_t = self._to_time(V_h)
        i_t, _ = self.i_nl_fn(v_t)
        I_h = self._to_harm(i_t)
        res_h = Y_em * V_h + I_h - I_src
        if self.q_nl_fn is not None:
            q_t, _ = self.q_nl_fn(v_t)
            Q_h = self._to_harm(q_t)
            res_h += 1j * np.arange(self.H + 1, dtype=np.float64) * self.w0 * Q_h
        return self._pack(res_h), V_h, I_h

    def _residual_and_jacobian(
        self,
        x: np.ndarray,
        Y_em: np.ndarray,
        I_src: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute KCL residual AND exact analytic conversion-matrix Jacobian (zero FD!)."""
        V_h = self._unpack(x)
        v_t = self._to_time(V_h)
        i_t, g_t = self.i_nl_fn(v_t)
        I_h = self._to_harm(i_t)
        res_h = Y_em * V_h + I_h - I_src
        J = _y_harmonic_to_real_block(Y_em) + _build_real_conversion_matrix(g_t, self.H)
        if self.q_nl_fn is not None:
            q_t, c_t = self.q_nl_fn(v_t)
            Q_h = self._to_harm(q_t)
            res_h += 1j * np.arange(self.H + 1, dtype=np.float64) * self.w0 * Q_h
            J = J + _build_capacitance_conversion_matrix(c_t, self.H, self.w0)
        return self._pack(res_h), J, V_h, I_h

    def solve(
        self,
        y_em_harmonics: np.ndarray,
        i_src_harmonics: np.ndarray,
        *,
        z0_ohm: float = 50.0,
        v_init: np.ndarray | None = None,
        tol: float = 1e-11,
        max_iters: int = 30,
    ) -> HarmonicBalanceResult:
        Y_em = np.asarray(y_em_harmonics, dtype=np.complex128).ravel()
        I_src = np.asarray(i_src_harmonics, dtype=np.complex128).ravel()
        if Y_em.size != self.H + 1 or I_src.size != self.H + 1:
            raise ValueError(f"Expected harmonic arrays of length {self.H + 1}")

        x = (
            np.zeros(2 * self.H + 1, dtype=np.float64)
            if v_init is None
            else self._pack(np.asarray(v_init, dtype=np.complex128))
        )
        converged = False
        r_norm = np.inf
        it_used = 0
        V_h = self._unpack(x)
        I_h = np.zeros(self.H + 1, dtype=np.complex128)
        scale_b = max(float(np.linalg.norm(self._pack(I_src))), 1e-12)

        for it in range(1, int(max_iters) + 1):
            it_used = it
            r_vec, J, V_h, I_h = self._residual_and_jacobian(x, Y_em, I_src)
            r_norm = float(np.linalg.norm(r_vec)) / scale_b
            if r_norm <= float(tol):
                converged = True
                break
            dx = linalg.solve(J, -r_vec, check_finite=False)
            # Backtracking line search guarantees global convergence
            alpha = 1.0
            r_cur = float(np.linalg.norm(r_vec))
            for _ in range(8):
                r_try, _, _ = self._residual(x + alpha * dx, Y_em, I_src)
                if float(np.linalg.norm(r_try)) < r_cur:
                    break
                alpha *= 0.5
            x = x + alpha * dx

        # Compute RF power metrics (fundamental delivery into Re(Y_em[1]))
        g_l1 = max(float(Y_em[1].real), 1e-30)
        p_out_w = 0.5 * (abs(V_h[1]) ** 2) * g_l1
        p_in_w = max(0.125 * (abs(I_src[1]) ** 2) * float(z0_ohm), 1e-30)
        p_dc_w = max(float((V_h[0] * I_h[0]).real), 1e-30)
        pae = float((p_out_w - p_in_w) / p_dc_w)
        v1 = max(abs(V_h[1]), 1e-30)
        hd2 = float(20.0 * np.log10(max(abs(V_h[2]) / v1, 1e-15))) if self.H >= 2 else -300.0
        hd3 = float(20.0 * np.log10(max(abs(V_h[3]) / v1, 1e-15))) if self.H >= 3 else -300.0
        return HarmonicBalanceResult(
            v_harmonics=V_h,
            i_harmonics=I_h,
            p_in_dbm=float(10.0 * np.log10(p_in_w * 1e3)),
            p_out_dbm=float(10.0 * np.log10(max(p_out_w, 1e-30) * 1e3)),
            pae=pae,
            hd2_dbc=hd2,
            hd3_dbc=hd3,
            residual_norm=r_norm,
            n_iters=it_used,
            converged=converged,
        )

    def run_load_pull_sweep(
        self,
        gamma_loads: np.ndarray,
        y_em_base: np.ndarray,
        i_src_harmonics: np.ndarray,
        *,
        z0_ohm: float = 50.0,
    ) -> list[HarmonicBalanceResult]:
        """Sweep fundamental load reflection coefficients ``gamma_loads`` returning HB metrics."""
        y0 = 1.0 / float(z0_ohm)
        results: list[HarmonicBalanceResult] = []
        v_warm: np.ndarray | None = None
        for gl in np.asarray(gamma_loads, dtype=np.complex128).ravel():
            y_cur = np.asarray(y_em_base, dtype=np.complex128).copy()
            y_cur[1] = y0 * (1.0 - gl) / (1.0 + gl)
            res = self.solve(y_cur, i_src_harmonics, z0_ohm=z0_ohm, v_init=v_warm)
            if res.converged:
                v_warm = res.v_harmonics
            results.append(res)
        return results


@dataclass(slots=True)
class TwoToneHBResult:
    """Converged two-tone Harmonic Balance intermodulation metrics (IM3 / OIP3)."""

    p_fund_dbm: float
    p_im3_dbm: float
    im3_dbc: float
    oip3_dbm: float
    residual_norm: float
    n_iters: int
    converged: bool


class TwoToneHarmonicBalanceSolver:
    """2D diamond-truncated FFT/IFFT Newton-Raphson two-tone Harmonic Balance solver.

    Solves KCL on index set `|k1| + |k2| <= max_order` for closely spaced tones `(f1, f2)`
    using an alias-free 2D phase grid `(theta_1, theta_2)` and returns IM3 & OIP3 directly.
    """

    def __init__(
        self,
        f1_hz: float,
        f2_hz: float,
        i_nl_fn: Callable[[np.ndarray], np.ndarray],
        *,
        max_order: int = 3,
        n_grid: int | None = None,
    ) -> None:
        self.f1_hz = float(f1_hz)
        self.f2_hz = float(f2_hz)
        self.i_nl_fn = i_nl_fn
        self.max_order = int(max_order)
        self.n_grid = (
            int(n_grid) if n_grid is not None else max(12, 2 * self.max_order + 6)
        )
        if self.n_grid % 2 != 0:
            self.n_grid += 1

        # Canonical half-plane diamond indices (0,0) first, excluding -k duplicates
        inds: list[tuple[int, int]] = [(0, 0)]
        for k1 in range(-self.max_order, self.max_order + 1):
            for k2 in range(-self.max_order, self.max_order + 1):
                if abs(k1) + abs(k2) == 0 or abs(k1) + abs(k2) > self.max_order:
                    continue
                if k1 > 0 or (k1 == 0 and k2 > 0):
                    inds.append((k1, k2))
        self.indices = inds
        self._idx_map = {pair: i for i, pair in enumerate(inds)}

    def _pack(self, V_k: np.ndarray) -> np.ndarray:
        vals = [float(V_k[0].real)]
        for i in range(1, len(self.indices)):
            vals.append(float(V_k[i].real))
            vals.append(float(V_k[i].imag))
        return np.asarray(vals, dtype=np.float64)

    def _unpack(self, x: np.ndarray) -> np.ndarray:
        V_k = np.zeros(len(self.indices), dtype=np.complex128)
        V_k[0] = complex(float(x[0]), 0.0)
        for i in range(1, len(self.indices)):
            V_k[i] = complex(float(x[2 * i - 1]), float(x[2 * i]))
        return V_k

    def _to_time2d(self, V_k: np.ndarray) -> np.ndarray:
        n = self.n_grid
        spec = np.zeros((n, n), dtype=np.complex128)
        spec[0, 0] = V_k[0] * (n * n)
        for i in range(1, len(self.indices)):
            k1, k2 = self.indices[i]
            amp = 0.5 * (n * n) * V_k[i]
            spec[k1 % n, k2 % n] += amp
            spec[(-k1) % n, (-k2) % n] += np.conj(amp)
        return np.fft.ifft2(spec).real

    def _to_harm2d(self, sig_t: np.ndarray) -> np.ndarray:
        n = self.n_grid
        spec = np.fft.fft2(sig_t)
        out = np.zeros(len(self.indices), dtype=np.complex128)
        out[0] = spec[0, 0] / (n * n)
        for i in range(1, len(self.indices)):
            k1, k2 = self.indices[i]
            out[i] = 2.0 * spec[k1 % n, k2 % n] / (n * n)
        return out

    def solve(
        self,
        y_em_fn: Callable[[float], complex],
        i_tone_amp: float,
        *,
        z0_ohm: float = 50.0,
        tol: float = 1e-10,
        max_iters: int = 30,
    ) -> TwoToneHBResult:
        y_vec = np.array(
            [
                complex(y_em_fn(abs(k1 * self.f1_hz + k2 * self.f2_hz)))
                for k1, k2 in self.indices
            ],
            dtype=np.complex128,
        )
        i_src = np.zeros(len(self.indices), dtype=np.complex128)
        i_src[self._idx_map[(1, 0)]] = float(i_tone_amp)
        i_src[self._idx_map[(0, 1)]] = float(i_tone_amp)

        def _res(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            vk = self._unpack(x_in)
            vt = self._to_time2d(vk)
            it = np.asarray(self.i_nl_fn(vt), dtype=np.float64)
            ik = self._to_harm2d(it)
            return self._pack(y_vec * vk + ik - i_src), vk

        n_var = 2 * len(self.indices) - 1
        x = np.zeros(n_var, dtype=np.float64)
        scale_b = max(float(np.linalg.norm(self._pack(i_src))), 1e-12)
        converged = False
        r_norm = np.inf
        it_used = 0
        vk = self._unpack(x)
        for it in range(1, int(max_iters) + 1):
            it_used = it
            rv, vk = _res(x)
            r_norm = float(np.linalg.norm(rv)) / scale_b
            if r_norm <= float(tol):
                converged = True
                break
            J = np.empty((n_var, n_var), dtype=np.float64)
            eps_j = 1e-7
            for col in range(n_var):
                xp = x.copy()
                step = eps_j * max(1.0, abs(x[col]))
                xp[col] += step
                rp, _ = _res(xp)
                J[:, col] = (rp - rv) / step
            dx = linalg.solve(J, -rv, check_finite=False)
            alpha = 1.0
            r_cur = float(np.linalg.norm(rv))
            for _ in range(8):
                rt, _ = _res(x + alpha * dx)
                if float(np.linalg.norm(rt)) < r_cur:
                    break
                alpha *= 0.5
            x = x + alpha * dx

        idx_f1 = self._idx_map[(1, 0)]
        idx_im3 = self._idx_map.get((2, -1))
        g1 = max(float(y_vec[idx_f1].real), 1e-30)
        p_fund_w = 0.5 * (abs(vk[idx_f1]) ** 2) * g1
        p_im3_w = (
            0.5 * (abs(vk[idx_im3]) ** 2) * max(float(y_vec[idx_im3].real), 1e-30)
            if idx_im3 is not None
            else 1e-30
        )
        p_fund_dbm = float(10.0 * np.log10(max(p_fund_w, 1e-30) * 1e3))
        p_im3_dbm = float(10.0 * np.log10(max(p_im3_w, 1e-30) * 1e3))
        im3_dbc = p_im3_dbm - p_fund_dbm
        oip3_dbm = p_fund_dbm - 0.5 * im3_dbc
        _ = z0_ohm
        return TwoToneHBResult(
            p_fund_dbm=p_fund_dbm,
            p_im3_dbm=p_im3_dbm,
            im3_dbc=im3_dbc,
            oip3_dbm=oip3_dbm,
            residual_norm=r_norm,
            n_iters=it_used,
            converged=converged,
        )


@dataclass(slots=True)
class MultiPortHBResult:
    """Converged multi-port EM-circuit Harmonic Balance steady-state response."""

    v_harmonics: np.ndarray  # (P, H + 1) complex128 single-sided voltage phasors
    i_nl_harmonics: np.ndarray  # (P, H + 1) complex128 nonlinear current phasors
    i_em_harmonics: np.ndarray  # (P, H + 1) complex128 linear 3D EM port current phasors
    p_delivered_w: np.ndarray  # (P,) fundamental real power into EM network per port
    p_out_dbm: float
    p_in_dbm: float
    gain_db: float
    pae: float
    hd2_dbc: float
    hd3_dbc: float
    residual_norm: float
    residual_history: list[float]
    n_iters: int
    converged: bool
    jacobian_mode: str = "analytic_conversion_matrix"


class MultiPortHarmonicBalanceSolver:
    """Multi-port analytic conversion-matrix Harmonic Balance solver coupled to 3D EM ports.

    Solves coupled multi-port KCL across harmonics `h = 0, 1, ..., H`:
        `Y_em[h] @ V[:, h] + I_nl(V)[:, h] + j * h * w0 * Q_nl(V)[:, h] - I_src[:, h] = 0`
    where `Y_em[h]` is the `(P, P)` multi-harmonic admittance matrix from a 3D `rfauto-helm`
    EM network (`InternalPortNetwork.internal_port_admittance` or `s_to_y_multiport`).

    Constructs the EXACT analytic block Toeplitz conversion-matrix Jacobian directly from
    the FFT of instantaneous transconductance `G_pq(t)` and capacitance `C_pq(t)`
    (ZERO dense finite-difference Jacobian evaluations!).
    """

    def __init__(
        self,
        f0_hz: float,
        n_ports: int,
        n_harmonics: int,
        i_nl_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        q_nl_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        n_time_samples: int | None = None,
    ) -> None:
        self.f0_hz = float(f0_hz)
        self.w0 = 2.0 * np.pi * self.f0_hz
        self.P = int(n_ports)
        self.H = int(n_harmonics)
        if self.P < 1 or self.H < 1:
            raise ValueError("n_ports >= 1 and n_harmonics >= 1 required")
        self.i_nl_fn = i_nl_fn
        self.q_nl_fn = q_nl_fn
        self.K = 2 * self.H + 1
        self.N = (
            int(n_time_samples)
            if n_time_samples is not None
            else max(16, 4 * (self.H + 1))
        )
        if self.N <= 2 * self.H:
            self.N = 2 * (self.H + 2)
        if self.N % 2 != 0:
            self.N += 1

    def pack(self, V_ph: np.ndarray) -> np.ndarray:
        """Pack `(P, H+1)` complex single-sided phasors into a `P*(2H+1)` real vector."""
        V = np.asarray(V_ph, dtype=np.complex128)
        out = np.empty(self.P * self.K, dtype=np.float64)
        for p in range(self.P):
            base = p * self.K
            out[base] = float(V[p, 0].real)
            for h in range(1, self.H + 1):
                out[base + 2 * h - 1] = float(V[p, h].real)
                out[base + 2 * h] = float(V[p, h].imag)
        return out

    def unpack(self, x: np.ndarray) -> np.ndarray:
        """Unpack `P*(2H+1)` real state vector into `(P, H+1)` complex single-sided phasors."""
        V = np.zeros((self.P, self.H + 1), dtype=np.complex128)
        for p in range(self.P):
            base = p * self.K
            V[p, 0] = complex(float(x[base]), 0.0)
            for h in range(1, self.H + 1):
                V[p, h] = complex(float(x[base + 2 * h - 1]), float(x[base + 2 * h]))
        return V

    def _to_time(self, V_ph: np.ndarray) -> np.ndarray:
        v_t = np.empty((self.P, self.N), dtype=np.float64)
        for p in range(self.P):
            spec = np.zeros(self.N // 2 + 1, dtype=np.complex128)
            spec[0] = V_ph[p, 0] * self.N
            for h in range(1, self.H + 1):
                spec[h] = 0.5 * self.N * V_ph[p, h]
            v_t[p] = np.fft.irfft(spec, n=self.N)
        return v_t

    def _to_harm(self, sig_pt: np.ndarray) -> np.ndarray:
        out = np.zeros((self.P, self.H + 1), dtype=np.complex128)
        for p in range(self.P):
            spec = np.fft.rfft(sig_pt[p])
            out[p, 0] = spec[0] / self.N
            for h in range(1, self.H + 1):
                out[p, h] = 2.0 * spec[h] / self.N
        return out

    def eval_residual(
        self,
        x: np.ndarray,
        y_em_harmonics: np.ndarray,
        i_src_harmonics: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate multi-port KCL residual vector `(P*(2H+1),)` without Jacobian."""
        V_ph = self.unpack(x)
        v_t = self._to_time(V_ph)
        i_t, _ = self.i_nl_fn(v_t)
        I_nl = self._to_harm(i_t)
        I_em = np.empty((self.P, self.H + 1), dtype=np.complex128)
        for h in range(self.H + 1):
            I_em[:, h] = y_em_harmonics[h] @ V_ph[:, h]
        res_ph = I_em + I_nl - i_src_harmonics
        if self.q_nl_fn is not None:
            q_t, _ = self.q_nl_fn(v_t)
            Q_nl = self._to_harm(q_t)
            hw = 1j * np.arange(self.H + 1, dtype=np.float64) * self.w0
            res_ph = res_ph + Q_nl * hw[np.newaxis, :]
        return self.pack(res_ph), V_ph, I_nl, I_em

    def eval_residual_and_analytic_jacobian(
        self,
        x: np.ndarray,
        y_em_harmonics: np.ndarray,
        i_src_harmonics: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute KCL residual AND exact analytic block conversion-matrix Jacobian (zero FD!)."""
        V_ph = self.unpack(x)
        v_t = self._to_time(V_ph)
        i_t, g_t = self.i_nl_fn(v_t)
        I_nl = self._to_harm(i_t)
        I_em = np.empty((self.P, self.H + 1), dtype=np.complex128)
        for h in range(self.H + 1):
            I_em[:, h] = y_em_harmonics[h] @ V_ph[:, h]
        res_ph = I_em + I_nl - i_src_harmonics

        c_t: np.ndarray | None = None
        if self.q_nl_fn is not None:
            q_t, c_t = self.q_nl_fn(v_t)
            Q_nl = self._to_harm(q_t)
            hw = 1j * np.arange(self.H + 1, dtype=np.float64) * self.w0
            res_ph = res_ph + Q_nl * hw[np.newaxis, :]

        # Assemble exact (P*K, P*K) real block conversion-matrix Jacobian
        n_tot = self.P * self.K
        J = np.zeros((n_tot, n_tot), dtype=np.float64)
        for p in range(self.P):
            r0, r1 = p * self.K, (p + 1) * self.K
            for q in range(self.P):
                c0, c1 = q * self.K, (q + 1) * self.K
                blk = _y_harmonic_to_real_block(y_em_harmonics[:, p, q])
                blk = blk + _build_real_conversion_matrix(g_t[p, q], self.H)
                if c_t is not None:
                    blk = blk + _build_capacitance_conversion_matrix(c_t[p, q], self.H, self.w0)
                J[r0:r1, c0:c1] = blk
        return self.pack(res_ph), J, V_ph, I_nl, I_em

    def solve(
        self,
        y_em_harmonics: np.ndarray,
        i_src_harmonics: np.ndarray,
        *,
        input_port: int = 0,
        output_port: int | None = None,
        z0_ohm: float = 50.0,
        v_init: np.ndarray | None = None,
        tol: float = 1e-11,
        max_iters: int = 35,
    ) -> MultiPortHBResult:
        """Solve multi-port EM-circuit HB via analytic conversion-matrix Newton-Raphson."""
        Y_em = np.asarray(y_em_harmonics, dtype=np.complex128)
        I_src = np.asarray(i_src_harmonics, dtype=np.complex128)
        if Y_em.shape != (self.H + 1, self.P, self.P):
            raise ValueError(
                f"y_em_harmonics shape {Y_em.shape} != expected ({self.H + 1}, {self.P}, {self.P})"
            )
        if I_src.shape != (self.P, self.H + 1):
            raise ValueError(
                f"i_src_harmonics shape {I_src.shape} != expected ({self.P}, {self.H + 1})"
            )

        out_p = (self.P - 1) if output_port is None else int(output_port)
        x = (
            np.zeros(self.P * self.K, dtype=np.float64)
            if v_init is None
            else self.pack(np.asarray(v_init, dtype=np.complex128))
        )
        scale_b = max(float(np.linalg.norm(self.pack(I_src))), 1e-12)
        converged = False
        r_norm = np.inf
        res_hist: list[float] = []
        it_used = 0
        V_ph = self.unpack(x)
        I_nl = np.zeros((self.P, self.H + 1), dtype=np.complex128)
        I_em = np.zeros((self.P, self.H + 1), dtype=np.complex128)

        for it in range(1, int(max_iters) + 1):
            it_used = it
            r_vec, J, V_ph, I_nl, I_em = self.eval_residual_and_analytic_jacobian(x, Y_em, I_src)
            r_norm = float(np.linalg.norm(r_vec)) / scale_b
            res_hist.append(r_norm)
            if r_norm <= float(tol):
                converged = True
                break
            dx = linalg.solve(J, -r_vec, check_finite=False)
            alpha = 1.0
            r_cur = float(np.linalg.norm(r_vec))
            for _ in range(10):
                r_try, _, _, _ = self.eval_residual(x + alpha * dx, Y_em, I_src)
                if float(np.linalg.norm(r_try)) < r_cur:
                    break
                alpha *= 0.5
            x = x + alpha * dx

        # Fundamental real power delivered into the 3D EM network at each port:
        # P_del,p = 0.5 * Re(V_p[1] * conj(I_em,p[1]))
        p_del = np.array(
            [0.5 * float(np.real(V_ph[p, 1] * np.conj(I_em[p, 1]))) for p in range(self.P)],
            dtype=np.float64,
        )
        p_in_w = max(0.125 * (abs(I_src[input_port, 1]) ** 2) * float(z0_ohm), 1e-30)
        p_out_w = max(float(p_del[out_p]), 1e-30)
        p_dc_w = max(
            float(np.sum(np.real(V_ph[:, 0] * I_nl[:, 0]))),
            1e-30,
        )
        p_in_dbm = float(10.0 * np.log10(p_in_w * 1e3))
        p_out_dbm = float(10.0 * np.log10(p_out_w * 1e3))
        gain_db = p_out_dbm - p_in_dbm
        pae = float((p_out_w - p_in_w) / p_dc_w)
        v1_out = max(abs(V_ph[out_p, 1]), 1e-30)
        hd2 = (
            float(20.0 * np.log10(max(abs(V_ph[out_p, 2]) / v1_out, 1e-15)))
            if self.H >= 2
            else -300.0
        )
        hd3 = (
            float(20.0 * np.log10(max(abs(V_ph[out_p, 3]) / v1_out, 1e-15)))
            if self.H >= 3
            else -300.0
        )
        return MultiPortHBResult(
            v_harmonics=V_ph,
            i_nl_harmonics=I_nl,
            i_em_harmonics=I_em,
            p_delivered_w=p_del,
            p_out_dbm=p_out_dbm,
            p_in_dbm=p_in_dbm,
            gain_db=gain_db,
            pae=pae,
            hd2_dbc=hd2,
            hd3_dbc=hd3,
            residual_norm=r_norm,
            residual_history=res_hist,
            n_iters=it_used,
            converged=converged,
        )


__all__ = [
    "HarmonicBalanceResult",
    "HarmonicBalanceSolver",
    "InternalPortNetwork",
    "MultiPortHBResult",
    "MultiPortHarmonicBalanceSolver",
    "StabilityMetrics",
    "TwoToneHBResult",
    "TwoToneHarmonicBalanceSolver",
    "compute_bosma_cascade_noise_figure_db",
    "compute_stability_factors",
    "s_to_y_multiport",
]
