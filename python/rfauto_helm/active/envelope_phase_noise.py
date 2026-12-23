"""Envelope transient and oscillator ISF phase-noise solvers (Wave W18 / C-360-1).

Provides two clean-room RF active/nonlinear time-envelope & periodic-noise engines:
1. ``solve_envelope_transient``: slow-varying complex-envelope Crank-Nicolson / BDF2
   solver with damped Newton nonlinear step, reporting AM-AM compression, AM-PM
   phase distortion, ACPR (dBc), and EVM (%), plus exact closed-form RLC envelope
   step golden reference (``analytical_rlc_envelope_step``).
2. ``compute_oscillator_isf_phase_noise``: Hajimiri-Lee Impulse Sensitivity Function
   (ISF) & Perturbation Projection Vector (PPV) solver via high-accuracy periodic
   limit-cycle shooting + adjoint Floquet integration ``-dv1/dt = J(t)^T v1``
   (normalized strictly via non-conjugate ``bilin_dot``, zero ``.vdot``), emitting
   single-sideband Leeson phase noise ``L(df)`` (dBc/Hz) and log-log slope.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_helm.solver.bilin import bilin_dot

K_BOLTZMANN: float = 1.380649e-23


def analytical_rlc_envelope_step(
    t_s: np.ndarray,
    i0_a: complex,
    g_s: float,
    c_f: float,
    delta_omega_rad_s: float = 0.0,
) -> np.ndarray:
    """Closed-form linear baseband-equivalent RLC envelope step response.

    Exact solution of ``C dv/dt + (G + j*delta_omega*C) v = i0`` with ``v(0) = 0``:
        ``v(t) = (i0 / (G + j*delta_omega*C)) * (1 - exp(-(G + j*delta_omega*C)/C * t))``.
    """
    t = np.asarray(t_s, dtype=np.float64)
    y_eq = complex(float(g_s), float(delta_omega_rad_s) * float(c_f))
    if abs(y_eq) == 0.0:
        return (complex(i0_a) / float(c_f)) * t
    return (complex(i0_a) / y_eq) * (1.0 - np.exp(-(y_eq / float(c_f)) * t))


def _nl_current_and_real_jacobian(
    v: complex, g3_a_per_v3: float, b3_a_per_v3: float
) -> tuple[complex, np.ndarray]:
    """Cubic complex-envelope nonlinearity ``i_nl(v) = (g3 + j*b3) |v|^2 v`` & 2x2 real Jacobian."""
    vr = float(v.real)
    vi = float(v.imag)
    r2 = vr * vr + vi * vi
    # i_nl = (g3 + j b3) (vr^2 + vi^2) (vr + j vi)
    #      = r2 * [(g3 vr - b3 vi) + j (b3 vr + g3 vi)]
    ir = r2 * (g3_a_per_v3 * vr - b3_a_per_v3 * vi)
    ii = r2 * (b3_a_per_v3 * vr + g3_a_per_v3 * vi)

    # Exact partial derivatives w.r.t. (vr, vi)
    dir_dvr = g3_a_per_v3 * (3.0 * vr * vr + vi * vi) - 2.0 * b3_a_per_v3 * vr * vi
    dir_dvi = 2.0 * g3_a_per_v3 * vr * vi - b3_a_per_v3 * (vr * vr + 3.0 * vi * vi)
    dii_dvr = b3_a_per_v3 * (3.0 * vr * vr + vi * vi) + 2.0 * g3_a_per_v3 * vr * vi
    dii_dvi = 2.0 * b3_a_per_v3 * vr * vi + g3_a_per_v3 * (vr * vr + 3.0 * vi * vi)
    jac = np.array([[dir_dvr, dir_dvi], [dii_dvr, dii_dvi]], dtype=np.float64)
    return complex(ir, ii), jac


def solve_envelope_transient(
    t_s: np.ndarray,
    i_env_a: np.ndarray,
    *,
    g_s: float = 0.02,
    c_f: float = 1.0e-9,
    l_h: float | None = None,
    f_carrier_hz: float = 2.4e9,
    delta_omega_rad_s: float | None = None,
    g3_a_per_v3: float = 0.0,
    b3_a_per_v3: float = 0.0,
    v0_v: complex = 0.0j,
    method: str = "crank_nicolson",
    main_bw_hz: float | None = None,
    adj_offset_hz: float | None = None,
) -> dict[str, Any]:
    """Solve slow-varying complex-envelope ODE via Crank-Nicolson or BDF2.

    Integrates:
        ``C * dv_tilde/dt + (G + j * delta_omega * C) * v_tilde + i_nl(v_tilde) = i_env(t)``
    where ``i_nl(v) = (g3 + j * b3) * |v|^2 * v`` models AM-AM compression and AM-PM
    distortion. Computes AM-AM, AM-PM, ACPR (dBc), and EVM (%).
    """
    t = np.asarray(t_s, dtype=np.float64)
    i_in = np.asarray(i_env_a, dtype=np.complex128)
    if t.ndim != 1 or i_in.shape != t.shape or len(t) < 2:
        raise ValueError("t_s and i_env_a must be matching 1D arrays of length >= 2")
    if g_s < 0.0 or c_f <= 0.0:
        raise ValueError("Require g_s >= 0 and c_f > 0")
    if method not in ("crank_nicolson", "bdf2"):
        raise ValueError(f"Unsupported envelope method {method!r}; use crank_nicolson or bdf2")

    if delta_omega_rad_s is not None:
        dw = float(delta_omega_rad_s)
    elif l_h is not None and l_h > 0.0:
        omega_0 = 2.0 * math.pi * float(f_carrier_hz)
        omega_res = 1.0 / math.sqrt(float(l_h) * float(c_f))
        dw = omega_0 - omega_res
    else:
        dw = 0.0

    y_lin = complex(float(g_s), dw * float(c_f))
    n = len(t)
    v_out = np.zeros(n, dtype=np.complex128)
    v_out[0] = complex(v0_v)
    max_newton_iters = 0
    max_step_residual = 0.0
    is_nonlinear = abs(g3_a_per_v3) > 0.0 or abs(b3_a_per_v3) > 0.0

    def _solve_nonlinear_stage(
        a_coeff: complex, rhs_c: complex, v_guess: complex
    ) -> tuple[complex, int, float]:
        """Solve ``a_coeff * v + i_nl(v) = rhs_c`` with exact 2x2 real Newton."""
        if not is_nonlinear:
            v_sol = rhs_c / a_coeff
            return v_sol, 0, 0.0
        v_cur = complex(v_guess)
        ar = float(a_coeff.real)
        ai = float(a_coeff.imag)
        a_jac = np.array([[ar, -ai], [ai, ar]], dtype=np.float64)
        res_norm = 0.0
        for it in range(1, 30):
            i_nl, j_nl = _nl_current_and_real_jacobian(v_cur, g3_a_per_v3, b3_a_per_v3)
            f_c = a_coeff * v_cur + i_nl - rhs_c
            res_norm = abs(f_c)
            if res_norm <= 1.0e-13 * max(abs(rhs_c), 1.0):
                return v_cur, it, res_norm
            jac_tot = a_jac + j_nl
            dv = np.linalg.solve(jac_tot, np.array([-f_c.real, -f_c.imag], dtype=np.float64))
            # Backtracking line search to guarantee global convergence
            alpha = 1.0
            for _ in range(10):
                v_try = complex(v_cur.real + alpha * dv[0], v_cur.imag + alpha * dv[1])
                i_try, _ = _nl_current_and_real_jacobian(v_try, g3_a_per_v3, b3_a_per_v3)
                if abs(a_coeff * v_try + i_try - rhs_c) <= (1.0 - 1.0e-4 * alpha) * res_norm:
                    v_cur = v_try
                    break
                alpha *= 0.5
            else:
                v_cur = complex(v_cur.real + alpha * dv[0], v_cur.imag + alpha * dv[1])
        return v_cur, 30, res_norm

    for k in range(n - 1):
        dt = float(t[k + 1] - t[k])
        if dt <= 0.0:
            raise ValueError("t_s must be strictly increasing")
        if method == "crank_nicolson" or k == 0:
            # C*(v_{k+1} - v_k)/dt + 0.5*(y_lin*v_{k+1} + i_nl(v_{k+1}) + y_lin*v_k + i_nl(v_k))
            #   = 0.5*(i_in[k+1] + i_in[k])
            # Multiply by 2 -> (2*C/dt + y_lin)*v_{k+1} + i_nl(v_{k+1})
            #                = (2*C/dt - y_lin)*v_k - i_nl(v_k) + i_in[k+1] + i_in[k]
            i_nl_k, _ = _nl_current_and_real_jacobian(v_out[k], g3_a_per_v3, b3_a_per_v3)
            a_c = (2.0 * float(c_f) / dt) + y_lin
            rhs = ((2.0 * float(c_f) / dt) - y_lin) * v_out[k] - i_nl_k + i_in[k + 1] + i_in[k]
            v_next, n_it, r_n = _solve_nonlinear_stage(a_c, rhs, v_out[k])
        else:
            # Variable-step BDF2: alpha0*v_{k+1} + alpha1*v_k + alpha2*v_{k-1}
            dt_prev = float(t[k] - t[k - 1])
            rho = dt / dt_prev
            c_bdf = float(c_f) / dt
            a0 = (1.0 + 2.0 * rho) / (1.0 + rho)
            a1 = -(1.0 + rho)
            a2 = (rho * rho) / (1.0 + rho)
            a_c = c_bdf * a0 + y_lin
            rhs = i_in[k + 1] - c_bdf * (a1 * v_out[k] + a2 * v_out[k - 1])
            v_next, n_it, r_n = _solve_nonlinear_stage(a_c, rhs, v_out[k])
        v_out[k + 1] = v_next
        max_newton_iters = max(max_newton_iters, n_it)
        max_step_residual = max(max_step_residual, r_n)

    # RF baseband figures of merit: AM-AM, AM-PM, EVM, ACPR
    # Compare against small-signal linear reference response with g3=b3=0
    v_lin = v_out.copy()
    if is_nonlinear:
        lin_res = solve_envelope_transient(
            t,
            i_in,
            g_s=g_s,
            c_f=c_f,
            delta_omega_rad_s=dw,
            g3_a_per_v3=0.0,
            b3_a_per_v3=0.0,
            v0_v=v0_v,
            method=method,
        )
        v_lin = lin_res["v_env_v"]

    mag_out = np.abs(v_out)
    mag_lin = np.abs(v_lin)
    valid = mag_lin > (1.0e-6 * max(float(np.max(mag_lin)), 1.0e-30))
    if np.any(valid):
        am_am_db = 20.0 * np.log10(np.maximum(mag_out[valid], 1.0e-30) / mag_lin[valid])
        phase_diff_rad = np.angle(v_out[valid] * np.exp(-1.0j * np.angle(v_lin[valid])))
        am_pm_deg = np.degrees(phase_diff_rad)
        am_am_comp_db = float(-np.min(am_am_db))
        am_pm_peak_deg = float(np.max(np.abs(am_pm_deg)))
    else:
        am_am_comp_db = 0.0
        am_pm_peak_deg = 0.0

    # Least-squares complex gain alignment for EVM (%)
    denom_lin = float(np.sum(np.abs(v_lin) ** 2))
    if denom_lin > 1.0e-30:
        # Real-imag optimal complex scalar gain minimizes ||v_out - alpha * v_lin||_2
        num_re = float(np.sum(v_lin.real * v_out.real + v_lin.imag * v_out.imag))
        num_im = float(np.sum(v_lin.real * v_out.imag - v_lin.imag * v_out.real))
        alpha_opt = complex(num_re / denom_lin, num_im / denom_lin)
        err_vec = v_out - alpha_opt * v_lin
        evm_percent = 100.0 * float(
            np.linalg.norm(err_vec) / max(np.linalg.norm(alpha_opt * v_lin), 1.0e-30)
        )
    else:
        evm_percent = 0.0

    # Windowed FFT for ACPR (dBc)
    dt_mean = float(np.mean(np.diff(t)))
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(v_out * win))
    psd = np.abs(spec) ** 2
    freqs_bb = np.fft.fftshift(np.fft.fftfreq(n, d=dt_mean))
    fs_bb = 1.0 / dt_mean
    bw_main = float(main_bw_hz) if main_bw_hz is not None else 0.12 * fs_bb
    off_adj = float(adj_offset_hz) if adj_offset_hz is not None else 0.24 * fs_bb

    main_mask = np.abs(freqs_bb) <= 0.5 * bw_main
    adj_lo_mask = (freqs_bb >= -off_adj - 0.5 * bw_main) & (freqs_bb <= -off_adj + 0.5 * bw_main)
    adj_hi_mask = (freqs_bb >= off_adj - 0.5 * bw_main) & (freqs_bb <= off_adj + 0.5 * bw_main)
    p_main = float(np.sum(psd[main_mask])) if np.any(main_mask) else float(np.sum(psd))
    p_adj_lo = float(np.sum(psd[adj_lo_mask])) if np.any(adj_lo_mask) else 0.0
    p_adj_hi = float(np.sum(psd[adj_hi_mask])) if np.any(adj_hi_mask) else 0.0
    p_adj_max = max(p_adj_lo, p_adj_hi, 1.0e-30 * max(p_main, 1.0e-30))
    acpr_dbc = float(10.0 * math.log10(p_adj_max / max(p_main, 1.0e-30)))

    return {
        "t_s": t,
        "v_env_v": v_out,
        "method": method,
        "delta_omega_rad_s": dw,
        "am_am_compression_db": am_am_comp_db,
        "am_pm_peak_deg": am_pm_peak_deg,
        "evm_percent": evm_percent,
        "acpr_dbc": acpr_dbc,
        "max_newton_iters": max_newton_iters,
        "max_step_residual": max_step_residual,
        "finite_ok": bool(np.all(np.isfinite(v_out))),
    }


def compute_oscillator_isf_phase_noise(
    *,
    f0_hz: float = 1.0e9,
    l_h: float | None = None,
    c_f: float = 5.0e-12,
    q_tank: float = 50.0,
    nonlinearity_mu: float = 0.02,
    v_ref_v: float = 0.5,
    offset_freqs_hz: np.ndarray | list[float] | None = None,
    i_noise_psd_a2_per_hz: float | None = None,
    temp_k: float = 300.0,
    noise_factor: float = 2.0,
    f_corner_hz: float = 0.0,
    n_phase_pts: int = 512,
) -> dict[str, Any]:
    """Compute oscillator limit cycle, Hajimiri-Lee ISF & Leeson phase noise.

    Models a parallel RLC negative-resistance (Van der Pol) oscillator:
        ``dv/dt = (-i_L + g_net * (v - v^3 / (3 * v_ref^2))) / C``
        ``di_L/dt = v / L``
    where ``g_net = nonlinearity_mu * omega_0 * C``.

    Steps:
      1. Shooting Newton locates the exact periodic limit cycle ``x_s(t + T0) = x_s(t)``
         on the Poincare section ``i_L = 0, v > 0`` (voltage peak ``phi = 0``).
      2. Variational RK4 computes the monodromy matrix ``Phi(T0, 0)``.
      3. Adjoint Floquet ODE ``-dv1/dt = J(x_s(t))^T v1`` extracts the exact PPV
         normalized via non-conjugate ``bilin_dot(v1(0), x_dot(0)) = 1``.
      4. Converts PPV to dimensionless ISF ``Gamma(phi) = omega_osc * V_peak * v1_v(t)``
         and computes Leeson SSB phase noise ``L(df)`` (dBc/Hz).
    """
    if c_f <= 0.0 or f0_hz <= 0.0 or q_tank <= 0.0 or nonlinearity_mu <= 0.0 or v_ref_v <= 0.0:
        raise ValueError("Require positive f0_hz, c_f, q_tank, nonlinearity_mu, and v_ref_v")
    if n_phase_pts < 64:
        raise ValueError("n_phase_pts must be >= 64")

    omega_0 = 2.0 * math.pi * float(f0_hz)
    l_val = (
        float(l_h) if (l_h is not None and l_h > 0.0) else 1.0 / (omega_0 * omega_0 * float(c_f))
    )
    omega_nat = 1.0 / math.sqrt(l_val * float(c_f))
    z0_tank = math.sqrt(l_val / float(c_f))
    g_net = float(nonlinearity_mu) * omega_nat * float(c_f)
    inv_c = 1.0 / float(c_f)
    inv_l = 1.0 / l_val
    inv_vref2 = 1.0 / (float(v_ref_v) * float(v_ref_v))

    def _rhs(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        il = float(x[1])
        dv = (-il + g_net * (v - (v * v * v) * inv_vref2 / 3.0)) * inv_c
        dil = v * inv_l
        return np.array([dv, dil], dtype=np.float64)

    def _jac(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        return np.array(
            [
                [g_net * (1.0 - (v * v) * inv_vref2) * inv_c, -inv_c],
                [inv_l, 0.0],
            ],
            dtype=np.float64,
        )

    def _integrate_cycle(
        v_init: float, period_s: float, n_steps: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate state + 2x2 variational matrix over [0, period_s] via RK4."""
        dt = period_s / float(n_steps)
        xs = np.zeros((n_steps + 1, 2), dtype=np.float64)
        xs[0] = np.array([v_init, 0.0], dtype=np.float64)
        phi = np.eye(2, dtype=np.float64)
        for k in range(n_steps):
            xk = xs[k]
            k1 = _rhs(xk)
            p1 = _jac(xk) @ phi

            x2 = xk + 0.5 * dt * k1
            k2 = _rhs(x2)
            p2 = _jac(x2) @ (phi + 0.5 * dt * p1)

            x3 = xk + 0.5 * dt * k2
            k3 = _rhs(x3)
            p3 = _jac(x3) @ (phi + 0.5 * dt * p2)

            x4 = xk + dt * k3
            k4 = _rhs(x4)
            p4 = _jac(x4) @ (phi + dt * p3)

            xs[k + 1] = xk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            phi = phi + (dt / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)
        return xs, phi, _rhs(xs[-1])

    # 1. Poincare-section shooting Newton for exact (v_peak, T_osc)
    v_peak = 2.0 * float(v_ref_v)
    t_osc = 2.0 * math.pi / omega_nat
    shoot_steps = int(n_phase_pts)
    shoot_err = 1.0
    for _ in range(15):
        xs, phi_m, f_end = _integrate_cycle(v_peak, t_osc, shoot_steps)
        res = xs[-1] - xs[0]
        shoot_err = float(np.linalg.norm(res))
        if shoot_err <= 1.0e-12 * max(v_peak, v_peak / z0_tank, 1.0):
            break
        # Unknowns (v_peak, T_osc), residual F(v_peak, T) = x(T; [v_peak, 0]) - [v_peak, 0]
        j_shoot = np.column_stack([phi_m[:, 0] - np.array([1.0, 0.0]), f_end])
        delta = np.linalg.solve(j_shoot, -res)
        v_peak = max(0.1 * float(v_ref_v), v_peak + float(delta[0]))
        t_osc = max(0.5 * (2.0 * math.pi / omega_nat), t_osc + float(delta[1]))

    xs, monodromy, _ = _integrate_cycle(v_peak, t_osc, shoot_steps)
    omega_osc = 2.0 * math.pi / t_osc
    f_osc_hz = 1.0 / t_osc

    # 2. Extract Floquet left eigenvector v1(0) of monodromy^T for eigenvalue lambda_1 = 1
    eigvals, eigvecs = np.linalg.eig(monodromy.T)
    idx_unit = int(np.argmin(np.abs(eigvals - 1.0)))
    lam_unit = float(np.real(eigvals[idx_unit]))
    v1_0 = np.real(eigvecs[:, idx_unit]).astype(np.float64)

    # Strictly non-conjugate normalization: v1(0)^T * x_dot(0) = 1.0 (Iron Rule 1)
    xdot_0 = _rhs(xs[0])
    norm_dot = float(np.real(bilin_dot(v1_0, xdot_0)))
    if abs(norm_dot) <= 1.0e-30:
        raise RuntimeError("Degenerate oscillator Floquet normalization (v1^T x_dot == 0)")
    v1_0 = v1_0 / norm_dot

    # 3. Integrate adjoint Floquet equation backward: -dv1/dt = J(x_s(t))^T v1
    #    Let s = T - t -> dv1/ds = J(x_s(T - s))^T v1
    dt = t_osc / float(shoot_steps)
    v1_traj = np.zeros((shoot_steps + 1, 2), dtype=np.float64)
    v1_traj[-1] = v1_0
    for k in range(shoot_steps - 1, -1, -1):
        x_hi = xs[k + 1]
        x_lo = xs[k]
        # Cubic Hermite midpoint of limit cycle for O(dt^4) adjoint integration
        x_mid = 0.5 * (x_lo + x_hi) + (dt / 8.0) * (_rhs(x_lo) - _rhs(x_hi))
        v_cur = v1_traj[k + 1]

        j_hi_t = _jac(x_hi).T
        j_mid_t = _jac(x_mid).T
        j_lo_t = _jac(x_lo).T

        k1 = j_hi_t @ v_cur
        k2 = j_mid_t @ (v_cur + 0.5 * dt * k1)
        k3 = j_mid_t @ (v_cur + 0.5 * dt * k2)
        k4 = j_lo_t @ (v_cur + dt * k3)
        v1_traj[k] = v_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Verify conservation invariant v1(t)^T x_dot(t) == 1 across the full period
    invariants = np.array(
        [float(np.real(bilin_dot(v1_traj[k], _rhs(xs[k])))) for k in range(shoot_steps)],
        dtype=np.float64,
    )
    max_invariant_err = float(np.max(np.abs(invariants - 1.0)))

    # 4. Dimensionless Hajimiri-Lee ISF Gamma(phi) = omega_osc * V_peak * v1_v(t)
    #    Peak voltage aligns at phi = 0 -> theoretical harmonic ISF is -sin(phi)
    v_peak_actual = float(np.max(np.abs(xs[:-1, 0])))
    phi_rad = np.linspace(0.0, 2.0 * math.pi, shoot_steps, endpoint=False)
    isf_gamma = omega_osc * v_peak_actual * v1_traj[:-1, 0]

    # Periodic trapezoidal / uniform Riemann average (exponentially accurate on smooth periodic fns)
    gamma_rms_sq = float(np.mean(isf_gamma * isf_gamma))
    gamma_dc = float(np.mean(isf_gamma))

    # Correlation with theoretical harmonic ISF -sin(phi)
    ref_isf = -np.sin(phi_rad)
    num_corr = float(np.real(bilin_dot(isf_gamma, ref_isf)))
    den_corr = math.sqrt(
        max(float(np.real(bilin_dot(isf_gamma, isf_gamma))), 1.0e-30)
        * max(float(np.real(bilin_dot(ref_isf, ref_isf))), 1.0e-30)
    )
    corr_neg_sin = num_corr / den_corr

    # 5. Leeson / Hajimiri-Lee SSB phase noise L(df) in dBc/Hz
    offsets = (
        np.array([1.0e4, 1.0e5, 1.0e6], dtype=np.float64)
        if offset_freqs_hz is None
        else np.asarray(offset_freqs_hz, dtype=np.float64)
    )
    if offsets.ndim != 1 or len(offsets) < 2 or np.any(offsets <= 0.0):
        raise ValueError("offset_freqs_hz must be a 1D array of >= 2 positive frequencies")

    q_max_c = float(c_f) * v_peak_actual
    if i_noise_psd_a2_per_hz is not None:
        s_in = float(i_noise_psd_a2_per_hz)
    else:
        g_tank = (omega_osc * float(c_f)) / float(q_tank)
        s_in = 4.0 * K_BOLTZMANN * float(temp_k) * g_tank * float(noise_factor)

    white_term = (gamma_rms_sq * s_in) / (2.0 * q_max_c * q_max_c * (2.0 * math.pi * offsets) ** 2)
    if f_corner_hz > 0.0:
        # Upconverted 1/f^3 flicker component via gamma_dc^2 (or standard corner scaling)
        flicker_ratio = float(f_corner_hz) / offsets
        total_pn = white_term * (1.0 + flicker_ratio)
    else:
        total_pn = white_term

    phase_noise_dbc_hz = 10.0 * np.log10(np.maximum(total_pn, 1.0e-300))

    # Exact log10-frequency slope in dB/decade
    log_df = np.log10(offsets)
    slope_db_per_dec = float(np.polyfit(log_df, phase_noise_dbc_hz, 1)[0])

    return {
        "f_osc_hz": f_osc_hz,
        "period_s": t_osc,
        "v_peak_v": v_peak_actual,
        "q_max_coulomb": q_max_c,
        "floquet_unit_eigval": lam_unit,
        "shooting_residual": shoot_err,
        "max_ppv_invariant_err": max_invariant_err,
        "phi_rad": phi_rad,
        "isf_gamma": isf_gamma,
        "gamma_rms_sq": gamma_rms_sq,
        "gamma_dc": gamma_dc,
        "corr_with_neg_sin": corr_neg_sin,
        "offset_freqs_hz": offsets,
        "phase_noise_dbc_hz": phase_noise_dbc_hz,
        "slope_db_per_dec": slope_db_per_dec,
        "i_noise_psd_a2_per_hz": s_in,
    }
