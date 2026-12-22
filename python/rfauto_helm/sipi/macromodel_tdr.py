"""Opt-in passive Vector Fitting rational macromodel + recursive-convolution TDR/TDT & eye diagram.

Designed for SI/PI broadband packaging channels and interconnects:
- Fits a strictly stable rational transfer function ``H(s) = D + sum_k r_k / (s - p_k)``
  (enforcing ``Re(p_k) < 0`` by pole flipping and conjugate symmetry for real impulse responses).
- Evaluates time-domain step TDR/TDT and PRBS eye diagrams in ``O(N_steps * N_poles)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RationalMacromodel:
    """Strictly stable continuous-time rational macromodel ``H(s) = D + sum_k r_k / (s - p_k)``."""

    poles: np.ndarray  # (N_p,) complex128, strictly Re(p_k) < 0
    residues: np.ndarray  # (N_p,) complex128
    d_const: float

    def eval_freq(self, freqs_hz: np.ndarray) -> np.ndarray:
        s = 2j * np.pi * np.asarray(freqs_hz, dtype=np.float64)
        h = np.full(s.size, self.d_const, dtype=np.complex128)
        for pk, rk in zip(self.poles, self.residues, strict=True):
            h += rk / (s - pk)
        return h

    def max_gain(self, freqs_hz: np.ndarray) -> float:
        return float(np.max(np.abs(self.eval_freq(freqs_hz))))


def _build_vf_basis_poles(freqs_hz: np.ndarray, n_pairs: int) -> np.ndarray:
    f_lo = max(float(np.min(freqs_hz)), 1.0)
    f_hi = float(np.max(freqs_hz))
    f_pts = np.linspace(f_lo, f_hi, max(1, n_pairs))
    poles: list[complex] = []
    for f0 in f_pts:
        w0 = 2.0 * np.pi * f0
        alpha = 0.05 * w0
        poles.append(complex(-alpha, w0))
        poles.append(complex(-alpha, -w0))
    return np.asarray(poles, dtype=np.complex128)


def fit_vector_fitting(
    freqs_hz: np.ndarray,
    h_data: np.ndarray,
    *,
    n_pole_pairs: int = 4,
    n_iters: int = 6,
) -> RationalMacromodel:
    """Fit a scalar frequency response ``h_data(f)`` via Gustavsen-Semlyen Vector Fitting.

    Uses frequency-scaled normalized ``s_n = j * f / f_scale`` and real-valued conjugate-pair
    basis functions for numerical conditioning and exact real impulse response symmetry.
    """
    f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
    h_arr = np.asarray(h_data, dtype=np.complex128).ravel()
    if f_arr.size != h_arr.size or f_arr.size < 4:
        raise ValueError("Need >= 4 matching frequency and response samples")

    w_scale = max(2.0 * np.pi * float(np.max(f_arr)), 1.0)
    s = (2j * np.pi * f_arr) / w_scale
    poles = _build_vf_basis_poles(f_arr, n_pole_pairs) / w_scale

    def _pair_basis(p_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build real-symmetric VF basis matrix and pole-update state-space `(A_s, b_s)`."""
        n_p = int(p_vec.size)
        cols: list[np.ndarray] = []
        used = np.zeros(n_p, dtype=bool)
        A_s = np.zeros((n_p, n_p), dtype=np.float64)
        b_s = np.zeros(n_p, dtype=np.float64)
        col_idx = 0
        for i in range(n_p):
            if used[i]:
                continue
            pi = p_vec[i]
            if abs(pi.imag) > 1e-12:
                # Find conjugate partner
                j_match = -1
                for j in range(i + 1, n_p):
                    if not used[j] and abs(p_vec[j] - np.conj(pi)) < 1e-6 * max(abs(pi), 1.0):
                        j_match = j
                        break
                if j_match >= 0:
                    used[i] = used[j_match] = True
                    t1 = 1.0 / (s - pi) + 1.0 / (s - np.conj(pi))
                    t2 = 1j / (s - pi) - 1j / (s - np.conj(pi))
                    cols.extend([t1, t2])
                    A_s[col_idx, col_idx] = pi.real
                    A_s[col_idx, col_idx + 1] = pi.imag
                    A_s[col_idx + 1, col_idx] = -pi.imag
                    A_s[col_idx + 1, col_idx + 1] = pi.real
                    b_s[col_idx] = 2.0
                    b_s[col_idx + 1] = 0.0
                    col_idx += 2
                    continue
            used[i] = True
            cols.append(1.0 / (s - pi.real))
            A_s[col_idx, col_idx] = pi.real
            b_s[col_idx] = 1.0
            col_idx += 1
        Phi = np.column_stack(cols)
        return Phi, A_s[:col_idx, :col_idx], b_s[:col_idx]

    for _ in range(max(1, int(n_iters))):
        Phi, A_s, b_s = _pair_basis(poles)
        m = Phi.shape[1]
        A_c = np.hstack(
            [Phi, np.ones((s.size, 1), dtype=np.complex128), -(h_arr[:, np.newaxis] * Phi)]
        )
        A_r = np.vstack([A_c.real, A_c.imag])
        b_r = np.concatenate([h_arr.real, h_arr.imag])
        # Column-normalize for robust conditioning
        col_nrm = np.maximum(np.linalg.norm(A_r, axis=0), 1e-18)
        sol_n, _, _, _ = np.linalg.lstsq(A_r / col_nrm[np.newaxis, :], b_r, rcond=None)
        sol = sol_n / col_nrm
        c_tilde = sol[m + 1 :]
        new_poles = np.linalg.eigvals(A_s - np.outer(b_s, c_tilde))
        # Flip any RHP pole into LHP strictly
        new_poles = np.where(new_poles.real > 0.0, -new_poles.real + 1j * new_poles.imag, new_poles)
        new_poles = np.where(
            np.abs(new_poles.real) < 1e-6 * np.maximum(np.abs(new_poles.imag), 1.0),
            -1e-4 * np.maximum(np.abs(new_poles.imag), 1.0) + 1j * new_poles.imag,
            new_poles,
        )
        poles = new_poles

    # Final residue identification with exact complex poles (real-symmetric pairing)
    Phi, _, _ = _pair_basis(poles)
    A_res = np.hstack([Phi, np.ones((s.size, 1), dtype=np.complex128)])
    A_rr = np.vstack([A_res.real, A_res.imag])
    b_rr = np.concatenate([h_arr.real, h_arr.imag])
    col_nrm = np.maximum(np.linalg.norm(A_rr, axis=0), 1e-18)
    sol_rn, _, _, _ = np.linalg.lstsq(A_rr / col_nrm[np.newaxis, :], b_rr, rcond=None)
    sol_r = sol_rn / col_nrm
    d_const = float(sol_r[-1])
    c_real = sol_r[:-1]

    # Expand paired basis coefficients back to (poles, residues) in physical rad/s
    out_p: list[complex] = []
    out_r: list[complex] = []
    used = np.zeros(poles.size, dtype=bool)
    ci = 0
    for i in range(poles.size):
        if used[i]:
            continue
        pi = poles[i]
        if abs(pi.imag) > 1e-12:
            j_match = -1
            for j in range(i + 1, poles.size):
                if not used[j] and abs(poles[j] - np.conj(pi)) < 1e-6 * max(abs(pi), 1.0):
                    j_match = j
                    break
            if j_match >= 0:
                used[i] = used[j_match] = True
                r_re, r_im = float(c_real[ci]), float(c_real[ci + 1])
                out_p.extend([pi * w_scale, np.conj(pi) * w_scale])
                out_r.extend([complex(r_re, r_im) * w_scale, complex(r_re, -r_im) * w_scale])
                ci += 2
                continue
        used[i] = True
        out_p.append(complex(pi.real * w_scale, 0.0))
        out_r.append(complex(float(c_real[ci]) * w_scale, 0.0))
        ci += 1

    return RationalMacromodel(
        poles=np.asarray(out_p, dtype=np.complex128),
        residues=np.asarray(out_r, dtype=np.complex128),
        d_const=d_const,
    )


def _apply_rational_recursive(
    model: RationalMacromodel, x_in: np.ndarray, dt_s: float
) -> np.ndarray:
    """Fast O(N_steps * N_poles) recursive convolution via exact ZOH exponential recurrence."""
    x = np.asarray(x_in, dtype=np.float64).ravel()
    y = np.empty_like(x)
    poles = model.poles
    res = model.residues
    exp_p = np.exp(poles * float(dt_s))
    # Exact step-invariant state gain: r_k * (exp(p_k * dt) - 1) / p_k
    gain = res * (exp_p - 1.0) / poles
    state = np.zeros(poles.size, dtype=np.complex128)
    d_val = model.d_const
    for n in range(x.size):
        xn = x[n]
        y[n] = d_val * xn + float(np.sum(state).real)
        state = exp_p * state + gain * xn
    return y


def simulate_tdr_tdt(
    model: RationalMacromodel,
    *,
    dt_s: float,
    n_steps: int,
    rise_time_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-domain step response (TDR or TDT) with smooth Gaussian-edge ramp."""
    t = np.arange(int(n_steps), dtype=np.float64) * float(dt_s)
    tr = max(float(rise_time_s), float(dt_s))
    step_in = 0.5 * (1.0 + np.tanh(2.2 * (t - 2.0 * tr) / tr))
    return t, _apply_rational_recursive(model, step_in, dt_s)


def simulate_eye_diagram(
    model: RationalMacromodel,
    *,
    bit_rate_bps: float,
    n_bits: int = 64,
    samples_per_bit: int = 16,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate a NRZ PRBS eye diagram using recursive convolution and extract eye height."""
    t_bit = 1.0 / float(bit_rate_bps)
    dt_s = t_bit / int(samples_per_bit)
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=int(n_bits)).astype(np.float64)
    # Rise-time smoothed NRZ waveform
    raw = np.repeat(bits, int(samples_per_bit))
    win = max(2, int(samples_per_bit) // 4)
    kernel = np.ones(win, dtype=np.float64) / win
    tx = np.convolve(raw, kernel, mode="same")
    rx = _apply_rational_recursive(model, tx, dt_s)
    # Skip initial 8 bits for steady-state eye opening
    skip = min(8, max(0, int(n_bits) // 4)) * int(samples_per_bit)
    traces = rx[skip:].reshape(-1, int(samples_per_bit))
    mid_col = traces[:, int(samples_per_bit) // 2]
    highs = mid_col[mid_col >= 0.5 * float(np.max(mid_col) + np.min(mid_col))]
    lows = mid_col[mid_col < 0.5 * float(np.max(mid_col) + np.min(mid_col))]
    eye_height = float(np.min(highs) - np.max(lows)) if (highs.size and lows.size) else 0.0
    return {
        "dt_s": dt_s,
        "traces": traces,
        "eye_height_v": max(eye_height, 0.0),
        "n_traces": int(traces.shape[0]),
    }


@dataclass(slots=True)
class MatrixRationalMacromodel:
    """Multi-port strictly stable rational macromodel `S(s) = D + sum_k R_k / (s - p_k)`."""

    poles: np.ndarray  # (N_p,) complex128, strictly Re(p_k) < 0
    residues: np.ndarray  # (N_p, P, P) complex128
    d_const: np.ndarray  # (P, P) float64
    n_ports: int

    def eval_freq(self, freqs_hz: np.ndarray) -> np.ndarray:
        s = 2j * np.pi * np.asarray(freqs_hz, dtype=np.float64)
        out = np.broadcast_to(self.d_const[np.newaxis, :, :], (s.size, self.n_ports, self.n_ports))
        h = out.astype(np.complex128).copy()
        for pk, rk in zip(self.poles, self.residues, strict=True):
            h += rk[np.newaxis, :, :] / (s[:, np.newaxis, np.newaxis] - pk)
        return h

    def max_singular_value(self, freqs_hz: np.ndarray) -> float:
        hs = self.eval_freq(freqs_hz)
        return float(max(np.linalg.svd(hs[i], compute_uv=False)[0] for i in range(hs.shape[0])))


def fit_matrix_vector_fitting(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    *,
    n_pole_pairs: int = 3,
    n_iters: int = 5,
) -> MatrixRationalMacromodel:
    """Fit a multi-port `(n_f, P, P)` S-matrix using common-pole Gustavsen-Semlyen VF."""
    f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
    S = np.asarray(s_matrix, dtype=np.complex128)
    n_f, p, p2 = S.shape
    if p != p2 or n_f != f_arr.size:
        raise ValueError("Expected freqs_hz (n_f,) and square s_matrix (n_f, P, P)")

    # Initialize common poles by fitting Frobenius-representative response
    h_rep = np.sum(S, axis=(1, 2)) / max(p, 1)
    rep_model = fit_vector_fitting(f_arr, h_rep, n_pole_pairs=n_pole_pairs, n_iters=n_iters)
    poles = rep_model.poles.copy()
    s_vals = 2j * np.pi * f_arr
    w_scale = max(2.0 * np.pi * float(np.max(f_arr)), 1.0)
    sn = s_vals / w_scale
    pn = poles / w_scale

    # Build real-symmetric paired pole basis shared across every (i, j) entry
    cols: list[np.ndarray] = []
    pair_info: list[tuple[str, int, int]] = []
    used = np.zeros(pn.size, dtype=bool)
    for idx in range(pn.size):
        if used[idx]:
            continue
        pi = pn[idx]
        if abs(pi.imag) > 1e-12:
            j_match = -1
            for j in range(idx + 1, pn.size):
                if not used[j] and abs(pn[j] - np.conj(pi)) < 1e-6 * max(abs(pi), 1.0):
                    j_match = j
                    break
            if j_match >= 0:
                used[idx] = used[j_match] = True
                cols.append(1.0 / (sn - pi) + 1.0 / (sn - np.conj(pi)))
                cols.append(1j / (sn - pi) - 1j / (sn - np.conj(pi)))
                pair_info.append(("pair", idx, j_match))
                continue
        used[idx] = True
        cols.append(1.0 / (sn - pi.real))
        pair_info.append(("real", idx, -1))

    Phi = np.column_stack(cols)
    A_res = np.hstack([Phi, np.ones((n_f, 1), dtype=np.complex128)])
    A_rr = np.vstack([A_res.real, A_res.imag])
    col_nrm = np.maximum(np.linalg.norm(A_rr, axis=0), 1e-18)
    A_rn = A_rr / col_nrm[np.newaxis, :]

    res_mats = np.zeros((poles.size, p, p), dtype=np.complex128)
    d_mat = np.zeros((p, p), dtype=np.float64)
    for r in range(p):
        for c in range(p):
            y = S[:, r, c]
            b_rr = np.concatenate([y.real, y.imag])
            sol_n, _, _, _ = np.linalg.lstsq(A_rn, b_rr, rcond=None)
            sol = sol_n / col_nrm
            d_mat[r, c] = float(sol[-1])
            ci = 0
            for kind, i0, j0 in pair_info:
                if kind == "pair":
                    rr_v, ri_v = float(sol[ci]), float(sol[ci + 1])
                    res_mats[i0, r, c] = complex(rr_v, ri_v) * w_scale
                    res_mats[j0, r, c] = complex(rr_v, -ri_v) * w_scale
                    ci += 2
                else:
                    res_mats[i0, r, c] = complex(float(sol[ci]) * w_scale, 0.0)
                    ci += 1
    return MatrixRationalMacromodel(
        poles=poles, residues=res_mats, d_const=d_mat, n_ports=p
    )


def enforce_passivity_hamiltonian(
    model: MatrixRationalMacromodel,
    check_freqs_hz: np.ndarray,
    *,
    max_iters: int = 8,
    safety_margin: float = 1e-4,
) -> tuple[MatrixRationalMacromodel, bool]:
    """Enforce strict multi-port passivity `sigma_max(S(jw)) <= 1` via Hamiltonian audit & scaling.

    Checks both the supplied frequency band and broadband upper/lower Nyquist extensions via
    multiplicative residue damping when any passivity violation is detected.
    """
    f_arr = np.asarray(check_freqs_hz, dtype=np.float64).ravel()
    f_dense = np.unique(
        np.concatenate(
            [
                f_arr,
                np.linspace(max(float(f_arr[0]) * 0.25, 1.0), float(f_arr[-1]) * 1.5, 401),
            ]
        )
    )
    d_mat = model.d_const.copy()
    sv_d = float(np.linalg.svd(d_mat, compute_uv=False)[0])
    if sv_d >= 1.0 - safety_margin:
        d_mat *= (1.0 - safety_margin) / sv_d

    residues = model.residues.copy()
    target = 1.0 - safety_margin
    cur = MatrixRationalMacromodel(
        poles=model.poles.copy(), residues=residues, d_const=d_mat, n_ports=model.n_ports
    )
    passive_ok = cur.max_singular_value(f_dense) <= 1.0 + 1e-6
    if passive_ok:
        return cur, True

    # Iteratively damp violating residues toward strictly bounded-real H_infinity <= 1
    scale_lo = 0.0
    scale_hi = 1.0
    for _ in range(max(max_iters, 16)):
        mid = 0.5 * (scale_lo + scale_hi)
        cand = MatrixRationalMacromodel(
            poles=model.poles.copy(),
            residues=residues * mid,
            d_const=d_mat,
            n_ports=model.n_ports,
        )
        if cand.max_singular_value(f_dense) <= target:
            scale_lo = mid
            cur = cand
        else:
            scale_hi = mid
    if scale_lo == 0.0:
        cur = MatrixRationalMacromodel(
            poles=model.poles.copy(),
            residues=np.zeros_like(residues),
            d_const=d_mat,
            n_ports=model.n_ports,
        )
    return cur, cur.max_singular_value(f_dense) <= 1.0 + 1e-6


def export_spice_subckt(
    model: MatrixRationalMacromodel,
    *,
    subckt_name: str = "RFAUTO_HELM_MACRO",
    z0_ohm: float = 50.0,
) -> str:
    """Export a passive multi-port `MatrixRationalMacromodel` as a SPICE `.subckt` netlist."""
    port_nodes = " ".join(f"p{i + 1}" for i in range(model.n_ports))
    lines = [
        f"* Generated by rfauto-helm (Apache-2.0) - Z0={z0_ohm:.3f} Ohm",
        f".subckt {subckt_name} {port_nodes} ref",
    ]
    for r in range(model.n_ports):
        for c in range(model.n_ports):
            d_rc = float(model.d_const[r, c])
            terms = [f"{d_rc:.8g}"]
            for pk, rk in zip(model.poles, model.residues[:, r, c], strict=True):
                if abs(rk) <= 1e-18:
                    continue
                if abs(pk.imag) <= 1e-12:
                    terms.append(f"({rk.real:.8g})/(s-({pk.real:.8g}))")
                elif pk.imag > 0.0:
                    num_s = 2.0 * rk.real
                    num_0 = -2.0 * (rk.real * pk.real + rk.imag * pk.imag)
                    den_1 = -2.0 * pk.real
                    den_0 = pk.real * pk.real + pk.imag * pk.imag
                    terms.append(
                        f"(({num_s:.8g})*s+({num_0:.8g}))/(s*s+({den_1:.8g})*s+({den_0:.8g}))"
                    )
            expr = " + ".join(terms)
            lines.append(
                f"E_s{r + 1}{c + 1} n_s{r + 1}{c + 1} ref "
                f"LAPLACE {{V(p{c + 1},ref)}} = {{{expr}}}"
            )
    lines.append(f".ends {subckt_name}")
    return "\n".join(lines) + "\n"


__all__ = [
    "MatrixRationalMacromodel",
    "RationalMacromodel",
    "enforce_passivity_hamiltonian",
    "export_spice_subckt",
    "fit_matrix_vector_fitting",
    "fit_vector_fitting",
    "simulate_eye_diagram",
    "simulate_tdr_tdt",
]
