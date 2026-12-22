"""Opt-in passive Vector Fitting rational macromodel + recursive-convolution TDR/TDT & eye diagram.

Designed for SI/PI broadband packaging channels and interconnects:
- Fits a strictly stable rational transfer function ``H(s) = D + sum_k r_k / (s - p_k)``
  (enforcing ``Re(p_k) < 0`` by pole flipping and conjugate symmetry for real impulse responses).
- Evaluates time-domain step TDR/TDT and PRBS eye diagrams in ``O(N_steps * N_poles)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg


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


@dataclass(slots=True)
class StateSpaceRealization:
    """Real minimal state-space realization `S(s) = D + C (s/w_scale * I - A)^{-1} B`."""

    A: np.ndarray  # (Nx, Nx) float64, strictly Hurwitz Re(eig(A)) < 0
    B: np.ndarray  # (Nx, P) float64
    C: np.ndarray  # (P, Nx) float64
    D: np.ndarray  # (P, P) float64
    w_scale: float
    pole_blocks: list[tuple[str, int, int, int]]  # (kind, p_idx0, p_idx1, state_col_start)


@dataclass(slots=True)
class HamiltonianPassivityAudit:
    """Exact bounded-real Hamiltonian passivity certificate for a rational macromodel."""

    is_passive: bool
    n_imag_eigs: int
    imag_crossing_freqs_hz: np.ndarray
    violation_bands_hz: list[tuple[float, float]]
    max_sv_dc: float
    d_max_sv: float
    peak_sv: float
    peak_freq_hz: float


def macromodel_to_state_space(model: MatrixRationalMacromodel) -> StateSpaceRealization:
    """Convert a conjugate-symmetric `MatrixRationalMacromodel` to real `(A, B, C, D)`."""
    p = int(model.n_ports)
    poles = np.asarray(model.poles, dtype=np.complex128)
    residues = np.asarray(model.residues, dtype=np.complex128)
    d_mat = np.asarray(model.d_const, dtype=np.float64).copy()
    w_scale = max(float(np.max(np.abs(poles))) if poles.size else 1.0, 1.0)
    pn = poles / w_scale
    rn = residues / w_scale

    used = np.zeros(pn.size, dtype=bool)
    a_blocks: list[np.ndarray] = []
    b_blocks: list[np.ndarray] = []
    c_blocks: list[np.ndarray] = []
    pole_blocks: list[tuple[str, int, int, int]] = []
    col_off = 0
    eye_p = np.eye(p, dtype=np.float64)

    for i in range(pn.size):
        if used[i]:
            continue
        pi = pn[i]
        if abs(pi.imag) > 1e-12:
            j_match = -1
            for j in range(i + 1, pn.size):
                if not used[j] and abs(pn[j] - np.conj(pi)) < 1e-5 * max(abs(pi), 1.0):
                    j_match = j
                    break
            if j_match >= 0:
                used[i] = used[j_match] = True
                # Keep canonical positive-imag partner first
                i_pos, i_neg = (i, j_match) if pi.imag > 0.0 else (j_match, i)
                al = float(pn[i_pos].real)
                be = float(pn[i_pos].imag)
                rr = np.asarray(rn[i_pos].real, dtype=np.float64)
                ri = np.asarray(rn[i_pos].imag, dtype=np.float64)
                a_blk = np.block([[al * eye_p, be * eye_p], [-be * eye_p, al * eye_p]])
                b_blk = np.vstack([2.0 * eye_p, np.zeros((p, p), dtype=np.float64)])
                c_blk = np.hstack([rr, ri])
                a_blocks.append(a_blk)
                b_blocks.append(b_blk)
                c_blocks.append(c_blk)
                pole_blocks.append(("pair", i_pos, i_neg, col_off))
                col_off += 2 * p
                continue
        used[i] = True
        a_blocks.append(float(pi.real) * eye_p)
        b_blocks.append(eye_p.copy())
        c_blocks.append(np.asarray(rn[i].real, dtype=np.float64))
        pole_blocks.append(("real", i, -1, col_off))
        col_off += p

    if not a_blocks:
        return StateSpaceRealization(
            A=np.zeros((0, 0), dtype=np.float64),
            B=np.zeros((0, p), dtype=np.float64),
            C=np.zeros((p, 0), dtype=np.float64),
            D=d_mat,
            w_scale=w_scale,
            pole_blocks=pole_blocks,
        )
    A = linalg.block_diag(*a_blocks)
    B = np.vstack(b_blocks)
    C = np.hstack(c_blocks)
    return StateSpaceRealization(
        A=A, B=B, C=C, D=d_mat, w_scale=w_scale, pole_blocks=pole_blocks
    )


def state_space_to_macromodel(
    ss: StateSpaceRealization,
    base_poles: np.ndarray,
) -> MatrixRationalMacromodel:
    """Reconstruct `MatrixRationalMacromodel` after perturbing state-space `(C, D)`."""
    p = int(ss.D.shape[0])
    poles = np.asarray(base_poles, dtype=np.complex128).copy()
    residues = np.zeros((poles.size, p, p), dtype=np.complex128)
    for kind, i0, i1, col in ss.pole_blocks:
        if kind == "pair":
            rr = ss.C[:, col : col + p]
            ri = ss.C[:, col + p : col + 2 * p]
            residues[i0] = (rr + 1j * ri) * ss.w_scale
            residues[i1] = (rr - 1j * ri) * ss.w_scale
        else:
            residues[i0] = ss.C[:, col : col + p] * ss.w_scale
    return MatrixRationalMacromodel(
        poles=poles, residues=residues, d_const=ss.D.copy(), n_ports=p
    )


def _eval_ss_freq(ss: StateSpaceRealization, omega_norm: float) -> np.ndarray:
    """Evaluate `S(j * omega_norm)` directly from real `(A, B, C, D)`."""
    nx = int(ss.A.shape[0])
    if nx == 0:
        return ss.D.astype(np.complex128)
    mat = (1j * float(omega_norm)) * np.eye(nx, dtype=np.complex128) - ss.A
    hx = linalg.solve(mat, ss.B, check_finite=False)
    return np.asarray(ss.D + ss.C @ hx, dtype=np.complex128)


def build_bounded_real_hamiltonian(
    ss: StateSpaceRealization,
    *,
    gamma: float = 1.0,
) -> np.ndarray:
    """Construct the exact `2*Nx x 2*Nx` bounded-real Hamiltonian matrix `M(gamma)`."""
    nx = int(ss.A.shape[0])
    p = int(ss.D.shape[0])
    if nx == 0:
        return np.zeros((0, 0), dtype=np.float64)
    g2 = float(gamma) ** 2
    eye_p = np.eye(p, dtype=np.float64)
    R = g2 * eye_p - (ss.D.T @ ss.D)
    Q = g2 * eye_p - (ss.D @ ss.D.T)
    R_inv_Bt = linalg.solve(R, ss.B.T, check_finite=False)
    R_inv_DtC = linalg.solve(R, ss.D.T @ ss.C, check_finite=False)
    Q_inv_C = linalg.solve(Q, ss.C, check_finite=False)
    A0 = ss.A + ss.B @ R_inv_DtC
    M12 = ss.B @ R_inv_Bt
    M21 = -ss.C.T @ Q_inv_C
    return np.block([[A0, M12], [M21, -A0.T]])


def audit_passivity_hamiltonian(
    model: MatrixRationalMacromodel,
    *,
    gamma: float = 1.0,
    imag_tol: float = 1e-6,
) -> HamiltonianPassivityAudit:
    """Exact Grivet-Talocia Hamiltonian eigenvalue passivity test over ALL `omega in [0, inf)`."""
    ss = macromodel_to_state_space(model)
    d_sv = float(np.linalg.svd(ss.D, compute_uv=False)[0]) if ss.D.size else 0.0
    s_dc = _eval_ss_freq(ss, 0.0)
    sv_dc = float(np.linalg.svd(s_dc, compute_uv=False)[0]) if s_dc.size else 0.0

    if d_sv >= float(gamma) - 1e-12:
        return HamiltonianPassivityAudit(
            is_passive=False,
            n_imag_eigs=-1,
            imag_crossing_freqs_hz=np.empty(0, dtype=np.float64),
            violation_bands_hz=[(0.0, float("inf"))],
            max_sv_dc=sv_dc,
            d_max_sv=d_sv,
            peak_sv=max(d_sv, sv_dc),
            peak_freq_hz=0.0 if sv_dc >= d_sv else float("inf"),
        )

    M = build_bounded_real_hamiltonian(ss, gamma=gamma)
    if M.size == 0:
        is_p = sv_dc <= float(gamma) + 1e-12
        return HamiltonianPassivityAudit(
            is_passive=is_p,
            n_imag_eigs=0,
            imag_crossing_freqs_hz=np.empty(0, dtype=np.float64),
            violation_bands_hz=[],
            max_sv_dc=sv_dc,
            d_max_sv=d_sv,
            peak_sv=sv_dc,
            peak_freq_hz=0.0,
        )

    eigs = linalg.eigvals(M, check_finite=False)
    imag_w: list[float] = []
    for ev in eigs:
        scale = max(abs(ev), 1.0)
        if abs(ev.real) <= float(imag_tol) * scale and ev.imag > 1e-10:
            imag_w.append(float(ev.imag))
    imag_w.sort()
    # Deduplicate numerically close double crossings
    unique_w: list[float] = []
    for w in imag_w:
        if not unique_w or abs(w - unique_w[-1]) > 1e-7 * max(1.0, w):
            unique_w.append(w)

    bands: list[tuple[float, float]] = []
    peak_sv = sv_dc
    peak_w = 0.0
    pts = [0.0, *unique_w]
    for idx in range(len(pts)):
        w_lo = pts[idx]
        w_hi = pts[idx + 1] if idx + 1 < len(pts) else (max(w_lo * 1.5, 2.0) if w_lo > 0.0 else 1.0)
        w_mid = 0.5 * (w_lo + w_hi)
        sv_m = float(np.linalg.svd(_eval_ss_freq(ss, w_mid), compute_uv=False)[0])
        if sv_m > peak_sv:
            peak_sv = sv_m
            peak_w = w_mid
        if sv_m > float(gamma) + 1e-9:
            f_lo = w_lo * ss.w_scale / (2.0 * np.pi)
            f_hi = (w_hi * ss.w_scale / (2.0 * np.pi)) if idx + 1 < len(pts) else float("inf")
            bands.append((f_lo, f_hi))

    cross_hz = np.asarray(unique_w, dtype=np.float64) * (ss.w_scale / (2.0 * np.pi))
    is_passive = (len(unique_w) == 0) and (sv_dc <= float(gamma) + 1e-9) and (len(bands) == 0)
    return HamiltonianPassivityAudit(
        is_passive=is_passive,
        n_imag_eigs=len(unique_w),
        imag_crossing_freqs_hz=cross_hz,
        violation_bands_hz=bands,
        max_sv_dc=sv_dc,
        d_max_sv=d_sv,
        peak_sv=peak_sv,
        peak_freq_hz=peak_w * ss.w_scale / (2.0 * np.pi),
    )


def enforce_passivity_hamiltonian(
    model: MatrixRationalMacromodel,
    check_freqs_hz: np.ndarray,
    *,
    max_iters: int = 25,
    safety_margin: float = 1e-4,
    method: Literal["hamiltonian_perturbation", "global_scaling"] = "hamiltonian_perturbation",
) -> tuple[MatrixRationalMacromodel, bool]:
    """Enforce strict multi-port passivity `sigma_max(S(jw)) <= 1` via Grivet-Talocia / Gustavsen
    Hamiltonian eigenvalue perturbation (`min ||Delta C||_F^2`) pushing all pure-imaginary
    eigenvalues of the bounded-real Hamiltonian matrix off the `jw` axis.

    NON-NEGOTIABLE IRON RULE: Strictly opt-in for SPICE `.subckt` macromodel export ONLY!
    NEVER mutate solved Touchstone `.sNp` files or bypass `rfauto-contract` `exit_code == 2`.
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
    target = 1.0 - float(safety_margin)

    # Minimally project feedthrough D via SVD only if ||D||_2 >= target
    d_mat = model.d_const.copy()
    u_d, s_d, vt_d = np.linalg.svd(d_mat, full_matrices=False)
    if float(np.max(s_d)) >= target:
        s_clamped = np.minimum(s_d, target)
        d_mat = (u_d * s_clamped[np.newaxis, :]) @ vt_d

    cur = MatrixRationalMacromodel(
        poles=model.poles.copy(),
        residues=model.residues.copy(),
        d_const=d_mat,
        n_ports=model.n_ports,
    )
    audit = audit_passivity_hamiltonian(cur, gamma=1.0)
    if audit.is_passive and cur.max_singular_value(f_dense) <= 1.0 + 1e-6:
        return cur, True

    if method == "hamiltonian_perturbation":
        # Preserve exact reciprocity S = S^T whenever input macromodel is reciprocal
        is_recip = bool(
            np.allclose(d_mat, d_mat.T, atol=1e-10, rtol=1e-8)
            and np.allclose(
                cur.residues, np.swapaxes(cur.residues, 1, 2), atol=1e-10, rtol=1e-8
            )
        )
        if is_recip:
            d_mat = 0.5 * (d_mat + d_mat.T)
            cur = MatrixRationalMacromodel(
                poles=cur.poles,
                residues=0.5 * (cur.residues + np.swapaxes(cur.residues, 1, 2)),
                d_const=d_mat,
                n_ports=cur.n_ports,
            )

        ss = macromodel_to_state_space(cur)
        nx = int(ss.A.shape[0])
        p = int(ss.D.shape[0])
        eye_nx = np.eye(nx, dtype=np.complex128)
        w_band_norm = (2.0 * np.pi * f_arr) / ss.w_scale
        w_dense_norm = (2.0 * np.pi * f_dense) / ss.w_scale

        # Build exact in-band Gramian W_H = Re(sum_{f in band} Hx(jw) Hx(jw)^H) + reg*I
        # so min tr(dC W_H dC^T) directly minimizes exact in-band L2 distortion ||dS||_F^2!
        w_gram = np.zeros((nx, nx), dtype=np.float64)
        for wn in w_band_norm:
            hx_b = linalg.solve((1j * float(wn)) * eye_nx - ss.A, ss.B, check_finite=False)
            w_gram += np.real(hx_b @ hx_b.conj().T)
        w_gram = 0.5 * (w_gram + w_gram.T)
        reg_w = 1e-6 * max(float(np.trace(w_gram)) / max(nx, 1), 1e-12)
        L_w = linalg.cholesky(w_gram + reg_w * np.eye(nx, dtype=np.float64), lower=True)

        def _sym_c_blocks(mat_c: np.ndarray) -> np.ndarray:
            """Project state matrix `C` (P x Nx) onto the reciprocal `R_k = R_k^T` subspace."""
            out_c = mat_c.copy()
            for kind, _, _, col in ss.pole_blocks:
                blk0 = out_c[:, col : col + p]
                out_c[:, col : col + p] = 0.5 * (blk0 + blk0.T)
                if kind == "pair":
                    blk1 = out_c[:, col + p : col + 2 * p]
                    out_c[:, col + p : col + 2 * p] = 0.5 * (blk1 + blk1.T)
            return out_c

        for _ in range(max(int(max_iters), 20)):
            audit = audit_passivity_hamiltonian(cur, gamma=1.0)
            if audit.is_passive and cur.max_singular_value(f_dense) <= 1.0 + 1e-6:
                return cur, True

            # Pinpoint the exact local-maximum peak frequency inside each Hamiltonian violation band
            peak_ws: list[float] = []
            cross_w = (2.0 * np.pi * audit.imag_crossing_freqs_hz) / ss.w_scale
            pts_w = [0.0, *cross_w.tolist()]
            for idx in range(len(pts_w)):
                w_lo = pts_w[idx]
                w_hi = pts_w[idx + 1] if idx + 1 < len(pts_w) else max(w_lo * 1.5, 2.0)
                grid_seg = np.linspace(w_lo, w_hi, 17)
                best_sv = -1.0
                best_w = w_lo
                for wg in grid_seg:
                    sv_g = float(np.linalg.svd(_eval_ss_freq(ss, float(wg)), compute_uv=False)[0])
                    if sv_g > best_sv:
                        best_sv = sv_g
                        best_w = float(wg)
                if best_sv > target:
                    peak_ws.append(best_w)

            # Also check dense grid worst peak if Hamiltonian crossings missed a near-tangent peak
            sv_dense = [
                float(np.linalg.svd(_eval_ss_freq(ss, float(wn)), compute_uv=False)[0])
                for wn in w_dense_norm
            ]
            idx_max_d = int(np.argmax(sv_dense))
            if sv_dense[idx_max_d] > target:
                w_dm = float(w_dense_norm[idx_max_d])
                if not any(abs(w_dm - wp) < 1e-2 * max(1.0, wp) for wp in peak_ws):
                    peak_ws.append(w_dm)

            if not peak_ws:
                break

            # Build frequency-weighted constraints in transformed variable dC_tilde = dC @ L_w
            grad_rows: list[np.ndarray] = []
            rhs_vals: list[float] = []
            for w_n in peak_ws:
                s_w = _eval_ss_freq(ss, w_n)
                u_s, sig_s, vh_s = np.linalg.svd(s_w, full_matrices=False)
                if float(sig_s[0]) <= target:
                    continue
                hx = linalg.solve((1j * w_n) * eye_nx - ss.A, ss.B, check_finite=False)
                for k_sv in range(p):
                    sv_k = float(sig_s[k_sv])
                    if sv_k <= target:
                        break
                    u_k = u_s[:, k_sv]
                    v_k = vh_s[k_sv, :].conj()
                    hv = hx @ v_k
                    z_mat = np.real(np.outer(u_k, np.conj(hv)))
                    if is_recip:
                        z_mat = _sym_c_blocks(z_mat)
                    # Transform gradient to Gramian-weighted coordinates: Z_w = Z @ L_w^{-T}
                    z_w = linalg.solve_triangular(L_w, z_mat.T, lower=True, check_finite=False).T
                    grad_rows.append(z_w.ravel())
                    rhs_vals.append((target - 0.5 * float(safety_margin)) - sv_k)

            if not grad_rows:
                break

            G_mat = np.vstack(grad_rows)
            e_vec = np.asarray(rhs_vals, dtype=np.float64)
            gram = G_mat @ G_mat.T
            reg = 1e-11 * max(float(np.trace(gram)) / max(gram.shape[0], 1), 1e-14)
            lam = linalg.solve(
                gram + reg * np.eye(gram.shape[0], dtype=np.float64),
                e_vec,
                check_finite=False,
            )
            dC_tilde = (G_mat.T @ lam).reshape(p, nx)
            # Map back: dC = dC_tilde @ L_w^{-1} (equivalent to L_w^T @ dC^T = dC_tilde^T)
            dC = linalg.solve_triangular(
                L_w.T, dC_tilde.T, lower=False, check_finite=False
            ).T
            if is_recip:
                dC = _sym_c_blocks(dC)
            ss.C = ss.C + dC
            cur = state_space_to_macromodel(ss, model.poles)

        audit = audit_passivity_hamiltonian(cur, gamma=1.0)
        if audit.is_passive and cur.max_singular_value(f_dense) <= 1.0 + 1e-6:
            return cur, True

    # Conservative global-scaling fallback only if iterative perturbation did not fully clear
    residues = cur.residues.copy()
    scale_lo = 0.0
    scale_hi = 1.0
    for _ in range(max(max_iters, 18)):
        mid = 0.5 * (scale_lo + scale_hi)
        cand = MatrixRationalMacromodel(
            poles=model.poles.copy(),
            residues=residues * mid,
            d_const=d_mat,
            n_ports=model.n_ports,
        )
        if audit_passivity_hamiltonian(cand, gamma=1.0).is_passive and (
            cand.max_singular_value(f_dense) <= target
        ):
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
    ok = audit_passivity_hamiltonian(cur, gamma=1.0).is_passive and (
        cur.max_singular_value(f_dense) <= 1.0 + 1e-6
    )
    return cur, ok


def macromodel_s_to_y(
    model: MatrixRationalMacromodel,
    *,
    z0_ohm: float = 50.0,
) -> MatrixRationalMacromodel:
    """Exact state-space conversion `Y(s) = (1/Z0) (I - S(s)) (I + S(s))^{-1}` to poles/residues."""
    ss = macromodel_to_state_space(model)
    p = int(model.n_ports)
    eye_p = np.eye(p, dtype=np.float64)
    # Regularize slightly if I + D is nearly singular (e.g. ideal short at s=inf)
    ipd = eye_p + ss.D
    if float(np.linalg.cond(ipd)) > 1e10:
        ipd = ipd + 1e-6 * eye_p
    K = linalg.inv(ipd)
    D_y = (1.0 / float(z0_ohm)) * ((eye_p - ss.D) @ K)
    if ss.A.size == 0:
        return MatrixRationalMacromodel(
            poles=np.empty(0, dtype=np.complex128),
            residues=np.zeros((0, p, p), dtype=np.complex128),
            d_const=D_y,
            n_ports=p,
        )
    A_y = ss.A - (ss.B @ K @ ss.C)
    B_y = ss.B @ K
    C_y = -(2.0 / float(z0_ohm)) * (K @ ss.C)

    evals, V = linalg.eig(A_y, check_finite=False)
    V_inv = linalg.inv(V)
    C_mod = C_y @ V
    B_mod = V_inv @ B_y
    poles_y = (evals * ss.w_scale).astype(np.complex128)
    # Ensure strictly LHP stability for passive synthesis
    poles_y = np.where(
        poles_y.real >= -1e-9 * ss.w_scale,
        -np.maximum(np.abs(poles_y.real), 1e-6 * ss.w_scale) + 1j * poles_y.imag,
        poles_y,
    )
    res_y = np.empty((poles_y.size, p, p), dtype=np.complex128)
    for k in range(poles_y.size):
        res_y[k] = np.outer(C_mod[:, k], B_mod[k, :]) * ss.w_scale
    return MatrixRationalMacromodel(
        poles=poles_y, residues=res_y, d_const=D_y.astype(np.float64), n_ports=p
    )


def synthesize_foster_rlgc_netlist(
    model: MatrixRationalMacromodel,
    *,
    subckt_name: str = "RFAUTO_HELM_FOSTER",
    z0_ohm: float = 50.0,
    min_residue_tol: float = 1e-14,
) -> str:
    """Synthesize a pure 2-terminal multi-port Foster RLGC SPICE `.subckt` from a passive `S(s)`.

    Converts `S(s) -> Y(s) = (1/Z0)(I-S)(I+S)^{-1}` in exact state space, decomposes the
    reciprocal multi-port admittance into a Pi network of shunt branches `y_{i0} = sum_j Y_{ij}`
    and mutual branches `y_{ij} = -Y_{ij}`, and realizes every real pole and conjugate pair
    as exact 2-terminal Foster/Brune `R`/`L`/`C`/`G` branches (zero controlled sources, 100%
    compatible with standard SPICE and `rfauto-contract` read-only MNA `.subckt` parsing).
    """
    y_model = macromodel_s_to_y(model, z0_ohm=z0_ohm)
    p = int(y_model.n_ports)
    # Symmetrize reciprocal Y(s) for 2-terminal Pi synthesis
    d_sym = 0.5 * (y_model.d_const + y_model.d_const.T)
    res_sym = 0.5 * (y_model.residues + np.swapaxes(y_model.residues, 1, 2))
    poles = y_model.poles

    port_nodes = " ".join(f"p{i + 1}" for i in range(p))
    audit = audit_passivity_hamiltonian(model, gamma=1.0)
    lines = [
        f"* Generated by rfauto-helm (Apache-2.0) - MODE=FOSTER_RLGC Z0={z0_ohm:.3f} Ohm",
        f"* HAMILTONIAN_PASSIVE={audit.is_passive} N_PORTS={p} N_POLES={poles.size}",
        f".subckt {subckt_name} {port_nodes} ref",
    ]

    # Collect Pi-network branches: (node_a, node_b, g0, r_vec[poles])
    branches: list[tuple[str, str, float, np.ndarray]] = []
    for i in range(p):
        g0_shunt = float(np.sum(d_sym[i, :]))
        r_shunt = np.sum(res_sym[:, i, :], axis=1)
        branches.append((f"p{i + 1}", "ref", g0_shunt, r_shunt))
    for i in range(p):
        for j in range(i + 1, p):
            g0_mut = -float(d_sym[i, j])
            r_mut = -res_sym[:, i, j]
            branches.append((f"p{i + 1}", f"p{j + 1}", g0_mut, r_mut))

    # Group common poles into real poles and positive-imag conjugate pairs once
    used = np.zeros(poles.size, dtype=bool)
    pole_groups: list[tuple[str, int]] = []
    for idx in range(poles.size):
        if used[idx]:
            continue
        pk = poles[idx]
        if abs(pk.imag) > 1e-10 * max(abs(pk.real), 1.0):
            j_match = -1
            for j in range(idx + 1, poles.size):
                if not used[j] and abs(poles[j] - np.conj(pk)) < 1e-4 * max(abs(pk), 1.0):
                    j_match = j
                    break
            if j_match >= 0:
                used[idx] = used[j_match] = True
                i_pos = idx if pk.imag > 0.0 else j_match
                pole_groups.append(("pair", i_pos))
                continue
        used[idx] = True
        pole_groups.append(("real", idx))

    br_id = 0

    def _emit_cond(name: str, na: str, nb: str, g_val: float) -> None:
        if abs(g_val) <= 1e-18:
            return
        if g_val > 0.0:
            lines.append(f"R_{name} {na} {nb} {1.0 / g_val:.12g}")
        else:
            lines.append(f"G_{name} {na} {nb} {g_val:.12g}")

    def _emit_res(name: str, na: str, nb: str, r_val: float) -> None:
        if r_val > 1e-18:
            lines.append(f"R_{name} {na} {nb} {r_val:.12g}")
        elif r_val < -1e-18:
            lines.append(f"G_{name} {na} {nb} {1.0 / r_val:.12g}")

    for b_idx, (n_a, n_b, g0_init, r_vec) in enumerate(branches):
        g0_acc = float(g0_init)
        for kind, pidx in pole_groups:
            pk = poles[pidx]
            if kind == "real":
                p_re = float(pk.real)
                r_re = float(r_vec[pidx].real)
                if abs(r_re) <= min_residue_tol * max(abs(p_re), 1.0):
                    continue
                br_id += 1
                n_m = f"nf{br_id}"
                if r_re > 0.0 and p_re < 0.0:
                    # Pure passive Foster RL: Y = r_re / (s - p_re) = 1 / (R + s L)
                    l_val = 1.0 / r_re
                    r_val = -p_re / r_re
                    lines.append(f"R_rl{br_id} {n_a} {n_m} {r_val:.12g}")
                    lines.append(f"L_rl{br_id} {n_m} {n_b} {l_val:.12g}")
                elif r_re < 0.0 and p_re < 0.0:
                    # Exact Foster RC transform: r/(s-p) = (-r/p) + 1/(R_c + 1/(s C_c)) (R_c,C_c>0)
                    g0_acc += -r_re / p_re
                    r_c = p_re / r_re
                    c_c = -r_re / (p_re * p_re)
                    lines.append(f"R_rc{br_id} {n_a} {n_m} {r_c:.12g}")
                    lines.append(f"C_rc{br_id} {n_m} {n_b} {c_c:.12g}")
                else:
                    l_val = 1.0 / r_re
                    r_val = -p_re / r_re
                    _emit_res(f"rl{br_id}", n_a, n_m, r_val)
                    lines.append(f"L_rl{br_id} {n_m} {n_b} {l_val:.12g}")
            else:
                # Conjugate pair: Y_pair(s) = (a1*s + a0) / (s^2 + c1*s + c0)
                c1 = -2.0 * float(pk.real)
                c0 = float(pk.real * pk.real + pk.imag * pk.imag)
                rk = r_vec[pidx]
                a1 = 2.0 * float(rk.real)
                a0 = -2.0 * float(rk.real * pk.real + rk.imag * pk.imag)
                if max(abs(a1), abs(a0)) <= min_residue_tol * max(c0, 1.0):
                    continue
                # If a1 is tiny compared to a0/sqrt(c0), split into two well-conditioned cells
                w0_p = float(np.sqrt(max(c0, 1e-30)))
                sub_cells: list[tuple[float, float]]
                if abs(a1) < 1e-6 * abs(a0) / w0_p:
                    a1_shift = max(abs(a0) / w0_p, 1e-12)
                    sub_cells = [(a1 + a1_shift, a0), (-a1_shift, 0.0)]
                else:
                    sub_cells = [(a1, a0)]

                for ca1, ca0 in sub_cells:
                    alpha = ca0 / ca1
                    beta = c1 - alpha
                    denom_c = c0 - alpha * beta
                    if abs(denom_c) < 1e-10 * c0:
                        # Shift split to avoid singular L_s C_p cancellation
                        a1_s = 0.5 * ca1
                        sub_alt = [(a1_s, ca0), (ca1 - a1_s, 0.0)]
                    else:
                        sub_alt = [(ca1, ca0)]
                    for sa1, sa0 in sub_alt:
                        br_id += 1
                        al = sa0 / sa1
                        be = c1 - al
                        ls_val = 1.0 / sa1
                        rs_val = ls_val * be
                        cp_val = 1.0 / (ls_val * (c0 - al * be))
                        gp_val = al * cp_val
                        n_1 = f"nb{br_id}a"
                        n_2 = f"nb{br_id}b"
                        if abs(rs_val) > 1e-18:
                            _emit_res(f"s{br_id}", n_a, n_1, rs_val)
                            lines.append(f"L_s{br_id} {n_1} {n_2} {ls_val:.12g}")
                        else:
                            lines.append(f"L_s{br_id} {n_a} {n_2} {ls_val:.12g}")
                        lines.append(f"C_p{br_id} {n_2} {n_b} {cp_val:.12g}")
                        _emit_cond(f"p{br_id}", n_2, n_b, gp_val)

        # Emit net DC/constant Pi conductance for this branch
        _emit_cond(f"d{b_idx + 1}", n_a, n_b, g0_acc)

    lines.append(f".ends {subckt_name}")
    return "\n".join(lines) + "\n"


def eval_foster_rlgc_subckt_freq(
    netlist: str,
    freqs_hz: np.ndarray,
    *,
    z0_ohm: float | None = None,
) -> np.ndarray:
    """Read-only frequency-domain nodal admittance evaluator for a 2-terminal Foster RLGC `.subckt`.

    Parses `R`, `L`, `C`, and 2-terminal `G` cards directly from the `.subckt` netlist,
    eliminates internal nodes via Kron reduction to obtain `Y(jw)`, and converts to
    `S(jw) = (I - Z0 Y)(I + Z0 Y)^{-1}`.
    """
    import re

    z0 = 50.0 if z0_ohm is None else float(z0_ohm)
    ports: list[str] = []
    ref_node = "ref"
    elems: list[tuple[str, str, str, float]] = []

    for raw in netlist.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*"):
            m_z = re.search(r"Z0=([0-9eE.+\-]+)", line)
            if m_z and z0_ohm is None:
                z0 = float(m_z.group(1))
            continue
        low = line.lower()
        if low.startswith(".subckt"):
            toks = line.split()
            ports = toks[2:-1]
            ref_node = toks[-1]
            continue
        if low.startswith(".ends"):
            break
        toks = line.split()
        if len(toks) >= 4 and toks[0][0].upper() in ("R", "L", "C", "G"):
            elems.append((toks[0][0].upper(), toks[1], toks[2], float(toks[3])))

    n_p = len(ports)
    if n_p == 0:
        raise ValueError("No ports found in .subckt header")

    node_map: dict[str, int] = {pn: i for i, pn in enumerate(ports)}
    for _, n1, n2, _ in elems:
        for nd in (n1, n2):
            if nd != ref_node and nd not in node_map:
                node_map[nd] = len(node_map)

    n_tot = len(node_map)
    f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
    S_out = np.empty((f_arr.size, n_p, n_p), dtype=np.complex128)
    eye_p = np.eye(n_p, dtype=np.complex128)

    for fi, f_hz in enumerate(f_arr):
        s_val = 2j * np.pi * float(f_hz)
        Y_all = np.zeros((n_tot, n_tot), dtype=np.complex128)
        for kind, a, b, val in elems:
            if kind == "R":
                yv = complex(1.0 / val, 0.0)
            elif kind == "G":
                yv = complex(val, 0.0)
            elif kind == "C":
                yv = s_val * val
            else:  # L
                yv = 1.0 / (s_val * val if abs(s_val) > 1e-30 else 1e-30)
            ia = node_map.get(a, -1)
            ib = node_map.get(b, -1)
            if ia >= 0:
                Y_all[ia, ia] += yv
            if ib >= 0:
                Y_all[ib, ib] += yv
            if ia >= 0 and ib >= 0:
                Y_all[ia, ib] -= yv
                Y_all[ib, ia] -= yv

        Y_pp = Y_all[:n_p, :n_p]
        if n_tot > n_p:
            Y_pi = Y_all[:n_p, n_p:]
            Y_ip = Y_all[n_p:, :n_p]
            Y_ii = Y_all[n_p:, n_p:]
            Y_p = Y_pp - Y_pi @ linalg.solve(Y_ii, Y_ip, check_finite=False)
        else:
            Y_p = Y_pp
        z0Y = z0 * Y_p
        S_out[fi] = linalg.solve((eye_p + z0Y).T, (eye_p - z0Y).T, check_finite=False).T
    return S_out


def export_spice_subckt(
    model: MatrixRationalMacromodel,
    *,
    subckt_name: str = "RFAUTO_HELM_MACRO",
    z0_ohm: float = 50.0,
    mode: Literal["laplace", "foster_rlgc"] = "laplace",
    enforce_passivity_for_spice: bool = False,
    check_freqs_hz: np.ndarray | None = None,
) -> str:
    """Export a multi-port `MatrixRationalMacromodel` as a SPICE `.subckt` netlist.

    Supports both behavioral `mode="laplace"` and passive `mode="foster_rlgc"` synthesis.
    When `enforce_passivity_for_spice=True`, applies Grivet-Talocia Hamiltonian eigenvalue
    perturbation ONLY to the exported SPICE macromodel (NEVER mutating any `.sNp` data!).
    """
    m_use = model
    if enforce_passivity_for_spice:
        f_chk = (
            np.asarray(check_freqs_hz, dtype=np.float64)
            if check_freqs_hz is not None
            else np.linspace(1.0e8, 20.0e9, 101)
        )
        m_use, _ = enforce_passivity_hamiltonian(model, f_chk, method="hamiltonian_perturbation")

    if mode == "foster_rlgc":
        return synthesize_foster_rlgc_netlist(
            m_use, subckt_name=subckt_name, z0_ohm=z0_ohm
        )

    port_nodes = " ".join(f"p{i + 1}" for i in range(m_use.n_ports))
    lines = [
        f"* Generated by rfauto-helm (Apache-2.0) - Z0={z0_ohm:.3f} Ohm",
        f".subckt {subckt_name} {port_nodes} ref",
    ]
    for r in range(m_use.n_ports):
        for c in range(m_use.n_ports):
            d_rc = float(m_use.d_const[r, c])
            terms = [f"{d_rc:.8g}"]
            for pk, rk in zip(m_use.poles, m_use.residues[:, r, c], strict=True):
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
    "HamiltonianPassivityAudit",
    "MatrixRationalMacromodel",
    "RationalMacromodel",
    "StateSpaceRealization",
    "audit_passivity_hamiltonian",
    "build_bounded_real_hamiltonian",
    "enforce_passivity_hamiltonian",
    "eval_foster_rlgc_subckt_freq",
    "export_spice_subckt",
    "fit_matrix_vector_fitting",
    "fit_vector_fitting",
    "macromodel_s_to_y",
    "macromodel_to_state_space",
    "simulate_eye_diagram",
    "simulate_tdr_tdt",
    "state_space_to_macromodel",
    "synthesize_foster_rlgc_netlist",
]
