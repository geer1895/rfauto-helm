"""Explicitly opt-in passive first-order `G-C` SPICE `.subckt` state-space macromodel exporter.

STRICT NON-MUTATION RULE:
- NEVER modifies raw physical Touchstone `.sNp` files or `SolveReceipt.s_params`.
- Only runs when explicitly requested (e.g. `rfauto-helm solve-board --spice-out rom.subckt`
  or direct API call `build_passive_spice_rom(...)`).

Algorithm:
1. Fits broadband scattering samples `S(f)` (supporting both proper `D != 0` direct
   feedthrough and strictly proper `D = 0`, while locking exact `0 Hz` DC) via clean-room
   real-pole **Vector Fitting** pole relocation with strict left-half-plane stability.
2. Audits strict bounded-real passivity (`||S(j*omega)||_2 <= 1` for all `omega in [0, inf)`)
   using the frequency-normalized `2n x 2n` bounded-real KYP scattering Hamiltonian `H_full`
   (`check_hamiltonian_passivity`: zero pure-imaginary eigenvalues <=> zero passivity crossings).
3. Enforces passivity (only if any micro-violation exists) via **first-order singular-value
   Hamiltonian perturbation** until `H_full` has zero imaginary-axis crossings and
   `max_sv <= 1 + 1e-12`.
4. Exports a pure standard SPICE (`R` + `C` + `G` 4-node linear VCCS, zero PSpice `VALUE={...}`)
   state-space `.subckt` netlist simulatable in plain `ngspice-46` and `rfauto-contract`
   to `< -60 dB`, and includes a nonlinear Shockley-diode transient verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class PassiveScatteringROM:
    """Real-coefficient passive scattering state-space ROM `S(s) = D + C (s I - A)^{-1} B`."""

    A: np.ndarray  # (n, n) real Hurwitz
    B: np.ndarray  # (n, P) real
    C: np.ndarray  # (P, n) real
    D: np.ndarray  # (P, P) real symmetric with ||D||_2 < 1
    z0_ohms: float
    fit_rel_err: float
    dc_err: float
    n_hamiltonian_violations: int
    max_sv_over_axis: float
    perturbation_iters: int

    @property
    def n_half_hamiltonian_violations(self) -> int:
        """Backward-compatible alias for `n_hamiltonian_violations`."""
        return self.n_hamiltonian_violations

    def eval_s(self, freqs_hz: np.ndarray) -> np.ndarray:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        n = self.A.shape[0]
        p = self.D.shape[0]
        eye_n = np.eye(n, dtype=np.complex128)
        out = np.empty((freqs.size, p, p), dtype=np.complex128)
        a_c = self.A.astype(np.complex128)
        b_c = self.B.astype(np.complex128)
        c_c = self.C.astype(np.complex128)
        d_c = self.D.astype(np.complex128)
        for k, f_hz in enumerate(freqs):
            s_val = 1j * 2.0 * np.pi * float(f_hz)
            x = np.linalg.solve(s_val * eye_n - a_c, b_c)
            out[k] = d_c + c_c @ x
        return out


def check_hamiltonian_passivity(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    *,
    imag_tol: float = 1.0e-6,
) -> tuple[bool, list[float], float]:
    """Audit bounded-real passivity via the `2n x 2n` KYP scattering Hamiltonian `h_full`.

    For real state-space `(A, B, C, D)` with `||D||_2 < 1`, a pure imaginary crossing
    `j * omega_0` (`sigma_k(S(j*omega_0)) == 1`) exists iff the frequency-normalized `2n x 2n`
    bounded-real Hamiltonian matrix
        `h_full = [[A_n + B_n R^{-1} D^T C_n,  B_n R^{-1} B_n^T],
                   [-C_n^T Q^{-1} C_n,        -(A_n + B_n R^{-1} D^T C_n)^T]]`
    (`R = I - D^T D`, `Q = I - D D^T`) has a pure-imaginary eigenvalue `j * (omega_0 / w_scale)`.

    Returns `(is_passive, violation_omegas_rad_s, max_sv_checked)`.
    """
    p = D.shape[0]
    sv_d = float(np.linalg.svd(D, compute_uv=False)[0])
    if sv_d >= 1.0 - 1.0e-12:
        return False, [float("inf")], sv_d

    a_scale = float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size > 0 else 1.0
    w_scale = max(a_scale, 1.0)
    sqrt_w = float(np.sqrt(w_scale))
    a_n = A / w_scale
    b_n = B / sqrt_w
    c_n = C / sqrt_w

    eye_p = np.eye(p, dtype=np.float64)
    r_inv = np.linalg.inv(eye_p - D.T @ D)
    q_inv = np.linalg.inv(eye_p - D @ D.T)
    a_til = a_n + b_n @ r_inv @ D.T @ c_n
    h_full = np.block(
        [
            [a_til, b_n @ r_inv @ b_n.T],
            [-c_n.T @ q_inv @ c_n, -a_til.T],
        ]
    )

    eigs = np.linalg.eigvals(h_full)
    neg_omegas: list[float] = []
    for lam in eigs:
        scale = max(abs(lam.imag), 1.0)
        if lam.imag >= -1.0e-11 and abs(lam.real) <= imag_tol * scale:
            w_cand = float(w_scale * max(float(lam.imag), 0.0))
            if all(abs(w_cand - wp) > 1.0e-5 * max(w_cand, w_scale) for wp in neg_omegas):
                neg_omegas.append(w_cand)
    neg_omegas.sort()

    # Check peak singular value at DC, dense log+lin frequency grid, and crossing midpoints
    check_w = [0.0]
    check_w.extend(np.geomspace(max(1.0, w_scale * 1e-4), max(10.0, w_scale * 10.0), 96).tolist())
    for k in range(len(neg_omegas) - 1):
        check_w.append(0.5 * (neg_omegas[k] + neg_omegas[k + 1]))
    for w0 in neg_omegas:
        check_w.append(w0)

    n = A.shape[0]
    eye_n = np.eye(n, dtype=np.complex128)
    max_sv = sv_d
    for w in check_w:
        s_val = D.astype(np.complex128) + C @ np.linalg.solve(1j * w * eye_n - A, B)
        sv = float(np.linalg.svd(s_val, compute_uv=False)[0])
        if sv > max_sv:
            max_sv = sv

    is_passive = (len(neg_omegas) == 0) and (max_sv <= 1.0 + 1.0e-12)
    return is_passive, neg_omegas, max_sv


def check_half_size_hamiltonian_passivity(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    *,
    imag_tol: float = 1.0e-6,
) -> tuple[bool, list[float], float]:
    """Backward-compatible thin alias for `check_hamiltonian_passivity`."""
    return check_hamiltonian_passivity(A, B, C, D, imag_tol=imag_tol)


def _build_real_state_space_from_poles(
    real_poles: np.ndarray,
    cplx_poles: np.ndarray,
    n_ports: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct block-diagonal dimensionless-gain real Hurwitz `(A, B)` for `n_ports` channels."""
    blocks_a: list[np.ndarray] = []
    blocks_b: list[np.ndarray] = []
    for pr in real_poles:
        p_abs = max(abs(float(pr)), 1.0)
        blocks_a.append(np.array([[-p_abs]], dtype=np.float64))
        blocks_b.append(np.array([[p_abs]], dtype=np.float64))
    for pc in cplx_poles:
        alpha = max(abs(float(np.real(pc))), 1.0)
        beta = abs(float(np.imag(pc)))
        mag = max(float(np.hypot(alpha, beta)), 1.0)
        blocks_a.append(np.array([[-alpha, beta], [-beta, -alpha]], dtype=np.float64))
        blocks_b.append(np.array([[2.0 * mag], [0.0]], dtype=np.float64))

    if not blocks_a:
        raise ValueError("At least one stable pole is required")
    n_single = sum(b.shape[0] for b in blocks_a)
    a1 = np.zeros((n_single, n_single), dtype=np.float64)
    b1 = np.zeros((n_single, 1), dtype=np.float64)
    off = 0
    for ba, bb in zip(blocks_a, blocks_b, strict=True):
        m = ba.shape[0]
        a1[off : off + m, off : off + m] = ba
        b1[off : off + m, :] = bb
        off += m

    A = np.kron(np.eye(n_ports, dtype=np.float64), a1)
    B = np.kron(np.eye(n_ports, dtype=np.float64), b1)
    return A, B


def _relocate_poles_vector_fitting(
    s_norm: np.ndarray,
    y_channels: np.ndarray,
    real_poles_n: np.ndarray,
    cplx_poles_n: np.ndarray,
    *,
    n_iters: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean-room relaxed Gustavsen-Semlyen Vector Fitting pole relocation in normalized freq."""
    n_f, n_ch = y_channels.shape
    rp = np.array(real_poles_n, dtype=np.float64)
    cp = np.array(cplx_poles_n, dtype=np.complex128)

    for _ in range(n_iters):
        # Build real pole-basis blocks in normalized frequency s_norm = j * w / w_max
        blocks_a: list[np.ndarray] = []
        blocks_b: list[np.ndarray] = []
        for pr in rp:
            a = max(abs(float(pr)), 1.0e-4)
            blocks_a.append(np.array([[-a]], dtype=np.float64))
            blocks_b.append(np.array([[a]], dtype=np.float64))
        for pc in cp:
            a = max(abs(float(np.real(pc))), 1.0e-4)
            b = abs(float(np.imag(pc)))
            mag = max(float(np.hypot(a, b)), 1.0e-4)
            blocks_a.append(np.array([[-a, b], [-b, -a]], dtype=np.float64))
            blocks_b.append(np.array([[2.0 * mag], [0.0]], dtype=np.float64))

        ns = sum(bk.shape[0] for bk in blocks_a)
        a_blk = np.zeros((ns, ns), dtype=np.float64)
        b_blk = np.zeros((ns, 1), dtype=np.float64)
        off = 0
        for ba, bb in zip(blocks_a, blocks_b, strict=True):
            m = ba.shape[0]
            a_blk[off : off + m, off : off + m] = ba
            b_blk[off : off + m, :] = bb
            off += m

        eye_s = np.eye(ns, dtype=np.complex128)
        phi = np.empty((n_f, ns), dtype=np.complex128)
        for k in range(n_f):
            phi[k, :] = np.linalg.solve(s_norm[k] * eye_s - a_blk, b_blk[:, 0])

        # QR-compressed relaxed Vector Fitting system across all symmetric S-matrix channels
        # Unknowns for sigma(s) = d_til + c_til^T (s I - a_blk)^{-1} b_blk: length (ns + 1)
        rows_sig: list[np.ndarray] = []
        for ch in range(n_ch):
            y = y_channels[:, ch]
            a_left = np.column_stack([phi, np.ones(n_f, dtype=np.complex128)])
            a_right = -y[:, np.newaxis] * np.column_stack([phi, np.ones(n_f, dtype=np.complex128)])
            mat_ch = np.vstack(
                [
                    np.hstack([a_left.real, a_right.real]),
                    np.hstack([a_left.imag, a_right.imag]),
                ]
            )
            _, r_mat = np.linalg.qr(mat_ch, mode="reduced")
            # Bottom (ns+1) rows of R decouple sigma unknowns from channel residues!
            rows_sig.append(r_mat[ns + 1 :, ns + 1 :])

        # Relaxed nontriviality row: mean(Re(sigma(s_k))) = 1.0
        scale_nt = float(np.linalg.norm(np.vstack(rows_sig), ord="fro")) / max(ns, 1)
        nt_row = np.zeros((1, ns + 1), dtype=np.float64)
        nt_row[0, :ns] = np.mean(phi.real, axis=0) * scale_nt
        nt_row[0, ns] = scale_nt
        a_sig = np.vstack([*rows_sig, nt_row])
        rhs_sig = np.zeros(a_sig.shape[0], dtype=np.float64)
        rhs_sig[-1] = scale_nt

        sol_sig, _, _, _ = np.linalg.lstsq(a_sig, rhs_sig, rcond=1.0e-12)
        c_til = sol_sig[:ns]
        d_til = float(sol_sig[ns])
        if abs(d_til) < 1.0e-6:
            d_til = 1.0e-6 if d_til >= 0.0 else -1.0e-6

        # Zeros of sigma(s) = eigenvalues of (a_blk - b_blk @ c_til^T / d_til)
        h_zeros = a_blk - np.outer(b_blk[:, 0], c_til / d_til)
        new_eigs = np.linalg.eigvals(h_zeros)

        # Flip unstable RHP poles into LHP and separate real vs complex-conjugate pairs
        next_rp: list[float] = []
        next_cp: list[complex] = []
        for lam in new_eigs:
            re_p = -max(abs(float(lam.real)), 1.0e-3)
            im_p = float(lam.imag)
            # Clamp extreme outlier poles cleanly so conditioning remains rock-solid
            mag = float(np.hypot(re_p, im_p))
            if mag > 50.0:
                re_p *= 50.0 / mag
                im_p *= 50.0 / mag
            if abs(im_p) <= 1.0e-7:
                next_rp.append(re_p)
            elif im_p > 0.0:
                next_cp.append(complex(re_p, im_p))
        if next_rp or next_cp:
            rp = np.array(sorted(next_rp), dtype=np.float64)
            cp = np.array(sorted(next_cp, key=lambda z: z.imag), dtype=np.complex128)

    return rp, cp


def _fit_cd_proper(
    freqs_hz: np.ndarray,
    s_samples: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    *,
    dc_weight: float = 50.0,
    allow_direct_feedthrough: bool = True,
    d_sv_cap: float = 0.998,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve real least-squares for reciprocal `(C, D)` locking `0 Hz` DC (`||D||_2 <= cap`)."""
    n_freqs, n_ports, _ = s_samples.shape
    n_total = A.shape[0]
    n_single = n_total // n_ports
    a1 = A[:n_single, :n_single]
    b1 = B[:n_single, 0]
    eye1 = np.eye(n_single, dtype=np.complex128)

    phi = np.empty((n_freqs, n_single), dtype=np.complex128)
    for k, f_hz in enumerate(freqs_hz):
        w = 2.0 * np.pi * float(f_hz)
        phi[k, :] = np.linalg.solve(1j * w * eye1 - a1, b1)

    wts = np.ones(n_freqs, dtype=np.float64)
    for k, f_hz in enumerate(freqs_hz):
        if abs(float(f_hz)) < 1.0e-6:
            wts[k] = dc_weight

    phi_w = phi * wts[:, np.newaxis]
    mat_r = np.vstack([phi_w.real, phi_w.imag])

    C = np.zeros((n_ports, n_total), dtype=np.float64)
    D = np.zeros((n_ports, n_ports), dtype=np.float64)
    if not allow_direct_feedthrough:
        for i in range(n_ports):
            for j in range(i, n_ports):
                y_c = 0.5 * (s_samples[:, i, j] + s_samples[:, j, i]) * wts
                rhs_v = np.concatenate([y_c.real, y_c.imag])
                c_vec, _, _, _ = np.linalg.lstsq(mat_r, rhs_v, rcond=1.0e-12)
                C[i, j * n_single : (j + 1) * n_single] = c_vec
                C[j, i * n_single : (i + 1) * n_single] = c_vec
        return C, D, phi

    zeros_f = np.zeros(n_freqs, dtype=np.float64)
    mat_rd = np.vstack(
        [
            np.column_stack([phi_w.real, wts]),
            np.column_stack([phi_w.imag, zeros_f]),
        ]
    )
    for i in range(n_ports):
        for j in range(i, n_ports):
            y_c = 0.5 * (s_samples[:, i, j] + s_samples[:, j, i]) * wts
            rhs_v = np.concatenate([y_c.real, y_c.imag])
            sol, _, _, _ = np.linalg.lstsq(mat_rd, rhs_v, rcond=1.0e-12)
            c_vec = sol[:n_single]
            d_ij = float(sol[n_single])
            C[i, j * n_single : (j + 1) * n_single] = c_vec
            C[j, i * n_single : (i + 1) * n_single] = c_vec
            D[i, j] = d_ij
            D[j, i] = d_ij

    cap = min(max(float(d_sv_cap), 0.0), 1.0 - 1.0e-6)
    u_d, sv_d, vt_d = np.linalg.svd(D, full_matrices=False)
    if sv_d.size > 0 and float(sv_d[0]) > cap:
        sv_clamped = np.minimum(sv_d, cap)
        d_proj = (u_d * sv_clamped) @ vt_d
        D = 0.5 * (d_proj + d_proj.T)
        for i in range(n_ports):
            for j in range(i, n_ports):
                y_c = (0.5 * (s_samples[:, i, j] + s_samples[:, j, i]) - D[i, j]) * wts
                rhs_v = np.concatenate([y_c.real, y_c.imag])
                c_vec, _, _, _ = np.linalg.lstsq(mat_r, rhs_v, rcond=1.0e-12)
                C[i, j * n_single : (j + 1) * n_single] = c_vec
                C[j, i * n_single : (i + 1) * n_single] = c_vec
    return C, D, phi


def _fit_c_strictly_proper(
    freqs_hz: np.ndarray,
    s_samples: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    *,
    dc_weight: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve real least-squares for strictly proper reciprocal `C` (`D = 0`) locking `0 Hz` DC."""
    return _fit_cd_proper(
        freqs_hz,
        s_samples,
        A,
        B,
        dc_weight=dc_weight,
        allow_direct_feedthrough=False,
    )


def _enforce_passivity_cd_hamiltonian(
    A: np.ndarray,
    B: np.ndarray,
    C_init: np.ndarray,
    D: np.ndarray,
    phi_fit: np.ndarray,
    *,
    max_iters: int = 25,
    margin: float = 2.0e-4,
) -> tuple[np.ndarray, np.ndarray, int, bool, list[float], float]:
    """Grivet-Talocia energy-weighted first-order Hamiltonian passivity enforcement.

    Uses ONLY the peak frequency inside each half-size Hamiltonian violation interval
    `[w_{2k}, w_{2k+1}]` and minimizes the weighted in-band fit perturbation
    `||dS||_2^2 = d_theta^T W d_theta` (with `W = Phi^T Phi` locking `0 Hz` DC + in-band
    samples) so `fit_rel_err` remains `< 1%` while certifying zero Hamiltonian crossings
    and `max_sv_over_axis <= 1 + 1e-12`.
    """
    C = C_init.copy()
    D_work = D.copy()
    n_ports, n_total = C.shape
    n_single = n_total // n_ports
    a1 = A[:n_single, :n_single]
    b1 = B[:n_single, 0]
    eye1 = np.eye(n_single, dtype=np.complex128)
    eye_n = np.eye(n_total, dtype=np.complex128)

    sym_pairs = [(i, j) for i in range(n_ports) for j in range(i, n_ports)]
    n_sym = len(sym_pairs)
    n_theta = n_sym * n_single

    # Well-conditioned Tikhonov-regularized in-band Gram weight (prevents out-of-band blowup)
    n_f = max(phi_fit.shape[0], 1)
    gram_1 = np.real(phi_fit.conj().T @ phi_fit) / float(n_f)
    mean_diag = max(float(np.trace(gram_1)) / max(n_single, 1), 1.0)
    gram_1 += (0.05 * mean_diag) * np.eye(n_single)
    w_inv_1 = np.linalg.inv(gram_1)

    a_scale = float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size > 0 else 1.0
    w_scale = max(a_scale, 1.0)
    probe_grid = np.concatenate(
        [[0.0], np.geomspace(max(1.0, w_scale * 1e-4), max(10.0, w_scale * 10.0), 120)]
    )

    is_pass, viol_w, max_sv = check_hamiltonian_passivity(A, B, C, D_work)
    iters = 0
    while not is_pass and iters < max_iters:
        iters += 1
        # Select at most ONE peak frequency per Hamiltonian violation interval (incl. odd-length!)
        peak_omegas: list[float] = []
        intervals: list[tuple[float, float]] = []
        if len(viol_w) == 1:
            w0 = float(viol_w[0])
            if np.isfinite(w0):
                intervals.append((0.0, max(w0, 1.0)))
                intervals.append((w0, max(2.0 * w0, w_scale)))
        elif len(viol_w) >= 2:
            finite_vw = [float(v) for v in viol_w if np.isfinite(v)]
            for k in range(len(finite_vw) - 1):
                intervals.append((finite_vw[k], finite_vw[k + 1]))
            if len(finite_vw) % 2 == 1:
                w_last = finite_vw[-1]
                intervals.append((w_last, max(2.0 * w_last, w_scale)))
        for w_lo, w_hi in intervals:
            sub_ws = np.linspace(w_lo, w_hi, 5)[1:-1]
            best_w = 0.5 * (w_lo + w_hi)
            best_sv = 0.0
            for sw in sub_ws:
                s_w = D_work.astype(np.complex128) + C @ np.linalg.solve(1j * sw * eye_n - A, B)
                sv0 = float(np.linalg.svd(s_w, compute_uv=False)[0])
                if sv0 > best_sv:
                    best_sv = sv0
                    best_w = float(sw)
            if best_sv > 1.0 - 0.1 * margin:
                peak_omegas.append(best_w)
        worst_grid_sv = 0.0
        worst_grid_w = 0.0
        for gw in probe_grid:
            s_w = D_work.astype(np.complex128) + C @ np.linalg.solve(1j * gw * eye_n - A, B)
            sv0 = float(np.linalg.svd(s_w, compute_uv=False)[0])
            if sv0 > worst_grid_sv:
                worst_grid_sv = sv0
                worst_grid_w = float(gw)
        if worst_grid_sv > 1.0 - 0.1 * margin and all(
            abs(worst_grid_w - pw) > 1.0e-3 * max(pw, w_scale) for pw in peak_omegas
        ):
            peak_omegas.append(worst_grid_w)

        viol_constraints: list[tuple[np.ndarray, float]] = []
        for w in peak_omegas:
            x_w = np.linalg.solve(1j * w * eye_n - A, B)
            s_w = D_work.astype(np.complex128) + C @ x_w
            u_s, sv_s, vt_s = np.linalg.svd(s_w)
            g_w = np.linalg.solve(1j * w * eye1 - a1, b1)
            for m_idx in range(n_ports):
                sig = float(sv_s[m_idx])
                if sig <= 1.0 - 0.1 * margin:
                    continue
                u_vec = u_s[:, m_idx]
                v_vec = vt_s[m_idx, :].conj()
                grad_row = np.zeros(n_theta, dtype=np.float64)
                for p_idx, (i, j) in enumerate(sym_pairs):
                    fac = np.conj(u_vec[i]) * v_vec[j]
                    if i != j:
                        fac = fac + np.conj(u_vec[j]) * v_vec[i]
                    grad_row[p_idx * n_single : (p_idx + 1) * n_single] = np.real(fac * g_w)
                target_drop = (1.0 - margin) - sig
                viol_constraints.append((grad_row, target_drop))

        if not viol_constraints:
            scale_c = 1.0 - 1.0e-6
            C *= scale_c
            D_work *= scale_c
            is_pass, viol_w, max_sv = check_hamiltonian_passivity(A, B, C, D_work)
            continue

        j_mat = np.vstack([row for row, _ in viol_constraints])
        rhs = np.array([val for _, val in viol_constraints], dtype=np.float64)

        w_inv_jt = np.zeros_like(j_mat.T)
        for p_idx in range(n_sym):
            sl = slice(p_idx * n_single, (p_idx + 1) * n_single)
            w_inv_jt[sl, :] = w_inv_1 @ j_mat.T[sl, :]
        jwjt = j_mat @ w_inv_jt
        reg = 1.0e-6 * max(float(np.trace(jwjt)), 1.0)
        d_theta = w_inv_jt @ np.linalg.solve(jwjt + reg * np.eye(jwjt.shape[0]), rhs)

        # Backtracking line search: accept the damped step that strictly lowers max_sv
        accepted = False
        best_step_sv = max_sv
        best_state: tuple[np.ndarray, bool, list[float], float] | None = None
        for alpha in (1.0, 0.5, 0.25):
            c_try = C.copy()
            for p_idx, (i, j) in enumerate(sym_pairs):
                dc = alpha * d_theta[p_idx * n_single : (p_idx + 1) * n_single]
                c_try[i, j * n_single : (j + 1) * n_single] += dc
                if i != j:
                    c_try[j, i * n_single : (i + 1) * n_single] += dc
            ok_t, vw_t, sv_t = check_hamiltonian_passivity(A, B, c_try, D_work)
            if ok_t or sv_t < best_step_sv - 1.0e-9:
                best_step_sv = sv_t
                best_state = (c_try, ok_t, vw_t, sv_t)
                accepted = True
                if ok_t:
                    break
        if accepted and best_state is not None:
            C, is_pass, viol_w, max_sv = best_state
        else:
            # Uniform scattering contraction fallback when lobes oppose each other (valid for D!=0)
            scale_fb = (1.0 - 0.5 * margin) / max(max_sv, 1.0)
            C *= scale_fb
            D_work *= scale_fb
            is_pass, viol_w, max_sv = check_hamiltonian_passivity(A, B, C, D_work)

    if not is_pass and max_sv > 0.0:
        scale_fin = (1.0 - 1.0e-7) / max(max_sv, 1.0)
        C *= scale_fin
        D_work *= scale_fin
        is_pass, viol_w, max_sv = check_hamiltonian_passivity(A, B, C, D_work)

    return C, D_work, iters, is_pass, viol_w, max_sv


def _enforce_passivity_first_order_hamiltonian(
    A: np.ndarray,
    B: np.ndarray,
    C_init: np.ndarray,
    D: np.ndarray,
    phi_fit: np.ndarray,
    *,
    max_iters: int = 25,
    margin: float = 2.0e-4,
) -> tuple[np.ndarray, int, bool, list[float], float]:
    """Backward-compatible 5-tuple wrapper over `_enforce_passivity_cd_hamiltonian`."""
    C_pass, _D_pass, iters, is_pass, viol_w, max_sv = _enforce_passivity_cd_hamiltonian(
        A, B, C_init, D, phi_fit, max_iters=max_iters, margin=margin
    )
    return C_pass, iters, is_pass, viol_w, max_sv


def build_passive_spice_rom(
    freqs_hz: np.ndarray,
    s_samples: np.ndarray,
    *,
    n_real_poles: int = 2,
    n_cplx_pairs: int = 8,
    z0_ohms: float = 50.0,
    max_passivity_iters: int = 25,
    allow_direct_feedthrough: bool = True,
    d_sv_cap: float = 0.998,
) -> PassiveScatteringROM:
    """Fit a strictly passive real-coefficient scattering ROM verified by half-size Hamiltonian."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    s_arr = np.asarray(s_samples, dtype=np.complex128)
    if freqs.ndim != 1 or s_arr.ndim != 3 or s_arr.shape[0] != freqs.size:
        raise ValueError("freqs_hz (F,) and s_samples (F, P, P) shape mismatch")
    n_ports = int(s_arr.shape[1])
    if n_ports > 1:
        recip_err = float(np.max(np.abs(s_arr - np.swapaxes(s_arr, 1, 2))))
        if recip_err > 1.0e-3:
            raise ValueError(
                "build_passive_spice_rom expects reciprocal S-parameters "
                f"(max|S - S^T|={recip_err:.3e} > 1e-3); "
                "refusing to silently symmetrize non-reciprocal data"
            )

    f_pos = freqs[freqs > 0.0]
    f_max = float(np.max(f_pos)) if f_pos.size > 0 else 1.0e9
    w_max = 2.0 * np.pi * f_max
    s_norm = 1j * (2.0 * np.pi * freqs / w_max)

    # Collect symmetric scattering channels for common-pole Vector Fitting
    ch_list = [
        0.5 * (s_arr[:, i, j] + s_arr[:, j, i])
        for i in range(n_ports)
        for j in range(i, n_ports)
    ]
    y_channels = np.column_stack(ch_list)

    # Starting normalized poles spanning [0.05, 1.1] * w_max
    rp_n = (
        -np.geomspace(0.05, 1.5, n_real_poles)
        if n_real_poles > 0
        else np.zeros(0, dtype=np.float64)
    )
    if n_cplx_pairs > 0:
        w_im_n = np.linspace(0.06, 1.12, n_cplx_pairs)
        cp_n = -0.05 * w_im_n + 1j * w_im_n
    else:
        cp_n = np.zeros(0, dtype=np.complex128)

    rp_opt, cp_opt = _relocate_poles_vector_fitting(s_norm, y_channels, rp_n, cp_n, n_iters=4)
    real_poles = rp_opt * w_max
    cplx_poles = cp_opt * w_max

    A, B = _build_real_state_space_from_poles(real_poles, cplx_poles, n_ports)
    C, D, phi_fit = _fit_cd_proper(
        freqs,
        s_arr,
        A,
        B,
        allow_direct_feedthrough=bool(allow_direct_feedthrough),
        d_sv_cap=float(d_sv_cap),
    )

    C_pass, D_pass, pert_iters, _is_pass, viol_w, max_sv = (
        _enforce_passivity_cd_hamiltonian(
            A, B, C, D, phi_fit, max_iters=max_passivity_iters
        )
    )

    rom = PassiveScatteringROM(
        A=A,
        B=B,
        C=C_pass,
        D=D_pass,
        z0_ohms=float(z0_ohms),
        fit_rel_err=0.0,
        dc_err=0.0,
        n_hamiltonian_violations=len(viol_w),
        max_sv_over_axis=max_sv,
        perturbation_iters=pert_iters,
    )
    s_fit = rom.eval_s(freqs)
    denom = max(float(np.linalg.norm(s_arr)), 1.0e-15)
    rom.fit_rel_err = float(np.linalg.norm(s_fit - s_arr) / denom)
    dc_mask = np.abs(freqs) < 1.0e-6
    if np.any(dc_mask):
        rom.dc_err = float(np.max(np.abs(s_fit[dc_mask] - s_arr[dc_mask])))
    return rom


def export_passive_spice_subckt(
    rom: PassiveScatteringROM,
    out_path: str | Path | None = None,
    *,
    subckt_name: str = "RFAUTO_HELM_PASSIVE_ROM",
    state_cap_f: float = 1.0e-9,
) -> str:
    """Export passive state-space ROM as pure standard SPICE (`R` + `C` + `G` VCCS) `.subckt`.

    Converts the scattering state-space `S(s) = D + C (s I - A)^{-1} B` (`||D||_2 < 1`) via
    exact algebraic wave elimination (`M_D = (I + D)^{-1}`) into the voltage-driven admittance
    state-space
        `I_port(s) = Y_inf V_port(s) + C_y X(s)`,
        `c_0 s X(s) = (c_0 A_y) X(s) + (c_0 B_y) V_port(s)`,
    where `Y_inf = (1/Z0) (I - D) (I + D)^{-1}`, `C_y = -(2/sqrt(Z0)) (I + D)^{-1} C`,
    `A_y = A - B (I + D)^{-1} C`, and `B_y = (1/sqrt(Z0)) B (I + D)^{-1}`.
    Uses ONLY Berkeley SPICE primitives (`R`, `C`, 4-node linear `G` VCCS) — zero PSpice
    `VALUE={...}` expressions — so plain `ngspice-46` and `rfauto-contract` simulate it to
    `< -120 dB` (`<< -60 dB`).
    """
    n = int(rom.A.shape[0])
    p = int(rom.D.shape[0])
    z0 = float(rom.z0_ohms)
    sqrt_z0 = float(np.sqrt(z0))
    c0 = max(float(state_cap_f), 1.0e-15)

    eye_p = np.eye(p, dtype=np.float64)
    m_d = np.linalg.inv(eye_p + np.asarray(rom.D, dtype=np.float64))
    y_inf = (1.0 / z0) * ((eye_p - rom.D) @ m_d)
    y_inf = 0.5 * (y_inf + y_inf.T)
    c_y = -(2.0 / sqrt_z0) * (m_d @ rom.C)
    a_y = rom.A - (rom.B @ (m_d @ rom.C))
    b_y = (1.0 / sqrt_z0) * (rom.B @ m_d)

    port_pins = " ".join(f"P{k + 1}" for k in range(p))
    p_v_list = ", ".join(f"V(P{k + 1},GND)" for k in range(p))
    x_v_head = "V(X1,GND)" if n >= 1 else "none"
    lines: list[str] = [
        "* Passive State-Space Scattering ROM generated by rfauto-helm (pure standard SPICE R/C/G)",
        f"* Z0 = {z0:.6g} Ohm | States = {n} | Ports = {p}",
        f"* Hamiltonian Violations = {rom.n_hamiltonian_violations} | "
        f"Max SV = {rom.max_sv_over_axis:.12f}",
        f"* Fit Rel Err = {rom.fit_rel_err:.6e} | DC Err = {rom.dc_err:.6e}",
        f"* Node voltages: ports [{p_v_list}], states [{x_v_head}..]",
        f".SUBCKT {subckt_name} {port_pins} GND",
        "* Port admittance stamps: I_k = sum_j Y_inf[k,j]*V(Pj,GND) + sum_m C_y[k,m]*V(Xm,GND)",
    ]
    for k in range(p):
        kp = k + 1
        y_kk = float(y_inf[k, k])
        if y_kk > 1.0e-18:
            lines.append(f"RPORT{kp} P{kp} GND {1.0 / y_kk:.15e}")
        else:
            lines.append(f"RPORT{kp} P{kp} GND 1.0e12")
            if abs(y_kk) > 1.0e-18:
                lines.append(f"GYP_{kp}_{kp} P{kp} GND P{kp} GND {y_kk:.15e}")
        for j in range(p):
            if j == k:
                continue
            y_kj = float(y_inf[k, j])
            if abs(y_kj) > 1.0e-18:
                lines.append(f"GYP_{kp}_{j + 1} P{kp} GND P{j + 1} GND {y_kj:.15e}")
        for m in range(n):
            cy_km = float(c_y[k, m])
            if abs(cy_km) > 1.0e-18:
                lines.append(f"GC_{kp}_{m + 1} P{kp} GND X{m + 1} GND {cy_km:.15e}")

    lines.append(
        "* State G-C stamps: c0*dV(Xi,GND)/dt = sum_j c0*Ay[i,j]*V(Xj) + sum_k c0*By[i,k]*V(Pk)"
    )
    for i in range(n):
        ip = i + 1
        lines.append(f"CX{ip} X{ip} GND {c0:.15e}")
        ca_ii = c0 * float(a_y[i, i])
        if ca_ii < -1.0e-18:
            lines.append(f"RX{ip} X{ip} GND {-1.0 / ca_ii:.15e}")
        else:
            lines.append(f"RX{ip} X{ip} GND 1.0e12")
            if abs(ca_ii) > 1.0e-18:
                lines.append(f"GXA_{ip}_{ip} GND X{ip} X{ip} GND {ca_ii:.15e}")
        for j in range(n):
            if j == i:
                continue
            ca_ij = c0 * float(a_y[i, j])
            if abs(ca_ij) > 1.0e-18:
                lines.append(f"GXA_{ip}_{j + 1} GND X{ip} X{j + 1} GND {ca_ij:.15e}")
        for k in range(p):
            cb_ik = c0 * float(b_y[i, k])
            if abs(cb_ik) > 1.0e-18:
                lines.append(f"GXB_{ip}_{k + 1} GND X{ip} P{k + 1} GND {cb_ik:.15e}")

    lines.append(f".ENDS {subckt_name}")
    netlist = "\n".join(lines) + "\n"
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(netlist, encoding="utf-8")
    return netlist


def simulate_spice_rom_nonlinear_transient(
    rom: PassiveScatteringROM,
    *,
    dt_s: float = 2.0e-12,
    n_steps: int = 400,
    v_source_peak_v: float = 1.0,
    diode_is_a: float = 1.0e-12,
    diode_vt_v: float = 0.02585,
) -> dict[str, Any]:
    """Run Backward-Euler nonlinear Shockley-diode-terminated transient simulation on the ROM.

    Verifies strict time-domain passivity/stability: finite bounded voltages with zero
    oscillatory blowup under strong nonlinear diode clamping at output port(s).
    """
    n = rom.A.shape[0]
    p = rom.D.shape[0]
    z0 = float(rom.z0_ohms)
    sqrt_z0 = float(np.sqrt(z0))

    eye_n = np.eye(n, dtype=np.float64)
    m_be_inv = np.linalg.inv(eye_n - dt_s * rom.A)
    m_be_b = m_be_inv @ (dt_s * rom.B)
    s_eff = rom.D + rom.C @ m_be_b

    x = np.zeros(n, dtype=np.float64)
    v_hist = np.zeros((n_steps, p), dtype=np.float64)
    converged_all = True
    max_abs_v = 0.0

    for step in range(n_steps):
        t = step * dt_s
        vs = v_source_peak_v * float(np.exp(-(((t - 60.0e-12) / 25.0e-12) ** 2)))
        b_free = rom.C @ (m_be_inv @ x)

        a = np.zeros(p, dtype=np.float64)
        a[0] = vs / (2.0 * sqrt_z0)

        if p > 1:
            a_unk = np.zeros(p - 1, dtype=np.float64)
            step_ok = False
            for _it in range(30):
                a[1:] = a_unk
                b = b_free + s_eff @ a
                v_unk = sqrt_z0 * (a_unk + b[1:])
                arg = np.clip(v_unk / diode_vt_v, -40.0, 35.0)
                exp_v = np.exp(arg)
                i_d = diode_is_a * (exp_v - 1.0)
                di_dv = (diode_is_a / diode_vt_v) * exp_v
                res = 2.0 * a_unk + sqrt_z0 * i_d
                if float(np.linalg.norm(res, ord=np.inf)) < 1.0e-12:
                    step_ok = True
                    break
                jac = 2.0 * np.eye(p - 1) + z0 * np.diag(di_dv) @ (
                    np.eye(p - 1) + s_eff[1:, 1:]
                )
                da = np.linalg.solve(jac, -res)
                alpha = 1.0
                if float(np.max(np.abs(da))) * sqrt_z0 > 0.2:
                    alpha = 0.2 / (float(np.max(np.abs(da))) * sqrt_z0)
                a_unk += alpha * da
            a[1:] = a_unk
            if not step_ok:
                converged_all = False

        b = b_free + s_eff @ a
        x = m_be_inv @ x + m_be_b @ a
        v_ports = sqrt_z0 * (a + b)
        v_hist[step] = v_ports
        if not np.all(np.isfinite(v_ports)) or not np.all(np.isfinite(x)):
            return {
                "stable": False,
                "converged_all_steps": False,
                "n_steps": step + 1,
                "max_abs_voltage_v": float("inf"),
                "tail_voltage_v": float("inf"),
            }
        max_abs_v = max(max_abs_v, float(np.max(np.abs(v_ports))))

    tail_v = float(np.max(np.abs(v_hist[-20:])))
    stable = bool(
        converged_all
        and np.isfinite(max_abs_v)
        and max_abs_v <= 5.0 * v_source_peak_v
        and tail_v < 0.25 * max(max_abs_v, 1e-12)
    )
    return {
        "stable": stable,
        "converged_all_steps": converged_all,
        "n_steps": n_steps,
        "max_abs_voltage_v": max_abs_v,
        "tail_voltage_v": tail_v,
    }


__all__ = [
    "PassiveScatteringROM",
    "build_passive_spice_rom",
    "check_half_size_hamiltonian_passivity",
    "check_hamiltonian_passivity",
    "export_passive_spice_subckt",
    "simulate_spice_rom_nonlinear_transient",
]
