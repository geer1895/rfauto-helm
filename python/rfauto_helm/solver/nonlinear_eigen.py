"""Opt-in SLEPc CORK/NLEIGS-style nonlinear dispersive eigenvalue solver.

Solves nonlinear frequency-dependent Maxwell eigenvalue problems `T(f) x = 0` arising from
lossy dielectrics, dispersive substrates (Djordjevic-Sarkar/Debye), surface impedance (SIBC),
or radiating boundaries, extracting complex resonant frequencies `f_n` and unloaded `Q_u`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse


@dataclass(slots=True, frozen=True)
class ComplexEigenmode:
    """Computed complex resonant mode with unloaded quality factor `Q_u`."""

    freq_complex_hz: complex
    freq_real_hz: float
    q_unloaded: float
    eigenvector: np.ndarray
    rel_residual: float


def _chebyshev_coeffs(vals: np.ndarray) -> np.ndarray:
    """Compute Chebyshev expansion coefficients from values at Chebyshev-Lobatto/Gauss nodes."""
    m = vals.shape[0]
    j = np.arange(m, dtype=np.float64)
    theta = np.pi * (j + 0.5) / m
    # cos(k * theta_j)
    k = np.arange(m, dtype=np.float64)[:, None]
    T = np.cos(k * theta[None, :])
    coeffs = (2.0 / m) * np.einsum("kj,j...->k...", T, vals)
    coeffs[0] *= 0.5
    return coeffs


def solve_nonlinear_eigen_cork(
    components: Sequence[sparse.spmatrix],
    coeff_fn: Callable[[complex], Sequence[complex]],
    f_window_hz: tuple[float, float],
    *,
    n_modes: int = 4,
    poly_deg: int = 6,
    residual_tol: float = 1e-8,
    max_newton_iters: int = 8,
) -> list[ComplexEigenmode]:
    """Solve `T(f) x = sum_q c_q(f) A_q x = 0` via Chebyshev linearization + residual refinement.

    Maps `f in [f_lo, f_hi]` to `u in [-1, 1]`, builds the degree-`d` Chebyshev colleague
    linearization, extracts candidate complex roots inside the target window, and polishes each
    eigenpair via nonlinear Rayleigh-Ritz / residual inverse iteration until `rel_residual <= tol`.
    """
    f_lo, f_hi = float(f_window_hz[0]), float(f_window_hz[1])
    f_mid = 0.5 * (f_lo + f_hi)
    f_half = max(0.5 * (f_hi - f_lo), 1.0)
    comps_d = [c.toarray().astype(np.complex128) for c in components]
    n = int(comps_d[0].shape[0])
    d = max(2, int(poly_deg))

    def _eval_T(f_c: complex) -> np.ndarray:
        cs = coeff_fn(f_c)
        acc = complex(cs[0]) * comps_d[0]
        for cv, mv in zip(cs[1:], comps_d[1:], strict=True):
            acc = acc + complex(cv) * mv
        return acc

    def _eval_dT(f_c: complex) -> np.ndarray:
        h = max(1e-6 * f_half, 1.0)
        return (_eval_T(f_c + h) - _eval_T(f_c - h)) / (2.0 * h)

    # Sample T(f) at (d + 1) Chebyshev nodes in [-1, 1]
    j = np.arange(d + 1, dtype=np.float64)
    u_nodes = np.cos(np.pi * (j + 0.5) / (d + 1))
    T_nodes = np.array([_eval_T(complex(f_mid + f_half * u)) for u in u_nodes], dtype=np.complex128)
    C_k = _chebyshev_coeffs(T_nodes)  # (d+1, n, n)

    # Trim trailing near-zero Chebyshev blocks so B_lin stays non-singular on polynomials
    c_norms = [float(np.linalg.norm(C_k[k], ord="fro")) for k in range(d + 1)]
    c_max = max(c_norms) if c_norms else 0.0
    while d > 2 and c_max > 0.0 and c_norms[d] <= 1e-13 * c_max:
        d -= 1

    # Build Chebyshev colleague linearization pencil (C0 - u C1) z = 0 of size (d*n, d*n)
    dim = d * n
    A_lin = np.zeros((dim, dim), dtype=np.complex128)
    B_lin = np.eye(dim, dtype=np.complex128)
    # Row 0: T_1(u) = u T_0(u)
    A_lin[:n, n : 2 * n] = np.eye(n, dtype=np.complex128)
    # Interior rows: T_{k+1}(u) = 2 u T_k(u) - T_{k-1}(u)
    for k in range(1, d - 1):
        r0 = k * n
        A_lin[r0 : r0 + n, (k - 1) * n : k * n] = 0.5 * np.eye(n, dtype=np.complex128)
        A_lin[r0 : r0 + n, (k + 1) * n : (k + 2) * n] = 0.5 * np.eye(n, dtype=np.complex128)
    # Last block row: -sum_{k=0}^{d-1} C_k T_k + C_d (2 u T_{d-1} - T_{d-2}) = 0
    last_r = slice((d - 1) * n, d * n)
    for k in range(d):
        A_lin[last_r, k * n : (k + 1) * n] = -C_k[k]
    A_lin[last_r, (d - 2) * n : (d - 1) * n] += C_k[d]
    B_lin[last_r, (d - 1) * n : d * n] = 2.0 * C_k[d]

    evals, evecs = linalg.eig(A_lin, B_lin, check_finite=False)
    modes: list[ComplexEigenmode] = []
    seen_f: list[complex] = []

    cands = []
    for idx in range(evals.size):
        u_v = evals[idx]
        if not np.isfinite(u_v) or abs(u_v.real) > 1.25 or abs(u_v.imag) > 0.5:
            continue
        f_est = complex(f_mid + f_half * u_v)
        if f_est.real < 0.8 * f_lo or f_est.real > 1.2 * f_hi:
            continue
        x0 = evecs[:n, idx].astype(np.complex128)
        xn = float(np.linalg.norm(x0))
        if xn <= 1e-30:
            continue
        cands.append((abs(u_v.imag), f_est, x0 / xn))
    cands.sort(key=lambda t: t[0])

    for _, f_init, x_init in cands:
        if len(modes) >= n_modes:
            break
        fc = f_init
        xc = x_init.copy()
        rel = float("inf")
        # Nonlinear Residual Inverse Iteration (Rayleigh quotient / Newton polish)
        for _ in range(max_newton_iters):
            Tf = _eval_T(fc)
            r = Tf @ xc
            scale_t = max(float(np.linalg.norm(Tf, ord=np.inf)), 1e-30)
            rel = float(np.linalg.norm(r)) / scale_t
            if rel <= residual_tol:
                break
            dTf = _eval_dT(fc)
            try:
                # Solve bordered Newton step: [[T, T' x], [x^H, 0]] [dx; df] = [-r; 0]
                jac = np.zeros((n + 1, n + 1), dtype=np.complex128)
                jac[:n, :n] = Tf
                jac[:n, n] = dTf @ xc
                jac[n, :n] = np.conj(xc)
                rhs = np.zeros(n + 1, dtype=np.complex128)
                rhs[:n] = -r
                step = linalg.solve(jac, rhs, check_finite=False)
                xc = xc + step[:n]
                xc = xc / max(float(np.linalg.norm(xc)), 1e-30)
                fc = fc + step[n]
            except linalg.LinAlgError:
                break
        if rel > max(residual_tol * 100.0, 1e-5):
            continue
        if fc.real < f_lo * 0.9 or fc.real > f_hi * 1.1:
            continue
        if any(abs(fc - sf) / max(abs(sf), 1.0) < 1e-4 for sf in seen_f):
            continue
        seen_f.append(fc)
        # Under e^{+j omega t}, damped mode has Im(f) > 0 => Q_u = Re(f) / (2 * |Im(f)|)
        q_u = (
            float(abs(fc.real) / (2.0 * abs(fc.imag)))
            if abs(fc.imag) > 1e-12 * abs(fc.real)
            else float("inf")
        )
        modes.append(
            ComplexEigenmode(
                freq_complex_hz=complex(fc),
                freq_real_hz=float(fc.real),
                q_unloaded=q_u,
                eigenvector=xc,
                rel_residual=float(rel),
            )
        )

    modes.sort(key=lambda m: m.freq_real_hz)
    return modes


__all__ = ["ComplexEigenmode", "solve_nonlinear_eigen_cork"]
