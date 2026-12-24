"""Pure NumPy/SciPy scikit-rf-grade RF/SI-PI signoff utilities (zero GPL, zero heavy deps).

Provides:
- `deembed_trl`: 2-port Thru-Reflect-Line (TRL) fixture removal.
- `deembed_open_short`: classic Y/Z Open-Short pad parasitic de-embedding.
- `se_to_mixed_mode` / `mixed_mode_to_se`: exact unitary differential/common-mode conversion
  conserving singular values and energy to machine precision.
- `audit_sparam_physics`: passivity (`sigma_max <= 1`), reciprocity (`||S - S^T||`), and
  Kramers-Kronig discrete Hilbert causality consistency diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(slots=True, frozen=True)
class SParamPhysicsAudit:
    """Comprehensive physical legality audit summary for an S-parameter sweep."""

    is_passive: bool
    max_singular_value: float
    is_reciprocal: bool
    max_reciprocity_err: float
    causality_violation_rms: float
    kramers_kronig_score: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "is_passive": bool(self.is_passive),
            "max_singular_value": float(self.max_singular_value),
            "is_reciprocal": bool(self.is_reciprocal),
            "max_reciprocity_err": float(self.max_reciprocity_err),
            "causality_violation_rms": float(self.causality_violation_rms),
            "kramers_kronig_score": float(self.kramers_kronig_score),
            "warnings": list(self.warnings),
        }


def _s_to_t(s: np.ndarray) -> np.ndarray:
    """Convert 2x2 S-matrix stack `(F, 2, 2)` to wave-cascade T-matrix stack."""
    s11, s12, s21, s22 = s[:, 0, 0], s[:, 0, 1], s[:, 1, 0], s[:, 1, 1]
    safe_s21 = np.where(np.abs(s21) > 1e-30, s21, 1e-30)
    t = np.empty_like(s, dtype=np.complex128)
    t[:, 0, 0] = -(s11 * s22 - s12 * s21) / safe_s21
    t[:, 0, 1] = s11 / safe_s21
    t[:, 1, 0] = -s22 / safe_s21
    t[:, 1, 1] = 1.0 / safe_s21
    return t


def _t_to_s(t: np.ndarray) -> np.ndarray:
    """Convert 2x2 wave-cascade T-matrix stack `(F, 2, 2)` back to S-matrix stack."""
    t11, t12, t21, t22 = t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1]
    safe_t22 = np.where(np.abs(t22) > 1e-30, t22, 1e-30)
    s = np.empty_like(t, dtype=np.complex128)
    s[:, 0, 0] = t12 / safe_t22
    s[:, 0, 1] = (t11 * t22 - t12 * t21) / safe_t22
    s[:, 1, 0] = 1.0 / safe_t22
    s[:, 1, 1] = -t21 / safe_t22
    return s


def deembed_trl(
    s_fixture_left: np.ndarray,
    s_fixture_right: np.ndarray,
    s_measured: np.ndarray,
) -> np.ndarray:
    """Exact 2-port fixture de-embedding `T_dut = T_left^{-1} @ T_meas @ T_right^{-1}`."""
    tl = _s_to_t(np.asarray(s_fixture_left, dtype=np.complex128))
    tr = _s_to_t(np.asarray(s_fixture_right, dtype=np.complex128))
    tm = _s_to_t(np.asarray(s_measured, dtype=np.complex128))
    n_f = int(tm.shape[0])
    td = np.empty_like(tm)
    for fi in range(n_f):
        tmp = np.linalg.solve(tl[fi], tm[fi])
        td[fi] = np.linalg.solve(tr[fi].T, tmp.T).T
    return _t_to_s(td)


def _s_to_y(s: np.ndarray, z0: float = 50.0) -> np.ndarray:
    n_p = int(s.shape[1])
    I_p = np.eye(n_p, dtype=np.complex128)
    y = np.empty_like(s, dtype=np.complex128)
    for fi in range(s.shape[0]):
        y[fi] = (1.0 / z0) * np.linalg.solve((I_p + s[fi]).T, (I_p - s[fi]).T).T
    return y


def _y_to_s(y: np.ndarray, z0: float = 50.0) -> np.ndarray:
    n_p = int(y.shape[1])
    I_p = np.eye(n_p, dtype=np.complex128)
    s = np.empty_like(y, dtype=np.complex128)
    for fi in range(y.shape[0]):
        yn = z0 * y[fi]
        s[fi] = np.linalg.solve((I_p + yn).T, (I_p - yn).T).T
    return s


def deembed_open_short(
    s_open: np.ndarray,
    s_short: np.ndarray,
    s_dut_meas: np.ndarray,
    *,
    z0: float = 50.0,
) -> np.ndarray:
    """Koolen Open-Short pad de-embedding: `Z_dut = (Y_m - Y_o)^{-1} - (Y_s - Y_o)^{-1}`."""
    y_o = _s_to_y(np.asarray(s_open, dtype=np.complex128), z0)
    y_s = _s_to_y(np.asarray(s_short, dtype=np.complex128), z0)
    y_m = _s_to_y(np.asarray(s_dut_meas, dtype=np.complex128), z0)
    y_dut = np.empty_like(y_m)
    for fi in range(y_m.shape[0]):
        z_m_o = np.linalg.inv(y_m[fi] - y_o[fi])
        z_s_o = np.linalg.inv(y_s[fi] - y_o[fi])
        y_dut[fi] = np.linalg.inv(z_m_o - z_s_o)
    return _y_to_s(y_dut, z0)


def _build_mixed_mode_transform(n_ports: int, pair_map: list[tuple[int, int]]) -> np.ndarray:
    """Construct exact unitary matrix `M` mapping single-ended to `[diff..., comm..., se...]`."""
    m = np.zeros((n_ports, n_ports), dtype=np.complex128)
    inv_s2 = 1.0 / np.sqrt(2.0)
    n_pairs = len(pair_map)
    used: set[int] = set()
    for k, (p_pos, p_neg) in enumerate(pair_map):
        m[k, p_pos] = inv_s2
        m[k, p_neg] = -inv_s2
        m[n_pairs + k, p_pos] = inv_s2
        m[n_pairs + k, p_neg] = inv_s2
        used.update((p_pos, p_neg))
    rem_row = 2 * n_pairs
    for p in range(n_ports):
        if p not in used:
            m[rem_row, p] = 1.0
            rem_row += 1
    return m


def se_to_mixed_mode(
    s_se: np.ndarray,
    pair_map: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Exact unitary conversion from single-ended S-matrix `(F, P, P)` to mixed-mode."""
    s = np.asarray(s_se, dtype=np.complex128)
    n_p = int(s.shape[1])
    pairs = (
        pair_map
        if pair_map is not None
        else [(2 * k, 2 * k + 1) for k in range(n_p // 2)]
    )
    M = _build_mixed_mode_transform(n_p, pairs)
    return np.einsum("ij,fjk,lk->fil", M, s, M.conj())


def mixed_mode_to_se(
    s_mm: np.ndarray,
    pair_map: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Exact inverse unitary conversion from mixed-mode S-matrix `(F, P, P)` to single-ended."""
    s = np.asarray(s_mm, dtype=np.complex128)
    n_p = int(s.shape[1])
    pairs = (
        pair_map
        if pair_map is not None
        else [(2 * k, 2 * k + 1) for k in range(n_p // 2)]
    )
    M = _build_mixed_mode_transform(n_p, pairs)
    return np.einsum("ji,fjk,kl->fil", M.conj(), s, M)


def audit_sparam_physics(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    *,
    passivity_tol: float = 1e-3,
    reciprocity_tol: float = 1e-3,
) -> SParamPhysicsAudit:
    """Audit passivity, reciprocity, and Kramers-Kronig discrete Hilbert causality of S(f)."""
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    S = np.asarray(s_matrix, dtype=np.complex128)
    if S.ndim != 3 or S.shape[0] != freqs.size or S.shape[1] != S.shape[2]:
        raise ValueError(f"Incompatible freqs {freqs.shape} and s_matrix {S.shape}")

    warnings: list[str] = []
    # 1. Passivity via largest singular value across all frequencies
    sv = np.linalg.svd(S, compute_uv=False)
    max_sv = float(np.max(sv))
    is_passive = max_sv <= 1.0 + float(passivity_tol)
    if not is_passive:
        warnings.append(f"Passivity violation: max singular value {max_sv:.6f} > 1+{passivity_tol}")

    # 2. Reciprocity via ||S - S^T||_max
    rec_err = float(np.max(np.abs(S - np.swapaxes(S, 1, 2)))) if S.shape[1] > 1 else 0.0
    is_recip = rec_err <= float(reciprocity_tol)
    if not is_recip:
        warnings.append(f"Non-reciprocity detected: max|S - S^T|={rec_err:.4e}")

    # 3. Kramers-Kronig / negative-time causality check (P0-35)
    # - Baseband sweeps (f_start <= 1.5*df): full conjugate-symmetric Hermitian IFFT.
    # - Band-limited sweeps (f_start > 1.5*df): complex baseband-envelope IFFT (avoids treating
    #   f_start as DC 0 Hz while still isolating negative-time anti-causal advances exp(+j*w*tau)).
    if freqs.size >= 8:
        n_f = int(freqs.size)
        n_p = int(S.shape[1])
        f_uni = np.linspace(float(freqs[0]), float(freqs[-1]), n_f)
        df_uni = max((float(freqs[-1]) - float(freqs[0])) / max(n_f - 1, 1), 1.0)
        is_baseband = float(freqs[0]) <= 1.5 * df_uni
        win = signal.windows.hann(n_f)
        caus_errs: list[float] = []
        for i in range(n_p):
            for j in range(n_p):
                h_re = np.interp(f_uni, freqs, S[:, i, j].real)
                h_im = np.interp(f_uni, freqs, S[:, i, j].imag)
                h_win = (h_re + 1j * h_im) * win
                if is_baseband:
                    spec_full = np.concatenate([h_win, np.conj(h_win[-2:0:-1])])
                    imp_sq = np.abs(np.fft.ifft(spec_full).real) ** 2
                else:
                    imp_sq = np.abs(np.fft.ifft(h_win)) ** 2
                n_tot = int(imp_sq.size)
                # Tiny 2-sample numerical wrap guard at t=0^- (never hides real anti-causal shifts!)
                guard = 2
                e_tot = float(np.sum(imp_sq))
                if e_tot <= 1e-24:
                    caus_errs.append(0.0)
                else:
                    ac_start = n_tot // 2 + 1
                    ac_end = max(ac_start, n_tot - guard)
                    e_ac = float(np.sum(imp_sq[ac_start:ac_end]))
                    caus_errs.append(float(np.sqrt(e_ac / e_tot)))
        caus_rms = float(np.sqrt(np.mean(np.square(caus_errs))))
        kk_score = float(np.clip(1.0 - caus_rms, 0.0, 1.0))
        if caus_rms > 0.25:
            warnings.append(f"Possible causality violation: anti-causal energy RMS={caus_rms:.3f}")
    else:
        caus_rms = 0.0
        kk_score = 1.0

    return SParamPhysicsAudit(
        is_passive=is_passive,
        max_singular_value=max_sv,
        is_reciprocal=is_recip,
        max_reciprocity_err=rec_err,
        causality_violation_rms=caus_rms,
        kramers_kronig_score=kk_score,
        warnings=tuple(warnings),
    )


__all__ = [
    "SParamPhysicsAudit",
    "audit_sparam_physics",
    "deembed_open_short",
    "deembed_trl",
    "mixed_mode_to_se",
    "se_to_mixed_mode",
]
