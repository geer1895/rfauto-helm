"""Non-isothermal Twiss-Bosma thermal noise correlation & cascaded LNA NF + `d(NF)/dp`.

(`N17`, `rfauto-helm v2.6.0`).

Implements:
1. Exact isothermal Bosma relation: `C_s(f) = k_B T_0 (I - S S^H)` [W/Hz];
2. Exact non-isothermal regional Twiss-Bosma correlation in the real Krylov subspace:
   `C_s(f) = k_B * P_norm * sum_q T_q * Im(c_q(f)) * (X_hat^H A_hat_q X_hat)^T`
   (strictly Hermitian PSD up to roundoff; includes non-reciprocal guard via Iron Rule 1
   `check_complex_symmetry` — when non-reciprocal, caller must use transpose adjoint fields);
3. Exact cascaded passive-MN + active-stage LNA Noise Figure `NF(f)` [dB] and exact
   analytical derivative `d(NF_dB)/dp` via `ds_mn_dp`, `dcs_mn_dp`.

Zero `.vdot` calls anywhere. Zero silent passivity enforcement.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from rfauto_helm.solver.bilin import check_complex_symmetry

K_BOLTZMANN_J_PER_K: float = 1.380_649e-23
LN10: float = math.log(10.0)


def compute_twiss_bosma_noise_correlation(
    freqs_hz: np.ndarray | Sequence[float],
    s_matrices: np.ndarray,
    *,
    t0_k: float = 290.0,
    x_hat_batch: np.ndarray | None = None,
    a_hat_blocks: Sequence[np.ndarray] | None = None,
    coeff_fn: Callable[[float], Any] | None = None,
    non_port_mask: Sequence[bool] | None = None,
    block_temps_k: Sequence[float] | None = None,
    block_is_radiation: Sequence[bool] | None = None,
    power_norm_scale: float = 1.0,
    rad_temp_k: float = 290.0,
    symmetry_tol: float = 1e-12,
    y_hat_adj_batch: np.ndarray | None = None,
    require_passive: bool = False,
    passivity_rel_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compute Hermitian PSD port noise-wave correlation `C_s(f)` (`W/Hz`).

    When `x_hat_batch`, `a_hat_blocks`, `coeff_fn`, `non_port_mask`, and `block_temps_k` are
    supplied with non-uniform temperatures, evaluates the exact regional Twiss-Bosma integral:
    - Reciprocal (`A^T == A`):
        `C_s(f) = k_B * P_norm * sum_{q in non_port} T_q * Im(c_q(f)) * (X_hat^H A_hat_q X_hat)^T`
    - Non-reciprocal (`A^T != A`, requires explicit `y_hat_adj_batch` solving `A^T Y_adj = C`):
        `C_s(f) = k_B P_norm sum_q T_q Y_adj^T ((c_q A_q)^H - c_q A_q)/(2j) Y_adj^*`
    (with `T_q = rad_temp_k` for blocks flagged in `block_is_radiation`).

    Verifies exact isothermal Bosma match `k_B T_0 (I - S S^H)` when all `T_q == T_0`
    (including non-reciprocal networks where `S^T != S`). Zero `.vdot` calls.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    s_arr = np.asarray(s_matrices, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[0] != freqs.size or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError(
            f"Expected s_matrices shape ({freqs.size}, P, P), got {s_arr.shape}"
        )
    n_f, n_p, _ = s_arr.shape
    eye_p = np.eye(n_p, dtype=np.complex128)
    t0 = float(t0_k)
    if t0 < 0.0:
        raise ValueError(f"t0_k must be >= 0, got {t0_k}")

    # Isothermal Bosma baseline: k_B * T_0 * (I - S S^H)
    cs_iso = np.empty((n_f, n_p, n_p), dtype=np.complex128)
    for k in range(n_f):
        sk = s_arr[k]
        mat = K_BOLTZMANN_J_PER_K * t0 * (eye_p - sk @ sk.conj().T)
        cs_iso[k] = 0.5 * (mat + mat.conj().T)

    # Check if regional non-isothermal evaluation is requested
    have_regional = (
        x_hat_batch is not None
        and a_hat_blocks is not None
        and coeff_fn is not None
        and non_port_mask is not None
        and block_temps_k is not None
    )
    if not have_regional:
        min_eig = float(
            min(float(np.min(np.linalg.eigvalsh(cs_iso[k]))) for k in range(n_f))
        )
        scale_iso = max(K_BOLTZMANN_J_PER_K * t0, 1e-30)
        is_psd = bool(min_eig >= -float(passivity_rel_tol) * scale_iso)
        if require_passive and not is_psd:
            raise ValueError(
                f"Passive Bosma thermal noise matrix requires a passive network "
                f"(I - S S^H >= 0), but min_eig={min_eig:.3e} W/Hz "
                f"(normalized={min_eig / scale_iso:.3e} < -{passivity_rel_tol:.1e}). "
                "Active or non-passive S-parameters cannot be assigned isothermal Bosma noise."
            )
        return {
            "schema_version": "1.0",
            "mode": "bosma_passive_thermal_noise_matrix",
            "method": "bosma_passive_thermal_noise_matrix",
            "derived": True,
            "passive_thermal_only": True,
            "active_device_noise_included": False,
            "disclaimer": (
                "Isothermal passive thermal noise wave correlation k_B * T_0 * (I - S S^H) only; "
                "does not include active/nonlinear device noise figures."
            ),
            "freqs_hz": freqs.tolist(),
            "t0_k": t0,
            "n_ports": int(n_p),
            "cs_w_per_hz": cs_iso,
            "noise_temp_k_diag": np.real(
                np.diagonal(cs_iso, axis1=1, axis2=2) / K_BOLTZMANN_J_PER_K
            ).tolist(),
            "min_eig_w_per_hz": min_eig,
            "is_psd": is_psd,
            "isothermal_max_rel_err": 0.0,
            "non_reciprocal_detected": False,
        }

    assert x_hat_batch is not None
    assert a_hat_blocks is not None
    assert coeff_fn is not None
    assert non_port_mask is not None
    assert block_temps_k is not None

    xh_arr = np.asarray(x_hat_batch, dtype=np.complex128)
    blocks = list(a_hat_blocks)
    n_q = len(blocks)
    np_mask = [bool(x) for x in non_port_mask]
    temps = [float(t) for t in block_temps_k]
    rad_flags = (
        [bool(r) for r in block_is_radiation]
        if block_is_radiation is not None
        else [False] * n_q
    )

    # Iron Rule 1: check complex symmetry of projected blocks (flag non-reciprocal systems)
    non_recip = False
    for q in range(n_q):
        if np_mask[q] and blocks[q].size > 0:
            is_sym_q, _ = check_complex_symmetry(blocks[q], tol=symmetry_tol)
            if not is_sym_q:
                non_recip = True
                break

    if non_recip and y_hat_adj_batch is None:
        raise ValueError(
            "Non-reciprocal operator detected in Twiss-Bosma noise correlation (Iron Rule 1: "
            "A^T != A). Provide explicit transpose-adjoint noise excitation fields "
            "(`y_hat_adj_batch` solving `A^T Y_adj = C`) instead of the reciprocal "
            "X_hat^H A_hat_q X_hat identity."
        )

    yh_arr = (
        np.asarray(y_hat_adj_batch, dtype=np.complex128)
        if y_hat_adj_batch is not None
        else None
    )
    cs_reg = np.zeros((n_f, n_p, n_p), dtype=np.complex128)
    p_scale = float(power_norm_scale)
    for k in range(n_f):
        f_hz = float(freqs[k])
        f_eval = f_hz if f_hz > 0.0 else 1.0e-3
        c_raw = coeff_fn(f_eval)
        c_vec = c_raw[0] if isinstance(c_raw, tuple) else c_raw
        acc = np.zeros((n_p, n_p), dtype=np.complex128)
        if non_recip and yh_arr is not None:
            # Exact non-reciprocal Twiss-Bosma using explicit transposed adjoint A^T Y_adj = C:
            #   C_s = k_B * P_norm * sum_q T_q * Y_adj^T * ((c_q A_q)^H - (c_q A_q))/(2j) * Y_adj^*
            # (Equivalently Y^H M_loss Y where Y = Y_adj^* solves A^H Y = C^*; zero .vdot!)
            yk = yh_arr[k]
            yk_conj = yk.conj()
            for q in range(n_q):
                if not np_mask[q]:
                    continue
                cq = complex(c_vec[q])
                if cq == 0.0:
                    continue
                tq = float(rad_temp_k) if rad_flags[q] else temps[q]
                mq = cq * blocks[q]
                m_loss = (mq.conj().T - mq) / (2.0j)
                acc += tq * (yk.T @ (m_loss @ yk_conj))
        else:
            xk = xh_arr[k]
            for q in range(n_q):
                if not np_mask[q]:
                    continue
                im_c = float(np.imag(c_vec[q]))
                if im_c == 0.0:
                    continue
                tq = float(rad_temp_k) if rad_flags[q] else temps[q]
                # Reciprocal Twiss-Bosma contribution: T_q * Im(c_q) * (X_hat^H A_hat_q X_hat)^T
                aq = blocks[q]
                q_mat = xk.conj().T @ (aq @ xk)
                acc += (tq * im_c) * q_mat.T
        mat = K_BOLTZMANN_J_PER_K * p_scale * acc
        cs_reg[k] = 0.5 * (mat + mat.conj().T)

    # Measure match against isothermal Bosma when caller checks isothermal limit
    iso_ref_norm = max(float(np.linalg.norm(cs_iso)), K_BOLTZMANN_J_PER_K * max(t0, 1.0))
    iso_rel_err = float(np.linalg.norm(cs_reg - cs_iso) / iso_ref_norm)
    min_eig = float(min(float(np.min(np.linalg.eigvalsh(cs_reg[k]))) for k in range(n_f)))
    scale_tol = max(K_BOLTZMANN_J_PER_K * max(t0, max(temps, default=290.0)), 1e-30)

    return {
        "schema_version": "1.0",
        "mode": (
            "twiss_bosma_non_reciprocal" if non_recip else "twiss_bosma_non_isothermal"
        ),
        "freqs_hz": freqs.tolist(),
        "t0_k": t0,
        "rad_temp_k": float(rad_temp_k),
        "n_ports": int(n_p),
        "cs_w_per_hz": cs_reg,
        "noise_temp_k_diag": np.real(
            np.diagonal(cs_reg, axis1=1, axis2=2) / K_BOLTZMANN_J_PER_K
        ).tolist(),
        "min_eig_w_per_hz": min_eig,
        "is_psd": bool(min_eig >= -1e-9 * scale_tol),
        "isothermal_max_rel_err": iso_rel_err,
        "non_reciprocal_detected": bool(non_recip),
    }


def compute_cascaded_lna_noise_figure(
    freqs_hz: np.ndarray | Sequence[float],
    s_mn: np.ndarray,
    cs_mn_w_per_hz: np.ndarray,
    active_stage: Mapping[str, Any],
    *,
    ds_mn_dp: np.ndarray | None = None,
    dcs_mn_dp: np.ndarray | None = None,
    t0_k: float = 290.0,
) -> dict[str, Any]:
    """Compute cascaded passive 2-port MN + active-stage LNA Noise Figure `NF(f)` [dB]
    and exact analytical derivative `d(NF_dB)/dp`.

    `active_stage` mapping keys:
    - `nf_min_db` (or `f_min_linear`): minimum noise figure of the active device
    - `rn_ohm`: equivalent noise resistance [Ohm]
    - `gamma_opt`: complex optimum source reflection coefficient
    - `z0_ohm`: reference impedance (default `50.0` Ohm)
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    s_arr = np.asarray(s_mn, dtype=np.complex128)
    cs_arr = np.asarray(cs_mn_w_per_hz, dtype=np.complex128)
    n_f = int(freqs.size)
    if s_arr.shape != (n_f, 2, 2) or cs_arr.shape != (n_f, 2, 2):
        raise ValueError(
            f"Expected 2-port shapes ({n_f}, 2, 2), got s_mn={s_arr.shape}, cs={cs_arr.shape}"
        )

    z0 = float(active_stage.get("z0_ohm", 50.0))
    if "f_min_linear" in active_stage:
        f_min = float(active_stage["f_min_linear"])
    else:
        f_min = 10.0 ** (float(active_stage.get("nf_min_db", 0.8)) / 10.0)
    rn = float(active_stage.get("rn_ohm", 15.0))
    g_opt = complex(active_stage.get("gamma_opt", 0.25 + 0.1j))
    k_r = 4.0 * (rn / z0) / max(abs(1.0 + g_opt) ** 2, 1e-30)

    t0 = float(t0_k)
    kb_t0 = K_BOLTZMANN_J_PER_K * t0

    nf_lin = np.empty(n_f, dtype=np.float64)
    nf_db = np.empty(n_f, dtype=np.float64)
    mn_nf_db = np.empty(n_f, dtype=np.float64)
    stage_nf_db = np.empty(n_f, dtype=np.float64)
    ga_mn = np.empty(n_f, dtype=np.float64)
    dnf_db_dp: np.ndarray | None = np.empty(n_f, dtype=np.float64) if ds_mn_dp is not None else None

    for k in range(n_f):
        sk = s_arr[k]
        s21 = sk[1, 0]
        s22 = sk[1, 1]
        s21_sq = float(abs(s21) ** 2)
        s22_sq = float(abs(s22) ** 2)
        one_minus_s22 = max(1.0 - s22_sq, 1e-18)
        g_av = s21_sq / one_minus_s22
        ga_mn[k] = g_av

        # Matching-network noise factor from C_s[1,1] / (k_B T_0 |S_21|^2)
        c22 = float(np.real(cs_arr[k, 1, 1]))
        f_mn = 1.0 + max(c22, 0.0) / max(kb_t0 * s21_sq, 1e-30)
        mn_nf_db[k] = 10.0 * math.log10(max(f_mn, 1e-30))

        # Active stage noise factor presented with source reflection Gamma_s = S_22
        dg = s22 - g_opt
        dg_sq = float(dg.real * dg.real + dg.imag * dg.imag)
        f_stage = f_min + k_r * (dg_sq / one_minus_s22)
        stage_nf_db[k] = 10.0 * math.log10(max(f_stage, 1e-30))

        # Friis cascade: F_tot = F_mn + (F_stage - 1) / G_av_mn
        f_tot = f_mn + (f_stage - 1.0) / max(g_av, 1e-30)
        nf_lin[k] = f_tot
        nf_db[k] = 10.0 * math.log10(max(f_tot, 1e-30))

        if dnf_db_dp is not None and ds_mn_dp is not None:
            ds = np.asarray(ds_mn_dp[k], dtype=np.complex128)
            ds21 = ds[1, 0]
            ds22 = ds[1, 1]
            dc22 = float(np.real(dcs_mn_dp[k, 1, 1])) if dcs_mn_dp is not None else 0.0

            d_s21_sq = 2.0 * float(s21.real * ds21.real + s21.imag * ds21.imag)
            d_s22_sq = 2.0 * float(s22.real * ds22.real + s22.imag * ds22.imag)
            d_denom = -d_s22_sq

            df_mn = (dc22 * s21_sq - max(c22, 0.0) * d_s21_sq) / max(kb_t0 * s21_sq * s21_sq, 1e-60)
            d_dg_sq = 2.0 * float(dg.real * ds22.real + dg.imag * ds22.imag)
            df_stage = k_r * (d_dg_sq * one_minus_s22 - dg_sq * d_denom) / (
                one_minus_s22 * one_minus_s22
            )
            d_inv_gav = (d_denom * s21_sq - one_minus_s22 * d_s21_sq) / max(s21_sq * s21_sq, 1e-60)
            df_tot = df_mn + df_stage / max(g_av, 1e-30) + (f_stage - 1.0) * d_inv_gav
            dnf_db_dp[k] = (10.0 / LN10) * (df_tot / max(f_tot, 1e-30))

    return {
        "schema_version": "1.0",
        "freqs_hz": freqs.tolist(),
        "t0_k": t0,
        "nf_linear": nf_lin.tolist(),
        "nf_db": nf_db.tolist(),
        "mn_nf_db": mn_nf_db.tolist(),
        "stage_nf_db": stage_nf_db.tolist(),
        "mn_available_gain": ga_mn.tolist(),
        "d_nf_db_dp": dnf_db_dp.tolist() if dnf_db_dp is not None else None,
        "nf_min_db": float(10.0 * math.log10(max(f_min, 1e-30))),
    }


__all__ = [
    "K_BOLTZMANN_J_PER_K",
    "compute_cascaded_lna_noise_figure",
    "compute_twiss_bosma_noise_correlation",
]
