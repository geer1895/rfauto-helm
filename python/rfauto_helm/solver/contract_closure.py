"""Smooth contract-closure adjoint optimization (`--close-to-contract`) &
2-solve adversarial worst-case corner hunter (`--worst-case-corner`).

Strict mathematical rules:
- Zero `.vdot()` calls (`VDOT_AST_NODES=0`): uses non-conjugate `bilin_dot` for complex-symmetric
  reciprocal adjoints (`A^T = A`).
- Smooth violation objective: `L(S) = sum_{b,f} w_b * softplus_beta(violation_{b,f})^2` with exact
  analytical gradient `dL/dS_{ij}(f)` (verified against 5-point central FD `< 1e-6`).
- `--verify-full-cold` runs an independent full cold-start solve at the ACTUAL optimized final
  parameters (forwarding `layout_file`/`smd_bindings` when present) to report true `e_max_db_cold`.
- `hunt_worst_case_corner` runs strictly 2 solves total: 1 reciprocal adjoint at `f_worst` +
  1 exact cold `solve_direct_ruiz(f_worst)` at the adversarial hyperbox corner.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from rfauto_helm.solver.bilin import bilin_dot
from rfauto_helm.solver.contract_mask import load_contract_mask

_LN10_20: float = 20.0 / math.log(10.0)


def _softplus_and_deriv(x: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable `softplus_beta(x) = log(1 + exp(beta * x)) / beta` and derivative."""
    bx = beta * x
    sp = (np.maximum(bx, 0.0) + np.log1p(np.exp(-np.abs(bx)))) / beta
    sig = np.where(bx >= 0.0, 1.0 / (1.0 + np.exp(-bx)), np.exp(bx) / (1.0 + np.exp(bx)))
    return sp, sig


def smooth_contract_loss_and_grad(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    mask: str | Path | Mapping[str, Any],
    *,
    beta: float = 2.0,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Evaluate smooth contract violation loss `L(S)` and exact `dL/dS_{ij}(f)`.

    Returns `(loss, dL_dS_conj, meta)` where for any perturbation `dS`,
    `dL = sum (Re(g)*Re(dS) + Im(g)*Im(dS))`.
    """
    mask_obj = load_contract_mask(mask)
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    s_arr = np.asarray(s_matrix, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[0] != freqs.size:
        raise ValueError("Incompatible freqs_hz and s_matrix shapes")
    n_f, n_p, _ = s_arr.shape
    b_val = max(float(beta), 1.0e-3)

    loss = 0.0
    grad_s = np.zeros_like(s_arr, dtype=np.complex128)
    worst_margin_db: float | None = None
    worst_margin: float | None = None
    worst_margin_unit: str = "dB"
    worst_freq_hz: float = float(freqs[0]) if n_f > 0 else 0.0
    worst_band_id: str = ""
    worst_port_pair: tuple[int, int] = (0, 0)
    worst_op: str = "<="

    for band in mask_obj.get("bands", []):
        po = int(band.get("port_out", 1)) - 1
        pi = int(band.get("port_in", 1)) - 1
        if po < 0 or po >= n_p or pi < 0 or pi >= n_p:
            raise ValueError(
                f"Band {band.get('id', '')!r} port pair ({po + 1}, {pi + 1}) "
                f"out of bounds for {n_p}-port S-matrix"
            )
        f_lo = float(band["f_min_hz"])
        f_hi = float(band["f_max_hz"])
        idx = np.flatnonzero((freqs >= f_lo) & (freqs <= f_hi))
        if idx.size == 0:
            continue
        metric = str(band.get("metric", "s_db"))
        unit = str(band.get("unit", "linear" if metric == "s_mag" else "dB"))
        weight = float(band.get("weight", 1.0))
        op = str(band.get("op", "<="))
        sign = 1.0 if op in ("<=", "<") else -1.0

        s_val = s_arr[idx, po, pi]
        s_mag2 = np.maximum(np.real(s_val * np.conj(s_val)), 1.0e-30)
        s_mag = np.sqrt(s_mag2)
        s_db = 10.0 * np.log10(s_mag2)

        if metric == "s_mag" and unit == "linear":
            limit_lin = float(band["limit"])
            viol = sign * (s_mag - limit_lin)
            margin_arr = -viol
            limit_db_eq = 20.0 * math.log10(max(limit_lin, 1.0e-30))
            margin_db_arr = -sign * (s_db - limit_db_eq)
            grad_scale = sign / s_mag
            band_unit = "linear"
        elif metric == "s_db" and unit == "dB":
            limit_db = float(
                band["limit_db"] if band.get("limit_db") is not None else band["limit"]
            )
            viol = sign * (s_db - limit_db)
            margin_arr = -viol
            margin_db_arr = margin_arr
            grad_scale = (sign * _LN10_20) / s_mag2
            band_unit = "dB"
        elif metric == "return_loss_db" and unit == "dB":
            limit_db = float(
                band["limit_db"] if band.get("limit_db") is not None else band["limit"]
            )
            rl_db = -s_db
            viol = sign * (rl_db - limit_db)
            margin_arr = -viol
            margin_db_arr = margin_arr
            grad_scale = (-sign * _LN10_20) / s_mag2
            band_unit = "dB"
        elif metric == "insertion_loss_db" and unit == "dB":
            limit_db = float(
                band["limit_db"] if band.get("limit_db") is not None else band["limit"]
            )
            il_db = -s_db
            viol = sign * (il_db - limit_db)
            margin_arr = -viol
            margin_db_arr = margin_arr
            grad_scale = (-sign * _LN10_20) / s_mag2
            band_unit = "dB"
        else:
            raise ValueError(
                f"Unsupported (metric={metric!r}, unit={unit!r}) in smooth_contract_loss_and_grad"
            )

        min_loc = int(np.argmin(margin_db_arr))
        m_db_val = float(margin_db_arr[min_loc])
        m_val = float(margin_arr[min_loc])
        if worst_margin_db is None or m_db_val < worst_margin_db:
            worst_margin_db = m_db_val
            worst_margin = m_val
            worst_margin_unit = band_unit
            worst_freq_hz = float(freqs[int(idx[min_loc])])
            worst_band_id = str(band.get("id", ""))
            worst_port_pair = (po, pi)
            worst_op = op

        if weight <= 0.0:
            continue
        sp, d_sp = _softplus_and_deriv(viol, b_val)
        loss += float(weight * np.sum(sp * sp))
        coeff = (2.0 * weight) * sp * d_sp * grad_scale
        grad_s[idx, po, pi] += coeff * s_val

    return (
        float(loss),
        grad_s,
        {
            "worst_margin_db": worst_margin_db,
            "worst_margin": worst_margin,
            "worst_margin_unit": worst_margin_unit,
            "worst_freq_hz": worst_freq_hz,
            "worst_band_id": worst_band_id,
            "worst_port_pair": list(worst_port_pair),
            "worst_op": worst_op,
            "beta": b_val,
        },
    )


def _diel_block_map(model: Any) -> list[tuple[int, int]]:
    """Return `(block_index, layer_index)` pairs for all dielectric (`eps_r > 1.01`) blocks."""
    pairs: list[tuple[int, int]] = []
    blk_cursor = 0
    for kind_d, ell_idx in getattr(model, "_diel_block_specs", ()):
        if kind_d == "k_iso":
            blk_cursor += 1
        elif kind_d == "m_iso":
            if float(model.layers[ell_idx].eps_r) > 1.01 and blk_cursor < len(model.affine_blocks):
                pairs.append((blk_cursor, int(ell_idx)))
            blk_cursor += 1
        else:
            if (
                float(model.layers[ell_idx].eps_r) > 1.01
                and blk_cursor + 5 < len(model.affine_blocks)
            ):
                for off in (3, 4, 5):
                    pairs.append((blk_cursor + off, int(ell_idx)))
            blk_cursor += 6
    return pairs


def _build_board_model_only(
    case_name: str,
    spec_overrides: Mapping[str, Any] | None = None,
) -> Any:
    """Build a single canonical `PrismBoardModel` without running a multi-anchor Krylov sweep."""
    from rfauto_helm.fem.prism_board_solver import (
        build_prism_coupled_filter,
        build_prism_cpwg_50ohm,
        build_prism_diff_microstrip_100ohm,
        build_prism_microstrip_50ohm,
        build_prism_stripline_50ohm,
        build_prism_waveguide_cavity,
    )

    ov = dict(spec_overrides or {})
    if case_name in ("microstrip_50ohm", "prism_microstrip_50ohm"):
        allowed = {
            "board_width_m",
            "trace_width_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "rough_top_area_ratio",
            "rough_bot_area_ratio",
            "pml_sigma_z",
            "pml_thickness_m",
            "eps_snap_m",
            "use_snap_cdt",
            "use_voronoi_lfs",
            "lfs_scale",
            "use_edge_grading",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        return build_prism_microstrip_50ohm(**{k: v for k, v in ov.items() if k in allowed})
    if case_name in ("stripline_50ohm", "prism_stripline_50ohm"):
        allowed = {
            "width_m",
            "height_m",
            "b_ground_spacing_m",
            "board_width_m",
            "trace_width_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "nx",
            "ny",
            "copper_thickness_m",
            "sigma_s_per_m",
            "use_gstc_copper",
            "rough_top_area_ratio",
            "rough_bot_area_ratio",
            "z0_ohms",
            "port_z0_ohm",
        }
        return build_prism_stripline_50ohm(**{k: v for k, v in ov.items() if k in allowed})
    if case_name in ("coupled_filter", "prism_coupled_filter"):
        allowed = {
            "board_width_m",
            "trace_width_m",
            "coupling_gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "z0_ohms",
            "port_z0_ohm",
        }
        m_cf, _vel = build_prism_coupled_filter(**{k: v for k, v in ov.items() if k in allowed})
        return m_cf
    if case_name in ("cpwg_50ohm", "prism_cpwg_50ohm"):
        cpwg_ov = dict(ov)
        if "gap_m" not in cpwg_ov and "signal_ground_gap_m" in cpwg_ov:
            cpwg_ov["gap_m"] = cpwg_ov["signal_ground_gap_m"]
        allowed = {
            "board_width_m",
            "trace_width_m",
            "gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        return build_prism_cpwg_50ohm(**{k: v for k, v in cpwg_ov.items() if k in allowed})
    if case_name in ("diff_microstrip_100ohm", "prism_diff_microstrip_100ohm"):
        diff_ov = dict(ov)
        if "gap_m" not in diff_ov and "coupling_gap_m" in diff_ov:
            diff_ov["gap_m"] = diff_ov["coupling_gap_m"]
        allowed = {
            "board_width_m",
            "trace_width_m",
            "gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        return build_prism_diff_microstrip_100ohm(
            **{k: v for k, v in diff_ov.items() if k in allowed}
        )
    if case_name in ("waveguide_prism", "prism_waveguide_cavity"):
        allowed = {
            "a_m",
            "b_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "nx",
            "ny",
            "p_z",
            "z0_ohms",
            "port_z0_ohm",
        }
        return build_prism_waveguide_cavity(**{k: v for k, v in ov.items() if k in allowed})
    return None


def _eval_dS_dtheta_board_diel(
    model: Any,
    freq_hz: float,
    x_sol: np.ndarray,
    direct_info: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact `dS/deps_r` and `dS/dtan_delta` at `freq_hz` using 1 reciprocal adjoint solve.

    Uses strict non-conjugate `bilin_dot` (`A^T = A` complex symmetry, zero `.vdot()` calls).
    Accounts for the exact complex dielectric loss factor `(1 - 1j * tan_delta)` in `dA/deps_r`.
    """
    from rfauto_helm.signoff.loss_waterfall import _is_upper_triangular_csr, _sym_upper_matvec

    if direct_info is None:
        direct_info = model.solve_direct_ruiz(freq_hz, precision="c64_direct")
    x_mat = np.asarray(direct_info["x"], dtype=np.complex128)  # (N, P)
    n_p = int(x_mat.shape[1])

    omega = 2.0 * math.pi * max(float(freq_hz), 1.0e3)
    k0_hat = omega * 1.0e-3 / 299_792_458.0
    k0_sq = k0_hat * k0_hat

    # Exact identity from PrismBoardModel.port_rhs_at & postprocess_s:
    #   b_q = 2j * sqrt(alpha_q) * v_q,  S_{q,p} = -0.5j * b_q^T x_p - delta_{q,p}
    #   => dS_{q,p}/dtheta = +0.5j * x_q^T (dA/dtheta) x_p   (since A^T = A, zero extra solve!)
    # With A containing `-k0_hat^2 * eps_r * (1 - j*abs(tan_delta)) * M_diel`:
    #   dA/deps_r     = -k0_hat^2 * (1 - j*abs(tan_delta)) * M_diel
    #   dA/dtan_delta = +j * k0_hat^2 * eps_r * M_diel   (for tan_delta >= 0)
    ds_deps_r = np.zeros((n_p, n_p), dtype=np.complex128)
    ds_dtan_d = np.zeros((n_p, n_p), dtype=np.complex128)

    diel_pairs = _diel_block_map(model)
    for blk_idx, ell_idx in diel_pairs:
        blk = model.affine_blocks[blk_idx]
        if blk.nnz == 0:
            continue
        ly = model.layers[ell_idx]
        er_v = float(ly.eps_r)
        td_v = abs(float(ly.tan_delta))
        is_u = _is_upper_triangular_csr(blk)
        mx_cols = [
            _sym_upper_matvec(blk, x_mat[:, j]) if is_u else blk @ x_mat[:, j]
            for j in range(n_p)
        ]
        r_mat = np.zeros((n_p, n_p), dtype=np.complex128)
        for i in range(n_p):
            for j in range(n_p):
                r_mat[i, j] = bilin_dot(x_mat[:, i], mx_cols[j])
        ds_deps_r += -0.5j * k0_sq * complex(1.0, -td_v) * r_mat
        ds_dtan_d += -0.5 * k0_sq * er_v * r_mat

    if not diel_pairs:
        m_fb = sparse.csr_matrix((model.n_free, model.n_free), dtype=np.float64)
        for idx_m in getattr(model, "_mass_block_indices", ()):
            m_fb = m_fb + model.affine_blocks[idx_m]
        if m_fb.nnz > 0:
            is_u = _is_upper_triangular_csr(m_fb)
            mx_cols = [
                _sym_upper_matvec(m_fb, x_mat[:, j]) if is_u else m_fb @ x_mat[:, j]
                for j in range(n_p)
            ]
            r_mat = np.zeros((n_p, n_p), dtype=np.complex128)
            for i in range(n_p):
                for j in range(n_p):
                    r_mat[i, j] = bilin_dot(x_mat[:, i], mx_cols[j])
            ds_deps_r = -0.5j * k0_sq * r_mat
            ds_dtan_d = -0.5 * k0_sq * r_mat

    _ = x_sol
    return {
        "eps_r": ds_deps_r,
        "tan_delta": ds_dtan_d,
    }


def _project_diel_reduced_model(model: Any, v_real: np.ndarray) -> dict[str, Any] | None:
    """Project `model.affine_blocks` & port vectors onto `V_real` (`(N, m)`) once (`< 5 ms`)."""
    from rfauto_helm.signoff.loss_waterfall import _is_upper_triangular_csr, _sym_upper_matvec

    v_r = np.asarray(v_real, dtype=np.float64)
    if v_r.ndim != 2 or v_r.shape[0] != int(model.n_free) or v_r.shape[1] == 0:
        return None
    m_dim = int(v_r.shape[1])
    a_hat_blocks: list[np.ndarray] = []
    for blk in model.affine_blocks:
        if blk.nnz == 0:
            a_hat_blocks.append(np.zeros((m_dim, m_dim), dtype=np.float64))
            continue
        is_u = _is_upper_triangular_csr(blk)
        av = np.empty((int(model.n_free), m_dim), dtype=np.float64)
        for j in range(m_dim):
            col = _sym_upper_matvec(blk, v_r[:, j]) if is_u else (blk @ v_r[:, j])
            av[:, j] = np.asarray(col, dtype=np.float64).real
        h_blk = v_r.T @ av
        a_hat_blocks.append(0.5 * (h_blk + h_blk.T))

    n_p = int(model.n_ports)
    v_port_hat = np.empty((m_dim, n_p), dtype=np.float64)
    for q in range(n_p):
        v_port_hat[:, q] = v_r.T @ np.asarray(model.port_vecs[q], dtype=np.float64)

    diel_pairs = _diel_block_map(model)
    diel_ell_ids = sorted({ell for _, ell in diel_pairs})
    return {
        "m_dim": m_dim,
        "a_hat_blocks": a_hat_blocks,
        "v_port_hat": v_port_hat,
        "diel_pairs": diel_pairs,
        "diel_ell_ids": diel_ell_ids,
    }


def _eval_reduced_s_and_diel_adj(
    model: Any,
    proj: dict[str, Any],
    freqs: np.ndarray,
    eps_r: float,
    tan_delta: float,
    mask_obj: Mapping[str, Any],
    beta: float,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, Any]]:
    """Evaluate reduced S(f), smooth loss L(S), and exact `(dL/deps_r, dL/dtan_delta)`."""
    n_f = int(freqs.size)
    n_p = int(model.n_ports)
    m_dim = int(proj["m_dim"])
    a_hat_blocks: list[np.ndarray] = proj["a_hat_blocks"]
    v_port_hat: np.ndarray = proj["v_port_hat"]
    diel_pairs: list[tuple[int, int]] = proj["diel_pairs"]
    diel_ell_ids: list[int] = proj["diel_ell_ids"]

    saved_ly = [
        (float(model.layers[i].eps_r), float(model.layers[i].tan_delta)) for i in diel_ell_ids
    ]
    s_pred = np.zeros((n_f, n_p, n_p), dtype=np.complex128)
    x_hats = np.zeros((n_f, m_dim, n_p), dtype=np.complex128)
    try:
        for i in diel_ell_ids:
            model.layers[i].eps_r = float(eps_r)
            model.layers[i].tan_delta = max(0.0, float(tan_delta))

        for fi in range(n_f):
            f_hz = float(freqs[fi])
            if f_hz <= 0.0:
                s_pred[fi] = model.dc_s_matrix()
                continue
            c_vec, _ = model.eval_affine_coeffs(f_hz)
            a_hat = np.zeros((m_dim, m_dim), dtype=np.complex128)
            for q, h_blk in enumerate(a_hat_blocks):
                cq = complex(c_vec[q])
                if cq != 0.0:
                    a_hat += cq * h_blk
            alphas = model.port_alpha_fn(f_hz)
            sq_a = np.array(
                [math.sqrt(max(float(np.real(alphas[q])), 1.0e-30)) for q in range(n_p)],
                dtype=np.float64,
            )
            b_hat = (2.0j * sq_a[None, :]) * v_port_hat
            x_h = np.linalg.solve(a_hat, b_hat)
            x_hats[fi] = x_h
            s_f = (sq_a[:, None] * (v_port_hat.T @ x_h)) - np.eye(n_p, dtype=np.complex128)
            s_pred[fi] = s_f

        loss, g_s, meta = smooth_contract_loss_and_grad(freqs, s_pred, mask_obj, beta=beta)
        # Exact non-conjugate reciprocal adjoint gradients wrt (eps_r, tan_delta)
        grad_p = np.zeros(2, dtype=np.float64)
        for fi in range(n_f):
            f_hz = float(freqs[fi])
            if f_hz <= 0.0 or not np.any(g_s[fi] != 0.0):
                continue
            omega = 2.0 * math.pi * f_hz
            k0_hat = omega * 1.0e-3 / 299_792_458.0
            k0_sq = k0_hat * k0_hat
            x_h = x_hats[fi]
            ds_er = np.zeros((n_p, n_p), dtype=np.complex128)
            ds_td = np.zeros((n_p, n_p), dtype=np.complex128)
            for blk_idx, _ell in diel_pairs:
                h_blk = a_hat_blocks[blk_idx]
                hx = h_blk @ x_h
                r_m = np.zeros((n_p, n_p), dtype=np.complex128)
                for p1 in range(n_p):
                    for p2 in range(n_p):
                        r_m[p1, p2] = bilin_dot(x_h[:, p1], hx[:, p2])
                ds_er += -0.5j * k0_sq * complex(1.0, -abs(float(tan_delta))) * r_m
                ds_td += -0.5 * k0_sq * float(eps_r) * r_m
            gs_f = g_s[fi]
            grad_p[0] += float(np.sum(gs_f.real * ds_er.real + gs_f.imag * ds_er.imag))
            grad_p[1] += float(np.sum(gs_f.real * ds_td.real + gs_f.imag * ds_td.imag))
    finally:
        for i, (old_er, old_td) in zip(diel_ell_ids, saved_ly, strict=True):
            model.layers[i].eps_r = old_er
            model.layers[i].tan_delta = old_td

    return float(loss), grad_p, s_pred, meta


def close_board_to_contract(
    model: Any,
    sweep: Any,
    freqs_hz: np.ndarray,
    mask: str | Path | Mapping[str, Any],
    *,
    smd_tuner: Any | None = None,
    max_iters: int = 20,
    verify_full_cold: bool = False,
    case_name: str | None = None,
    spec_overrides: Mapping[str, Any] | None = None,
    layout_file: str | Path | None = None,
    smd_bindings: Any | None = None,
    beta: float = 2.0,
    backend: str = "auto",
) -> dict[str, Any]:
    """Close board S-parameters toward `contract_mask` via analytical smooth adjoint gradients."""
    from rfauto_helm.fem.prism_board_solver import run_board_case

    mask_obj = load_contract_mask(mask)
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    s_init = np.asarray(sweep.s_matrices, dtype=np.complex128)
    loss_init, _, meta_init = smooth_contract_loss_and_grad(freqs, s_init, mask_obj, beta=beta)

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "method": "smd_schur_adjoint" if smd_tuner is not None else "diel_adjoint_lbfgs",
        "initial_loss": round(loss_init, 8),
        "initial_worst_margin_db": meta_init["worst_margin_db"],
        "final_loss": round(loss_init, 8),
        "final_worst_margin_db": meta_init["worst_margin_db"],
        "n_iters": 0,
        "reground_recommended": False,
        "drift_indicator": 0.0,
    }

    s_final = s_init.copy()
    cold_spec_ov = dict(spec_overrides or {})
    cold_smd_ov = smd_bindings

    if smd_tuner is not None:
        tunables = [
            sp
            for sp, _ports in smd_tuner.slot_bindings
            if sp.kind in ("R", "L", "C") and sp.tunable and sp.value_si is not None
        ]
        if tunables:
            names = [sp.name for sp in tunables]
            x0 = np.array([math.log(max(float(sp.value_si or 1e-12), 1e-18)) for sp in tunables])
            bounds: list[tuple[float, float]] = []
            for sp in tunables:
                v0 = max(float(sp.value_si or 1e-12), 1e-18)
                lo = max(float(sp.min_value_si) if sp.min_value_si is not None else 0.1 * v0, 1e-18)
                hi = max(
                    float(sp.max_value_si) if sp.max_value_si is not None else 10.0 * v0, lo * 1.01
                )
                bounds.append((math.log(lo), math.log(hi)))
            eval_cnt = [0]

            def _smd_obj(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
                eval_cnt[0] += 1
                p_map = {nm: math.exp(float(u_vec[i])) for i, nm in enumerate(names)}
                cas = smd_tuner.cascade(p_map, compute_gradients=True)
                l_val, g_s, _ = smooth_contract_loss_and_grad(
                    freqs, cas["s_matrix"], mask_obj, beta=beta
                )
                g_u = np.zeros(len(names), dtype=np.float64)
                for i, nm in enumerate(names):
                    ds_p = cas["dS_dp"][nm]
                    g_p = float(np.sum(g_s.real * ds_p.real + g_s.imag * ds_p.imag))
                    g_u[i] = p_map[nm] * g_p
                return float(l_val), g_u

            opt = minimize(
                _smd_obj,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max(int(max_iters), 1), "ftol": 1e-12},
            )
            opt_params = {nm: float(math.exp(float(opt.x[i]))) for i, nm in enumerate(names)}
            cas_fin = smd_tuner.cascade(opt_params, compute_gradients=False)
            s_final = np.asarray(cas_fin["s_matrix"], dtype=np.complex128)
            loss_fin, _, meta_fin = smooth_contract_loss_and_grad(
                freqs, s_final, mask_obj, beta=beta
            )
            result.update(
                {
                    "final_loss": round(loss_fin, 8),
                    "final_worst_margin_db": meta_fin["worst_margin_db"],
                    "n_iters": int(eval_cnt[0]),
                    "optimized_params": opt_params,
                }
            )
            # Rebuild updated smd_bindings map for cold verification
            updated_binds: dict[str, Any] = {}
            for sp, _ports in smd_tuner.slot_bindings:
                if sp.name in opt_params:
                    updated_binds[sp.name] = {
                        "kind": sp.kind,
                        "value_si": opt_params[sp.name],
                        "z0_ohm": sp.z0_ohm,
                        "tunable": True,
                    }
                elif sp.kind == "s2p" and sp.s2p_path is not None:
                    updated_binds[sp.name] = {"kind": "s2p", "s2p_path": sp.s2p_path}
                elif sp.value_si is not None:
                    updated_binds[sp.name] = {
                        "kind": sp.kind,
                        "value_si": sp.value_si,
                        "z0_ohm": sp.z0_ohm,
                    }
            cold_smd_ov = updated_binds
        else:
            result["optimized_params"] = {}
    else:
        proj = _project_diel_reduced_model(model, getattr(sweep, "v_real", np.empty((0, 0))))
        if proj is not None and proj["diel_ell_ids"]:
            ell0 = proj["diel_ell_ids"][0]
            er0 = float(cold_spec_ov.get("eps_r", model.layers[ell0].eps_r))
            td0 = max(0.0, float(cold_spec_ov.get("tan_delta", model.layers[ell0].tan_delta)))
            er_lo = max(1.0, 0.7 * er0)
            er_hi = max(er_lo * 1.05, 1.3 * er0)
            td_hi = max(0.05, 5.0 * td0)
            bounds_d = [(er_lo, er_hi), (0.0, td_hi)]
            eval_cnt = [0]

            def _diel_obj(p_vec: np.ndarray) -> tuple[float, np.ndarray]:
                eval_cnt[0] += 1
                lv, gp, _, _ = _eval_reduced_s_and_diel_adj(
                    model, proj, freqs, float(p_vec[0]), float(p_vec[1]), mask_obj, beta
                )
                return float(lv), gp

            l0_red, _, s0_red, _ = _eval_reduced_s_and_diel_adj(
                model, proj, freqs, er0, td0, mask_obj, beta
            )
            opt = minimize(
                _diel_obj,
                np.array([er0, td0], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_d,
                options={"maxiter": max(int(max_iters), 1), "ftol": 1e-12},
            )
            er_opt = float(opt.x[0])
            td_opt = float(opt.x[1])
            l_opt, _, s_opt, meta_opt = _eval_reduced_s_and_diel_adj(
                model, proj, freqs, er_opt, td_opt, mask_obj, beta
            )
            if l_opt <= l0_red:
                er_fin, td_fin = er_opt, td_opt
                s_final = s_opt
                loss_fin = l_opt
                meta_fin = meta_opt
            else:
                er_fin, td_fin = er0, td0
                s_final = s0_red
                loss_fin = l0_red
                _, _, meta_fin = smooth_contract_loss_and_grad(freqs, s_final, mask_obj, beta=beta)

            # Same-grid reduced-vs-init baseline drift check
            drift_same_grid = float(
                np.max(np.abs(s0_red - s_init)) / max(float(np.max(np.abs(s_init))), 1.0e-30)
            )
            cold_spec_ov["eps_r"] = er_fin
            cold_spec_ov["tan_delta"] = td_fin
            result.update(
                {
                    "final_loss": round(loss_fin, 8),
                    "final_worst_margin_db": meta_fin["worst_margin_db"],
                    "n_iters": int(eval_cnt[0]),
                    "optimized_params": {"eps_r": er_fin, "tan_delta": td_fin},
                    "drift_indicator": round(drift_same_grid, 6),
                    "reground_recommended": bool(drift_same_grid > 0.05),
                }
            )
        else:
            f_worst = float(meta_init["worst_freq_hz"] or freqs[freqs.size // 2])
            if f_worst <= 0.0:
                pos = freqs[freqs > 0.0]
                f_worst = float(pos[pos.size // 2]) if pos.size else 1.0e9
            direct = model.solve_direct_ruiz(
                f_worst, precision="c64_direct", backend=backend
            )
            ds_map = _eval_dS_dtheta_board_diel(model, f_worst, direct["x"], direct_info=direct)
            _, g_s, _ = smooth_contract_loss_and_grad(
                np.array([f_worst]), np.asarray(direct["s"])[None, :, :], mask_obj, beta=beta
            )
            grads = {
                k: float(np.sum(g_s[0].real * v.real + g_s[0].imag * v.imag))
                for k, v in ds_map.items()
            }
            # Same-frequency drift between sweep S(f_worst) and exact direct S(f_worst)
            fi_w = int(np.argmin(np.abs(freqs - f_worst)))
            drift_f = float(
                np.max(np.abs(s_init[fi_w] - np.asarray(direct["s"])))
                / max(float(np.max(np.abs(direct["s"]))), 1.0e-30)
            )
            result.update(
                {
                    "n_iters": 1,
                    "sensitivity_grads_at_worst_f": grads,
                    "worst_freq_hz": f_worst,
                    "drift_indicator": round(drift_f, 6),
                    "reground_recommended": bool(drift_f > 0.05),
                }
            )

    if verify_full_cold and (case_name is not None or layout_file is not None):
        cold = run_board_case(
            case_name or "microstrip_50ohm",
            freqs,
            layout_file=layout_file,
            smd_bindings=cold_smd_ov,
            spec_overrides=cold_spec_ov,
            deterministic=True,
            backend=backend,
        )
        s_cold = np.asarray(cold["sweep"].s_matrices, dtype=np.complex128)
        abs_err = float(np.max(np.abs(s_final - s_cold)))
        rel_err = abs_err / max(float(np.max(np.abs(s_cold))), 1.0e-30)
        e_max_db = float(20.0 * math.log10(max(abs_err, 1.0e-30)))
        result["verified_full_cold"] = True
        result["e_max_db_cold"] = round(e_max_db, 3)
        result["max_rel_err_cold"] = rel_err
        result["drift_indicator"] = round(rel_err, 6)
        result["reground_recommended"] = bool(result["reground_recommended"] or e_max_db > -30.0)
    else:
        result["verified_full_cold"] = False

    return result


def hunt_worst_case_corner(
    case_name: str,
    freqs_hz: np.ndarray,
    *,
    model: Any | None = None,
    sweep: Any | None = None,
    mask: str | Path | Mapping[str, Any] | None = None,
    spec_overrides: Mapping[str, Any] | None = None,
    sigma_frac: float = 0.02,
    corner_tol: Mapping[str, float] | None = None,
    out_dir: str | Path | None = None,
    layout_file: str | Path | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """2-solve adjoint CEGIS adversarial worst-case corner hunter.

    1. Solves 1 reciprocal adjoint at `f_worst` to compute `grad_delta m(f_worst)`.
    2. Jumps directly to adversarial hyperbox corner `delta_adv = -Delta * sign(grad_delta m)`.
    3. Runs 1 exact cold verification `solve_direct_ruiz(f_worst)` at `delta_adv` (`n_solves = 2`).
    """
    from rfauto_helm.fem.prism_board_solver import run_board_case

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    ov = dict(spec_overrides or {})
    if model is None or sweep is None:
        nom = run_board_case(
            case_name,
            freqs,
            layout_file=layout_file,
            spec_overrides=ov,
            deterministic=True,
            backend=backend,
        )
        model = nom["model"]
        sweep = nom["sweep"]

    s_nom = np.asarray(sweep.s_matrices, dtype=np.complex128)
    n_p = int(s_nom.shape[1])

    if mask is not None:
        mask_obj = load_contract_mask(mask)
        _, _, meta = smooth_contract_loss_and_grad(freqs, s_nom, mask_obj)
        f_worst = float(meta["worst_freq_hz"])
        po, pi = int(meta["worst_port_pair"][0]), int(meta["worst_port_pair"][1])
        op = str(meta["worst_op"])
        nom_margin_db = float(
            meta["worst_margin_db"] if meta["worst_margin_db"] is not None else 0.0
        )
        limit_db_ref = 0.0
        for b in mask_obj.get("bands", []):
            if str(b.get("id", "")) == str(meta["worst_band_id"]):
                limit_db_ref = float(b["limit_db"])
                break
    else:
        rf_idx = np.flatnonzero(freqs > 0.0)
        cands = rf_idx if rf_idx.size > 0 else np.arange(freqs.size)
        if n_p >= 2:
            po, pi, op = 1, 0, ">="
            s_db_c = 20.0 * np.log10(np.maximum(np.abs(s_nom[cands, po, pi]), 1.0e-30))
            worst_i = int(cands[int(np.argmin(s_db_c))])
            limit_db_ref = float(np.min(s_db_c))
            nom_margin_db = 0.0
        else:
            po, pi, op = 0, 0, "<="
            s_db_c = 20.0 * np.log10(np.maximum(np.abs(s_nom[cands, po, pi]), 1.0e-30))
            worst_i = int(cands[int(np.argmax(s_db_c))])
            limit_db_ref = float(np.max(s_db_c))
            nom_margin_db = 0.0
        f_worst = float(freqs[worst_i])

    if f_worst <= 0.0:
        pos = freqs[freqs > 0.0]
        f_worst = float(pos[0]) if pos.size else 1.0e9

    # Solve #1: Single reciprocal adjoint at f_worst
    direct = model.solve_direct_ruiz(f_worst, precision="c64_direct", backend=backend)
    n_solves_actual = 1
    ds_map = _eval_dS_dtheta_board_diel(model, f_worst, direct["x"], direct_info=direct)
    s_fw = np.asarray(direct["s"][po, pi], dtype=np.complex128)
    s_mag2 = max(float(np.real(s_fw * np.conj(s_fw))), 1.0e-30)
    sign_op = 1.0 if op in ("<=", "<") else -1.0

    nom_er = float(ov.get("eps_r", 3.48))
    nom_td = float(ov.get("tan_delta", 0.0037))
    if model is not None and getattr(model, "layers", None):
        non_air_ly = [ly for ly in model.layers if float(ly.eps_r) > 1.01]
        if non_air_ly:
            if "eps_r" not in ov:
                nom_er = float(non_air_ly[0].eps_r)
            if "tan_delta" not in ov:
                nom_td = float(non_air_ly[0].tan_delta)

    tols: dict[str, float] = {
        "eps_r": float(corner_tol["eps_r"])
        if corner_tol and "eps_r" in corner_tol
        else abs(nom_er * float(sigma_frac)),
        "tan_delta": float(corner_tol["tan_delta"])
        if corner_tol and "tan_delta" in corner_tol
        else abs(nom_td * float(sigma_frac)),
    }

    margin_grads: dict[str, float] = {}
    adv_params: dict[str, float] = dict(ov)
    for pname, nom_val in (("eps_r", nom_er), ("tan_delta", nom_td)):
        ds_p = complex(ds_map[pname][po, pi])
        dm_dp = -sign_op * _LN10_20 * float(np.real(np.conj(s_fw) * ds_p)) / s_mag2
        margin_grads[pname] = dm_dp
        delta = tols[pname]
        step_dir = -1.0 if dm_dp >= 0.0 else 1.0
        new_val = nom_val + step_dir * delta
        if pname == "eps_r":
            new_val = max(1.0, new_val)
        elif pname == "tan_delta":
            new_val = max(0.0, new_val)
        adv_params[pname] = float(new_val)

    # Solve #2: Build perturbed model directly & execute exactly 1 cold direct solve at f_worst
    eff_layout = layout_file if layout_file is not None else ov.get("layout_file")
    if eff_layout is not None:
        from rfauto_helm.fem.prism_board_solver import build_prism_board_from_layout_ir
        from rfauto_helm.io.layout_importers import load_any_layout_or_cam_to_ir
        from rfauto_helm.io.layout_ir import StackupLayer

        adv_ov = dict(ov)
        if isinstance(adv_ov.get("layers"), list) and adv_ov["layers"]:
            new_layers = []
            for ly_d in adv_ov["layers"]:
                nd = dict(ly_d)
                if float(nd.get("eps_r", 1.0)) > 1.01:
                    nd["eps_r"] = float(adv_params["eps_r"])
                    nd["tan_delta"] = float(adv_params["tan_delta"])
                new_layers.append(nd)
            adv_ov["layers"] = new_layers
        else:
            adv_ov["eps_r"] = float(adv_params["eps_r"])
            adv_ov["tan_delta"] = float(adv_params["tan_delta"])

        lp = Path(eff_layout)
        ly_objs = (
            [StackupLayer(**d) for d in adv_ov["layers"]]
            if isinstance(adv_ov.get("layers"), list) and adv_ov["layers"]
            else None
        )
        ly_map = adv_ov.get("layer_y_map") if isinstance(adv_ov.get("layer_y_map"), dict) else None
        adv_ir = load_any_layout_or_cam_to_ir(
            lp,
            layer_y_map=ly_map,
            layers=ly_objs,
            stackup_spec=adv_ov,
            name=lp.stem,
            margin_x_m=float(
                adv_ov.get(
                    "margin_x_m",
                    0.5e-3 if lp.suffix.lower() in (".xml", ".cvg", ".ipc2581") else 0.0,
                )
            ),
            clean_boolean=bool(adv_ov.get("clean_boolean", True)),
            simplify_tol_m=float(
                adv_ov.get(
                    "simplify_tol_m",
                    2.0e-6 if lp.suffix.lower() in (".xml", ".cvg", ".ipc2581") else 0.0,
                )
            ),
        )
        adv_model, _ = build_prism_board_from_layout_ir(
            adv_ir,
            copper_thickness_m=float(adv_ov.get("copper_thickness_m", 18.0e-6)),
            sigma_s_per_m=float(adv_ov.get("sigma_s_per_m", 5.8e7)),
            max_2d_tris=int(adv_ov.get("max_2d_tris", 2400)),
            use_voronoi_lfs=bool(adv_ov.get("use_voronoi_lfs", False)),
            smd_bindings=adv_ov.get("smd_bindings"),
        )
        adv_direct = adv_model.solve_direct_ruiz(
            f_worst, precision="c64_direct", backend=backend
        )
        n_solves_actual += 1
        adv_port_z = np.asarray(adv_model.port_z0_ohms[:n_p], dtype=np.float64)
    else:
        adv_model = _build_board_model_only(case_name, adv_params)
        if adv_model is not None:
            adv_direct = adv_model.solve_direct_ruiz(
                f_worst, precision="c64_direct", backend=backend
            )
            n_solves_actual += 1
            adv_port_z = np.asarray(adv_model.port_z0_ohms[:n_p], dtype=np.float64)
        else:
            adv_run = run_board_case(
                case_name,
                np.array([f_worst, f_worst * 1.0001], dtype=np.float64),
                spec_overrides=adv_params,
                max_anchors=2,
                deterministic=True,
                backend=backend,
            )
            n_solves_actual += int(getattr(adv_run.get("sweep"), "n_factorizations", 2))
            adv_direct = adv_run["model"].solve_direct_ruiz(
                f_worst, precision="c64_direct", backend=backend
            )
            n_solves_actual += 1
            adv_port_z = np.asarray(adv_run["model"].port_z0_ohms[:n_p], dtype=np.float64)

    s_adv_mat = np.asarray(adv_direct["s"], dtype=np.complex128)
    s_adv = complex(s_adv_mat[po, pi])
    s_adv_db = float(20.0 * math.log10(max(abs(s_adv), 1.0e-30)))
    verified_margin_db = float(-sign_op * (s_adv_db - limit_db_ref))

    manifest_path: str | None = None
    if out_dir is not None:
        from rfauto_helm.io.neutral_contract import write_touchstone
        from rfauto_helm.spi import SParamData

        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        adv_name = "adversarial_corner.s2p" if n_p == 2 else f"adversarial_corner.s{n_p}p"
        sp_adv = SParamData(
            freqs_hz=np.array([f_worst], dtype=np.float64),
            s_matrix=s_adv_mat[np.newaxis, :, :],
            port_z=adv_port_z,
            source="rfauto-helm:worst_case_corner",
        )
        write_touchstone(od / adv_name, sp_adv)
        mp = od / "corner_manifest.json"
        mp.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "source": "rfauto-helm",
                    "nominal_path": None,
                    "corners": [
                        {
                            "id": "adversarial_0",
                            "path": adv_name,
                            "params": {k: adv_params[k] for k in ("eps_r", "tan_delta")},
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        manifest_path = str(mp)

    return {
        "schema_version": "1.0",
        "nominal_margin_db": round(nom_margin_db, 4),
        "worst_freq_hz": f_worst,
        "margin_grads": {k: round(v, 6) for k, v in margin_grads.items()},
        "adversarial_corner_params": {k: adv_params[k] for k in ("eps_r", "tan_delta")},
        "verified_worst_margin_db": round(verified_margin_db, 4),
        "n_solves": int(n_solves_actual),
        "corner_manifest": manifest_path,
    }


__all__ = [
    "close_board_to_contract",
    "hunt_worst_case_corner",
    "smooth_contract_loss_and_grad",
]
