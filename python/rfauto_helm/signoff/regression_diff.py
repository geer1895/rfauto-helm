"""Physical regression diff summary (`--baseline <prev.sNp>`, §64 Contract 6).

Compares candidate S-parameters against a baseline Touchstone `.sNp` file (interpolating safely
when frequency grids differ), emitting a compact `< 1 KB` `regression_diff` summary:
`{improved_bands, regressed_bands, new_spurious_peaks, pareto_status}`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.fem.mesh_solver_3d import renormalize_s_matrix_kurokawa
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.limits import HelmStructuredError
from rfauto_helm.solver.contract_mask import load_contract_mask


def _interp_s_to_grid(
    src_f: np.ndarray,
    src_s: np.ndarray,
    dst_f: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate complex S-matrix `(F, P, P)` from `src_f` onto `dst_f`."""
    if src_f.shape == dst_f.shape and np.allclose(src_f, dst_f, rtol=1e-9, atol=1e-3):
        return src_s
    order = np.argsort(src_f, kind="mergesort")
    sf = src_f[order]
    ss = src_s[order]
    n_p = int(ss.shape[1])
    out = np.empty((dst_f.size, n_p, n_p), dtype=np.complex128)
    for i in range(n_p):
        for j in range(n_p):
            re = np.interp(dst_f, sf, ss[:, i, j].real)
            im = np.interp(dst_f, sf, ss[:, i, j].imag)
            out[:, i, j] = re + 1j * im
    return out


def _normalize_port_z(
    port_z: np.ndarray | Sequence[float] | float | None,
    n_ports: int,
    *,
    default: float = 50.0,
) -> np.ndarray:
    """Resolve port reference impedance vector of length ``n_ports``."""
    if port_z is None:
        return np.full(n_ports, float(default), dtype=np.float64)
    arr = np.atleast_1d(np.asarray(port_z, dtype=np.float64)).ravel()
    if arr.size == 1:
        val = float(arr[0])
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid port_z={val!r}; expected finite positive Ohm value")
        return np.full(n_ports, val, dtype=np.float64)
    if arr.size != n_ports:
        raise ValueError(f"Expected port_z of length {n_ports}, got {arr.size}")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"Invalid port_z={arr.tolist()}; expected finite positive Ohm values")
    return arr.astype(np.float64, copy=False)


def _renorm_s_batch(
    s_batch: np.ndarray,
    z_from: np.ndarray,
    z_to: np.ndarray,
) -> np.ndarray:
    if np.allclose(z_from, z_to, rtol=1e-12, atol=1e-12):
        return s_batch
    out = np.empty_like(s_batch, dtype=np.complex128)
    for fi in range(s_batch.shape[0]):
        out[fi] = renormalize_s_matrix_kurokawa(s_batch[fi], z_from, z_to)
    return out


def _band_margin(
    freqs: np.ndarray,
    s_mat: np.ndarray,
    band: Mapping[str, Any],
) -> tuple[float | None, bool]:
    n_p = int(s_mat.shape[1])
    po = int(band.get("port_out", 1)) - 1
    pi = int(band.get("port_in", 1)) - 1
    if po < 0 or po >= n_p or pi < 0 or pi >= n_p:
        return None, True
    f_lo = float(band["f_min_hz"])
    f_hi = float(band["f_max_hz"])
    in_b = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(in_b):
        return None, True
    metric = str(band.get("metric", "s_db"))
    unit = str(band.get("unit", "linear" if metric == "s_mag" else "dB"))
    op = str(band.get("op", "<="))
    if metric == "s_mag" and unit == "linear":
        s_mag = np.abs(s_mat[in_b, po, pi])
        limit = float(band["limit"])
        margin = (
            float(limit - np.max(s_mag))
            if op in ("<=", "<")
            else float(np.min(s_mag) - limit)
        )
        return margin, bool(margin >= 0.0)
    s_db = 20.0 * np.log10(np.maximum(np.abs(s_mat[in_b, po, pi]), 1.0e-30))
    if metric == "s_db" and unit == "dB":
        vals = s_db
    elif metric in ("return_loss_db", "insertion_loss_db") and unit == "dB":
        vals = -s_db
    else:
        raise ValueError(
            f"Unsupported (metric={metric!r}, unit={unit!r}) in regression_diff"
        )
    limit_db = float(band["limit_db"] if band.get("limit_db") is not None else band["limit"])
    margin = (
        float(limit_db - np.max(vals))
        if op in ("<=", "<")
        else float(np.min(vals) - limit_db)
    )
    return margin, bool(margin >= 0.0)


def compute_regression_diff(
    baseline_snp: str | Path,
    cand_freqs_hz: np.ndarray,
    cand_s_matrix: np.ndarray,
    *,
    cand_port_z: np.ndarray | Sequence[float] | float | None = None,
    contract_mask: str | Path | Mapping[str, Any] | None = None,
    spurious_threshold_db: float = 6.0,
    band_delta_tol_db: float = 0.05,
) -> dict[str, Any]:
    """Compare candidate `(freqs, S)` against baseline `.sNp` and classify Pareto status."""
    sp_base = read_touchstone(baseline_snp)
    cand_f = np.asarray(cand_freqs_hz, dtype=np.float64).ravel()
    cand_s = np.asarray(cand_s_matrix, dtype=np.complex128)
    base_f = np.asarray(sp_base.freqs_hz, dtype=np.float64).ravel()
    base_s = np.asarray(sp_base.s_matrix, dtype=np.complex128)

    if cand_s.shape[1:] != base_s.shape[1:]:
        raise ValueError(
            f"Port count mismatch between baseline {base_s.shape[1:]} "
            f"and candidate {cand_s.shape[1:]}"
        )

    n_p = int(cand_s.shape[1])
    base_z = _normalize_port_z(
        sp_base.port_z if sp_base.port_z.size > 0 else None, n_p, default=50.0
    )
    cand_z = _normalize_port_z(cand_port_z, n_p, default=50.0)

    # Evaluate on overlapping frequency interval when grids differ; reject disjoint grids!
    base_min, base_max = float(np.min(base_f)), float(np.max(base_f))
    cand_min, cand_max = float(np.min(cand_f)), float(np.max(cand_f))
    lo_ov = max(base_min, cand_min)
    hi_ov = min(base_max, cand_max)
    ov_mask = (cand_f >= lo_ov) & (cand_f <= hi_ov)
    if lo_ov > hi_ov or not np.any(ov_mask):
        raise HelmStructuredError(
            "Baseline and candidate frequency grids do not overlap",
            error_code="DISJOINT_FREQUENCY_GRIDS",
            field="baseline",
            received=[cand_min, cand_max],
            expected=f"overlapping [{base_min:.6g}, {base_max:.6g}] Hz",
            remediation=(
                "Pass a baseline .sNp whose frequency range overlaps the candidate sweep."
            ),
        )
    eval_f = cand_f[ov_mask]
    eval_c = cand_s[ov_mask]
    eval_b = _interp_s_to_grid(base_f, base_s, eval_f)

    # Renormalize both baseline and candidate to a common reference impedance before comparison
    mask_obj = load_contract_mask(contract_mask) if contract_mask is not None else None
    common_z_val = (
        float(mask_obj.get("reference_impedance_ohm", 50.0))
        if mask_obj is not None
        else 50.0
    )
    if not np.allclose(base_z, cand_z, rtol=1e-12, atol=1e-12) or not np.allclose(
        base_z, common_z_val, rtol=1e-12, atol=1e-12
    ):
        common_z = np.full(n_p, common_z_val, dtype=np.float64)
        eval_b = _renorm_s_batch(eval_b, base_z, common_z)
        eval_c = _renorm_s_batch(eval_c, cand_z, common_z)

    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    in_band_mask = np.zeros(eval_f.size, dtype=bool)

    if mask_obj is not None:
        for band in mask_obj.get("bands", []):
            f_lo_b = float(band["f_min_hz"])
            f_hi_b = float(band["f_max_hz"])
            in_band_mask |= (eval_f >= f_lo_b) & (eval_f <= f_hi_b)
            mb, pass_b = _band_margin(eval_f, eval_b, band)
            mc, pass_c = _band_margin(eval_f, eval_c, band)
            if mb is None or mc is None:
                continue
            delta = mc - mb
            rec = {
                "id": str(band.get("id", "")),
                "f_start_hz": f_lo_b,
                "f_stop_hz": f_hi_b,
                "metric": str(band.get("metric", "s_db")),
                "baseline_margin_db": round(mb, 3),
                "candidate_margin_db": round(mc, 3),
                "delta_db": round(delta, 3),
                "critical": bool(pass_b and not pass_c),
            }
            if (pass_b and not pass_c) or delta < -float(band_delta_tol_db):
                regressed.append(rec)
            elif (not pass_b and pass_c) or delta > float(band_delta_tol_db):
                improved.append(rec)
    else:
        # Without explicit contract mask, compare mean |S11| dB & mean |S21| dB
        n_p = int(eval_c.shape[1])
        pairs = [(0, 0, "<=", "s11")]
        if n_p >= 2:
            pairs.append((1, 0, ">=", "s21"))
        f_ev_lo = float(np.min(eval_f))
        f_ev_hi = float(np.max(eval_f))
        for po, pi, op, lbl in pairs:
            bd = 20.0 * np.log10(np.maximum(np.abs(eval_b[:, po, pi]), 1.0e-30))
            cd = 20.0 * np.log10(np.maximum(np.abs(eval_c[:, po, pi]), 1.0e-30))
            delta = float(np.mean(bd - cd)) if op == "<=" else float(np.mean(cd - bd))
            rec = {
                "id": lbl,
                "f_start_hz": f_ev_lo,
                "f_stop_hz": f_ev_hi,
                "metric": "s_db",
                "baseline_mean_db": round(float(np.mean(bd)), 3),
                "candidate_mean_db": round(float(np.mean(cd)), 3),
                "delta_db": round(delta, 3),
                "critical": False,
            }
            if delta > float(band_delta_tol_db):
                improved.append(rec)
            elif delta < -float(band_delta_tol_db):
                regressed.append(rec)

    # Detect newly appearing out-of-band spurious peaks (S11 for 1-port, S21 for >=2-port)
    spurious: list[dict[str, Any]] = []
    n_p = int(eval_c.shape[1])
    oob_idx = np.flatnonzero(~in_band_mask) if np.any(~in_band_mask) else np.arange(eval_f.size)
    if oob_idx.size > 0 and n_p >= 1:
        sp_po, sp_pi, sp_label = (1, 0, "S21") if n_p >= 2 else (0, 0, "S11")
        c_db = 20.0 * np.log10(np.maximum(np.abs(eval_c[oob_idx, sp_po, sp_pi]), 1.0e-30))
        b_db = 20.0 * np.log10(np.maximum(np.abs(eval_b[oob_idx, sp_po, sp_pi]), 1.0e-30))
        diff_db = c_db - b_db
        spike_local = np.flatnonzero(diff_db >= float(spurious_threshold_db))
        if spike_local.size > 0:
            # Keep up to 5 strongest spikes
            order_sp = spike_local[np.argsort(diff_db[spike_local])[::-1][:5]]
            for sl in order_sp:
                fi = int(oob_idx[int(sl)])
                spurious.append(
                    {
                        "freq_hz": float(eval_f[fi]),
                        "port": sp_label,
                        "baseline_db": round(float(b_db[int(sl)]), 3),
                        "candidate_db": round(float(c_db[int(sl)]), 3),
                        "delta_db": round(float(diff_db[int(sl)]), 3),
                    }
                )

    if improved and not regressed and not spurious:
        pareto = "strictly_better"
    elif (regressed or spurious) and not improved:
        pareto = "strictly_worse"
    elif improved and (regressed or spurious):
        pareto = "tradeoff"
    else:
        pareto = "unchanged"

    return {
        "improved_bands": improved[:5],
        "regressed_bands": regressed[:5],
        "new_spurious_peaks": spurious[:5],
        "pareto_status": pareto,
    }


__all__ = ["compute_regression_diff"]
