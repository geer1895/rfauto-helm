"""Contract-guided dynamic tolerances, FSI shift-invariant early-kill, and optional solver hints.

Consumes neutral §10 interchange JSON files (``contract_mask.json`` and ``solver_hints.json``)
with zero cross-repository imports. All S-parameters remain strictly computed by deterministic
Maxwell/Helmholtz solves with FP64 residual verification.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.config import GateConfig, SolverConfig, coerce_bool
from rfauto_helm.io.text_io import read_text_bom_safe
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY

_ALLOWED_METRICS: frozenset[str] = frozenset(
    {
        "s_db",
        "s_mag",
        "s_phase_deg",
        "return_loss_db",
        "insertion_loss_db",
        "group_delay_ns",
        "vswr",
        # Existing Helm HB scalar contract metrics (backward-compat for solve-hb --contract-mask)
        "conversion_gain_db",
        "gain_db",
        "p_out_dbm",
        "p1db_dbm",
        "imd3_dbc",
    }
)
_ALLOWED_UNITS: frozenset[str] = frozenset({"dB", "linear", "deg", "Ohm", "ns"})
_ALLOWED_OPS: frozenset[str] = frozenset({"<=", ">=", "<", ">"})
_ALLOWED_AGGS: frozenset[str] = frozenset({"max", "min", "mean"})
_DEFAULT_UNIT_BY_METRIC: dict[str, str] = {
    "s_db": "dB",
    "s_mag": "linear",
    "s_phase_deg": "deg",
    "return_loss_db": "dB",
    "insertion_loss_db": "dB",
    "group_delay_ns": "ns",
    "vswr": "linear",
    "conversion_gain_db": "dB",
    "gain_db": "dB",
    "p_out_dbm": "dB",
    "p1db_dbm": "dB",
    "imd3_dbc": "dB",
}


def _strict_float(val: Any, *, ctx: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{ctx} must be a finite number, not bool ({val!r})")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{ctx} must be finite, got {val!r}")
    return out


def _strict_int(val: Any, *, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{ctx} must be an integer, got {val!r}")
    return int(val)


def load_contract_mask(path_or_obj: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load and validate a §10 / §65.2 ``contract_mask.json`` specification (v1.0 & v1.1)."""
    if isinstance(path_or_obj, Mapping):
        raw = dict(path_or_obj)
    else:
        p = Path(path_or_obj)
        raw = json.loads(read_text_bom_safe(p))
        if not isinstance(raw, dict):
            raise ValueError(f"contract_mask at {p} must be a JSON object")

    schema = str(raw.get("schema_version", "1.0"))
    if schema not in ("1.0", "1.1"):
        raise ValueError(
            f"Unsupported contract_mask schema_version {schema!r}; expected '1.0' or '1.1'"
        )

    ref_z0 = _strict_float(
        raw.get("reference_impedance_ohm", 50.0),
        ctx="contract_mask.reference_impedance_ohm",
    )
    if ref_z0 <= 0.0:
        raise ValueError("contract_mask.reference_impedance_ohm must be > 0")

    bands_raw = raw.get("bands")
    if bands_raw is None and "refine_windows_hz" in raw:
        bands_raw = []
    if not isinstance(bands_raw, list):
        raise ValueError("contract_mask must contain a 'bands' list")

    validated_bands: list[dict[str, Any]] = []
    for idx, band in enumerate(bands_raw):
        if not isinstance(band, Mapping):
            raise ValueError(f"contract_mask.bands[{idx}] must be a mapping")
        f_min = _strict_float(band["f_min_hz"], ctx=f"contract_mask.bands[{idx}].f_min_hz")
        f_max = _strict_float(band["f_max_hz"], ctx=f"contract_mask.bands[{idx}].f_max_hz")
        if f_min < 0.0:
            raise ValueError(f"contract_mask.bands[{idx}] f_min_hz must be >= 0")
        if f_max < f_min:
            raise ValueError(f"contract_mask.bands[{idx}] has f_max_hz < f_min_hz")
        port_out = _strict_int(
            band.get("port_out", 1), ctx=f"contract_mask.bands[{idx}].port_out"
        )
        port_in = _strict_int(
            band.get("port_in", 1), ctx=f"contract_mask.bands[{idx}].port_in"
        )
        if port_out < 1 or port_in < 1:
            raise ValueError(f"contract_mask.bands[{idx}] ports must be 1-based positive integers")
        metric = str(band.get("metric", "s_db"))
        if metric not in _ALLOWED_METRICS:
            raise ValueError(
                f"contract_mask.bands[{idx}] unsupported metric {metric!r}; "
                f"expected one of {sorted(_ALLOWED_METRICS)}"
            )
        op = str(band.get("op", "<="))
        if op not in _ALLOWED_OPS:
            raise ValueError(
                f"contract_mask.bands[{idx}] unsupported op {op!r}; "
                f"expected one of {sorted(_ALLOWED_OPS)}"
            )
        default_unit = _DEFAULT_UNIT_BY_METRIC[metric]
        unit_raw = band.get("unit")
        unit = default_unit if unit_raw is None else str(unit_raw)
        if unit not in _ALLOWED_UNITS:
            raise ValueError(
                f"contract_mask.bands[{idx}] unsupported unit {unit!r}; "
                f"expected one of {sorted(_ALLOWED_UNITS)}"
            )
        if unit != default_unit:
            raise ValueError(
                f"contract_mask.bands[{idx}] mismatched (metric={metric!r}, unit={unit!r}); "
                f"expected unit={default_unit!r}"
            )
        # §65.2 red line: non-dB rules MUST NOT stuff values into limit_db!
        has_limit_db = "limit_db" in band and band["limit_db"] is not None
        if unit != "dB" and has_limit_db:
            raise ValueError(
                f"contract_mask.bands[{idx}] has unit={unit!r} with non-null "
                f"limit_db={band['limit_db']!r}; §65.2 forbids stuffing non-dB limits into limit_db"
            )
        if "limit" in band and band["limit"] is not None:
            limit_val = _strict_float(band["limit"], ctx=f"contract_mask.bands[{idx}].limit")
        elif unit == "dB" and has_limit_db:
            limit_val = _strict_float(band["limit_db"], ctx=f"contract_mask.bands[{idx}].limit_db")
        else:
            raise ValueError(
                f"contract_mask.bands[{idx}] missing required 'limit' "
                "(or 'limit_db' when unit=='dB')"
            )
        if metric == "s_mag" and unit == "linear" and limit_val < 0.0:
            raise ValueError(
                f"contract_mask.bands[{idx}] linear s_mag limit must be >= 0, got {limit_val}"
            )
        band_z0 = _strict_float(
            band.get("reference_impedance_ohm", ref_z0),
            ctx=f"contract_mask.bands[{idx}].reference_impedance_ohm",
        )
        if band_z0 <= 0.0:
            raise ValueError(f"contract_mask.bands[{idx}] reference_impedance_ohm must be > 0")
        agg_default = "max" if op in ("<=", "<") else "min"
        aggregation = str(band.get("aggregation", agg_default))
        if aggregation not in _ALLOWED_AGGS:
            raise ValueError(
                f"contract_mask.bands[{idx}] unsupported aggregation {aggregation!r}"
            )
        weight = _strict_float(band.get("weight", 1.0), ctx=f"contract_mask.bands[{idx}].weight")
        if weight < 0.0:
            raise ValueError(f"contract_mask.bands[{idx}] weight must be finite and non-negative")
        validated_bands.append(
            {
                "id": str(band.get("id", f"band_{idx}")),
                "f_min_hz": f_min,
                "f_max_hz": f_max,
                "metric": metric,
                "port_out": port_out,
                "port_in": port_in,
                "op": op,
                "limit": limit_val,
                "unit": unit,
                "limit_db": limit_val if unit == "dB" else None,
                "reference_impedance_ohm": band_z0,
                "aggregation": aggregation,
                "required": coerce_bool(
                    band.get("required", True), field=f"contract_mask.bands[{idx}].required"
                ),
                "evidence_kind": str(band.get("evidence_kind", "directly_solved")),
                "weight": weight,
            }
        )

    fsi_win_raw = raw.get("fsi_window_hz")
    fsi_win: float | None = None
    if fsi_win_raw is not None:
        fsi_win = _strict_float(fsi_win_raw, ctx="contract_mask.fsi_window_hz")
        if fsi_win < 0.0:
            raise ValueError("contract_mask.fsi_window_hz must be finite non-negative or null")

    refine_raw = raw.get("refine_windows_hz", [])
    if refine_raw is None:
        refine_raw = []
    if not isinstance(refine_raw, list):
        raise ValueError("contract_mask.refine_windows_hz must be a list")
    validated_refine_windows: list[list[float]] = []
    for idx, win in enumerate(refine_raw):
        if isinstance(win, Mapping):
            f_lo = _strict_float(win["f_min_hz"], ctx=f"refine_windows_hz[{idx}].f_min_hz")
            f_hi = _strict_float(win["f_max_hz"], ctx=f"refine_windows_hz[{idx}].f_max_hz")
            w_val = _strict_float(win.get("weight", 1.0), ctx=f"refine_windows_hz[{idx}].weight")
        elif isinstance(win, (list, tuple)) and len(win) in (2, 3):
            f_lo = _strict_float(win[0], ctx=f"refine_windows_hz[{idx}][0]")
            f_hi = _strict_float(win[1], ctx=f"refine_windows_hz[{idx}][1]")
            w_val = _strict_float(
                win[2] if len(win) == 3 else 1.0, ctx=f"refine_windows_hz[{idx}][2]"
            )
        else:
            raise ValueError(
                f"contract_mask.refine_windows_hz[{idx}] must be [f_lo, f_hi, weight]"
            )
        if f_hi < f_lo:
            raise ValueError(f"contract_mask.refine_windows_hz[{idx}] has f_hi < f_lo")
        if w_val < 0.0:
            raise ValueError(
                f"contract_mask.refine_windows_hz[{idx}] weight must be non-negative"
            )
        validated_refine_windows.append([f_lo, f_hi, w_val])

    return {
        "schema_version": schema,
        "source": str(raw.get("source", "rfauto-contract")),
        "reference_impedance_ohm": ref_z0,
        "bands": validated_bands,
        "refine_windows_hz": validated_refine_windows,
        "fsi_window_hz": fsi_win,
    }


def compute_band_tau_abs(
    freqs_hz: np.ndarray,
    mask: Mapping[str, Any],
    default_tau_abs: float = 1e-3,
) -> np.ndarray:
    """Compute per-frequency ``tau_abs`` tightened inside spec bands and refinement windows."""
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    base = max(float(default_tau_abs), 1e-12)
    tau = np.full(freqs.size, base, dtype=np.float64)
    for band in mask.get("bands", []):
        f_min = float(band["f_min_hz"])
        f_max = float(band["f_max_hz"])
        weight = max(float(band.get("weight", 1.0)), 0.0)
        if weight <= 0.0:
            continue
        in_band = (freqs >= f_min) & (freqs <= f_max)
        if bool(np.any(in_band)):
            tightened = max(base / (1.0 + weight), 1e-12)
            tau[in_band] = np.minimum(tau[in_band], tightened)
    for win in mask.get("refine_windows_hz", []):
        if isinstance(win, Mapping):
            f_lo = float(win["f_min_hz"])
            f_hi = float(win["f_max_hz"])
            weight = max(float(win.get("weight", 1.0)), 0.0)
        else:
            f_lo = float(win[0])
            f_hi = float(win[1])
            weight = max(float(win[2]) if len(win) >= 3 else 1.0, 0.0)
        if weight <= 0.0:
            continue
        in_win = (freqs >= f_lo) & (freqs <= f_hi)
        if bool(np.any(in_win)):
            tightened = max(base / (1.0 + weight), 1e-12)
            tau[in_win] = np.minimum(tau[in_win], tightened)
    return tau


def evaluate_fsi_early_kill(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    mask: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate Iron-Law-9 frequency-shift-invariant (FSI) early-kill across an extended window.

    Never kills a high-Q candidate solely because its resonance shifted slightly outside a fixed
    in-band mask: computes the best-case worst-point margin over all contiguous sub-windows of
    width ``f_max - f_min`` inside ``[f_min - w, f_max + w]``.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    s_arr = np.asarray(s_matrix, dtype=np.complex128)
    if freqs.size == 0 or s_arr.ndim != 3 or s_arr.shape[0] != freqs.size:
        raise ValueError("Incompatible freqs_hz and s_matrix shapes for FSI early-kill")

    n_ports = int(s_arr.shape[1])
    bands = mask.get("bands", [])
    fsi_win_raw = mask.get("fsi_window_hz")
    explicit_win = float(fsi_win_raw) if fsi_win_raw is not None else None

    band_margins: list[float] = []
    window_used: float | None = None
    band_details: list[dict[str, Any]] = []

    for band in bands:
        metric = str(band.get("metric", "s_db"))
        unit = str(band.get("unit", _DEFAULT_UNIT_BY_METRIC.get(metric, "dB")))
        if metric not in ("s_db", "s_mag"):
            continue
        p_out = int(band.get("port_out", 1)) - 1
        p_in = int(band.get("port_in", 1)) - 1
        if p_out < 0 or p_out >= n_ports or p_in < 0 or p_in >= n_ports:
            continue

        f_min = float(band["f_min_hz"])
        f_max = float(band["f_max_hz"])
        bw = max(f_max - f_min, 0.0)
        pad = explicit_win if explicit_win is not None else 0.5 * bw
        window_used = pad if window_used is None else max(window_used, pad)
        ext_lo = f_min - pad
        ext_hi = f_max + pad

        idx_ext = np.flatnonzero((freqs >= ext_lo) & (freqs <= ext_hi))
        if idx_ext.size == 0:
            continue

        f_ext_raw = freqs[idx_ext]
        order_ext = np.argsort(f_ext_raw, kind="mergesort")
        f_ext = f_ext_raw[order_ext]
        s_mag_ext = np.abs(s_arr[idx_ext[order_ext], p_out, p_in])
        if metric == "s_mag" and unit == "linear":
            s_db = 20.0 * np.log10(np.maximum(s_mag_ext, 1e-30))
            limit_lin = float(band["limit"])
            limit_db = 20.0 * math.log10(max(limit_lin, 1e-30))
        else:
            s_db = 20.0 * np.log10(np.maximum(s_mag_ext, 1e-30))
            limit_db = float(
                band["limit_db"] if band.get("limit_db") is not None else band["limit"]
            )
        op = str(band.get("op", "<="))

        # Slide window of original band width `bw` across the extended FSI window
        best_margin: float | None = None
        if bw <= 0.0:
            margins = (limit_db - s_db) if op in ("<=", "<") else (s_db - limit_db)
            best_margin = float(np.max(margins))
        else:
            for i_start in range(f_ext.size):
                f_s = f_ext[i_start]
                f_e = f_s + bw
                if f_e > ext_hi + 1e-6 * max(bw, 1.0) and i_start > 0:
                    break
                sub_mask = (f_ext >= f_s) & (f_ext <= f_e + 1e-9 * max(bw, 1.0))
                if not bool(np.any(sub_mask)):
                    continue
                vals = s_db[sub_mask]
                margin = (
                    float(limit_db - np.max(vals))
                    if op in ("<=", "<")
                    else float(np.min(vals) - limit_db)
                )
                if best_margin is None or margin > best_margin:
                    best_margin = margin

        if best_margin is not None:
            band_margins.append(best_margin)
            band_details.append(
                {
                    "id": str(band.get("id", "")),
                    "fsi_margin_db": best_margin,
                    "limit_db": limit_db,
                    "op": op,
                }
            )

    if not band_margins:
        return {
            "should_prune": False,
            "min_margin_db": None,
            "window_hz": window_used,
            "derived": True,
            "shift_invariant": True,
            "bands": band_details,
        }

    min_margin = float(min(band_margins))
    return {
        "should_prune": bool(min_margin < 0.0),
        "min_margin_db": min_margin,
        "window_hz": window_used,
        "derived": True,
        "shift_invariant": True,
        "bands": band_details,
    }


def load_solver_hints(path_or_obj: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load and validate a §10 ``solver_hints.json`` advisory mapping."""
    if isinstance(path_or_obj, Mapping):
        raw = dict(path_or_obj)
    else:
        p = Path(path_or_obj)
        raw = json.loads(read_text_bom_safe(p))
        if not isinstance(raw, dict):
            raise ValueError(f"solver_hints at {p} must be a JSON object")
    merged_anchors: list[float] = []
    seen_anchors: set[float] = set()
    for key in ("seed_anchors_hz", "priority_anchor_freqs_hz"):
        for x in raw.get(key, []) or []:
            f_val = float(x)
            if math.isfinite(f_val) and f_val not in seen_anchors:
                seen_anchors.add(f_val)
                merged_anchors.append(f_val)

    refinement_bands: list[list[float]] = []
    for band in raw.get("refinement_bands_hz", []) or []:
        if isinstance(band, Mapping):
            f_lo = float(band["f_min_hz"])
            f_hi = float(band["f_max_hz"])
            if "weight" in band:
                refinement_bands.append([f_lo, f_hi, float(band["weight"])])
            else:
                refinement_bands.append([f_lo, f_hi])
        elif isinstance(band, (list, tuple)) and len(band) >= 2:
            refinement_bands.append([float(v) for v in band])

    suggested_tol_rel_raw = raw.get("suggested_tol_rel")
    suggested_tol_rel: float | None = None
    if suggested_tol_rel_raw is not None:
        tol_val = float(suggested_tol_rel_raw)
        if math.isfinite(tol_val) and tol_val > 0.0:
            suggested_tol_rel = tol_val

    return {
        "schema_version": str(raw.get("schema_version", "1.0")),
        "derived": coerce_bool(raw.get("derived", True), field="solver_hints.derived"),
        "not_a_solver_result": coerce_bool(
            raw.get("not_a_solver_result", True), field="solver_hints.not_a_solver_result"
        ),
        "template": str(raw.get("template", "")),
        "recommended_plugins": [str(x) for x in raw.get("recommended_plugins", [])],
        "seed_anchors_hz": merged_anchors,
        "refinement_bands_hz": refinement_bands,
        "suggested_tol_rel": suggested_tol_rel,
        "source_asset_ids": [str(x) for x in raw.get("source_asset_ids", [])],
    }


def apply_solver_hints(
    hints_or_path: str | Path | Mapping[str, Any],
    freqs_hz: np.ndarray,
    config: SolverConfig,
    *,
    insert_missing: bool = True,
) -> tuple[list[int] | None, SolverConfig, dict[str, Any]]:
    """Translate advisory ``solver_hints.json`` into initial anchor indices and opt-in flags.

    All S-parameters remain strictly computed by deterministic Maxwell solves with FP64 residual
    verification; unknown plugin names are ignored and reported transparently.

    When ``insert_missing=True`` and hint frequencies fall strictly between existing grid points,
    ``meta["augmented_freqs_hz"]`` contains the sorted grid with those suggested frequencies
    genuinely inserted (``meta["n_inserted_freqs"] > 0``) while preserving backward-compatible
    ``seed_indices`` against the input ``freqs_hz`` array.
    """
    hints = load_solver_hints(hints_or_path)
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size == 0:
        raise ValueError("apply_solver_hints requires non-empty freqs_hz")
    if not bool(np.all(np.isfinite(freqs))):
        raise ValueError("apply_solver_hints requires finite freqs_hz")
    f_lo = float(np.min(freqs))
    f_hi = float(np.max(freqs))
    f_tol = max(1.0e-9 * max(f_hi - f_lo, 1.0), 1.0e-3)

    seed_indices: list[int] = []
    inserted_freqs: list[float] = []
    for f_raw in hints["seed_anchors_hz"]:
        f_clamped = float(np.clip(f_raw, f_lo, f_hi))
        idx = int(np.argmin(np.abs(freqs - f_clamped)))
        if idx not in seed_indices:
            seed_indices.append(idx)
        if insert_missing and f_lo < f_raw < f_hi:
            dist = float(np.min(np.abs(freqs - f_raw)))
            if dist > f_tol and all(abs(f_raw - existing) > f_tol for existing in inserted_freqs):
                inserted_freqs.append(float(f_raw))

    if inserted_freqs:
        aug_freqs = np.sort(
            np.concatenate([freqs, np.asarray(inserted_freqs, dtype=np.float64)])
        )
        aug_seed_indices: list[int] = []
        for f_raw in hints["seed_anchors_hz"]:
            f_c = float(np.clip(f_raw, f_lo, f_hi))
            a_idx = int(np.argmin(np.abs(aug_freqs - f_c)))
            if a_idx not in aug_seed_indices:
                aug_seed_indices.append(a_idx)
        aug_seed_indices.sort()
    else:
        aug_freqs = freqs.copy()
        aug_seed_indices = list(seed_indices)

    valid_plugins: list[str] = []
    ignored_plugins: list[str] = []
    for pname in hints["recommended_plugins"]:
        if pname in PLUGIN_REGISTRY:
            valid_plugins.append(pname)
        else:
            ignored_plugins.append(pname)

    suggested_tol_rel: float | None = hints.get("suggested_tol_rel")
    new_gate = config.gate
    gate_changed = False
    if (
        suggested_tol_rel is not None
        and math.isfinite(float(suggested_tol_rel))
        and float(suggested_tol_rel) > 0.0
    ):
        tightened_tau = min(float(config.gate.tau_abs), float(suggested_tol_rel))
        if tightened_tau < float(config.gate.tau_abs):
            new_gate = GateConfig(
                tau_abs=tightened_tau,
                tau_res=config.gate.tau_res,
                symmetry_tol=config.gate.symmetry_tol,
            )
            gate_changed = True

    new_cfg = replace(config, gate=new_gate) if gate_changed else config

    meta: dict[str, Any] = {
        "applied": True,
        "derived": True,
        "not_a_solver_result": True,
        "template": hints["template"],
        "seed_anchor_indices": seed_indices,
        "seed_anchors_hz": [float(freqs[i]) for i in seed_indices],
        "n_inserted_freqs": len(inserted_freqs),
        "inserted_freqs_hz": sorted(inserted_freqs),
        "augmented_freqs_hz": [float(v) for v in aug_freqs],
        "augmented_seed_anchor_indices": aug_seed_indices,
        "refinement_bands_hz": hints["refinement_bands_hz"],
        "suggested_tol_rel": suggested_tol_rel,
        "recognized_plugins": valid_plugins,
        "ignored_plugins": ignored_plugins,
        "source_asset_ids": hints["source_asset_ids"],
    }
    return (seed_indices if seed_indices else None), new_cfg, meta


def evaluate_hb_contract_mask(
    f0_hz: float,
    metrics: Mapping[str, Any],
    mask_or_path: str | Path | Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate a `contract_mask.json` honestly against single-tone HB scalar metrics.

    - Checks `f0_hz` lies within each band's `[f_min_hz, f_max_hz]`.
    - Records unmatched bands (e.g. linear `s_db` bands or out-of-band frequencies).
    - NEVER reports `all_passed: True` when zero bands matched (`status: "out_of_scope"`,
      `all_passed: None`).
    """
    mask_obj = load_contract_mask(mask_or_path)
    f0 = float(f0_hz)
    checks: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for b in mask_obj.get("bands", []):
        bid = str(b.get("id", ""))
        metric_k = str(b.get("metric", "s_db"))
        f_lo = float(b["f_min_hz"])
        f_hi = float(b["f_max_hz"])
        if not (f_lo <= f0 <= f_hi):
            unmatched.append(
                {
                    "id": bid,
                    "metric": metric_k,
                    "reason": "f0_out_of_band",
                }
            )
            continue
        actual_v = metrics.get(metric_k)
        if actual_v is None or not isinstance(actual_v, (int, float)):
            unmatched.append(
                {
                    "id": bid,
                    "metric": metric_k,
                    "reason": "metric_not_available_on_hb",
                }
            )
            continue
        lim_v = float(b["limit_db"])
        op_v = str(b.get("op", ">="))
        margin_v = (
            (lim_v - float(actual_v)) if op_v in ("<=", "<") else (float(actual_v) - lim_v)
        )
        checks.append(
            {
                "id": bid,
                "metric": metric_k,
                "value": float(actual_v),
                "limit_db": lim_v,
                "op": op_v,
                "margin_db": round(margin_v, 4),
                "passed": bool(margin_v >= 0.0),
            }
        )

    if not checks:
        return {
            "schema_version": "1.0",
            "applied": True,
            "status": "out_of_scope",
            "all_passed": None,
            "checks": [],
            "unmatched_bands": unmatched,
        }
    all_ok = all(bool(c["passed"]) for c in checks)
    return {
        "schema_version": "1.0",
        "applied": True,
        "status": "pass" if all_ok else "fail",
        "all_passed": all_ok,
        "checks": checks,
        "unmatched_bands": unmatched,
    }


__all__ = [
    "apply_solver_hints",
    "compute_band_tau_abs",
    "evaluate_fsi_early_kill",
    "evaluate_hb_contract_mask",
    "load_contract_mask",
    "load_solver_hints",
]
