"""Contract-guided dynamic tolerances, FSI shift-invariant early-kill, and optional solver hints.

Consumes neutral §10 interchange JSON files (``contract_mask.json`` and ``solver_hints.json``)
with zero cross-repository imports. All S-parameters remain strictly computed by deterministic
Maxwell/Helmholtz solves with FP64 residual verification.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.config import SolverConfig
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY


def load_contract_mask(path_or_obj: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load and validate a §10 ``contract_mask.json`` specification."""
    if isinstance(path_or_obj, Mapping):
        raw = dict(path_or_obj)
    else:
        p = Path(path_or_obj)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"contract_mask at {p} must be a JSON object")

    schema = str(raw.get("schema_version", "1.0"))
    if schema != "1.0":
        raise ValueError(f"Unsupported contract_mask schema_version {schema!r}; expected '1.0'")

    bands_raw = raw.get("bands")
    if not isinstance(bands_raw, list):
        raise ValueError("contract_mask must contain a 'bands' list")

    validated_bands: list[dict[str, Any]] = []
    for idx, band in enumerate(bands_raw):
        if not isinstance(band, Mapping):
            raise ValueError(f"contract_mask.bands[{idx}] must be a mapping")
        f_min = float(band["f_min_hz"])
        f_max = float(band["f_max_hz"])
        if f_max < f_min:
            raise ValueError(f"contract_mask.bands[{idx}] has f_max_hz < f_min_hz")
        port_out = int(band.get("port_out", 1))
        port_in = int(band.get("port_in", 1))
        if port_out < 1 or port_in < 1:
            raise ValueError(f"contract_mask.bands[{idx}] ports must be 1-based positive integers")
        op = str(band.get("op", "<="))
        if op not in ("<=", ">=", "<", ">"):
            raise ValueError(f"contract_mask.bands[{idx}] unsupported op {op!r}")
        weight = float(band.get("weight", 1.0))
        if weight < 0.0:
            raise ValueError(f"contract_mask.bands[{idx}] weight must be non-negative")
        validated_bands.append(
            {
                "id": str(band.get("id", f"band_{idx}")),
                "f_min_hz": f_min,
                "f_max_hz": f_max,
                "metric": str(band.get("metric", "s_db")),
                "port_out": port_out,
                "port_in": port_in,
                "op": op,
                "limit_db": float(band["limit_db"]),
                "weight": weight,
            }
        )

    fsi_win_raw = raw.get("fsi_window_hz")
    fsi_win: float | None = None
    if fsi_win_raw is not None:
        fsi_win = float(fsi_win_raw)
        if fsi_win < 0.0:
            raise ValueError("contract_mask.fsi_window_hz must be non-negative or null")

    return {
        "schema_version": "1.0",
        "source": str(raw.get("source", "rfauto-contract")),
        "bands": validated_bands,
        "fsi_window_hz": fsi_win,
    }


def compute_band_tau_abs(
    freqs_hz: np.ndarray,
    mask: Mapping[str, Any],
    default_tau_abs: float = 1e-3,
) -> np.ndarray:
    """Compute per-frequency ``tau_abs`` tightened inside contract specification bands."""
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
        if metric != "s_db":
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

        f_ext = freqs[idx_ext]
        s_db = 20.0 * np.log10(np.maximum(np.abs(s_arr[idx_ext, p_out, p_in]), 1e-30))
        limit_db = float(band["limit_db"])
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
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"solver_hints at {p} must be a JSON object")
    return {
        "schema_version": str(raw.get("schema_version", "1.0")),
        "derived": bool(raw.get("derived", True)),
        "not_a_solver_result": bool(raw.get("not_a_solver_result", True)),
        "template": str(raw.get("template", "")),
        "recommended_plugins": [str(x) for x in raw.get("recommended_plugins", [])],
        "seed_anchors_hz": [float(x) for x in raw.get("seed_anchors_hz", [])],
        "source_asset_ids": [str(x) for x in raw.get("source_asset_ids", [])],
    }


def apply_solver_hints(
    hints_or_path: str | Path | Mapping[str, Any],
    freqs_hz: np.ndarray,
    config: SolverConfig,
) -> tuple[list[int] | None, SolverConfig, dict[str, Any]]:
    """Translate advisory ``solver_hints.json`` into initial anchor indices and opt-in flags.

    All S-parameters remain strictly computed by deterministic Maxwell solves with FP64 residual
    verification; unknown plugin names are ignored and reported transparently.
    """
    hints = load_solver_hints(hints_or_path)
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])

    seed_indices: list[int] = []
    for f_raw in hints["seed_anchors_hz"]:
        f_clamped = float(np.clip(f_raw, f_lo, f_hi))
        idx = int(np.argmin(np.abs(freqs - f_clamped)))
        if idx not in seed_indices:
            seed_indices.append(idx)

    valid_plugins: list[str] = []
    ignored_plugins: list[str] = []
    for pname in hints["recommended_plugins"]:
        if pname in PLUGIN_REGISTRY:
            valid_plugins.append(pname)
        else:
            ignored_plugins.append(pname)

    if valid_plugins:
        new_flags = config.plugins.with_enabled(*valid_plugins)
        new_cfg = SolverConfig(
            backend=config.backend,
            anchor_precision=config.anchor_precision,
            outer_tol=config.outer_tol,
            max_restart_m=config.max_restart_m,
            recycle_k=config.recycle_k,
            enable_symmetry_folding=config.enable_symmetry_folding,
            enable_parallel_subspaces=config.enable_parallel_subspaces,
            enable_reduced_basis=config.enable_reduced_basis,
            enable_mla_latent=config.enable_mla_latent,
            enable_srht_prescreen=config.enable_srht_prescreen,
            hermite_order=config.hermite_order,
            speculative_k=config.speculative_k,
            max_reduced_basis=config.max_reduced_basis,
            max_anchors=config.max_anchors,
            gate=config.gate,
            roofline=config.roofline,
            plugins=new_flags,
        )
    else:
        new_cfg = config

    meta: dict[str, Any] = {
        "applied": True,
        "derived": True,
        "not_a_solver_result": True,
        "template": hints["template"],
        "seed_anchor_indices": seed_indices,
        "seed_anchors_hz": [float(freqs[i]) for i in seed_indices],
        "enabled_plugins": valid_plugins,
        "ignored_plugins": ignored_plugins,
        "source_asset_ids": hints["source_asset_ids"],
    }
    return (seed_indices if seed_indices else None), new_cfg, meta


__all__ = [
    "apply_solver_hints",
    "compute_band_tau_abs",
    "evaluate_fsi_early_kill",
    "load_contract_mask",
    "load_solver_hints",
]
