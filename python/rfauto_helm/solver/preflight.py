"""Fast (`< 20 ms`) read-only `--dry-run` preflight validator & spatial slit detector.

Performs zero meshing and zero sparse factorization:
1. Catches common LLM unit blunders (GHz-as-Hz, Hz-as-GHz, mm-as-m, invalid eps_r / tan_delta).
2. Inspects `LayoutDesignIR`, inline geometry dicts, or `--layout-file` polygons directly for
   Top-5 smallest non-adjacent gaps / sub-micron slits with exact `(x_m, z_m)` coordinates.
3. Checks port attachment against conductor footprints.
4. Estimates DOF count, peak RAM (`estimate_peak_memory`), wall-clock tier, and fast-path plugins.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.io.text_io import read_text_bom_safe
from rfauto_helm.plugins_registry import ProblemDescriptor, recommend_plugins
from rfauto_helm.solver.memory_estimator import estimate_peak_memory


def _point_to_segments_min_dist(
    pts: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(dist, closest_idx)` from each point `(P, 2)` to segments `(S, 2)->(S, 2)`."""
    if pts.shape[0] == 0 or seg_a.shape[0] == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    # Chunk to avoid large allocations on complex boards while keeping vectorized speed
    p_count = pts.shape[0]
    min_d = np.full(p_count, np.inf, dtype=np.float64)
    min_i = np.zeros(p_count, dtype=np.int64)
    ab = seg_b - seg_a  # (S, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (S,)
    safe_len2 = np.where(ab_len2 > 1.0e-30, ab_len2, 1.0)
    chunk = 64
    for s0 in range(0, seg_a.shape[0], chunk):
        s1 = min(seg_a.shape[0], s0 + chunk)
        a_c = seg_a[s0:s1]  # (C, 2)
        ab_c = ab[s0:s1]  # (C, 2)
        l2_c = safe_len2[s0:s1]  # (C,)
        # (P, C, 2)
        ap = pts[:, None, :] - a_c[None, :, :]
        t = np.sum(ap * ab_c[None, :, :], axis=2) / l2_c[None, :]
        np.clip(t, 0.0, 1.0, out=t)
        proj = a_c[None, :, :] + t[:, :, None] * ab_c[None, :, :]
        d2 = np.sum((pts[:, None, :] - proj) ** 2, axis=2)
        c_idx = np.argmin(d2, axis=1)
        c_d2 = d2[np.arange(p_count), c_idx]
        c_d = np.sqrt(c_d2)
        better = c_d < min_d
        min_d[better] = c_d[better]
        min_i[better] = s0 + c_idx[better]
    return min_d, min_i


def _point_in_rect(
    x: float, z: float, x0: float, x1: float, z0: float, z1: float, tol: float
) -> bool:
    return (x0 - tol <= x <= x1 + tol) and (z0 - tol <= z <= z1 + tol)


def _load_layout_ir_readonly(
    layout_file: str | Path | None,
    spec: Mapping[str, Any] | None,
) -> Any | None:
    """Fast read-only loader returning a `LayoutDesignIR` without running boolean meshing."""
    from rfauto_helm.io.layout_ir import LayoutDesignIR, StackupLayer

    if layout_file is not None:
        lp = Path(layout_file)
        if not lp.exists():
            return None
        suf = lp.suffix.lower() if lp.is_file() else ""
        if suf == ".json":
            raw = json.loads(read_text_bom_safe(lp))
            if isinstance(raw, dict) and "x_span_m" in raw and "z_span_m" in raw:
                return LayoutDesignIR.from_json(json.dumps(raw))
        elif suf == ".kicad_pcb":
            from rfauto_helm.io.importers.kicad import import_kicad_pcb_to_layout_ir

            layers_raw = spec.get("layers") if spec else None
            layers = [StackupLayer(**ly) for ly in layers_raw] if layers_raw else None
            raw_map = spec.get("layer_y_map") if spec else None
            str_map = (
                {str(k): float(v) for k, v in raw_map.items()}
                if isinstance(raw_map, Mapping)
                else None
            )
            margin_x_m = float(spec.get("margin_x_m", 0.002)) if spec else 0.002
            return import_kicad_pcb_to_layout_ir(
                lp,
                str_map,
                layers,
                name=lp.stem,
                margin_x_m=margin_x_m,
                clean_boolean=False,
            )
        elif suf in (".xml", ".cvg", ".ipc2581"):
            from rfauto_helm.io.importers.ipc2581 import import_ipc2581_to_layout_ir

            return import_ipc2581_to_layout_ir(lp, clean_boolean=False)
        elif suf in (".gds", ".gdsii", ".oas", ".oasis"):
            from rfauto_helm.io.layout_importers import load_any_layout_or_cam_to_ir

            return load_any_layout_or_cam_to_ir(lp, name=lp.stem)
        return None

    if spec is None:
        return None
    if isinstance(spec.get("layout_ir"), LayoutDesignIR):
        return spec["layout_ir"]
    if isinstance(spec.get("layout_ir"), Mapping):
        return LayoutDesignIR.from_json(json.dumps(dict(spec["layout_ir"])))
    if "x_span_m" in spec and "z_span_m" in spec and ("traces" in spec or "trace_polys" in spec):
        ir_keys = (
            "name",
            "x_span_m",
            "z_span_m",
            "layers",
            "traces",
            "vias",
            "trace_polys",
            "antipads",
            "keepouts",
            "dielectric_cutouts",
            "lumped_elements",
            "ports",
        )
        subset = {k: spec[k] for k in ir_keys if k in spec}
        subset.setdefault("name", "inline_preflight_ir")
        subset.setdefault("layers", [{"name": "sub", "y_bot_m": 0.0, "y_top_m": 5.08e-4}])
        return LayoutDesignIR.from_json(json.dumps(subset))
    return None


def analyze_layout_spatial_health(
    ir: Any,
    *,
    max_gaps: int = 5,
    max_features: int = 120,
    port_attach_tol_um: float = 100.0,
) -> dict[str, Any]:
    """Read-only spatial slit / gap & port attachment audit on a `LayoutDesignIR` (`< 20 ms`)."""
    t0 = time.perf_counter()
    x_span = float(ir.x_span_m)
    z_span = float(ir.z_span_m)

    # Collect polygons grouped by quantized copper layer y (1 nm bin)
    by_layer: dict[int, list[tuple[str, np.ndarray]]] = {}
    all_features: list[tuple[str, np.ndarray]] = []
    rects_xz: list[tuple[float, float, float, float]] = []

    for tr in getattr(ir, "traces", ()) or ():
        x0, x1 = float(tr.x_min_m), float(tr.x_max_m)
        z0, z1 = float(tr.z_min_m), float(tr.z_max_m)
        loop = np.asarray([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], dtype=np.float64)
        yk = round(float(tr.y_m) * 1.0e9)
        by_layer.setdefault(yk, []).append((str(tr.name), loop))
        all_features.append((str(tr.name), loop))
        rects_xz.append((min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1)))

    for tp in getattr(ir, "trace_polys", ()) or ():
        raw_v = getattr(tp, "vertices_xz_m", ()) or ()
        if len(raw_v) >= 2:
            loop = np.asarray([(float(p[0]), float(p[1])) for p in raw_v], dtype=np.float64)
            yk = round(float(tp.y_m) * 1.0e9)
            by_layer.setdefault(yk, []).append((str(tp.name), loop))
            all_features.append((str(tp.name), loop))
            rects_xz.append(
                (
                    float(np.min(loop[:, 0])),
                    float(np.max(loop[:, 0])),
                    float(np.min(loop[:, 1])),
                    float(np.max(loop[:, 1])),
                )
            )
        for ci, cut in enumerate(getattr(tp, "cutouts_xz_m", ()) or ()):
            if len(cut) >= 2:
                cloop = np.asarray([(float(p[0]), float(p[1])) for p in cut], dtype=np.float64)
                yk = round(float(tp.y_m) * 1.0e9)
                by_layer.setdefault(yk, []).append((f"{tp.name}:cut{ci}", cloop))

    gaps: list[dict[str, Any]] = []
    # 1. Feature vertices vs outer domain walls [0, x_span] x [0, z_span]
    for name, loop in all_features[:max_features]:
        xs = loop[:, 0]
        zs = loop[:, 1]
        for idx in range(loop.shape[0]):
            x = float(xs[idx])
            z = float(zs[idx])
            candidates = (
                ("wall_x_min", x),
                ("wall_x_max", x_span - x),
                ("wall_z_min", z),
                ("wall_z_max", z_span - z),
            )
            for wall_name, dist_m in candidates:
                if 1.0e-12 < dist_m < 5.0e-4:
                    gaps.append(
                        {
                            "gap_um": round(dist_m * 1.0e6, 6),
                            "x_m": x,
                            "z_m": z,
                            "kind": "wall_slit",
                            "feature_a": name,
                            "feature_b": wall_name,
                        }
                    )

    # Vias vs outer domain walls
    for via in (getattr(ir, "vias", ()) or ())[:max_features]:
        vx = float(via.x_m)
        vz = float(via.z_m)
        vr = float(via.radius_m)
        wall_dists = (
            ("wall_x_min", vx - vr),
            ("wall_x_max", x_span - (vx + vr)),
            ("wall_z_min", vz - vr),
            ("wall_z_max", z_span - (vz + vr)),
        )
        for wall_name, dist_m in wall_dists:
            if 1.0e-12 < dist_m < 5.0e-4:
                gaps.append(
                    {
                        "gap_um": round(dist_m * 1.0e6, 6),
                        "x_m": vx,
                        "z_m": vz,
                        "kind": "via_wall_slit",
                        "feature_a": str(via.name),
                        "feature_b": wall_name,
                    }
                )

    # 2. Non-adjacent polygon-to-polygon gaps AND single-polygon self-slits on the same copper layer
    for yk, feats in by_layer.items():
        layer_lbl = f"y={yk * 1.0e-3:.3f}um"
        m = min(len(feats), max_features)
        # 2a. Single-polygon non-adjacent edge self-slits (e.g., narrow U-shape slot)
        for nm_i, lp_i in feats[:m]:
            n_v = lp_i.shape[0]
            if n_v < 4:
                continue
            sa_i = lp_i
            sb_i = np.roll(lp_i, -1, axis=0)
            best_self: tuple[float, float, float] | None = None
            for vi in range(n_v):
                p_vi = lp_i[vi : vi + 1]
                # Exclude the 2 edges incident to vertex vi
                prev_e = (vi - 1) % n_v
                keep_mask = np.ones(n_v, dtype=bool)
                keep_mask[vi] = False
                keep_mask[prev_e] = False
                if not np.any(keep_mask):
                    continue
                ds, _ = _point_to_segments_min_dist(p_vi, sa_i[keep_mask], sb_i[keep_mask])
                dv = float(ds[0])
                if 1.0e-12 < dv < 5.0e-4 and (best_self is None or dv < best_self[0]):
                    best_self = (dv, float(lp_i[vi, 0]), float(lp_i[vi, 1]))
            if best_self is not None:
                gaps.append(
                    {
                        "gap_um": round(best_self[0] * 1.0e6, 6),
                        "x_m": best_self[1],
                        "z_m": best_self[2],
                        "layer": layer_lbl,
                        "kind": "self_slit",
                        "feature_a": nm_i,
                        "feature_b": nm_i,
                    }
                )
        if m < 2:
            continue
        # 2b. Precompute bboxes and edge arrays for distinct polygon pairs
        bboxes = [
            (
                float(np.min(lp[:, 0])),
                float(np.max(lp[:, 0])),
                float(np.min(lp[:, 1])),
                float(np.max(lp[:, 1])),
            )
            for _nm, lp in feats[:m]
        ]
        for i in range(m):
            nm_i, lp_i = feats[i]
            bx0, bx1, bz0, bz1 = bboxes[i]
            sa_i = lp_i
            sb_i = np.roll(lp_i, -1, axis=0)
            for j in range(i + 1, m):
                nm_j, lp_j = feats[j]
                cx0, cx1, cz0, cz1 = bboxes[j]
                # Fast bbox lower-bound skip (ignore pairs > 500 um apart)
                dx = max(0.0, cx0 - bx1, bx0 - cx1)
                dz = max(0.0, cz0 - bz1, bz0 - cz1)
                if dx * dx + dz * dz > (5.0e-4) ** 2:
                    continue
                sa_j = lp_j
                sb_j = np.roll(lp_j, -1, axis=0)
                d_ij, _ = _point_to_segments_min_dist(lp_i, sa_j, sb_j)
                d_ji, _ = _point_to_segments_min_dist(lp_j, sa_i, sb_i)
                best_pair: tuple[float, float, float] | None = None
                for k_idx, d_val in enumerate(d_ij):
                    dv = float(d_val)
                    if 1.0e-12 < dv < 5.0e-4 and (best_pair is None or dv < best_pair[0]):
                        best_pair = (dv, float(lp_i[k_idx, 0]), float(lp_i[k_idx, 1]))
                for k_idx, d_val in enumerate(d_ji):
                    dv = float(d_val)
                    if 1.0e-12 < dv < 5.0e-4 and (best_pair is None or dv < best_pair[0]):
                        best_pair = (dv, float(lp_j[k_idx, 0]), float(lp_j[k_idx, 1]))
                if best_pair is not None:
                    gaps.append(
                        {
                            "gap_um": round(best_pair[0] * 1.0e6, 6),
                            "x_m": best_pair[1],
                            "z_m": best_pair[2],
                            "layer": layer_lbl,
                            "kind": "poly_gap",
                            "feature_a": nm_i,
                            "feature_b": nm_j,
                        }
                    )

    # Deduplicate near-identical gap coordinates and take Top-K smallest
    gaps.sort(key=lambda g: float(g["gap_um"]))
    deduped: list[dict[str, Any]] = []
    for g in gaps:
        dup = False
        for kept in deduped:
            if (
                kept["feature_a"] == g["feature_a"]
                and kept["feature_b"] == g["feature_b"]
                and abs(kept["gap_um"] - g["gap_um"]) < 1.0e-4
            ):
                dup = True
                break
        if not dup:
            g.setdefault("layer", "ALL")
            deduped.append(g)
        if len(deduped) >= max_gaps:
            break

    # 3. Port attachment check
    tol_m = float(port_attach_tol_um) * 1.0e-6
    port_status: list[dict[str, Any]] = []
    seg_as = []
    seg_bs = []
    for _nm, lp in all_features[:max_features]:
        seg_as.append(lp)
        seg_bs.append(np.roll(lp, -1, axis=0))
    all_sa = np.vstack(seg_as) if seg_as else np.empty((0, 2), dtype=np.float64)
    all_sb = np.vstack(seg_bs) if seg_bs else np.empty((0, 2), dtype=np.float64)
    for p in getattr(ir, "ports", ()) or ():
        px, pz = float(p.signal_xz_m[0]), float(p.signal_xz_m[1])
        inside = any(_point_in_rect(px, pz, r[0], r[1], r[2], r[3], tol_m) for r in rects_xz)
        dist_m = 0.0
        if not inside and all_sa.shape[0] > 0:
            ds, _ = _point_to_segments_min_dist(
                np.asarray([[px, pz]], dtype=np.float64), all_sa, all_sb
            )
            dist_m = float(ds[0])
            inside = dist_m <= tol_m
        pid = int(getattr(p, "port_id", 0))
        port_status.append(
            {
                "port": pid,
                "name": str(getattr(p, "name", "")),
                "attached": bool(inside),
                "reason": "edge_snap_ok" if inside else "detached_from_conductor",
                "distance_to_conductor_um": round(dist_m * 1.0e6, 3),
            }
        )

    has_sub_micron = any(1.0e-3 < float(g["gap_um"]) < 1.0 for g in deduped)
    min_gap_um = float(deduped[0]["gap_um"]) if deduped else None
    return {
        "x_span_m": x_span,
        "z_span_m": z_span,
        "n_features_checked": len(all_features),
        "min_gap_um": min_gap_um,
        "top_slits": deduped,
        "port_attachments": port_status,
        "has_sub_micron_slit": bool(has_sub_micron),
        "elapsed_ms": round((time.perf_counter() - t0) * 1.0e3, 3),
    }


def _try_real_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _try_exact_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return None
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _check_units_and_bounds(
    spec: Mapping[str, Any],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Fast unit magnitude & physical sanity checks catching LLM unit blunders."""
    errors: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _err(code: str, field: str, received: Any, expected: str, remediation: str) -> None:
        errors.append(
            {
                "error_code": code,
                "field": field,
                "received": received,
                "expected": expected,
                "remediation": remediation,
            }
        )
        checks.append({"field": field, "status": "error", "value": received, "code": code})

    f_start = spec.get("f_start_hz", spec.get("f_start"))
    f_stop = spec.get("f_stop_hz", spec.get("f_stop"))
    if f_start is not None and f_stop is not None:
        fs = _try_real_float(f_start)
        fe = _try_real_float(f_stop)
        if fs is None or fe is None:
            _err(
                "INVALID_FREQ_RANGE",
                "f_start_hz/f_stop_hz",
                [f_start, f_stop],
                "finite real numbers in Hz",
                "Pass numeric frequencies in Hz (e.g. f_start_hz=1e9, f_stop_hz=10e9).",
            )
        else:
            ok_f = True
            if 0.0 < fs < 1.0e4 and not (fs == 0.0 and fe >= 1.0e6):
                ok_f = False
                _err(
                    "UNIT_BLUNDER_FREQ_HZ",
                    "f_start_hz",
                    fs,
                    ">= 1e4 Hz (or 0.0 for DC)",
                    "Frequencies appear to be in GHz instead of Hz; multiply by 1e9.",
                )
            if 0.0 < fe < 1.0e4:
                ok_f = False
                _err(
                    "UNIT_BLUNDER_FREQ_HZ",
                    "f_stop_hz",
                    fe,
                    ">= 1e4 Hz",
                    "f_stop_hz appears to be in GHz instead of Hz; multiply by 1e9.",
                )
            if fs < 0.0 or fe <= fs:
                ok_f = False
                _err(
                    "INVALID_FREQ_RANGE",
                    "f_start_hz/f_stop_hz",
                    [fs, fe],
                    "0 <= f_start_hz < f_stop_hz",
                    "Ensure f_start_hz >= 0 and f_stop_hz > f_start_hz.",
                )
            if ok_f:
                checks.append({"field": "f_start_hz", "status": "ok", "value": fs, "unit": "Hz"})
                checks.append({"field": "f_stop_hz", "status": "ok", "value": fe, "unit": "Hz"})

    if "n_freqs" in spec and spec["n_freqs"] is not None:
        nf = _try_exact_int(spec["n_freqs"])
        if nf is None or nf < 2:
            _err(
                "INVALID_N_FREQS",
                "n_freqs",
                spec["n_freqs"],
                "integer >= 2",
                "Set n_freqs >= 2 (e.g. 21 or 51).",
            )
        else:
            checks.append({"field": "n_freqs", "status": "ok", "value": nf, "unit": "count"})

    for key in ("sub_height_m", "sub_h_m", "air_height_m"):
        if key in spec and spec[key] is not None:
            val = _try_real_float(spec[key])
            if val is None or val <= 0.0:
                _err(
                    "INVALID_LENGTH_M",
                    key,
                    spec[key],
                    "> 0.0 m",
                    f"Set {key} to a positive thickness in meters (e.g. 0.000508 for 20 mil).",
                )
            elif key in ("sub_height_m", "sub_h_m") and val > 0.2:
                _err(
                    "UNIT_BLUNDER_LENGTH_M",
                    key,
                    val,
                    "<= 0.2 m",
                    f"{key}={val} looks like mm/mil instead of meters; "
                    "convert to meters (e.g. 0.508e-3).",
                )
            else:
                checks.append({"field": key, "status": "ok", "value": val, "unit": "m"})

    for key in ("eps_r", "eps_r_sub"):
        if key in spec and spec[key] is not None:
            val = _try_real_float(spec[key])
            if val is None or val <= 0.0:
                _err(
                    "INVALID_EPS_R",
                    key,
                    spec[key],
                    "> 0.0",
                    f"Relative permittivity {key} must be strictly positive (typically 1.0..15.0).",
                )
            else:
                checks.append({"field": key, "status": "ok", "value": val, "unit": "1"})

    for key in ("tan_delta", "tan_delta_sub"):
        if key in spec and spec[key] is not None:
            val = _try_real_float(spec[key])
            if val is None or val < 0.0:
                _err(
                    "INVALID_TAN_DELTA",
                    key,
                    spec[key],
                    ">= 0.0",
                    f"Loss tangent {key} must be non-negative (passive medium).",
                )
            else:
                checks.append({"field": key, "status": "ok", "value": val, "unit": "1"})

    if "f0_ghz" in spec and spec["f0_ghz"] is not None:
        f0g = _try_real_float(spec["f0_ghz"])
        if f0g is None or f0g <= 0.0:
            _err(
                "UNIT_BLUNDER_F0_GHZ",
                "f0_ghz",
                spec["f0_ghz"],
                "0 < f0_ghz <= 1e5",
                "Specify f0_ghz in GHz (e.g. 3.5 for 3.5 GHz).",
            )
        elif f0g > 1.0e5:
            _err(
                "UNIT_BLUNDER_F0_GHZ",
                "f0_ghz",
                f0g,
                "<= 1e5 GHz",
                "f0_ghz appears to be in Hz instead of GHz; divide by 1e9.",
            )
        else:
            checks.append({"field": "f0_ghz", "status": "ok", "value": f0g, "unit": "GHz"})
            if mode == "hb" and f0g > 300.0:
                warnings.append(
                    f"High f0_ghz={f0g} GHz (>300 GHz sub-THz regime); verify model validity."
                )

    if "n_harmonics" in spec and spec["n_harmonics"] is not None:
        nh = _try_exact_int(spec["n_harmonics"])
        if nh is None or nh < 1:
            _err(
                "INVALID_N_HARMONICS",
                "n_harmonics",
                spec["n_harmonics"],
                "integer >= 1",
                "Set n_harmonics >= 1 (typically 3..7).",
            )
        else:
            checks.append({"field": "n_harmonics", "status": "ok", "value": nh, "unit": "count"})

    return errors, checks, warnings


def _estimate_dofs(mode: str, spec: Mapping[str, Any], ir: Any | None) -> tuple[int, int]:
    """Return `(est_n_dofs, est_nnz)` heuristic without assembling or meshing."""
    if ir is not None:
        n_feat = len(getattr(ir, "traces", ()) or ()) + len(getattr(ir, "trace_polys", ()) or ())
        n_layers = max(1, len(getattr(ir, "layers", ()) or ()))
        base = max(600, n_feat * 350 * n_layers)
        if mode == "board":
            est = int(min(25_000, max(400, base // 2)))
            return est, est * 20
        return int(base), int(base * 24)
    if mode == "hb":
        nh = _try_exact_int(spec.get("n_harmonics")) or 5
        case_hb = str(spec.get("case", ""))
        hb_em_dofs = 2400 if case_hb in {
            "diode_mixer_match",
            "hemt_pa_match",
            "doherty_pa_match",
            "balanced_pa_match",
        } else 0
        hb_jac = max(12, 4 * (2 * nh + 1))
        est = max(hb_jac, hb_em_dofs)
        return est, (est * 20 if hb_em_dofs > 0 else hb_jac * hb_jac)
    if mode == "board":
        case = str(spec.get("case", "microstrip_50ohm"))
        est = 4200 if "diff" in case or "cpwg" in case or "filter" in case else 2400
        return est, est * 20
    # 3D geom or case
    arch = str(spec.get("archetype") or spec.get("case") or "")
    nx = int(spec.get("nx") or 4)
    ny = int(spec.get("ny") or 2)
    nz = int(spec.get("nz") or 6)
    if arch == "patch_antenna":
        est = 12_000
    elif arch in ("rect_waveguide_iris", "wr90_3d_fem", "parallel_plate_3d"):
        est = max(800, nx * ny * nz * 60)
    else:
        est = 6000
    return est, est * 24


def _wall_clock_tier(est_dofs: int, n_freqs: int, mode: str) -> str:
    if mode == "hb":
        return "instant" if n_freqs <= 1 else "fast"
    score = est_dofs * max(1, n_freqs // 10)
    if score < 5_000:
        return "instant"
    if score < 40_000:
        return "fast"
    if score < 250_000:
        return "medium"
    return "heavy"


def preflight_spec(
    spec: Mapping[str, Any] | None = None,
    *,
    mode: str = "auto",
    layout_file: str | None = None,
    max_rss_mb: float | None = None,
) -> dict[str, Any]:
    """Run `< 20 ms` read-only preflight validation, slit detection & RAM/time estimation."""
    t0 = time.perf_counter()
    sp = dict(spec) if spec is not None else {}
    eff_mode = str(mode or "auto").lower()
    if eff_mode == "auto":
        if "f0_ghz" in sp or "n_harmonics" in sp or sp.get("mode") in ("hb", "hb_load_pull"):
            eff_mode = "hb"
        elif "archetype" in sp or "layout_ir" in sp:
            eff_mode = "geom"
        else:
            eff_mode = "board"

    errors, unit_checks, warnings = _check_units_and_bounds(sp, eff_mode)

    ir: Any | None = None
    spatial_health: dict[str, Any] | None = None
    if layout_file is not None or "layout_ir" in sp or ("x_span_m" in sp and "z_span_m" in sp):
        try:
            ir = _load_layout_ir_readonly(layout_file, sp)
            if ir is not None:
                spatial_health = analyze_layout_spatial_health(ir)
                if spatial_health["has_sub_micron_slit"]:
                    top_g = spatial_health["top_slits"][0]
                    warnings.append(
                        f"sub_micron_slit_detected: {top_g['gap_um']:.3f} um at "
                        f"({top_g['x_m']:.6f}, {top_g['z_m']:.6f})"
                    )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Spatial preflight skipped: {type(exc).__name__}: {exc}")

    est_dofs, est_nnz = _estimate_dofs(eff_mode, sp, ir)
    mem_est = estimate_peak_memory(est_dofs, nnz=est_nnz)
    mem_dict = mem_est.to_dict()
    if max_rss_mb is not None:
        mem_dict["budget_mb"] = float(max_rss_mb)
        mem_dict["within_budget"] = bool(mem_est.est_peak_total_mb <= float(max_rss_mb))
        if not mem_dict["within_budget"]:
            errors.append(
                {
                    "error_code": "MEMORY_BUDGET_EXCEEDED",
                    "field": "max_rss_mb",
                    "received": round(mem_est.est_peak_total_mb, 3),
                    "expected": f"<= {float(max_rss_mb):.1f} MiB",
                    "remediation": (
                        " ".join(mem_est.recommendations)
                        or "Lower mesh resolution, enable --ooc, or raise --max-rss-mb."
                    ),
                }
            )

    n_freqs_raw = _try_exact_int(sp.get("n_freqs"))
    n_freqs = n_freqs_raw if n_freqs_raw is not None and n_freqs_raw >= 1 else (
        1 if eff_mode == "hb" else 21
    )
    tier = _wall_clock_tier(est_dofs, n_freqs, eff_mode)

    f_min_val = _try_real_float(sp.get("f_start_hz") or sp.get("f_start"))
    f_max_val = _try_real_float(sp.get("f_stop_hz") or sp.get("f_stop"))
    f_min_safe = max(0.0, f_min_val) if f_min_val is not None else 1.0e9
    f_max_safe = max(1.0, f_max_val) if f_max_val is not None else 10.0e9
    if eff_mode == "hb":
        f0g_safe = _try_real_float(sp.get("f0_ghz"))
        if f0g_safe is not None and f0g_safe > 0.0:
            nh_safe = _try_exact_int(sp.get("n_harmonics")) or 5
            f_min_safe = f0g_safe * 1.0e9
            f_max_safe = f_min_safe * max(1, nh_safe)
    prob = ProblemDescriptor(
        min_freq_hz=f_min_safe,
        max_freq_hz=f_max_safe,
        is_planar_board=(eff_mode == "board" or ir is not None),
        has_nonlinear_devices=(eff_mode == "hb"),
        is_radiating_open=(str(sp.get("archetype", "")) == "patch_antenna"),
    )
    plug_rec = recommend_plugins(prob)
    elapsed_ms = round((time.perf_counter() - t0) * 1.0e3, 3)

    command_map = {"board": "solve-board", "geom": "solve-geom", "hb": "solve-hb"}
    path_map = {"board": "prism_2p5d", "geom": "3d_fem", "hb": "harmonic_balance"}
    return {
        "schema_version": "preflight_v1",
        "ok": len(errors) == 0,
        "dry_run": True,
        "command": command_map.get(eff_mode, f"solve-{eff_mode}"),
        "unit_checks": unit_checks,
        "spatial_health": spatial_health,
        "memory_estimate": mem_dict,
        "est_dofs": int(est_dofs),
        "recommended_path": path_map.get(eff_mode, eff_mode),
        "recommended_plugins": list(plug_rec.recommended_specialized),
        "warnings": warnings,
        "errors": errors,
        "wall_clock_tier": tier,
        "elapsed_ms": elapsed_ms,
    }


__all__ = [
    "analyze_layout_spatial_health",
    "preflight_spec",
]
