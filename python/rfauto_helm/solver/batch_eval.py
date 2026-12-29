"""3-stage concurrent batch evaluation funnel (`ProcessPoolExecutor` + FSI early-kill).

Stages:
- Stage 0: `< 20 ms` read-only `preflight_spec` rejection at zero solve cost.
- Stage 1: Coarse anchor sweep + Iron-Law-9 `evaluate_fsi_early_kill` (never kills shifted
  high-Q resonances inside the extended FSI window!).
- Stage 2: Top-K full-band solve reusing optional atomic `.rfjit` disk cache.

Enforces `eff_workers * threads_per_worker <= cpu_cores` and `eff_workers * est_rss <= max_rss_mb`.
Streams completed records immediately via NDJSON (`flush=True`) and atomically updates
`batch_state.json`. Honors cooperative `cancel_token`.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.limits import ResourceLimitExceeded, compact_payload, load_limits
from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill, load_contract_mask
from rfauto_helm.solver.memory_estimator import estimate_peak_memory
from rfauto_helm.solver.preflight import preflight_spec


def _batch_worker_init(threads_per_worker: int, deterministic: bool) -> None:
    """Lock thread budget env vars inside spawned worker BEFORE importing `_helm_core`."""
    eff = "1" if deterministic else str(max(1, int(threads_per_worker)))
    for key in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = eff
    if deterministic:
        os.environ["MKL_CBWR"] = "COMPATIBLE"
    with contextlib.suppress(Exception):
        from rfauto_helm.limits import set_thread_budget

        set_thread_budget(int(eff))


def _is_cancelled(cancel_token: Any | None) -> bool:
    if cancel_token is None:
        return False
    for attr in ("is_cancelled", "is_set"):
        fn = getattr(cancel_token, attr, None)
        if callable(fn):
            return bool(fn())
    if hasattr(cancel_token, "cancelled"):
        return bool(cancel_token.cancelled)
    if callable(cancel_token):
        return bool(cancel_token())
    return bool(cancel_token)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, allow_nan=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _run_one_candidate(
    cand: dict[str, Any],
    *,
    stage: str,
    n_freqs_override: int | None,
    contract_mask: dict[str, Any] | None,
    rfjit_cache_dir: str | None,
    deterministic: bool,
    detail: str,
) -> dict[str, Any]:
    """Top-level picklable worker evaluating one candidate at Stage 1 or Stage 2."""
    t0 = time.perf_counter()
    cid = str(cand.get("id", cand.get("candidate_id", "")))
    mode = str(cand.get("mode", "board" if "case" in cand else "geom")).lower()
    case_name = str(cand.get("case", "microstrip_50ohm"))
    f_start = float(cand.get("f_start_hz", cand.get("f_start", 1.0e9)))
    f_stop = float(cand.get("f_stop_hz", cand.get("f_stop", 10.0e9)))
    n_freqs_full = int(cand.get("n_freqs", 21))
    n_freqs = int(n_freqs_override) if n_freqs_override is not None else n_freqs_full
    n_freqs = max(2, min(n_freqs, n_freqs_full))
    freqs = np.linspace(f_start, f_stop, n_freqs, dtype=np.float64)

    try:
        if mode == "board":
            from rfauto_helm.fem.prism_board_solver import run_board_case

            overrides = {
                k: v
                for k, v in cand.items()
                if k
                not in (
                    "id",
                    "candidate_id",
                    "mode",
                    "case",
                    "spec",
                    "f_start_hz",
                    "f_stop_hz",
                    "f_start",
                    "f_stop",
                    "n_freqs",
                    "layout_file",
                    "max_anchors",
                )
            }
            if cand.get("spec") is not None:
                import json as _json

                from rfauto_helm.cli.common import resolve_spec_path
                from rfauto_helm.io.text_io import read_text_bom_safe

                sp_val = cand["spec"]
                if isinstance(sp_val, dict):
                    merged = dict(sp_val)
                else:
                    merged = dict(_json.loads(read_text_bom_safe(resolve_spec_path(sp_val))))
                if "case" in merged and isinstance(merged["case"], str) and "case" not in cand:
                    case_name = merged["case"]
                merged.update(overrides)
                overrides = merged
            res_b = run_board_case(
                case_name,
                freqs,
                layout_file=cand.get("layout_file"),
                max_anchors=int(cand.get("max_anchors", 8)),
                spec_overrides=overrides or None,
                deterministic=deterministic,
                rfjit_cache_dir=rfjit_cache_dir,
            )
            sw = res_b["sweep"]
            s_mat = np.asarray(sw.s_matrices, dtype=np.complex128)
            poy = res_b["poynting_audit"]
            ok = bool(poy.passed)
            max_sv = (
                float(np.max(np.linalg.svd(s_mat, compute_uv=False))) if s_mat.size > 0 else 0.0
            )
            raw_out: dict[str, Any] = {
                "ok": ok,
                "case": case_name,
                "mode": "board",
                "n_free_dofs": int(res_b["model"].n_free),
                "n_ports": int(s_mat.shape[1]),
                "n_freqs": int(freqs.size),
                "n_factorizations": int(sw.n_factorizations),
                "passivity_max_sv": max_sv,
                "t_total_e2e_s": float(time.perf_counter() - t0),
            }
        elif mode == "geom":
            from rfauto_helm.cli import _execute_solve_geom

            res_g = _execute_solve_geom(
                archetype=cand.get("archetype"),
                spec=cand.get("spec"),
                layout_file=cand.get("layout_file"),
                f_start_hz=f_start,
                f_stop_hz=f_stop,
                n_freqs=n_freqs,
                deterministic=deterministic,
                compute_adjoint=bool(cand.get("compute_adjoint", False)),
                compute_farfield=bool(cand.get("compute_farfield", False)),
                contract_mask=contract_mask,
            )
            raw_out = {
                "ok": bool(res_g.get("ok", True)),
                "archetype": str(res_g.get("archetype", cand.get("archetype", ""))),
                "mode": "geom",
                "n_free_dofs": int(res_g.get("n_free_dofs", 0)),
                "n_ports": int(res_g.get("n_ports", 0)),
                "n_freqs": int(res_g.get("n_freqs", n_freqs)),
                "t_total_e2e_s": float(
                    res_g.get("accounting", {}).get("t_total_e2e_s", time.perf_counter() - t0)
                ),
            }
            if isinstance(res_g.get("fsi_early_kill"), dict):
                raw_out["fsi_early_kill"] = res_g["fsi_early_kill"]
            s_mat = np.empty((0, 0, 0), dtype=np.complex128)
        elif mode == "hb":
            from rfauto_helm.cli.common import resolve_spec_path
            from rfauto_helm.solver.piecewise_hb import run_hb_case

            f0_hz_hb = cand.get("f0_hz")
            if f0_hz_hb is None and cand.get("f0_ghz") is not None:
                f0_hz_hb = float(cand["f0_ghz"]) * 1.0e9
            hb_spec_arg = (
                str(resolve_spec_path(cand["spec"]))
                if isinstance(cand.get("spec"), (str, Path))
                else cand.get("spec")
            )
            res_hb = run_hb_case(
                case=str(cand.get("case", "hemt_pa_match")),
                spec=hb_spec_arg,
                f0_hz=float(f0_hz_hb) if f0_hz_hb is not None else None,
                n_harmonics=(
                    int(cand["n_harmonics"]) if cand.get("n_harmonics") is not None else None
                ),
                pin_dbm=float(cand["pin_dbm"]) if cand.get("pin_dbm") is not None else None,
                em_snp=cand.get("em_snp"),
            )
            raw_out = {
                "ok": bool(res_hb.get("converged", False)),
                "case": str(res_hb.get("case", case_name)),
                "mode": "hb",
                "converged": bool(res_hb.get("converged", False)),
                "rel_residual": float(res_hb.get("rel_residual", 0.0)),
                "wall_time_ms": float(res_hb.get("wall_time_ms", 0.0)),
                "metrics": res_hb.get("hb_receipt", {}).get("metrics", {}),
            }
            s_mat = np.empty((0, 0, 0), dtype=np.complex128)
        else:
            from rfauto_helm.plugin import rfauto_helm_solver

            rec = rfauto_helm_solver.solve(
                {
                    "case": case_name,
                    "freqs_hz": freqs,
                    "deterministic": deterministic,
                }
            )
            s_mat = np.asarray(rec.s_params.s_matrix, dtype=np.complex128)
            max_sv = (
                float(np.max(np.linalg.svd(s_mat, compute_uv=False))) if s_mat.size > 0 else 0.0
            )
            raw_out = {
                "ok": True,
                "case": case_name,
                "mode": mode,
                "n_ports": int(s_mat.shape[1]),
                "n_freqs": int(freqs.size),
                "passivity_max_sv": max_sv,
                "t_total_e2e_s": float(time.perf_counter() - t0),
            }

        fsi_info: dict[str, Any] | None = None
        if isinstance(raw_out.get("fsi_early_kill"), dict):
            fsi_info = dict(raw_out["fsi_early_kill"])
        elif contract_mask is not None and s_mat.ndim == 3 and s_mat.shape[0] > 0:
            fsi_info = evaluate_fsi_early_kill(freqs, s_mat, contract_mask)

        entry = compact_payload(raw_out, detail=detail)
        entry["id"] = cid
        entry["stage"] = stage
        entry["elapsed_s"] = round(time.perf_counter() - t0, 6)
        entry["worker_threads_env"] = os.environ.get("RAYON_NUM_THREADS", "")
        if fsi_info is not None:
            entry["fsi_early_kill"] = fsi_info
            entry["pruned"] = bool(fsi_info["should_prune"])
            entry["score"] = (
                float(fsi_info["min_margin_db"])
                if fsi_info["min_margin_db"] is not None
                else 0.0
            )
        else:
            entry["pruned"] = False
            entry["score"] = float(-max(0.0, raw_out.get("passivity_max_sv", 0.0) - 1.0))
        return entry
    except Exception as exc:  # noqa: BLE001
        return {
            "id": cid,
            "stage": stage,
            "ok": False,
            "pruned": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }


def batch_evaluate(
    candidates: Iterable[Mapping[str, Any]],
    *,
    workers: int = 0,
    threads_per_worker: int = 1,
    max_rss_mb: float | None = None,
    contract_mask: str | Path | Mapping[str, Any] | None = None,
    top_k: int | None = None,
    objective: str | None = None,
    coarse_n_freqs: int = 7,
    stream_ndjson: str | Path | None = None,
    stream_stdout: bool = False,
    state_out: str | Path | None = None,
    rfjit_cache_dir: str | Path | None = None,
    deterministic: bool = False,
    detail: str = "verdict",
    cancel_token: Any | None = None,
    est_rss_per_worker_mb: float | None = None,
) -> dict[str, Any]:
    """Run 3-stage deterministic batch evaluation funnel across candidate specs."""
    t_start = time.perf_counter()
    cand_list: list[dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        d = dict(raw)
        d.setdefault("id", f"cand_{idx:04d}")
        cand_list.append(d)

    limits = load_limits()
    cpu_cores = os.cpu_count() or 1
    eff_tpw = 1 if deterministic else max(1, int(threads_per_worker))
    req_workers = int(workers) if workers > 0 else (
        limits.batch_workers if limits.batch_workers > 0 else max(1, cpu_cores // eff_tpw)
    )
    max_by_cpu = max(1, cpu_cores // eff_tpw)
    eff_workers = max(1, min(req_workers, max_by_cpu, max(1, len(cand_list))))

    budget_warnings: list[str] = []
    if req_workers * eff_tpw > cpu_cores:
        budget_warnings.append(
            f"Clamped workers from {req_workers} to {eff_workers} to satisfy "
            f"workers * threads_per_worker <= {cpu_cores} CPU cores."
        )

    eff_rss_cap = float(max_rss_mb) if max_rss_mb is not None else limits.max_rss_mb
    if est_rss_per_worker_mb is not None:
        est_per_worker = float(est_rss_per_worker_mb)
    else:
        est_per_worker = max(64.0, estimate_peak_memory(2400, nnz=48_000).est_peak_total_mb)
    if eff_rss_cap is not None and est_per_worker > eff_rss_cap:
        raise ResourceLimitExceeded(
            f"Single worker estimated peak RSS {est_per_worker:.1f} MiB exceeds "
            f"max_rss_mb={eff_rss_cap:.1f} MiB.",
            error_code="MEMORY_BUDGET_EXCEEDED",
            field="max_rss_mb",
            received=round(est_per_worker, 3),
            expected=f"<= {eff_rss_cap:.1f} MiB",
            remediation=(
                f"Raise --max-rss-mb to at least {int(est_per_worker) + 1} MiB "
                "or reduce problem size."
            ),
            exit_code=2,
        )
    if eff_rss_cap is not None and eff_workers * est_per_worker > eff_rss_cap:
        clamped = max(1, int(eff_rss_cap // max(est_per_worker, 1.0)))
        if clamped < eff_workers:
            budget_warnings.append(
                f"Clamped workers from {eff_workers} to {clamped} to satisfy "
                f"workers * est_rss ({est_per_worker:.1f} MiB) <= "
                f"max_rss_mb ({eff_rss_cap:.1f} MiB)."
            )
            eff_workers = clamped

    loaded_mask = load_contract_mask(contract_mask) if contract_mask is not None else None
    if top_k is not None and loaded_mask is None and not objective:
        raise ValueError(
            "top_k ranking requires either contract_mask or an explicit objective "
            "(e.g. objective='passivity')."
        )
    orig_index_by_id = {str(c["id"]): idx for idx, c in enumerate(cand_list)}
    rfjit_str = str(rfjit_cache_dir) if rfjit_cache_dir is not None else None
    ndjson_path = Path(stream_ndjson) if stream_ndjson is not None else None
    state_path = Path(state_out) if state_out is not None else None
    if ndjson_path is not None:
        ndjson_path.parent.mkdir(parents=True, exist_ok=True)
        ndjson_path.write_text("", encoding="utf-8")

    results: list[dict[str, Any]] = []
    cancelled = False

    def _emit(rec: dict[str, Any]) -> None:
        line = json.dumps(rec, allow_nan=False, separators=(",", ":"))
        if ndjson_path is not None:
            with ndjson_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
        if stream_stdout:
            print(line, flush=True)

    def _save_state(phase: str, done: int, total: int) -> None:
        if state_path is None:
            return
        _atomic_write_json(
            state_path,
            {
                "schema_version": "batch_state_v1",
                "phase": phase,
                "completed": done,
                "total": total,
                "cancelled": cancelled,
                "eff_workers": eff_workers,
                "threads_per_worker": eff_tpw,
                "elapsed_s": round(time.perf_counter() - t_start, 6),
                "results": results,
            },
        )

    # Stage 0: Preflight validation (0 solve cost)
    stage0_pass: list[dict[str, Any]] = []
    stage0_rejected: list[dict[str, Any]] = []
    for cand in cand_list:
        if _is_cancelled(cancel_token):
            cancelled = True
            break
        pf = preflight_spec(cand, mode=str(cand.get("mode", "auto")), max_rss_mb=eff_rss_cap)
        if not pf["ok"]:
            rec = {
                "id": str(cand["id"]),
                "stage": "stage0_rejected",
                "ok": False,
                "pruned": True,
                "errors": pf["errors"],
                "elapsed_s": pf["elapsed_ms"] * 1.0e-3,
            }
            stage0_rejected.append(rec)
            results.append(rec)
            _emit(rec)
        else:
            stage0_pass.append(cand)
    _save_state("stage0_done", len(results), len(cand_list))

    # Stage 1: Coarse anchor + FSI early-kill (when contract_mask or top_k requested)
    stage1_results: list[dict[str, Any]] = []
    stage2_candidates: list[dict[str, Any]] = []
    use_stage1 = (
        bool(stage0_pass) and not cancelled and (loaded_mask is not None or top_k is not None)
    )
    if use_stage1:
        cand_by_id = {str(c["id"]): c for c in stage0_pass}
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_batch_worker_init,
            initargs=(eff_tpw, bool(deterministic)),
        ) as ex:
            futs = [
                ex.submit(
                    _run_one_candidate,
                    c,
                    stage="stage1_coarse",
                    n_freqs_override=max(2, int(coarse_n_freqs)),
                    contract_mask=loaded_mask,
                    rfjit_cache_dir=rfjit_str,
                    deterministic=bool(deterministic),
                    detail=detail,
                )
                for c in stage0_pass
            ]
            for fut in as_completed(futs):
                if _is_cancelled(cancel_token):
                    cancelled = True
                    for pending in futs:
                        pending.cancel()
                    break
                r = fut.result()
                stage1_results.append(r)
                results.append(r)
                _emit(r)
                _save_state("stage1_running", len(results), len(cand_list))

        survivors = [
            r for r in stage1_results if r.get("ok", False) and not r.get("pruned", False)
        ]
        survivors.sort(
            key=lambda r: (
                -float(r.get("score", 0.0)),
                orig_index_by_id.get(str(r["id"]), 0),
            )
        )
        if top_k is not None:
            survivors = survivors[: max(0, int(top_k))]
        stage2_candidates = [
            cand_by_id[str(r["id"])] for r in survivors if str(r["id"]) in cand_by_id
        ]
    else:
        stage2_candidates = list(stage0_pass) if not cancelled else []

    # Stage 2: Full-band solve for surviving / Top-K candidates
    stage2_results: list[dict[str, Any]] = []
    if stage2_candidates and not cancelled:
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_batch_worker_init,
            initargs=(eff_tpw, bool(deterministic)),
        ) as ex:
            futs = [
                ex.submit(
                    _run_one_candidate,
                    c,
                    stage="stage2_full",
                    n_freqs_override=None,
                    contract_mask=loaded_mask,
                    rfjit_cache_dir=rfjit_str,
                    deterministic=bool(deterministic),
                    detail=detail,
                )
                for c in stage2_candidates
            ]
            for fut in as_completed(futs):
                if _is_cancelled(cancel_token):
                    cancelled = True
                    for pending in futs:
                        pending.cancel()
                    break
                r = fut.result()
                stage2_results.append(r)
                results.append(r)
                _emit(r)
                _save_state("stage2_running", len(results), len(cand_list))

    _save_state("cancelled" if cancelled else "done", len(results), len(cand_list))
    has_runtime_error = any(
        not r.get("ok", False) for r in stage1_results if not r.get("pruned", False)
    ) or any(not r.get("ok", False) for r in stage2_results)
    return {
        "schema_version": "batch_eval_v1",
        "ok": (not cancelled) and (not has_runtime_error),
        "cancelled": cancelled,
        "cpu_cores": cpu_cores,
        "eff_workers": eff_workers,
        "threads_per_worker": eff_tpw,
        "est_rss_per_worker_mb": round(est_per_worker, 3),
        "budget_warnings": budget_warnings,
        "n_input": len(cand_list),
        "n_stage0_rejected": len(stage0_rejected),
        "n_stage1_evaluated": len(stage1_results),
        "n_stage1_pruned": sum(1 for r in stage1_results if r.get("pruned")),
        "n_stage2_completed": len(stage2_results),
        "stage2_results": stage2_results,
        "stage1_results": stage1_results,
        "stage0_rejected": stage0_rejected,
        "elapsed_s": round(time.perf_counter() - t_start, 6),
        "state_out": str(state_path) if state_path is not None else None,
        "stream_ndjson": str(ndjson_path) if ndjson_path is not None else None,
    }


__all__ = [
    "_batch_worker_init",
    "batch_evaluate",
]
