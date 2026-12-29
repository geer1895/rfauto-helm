"""Concurrent batch evaluation funnel CLI handler (`batch-eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rfauto_helm.io.text_io import read_text_bom_safe
from rfauto_helm.solver.batch_eval import batch_evaluate


def _load_candidates(path: str | Path) -> list[dict[str, Any]]:
    raw = read_text_bom_safe(path).strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON batch input must be a list of candidate objects")
        return [dict(item) for item in data]
    out: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL line {lineno} must be a JSON object")
        out.append(obj)
    return out


def _cmd_batch_eval(args: argparse.Namespace) -> int:
    try:
        candidates = _load_candidates(args.input)
    except Exception as exc:  # noqa: BLE001
        print(f"Error reading batch input {args.input!r}: {exc}", file=sys.stderr)
        return 2

    res = batch_evaluate(
        candidates,
        workers=int(args.workers),
        threads_per_worker=int(args.threads_per_worker),
        max_rss_mb=float(args.max_rss_mb) if args.max_rss_mb is not None else None,
        contract_mask=args.contract_mask,
        top_k=int(args.top_k) if args.top_k is not None else None,
        stream_ndjson=args.stream_ndjson,
        state_out=args.state_out,
        rfjit_cache_dir=args.rfjit_cache_dir,
        deterministic=bool(args.deterministic),
        detail=str(args.detail),
    )
    if args.json:
        print(json.dumps(res, allow_nan=False, indent=2))
    else:
        print(
            f"batch-eval: {res['n_input']} input -> {res['n_stage0_rejected']} rejected, "
            f"{res['n_stage1_pruned']} pruned, {res['n_stage2_completed']} solved "
            f"({res['elapsed_s']:.2f} s, workers={res['eff_workers']}x{res['threads_per_worker']})"
        )
    return 0 if res["ok"] else 1


__all__ = ["_cmd_batch_eval"]
