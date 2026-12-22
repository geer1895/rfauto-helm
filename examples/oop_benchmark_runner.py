"""Clean-room out-of-process benchmark harness matching `docs/BENCHMARKS_HARNESS_SPEC.md`.

Communicates with external solvers strictly through neutral subprocess boundaries +
Touchstone `.sNp` files + JSON accounting summaries (zero GPL/AGPL imports in-process).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def run_rfauto_helm_subprocess(
    case: str,
    n_freqs: int,
    out_snp: Path,
) -> dict[str, Any]:
    """Invoke `rfauto-helm benchmark` in an isolated subprocess and parse JSON accounting."""
    cmd = [
        sys.executable,
        "-m",
        "rfauto_helm.cli",
        "benchmark",
        "--case",
        case,
        "--n-freqs",
        str(n_freqs),
        "--out",
        str(out_snp),
        "--json",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    payload: dict[str, Any] = json.loads(proc.stdout)
    payload["subprocess_wall_s"] = wall_s
    payload["touchstone_bytes"] = out_snp.stat().st_size if out_snp.is_file() else 0
    return payload


def run_external_command_harness(
    cmd_template: list[str],
    out_snp: Path,
) -> dict[str, Any]:
    """Run an arbitrary external solver command out-of-process via file contract."""
    cmd = [part.format(out=str(out_snp)) for part in cmd_template]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "subprocess_wall_s": time.perf_counter() - t0,
        "touchstone_bytes": out_snp.stat().st_size if out_snp.is_file() else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Out-of-process Touchstone benchmark harness")
    parser.add_argument("--case", default="cavity_2p5d")
    parser.add_argument("--n-freqs", type=int, default=101)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="rfauto_helm_oop_") as tmp:
        out_snp = Path(tmp) / f"{args.case}.s2p"
        res = run_rfauto_helm_subprocess(args.case, args.n_freqs, out_snp)
        print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
