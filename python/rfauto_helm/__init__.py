"""rfauto-helm: Apache-2.0 clean-room frequency-domain Maxwell/Helmholtz engine.

Strictly zero eager imports of optional GPU/MKL libraries so default core stays
lightweight and portable across Windows, Linux, and macOS.
"""

from __future__ import annotations

import os as _os
import sys as _sys
from collections.abc import Mapping as _Mapping
from typing import Any as _Any

_EARLY_THREAD_ENV_KEYS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def _extract_early_threads_arg(argv: list[str]) -> str | None:
    """Extract `--threads N` or `--threads=N` before `_helm_core` / BLAS initialization."""
    for idx, tok in enumerate(argv):
        if tok == "--threads" and idx + 1 < len(argv):
            cand = argv[idx + 1].strip()
            if cand.isdigit() and int(cand) >= 1:
                return cand
        elif tok.startswith("--threads="):
            cand = tok.split("=", 1)[1].strip()
            if cand.isdigit() and int(cand) >= 1:
                return cand
    env_thr = _os.environ.get("RFAUTO_HELM_THREADS", "").strip()
    if env_thr.isdigit() and int(env_thr) >= 1:
        return env_thr
    return None


if "--deterministic" in _sys.argv[1:]:
    for _det_env_key in _EARLY_THREAD_ENV_KEYS:
        _os.environ[_det_env_key] = "1"
    _os.environ["MKL_CBWR"] = "COMPATIBLE"
else:
    _early_thr = _extract_early_threads_arg(_sys.argv[1:])
    if _early_thr is not None:
        for _thr_env_key in _EARLY_THREAD_ENV_KEYS:
            _os.environ[_thr_env_key] = _early_thr

from rfauto_helm.config import GateConfig, RooflineConfig, SolverConfig  # noqa: E402
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry  # noqa: E402
from rfauto_helm.solver.roussopoulos_gate import (  # noqa: E402
    RoussopoulosGateResult,
    evaluate_roussopoulos_gate,
)

__version__ = "2.17.0"


def preflight_spec(
    spec: _Mapping[str, _Any] | None = None,
    *,
    mode: str = "auto",
    layout_file: str | None = None,
    max_rss_mb: float | None = None,
) -> dict[str, _Any]:
    """Ultra-thin top-level entry point for `< 20 ms` `--dry-run` preflight checks."""
    from rfauto_helm.solver.preflight import preflight_spec as _preflight_spec

    return _preflight_spec(spec, mode=mode, layout_file=layout_file, max_rss_mb=max_rss_mb)


def batch_evaluate(
    candidates: _Any,
    **kwargs: _Any,
) -> dict[str, _Any]:
    """Ultra-thin top-level entry point for 3-stage concurrent batch evaluation funnel."""
    from rfauto_helm.solver.batch_eval import batch_evaluate as _batch_evaluate

    return _batch_evaluate(candidates, **kwargs)


__all__ = [
    "GateConfig",
    "RooflineConfig",
    "RoussopoulosGateResult",
    "SolverConfig",
    "__version__",
    "batch_evaluate",
    "bilin_dot",
    "check_complex_symmetry",
    "evaluate_roussopoulos_gate",
    "preflight_spec",
]
