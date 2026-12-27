"""rfauto-helm: Apache-2.0 clean-room frequency-domain Maxwell/Helmholtz engine.

Strictly zero eager imports of optional GPU/MKL libraries so default core stays
lightweight and portable across Windows, Linux, and macOS.
"""

from __future__ import annotations

import os as _os
import sys as _sys

if "--deterministic" in _sys.argv[1:]:
    for _det_env_key in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        _os.environ[_det_env_key] = "1"
    _os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

from typing import Any

from rfauto_helm import protocols
from rfauto_helm.config import GateConfig, RooflineConfig, SolverConfig
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry
from rfauto_helm.solver.roussopoulos_gate import (
    RoussopoulosGateResult,
    evaluate_roussopoulos_gate,
)

__version__ = "2.9.0"


def load_session_api() -> dict[str, Any]:
    """Lazily import core parametric session, APF Schur, optimizer, cache, and pool APIs."""
    from rfauto_helm.runtime.pd_session_pool import PDSessionPool
    from rfauto_helm.solver.apf_schur import APFSchurEngine, BroadbandAPFEngine
    from rfauto_helm.solver.opt_bridge import (
        BroadbandOptimizerBridge,
        CertifiedOptimizationGuard,
        fsi_early_kill_screen,
    )
    from rfauto_helm.solver.parametric_session import ParametricSweepSession
    from rfauto_helm.solver.radix_cache import RadixOperatorTree, get_global_radix_cache

    return {
        "APFSchurEngine": APFSchurEngine,
        "BroadbandAPFEngine": BroadbandAPFEngine,
        "BroadbandOptimizerBridge": BroadbandOptimizerBridge,
        "CertifiedOptimizationGuard": CertifiedOptimizationGuard,
        "PDSessionPool": PDSessionPool,
        "ParametricSweepSession": ParametricSweepSession,
        "RadixOperatorTree": RadixOperatorTree,
        "fsi_early_kill_screen": fsi_early_kill_screen,
        "get_global_radix_cache": get_global_radix_cache,
    }


__all__ = [
    "GateConfig",
    "RooflineConfig",
    "RoussopoulosGateResult",
    "SolverConfig",
    "__version__",
    "bilin_dot",
    "check_complex_symmetry",
    "evaluate_roussopoulos_gate",
    "load_session_api",
    "protocols",
]
