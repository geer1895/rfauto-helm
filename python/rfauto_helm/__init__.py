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
        "GOTO_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        _os.environ[_det_env_key] = "1"
    _os.environ["MKL_CBWR"] = "COMPATIBLE"

from rfauto_helm.config import GateConfig, RooflineConfig, SolverConfig
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry
from rfauto_helm.solver.roussopoulos_gate import (
    RoussopoulosGateResult,
    evaluate_roussopoulos_gate,
)

__version__ = "2.16.1"

__all__ = [
    "GateConfig",
    "RooflineConfig",
    "RoussopoulosGateResult",
    "SolverConfig",
    "__version__",
    "bilin_dot",
    "check_complex_symmetry",
    "evaluate_roussopoulos_gate",
]
