"""rfauto-helm: Apache-2.0 clean-room frequency-domain Maxwell/Helmholtz engine.

Strictly zero eager imports of optional GPU/MKL libraries so default core stays
lightweight and portable across Windows, Linux, and macOS.
"""

from rfauto_helm.config import GateConfig, RooflineConfig, SolverConfig
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry
from rfauto_helm.solver.roussopoulos_gate import (
    RoussopoulosGateResult,
    evaluate_roussopoulos_gate,
)

__version__ = "4.0.0rc1"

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
