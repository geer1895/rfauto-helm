"""Extension protocols for APF Schur reanalysis, ALE-CBF morphing, and contract masking."""

from rfauto_helm.protocols.apf import SchurReanalysisProtocol
from rfauto_helm.protocols.contract import (
    ContractMaskProtocol,
    FSIEarlyKillProtocol,
    FSIResult,
)
from rfauto_helm.protocols.morphing import (
    CBFGuardProtocol,
    JacobianScanReport,
    NormalizationKind,
    pullback_nedelec_dofs,
    scan_simplex_jacobians,
)

__all__ = [
    "CBFGuardProtocol",
    "ContractMaskProtocol",
    "FSIEarlyKillProtocol",
    "FSIResult",
    "JacobianScanReport",
    "NormalizationKind",
    "SchurReanalysisProtocol",
    "pullback_nedelec_dofs",
    "scan_simplex_jacobians",
]
