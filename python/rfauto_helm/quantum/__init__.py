"""Cryogenic superconducting & quantum circuit physics modules (Apache-2.0 clean-room)."""

from rfauto_helm.quantum.superconducting_epr import (
    SUPERCONDUCTOR_MATERIALS,
    InterfaceTLSEPRResult,
    MattisBardeenResult,
    QuantumEPRBBQResult,
    SuperconductorMaterial,
    compute_interface_tls_epr,
    compute_kinetic_inductance_frequency_shift,
    compute_quantum_epr_bbq,
    eval_bcs_gap_j,
    eval_kinetic_inductance_sheet,
    eval_mattis_bardeen_surface_impedance,
)

__all__ = [
    "InterfaceTLSEPRResult",
    "MattisBardeenResult",
    "QuantumEPRBBQResult",
    "SUPERCONDUCTOR_MATERIALS",
    "SuperconductorMaterial",
    "compute_interface_tls_epr",
    "compute_kinetic_inductance_frequency_shift",
    "compute_quantum_epr_bbq",
    "eval_bcs_gap_j",
    "eval_kinetic_inductance_sheet",
    "eval_mattis_bardeen_surface_impedance",
]
