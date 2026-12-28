"""Opt-in multiphysics plugins (same-mesh P1 steady/transient electro-thermal-ALE coupling)."""

from __future__ import annotations

from rfauto_helm.multiphysics.electro_thermal import (
    CHTFluxHook,
    ElectroThermalCoupler,
    ElectroThermalResult,
    EMThermalFixedPointResult,
    ThermalStressHook,
    ThermoElasticStressSummary,
    assemble_thermal_mass_p1,
    assemble_thermal_robin_bc_p1,
    assemble_thermal_robin_bc_p1_reference,
    assemble_thermal_tet_p1,
    assemble_thermal_tet_p1_reference,
    compute_waveport_field_power_scale,
    project_em_losses_p2_to_thermal,
    solve_radiation_thermal,
    solve_steady_state_thermal,
    solve_transient_thermal,
)

__all__ = [
    "CHTFluxHook",
    "EMThermalFixedPointResult",
    "ElectroThermalCoupler",
    "ElectroThermalResult",
    "ThermalStressHook",
    "ThermoElasticStressSummary",
    "assemble_thermal_mass_p1",
    "assemble_thermal_robin_bc_p1",
    "assemble_thermal_robin_bc_p1_reference",
    "assemble_thermal_tet_p1",
    "assemble_thermal_tet_p1_reference",
    "compute_waveport_field_power_scale",
    "project_em_losses_p2_to_thermal",
    "solve_radiation_thermal",
    "solve_steady_state_thermal",
    "solve_transient_thermal",
]
