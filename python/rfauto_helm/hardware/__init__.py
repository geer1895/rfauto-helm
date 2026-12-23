"""Portable runtime hardware profiling, router & Mosaic cost-model operator binder."""

from rfauto_helm.hardware.mosaic_binder import (
    DEFAULT_MOSAIC_BINDER,
    BackendCapability,
    BindingDecision,
    KernelCandidate,
    MosaicOperatorBinder,
    OperatorSpec,
    bind_operator,
    probe_backend_capabilities,
)
from rfauto_helm.hardware.profile import HardwareProfile, detect_hardware_profile
from rfauto_helm.hardware.router import RuntimePlan, resolve_runtime_plan

__all__ = [
    "DEFAULT_MOSAIC_BINDER",
    "BackendCapability",
    "BindingDecision",
    "HardwareProfile",
    "KernelCandidate",
    "MosaicOperatorBinder",
    "OperatorSpec",
    "RuntimePlan",
    "bind_operator",
    "detect_hardware_profile",
    "probe_backend_capabilities",
    "resolve_runtime_plan",
]
