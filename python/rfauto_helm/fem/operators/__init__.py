"""Universal physics operator library for `rfauto-helm`."""

from rfauto_helm.fem.operators.dispersive import (
    DebyeModel,
    DjordjevicSarkarModel,
    DrudeModel,
    LorentzModel,
)
from rfauto_helm.fem.operators.floquet import FloquetPeriodicOperator
from rfauto_helm.fem.operators.ports_ext import (
    LumpedPortOperator,
    LumpedRLCLoad,
    deembed_sparam,
    port_modal_projection,
    solve_multimode_waveport_2d,
)
from rfauto_helm.fem.operators.post_physics import (
    compute_ntff_farfield,
    compute_power_loss_density,
    extract_complex_eigenmodes_qu,
)
from rfauto_helm.fem.operators.sibc import MU0, LeontovichSIBC

__all__ = [
    "MU0",
    "DebyeModel",
    "DjordjevicSarkarModel",
    "DrudeModel",
    "FloquetPeriodicOperator",
    "LeontovichSIBC",
    "LorentzModel",
    "LumpedPortOperator",
    "LumpedRLCLoad",
    "compute_ntff_farfield",
    "compute_power_loss_density",
    "deembed_sparam",
    "extract_complex_eigenmodes_qu",
    "port_modal_projection",
    "solve_multimode_waveport_2d",
]
