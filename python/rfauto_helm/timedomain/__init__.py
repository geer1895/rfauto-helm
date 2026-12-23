"""Clean-room 3D Nodal DGTD + Local Time-Stepping (LTS) + CFS-UPML time-domain solver."""

from rfauto_helm.timedomain.dgtd_lts import (
    DgtdMesh,
    DgtdPulseSParamResult,
    DgtdRunResult,
    build_dgtd_mesh,
    build_dgtd_reference_operators,
    dgtd_eval_rhs,
    dgtd_eval_rhs_gold_ref,
    dgtd_run_lts,
    dgtd_run_lts_gold_ref,
    run_dgtd_pec_cavity_benchmark,
    run_dgtd_wr90_pulse_sparam,
)

__all__ = [
    "DgtdMesh",
    "DgtdPulseSParamResult",
    "DgtdRunResult",
    "build_dgtd_mesh",
    "build_dgtd_reference_operators",
    "dgtd_eval_rhs",
    "dgtd_eval_rhs_gold_ref",
    "dgtd_run_lts",
    "dgtd_run_lts_gold_ref",
    "run_dgtd_pec_cavity_benchmark",
    "run_dgtd_wr90_pulse_sparam",
]
