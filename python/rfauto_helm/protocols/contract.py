"""Reserved v0.1.5/v0.2 Protocol: rf-contract integration (Contract-Masked & Tier-1 FSI)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class FSIResult:
    """Tier-1 Frequency-Shift-Invariant coarse structural screening result."""

    passed: bool
    peak_transmission_db: float
    detected_center_freq_hz: float
    pole_spacing_cv: float
    reason: str


@runtime_checkable
class ContractMaskProtocol(Protocol):
    """Maps per-frequency rf-contract spec margins to adaptive Roussopoulos tau_abs tolerances."""

    def compute_tau_abs_profile(
        self,
        freqs_hz: np.ndarray,
        current_s_params: np.ndarray,
        *,
        signoff_mode: bool = False,
    ) -> np.ndarray: ...


@runtime_checkable
class FSIEarlyKillProtocol(Protocol):
    """Tier-1 FSI screening over an expanded (+/-8-10%) window (0% false kill on detuned high-Q)."""

    def evaluate_coarse_candidate(
        self,
        freqs_hz: np.ndarray,
        s21: np.ndarray,
        poles_hz: np.ndarray,
    ) -> FSIResult: ...
