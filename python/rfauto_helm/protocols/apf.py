"""Reserved v0.1.5/v0.2 Protocol: Augmented Partial Factorization (APF) & Schur local reanalysis."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from scipy import sparse


@runtime_checkable
class SchurReanalysisProtocol(Protocol):
    """Maps to cuDSS `CUDSS_DATA_SCHUR_SHAPE` / MUMPS Schur complement for exact local tuning."""

    def extract_schur(
        self,
        A_bg: sparse.spmatrix,
        B_design: sparse.spmatrix | np.ndarray,
        C_design: sparse.spmatrix | np.ndarray,
    ) -> np.ndarray:
        """Return exact Schur complement G = -C^T A_bg^{-1} B without storing bulk L/U."""
        ...

    def woodbury_reanalyze(
        self,
        G_schur: np.ndarray,
        delta_local: np.ndarray,
    ) -> np.ndarray:
        """Exact O(N_opt^3) Woodbury update for local parameter/pixel perturbations."""
        ...
