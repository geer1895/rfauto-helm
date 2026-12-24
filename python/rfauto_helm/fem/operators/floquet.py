"""Floquet-Bloch periodic boundary operator for phased arrays, FSS, and metasurfaces.

Iron Rule 1: At normal incidence (`k_t = 0`), the Bloch factor is `1` and the matrix stays
complex-symmetric (`A^T = A`). At oblique scan angles (`k_t != 0`), the conjugate-opposite
phase factors `exp(-j k_t . a)` / `exp(+j k_t . a)` break symmetry (`A^T != A`), and our
solver automatically switches to explicit transposed-adjoint mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S


@dataclass(slots=True, frozen=True)
class FloquetPeriodicOperator:
    """Pairs master/slave DOFs across `period_vec_m` for scan angle `(theta, phi)`."""

    n_dof: int
    master_dofs: np.ndarray
    slave_dofs: np.ndarray
    period_vec_m: tuple[float, float]
    coupling_weight: float = 1.0

    def bloch_phase(self, freq_hz: float, theta_rad: float, phi_rad: float = 0.0) -> complex:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        kx = k0 * float(np.sin(theta_rad) * np.cos(phi_rad))
        ky = k0 * float(np.sin(theta_rad) * np.sin(phi_rad))
        px, py = self.period_vec_m
        return complex(np.exp(-1j * (kx * px + ky * py)))

    def semi_affine_components(
        self,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        """Return `(P_diag, P_fwd, P_bwd)` so `A_fl(f) = P_diag + phase*P_fwd + conj(phase)*P_bwd`.

        P0-18: Enforces `E_slave = phase * E_master = exp(-j k_t . a) E_master`:
        row `m` gives `E_m - conj(phase) E_s = 0` and row `s` gives `E_s - phase E_m = 0`.
        At oblique incidence (`theta != 0`), `A_fl^T != A_fl`, triggering Iron Rule 1 adjoints.
        """
        m = np.asarray(self.master_dofs, dtype=np.int64).ravel()
        s = np.asarray(self.slave_dofs, dtype=np.int64).ravel()
        w = float(self.coupling_weight)
        ones = np.full(m.size, w, dtype=np.complex128)
        P_diag = sparse.csr_matrix(
            (np.concatenate([ones, ones]), (np.concatenate([m, s]), np.concatenate([m, s]))),
            shape=(self.n_dof, self.n_dof),
        )
        P_fwd = sparse.csr_matrix((-ones, (s, m)), shape=(self.n_dof, self.n_dof))
        P_bwd = sparse.csr_matrix((-ones, (m, s)), shape=(self.n_dof, self.n_dof))
        return P_diag, P_fwd, P_bwd

    def build_matrix(
        self, freq_hz: float, theta_rad: float, phi_rad: float = 0.0
    ) -> sparse.csr_matrix:
        P_diag, P_fwd, P_bwd = self.semi_affine_components()
        ph = self.bloch_phase(freq_hz, theta_rad, phi_rad)
        return (P_diag + ph * P_fwd + np.conj(ph) * P_bwd).tocsr()


__all__ = ["FloquetPeriodicOperator"]
