"""Extended multi-mode waveport de-embedding, lumped ports, and lumped RLC loads.

Iron Rule 1: ALL port reaction inner products strictly use `bilin_dot` (zero `.vdot`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.waveport_2d import WaveportModes2D, solve_rectangular_waveport_2d
from rfauto_helm.solver.bilin import bilin_dot


def solve_multimode_waveport_2d(
    a_m: float,
    b_m: float,
    nx: int,
    ny: int,
    freq_hz: float,
    *,
    eps_r_grid: np.ndarray | None = None,
    n_modes: int = 4,
) -> WaveportModes2D:
    """Extract the first `n_modes` dispersive 2D TE waveport modes with bilinear normalization."""
    return solve_rectangular_waveport_2d(
        a_m, b_m, nx, ny, freq_hz, eps_r_grid=eps_r_grid, n_modes=n_modes
    )


def deembed_sparam(
    s_matrix: np.ndarray,
    gamma_per_port: np.ndarray,
    lengths_m: np.ndarray,
) -> np.ndarray:
    """De-embed multi-port / multi-mode S-parameters along uniform transmission line extensions.

    Shifts reference planes inward by `lengths_m` using `S_de = exp(+gamma*L) @ S @ exp(+gamma*L)`.
    Works for `(P, P)` single-frequency or `(N_f, P, P)` broadband sweeps (`gamma` shape `(P,)`
    or `(N_f, P)`).
    """
    S = np.asarray(s_matrix, dtype=np.complex128)
    L = np.asarray(lengths_m, dtype=np.float64).ravel()
    G = np.asarray(gamma_per_port, dtype=np.complex128)
    if S.ndim == 2:
        ph = np.exp(G.ravel() * L)
        return np.asarray((ph[:, np.newaxis] * S) * ph[np.newaxis, :], dtype=np.complex128)
    if S.ndim == 3:
        if G.ndim == 1:
            ph_b = np.broadcast_to(np.exp(G * L), (S.shape[0], S.shape[1]))
        else:
            ph_b = np.exp(G * L[np.newaxis, :])
        return np.asarray(
            (ph_b[:, :, np.newaxis] * S) * ph_b[:, np.newaxis, :], dtype=np.complex128
        )
    raise ValueError(f"Expected 2D or 3D S-matrix, got shape {S.shape}")


def port_modal_projection(field_vec: np.ndarray, mode_basis: np.ndarray) -> np.ndarray:
    """Strict non-conjugate bilinear reaction projection `a_m = mode_m^T * field`."""
    return np.array(
        [bilin_dot(mode_basis[:, m], field_vec) for m in range(mode_basis.shape[1])],
        dtype=np.complex128,
    )


@dataclass(slots=True, frozen=True)
class LumpedPortOperator:
    """Semi-affine lumped port admittance operator `Y_p = 1 / Z_0` over a gap DOF set."""

    n_dof: int
    port_dofs: np.ndarray
    z0_ohm: float = 50.0
    gap_length_m: float = 1.0e-3
    gap_width_m: float = 1.0e-3

    def build_matrix_and_rhs(self) -> tuple[sparse.csr_matrix, np.ndarray]:
        dofs = np.asarray(self.port_dofs, dtype=np.int64).ravel()
        # P0-19: Sheet admittance Y_s = (L / W) / Z_0 so Z_port = (L / W) / Y_s == Z_0!
        scale = float(self.gap_length_m / max(self.gap_width_m, 1e-12))
        y_val = complex(scale / self.z0_ohm)
        mat = sparse.csr_matrix(
            (np.full(dofs.size, y_val, dtype=np.complex128), (dofs, dofs)),
            shape=(self.n_dof, self.n_dof),
        )
        rhs = np.zeros(self.n_dof, dtype=np.complex128)
        rhs[dofs] = complex(np.sqrt(2.0 * scale / self.z0_ohm))
        return mat, rhs


@dataclass(slots=True, frozen=True)
class LumpedRLCLoad:
    """Parallel RLC lumped element returning admittance `Y(f)` and analytic derivatives."""

    r_ohm: float | None = 50.0
    l_h: float | None = None
    c_f: float | None = None

    def admittance_with_derivs(self, freq_hz: float) -> tuple[complex, complex, complex]:
        twopi = 2.0 * np.pi
        w = twopi * max(float(freq_hz), 1.0)
        y = 0.0 + 0.0j
        dy_dw = 0.0 + 0.0j
        d2y_dw2 = 0.0 + 0.0j
        if self.r_ohm is not None and self.r_ohm > 0.0:
            y += 1.0 / self.r_ohm
        if self.c_f is not None and self.c_f > 0.0:
            y += 1j * w * self.c_f
            dy_dw += 1j * self.c_f
        if self.l_h is not None and self.l_h > 0.0:
            inv_l = 1.0 / self.l_h
            y += -1j * inv_l / w
            dy_dw += 1j * inv_l / (w**2)
            d2y_dw2 += -2j * inv_l / (w**3)
        return complex(y), complex(dy_dw * twopi), complex(d2y_dw2 * (twopi**2))


__all__ = [
    "LumpedPortOperator",
    "LumpedRLCLoad",
    "deembed_sparam",
    "port_modal_projection",
    "solve_multimode_waveport_2d",
]
