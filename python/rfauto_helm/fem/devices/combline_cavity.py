"""High-Q coupled combline cavity filter testbed with Leontovich SIBC copper wall loss."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.fdfd_2p5d import FDFD2p5DSystem, _assemble_2p5d_system
from rfauto_helm.fem.operators.sibc import LeontovichSIBC


@dataclass(slots=True)
class ComblineCavitySystem:
    """Multi-pole coupled resonator filter with dispersive copper wall SIBC loss."""

    base: FDFD2p5DSystem
    M_sibc: sparse.csr_matrix
    sibc: LeontovichSIBC

    @property
    def K(self) -> sparse.csr_matrix:
        return self.base.K

    @property
    def M(self) -> sparse.csr_matrix:
        return self.base.M

    @property
    def B(self) -> np.ndarray:
        return self.base.B

    def coeff_fn(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        # Include gentle wall-loss admittance scaling from Leontovich SIBC
        zs = self.sibc.eval_zs(f)
        c_sibc = complex(1j * 2.0 * np.pi * f * 4e-7 * np.pi / zs) * 1e-4
        return (1.0, -(k0**2), c_sibc)

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = self.coeff_fn(freq_hz)
        return (c0 * self.K + c1 * self.M + c2 * self.M_sibc).tocsr()

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        return self.base.s_postprocess(freq_hz, s_raw)

    def s_error_scale(self, freq_hz: float) -> float:
        return self.base.s_error_scale(freq_hz)


def build_combline_cavity_filter(
    nz: int = 128,
    nx: int = 16,
    pml_cells: int = 32,
    *,
    sigma_copper: float = 5.8e7,
    rq_m: float = 0.4e-6,
) -> ComblineCavitySystem:
    """Build a 3-resonator dielectric combline-like bandpass cavity with SIBC loss."""
    a_m = 0.02286
    z_len_m = 0.110
    eps_grid = np.ones((nz, nx), dtype=np.complex128)
    cx = nx / 2.0
    # Three high-permittivity coupled resonator posts (symmetric rounding preserves z-mirror)
    for frac in (0.36, 0.50, 0.64):
        z0 = int(round(nz * frac)) - 2
        for z_i in range(max(pml_cells + 2, z0), min(nz - pml_cells - 2, z0 + 4)):
            for x_i in range(nx):
                if abs(x_i - (cx - 0.5)) <= nx * 0.22:
                    eps_grid[z_i, x_i] = 9.8 - 1j * 0.002

    iz1 = pml_cells + 3
    iz2 = nz - pml_cells - 4
    base = _assemble_2p5d_system(
        nz, nx, a_m, z_len_m, pml_cells, iz1, iz2, eps_grid, pml_strength=5.0, symmetric_z=True
    )
    sibc = LeontovichSIBC(sigma_s_per_m=sigma_copper, rq_m=rq_m)
    # Apply SIBC on cavity side walls (x=0 and x=nx-1 inside non-PML region)
    wall_dofs: list[int] = []
    for iz in range(pml_cells, nz - pml_cells):
        wall_dofs.append(iz * nx)
        wall_dofs.append(iz * nx + (nx - 1))
    M_sibc = sibc.build_boundary_mass(base.K.shape[0], np.array(wall_dofs, dtype=np.int64))
    return ComblineCavitySystem(base=base, M_sibc=M_sibc, sibc=sibc)


__all__ = ["ComblineCavitySystem", "build_combline_cavity_filter"]
