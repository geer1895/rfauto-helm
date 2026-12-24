"""Periodic patch array / FSS unit cell testbed with Floquet-Bloch operator + NTFF far-field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.operators.floquet import FloquetPeriodicOperator
from rfauto_helm.fem.operators.post_physics import compute_ntff_farfield


@dataclass(slots=True)
class PatchArrayFSSSystem:
    """2D periodic FSS/patch-array unit cell with Floquet scan angle `(theta_rad, phi_rad)`."""

    nx: int
    ny: int
    period_m: float
    K_int: sparse.csr_matrix
    M: sparse.csr_matrix
    floquet: FloquetPeriodicOperator
    B: np.ndarray

    def assemble(self, freq_hz: float, *, theta_rad: float = 0.0) -> sparse.csr_matrix:
        k0_sq = (2.0 * np.pi * float(freq_hz) / C0_M_PER_S) ** 2
        A_fl = self.floquet.build_matrix(freq_hz, theta_rad=theta_rad)
        return (self.K_int + A_fl - k0_sq * self.M).tocsr()

    def compute_farfield(
        self,
        e_field: np.ndarray,
        freq_hz: float,
        theta_grid_rad: np.ndarray,
        phi_rad: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute NTFF far-field cut from solved unit-cell aperture electric field."""
        n = self.nx * self.ny
        xs = np.linspace(-0.5 * self.period_m, 0.5 * self.period_m, self.nx)
        ys = np.linspace(-0.5 * self.period_m, 0.5 * self.period_m, self.ny)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pos = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(n)])
        j_eq = np.zeros((n, 3), dtype=np.complex128)
        j_eq[:, 0] = np.asarray(e_field, dtype=np.complex128).ravel()
        area = np.full(n, (self.period_m / self.nx) * (self.period_m / self.ny), dtype=np.float64)
        phi_arr = np.full_like(theta_grid_rad, float(phi_rad), dtype=np.float64)
        return compute_ntff_farfield(pos, j_eq, area, freq_hz, theta_grid_rad, phi_arr)


def build_patch_array_fss(
    nx: int = 8,
    ny: int = 8,
    *,
    period_m: float = 0.015,
) -> PatchArrayFSSSystem:
    """Build a 2D periodic FSS/patch unit cell with central resonant dielectric loading."""
    n = nx * ny
    hx = period_m / float(nx)
    hy = period_m / float(ny)
    # P0-27: Separate Lx (nx x nx) and Ly (ny x ny) so K_int has shape (nx*ny, nx*ny) for nx != ny!
    Lx = sparse.diags(
        [
            np.full(nx - 1, -1.0 / (hx * hx), dtype=np.complex128),
            np.full(nx, 2.0 / (hx * hx), dtype=np.complex128),
            np.full(nx - 1, -1.0 / (hx * hx), dtype=np.complex128),
        ],
        offsets=[-1, 0, 1],
        shape=(nx, nx),
        format="csr",
    )
    Ly = sparse.diags(
        [
            np.full(ny - 1, -1.0 / (hy * hy), dtype=np.complex128),
            np.full(ny, 2.0 / (hy * hy), dtype=np.complex128),
            np.full(ny - 1, -1.0 / (hy * hy), dtype=np.complex128),
        ],
        offsets=[-1, 0, 1],
        shape=(ny, ny),
        format="csr",
    )
    Ix = sparse.eye(nx, format="csr", dtype=np.complex128)
    Iy = sparse.eye(ny, format="csr", dtype=np.complex128)
    K_int = (sparse.kron(Iy, Lx, format="csr") + sparse.kron(Ly, Ix, format="csr")).tocsr()
    # Slight radiation damping so resonance peaks remain strictly bounded
    K_int = K_int + (1j * 500.0) * sparse.eye(n, format="csr", dtype=np.complex128)

    eps = np.ones((ny, nx), dtype=np.complex128)
    cx0, cx1 = nx // 4, max(nx // 4 + 1, 3 * nx // 4)
    cy0, cy1 = ny // 4, max(ny // 4 + 1, 3 * ny // 4)
    eps[cy0:cy1, cx0:cx1] = 3.5 - 1j * 0.01
    M = sparse.diags([eps.ravel()], offsets=[0], format="csr")

    master = np.array([iy * nx for iy in range(ny)], dtype=np.int64)
    slave = np.array([iy * nx + (nx - 1) for iy in range(ny)], dtype=np.int64)
    floquet = FloquetPeriodicOperator(
        n_dof=n,
        master_dofs=master,
        slave_dofs=slave,
        period_vec_m=(period_m, 0.0),
        coupling_weight=1.0 / (hx * hx),
    )
    B = np.zeros((n, 1), dtype=np.complex128)
    B[cx0:cx1, 0] = 1.0
    return PatchArrayFSSSystem(
        nx=nx, ny=ny, period_m=period_m, K_int=K_int, M=M, floquet=floquet, B=B
    )


__all__ = ["PatchArrayFSSSystem", "build_patch_array_fss"]
