"""3-port magnetized gyrotropic ferrite circulator (strictly non-reciprocal, Iron Rule 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(slots=True)
class FerriteCirculatorSystem:
    """3-port magnetized ferrite junction with `A^T != A` (skew-symmetric gyro coupling)."""

    K_sym: sparse.csr_matrix
    K_gyro: sparse.csr_matrix  # real skew-symmetric => j * kappa * K_gyro gives non-reciprocal A!
    M: sparse.csr_matrix
    B: np.ndarray  # (N, 3)

    def coeff_fn(self, freq_hz: float) -> tuple[complex, complex, complex]:
        w = 2.0 * np.pi * max(float(freq_hz), 1.0)
        # Real skew-symmetric gyro coupling (K_gyro^H = -K_gyro) is strictly lossless
        # and breaks reciprocity (A^T != A) while guaranteeing Re(x^H A x) > 0 => ||S||_2 <= 1!
        kappa = 0.65 * (10.0e9 / max(float(freq_hz), 1.0e8))
        return (1.0, 1j * w * 1.5e-7, kappa * 18000.0)

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = self.coeff_fn(freq_hz)
        return (c0 * self.K_sym + c1 * self.M + c2 * self.K_gyro).tocsr()

    def solve_sparam(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Solve 3-port scattering matrix exhibiting `|S21| != |S12|` circulator isolation."""
        from scipy.sparse import linalg as spla

        from rfauto_helm.solver.bilin import bilin_batch_dot

        n_f = int(freqs_hz.size)
        S = np.empty((n_f, 3, 3), dtype=np.complex128)
        I3 = np.eye(3, dtype=np.complex128)
        for fi, f_hz in enumerate(freqs_hz):
            A = self.assemble(float(f_hz)).tocsc()
            X = spla.spsolve(A, self.B)
            Y = bilin_batch_dot(self.B, X)
            S[fi] = np.linalg.solve(I3 + Y, I3 - Y)
        return S


def build_ferrite_circulator_3port(n_ring: int = 12) -> FerriteCirculatorSystem:
    """Build a 3-fold rotationally symmetric magnetized ferrite ring junction (3 ports)."""
    n_dof = max(6, int(n_ring))
    if n_dof % 3 != 0:
        n_dof += 3 - (n_dof % 3)

    rows_s: list[int] = []
    cols_s: list[int] = []
    vals_s: list[complex] = []

    rows_g: list[int] = []
    cols_g: list[int] = []
    vals_g: list[complex] = []

    k_ring = 25000.0
    for i in range(n_dof):
        j = (i + 1) % n_dof
        rows_s.extend([i, j, i, j])
        cols_s.extend([i, j, j, i])
        vals_s.extend([k_ring, k_ring, -k_ring, -k_ring])
        # Add dielectric/radiation loss on diagonal for strict passivity
        rows_s.append(i)
        cols_s.append(i)
        vals_s.append(4000.0 + 1j * 2000.0)

        # Skew-symmetric gyroscopic term breaks reciprocity (K_gyro^T = -K_gyro)
        rows_g.extend([i, j])
        cols_g.extend([j, i])
        vals_g.extend([1.0, -1.0])

    K_sym = sparse.csr_matrix((vals_s, (rows_s, cols_s)), shape=(n_dof, n_dof), dtype=np.complex128)
    K_sym.sum_duplicates()
    K_gyro = sparse.csr_matrix(
        (vals_g, (rows_g, cols_g)), shape=(n_dof, n_dof), dtype=np.complex128
    )
    M = sparse.eye(n_dof, format="csr", dtype=np.complex128)

    B = np.zeros((n_dof, 3), dtype=np.complex128)
    stride = n_dof // 3
    for p in range(3):
        B[p * stride, p] = 160.0
    return FerriteCirculatorSystem(K_sym=K_sym, K_gyro=K_gyro, M=M, B=B)


__all__ = ["FerriteCirculatorSystem", "build_ferrite_circulator_3port"]
