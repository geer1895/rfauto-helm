"""Shared numerical red-team fixtures (complex-symmetric PML, non-reciprocal ferrite, thin foil)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse


def build_1d_pml_cavity_matrix(
    n: int = 300,
    k0: float = 12.0,
    non_reciprocal_eps: float = 0.0,
) -> sparse.csc_matrix:
    """Build a 1D complex-symmetric PML + dual-iris resonant cavity Helmholtz matrix.

    When `non_reciprocal_eps == 0.0`, A^T == A != A^H strictly holds.
    When `non_reciprocal_eps != 0.0`, adds an antisymmetric gyrotropic perturbation (A^T != A).
    """
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1.0 - h, n)
    # Complex coordinate stretching PML at left/right 10% margins
    sigma = np.zeros(n, dtype=np.float64)
    pml_w = 0.12
    left = x < pml_w
    right = x > (1.0 - pml_w)
    sigma[left] = 3.5 * ((pml_w - x[left]) / pml_w) ** 2
    sigma[right] = 3.5 * ((x[right] - (1.0 - pml_w)) / pml_w) ** 2
    s_stretch = 1.0 - 1j * sigma

    # Dual resonant iris dielectric barriers
    eps_r = np.ones(n, dtype=np.complex128) * (1.0 - 1e-4j)
    eps_r[(np.abs(x - 0.35) < 0.02) | (np.abs(x - 0.65) < 0.02)] = 9.0 - 1e-3j

    # Symmetric finite-volume-like discretization: -d/dx (1/s dE/dx) - k0^2 * s * eps_r * E
    s_half = 0.5 * (s_stretch[:-1] + s_stretch[1:])
    inv_s_half = 1.0 / s_half

    main = np.zeros(n, dtype=np.complex128)
    main[:-1] += inv_s_half / (h ** 2)
    main[1:] += inv_s_half / (h ** 2)
    main[0] += (1.0 / s_stretch[0]) / (h ** 2)
    main[-1] += (1.0 / s_stretch[-1]) / (h ** 2)
    main -= (k0 ** 2) * s_stretch * eps_r

    off_upper = -inv_s_half / (h ** 2)
    off_lower = off_upper.copy()
    if non_reciprocal_eps != 0.0:
        # Gyrotropic antisymmetric coupling inside cavity
        cavity_mask = (x[:-1] > 0.37) & (x[:-1] < 0.63)
        delta = 1j * non_reciprocal_eps * (1.0 / h) * cavity_mask
        off_upper = off_upper + delta
        off_lower = off_lower - delta

    A = sparse.diags(
        [off_lower, main, off_upper],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csc",
    )
    return A


@pytest.fixture
def pml_cavity_builder():
    return build_1d_pml_cavity_matrix
