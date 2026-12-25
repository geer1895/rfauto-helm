"""Leontovich Surface Impedance Boundary Condition (SIBC) with Hammerstad roughness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

MU0 = 4.0e-7 * np.pi


@dataclass(slots=True, frozen=True)
class LeontovichSIBC:
    """Good-conductor surface impedance `Z_s(f) = (1 + j) sqrt(pi f mu_0 / sigma) * K_rough(f)`.

    Includes optional Hammerstad-Jensen RMS surface roughness correction factor:
    `K_rough(f) = 1 + (2 / pi) * atan(1.4 * (rq / delta(f))^2)`.
    """

    sigma_s_per_m: float = 5.8e7  # annealed copper default
    rq_m: float = 0.0

    def skin_depth(self, freq_hz: float) -> float:
        f = max(float(freq_hz), 1.0)
        return float(1.0 / np.sqrt(np.pi * f * MU0 * self.sigma_s_per_m))

    def _roughness_factor(self, freq_hz: float) -> float:
        if self.rq_m <= 0.0:
            return 1.0
        delta = self.skin_depth(freq_hz)
        x = 1.4 * (self.rq_m / delta) ** 2
        return float(1.0 + (2.0 / np.pi) * np.arctan(x))

    def eval_zs(self, freq_hz: float | complex) -> complex:
        if isinstance(freq_hz, complex) and freq_hz.imag != 0.0:
            fc = complex(max(freq_hz.real, 1.0), freq_hz.imag)
            rs_c = np.sqrt(np.pi * fc * MU0 / self.sigma_s_per_m)
            if self.rq_m <= 0.0:
                kr_c: complex = 1.0 + 0.0j
            else:
                x_c = 1.4 * (self.rq_m**2) * (np.pi * fc * MU0 * self.sigma_s_per_m)
                kr_c = 1.0 + (2.0 / np.pi) * np.arctan(x_c)
            return complex(complex(1.0, 1.0) * rs_c * kr_c)
        f = max(float(freq_hz.real), 1.0)
        rs = float(np.sqrt(np.pi * f * MU0 / self.sigma_s_per_m))
        return complex(rs, rs) * self._roughness_factor(f)

    def eval_zs_with_derivs(self, freq_hz: float) -> tuple[complex, complex, complex]:
        """Return `(Z_s, dZ_s/df, d2Z_s/df2)` (exact analytic for smooth, exact chain for rough)."""
        f = max(float(freq_hz), 1.0)
        c0 = float(np.sqrt(np.pi * MU0 / self.sigma_s_per_m))
        rs = c0 * float(np.sqrt(f))
        drs = 0.5 * c0 / float(np.sqrt(f))
        d2rs = -0.25 * c0 / float(f**1.5)
        if self.rq_m <= 0.0:
            return complex(rs, rs), complex(drs, drs), complex(d2rs, d2rs)

        # x = a * f where a = 1.4 * rq^2 * pi * mu0 * sigma
        a = 1.4 * (self.rq_m**2) * np.pi * MU0 * self.sigma_s_per_m
        x = a * f
        inv_1px2 = 1.0 / (1.0 + x * x)
        K = 1.0 + (2.0 / np.pi) * float(np.arctan(x))
        dK = (2.0 / np.pi) * a * inv_1px2
        d2K = (2.0 / np.pi) * (-2.0 * (a**2) * x * (inv_1px2**2))
        val = rs * K
        d1 = drs * K + rs * dK
        d2 = d2rs * K + 2.0 * drs * dK + rs * d2K
        return complex(val, val), complex(d1, d1), complex(d2, d2)

    def boundary_matrix_coeff(self, freq_hz: float | complex) -> complex:
        """Semi-affine coefficient `j * omega * mu_0 / Z_s(f)` for boundary mass term."""
        f: float | complex = (
            complex(max(freq_hz.real, 1.0), freq_hz.imag)
            if isinstance(freq_hz, complex) and freq_hz.imag != 0.0
            else max(float(freq_hz.real), 1.0)
        )
        w = 2.0 * np.pi * f
        zs = self.eval_zs(f)
        return complex((1j * w * MU0) / zs)

    def build_boundary_mass(
        self, n_dof: int, boundary_dofs: np.ndarray, weights: np.ndarray | None = None
    ) -> sparse.csr_matrix:
        """Build diagonal/weighted tangential surface mass matrix on SIBC DOFs."""
        dofs = np.asarray(boundary_dofs, dtype=np.int64).ravel()
        w = (
            np.ones(dofs.size, dtype=np.complex128)
            if weights is None
            else np.asarray(weights, dtype=np.complex128).ravel()
        )
        return sparse.csr_matrix((w, (dofs, dofs)), shape=(n_dof, n_dof), dtype=np.complex128)


@dataclass(slots=True, frozen=True)
class HuraySIBC:
    """Opt-in Huray snowball surface roughness & finite-thickness conductor impedance.

    ``K_huray(f) = 1 + (3 / 2) * sum_i (N_i * 4 pi r_i^2 / A_tile) / (1 + d/r_i + 0.5*(d/r_i)^2)``
    Optionally multiplies smooth surface impedance by ``coth((1+j)*thickness_m/delta)`` when
    ``thickness_m`` is specified (sub-skin-depth thin traces).
    """

    sigma_s_per_m: float = 5.8e7
    snowball_radii_m: tuple[float, ...] = (0.5e-6,)
    snowball_counts: tuple[float, ...] = (14.0,)
    flat_tile_area_m2: float = 100.0e-12
    thickness_m: float | None = None

    def skin_depth(self, freq_hz: float) -> float:
        f = max(float(freq_hz), 1.0)
        return float(1.0 / np.sqrt(np.pi * f * MU0 * self.sigma_s_per_m))

    def roughness_factor(self, freq_hz: float) -> float:
        delta = self.skin_depth(freq_hz)
        area = max(float(self.flat_tile_area_m2), 1e-30)
        acc = 0.0
        for r_i, n_i in zip(self.snowball_radii_m, self.snowball_counts, strict=True):
            r = max(float(r_i), 1e-12)
            x = delta / r
            acc += (float(n_i) * 4.0 * np.pi * (r * r) / area) / (1.0 + x + 0.5 * x * x)
        return float(1.0 + 1.5 * acc)

    def eval_zs(self, freq_hz: float) -> complex:
        f = max(float(freq_hz), 1.0)
        delta = self.skin_depth(f)
        rs = float(np.sqrt(np.pi * f * MU0 / self.sigma_s_per_m))
        zs = complex(rs, rs) * self.roughness_factor(f)
        if self.thickness_m is not None and self.thickness_m > 0.0:
            g = complex(1.0, 1.0) * (float(self.thickness_m) / max(delta, 1e-30))
            if g.real < 20.0:
                zs = zs * (np.cosh(g) / np.sinh(g))
        return complex(zs)

    def boundary_matrix_coeff(self, freq_hz: float) -> complex:
        f = max(float(freq_hz), 1.0)
        return complex((1j * 2.0 * np.pi * f * MU0) / self.eval_zs(f))


__all__ = ["HuraySIBC", "LeontovichSIBC", "MU0"]
