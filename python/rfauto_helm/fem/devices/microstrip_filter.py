"""Microstrip stepped-impedance filter on causal Djordjevic-Sarkar FR-4 substrate + SIBC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.fdfd_2p5d import FDFD2p5DSystem, _assemble_2p5d_system
from rfauto_helm.fem.operators.dispersive import DjordjevicSarkarModel
from rfauto_helm.fem.operators.sibc import LeontovichSIBC


@dataclass(slots=True)
class MicrostripFilterSystem:
    """Dispersive microstrip filter (`K + c_sub(f) M_sub + c_air(f) M_air + c_sibc(f) M_sibc`)."""

    base: FDFD2p5DSystem
    M_air: sparse.csr_matrix
    M_sub: sparse.csr_matrix
    M_sibc: sparse.csr_matrix
    substrate: DjordjevicSarkarModel
    sibc: LeontovichSIBC

    @property
    def K(self) -> sparse.csr_matrix:
        return self.base.K

    @property
    def B(self) -> np.ndarray:
        return self.base.B

    def coeff_fn(self, freq_hz: float | complex) -> tuple[complex, complex, complex, complex]:
        f = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0_sq = (2.0 * np.pi * f / C0_M_PER_S) ** 2
        eps_sub, _, _ = self.substrate.eval_with_derivs(f)
        c_sibc = self.sibc.boundary_matrix_coeff(f) * 5e-6
        return (1.0, -k0_sq, -k0_sq * eps_sub, c_sibc)

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        c0, c1, c2, c3 = self.coeff_fn(freq_hz)
        return (c0 * self.K + c1 * self.M_air + c2 * self.M_sub + c3 * self.M_sibc).tocsr()

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        return self.base.s_postprocess(freq_hz, s_raw)

    def s_error_scale(self, freq_hz: float) -> float:
        return self.base.s_error_scale(freq_hz)


def build_microstrip_filter_ds(
    nz: int = 128,
    nx: int = 16,
    pml_cells: int = 32,
) -> MicrostripFilterSystem:
    """Build stepped-impedance microstrip filter on causal Djordjevic-Sarkar substrate."""
    a_m = 0.025  # cutoff 6.0 GHz so 8.5-11.5 GHz is strictly propagating
    z_len_m = 0.080
    eps_ones = np.ones((nz, nx), dtype=np.complex128)
    iz1 = pml_cells + 3
    iz2 = nz - pml_cells - 4
    base = _assemble_2p5d_system(
        nz, nx, a_m, z_len_m, pml_cells, iz1, iz2, eps_ones, pml_strength=5.0, symmetric_z=True
    )
    # Build stepped-impedance substrate mask (3 alternating high/low impedance sections)
    sub_mask = np.zeros((nz, nx), dtype=np.complex128)
    z_s1 = int(nz * 0.34)
    z_s2 = int(nz * 0.66)
    cx = nx / 2.0
    for iz in range(z_s1, z_s2):
        # Wide patch sections near ends & center, narrow inductive necks in between
        rel = (iz - z_s1) / max(z_s2 - z_s1, 1)
        half_w = nx * 0.32 if (rel < 0.25 or 0.40 < rel < 0.60 or rel > 0.75) else nx * 0.14
        for ix in range(nx):
            if abs(ix - (cx - 0.5)) <= half_w:
                sub_mask[iz, ix] = 1.0
    m_diag = base.M.diagonal()
    sub_flat = sub_mask.ravel()
    M_sub = sparse.diags([m_diag * sub_flat], offsets=[0], format="csr")
    M_air = sparse.diags([m_diag * (1.0 - sub_flat)], offsets=[0], format="csr")
    sibc = LeontovichSIBC(sigma_s_per_m=5.8e7, rq_m=0.6e-6)
    M_sibc = sparse.diags([sub_flat.astype(np.complex128)], offsets=[0], format="csr")
    substrate = DjordjevicSarkarModel(eps_r_ref=4.2, tan_d_ref=0.018, f_ref_hz=5.0e9)
    return MicrostripFilterSystem(
        base=base,
        M_air=M_air,
        M_sub=M_sub,
        M_sibc=M_sibc,
        substrate=substrate,
        sibc=sibc,
    )


__all__ = ["MicrostripFilterSystem", "build_microstrip_filter_ds"]
