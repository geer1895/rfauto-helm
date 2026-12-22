"""Opt-in multi-axis anisotropic coordinate-stretch ALE morphing (`MultiAxisTensorALE3D`).

Enables simultaneous zero-remeshing parametric tuning of X, Y, and Z dimensions across
multiple disjoint geometry zones via the exact transformation-optics metric tensor:
    `Lambda = diag(s_y * s_z / s_x, s_x * s_z / s_y, s_x * s_y / s_z)`
    `eps_eff = eps_r * Lambda,   inv_mu_eff = inv_mu_r * Lambda^{-1}`
with exact analytic shape derivatives `dA / ds_{z, ax}` computed via Rust `p=2` assembly.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.mesh_solver_3d import (
    General3DPortSystem,
    _pad_csr_bottom_right,
    _slice_csr_fast,
)


def _lambda_and_derivs(
    sx: float, sy: float, sz: float
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return `(Lambda, Lambda^{-1}, [dLambda/ds_i], [dLambda^{-1}/ds_i])`."""
    lam = np.array([sy * sz / sx, sx * sz / sy, sx * sy / sz], dtype=np.float64)
    ilam = 1.0 / lam
    dlam = [
        np.array([-sy * sz / (sx * sx), sz / sy, sy / sz], dtype=np.float64),
        np.array([sz / sx, -sx * sz / (sy * sy), sx / sz], dtype=np.float64),
        np.array([sy / sx, sx / sy, -sx * sy / (sz * sz)], dtype=np.float64),
    ]
    dilam = [
        np.array([1.0 / (sy * sz), -sy / (sx * sx * sz), -sz / (sx * sx * sy)], dtype=np.float64),
        np.array([-sx / (sy * sy * sz), 1.0 / (sx * sz), -sz / (sx * sy * sy)], dtype=np.float64),
        np.array([-sx / (sy * sz * sz), -sy / (sx * sz * sz), 1.0 / (sx * sy)], dtype=np.float64),
    ]
    return lam, ilam, dlam, dilam


class MultiAxisTensorALE3D:
    """Zero-remeshing multi-zone 3-axis coordinate-stretch engine with exact analytic dA/ds."""

    def __init__(
        self,
        sys_obj: General3DPortSystem,
        zone_masks: list[np.ndarray],
    ) -> None:
        self.sys = sys_obj
        self.masks = [np.asarray(m, dtype=bool).ravel() for m in zone_masks]
        for zi, m in enumerate(self.masks):
            if m.size != sys_obj.n_tets:
                raise ValueError(f"Zone {zi} mask length {m.size} != n_tets {sys_obj.n_tets}")

    def _assemble_km_free(
        self, eps_diag: np.ndarray, imu_diag: np.ndarray
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        from rfauto_helm import _helm_core

        out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
            np.ascontiguousarray(self.sys.vertices, dtype=np.float64),
            np.ascontiguousarray(self.sys.tets, dtype=np.int64),
            np.ascontiguousarray(self.sys.elem_dofs, dtype=np.int64),
            np.ascontiguousarray(self.sys.elem_signs, dtype=np.float64),
            int(self.sys.n_total_dofs),
            np.ascontiguousarray(eps_diag.real, dtype=np.float64),
            np.ascontiguousarray(eps_diag.imag, dtype=np.float64),
            np.ascontiguousarray(imu_diag.real, dtype=np.float64),
            np.ascontiguousarray(imu_diag.imag, dtype=np.float64),
        )
        n_tot = int(self.sys.n_total_dofs)
        K = sparse.csr_matrix(
            (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        M = sparse.csr_matrix(
            (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        K_f = _slice_csr_fast(K, self.sys.free_dofs)
        M_f = _slice_csr_fast(M, self.sys.free_dofs)
        n_aux = int(self.sys.n_free_dofs) - int(len(self.sys.free_dofs))
        if n_aux > 0:
            K_f = _pad_csr_bottom_right(K_f, n_aux)
            M_f = _pad_csr_bottom_right(M_f, n_aux)
        return K_f, M_f

    def assemble_at_scales(
        self,
        freq_hz: float,
        scales_xyz: np.ndarray,
    ) -> sparse.csr_matrix:
        """Assemble 3D operator `A(f, s)` for zone stretch factors `(n_zones, 3)`."""
        sc = np.asarray(scales_xyz, dtype=np.float64).reshape(len(self.masks), 3)
        if bool(np.any(sc <= 0.0)):
            raise ValueError("All ALE stretch factors must be strictly positive")

        eps_new = self.sys.eps_diag.copy()
        imu_new = self.sys.inv_mu_diag.copy()
        for zi, mask in enumerate(self.masks):
            if not bool(np.any(mask)):
                continue
            lam, ilam, _, _ = _lambda_and_derivs(
                float(sc[zi, 0]), float(sc[zi, 1]), float(sc[zi, 2])
            )
            eps_new[mask] = self.sys.eps_diag[mask] * lam[np.newaxis, :]
            imu_new[mask] = self.sys.inv_mu_diag[mask] * ilam[np.newaxis, :]

        K_f, M_f = self._assemble_km_free(eps_new, imu_new)
        coeffs = self.sys.coeff_fn(freq_hz)
        A = complex(coeffs[0]) * K_f + complex(coeffs[1]) * M_f
        rest_comps = self.sys.semi_affine_components[2:]
        for c_val, mat_q in zip(coeffs[2:], rest_comps, strict=True):
            A = A + complex(c_val) * mat_q
        return A.tocsr()

    def assemble_derivative(
        self,
        freq_hz: float,
        scales_xyz: np.ndarray,
        zone_idx: int,
        axis: int,
    ) -> sparse.csr_matrix:
        """Assemble exact analytic operator derivative `dA / ds_{zone_idx, axis}`."""
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        sc = np.asarray(scales_xyz, dtype=np.float64).reshape(len(self.masks), 3)
        mask = self.masks[int(zone_idx)]
        _, _, dlam, dilam = _lambda_and_derivs(
            float(sc[zone_idx, 0]), float(sc[zone_idx, 1]), float(sc[zone_idx, 2])
        )
        d_eps = np.zeros_like(self.sys.eps_diag)
        d_imu = np.zeros_like(self.sys.inv_mu_diag)
        d_eps[mask] = self.sys.eps_diag[mask] * dlam[axis][np.newaxis, :]
        d_imu[mask] = self.sys.inv_mu_diag[mask] * dilam[axis][np.newaxis, :]
        dK, dM = self._assemble_km_free(d_eps, d_imu)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        return (dK - (k0 * k0) * dM).tocsr()


__all__ = ["MultiAxisTensorALE3D"]
