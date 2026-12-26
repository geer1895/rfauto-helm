"""Exact dispersive 2D waveport FEM eigensolver + per-port Rayleigh-Ritz reduced basis.

Iron Rule 1: ALL port mode inner products and reaction projections strictly use
`rfauto_helm.solver.bilin.bilin_dot` (ZERO `.vdot` calls anywhere in this module!).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.solver.bilin import bilin_dot


@dataclass(slots=True)
class WaveportModes2D:
    """Computed 2D waveport eigenmodes sorted by ascending cutoff wavenumber `k_c`."""

    freq_hz: float
    kc: np.ndarray  # (n_modes,) cutoff wavenumbers [rad/m]
    fc_hz: np.ndarray  # (n_modes,) cutoff frequencies [Hz]
    gamma: np.ndarray  # (n_modes,) complex propagation constants [1/m]
    modes: np.ndarray  # (n_dof, n_modes) bilinear-orthonormal modal vectors


def _build_2d_te_operators(
    a_m: float,
    b_m: float,
    nx: int,
    ny: int,
    eps_r_grid: np.ndarray | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble 2D Neumann-boundary TE scalar Helmholtz operators `(K_t, M_t)`."""
    hx = float(a_m) / float(nx)
    hy = float(b_m) / float(ny)

    # 1D cell-centered Neumann finite-volume Laplacian (exact homogeneous dH_z/dn = 0 walls)
    def neumann_1d(n: int, h: float) -> sparse.csr_matrix:
        main = np.full(n, 2.0 / (h**2), dtype=np.complex128)
        main[0] = 1.0 / (h**2)
        main[-1] = 1.0 / (h**2)
        off = np.full(n - 1, -1.0 / (h**2), dtype=np.complex128)
        return sparse.diags([off, main, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")

    Lx = neumann_1d(nx, hx)
    Ly = neumann_1d(ny, hy)
    Ix = sparse.eye(nx, format="csr", dtype=np.complex128)
    Iy = sparse.eye(ny, format="csr", dtype=np.complex128)
    K_t = (sparse.kron(Iy, Lx, format="csr") + sparse.kron(Ly, Ix, format="csr")).tocsr()

    if eps_r_grid is None:
        weights = np.full(nx * ny, 1.0, dtype=np.complex128)
    else:
        weights = np.asarray(eps_r_grid, dtype=np.complex128).ravel()
        if weights.size != nx * ny:
            raise ValueError(f"eps_r_grid size {weights.size} != nx*ny ({nx * ny})")
    M_t = sparse.diags([weights], offsets=[0], shape=(nx * ny, nx * ny), format="csr")
    return K_t, M_t


def _normalize_modes_bilinear(modes: np.ndarray, M_t: sparse.csr_matrix) -> np.ndarray:
    """Normalize port modes with strict non-conjugate bilinear product `u^T M_t u = 1`."""
    out = modes.copy()
    for j in range(out.shape[1]):
        u = out[:, j]
        norm_sq = bilin_dot(u, M_t @ u)
        scale = np.sqrt(norm_sq) if abs(norm_sq) > 1e-30 else 1.0
        out[:, j] = u / scale
    return out


def solve_rectangular_waveport_2d(
    a_m: float,
    b_m: float,
    nx: int,
    ny: int,
    freq_hz: float,
    *,
    eps_r_grid: np.ndarray | None = None,
    n_modes: int = 4,
) -> WaveportModes2D:
    """Solve dispersive 2D TE waveport generalized eigenproblem `K_t u = k_c^2 M_t u`.

    Drops the trivial constant `k_c = 0` Neumann null-mode automatically so mode 0 is `TE10`.
    """
    K_t, M_t = _build_2d_te_operators(a_m, b_m, nx, ny, eps_r_grid=eps_r_grid)
    n_dof = nx * ny
    k_req = min(n_modes + 1, n_dof - 1)

    if n_dof <= 400:
        evals, evecs = linalg.eig(K_t.toarray(), M_t.toarray(), check_finite=False)
    else:
        v0 = np.ones(n_dof, dtype=np.float64)
        evals, evecs = spla.eigs(K_t, k=k_req, M=M_t, sigma=1e-2, v0=v0)

    order = np.argsort(np.abs(evals))
    evals = evals[order]
    evecs = evecs[:, order]

    # Skip the constant null mode (lam ~ 0)
    non_null = [i for i in range(evals.size) if abs(evals[i]) > 1e-6][:n_modes]
    lam_vals = evals[non_null]
    modes_raw = evecs[:, non_null].astype(np.complex128)
    modes = _normalize_modes_bilinear(modes_raw, M_t)

    # P0-17: K_t u = lam M_t u with M_t = diag(eps_r) => lam = k_c^2 / eps_r,
    # so gamma = sqrt(eps_r * (lam - k0^2)) and k_c = sqrt(eps_r * lam).
    eps_modal = np.array(
        [
            bilin_dot(modes[:, j], M_t @ modes[:, j])
            / max(abs(bilin_dot(modes[:, j], modes[:, j])), 1e-30)
            for j in range(modes.shape[1])
        ],
        dtype=np.complex128,
    )
    # Use exact complex denominator for lossless/lossy consistency
    for j in range(modes.shape[1]):
        u_j = modes[:, j]
        uu = bilin_dot(u_j, u_j)
        if abs(uu) > 1e-30:
            eps_modal[j] = bilin_dot(u_j, M_t @ u_j) / uu
    kc = np.sqrt(eps_modal * lam_vals + 0j)
    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    gamma = np.sqrt(eps_modal * (lam_vals - (k0**2)) + 0j)
    flip = (gamma.real < -1e-15) | ((np.abs(gamma.real) <= 1e-15) & (gamma.imag < 0.0))
    gamma = np.where(flip, -gamma, gamma)
    fc_hz = np.real(np.sqrt(lam_vals + 0j)) * C0_M_PER_S / (2.0 * np.pi)
    return WaveportModes2D(
        freq_hz=float(freq_hz),
        kc=np.real(kc).astype(np.float64),
        fc_hz=fc_hz.astype(np.float64),
        gamma=gamma,
        modes=modes,
    )


class WaveportReducedBasis:
    """Per-port Rayleigh-Ritz reduced basis for fast dispersive port mode evaluation."""

    def __init__(self, K_t: sparse.csr_matrix, M_t: sparse.csr_matrix, basis: np.ndarray) -> None:
        self._K_t = K_t.tocsr()
        self._M_t = M_t.tocsr()
        Q, _ = linalg.qr(np.asarray(basis, dtype=np.complex128), mode="economic")
        self._Q = Q
        # Strictly non-conjugate bilinear Rayleigh-Ritz projection: Q^T K Q, Q^T M Q
        self._K_r = Q.T @ (self._K_t @ Q)
        self._M_r = Q.T @ (self._M_t @ Q)

    def evaluate(self, freq_hz: float, *, n_modes: int = 4) -> WaveportModes2D:
        evals, evecs_r = linalg.eig(self._K_r, self._M_r, check_finite=False)
        order = np.argsort(np.abs(evals))
        evals = evals[order][:n_modes]
        modes = self._Q @ evecs_r[:, order[:n_modes]]
        modes = _normalize_modes_bilinear(modes, self._M_t)
        eps_modal = np.ones(modes.shape[1], dtype=np.complex128)
        for j in range(modes.shape[1]):
            u_j = modes[:, j]
            uu = bilin_dot(u_j, u_j)
            if abs(uu) > 1e-30:
                eps_modal[j] = bilin_dot(u_j, self._M_t @ u_j) / uu
        kc = np.sqrt(eps_modal * evals + 0j)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        gamma = np.sqrt(eps_modal * (evals - (k0**2)) + 0j)
        flip = (gamma.real < -1e-15) | ((np.abs(gamma.real) <= 1e-15) & (gamma.imag < 0.0))
        gamma = np.where(flip, -gamma, gamma)
        fc_hz = np.real(np.sqrt(evals + 0j)) * C0_M_PER_S / (2.0 * np.pi)
        return WaveportModes2D(
            freq_hz=float(freq_hz),
            kc=np.real(kc).astype(np.float64),
            fc_hz=fc_hz.astype(np.float64),
            gamma=gamma,
            modes=modes,
        )


__all__ = ["WaveportModes2D", "WaveportReducedBasis", "solve_rectangular_waveport_2d"]
