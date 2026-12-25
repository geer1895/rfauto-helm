"""Lightweight 2.5D complex-symmetric PML FDFD testbed for CI regression & demos.

Discretizes the TE10-like scalar Helmholtz operator on `(nz, nx)` with PEC side walls (`y=0`,
`y=a`), complex coordinate-stretching PML at both longitudinal ends, and optional dielectric
iris resonators or thin high-contrast foils. Strictly satisfies `A^T = A != A^H` (reciprocal
complex-symmetric), semi-affine decomposition `A(f) = K - k0(f)^2 M`, and exact discrete
waveguide Green-function S-parameter extraction (ZERO silent passivity enforcement).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S


@dataclass(slots=True)
class FDFD2p5DSystem:
    """Assembled semi-affine 2.5D complex-symmetric PML FDFD waveguide/cavity system."""

    nz: int
    nx: int
    hz: float
    hx: float
    a_m: float
    port_sep_m: float
    K: sparse.csr_matrix
    M: sparse.csr_matrix
    B: np.ndarray  # (N, 2) normalized TE10 port excitation/observation vectors
    iz_port1: int
    iz_port2: int
    kc_h_sq: float  # Exact discrete transverse TE10 eigenvalue
    sym_perm_z: np.ndarray | None = None
    sym_sign_z: np.ndarray | None = None
    sym_perm_x: np.ndarray | None = None
    sym_sign_x: np.ndarray | None = None

    def coeff_fn(self, freq_hz: float | complex) -> tuple[complex, complex]:
        f = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        return (1.0, -(k0**2))

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        c0, c1 = self.coeff_fn(freq_hz)
        return (c0 * self.K + c1 * self.M).tocsr()

    def _lattice_e_inc(self, freq_hz: float) -> complex:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        kappa_sq = (k0**2) - self.kc_h_sq
        c_val = 2.0 - (self.hz**2) * kappa_sq
        root = np.sqrt(c_val**2 - 4.0 + 0j)
        lam1 = 0.5 * (c_val + root)
        lam2 = 0.5 * (c_val - root)
        if abs(lam1) < abs(lam2) - 1e-13:
            lam = lam1
        elif abs(lam2) < abs(lam1) - 1e-13:
            lam = lam2
        else:
            lam = lam1 if lam1.imag < 0.0 else lam2
        denom = (1.0 / lam) - lam
        if abs(denom) <= 1.0e-14:
            raise ValueError(
                f"Discrete waveguide mode is at exact cutoff/Bragg degeneracy at f={freq_hz:.6e} Hz"
            )
        return complex(self.hz / denom)

    def s_error_scale(self, freq_hz: float) -> float:
        """Scale factor converting raw reaction error to physical S-parameter error."""
        return abs(self._lattice_e_inc(freq_hz))

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        """Convert discrete Green-function reaction matrix to exact physical S-parameters."""
        e_inc = self._lattice_e_inc(freq_hz)
        s_phys = s_raw / e_inc
        s_phys[0, 0] -= 1.0
        s_phys[1, 1] -= 1.0
        return s_phys

    @property
    def symmetry_pair(self) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        perms: list[np.ndarray] = []
        signs: list[np.ndarray] = []
        if self.sym_perm_z is not None and self.sym_sign_z is not None:
            perms.append(self.sym_perm_z)
            signs.append(self.sym_sign_z)
        if self.sym_perm_x is not None and self.sym_sign_x is not None:
            perms.append(self.sym_perm_x)
            signs.append(self.sym_sign_x)
        if not perms:
            return None
        return (perms, signs)


def _assemble_2p5d_system(
    nz: int,
    nx: int,
    a_m: float,
    z_len_m: float,
    pml_cells: int,
    iz_port1: int,
    iz_port2: int,
    eps_grid: np.ndarray,
    *,
    pml_strength: float = 8.0,
    symmetric_z: bool = False,
) -> FDFD2p5DSystem:
    if nz <= 2 or nx <= 0:
        raise ValueError(f"Expected nz > 2 and nx > 0, got nz={nz}, nx={nx}")
    if pml_cells <= 0 or 2 * pml_cells >= nz:
        raise ValueError(
            "Expected 0 < pml_cells < nz // 2 so interior cavity exists, "
            f"got pml_cells={pml_cells}, nz={nz}"
        )
    hz = z_len_m / float(nz + 1)
    hx = a_m / float(nx + 1)
    n_tot = nz * nx

    # Complex coordinate stretching PML in z (exact complex-symmetric discretization)
    z_idx = np.arange(nz, dtype=np.float64)
    sigma_z = np.zeros(nz, dtype=np.float64)
    pw = float(pml_cells)
    left_m = z_idx < pw
    right_m = z_idx >= (nz - pw)
    sigma_z[left_m] = pml_strength * ((pw - z_idx[left_m]) / pw) ** 3
    sigma_z[right_m] = pml_strength * ((z_idx[right_m] - (nz - pw - 1.0)) / pw) ** 3
    # Enforce exact mirror symmetry on PML profile when requested
    if symmetric_z:
        sigma_z = 0.5 * (sigma_z + sigma_z[::-1])
    sz = 1.0 - 1j * sigma_z  # shape (nz,)

    # 1D z-operator: K_z = -d/dz (1/sz d/dz), M_z = diag(sz)
    sz_half = 0.5 * (sz[:-1] + sz[1:])
    inv_sz_h = 1.0 / sz_half
    kz_main = np.zeros(nz, dtype=np.complex128)
    kz_main[:-1] += inv_sz_h / (hz**2)
    kz_main[1:] += inv_sz_h / (hz**2)
    kz_main[0] += (1.0 / sz[0]) / (hz**2)
    kz_main[-1] += (1.0 / sz[-1]) / (hz**2)
    kz_off = -inv_sz_h / (hz**2)
    Kz_1d = sparse.diags(
        [kz_off, kz_main, kz_off], offsets=[-1, 0, 1], shape=(nz, nz), format="csr"
    )

    # 1D x-operator (Dirichlet PEC walls at x=0 and x=a): K_x = -d^2/dx^2
    kx_main = np.full(nx, 2.0 / (hx**2), dtype=np.complex128)
    kx_off = np.full(nx - 1, -1.0 / (hx**2), dtype=np.complex128)
    Kx_1d = sparse.diags(
        [kx_off, kx_main, kx_off], offsets=[-1, 0, 1], shape=(nx, nx), format="csr"
    )

    # Assemble 2D Kronecker product with PML stretching sz in x-stiffness and mass:
    #   -d/dz(1/sz dE/dz) - sz d^2E/dx^2 - k0^2 sz eps_r(z, x) E = 0
    Ix = sparse.eye(nx, format="csr", dtype=np.complex128)
    Sz = sparse.diags([sz], offsets=[0], shape=(nz, nz), format="csr")
    K = (sparse.kron(Kz_1d, Ix, format="csr") + sparse.kron(Sz, Kx_1d, format="csr")).tocsr()

    eps_flat = (sz[:, np.newaxis] * eps_grid).ravel()
    M = sparse.diags([eps_flat], offsets=[0], shape=(n_tot, n_tot), format="csr")

    # Exact discrete TE10 transverse mode profile & eigenvalue
    ix = np.arange(1, nx + 1, dtype=np.float64)
    phi1 = np.sin(np.pi * ix / float(nx + 1))
    phi1 = phi1 / np.linalg.norm(phi1)
    kc_h_sq = float((2.0 - 2.0 * np.cos(np.pi / float(nx + 1))) / (hx**2))

    # Normalized port excitation vectors scaled by 1/sqrt(hz) so discrete reaction matches G(0,0)
    B = np.zeros((n_tot, 2), dtype=np.complex128)
    port_scale = 1.0 / np.sqrt(hz)
    B[iz_port1 * nx : (iz_port1 + 1) * nx, 0] = phi1 * port_scale
    B[iz_port2 * nx : (iz_port2 + 1) * nx, 1] = phi1 * port_scale

    sym_perm_z: np.ndarray | None = None
    sym_sign_z: np.ndarray | None = None
    sym_perm_x: np.ndarray | None = None
    sym_sign_x: np.ndarray | None = None
    idx_2d = np.arange(n_tot, dtype=np.int64).reshape(nz, nx)
    if symmetric_z and (nz % 2 == 0):
        # Mirror z -> nz - 1 - z (exact signed permutation with +1 sign for Ey)
        sym_perm_z = np.ascontiguousarray(idx_2d[::-1, :].ravel())
        sym_sign_z = np.ones(n_tot, dtype=np.float64)
    if (
        (nx >= 4)
        and (nx % 2 == 0)
        and bool(np.allclose(eps_grid, eps_grid[:, ::-1], rtol=0.0, atol=1e-13))
    ):
        # Mirror x -> nx - 1 - x (TE10 sin(pi*x/a) is strictly X-even -> halves DOFs & RAM!)
        sym_perm_x = np.ascontiguousarray(idx_2d[:, ::-1].ravel())
        sym_sign_x = np.ones(n_tot, dtype=np.float64)

    return FDFD2p5DSystem(
        nz=nz,
        nx=nx,
        hz=hz,
        hx=hx,
        a_m=a_m,
        port_sep_m=float(iz_port2 - iz_port1) * hz,
        K=K,
        M=M,
        B=B,
        iz_port1=iz_port1,
        iz_port2=iz_port2,
        kc_h_sq=kc_h_sq,
        sym_perm_z=sym_perm_z,
        sym_sign_z=sym_sign_z,
        sym_perm_x=sym_perm_x,
        sym_sign_x=sym_sign_x,
    )


def build_wr90_waveguide_2p5d(
    *,
    nz: int = 360,
    nx: int = 64,
    a_m: float = 0.02286,
    port_sep_m: float = 0.044625,
    pml_cells: int = 72,
    pml_strength: float = 10.0,
) -> FDFD2p5DSystem:
    """Build an empty WR-90 TE10 waveguide 2.5D PML FDFD system (`E_max < -55 dB` vs analytic)."""
    eps_grid = np.ones((nz, nx), dtype=np.complex128)
    pad = min(8, max(1, (nz - 2 * pml_cells - 2) // 4))
    iz1 = pml_cells + pad
    iz2 = nz - pml_cells - pad - 1
    hz = float(port_sep_m) / float(max(iz2 - iz1, 1))
    z_len_m = hz * float(nz + 1)
    return _assemble_2p5d_system(
        nz,
        nx,
        a_m,
        z_len_m,
        pml_cells,
        iz1,
        iz2,
        eps_grid,
        pml_strength=pml_strength,
        symmetric_z=(nz % 2 == 0),
    )


def build_high_q_iris_cavity_2p5d(
    *,
    nz: int = 160,
    nx: int = 16,
    a_m: float = 0.02286,
    pml_cells: int | None = None,
    iris_eps: float = 14.0,
    loss_tan: float = 1e-4,
    pml_strength: float = 5.0,
) -> FDFD2p5DSystem:
    """Build a symmetric dual-iris high-Q X-band resonant cavity 2.5D PML FDFD system."""
    eff_pml = int(pml_cells) if pml_cells is not None else min(40, max(4, nz // 4))
    eps_grid = np.full((nz, nx), 1.0 - 1j * loss_tan, dtype=np.complex128)
    iz1 = eff_pml + 3
    iz2 = nz - eff_pml - 4

    # Place two EXACTLY mirror-symmetric high-contrast dielectric irises with narrow windows
    iris_w = 2
    iris_off = 12 if (nz // 2 - 12 > iz1) else max(2, (nz - 2 * eff_pml) // 4)
    iris_z1 = nz // 2 - iris_off
    iris_z2 = nz - iris_z1 - iris_w
    window_half = max(1, nx // 6)
    cx = nx // 2
    iris_val = complex(iris_eps, -iris_eps * loss_tan * 2.0)

    for z0 in (iris_z1, iris_z2):
        for z_i in range(z0, z0 + iris_w):
            for x_i in range(nx):
                if abs(x_i - (cx - 0.5)) > window_half:
                    eps_grid[z_i, x_i] = iris_val

    z_len_m = 0.090
    return _assemble_2p5d_system(
        nz,
        nx,
        a_m,
        z_len_m,
        eff_pml,
        iz1,
        iz2,
        eps_grid,
        pml_strength=pml_strength,
        symmetric_z=(nz % 2 == 0),
    )


@dataclass(slots=True)
class ParametricFDFD2p5DSystem:
    """Three-component affine 2.5D dual-iris cavity: `K + c_cav M_cavity + c_iris M_iris`."""

    nz: int
    nx: int
    hz: float
    hx: float
    a_m: float
    port_sep_m: float
    K: sparse.csr_matrix
    M_cavity: sparse.csr_matrix
    M_iris: sparse.csr_matrix
    B: np.ndarray
    iz_port1: int
    iz_port2: int
    kc_h_sq: float
    iris_dofs: np.ndarray
    sym_perm_z: np.ndarray | None = None
    sym_sign_z: np.ndarray | None = None
    sym_perm_x: np.ndarray | None = None
    sym_sign_x: np.ndarray | None = None

    def make_coeff_fn(
        self,
        iris_eps: float,
        *,
        loss_tan: float = 1e-4,
        cavity_eps: float = 1.0,
    ) -> Callable[[float], tuple[complex, complex, complex]]:
        cav_val = complex(cavity_eps, -cavity_eps * loss_tan)
        iris_val = complex(iris_eps, -iris_eps * loss_tan * 2.0)

        def _coeffs(freq_hz: float) -> tuple[complex, complex, complex]:
            k0_sq = (2.0 * np.pi * float(freq_hz) / C0_M_PER_S) ** 2
            return (1.0, -k0_sq * cav_val, -k0_sq * iris_val)

        return _coeffs

    def assemble(
        self,
        freq_hz: float,
        iris_eps: float,
        *,
        loss_tan: float = 1e-4,
        cavity_eps: float = 1.0,
    ) -> sparse.csr_matrix:
        c0, c1, c2 = self.make_coeff_fn(iris_eps, loss_tan=loss_tan, cavity_eps=cavity_eps)(
            freq_hz
        )
        return (c0 * self.K + c1 * self.M_cavity + c2 * self.M_iris).tocsr()

    def _lattice_e_inc(self, freq_hz: float) -> complex:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        kappa_sq = (k0**2) - self.kc_h_sq
        c_val = 2.0 - (self.hz**2) * kappa_sq
        root = np.sqrt(c_val**2 - 4.0 + 0j)
        lam1 = 0.5 * (c_val + root)
        lam2 = 0.5 * (c_val - root)
        if abs(lam1) < abs(lam2) - 1e-13:
            lam = lam1
        elif abs(lam2) < abs(lam1) - 1e-13:
            lam = lam2
        else:
            lam = lam1 if lam1.imag < 0.0 else lam2
        denom = (1.0 / lam) - lam
        if abs(denom) <= 1.0e-14:
            raise ValueError(
                f"Discrete waveguide mode is at exact cutoff/Bragg degeneracy at f={freq_hz:.6e} Hz"
            )
        return complex(self.hz / denom)

    def s_error_scale(self, freq_hz: float) -> float:
        return abs(self._lattice_e_inc(freq_hz))

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        e_inc = self._lattice_e_inc(freq_hz)
        s_phys = s_raw / e_inc
        s_phys[0, 0] -= 1.0
        s_phys[1, 1] -= 1.0
        return s_phys

    @property
    def symmetry_pair(self) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        perms: list[np.ndarray] = []
        signs: list[np.ndarray] = []
        if self.sym_perm_z is not None and self.sym_sign_z is not None:
            perms.append(self.sym_perm_z)
            signs.append(self.sym_sign_z)
        if self.sym_perm_x is not None and self.sym_sign_x is not None:
            perms.append(self.sym_perm_x)
            signs.append(self.sym_sign_x)
        if not perms:
            return None
        return (perms, signs)


def build_parametric_iris_cavity_2p5d(
    *,
    nz: int = 160,
    nx: int = 16,
    a_m: float = 0.02286,
    pml_cells: int = 40,
    pml_strength: float = 5.0,
) -> ParametricFDFD2p5DSystem:
    """Build mirror-symmetric dual-iris cavity split cleanly into `(K, M_cavity, M_iris)`."""
    mask_iris = np.zeros((nz, nx), dtype=np.float64)
    iris_w = 2
    iris_z1 = nz // 2 - 12
    iris_z2 = nz - iris_z1 - iris_w
    window_half = max(1, nx // 6)
    cx = nx // 2
    for z0 in (iris_z1, iris_z2):
        for z_i in range(z0, z0 + iris_w):
            for x_i in range(nx):
                if abs(x_i - (cx - 0.5)) > window_half:
                    mask_iris[z_i, x_i] = 1.0

    base = _assemble_2p5d_system(
        nz,
        nx,
        a_m,
        0.090,
        pml_cells,
        pml_cells + 3,
        nz - pml_cells - 4,
        np.ones((nz, nx), dtype=np.complex128),
        pml_strength=pml_strength,
        symmetric_z=(nz % 2 == 0),
    )
    sz_eps = base.M.diagonal()
    iris_flat = mask_iris.ravel()
    M_iris = sparse.diags([sz_eps * iris_flat], offsets=[0], shape=base.M.shape, format="csr")
    M_cavity = sparse.diags(
        [sz_eps * (1.0 - iris_flat)], offsets=[0], shape=base.M.shape, format="csr"
    )
    iris_dofs = np.nonzero(iris_flat > 0.5)[0].astype(np.int64)
    return ParametricFDFD2p5DSystem(
        nz=base.nz,
        nx=base.nx,
        hz=base.hz,
        hx=base.hx,
        a_m=base.a_m,
        port_sep_m=base.port_sep_m,
        K=base.K,
        M_cavity=M_cavity,
        M_iris=M_iris,
        B=base.B,
        iz_port1=base.iz_port1,
        iz_port2=base.iz_port2,
        kc_h_sq=base.kc_h_sq,
        iris_dofs=iris_dofs,
        sym_perm_z=base.sym_perm_z,
        sym_sign_z=base.sym_sign_z,
    )


def build_thin_foil_contrast_2p5d(
    *,
    nz: int = 64,
    nx: int = 12,
    a_m: float = 0.02286,
    pml_cells: int = 12,
    contrast: float = 1e5,
) -> FDFD2p5DSystem:
    """Build a thin-layer high-contrast stress testbed (mimicking thin copper/high-k foil)."""
    eps_grid = np.ones((nz, nx), dtype=np.complex128) * (1.0 - 1e-4j)
    mid_z = nz // 2
    eps_grid[mid_z : mid_z + 1, : nx // 3] = complex(contrast, -contrast * 1e-2)
    return _assemble_2p5d_system(
        nz,
        nx,
        a_m,
        0.060,
        pml_cells,
        pml_cells + 3,
        nz - pml_cells - 4,
        eps_grid,
        pml_strength=10.0,
        symmetric_z=False,
    )


__all__ = [
    "FDFD2p5DSystem",
    "ParametricFDFD2p5DSystem",
    "build_high_q_iris_cavity_2p5d",
    "build_parametric_iris_cavity_2p5d",
    "build_thin_foil_contrast_2p5d",
    "build_wr90_waveguide_2p5d",
]
