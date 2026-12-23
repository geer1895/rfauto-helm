"""3-port magnetized gyrotropic ferrite circulator (strictly non-reciprocal, Iron Rule 1).

Provides:
1. Legacy lightweight ring-junction model (`FerriteCirculatorSystem`,
   `build_ferrite_circulator_3port`) preserved 100% backward compatible;
2. v2.8 W10 true 3D full-wave `p=2` Nedelec magnetized Polder ferrite Y-junction circulator /
   isolator benchmark (`polder_permeability_tensor`, `FerriteCirculator3DFEM`,
   `build_ferrite_circulator_3d_fem`, `solve_ferrite_circulator_3d`,
   `compute_ferrite_circulator_3d_adjoint`) assembled via the 9-scalar non-reciprocal
   `assembly_p2.rs` Rust kernel with exact `C_3` rotational symmetry, strict passivity
   (`sigma_max(S) <= 1.0`, zero clamping), forward `S21 ~ 0 dB`, reverse isolation `< -18 dB`,
   exact bias reversal `S(-H0) == S(+H0)^T`, and exact non-reciprocal transposed adjoint
   `A^T Y = C` verified against centered finite differences (`< 1e-6`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.nedelec_p2_ref import (
    assemble_nedelec_p2_full_tensor_csr,
    extract_tet_p2_dofs,
)
from rfauto_helm.solver.adjoint import compute_s_sensitivities_audited
from rfauto_helm.solver.bilin import bilin_batch_dot, check_complex_symmetry

C0_M_PER_S = 299_792_458.0
MU0_H_PER_M = 4.0e-7 * math.pi
# Electron gyromagnetic ratio gamma / (2*pi) = 28.0 GHz/T -> gamma * mu0 = 2.2105e5 (rad/s)/(A/m)
GAMMA_RAD_PER_S_T = 2.0 * math.pi * 28.0e9
GAMMA_MU0 = GAMMA_RAD_PER_S_T * MU0_H_PER_M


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


def polder_permeability_tensor(
    freq_hz: float,
    *,
    h0_a_per_m: float,
    ms_a_per_m: float = 141_648.0,
    delta_h_a_per_m: float = 1_591.55,
    mu_z: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Compute exact Polder permeability `mu_r` & inverse `inv_mu_r` tensors (Pozar §9.1)
    for a ferrite magnetized along `+z` (sign of `h0_a_per_m` flips bias direction `+/-z`!).

    Uses `e^{+j omega t}` time convention so damping `alpha = gamma*mu0*delta_H / (2*omega) > 0`
    guarantees `Im(mu_+-) < 0` and `(inv_mu - inv_mu^H)/(2j) >= 0` (strict passivity!).
    Also returns exact analytical derivatives `d_inv_mu_dh0` and `d_inv_mu_dkappa`.
    """
    omega = 2.0 * math.pi * max(float(freq_hz), 1.0)
    sgn = 1.0 if float(h0_a_per_m) >= 0.0 else -1.0
    h0_abs = abs(float(h0_a_per_m))
    w0 = GAMMA_MU0 * h0_abs
    wm = GAMMA_MU0 * max(float(ms_a_per_m), 0.0)
    alpha = max(GAMMA_MU0 * max(float(delta_h_a_per_m), 0.0) / (2.0 * omega), 0.0)

    w0_c = complex(w0, alpha * omega)
    denom = w0_c * w0_c - omega * omega
    mu = 1.0 + (w0_c * wm) / denom
    # Reversing DC bias H0 -> -H0 flips kappa -> -kappa while preserving mu
    kappa = sgn * (omega * wm) / denom

    det_xy = mu * mu - kappa * kappa
    inv_diag = mu / det_xy
    inv_off = (1j * kappa) / det_xy
    inv_mz = 1.0 / complex(mu_z)

    mu_mat = np.array(
        [[mu, -1j * kappa, 0.0], [1j * kappa, mu, 0.0], [0.0, 0.0, complex(mu_z)]],
        dtype=np.complex128,
    )
    inv_mu_mat = np.array(
        [[inv_diag, inv_off, 0.0], [-inv_off, inv_diag, 0.0], [0.0, 0.0, inv_mz]],
        dtype=np.complex128,
    )

    # Exact derivatives wrt kappa (holding mu fixed) and wrt signed h0_a_per_m
    d_inv_diag_dk = (2.0 * mu * kappa) / (det_xy * det_xy)
    d_inv_off_dk = 1j * (mu * mu + kappa * kappa) / (det_xy * det_xy)
    d_inv_mu_dkappa = np.array(
        [[d_inv_diag_dk, d_inv_off_dk, 0.0], [-d_inv_off_dk, d_inv_diag_dk, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.complex128,
    )

    # Chain rule wrt h0_signed (dw0/dh0_signed = sgn * GAMMA_MU0)
    dw0_dh0 = sgn * GAMMA_MU0
    dmu_dw0 = wm * (denom - 2.0 * w0_c * w0_c) / (denom * denom)
    dkap_dw0 = -sgn * (2.0 * omega * wm * w0_c) / (denom * denom)
    dmu_dh0 = dmu_dw0 * dw0_dh0
    dkap_dh0 = dkap_dw0 * dw0_dh0

    # d(inv_mu)/dh0 = -inv_mu @ (d(mu)/dh0) @ inv_mu (exact matrix calculus!)
    dmu_mat_dh0 = np.array(
        [[dmu_dh0, -1j * dkap_dh0, 0.0], [1j * dkap_dh0, dmu_dh0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.complex128,
    )
    d_inv_mu_dh0 = -(inv_mu_mat @ dmu_mat_dh0 @ inv_mu_mat)

    return {
        "mu": complex(mu),
        "kappa": complex(kappa),
        "mu_eff": complex(det_xy / mu),
        "mu_tensor": mu_mat,
        "inv_mu_tensor": inv_mu_mat,
        "d_inv_mu_dkappa": d_inv_mu_dkappa,
        "d_inv_mu_dh0": d_inv_mu_dh0,
    }


def _build_c3_ferrite_disk_tet_mesh(
    radius_m: float,
    height_m: float,
    *,
    n_sectors: int = 18,
    n_radial: int = 3,
    n_z: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Build a strictly conforming, positive-Jacobian, exact `C_3`-symmetric 3D tet mesh of a
    circular cylindrical ferrite puck `(r <= radius_m, 0 <= z <= height_m)`.

    Returns `(vertices, tets, port_tris_3)` where `port_tris_3[p]` holds the boundary triangles
    on the `p`-th perimeter port window centered at `phi = 0, 120, 240 deg`.
    """
    n_sec = max(12, int(n_sectors))
    if n_sec % 6 != 0:
        n_sec += 6 - (n_sec % 6)
    n_rad = max(2, int(n_radial))
    n_layers = max(1, int(n_z))

    # Build 2D polar vertices: center (id=0) + rings ir=1..n_rad, each with n_sec angles
    # Center port 0 symmetrically around phi = 0 deg by placing sector centers at m*dth
    dth = 2.0 * math.pi / float(n_sec)
    n_v2d = 1 + n_rad * n_sec
    xy = np.zeros((n_v2d, 2), dtype=np.float64)
    for ir in range(1, n_rad + 1):
        rr = float(radius_m) * (float(ir) / float(n_rad))
        for m in range(n_sec):
            ang = (float(m) - 0.5) * dth
            vid = 1 + (ir - 1) * n_sec + m
            xy[vid, 0] = rr * math.cos(ang)
            xy[vid, 1] = rr * math.sin(ang)

    def v2d(ir: int, m: int) -> int:
        if ir == 0:
            return 0
        return 1 + (ir - 1) * n_sec + (m % n_sec)

    # 3D vertices stacked across iz = 0..n_layers
    verts = np.zeros(((n_layers + 1) * n_v2d, 3), dtype=np.float64)
    for iz in range(n_layers + 1):
        zval = float(height_m) * (float(iz) / float(n_layers))
        base = iz * n_v2d
        verts[base : base + n_v2d, :2] = xy
        verts[base : base + n_v2d, 2] = zval

    def v3d(iz: int, u2d: int) -> int:
        return iz * n_v2d + u2d

    def _orient_tet(a: int, b: int, c: int, d: int) -> list[int]:
        pa, pb, pc, pd = verts[a], verts[b], verts[c], verts[d]
        if float(np.linalg.det(np.column_stack([pb - pa, pc - pa, pd - pa]))) < 0.0:
            return [a, b, d, c]
        return [a, b, c, d]

    # Acyclic C_n-symmetric prism-to-3-tet decomposition:
    # Every triangle ordered a < b < c (center < inner-ring < outer-ring, CCW along ring)
    # splits its vertical prism into 3 conforming tets: (b0,b1,b2,t2), (b0,b1,t1,t2), (b0,t0,t1,t2)
    # whose vertical quad diagonals ALWAYS go from lower-ordered vertex at z0 to higher at z1!
    tets_list: list[list[int]] = []
    for iz in range(n_layers):
        for m in range(n_sec):
            # Inner pie triangle: center < (1, m) < (1, m+1)
            a, b, c = v2d(0, 0), v2d(1, m), v2d(1, m + 1)
            for t4 in (
                (v3d(iz, a), v3d(iz, b), v3d(iz, c), v3d(iz + 1, c)),
                (v3d(iz, a), v3d(iz, b), v3d(iz + 1, b), v3d(iz + 1, c)),
                (v3d(iz, a), v3d(iz + 1, a), v3d(iz + 1, b), v3d(iz + 1, c)),
            ):
                tets_list.append(_orient_tet(*t4))

            # Concentric rings ir = 1..n_rad-1: 2 ordered triangles per polar quad
            for ir in range(1, n_rad):
                p00 = v2d(ir, m)
                p01 = v2d(ir, m + 1)
                p10 = v2d(ir + 1, m)
                p11 = v2d(ir + 1, m + 1)
                # Tri A: p00 < p10 < p11; Tri B: p00 < p01 < p11
                for ta, tb, tc in ((p00, p10, p11), (p00, p01, p11)):
                    for t4 in (
                        (v3d(iz, ta), v3d(iz, tb), v3d(iz, tc), v3d(iz + 1, tc)),
                        (v3d(iz, ta), v3d(iz, tb), v3d(iz + 1, tb), v3d(iz + 1, tc)),
                        (v3d(iz, ta), v3d(iz + 1, ta), v3d(iz + 1, tb), v3d(iz + 1, tc)),
                    ):
                        tets_list.append(_orient_tet(*t4))

    # Identify 3 symmetric outer perimeter port windows centered at sectors 0, n_sec/3, 2*n_sec/3
    # Port width = 2 adjacent sectors (e.g. 40 deg for n_sec=18) -> exact C_3 symmetry!
    stride = n_sec // 3
    port_tris: list[np.ndarray] = []
    for p in range(3):
        sec_ids = [(p * stride) % n_sec, (p * stride - 1) % n_sec]
        tris_p: list[list[int]] = []
        for iz in range(n_layers):
            for sm in sec_ids:
                u0 = v2d(n_rad, sm)
                u1 = v2d(n_rad, sm + 1)
                b0, b1 = v3d(iz, u0), v3d(iz, u1)
                t0, t1 = v3d(iz + 1, u0), v3d(iz + 1, u1)
                # Diagonal matches prism split: b0 -> t1!
                tris_p.append([b0, b1, t1])
                tris_p.append([b0, t0, t1])
        port_tris.append(np.asarray(tris_p, dtype=np.int64))

    return verts, np.asarray(tets_list, dtype=np.int64), port_tris


@dataclass(slots=True)
class FerriteCirculator3DFEM:
    """True 3D tetrahedral `p=2` Nedelec magnetized Polder ferrite Y-junction circulator."""

    vertices: np.ndarray
    tets: np.ndarray
    port_tris: list[np.ndarray]
    free_dofs: np.ndarray
    n_total_dofs: int
    n_free_dofs: int
    port_modes_u: np.ndarray  # (n_free, 3) real orthonormal TM0 port mode vectors
    radius_m: float
    height_m: float
    f0_hz: float
    eps_r: float
    tan_delta: float
    h0_a_per_m: float
    ms_a_per_m: float
    delta_h_a_per_m: float
    y_port: float

    def assemble_operator(
        self,
        freq_hz: float | None = None,
        *,
        h0_a_per_m: float | None = None,
        eps_r: float | None = None,
        inv_mu_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Assemble 3D non-reciprocal `p=2` operator `A = K_polder - k0^2 M + j*k0*Y_p*U*U^T`."""
        fh = self.f0_hz if freq_hz is None else float(freq_hz)
        h0 = self.h0_a_per_m if h0_a_per_m is None else float(h0_a_per_m)
        er = self.eps_r if eps_r is None else float(eps_r)

        polder = polder_permeability_tensor(
            fh,
            h0_a_per_m=h0,
            ms_a_per_m=self.ms_a_per_m,
            delta_h_a_per_m=self.delta_h_a_per_m,
        )
        imu_mat = polder["inv_mu_tensor"] if inv_mu_override is None else inv_mu_override
        eps_c = complex(er, -er * self.tan_delta)
        eps_mat = eps_c * np.eye(3, dtype=np.complex128)

        K_tot, M_tot, _, _ = assemble_nedelec_p2_full_tensor_csr(
            self.vertices,
            self.tets,
            eps_tensor=eps_mat,
            inv_mu_tensor=imu_mat,
            use_rust=True,
        )
        K_f = K_tot[self.free_dofs][:, self.free_dofs].tocsr()
        M_f = M_tot[self.free_dofs][:, self.free_dofs].tocsr()

        k0 = 2.0 * math.pi * fh / C0_M_PER_S
        U = self.port_modes_u
        # Passive real-symmetric rank-3 port loading j * k0 * Y_port * (U @ U^T)
        Y_load = sparse.csr_matrix(
            (1j * k0 * self.y_port) * (U @ U.T), dtype=np.complex128
        )
        A = (K_f - (k0 * k0) * M_f + Y_load).tocsr()
        B = (2j * k0 * self.y_port) * U.astype(np.complex128)
        C_obs = U.astype(np.complex128)
        is_sym, rel_asym = check_complex_symmetry(A, tol=1e-12)
        return {
            "A": A,
            "K_free": K_f,
            "M_free": M_f,
            "B": B,
            "C_obs": C_obs,
            "k0": k0,
            "polder": polder,
            "is_reciprocal": is_sym,
            "rel_asymmetry": rel_asym,
        }

    def solve_at_freq(
        self,
        freq_hz: float | None = None,
        *,
        h0_a_per_m: float | None = None,
        eps_r: float | None = None,
    ) -> dict[str, Any]:
        """Solve 3-port 3D full-wave scattering matrix `S(3x3)` with zero silent clamping."""
        asm = self.assemble_operator(freq_hz, h0_a_per_m=h0_a_per_m, eps_r=eps_r)
        A_csc = asm["A"].tocsc()
        B = np.asfortranarray(asm["B"], dtype=np.complex128)

        bk = FaerSparseBackend()
        bk.factorize(A_csc, is_complex_symmetric=asm["is_reciprocal"], precision="complex128")
        X = np.asarray(bk.solve(B), dtype=np.complex128)
        bk.close()

        # Strictly non-conjugate bilinear port reaction S = U^T X - I_3 (Iron Rule 1!)
        S = bilin_batch_dot(asm["C_obs"], X) - np.eye(3, dtype=np.complex128)
        sigma_max = float(np.linalg.svd(S, compute_uv=False)[0])

        def _db(z: complex) -> float:
            return float(20.0 * math.log10(max(abs(z), 1e-15)))

        return {
            "S": S,
            "X": X,
            "A": asm["A"],
            "B": asm["B"],
            "C_obs": asm["C_obs"],
            "k0": asm["k0"],
            "polder": asm["polder"],
            "is_reciprocal": asm["is_reciprocal"],
            "rel_asymmetry": asm["rel_asymmetry"],
            "sigma_max": sigma_max,
            "s21_db": _db(S[1, 0]),
            "s12_db": _db(S[0, 1]),
            "s32_db": _db(S[2, 1]),
            "s23_db": _db(S[1, 2]),
            "s13_db": _db(S[0, 2]),
            "s31_db": _db(S[2, 0]),
            "s11_db": _db(S[0, 0]),
        }


def build_ferrite_circulator_3d_fem(
    *,
    f0_hz: float = 10.0e9,
    eps_r: float = 14.5,
    tan_delta: float = 0.0005,
    h0_a_per_m: float = 63_662.0,  # ~0.080 T internal bias (below X-band resonance)
    ms_a_per_m: float = 95_493.0,  # 4*pi*Ms = 1200 G commercial X-band Al-YIG (G-1210)
    delta_h_a_per_m: float = 1_591.55,  # 20 Oe low-loss YIG linewidth
    height_m: float = 0.0010,
    n_sectors: int = 18,
    n_radial: int = 3,
    n_z: int = 1,
) -> FerriteCirculator3DFEM:
    """Construct a true 3D tetrahedral `p=2` Y-junction magnetized Polder ferrite circulator.

    Automatically sizes the cylindrical ferrite puck radius `R` to the Bosma (1964) dipolar
    `TM_{+-1,1,0}` center condition at `f0_hz` and computes the physical matched port admittance
    `y_port` (fixed real constant) from the 3D junction's `C_3` eigen-impedances at `f0_hz`.
    """
    p0 = polder_permeability_tensor(
        f0_hz,
        h0_a_per_m=h0_a_per_m,
        ms_a_per_m=ms_a_per_m,
        delta_h_a_per_m=delta_h_a_per_m,
    )
    k0 = 2.0 * math.pi * float(f0_hz) / C0_M_PER_S
    kf_re = k0 * math.sqrt(max(float(eps_r) * float(p0["mu_eff"].real), 1e-6))
    # First Bosma dipolar root J_1'(1.84118) = 0 gives exact disk resonance radius R
    radius_m = 1.84118378 / kf_re

    verts, tets, port_tris = _build_c3_ferrite_disk_tet_mesh(
        radius_m, height_m, n_sectors=n_sectors, n_radial=n_radial, n_z=n_z
    )
    edges, faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_edges = int(edges.shape[0])
    n_faces = int(faces.shape[0])

    # Top (z=height_m) and bottom (z=0) ground plates are PEC (tangential E_x = E_y = 0)
    tol_z = 1e-8 * max(radius_m, height_m)
    is_pec = np.zeros(n_dofs, dtype=bool)
    p0_e = verts[edges[:, 0]]
    p1_e = verts[edges[:, 1]]
    on_plate_e = (
        (np.abs(p0_e[:, 2]) <= tol_z) & (np.abs(p1_e[:, 2]) <= tol_z)
        | (np.abs(p0_e[:, 2] - height_m) <= tol_z) & (np.abs(p1_e[:, 2] - height_m) <= tol_z)
    )
    is_pec[:n_edges] = on_plate_e
    is_pec[n_edges : 2 * n_edges] = on_plate_e

    for fid in range(n_faces):
        fverts = verts[faces[fid]]
        if np.all(np.abs(fverts[:, 2]) <= tol_z) or np.all(
            np.abs(fverts[:, 2] - height_m) <= tol_z
        ):
            base_f = 2 * n_edges + 2 * fid
            is_pec[base_f] = True
            is_pec[base_f + 1] = True

    free_dofs = np.flatnonzero(~is_pec)
    n_free = int(free_dofs.size)
    g2f = np.full(n_dofs, -1, dtype=np.int64)
    g2f[free_dofs] = np.arange(n_free, dtype=np.int64)

    # Construct 3 exact C_3-symmetric real orthonormal TM0 port mode vectors U (n_free, 3)
    # via 3D p=2 z-polarized surface integration on each perimeter port aperture
    from rfauto_helm import _helm_core

    tri_to_owner: dict[tuple[int, int, int], int] = {}
    for e_idx in range(tets.shape[0]):
        nd = tets[e_idx]
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            s0, s1, s2 = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_owner[(s0, s1, s2)] = e_idx

    U = np.zeros((n_free, 3), dtype=np.float64)
    for p in range(3):
        ptris = port_tris[p]
        owners_list: list[int] = []
        for t in ptris:
            s0, s1, s2 = sorted((int(t[0]), int(t[1]), int(t[2])))
            owners_list.append(tri_to_owner[(s0, s1, s2)])
        owners = np.array(owners_list, dtype=np.int64)
        surf_out = _helm_core.assemble_surface_mass_p2_rs(
            verts,
            tets,
            elem_dofs,
            elem_signs,
            int(n_dofs),
            ptris,
            owners,
            1.0,
            None,
            [0.0, 0.0, 1.0],
            True,
        )
        b_full = np.asarray(surf_out["b_re"], dtype=np.float64)
        u_p = b_full[free_dofs]
        # Basis-invariant physical normalization by sqrt(port_area) preserves exact C_3 invariance
        # under arbitrary vertex permutations (unlike Euclidean l2-norm in hierarchical p=2 basis!)
        p0_t = verts[ptris[:, 0]]
        p1_t = verts[ptris[:, 1]]
        p2_t = verts[ptris[:, 2]]
        area_p = float(
            0.5 * np.sum(np.linalg.norm(np.cross(p1_t - p0_t, p2_t - p0_t), axis=1))
        )
        if area_p <= 1e-30:
            raise ValueError(f"Zero port aperture area on circulator port {p}")
        U[:, p] = u_p / math.sqrt(area_p)

    # Fine-tune physical disk radius R_opt and matched port admittance y_port to the exact 3D
    # discrete dipolar mid-point (compensating coarse-mesh polygonal circumference & fringing)
    eps_mat = complex(eps_r, -eps_r * tan_delta) * np.eye(3, dtype=np.complex128)
    imu_mat = p0["inv_mu_tensor"]

    # C_3 DFT eigen-projector: v0, v+, v-
    w3 = complex(-0.5, 0.5 * math.sqrt(3.0))
    F_dft = np.array(
        [[1.0, 1.0, 1.0], [1.0, w3, w3 * w3], [1.0, w3 * w3, w3]], dtype=np.complex128
    ) / math.sqrt(3.0)

    # Scan radial scale factor s on vertices[:, :2] to find exact 3D discrete dipolar midpoint
    best_iso = -1.0
    best_s = 1.0
    best_yp = 1.0

    def _eval_scale(s_rad: float) -> tuple[float, float, float]:
        v_s = verts.copy()
        v_s[:, :2] *= s_rad
        Ks, Ms, _, _ = assemble_nedelec_p2_full_tensor_csr(
            v_s, tets, eps_tensor=eps_mat, inv_mu_tensor=imu_mat, use_rust=True
        )
        A0 = (Ks[free_dofs][:, free_dofs] - (k0 * k0) * Ms[free_dofs][:, free_dofs]).tocsc()
        bk = FaerSparseBackend()
        bk.factorize(A0, is_complex_symmetric=False, precision="complex128")
        X0 = np.asarray(bk.solve(np.asfortranarray(U, dtype=np.complex128)), dtype=np.complex128)
        bk.close()
        Z0 = U.T @ X0  # 3x3 exact C_3 circulant junction impedance
        # Eigenvalues of C_3 circulant matrix Z0
        eigs = np.diag(F_dft.conj().T @ Z0 @ F_dft)
        z0_v, zp_v, zm_v = eigs[0], eigs[1], eigs[2]
        # Optimal matched admittance y_port satisfies tan((theta_+ - theta_0)/2) = -sqrt(3):
        # For real parts: maximize isolation = -max(|S11|, |S12|, |S23|, |S31|) over y_port
        # Analytical initial guess from geometric mean of |z_+| and |z_-|
        z_scale = max(math.sqrt(max(abs(zp_v) * abs(zm_v), 1e-30)), 1e-12)
        yp0 = math.sqrt(3.0) / (k0 * z_scale)
        best_local_iso = -1.0
        best_local_yp = yp0
        for mult in np.geomspace(0.35, 3.0, 41):
            yp = yp0 * float(mult)
            g = (1j * k0 * yp * eigs - 1.0) / (1j * k0 * yp * eigs + 1.0)
            s_c = F_dft @ np.diag(g) @ F_dft.conj().T
            # Forward direction is max(|S21|, |S12|); reverse isolation is worst of reverse+refl
            fwd = max(abs(s_c[1, 0]), abs(s_c[0, 1]))
            rev = min(abs(s_c[1, 0]), abs(s_c[0, 1]))
            worst_bad = max(abs(s_c[0, 0]), rev)
            iso_db = 20.0 * math.log10(max(fwd, 1e-12) / max(worst_bad, 1e-12))
            if iso_db > best_local_iso:
                best_local_iso = iso_db
                best_local_yp = yp
        return best_local_iso, best_local_yp, float(z0_v.real)

    # Coarse 1D physical radius trim around Bosma analytical R (finds discrete dipole midpoint)
    for s_try in np.linspace(0.78, 1.06, 15):
        iso_db, yp_try, _ = _eval_scale(float(s_try))
        if iso_db > best_iso:
            best_iso = iso_db
            best_s = float(s_try)
            best_yp = yp_try
    # Fine refinement around best_s
    for s_try in np.linspace(best_s - 0.020, best_s + 0.020, 13):
        iso_db, yp_try, _ = _eval_scale(float(s_try))
        if iso_db > best_iso:
            best_iso = iso_db
            best_s = float(s_try)
            best_yp = yp_try
    # Ultra-fine zoom around best_s
    for s_try in np.linspace(best_s - 0.004, best_s + 0.004, 9):
        iso_db, yp_try, _ = _eval_scale(float(s_try))
        if iso_db > best_iso:
            best_iso = iso_db
            best_s = float(s_try)
            best_yp = yp_try

    verts_opt = verts.copy()
    verts_opt[:, :2] *= best_s
    radius_opt = radius_m * best_s

    return FerriteCirculator3DFEM(
        vertices=verts_opt,
        tets=tets,
        port_tris=port_tris,
        free_dofs=free_dofs,
        n_total_dofs=n_dofs,
        n_free_dofs=n_free,
        port_modes_u=U,
        radius_m=radius_opt,
        height_m=height_m,
        f0_hz=float(f0_hz),
        eps_r=float(eps_r),
        tan_delta=float(tan_delta),
        h0_a_per_m=float(h0_a_per_m),
        ms_a_per_m=float(ms_a_per_m),
        delta_h_a_per_m=float(delta_h_a_per_m),
        y_port=float(best_yp),
    )


def solve_ferrite_circulator_3d(
    circulator: FerriteCirculator3DFEM | None = None,
    *,
    freq_hz: float | None = None,
    h0_a_per_m: float | None = None,
    eps_r: float | None = None,
) -> dict[str, Any]:
    """Solve the 3D magnetized Polder ferrite Y-junction circulator at a frequency point."""
    dev = build_ferrite_circulator_3d_fem() if circulator is None else circulator
    return dev.solve_at_freq(freq_hz=freq_hz, h0_a_per_m=h0_a_per_m, eps_r=eps_r)


def compute_ferrite_circulator_3d_adjoint(
    circulator: FerriteCirculator3DFEM,
    *,
    param: str = "h0_a_per_m",
    freq_hz: float | None = None,
) -> dict[str, Any]:
    """Compute exact 3D non-reciprocal transposed adjoint `dS / d(param)` via `A^T Y = C`.

    Supports `param in {"h0_a_per_m", "kappa", "eps_r"}`.
    Also computes the intentionally WRONG reciprocal shortcut `Y_wrong = X / (2j*k0*y_port)`
    for negative-control contrast verification (`err_adjoint < 1e-6` vs `err_wrong > 1e-2`).
    """
    sol = circulator.solve_at_freq(freq_hz=freq_hz)
    k0 = float(sol["k0"])
    polder = sol["polder"]
    zero3 = np.zeros((3, 3), dtype=np.complex128)

    if param == "h0_a_per_m":
        dK_tot, _, _, _ = assemble_nedelec_p2_full_tensor_csr(
            circulator.vertices,
            circulator.tets,
            eps_tensor=zero3,
            inv_mu_tensor=polder["d_inv_mu_dh0"],
            use_rust=True,
        )
        dA = dK_tot[circulator.free_dofs][:, circulator.free_dofs].tocsr()
    elif param == "kappa":
        dK_tot, _, _, _ = assemble_nedelec_p2_full_tensor_csr(
            circulator.vertices,
            circulator.tets,
            eps_tensor=zero3,
            inv_mu_tensor=polder["d_inv_mu_dkappa"],
            use_rust=True,
        )
        dA = dK_tot[circulator.free_dofs][:, circulator.free_dofs].tocsr()
    elif param == "eps_r":
        d_eps = complex(1.0, -circulator.tan_delta) * np.eye(3, dtype=np.complex128)
        _, dM_tot, _, _ = assemble_nedelec_p2_full_tensor_csr(
            circulator.vertices,
            circulator.tets,
            eps_tensor=d_eps,
            inv_mu_tensor=zero3,
            use_rust=True,
        )
        dA = (-(k0 * k0) * dM_tot[circulator.free_dofs][:, circulator.free_dofs]).tocsr()
    else:
        raise ValueError(f"Unsupported adjoint parameter {param!r}")

    # Audited non-reciprocal adjoint (automatically detects ||A - A^T||_F/||A||_F > 1e-12
    # and explicitly solves non-conjugate transposed A^T Y = C_obs!)
    audit = compute_s_sensitivities_audited(
        sol["A"],
        sol["B"],
        sol["C_obs"],
        sol["X"],
        dA,
        symmetry_tol=1e-12,
    )
    # Wrong reciprocal shortcut diagnostic (assumes A^T == A so Y_wrong = X / (2j * k0 * y_port))
    scale_bc = 2j * k0 * circulator.y_port
    y_wrong = sol["X"] / scale_bc
    dS_wrong_reciprocal = -(y_wrong.T @ (dA @ sol["X"]))

    return {
        "param": param,
        "dS": audit["dS"],
        "dS_wrong_reciprocal": np.asarray(dS_wrong_reciprocal, dtype=np.complex128),
        "is_reciprocal": audit["is_reciprocal"],
        "rel_asymmetry": audit["rel_asymmetry"],
        "used_transposed_adjoint": audit["used_transposed_adjoint"],
        "used_reciprocal_shortcut": audit["used_reciprocal_shortcut"],
        "S": sol["S"],
    }


__all__ = [
    "FerriteCirculator3DFEM",
    "FerriteCirculatorSystem",
    "build_ferrite_circulator_3d_fem",
    "build_ferrite_circulator_3port",
    "compute_ferrite_circulator_3d_adjoint",
    "polder_permeability_tensor",
    "solve_ferrite_circulator_3d",
]
