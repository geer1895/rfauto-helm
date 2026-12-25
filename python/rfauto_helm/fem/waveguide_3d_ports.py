"""Real 3D H(curl) p=1/p=2 Nedelec FEM waveguide & transmission-line solver with modal Robin ports.

Clean-room semi-affine 3D formulation (`e^{+j omega t}` convention):
    A(f) = K - k0(f)^2 * M + j * beta(f) * gamma(f) * (M_port1 + M_port2)
where:
- `(K, M)` are assembled by Rust `helm_core` (`assemble_nedelec_p2_tet_csr` for `p=2` 20-DOF
  or `assemble_nedelec_tet_csr` for `p=1` 6-DOF).
- `(M_port1, M_port2, b_port1, b_port2)` are assembled on port faces `z = z_min` and `z = z_max`
  using an exact 7-point positive-weight Dunavant degree-5 triangle quadrature rule.
- Because `B_unit = [b_port1, b_port2]` is frequency-independent and `A(f)` is strictly
  complex-symmetric (`A^T = A`), the entire sweep runs directly on `run_frequency_sweep`
  with Hermite derivative snapshots, QR-stabilized Roussopoulos gating, and MKL/faer pools.

Supports both built-in structured tet boxes and external Gmsh v4.1 `.msh` unstructured meshes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import (
    LOCAL_EDGES,
    build_graded_tet_box,
    build_structured_tet_box,
    extract_tet_edges,
)

ETA0_OHM = 376.730313668

# Exact 7-point symmetric Dunavant degree-5 triangle quadrature (all strictly positive weights).
_DUNAVANT_7_PTS: tuple[tuple[float, float, float], ...] = (
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.059715871789770, 0.470142064105115, 0.470142064105115),
    (0.470142064105115, 0.059715871789770, 0.470142064105115),
    (0.470142064105115, 0.470142064105115, 0.059715871789770),
    (0.797426985353087, 0.101286507323456, 0.101286507323456),
    (0.101286507323456, 0.797426985353087, 0.101286507323456),
    (0.101286507323456, 0.101286507323456, 0.797426985353087),
)
_DUNAVANT_7_WTS: tuple[float, ...] = (
    0.225000000000000,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
)


def tl_section_analytical(
    freqs_hz: np.ndarray,
    length_m: float,
    z0_ohm: np.ndarray | float,
    beta_rad_per_m: np.ndarray,
    z_ref_ohm: float = 50.0,
) -> np.ndarray:
    """Exact 2-port S-matrix for a uniform lossless section of impedance `z0` vs `z_ref`."""
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    z0 = np.broadcast_to(np.asarray(z0_ohm, dtype=np.complex128), f.shape)
    beta = np.asarray(beta_rad_per_m, dtype=np.complex128)
    gamma = z0 / float(z_ref_ohm)
    r = (gamma - 1.0) / (gamma + 1.0)
    e2 = np.exp(-2j * beta * float(length_m))
    e1 = np.exp(-1j * beta * float(length_m))
    denom = 1.0 - (r * r) * e2
    s11 = r * (1.0 - e2) / denom
    s21 = (1.0 - r * r) * e1 / denom
    S = np.zeros((f.size, 2, 2), dtype=np.complex128)
    S[:, 0, 0] = s11
    S[:, 1, 1] = s11
    S[:, 1, 0] = s21
    S[:, 0, 1] = s21
    return S


def wr90_te10_modal_analytical(
    freqs_hz: np.ndarray,
    length_m: float,
    *,
    a_m: float = 0.02286,
    eps_r: float = 1.0,
    z_ref_ohm: float | None = 50.0,
) -> np.ndarray:
    """Exact WR-90 `TE10` analytical S-matrix (`z_ref_ohm=None` for wave-impedance matched)."""
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    k0 = 2.0 * np.pi * f / C0_M_PER_S
    kc = np.pi / float(a_m)
    k_sq = (k0**2) * float(eps_r)
    if np.any(k_sq <= kc**2):
        raise ValueError("Frequency at or below TE10 cutoff is not supported by modal Robin ports")
    beta = np.sqrt(k_sq - kc**2)
    z_te = (k0 * ETA0_OHM) / beta
    if z_ref_ohm is None:
        return wr90_te10_matched_analytical(f, length_m, a_m=a_m, eps_r=eps_r)
    return tl_section_analytical(f, length_m, z_te, beta, z_ref_ohm=float(z_ref_ohm))


def wr90_te10_matched_analytical(
    freqs_hz: np.ndarray,
    length_m: float,
    *,
    a_m: float = 0.02286,
    eps_r: float = 1.0,
) -> np.ndarray:
    """Exact matched WR-90 `TE10` analytical S-matrix (`S11=S22=0`, `S21=S12=exp(-j beta L)`)."""
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    k0 = 2.0 * np.pi * f / C0_M_PER_S
    kc = np.pi / float(a_m)
    beta = np.sqrt((k0**2) * float(eps_r) - kc**2)
    S = np.zeros((f.size, 2, 2), dtype=np.complex128)
    s21 = np.exp(-1j * beta * float(length_m))
    S[:, 1, 0] = s21
    S[:, 0, 1] = s21
    return S


def parallel_plate_tem_analytical(
    freqs_hz: np.ndarray,
    *,
    length_m: float = 0.020,
    width_m: float = 0.006,
    height_m: float = 0.0006924,
    eps_r: float = 2.1,
    z_ref_ohm: float = 50.0,
) -> np.ndarray:
    """Exact mismatched parallel-plate TEM analytical S-matrix (`Z0 = eta0/sqrt(er)*H/W`)."""
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    beta = (2.0 * np.pi * f / C0_M_PER_S) * np.sqrt(float(eps_r))
    z0 = (ETA0_OHM / np.sqrt(float(eps_r))) * (float(height_m) / float(width_m))
    return tl_section_analytical(f, length_m, z0, beta, z_ref_ohm=z_ref_ohm)


def _te10_section_abcd(
    beta: np.ndarray,
    z_mod: np.ndarray,
    length_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ABCD matrix entries `(A, B, C, D)` of a uniform TE10 waveguide section (`e^{+j omega t}`)."""
    bl = beta * float(length_m)
    # Numerically stable cos/sin for both propagating and evanescent complex propagation constants
    a = np.cos(bl)
    s = np.sin(bl)
    b = 1j * z_mod * s
    c = 1j * s / z_mod
    return a, b, c, a


def wr90_dielectric_slab_analytical(
    freqs_hz: np.ndarray,
    *,
    a_m: float = 0.02286,
    l_air1_m: float = 0.016,
    l_slab_m: float = 0.008,
    l_air2_m: float = 0.016,
    eps_r_slab: float = 9.8,
    tan_delta_slab: float = 0.0,
) -> np.ndarray:
    """Exact generalized TE10 S-matrix for air + dielectric slab + air in rectangular waveguide."""
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    k0 = 2.0 * np.pi * f / C0_M_PER_S
    kc = np.pi / float(a_m)
    if np.any(k0 <= kc):
        raise ValueError("Frequency at or below air TE10 cutoff is not supported")
    beta_air = np.sqrt(k0**2 - kc**2).astype(np.complex128)
    z_air = (k0 * ETA0_OHM) / beta_air

    eps_c = complex(float(eps_r_slab), -float(eps_r_slab) * float(tan_delta_slab))
    beta_slab = np.sqrt((k0**2) * eps_c - kc**2).astype(np.complex128)
    # Enforce e^{+j omega t} passivity branch: Re(beta) >= 0 and Im(beta) <= 0
    flip = (beta_slab.real < 0.0) | ((np.abs(beta_slab.real) < 1e-15) & (beta_slab.imag > 0.0))
    beta_slab = np.where(flip, -beta_slab, beta_slab)
    z_slab = (k0 * ETA0_OHM) / beta_slab

    A1, B1, C1, D1 = _te10_section_abcd(beta_air, z_air, l_air1_m)
    As, Bs, Cs, Ds = _te10_section_abcd(beta_slab, z_slab, l_slab_m)
    A2, B2, C2, D2 = _te10_section_abcd(beta_air, z_air, l_air2_m)

    # M12 = M1 @ Ms
    A12 = A1 * As + B1 * Cs
    B12 = A1 * Bs + B1 * Ds
    C12 = C1 * As + D1 * Cs
    D12 = C1 * Bs + D1 * Ds
    # M = M12 @ M2
    A = A12 * A2 + B12 * C2
    B = A12 * B2 + B12 * D2
    C = C12 * A2 + D12 * C2
    D = C12 * B2 + D12 * D2

    denom = A + B / z_air + C * z_air + D
    s11 = (A + B / z_air - C * z_air - D) / denom
    s22 = (-A + B / z_air - C * z_air + D) / denom
    s21 = 2.0 / denom
    s12 = 2.0 * (A * D - B * C) / denom

    S = np.zeros((f.size, 2, 2), dtype=np.complex128)
    S[:, 0, 0] = s11
    S[:, 1, 1] = s22
    S[:, 1, 0] = s21
    S[:, 0, 1] = s12
    return S


@dataclass(slots=True)
class Waveguide3DPortSystem:
    """Semi-affine 3D H(curl) `p=1`/`p=2` Nedelec system with modal Robin ports."""

    name: str
    order: int
    n_total_dofs: int
    n_free_dofs: int
    n_tets: int
    length_m: float
    a_m: float
    b_m: float
    eps_r: float
    z_ref_ohm: float | None
    mode_type: str  # "te10" or "tem"
    K: sparse.csr_matrix
    M: sparse.csr_matrix
    M_ports: sparse.csr_matrix
    B: np.ndarray  # (n_free, 2) frequency-independent unit modal excitation vectors
    free_dofs: np.ndarray
    port_z_val: float
    vertices: np.ndarray | None = None
    tets: np.ndarray | None = None
    _sym_inv_cache: list[sparse.csr_matrix] | None = field(default=None, init=False, repr=False)

    def detect_symmetry_involutions(
        self,
        *,
        tol: float = 1e-10,
        axes: tuple[int, ...] = (0, 1, 2),
    ) -> list[sparse.csr_matrix]:
        """Detect & cache algebraically verified `p=2` orthogonal mirror involutions."""
        if self._sym_inv_cache is not None:
            return self._sym_inv_cache
        if self.order != 2 or self.vertices is None or self.tets is None:
            self._sym_inv_cache = []
            return []
        from rfauto_helm.fem.symmetry_p2 import detect_valid_p2_mirror_involutions

        invs = detect_valid_p2_mirror_involutions(
            self.vertices,
            self.tets,
            self.free_dofs,
            self.semi_affine_components,
            tol=tol,
            axes=axes,
        )
        self._sym_inv_cache = invs
        return invs

    def _beta_gamma(self, freq_hz: float | complex) -> tuple[complex, complex]:
        f: float | complex = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        eps_c = complex(self.eps_r)
        if self.mode_type == "te10":
            kc = np.pi / self.a_m
            k_sq = (k0**2) * eps_c
            beta = complex(np.sqrt(k_sq - kc**2))
            if beta.real < -1e-12 or (abs(beta.real) <= 1e-12 and beta.imag > 0.0):
                beta = -beta
            if abs(beta) <= 1e-18:
                raise ValueError(
                    f"Frequency {float(np.real(f)) / 1e9:.4f} GHz is exactly at TE10 cutoff"
                )
            z_mod = (k0 * ETA0_OHM) / beta
        else:
            sqrt_e = complex(np.sqrt(eps_c))
            if sqrt_e.real < -1e-12 or (abs(sqrt_e.real) <= 1e-12 and sqrt_e.imag > 0.0):
                sqrt_e = -sqrt_e
            beta = complex(k0 * sqrt_e)
            z_mod = (ETA0_OHM / sqrt_e) * (self.b_m / self.a_m)
        gamma = 1.0 + 0.0j if self.z_ref_ohm is None else (z_mod / float(self.z_ref_ohm))
        return beta, gamma

    def coeff_fn(self, freq_hz: float | complex) -> tuple[complex, complex, complex]:
        f: float | complex = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0_sq = (2.0 * np.pi * f / C0_M_PER_S) ** 2
        beta, gamma = self._beta_gamma(f)
        return (1.0, -k0_sq, 1j * beta * gamma)

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = self.coeff_fn(freq_hz)
        return (c0 * self.K + c1 * self.M + c2 * self.M_ports).tocsr()

    def s_error_scale(self, freq_hz: float) -> float:
        beta, gamma = self._beta_gamma(freq_hz)
        return max(1.0 / max(2.0 * abs(beta * gamma), 1e-12), 1e-12)

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        beta, gamma = self._beta_gamma(freq_hz)
        s_phys = (2j * beta * gamma) * np.asarray(s_raw, dtype=np.complex128)
        s_phys[0, 0] -= 1.0
        s_phys[1, 1] -= 1.0
        return s_phys

    @property
    def semi_affine_components(
        self,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        return (self.K, self.M, self.M_ports)


def _assemble_volume_km_rust(
    vertices: np.ndarray,
    tets: np.ndarray,
    order: int,
    eps_r: float | complex | np.ndarray,
) -> tuple[
    sparse.csr_matrix,
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray,
    np.ndarray | None,
]:
    """Assemble 3D H(curl) `(K, M)` via Rust Gather-by-DOF zero-atomic kernels."""
    from rfauto_helm import _helm_core

    n_tets = int(tets.shape[0])
    if np.ndim(eps_r) == 0:
        eps_c = complex(eps_r)
        er = np.full(n_tets, float(eps_c.real), dtype=np.float64)
        ei = np.full(n_tets, float(eps_c.imag), dtype=np.float64)
    else:
        eps_arr = np.asarray(eps_r, dtype=np.complex128).ravel()
        if eps_arr.size != n_tets:
            raise ValueError(f"Expected eps_r length {n_tets}, got {eps_arr.size}")
        er = np.ascontiguousarray(eps_arr.real, dtype=np.float64)
        ei = np.ascontiguousarray(eps_arr.imag, dtype=np.float64)
    mr = np.ones(n_tets, dtype=np.float64)
    mi = np.zeros(n_tets, dtype=np.float64)
    verts_c = np.ascontiguousarray(vertices, dtype=np.float64)
    tets_c = np.ascontiguousarray(tets, dtype=np.int64)

    if order == 1:
        edges, elem_dofs, elem_signs = extract_tet_edges(tets_c)
        n_dofs = int(edges.shape[0])
        indptr, indices, kr, ki, mr_o, mi_o = _helm_core.assemble_nedelec_tet_csr(
            verts_c,
            tets_c,
            np.ascontiguousarray(elem_dofs, dtype=np.int64),
            np.ascontiguousarray(elem_signs, dtype=np.float64),
            er,
            ei,
            mr,
            mi,
            n_dofs,
        )
        K = sparse.csr_matrix((kr + 1j * ki, indices, indptr), shape=(n_dofs, n_dofs))
        M = sparse.csr_matrix((mr_o + 1j * mi_o, indices, indptr), shape=(n_dofs, n_dofs))
        return K, M, elem_dofs, elem_signs, n_dofs, edges, None

    if order == 2:
        edges, faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets_c)
        out = _helm_core.assemble_nedelec_p2_tet_csr(
            verts_c,
            tets_c,
            np.ascontiguousarray(elem_dofs, dtype=np.int64),
            np.ascontiguousarray(elem_signs, dtype=np.float64),
            n_dofs,
            er,
            ei,
            mr,
            mi,
        )
        K = sparse.csr_matrix(
            (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
        )
        M = sparse.csr_matrix(
            (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
        )
        return K, M, elem_dofs, elem_signs, n_dofs, edges, faces

    raise ValueError(f"Unsupported Nedelec order {order}; expected 1 or 2")


def _assemble_port_operators(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    n_dofs: int,
    order: int,
    z_val: float,
    mode_eval: Callable[[np.ndarray], np.ndarray],
    *,
    tol: float = 1e-9,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble exact tangential Robin port mass `M_p` and modal RHS `b_p` on plane `z = z_val`."""
    n_loc = 6 if order == 1 else 20
    pts = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)  # (7, 3)
    wts = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)  # (7,)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    b_vec = np.zeros(n_dofs, dtype=np.complex128)
    ii, jj = np.meshgrid(np.arange(n_loc), np.arange(n_loc), indexing="ij")
    ii_f = ii.ravel()
    jj_f = jj.ravel()

    z_span = (
        float(np.max(vertices[:, 2]) - np.min(vertices[:, 2])) if vertices.shape[0] > 0 else 0.0
    )
    eff_tol = min(float(tol), 1.0e-4 * z_span) if z_span > 0.0 else float(tol)

    for e in range(tets.shape[0]):
        nodes = tets[e]
        vs = vertices[nodes]
        on_z = np.flatnonzero(np.abs(vs[:, 2] - z_val) <= eff_tol)
        if on_z.size != 3:
            continue
        f_tri = on_z  # 3 local vertex indices on plane z = z_val
        p0, p1, p2 = vs[f_tri[0]], vs[f_tri[1]], vs[f_tri[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area <= 0.0:
            continue

        # Barycentric gradients of this tetrahedron
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        grad_l = np.linalg.inv(mat)[1:, :].T  # (4, 3)

        # Lift 7 triangle quadrature points to 4-component tet barycentric coords
        bary = np.zeros((7, 4), dtype=np.float64)
        bary[:, f_tri[0]] = pts[:, 0]
        bary[:, f_tri[1]] = pts[:, 1]
        bary[:, f_tri[2]] = pts[:, 2]
        xyz_q = bary @ vs  # (7, 3)

        # Evaluate tangential basis vectors (project out z-component) at quadrature points
        phi_t = np.zeros((n_loc, 7, 3), dtype=np.float64)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            sgn = elem_signs[e, loc]
            phi_t[loc] = sgn * (bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a])
        if order == 2:
            for loc, (a, b) in enumerate(LOCAL_EDGES):
                i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
                phi_t[6 + loc] = (
                    bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
                )
            for f_loc, (a, b, c) in enumerate(LOCAL_FACES):
                trip = sorted((a, b, c), key=lambda idx_l: int(nodes[idx_l]))
                i0, i1, i2 = trip[0], trip[1], trip[2]
                l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
                g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
                idx1 = 12 + 2 * f_loc
                phi_t[idx1] = l0 * (l1 * g2 - l2 * g1)
                phi_t[idx1 + 1] = l1 * (l2 * g0 - l0 * g2)
        # Keep strictly tangential components on z = const port plane
        phi_t[:, :, 2] = 0.0

        wq = wts * area
        mp_loc = np.einsum("q,iqc,jqc->ij", wq, phi_t, phi_t, optimize=True)
        e_mod = mode_eval(xyz_q)  # (7, 3) tangential unit-normalized modal vector
        bp_loc = np.einsum("q,iqc,qc->i", wq, phi_t, e_mod, optimize=True)

        gdofs = elem_dofs[e]
        rows.append(gdofs[ii_f])
        cols.append(gdofs[jj_f])
        vals.append(mp_loc.ravel().astype(np.complex128))
        b_vec[gdofs] += bp_loc.astype(np.complex128)

    M_p = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dofs, n_dofs),
        dtype=np.complex128,
    )
    M_p.sum_duplicates()
    return M_p, b_vec


def _build_pec_mask(
    vertices: np.ndarray,
    edges: np.ndarray,
    faces: np.ndarray | None,
    n_dofs: int,
    order: int,
    wall_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Return boolean mask marking tangential DOFs on PEC walls (`E_t = 0`)."""
    on_pec = np.zeros(n_dofs, dtype=bool)
    n_edges = int(edges.shape[0])
    v_pec = wall_fn(vertices)
    mids = 0.5 * (vertices[edges[:, 0]] + vertices[edges[:, 1]])
    e_pec = v_pec[edges[:, 0]] & v_pec[edges[:, 1]] & wall_fn(mids)
    # Check each coordinate plane individually so diagonal interior edges connecting two walls fail
    on_pec[:n_edges] = e_pec
    if order == 2:
        on_pec[n_edges : 2 * n_edges] = e_pec
        assert faces is not None
        cens = (vertices[faces[:, 0]] + vertices[faces[:, 1]] + vertices[faces[:, 2]]) / 3.0
        f_pec = (
            v_pec[faces[:, 0]] & v_pec[faces[:, 1]] & v_pec[faces[:, 2]] & wall_fn(cens)
        )
        for fi in np.flatnonzero(f_pec):
            f_idx = int(fi)
            on_pec[2 * n_edges + 2 * f_idx] = True
            on_pec[2 * n_edges + 2 * f_idx + 1] = True
    return on_pec


def _pec_mask_by_planes(
    vertices: np.ndarray,
    edges: np.ndarray,
    faces: np.ndarray | None,
    n_dofs: int,
    order: int,
    planes: list[tuple[int, float]],
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """Mark DOFs lying entirely inside ANY listed coordinate PEC plane `(axis, value)`."""
    on_pec = np.zeros(n_dofs, dtype=bool)
    n_edges = int(edges.shape[0])
    for ax, val in planes:
        v_on = np.abs(vertices[:, ax] - val) <= tol
        e_on = v_on[edges[:, 0]] & v_on[edges[:, 1]]
        on_pec[:n_edges] |= e_on
        if order == 2:
            on_pec[n_edges : 2 * n_edges] |= e_on
            assert faces is not None
            f_on = v_on[faces[:, 0]] & v_on[faces[:, 1]] & v_on[faces[:, 2]]
            on_pec[2 * n_edges : 2 * n_edges + 2 * faces.shape[0] : 2] |= f_on
            on_pec[2 * n_edges + 1 : 2 * n_edges + 2 * faces.shape[0] : 2] |= f_on
    return on_pec


def _pec_mask_by_rectangles(
    vertices: np.ndarray,
    edges: np.ndarray,
    faces: np.ndarray | None,
    n_dofs: int,
    order: int,
    rects: list[tuple[int, float, int, float, float]],
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """Mark DOFs lying entirely inside any axis-aligned rectangle `(ax, val, u_ax, u_lo, u_hi)`."""
    on_pec = np.zeros(n_dofs, dtype=bool)
    n_edges = int(edges.shape[0])
    for ax, val, u_ax, u_lo, u_hi in rects:
        v_on = (
            (np.abs(vertices[:, ax] - val) <= tol)
            & (vertices[:, u_ax] >= u_lo - tol)
            & (vertices[:, u_ax] <= u_hi + tol)
        )
        e_on = v_on[edges[:, 0]] & v_on[edges[:, 1]]
        on_pec[:n_edges] |= e_on
        if order == 2:
            on_pec[n_edges : 2 * n_edges] |= e_on
            assert faces is not None
            f_on = v_on[faces[:, 0]] & v_on[faces[:, 1]] & v_on[faces[:, 2]]
            on_pec[2 * n_edges : 2 * n_edges + 2 * faces.shape[0] : 2] |= f_on
            on_pec[2 * n_edges + 1 : 2 * n_edges + 2 * faces.shape[0] : 2] |= f_on
    return on_pec


def _make_graded_segment(
    p0: float,
    p1: float,
    n: int,
    *,
    cluster: str = "both",
    ratio: float = 1.35,
) -> np.ndarray:
    """Return `n + 1` monotonically increasing points in `[p0, p1]` with optional edge grading."""
    if n < 1:
        raise ValueError("Segment subdivision count n must be >= 1")
    if n == 1 or ratio <= 1.0 + 1e-12:
        return np.linspace(float(p0), float(p1), n + 1, dtype=np.float64)
    if cluster == "both":
        half1 = n // 2
        half2 = n - half1
        mid = 0.5 * (float(p0) + float(p1))
        s1 = _make_graded_segment(p0, mid, half1, cluster="left", ratio=ratio)
        s2 = _make_graded_segment(mid, p1, half2, cluster="right", ratio=ratio)
        return np.concatenate([s1[:-1], s2])
    weights = ratio ** np.arange(n, dtype=np.float64)
    if cluster == "right":
        weights = weights[::-1]
    cum = np.concatenate([[0.0], np.cumsum(weights)])
    t = cum / cum[-1]
    return float(p0) + (float(p1) - float(p0)) * t


def _build_port_system_from_mesh(
    name: str,
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    a_m: float,
    b_m: float,
    length_m: float,
    order: int,
    eps_r: float | complex | np.ndarray,
    port_eps_r: float | None = None,
    z_ref_ohm: float | None,
    mode_type: str,
    extra_pec_rects: list[tuple[int, float, int, float, float]] | None = None,
) -> Waveguide3DPortSystem:
    K, M, elem_dofs, elem_signs, n_dofs, edges, faces = _assemble_volume_km_rust(
        vertices, tets, order, eps_r
    )
    if port_eps_r is None:
        eff_port_eps_r = float(eps_r.real if np.ndim(eps_r) == 0 else 1.0)
    else:
        eff_port_eps_r = float(port_eps_r)

    if mode_type == "te10":
        # Exact normalized TE10 profile on [0, a] x [0, b]: int |e|^2 dS = 1
        norm_c = float(np.sqrt(2.0 / (a_m * b_m)))

        def _mode_fn(xyz: np.ndarray) -> np.ndarray:
            out = np.zeros_like(xyz, dtype=np.float64)
            out[:, 1] = norm_c * np.sin(np.pi * xyz[:, 0] / a_m)
            return out

        pec_planes = [(0, 0.0), (0, a_m), (1, 0.0), (1, b_m)]
        port_z = 50.0 if z_ref_ohm is None else float(z_ref_ohm)
    else:
        # Exact normalized TEM profile on [0, a] x [0, b]: int |e|^2 dS = 1
        norm_c = float(1.0 / np.sqrt(a_m * b_m))

        def _mode_fn(xyz: np.ndarray) -> np.ndarray:
            out = np.zeros_like(xyz, dtype=np.float64)
            out[:, 1] = norm_c
            return out

        # Parallel-plate: PEC top/bottom (y=0, b), PMC natural side walls (x=0, a)
        pec_planes = [(1, 0.0), (1, b_m)]
        port_z = 50.0 if z_ref_ohm is None else float(z_ref_ohm)

    z_min = float(np.min(vertices[:, 2]))
    z_max = float(np.max(vertices[:, 2]))
    Mp1, b1 = _assemble_port_operators(
        vertices, tets, elem_dofs, elem_signs, n_dofs, order, z_min, _mode_fn
    )
    Mp2, b2 = _assemble_port_operators(
        vertices, tets, elem_dofs, elem_signs, n_dofs, order, z_max, _mode_fn
    )
    on_pec = _pec_mask_by_planes(vertices, edges, faces, n_dofs, order, pec_planes)
    if extra_pec_rects:
        on_pec |= _pec_mask_by_rectangles(vertices, edges, faces, n_dofs, order, extra_pec_rects)
    free_dofs = np.flatnonzero(~on_pec)

    from rfauto_helm.fem.mesh_solver_3d import _slice_csr_fast

    K_f = _slice_csr_fast(K, free_dofs)
    M_f = _slice_csr_fast(M, free_dofs)
    Mp_f = _slice_csr_fast((Mp1 + Mp2).tocsr(), free_dofs)
    B_f = np.column_stack([b1[free_dofs], b2[free_dofs]]).astype(np.complex128)
    return Waveguide3DPortSystem(
        name=name,
        order=order,
        n_total_dofs=n_dofs,
        n_free_dofs=int(free_dofs.size),
        n_tets=int(tets.shape[0]),
        length_m=float(length_m),
        a_m=float(a_m),
        b_m=float(b_m),
        eps_r=eff_port_eps_r,
        z_ref_ohm=z_ref_ohm,
        mode_type=mode_type,
        K=K_f,
        M=M_f,
        M_ports=Mp_f,
        B=B_f,
        free_dofs=free_dofs,
        port_z_val=port_z,
        vertices=vertices,
        tets=tets,
    )


def build_wr90_waveguide_3d_fem(
    nx: int = 6,
    ny: int = 2,
    nz: int = 10,
    *,
    order: int = 2,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    length_m: float = 0.040,
    eps_r: float = 1.0,
    z_ref_ohm: float | None = 50.0,
) -> Waveguide3DPortSystem:
    """Build real 3D WR-90 rectangular waveguide with modal Robin `TE10` ports."""
    verts, tets = build_structured_tet_box(nx, ny, nz, a_m, b_m, length_m, mirror_symmetric=True)
    return _build_port_system_from_mesh(
        "wr90_3d_fem",
        verts,
        tets,
        a_m=a_m,
        b_m=b_m,
        length_m=length_m,
        order=order,
        eps_r=eps_r,
        z_ref_ohm=z_ref_ohm,
        mode_type="te10",
    )


def build_parallel_plate_3d_fem(
    nx: int = 4,
    ny: int = 2,
    nz: int = 8,
    *,
    order: int = 2,
    length_m: float = 0.020,
    width_m: float = 0.006,
    height_m: float = 0.0006924,
    eps_r: float = 2.1,
    z_ref_ohm: float = 50.0,
) -> Waveguide3DPortSystem:
    """Build real 3D parallel-plate TEM transmission line (`Z0~30.1 Ohm` vs `50 Ohm`)."""
    verts, tets = build_structured_tet_box(
        nx, ny, nz, width_m, height_m, length_m, mirror_symmetric=True
    )
    return _build_port_system_from_mesh(
        "parallel_plate_3d",
        verts,
        tets,
        a_m=width_m,
        b_m=height_m,
        length_m=length_m,
        order=order,
        eps_r=eps_r,
        z_ref_ohm=z_ref_ohm,
        mode_type="tem",
    )


def build_waveguide_3d_from_gmsh_msh(
    msh_path: str | Path,
    *,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    length_m: float = 0.040,
    order: int = 2,
    eps_r: float = 1.0,
    z_ref_ohm: float | None = 50.0,
    coord_scale_m: float = 1.0,
) -> Waveguide3DPortSystem:
    """Load an external Gmsh v4.1 ASCII tet mesh via Rust and build a 3D WR-90 modal port FEM."""
    from rfauto_helm import _helm_core

    verts, tets, _ = _helm_core.read_gmsh_v41_tet_mesh(str(msh_path))
    verts = np.asarray(verts, dtype=np.float64) * float(coord_scale_m)
    tets = np.asarray(tets, dtype=np.int64)
    # Shift origin to [0, a] x [0, b] x [0, L] in case external mesh was centered
    verts = verts - np.min(verts, axis=0)
    return _build_port_system_from_mesh(
        "wr90_3d_gmsh",
        verts,
        tets,
        a_m=a_m,
        b_m=b_m,
        length_m=length_m,
        order=order,
        eps_r=eps_r,
        z_ref_ohm=z_ref_ohm,
        mode_type="te10",
    )


def build_wr90_dielectric_slab_3d_fem(
    nx: int = 6,
    ny: int = 6,
    nz_air: int = 6,
    nz_slab: int = 8,
    *,
    order: int = 2,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    l_air1_m: float = 0.016,
    l_slab_m: float = 0.008,
    l_air2_m: float = 0.016,
    eps_r_slab: float = 9.8,
    tan_delta_slab: float = 0.0,
    z_ref_ohm: float | None = None,
) -> Waveguide3DPortSystem:
    """Build a conforming graded 3D WR-90 FEM waveguide loaded with a high-permittivity slab."""
    z1 = float(l_air1_m)
    z2 = z1 + float(l_slab_m)
    length_m = z2 + float(l_air2_m)
    xs = np.linspace(0.0, float(a_m), nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, float(b_m), ny + 1, dtype=np.float64)
    zs = np.concatenate(
        [
            np.linspace(0.0, z1, nz_air + 1, dtype=np.float64)[:-1],
            np.linspace(z1, z2, nz_slab + 1, dtype=np.float64)[:-1],
            np.linspace(z2, length_m, nz_air + 1, dtype=np.float64),
        ]
    )
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    zc = verts[tets, 2].mean(axis=1)
    eps_c = complex(float(eps_r_slab), -float(eps_r_slab) * float(tan_delta_slab))
    eps_arr = np.where((zc > z1) & (zc < z2), eps_c, 1.0 + 0.0j)
    return _build_port_system_from_mesh(
        "wr90_dielectric_slab_3d",
        verts,
        tets,
        a_m=a_m,
        b_m=b_m,
        length_m=length_m,
        order=order,
        eps_r=eps_arr,
        port_eps_r=1.0,
        z_ref_ohm=z_ref_ohm,
        mode_type="te10",
    )


def build_wr90_iris_filter_3d_fem(
    nx_iris: int = 3,
    nx_ap: int = 4,
    ny: int = 2,
    nz_feed: int = 6,
    nz_iris: int = 2,
    nz_cav: int = 8,
    *,
    order: int = 2,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    l_feed_m: float = 0.019,
    t_iris_m: float = 0.002,
    w_ap_m: float = 0.010,
    l_cav_m: float = 0.016,
    grade_ratio: float = 1.35,
    z_ref_ohm: float | None = None,
) -> Waveguide3DPortSystem:
    """Build a corner-graded 3D WR-90 symmetric inductive-iris bandpass cavity filter.

    Uses generalized `TE10` modal Robin ports (`z_ref_ohm=None`) and removes all tetrahedra
    inside the 4 solid PEC iris blocks while marking every exposed iris wall face cleanly.
    """
    w_iris = 0.5 * (float(a_m) - float(w_ap_m))
    if w_iris <= 0.0:
        raise ValueError("Aperture width w_ap_m must be strictly smaller than waveguide width a_m")
    z1_a = float(l_feed_m)
    z1_b = z1_a + float(t_iris_m)
    z2_a = z1_b + float(l_cav_m)
    z2_b = z2_a + float(t_iris_m)
    length_m = z2_b + float(l_feed_m)

    xs = np.concatenate(
        [
            _make_graded_segment(0.0, w_iris, nx_iris, cluster="right", ratio=grade_ratio)[:-1],
            _make_graded_segment(
                w_iris, float(a_m) - w_iris, nx_ap, cluster="both", ratio=grade_ratio
            )[:-1],
            _make_graded_segment(
                float(a_m) - w_iris, float(a_m), nx_iris, cluster="left", ratio=grade_ratio
            ),
        ]
    )
    ys = np.linspace(0.0, float(b_m), ny + 1, dtype=np.float64)
    zs = np.concatenate(
        [
            _make_graded_segment(0.0, z1_a, nz_feed, cluster="right", ratio=grade_ratio)[:-1],
            np.linspace(z1_a, z1_b, nz_iris + 1, dtype=np.float64)[:-1],
            _make_graded_segment(z1_b, z2_a, nz_cav, cluster="both", ratio=grade_ratio)[:-1],
            np.linspace(z2_a, z2_b, nz_iris + 1, dtype=np.float64)[:-1],
            _make_graded_segment(z2_b, length_m, nz_feed, cluster="left", ratio=grade_ratio),
        ]
    )
    verts_full, tets_full = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)

    # Remove tetrahedra inside the 4 solid PEC iris blocks
    cx = verts_full[tets_full, 0].mean(axis=1)
    cz = verts_full[tets_full, 2].mean(axis=1)
    in_z1 = (cz > z1_a) & (cz < z1_b)
    in_z2 = (cz > z2_a) & (cz < z2_b)
    in_x_l = cx < w_iris
    in_x_r = cx > (float(a_m) - w_iris)
    keep_tet = ~((in_z1 | in_z2) & (in_x_l | in_x_r))
    tets_kept = tets_full[keep_tet]

    # Compact vertex numbering so unused interior iris vertices are dropped
    used_v, inv = np.unique(tets_kept.ravel(), return_inverse=True)
    verts = np.ascontiguousarray(verts_full[used_v], dtype=np.float64)
    tets = np.ascontiguousarray(inv.reshape(tets_kept.shape), dtype=np.int64)

    # Exact exposed PEC face rectangles on all 4 iris blocks (no edge bridges across aperture)
    x_right = float(a_m) - w_iris
    extra_pec_rects: list[tuple[int, float, int, float, float]] = [
        # Iris 1 (z in [z1_a, z1_b])
        (2, z1_a, 0, 0.0, w_iris),
        (2, z1_b, 0, 0.0, w_iris),
        (0, w_iris, 2, z1_a, z1_b),
        (2, z1_a, 0, x_right, float(a_m)),
        (2, z1_b, 0, x_right, float(a_m)),
        (0, x_right, 2, z1_a, z1_b),
        # Iris 2 (z in [z2_a, z2_b])
        (2, z2_a, 0, 0.0, w_iris),
        (2, z2_b, 0, 0.0, w_iris),
        (0, w_iris, 2, z2_a, z2_b),
        (2, z2_a, 0, x_right, float(a_m)),
        (2, z2_b, 0, x_right, float(a_m)),
        (0, x_right, 2, z2_a, z2_b),
    ]
    return _build_port_system_from_mesh(
        "wr90_iris_filter_3d",
        verts,
        tets,
        a_m=a_m,
        b_m=b_m,
        length_m=length_m,
        order=order,
        eps_r=1.0,
        port_eps_r=1.0,
        z_ref_ohm=z_ref_ohm,
        mode_type="te10",
        extra_pec_rects=extra_pec_rects,
    )


__all__ = [
    "ETA0_OHM",
    "Waveguide3DPortSystem",
    "build_parallel_plate_3d_fem",
    "build_waveguide_3d_from_gmsh_msh",
    "build_wr90_dielectric_slab_3d_fem",
    "build_wr90_iris_filter_3d_fem",
    "build_wr90_waveguide_3d_fem",
    "parallel_plate_tem_analytical",
    "tl_section_analytical",
    "wr90_dielectric_slab_analytical",
    "wr90_te10_matched_analytical",
    "wr90_te10_modal_analytical",
]
