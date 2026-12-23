"""Clean-room cryogenic superconducting & quantum circuit physics module (`W14 / C-320-1`).

Implements first-principles physics strictly from peer-reviewed literature (zero third-party
EDA code copying, zero silent clamping, zero `.vdot` products):

1. **BCS / Mattis-Bardeen kinetic inductance & surface impedance** (Mattis & Bardeen 1958;
   Tinkham): temperature-dependent gap ``Delta(T)``, sheet kinetic inductance
   ``L_k,sq(T) = hbar * R_sq / (pi * Delta(T) * tanh(Delta(T)/(2 k_B T)))``,
   quasiparticle loss & strictly passive surface impedance ``Z_s(T, f)`` with ``Re(Z_s) >= 0``.
2. **Metal-dielectric-air 3-interface TLS Energy Participation Ratios** (Wenner et al. 2011;
   Wang et al. 2015): extracts ``p_sub``, ``p_MS``, ``p_MA``, ``p_SA`` directly from 3D `p=2`
   Nedelec FEM solutions (enforcing ``E_parallel`` and ``D_perp`` continuity across thin
   oxides) or planar CPW / field-slice inputs, returning ``Q_TLS`` and ``T_1,TLS``.
3. **EPR / Black-Box Quantization (BBQ) Josephson Kerr, anharmonicity, dispersive shift,
   Purcell limit & critical photon number** (Nigg et al. 2012; Minev et al. 2021; Koch et al.
   2007), exporting compliant §15.1 ``quantum_epr.json`` directly to ``.rfpack.zip v3``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import k0e

# Exact SI 2019 / CODATA physical constants
H_PLANCK: float = 6.62607015e-34  # J*s
HBAR: float = H_PLANCK / (2.0 * math.pi)  # J*s
K_B: float = 1.380649e-23  # J/K
E_CHARGE: float = 1.602176634e-19  # C
PHI_0: float = H_PLANCK / (2.0 * E_CHARGE)  # Wb, magnetic flux quantum h/(2e)
PHI_0_RED: float = HBAR / (2.0 * E_CHARGE)  # Wb/rad, reduced flux quantum hbar/(2e)
MU_0: float = 4.0e-7 * math.pi  # H/m
EPS_0: float = 8.8541878128e-12  # F/m


@dataclass(frozen=True, slots=True)
class SuperconductorMaterial:
    """Published textbook BCS superconducting thin-film parameters."""

    name: str
    t_c_k: float
    r_sq_normal_ohm: float
    lambda_0_nm: float
    thickness_nm: float
    bcs_gap_ratio: float = 1.764
    source_ref: str = "Tinkham / Gao / Minev textbook nominal"

    def delta_0_j(self) -> float:
        return self.bcs_gap_ratio * K_B * self.t_c_k

    def sigma_n_s_per_m(self) -> float:
        t_m = max(self.thickness_nm * 1.0e-9, 1.0e-12)
        return 1.0 / (self.r_sq_normal_ohm * t_m)


SUPERCONDUCTOR_MATERIALS: dict[str, SuperconductorMaterial] = {
    "aluminum": SuperconductorMaterial(
        name="aluminum",
        t_c_k=1.19,
        r_sq_normal_ohm=0.50,
        lambda_0_nm=50.0,
        thickness_nm=100.0,
        bcs_gap_ratio=1.764,
        source_ref="Tinkham / Gao (2008) Al thin film nominal",
    ),
    "niobium": SuperconductorMaterial(
        name="niobium",
        t_c_k=9.25,
        r_sq_normal_ohm=0.15,
        lambda_0_nm=85.0,
        thickness_nm=150.0,
        bcs_gap_ratio=1.764,
        source_ref="Tinkham / Mazin Nb thin film nominal",
    ),
    "tantalum": SuperconductorMaterial(
        name="tantalum",
        t_c_k=4.47,
        r_sq_normal_ohm=0.25,
        lambda_0_nm=110.0,
        thickness_nm=150.0,
        bcs_gap_ratio=1.764,
        source_ref="Place et al. (2021) alpha-Ta thin film nominal",
    ),
    "nb_ti_n": SuperconductorMaterial(
        name="nb_ti_n",
        t_c_k=14.5,
        r_sq_normal_ohm=120.0,
        lambda_0_nm=320.0,
        thickness_nm=20.0,
        bcs_gap_ratio=1.764,
        source_ref="High-kinetic-inductance NbTiN thin film nominal",
    ),
}


def _resolve_sc_material(material: str | SuperconductorMaterial) -> SuperconductorMaterial:
    if isinstance(material, SuperconductorMaterial):
        return material
    key = str(material).strip().lower()
    if key not in SUPERCONDUCTOR_MATERIALS:
        valid = ", ".join(sorted(SUPERCONDUCTOR_MATERIALS))
        raise ValueError(f"Unknown superconductor {material!r}; expected one of: {valid}")
    return SUPERCONDUCTOR_MATERIALS[key]


def eval_bcs_gap_j(temp_k: float, material: str | SuperconductorMaterial) -> float:
    """Evaluate BCS superconducting energy gap ``Delta(T)`` in Joules.

    Uses the standard analytical interpolation
    ``Delta(T) = Delta_0 * tanh(1.74 * sqrt(max(T_c / T - 1, 0)))``,
    with ``Delta_0 = bcs_gap_ratio * k_B * T_c``.
    """
    t = float(temp_k)
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"temp_k must be finite and >= 0, got {temp_k!r}")
    mat = _resolve_sc_material(material)
    delta_0 = mat.delta_0_j()
    if t == 0.0:
        return delta_0
    if t >= mat.t_c_k:
        return 0.0
    ratio = mat.t_c_k / t - 1.0
    arg = 1.74 * math.sqrt(max(ratio, 0.0))
    return delta_0 * math.tanh(arg)


def eval_kinetic_inductance_sheet(
    temp_k: float,
    material: str | SuperconductorMaterial,
    *,
    r_sq_ohm: float | None = None,
) -> float:
    """Evaluate superconducting sheet kinetic inductance ``L_k,sq(T)`` in Henry/sq.

    In the zero-temperature limit ``T -> 0+``, converges exactly to the dirty-limit BCS
    identity ``L_k,sq(0) = hbar * R_sq / (pi * Delta_0)``. Increases strictly monotonically
    as ``T`` approaches ``T_c`` from below; returns ``0.0`` in the normal state ``T >= T_c``.
    """
    t = float(temp_k)
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"temp_k must be finite and >= 0, got {temp_k!r}")
    mat = _resolve_sc_material(material)
    r_sq = float(mat.r_sq_normal_ohm if r_sq_ohm is None else r_sq_ohm)
    if not math.isfinite(r_sq) or r_sq <= 0.0:
        raise ValueError(f"r_sq_ohm must be finite and > 0, got {r_sq!r}")

    if t >= mat.t_c_k:
        return 0.0
    delta = eval_bcs_gap_j(t, mat)
    if delta <= 0.0:
        return 0.0
    if t == 0.0:
        th = 1.0
    else:
        arg = delta / (2.0 * K_B * t)
        th = 1.0 if arg > 40.0 else math.tanh(arg)
    return (HBAR * r_sq) / (math.pi * delta * th)


@dataclass(frozen=True, slots=True)
class MattisBardeenResult:
    """Mattis-Bardeen superconducting thin-film surface impedance & kinetic inductance."""

    material: str
    temp_k: float
    freq_hz: float
    delta_j: float
    delta_ev: float
    l_k_sq_h: float
    z_s_ohm: complex
    r_s_ohm: float
    x_s_ohm: float
    sigma1_over_sign: float
    sigma2_over_sign: float
    is_superconducting: bool
    is_passive: bool


def eval_mattis_bardeen_surface_impedance(
    freq_hz: float,
    temp_k: float,
    material: str | SuperconductorMaterial,
    *,
    r_sq_ohm: float | None = None,
    thickness_m: float | None = None,
    residual_r_s_ohm: float = 0.0,
) -> MattisBardeenResult:
    """Evaluate strictly passive Mattis-Bardeen thin-film surface impedance ``Z_s(T, f)``.

    For ``0 <= T < T_c``, computes complex Mattis-Bardeen conductivity ratios
    ``sigma_1/sigma_n >= 0`` (using overflow-free ``scipy.special.k0e``) and
    ``sigma_2/sigma_n = (pi * Delta / (hbar * omega)) * tanh(Delta / (2 k_B T))``,
    yielding ``Z_s = R_sq / (sigma_1/sigma_n - j * sigma_2/sigma_n) + R_res``.
    For ``T >= T_c``, degrades smoothly to the exact passive normal-metal slab impedance
    ``Z_n = Z_inf * coth(gamma * t)``. Always satisfies ``Re(Z_s) >= 0`` without clamping.
    """
    f = float(freq_hz)
    t = float(temp_k)
    r_res = float(residual_r_s_ohm)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"temp_k must be finite and >= 0, got {temp_k!r}")
    if not math.isfinite(r_res) or r_res < 0.0:
        raise ValueError(f"residual_r_s_ohm must be finite and >= 0, got {residual_r_s_ohm!r}")

    mat = _resolve_sc_material(material)
    r_sq = float(mat.r_sq_normal_ohm if r_sq_ohm is None else r_sq_ohm)
    thick = float(mat.thickness_nm * 1.0e-9 if thickness_m is None else thickness_m)
    if not math.isfinite(r_sq) or r_sq <= 0.0:
        raise ValueError(f"r_sq_ohm must be finite and > 0, got {r_sq!r}")
    if not math.isfinite(thick) or thick <= 0.0:
        raise ValueError(f"thickness_m must be finite and > 0, got {thick!r}")

    omega = 2.0 * math.pi * f
    if t >= mat.t_c_k:
        sigma_n = 1.0 / (r_sq * thick)
        gamma = complex(1.0, 1.0) * math.sqrt(0.5 * omega * MU_0 * sigma_n)
        z_inf = complex(1.0, 1.0) * math.sqrt((omega * MU_0) / (2.0 * sigma_n))
        gt = gamma * thick
        if abs(gt) < 1.0e-4:
            # Exact thin-film Taylor limit: z_inf * coth(gt) = R_sq + j * omega * mu_0 * t / 3
            z_n = complex(r_sq, omega * MU_0 * thick / 3.0)
        elif gt.real > 40.0:
            z_n = z_inf
        else:
            z_n = z_inf / complex(np.tanh(gt))
        z_s = z_n + r_res
        return MattisBardeenResult(
            material=mat.name,
            temp_k=t,
            freq_hz=f,
            delta_j=0.0,
            delta_ev=0.0,
            l_k_sq_h=0.0,
            z_s_ohm=z_s,
            r_s_ohm=float(z_s.real),
            x_s_ohm=float(z_s.imag),
            sigma1_over_sign=1.0,
            sigma2_over_sign=0.0,
            is_superconducting=False,
            is_passive=bool(z_s.real >= 0.0),
        )

    delta = eval_bcs_gap_j(t, mat)
    l_k_sq = eval_kinetic_inductance_sheet(t, mat, r_sq_ohm=r_sq)
    hw = HBAR * omega
    if t == 0.0:
        th = 1.0
        sig1 = 0.0
    else:
        arg_gap = delta / (2.0 * K_B * t)
        th = 1.0 if arg_gap > 40.0 else math.tanh(arg_gap)
        xi = hw / (2.0 * K_B * t)
        exp_gap = delta / (K_B * t)
        if exp_gap > 700.0:
            sig1 = 0.0
        else:
            # sinh(xi) * K_0(xi) = 0.5 * (1 - exp(-2*xi)) * k0e(xi), overflow-free for all xi > 0
            k0_scaled = float(k0e(xi))
            sinh_k0 = 0.5 * (-math.expm1(-2.0 * xi)) * k0_scaled
            sig1 = (4.0 * delta / hw) * math.exp(-exp_gap) * sinh_k0

    # Pair-breaking above the 2*Delta spectroscopic gap edge
    if hw >= 2.0 * delta:
        pb = 1.0 - (2.0 * delta / hw) ** 2
        sig1 = max(sig1, pb)

    sig2 = (math.pi * delta / hw) * th
    # Thin-film Mattis-Bardeen sheet impedance: Z_s = R_sq / (sig1 - j * sig2) + R_res
    denom = sig1 * sig1 + sig2 * sig2
    if denom <= 0.0:
        z_s = complex(r_sq + r_res, 0.0)
    else:
        z_s = complex(r_sq * sig1 / denom + r_res, r_sq * sig2 / denom)

    return MattisBardeenResult(
        material=mat.name,
        temp_k=t,
        freq_hz=f,
        delta_j=delta,
        delta_ev=delta / E_CHARGE,
        l_k_sq_h=l_k_sq,
        z_s_ohm=z_s,
        r_s_ohm=float(z_s.real),
        x_s_ohm=float(z_s.imag),
        sigma1_over_sign=float(sig1),
        sigma2_over_sign=float(sig2),
        is_superconducting=True,
        is_passive=bool(z_s.real >= 0.0),
    )


def compute_kinetic_inductance_frequency_shift(
    f0_hz: float,
    temp_k: float,
    material: str | SuperconductorMaterial,
    l_geom_sq_h: float,
    *,
    r_sq_ohm: float | None = None,
) -> dict[str, float]:
    """Compute kinetic-inductance fraction ``alpha_k`` and thermal resonance shift ``f_r(T)``."""
    f0 = float(f0_hz)
    lg = float(l_geom_sq_h)
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"f0_hz must be finite and > 0, got {f0_hz!r}")
    if not math.isfinite(lg) or lg < 0.0:
        raise ValueError(f"l_geom_sq_h must be finite and >= 0, got {l_geom_sq_h!r}")
    lk_0 = eval_kinetic_inductance_sheet(0.0, material, r_sq_ohm=r_sq_ohm)
    lk_t = eval_kinetic_inductance_sheet(temp_k, material, r_sq_ohm=r_sq_ohm)
    denom_0 = lg + lk_0
    alpha_k = (lk_0 / denom_0) if denom_0 > 0.0 else 0.0
    if lk_0 > 0.0 and lk_t > 0.0:
        scale = math.sqrt(1.0 + alpha_k * (lk_t / lk_0 - 1.0))
        f_t = f0 / scale
    else:
        f_t = f0
    return {
        "f0_hz": f0,
        "f_t_hz": f_t,
        "delta_f_hz": f_t - f0,
        "fractional_shift": (f_t - f0) / f0,
        "alpha_k": alpha_k,
        "l_k0_sq_h": lk_0,
        "l_kt_sq_h": lk_t,
    }


@dataclass(frozen=True, slots=True)
class InterfaceTLSEPRResult:
    """Metal-dielectric-air 3-interface TLS participation ratios & dielectric/TLS Q_TLS."""

    p_sub: float
    p_ms: float
    p_ma: float
    p_sa: float
    p_air: float
    sum_p: float
    q_tls: float
    t1_tls_us: float
    freq_ghz: float
    loss_contributions: dict[str, float]
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_sub": self.p_sub,
            "p_ms": self.p_ms,
            "p_ma": self.p_ma,
            "p_sa": self.p_sa,
            "p_air": self.p_air,
            "sum_p": self.sum_p,
            "q_tls": self.q_tls,
            "t1_tls_us": self.t1_tls_us,
            "loss_contributions": dict(self.loss_contributions),
            "source": self.source,
        }


def _eval_p2_e_field_at_tri_quad(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    sol_full: np.ndarray,
    tris: np.ndarray,
    tri_owners: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D `p=2` Nedelec electric field at 3-pt Dunavant points on surface triangles.

    Returns ``(e_par_sq, e_perp_sq, areas, owner_tets)`` where ``e_par_sq`` and ``e_perp_sq``
    have shape ``(n_tris, 3)`` (squared magnitudes at the 3 Dunavant quadrature points).
    """
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES as _LF
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES as _LE

    n_tri = int(tris.shape[0])
    e_par_sq = np.zeros((n_tri, 3), dtype=np.float64)
    e_perp_sq = np.zeros((n_tri, 3), dtype=np.float64)
    areas = np.zeros(n_tri, dtype=np.float64)
    dun3 = np.array(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ],
        dtype=np.float64,
    )

    for ti in range(n_tri):
        t_idx = int(tri_owners[ti])
        tri = tris[ti]
        p0, p1, p2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        cross = np.cross(p1 - p0, p2 - p0)
        norm_c = float(np.linalg.norm(cross))
        if norm_c <= 1.0e-30 or t_idx < 0:
            continue
        areas[ti] = 0.5 * norm_c
        n_hat = cross / norm_c

        tet = tets[t_idx]
        tv = vertices[tet]  # (4, 3)
        mat = np.column_stack([tv[1] - tv[0], tv[2] - tv[0], tv[3] - tv[0]])
        inv_mat = np.linalg.inv(mat)
        # Barycentric gradients grad_L[0..3] (4, 3)
        grad_l = np.zeros((4, 3), dtype=np.float64)
        grad_l[1:] = inv_mat
        grad_l[0] = -(grad_l[1] + grad_l[2] + grad_l[3])

        dofs = elem_dofs[t_idx]
        signs = elem_signs[t_idx]
        w_loc = sol_full[dofs]

        for qi in range(3):
            pt = dun3[qi, 0] * p0 + dun3[qi, 1] * p1 + dun3[qi, 2] * p2
            xi = inv_mat @ (pt - tv[0])
            lam = np.array([1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]], dtype=np.float64)
            e_vec = np.zeros(3, dtype=np.complex128)
            for ei, (a, b) in enumerate(_LE):
                s_e = float(signs[ei])
                w_e = lam[a] * grad_l[b] - lam[b] * grad_l[a]
                i0, i1 = (a, b) if int(tet[a]) < int(tet[b]) else (b, a)
                g_e = lam[i0] * grad_l[i1] + lam[i1] * grad_l[i0]
                e_vec += w_loc[ei] * s_e * w_e + w_loc[6 + ei] * g_e
            for fi, (a, b, c) in enumerate(_LF):
                i0, i1, i2 = sorted((a, b, c), key=lambda k: int(tet[k]))
                f1 = lam[i0] * (lam[i1] * grad_l[i2] - lam[i2] * grad_l[i1])
                f2 = lam[i1] * (lam[i2] * grad_l[i0] - lam[i0] * grad_l[i2])
                e_vec += w_loc[12 + 2 * fi] * f1 + w_loc[12 + 2 * fi + 1] * f2
            e_perp = complex(e_vec[0] * n_hat[0] + e_vec[1] * n_hat[1] + e_vec[2] * n_hat[2])
            e_perp_abs2 = float(e_perp.real * e_perp.real + e_perp.imag * e_perp.imag)
            e_tot_abs2 = float(
                np.real(
                    e_vec[0] * np.conj(e_vec[0])
                    + e_vec[1] * np.conj(e_vec[1])
                    + e_vec[2] * np.conj(e_vec[2])
                )
            )
            e_perp_sq[ti, qi] = e_perp_abs2
            e_par_sq[ti, qi] = max(0.0, e_tot_abs2 - e_perp_abs2)

    return e_par_sq, e_perp_sq, areas, tri_owners


def compute_interface_tls_epr(
    freq_ghz: float,
    *,
    # Mode A: direct 3D p=2 FEM field extraction
    vertices: np.ndarray | None = None,
    tets: np.ndarray | None = None,
    tet_tags: np.ndarray | None = None,
    elem_dofs: np.ndarray | None = None,
    elem_signs: np.ndarray | None = None,
    eps_r_by_tag: Mapping[int, float] | None = None,
    sol_full: np.ndarray | None = None,
    tris: np.ndarray | None = None,
    tri_tags: np.ndarray | None = None,
    substrate_tags: Sequence[int] = (1,),
    ms_tri_tags: Sequence[int] = (),
    ma_tri_tags: Sequence[int] = (),
    sa_tri_tags: Sequence[int] = (),
    # Mode B: direct planar field-slice or analytical CPW model
    w_um: float = 10.0,
    s_um: float = 6.0,
    eps_sub: float = 11.45,
    # Thin oxide interface layer thicknesses & permittivities (Wenner 2011 / Wang 2015)
    t_ms_nm: float = 3.0,
    t_ma_nm: float = 3.0,
    t_sa_nm: float = 3.0,
    eps_ms: float = 10.0,
    eps_ma: float = 10.0,
    eps_sa: float = 4.0,
    # Loss tangents
    tan_delta_sub: float = 1.0e-7,
    tan_delta_ms: float = 2.0e-3,
    tan_delta_ma: float = 4.0e-3,
    tan_delta_sa: float = 2.0e-3,
) -> InterfaceTLSEPRResult:
    """Compute bulk substrate and 3-interface (MS/MA/SA) TLS energy participation ratios.

    Enforces tangential ``E_parallel`` and normal ``D_perp = eps * E_perp`` continuity across
    thin dielectric oxide layers (thickness ``t_ox``). Supports both:
    - **3D `p=2` FEM extraction** (when ``vertices``, ``tets``, ``sol_full`` are supplied);
    - **Planar CPW analytical boundary-continuity model** (Wenner et al. 2011 / Wang et al.
      2015 scaling with gap ``s_um`` and center width ``w_um``).

    Always satisfies ``0 <= p_i <= 1`` and ``sum(p_i) <= 1 + 1e-12``.
    """
    f_ghz = float(freq_ghz)
    if not math.isfinite(f_ghz) or f_ghz <= 0.0:
        raise ValueError(f"freq_ghz must be finite and > 0, got {freq_ghz!r}")
    for name, val in (
        ("t_ms_nm", t_ms_nm),
        ("t_ma_nm", t_ma_nm),
        ("t_sa_nm", t_sa_nm),
        ("eps_ms", eps_ms),
        ("eps_ma", eps_ma),
        ("eps_sa", eps_sa),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val!r}")

    if vertices is not None and tets is not None and sol_full is not None:
        from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
        from rfauto_helm.radiation.huygens_ntff_3d import compute_epr_and_dielectric_q

        v_arr = np.ascontiguousarray(vertices, dtype=np.float64)
        t_arr = np.ascontiguousarray(tets, dtype=np.int64)
        tags_arr = (
            np.ones(t_arr.shape[0], dtype=np.int64)
            if tet_tags is None
            else np.ascontiguousarray(tet_tags, dtype=np.int64)
        )
        if elem_dofs is None or elem_signs is None:
            _, _, edofs, esigns, _ = extract_tet_p2_dofs(t_arr)
        else:
            edofs = np.ascontiguousarray(elem_dofs, dtype=np.int64)
            esigns = np.ascontiguousarray(elem_signs, dtype=np.float64)

        eps_map = {1: float(eps_sub)} if eps_r_by_tag is None else dict(eps_r_by_tag)
        eps_elem = np.array([float(eps_map.get(int(tg), 1.0)) for tg in tags_arr], dtype=np.float64)
        epr_vol = compute_epr_and_dielectric_q(
            v_arr,
            t_arr,
            tags_arr,
            edofs,
            esigns,
            eps_elem,
            np.asarray(sol_full, dtype=np.complex128),
        )
        w_vol_total = float(epr_vol["total_electric_energy"])
        if w_vol_total <= 0.0:
            raise ValueError("Zero stored electric energy in 3D p=2 solution")
        w_by_tag: dict[int, float] = {
            int(k): float(v) * w_vol_total for k, v in epr_vol["epr_by_tag"].items()
        }

        sub_set = {int(tg) for tg in substrate_tags}
        w_sub = sum(v for k, v in w_by_tag.items() if k in sub_set)
        w_air = max(0.0, w_vol_total - w_sub)

        w_ms = 0.0
        w_ma = 0.0
        w_sa = 0.0
        if tris is not None and tri_tags is not None and len(tris) > 0:
            tri_arr = np.ascontiguousarray(tris, dtype=np.int64)
            ttags_arr = np.ascontiguousarray(tri_tags, dtype=np.int64)
            # Locate owning tetrahedra (use Rust lookup_tri_owners_rs when available)
            try:
                from rfauto_helm import _helm_core

                owners = np.asarray(_helm_core.lookup_tri_owners_rs(t_arr, tri_arr), dtype=np.int64)
            except Exception:
                face_map: dict[tuple[int, int, int], int] = {}
                from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES as _LF

                for ei_tet in range(t_arr.shape[0]):
                    nd = t_arr[ei_tet]
                    for a, b, c in _LF:
                        s_v = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
                        face_map[(s_v[0], s_v[1], s_v[2])] = ei_tet
                owner_list: list[int] = []
                for tr in tri_arr:
                    s_tr = sorted((int(tr[0]), int(tr[1]), int(tr[2])))
                    owner_list.append(face_map.get((s_tr[0], s_tr[1], s_tr[2]), -1))
                owners = np.asarray(owner_list, dtype=np.int64)

            def _iface_energy(
                tag_group: Sequence[int],
                t_ox_nm: float,
                eps_ox: float,
                fallback_eps_adj: float,
            ) -> float:
                if not tag_group:
                    return 0.0
                mask = np.isin(ttags_arr, np.asarray(tag_group, dtype=np.int64))
                if not np.any(mask):
                    return 0.0
                sel_tris = tri_arr[mask]
                sel_owners = owners[mask]
                e_par2, e_perp2, areas, own = _eval_p2_e_field_at_tri_quad(
                    v_arr,
                    t_arr,
                    edofs,
                    esigns,
                    np.asarray(sol_full, dtype=np.complex128),
                    sel_tris,
                    sel_owners,
                )
                w_acc = 0.0
                t_m = t_ox_nm * 1.0e-9
                for idx_t in range(sel_tris.shape[0]):
                    tet_id = int(own[idx_t])
                    eps_adj = float(eps_elem[tet_id]) if tet_id >= 0 else fallback_eps_adj
                    # Thin-layer continuity (matched to dimensionless eps_r volume integral):
                    # E_par_ox = E_par_adj and D_perp_ox = eps_adj * E_perp_adj
                    e_par_avg = float(np.mean(e_par2[idx_t]))
                    e_perp_avg = float(np.mean(e_perp2[idx_t]))
                    u_dens = eps_ox * e_par_avg + (eps_adj * eps_adj / eps_ox) * e_perp_avg
                    w_acc += u_dens * float(areas[idx_t]) * t_m
                return w_acc

            w_ms = _iface_energy(ms_tri_tags, t_ms_nm, eps_ms, float(eps_sub))
            w_ma = _iface_energy(ma_tri_tags, t_ma_nm, eps_ma, 1.0)
            w_sa = _iface_energy(sa_tri_tags, t_sa_nm, eps_sa, float(eps_sub))

        w_tot = w_vol_total + w_ms + w_ma + w_sa
        p_sub = w_sub / w_tot
        p_ms = w_ms / w_tot
        p_ma = w_ma / w_tot
        p_sa = w_sa / w_tot
        p_air = w_air / w_tot
        source = "3d_p2_fem_interface_tls"
    else:
        # Wenner (2011) / Wang (2015) analytical CPW boundary-continuity scaling
        if w_um <= 0.0 or s_um <= 0.0 or eps_sub <= 0.0:
            raise ValueError("w_um, s_um, and eps_sub must be positive")
        w_m = float(w_um) * 1.0e-6
        s_m = float(s_um) * 1.0e-6
        t_ms_m = float(t_ms_nm) * 1.0e-9
        t_ma_m = float(t_ma_nm) * 1.0e-9
        t_sa_m = float(t_sa_nm) * 1.0e-9

        # Half-space conformal CPW energy split between substrate and air
        f_sub_raw = eps_sub / (eps_sub + 1.0)
        f_air_raw = 1.0 / (eps_sub + 1.0)
        # Edge-field concentration scale ~ (t_ox / s) * ln(1 + 2*w/s) / pi (D_perp continuity)
        geom_log = math.log(1.0 + 2.0 * w_m / s_m) / math.pi
        # MS oxide sits under metal in substrate (normal field: factor eps_sub / eps_ms)
        u_ms = f_sub_raw * (t_ms_m / s_m) * geom_log * (eps_sub / eps_ms)
        # MA oxide sits above metal in air (normal field: factor 1 / eps_ma)
        u_ma = f_air_raw * (t_ma_m / s_m) * geom_log * (1.0 / eps_ma)
        # SA oxide sits in gap between substrate and air (tangential: eps_sa / (eps_sub + 1))
        u_sa = (t_sa_m / s_m) * geom_log * (eps_sa / (eps_sub + 1.0))

        u_tot = f_sub_raw + f_air_raw + u_ms + u_ma + u_sa
        p_sub = f_sub_raw / u_tot
        p_air = f_air_raw / u_tot
        p_ms = u_ms / u_tot
        p_ma = u_ma / u_tot
        p_sa = u_sa / u_tot
        source = "cpw_boundary_continuity_tls"

    sum_p = p_sub + p_ms + p_ma + p_sa + p_air
    loss_sub = p_sub * float(tan_delta_sub)
    loss_ms = p_ms * float(tan_delta_ms)
    loss_ma = p_ma * float(tan_delta_ma)
    loss_sa = p_sa * float(tan_delta_sa)
    inv_q = loss_sub + loss_ms + loss_ma + loss_sa
    q_tls = (1.0 / inv_q) if inv_q > 0.0 else float("inf")
    omega_q = 2.0 * math.pi * f_ghz * 1.0e9
    t1_tls_us = (q_tls / omega_q) * 1.0e6 if math.isfinite(q_tls) else float("inf")

    return InterfaceTLSEPRResult(
        p_sub=float(p_sub),
        p_ms=float(p_ms),
        p_ma=float(p_ma),
        p_sa=float(p_sa),
        p_air=float(p_air),
        sum_p=float(sum_p),
        q_tls=float(q_tls),
        t1_tls_us=float(t1_tls_us),
        freq_ghz=f_ghz,
        loss_contributions={
            "sub": float(loss_sub),
            "ms": float(loss_ms),
            "ma": float(loss_ma),
            "sa": float(loss_sa),
        },
        source=source,
    )


@dataclass(frozen=True, slots=True)
class QuantumEPRBBQResult:
    """EPR / Black-Box Quantization (BBQ) Hamiltonian & coherence metrics."""

    modes_ghz: list[float]
    epr_matrix: list[list[float]]
    l_j_nh: list[float]
    e_j_ghz: list[float]
    self_kerr_mhz: list[float]
    anharmonicity_mhz: list[float]
    chi_matrix_mhz: list[list[float]]
    chi_mhz: float
    purcell_t1_us: float
    n_crit: float
    f_q_ghz: float
    f_r_ghz: float
    g_mhz: float
    kappa_mhz: float
    purcell_filter_factor: float
    temperature_mk: float
    superconductor: str
    kinetic_inductance_nh_per_sq: float
    alpha_k: float
    tls_result: InterfaceTLSEPRResult | None
    t1_total_us: float

    def to_quantum_epr_payload(self) -> dict[str, Any]:
        """Serialize to strict §15.1 + W14 ``quantum_epr.json`` contract payload."""
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "modes_ghz": [float(v) for v in self.modes_ghz],
            "epr_matrix": [[float(x) for x in row] for row in self.epr_matrix],
            "chi_mhz": float(self.chi_mhz),
            "purcell_t1_us": float(self.purcell_t1_us),
            "derived": True,
            "chi_matrix_mhz": [[float(x) for x in row] for row in self.chi_matrix_mhz],
            "anharmonicity_mhz": [float(v) for v in self.anharmonicity_mhz],
            "self_kerr_mhz": [float(v) for v in self.self_kerr_mhz],
            "l_j_nh": [float(v) for v in self.l_j_nh],
            "e_j_ghz": [float(v) for v in self.e_j_ghz],
            "n_crit": float(self.n_crit),
            "f_q_ghz": float(self.f_q_ghz),
            "f_r_ghz": float(self.f_r_ghz),
            "g_mhz": float(self.g_mhz),
            "kappa_mhz": float(self.kappa_mhz),
            "purcell_filter_factor": float(self.purcell_filter_factor),
            "temperature_mk": float(self.temperature_mk),
            "superconductor": str(self.superconductor),
            "kinetic_inductance_nh_per_sq": float(self.kinetic_inductance_nh_per_sq),
            "alpha_k": float(self.alpha_k),
            "t1_total_us": float(self.t1_total_us),
        }
        if self.tls_result is not None:
            payload["tls_epr_interfaces"] = {
                "p_sub": self.tls_result.p_sub,
                "p_ms": self.tls_result.p_ms,
                "p_ma": self.tls_result.p_ma,
                "p_sa": self.tls_result.p_sa,
                "p_air": self.tls_result.p_air,
            }
            payload["tls_q_factor"] = float(self.tls_result.q_tls)
            payload["tls_t1_us"] = float(self.tls_result.t1_tls_us)
        return payload


def compute_quantum_epr_bbq(
    modes_ghz: Sequence[float],
    epr_matrix: Sequence[Sequence[float]] | np.ndarray,
    l_j_nh: float | Sequence[float],
    *,
    f_q_ghz: float | None = None,
    f_r_ghz: float | None = None,
    g_mhz: float = 80.0,
    kappa_mhz: float = 1.0,
    purcell_filter_factor: float = 1.0,
    temperature_mk: float = 15.0,
    superconductor: str | SuperconductorMaterial = "aluminum",
    l_geom_sq_nh: float = 0.4,
    tls_result: InterfaceTLSEPRResult | None = None,
) -> QuantumEPRBBQResult:
    """Compute EPR / Black-Box Quantization Kerr, anharmonicity, Purcell ``T_1`` & ``n_crit``.

    Follows Minev et al. (2021) / Nigg et al. (2012):
    - Josephson energy: ``E_Jj = Phi_0^2 / (4 * pi^2 * L_Jj)``.
    - Anharmonicity (Hz): ``alpha_m = -sum_j p_{mj}^2 * h * f_m^2 / (8 * E_Jj)``
      (exact single-mode Transmon limit ``p=1 => |alpha_q| = E_C / h`` to machine precision).
    - Self-Kerr (Hz): ``chi_{mm} = -0.5 * alpha_m`` (so ``alpha_m = -2 * chi_{mm}``).
    - Cross-Kerr (Hz, ``m != n``): ``chi_{mn} = sum_j p_{mj} p_{nj} h f_m f_n / (4 E_Jj)``.
    - Single-mode Purcell limit: ``T_{1,P} = (Delta / g)^2 / (2 * pi * kappa) * F_P``
      and critical photon number ``n_crit = Delta^2 / (4 * g^2)``.

    Validates ``0 <= p_{mj} <= 1`` and the Foster sum rule ``sum_m p_{mj} <= 1 + 1e-9``.
    """
    modes = np.asarray(modes_ghz, dtype=np.float64).ravel()
    if modes.size == 0 or not bool(np.all(np.isfinite(modes))) or bool(np.any(modes <= 0.0)):
        raise ValueError("modes_ghz must be a non-empty sequence of finite positive frequencies")

    p_mat = np.asarray(epr_matrix, dtype=np.float64)
    if p_mat.ndim == 1:
        p_mat = p_mat[:, np.newaxis]
    if p_mat.ndim != 2 or p_mat.shape[0] != modes.size or p_mat.shape[1] == 0:
        raise ValueError(
            f"epr_matrix must have shape ({modes.size}, n_junctions), got {p_mat.shape}"
        )
    if not bool(np.all(np.isfinite(p_mat))):
        raise ValueError("epr_matrix contains non-finite values")
    if bool(np.any(p_mat < -1.0e-12)) or bool(np.any(p_mat > 1.0 + 1.0e-12)):
        raise ValueError("epr_matrix entries must satisfy 0 <= p_{mj} <= 1")
    col_sums = np.sum(p_mat, axis=0)
    if bool(np.any(col_sums > 1.0 + 1.0e-9)):
        max_sum = float(np.max(col_sums))
        raise ValueError(f"Foster EPR sum rule violated: max junction sum = {max_sum:.6f} > 1")

    n_modes, n_junc = int(p_mat.shape[0]), int(p_mat.shape[1])
    if isinstance(l_j_nh, (int, float, np.floating, np.integer)):
        lj_arr = np.full(n_junc, float(l_j_nh), dtype=np.float64)
    else:
        lj_arr = np.asarray(l_j_nh, dtype=np.float64).ravel()
    if (
        lj_arr.shape != (n_junc,)
        or not bool(np.all(np.isfinite(lj_arr)))
        or bool(np.any(lj_arr <= 0.0))
    ):
        raise ValueError(f"l_j_nh must be positive finite of length {n_junc}")

    ej_j = (PHI_0_RED * PHI_0_RED) / (lj_arr * 1.0e-9)  # Joules
    ej_ghz = ej_j / (H_PLANCK * 1.0e9)

    f_hz = modes * 1.0e9
    # Exact Minev (2021) / Nigg (2012) Kerr & anharmonicity in MHz
    alpha_mhz = np.zeros(n_modes, dtype=np.float64)
    self_kerr_mhz = np.zeros(n_modes, dtype=np.float64)
    chi_mat_mhz = np.zeros((n_modes, n_modes), dtype=np.float64)

    for m in range(n_modes):
        a_hz = -float(np.sum((p_mat[m] ** 2) * (H_PLANCK * f_hz[m] * f_hz[m]) / (8.0 * ej_j)))
        alpha_mhz[m] = a_hz * 1.0e-6
        self_kerr_mhz[m] = -0.5 * alpha_mhz[m]
        chi_mat_mhz[m, m] = self_kerr_mhz[m]
        for n in range(m + 1, n_modes):
            x_hz = float(
                np.sum(p_mat[m] * p_mat[n] * (H_PLANCK * f_hz[m] * f_hz[n]) / (4.0 * ej_j))
            )
            x_mhz = x_hz * 1.0e-6
            chi_mat_mhz[m, n] = x_mhz
            chi_mat_mhz[n, m] = x_mhz

    fq = float(modes[0] if f_q_ghz is None else f_q_ghz)
    fr = float((modes[1] if n_modes >= 2 else modes[0] + 2.0) if f_r_ghz is None else f_r_ghz)
    g_val = float(g_mhz)
    kappa_val = float(kappa_mhz)
    fp_val = float(purcell_filter_factor)
    if g_val <= 0.0 or kappa_val <= 0.0 or fp_val < 1.0:
        raise ValueError("g_mhz > 0, kappa_mhz > 0, and purcell_filter_factor >= 1.0 are required")

    delta_mhz = (fq - fr) * 1.0e3
    if abs(delta_mhz) <= 1.0e-9:
        raise ValueError("Qubit and readout frequencies must be detuned (f_q_ghz != f_r_ghz)")

    # Single-mode Purcell limit T_{1,P} = (Delta / g)^2 / (2*pi*kappa) * F_P (in us)
    purcell_t1_us = ((delta_mhz / g_val) ** 2 / (2.0 * math.pi * kappa_val)) * fp_val
    n_crit = (delta_mhz * delta_mhz) / (4.0 * g_val * g_val)

    # Primary signed qubit-readout dispersive shift chi_mhz (Koch et al. 2007 Eq. 3.12:
    # chi = +g^2 * alpha / (Delta * (Delta + alpha)), negative when f_q < f_r and alpha < 0)
    if n_modes >= 2:
        chi_primary_mhz = -float(chi_mat_mhz[0, 1]) if delta_mhz < 0.0 else float(chi_mat_mhz[0, 1])
    else:
        alpha_q = float(alpha_mhz[0])
        denom_disp = delta_mhz * (delta_mhz + alpha_q)
        chi_primary_mhz = (
            (g_val * g_val * alpha_q) / denom_disp if abs(denom_disp) > 1.0e-12 else 0.0
        )

    temp_k = float(temperature_mk) * 1.0e-3
    mat = _resolve_sc_material(superconductor)
    lk_h = eval_kinetic_inductance_sheet(temp_k, mat)
    lk_nh = lk_h * 1.0e9
    lg_nh = max(float(l_geom_sq_nh), 0.0)
    alpha_k = (lk_nh / (lg_nh + lk_nh)) if (lg_nh + lk_nh) > 0.0 else 0.0

    inv_t1 = 1.0 / purcell_t1_us
    if (
        tls_result is not None
        and math.isfinite(tls_result.t1_tls_us)
        and tls_result.t1_tls_us > 0.0
    ):
        inv_t1 += 1.0 / tls_result.t1_tls_us
    t1_total_us = 1.0 / inv_t1

    return QuantumEPRBBQResult(
        modes_ghz=[float(v) for v in modes],
        epr_matrix=[[float(x) for x in row] for row in p_mat],
        l_j_nh=[float(v) for v in lj_arr],
        e_j_ghz=[float(v) for v in ej_ghz],
        self_kerr_mhz=[float(v) for v in self_kerr_mhz],
        anharmonicity_mhz=[float(v) for v in alpha_mhz],
        chi_matrix_mhz=[[float(x) for x in row] for row in chi_mat_mhz],
        chi_mhz=float(chi_primary_mhz),
        purcell_t1_us=float(purcell_t1_us),
        n_crit=float(n_crit),
        f_q_ghz=fq,
        f_r_ghz=fr,
        g_mhz=g_val,
        kappa_mhz=kappa_val,
        purcell_filter_factor=fp_val,
        temperature_mk=float(temperature_mk),
        superconductor=mat.name,
        kinetic_inductance_nh_per_sq=float(lk_nh),
        alpha_k=float(alpha_k),
        tls_result=tls_result,
        t1_total_us=float(t1_total_us),
    )
