"""General-purpose mesh-agnostic 3D H(curl) p=2 FEM solver builder (Palace-style tagged mesh).

Supports:
- External tagged Gmsh v4.1 `.msh` meshes (`read_gmsh_v41_tagged_mesh`) with volume & surface tags.
- Diagonal complex anisotropic materials & Uniaxial PML (UPML) via Rust
  `assemble_nedelec_p2_tet_aniso_csr`.
- General arbitrary-cross-section 2D `H(curl) x H^1` waveports (`solve_waveport_2d_fem`) —
  handles inhomogeneous microstrip, CPW, coaxial, ridge waveguide, and SISL cavities automatically.
- First-order Silver-Muller ABC (`+j k0`), passive Leontovich SIBC (`+(1+j) omega mu0 / (2 Rs)`),
  uniform lumped ports, PEC, and PMC boundaries.
- Clean-room parametric builders `build_sisl_line_3d_fem` and `build_microstrip_3d_fem`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import interpolate, sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.materials import (
    EPS0_F_PER_M,
    CausalHurayConductor,
    build_eim_affine_decomposition,
    resolve_dispersion_model,
    resolve_roughness_model,
    validate_material_passivity_causality,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES, build_graded_tet_box
from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS, ETA0_OHM
from rfauto_helm.fem.waveport_2d_fem import (
    PortImpedanceInfo,
    PortMode2DFEM,
    _build_port_2d_assembly,
    _Port2DAssembly,
    _solve_port_at_freq,
    compute_port_modal_impedance,
    eval_port_mode_on_tet_face,
    port_cross_section_fingerprint,
    track_modes_by_mac,
)

MU0_H_PER_M = 4.0e-7 * np.pi


def renormalize_s_matrix_kurokawa(
    s_mat: np.ndarray,
    z_from: np.ndarray,
    z_to: np.ndarray,
) -> np.ndarray:
    """Exact Kurokawa power-wave impedance renormalization `z_from -> z_to` (P2 fix).

    Avoids open-circuit `(I - S)^{-1}` singularity and preserves exact complex symmetry
    when `z_from` and `z_to` are real positive.
    """
    S = np.asarray(s_mat, dtype=np.complex128)
    n_p = int(S.shape[0])
    zf = np.asarray(z_from, dtype=np.complex128).ravel()
    zt = np.asarray(z_to, dtype=np.complex128).ravel()
    if zf.shape != (n_p,) or zt.shape != (n_p,):
        raise ValueError(f"z_from/z_to must have length {n_p}")

    # Skip trivial identity ports
    if np.allclose(zf, zt, rtol=1e-12, atol=1e-12):
        return S.copy()

    # Guard passive ports (Re(Z) > 0) for Kurokawa (1965) generalized power waves.
    if np.any(zf.real <= 1e-30) or np.any(zt.real <= 1e-30):
        return S.copy()

    rf = np.sqrt(np.maximum(zf.real, 1e-30))
    rt = np.sqrt(np.maximum(zt.real, 1e-30))
    denom = 2.0 * rf * rt
    P = np.diag((np.conj(zf) + zt) / denom)
    Q = np.diag((zf - zt) / denom)
    lhs = P + Q @ S
    rhs = np.conj(P) @ S + np.conj(Q)
    try:
        s_t = np.linalg.solve(lhs.T, rhs.T).T
    except np.linalg.LinAlgError:
        return S.copy()
    return s_t.astype(np.complex128, copy=False)


@dataclass(slots=True)
class MaterialSpec:
    """Isotropic, dispersive, or CFS-PML/UPML-stretched volume material assigned by volume tag."""

    eps_r: float = 1.0
    tan_delta: float = 0.0
    mu_r: float = 1.0
    # Optional PML stretch axis specification:
    # tuple of (axis_idx, u_start, u_end) where u_start is interior face & u_end is outer wall.
    upml_layers: tuple[tuple[int, float, float], ...] = ()
    upml_alpha: float = 3.0
    upml_kappa_max: float = 4.0
    upml_cfs_alpha: float = 0.05
    upml_mode: Literal["legacy", "cfs_eim"] = "cfs_eim"
    # Optional causal dispersive dielectric model
    # (DjordjevicSarkar / Debye / Lorentz / Drude instance or spec dict)
    dispersive_model: Any | None = None
    dispersion_model: Any | None = None
    # Optional conductor surface-roughness SIBC model
    # (CausalHurayConductor / GradientRoughnessConductor / LeontovichSIBC / HuraySIBC or dict)
    roughness_model: Any | None = None
    # Optional full 3x3 complex constitutive tensors (e.g., magnetized Polder ferrite, crystals)
    eps_tensor: np.ndarray | None = None
    mu_inv_tensor: np.ndarray | None = None

    def active_dispersion_model(self) -> Any | None:
        raw = self.dispersion_model if self.dispersion_model is not None else self.dispersive_model
        return resolve_dispersion_model(raw)

    def eval_eps_r(self, freq_hz: float) -> complex:
        """Evaluate passive complex relative permittivity `eps_r(freq_hz)`."""
        dmod = self.active_dispersion_model()
        if dmod is not None:
            if hasattr(dmod, "eval_eps_r"):
                return complex(dmod.eval_eps_r(float(freq_hz)))
            return complex(dmod.eval_with_derivs(float(freq_hz))[0])
        return complex(float(self.eps_r), -float(self.eps_r) * float(self.tan_delta))

    def eval_sibc_coeff(self, freq_hz: float) -> complex:
        """Evaluate SIBC weak-form coefficient `j * omega * mu0 / Z_s(freq_hz)`."""
        rmod = resolve_roughness_model(self.roughness_model)
        if rmod is None:
            rmod = CausalHurayConductor()
        return complex(rmod.eval_sibc_coeff(float(freq_hz)))


@dataclass(slots=True)
class BoundarySpec:
    """Boundary condition assigned by physical surface tag."""

    kind: Literal["pec", "pmc", "waveport", "lumped_port", "lumped_rlc", "abc", "sibc", "febi"]
    port_index: int | None = None
    z_ref_ohm: float | None = None
    r_ohm: float | None = None
    l_h: float | None = None
    c_f: float | None = None
    sigma_s_per_m: float = 5.8e7
    port_axis_dir: tuple[float, float, float] | None = None
    lumped_width_m: float | None = None
    lumped_height_m: float | None = None
    n_modes: int = 1
    deembed_length_m: float = 0.0
    # HELM-03 & HELM-06: waveport modal impedance selection & polarity lock
    z0_mode: Literal["auto", "z_pi", "z_pv", "z_vi"] = "z_pi"
    integration_line: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    polarity_hint: tuple[float, float, float] | None = None
    # HELM-04: 3D lumped_rlc topology, arbitrary Y(omega) & load retuning metadata
    rlc_topology: Literal["parallel", "series"] = "parallel"
    admittance_fn: Callable[[float], complex] | None = None
    tunable_group: str | None = None
    load_name: str | None = None
    # Optional finite-thickness / causal Huray conductor roughness parameters for SIBC
    thickness_m: float | None = None
    huray_radius_m: float = 0.0
    huray_n_spheres: float = 0.0
    huray_tile_area_m2: float = 1.0
    double_sided: bool = False
    # Optional explicit conductor roughness/SIBC model (Huray / Gradient / Leontovich or spec dict)
    roughness_model: Any | None = None
    # Optional full-vector RWG FE-BI ACA/H2 parameters (`kind == "febi"`)
    febi_tol: float = 1e-5
    febi_eta: float = 0.8
    febi_leaf_size: int = 24

    def __post_init__(self) -> None:
        if self.z0_mode not in ("auto", "z_pi", "z_pv", "z_vi"):
            raise ValueError(
                f"Unsupported z0_mode {self.z0_mode!r}; expected 'auto', 'z_pi', 'z_pv', or 'z_vi'."
            )
        if self.rlc_topology not in ("parallel", "series"):
            raise ValueError(
                f"Unsupported rlc_topology {self.rlc_topology!r}; expected 'parallel' or 'series'."
            )
        if self.lumped_width_m is not None and (
            not np.isfinite(self.lumped_width_m) or float(self.lumped_width_m) <= 0.0
        ):
            raise ValueError(f"lumped_width_m must be finite and > 0, got {self.lumped_width_m!r}")
        if self.lumped_height_m is not None and (
            not np.isfinite(self.lumped_height_m) or float(self.lumped_height_m) <= 0.0
        ):
            raise ValueError(
                f"lumped_height_m must be finite and > 0, got {self.lumped_height_m!r}"
            )
        if self.r_ohm is not None:
            r_val = float(self.r_ohm)
            if not np.isfinite(r_val) or r_val < 0.0:
                raise ValueError(f"r_ohm must be finite and >= 0, got {self.r_ohm!r}")
            if r_val == 0.0:
                raise ValueError(
                    "r_ohm == 0.0 is invalid for lumped elements; use kind='pec' for a short."
                )
        if self.l_h is not None:
            l_val = float(self.l_h)
            if not np.isfinite(l_val) or l_val < 0.0:
                raise ValueError(f"l_h must be finite and >= 0, got {self.l_h!r}")
        if self.c_f is not None:
            c_val = float(self.c_f)
            if not np.isfinite(c_val) or c_val < 0.0:
                raise ValueError(f"c_f must be finite and >= 0, got {self.c_f!r}")


@dataclass(slots=True, frozen=True)
class PortModeReport:
    """Read-only diagnostic report for one solved 3D waveport/lumped port mode."""

    port_name: str
    tag: int
    mode_type: str
    eps_eff: complex
    z_pi_ohm: complex | None
    z_pv_ohm: complex | None
    z_vi_ohm: complex | None
    z0_selected_ohm: float
    z0_mode: str
    z0_discrepancy_pct: float | None
    polarity_source: str
    v_integration_line: complex | None
    n_conductor_islands: int
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        def _cplx_dict(val: complex | None) -> dict[str, float] | None:
            return None if val is None else {"re": float(val.real), "im": float(val.imag)}

        return {
            "port_name": self.port_name,
            "tag": int(self.tag),
            "mode_type": self.mode_type,
            "eps_eff": _cplx_dict(self.eps_eff),
            "z_pi_ohm": _cplx_dict(self.z_pi_ohm),
            "z_pv_ohm": _cplx_dict(self.z_pv_ohm),
            "z_vi_ohm": _cplx_dict(self.z_vi_ohm),
            "z0_selected_ohm": float(self.z0_selected_ohm),
            "z0_mode": self.z0_mode,
            "z0_discrepancy_pct": (
                None if self.z0_discrepancy_pct is None else float(self.z0_discrepancy_pct)
            ),
            "polarity_source": self.polarity_source,
            "v_integration_line": _cplx_dict(self.v_integration_line),
            "n_conductor_islands": int(self.n_conductor_islands),
            "warning": self.warning,
        }


@dataclass(slots=True)
class PortDispersionSpec:
    """Frequency-dependent propagation-constant law for a 2D waveport mode."""

    kind: Literal["waveguide", "quasi_tem"]
    eps_asym: complex = 1.0
    kc_sq: complex = 0.0
    # Polynomial coefficients in descending powers of normalized u = (f - f_mid) / f_span
    poly_ee_re: tuple[float, ...] = ()
    poly_ee_im: tuple[float, ...] = ()
    f_mid_hz: float = 10.0e9
    f_span_hz: float = 1.0e9
    # Smooth PCHIP sample tables (P3 fix: eliminates flat clip kinks)
    sample_freqs_hz: tuple[float, ...] = ()
    sample_ee_re: tuple[float, ...] = ()
    sample_ee_im: tuple[float, ...] = ()
    eps_bounds: tuple[float, float] = (1.0, 20.0)
    z0_sample_ohm: tuple[float, ...] = ()
    _pchip_re: Any = field(default=None, init=False, repr=False, compare=False)
    _pchip_im: Any = field(default=None, init=False, repr=False, compare=False)

    def _ensure_pchip_cache(self) -> tuple[Any, Any]:
        if self._pchip_re is None or self._pchip_im is None:
            fx = np.asarray(self.sample_freqs_hz, dtype=np.float64)
            er_y = np.asarray(self.sample_ee_re, dtype=np.float64)
            ei_y = np.asarray(self.sample_ee_im, dtype=np.float64)
            self._pchip_re = interpolate.PchipInterpolator(fx, er_y, extrapolate=False)
            self._pchip_im = interpolate.PchipInterpolator(fx, ei_y, extrapolate=False)
        return self._pchip_re, self._pchip_im

    def eval_eps_eff(self, freq_hz: float) -> complex:
        """Evaluate effective complex relative permittivity ``eps_eff(freq_hz)``."""
        f = float(freq_hz)
        if len(self.sample_freqs_hz) >= 3:
            fx0 = float(self.sample_freqs_hz[0])
            fx1 = float(self.sample_freqs_hz[-1])
            if f <= fx0:
                return complex(float(self.sample_ee_re[0]), float(self.sample_ee_im[0]))
            if f >= fx1:
                return complex(float(self.sample_ee_re[-1]), float(self.sample_ee_im[-1]))
            p_re, p_im = self._ensure_pchip_cache()
            er = float(np.clip(float(p_re(f)), self.eps_bounds[0] - 0.1, self.eps_bounds[1] + 0.1))
            ei = float(p_im(f))
            return complex(er, ei)
        u = (f - self.f_mid_hz) / max(self.f_span_hz, 1.0)
        if abs(u) > 1.0:
            # Smooth rational clamp to asymptotes without sharp derivative kink
            u = float(np.tanh(u))
        return complex(
            float(np.polyval(self.poly_ee_re, u)),
            float(np.polyval(self.poly_ee_im, u)),
        )

    def eval_z0_ohm(self, freq_hz: float) -> float | None:
        """Interpolate the modal characteristic impedance ``Z0(freq_hz)`` in Ohms.

        Returns ``None`` when no modal impedance samples were recorded (e.g., hollow
        single-conductor waveguide modes where ``Z_pi``/``Z_pv`` are undefined).
        Clamps smoothly to the table endpoints outside ``sample_freqs_hz``.
        """
        if len(self.z0_sample_ohm) == 0:
            return None
        if len(self.z0_sample_ohm) == 1 or len(self.sample_freqs_hz) != len(self.z0_sample_ohm):
            return float(self.z0_sample_ohm[0])
        fx = np.asarray(self.sample_freqs_hz, dtype=np.float64)
        zy = np.asarray(self.z0_sample_ohm, dtype=np.float64)
        f = float(np.clip(float(freq_hz), fx[0], fx[-1]))
        return float(np.interp(f, fx, zy))

    def eval_beta(self, freq_hz: float | complex) -> complex:
        """Evaluate passive branch (`Re >= 0, Im <= 0`) of `beta(f)`."""
        if isinstance(freq_hz, complex) and freq_hz.imag != 0.0:
            fc = complex(freq_hz)
            k0_c = 2.0 * np.pi * fc / C0_M_PER_S
            if self.kind == "waveguide":
                beta_c = np.sqrt((k0_c**2) * self.eps_asym - self.kc_sq)
            elif self.poly_ee_re:
                u_c = (fc - self.f_mid_hz) / max(self.f_span_hz, 1.0)
                ee_c = complex(np.polyval(self.poly_ee_re, u_c)) + 1j * complex(
                    np.polyval(self.poly_ee_im, u_c)
                )
                beta_c = k0_c * np.sqrt(ee_c)
            else:
                ee_c = self.eval_eps_eff(float(fc.real))
                beta_c = k0_c * np.sqrt(ee_c)
            if beta_c.real < -1e-12 or (abs(beta_c.real) <= 1e-12 and beta_c.imag > 0.0):
                beta_c = -beta_c
            return complex(beta_c)
        f = float(freq_hz.real)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        if self.kind == "waveguide":
            beta = np.sqrt((k0**2) * self.eps_asym - self.kc_sq)
        else:
            ee = self.eval_eps_eff(f)
            beta = k0 * np.sqrt(ee)
        if beta.real < -1e-12 or (abs(beta.real) <= 1e-12 and beta.imag > 0.0):
            beta = -beta
        return complex(beta)

    def signature(self) -> tuple[Any, ...]:
        """Quantized key used to group ports sharing an identical dispersion law."""
        if self.kind == "waveguide":
            return (
                "wg",
                round(self.eps_asym.real, 7),
                round(self.eps_asym.imag, 7),
                round(self.kc_sq.real, 2),
                round(self.kc_sq.imag, 2),
            )
        return (
            "qt",
            round(self.f_mid_hz, -3),
            round(self.f_span_hz, -3),
            tuple(round(c, 6) for c in self.sample_ee_re[:5])
            if self.sample_ee_re
            else tuple(round(c, 7) for c in self.poly_ee_re),
            tuple(round(c, 6) for c in self.sample_ee_im[:5])
            if self.sample_ee_im
            else tuple(round(c, 7) for c in self.poly_ee_im),
        )


def _pad_csr_bottom_right(mat: sparse.csr_matrix, pad: int) -> sparse.csr_matrix:
    """Zero-pad a square CSR matrix with `pad` trailing auxiliary rows and columns."""
    if pad <= 0:
        return mat
    n = int(mat.shape[0])
    coo = mat.tocoo()
    out = sparse.csr_matrix(
        (coo.data, (coo.row, coo.col)), shape=(n + pad, n + pad), dtype=mat.dtype
    )
    out.sum_duplicates()
    return out


def _passive_beta(beta: complex) -> complex:
    if beta.real < -1e-12 or (abs(beta.real) <= 1e-12 and beta.imag > 0.0):
        return complex(-beta)
    return complex(beta)


def _infer_lumped_hw(
    verts: np.ndarray,
    t_sel: np.ndarray,
    port_axis_dir: tuple[float, float, float] | None,
) -> tuple[float, float]:
    """Infer lumped port/RLC sheet ``(height_m, width_m)`` from triangle patch geometry."""
    pts = verts[np.unique(t_sel)]
    if pts.shape[0] < 3:
        raise ValueError("Cannot infer lumped_height_m/lumped_width_m from degenerate patch.")
    cen = pts.mean(axis=0)
    rel = pts - cen
    _, svals, vt = np.linalg.svd(rel, full_matrices=False)
    if float(svals[0]) <= 1.0e-15:
        raise ValueError("Cannot infer lumped_height_m/lumped_width_m: zero-extent patch.")
    n_hat = vt[2] / max(float(np.linalg.norm(vt[2])), 1.0e-30)
    if port_axis_dir is not None:
        ax_raw = np.asarray(port_axis_dir, dtype=np.float64)
        h_hat = ax_raw - float(np.dot(ax_raw, n_hat)) * n_hat
        h_norm = float(np.linalg.norm(h_hat))
        if h_norm > 1.0e-12:
            h_hat = h_hat / h_norm
        else:
            h_hat = vt[0] / max(float(np.linalg.norm(vt[0])), 1.0e-30)
    else:
        h_hat = vt[0] / max(float(np.linalg.norm(vt[0])), 1.0e-30)
    w_hat = np.cross(n_hat, h_hat)
    w_hat = w_hat / max(float(np.linalg.norm(w_hat)), 1.0e-30)
    h_span = float(np.ptp(rel @ h_hat))
    w_span = float(np.ptp(rel @ w_hat))
    if h_span <= 1.0e-12 or w_span <= 1.0e-12:
        raise ValueError(
            f"Degenerate lumped element patch extent (height={h_span:.3e} m, "
            f"width={w_span:.3e} m); specify lumped_height_m and lumped_width_m explicitly."
        )
    return h_span, w_span


def _select_z0_from_info(
    zinfo: PortImpedanceInfo,
    z0_mode: str,
) -> float | None:
    """Pick scalar modal Z0 from `PortImpedanceInfo` honoring `z0_mode`."""
    def _valid(val: complex | None) -> float | None:
        if val is None:
            return None
        r = float(val.real)
        if np.isfinite(r) and 1.0 <= r <= 1000.0:
            return r
        return None

    zp = _valid(zinfo.z_pi_ohm)
    zv = _valid(zinfo.z_pv_ohm)
    zvi = _valid(zinfo.z_vi_ohm)
    if z0_mode == "z_pi":
        return zp if zp is not None else (zvi if zvi is not None else zv)
    if z0_mode == "z_pv":
        return zv if zv is not None else (zvi if zvi is not None else zp)
    if z0_mode == "z_vi":
        return zvi if zvi is not None else (zp if zp is not None else zv)
    # auto: prefer z_vi when z_pi & z_pv agree, else z_pi
    return zvi if zvi is not None else (zp if zp is not None else zv)


def retune_lumped_loads(
    s_full: np.ndarray,
    freqs_hz: np.ndarray,
    loads: Mapping[int, Mapping[str, Any] | str | float | complex],
    *,
    z0_ports: np.ndarray | Sequence[float] | float = 50.0,
    keep_ports: Sequence[int] | None = None,
) -> Any:
    """Re-terminate internal lumped ports of an N-port S-matrix via exact Schur cascade."""
    from rfauto_helm.fem.smd_schur_cascade import terminate_lumped_ports
    from rfauto_helm.spi import SParamData

    s_arr = np.asarray(s_full, dtype=np.complex128)
    f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
    n_p = int(s_arr.shape[1])
    if np.ndim(z0_ports) == 0:
        pz = np.full(n_p, float(np.real(z0_ports)), dtype=np.float64)
    else:
        pz = np.asarray(z0_ports, dtype=np.float64).ravel()
        if pz.size != n_p:
            pz = np.full(n_p, float(pz[0]) if pz.size > 0 else 50.0, dtype=np.float64)
    sp = SParamData(freqs_hz=f_arr, s_matrix=s_arr, port_z=pz, source="rfauto-helm:retune_loads")
    return terminate_lumped_ports(sp, loads, keep_ports=keep_ports)


def _fit_port_dispersion_from_assembly(
    asm: _Port2DAssembly,
    modes_ref: list[tuple[PortMode2DFEM, np.ndarray]],
    mode_freq_hz: float,
    align_dir: tuple[float, float, float] | None,
    port_freq_range_hz: tuple[float, float] | None,
    *,
    use_fast_sparse: bool = True,
    z0_mode: str = "z_pi",
    integration_line: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    polarity_hint: tuple[float, float, float] | None = None,
) -> list[PortDispersionSpec]:
    """Fit exact homogeneous waveguide or 3-point quasi-TEM dispersion for every requested mode."""
    n_m = len(modes_ref)
    is_homogeneous = (
        float(np.max(np.abs(asm.eps_t - asm.eps_t[0]))) <= 1e-10
        and float(np.max(np.abs(asm.imu_t - asm.imu_t[0]))) <= 1e-10
    )
    if is_homogeneous:
        eps_asym = complex(asm.eps_t[0] / asm.imu_t[0])
        k0_ref = 2.0 * np.pi * float(mode_freq_hz) / C0_M_PER_S
        specs_h: list[PortDispersionSpec] = []
        for m_obj, _ in modes_ref:
            kc_sq = (k0_ref**2) * eps_asym - (m_obj.beta**2)
            if abs(kc_sq) < 1e-6 * (k0_ref**2):
                kc_sq = 0.0 + 0.0j
            zinfo_h: PortImpedanceInfo = compute_port_modal_impedance(asm, m_obj)
            z_sel_h = _select_z0_from_info(zinfo_h, z0_mode)
            if z_sel_h is not None:
                z0_h: tuple[float, ...] = (float(z_sel_h),)
                sf_h: tuple[float, ...] = (float(mode_freq_hz),)
            else:
                z0_h = ()
                sf_h = ()
            specs_h.append(
                PortDispersionSpec(
                    kind="waveguide",
                    eps_asym=eps_asym,
                    kc_sq=complex(kc_sq),
                    sample_freqs_hz=sf_h,
                    z0_sample_ohm=z0_h,
                )
            )
        return specs_h

    if port_freq_range_hz is not None and port_freq_range_hz[1] > port_freq_range_hz[0]:
        f_hi = float(port_freq_range_hz[1])
        f_lo = max(float(port_freq_range_hz[0]), 1.0e-3 * f_hi, 1.0e6)
        if f_lo >= f_hi:
            f_lo = 0.5 * f_hi
        f_mid = 0.5 * (f_lo + f_hi)
    else:
        f_hi = max(1.25 * float(mode_freq_hz), 1.0e6)
        f_lo = max(0.75 * float(mode_freq_hz), 1.0e-3 * f_hi, 1.0e6)
        f_mid = 0.5 * (f_lo + f_hi)

    # 5-point Chebyshev sampling for smooth wideband dispersion + modal impedance (P3 fix)
    cheb_x = np.cos(np.pi * (np.arange(5, dtype=np.float64) + 0.5) / 5.0)[::-1]
    sample_freqs = [float(f_lo)]
    for cx in cheb_x[1:-1]:
        sample_freqs.append(float(f_mid + 0.5 * (f_hi - f_lo) * cx))
    sample_freqs.append(float(f_hi))
    # Sort strictly ascending & deduplicate near mode_freq_hz
    sample_freqs = sorted({round(f, 3): f for f in sample_freqs}.values())

    sig_hint = float(np.real(modes_ref[0][0].eps_eff))
    sampled_modes: list[list[tuple[PortMode2DFEM, np.ndarray]]] = []
    for sf in sample_freqs:
        if abs(sf - float(mode_freq_hz)) <= 1e-3 * max(f_hi - f_lo, 1.0):
            ms_f = modes_ref
        else:
            ms_f, _ = _solve_port_at_freq(
                asm,
                sf,
                n_modes=n_m,
                align_dir=align_dir,
                integration_line=integration_line,
                polarity_hint=polarity_hint,
                use_fast_sparse=use_fast_sparse,
                sigma_eps_hint=sig_hint,
            )
            ms_f = track_modes_by_mac(asm, modes_ref, ms_f)
        sampled_modes.append(ms_f)

    eps_min_re = float(np.min(np.real(asm.eps_t)))
    eps_max_re = float(np.max(np.real(asm.eps_t)))
    f_span = max(f_hi - f_lo, 1.0)
    specs_out: list[PortDispersionSpec] = []
    for mi in range(n_m):
        m_lo = sampled_modes[0][mi][0]
        m_hi = sampled_modes[-1][mi][0]
        if float(np.real(m_lo.eps_eff)) < 0.95 * eps_min_re:
            k0_lo = 2.0 * np.pi * sample_freqs[0] / C0_M_PER_S
            k0_hi = 2.0 * np.pi * sample_freqs[-1] / C0_M_PER_S
            eps_asym = (m_hi.beta**2 - m_lo.beta**2) / (k0_hi**2 - k0_lo**2)
            kc_sq = (k0_lo**2) * eps_asym - (m_lo.beta**2)
            specs_out.append(
                PortDispersionSpec(
                    kind="waveguide", eps_asym=complex(eps_asym), kc_sq=complex(kc_sq)
                )
            )
        else:
            ee_pts = np.array([sm[mi][0].eps_eff for sm in sampled_modes], dtype=np.complex128)
            u_pts = np.array([(sf - f_mid) / f_span for sf in sample_freqs], dtype=np.float64)
            deg_fit = min(2, len(sample_freqs) - 1)
            poly_re = np.polyfit(u_pts, ee_pts.real, deg=deg_fit)
            poly_im = np.polyfit(u_pts, ee_pts.imag, deg=deg_fit)
            # Extract modal impedance curve Z_0(f) when multi-conductor islands exist
            z0_vals: list[float] = []
            for sm in sampled_modes:
                zinfo: PortImpedanceInfo = compute_port_modal_impedance(asm, sm[mi][0])
                z_sel = _select_z0_from_info(zinfo, z0_mode)
                if z_sel is not None:
                    z0_vals.append(z_sel)
            z0_tuple = tuple(z0_vals) if len(z0_vals) == len(sample_freqs) else ()
            specs_out.append(
                PortDispersionSpec(
                    kind="quasi_tem",
                    poly_ee_re=tuple(float(c) for c in poly_re),
                    poly_ee_im=tuple(float(c) for c in poly_im),
                    f_mid_hz=f_mid,
                    f_span_hz=f_span,
                    sample_freqs_hz=tuple(float(sf) for sf in sample_freqs),
                    sample_ee_re=tuple(float(v.real) for v in ee_pts),
                    sample_ee_im=tuple(float(v.imag) for v in ee_pts),
                    eps_bounds=(eps_min_re, eps_max_re),
                    z0_sample_ohm=z0_tuple,
                )
            )
    return specs_out


def _fit_port_dispersion_and_modes(
    asm: _Port2DAssembly,
    modes_ref: list[tuple[PortMode2DFEM, np.ndarray]],
    mode_freq_hz: float,
    align_dir: tuple[float, float, float] | None,
    port_freq_range_hz: tuple[float, float] | None,
    *,
    use_fast_sparse: bool = True,
    z0_mode: str = "z_pi",
    integration_line: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    polarity_hint: tuple[float, float, float] | None = None,
) -> tuple[list[PortDispersionSpec], list[float], list[list[tuple[PortMode2DFEM, np.ndarray]]]]:
    """Fit dispersion AND return MAC-aligned sampled modes for Affine-POD port basis (P1)."""
    specs = _fit_port_dispersion_from_assembly(
        asm,
        modes_ref,
        mode_freq_hz,
        align_dir,
        port_freq_range_hz,
        use_fast_sparse=use_fast_sparse,
        z0_mode=z0_mode,
        integration_line=integration_line,
        polarity_hint=polarity_hint,
    )
    if not specs or specs[0].kind == "waveguide" or len(specs[0].sample_freqs_hz) < 3:
        return specs, [float(mode_freq_hz)], [modes_ref]
    s_freqs = list(specs[0].sample_freqs_hz)
    sig_hint = float(np.real(modes_ref[0][0].eps_eff))
    n_m = len(modes_ref)
    s_modes: list[list[tuple[PortMode2DFEM, np.ndarray]]] = []
    for sf in s_freqs:
        if abs(sf - float(mode_freq_hz)) <= 1e-3 * max(s_freqs[-1] - s_freqs[0], 1.0):
            ms_f = modes_ref
        else:
            ms_f, _ = _solve_port_at_freq(
                asm,
                sf,
                n_modes=n_m,
                align_dir=align_dir,
                integration_line=integration_line,
                polarity_hint=polarity_hint,
                use_fast_sparse=use_fast_sparse,
                sigma_eps_hint=sig_hint,
            )
            ms_f = track_modes_by_mac(asm, modes_ref, ms_f)
        s_modes.append(ms_f)
    return specs, s_freqs, s_modes


@dataclass(slots=True)
class General3DPortSystem:
    """Semi-affine general 3D H(curl) p=2 system compatible with `run_frequency_sweep`."""

    name: str
    order: int
    n_total_dofs: int
    n_free_dofs: int
    n_tets: int
    n_ports: int
    K: sparse.csr_matrix
    M: sparse.csr_matrix
    M_ports: sparse.csr_matrix
    M_abc: sparse.csr_matrix | None
    M_sibc: sparse.csr_matrix | None
    B: np.ndarray  # (n_free, n_ports)
    port_eps_eff: np.ndarray  # (n_ports,) complex128
    port_betas_ref: np.ndarray  # (n_ports,) complex128
    port_mode_freq_hz: float
    port_z_refs: np.ndarray  # (n_ports,) float64
    free_dofs: np.ndarray
    vertices: np.ndarray
    tets: np.ndarray
    elem_dofs: np.ndarray
    elem_signs: np.ndarray
    eps_diag: np.ndarray
    inv_mu_diag: np.ndarray
    eps_diag_static: np.ndarray | None = None
    inv_mu_diag_static: np.ndarray | None = None
    sibc_sigma: float = 5.8e7
    n_field_free_dofs: int = 0
    port_dispersion: list[PortDispersionSpec] = field(default_factory=list)
    port_group_indices: list[tuple[int, ...]] = field(default_factory=list)
    P_groups: tuple[sparse.csr_matrix, ...] = ()
    port_is_lumped: tuple[bool, ...] = ()
    port_deembed_m: tuple[float, ...] = ()
    port_renorm_enabled: tuple[bool, ...] = ()
    sibc_groups: tuple[tuple[CausalHurayConductor, sparse.csr_matrix], ...] = ()
    rlc_groups: tuple[tuple[float, float, float, sparse.csr_matrix], ...] = ()
    rlc_series_groups: tuple[tuple[float, float, float, float, sparse.csr_matrix], ...] = ()
    admittance_groups: tuple[tuple[Callable[[float], complex], float, sparse.csr_matrix], ...] = ()
    port_mode_reports: tuple[PortModeReport, ...] = ()
    disp_groups: tuple[tuple[Any, sparse.csr_matrix], ...] = ()
    pml_eim_components: tuple[tuple[Callable[[float], complex], sparse.csr_matrix], ...] = ()
    affine_pod_ports: bool = False
    affine_pod_components: tuple[tuple[Callable[[float], complex], sparse.csr_matrix], ...] = ()
    febi_coupler: Any | None = None
    curved_geometry: bool = False
    verts10: np.ndarray | None = None
    tets10: np.ndarray | None = None
    _has_abc: bool = field(init=False)
    _has_sibc: bool = field(init=False)
    _has_lumped_ports: bool = field(init=False)
    _sym_inv_cache: list[sparse.csr_matrix] | None = field(default=None, init=False, repr=False)

    @property
    def has_febi(self) -> bool:
        return self.febi_coupler is not None

    def retune_loads(
        self,
        s_full: np.ndarray,
        freqs_hz: np.ndarray,
        loads: Mapping[int, Mapping[str, Any] | str | float | complex],
        *,
        z0_ports: np.ndarray | Sequence[float] | float | None = None,
        keep_ports: Sequence[int] | None = None,
    ) -> Any:
        """Re-terminate lumped ports in ``s_full`` using exact Schur cascade (0 EM solves)."""
        eff_z0: np.ndarray | Sequence[float] | float = (
            self.port_z_refs if z0_ports is None else z0_ports
        )
        return retune_lumped_loads(
            s_full, freqs_hz, loads, z0_ports=eff_z0, keep_ports=keep_ports
        )

    def __post_init__(self) -> None:
        if self.n_field_free_dofs <= 0:
            self.n_field_free_dofs = int(self.free_dofs.size)
        self._has_abc = self.M_abc is not None and self.M_abc.nnz > 0
        self._has_sibc = (self.M_sibc is not None and self.M_sibc.nnz > 0) or len(
            self.sibc_groups
        ) > 0
        self._has_lumped_ports = self.M_ports is not None and self.M_ports.nnz > 0

    def release_unfolded_volume_matrices(self) -> None:
        """Drop unfolded volume CSR matrices once folded parity subspaces are built.

        Preserves `M_ports` (~2 KB, needed for NTFF accepted-power audit), `_has_abc`,
        `_has_lumped_ports`, `coeff_fn`, `s_postprocess`, `s_error_scale`, and
        `expand_full_field` while freeing ~100+ MB of idle unfolded volume CSR storage.
        """
        empty_c = sparse.csr_matrix(
            (self.n_free_dofs, self.n_free_dofs), dtype=np.complex128
        )
        self.K = empty_c
        self.M = empty_c
        if self.M_abc is not None:
            self.M_abc = empty_c
        self._sym_inv_cache = None

    def detect_symmetry_involutions(
        self,
        *,
        tol: float = 1e-10,
        axes: tuple[int, ...] = (0, 1, 2),
    ) -> list[sparse.csr_matrix]:
        """Detect & cache algebraically verified `p=2` orthogonal mirror involutions."""
        if self._sym_inv_cache is not None:
            return self._sym_inv_cache
        from rfauto_helm.fem.symmetry_p2 import detect_valid_p2_mirror_involutions

        n_aux = max(0, int(self.n_free_dofs) - int(self.n_field_free_dofs))
        if n_aux > 0 and self.n_ports > 0:
            if len(self.port_is_lumped) == self.n_ports:
                wp_cols = [i for i, is_lp in enumerate(self.port_is_lumped) if not is_lp]
            else:
                wp_cols = list(range(min(n_aux, self.n_ports)))
            b_field = (
                self.B[: self.n_field_free_dofs, wp_cols]
                if len(wp_cols) == n_aux
                else self.B[: self.n_field_free_dofs, :n_aux]
            )
        else:
            b_field = None
        invs = detect_valid_p2_mirror_involutions(
            self.vertices,
            self.tets,
            self.free_dofs,
            self.semi_affine_components,
            B_field=b_field,
            n_ports=n_aux,
            tol=tol,
            axes=axes,
        )
        self._sym_inv_cache = invs
        return invs

    def _port_betas_at(self, freq_hz: float | complex) -> np.ndarray:
        """Compute passive modal propagation constants `beta_p(f)` for every port."""
        if len(self.port_dispersion) == self.n_ports and self.n_ports > 0:
            return np.array(
                [spec.eval_beta(freq_hz) for spec in self.port_dispersion],
                dtype=np.complex128,
            )
        f: float | complex = complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        betas = np.empty(self.n_ports, dtype=np.complex128)
        for p in range(self.n_ports):
            betas[p] = _passive_beta(np.sqrt((k0**2) * complex(self.port_eps_eff[p])))
        return betas

    def _port_beta_at(self, freq_hz: float | complex) -> complex:
        """Compute representative scalar modal propagation constant `beta(f)`."""
        betas = self._port_betas_at(freq_hz)
        if betas.size == 0:
            f: float | complex = (
                complex(freq_hz) if isinstance(freq_hz, complex) else float(freq_hz)
            )
            return complex(2.0 * np.pi * f / C0_M_PER_S)
        return complex(np.mean(betas))

    def coeff_fn(self, freq_hz: float | complex) -> tuple[complex, ...]:
        is_cplx = isinstance(freq_hz, complex) and freq_hz.imag != 0.0
        f: float | complex = complex(freq_hz) if is_cplx else float(freq_hz.real)
        f_re = max(float(np.real(f)), 1.0)
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        betas = self._port_betas_at(f)
        coeffs: list[complex] = [1.0, -(k0**2)]
        if self.affine_pod_ports and self.affine_pod_components:
            for fn_p, _ in self.affine_pod_components:
                coeffs.append(complex(fn_p(f_re)))
            for p in range(self.n_ports):
                bp = betas[p]
                safe_bp = bp if abs(bp) > 1e-6 else complex(1e-6, 0.0)
                coeffs.append(-1.0 / (1j * safe_bp))
        elif self.P_groups:
            for grp in self.port_group_indices:
                coeffs.append(1j * complex(betas[grp[0]]))
        if self._has_lumped_ports:
            # Lumped port surface admittance scales strictly with j*k0 (D2 fix, NOT mean(betas)!)
            coeffs.append(1j * complex(k0))
        if self._has_abc:
            coeffs.append(1j * complex(k0))
        if self.sibc_groups:
            for cond, _ in self.sibc_groups:
                coeffs.append(cond.eval_sibc_coeff(f_re))
        elif self.M_sibc is not None and self.M_sibc.nnz > 0:
            omega = 2.0 * np.pi * f
            rs = np.sqrt(np.pi * f * MU0_H_PER_M / max(self.sibc_sigma, 1.0))
            coeffs.append(complex(1.0, 1.0) * (omega * MU0_H_PER_M / (2.0 * rs)))
        if self.rlc_groups:
            omega_rlc = 2.0 * np.pi * f
            for inv_r, inv_l, c_f, _ in self.rlc_groups:
                # Weak-form surface admittance coefficient [m^-1]:
                #   j*k0*eta0*(1/R) + mu0*(1/L) - omega^2*mu0*C
                # Matches lumped_port (+j*k0*eta0/Z_ref) when R=Z_ref, preserves A^T=A & passivity.
                coeffs.append(
                    1j * k0 * ETA0_OHM * inv_r
                    + MU0_H_PER_M * inv_l
                    - (omega_rlc * omega_rlc) * MU0_H_PER_M * c_f
                )
        if self.rlc_series_groups:
            omega_s = max(2.0 * np.pi * f_re, 1.0e-30)
            for r_ohm, l_h, c_f, hw_ratio, _ in self.rlc_series_groups:
                z_s = complex(r_ohm, omega_s * l_h)
                if c_f > 0.0:
                    z_s += complex(0.0, -1.0 / (omega_s * c_f))
                y_s = 1.0 / z_s if abs(z_s) > 1.0e-30 else complex(1.0e30, 0.0)
                coeffs.append(1j * omega_s * MU0_H_PER_M * hw_ratio * y_s)
        if self.admittance_groups:
            omega_y = 2.0 * np.pi * f_re
            for y_fn, hw_ratio, _ in self.admittance_groups:
                coeffs.append(1j * omega_y * MU0_H_PER_M * hw_ratio * complex(y_fn(f_re)))
        if self.disp_groups:
            for model, _ in self.disp_groups:
                eps_c = complex(model.eval_eps_r(f_re))
                coeffs.append(-(k0**2) * eps_c)
        if self.pml_eim_components:
            for fn_q, _ in self.pml_eim_components:
                coeffs.append(complex(fn_q(f_re)))
        return tuple(coeffs)

    @property
    def semi_affine_components(self) -> tuple[sparse.csr_matrix, ...]:
        comps: list[sparse.csr_matrix] = [self.K, self.M]
        if self.affine_pod_ports and self.affine_pod_components:
            for _, mat_ap in self.affine_pod_components:
                comps.append(mat_ap)
            comps.extend(self.P_groups)
        elif self.P_groups:
            comps.extend(self.P_groups)
        if self._has_lumped_ports:
            comps.append(self.M_ports)
        if self._has_abc and self.M_abc is not None:
            comps.append(self.M_abc)
        if self.sibc_groups:
            for _, mat_s in self.sibc_groups:
                comps.append(mat_s)
        elif self.M_sibc is not None and self.M_sibc.nnz > 0:
            comps.append(self.M_sibc)
        if self.rlc_groups:
            for _, _, _, mat_r in self.rlc_groups:
                comps.append(mat_r)
        if self.rlc_series_groups:
            for _, _, _, _, mat_rs in self.rlc_series_groups:
                comps.append(mat_rs)
        if self.admittance_groups:
            for _, _, mat_y in self.admittance_groups:
                comps.append(mat_y)
        if self.disp_groups:
            for _, mat_d in self.disp_groups:
                comps.append(mat_d)
        if self.pml_eim_components:
            for _, mat_p in self.pml_eim_components:
                comps.append(mat_p)
        return tuple(comps)

    def assemble_volume_only(self, freq_hz: float) -> sparse.csr_matrix:
        """Assemble the sparse interior/port/SIBC/ABC components (excluding non-local FE-BI)."""
        comps = self.semi_affine_components
        coeffs = self.coeff_fn(freq_hz)
        acc = coeffs[0] * comps[0]
        for c, mat in zip(coeffs[1:], comps[1:], strict=True):
            acc = acc + c * mat
        return acc.tocsr()

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        acc = self.assemble_volume_only(freq_hz)
        if self.febi_coupler is not None:
            acc = (acc + self.febi_coupler.assemble_boundary_csr(freq_hz)).tocsr()
        return acc

    def solve_febi_at_freq(
        self,
        freq_hz: float,
        *,
        tol: float = 1e-10,
        maxiter: int = 80,
        x0_guess: np.ndarray | None = None,
        shared_backend: Any | None = None,
        use_local_precond: bool = True,
        woodbury_ctx: Any | None = None,
        anchor_freq_hz: float | None = None,
        exact_anchor_c128: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Solve coupled 3D FE-BI system at `freq_hz` via exact Woodbury Anchor-Schur GMRES.

        Exploits the exact rank-``n1`` algebraic identity
        ``Y_total(f) - j k0 M_abc_equiv = U @ Delta_Y11(f) @ U^T`` to reduce the full 3D
        FE-BI system identically onto the ``n1``-DOF RWG boundary system
        ``(I + G(f) @ Delta_Y11(f)) u = u0``, preconditioned by a single midband anchor
        ``K_a = I + G(f_a) @ Delta_Y11(f_a)`` (reusing ``phase=11`` symbolic factorization
        across frequencies). Outer GMRES and the independent full-space residual check run
        strictly in FP64 ``complex128``. For ``n1 > 4000``, falls back cleanly to bare-ABC-
        preconditioned GMRES in full ``C^n`` (never truncated 1-ring ``L_loc``).
        Returns ``(X_free, S_phys, info)``.
        """
        from scipy import linalg
        from scipy.sparse.linalg import LinearOperator, gmres

        from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend, FaerSymbolicPool
        from rfauto_helm.backends.mkl_pardiso_backend import (
            MKLPardisoBackend,
            MKLPardisoSymbolicPool,
            _align_csr_values_to_pattern,
            _prepare_upper_csr_with_explicit_diag,
        )

        class _FEBIWoodburyContext:
            """Reusable exact ``complex128`` ABC pool + cached Woodbury anchor ``K_a^{-1}``."""

            def __init__(self, backend_obj: Any | None = None) -> None:
                self._backend_obj: Any | None = backend_obj
                self._pool: Any = None
                self._slot: Any = None
                self._ia: np.ndarray | None = None
                self._ja: np.ndarray | None = None
                self._is_mkl: bool = False
                self._use_generic_backend: bool = False
                self._n_sym: int = 0
                self._n_num: int = 0
                self.actual_direct_backend: str = ""
                self.f_anchor_hz: float | None = None
                self.lu_Ka: tuple[np.ndarray, np.ndarray] | None = None
                self.anchor_is_c64: bool = False
                self.n_anchors_built: int = 0
                self.last_anchor_method: str = ""
                self.last_u_sol: np.ndarray | None = None
                self.recycle_U: list[np.ndarray] = []
                self.max_recycle: int = 8

            def _want_mkl(self) -> bool:
                if self._backend_obj is not None:
                    return isinstance(self._backend_obj, MKLPardisoBackend)
                return bool(MKLPardisoBackend.is_available())

            def _want_faer(self) -> bool:
                if self._backend_obj is not None:
                    return isinstance(self._backend_obj, FaerSparseBackend)
                return not bool(MKLPardisoBackend.is_available())

            def append_recycle(self, u_vec: np.ndarray) -> None:
                """Append boundary solution vector via Hermitian MGS2 (no `.vdot(`!)."""
                v = np.asarray(u_vec, dtype=np.complex128).ravel().copy()
                vn0 = float(np.linalg.norm(v))
                if not np.isfinite(vn0) or vn0 <= 1e-30:
                    return
                # Two-pass modified Gram-Schmidt (MGS2) for machine-precision Q^H Q = I
                for _ in range(2):
                    for q in self.recycle_U:
                        coeff = complex(np.sum(np.conj(q) * v))
                        v -= coeff * q
                vn = float(np.linalg.norm(v))
                if not np.isfinite(vn) or vn <= 1e-11 * vn0:
                    return
                self.recycle_U.append(v / vn)
                while len(self.recycle_U) > self.max_recycle:
                    self.recycle_U.pop(0)

            def factorize_abc(self, mat: sparse.spmatrix) -> None:
                if self._want_mkl():
                    a_u = _prepare_upper_csr_with_explicit_diag(mat)
                    if (
                        self._pool is None
                        or not self._is_mkl
                        or self._use_generic_backend
                        or self._ia is None
                        or self._ja is None
                        or not np.array_equal(a_u.indptr, self._ia)
                        or not np.array_equal(a_u.indices, self._ja)
                    ):
                        self.close_pool()
                        self._ia = np.ascontiguousarray(a_u.indptr, dtype=np.int32)
                        self._ja = np.ascontiguousarray(a_u.indices, dtype=np.int32)
                        self._pool = MKLPardisoSymbolicPool(
                            a_u.shape[0],
                            self._ia,
                            self._ja,
                            is_complex_symmetric=True,
                            precision="complex128",
                            max_live_slots=1,
                        )
                        self._is_mkl = True
                        self._use_generic_backend = False
                        self._n_sym += 1
                    a_vals = _align_csr_values_to_pattern(
                        mat, self._ia, self._ja, upper_only=True
                    )
                    self._slot = self._pool.factorize_values(a_vals)
                    self.actual_direct_backend = "mkl_pardiso"
                    self._n_num += 1
                elif self._want_faer():
                    a_csc = mat.tocsc()
                    a_csc.sum_duplicates()
                    a_csc.sort_indices()
                    if (
                        self._pool is None
                        or self._is_mkl
                        or self._use_generic_backend
                        or self._ia is None
                        or self._ja is None
                        or not np.array_equal(a_csc.indptr, self._ia)
                        or not np.array_equal(a_csc.indices, self._ja)
                    ):
                        self.close_pool()
                        self._ia = np.ascontiguousarray(a_csc.indptr, dtype=np.int64)
                        self._ja = np.ascontiguousarray(a_csc.indices, dtype=np.int64)
                        self._pool = FaerSymbolicPool(
                            a_csc.shape[0],
                            a_csc.shape[1],
                            self._ia,
                            self._ja,
                            precision="complex128",
                            max_live_slots=1,
                        )
                        self._is_mkl = False
                        self._use_generic_backend = False
                        self._n_sym += 1
                    self._slot = self._pool.factorize_values(
                        np.ascontiguousarray(a_csc.data, dtype=np.complex128)
                    )
                    self.actual_direct_backend = "faer_sparse"
                    self._n_num += 1
                else:
                    bk = self._backend_obj
                    assert bk is not None
                    try:
                        bk.factorize(mat, is_complex_symmetric=True, precision="complex128")
                    except TypeError:
                        bk.factorize(mat)
                    self._is_mkl = False
                    self._use_generic_backend = True
                    self._slot = bk
                    self.actual_direct_backend = str(
                        getattr(bk, "active_backend", getattr(bk, "name", "custom"))
                    )
                    self._n_num += 1

            def solve(self, rhs: np.ndarray) -> np.ndarray:
                assert self._slot is not None
                rhs_in = (
                    np.asfortranarray(rhs, dtype=np.complex128)
                    if self._use_generic_backend and rhs.ndim == 2
                    else rhs
                )
                return np.asarray(self._slot.solve(rhs_in), dtype=np.complex128)

            def ensure_anchor(
                self,
                sys_obj: General3DPortSystem,
                f_a: float,
                *,
                exact_c128: bool,
                reuse_current_slot: bool = False,
            ) -> bool:
                cplr = sys_obj.febi_coupler
                assert cplr is not None
                n1_loc = int(cplr.b_p1_dofs.size)
                k0_a = 2.0 * np.pi * float(f_a) / C0_M_PER_S
                a_vol_a = sys_obj.assemble_volume_only(float(f_a))
                a_abc_a = (a_vol_a + (1j * k0_a) * cplr.M_abc_equiv).tocsr()

                # Always assemble and factor K_a in complex128 (c64 degrades 1e6 static modes!)
                del exact_c128
                g_a: np.ndarray | None = None
                slot_ready = bool(reuse_current_slot and self._slot is not None)
                anchor_method = "chunked_abc_solve"

                if (
                    not reuse_current_slot
                    and self._want_mkl()
                    and 0 < n1_loc <= 3200
                    and cplr._M11_lu is not None
                ):
                    try:
                        from rfauto_helm.backends.mkl_pardiso_backend import (
                            MKLPardisoBorderedSchur,
                        )

                        w_m11 = cplr.build_sparse_W_m11()
                        n_aug_a = int(a_abc_a.shape[0])
                        a_aug = sparse.bmat(
                            [[a_abc_a, w_m11], [w_m11.T, None]],
                            format="csr",
                            dtype=np.complex128,
                        )
                        bs = MKLPardisoBorderedSchur(
                            a_aug,
                            list(range(n_aug_a, n_aug_a + n1_loc)),
                            np.zeros((n_aug_a + n1_loc, 1), dtype=np.complex128),
                        )
                        try:
                            s_oo, _, _ = bs.compute_schur(a_aug)
                        finally:
                            bs.close()
                        mg = -s_oo
                        tmp = cplr._M11_lu.solve(mg.real) + 1j * cplr._M11_lu.solve(mg.imag)
                        tmp_t = tmp.T
                        g_cand = cplr._M11_lu.solve(tmp_t.real) + 1j * cplr._M11_lu.solve(
                            tmp_t.imag
                        )
                        g_a = np.ascontiguousarray(0.5 * (g_cand + g_cand.T), dtype=np.complex128)
                        slot_ready = False
                        anchor_method = "mkl_pardiso_bordered_schur"
                        self.actual_direct_backend = "mkl_pardiso"
                    except Exception:
                        g_a = None
                        slot_ready = False
                        anchor_method = "chunked_abc_solve"

                if g_a is None:
                    chunk = 256
                    if not reuse_current_slot:
                        self.factorize_abc(a_abc_a)
                    slot_ready = True
                    g_a = np.empty((n1_loc, n1_loc), dtype=np.complex128)
                    for c0 in range(0, n1_loc, chunk):
                        c1 = min(n1_loc, c0 + chunk)
                        u_blk = cplr.build_U_chunk(c0, c1)
                        x_blk = self.solve(u_blk)
                        g_a[:, c0:c1] = cplr.apply_U_T(x_blk)

                cplr.pin_anchor_freq(float(f_a))
                dy_a = cplr.get_delta_y11_dense(float(f_a))
                k_a = g_a @ dy_a
                k_a[np.diag_indices(n1_loc)] += 1.0
                self.lu_Ka = linalg.lu_factor(k_a, check_finite=False)
                self.anchor_is_c64 = False
                self.recycle_U.clear()

                self.f_anchor_hz = float(f_a)
                self.last_anchor_method = anchor_method
                self.n_anchors_built += 1
                return slot_ready

            def apply_Ka_inv(self, u: np.ndarray) -> np.ndarray:
                assert self.lu_Ka is not None
                if self.anchor_is_c64:
                    return np.asarray(
                        linalg.lu_solve(
                            self.lu_Ka, np.asarray(u, dtype=np.complex64), check_finite=False
                        ),
                        dtype=np.complex128,
                    )
                return np.asarray(
                    linalg.lu_solve(self.lu_Ka, u, check_finite=False), dtype=np.complex128
                )

            def close_pool(self) -> None:
                if self._pool is not None and hasattr(self._pool, "close"):
                    self._pool.close()
                self._pool = None
                self._slot = None
                self._use_generic_backend = False
                self._ia = None
                self._ja = None

            def close(self) -> None:
                self.close_pool()
                self.lu_Ka = None
                self.f_anchor_hz = None
                self.last_u_sol = None
                self.recycle_U.clear()

        f = float(freq_hz)
        A_vol = self.assemble_volume_only(f)
        if self.febi_coupler is None:
            from rfauto_helm.backends import select_backend

            bk_plain: Any = (
                shared_backend if shared_backend is not None else select_backend("auto")
            )
            try:
                bk_plain.factorize(A_vol, is_complex_symmetric=True, precision="complex128")
            except TypeError:
                bk_plain.factorize(A_vol)
            X_sol = np.asfortranarray(
                bk_plain.solve(np.asfortranarray(self.B)), dtype=np.complex128
            )
            if shared_backend is None and hasattr(bk_plain, "close"):
                bk_plain.close()
            s_raw = self.B.T @ X_sol
            return X_sol, self.s_postprocess(f, s_raw), {"gmres_iters": [0], "febi": False}

        coupler = self.febi_coupler
        k0 = 2.0 * np.pi * f / C0_M_PER_S
        A_abc = (A_vol + (1j * k0) * coupler.M_abc_equiv).tocsr()

        owns_ctx = False
        if woodbury_ctx is not None:
            ctx = woodbury_ctx
            if shared_backend is not None and ctx._backend_obj is None:
                ctx._backend_obj = shared_backend
        elif shared_backend is not None and hasattr(shared_backend, "_febi_woodbury_ctx"):
            ctx = shared_backend._febi_woodbury_ctx
        elif shared_backend is not None:
            ctx = _FEBIWoodburyContext(backend_obj=shared_backend)
            try:
                shared_backend._febi_woodbury_ctx = ctx
            except (AttributeError, TypeError):
                owns_ctx = True
        else:
            ctx = _FEBIWoodburyContext()
            owns_ctx = True

        n = self.n_free_dofs
        n1 = int(coupler.b_p1_dofs.size)
        use_woodbury = bool(use_local_precond) and 0 < n1 <= 4000

        gmres_infos: list[int] = []
        try:
            if use_woodbury:
                need_anchor = ctx.lu_Ka is None
                if (
                    not need_anchor
                    and ctx.f_anchor_hz is not None
                    and abs(f - ctx.f_anchor_hz) / max(ctx.f_anchor_hz, 1.0) > 0.25
                ):
                    need_anchor = True
                slot_matches_f = False
                if need_anchor:
                    f_a = float(anchor_freq_hz) if anchor_freq_hz is not None else f
                    same_f = abs(f_a - f) <= 1e-3 * max(f, 1.0)
                    slot_ready = ctx.ensure_anchor(
                        self,
                        f_a,
                        exact_c128=True,
                        reuse_current_slot=False,
                    )
                    slot_matches_f = same_f and slot_ready
                del exact_anchor_c128
                if not slot_matches_f or ctx._slot is None:
                    ctx.factorize_abc(A_abc)

                # Warm H-matrix operator before GMRES loop
                _ = coupler.get_operator(f)

                # Build exact rank-r cross-frequency boundary Krylov deflation operator
                Q_rec: np.ndarray | None = None
                W_rec: np.ndarray | None = None
                lu_Gw: tuple[np.ndarray, np.ndarray] | None = None
                r_rec = len(ctx.recycle_U)
                if r_rec >= 1:
                    Q_cand = np.column_stack(ctx.recycle_U)
                    DY_Q = np.column_stack(
                        [coupler.apply_delta_y11(f, Q_cand[:, j]) for j in range(r_rec)]
                    )
                    U_Q = np.asfortranarray(
                        np.column_stack([coupler.apply_U(DY_Q[:, j]) for j in range(r_rec)])
                    )
                    X_Q = ctx.solve(U_Q)
                    W_cand = Q_cand + coupler.apply_U_T(X_Q)
                    G_w = W_cand.conj().T @ W_cand
                    gw_ok = bool(np.all(np.isfinite(G_w)))
                    if gw_ok:
                        tr_gw = float(np.real(np.trace(G_w)))
                        reg = max(tr_gw / max(r_rec, 1), 1.0) * 1.0e-15
                        G_w_reg = G_w.copy()
                        G_w_reg[np.diag_indices(r_rec)] += reg
                        cond_gw = float(np.linalg.cond(G_w_reg))
                        if np.isfinite(cond_gw) and cond_gw <= 1.0e12:
                            Q_rec = Q_cand
                            W_rec = W_cand
                            lu_Gw = linalg.lu_factor(G_w_reg, check_finite=False)
                        else:
                            ctx.recycle_U.clear()
                    else:
                        ctx.recycle_U.clear()

                def _K_matvec(u: np.ndarray) -> np.ndarray:
                    dy_u = coupler.apply_delta_y11(f, u)
                    return u + coupler.apply_U_T(ctx.solve(coupler.apply_U(dy_u)))

                def _P_mv(v: np.ndarray) -> np.ndarray:
                    if Q_rec is not None and W_rec is not None and lu_Gw is not None:
                        rhs_g = W_rec.conj().T @ v
                        coeff_g = linalg.lu_solve(lu_Gw, rhs_g, check_finite=False)
                        return Q_rec @ coeff_g + ctx.apply_Ka_inv(v - W_rec @ coeff_g)
                    return ctx.apply_Ka_inv(v)

                def _KP_matvec(y: np.ndarray) -> np.ndarray:
                    return _K_matvec(_P_mv(y))

                # Right-preconditioned GMRES: solves K(P y) = u0 - K(u_init) so stopping norm
                # is strictly the TRUE UNPRECONDITIONED residual ||u0 - K u|| / ||u0|| <= tol!
                KP_op = LinearOperator((n1, n1), matvec=_KP_matvec, dtype=np.complex128)
                exact_anchor_match = (
                    ctx.f_anchor_hz is not None
                    and abs(f - ctx.f_anchor_hz) <= 1.0e-6 * max(f, 1.0)
                )

                X_sol = np.empty((n, self.n_ports), dtype=np.complex128, order="F")
                U_sol = np.empty((n1, self.n_ports), dtype=np.complex128, order="F")
                iters_per_port: list[int] = []
                rel_res_max = 0.0
                for p in range(self.n_ports):
                    rhs = np.asarray(self.B[:, p], dtype=np.complex128)
                    x0_abc = ctx.solve(rhs)
                    u0 = coupler.apply_U_T(x0_abc)
                    u0_norm = max(float(np.linalg.norm(u0)), 1.0e-30)

                    it_cnt = [0]
                    port_gm_info = 0

                    def _cb(_rk: Any, _c: list[int] = it_cnt) -> None:
                        _c[0] += 1

                    if exact_anchor_match:
                        # Direct anchor solve + 1 refinement step when K_a == K(f)
                        u_p = ctx.apply_Ka_inv(u0)
                        r_u = u0 - _K_matvec(u_p)
                        if float(np.linalg.norm(r_u)) / u0_norm > float(tol):
                            u_p = u_p + ctx.apply_Ka_inv(r_u)
                            it_cnt[0] = 1
                    else:
                        if Q_rec is not None and W_rec is not None and lu_Gw is not None:
                            c0 = linalg.lu_solve(lu_Gw, W_rec.conj().T @ u0, check_finite=False)
                            u_init = Q_rec @ c0
                        elif x0_guess is not None and x0_guess.shape == (n, self.n_ports):
                            u_init = coupler.apply_U_T(
                                np.asarray(x0_guess[:, p], dtype=np.complex128)
                            )
                        elif (
                            ctx.last_u_sol is not None
                            and ctx.last_u_sol.shape == (n1, self.n_ports)
                        ):
                            u_init = np.asarray(ctx.last_u_sol[:, p], dtype=np.complex128)
                        else:
                            u_init = _P_mv(u0)
                        r_init = u0 - _K_matvec(u_init)
                        r_init_norm = float(np.linalg.norm(r_init))
                        if r_init_norm / u0_norm <= float(tol):
                            u_p = u_init
                        else:
                            scaled_rtol = (
                                0.25 * float(tol) * (u0_norm / max(r_init_norm, 1.0e-30))
                            )
                            y_p, gm_info = gmres(
                                KP_op,
                                r_init,
                                rtol=min(max(scaled_rtol, 1.0e-14), 1.0),
                                atol=0.0,
                                restart=min(50, max(20, n1)),
                                maxiter=int(maxiter),
                                callback=_cb,
                                callback_type="pr_norm",
                            )
                            port_gm_info = int(gm_info)
                            u_p = u_init + _P_mv(y_p)

                    dy_p = coupler.apply_delta_y11(f, u_p)
                    sol_p = x0_abc - ctx.solve(coupler.apply_U(dy_p))
                    res_p = float(
                        np.linalg.norm(
                            rhs - (np.asarray(A_vol @ sol_p, dtype=np.complex128)
                                   + coupler.apply_boundary_matvec(f, sol_p))
                        )
                        / max(float(np.linalg.norm(rhs)), 1e-30)
                    )
                    # Auto re-anchor & refine once if true residual still exceeds safety margin
                    if res_p > max(float(tol) * 10.0, 1e-9):
                        ctx.ensure_anchor(self, f, exact_c128=True, reuse_current_slot=True)
                        exact_anchor_match = True
                        Q_rec = None
                        W_rec = None
                        lu_Gw = None
                        u_p_ref = u_p + ctx.apply_Ka_inv(u0 - _K_matvec(u_p))
                        dy_p = coupler.apply_delta_y11(f, u_p_ref)
                        sol_p = x0_abc - ctx.solve(coupler.apply_U(dy_p))
                        u_p = u_p_ref
                        res_p = float(
                            np.linalg.norm(
                                rhs - (np.asarray(A_vol @ sol_p, dtype=np.complex128)
                                       + coupler.apply_boundary_matvec(f, sol_p))
                            )
                            / max(float(np.linalg.norm(rhs)), 1e-30)
                        )
                        if res_p <= max(float(tol) * 10.0, 1e-9):
                            port_gm_info = 0

                    gmres_infos.append(int(port_gm_info))
                    X_sol[:, p] = sol_p
                    U_sol[:, p] = u_p
                    ctx.append_recycle(u_p)
                    iters_per_port.append(it_cnt[0])
                    rel_res_max = max(rel_res_max, res_p)
                ctx.last_u_sol = U_sol
            else:
                # Fallback for n1 > 4000: bare-ABC-preconditioned GMRES in full C^n
                # (NEVER truncated 1-ring L_loc!)
                ctx.factorize_abc(A_abc)
                def _matvec(v: np.ndarray) -> np.ndarray:
                    b_mv = coupler.apply_boundary_matvec(f, v)
                    return np.asarray(A_vol @ v, dtype=np.complex128) + b_mv

                def _precond(v: np.ndarray) -> np.ndarray:
                    return ctx.solve(np.asarray(v, dtype=np.complex128))

                A_op = LinearOperator((n, n), matvec=_matvec, dtype=np.complex128)
                M_op = LinearOperator((n, n), matvec=_precond, dtype=np.complex128)
                X_sol = np.empty((n, self.n_ports), dtype=np.complex128, order="F")
                iters_per_port = []
                rel_res_max = 0.0
                for p in range(self.n_ports):
                    rhs = np.asarray(self.B[:, p], dtype=np.complex128)
                    x0 = (
                        np.asarray(x0_guess[:, p], dtype=np.complex128)
                        if x0_guess is not None and x0_guess.shape == (n, self.n_ports)
                        else _precond(rhs)
                    )
                    it_cnt = [0]

                    def _cb(_rk: Any, _c: list[int] = it_cnt) -> None:
                        _c[0] += 1

                    sol_p, gm_info = gmres(
                        A_op,
                        rhs,
                        x0=x0,
                        M=M_op,
                        rtol=float(tol),
                        atol=0.0,
                        restart=min(100, max(20, n)),
                        maxiter=int(maxiter),
                        callback=_cb,
                        callback_type="pr_norm",
                    )
                    gmres_infos.append(int(gm_info))
                    X_sol[:, p] = sol_p
                    iters_per_port.append(it_cnt[0])
                    res_p = float(
                        np.linalg.norm(rhs - _matvec(sol_p))
                        / max(float(np.linalg.norm(rhs)), 1e-30)
                    )
                    rel_res_max = max(rel_res_max, res_p)
        finally:
            if owns_ctx:
                ctx.close()

        # Strictly non-conjugate bilinear port reaction B^T @ X (Iron Rule 1!)
        s_raw = self.B.T @ X_sol
        s_phys = self.s_postprocess(f, s_raw)
        first_nonzero_info = next((inf for inf in gmres_infos if inf != 0), 0)
        res_converged = bool(
            np.isfinite(rel_res_max) and rel_res_max <= max(float(tol) * 100.0, 1.0e-6)
        )
        gmres_converged = bool(first_nonzero_info == 0 and res_converged)
        info_warnings: list[str] = []
        if not gmres_converged:
            import warnings as _warnings

            w_msg = (
                f"FE-BI GMRES failed to converge at {f / 1.0e9:.6g} GHz "
                f"(gmres_info={first_nonzero_info}, max_rel_res={rel_res_max:.3e})."
            )
            info_warnings.append(w_msg)
            _warnings.warn(w_msg, RuntimeWarning, stacklevel=2)
        return (
            X_sol,
            s_phys,
            {
                "febi": True,
                "gmres_iters": iters_per_port,
                "gmres_info": int(first_nonzero_info),
                "gmres_infos": list(gmres_infos),
                "converged": gmres_converged,
                "numerically_converged": gmres_converged,
                "max_rel_res": rel_res_max,
                "warnings": info_warnings,
                "aca_stats": dict(coupler.last_aca_stats),
                "woodbury_anchor_schur": bool(use_woodbury),
                "anchor_method": ctx.last_anchor_method if use_woodbury else "bare_abc_gmres",
                "anchor_freq_hz": ctx.f_anchor_hz if use_woodbury else None,
            },
        )

    def sweep_febi(
        self,
        freqs_hz: np.ndarray,
        *,
        tol: float = 1e-10,
        maxiter: int = 80,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run wideband full-vector FE-BI sweep via unified `sweep_engine` dispatch (`v2.2.0`)."""
        from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

        receipt, _ = run_unified_frequency_sweep(
            "febi",
            freqs_hz,
            self,
            tol=float(tol),
            maxiter=int(maxiter),
        )
        febi_meta = dict(receipt.artifacts.get("febi_meta", {}))
        febi_meta["unified_dispatch"] = True
        febi_meta["accuracy_certificate"] = receipt.convergence.get("accuracy_certificate")
        return receipt.s_params.s_matrix, febi_meta

    def s_error_scale(self, freq_hz: float) -> float:
        betas = self._port_betas_at(freq_hz)
        if self.affine_pod_ports and betas.size > 0:
            # S_phys = (-2j / sqrt(b_q b_p)) S_sweep + I  =>  |dS_phys| <= (2/b_min)|dS_sweep|
            b_min = float(np.min(np.abs(betas)))
            return max(b_min / 2.0, 1e-12)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        scales = []
        for p in range(self.n_ports):
            is_lp = p < len(self.port_is_lumped) and self.port_is_lumped[p]
            scales.append(abs(k0) if is_lp else abs(betas[p]))
        # Strictly conservative scale 1 / (2 * b_max) (S1 fix!)
        b_max = max(scales) if scales else 1.0
        return max(1.0 / max(2.0 * b_max, 1e-12), 1e-12)

    def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        betas = self._port_betas_at(freq_hz)
        eff_k = np.empty(self.n_ports, dtype=np.complex128)
        for p in range(self.n_ports):
            is_lp = p < len(self.port_is_lumped) and self.port_is_lumped[p]
            eff_k[p] = k0 if is_lp else betas[p]
        scale = np.sqrt(eff_k)
        if self.affine_pod_ports:
            # Exact constant-RHS Affine-POD bordered recovery:
            #   S_phys(q, p) = (-2j / sqrt(beta_q * beta_p)) * S_sweep(q, p) + delta_{qp}
            inv_outer = -2j / np.outer(scale, scale)
            s_phys = inv_outer * np.asarray(s_raw, dtype=np.complex128).copy()
            for p in range(self.n_ports):
                s_phys[p, p] += 1.0
        else:
            s_phys = (2j * np.outer(scale, scale)) * np.asarray(s_raw, dtype=np.complex128).copy()
            for p in range(self.n_ports):
                s_phys[p, p] -= 1.0

        # Kurokawa Z_0(f) -> port_z_refs renormalization ONLY on explicitly
        # tagged multi-conductor ports (P2)
        if len(self.port_renorm_enabled) == self.n_ports and any(self.port_renorm_enabled):
            z_from = np.array(self.port_z_refs, dtype=np.complex128)
            z_to = np.array(self.port_z_refs, dtype=np.complex128)
            do_renorm = False
            for p in range(self.n_ports):
                if not self.port_renorm_enabled[p]:
                    continue
                if p < len(self.port_dispersion):
                    dspec_p = self.port_dispersion[p]
                    z0_p = dspec_p.eval_z0_ohm(freq_hz)
                    if z0_p is None and getattr(dspec_p, "kind", None) == "waveguide":
                        beta_p = dspec_p.eval_beta(float(freq_hz))
                        beta_re = float(np.real(beta_p))
                        if beta_re > 1.0e-6:
                            z0_p = float(
                                2.0 * np.pi * float(freq_hz) * (4.0e-7 * np.pi) / beta_re
                            )
                    if z0_p is not None and z0_p > 0.0:
                        z_from[p] = z0_p
                        do_renorm = True
            if do_renorm:
                s_phys = renormalize_s_matrix_kurokawa(s_phys, z_from, z_to)

        # Optional analytical port reference-plane de-embedding (D1)
        if len(self.port_deembed_m) == self.n_ports and any(
            abs(d) > 0.0 for d in self.port_deembed_m
        ):
            de_fac = np.array(
                [
                    np.exp(1j * eff_k[p] * float(self.port_deembed_m[p]))
                    for p in range(self.n_ports)
                ],
                dtype=np.complex128,
            )
            s_phys = (de_fac[:, np.newaxis] * s_phys) * de_fac[np.newaxis, :]
        return s_phys

    def expand_full_field(self, x_free: np.ndarray) -> np.ndarray:
        """Expand reduced `x_free` (slicing trailing bordered port DOFs) to full DOF array."""
        full = np.zeros(self.n_total_dofs, dtype=np.complex128)
        xv = np.asarray(x_free, dtype=np.complex128).ravel()
        full[self.free_dofs] = xv[: self.n_field_free_dofs]
        return full


def _compute_upml_stretch_diag(
    centroid: np.ndarray,
    spec: MaterialSpec,
    freq_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute diagonal complex `(eps_diag, inv_mu_diag)` including legacy or CFS-PML."""
    dmod = spec.active_dispersion_model()
    if dmod is not None and freq_hz is not None:
        eps_c = complex(dmod.eval_eps_r(freq_hz))
    else:
        eps_c = complex(float(spec.eps_r), -float(spec.eps_r) * float(spec.tan_delta))
    mu_c = complex(float(spec.mu_r), 0.0)
    s = np.ones(3, dtype=np.complex128)
    for ax, u_start, u_end in spec.upml_layers:
        d = u_end - u_start
        if abs(d) <= 1e-18:
            continue
        xi = (float(centroid[ax]) - u_start) / d
        if xi > 0.0:
            xi_c = min(xi, 1.0)
            if spec.upml_mode == "cfs_eim" and freq_hz is not None:
                omega = 2.0 * np.pi * max(float(freq_hz), 1.0)
                kappa = 1.0 + (float(spec.upml_kappa_max) - 1.0) * (xi_c**2)
                # Optimal conductivity scaled by layer thickness & polynomial order
                sig_max = float(spec.upml_alpha) / max(ETA0_OHM * abs(d), 1e-12)
                sigma = sig_max * (xi_c**2)
                alpha_c = float(spec.upml_cfs_alpha) * ((1.0 - xi_c) ** 1.0)
                s[ax] = s[ax] * (kappa + sigma / complex(alpha_c, omega * EPS0_F_PER_M))
            else:
                s[ax] = s[ax] * complex(1.0, -float(spec.upml_alpha) * (xi_c**2))
    prod = s[0] * s[1] * s[2]
    lam = prod / (s * s)
    eps_diag = eps_c * lam
    inv_mu_diag = (1.0 / mu_c) / lam
    return eps_diag, inv_mu_diag


def _assemble_surface_mass_on_tris(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    n_dofs: int,
    tri_to_tet: dict[tuple[int, int, int], int],
    target_tris: np.ndarray,
    *,
    port_mode: tuple[PortMode2DFEM, np.ndarray] | None = None,
    weight_scalar: float = 1.0,
    tri_weights: np.ndarray | None = None,
    pol_dir: tuple[float, float, float] | np.ndarray | None = None,
    emit_lumped_rhs: bool = False,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray | None]:
    """Assemble tangential boundary mass `M_s` (and optional modal/lumped RHS `b_s`)."""
    pts = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    wts = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f = ii.ravel()
    jj_f = jj.ravel()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    need_b = port_mode is not None or emit_lumped_rhs
    b_vec = np.zeros(n_dofs, dtype=np.complex128) if need_b else None
    pol_u: np.ndarray | None = None
    if pol_dir is not None:
        pv = np.asarray(pol_dir, dtype=np.float64).ravel()
        pn = float(np.linalg.norm(pv))
        if pn > 1e-18:
            pol_u = pv / pn

    # Fast Rust 3-scalar affine reference-tensor path (ABC / Huray SIBC / lumped & 2D waveports)
    if use_rust and target_tris.shape[0] > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_surface_mass_p2_rs", None)
            rs_wp = getattr(_helm_core, "assemble_waveport_rhs_p2_rs", None)
            if rs_fn is not None and (port_mode is None or rs_wp is not None):
                n_tt = int(target_tris.shape[0])
                owners_rs = np.empty(n_tt, dtype=np.int64)
                for ti in range(n_tt):
                    g0 = int(target_tris[ti, 0])
                    g1 = int(target_tris[ti, 1])
                    g2 = int(target_tris[ti, 2])
                    if g0 > g1:
                        g0, g1 = g1, g0
                    if g1 > g2:
                        g1, g2 = g2, g1
                    if g0 > g1:
                        g0, g1 = g1, g0
                    owners_rs[ti] = tri_to_tet.get((g0, g1, g2), -1)
                verts_c = np.ascontiguousarray(vertices, dtype=np.float64)
                tets_c = np.ascontiguousarray(tets, dtype=np.int64)
                edofs_c = np.ascontiguousarray(elem_dofs, dtype=np.int64)
                esigns_c = np.ascontiguousarray(elem_signs, dtype=np.float64)
                ttris_c = np.ascontiguousarray(target_tris, dtype=np.int64)
                tw_rs = (
                    np.ascontiguousarray(tri_weights, dtype=np.float64)
                    if tri_weights is not None
                    else None
                )
                pol_rs = (
                    [float(pol_u[0]), float(pol_u[1]), float(pol_u[2])]
                    if pol_u is not None
                    else None
                )
                out_rs = rs_fn(
                    verts_c,
                    tets_c,
                    edofs_c,
                    esigns_c,
                    int(n_dofs),
                    ttris_c,
                    owners_rs,
                    float(weight_scalar),
                    tw_rs,
                    pol_rs,
                    bool(emit_lumped_rhs),
                )
                M_rs = sparse.csr_matrix(
                    (
                        out_rs["val_re"] + 1j * out_rs["val_im"],
                        out_rs["indices"],
                        out_rs["indptr"],
                    ),
                    shape=(n_dofs, n_dofs),
                    dtype=np.complex128,
                )
                b_rs: np.ndarray | None = (
                    np.asarray(out_rs["b_re"], dtype=np.complex128)
                    if emit_lumped_rhs
                    else None
                )
                if port_mode is not None and rs_wp is not None:
                    mode, l2g = port_mode
                    out_wp = rs_wp(
                        verts_c,
                        tets_c,
                        edofs_c,
                        esigns_c,
                        int(n_dofs),
                        ttris_c,
                        owners_rs,
                        np.ascontiguousarray(mode.local_verts_2d, dtype=np.float64),
                        np.ascontiguousarray(mode.local_tris, dtype=np.int64),
                        np.ascontiguousarray(l2g, dtype=np.int64),
                        np.ascontiguousarray(mode.tri_vec_dofs, dtype=np.int64),
                        np.ascontiguousarray(mode.tri_edge_signs, dtype=np.float64),
                        np.ascontiguousarray(mode.tri_sca_dofs, dtype=np.int64),
                        np.ascontiguousarray(mode.tri_inv_mu_r.real, dtype=np.float64),
                        np.ascontiguousarray(mode.tri_inv_mu_r.imag, dtype=np.float64),
                        np.ascontiguousarray(mode.e_t_full.real, dtype=np.float64),
                        np.ascontiguousarray(mode.e_t_full.imag, dtype=np.float64),
                        np.ascontiguousarray(mode.e_z_full.real, dtype=np.float64),
                        np.ascontiguousarray(mode.e_z_full.imag, dtype=np.float64),
                        [float(mode.u_hat[0]), float(mode.u_hat[1]), float(mode.u_hat[2])],
                        [float(mode.v_hat[0]), float(mode.v_hat[1]), float(mode.v_hat[2])],
                        float(weight_scalar),
                        tw_rs,
                    )
                    b_wp = np.asarray(out_wp["b_re"], dtype=np.float64) + 1j * np.asarray(
                        out_wp["b_im"], dtype=np.float64
                    )
                    b_rs = b_wp if b_rs is None else (b_rs + b_wp)
                return M_rs, b_rs
        except ImportError:
            pass

    # For uniform lumped port excitation, compute total area for normalization int |e_pol|^2 dS = 1
    total_lp_area = 0.0
    if emit_lumped_rhs:
        for ti in range(target_tris.shape[0]):
            gt = target_tris[ti]
            p0, p1, p2 = vertices[int(gt[0])], vertices[int(gt[1])], vertices[int(gt[2])]
            total_lp_area += 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))

    for ti in range(target_tris.shape[0]):
        gn_tri = target_tris[ti]
        sg = sorted((int(gn_tri[0]), int(gn_tri[1]), int(gn_tri[2])))
        e = tri_to_tet.get((sg[0], sg[1], sg[2]))
        if e is None:
            continue
        nodes = tets[e]
        vs = vertices[nodes]
        gset = {int(gn_tri[0]), int(gn_tri[1]), int(gn_tri[2])}
        f_loc_idx = [loc for loc in range(4) if int(nodes[loc]) in gset]
        if len(f_loc_idx) != 3:
            continue
        p0, p1, p2 = vs[f_loc_idx[0]], vs[f_loc_idx[1]], vs[f_loc_idx[2]]
        nvec = np.cross(p1 - p0, p2 - p0)
        nlen = float(np.linalg.norm(nvec))
        area = 0.5 * nlen
        if area <= 1e-24:
            continue
        nrm = nvec / nlen

        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        grad_l = np.linalg.inv(mat)[1:, :].T

        bary = np.zeros((7, 4), dtype=np.float64)
        bary[:, f_loc_idx[0]] = pts[:, 0]
        bary[:, f_loc_idx[1]] = pts[:, 1]
        bary[:, f_loc_idx[2]] = pts[:, 2]

        phi = np.zeros((20, 7, 3), dtype=np.float64)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            sgn = elem_signs[e, loc]
            phi[loc] = sgn * (bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a])
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            i0, i1 = (a, b) if int(nodes[a]) < int(nodes[b]) else (b, a)
            phi[6 + loc] = bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            trip = sorted((a, b, c), key=lambda k: int(nodes[k]))
            i0, i1, i2 = trip[0], trip[1], trip[2]
            l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            idx1 = 12 + 2 * fl
            phi[idx1] = l0 * (l1 * g2 - l2 * g1)
            phi[idx1 + 1] = l1 * (l2 * g0 - l0 * g2)

        # Project strictly tangential to this triangle
        dot_n = np.einsum("iqc,c->iq", phi, nrm)
        phi_t = phi - dot_n[:, :, np.newaxis] * nrm[np.newaxis, np.newaxis, :]

        tw = float(tri_weights[ti]) if tri_weights is not None else 1.0
        wq = wts * area * float(weight_scalar) * tw
        if pol_u is not None:
            # Directed polarization projection (D2 fix for uniform lumped port)
            pol_t = pol_u - float(np.dot(pol_u, nrm)) * nrm
            pn_t = float(np.linalg.norm(pol_t))
            if pn_t > 1e-12:
                pol_t = pol_t / pn_t
            phi_p = np.einsum("iqc,c->iq", phi_t, pol_t)
            mp_loc = np.einsum("q,iq,jq->ij", wq, phi_p, phi_p, optimize=True)
            if emit_lumped_rhs and b_vec is not None and total_lp_area > 1e-24:
                b_scale = float(np.sqrt(max(float(weight_scalar), 1e-30) / total_lp_area))
                b_vec[elem_dofs[e]] += np.einsum("q,iq->i", wts * area * b_scale, phi_p)
        else:
            mp_loc = np.einsum("q,iqc,jqc->ij", wq, phi_t, phi_t, optimize=True)
            if emit_lumped_rhs and b_vec is not None and total_lp_area > 1e-24:
                # Fallback canonical tangential unit direction when pol_dir not given
                ref_d = (
                    np.array([0.0, 1.0, 0.0])
                    if abs(nrm[1]) < 0.9
                    else np.array([1.0, 0.0, 0.0])
                )
                pol_t = ref_d - float(np.dot(ref_d, nrm)) * nrm
                pol_t = pol_t / max(float(np.linalg.norm(pol_t)), 1e-30)
                phi_p = np.einsum("iqc,c->iq", phi_t, pol_t)
                b_scale = float(np.sqrt(max(float(weight_scalar), 1e-30) / total_lp_area))
                b_vec[elem_dofs[e]] += np.einsum("q,iq->i", wts * area * b_scale, phi_p)

        gdofs = elem_dofs[e]
        rows.append(gdofs[ii_f])
        cols.append(gdofs[jj_f])
        vals.append(mp_loc.ravel().astype(np.complex128))

        if port_mode is not None and b_vec is not None:
            mode, l2g = port_mode
            face_g = np.array(
                [int(nodes[f_loc_idx[0]]), int(nodes[f_loc_idx[1]]), int(nodes[f_loc_idx[2]])],
                dtype=np.int64,
            )
            e_t, g_t = eval_port_mode_on_tet_face(mode, l2g, face_g, pts)
            del e_t
            # Symmetric Robin form uses modal e_t^T g_t = 1; project onto g_t
            b_vec[gdofs] += np.einsum("q,iqc,qc->i", wq, phi_t, g_t, optimize=True)

    if not rows:
        return sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128), b_vec
    M_s = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dofs, n_dofs),
        dtype=np.complex128,
    )
    M_s.sum_duplicates()
    return M_s, b_vec


def _slice_csr_fast(mat: sparse.csr_matrix, keep_dofs: np.ndarray) -> sparse.csr_matrix:
    """Slice principal CSR submatrix using Rust `rayon` kernel when available."""
    if mat.nnz == 0:
        n_k = int(keep_dofs.size)
        return sparse.csr_matrix((n_k, n_k), dtype=mat.dtype)
    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "slice_csr_submatrix_rs", None)
        if fn is not None:
            c_mat = mat.astype(np.complex128, copy=False)
            out = fn(
                np.ascontiguousarray(c_mat.indptr, dtype=np.int64),
                np.ascontiguousarray(c_mat.indices, dtype=np.int64),
                np.ascontiguousarray(c_mat.data.real, dtype=np.float64),
                np.ascontiguousarray(c_mat.data.imag, dtype=np.float64),
                int(c_mat.shape[0]),
                np.ascontiguousarray(keep_dofs, dtype=np.int64),
            )
            n_k = int(out["shape"])
            return sparse.csr_matrix(
                (out["val_re"] + 1j * out["val_im"], out["indices"], out["indptr"]),
                shape=(n_k, n_k),
                dtype=np.complex128,
            )
    except ImportError:
        pass
    return mat[keep_dofs, :][:, keep_dofs].tocsr()


def build_general_3d_fem_from_tagged_mesh(
    mesh: dict[str, Any],
    materials_by_tag: dict[int, MaterialSpec],
    boundaries_by_tag: dict[int, BoundarySpec],
    *,
    name: str = "general_3d_fem",
    mode_freq_hz: float = 10.0e9,
    port_freq_range_hz: tuple[float, float] | None = None,
    default_material: MaterialSpec | None = None,
    use_fast_sparse_port: bool = True,
    enable_affine_pod_ports: bool = False,
    curved_geometry: bool = False,
    order_mode: Literal["2", "mixed", "1"] = "2",
    p2_upgrade_tets: np.ndarray | None = None,
) -> General3DPortSystem:
    """Build a general 3D `p=2` / hybrid `p=1/p=2` / `p=1` Nedelec system from a tagged mesh.

    When `order_mode in ("1", "mixed")` (and not curved/full-tensor), assembles the volume
    matrices directly via Rust `_helm_core.assemble_nedelec_hybrid_p1_p2_tet_aniso_csr`
    WITHOUT assembling dropped far-field `p=2` DOFs!
    """
    if order_mode not in ("1", "mixed", "2"):
        raise ValueError(
            f"Unsupported order_mode {order_mode!r}; expected '1', 'mixed', or '2'."
        )
    from rfauto_helm import _helm_core

    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.ascontiguousarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    n_tets = int(tets.shape[0])

    verts10: np.ndarray | None = None
    tets10: np.ndarray | None = None
    if curved_geometry:
        from rfauto_helm.fem.curved_tet_p2 import (
            assemble_curved_surface_mass_p2,
            build_p2_curved_geometry_nodes,
        )

        if "verts10" in mesh and "tets10" in mesh:
            verts10 = np.ascontiguousarray(mesh["verts10"], dtype=np.float64)
            tets10 = np.ascontiguousarray(mesh["tets10"], dtype=np.int64)
        else:
            verts10, tets10 = build_p2_curved_geometry_nodes(verts, tets)

    def_mat = default_material if default_material is not None else MaterialSpec()
    eps_diag = np.empty((n_tets, 3), dtype=np.complex128)
    imu_diag = np.empty((n_tets, 3), dtype=np.complex128)
    has_full_tensor = False
    if def_mat.eps_tensor is not None or def_mat.mu_inv_tensor is not None:
        has_full_tensor = True
    for _ms in materials_by_tag.values():
        if _ms.eps_tensor is not None or _ms.mu_inv_tensor is not None:
            has_full_tensor = True
            break
    eps_full: np.ndarray | None = (
        np.zeros((n_tets, 3, 3), dtype=np.complex128) if has_full_tensor else None
    )
    imu_full: np.ndarray | None = (
        np.zeros((n_tets, 3, 3), dtype=np.complex128) if has_full_tensor else None
    )
    centroids = verts[tets].mean(axis=1)
    disp_tags: dict[int, Any] = {}
    cfs_pml_tets: list[int] = []
    for _mtag, _mspec in materials_by_tag.items():
        _d_aud = _mspec.active_dispersion_model()
        if _d_aud is not None:
            _f_lo_a = (
                max(float(port_freq_range_hz[0]), 1.0e6)
                if port_freq_range_hz is not None
                else max(float(mode_freq_hz) * 0.5, 1.0e6)
            )
            _f_hi_a = (
                max(float(port_freq_range_hz[1]), _f_lo_a * 10.0)
                if port_freq_range_hz is not None
                else max(float(mode_freq_hz) * 2.0, _f_lo_a * 10.0)
            )
            _res_d = validate_material_passivity_causality(
                _d_aud, np.geomspace(_f_lo_a, _f_hi_a, 16)
            )
            if not _res_d["passed"]:
                raise ValueError(
                    f"Material tag {_mtag} dispersive model failed passivity/causality audit: "
                    f"{_res_d['violations']}"
                )
        if _mspec.roughness_model is not None:
            _r_aud = resolve_roughness_model(_mspec.roughness_model)
            _f_lo_r = max(float(mode_freq_hz) * 0.5, 1.0e6)
            _res_r = validate_material_passivity_causality(
                _r_aud, np.geomspace(_f_lo_r, max(float(mode_freq_hz) * 2.0, _f_lo_r * 10.0), 16)
            )
            if not _res_r["passed"]:
                raise ValueError(
                    f"Material tag {_mtag} roughness model failed passivity/causality audit: "
                    f"{_res_r['violations']}"
                )

    for e in range(n_tets):
        ttag = int(tet_tags[e])
        spec = materials_by_tag.get(ttag, def_mat)
        dmod_e = spec.active_dispersion_model()
        if spec.upml_layers and spec.upml_mode == "cfs_eim":
            # CFS-EIM PML handles both frequency-dependent stretch s(f) and dispersion
            cfs_pml_tets.append(e)
            eps_diag[e] = 0.0
            imu_diag[e] = 0.0
        elif dmod_e is not None:
            disp_tags[ttag] = dmod_e
            # Exclude dispersive mass from baseline static M (added per group with eps_r(f) * lam).
            # Preserve static legacy UPML inverse-mu stretch when upml_layers is also set.
            eps_diag[e] = 0.0
            if spec.upml_layers:
                _, imd = _compute_upml_stretch_diag(centroids[e], spec, freq_hz=None)
                imu_diag[e] = imd
            else:
                imu_diag[e] = 1.0 / complex(float(spec.mu_r), 0.0)
        else:
            ed, imd = _compute_upml_stretch_diag(centroids[e], spec, freq_hz=mode_freq_hz)
            eps_diag[e] = ed
            imu_diag[e] = imd
        if eps_full is not None and imu_full is not None:
            if spec.eps_tensor is not None:
                et = np.asarray(spec.eps_tensor, dtype=np.complex128)
                eps_full[e] = et
                eps_diag[e] = np.diag(et)
            else:
                eps_full[e] = np.diag(eps_diag[e])
            if spec.mu_inv_tensor is not None:
                it = np.asarray(spec.mu_inv_tensor, dtype=np.complex128)
                imu_full[e] = it
                imu_diag[e] = np.diag(it)
            else:
                imu_full[e] = np.diag(imu_diag[e])

    edges, faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_edges_vol = int(edges.shape[0])

    # True on-demand conforming hybrid p=1/p=2 DOF map (skips assembling dropped far-field p=2!)
    use_on_demand_hybrid = (
        order_mode in ("1", "mixed")
        and not curved_geometry
        and eps_full is None
        and hasattr(_helm_core, "assemble_nedelec_hybrid_p1_p2_tet_aniso_csr")
    )
    use_fallback_post_hybrid = (
        order_mode in ("1", "mixed") and not use_on_demand_hybrid
    )
    active_dof_map: np.ndarray | None = None
    kept_vol_gids: np.ndarray | None = None
    n_act_vol = n_dofs
    hybrid_asm_stats: dict[str, int] = {"n_p1_only_tets": 0, "n_p2_or_transition_tets": n_tets}

    if use_on_demand_hybrid:
        keep_vol = np.zeros(n_dofs, dtype=bool)
        keep_vol[:n_edges_vol] = True
        if order_mode == "mixed":
            if p2_upgrade_tets is not None:
                upg_arr = np.asarray(p2_upgrade_tets, dtype=np.int64).ravel()
            else:
                from rfauto_helm.fem.hybrid_p_fem import select_mesh_p2_upgrade_tets

                upg_arr = select_mesh_p2_upgrade_tets(mesh, materials_by_tag, boundaries_by_tag)
            upg_arr = upg_arr[(upg_arr >= 0) & (upg_arr < n_tets)]
            if upg_arr.size > 0:
                hi_upg = elem_dofs[upg_arr, 6:].ravel()
                hi_upg = hi_upg[(hi_upg >= 0) & (hi_upg < n_dofs)]
                keep_vol[hi_upg] = True
            # Keep order-2 DOFs touching waveport/lumped-port triangles for accurate port matching
            port_tri_tags = [
                int(tg)
                for tg, bs in boundaries_by_tag.items()
                if bs.kind in ("waveport", "lumped_port")
            ]
            if port_tri_tags and tris.shape[0] > 0:
                el_lk = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges_vol)}
                fl_lk = {
                    (int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])): i
                    for i in range(faces.shape[0])
                }
                p_tris = tris[np.isin(tri_tags, np.asarray(port_tri_tags, dtype=np.int64))]
                for row in p_tris:
                    v0, v1, v2 = int(row[0]), int(row[1]), int(row[2])
                    for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                        eid = el_lk.get((a, b) if a < b else (b, a))
                        if eid is not None:
                            keep_vol[n_edges_vol + eid] = True
                    fk = tuple(sorted((v0, v1, v2)))
                    fid = fl_lk.get((fk[0], fk[1], fk[2]))
                    if fid is not None:
                        keep_vol[2 * n_edges_vol + 2 * fid] = True
                        keep_vol[2 * n_edges_vol + 2 * fid + 1] = True
        kept_vol_gids = np.flatnonzero(keep_vol).astype(np.int64)
        n_act_vol = int(kept_vol_gids.size)
        active_dof_map = np.full(n_dofs, -1, dtype=np.int64)
        active_dof_map[kept_vol_gids] = np.arange(n_act_vol, dtype=np.int64)

    def _assemble_vol_km(
        ed_c: np.ndarray, im_c: np.ndarray
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        if use_on_demand_hybrid and active_dof_map is not None:
            o_h = _helm_core.assemble_nedelec_hybrid_p1_p2_tet_aniso_csr(
                verts,
                tets,
                np.ascontiguousarray(elem_dofs, dtype=np.int64),
                np.ascontiguousarray(elem_signs, dtype=np.float64),
                np.ascontiguousarray(ed_c.real, dtype=np.float64),
                np.ascontiguousarray(ed_c.imag, dtype=np.float64),
                np.ascontiguousarray(im_c.real, dtype=np.float64),
                np.ascontiguousarray(im_c.imag, dtype=np.float64),
                active_dof_map,
                n_act_vol,
            )
            hybrid_asm_stats["n_p1_only_tets"] = int(o_h["n_p1_only_tets"])
            hybrid_asm_stats["n_p2_or_transition_tets"] = int(o_h["n_p2_or_transition_tets"])
            return (
                sparse.csr_matrix(
                    (o_h["k_re"] + 1j * o_h["k_im"], o_h["indices"], o_h["indptr"]),
                    shape=(n_act_vol, n_act_vol),
                ),
                sparse.csr_matrix(
                    (o_h["m_re"] + 1j * o_h["m_im"], o_h["indices"], o_h["indptr"]),
                    shape=(n_act_vol, n_act_vol),
                ),
            )
        if eps_full is not None and imu_full is not None:
            from rfauto_helm.fem.curved_tet_p2 import (
                assemble_curved_p2_nedelec_full_tensor_csr,
            )
            from rfauto_helm.fem.nedelec_p2_ref import assemble_nedelec_p2_full_tensor_csr

            if curved_geometry and verts10 is not None and tets10 is not None:
                kc_f, mc_f, _cc_f, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
                    verts10,
                    tets10,
                    eps_tensor=eps_full,
                    inv_mu_tensor=imu_full,
                    strict_positive_det=True,
                    use_rust=True,
                )
                return kc_f, mc_f
            k_f, m_f, _c_f, _ = assemble_nedelec_p2_full_tensor_csr(
                verts,
                tets,
                eps_tensor=eps_full,
                inv_mu_tensor=imu_full,
                use_rust=True,
            )
            return k_f, m_f
        if curved_geometry and verts10 is not None and tets10 is not None:
            o_c = _helm_core.assemble_curved_nedelec_p2_csr(
                verts10,
                tets10,
                np.ascontiguousarray(elem_dofs, dtype=np.int64),
                np.ascontiguousarray(elem_signs, dtype=np.float64),
                n_dofs,
                np.ascontiguousarray(ed_c.real, dtype=np.float64),
                np.ascontiguousarray(ed_c.imag, dtype=np.float64),
                np.ascontiguousarray(im_c.real, dtype=np.float64),
                np.ascontiguousarray(im_c.imag, dtype=np.float64),
                True,
            )
        else:
            o_c = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
                verts,
                tets,
                np.ascontiguousarray(elem_dofs, dtype=np.int64),
                np.ascontiguousarray(elem_signs, dtype=np.float64),
                n_dofs,
                np.ascontiguousarray(ed_c.real, dtype=np.float64),
                np.ascontiguousarray(ed_c.imag, dtype=np.float64),
                np.ascontiguousarray(im_c.real, dtype=np.float64),
                np.ascontiguousarray(im_c.imag, dtype=np.float64),
            )
        return (
            sparse.csr_matrix(
                (o_c["k_re"] + 1j * o_c["k_im"], o_c["indices"], o_c["indptr"]),
                shape=(n_dofs, n_dofs),
            ),
            sparse.csr_matrix(
                (o_c["m_re"] + 1j * o_c["m_im"], o_c["indices"], o_c["indptr"]),
                shape=(n_dofs, n_dofs),
            ),
        )

    K, M = _assemble_vol_km(eps_diag, imu_diag)
    eps_diag_static = eps_diag.copy()
    imu_diag_static = imu_diag.copy()

    # Assemble causal dispersive dielectric groups (B2 fix: Djordjevic-Sarkar / Debye in 3D!)
    disp_mats_full: list[tuple[Any, sparse.csr_matrix]] = []
    for dtag, dmodel in sorted(disp_tags.items()):
        spec_d = materials_by_tag.get(dtag, def_mat)
        e_d = np.zeros((n_tets, 3), dtype=np.complex128)
        d_indices = np.flatnonzero(tet_tags == dtag)
        if spec_d.upml_layers and spec_d.upml_mode != "cfs_eim":
            unit_pml_spec = MaterialSpec(
                eps_r=1.0,
                tan_delta=0.0,
                mu_r=1.0,
                upml_layers=spec_d.upml_layers,
                upml_alpha=spec_d.upml_alpha,
                upml_mode="legacy",
            )
            for e_id in d_indices:
                lam_e, _ = _compute_upml_stretch_diag(
                    centroids[int(e_id)], unit_pml_spec, freq_hz=None
                )
                e_d[int(e_id)] = lam_e
        else:
            e_d[d_indices] = 1.0 + 0.0j
        z_d = np.zeros_like(e_d)
        _, M_d = _assemble_vol_km(e_d, z_d)
        disp_mats_full.append((dmodel, M_d))

    # Assemble EIM-CFS-PML affine components (B1 fix: low-frequency CFS-PML reflection < -45 dB!)
    pml_eim_full: list[tuple[Callable[[float], complex], sparse.csr_matrix]] = []
    if cfs_pml_tets:
        pml_idx = np.asarray(cfs_pml_tets, dtype=np.int64)
        f_lo_p = port_freq_range_hz[0] if port_freq_range_hz else 0.5 * mode_freq_hz
        f_hi_p = port_freq_range_hz[1] if port_freq_range_hz else 1.5 * mode_freq_hz
        f_grid_p = np.linspace(f_lo_p, f_hi_p, 13, dtype=np.float64)

        def _eval_pml_tensors(f_hz: float) -> np.ndarray:
            arr = np.empty((pml_idx.size, 6), dtype=np.complex128)
            for loc_i, e_id in enumerate(pml_idx):
                spec_p = materials_by_tag.get(int(tet_tags[e_id]), def_mat)
                ed_p, imd_p = _compute_upml_stretch_diag(centroids[e_id], spec_p, freq_hz=f_hz)
                arr[loc_i, :3] = imd_p
                arr[loc_i, 3:] = ed_p
            return arr.ravel()

        eim_pml = build_eim_affine_decomposition(_eval_pml_tensors, f_grid_p, tol=1e-4, max_terms=5)
        for q_i in range(eim_pml.n_terms):
            mode_q = eim_pml.basis[q_i].reshape(pml_idx.size, 6)
            ed_q = np.zeros((n_tets, 3), dtype=np.complex128)
            imd_q = np.zeros((n_tets, 3), dtype=np.complex128)
            imd_q[pml_idx] = mode_q[:, :3]
            ed_q[pml_idx] = mode_q[:, 3:]
            K_q, M_q = _assemble_vol_km(ed_q, imd_q)
            def _make_k_coeff(_e: Any = eim_pml, _q: int = q_i) -> Any:
                def _kc(f: float) -> complex:
                    return complex(_e.coeffs(f)[_q])

                return _kc

            def _make_m_coeff(_e: Any = eim_pml, _q: int = q_i) -> Any:
                def _mc(f: float) -> complex:
                    return -((2.0 * np.pi * float(f) / C0_M_PER_S) ** 2) * complex(
                        _e.coeffs(f)[_q]
                    )

                return _mc

            pml_eim_full.append((_make_k_coeff(), K_q))
            pml_eim_full.append((_make_m_coeff(), M_q))
        # Keep representative eps_diag at mode_freq_hz for downstream port/ABC material queries
        for e_id in pml_idx:
            spec_p = materials_by_tag.get(int(tet_tags[e_id]), def_mat)
            ed_p, imd_p = _compute_upml_stretch_diag(centroids[e_id], spec_p, freq_hz=mode_freq_hz)
            eps_diag[e_id] = ed_p
            imu_diag[e_id] = imd_p
    for dtag, _dmodel in disp_tags.items():
        spec_d = materials_by_tag.get(dtag, def_mat)
        for e_id in np.flatnonzero(tet_tags == dtag):
            ed_ref, _ = _compute_upml_stretch_diag(
                centroids[int(e_id)], spec_d, freq_hz=mode_freq_hz
            )
            eps_diag[int(e_id)] = ed_ref

    # Map every boundary triangle triple -> owning tet index (Rust accelerated when available)
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    lookup_fn = getattr(_helm_core, "lookup_tri_owners_rs", None)
    if lookup_fn is not None and tris.shape[0] > 0:
        owners = np.asarray(
            lookup_fn(tets, np.ascontiguousarray(tris, dtype=np.int64)), dtype=np.int64
        )
        for ti in range(tris.shape[0]):
            if owners[ti] >= 0:
                sf = sorted((int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])))
                tri_to_tet[(sf[0], sf[1], sf[2])] = int(owners[ti])
    else:
        for e in range(n_tets):
            nd = tets[e]
            for a, b, c in LOCAL_FACES:
                sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
                tri_to_tet[(sf[0], sf[1], sf[2])] = e

    # Collect PEC edges, vertices & faces from all "pec" surface tags
    n_edges = int(edges.shape[0])
    edge_lookup = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}
    face_lookup = {
        (int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])): i for i in range(faces.shape[0])
    }
    on_pec = np.zeros(n_dofs, dtype=bool)
    pec_edge_set: set[tuple[int, int]] = set()
    pec_vert_mask = np.zeros(verts.shape[0], dtype=bool)

    for tag, bspec in boundaries_by_tag.items():
        if bspec.kind != "pec":
            continue
        t_sel = tris[tri_tags == tag]
        for row in t_sel:
            v0, v1, v2 = int(row[0]), int(row[1]), int(row[2])
            pec_vert_mask[[v0, v1, v2]] = True
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                key = (a, b) if a < b else (b, a)
                pec_edge_set.add(key)
                eid = edge_lookup.get(key)
                if eid is not None:
                    on_pec[eid] = True
                    on_pec[n_edges + eid] = True
            fkey = tuple(sorted((v0, v1, v2)))
            fid = face_lookup.get((fkey[0], fkey[1], fkey[2]))
            if fid is not None:
                on_pec[2 * n_edges + 2 * fid] = True
                on_pec[2 * n_edges + 2 * fid + 1] = True

    # Also include edges/vertices of SIBC boundaries in 2D port conductor masks (B2 fix!)
    port_cond_edge_set = set(pec_edge_set)
    port_cond_vert_mask = pec_vert_mask.copy()
    has_abc_bc = any(bs.kind in ("abc", "febi") for bs in boundaries_by_tag.values())
    for tag, bspec in boundaries_by_tag.items():
        if bspec.kind != "sibc":
            continue
        t_sel = tris[tri_tags == tag]
        for row in t_sel:
            v0, v1, v2 = int(row[0]), int(row[1]), int(row[2])
            port_cond_vert_mask[[v0, v1, v2]] = True
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                port_cond_edge_set.add((a, b) if a < b else (b, a))

    # Assemble ports, ABC, FE-BI, and multi-metal SIBC
    M_ports = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
    M_abc = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
    M_febi_surf = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
    febi_tris_parts: list[np.ndarray] = []
    febi_params: tuple[float, float, int] = (1e-5, 0.8, 24)
    M_sibc = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
    sibc_groups_raw: dict[tuple[object, ...], tuple[Any, sparse.csr_matrix]] = {}
    rlc_groups_raw: list[tuple[float, float, float, sparse.csr_matrix]] = []
    rlc_series_raw: list[tuple[float, float, float, float, sparse.csr_matrix]] = []
    admittance_raw: list[tuple[Callable[[float], complex], float, sparse.csr_matrix]] = []
    port_mode_reports_list: list[PortModeReport] = []
    sibc_sigma = 5.8e7

    port_entries: list[
        tuple[
            int,
            int,
            np.ndarray,
            complex,
            complex,
            float,
            PortDispersionSpec,
            bool,
            float,
            bool,
            tuple[list[float], np.ndarray] | None,
        ]
    ] = []
    disp_cache: dict[tuple[Any, ...], tuple[float, list[PortDispersionSpec]]] = {}
    for tag, bspec in sorted(boundaries_by_tag.items()):
        t_sel = tris[tri_tags == tag]
        if t_sel.shape[0] == 0:
            continue
        if bspec.kind == "waveport":
            tri_eps = np.empty(t_sel.shape[0], dtype=np.complex128)
            tri_imu = np.empty(t_sel.shape[0], dtype=np.complex128)
            tri_eps_d = np.empty((t_sel.shape[0], 3), dtype=np.complex128)
            tri_imu_d = np.empty((t_sel.shape[0], 3), dtype=np.complex128)
            for ti in range(t_sel.shape[0]):
                sg = sorted((int(t_sel[ti, 0]), int(t_sel[ti, 1]), int(t_sel[ti, 2])))
                e_own = tri_to_tet.get((sg[0], sg[1], sg[2]))
                if e_own is not None:
                    tri_eps[ti] = eps_diag[e_own, 0]
                    tri_imu[ti] = imu_diag[e_own, 0]
                    tri_eps_d[ti] = eps_diag[e_own]
                    tri_imu_d[ti] = imu_diag[e_own]
                else:
                    tri_eps[ti] = 1.0
                    tri_imu[ti] = 1.0
                    tri_eps_d[ti] = 1.0
                    tri_imu_d[ti] = 1.0
            coax_meta = (
                mesh.get("coax_analytic_port")
                if curved_geometry and verts10 is not None and tets10 is not None
                else None
            )
            n_m = max(1, int(bspec.n_modes))
            asm_p = _build_port_2d_assembly(
                verts,
                t_sel,
                tri_eps_r=tri_eps,
                tri_inv_mu_r=tri_imu,
                tri_eps_diag=tri_eps_d,
                tri_inv_mu_diag=tri_imu_d,
                pec_vertex_mask_global=port_cond_vert_mask,
                pec_edge_set_global=port_cond_edge_set,
                outer_rim_bc="abc" if has_abc_bc else "pmc",
                verts10=verts10 if curved_geometry else None,
                tets10=tets10 if curved_geometry else None,
            )
            if isinstance(coax_meta, Mapping) and n_m == 1 and asm_p.uv6 is not None:
                from rfauto_helm.fem.waveport_2d_fem import map_curved_port_rhs_to_global

                r_in_c = float(coax_meta["r_inner_m"])
                r_out_c = float(coax_meta["r_outer_m"])
                eps_c = complex(tri_eps[0]) if t_sel.shape[0] > 0 else complex(
                    float(coax_meta.get("eps_r", 1.0)), 0.0
                )
                modes_c, _ = _solve_port_at_freq(
                    asm_p,
                    mode_freq_hz,
                    n_modes=1,
                    align_dir=bspec.port_axis_dir,
                    integration_line=bspec.integration_line,
                    polarity_hint=bspec.polarity_hint,
                    use_fast_sparse=use_fast_sparse_port,
                    sigma_eps_hint=float(np.real(eps_c)),
                )
                mode_c = modes_c[0][0]
                bp_tem = map_curved_port_rhs_to_global(
                    asm_p, mode_c, edge_lookup, face_lookup, n_edges, n_dofs
                )
                z_modal_tem = float(
                    ETA0_OHM
                    / (2.0 * np.pi * float(np.sqrt(max(float(eps_c.real), 1.0e-12))))
                    * float(np.log(r_out_c / r_in_c))
                )
                z_ref_tem = (
                    float(bspec.z_ref_ohm) if bspec.z_ref_ohm is not None else z_modal_tem
                )
                renorm_tem = bool(
                    bspec.z_ref_ohm is not None
                    and abs(z_ref_tem - z_modal_tem) > 1.0e-9 * max(z_modal_tem, 1.0)
                )
                k0_ref = 2.0 * np.pi * float(mode_freq_hz) / C0_M_PER_S
                beta_tem = complex(k0_ref * np.sqrt(eps_c))
                dspec_tem = PortDispersionSpec(
                    kind="waveguide",
                    eps_asym=eps_c,
                    kc_sq=0.0 + 0.0j,
                    z0_sample_ohm=(z_modal_tem,),
                )
                pidx = bspec.port_index if bspec.port_index is not None else len(port_entries)
                zinfo_c = compute_port_modal_impedance(asm_p, mode_c)
                port_mode_reports_list.append(
                    PortModeReport(
                        port_name=f"P{pidx + 1}",
                        tag=int(tag),
                        mode_type=zinfo_c.mode_type,
                        eps_eff=complex(eps_c),
                        z_pi_ohm=zinfo_c.z_pi_ohm,
                        z_pv_ohm=zinfo_c.z_pv_ohm,
                        z_vi_ohm=zinfo_c.z_vi_ohm,
                        z0_selected_ohm=float(z_ref_tem),
                        z0_mode=str(bspec.z0_mode),
                        z0_discrepancy_pct=(
                            None
                            if zinfo_c.z_consistency_rel is None
                            else float(100.0 * zinfo_c.z_consistency_rel)
                        ),
                        polarity_source=mode_c.polarity_source,
                        v_integration_line=mode_c.v_integration_line,
                        n_conductor_islands=int(zinfo_c.n_conductor_islands),
                        warning=zinfo_c.warning,
                    )
                )
                port_entries.append(
                    (
                        pidx,
                        0,
                        bp_tem,
                        beta_tem,
                        eps_c,
                        z_ref_tem,
                        dspec_tem,
                        False,
                        float(bspec.deembed_length_m),
                        renorm_tem,
                        ([float(mode_freq_hz)], bp_tem[:, np.newaxis]),
                    )
                )
                continue
            fp_key = (
                port_cross_section_fingerprint(asm_p),
                n_m,
                bspec.z0_mode,
                bspec.integration_line,
                bspec.polarity_hint,
            )
            cached = disp_cache.get(fp_key)
            sig_hint = cached[0] if cached is not None else None
            modes, _ = _solve_port_at_freq(
                asm_p,
                mode_freq_hz,
                n_modes=n_m,
                align_dir=bspec.port_axis_dir,
                integration_line=bspec.integration_line,
                polarity_hint=bspec.polarity_hint,
                use_fast_sparse=use_fast_sparse_port,
                sigma_eps_hint=sig_hint,
            )
            if cached is not None:
                disp_specs = cached[1]
                if (
                    enable_affine_pod_ports
                    and disp_specs
                    and disp_specs[0].kind != "waveguide"
                    and len(disp_specs[0].sample_freqs_hz) >= 3
                ):
                    s_freqs_p = list(disp_specs[0].sample_freqs_hz)
                    sig_hint_p = float(np.real(modes[0][0].eps_eff))
                    s_modes_p = []
                    for sf_hz in s_freqs_p:
                        if abs(sf_hz - float(mode_freq_hz)) <= 1e-3 * max(
                            s_freqs_p[-1] - s_freqs_p[0], 1.0
                        ):
                            ms_f = modes
                        else:
                            ms_f, _ = _solve_port_at_freq(
                                asm_p,
                                sf_hz,
                                n_modes=n_m,
                                align_dir=bspec.port_axis_dir,
                                integration_line=bspec.integration_line,
                                polarity_hint=bspec.polarity_hint,
                                use_fast_sparse=use_fast_sparse_port,
                                sigma_eps_hint=sig_hint_p,
                            )
                            ms_f = track_modes_by_mac(asm_p, modes, ms_f)
                        s_modes_p.append(ms_f)
                else:
                    s_freqs_p = [float(mode_freq_hz)]
                    s_modes_p = [modes]
            elif enable_affine_pod_ports:
                disp_specs, s_freqs_p, s_modes_p = _fit_port_dispersion_and_modes(
                    asm_p,
                    modes,
                    mode_freq_hz,
                    bspec.port_axis_dir,
                    port_freq_range_hz,
                    use_fast_sparse=use_fast_sparse_port,
                    z0_mode=bspec.z0_mode,
                    integration_line=bspec.integration_line,
                    polarity_hint=bspec.polarity_hint,
                )
                disp_cache[fp_key] = (float(np.real(modes[0][0].eps_eff)), disp_specs)
            else:
                disp_specs = _fit_port_dispersion_from_assembly(
                    asm_p,
                    modes,
                    mode_freq_hz,
                    bspec.port_axis_dir,
                    port_freq_range_hz,
                    use_fast_sparse=use_fast_sparse_port,
                    z0_mode=bspec.z0_mode,
                    integration_line=bspec.integration_line,
                    polarity_hint=bspec.polarity_hint,
                )
                s_freqs_p = [float(mode_freq_hz)]
                s_modes_p = [modes]
                disp_cache[fp_key] = (float(np.real(modes[0][0].eps_eff)), disp_specs)
            pidx = bspec.port_index if bspec.port_index is not None else len(port_entries)
            # Renormalize when z_ref_ohm was explicitly requested and modal/TE Z0 is defined
            has_modal_z0 = any(
                len(ds.z0_sample_ohm) > 0 or ds.kind == "waveguide" for ds in disp_specs
            )
            renorm_p = bspec.z_ref_ohm is not None and has_modal_z0
            all_modal_samples = [
                float(z)
                for ds in disp_specs
                for z in ds.z0_sample_ohm
                if np.isfinite(z) and float(z) > 0.0
            ]
            fallback_modal_z0 = float(np.median(all_modal_samples)) if all_modal_samples else None
            for mi, ((mode, l2g), dspec) in enumerate(zip(modes, disp_specs, strict=True)):
                if bspec.z_ref_ohm is not None:
                    z_ref_p = float(bspec.z_ref_ohm)
                else:
                    mode_samples = [
                        float(z)
                        for z in dspec.z0_sample_ohm
                        if np.isfinite(z) and float(z) > 0.0
                    ]
                    if mode_samples:
                        z_ref_p = float(np.median(mode_samples))
                    elif fallback_modal_z0 is not None:
                        z_ref_p = fallback_modal_z0
                    elif dspec.kind == "waveguide":
                        omega_m = 2.0 * np.pi * float(mode_freq_hz)
                        beta_m = dspec.eval_beta(float(mode_freq_hz))
                        if float(np.real(beta_m)) > 1.0e-6:
                            z_ref_p = float(
                                omega_m * (4.0e-7 * np.pi) / float(np.real(beta_m))
                            )
                        else:
                            z_ref_p = 50.0
                    else:
                        z_ref_p = 50.0
                bp: np.ndarray | None
                if curved_geometry and asm_p.uv6 is not None:
                    from rfauto_helm.fem.waveport_2d_fem import map_curved_port_rhs_to_global

                    bp = map_curved_port_rhs_to_global(
                        asm_p, mode, edge_lookup, face_lookup, n_edges, n_dofs
                    )
                else:
                    _, bp = _assemble_surface_mass_on_tris(
                        verts,
                        tets,
                        elem_dofs,
                        elem_signs,
                        n_dofs,
                        tri_to_tet,
                        t_sel,
                        port_mode=(mode, l2g),
                    )
                assert bp is not None
                if enable_affine_pod_ports and len(s_modes_p) >= 3:
                    b_cols = []
                    for sm_f in s_modes_p:
                        _, bp_f = _assemble_surface_mass_on_tris(
                            verts,
                            tets,
                            elem_dofs,
                            elem_signs,
                            n_dofs,
                            tri_to_tet,
                            t_sel,
                            port_mode=sm_f[mi],
                        )
                        assert bp_f is not None
                        b_cols.append(bp_f)
                    pod_sample_p: tuple[list[float], np.ndarray] = (
                        s_freqs_p,
                        np.column_stack(b_cols),
                    )
                else:
                    pod_sample_p = ([float(mode_freq_hz)], bp[:, np.newaxis])
                zinfo_rep = compute_port_modal_impedance(asm_p, mode)
                port_mode_reports_list.append(
                    PortModeReport(
                        port_name=f"P{pidx + 1}" if n_m == 1 else f"P{pidx + 1}:m{mi + 1}",
                        tag=int(tag),
                        mode_type=zinfo_rep.mode_type,
                        eps_eff=complex(mode.eps_eff),
                        z_pi_ohm=zinfo_rep.z_pi_ohm,
                        z_pv_ohm=zinfo_rep.z_pv_ohm,
                        z_vi_ohm=zinfo_rep.z_vi_ohm,
                        z0_selected_ohm=float(z_ref_p),
                        z0_mode=str(bspec.z0_mode),
                        z0_discrepancy_pct=(
                            None
                            if zinfo_rep.z_consistency_rel is None
                            else float(100.0 * zinfo_rep.z_consistency_rel)
                        ),
                        polarity_source=mode.polarity_source,
                        v_integration_line=mode.v_integration_line,
                        n_conductor_islands=int(zinfo_rep.n_conductor_islands),
                        warning=zinfo_rep.warning,
                    )
                )
                port_entries.append(
                    (
                        pidx,
                        mi,
                        bp,
                        mode.beta,
                        mode.eps_eff,
                        z_ref_p,
                        dspec,
                        False,
                        float(bspec.deembed_length_m),
                        renorm_p,
                        pod_sample_p,
                    )
                )
        elif bspec.kind == "abc":
            # Dielectric-consistent local refractive-index ABC weight sqrt(Re(eps_r)) (B1 fix!)
            abc_w = np.empty(t_sel.shape[0], dtype=np.float64)
            for ti in range(t_sel.shape[0]):
                sg = sorted((int(t_sel[ti, 0]), int(t_sel[ti, 1]), int(t_sel[ti, 2])))
                e_own = tri_to_tet.get((sg[0], sg[1], sg[2]))
                if e_own is not None:
                    er_loc = max(float(np.real(eps_diag[e_own, 0])), 1.0)
                    mr_loc = max(float(np.real(1.0 / max(abs(imu_diag[e_own, 0]), 1e-12))), 1.0)
                    abc_w[ti] = float(np.sqrt(er_loc / mr_loc))
                else:
                    abc_w[ti] = 1.0
            if curved_geometry and verts10 is not None and tets10 is not None:
                Ma, _, _ = assemble_curved_surface_mass_p2(
                    verts10, tets10, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel,
                    tri_weights=abc_w,
                )
            else:
                Ma, _ = _assemble_surface_mass_on_tris(
                    verts, tets, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel,
                    tri_weights=abc_w,
                )
            M_abc = (M_abc + Ma).tocsr()
        elif bspec.kind == "febi":
            febi_tris_parts.append(t_sel)
            febi_params = (
                float(bspec.febi_tol),
                float(bspec.febi_eta),
                int(bspec.febi_leaf_size),
            )
            if curved_geometry and verts10 is not None and tets10 is not None:
                Mf, _, _ = assemble_curved_surface_mass_p2(
                    verts10, tets10, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel
                )
            else:
                Mf, _ = _assemble_surface_mass_on_tris(
                    verts, tets, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel
                )
            M_febi_surf = (M_febi_surf + Mf).tocsr()
        elif bspec.kind == "sibc":
            if bspec.roughness_model is not None:
                cond: Any = resolve_roughness_model(bspec.roughness_model)
            elif (
                bspec.huray_radius_m > 0.0
                or bspec.thickness_m is not None
                or bspec.double_sided
            ):
                cond = CausalHurayConductor(
                    sigma_s_per_m=float(bspec.sigma_s_per_m),
                    thickness_m=bspec.thickness_m,
                    huray_radius_m=float(bspec.huray_radius_m),
                    huray_n_spheres=float(bspec.huray_n_spheres),
                    huray_tile_area_m2=float(bspec.huray_tile_area_m2),
                    double_sided=bool(bspec.double_sided),
                )
            else:
                mat_rmod: Any = None
                for ti in range(t_sel.shape[0]):
                    sg = sorted((int(t_sel[ti, 0]), int(t_sel[ti, 1]), int(t_sel[ti, 2])))
                    e_own = tri_to_tet.get((sg[0], sg[1], sg[2]))
                    if e_own is not None:
                        spec_s = materials_by_tag.get(int(tet_tags[e_own]), def_mat)
                        if spec_s.roughness_model is not None:
                            mat_rmod = resolve_roughness_model(spec_s.roughness_model)
                            break
                if mat_rmod is not None:
                    cond = mat_rmod
                else:
                    cond = CausalHurayConductor(
                        sigma_s_per_m=float(bspec.sigma_s_per_m),
                        thickness_m=bspec.thickness_m,
                        huray_radius_m=float(bspec.huray_radius_m),
                        huray_n_spheres=float(bspec.huray_n_spheres),
                        huray_tile_area_m2=float(bspec.huray_tile_area_m2),
                        double_sided=bool(bspec.double_sided),
                    )
            if curved_geometry and verts10 is not None and tets10 is not None:
                Ms, _, _ = assemble_curved_surface_mass_p2(
                    verts10, tets10, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel
                )
            else:
                Ms, _ = _assemble_surface_mass_on_tris(
                    verts, tets, elem_dofs, elem_signs, n_dofs, tri_to_tet, t_sel
                )
            sig_key = cond.signature()
            if sig_key not in sibc_groups_raw:
                _f_lo_s = max(float(mode_freq_hz) * 0.5, 1.0e6)
                _res_s = validate_material_passivity_causality(
                    cond, np.geomspace(_f_lo_s, max(float(mode_freq_hz) * 2.0, _f_lo_s * 10.0), 16)
                )
                if not _res_s["passed"]:
                    raise ValueError(
                        f"SIBC boundary tag {tag} failed passivity/causality audit: "
                        f"{_res_s['violations']}"
                    )
            if sig_key in sibc_groups_raw:
                prev_c, prev_m = sibc_groups_raw[sig_key]
                sibc_groups_raw[sig_key] = (prev_c, (prev_m + Ms).tocsr())
            else:
                sibc_groups_raw[sig_key] = (cond, Ms)
            M_sibc = (M_sibc + Ms).tocsr()
            sibc_sigma = float(bspec.sigma_s_per_m)
        elif bspec.kind == "lumped_port":
            z_ref = 50.0 if bspec.z_ref_ohm is None else float(bspec.z_ref_ohm)
            if bspec.lumped_width_m is not None and bspec.lumped_height_m is not None:
                lp_h = float(bspec.lumped_height_m)
                lp_w = float(bspec.lumped_width_m)
            elif bspec.lumped_width_m is None and bspec.lumped_height_m is None:
                lp_h, lp_w = _infer_lumped_hw(verts, t_sel, bspec.port_axis_dir)
            else:
                inf_h, inf_w = _infer_lumped_hw(verts, t_sel, bspec.port_axis_dir)
                lp_h = float(bspec.lumped_height_m) if bspec.lumped_height_m is not None else inf_h
                lp_w = float(bspec.lumped_width_m) if bspec.lumped_width_m is not None else inf_w
            wt = (ETA0_OHM / z_ref) * (lp_h / max(lp_w, 1e-12))
            if curved_geometry and verts10 is not None and tets10 is not None:
                Mp, bp_lp, _ = assemble_curved_surface_mass_p2(
                    verts10,
                    tets10,
                    elem_dofs,
                    elem_signs,
                    n_dofs,
                    tri_to_tet,
                    t_sel,
                    weight_scalar=wt,
                    pol_dir=bspec.port_axis_dir,
                    emit_lumped_rhs=True,
                )
            else:
                Mp, bp_lp = _assemble_surface_mass_on_tris(
                    verts,
                    tets,
                    elem_dofs,
                    elem_signs,
                    n_dofs,
                    tri_to_tet,
                    t_sel,
                    weight_scalar=wt,
                    pol_dir=bspec.port_axis_dir,
                    emit_lumped_rhs=True,
                )
            M_ports = (M_ports + Mp).tocsr()
            assert bp_lp is not None
            pidx = bspec.port_index if bspec.port_index is not None else len(port_entries)
            k0_ref = 2.0 * np.pi * float(mode_freq_hz) / C0_M_PER_S
            dspec_lp = PortDispersionSpec(kind="waveguide", eps_asym=1.0, kc_sq=0.0)
            port_mode_reports_list.append(
                PortModeReport(
                    port_name=f"LP{pidx + 1}",
                    tag=int(tag),
                    mode_type="lumped_port",
                    eps_eff=1.0 + 0.0j,
                    z_pi_ohm=None,
                    z_pv_ohm=None,
                    z_vi_ohm=None,
                    z0_selected_ohm=float(z_ref),
                    z0_mode=str(bspec.z0_mode),
                    z0_discrepancy_pct=None,
                    polarity_source="port_axis_dir" if bspec.port_axis_dir is not None else "patch",
                    v_integration_line=None,
                    n_conductor_islands=0,
                    warning=None,
                )
            )
            port_entries.append(
                (
                    pidx,
                    0,
                    bp_lp,
                    complex(k0_ref),
                    1.0 + 0.0j,
                    z_ref,
                    dspec_lp,
                    True,
                    float(bspec.deembed_length_m),
                    False,
                    None,
                )
            )
        elif bspec.kind == "lumped_rlc":
            if bspec.lumped_width_m is not None and bspec.lumped_height_m is not None:
                rlc_h = float(bspec.lumped_height_m)
                rlc_w = float(bspec.lumped_width_m)
            elif bspec.lumped_width_m is None and bspec.lumped_height_m is None:
                rlc_h, rlc_w = _infer_lumped_hw(verts, t_sel, bspec.port_axis_dir)
            else:
                inf_h, inf_w = _infer_lumped_hw(verts, t_sel, bspec.port_axis_dir)
                rlc_h = float(bspec.lumped_height_m) if bspec.lumped_height_m is not None else inf_h
                rlc_w = float(bspec.lumped_width_m) if bspec.lumped_width_m is not None else inf_w
            hw_ratio = rlc_h / max(rlc_w, 1e-12)

            if bspec.admittance_fn is not None:
                if curved_geometry and verts10 is not None and tets10 is not None:
                    M_y, _, _ = assemble_curved_surface_mass_p2(
                        verts10,
                        tets10,
                        elem_dofs,
                        elem_signs,
                        n_dofs,
                        tri_to_tet,
                        t_sel,
                        weight_scalar=1.0,
                        pol_dir=bspec.port_axis_dir,
                        emit_lumped_rhs=False,
                    )
                else:
                    M_y, _ = _assemble_surface_mass_on_tris(
                        verts,
                        tets,
                        elem_dofs,
                        elem_signs,
                        n_dofs,
                        tri_to_tet,
                        t_sel,
                        weight_scalar=1.0,
                        pol_dir=bspec.port_axis_dir,
                        emit_lumped_rhs=False,
                    )
                if M_y.nnz > 0:
                    admittance_raw.append((bspec.admittance_fn, hw_ratio, M_y))
            elif bspec.rlc_topology == "series":
                r_s = float(bspec.r_ohm) if bspec.r_ohm is not None else 0.0
                l_s = float(bspec.l_h) if bspec.l_h is not None else 0.0
                c_s = float(bspec.c_f) if bspec.c_f is not None else 0.0
                if r_s > 0.0 or l_s > 0.0 or c_s > 0.0:
                    if curved_geometry and verts10 is not None and tets10 is not None:
                        M_rs, _, _ = assemble_curved_surface_mass_p2(
                            verts10,
                            tets10,
                            elem_dofs,
                            elem_signs,
                            n_dofs,
                            tri_to_tet,
                            t_sel,
                            weight_scalar=1.0,
                            pol_dir=bspec.port_axis_dir,
                            emit_lumped_rhs=False,
                        )
                    else:
                        M_rs, _ = _assemble_surface_mass_on_tris(
                            verts,
                            tets,
                            elem_dofs,
                            elem_signs,
                            n_dofs,
                            tri_to_tet,
                            t_sel,
                            weight_scalar=1.0,
                            pol_dir=bspec.port_axis_dir,
                            emit_lumped_rhs=False,
                        )
                    if M_rs.nnz > 0:
                        rlc_series_raw.append((r_s, l_s, c_s, hw_ratio, M_rs))
            else:
                inv_r = (
                    1.0 / float(bspec.r_ohm)
                    if bspec.r_ohm is not None and float(bspec.r_ohm) > 0.0
                    else 0.0
                )
                inv_l = (
                    1.0 / float(bspec.l_h)
                    if bspec.l_h is not None and float(bspec.l_h) > 0.0
                    else 0.0
                )
                c_f = (
                    float(bspec.c_f)
                    if bspec.c_f is not None and float(bspec.c_f) > 0.0
                    else 0.0
                )
                if inv_r > 0.0 or inv_l > 0.0 or c_f > 0.0:
                    if curved_geometry and verts10 is not None and tets10 is not None:
                        M_rlc, _, _ = assemble_curved_surface_mass_p2(
                            verts10,
                            tets10,
                            elem_dofs,
                            elem_signs,
                            n_dofs,
                            tri_to_tet,
                            t_sel,
                            weight_scalar=hw_ratio,
                            pol_dir=bspec.port_axis_dir,
                            emit_lumped_rhs=False,
                        )
                    else:
                        M_rlc, _ = _assemble_surface_mass_on_tris(
                            verts,
                            tets,
                            elem_dofs,
                            elem_signs,
                            n_dofs,
                            tri_to_tet,
                            t_sel,
                            weight_scalar=hw_ratio,
                            pol_dir=bspec.port_axis_dir,
                            emit_lumped_rhs=False,
                        )
                    if M_rlc.nnz > 0:
                        rlc_groups_raw.append((inv_r, inv_l, c_f, M_rlc))

    port_entries.sort(key=lambda item: (item[0], item[1]))
    pod_samples_by_port: list[tuple[list[float], np.ndarray]] = [
        e[10] for e in port_entries if e[10] is not None
    ]
    n_ports = len(port_entries)
    if use_on_demand_hybrid and kept_vol_gids is not None and active_dof_map is not None:
        free_dofs = kept_vol_gids[~on_pec[kept_vol_gids]]
        vol_slice_dofs = active_dof_map[free_dofs]
        n_full_free_est = int(np.sum(~on_pec))
    else:
        free_dofs = np.flatnonzero(~on_pec)
        vol_slice_dofs = free_dofs
        n_full_free_est = int(free_dofs.size)
    n_field_free = int(free_dofs.size)
    K_f = _slice_csr_fast(K, vol_slice_dofs)
    M_f = _slice_csr_fast(M, vol_slice_dofs)
    Mp_f = _slice_csr_fast(M_ports, free_dofs)
    Ma_f = _slice_csr_fast(M_abc, free_dofs) if M_abc.nnz > 0 else None
    Mfb_f = _slice_csr_fast(M_febi_surf, free_dofs) if M_febi_surf.nnz > 0 else None
    Ms_f = _slice_csr_fast(M_sibc, free_dofs) if M_sibc.nnz > 0 else None
    sibc_groups_f = [
        (cond, _slice_csr_fast(mat_s, free_dofs))
        for cond, mat_s in sibc_groups_raw.values()
        if mat_s.nnz > 0
    ]
    rlc_groups_f = [
        (inv_r, inv_l, c_f, _slice_csr_fast(mat_r, free_dofs))
        for inv_r, inv_l, c_f, mat_r in rlc_groups_raw
        if mat_r.nnz > 0
    ]
    rlc_series_f = [
        (r_s, l_s, c_s, hw_r, _slice_csr_fast(mat_rs, free_dofs))
        for r_s, l_s, c_s, hw_r, mat_rs in rlc_series_raw
        if mat_rs.nnz > 0
    ]
    admittance_f = [
        (y_fn, hw_r, _slice_csr_fast(mat_y, free_dofs))
        for y_fn, hw_r, mat_y in admittance_raw
        if mat_y.nnz > 0
    ]
    disp_groups_f = [
        (dmodel, _slice_csr_fast(mat_d, vol_slice_dofs))
        for dmodel, mat_d in disp_mats_full
        if mat_d.nnz > 0
    ]
    pml_eim_f = [
        (fn_q, _slice_csr_fast(mat_p, vol_slice_dofs))
        for fn_q, mat_p in pml_eim_full
        if mat_p.nnz > 0
    ]
    del (
        K,
        M,
        M_ports,
        M_abc,
        M_febi_surf,
        M_sibc,
        sibc_groups_raw,
        rlc_groups_raw,
        rlc_series_raw,
        admittance_raw,
        disp_mats_full,
        pml_eim_full,
    )
    B_field = (
        np.column_stack([e[2][free_dofs] for e in port_entries]).astype(np.complex128)
        if n_ports > 0
        else np.zeros((n_field_free, 0), dtype=np.complex128)
    )
    disp_list = [e[6] for e in port_entries]
    is_lumped_flags = tuple(bool(e[7]) for e in port_entries)
    deembed_lens = tuple(float(e[8]) for e in port_entries)
    renorm_flags = tuple(bool(e[9]) for e in port_entries)

    # Build sparse complex-symmetric bordered waveport matrix component(s) (waveports only!)
    port_group_indices: list[tuple[int, ...]] = []
    P_groups_list: list[sparse.csr_matrix] = []
    waveport_indices = [i for i, is_lp in enumerate(is_lumped_flags) if not is_lp]
    n_aux = len(waveport_indices)
    n_aug = n_field_free + n_aux
    aux_pos_map = {p_idx: a_i for a_i, p_idx in enumerate(waveport_indices)}
    if n_aux > 0:
        sig_map: dict[tuple[Any, ...], list[int]] = {}
        for p_idx in waveport_indices:
            sig_map.setdefault(disp_list[p_idx].signature(), []).append(p_idx)
        for p_list in sig_map.values():
            rows_p: list[np.ndarray] = []
            cols_p: list[np.ndarray] = []
            vals_p: list[np.ndarray] = []
            for p_idx in p_list:
                a_col = n_field_free + aux_pos_map[p_idx]
                nz = np.flatnonzero(B_field[:, p_idx] != 0.0)
                if nz.size > 0:
                    bv = B_field[nz, p_idx]
                    aux = np.full(nz.size, a_col, dtype=np.int64)
                    rows_p.extend([nz.astype(np.int64), aux])
                    cols_p.extend([aux, nz.astype(np.int64)])
                    vals_p.extend([bv, bv])
                rows_p.append(np.array([a_col], dtype=np.int64))
                cols_p.append(np.array([a_col], dtype=np.int64))
                vals_p.append(np.array([-1.0 + 0.0j], dtype=np.complex128))
            P_g = sparse.csr_matrix(
                (np.concatenate(vals_p), (np.concatenate(rows_p), np.concatenate(cols_p))),
                shape=(n_aug, n_aug),
                dtype=np.complex128,
            )
            P_g.sum_duplicates()
            port_group_indices.append(tuple(p_list))
            P_groups_list.append(P_g)

        K_f = _pad_csr_bottom_right(K_f, n_aux)
        M_f = _pad_csr_bottom_right(M_f, n_aux)
        Mp_f = _pad_csr_bottom_right(Mp_f, n_aux)
        if Ma_f is not None:
            Ma_f = _pad_csr_bottom_right(Ma_f, n_aux)
        if Mfb_f is not None:
            Mfb_f = _pad_csr_bottom_right(Mfb_f, n_aux)
        if Ms_f is not None:
            Ms_f = _pad_csr_bottom_right(Ms_f, n_aux)
        sibc_groups_f = [(c, _pad_csr_bottom_right(m, n_aux)) for c, m in sibc_groups_f]
        rlc_groups_f = [
            (ir, il, cf, _pad_csr_bottom_right(m, n_aux)) for ir, il, cf, m in rlc_groups_f
        ]
        rlc_series_f = [
            (rs, ls, cs, hw, _pad_csr_bottom_right(m, n_aux))
            for rs, ls, cs, hw, m in rlc_series_f
        ]
        admittance_f = [
            (yfn, hw, _pad_csr_bottom_right(m, n_aux)) for yfn, hw, m in admittance_f
        ]
        disp_groups_f = [(dm, _pad_csr_bottom_right(m, n_aux)) for dm, m in disp_groups_f]
        pml_eim_f = [(fq, _pad_csr_bottom_right(m, n_aux)) for fq, m in pml_eim_f]
    # Optional constant-RHS Affine-POD frequency-dependent waveport basis (P1)
    use_affine_pod = (
        enable_affine_pod_ports
        and n_aux == n_ports
        and n_ports > 0
        and len(pod_samples_by_port) == n_ports
    )
    affine_pod_comps: list[tuple[Callable[[float], complex], sparse.csr_matrix]] = []
    if use_affine_pod:
        # Rebuild diagonal -1/(j beta_p(f)) slots and POD rank-1 bordered couplings
        pod_groups: list[sparse.csr_matrix] = []
        for p_idx in range(n_ports):
            a_col = n_field_free + p_idx
            e_diag = sparse.csr_matrix(
                (
                    np.array([1.0 + 0.0j], dtype=np.complex128),
                    (np.array([a_col], dtype=np.int64), np.array([a_col], dtype=np.int64)),
                ),
                shape=(n_aug, n_aug),
                dtype=np.complex128,
            )
            pod_groups.append(e_diag)
            sf_p, b_full_p = pod_samples_by_port[p_idx]
            b_free_p = b_full_p[free_dofs, :]
            if b_free_p.shape[1] >= 2:
                U_p, s_p, Vt_p = np.linalg.svd(b_free_p, full_matrices=False)
                r_p = int(np.sum(s_p / max(float(s_p[0]), 1e-30) > 5e-3))
                r_p = max(1, min(3, r_p))
            else:
                U_p = b_free_p
                s_p = np.array([1.0])
                Vt_p = np.array([[1.0]])
                r_p = 1
            fx_p = np.asarray(sf_p, dtype=np.float64)
            for m_i in range(r_p):
                u_m = U_p[:, m_i]
                nz = np.flatnonzero(np.abs(u_m) > 1e-14)
                if nz.size == 0:
                    continue
                bv = u_m[nz].astype(np.complex128)
                aux_idx = np.full(nz.size, a_col, dtype=np.int64)
                P_m = sparse.csr_matrix(
                    (
                        np.concatenate([bv, bv]),
                        (
                            np.concatenate([nz.astype(np.int64), aux_idx]),
                            np.concatenate([aux_idx, nz.astype(np.int64)]),
                        ),
                    ),
                    shape=(n_aug, n_aug),
                    dtype=np.complex128,
                )
                P_m.sum_duplicates()
                c_vals = s_p[m_i] * Vt_p[m_i, :]
                if fx_p.size >= 3:
                    p_re = interpolate.PchipInterpolator(fx_p, np.real(c_vals), extrapolate=True)
                    p_im = interpolate.PchipInterpolator(fx_p, np.imag(c_vals), extrapolate=True)

                    def _make_pod_fn(
                        _pr: Any = p_re, _pi: Any = p_im, _fx: np.ndarray = fx_p
                    ) -> Callable[[float], complex]:
                        def _fn(f_hz: float) -> complex:
                            fc = float(np.clip(float(f_hz), _fx[0], _fx[-1]))
                            return complex(float(_pr(fc)), float(_pi(fc)))

                        return _fn

                    _cf_pod = _make_pod_fn()
                else:
                    c0_const = complex(c_vals[0])

                    def _make_pod_const(_c0: complex = c0_const) -> Callable[[float], complex]:
                        def _fn(_f_hz: float) -> complex:
                            return _c0

                        return _fn

                    _cf_pod = _make_pod_const()

                affine_pod_comps.append((_cf_pod, P_m))
        P_groups_list = pod_groups
        port_group_indices = [(p_idx,) for p_idx in range(n_ports)]
        B_aug = np.zeros((n_aug, n_ports), dtype=np.complex128)
        for p_idx in range(n_ports):
            B_aug[n_field_free + p_idx, p_idx] = -1.0 + 0.0j
    elif n_aux > 0:
        B_aug = np.vstack([B_field, np.zeros((n_aux, n_ports), dtype=np.complex128)])
    else:
        B_aug = B_field

    # Build full-vector tangential RWG FE-BI coupler when `kind == "febi"` surfaces exist
    febi_coupler: Any | None = None
    if febi_tris_parts and Mfb_f is not None and Mfb_f.nnz > 0:
        from rfauto_helm.radiation.febi_aca import FEBIBoundaryCoupler, extract_rwg_topology

        febi_tris_all = np.ascontiguousarray(np.vstack(febi_tris_parts), dtype=np.int64)
        rwg_topo = extract_rwg_topology(verts, febi_tris_all, interior_only=True)
        free_lookup = {int(gd): idx for idx, gd in enumerate(free_dofs.tolist())}
        act_rwg: list[int] = []
        b_p1_free: list[int] = []
        for m_e in range(rwg_topo.n_edges):
            ekey = (int(rwg_topo.edges[m_e, 0]), int(rwg_topo.edges[m_e, 1]))
            eid = edge_lookup.get(ekey)
            if eid is not None and eid in free_lookup:
                act_rwg.append(m_e)
                b_p1_free.append(free_lookup[eid])
        if act_rwg:
            febi_coupler = FEBIBoundaryCoupler(
                rwg_topo,
                np.asarray(act_rwg, dtype=np.int64),
                np.asarray(b_p1_free, dtype=np.int64),
                Mfb_f,
                n_aug,
                tol=febi_params[0],
                eta=febi_params[1],
                leaf_size=febi_params[2],
                enable_h2=True,
            )

    sys_out = General3DPortSystem(
        name=name,
        order=1 if order_mode == "1" else 2,
        n_total_dofs=n_dofs,
        n_free_dofs=n_aug,
        n_tets=n_tets,
        n_ports=n_ports,
        K=K_f,
        M=M_f,
        M_ports=Mp_f,
        M_abc=Ma_f,
        M_sibc=Ms_f,
        B=B_aug,
        port_eps_eff=np.array([e[4] for e in port_entries], dtype=np.complex128),
        port_betas_ref=np.array([e[3] for e in port_entries], dtype=np.complex128),
        port_mode_freq_hz=float(mode_freq_hz),
        port_z_refs=np.array([e[5] for e in port_entries], dtype=np.float64),
        free_dofs=free_dofs,
        vertices=verts,
        tets=tets,
        elem_dofs=elem_dofs,
        elem_signs=elem_signs,
        eps_diag=eps_diag,
        inv_mu_diag=imu_diag,
        eps_diag_static=eps_diag_static,
        inv_mu_diag_static=imu_diag_static,
        sibc_sigma=sibc_sigma,
        n_field_free_dofs=n_field_free,
        port_dispersion=disp_list,
        port_group_indices=port_group_indices,
        P_groups=tuple(P_groups_list),
        port_is_lumped=is_lumped_flags,
        port_deembed_m=deembed_lens,
        port_renorm_enabled=renorm_flags,
        sibc_groups=tuple(sibc_groups_f),
        rlc_groups=tuple(rlc_groups_f),
        rlc_series_groups=tuple(rlc_series_f),
        admittance_groups=tuple(admittance_f),
        port_mode_reports=tuple(port_mode_reports_list),
        disp_groups=tuple(disp_groups_f),
        pml_eim_components=tuple(pml_eim_f),
        affine_pod_ports=use_affine_pod,
        affine_pod_components=tuple(affine_pod_comps),
        febi_coupler=febi_coupler,
        curved_geometry=bool(curved_geometry and verts10 is not None and tets10 is not None),
        verts10=verts10 if curved_geometry else None,
        tets10=tets10 if curved_geometry else None,
    )
    if use_on_demand_hybrid:
        n_o1 = int(np.sum(free_dofs < n_edges_vol))
        n_o2 = int(free_dofs.size - n_o1)
        red_pct = (
            100.0 * float(n_full_free_est - n_field_free) / float(n_full_free_est)
            if n_full_free_est > 0
            else 0.0
        )
        mesh["hybrid_hp_stats"] = {
            "enabled": True,
            "order_mode": order_mode,
            "true_on_demand_assembly": True,
            "n_full_dofs": n_full_free_est + n_aux,
            "n_hybrid_dofs": n_aug,
            "dof_reduction_pct": red_pct,
            "n_order1_kept": n_o1,
            "n_order2_kept": n_o2,
            "n_p1_only_tets": hybrid_asm_stats["n_p1_only_tets"],
            "n_p2_or_transition_tets": hybrid_asm_stats["n_p2_or_transition_tets"],
        }
    elif use_fallback_post_hybrid:
        from rfauto_helm.fem.hybrid_p_fem import (
            build_hybrid_p1_p2_subsystem,
            select_mesh_p2_upgrade_tets,
        )

        upg_fb = (
            np.empty(0, dtype=np.int64)
            if order_mode == "1"
            else (
                np.asarray(p2_upgrade_tets, dtype=np.int64).ravel()
                if p2_upgrade_tets is not None
                else select_mesh_p2_upgrade_tets(mesh, materials_by_tag, boundaries_by_tag)
            )
        )
        hyb_fb = build_hybrid_p1_p2_subsystem(
            sys_out, upg_fb, keep_port_p2=(order_mode == "mixed")
        )
        n_full_fb = int(hyb_fb.n_full_dofs)
        n_hyb_fb = int(hyb_fb.system.n_free_dofs)
        mesh["hybrid_hp_stats"] = {
            "enabled": True,
            "order_mode": order_mode,
            "true_on_demand_assembly": False,
            "n_full_dofs": n_full_fb,
            "n_hybrid_dofs": n_hyb_fb,
            "dof_reduction_pct": (
                100.0 * float(n_full_fb - n_hyb_fb) / float(n_full_fb) if n_full_fb > 0 else 0.0
            ),
            "n_order1_kept": int(hyb_fb.n_order1_kept),
            "n_order2_kept": int(hyb_fb.n_order2_kept),
        }
        sys_out = hyb_fb.system
    return sys_out


def build_sisl_line_3d_fem(
    *,
    w_cav_m: float = 0.0022,
    h_cav_m: float = 0.001620,
    sub_h_m: float = 0.000254,
    z_sub_bot_m: float = 0.000683,
    w_trace_m: float = 0.00090,
    length_m: float = 0.010,
    eps_r_sub: float = 3.66,
    tan_delta_sub: float = 0.0037,
    nx_side: int = 2,
    nx_trace: int = 4,
    ny_air_bot: int = 2,
    ny_sub: int = 2,
    ny_air_top: int = 2,
    nz: int = 10,
    mode_freq_hz: float = 28.0e9,
    port_freq_range_hz: tuple[float, float] = (10.0e9, 40.0e9),
    z_ref_ohm: float | None = None,
    copper_thickness_m: float = 0.0,
    sibc_sigma: float | None = None,
) -> tuple[General3DPortSystem, np.ndarray]:
    """Build clean-room 3D SISL shielded suspended-stripline using tagged mesh + 2D FEM ports.

    Supports optional finite solid copper thickness (`copper_thickness_m > 0`) and conductor
    Leontovich SIBC (`sibc_sigma is not None`).
    """
    x_l = 0.5 * (w_cav_m - w_trace_m)
    x_r = x_l + w_trace_m
    y_sub_b = z_sub_bot_m
    y_sub_t = z_sub_bot_m + sub_h_m
    t_cu = max(float(copper_thickness_m), 0.0)
    y_cu_t = y_sub_t + t_cu

    xs = np.concatenate(
        [
            np.linspace(0.0, x_l, nx_side + 1)[:-1],
            np.linspace(x_l, x_r, nx_trace + 1)[:-1],
            np.linspace(x_r, w_cav_m, nx_side + 1),
        ]
    )
    if t_cu > 0.0 and y_cu_t < h_cav_m:
        ys = np.concatenate(
            [
                np.linspace(0.0, y_sub_b, ny_air_bot + 1)[:-1],
                np.linspace(y_sub_b, y_sub_t, ny_sub + 1)[:-1],
                np.array([y_sub_t], dtype=np.float64),
                np.linspace(y_cu_t, h_cav_m, ny_air_top + 1),
            ]
        )
    else:
        ys = np.concatenate(
            [
                np.linspace(0.0, y_sub_b, ny_air_bot + 1)[:-1],
                np.linspace(y_sub_b, y_sub_t, ny_sub + 1)[:-1],
                np.linspace(y_sub_t, h_cav_m, ny_air_top + 1),
            ]
        )
    zs = np.linspace(0.0, length_m, nz + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)

    # Exclude interior tets inside solid finite-thickness copper strip (no spurious air cavity!)
    if t_cu > 0.0 and y_cu_t < h_cav_m:
        xc_all = verts[tets, 0].mean(axis=1)
        yc_all = verts[tets, 1].mean(axis=1)
        in_cu = (xc_all > x_l) & (xc_all < x_r) & (yc_all > y_sub_t) & (yc_all < y_cu_t)
        if bool(np.any(in_cu)):
            tets = np.ascontiguousarray(tets[~in_cu], dtype=np.int64)

    # Tag tets: 1 = air, 2 = dielectric substrate
    yc = verts[tets, 1].mean(axis=1)
    tet_tags = np.where((yc > y_sub_b) & (yc < y_sub_t), 2, 1).astype(np.int64)

    # Tag 13 = suspended signal strip (bottom/top + optional solid copper sidewalls)
    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_strip: set[tuple[int, int, int]] = set()
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pts_t = verts[tri]
            if np.all(np.abs(pts_t[:, 2] - 0.0) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pts_t[:, 2] - length_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif (
                np.all(np.abs(pts_t[:, 0] - 0.0) <= tol)
                or np.all(np.abs(pts_t[:, 0] - w_cav_m) <= tol)
                or np.all(np.abs(pts_t[:, 1] - 0.0) <= tol)
                or np.all(np.abs(pts_t[:, 1] - h_cav_m) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(10)
            elif (
                (
                    np.all(np.abs(pts_t[:, 1] - y_sub_t) <= tol)
                    or (t_cu > 0.0 and np.all(np.abs(pts_t[:, 1] - y_cu_t) <= tol))
                )
                and np.all(pts_t[:, 0] >= x_l - tol)
                and np.all(pts_t[:, 0] <= x_r + tol)
            ) or (
                t_cu > 0.0
                and np.all(pts_t[:, 1] >= y_sub_t - tol)
                and np.all(pts_t[:, 1] <= y_cu_t + tol)
                and (
                    np.all(np.abs(pts_t[:, 0] - x_l) <= tol)
                    or np.all(np.abs(pts_t[:, 0] - x_r) <= tol)
                )
            ):
                key = tuple(sorted(tri))
                if key not in seen_strip:
                    seen_strip.add((key[0], key[1], key[2]))
                    tris_list.append(tri)
                    tags_list.append(13)

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }
    mats = {
        1: MaterialSpec(eps_r=1.0, tan_delta=0.0),
        2: MaterialSpec(eps_r=eps_r_sub, tan_delta=tan_delta_sub),
    }
    strip_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(sibc_sigma))
        if sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: strip_bc,
        11: BoundarySpec(
            kind="waveport", port_index=0, z_ref_ohm=z_ref_ohm, port_axis_dir=(0.0, 1.0, 0.0)
        ),
        12: BoundarySpec(
            kind="waveport", port_index=1, z_ref_ohm=z_ref_ohm, port_axis_dir=(0.0, 1.0, 0.0)
        ),
    }
    sys_obj = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name="sisl_35um_line_3d",
        mode_freq_hz=mode_freq_hz,
        port_freq_range_hz=port_freq_range_hz,
    )
    # Return empty patch placeholder for uniform line geometry.
    return sys_obj, np.empty(0, dtype=np.int64)


def build_microstrip_3d_fem(
    *,
    w_trace_m: float = 0.001113,
    sub_h_m: float = 0.000508,
    length_m: float = 0.020,
    eps_r_sub: float = 3.66,
    tan_delta_sub: float = 0.0037,
    x_half_m: float = 0.0065,
    air_h_m: float = 0.0040,
    nx_side: int = 3,
    nx_trace: int = 4,
    ny_sub: int = 2,
    ny_air: int = 3,
    nz: int = 12,
    mode_freq_hz: float = 3.0e9,
    port_freq_range_hz: tuple[float, float] = (1.0e9, 5.0e9),
    side_top_bc: Literal["abc", "pec"] = "pec",
    copper_thickness_m: float = 0.0,
    sibc_sigma: float | None = None,
) -> General3DPortSystem:
    """Build clean-room 3D 50-Ohm RO4350B microstrip line using tagged mesh + 2D `p=2` waveports.

    Uses a graded tetrahedral box centered at `x = 0` with PEC ground plane (`y = 0`),
    signal trace (zero-thickness sheet or `copper_thickness_m > 0` solid copper), and wide
    side/top enclosure (PEC walls or dielectric-consistent local-index `"abc"`).
    """
    x_l = -0.5 * w_trace_m
    x_r = 0.5 * w_trace_m
    t_cu = max(float(copper_thickness_m), 0.0)
    y_cu_t = sub_h_m + t_cu
    y_top = sub_h_m + air_h_m

    d_side = x_half_m - 0.5 * w_trace_m
    side_offs = d_side * (np.linspace(0.0, 1.0, nx_side + 1) ** 2.2)
    x_left = x_l - side_offs[::-1]
    x_right = x_r + side_offs
    xs = np.concatenate(
        [
            x_left[:-1],
            np.linspace(x_l, x_r, nx_trace + 1)[:-1],
            x_right,
        ]
    )
    if t_cu > 0.0 and y_cu_t < y_top:
        y_air = y_cu_t + (y_top - y_cu_t) * (np.linspace(0.0, 1.0, ny_air + 1) ** 2.0)
        ys = np.concatenate(
            [
                np.linspace(0.0, sub_h_m, ny_sub + 1)[:-1],
                np.array([sub_h_m], dtype=np.float64),
                y_air,
            ]
        )
    else:
        y_air = sub_h_m + air_h_m * (np.linspace(0.0, 1.0, ny_air + 1) ** 2.0)
        ys = np.concatenate(
            [
                np.linspace(0.0, sub_h_m, ny_sub + 1)[:-1],
                y_air,
            ]
        )
    zs = np.linspace(0.0, length_m, nz + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)

    # Exclude interior tets inside solid finite-thickness copper strip (no spurious air cavity!)
    if t_cu > 0.0 and y_cu_t < y_top:
        xc_all = verts[tets, 0].mean(axis=1)
        yc_all = verts[tets, 1].mean(axis=1)
        in_cu = (xc_all > x_l) & (xc_all < x_r) & (yc_all > sub_h_m) & (yc_all < y_cu_t)
        if bool(np.any(in_cu)):
            tets = np.ascontiguousarray(tets[~in_cu], dtype=np.int64)

    yc = verts[tets, 1].mean(axis=1)
    tet_tags = np.where(yc < sub_h_m, 2, 1).astype(np.int64)

    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_strip: set[tuple[int, int, int]] = set()
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pts_t = verts[tri]
            if np.all(np.abs(pts_t[:, 2] - 0.0) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pts_t[:, 2] - length_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif np.all(np.abs(pts_t[:, 1] - 0.0) <= tol):
                tris_list.append(tri)
                tags_list.append(10)  # Ground PEC
            elif (
                np.all(np.abs(pts_t[:, 0] - (-x_half_m)) <= tol)
                or np.all(np.abs(pts_t[:, 0] - x_half_m) <= tol)
                or np.all(np.abs(pts_t[:, 1] - y_top) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(14)  # Outer side/top walls
            elif (
                (
                    np.all(np.abs(pts_t[:, 1] - sub_h_m) <= tol)
                    or (t_cu > 0.0 and np.all(np.abs(pts_t[:, 1] - y_cu_t) <= tol))
                )
                and np.all(pts_t[:, 0] >= x_l - tol)
                and np.all(pts_t[:, 0] <= x_r + tol)
            ) or (
                t_cu > 0.0
                and np.all(pts_t[:, 1] >= sub_h_m - tol)
                and np.all(pts_t[:, 1] <= y_cu_t + tol)
                and (
                    np.all(np.abs(pts_t[:, 0] - x_l) <= tol)
                    or np.all(np.abs(pts_t[:, 0] - x_r) <= tol)
                )
            ):
                key = tuple(sorted(tri))
                if key not in seen_strip:
                    seen_strip.add((key[0], key[1], key[2]))
                    tris_list.append(tri)
                    tags_list.append(13)  # Signal trace

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }
    mats = {
        1: MaterialSpec(eps_r=1.0, tan_delta=0.0),
        2: MaterialSpec(eps_r=eps_r_sub, tan_delta=tan_delta_sub),
    }
    strip_bc = (
        BoundarySpec(kind="sibc", sigma_s_per_m=float(sibc_sigma))
        if sibc_sigma is not None
        else BoundarySpec(kind="pec")
    )
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: strip_bc,
        14: BoundarySpec(kind=side_top_bc),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    return build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name="microstrip_ro4350b_3d",
        mode_freq_hz=mode_freq_hz,
        port_freq_range_hz=port_freq_range_hz,
    )


def read_tagged_gmsh_msh(path: str | Path) -> dict[str, Any]:
    """Load a tagged Gmsh v4.1 ASCII `.msh` file using pure-Rust `read_gmsh_v41_tagged_mesh`."""
    from rfauto_helm import _helm_core

    return dict(_helm_core.read_gmsh_v41_tagged_mesh(str(path)))


__all__ = [
    "BoundarySpec",
    "General3DPortSystem",
    "MaterialSpec",
    "PortDispersionSpec",
    "PortModeReport",
    "build_general_3d_fem_from_tagged_mesh",
    "build_microstrip_3d_fem",
    "build_sisl_line_3d_fem",
    "read_tagged_gmsh_msh",
    "retune_lumped_loads",
]
