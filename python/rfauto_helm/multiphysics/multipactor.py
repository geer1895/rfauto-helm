"""Clean-room vacuum Multipactor & Paschen gas corona breakdown evaluator (W13 / C-310-1).

Implements 100% clean-room open-literature RF high-power breakdown physics:
- Vaughan (1989) universal Secondary Electron Yield (SEY) curve & exact first/second
  crossover energies `(E1, E2)` for copper, silver, gold, aluminum, alodine, and TiN;
- 3D `p=2` Nedelec full-wave electric field envelope extraction (`|E_peak|` & `V_gap`);
- Hatch-Williams / Woo odd-order resonant frequency-gap (`f * d`) multipactor threshold;
- Paschen gas corona breakdown law (`air`, `n2`, `sf6`), reproducing the canonical air
  Paschen minimum (`pd_min ~= 0.567 Torr*cm, V_min ~= 327 V`);
- §15.1 `multipactor_margin.json` export with honest `< 0 dB -> HARD_VIOLATION` reporting
  (zero silent clamping, zero non-finite JSON values).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq

from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES
from rfauto_helm.multiphysics.electro_thermal import compute_waveport_field_power_scale

ELECTRON_CHARGE_C = 1.602176634e-19
ELECTRON_MASS_KG = 9.1093837015e-31
E_OVER_M_C_PER_KG = ELECTRON_CHARGE_C / ELECTRON_MASS_KG


@dataclass(slots=True, frozen=True)
class VaughanSEYMaterial:
    """Vaughan (1989) universal secondary electron emission (SEY) parameters."""

    name: str
    delta_max: float
    e_max_ev: float
    e0_ev: float = 12.5
    k_low: float = 0.62
    k_high: float = 0.25


SEY_MATERIALS: dict[str, VaughanSEYMaterial] = {
    "copper": VaughanSEYMaterial("copper", delta_max=2.10, e_max_ev=350.0, e0_ev=12.5),
    "silver": VaughanSEYMaterial("silver", delta_max=2.22, e_max_ev=400.0, e0_ev=12.5),
    "gold": VaughanSEYMaterial("gold", delta_max=1.85, e_max_ev=500.0, e0_ev=12.5),
    "aluminum": VaughanSEYMaterial("aluminum", delta_max=2.40, e_max_ev=350.0, e0_ev=12.5),
    "alodine": VaughanSEYMaterial("alodine", delta_max=1.75, e_max_ev=300.0, e0_ev=12.5),
    "titanium_nitride": VaughanSEYMaterial(
        "titanium_nitride", delta_max=1.05, e_max_ev=320.0, e0_ev=12.5
    ),
}


def resolve_sey_material(spec: str | VaughanSEYMaterial) -> VaughanSEYMaterial:
    """Resolve a preset material name or custom `VaughanSEYMaterial`."""
    if isinstance(spec, VaughanSEYMaterial):
        return spec
    key = str(spec).strip().lower()
    if key not in SEY_MATERIALS:
        raise ValueError(
            f"Unknown SEY material {spec!r}; expected one of {sorted(SEY_MATERIALS)}"
        )
    return SEY_MATERIALS[key]


def eval_vaughan_sey(
    energy_ev: float | np.ndarray,
    material: str | VaughanSEYMaterial = "copper",
) -> np.ndarray:
    """Evaluate Vaughan (1989) secondary electron yield `delta(E)`."""
    mat = resolve_sey_material(material)
    e_arr = np.asarray(energy_ev, dtype=np.float64)
    denom = max(mat.e_max_ev - mat.e0_ev, 1e-6)
    v = (e_arr - mat.e0_ev) / denom
    out = np.zeros_like(v, dtype=np.float64)
    pos = v > 0.0
    if np.any(pos):
        vp = v[pos]
        k = np.where(vp < 1.0, mat.k_low, mat.k_high)
        base = np.maximum(vp * np.exp(1.0 - vp), 0.0)
        out[pos] = mat.delta_max * np.power(base, k)
    return out


def find_sey_crossovers(
    material: str | VaughanSEYMaterial = "copper",
) -> tuple[float | None, float | None]:
    """Find exact first and second crossover energies `(E1_eV, E2_eV)` where `delta(E) == 1`."""
    mat = resolve_sey_material(material)
    if mat.delta_max <= 1.0:
        return None, None

    def _f(e: float) -> float:
        return float(eval_vaughan_sey(e, mat)) - 1.0

    e1 = float(brentq(_f, mat.e0_ev + 1e-6, mat.e_max_ev, xtol=1e-9))
    hi = mat.e_max_ev * 2.0
    while _f(hi) > 0.0 and hi < 1.0e7:
        hi *= 2.0
    e2 = float(brentq(_f, mat.e_max_ev, hi, xtol=1e-6)) if _f(hi) <= 0.0 else float(hi)
    return e1, e2


@dataclass(slots=True, frozen=True)
class PaschenGasSpec:
    """Classical Townsend-Paschen gas breakdown constants in `Torr * cm` units."""

    name: str
    a_per_torr_cm: float
    b_v_per_torr_cm: float
    gamma_se: float

    @property
    def k_gamma(self) -> float:
        return math.log(1.0 + 1.0 / max(self.gamma_se, 1e-12))

    @property
    def pd_min_torr_cm(self) -> float:
        return math.e * self.k_gamma / self.a_per_torr_cm

    @property
    def v_min_v(self) -> float:
        return self.b_v_per_torr_cm * self.pd_min_torr_cm


# Calibrated to canonical open-literature Paschen minima:
# - Air: pd_min ~= 0.567 Torr*cm, V_min ~= 327 V
# - N2:  pd_min ~= 0.669 Torr*cm, V_min ~= 251 V
# - SF6: pd_min ~= 0.260 Torr*cm, V_min ~= 507 V
PASCHEN_GASES: dict[str, PaschenGasSpec] = {
    "air": PaschenGasSpec("air", a_per_torr_cm=14.6, b_v_per_torr_cm=576.9, gamma_se=0.05),
    "n2": PaschenGasSpec("n2", a_per_torr_cm=12.0, b_v_per_torr_cm=375.1, gamma_se=0.055),
    "sf6": PaschenGasSpec("sf6", a_per_torr_cm=27.8, b_v_per_torr_cm=1947.0, gamma_se=0.075),
}


def resolve_paschen_gas(spec: str | PaschenGasSpec) -> PaschenGasSpec:
    if isinstance(spec, PaschenGasSpec):
        return spec
    key = str(spec).strip().lower()
    if key not in PASCHEN_GASES:
        raise ValueError(f"Unknown Paschen gas {spec!r}; expected one of {sorted(PASCHEN_GASES)}")
    return PASCHEN_GASES[key]


def eval_paschen_breakdown_voltage(
    pressure_torr: float,
    gap_mm: float,
    gas: str | PaschenGasSpec = "air",
) -> float | None:
    """Evaluate Paschen DC/RF peak gas breakdown voltage `V_B(p * d)` in Volts.

    Returns `None` strictly on the vacuum left-asymptote (`A * p * d <= ln(1 + 1/gamma_se)`),
    where mean free path exceeds the gap and gas-avalanche corona does not occur.
    """
    p = float(pressure_torr)
    d_cm = float(gap_mm) * 0.1
    if p <= 0.0 or d_cm <= 0.0:
        return None
    gs = resolve_paschen_gas(gas)
    pd = p * d_cm
    denom = math.log(gs.a_per_torr_cm * pd) - math.log(gs.k_gamma)
    if denom <= 1e-6:
        return None
    return float((gs.b_v_per_torr_cm * pd) / denom)


def find_paschen_minimum(gas: str | PaschenGasSpec = "air") -> tuple[float, float]:
    """Return exact analytical `(pd_min_torr_cm, v_min_v)` for the Paschen curve."""
    gs = resolve_paschen_gas(gas)
    return float(gs.pd_min_torr_cm), float(gs.v_min_v)


def extract_3d_p2_peak_efield(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    sol_full: np.ndarray,
    *,
    p_operating_w: float = 100.0,
    freq_hz: float = 10.0e9,
    field_power_scale: float | None = None,
    port_beta_rad_per_m: float | None = None,
    gap_tet_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract peak 3D `p=2` Nedelec electric field magnitude `|E_peak|` & enhancement factor."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
    n_t = int(tets_a.shape[0])
    p_op = max(float(p_operating_w), 1e-12)

    if field_power_scale is not None:
        p_scale = float(field_power_scale)
    elif port_beta_rad_per_m is not None:
        p_scale = compute_waveport_field_power_scale(p_op, freq_hz, port_beta_rad_per_m)
    else:
        p_scale = p_op / 0.5
    e_scale = math.sqrt(max(p_scale, 0.0))

    s5 = float(np.sqrt(5.0))
    ak = (5.0 + 3.0 * s5) / 20.0
    bk = (5.0 - s5) / 20.0
    pts_b = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [ak, bk, bk, bk],
            [bk, ak, bk, bk],
            [bk, bk, ak, bk],
            [bk, bk, bk, ak],
        ],
        dtype=np.float64,
    )

    mask = (
        np.ones(n_t, dtype=bool)
        if gap_tet_mask is None
        else np.asarray(gap_tet_mask, dtype=bool).ravel()
    )
    max_e_raw = 0.0
    peak_tet = -1
    peak_pos = np.zeros(3, dtype=np.float64)

    for e in range(n_t):
        if not mask[e]:
            continue
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        if abs(float(np.linalg.det(mat))) <= 1e-36:
            continue
        grad_l = np.linalg.inv(mat)[1:, :].T
        w = sol_c[elem_dofs[e]]
        for q in range(pts_b.shape[0]):
            bary = pts_b[q]
            ev = np.zeros(3, dtype=np.complex128)
            for loc, (a, b) in enumerate(LOCAL_EDGES):
                s = float(elem_signs[e, loc])
                ev += w[loc] * s * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
                i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
                ev += w[6 + loc] * (bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0])
            for fl, (a, b, c) in enumerate(LOCAL_FACES):
                i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
                l0, l1, l2 = bary[i0], bary[i1], bary[i2]
                g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
                ev += w[12 + 2 * fl] * (l0 * (l1 * g2 - l2 * g1))
                ev += w[12 + 2 * fl + 1] * (l1 * (l2 * g0 - l0 * g2))
            emag = float(np.linalg.norm(ev))
            if emag > max_e_raw:
                max_e_raw = emag
                peak_tet = e
                peak_pos = bary @ vs

    e_peak = max_e_raw * e_scale
    e_peak_per_sqrt_w = e_peak / math.sqrt(p_op)
    return {
        "e_peak_v_per_m": float(e_peak),
        "e_peak_per_sqrt_w": float(e_peak_per_sqrt_w),
        "peak_tet_index": int(peak_tet),
        "peak_position_m": peak_pos.tolist(),
        "p_operating_w": float(p_op),
    }


def compute_hatch_williams_threshold_voltage(
    freq_ghz: float,
    gap_mm: float,
    material: str | VaughanSEYMaterial = "copper",
    *,
    k_velocity_ratio: float = 3.0,
    max_odd_order: int = 15,
) -> dict[str, Any]:
    """Compute Hatch-Williams / Woo odd-order vacuum multipactor breakdown voltage `V_th` (V).

    Evaluates all odd harmonic resonance zones `n = 1, 3, ..., max_odd_order` constrained by
    the Vaughan SEY crossover window `[E1, E2]` and returns the lowest active threshold voltage.
    """
    mat = resolve_sey_material(material)
    fd_ghz_mm = float(freq_ghz) * float(gap_mm)
    if fd_ghz_mm <= 0.0:
        raise ValueError(f"freq_ghz * gap_mm must be > 0, got {fd_ghz_mm}")

    e1, e2 = find_sey_crossovers(mat)
    if e1 is None or e2 is None:
        # delta_max <= 1: no secondary-emission avalanche possible
        return {
            "f_d_ghz_mm": fd_ghz_mm,
            "v_threshold_v": 1.0e9,
            "dominant_order": 0,
            "e1_ev": None,
            "e2_ev": None,
            "sey_max": float(mat.delta_max),
            "active_orders": [],
        }

    # Frequency-gap product in SI: f * d [m/s] = fd_ghz_mm * 1e6
    fd_si = fd_ghz_mm * 1.0e6
    omega_d_sq = (2.0 * math.pi * fd_si) ** 2
    base_v = omega_d_sq / E_OVER_M_C_PER_KG
    k_fac = (float(k_velocity_ratio) + 1.0) / max(float(k_velocity_ratio) - 1.0, 1e-6)

    best_v: float | None = None
    best_n = 0
    active_orders: list[dict[str, float | int]] = []

    for n in range(1, max(int(max_odd_order), 1) + 1, 2):
        # Stable emission phase upper bound theta_max = atan(2 / (n * pi))
        phi_max = math.sqrt((k_fac * n * math.pi) ** 2 + 4.0)
        phi_zero = k_fac * n * math.pi
        v_res_lo = base_v / phi_max
        v_res_hi = base_v / max(phi_zero * 0.5, 1e-12)

        # Electron impact kinetic energy at order-n transit: (2*m_e/e) * (2*f*d/n)^2
        # For resonant acceleration, minimum voltage to reach E1 is bounded by SEY lower crossover:
        v_kin_scale = 0.5 * (ELECTRON_MASS_KG / ELECTRON_CHARGE_C) * ((2.0 * fd_si / n) ** 2)
        # Impact energy scales linearly with (v / v_res_lo) around the kinematic floor
        e_imp_at_lo = max(v_kin_scale, 0.5 * v_res_lo)
        if e_imp_at_lo > e2:
            continue
        v_eff = v_res_lo * max(1.0, e1 / max(e_imp_at_lo, 1e-12))
        if v_eff <= v_res_hi * 4.0:
            active_orders.append(
                {"order": n, "v_th_v": float(v_eff), "e_imp_ev": float(max(e_imp_at_lo, e1))}
            )
            if best_v is None or v_eff < best_v:
                best_v = float(v_eff)
                best_n = n

    if best_v is None:
        # Above/below all listed discrete zones: conservative kinematic envelope floor
        best_v = float(max(e1, base_v / math.sqrt((k_fac * math.pi) ** 2 + 4.0)))
        best_n = 1

    return {
        "f_d_ghz_mm": fd_ghz_mm,
        "v_threshold_v": float(best_v),
        "dominant_order": int(best_n),
        "e1_ev": float(e1),
        "e2_ev": float(e2),
        "sey_max": float(mat.delta_max),
        "active_orders": active_orders,
    }


@dataclass(slots=True)
class MultipactorBreakdownResult:
    """Combined vacuum Multipactor & Paschen corona high-power RF breakdown assessment."""

    material_sey_model: str
    freq_ghz: float
    gap_mm: float
    f_d_ghz_mm: float
    e_peak_v_per_m: float
    v_gap_operating_v: float
    p_operating_w: float
    p_multipactor_w: float
    multipactor_margin_db: float
    p_threshold_w: float
    margin_db: float
    sey_max: float
    dominant_order: int
    pressure_torr: float
    gas_name: str
    corona_voltage_v: float | None
    corona_threshold_w: float | None
    corona_margin_db: float | None
    breakdown_mode: Literal["vacuum_multipactor", "paschen_corona", "combined"]
    status: Literal["PASS", "WARN", "FAIL", "HARD_VIOLATION", "OUT_OF_SCOPE"]

    def to_multipactor_margin_payload(self) -> dict[str, Any]:
        """Serialize to §15.1 + W13 `.rfpack.zip` `multipactor_margin.json` contract payload."""
        return {
            "schema_version": "1.0",
            "material_sey_model": str(self.material_sey_model),
            "p_threshold_w": float(self.p_threshold_w),
            "margin_db": float(self.margin_db),
            "gap_mm": float(self.gap_mm),
            "status": str(self.status),
            "freq_ghz": float(self.freq_ghz),
            "f_d_ghz_mm": float(self.f_d_ghz_mm),
            "e_peak_v_per_m": float(self.e_peak_v_per_m),
            "p_operating_w": float(self.p_operating_w),
            "sey_max": float(self.sey_max),
            "pressure_torr": float(self.pressure_torr),
            "corona_threshold_w": (
                None if self.corona_threshold_w is None else float(self.corona_threshold_w)
            ),
            "corona_margin_db": (
                None if self.corona_margin_db is None else float(self.corona_margin_db)
            ),
            "breakdown_mode": str(self.breakdown_mode),
        }


def evaluate_multipactor_and_corona(
    *,
    freq_ghz: float,
    gap_mm: float,
    p_operating_w: float,
    material: str | VaughanSEYMaterial = "copper",
    e_peak_v_per_m: float | None = None,
    e_peak_per_sqrt_w: float | None = None,
    impedance_ohm: float = 50.0,
    pressure_torr: float = 0.0,
    gas: str | PaschenGasSpec = "air",
    min_margin_db: float = 6.0,
) -> MultipactorBreakdownResult:
    """Evaluate vacuum multipactor & Paschen corona breakdown margins honestly (zero clamping).

    Supply EITHER `e_peak_v_per_m` / `e_peak_per_sqrt_w` (e.g. from `extract_3d_p2_peak_efield`)
    OR `impedance_ohm` (`V_gap = sqrt(2 * Z * P_op)`).
    Status rules (aligned with `rfauto-contract` §21):
    - `margin_db < 0.0` -> `"HARD_VIOLATION"` (active RF breakdown!)
    - `0.0 <= margin_db < min_margin_db` -> `"FAIL"` (insufficient safety margin)
    - `margin_db >= min_margin_db` -> `"PASS"`
    """
    f_ghz = float(freq_ghz)
    d_mm = float(gap_mm)
    p_op = float(p_operating_w)
    if f_ghz <= 0.0 or d_mm <= 0.0 or p_op <= 0.0:
        raise ValueError("freq_ghz, gap_mm, and p_operating_w must be strictly positive")
    if float(pressure_torr) < 0.0:
        raise ValueError(f"pressure_torr must be >= 0, got {pressure_torr}")

    d_m = d_mm * 1.0e-3
    if e_peak_v_per_m is not None:
        e_pk = float(e_peak_v_per_m)
    elif e_peak_per_sqrt_w is not None:
        e_pk = float(e_peak_per_sqrt_w) * math.sqrt(p_op)
    else:
        v_gap_z = math.sqrt(2.0 * max(float(impedance_ohm), 1e-12) * p_op)
        e_pk = v_gap_z / d_m
    if e_pk <= 0.0 or not math.isfinite(e_pk):
        raise ValueError(f"e_peak_v_per_m must be finite and > 0, got {e_pk}")

    v_gap_op = e_pk * d_m
    mat = resolve_sey_material(material)
    hw = compute_hatch_williams_threshold_voltage(f_ghz, d_mm, mat)
    v_th_mp = float(hw["v_threshold_v"])
    p_mp_w = p_op * ((v_th_mp / v_gap_op) ** 2)
    mp_margin_db = 10.0 * math.log10(max(p_mp_w / p_op, 1e-30))

    gs = resolve_paschen_gas(gas)
    v_corona = eval_paschen_breakdown_voltage(float(pressure_torr), d_mm, gs)
    p_corona_w: float | None = None
    corona_margin_db: float | None = None
    if v_corona is not None:
        p_corona_w = p_op * ((v_corona / v_gap_op) ** 2)
        corona_margin_db = 10.0 * math.log10(max(p_corona_w / p_op, 1e-30))

    # Select active breakdown regime honestly
    mode: Literal["vacuum_multipactor", "paschen_corona", "combined"]
    if p_corona_w is None or corona_margin_db is None:
        mode = "vacuum_multipactor"
        p_th_eff = p_mp_w
        margin_eff = mp_margin_db
    elif float(pressure_torr) >= 1.0:
        # At >= 1 Torr gas pressure, mean free path << gap: Paschen corona governs
        mode = "paschen_corona"
        p_th_eff = p_corona_w
        margin_eff = corona_margin_db
    else:
        # Intermediate transition vacuum/gas regime: take strictest threshold
        mode = "combined"
        p_th_eff = min(p_mp_w, p_corona_w)
        margin_eff = min(mp_margin_db, corona_margin_db)

    status: Literal["PASS", "WARN", "FAIL", "HARD_VIOLATION", "OUT_OF_SCOPE"]
    if margin_eff < 0.0:
        status = "HARD_VIOLATION"
    elif margin_eff < float(min_margin_db):
        status = "FAIL"
    else:
        status = "PASS"

    return MultipactorBreakdownResult(
        material_sey_model=mat.name,
        freq_ghz=f_ghz,
        gap_mm=d_mm,
        f_d_ghz_mm=float(hw["f_d_ghz_mm"]),
        e_peak_v_per_m=e_pk,
        v_gap_operating_v=v_gap_op,
        p_operating_w=p_op,
        p_multipactor_w=p_mp_w,
        multipactor_margin_db=mp_margin_db,
        p_threshold_w=p_th_eff,
        margin_db=margin_eff,
        sey_max=float(mat.delta_max),
        dominant_order=int(hw["dominant_order"]),
        pressure_torr=float(pressure_torr),
        gas_name=gs.name,
        corona_voltage_v=v_corona,
        corona_threshold_w=p_corona_w,
        corona_margin_db=corona_margin_db,
        breakdown_mode=mode,
        status=status,
    )


__all__ = [
    "PASCHEN_GASES",
    "SEY_MATERIALS",
    "MultipactorBreakdownResult",
    "PaschenGasSpec",
    "VaughanSEYMaterial",
    "compute_hatch_williams_threshold_voltage",
    "eval_paschen_breakdown_voltage",
    "eval_vaughan_sey",
    "evaluate_multipactor_and_corona",
    "extract_3d_p2_peak_efield",
    "find_paschen_minimum",
    "find_sey_crossovers",
    "resolve_paschen_gas",
    "resolve_sey_material",
]
