"""Parametric RF geometry dataclasses & coordinate grading helpers for `rfauto-helm v1.1.0`.

Zero external CAD kernel / zero GPL dependencies. Provides clean-room typed geometry
specifications for all four RF archetypes:
1. `RectWaveguideIrisSpec`: rectangular waveguide & inductive-iris cavity filter
2. `MultilayerMicrostripSpec`: multilayer 17-35 um thin-copper microstrip / suspended stripline
3. `CoaxOGridSpec`: CFD butterfly O-Grid coaxial line / package via
4. `RectPatchAntennaSpec`: 3D rectangular microstrip patch antenna (open airbox ABC/UPML +
   enclosed Huygens NTFF box) & shielded patch resonator cavity variant
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from rfauto_helm.fem.analytical_gold import C0_M_PER_S


def compute_rf_graded_coords(
    anchors: list[float] | np.ndarray,
    *,
    h_max_m: float | None = None,
    h_edge_m: float | None = None,
    grading_ratio: float = 1.25,
    min_cells_per_span: int = 1,
    cluster_indices: set[int] | None = None,
    force_even_total: bool = False,
) -> np.ndarray:
    """Compute strictly increasing 1D RF coordinates preserving exact anchor planes.

    Applies two-sided geometric clustering (`grading_ratio >= 1.0`) toward specified
    conductor-edge anchor indices (or all interior anchors by default when `h_edge_m` is set)
    so skin/fringing singularities are well-resolved without wasting cells in open air.
    """
    pts_raw = sorted({round(float(x), 12): float(x) for x in anchors}.values())
    if len(pts_raw) < 2:
        raise ValueError("anchors must contain at least 2 distinct coordinates")
    r = max(float(grading_ratio), 1.0)
    min_c = max(int(min_cells_per_span), 1)
    segs: list[np.ndarray] = []

    for i in range(len(pts_raw) - 1):
        a = pts_raw[i]
        b = pts_raw[i + 1]
        span = b - a
        if span <= 1e-15:
            continue
        c_left = cluster_indices is not None and (i in cluster_indices)
        c_right = cluster_indices is not None and ((i + 1) in cluster_indices)

        n_cells = min_c
        if h_max_m is not None and h_max_m > 0.0:
            n_cells = max(n_cells, int(np.ceil(span / float(h_max_m))))
        if h_edge_m is not None and h_edge_m > 0.0 and (c_left or c_right):
            he = min(float(h_edge_m), span)
            if r <= 1.0 + 1e-9:
                n_est = int(np.ceil(span / he))
            else:
                # Geometric progression sum: he * (r^k - 1) / (r - 1) >= half_span
                target = 0.5 * span if (c_left and c_right) else span
                arg = 1.0 + target * (r - 1.0) / max(he, 1e-12)
                k = max(1, int(np.ceil(np.log(max(arg, 1.0)) / np.log(r))))
                n_est = 2 * k if (c_left and c_right) else k
            n_cells = max(n_cells, n_est)

        if n_cells == 1 or r <= 1.0 + 1e-9 or (not c_left and not c_right):
            loc = np.linspace(a, b, n_cells + 1, dtype=np.float64)
        elif c_left and c_right:
            k_l = n_cells // 2
            k_r = n_cells - k_l
            mid = 0.5 * (a + b)
            dl = np.array([r**j for j in range(k_l)], dtype=np.float64)
            dl = dl * ((mid - a) / float(np.sum(dl)))
            dr = np.array([r**j for j in range(k_r)], dtype=np.float64)[::-1]
            dr = dr * ((b - mid) / float(np.sum(dr)))
            loc = np.concatenate([[a], a + np.cumsum(dl), mid + np.cumsum(dr)])
            loc[-1] = b
        elif c_left:
            d = np.array([r**j for j in range(n_cells)], dtype=np.float64)
            d = d * (span / float(np.sum(d)))
            loc = np.concatenate([[a], a + np.cumsum(d)])
            loc[-1] = b
        else:
            d = np.array([r**j for j in range(n_cells)], dtype=np.float64)[::-1]
            d = d * (span / float(np.sum(d)))
            loc = np.concatenate([[a], a + np.cumsum(d)])
            loc[-1] = b

        segs.append(loc[:-1] if i < len(pts_raw) - 2 else loc)

    out = np.concatenate(segs)
    if force_even_total and (out.size - 1) % 2 == 1:
        # Subdivide the widest interval cleanly to achieve even total count
        diffs = np.diff(out)
        idx_w = int(np.argmax(diffs))
        mid_v = 0.5 * (out[idx_w] + out[idx_w + 1])
        out = np.insert(out, idx_w + 1, mid_v)
    return np.ascontiguousarray(out, dtype=np.float64)


def _require_pos_finite(val: float, name: str) -> None:
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")


def _require_nonneg_finite(val: float, name: str) -> None:
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


@dataclass(slots=True)
class RectWaveguideIrisSpec:
    """Archetype 1: Rectangular waveguide or inductive-iris cavity filter."""

    a_m: float = 0.02286  # WR-90 width (X)
    b_m: float = 0.01016  # WR-90 height (Y)
    length_m: float = 0.040  # Propagation length (Z)
    eps_r: float = 1.0
    tan_delta: float = 0.0
    iris_positions_z_m: tuple[float, ...] = ()
    iris_gap_m: float = 0.010
    nx: int = 4
    ny: int = 2
    nz: int = 8
    sibc_sigma: float | None = None
    z_ref_ohm: float | None = None
    name: str = "rect_waveguide_iris"

    def __post_init__(self) -> None:
        _require_pos_finite(self.a_m, "a_m")
        _require_pos_finite(self.b_m, "b_m")
        _require_pos_finite(self.length_m, "length_m")
        _require_pos_finite(self.eps_r, "eps_r")
        _require_nonneg_finite(self.tan_delta, "tan_delta")
        _require_pos_finite(self.iris_gap_m, "iris_gap_m")
        if self.iris_positions_z_m and float(self.iris_gap_m) >= float(self.a_m):
            raise ValueError(
                f"iris_gap_m ({self.iris_gap_m}) must be < a_m ({self.a_m})"
            )
        if self.sibc_sigma is not None:
            _require_pos_finite(self.sibc_sigma, "sibc_sigma")
        if self.z_ref_ohm is not None:
            _require_pos_finite(self.z_ref_ohm, "z_ref_ohm")
        if int(self.nx) < 1 or int(self.ny) < 1 or int(self.nz) < 1:
            raise ValueError("Require nx >= 1, ny >= 1, nz >= 1")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archetype"] = "rect_waveguide_iris"
        d["iris_positions_z_m"] = list(self.iris_positions_z_m)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass(slots=True)
class DielectricLayerSpec:
    """One horizontal dielectric or air layer in a multilayer planar RF stackup."""

    name: str
    thickness_m: float
    eps_r: float = 1.0
    tan_delta: float = 0.0
    n_sublayers: int = 2
    tag: int = 2

    def __post_init__(self) -> None:
        _require_pos_finite(self.thickness_m, "thickness_m")
        _require_pos_finite(self.eps_r, "eps_r")
        _require_nonneg_finite(self.tan_delta, "tan_delta")
        if int(self.n_sublayers) < 1:
            raise ValueError("n_sublayers must be >= 1")


@dataclass(slots=True)
class MultilayerMicrostripSpec:
    """Archetype 2: Multilayer 17-35 um thin-copper microstrip or suspended stripline."""

    w_trace_m: float = 0.001113
    sub_h_m: float = 0.000508
    length_m: float = 0.015
    copper_thickness_m: float = 17.0e-6  # 0.5 oz copper (17 um); 35 um = 1 oz
    eps_r_sub: float = 3.66
    tan_delta_sub: float = 0.0037
    x_half_m: float = 0.0055
    air_h_top_m: float = 0.0035
    air_h_bot_m: float = 0.0  # > 0 yields suspended stripline / SISL
    nx_side: int = 3
    nx_trace: int = 4
    ny_sub: int = 2
    ny_air_top: int = 3
    ny_air_bot: int = 2
    nz: int = 10
    side_top_bc: Literal["pec", "abc"] = "pec"
    sibc_sigma: float | None = None
    extra_sub_layers: tuple[DielectricLayerSpec, ...] = ()
    z_ref_ohm: float | None = None
    name: str = "multilayer_microstrip"

    def __post_init__(self) -> None:
        _require_pos_finite(self.w_trace_m, "w_trace_m")
        _require_pos_finite(self.sub_h_m, "sub_h_m")
        _require_pos_finite(self.length_m, "length_m")
        _require_nonneg_finite(self.copper_thickness_m, "copper_thickness_m")
        _require_pos_finite(self.eps_r_sub, "eps_r_sub")
        _require_nonneg_finite(self.tan_delta_sub, "tan_delta_sub")
        _require_pos_finite(self.x_half_m, "x_half_m")
        _require_pos_finite(self.air_h_top_m, "air_h_top_m")
        _require_nonneg_finite(self.air_h_bot_m, "air_h_bot_m")
        if 0.5 * float(self.w_trace_m) >= float(self.x_half_m):
            raise ValueError(
                f"w_trace_m/2 ({0.5 * float(self.w_trace_m)}) must be < x_half_m ({self.x_half_m})"
            )
        if self.sibc_sigma is not None:
            _require_pos_finite(self.sibc_sigma, "sibc_sigma")
        if self.z_ref_ohm is not None:
            _require_pos_finite(self.z_ref_ohm, "z_ref_ohm")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archetype"] = "multilayer_microstrip"
        d["extra_sub_layers"] = [asdict(ly) for ly in self.extra_sub_layers]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass(slots=True)
class CoaxOGridSpec:
    """Archetype 3: CFD butterfly O-Grid coaxial line or package via."""

    r_inner_m: float = 0.00050
    r_outer_m: float = 0.001675  # ~50 Ohm with PTFE eps_r = 2.1
    length_m: float = 0.015
    eps_r: float = 2.1
    tan_delta: float = 0.0002
    n_radial: int = 3
    n_theta_per_quad: int = 4
    n_z: int = 6
    radial_grading: float = 1.18
    include_center_post: bool = False
    r_core_frac: float = 0.45
    sibc_sigma: float | None = None
    z_ref_ohm: float | None = None
    name: str = "coax_ogrid"

    def __post_init__(self) -> None:
        _require_pos_finite(self.r_inner_m, "r_inner_m")
        _require_pos_finite(self.r_outer_m, "r_outer_m")
        if float(self.r_inner_m) >= float(self.r_outer_m):
            raise ValueError(
                f"r_inner_m ({self.r_inner_m}) must be < r_outer_m ({self.r_outer_m})"
            )
        _require_pos_finite(self.length_m, "length_m")
        _require_pos_finite(self.eps_r, "eps_r")
        _require_nonneg_finite(self.tan_delta, "tan_delta")
        _require_pos_finite(self.radial_grading, "radial_grading")
        _require_pos_finite(self.r_core_frac, "r_core_frac")
        if self.sibc_sigma is not None:
            _require_pos_finite(self.sibc_sigma, "sibc_sigma")
        if self.z_ref_ohm is not None:
            _require_pos_finite(self.z_ref_ohm, "z_ref_ohm")

    def analytic_z0_ohm(self) -> float:
        eta0 = 376.730313668
        return float(
            (eta0 / (2.0 * np.pi * np.sqrt(self.eps_r))) * np.log(self.r_outer_m / self.r_inner_m)
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archetype"] = "coax_ogrid"
        d["analytic_z0_ohm"] = self.analytic_z0_ohm()
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass(slots=True)
class RectPatchAntennaSpec:
    """Archetype 4: 3D microstrip rectangular patch antenna (open ABC/UPML + Huygens box)
    or shielded patch resonator cavity variant (`enclosure_kind="cavity"`).

    Coordinate convention (standard antenna coordinates):
    - X: resonant patch length `L` (E-plane, radiating edges at `x = +/- L/2`)
    - Y: non-resonant patch width `W` (H-plane, edges at `y = +/- W/2`)
    - Z: broadside radiation axis (`+z` = theta = 0 deg):
      * Ground plane at `z = 0` (finite PEC sheet over substrate footprint)
      * Dielectric substrate in `z in [0, sub_h_m]`
      * Copper patch at `z = sub_h_m` (optionally extruded copper thickness)
      * Vertical lumped probe feed at `x = feed_x_m`, `y in [-w_f/2, +w_f/2]`, `z in [0, h]`
      * Airbox surrounding patch, substrate, and ground plane on all 6 sides with ABC/UPML +
        closed free-space Huygens NTFF surface tag (`tag = 20`)
    """

    patch_length_m: float = 0.00781  # ~10 GHz on RO4350B (er=3.48, h=0.762mm)
    patch_width_m: float = 0.01002
    sub_h_m: float = 0.000762
    eps_r: float = 3.48
    tan_delta: float = 0.0037
    sub_margin_m: float = 0.0040  # Substrate + ground plane overhang around patch
    air_margin_xy_m: float = 0.0075  # >= lambda0/4 air clearance outside substrate
    air_top_m: float = 0.0090  # >= 0.30*lambda0 broadside air above patch
    air_bot_m: float = 0.0045  # Air below finite ground plane (keeps Huygens box in air!)
    feed_inset_from_edge_m: float | None = None  # None -> auto Balanis 50-Ohm inset
    feed_width_m: float = 0.0008
    z_ref_ohm: float = 50.0
    copper_thickness_m: float = 0.0
    sibc_sigma: float | None = None
    enclosure_kind: Literal["abc", "upml", "cavity", "febi"] = "abc"
    n_patch_x: int = 4
    n_patch_y: int = 4
    n_sub_z: int = 1
    n_air_xy: int = 2
    n_air_top: int = 3
    n_air_bot: int = 1
    name: str = "rect_patch_antenna"
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_pos_finite(self.patch_length_m, "patch_length_m")
        _require_pos_finite(self.patch_width_m, "patch_width_m")
        _require_pos_finite(self.sub_h_m, "sub_h_m")
        _require_pos_finite(self.eps_r, "eps_r")
        _require_nonneg_finite(self.tan_delta, "tan_delta")
        _require_pos_finite(self.sub_margin_m, "sub_margin_m")
        _require_pos_finite(self.air_margin_xy_m, "air_margin_xy_m")
        _require_pos_finite(self.air_top_m, "air_top_m")
        _require_pos_finite(self.air_bot_m, "air_bot_m")
        _require_pos_finite(self.feed_width_m, "feed_width_m")
        _require_pos_finite(self.z_ref_ohm, "z_ref_ohm")
        _require_nonneg_finite(self.copper_thickness_m, "copper_thickness_m")
        if self.feed_inset_from_edge_m is not None:
            _require_nonneg_finite(self.feed_inset_from_edge_m, "feed_inset_from_edge_m")
        if self.sibc_sigma is not None:
            _require_pos_finite(self.sibc_sigma, "sibc_sigma")

    def resolved_feed_x_m(self) -> float:
        """Signed X coordinate of the probe feed (between `-L/2` and `0`)."""
        if self.feed_inset_from_edge_m is not None:
            inset = float(
                np.clip(
                    self.feed_inset_from_edge_m,
                    0.05 * self.patch_length_m,
                    0.48 * self.patch_length_m,
                )
            )
        else:
            from rfauto_helm.fem.mesh_gold_ref import patch_antenna_cavity_reference

            ref0 = patch_antenna_cavity_reference(
                self.patch_length_m, self.patch_width_m, self.sub_h_m, self.eps_r, feed_inset_m=0.0
            )
            ratio = float(np.clip(self.z_ref_ohm / max(ref0.r_in_edge_ohm, 1e-12), 0.02, 0.98))
            inset = (self.patch_length_m / np.pi) * float(np.arccos(np.sqrt(ratio)))
        return -0.5 * self.patch_length_m + inset

    def design_wavelength_m(self) -> float:
        from rfauto_helm.fem.mesh_gold_ref import patch_antenna_cavity_reference

        ref = patch_antenna_cavity_reference(
            self.patch_length_m, self.patch_width_m, self.sub_h_m, self.eps_r
        )
        return C0_M_PER_S / ref.f0_hz

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archetype"] = "rect_patch_antenna"
        d["resolved_feed_x_m"] = self.resolved_feed_x_m()
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


__all__ = [
    "CoaxOGridSpec",
    "DielectricLayerSpec",
    "MultilayerMicrostripSpec",
    "RectPatchAntennaSpec",
    "RectWaveguideIrisSpec",
    "compute_rf_graded_coords",
]
