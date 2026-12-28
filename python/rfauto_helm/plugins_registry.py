"""Modular plugin registry and read-only detector matching 1:1 to real wired solver code.

Design contract:
- Every registered plugin maps directly to live solver code wired into CLI/MCP/runtime paths.
- Universal optimizations that benefit every EM device default to ``True``.
- Device-specific or workflow-specific accelerators default to ``False`` (explicit opt-in).
- ``recommend_plugins(problem)`` is a pure read-only detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

PluginCategory = Literal["universal", "specialized"]


@dataclass(slots=True, frozen=True)
class PluginDescriptor:
    """Metadata describing a universal default-ON or specialized opt-in acceleration plugin."""

    name: str
    category: PluginCategory
    default_enabled: bool
    summary: str
    when_to_enable: str
    potential_overhead: str


PLUGIN_REGISTRY: dict[str, PluginDescriptor] = {
    "fast_sparse_waveport": PluginDescriptor(
        name="fast_sparse_waveport",
        category="universal",
        default_enabled=True,
        summary="Sparse shift-invert 2D p=2 waveport eigensolver with cross-section dedup.",
        when_to_enable="Always recommended for any 3D device with waveports.",
        potential_overhead="Negligible; falls back to dense Schur eigensolver when n_fv <= 120.",
    ),
    "multimode_bordered_waveport": PluginDescriptor(
        name="multimode_bordered_waveport",
        category="universal",
        default_enabled=True,
        summary="Sparse bordered rank-1 multi-mode waveport coupling (zero dense fill).",
        when_to_enable="Always recommended for waveguide, SISL, microstrip, and SIW ports.",
        potential_overhead="One trailing scalar DOF per port-mode.",
    ),
    "p2_mirror_symmetry_folding": PluginDescriptor(
        name="p2_mirror_symmetry_folding",
        category="universal",
        default_enabled=True,
        summary="Algebraically gated 1/2/3-plane PEC/PMC parity folding for 3D p=2 Nedelec FEM.",
        when_to_enable="Safe for all meshes: checks S_m^T A_q S_m == A_q (<= 1e-10) first.",
        potential_overhead="Negligible; handles asymmetric multi-port excitations exactly.",
    ),
    "rust_p2_topology_axpby": PluginDescriptor(
        name="rust_p2_topology_axpby",
        category="universal",
        default_enabled=True,
        summary="Portable Rust rayon p=2 topology extraction, CSR slicing & split-SoA axpby.",
        when_to_enable="Always enabled when the portable _helm_core extension is installed.",
        potential_overhead="Zero; deterministic parity <= 1e-12 vs NumPy/SciPy golden reference.",
    ),
    "guarded_fp32_anchor_auto": PluginDescriptor(
        name="guarded_fp32_anchor_auto",
        category="universal",
        default_enabled=True,
        summary="Auto complex64 anchor factorization + FP64 IR with automatic complex128 fallback.",
        when_to_enable="Auto-engaged at >= 40k DOFs when anchor_precision='auto'.",
        potential_overhead="Zero below 40k DOFs; promotes to complex128 if 3 IR steps miss tol.",
    ),
    "goal_oriented_dwr_amr": PluginDescriptor(
        name="goal_oriented_dwr_amr",
        category="specialized",
        default_enabled=False,
        summary=(
            "Conforming 3D NVB mesh refinement guided by cascadic p=1->p=2 reciprocal DWR "
            "(zero extra LU on A^T=A)."
        ),
        when_to_enable="Multi-pass adaptive refinement targeting S-parameter accuracy near peaks.",
        potential_overhead="Adds a coarse p=1 screening solve and conforming NVB refinement pass.",
    ),
    "huray_conductor_loss": PluginDescriptor(
        name="huray_conductor_loss",
        category="specialized",
        default_enabled=False,
        summary="Huray snowball surface roughness and finite-thickness coth conductor impedance.",
        when_to_enable="mmWave PCB/SISL/packaging traces with rough copper or sub-skin thickness.",
        potential_overhead="Negligible; requires measured/process snowball geometry parameters.",
    ),
    "radiation_ntff_3d": PluginDescriptor(
        name="radiation_ntff_3d",
        category="specialized",
        default_enabled=False,
        summary="3D Huygens-box NTFF far-field, directivity, realized gain, and axial ratio.",
        when_to_enable="Antennas, phased arrays, and radiating open enclosures.",
        potential_overhead="Surface equivalence extraction and angular grid integration.",
    ),
    "layout_neutral_bridge": PluginDescriptor(
        name="layout_neutral_bridge",
        category="specialized",
        default_enabled=False,
        summary=(
            "Clean-room GDSII/OASIS/KiCad/IPC-2581/Gerber/DXF -> LayoutDesignIR -> spade 2D CDT "
            "+ Dompierre 3D extrusion."
        ),
        when_to_enable="PCB/IC/package stackup import without embedding any CAD/GPL kernel.",
        potential_overhead="IR parsing, Voronoi medial sizing, and conforming 3D extrusion time.",
    ),
    "adaptive_hp_local": PluginDescriptor(
        name="adaptive_hp_local",
        category="specialized",
        default_enabled=False,
        summary="Conformal hybrid p=1/p=2 H(curl) subsystem slicing around hot tetrahedra.",
        when_to_enable="Large 3D models where high field gradients localize in small regions.",
        potential_overhead="Subspace slicing overhead; negligible benefit on tiny meshes.",
    ),
    "curved_isoparametric_tet": PluginDescriptor(
        name="curved_isoparametric_tet",
        category="specialized",
        default_enabled=False,
        summary="10-node isoparametric curved quadratic tetrahedra with exact Piola mapping.",
        when_to_enable="Circular vias, coaxial lines, and cylindrical/spherical cavities.",
        potential_overhead="Positive-weight 24-pt order-6 quadrature and curved Jacobian per tet.",
    ),
    "febi_radiation_truncation": PluginDescriptor(
        name="febi_radiation_truncation",
        category="specialized",
        default_enabled=False,
        summary="Full-vector tangential RWG FE-BI & rayon octree ACA/H2 radiation truncation.",
        when_to_enable="Open antennas and radiating packages replacing thick air boxes/PML.",
        potential_overhead="Boundary integral assembly and ACA octree compression.",
    ),
    "nonlinear_dispersive_eigen": PluginDescriptor(
        name="nonlinear_dispersive_eigen",
        category="specialized",
        default_enabled=False,
        summary="Sparse Krylov-CORK & contour FEAST nonlinear dispersive/lossy eigensolver.",
        when_to_enable="Extracting complex f_0 and loaded/unloaded Q with dispersive/SIBC ops.",
        potential_overhead="Rational linearization or contour solves proportional to mode count.",
    ),
    "prism_2p5d_board_solver": PluginDescriptor(
        name="prism_2p5d_board_solver",
        category="specialized",
        default_enabled=False,
        summary=(
            "Board-level 2.5D conforming triangular prism FEM with Snap-Rounding, Voronoi LFS, "
            "dual-sided GSTC copper, Ruiz c32/c64 GMRES-IR, zero-extra-solve adjoint, and etch "
            "corner sweeps."
        ),
        when_to_enable=(
            "Planar RF/mmWave PCBs, striplines, microstrips, and coupled planar filters."
        ),
        potential_overhead="Extruded 2.5D prism topology specialized for layered planar boards.",
    ),
    "affine_rational_krylov_rom": PluginDescriptor(
        name="affine_rational_krylov_rom",
        category="specialized",
        default_enabled=False,
        summary=(
            "DC-anchored real-orthogonal affine rational Krylov sweep with exact r x r Gram/QR "
            "full-order residual, Complex Poynting audit, and passive SPICE .subckt export."
        ),
        when_to_enable="0 Hz-to-mmWave dispersive sweeps and opt-in transient SPICE macromodels.",
        potential_overhead=(
            "Projects affine real blocks onto V_real and runs Gram/Poynting/Hamiltonian checks."
        ),
    ),
    "piecewise_harmonic_balance": PluginDescriptor(
        name="piecewise_harmonic_balance",
        category="specialized",
        default_enabled=False,
        summary=(
            "Clean-room multi-port Piecewise Harmonic Balance (1-tone & 2-tone quasi-periodic, "
            "OSDI v0.3/v0.4, Doherty/balanced PA, autonomous OSC) with Load-Pull & adjoint."
        ),
        when_to_enable="Nonlinear RF PAs, mixers, multipliers, P1dB/PAE/IMD3 & layout adjoints.",
        potential_overhead="Evaluates Y_EM(k*omega_0) at k=0..H and runs compact dense HB Newton.",
    ),
    "pixel_schur_3d": PluginDescriptor(
        name="pixel_schur_3d",
        category="specialized",
        default_enabled=False,
        summary=(
            "Exact 3D Local Patch & Differentiable Pixel Schur reanalysis engine for "
            "reconfigurable irises, pixelated filters, and etch-robust topology optimization."
        ),
        when_to_enable="Binary pixel mask sweeps or continuous SIMP topology design in 3D FEM.",
        potential_overhead="Precomputes background Green's operator G_pp/G_pb at anchor freqs.",
    ),
    "electro_thermal": PluginDescriptor(
        name="electro_thermal",
        category="specialized",
        default_enabled=False,
        summary=(
            "Same-mesh pure-Rust P1 steady/transient thermal conduction + Robin convection "
            "coupled with ALE thermal expansion and EM dielectric/conductor loss projection."
        ),
        when_to_enable="High-power RF cavities, filters, and packages needing delta-f0(T) drift.",
        potential_overhead=(
            "Assembles P1 thermal stiffness and optional fixed-point EM-thermal loop."
        ),
    ),
    "ddm_3d": PluginDescriptor(
        name="ddm_3d",
        category="specialized",
        default_enabled=False,
        summary=(
            "3D Domain Decomposition (SubdomainSchur3D, ORAS-GenEO with Rust rayon pool & "
            "symmetric GS smoother, and iSAM2-style EliminationTreeSchur3D)."
        ),
        when_to_enable="Large multi-subdomain 3D FEM problems or localized dirty-leaf updates.",
        potential_overhead="Subdomain overlap/interface setup and GenEO coarse-space extraction.",
    ),
}


@dataclass(slots=True)
class ProblemDescriptor:
    """Lightweight description passed to the read-only plugin recommendation detector."""

    min_freq_hz: float = 1.0e9
    max_freq_hz: float = 10.0e9
    is_radiating_open: bool = False
    has_array_elements: bool = False
    high_power_watts: float = 0.0
    is_multilayer_package: bool = False
    has_rough_conductors: bool = False
    needs_amr: bool = False
    needs_local_hp: bool = False
    has_curved_geometry: bool = False
    needs_dispersive_eigen: bool = False
    is_planar_board: bool = False
    needs_dc_to_ghz_spice_rom: bool = False
    has_nonlinear_devices: bool = False


@dataclass(slots=True)
class PluginRecommendation:
    """Detector output explaining which specialized opt-in plugins match a problem."""

    universal_defaults: list[str]
    recommended_specialized: list[str]
    reasons: dict[str, str] = field(default_factory=dict)


def recommend_plugins(problem: ProblemDescriptor) -> PluginRecommendation:
    """Inspect a ``ProblemDescriptor`` and suggest opt-in plugins without mutating state."""
    universal = [
        name for name, desc in PLUGIN_REGISTRY.items() if desc.category == "universal"
    ]
    rec: list[str] = []
    reasons: dict[str, str] = {}

    if problem.needs_amr:
        rec.append("goal_oriented_dwr_amr")
        reasons["goal_oriented_dwr_amr"] = "Adaptive mesh refinement requested for target accuracy."
    if problem.has_rough_conductors or problem.max_freq_hz >= 20.0e9:
        rec.append("huray_conductor_loss")
        reasons["huray_conductor_loss"] = (
            "Rough or mmWave conductors benefit from Huray snowball/finite-thickness loss model."
        )
    if problem.is_radiating_open or problem.has_array_elements:
        rec.append("radiation_ntff_3d")
        reasons["radiation_ntff_3d"] = (
            "Open radiating or antenna array structure needs Huygens NTFF far-field evaluation."
        )
    if problem.is_multilayer_package:
        rec.append("layout_neutral_bridge")
        reasons["layout_neutral_bridge"] = (
            "Multi-layer stackup import uses clean-room neutral Layout IR bridge."
        )
    if problem.needs_local_hp:
        rec.append("adaptive_hp_local")
        reasons["adaptive_hp_local"] = (
            "Localized steep field gradients benefit from conformal hybrid p=1/p=2 slicing."
        )
    if problem.has_curved_geometry:
        rec.append("curved_isoparametric_tet")
        reasons["curved_isoparametric_tet"] = (
            "Curved cylindrical/spherical walls benefit from 10-node isoparametric tets."
        )
    if problem.is_radiating_open:
        rec.append("febi_radiation_truncation")
        reasons["febi_radiation_truncation"] = (
            "Open radiating enclosure benefits from exact RWG FE-BI Green's boundary truncation."
        )
    if problem.needs_dispersive_eigen:
        rec.append("nonlinear_dispersive_eigen")
        reasons["nonlinear_dispersive_eigen"] = (
            "Dispersive or lossy modal extraction uses sparse Krylov-CORK / FEAST eigensolver."
        )
    if problem.is_planar_board or problem.is_multilayer_package:
        rec.append("prism_2p5d_board_solver")
        reasons["prism_2p5d_board_solver"] = (
            "Planar layered board/package stackups match 2.5D prism FEM with dual-sided GSTC."
        )
    if problem.needs_dc_to_ghz_spice_rom or problem.min_freq_hz < 10.0e6:
        rec.append("affine_rational_krylov_rom")
        reasons["affine_rational_krylov_rom"] = (
            "Broadband DC/kHz-to-GHz dispersive sweeps / opt-in SPICE ROMs match affine Krylov."
        )
    if problem.has_nonlinear_devices or problem.high_power_watts >= 1.0:
        rec.append("piecewise_harmonic_balance")
        reasons["piecewise_harmonic_balance"] = (
            "Active/nonlinear or high-power PA/mixer circuits match DC-anchored Piecewise HB."
        )

    return PluginRecommendation(
        universal_defaults=universal,
        recommended_specialized=rec,
        reasons=reasons,
    )


__all__ = [
    "PLUGIN_REGISTRY",
    "PluginCategory",
    "PluginDescriptor",
    "PluginRecommendation",
    "ProblemDescriptor",
    "recommend_plugins",
]
