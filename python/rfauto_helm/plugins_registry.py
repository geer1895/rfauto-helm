"""Modular plugin registry, universal-default feature flags, lazy plugin loader, and detector.

Design contract:
- Universal optimizations that benefit every EM device default to ``True``.
- Device-specific or workflow-specific accelerators default to ``False`` (explicit opt-in) so
  unrelated devices never pay cold-start overhead or risk adverse behavior.
- ``recommend_plugins(problem)`` is a pure read-only detector: it proposes which opt-in plugins
  match a described problem without mutating global defaults.
- ``load_plugin(name)`` lazily imports and returns the concrete runtime module(s) backing a
  registered plugin (zero eager GPU/MKL import tax at package import time).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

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
    "p2_hierarchical_self_audit": PluginDescriptor(
        name="p2_hierarchical_self_audit",
        category="universal",
        default_enabled=True,
        summary="Zero-extra-solve order-2 hierarchical electric-energy ratio self-audit.",
        when_to_enable="Available after any 3D p=2 solve to check mesh adequacy.",
        potential_overhead="Sub-millisecond post-solve element loop.",
    ),
    "goal_oriented_dwr_amr": PluginDescriptor(
        name="goal_oriented_dwr_amr",
        category="specialized",
        default_enabled=False,
        summary=(
            "Conforming 3D NVB mesh refinement guided by cascadic p=1->p=2 reciprocal DWR "
            "(zero extra LU on A^T=A) and p=2 primal+adjoint DWR indicators."
        ),
        when_to_enable="Multi-pass adaptive refinement targeting S-parameter accuracy near peaks.",
        potential_overhead="Adds a coarse p=1 screening solve and conforming NVB refinement pass.",
    ),
    "implicit_krylov_schur_ddm": PluginDescriptor(
        name="implicit_krylov_schur_ddm",
        category="specialized",
        default_enabled=False,
        summary="Matrix-free Krylov-Schur subdomain DDM avoiding dense Gamma x Gamma blocks.",
        when_to_enable="Large multi-subdomain 3D meshes or repeated single-subdomain edits.",
        potential_overhead="Slower than monolithic MKL PARDISO on small (<15k DOF) meshes.",
    ),
    "differentiable_pixel_topology": PluginDescriptor(
        name="differentiable_pixel_topology",
        category="specialized",
        default_enabled=False,
        summary="Continuous surface-admittance SIMP relaxation with zero-3D-solve pixel gradients.",
        when_to_enable="Pixelated filters, tunable irises, metasurfaces, and RIS inverse design.",
        potential_overhead="Precomputes background Green's operator G_pp over tunable patch DOFs.",
    ),
    "low_freq_stabilization": PluginDescriptor(
        name="low_freq_stabilization",
        category="specialized",
        default_enabled=False,
        summary="Mixed E-phi divergence-constrained FEM stable down to DC/kHz.",
        when_to_enable="DC-to-GHz packaging, PDN, interconnects, and broadband SI/PI sweeps.",
        potential_overhead="Adds scalar nodal potential DOFs unnecessary for pure microwave bands.",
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
        summary="3D Huygens-box NTFF far-field, directivity, axial ratio, and array active S.",
        when_to_enable="Antennas, phased arrays, and beam-steering RIS metasurfaces.",
        potential_overhead="Surface equivalence extraction and angular grid integration.",
    ),
    "electro_thermal_ale_coupling": PluginDescriptor(
        name="electro_thermal_ale_coupling",
        category="specialized",
        default_enabled=False,
        summary="Same-mesh Rust P1 steady-state thermal solve + ALE-CBF drift with zero remeshing.",
        when_to_enable="High-power filters, PAs, and packages where self-heating shifts f0.",
        potential_overhead="Adds a thermal Poisson solve and vertex morphing pass.",
    ),
    "layout_neutral_bridge": PluginDescriptor(
        name="layout_neutral_bridge",
        category="specialized",
        default_enabled=False,
        summary=(
            "Clean-room GDSII/OASIS/KiCad -> LayoutDesignIR -> spade 2D CDT + Voronoi LFS "
            "Step-0 sizing + Dompierre 3D extrusion."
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
    "scalable_ams_preconditioner": PluginDescriptor(
        name="scalable_ams_preconditioner",
        category="specialized",
        default_enabled=False,
        summary="Additive Hiptmair-Xu Auxiliary-Space Maxwell preconditioner (AMS-lite).",
        when_to_enable="Memory-constrained iterative H(curl) solves where LU fill dominates.",
        potential_overhead="Builds nodal scalar and vector coarse solves.",
    ),
    "gsm_brick_cache": PluginDescriptor(
        name="gsm_brick_cache",
        category="specialized",
        default_enabled=False,
        summary="Disk-backed multi-mode GSM brick cache (.npz/.json) with Redheffer star cascade.",
        when_to_enable="Modular filters, waveguide irises, vias, and repeated array blocks.",
        potential_overhead="Disk serialization and frequency-grid matching checks.",
    ),
    "curved_isoparametric_tet": PluginDescriptor(
        name="curved_isoparametric_tet",
        category="specialized",
        default_enabled=False,
        summary="10-node isoparametric curved quadratic tetrahedra with exact Piola mapping.",
        when_to_enable="Circular vias, coaxial lines, and cylindrical/spherical cavities.",
        potential_overhead="11-point quadrature and curved Jacobian evaluation per tet.",
    ),
    "oras_robin_ddm_3d": PluginDescriptor(
        name="oras_robin_ddm_3d",
        category="specialized",
        default_enabled=False,
        summary="Optimized Robin-damped Schwarz interface DDM eliminating cavity resonances.",
        when_to_enable="Large multi-wavelength 3D domains where Dirichlet Schur stalls.",
        potential_overhead="Subdomain factoring & outer GMRES iterations.",
    ),
    "blr_interface_precond": PluginDescriptor(
        name="blr_interface_precond",
        category="specialized",
        default_enabled=False,
        summary="Block Low-Rank SVD compressed interface Schur preconditioner with FP64 GMRES.",
        when_to_enable="Large dense separator Schur blocks in multi-subdomain 3D solves.",
        potential_overhead="SVD compression overhead on small (<100) interfaces.",
    ),
    "febi_radiation_truncation": PluginDescriptor(
        name="febi_radiation_truncation",
        category="specialized",
        default_enabled=False,
        summary="3D FE-BI exterior free-space Green's function & ACA/H2 radiation truncation.",
        when_to_enable="Open antennas and radiating packages replacing thick air boxes/PML.",
        potential_overhead="Boundary integral assembly and ACA octree compression.",
    ),
    "epr_loss_analysis": PluginDescriptor(
        name="epr_loss_analysis",
        category="specialized",
        default_enabled=False,
        summary="Energy Participation Ratio (EPR) and loss-limited dielectric Q_diel extraction.",
        when_to_enable="High-Q dielectric resonators and material loss budget breakdown.",
        potential_overhead="Post-solve 4-point Keast element quadrature loop.",
    ),
    "nonlinear_dispersive_eigen": PluginDescriptor(
        name="nonlinear_dispersive_eigen",
        category="specialized",
        default_enabled=False,
        summary="Chebyshev-linearized CORK-style nonlinear dispersive/lossy cavity eigensolver.",
        when_to_enable="Extracting complex f_0 and unloaded Q_u with dispersive/SIBC operators.",
        potential_overhead="Block colleague linearization proportional to polynomial degree.",
    ),
    "broadband_ephi_p2_gauge": PluginDescriptor(
        name="broadband_ephi_p2_gauge",
        category="specialized",
        default_enabled=False,
        summary="Order-2 mixed E-phi divergence-stabilized FEM eliminating low-freq breakdown.",
        when_to_enable="Broadband kHz/MHz-to-GHz packaging, PDN, and SI/PI full-wave sweeps.",
        potential_overhead="Adds scalar nodal Lagrange multiplier DOFs.",
    ),
    "prism_2p5d_board_solver": PluginDescriptor(
        name="prism_2p5d_board_solver",
        category="specialized",
        default_enabled=False,
        summary=(
            "Board-level 2.5D conforming triangular prism FEM with Snap-Rounding, Voronoi LFS, "
            "electrostatic prior, dual-sided GSTC copper, Ruiz c32/c64 GMRES-IR, zero-extra-solve "
            "adjoint attribution, DRC+ALE-CBF guard, homotopy damping, and 3-corner etch Minimax."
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
            "full-order residual, Loewner/passivity anchor selection, fixed-topology V_real prefix "
            "reuse, Complex Poynting audit, and opt-in passive G-C SPICE .subckt export."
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
            "Clean-room multi-port Piecewise Harmonic Balance (1-tone & 2-tone quasi-periodic) "
            "coupling DC-anchored Y_EM(k*omega_0) to Shockley diode & Angelov HEMT models via "
            "Source Stepping + Damped Newton + Guarded Anderson + 1-solve layout adjoint."
        ),
        when_to_enable="Nonlinear RF PAs, mixers, multipliers, P1dB/PAE/IMD3 & layout adjoints.",
        potential_overhead="Evaluates Y_EM(k*omega_0) at k=0..H and runs compact dense HB Newton.",
    ),
}


def load_plugin(name: str) -> dict[str, Any]:
    """Lazily import and return the runtime API objects implementing plugin ``name``."""
    if name not in PLUGIN_REGISTRY:
        raise ValueError(f"Unknown plugin {name!r}; valid={sorted(PLUGIN_REGISTRY)}")
    if name in ("fast_sparse_waveport", "multimode_bordered_waveport"):
        from rfauto_helm.fem import mesh_solver_3d, waveport_2d_fem

        return {"waveport_2d_fem": waveport_2d_fem, "mesh_solver_3d": mesh_solver_3d}
    if name in ("p2_mirror_symmetry_folding", "guarded_fp32_anchor_auto"):
        from rfauto_helm.solver import sweep_engine

        return {"sweep_engine": sweep_engine}
    if name == "rust_p2_topology_axpby":
        from rfauto_helm.fem import nedelec_p2_ref

        return {"nedelec_p2_ref": nedelec_p2_ref}
    if name in ("p2_hierarchical_self_audit", "goal_oriented_dwr_amr"):
        from rfauto_helm.fem import amr_nvb_ref, amr_protocol, error_estimator

        return {
            "amr_nvb_ref": amr_nvb_ref,
            "amr_protocol": amr_protocol,
            "error_estimator": error_estimator,
        }
    if name in ("implicit_krylov_schur_ddm", "oras_robin_ddm_3d", "blr_interface_precond"):
        from rfauto_helm.solver import ddm_3d

        return {"ddm_3d": ddm_3d}
    if name == "differentiable_pixel_topology":
        from rfauto_helm.solver import diff_pixel_schur, pixel_schur_3d

        return {"diff_pixel_schur": diff_pixel_schur, "pixel_schur_3d": pixel_schur_3d}
    if name in ("low_freq_stabilization", "broadband_ephi_p2_gauge"):
        from rfauto_helm.fem import low_freq_ephi

        return {"low_freq_ephi": low_freq_ephi}
    if name == "huray_conductor_loss":
        from rfauto_helm.fem import materials

        return {"materials": materials}
    if name in ("radiation_ntff_3d", "epr_loss_analysis"):
        from rfauto_helm.radiation import huygens_ntff_3d

        return {"huygens_ntff_3d": huygens_ntff_3d}
    if name == "electro_thermal_ale_coupling":
        from rfauto_helm.multiphysics import electro_thermal

        return {"electro_thermal": electro_thermal}
    if name == "layout_neutral_bridge":
        from rfauto_helm.io import layout_importers, layout_ir

        return {"layout_ir": layout_ir, "layout_importers": layout_importers}
    if name == "adaptive_hp_local":
        from rfauto_helm.fem import hybrid_p_fem

        return {"hybrid_p_fem": hybrid_p_fem}
    if name == "scalable_ams_preconditioner":
        from rfauto_helm.solver import ams_precond

        return {"ams_precond": ams_precond}
    if name == "gsm_brick_cache":
        from rfauto_helm.solver import gsm_brick_cache, gsm_cascade

        return {"gsm_brick_cache": gsm_brick_cache, "gsm_cascade": gsm_cascade}
    if name == "curved_isoparametric_tet":
        from rfauto_helm.fem import curved_tet_p2

        return {"curved_tet_p2": curved_tet_p2}
    if name == "febi_radiation_truncation":
        from rfauto_helm.radiation import febi_3d, febi_aca

        return {"febi_3d": febi_3d, "febi_aca": febi_aca}
    if name == "nonlinear_dispersive_eigen":
        from rfauto_helm.solver import nonlinear_eigen

        return {"nonlinear_eigen": nonlinear_eigen}
    if name == "prism_2p5d_board_solver":
        from rfauto_helm.fem import prism_board_solver
        from rfauto_helm.signoff import poynting_audit

        return {
            "prism_board_solver": prism_board_solver,
            "poynting_audit": poynting_audit,
        }
    if name == "affine_rational_krylov_rom":
        from rfauto_helm.io import passive_spice_rom
        from rfauto_helm.solver import affine_rational_krylov

        return {
            "affine_rational_krylov": affine_rational_krylov,
            "passive_spice_rom": passive_spice_rom,
        }
    if name == "piecewise_harmonic_balance":
        from rfauto_helm.solver import piecewise_hb

        return {"piecewise_hb": piecewise_hb}
    raise ValueError(f"No loader bound for plugin {name!r}")


@dataclass(slots=True)
class AccelerationFlags:
    """Feature switches separating universal default-ON engines from opt-in specialized plugins."""

    # Universal defaults (ON for every device)
    fast_sparse_waveport: bool = True
    multimode_bordered_waveport: bool = True
    p2_mirror_symmetry_folding: bool = True
    rust_p2_topology_axpby: bool = True
    guarded_fp32_anchor_auto: bool = True
    p2_hierarchical_self_audit: bool = True

    # Specialized opt-in plugins (strictly OFF by default)
    goal_oriented_dwr_amr: bool = False
    implicit_krylov_schur_ddm: bool = False
    differentiable_pixel_topology: bool = False
    low_freq_stabilization: bool = False
    huray_conductor_loss: bool = False
    radiation_ntff_3d: bool = False
    electro_thermal_ale_coupling: bool = False
    layout_neutral_bridge: bool = False
    adaptive_hp_local: bool = False
    scalable_ams_preconditioner: bool = False
    gsm_brick_cache: bool = False
    curved_isoparametric_tet: bool = False
    oras_robin_ddm_3d: bool = False
    blr_interface_precond: bool = False
    febi_radiation_truncation: bool = False
    epr_loss_analysis: bool = False
    nonlinear_dispersive_eigen: bool = False
    broadband_ephi_p2_gauge: bool = False
    prism_2p5d_board_solver: bool = False
    affine_rational_krylov_rom: bool = False
    piecewise_harmonic_balance: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {f.name: bool(getattr(self, f.name)) for f in fields(self)}

    def enabled_specialized(self) -> list[str]:
        return [
            name
            for name, desc in PLUGIN_REGISTRY.items()
            if desc.category == "specialized" and bool(getattr(self, name))
        ]

    def with_enabled(self, *names: str) -> AccelerationFlags:
        """Return a new ``AccelerationFlags`` copy with the requested plugin names enabled."""
        data = self.to_dict()
        for nm in names:
            if nm not in PLUGIN_REGISTRY:
                raise ValueError(f"Unknown plugin {nm!r}; valid={sorted(PLUGIN_REGISTRY)}")
            data[nm] = True
        return AccelerationFlags(**data)


@dataclass(slots=True)
class ProblemDescriptor:
    """Lightweight description passed to the read-only plugin recommendation detector."""

    min_freq_hz: float = 1.0e9
    max_freq_hz: float = 10.0e9
    has_tunable_pixels: bool = False
    is_radiating_open: bool = False
    has_array_elements: bool = False
    high_power_watts: float = 0.0
    is_multilayer_package: bool = False
    n_dofs_estimate: int = 0
    has_rough_conductors: bool = False
    needs_amr: bool = False
    needs_local_hp: bool = False
    needs_ams_precond: bool = False
    has_repeated_blocks: bool = False
    has_curved_geometry: bool = False
    needs_ddm_interface_precond: bool = False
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

    def apply_to_flags(self, base: AccelerationFlags | None = None) -> AccelerationFlags:
        """Explicitly construct an ``AccelerationFlags`` enabling all recommended plugins."""
        flags = base if base is not None else AccelerationFlags()
        return flags.with_enabled(*self.recommended_specialized)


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
    if problem.n_dofs_estimate >= 50_000:
        rec.append("implicit_krylov_schur_ddm")
        reasons["implicit_krylov_schur_ddm"] = (
            f"Estimated DOF count ({problem.n_dofs_estimate}) justifies matrix-free Krylov DDM."
        )
    if problem.has_tunable_pixels:
        rec.append("differentiable_pixel_topology")
        reasons["differentiable_pixel_topology"] = (
            "Tunable binary pixel/iris topology matches zero-3D-solve adjoint Schur gradients."
        )
    if problem.min_freq_hz < 10.0e6:
        rec.append("low_freq_stabilization")
        reasons["low_freq_stabilization"] = (
            f"Low start frequency ({problem.min_freq_hz:.3g} Hz < 10 MHz) benefits from E-phi."
        )
    if problem.has_rough_conductors or problem.max_freq_hz >= 20.0e9:
        rec.append("huray_conductor_loss")
        reasons["huray_conductor_loss"] = (
            "Rough or mmWave conductors benefit from Huray snowball/finite-thickness loss model."
        )
    if problem.is_radiating_open or problem.has_array_elements:
        rec.append("radiation_ntff_3d")
        reasons["radiation_ntff_3d"] = (
            "Open radiating or phased-array/RIS structure needs Huygens NTFF and active scan S."
        )
    if problem.high_power_watts >= 1.0:
        rec.append("electro_thermal_ale_coupling")
        reasons["electro_thermal_ale_coupling"] = (
            f"High RF power ({problem.high_power_watts:.2f} W) may induce thermal frequency drift."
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
    if problem.needs_ams_precond:
        rec.append("scalable_ams_preconditioner")
        reasons["scalable_ams_preconditioner"] = (
            "Memory-bound iterative H(curl) solves benefit from Hiptmair-Xu AMS-lite."
        )
    if problem.has_repeated_blocks:
        rec.append("gsm_brick_cache")
        reasons["gsm_brick_cache"] = (
            "Repeated building blocks reuse disk-cached GSM bricks via Redheffer cascade."
        )
    if problem.has_curved_geometry:
        rec.append("curved_isoparametric_tet")
        reasons["curved_isoparametric_tet"] = (
            "Curved cylindrical/spherical walls benefit from 10-node isoparametric tets."
        )
    if problem.n_dofs_estimate >= 50_000 or problem.needs_ddm_interface_precond:
        rec.append("oras_robin_ddm_3d")
        reasons["oras_robin_ddm_3d"] = (
            "Large 3D subdomain sweeps benefit from overlapping Robin Schwarz (ORAS) DDM."
        )
        rec.append("blr_interface_precond")
        reasons["blr_interface_precond"] = (
            "Dense DDM interface blocks benefit from block low-rank (BLR) SVD preconditioning."
        )
    if problem.is_radiating_open:
        rec.append("febi_radiation_truncation")
        reasons["febi_radiation_truncation"] = (
            "Open radiating enclosure benefits from exact FE-BI Green's boundary truncation."
        )
    if problem.is_multilayer_package or problem.max_freq_hz >= 20.0e9:
        rec.append("epr_loss_analysis")
        reasons["epr_loss_analysis"] = (
            "Lossy dielectric cavities benefit from EPR & Q_diel loss budget breakdown."
        )
    if problem.needs_dispersive_eigen:
        rec.append("nonlinear_dispersive_eigen")
        reasons["nonlinear_dispersive_eigen"] = (
            "Dispersive or lossy modal extraction uses Chebyshev-linearized CORK eigensolver."
        )
    if problem.min_freq_hz < 10.0e6:
        rec.append("broadband_ephi_p2_gauge")
        reasons["broadband_ephi_p2_gauge"] = (
            "Broadband kHz-to-GHz sweeps benefit from order-2 mixed E-phi gauge stabilization."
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
    "AccelerationFlags",
    "PluginCategory",
    "PluginDescriptor",
    "PluginRecommendation",
    "ProblemDescriptor",
    "load_plugin",
    "recommend_plugins",
]
