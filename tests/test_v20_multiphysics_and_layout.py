"""Gate T-37: Rust thermal kernel vs golden ref, Electro-Thermal-ALE, Speculative & Layout IR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    ViaCyl,
    build_tagged_mesh_from_layout_ir,
    export_layout_ir_to_gmsh_geo,
)
from rfauto_helm.multiphysics.electro_thermal import (
    ElectroThermalCoupler,
    assemble_thermal_tet_p1,
    assemble_thermal_tet_p1_reference,
)
from rfauto_helm.solver.speculative_screener import SpeculativeScreener


def test_t37a_rust_thermal_kernel_and_electro_thermal_ale() -> None:
    """T-37a: Rust thermal P1 CSR matches FP64 golden ref <= 1e-12 & ALE keeps det(J) > 0."""
    verts, tets = build_structured_tet_box(3, 2, 2, 0.01, 0.005, 0.01, mirror_symmetric=True)
    n_t = int(tets.shape[0])
    rng = np.random.default_rng(9)
    k_th = rng.uniform(0.5, 40.0, n_t)
    q_vol = rng.uniform(1e4, 5e5, n_t)

    K_ref, rhs_ref = assemble_thermal_tet_p1_reference(verts, tets, k_th, q_vol)
    K_rs, rhs_rs = assemble_thermal_tet_p1(verts, tets, k_th, q_vol)
    rel_k = float(spla.norm(K_rs - K_ref) / spla.norm(K_ref))
    rel_r = float(np.linalg.norm(rhs_rs - rhs_ref) / np.linalg.norm(rhs_ref))
    assert rel_k <= 1e-12, f"Rust thermal K rel err={rel_k:.3e}"
    assert rel_r <= 1e-12, f"Rust thermal rhs rel err={rel_r:.3e}"

    dirichlet = np.flatnonzero(np.abs(verts[:, 1]) < 1e-9)
    coupler = ElectroThermalCoupler(alpha_cte_per_c=1.7e-5, tau_eps_per_c=-4.0e-5)
    res = coupler.run_coupled_step(
        verts, tets, np.full(n_t, 3.66), k_th, q_vol, dirichlet, min_det_ratio=0.8
    )
    assert res.max_delta_t_c > 0.0
    assert res.min_det_ratio >= 0.8
    assert np.all(np.real(res.eps_r_shifted) < 3.66)


def test_t37b_speculative_screener_zero_unverified_accepts() -> None:
    """T-37b: Draft-and-verify catches false positives and guarantees zero unverified accepts."""
    # Exact true scores; draft under-estimates index 2 (false positive!)
    true_scores = [5.0, 0.8, 1.9, 0.5, 3.0, 0.9]
    draft_scores = [4.8, 0.9, 0.4, 0.6, 2.9, 1.05]
    screener = SpeculativeScreener(accept_threshold=1.0, safety_margin=0.1)
    res = screener.screen(
        range(len(true_scores)),
        draft_score_fn=lambda i: draft_scores[i],
        verify_score_fn=lambda i: true_scores[i],
    )
    assert res.accepted_indices == [1, 3, 5]
    assert res.false_positives_caught == 1
    assert res.n_verified == 4  # skipped clearly bad candidates 0 and 4!


def test_t37c_neutral_layout_ir_roundtrip_and_mesh(tmp_path: Path) -> None:
    """T-37c: LayoutDesignIR round-trips JSON, exports .geo, and builds solvable 3D FEM."""
    ir = LayoutDesignIR(
        name="demo_sisl_ir",
        x_span_m=0.0022,
        z_span_m=0.0040,
        layers=[
            StackupLayer(name="air_bot", y_bot_m=0.0, y_top_m=0.0005, eps_r=1.0, tag=1),
            StackupLayer(
                name="ro4350b",
                y_bot_m=0.0005,
                y_top_m=0.000754,
                eps_r=3.66,
                tan_delta=0.0037,
                tag=2,
            ),
            StackupLayer(name="air_top", y_bot_m=0.000754, y_top_m=0.0014, eps_r=1.0, tag=1),
        ],
        traces=[
            TraceRect(
                name="sig",
                x_min_m=0.00065,
                x_max_m=0.00155,
                z_min_m=0.0,
                z_max_m=0.0040,
                y_m=0.000754,
            )
        ],
        vias=[
            ViaCyl(
                name="gnd_via",
                x_m=0.0002,
                z_m=0.002,
                y_bot_m=0.0,
                y_top_m=0.000754,
                radius_m=0.0001,
            )
        ],
    )
    ir2 = LayoutDesignIR.from_json(ir.to_json())
    assert ir2.name == ir.name and len(ir2.layers) == 3 and len(ir2.vias) == 1

    geo_p = export_layout_ir_to_gmsh_geo(ir2, tmp_path / "demo.geo")
    assert "OpenCASCADE" in geo_p.read_text(encoding="utf-8")

    mesh = build_tagged_mesh_from_layout_ir(ir2, nx=3, nz=4, ny_per_layer=1)
    sys_ir = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=1.0), 2: MaterialSpec(eps_r=3.66, tan_delta=0.0037)},
        {
            10: BoundarySpec(kind="pec"),
            13: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0, 1, 0)),
            12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0, 1, 0)),
        },
        mode_freq_hz=28.0e9,
    )
    assert 1.2 < float(np.real(sys_ir.port_eps_eff[0])) < 2.5
