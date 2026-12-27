"""Gate T-37: Rust thermal kernel vs golden ref, Electro-Thermal-ALE, Speculative & Layout IR."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    ViaCyl,
    build_tagged_mesh_from_layout_ir,
    export_layout_ir_to_gmsh_geo,
)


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
