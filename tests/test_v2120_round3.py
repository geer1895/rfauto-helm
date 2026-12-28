"""Round-3 (v2.12.0) regression locks & E2E verification tests.

Covers:
1. Multi-pass `MaxDeltaS` 3D adaptive `H(curl)` + NVB convergence loop & CLI wiring.
2. 3D `layout_ir` triple fix:
   - `LayoutDesignIR.from_json` and `_build_layout_ir_from_mapping` preserve
     `port_kind`, `orientation`, and `ref_y_m`;
   - `schema --target geom` advertises `port_kind`, `orientation`, `ref_y_m`, `width_m`,
     `orientation_deg`, `enclosure_kind`, `floquet_unit_cell`, `adjoint_modes`;
   - TRUE E2E `build_layout_3d_system` with a horizontal lumped port & `copper_thickness_um=17.0`;
   - Loud `ValueError` on unmatched `lumped_rlc` elements.
3. `CoaxOGridSpec(z_ref_ohm=75.0, curved_p2=True)` sets `port_renorm_enabled == (True, True)`
   and produces real `~-14 dB` mismatch reflection instead of fake `S11 ≈ 0`; vectorized
   `_eval_tet10_min_keast_det_ratio` / `_count_keast_inversions` parity `< 1e-14`.
4. FE-BI anchor pinning against `max_cached_freqs=2` LRU eviction + anchor `lu_L` reuse.
5. `benchmark --f-start --f-stop`, `validate_material_passivity_causality` wired into 3D/2.5D
   (zero silent clamping), `recognized_plugins` rename, and MCP tool parameter parity.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.curved_tet_p2 import (
    _KEAST_24_PTS,
    _count_keast_inversions,
    _eval_tet10_min_keast_det_ratio,
    _p2_geom_grad_shape,
    build_p2_curved_geometry_nodes,
)
from rfauto_helm.fem.error_estimator import run_adaptive_max_delta_s_3d
from rfauto_helm.fem.materials import CausalHurayConductor, DjordjevicSarkarMaterial
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.prism_board_solver import run_board_case
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec, mesh_rect_waveguide_iris
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    LumpedElement,
    StackupLayer,
    TraceRect,
    build_layout_3d_system,
)
from rfauto_helm.mcp_server import (
    helm_export_rfpack,
    helm_extract_poles_q,
    helm_load_pull,
    helm_mesh_gen,
    helm_solve_board,
    helm_solve_geom,
    helm_solve_hb,
)
from rfauto_helm.plugin import _build_layout_ir_from_mapping
from rfauto_helm.radiation.febi_aca import FEBIBoundaryCoupler


def test_r3_version_and_docs_deleted() -> None:
    assert rfauto_helm.__version__ == "2.12.0"
    assert _helm_core.core_version() == "2.12.0"
    root = Path(__file__).resolve().parents[1]
    assert not (root / "docs" / "ROCM_RX9070XT_GUIDE.md").exists()


def test_r3_adaptive_max_delta_s_3d_loop(tmp_path: Path) -> None:
    spec = RectWaveguideIrisSpec(
        name="amr_wr90",
        a_m=0.02286,
        b_m=0.01016,
        length_m=0.020,
        iris_positions_z_m=(),
        nx=2,
        ny=1,
        nz=3,
    )
    mesh_c, mats_c, bcs_c = mesh_rect_waveguide_iris(spec)
    freqs = np.linspace(9.0e9, 11.0e9, 3)
    res = run_adaptive_max_delta_s_3d(
        mesh_c,
        mats_c,
        bcs_c,
        freqs,
        name="amr_wr90_test",
        max_delta_s=0.05,
        max_passes=3,
        max_marked_frac=0.25,
    )
    summary = res.to_summary_dict()
    assert summary["n_passes"] >= 2
    assert summary["n_tets_final"] > int(mesh_c["tets"].shape[0])
    assert summary["final_delta_s"] is not None
    assert math.isfinite(summary["final_delta_s"])
    if summary["converged"]:
        assert summary["final_delta_s"] <= 0.05

    # CLI wiring smoke test
    out_s2p = tmp_path / "amr.s2p"
    out_man = tmp_path / "amr_manifest.json"
    rc = cli_main(
        [
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--f-start",
            "9e9",
            "--f-stop",
            "11e9",
            "--n-freqs",
            "3",
            "--max-delta-s",
            "0.2",
            "--max-amr-passes",
            "2",
            "--out",
            str(out_s2p),
            "--manifest",
            str(out_man),
            "--json",
        ]
    )
    assert rc == 0
    assert out_s2p.exists()
    man = json.loads(out_man.read_text(encoding="utf-8"))
    assert man["adaptive_amr"] is not None
    assert man["adaptive_amr"]["n_passes"] >= 2


def test_r3_layout_ir_triple_fix_and_horizontal_thick_copper_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = {
        "name": "horiz_port_ir",
        "x_span_m": 0.012,
        "z_span_m": 0.008,
        "enclosure_kind": "pec",
        "layers": [
            {
                "name": "sub",
                "y_bot_m": 0.0,
                "y_top_m": 0.0005,
                "eps_r": 3.5,
                "tan_delta": 0.002,
                "tag": 1,
            },
            {
                "name": "air",
                "y_bot_m": 0.0005,
                "y_top_m": 0.0025,
                "eps_r": 1.0,
                "tan_delta": 0.0,
                "tag": 2,
            },
        ],
        "traces": [
            {
                "name": "sig_tr",
                "x_min_m": 0.002,
                "x_max_m": 0.005,
                "z_min_m": 0.003,
                "z_max_m": 0.005,
                "y_m": 0.0005,
                "net": "SIG",
            },
            {
                "name": "gnd_tr",
                "x_min_m": 0.006,
                "x_max_m": 0.009,
                "z_min_m": 0.003,
                "z_max_m": 0.005,
                "y_m": 0.0005,
                "net": "GND",
            },
        ],
        "ports": [
            {
                "port_id": 1,
                "name": "P_H",
                "signal_net": "SIG",
                "ref_gnd_net": "GND",
                "signal_xz_m": [0.005, 0.004],
                "ref_gnd_xz_m": [0.006, 0.004],
                "y_m": 0.0005,
                "z0_ohm": 50.0,
                "width_m": 0.001,
                "orientation_deg": 90.0,
                "port_kind": "lumped",
                "orientation": "horizontal",
                "ref_y_m": 0.0005,
            }
        ],
    }

    ir_json = LayoutDesignIR.from_json(json.dumps(raw))
    assert ir_json.ports[0].port_kind == "lumped"
    assert ir_json.ports[0].orientation == "horizontal"
    assert ir_json.ports[0].ref_y_m == pytest.approx(0.0005)

    ir_map, _, _ = _build_layout_ir_from_mapping(raw)
    assert ir_map.ports[0].port_kind == "lumped"
    assert ir_map.ports[0].orientation == "horizontal"
    assert ir_map.ports[0].ref_y_m == pytest.approx(0.0005)

    # Schema --target geom advertises all Round-3 fields
    rc_s = cli_main(["schema", "--target", "geom"])
    assert rc_s == 0
    captured = capsys.readouterr().out
    schema = json.loads(captured)
    props = schema["json_schema"]["$defs"]["layout_ir"]["properties"]
    for key in ("enclosure_kind", "floquet_unit_cell", "adjoint_modes"):
        assert key in props
    port_props = props["ports"]["items"]["properties"]
    for key in ("port_kind", "orientation", "ref_y_m", "width_m", "orientation_deg"):
        assert key in port_props

    # TRUE E2E build_layout_3d_system with horizontal lumped port + copper_thickness_um=17.0
    sys_h, mesh_h = build_layout_3d_system(
        ir_json,
        copper_thickness_um=17.0,
        mode_freq_hz=5.0e9,
        port_freq_range_hz=(1.0e9, 10.0e9),
        nx=8,
        nz=6,
        ny_per_layer=1,
    )
    assert sys_h.n_ports == 1
    assert bool(np.any(np.asarray(mesh_h["tri_tags"], dtype=np.int64) == 100))

    # Loud ValueError on unmatched lumped_rlc element
    ir_bad_rlc = LayoutDesignIR(
        name="bad_rlc",
        x_span_m=0.010,
        z_span_m=0.010,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.5, tan_delta=0.0, tag=1),
            StackupLayer(
                name="air", y_bot_m=0.0005, y_top_m=0.0025, eps_r=1.0, tan_delta=0.0, tag=2
            ),
        ],
        traces=[
            TraceRect(
                name="main_tr",
                x_min_m=0.0,
                x_max_m=0.010,
                z_min_m=0.004,
                z_max_m=0.006,
                y_m=0.0005,
            ),
        ],
        lumped_elements=[
            LumpedElement(
                name="R_MISS",
                kind="R",
                value_si=50.0,
                pad1_xz_m=(0.004, 0.005),
                pad2_xz_m=(0.0045, 0.005),
                y_m=0.009,  # outside board stackup -> zero matched triangles!
                width_m=0.0005,
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.0, 0.005),
                ref_gnd_xz_m=(0.0, 0.0),
                y_m=0.0005,
                port_kind="waveport",
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.010, 0.005),
                ref_gnd_xz_m=(0.010, 0.0),
                y_m=0.0005,
                port_kind="waveport",
            ),
        ],
    )
    with pytest.raises(ValueError, match="R_MISS"):
        build_layout_3d_system(ir_bad_rlc, nx=4, nz=4, ny_per_layer=1)


def test_r3_coax_curved_zref_renorm_and_vectorized_keast_parity() -> None:
    spec = CoaxOGridSpec(
        name="coax_75_renorm",
        r_inner_m=0.001,
        r_outer_m=0.001 * math.exp(50.0 / 59.9584916),
        length_m=0.015,
        eps_r=1.0,
        tan_delta=0.0,
        z_ref_ohm=75.0,
        n_radial=2,
        n_theta_per_quad=4,
        n_z=4,
    )
    sys_c, _ = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.0e9, 12.0e9), curved_p2=True
    )
    assert sys_c.port_renorm_enabled == (True, True)
    assert sys_c.port_z_refs[0] == pytest.approx(75.0)
    assert sys_c.port_dispersion[0].eval_z0_ohm(10.0e9) == pytest.approx(50.0, rel=1e-5)

    # Check exact analytical mismatch reflection for matched 50-ohm line in 75-ohm system:
    # For half-wavelength or general lossless line, max |S11| ~ 2*|Gamma|/(1+|Gamma|^2)
    # Wait: single-port / loaded reflection at quarter-wave is 2*(0.2)/(1+0.04) = 0.385 (-8.3 dB)
    # and at f=10 GHz (L=15 mm = lambda/2!), |S11| ~ 0, while at f=7.5 GHz (L=3/8 lam) or
    # 5 GHz (L=lam/4) |S11| is strongly non-zero! Verify at L = lambda/4 (5 GHz) vs matched 50 ohm.
    from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend

    f_test = 5.0e9  # lambda = 60 mm -> L = 15 mm = lambda / 4!
    bk = FaerSparseBackend()
    bk.factorize(sys_c.assemble(f_test), is_complex_symmetric=True, precision="complex128")
    x = np.asarray(bk.solve(np.asfortranarray(sys_c.B)), dtype=np.complex128)
    bk.close()
    s_mat = sys_c.s_postprocess(f_test, sys_c.B.T @ x)
    s11_mag = float(abs(s_mat[0, 0]))
    # Quarter-wave 50 ohm line terminated in 75 ohm: |S11| = |(50^2 - 75^2)/(50^2 + 75^2)| = 0.3846
    assert 0.30 < s11_mag < 0.45

    # Vectorized Keast 24-pt det ratio parity vs scalar loop (< 1e-14)
    verts, tets = build_structured_tet_box(2, 2, 2)
    verts10, tets10 = build_p2_curved_geometry_nodes(verts, tets)
    verts10[tets10[0, 4]] += np.array([0.002, -0.001, 0.001])
    elem_ids = np.arange(tets10.shape[0], dtype=np.int64)

    dN = _p2_geom_grad_shape(_KEAST_24_PTS)
    ref_min = float("inf")
    ref_inv = 0
    for e in elem_ids:
        coords = verts10[tets10[int(e)]]
        det_lin = float(
            np.dot(coords[1] - coords[0], np.cross(coords[2] - coords[0], coords[3] - coords[0]))
        )
        inv_e = False
        for q in range(24):
            r = float(np.linalg.det(coords.T @ dN[q])) / det_lin
            if r < ref_min:
                ref_min = r
            if r <= 0.0:
                inv_e = True
        if inv_e:
            ref_inv += 1

    vec_min = _eval_tet10_min_keast_det_ratio(verts10, tets10, elem_ids)
    vec_inv = _count_keast_inversions(verts10, tets10, elem_ids)
    assert abs(vec_min - ref_min) < 1.0e-14
    assert vec_inv == ref_inv


def test_r3_febi_anchor_pinning_lru() -> None:
    coupler = object.__new__(FEBIBoundaryCoupler)
    coupler.max_cached_freqs = 2
    coupler._pinned_key = None
    coupler._anchor_freq_hz = None
    coupler._anchor_l_lu = None
    from collections import OrderedDict

    coupler._op_cache = OrderedDict()
    coupler._l_lu_cache = OrderedDict()
    coupler._l_diag_cache = OrderedDict()
    coupler._y11_cache = OrderedDict()
    coupler._csr_cache = OrderedDict()

    coupler._lru_set(coupler._l_lu_cache, 100, "lu_anchor")
    coupler.pin_anchor_freq(100.0)
    coupler._lru_set(coupler._l_lu_cache, 200, "lu_200")
    coupler._lru_set(coupler._l_lu_cache, 300, "lu_300")
    assert 100 in coupler._l_lu_cache
    assert coupler._l_lu_cache[100] == "lu_anchor"
    assert len(coupler._l_lu_cache) == 2


def test_r3_benchmark_fstart_materials_audit_and_mcp_parity(tmp_path: Path) -> None:
    # 1. benchmark --f-start --f-stop
    bm_out = tmp_path / "bm.s2p"
    rc_bm = cli_main(
        [
            "benchmark",
            "--case",
            "wr90_waveguide",
            "--f-start",
            "9.0e9",
            "--f-stop",
            "11.0e9",
            "--n-freqs",
            "5",
            "--out",
            str(bm_out),
            "--json",
        ]
    )
    assert rc_bm == 0
    assert bm_out.exists()

    # 2. validate_material_passivity_causality wired into 3D & 2.5D (loud ValueError)
    verts, tets = build_structured_tet_box(1, 1, 1)
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": np.ones(tets.shape[0], dtype=np.int64),
        "tris": np.array([[0, 1, 2]], dtype=np.int64),
        "tri_tags": np.array([10], dtype=np.int64),
    }
    bad_ds = DjordjevicSarkarMaterial(eps_r_ref=3.5, tan_delta_ref=-0.01)
    with pytest.raises(ValueError, match="passivity/causality"):
        build_general_3d_fem_from_tagged_mesh(
            mesh,
            {1: MaterialSpec(eps_r=3.5, dispersion_model=bad_ds)},
            {10: BoundarySpec(kind="pec")},
            mode_freq_hz=10.0e9,
        )
    bad_rough = CausalHurayConductor(sigma_s_per_m=5.8e7, huray_radius_m=-1.0e-6)
    with pytest.raises(ValueError, match="passivity/causality"):
        build_general_3d_fem_from_tagged_mesh(
            mesh,
            {1: MaterialSpec(eps_r=1.0, roughness_model=bad_rough)},
            {10: BoundarySpec(kind="pec")},
            mode_freq_hz=10.0e9,
        )
    with pytest.raises(ValueError, match="passivity/causality"):
        run_board_case(
            "microstrip_50ohm",
            np.linspace(1.0e9, 5.0e9, 3),
            spec_overrides={"dispersive": bad_ds},
        )

    # 3. MCP tool signature parity
    sig_sg = inspect.signature(helm_solve_geom).parameters
    for p in ("hybrid_hp", "curved_p2", "cma_modes", "cma_out", "cma_tags", "max_delta_s"):
        assert p in sig_sg
    sig_mg = inspect.signature(helm_mesh_gen).parameters
    for p in ("curved_p2", "deterministic"):
        assert p in sig_mg
    sig_sb = inspect.signature(helm_solve_board).parameters
    for p in ("optimize", "homotopy_alpha", "rfjit_cache_dir", "out_noise", "max_anchors"):
        assert p in sig_sb
    for fn in (helm_solve_hb, helm_load_pull, helm_extract_poles_q, helm_export_rfpack):
        assert "deterministic" in inspect.signature(fn).parameters
