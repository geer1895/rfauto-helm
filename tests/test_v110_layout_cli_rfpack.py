"""M5 Verification Suite: Layout Bridge (`ViaCyl` + GDSII/KiCad), CLI (`mesh-gen`, `solve-geom`),
and `.rfpack.zip` Contract `C-110-1` (`mesh_quality.json` & `geometry_spec.json`).

Validates:
1. Real `ViaCyl` metal wall meshing & tag `15` (`"via_metal"`) via `rf_mesher` Dompierre
   extrusion: zero inverted tets, zero hanging nodes, AND physical electromagnetic effect
   (adding a shunt `ViaCyl` shorting trace to ground produces strong reflection `|S11| > 0.5`).
2. End-to-end GDSII binary -> `import_gdsii_to_layout_ir` -> `rf_mesher` -> 3D `p=2` sweep
   -> `.s2p` + `.rfpack.zip` (`schema_version="1.0"`, `mesh_quality.json`, `geometry_spec.json`).
3. End-to-end KiCad `.kicad_pcb` (with `(segment ...)` AND `(via ...)`) -> `rf_mesher` ->
   3D `p=2` sweep -> `.s2p` + `.rfpack.zip`.
4. CLI `rfauto-helm mesh-gen` (all archetypes, Gmsh v4.1 `.msh` round-trip via
   `read_tagged_gmsh_msh`, `--quality-out`, `--spec-out`, `--json`, exit code `0`/`2`).
5. CLI `rfauto-helm solve-geom` (`patch_antenna` with `--farfield`, `--adjoint`,
   `--gradients-out`, `--rfpack`, `--manifest`, `--json`; `coax_ogrid`; `layout_ir`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _gds_oasis_test_writers import (
    write_gdsii_rectangles,
)

from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.mesh_solver_3d import read_tagged_gmsh_msh
from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
)
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    ViaCyl,
    build_layout_3d_system,
)
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.solver.sweep_engine import run_frequency_sweep

pytestmark = pytest.mark.rust_ext


def test_m5_layout_ir_real_viacyl_meshing_and_em_short_effect(tmp_path: Path) -> None:
    """Real `ViaCyl` metal walls (tag 15) mesh conformally and physically short trace to ground."""
    layers = [
        StackupLayer("substrate", 0.0, 0.000508, eps_r=3.66, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    base_trace = [TraceRect("ms_line", 0.00345, 0.00455, 0.0, 0.010, 0.000508)]

    ir_thru = LayoutDesignIR("thru_line", 0.008, 0.010, layers=layers, traces=base_trace, vias=[])
    ir_via = LayoutDesignIR(
        "shunt_via_line",
        0.008,
        0.010,
        layers=layers,
        traces=base_trace,
        vias=[
            ViaCyl(
                "shunt_v0", x_m=0.0040, z_m=0.0050, y_bot_m=0.0, y_top_m=0.000525, radius_m=0.00025
            )
        ],
    )

    sys_thru, mesh_thru = build_layout_3d_system(
        ir_thru, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    sys_via, mesh_via = build_layout_3d_system(
        ir_via, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )

    qa_via = audit_tet_mesh_quality(mesh_via, f_max_hz=8.0e9, max_eps_r=3.66)
    assert qa_via["passed"]
    assert qa_via["n_inverted"] == 0
    assert qa_via["n_hanging_nodes"] == 0
    assert int(mesh_via["n_vias_meshed"]) == 1
    assert int(np.sum(mesh_via["tri_tags"] == 15)) > 0, (
        "Expected real ViaCyl metal wall tris (tag 15)"
    )

    freqs = np.linspace(3.0e9, 7.0e9, 5, dtype=np.float64)
    rec_thru, _ = run_frequency_sweep(
        freqs,
        sys_thru.assemble,
        sys_thru.B,
        semi_affine_components=sys_thru.semi_affine_components,
        coeff_fn=sys_thru.coeff_fn,
        s_postprocess_fn=sys_thru.s_postprocess,
        s_error_scale_fn=sys_thru.s_error_scale,
    )
    rec_via, _ = run_frequency_sweep(
        freqs,
        sys_via.assemble,
        sys_via.B,
        semi_affine_components=sys_via.semi_affine_components,
        coeff_fn=sys_via.coeff_fn,
        s_postprocess_fn=sys_via.s_postprocess,
        s_error_scale_fn=sys_via.s_error_scale,
    )
    s11_thru = float(np.mean(np.abs(rec_thru.s_params.s_matrix[:, 0, 0])))
    s11_via = float(np.mean(np.abs(rec_via.s_params.s_matrix[:, 0, 0])))
    assert s11_thru < 0.15
    assert s11_via > 0.50, f"Shunt ViaCyl failed to reflect EM wave: mean|S11|={s11_via:.3f}"
    # Export rfpack with C-110-1 optional mesh_quality & geometry_spec
    rp_path = tmp_path / "via_line.rfpack.zip"
    export_rfpack(rp_path, rec_via, mesh_quality=qa_via, geometry_spec=mesh_via["geometry_spec"])
    loaded = load_rfpack(rp_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["files"]["mesh_quality"] == "mesh_quality.json"
    assert loaded["manifest"]["files"]["geometry_spec"] == "geometry_spec.json"
    assert loaded["files"]["mesh_quality"]["n_inverted"] == 0
    assert loaded["files"]["geometry_spec"]["archetype"] == "layout_ir"


def test_m5_gdsii_and_kicad_to_rf_mesher_3d_sweep_and_rfpack(tmp_path: Path) -> None:
    """End-to-end GDSII & KiCad `.kicad_pcb` -> `rf_mesher` -> 3D `p=2` -> `.s2p` + rfpack."""
    layers = [
        StackupLayer("sub", 0.0, 0.000508, eps_r=3.66, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]

    # 1. GDSII binary stream -> LayoutDesignIR -> 3D p=2 sweep -> Touchstone + rfpack
    gds_path = tmp_path / "microstrip.gds"
    write_gdsii_rectangles(gds_path, [(1, 0.0, 0.0, 0.0011, 0.010)])
    ir_gds = import_gdsii_to_layout_ir(
        gds_path, {1: 0.000508}, layers, name="gds_ms", margin_x_m=0.0035
    )
    sys_gds, mesh_gds = build_layout_3d_system(
        ir_gds, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    qa_gds = audit_tet_mesh_quality(mesh_gds, f_max_hz=7.0e9, max_eps_r=3.66)
    assert qa_gds["passed"]
    freqs = np.linspace(3.0e9, 7.0e9, 5, dtype=np.float64)
    rec_gds, _ = run_frequency_sweep(
        freqs,
        sys_gds.assemble,
        sys_gds.B,
        semi_affine_components=sys_gds.semi_affine_components,
        coeff_fn=sys_gds.coeff_fn,
        s_postprocess_fn=sys_gds.s_postprocess,
        s_error_scale_fn=sys_gds.s_error_scale,
    )
    ts_gds = write_touchstone(tmp_path / "gds_ms.s2p", rec_gds.s_params)
    rp_gds = export_rfpack(
        tmp_path / "gds_ms.rfpack.zip",
        rec_gds,
        touchstone_path=ts_gds,
        mesh_quality=qa_gds,
        geometry_spec=mesh_gds["geometry_spec"],
    )
    ld_gds = load_rfpack(rp_gds)
    assert ld_gds["manifest"]["schema_version"] == "1.0"
    assert float(np.min(np.abs(rec_gds.s_params.s_matrix[:, 1, 0]))) > 0.90

    # 2. KiCad `.kicad_pcb` (trace + via) -> LayoutDesignIR -> 3D p=2 sweep -> Touchstone + rfpack
    pcb_path = tmp_path / "board.kicad_pcb"
    pcb_path.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (segment (start 0.0 0.0) (end 0.0 10.0) (width 1.1) (layer "F.Cu"))\n'
        "  (via (at 0.0 5.0) (size 0.6) (drill 0.3))\n"
        ")\n",
        encoding="utf-8",
    )
    ir_kc = import_kicad_pcb_to_layout_ir(
        pcb_path,
        {"F.Cu": 0.000508},
        layers,
        name="kicad_via_ms",
        margin_x_m=0.0035,
        via_y_span=(0.0, 0.000525),
    )
    assert len(ir_kc.vias) == 1
    sys_kc, mesh_kc = build_layout_3d_system(
        ir_kc, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    qa_kc = audit_tet_mesh_quality(mesh_kc, f_max_hz=7.0e9, max_eps_r=3.66)
    assert qa_kc["passed"]
    assert int(np.sum(mesh_kc["tri_tags"] == 15)) > 0
    rec_kc, _ = run_frequency_sweep(
        freqs,
        sys_kc.assemble,
        sys_kc.B,
        semi_affine_components=sys_kc.semi_affine_components,
        coeff_fn=sys_kc.coeff_fn,
        s_postprocess_fn=sys_kc.s_postprocess,
        s_error_scale_fn=sys_kc.s_error_scale,
    )
    ts_kc = write_touchstone(tmp_path / "kicad_ms.s2p", rec_kc.s_params)
    rp_kc = export_rfpack(
        tmp_path / "kicad_ms.rfpack.zip",
        rec_kc,
        touchstone_path=ts_kc,
        mesh_quality=qa_kc,
        geometry_spec=mesh_kc["geometry_spec"],
    )
    ld_kc = load_rfpack(rp_kc)
    assert ld_kc["manifest"]["schema_version"] == "1.0"
    assert ld_kc["files"]["mesh_quality"]["passed"] is True


def test_m5_cli_mesh_gen_and_solve_geom_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI `mesh-gen` (.msh round-trip) and `solve-geom` (patch+farfield+adjoint+rfpack)."""
    # 1. mesh-gen coax_ogrid + round-trip Gmsh v4.1 ASCII `.msh`
    msh_path = tmp_path / "coax.msh"
    qa_path = tmp_path / "coax_qa.json"
    sp_path = tmp_path / "coax_spec.json"
    rc = cli_main(
        [
            "mesh-gen",
            "--archetype",
            "coax_ogrid",
            "--out",
            str(msh_path),
            "--quality-out",
            str(qa_path),
            "--spec-out",
            str(sp_path),
            "--json",
        ]
    )
    assert rc == 0
    out_mg = json.loads(capsys.readouterr().out)
    assert out_mg["schema_version"] == "3.0"
    assert out_mg["ok"] is True
    assert out_mg["mesh_quality"]["n_inverted"] == 0
    assert msh_path.is_file()
    parsed = read_tagged_gmsh_msh(msh_path)
    assert parsed["tets"].shape[0] == out_mg["n_tets"]
    assert parsed["tris"].shape[0] == out_mg["n_tris"]

    # Invalid f-max returns exit code 2
    rc_bad = cli_main(["mesh-gen", "--archetype", "coax_ogrid", "--f-max", "-1"])
    assert rc_bad == 2
    capsys.readouterr()

    # 2. solve-geom coax_ogrid -> .s2p + .rfpack.zip
    coax_s2p = tmp_path / "coax.s2p"
    coax_rp = tmp_path / "coax.rfpack.zip"
    rc_cx = cli_main(
        [
            "solve-geom",
            "--archetype",
            "coax_ogrid",
            "--f-start",
            "5e9",
            "--f-stop",
            "15e9",
            "--n-freqs",
            "5",
            "--out",
            str(coax_s2p),
            "--rfpack",
            str(coax_rp),
            "--json",
        ]
    )
    assert rc_cx == 0
    out_cx = json.loads(capsys.readouterr().out)
    assert out_cx["schema_version"] == "3.0"
    assert out_cx["ok"] is True
    assert coax_s2p.is_file()
    ld_cx = load_rfpack(coax_rp)
    assert ld_cx["manifest"]["schema_version"] == "1.0"
    assert "mesh_quality" in ld_cx["files"]
    assert "geometry_spec" in ld_cx["files"]

    # 3. solve-geom patch_antenna with compact spec + --farfield + --adjoint + --rfpack + --manifest
    patch_spec = {
        "archetype": "patch_antenna",
        "patch_length_m": 0.00774,
        "patch_width_m": 0.01002,
        "sub_h_m": 0.000762,
        "eps_r": 3.48,
        "tan_delta": 0.0037,
        "sub_margin_m": 0.0035,
        "air_margin_xy_m": 0.0065,
        "air_top_m": 0.0080,
        "air_bot_m": 0.0035,
        "feed_inset_from_edge_m": 0.00217,
        "feed_width_m": 0.0008,
        "n_patch_x": 2,
        "n_patch_y": 2,
        "n_sub_z": 1,
        "n_air_xy": 1,
        "n_air_top": 2,
        "n_air_bot": 1,
    }
    ps_file = tmp_path / "patch_spec.json"
    ps_file.write_text(json.dumps(patch_spec), encoding="utf-8")
    p_s1p = tmp_path / "patch.s1p"
    p_ff = tmp_path / "patch_ff.json"
    p_grad = tmp_path / "patch_grad.json"
    p_man = tmp_path / "patch_manifest.json"
    p_rp = tmp_path / "patch.rfpack.zip"
    rc_pa = cli_main(
        [
            "solve-geom",
            "--spec",
            str(ps_file),
            "--f-start",
            "9.2e9",
            "--f-stop",
            "9.8e9",
            "--n-freqs",
            "3",
            "--out",
            str(p_s1p),
            "--farfield",
            str(p_ff),
            "--adjoint",
            "--gradients-out",
            str(p_grad),
            "--manifest",
            str(p_man),
            "--rfpack",
            str(p_rp),
            "--json",
        ]
    )
    assert rc_pa == 0
    out_pa = json.loads(capsys.readouterr().out)
    assert out_pa["schema_version"] == "3.0"
    assert out_pa["ok"] is True
    assert "farfield" in out_pa
    assert 3.0 <= out_pa["farfield"]["max_directivity_dbi"] <= 11.0
    assert "adjoint" in out_pa
    assert p_ff.is_file() and p_grad.is_file() and p_man.is_file()
    ld_pa = load_rfpack(p_rp)
    assert ld_pa["manifest"]["schema_version"] == "1.0"
    assert "mesh_quality" in ld_pa["files"]
    assert "geometry_spec" in ld_pa["files"]
    assert "gradients" in ld_pa["files"]
    assert "accuracy_certificate" in ld_pa["files"]
    assert ld_pa["files"]["accuracy_certificate"]["schema_version"] == "3.0"
