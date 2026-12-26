"""Regression tests for v2.3.0 Track 3 real-world feedback fixes.

Covers:
1. 4-port `layout_ir` hard rejection (`exit_code == 2`) in `solve-geom` and `cascadic_dwr`,
   metadata preservation in `_load_geometry_target` & `_build_layout_ir_from_mapping`,
   and unknown-field `TypeError -> ValueError` handling.
2. `requested_out` / `out_suffix_adjusted` telemetry + stderr warning on `.s<M>p` adjustment.
3. `z_ref_ohm=50.0` default vs `--renorm-ohm modal` on non-50-ohm `coax_ogrid` /
   `multilayer_microstrip`, plus `port_z0_ohms` / `port_modal_z0_ohms` / `port_normalization`.
4. `solve-mesh` non-50-ohm `port_z` header propagation & `prism_board_solver` overrides for
   `coupled_filter` / `waveguide_prism`.
5. Non-zero `peak_rss_mb` telemetry, `solve-hb --deterministic`, enriched `schema --target geom`,
   and UTF-16/UTF-32/UTF-8-SIG BOM-safe JSON decoding.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rfauto_helm import cli
from rfauto_helm.fem.prism_board_solver import run_board_case
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, MultilayerMicrostripSpec
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    build_layout_3d_system,
)
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.io.text_io import decode_text_bytes, get_peak_rss_mb, read_text_bom_safe
from rfauto_helm.plugin import _build_layout_ir_from_mapping
from rfauto_helm.solver.contract_mask import load_contract_mask
from rfauto_helm.spi import SParamData


def _make_nport_layout_ir(n_ports: int) -> LayoutDesignIR:
    ports = [
        AutoPortSpec(
            port_id=i + 1,
            name=f"P{i + 1}",
            signal_net=f"SIG{i + 1}",
            ref_gnd_net="GND",
            signal_xz_m=(0.001 * (i + 1), 0.001),
            ref_gnd_xz_m=(0.001 * (i + 1), 0.0),
            y_m=0.000508,
            z0_ohm=50.0,
        )
        for i in range(n_ports)
    ]
    return LayoutDesignIR(
        name=f"synth_{n_ports}port",
        x_span_m=0.008,
        z_span_m=0.010,
        layers=[
            StackupLayer("substrate", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
            StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[TraceRect("t1", 0.0035, 0.0045, 0.0, 0.010, 0.000508)],
        ports=ports,
        source_meta={"format": "unit_test"},
        component_pads={"U1": [{"num": "1", "x_m": 0.004, "z_m": 0.005}]},
    )


def test_four_port_layout_ir_rejected_without_silent_downgrade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ir4 = _make_nport_layout_ir(4)
    # v2.4.0 supports true 3D arbitrary N-port layout_ir (zero silent downgrade to 2 ports).
    sys4, _mesh4 = build_layout_3d_system(ir4)
    assert sys4.n_ports == 4

    spec_path = tmp_path / "ir4.json"
    spec_path.write_text(ir4.to_json(), encoding="utf-8")

    rc_norm = cli.main(
        [
            "solve-geom",
            "--archetype",
            "layout_ir",
            "--spec",
            str(spec_path),
            "--n-freqs",
            "3",
            "--json",
        ]
    )
    out_norm = capsys.readouterr().out
    assert rc_norm == 0
    assert json.loads(out_norm)["n_ports"] == 4

    rc_dwr = cli.main(
        [
            "solve-geom",
            "--archetype",
            "layout_ir",
            "--spec",
            str(spec_path),
            "--cascadic-dwr",
            "--n-freqs",
            "3",
        ]
    )
    err_dwr = capsys.readouterr().err
    assert rc_dwr == 2
    assert "solve-board --layout-file" in err_dwr
    assert "4 ports" in err_dwr


def test_layout_ir_metadata_preserved_and_unknown_field_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dict: dict[str, Any] = json.loads(_make_nport_layout_ir(4).to_json())
    raw_dict["keepouts"] = [
        {
            "name": "ko1",
            "vertices_xz_m": [[0.001, 0.001], [0.002, 0.001], [0.002, 0.002]],
            "y_m": 0.000508,
        }
    ]
    raw_dict["lumped_elements"] = [
        {
            "name": "R1",
            "kind": "R",
            "value_si": 50.0,
            "pad1_xz_m": [0.002, 0.002],
            "pad2_xz_m": [0.003, 0.002],
            "y_m": 0.000508,
        }
    ]
    raw_dict["trace_segments"] = [
        {
            "seg_id": "s1",
            "index_in_file": 0,
            "start_mm": [0.0, 0.0],
            "end_mm": [1.0, 0.0],
            "width_mm": 0.5,
            "layer_name": "F.Cu",
        }
    ]
    ir_p, _, _ = _build_layout_ir_from_mapping(raw_dict)
    assert len(ir_p.ports) == 4
    assert len(ir_p.keepouts) == 1
    assert len(ir_p.lumped_elements) == 1
    assert len(ir_p.trace_segments) == 1
    assert "U1" in ir_p.component_pads
    assert ir_p.source_meta == {"format": "unit_test"}

    # _load_geometry_target preserves all fields too
    arch, ir_cli, _, _ = cli._load_geometry_target("layout_ir", raw_dict)
    assert arch == "layout_ir"
    assert len(ir_cli.ports) == 4
    assert len(ir_cli.keepouts) == 1
    assert len(ir_cli.lumped_elements) == 1
    assert len(ir_cli.trace_segments) == 1
    assert "U1" in ir_cli.component_pads
    assert ir_cli.source_meta == {"format": "unit_test"}

    # Unknown field on archetype spec exits cleanly with code 2
    bad_spec = tmp_path / "bad_wg.json"
    bad_spec.write_text(
        json.dumps({"archetype": "rect_waveguide_iris", "nonexistent_field": 123}),
        encoding="utf-8",
    )
    rc_bad = cli.main(["solve-geom", "--spec", str(bad_spec), "--n-freqs", "3"])
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert "Invalid rect_waveguide_iris spec field" in err_bad


def test_touchstone_suffix_adjustment_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    freqs = np.array([1.0e9, 2.0e9], dtype=np.float64)
    s = np.zeros((2, 2, 2), dtype=np.complex128)
    s[:, 0, 1] = 0.9
    s[:, 1, 0] = 0.9
    src = tmp_path / "in.s2p"
    write_touchstone(
        src,
        SParamData(freqs_hz=freqs, s_matrix=s, port_z=np.array([50.0, 50.0]), source="test"),
    )

    req_out = tmp_path / "deemb_wrong.s4p"
    rc = cli.main(["deembed", str(src), "--delay-ps", "0", "--out", str(req_out), "--json"])
    cap = capsys.readouterr()
    assert rc == 0
    payload = json.loads(cap.out)
    assert payload["out_suffix_adjusted"] is True
    assert payload["requested_out"] == str(req_out)
    assert payload["out"].endswith(".s2p")
    assert Path(payload["out"]).is_file()
    assert "adjusted Touchstone output suffix" in cap.err


def test_coax_z_ref_default_modal_vs_explicit_50_and_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert CoaxOGridSpec().z_ref_ohm is None
    assert MultilayerMicrostripSpec().z_ref_ohm is None

    # Standard ~50-ohm PTFE coax (modal Z0 ~ 49.8 Ohm) and non-50-ohm (~66.6 Ohm)
    spec_dict = {
        "archetype": "coax_ogrid",
        "r_inner_m": 0.00050,
        "r_outer_m": 0.00250,
        "length_m": 0.008,
        "eps_r": 2.1,
        "n_radial": 2,
        "n_theta_per_quad": 3,
        "n_z": 3,
    }
    sp_path = tmp_path / "coax_67.json"
    sp_path.write_text(json.dumps(spec_dict), encoding="utf-8")
    out_mod = tmp_path / "coax_mod.s2p"
    out_50 = tmp_path / "coax_50.s2p"

    # Default is modal normalization reporting true modal Z0 (~66.6 Ohm, not 50.0!)
    rc_mod = cli.main(
        [
            "solve-geom",
            "--spec",
            str(sp_path),
            "--f-start",
            "5e9",
            "--f-stop",
            "9e9",
            "--n-freqs",
            "3",
            "--out",
            str(out_mod),
            "--json",
        ]
    )
    assert rc_mod == 0
    pmod = json.loads(capsys.readouterr().out)
    assert pmod["port_normalization"] == "modal"
    assert pmod["port_modal_z0_ohms"][0] is not None
    assert pmod["port_modal_z0_ohms"][0] > 58.0
    assert math.isclose(pmod["port_z0_ohms"][0], pmod["port_modal_z0_ohms"][0], rel_tol=1e-6)
    assert pmod["accounting"]["peak_rss_mb"] > 0.0
    sp_mod_disk = read_touchstone(out_mod)
    assert sp_mod_disk.port_z[0] > 58.0
    assert math.isclose(sp_mod_disk.port_z[0], pmod["port_modal_z0_ohms"][0], rel_tol=1e-5)

    # Explicit --renorm-ohm 50 enables Kurokawa renormalization to 50 Ohm
    rc_50 = cli.main(
        [
            "solve-geom",
            "--spec",
            str(sp_path),
            "--f-start",
            "5e9",
            "--f-stop",
            "9e9",
            "--n-freqs",
            "3",
            "--renorm-ohm",
            "50",
            "--out",
            str(out_50),
            "--json",
        ]
    )
    assert rc_50 == 0
    p50 = json.loads(capsys.readouterr().out)
    assert p50["port_normalization"] == "kurokawa_renorm"
    assert all(math.isclose(z, 50.0, rel_tol=1e-6) for z in p50["port_z0_ohms"])
    assert p50["port_modal_z0_ohms"][0] is not None
    assert p50["port_modal_z0_ohms"][0] > 58.0
    hdr_50 = next(
        ln for ln in out_50.read_text(encoding="utf-8").splitlines() if ln.startswith("#")
    )
    assert "R 50" in hdr_50

    # Microstrip modal z_pv check (textbook 50 Ohm RO4350B, coarse mesh ~44-49 Ohm)
    ms_spec = {
        "archetype": "multilayer_microstrip",
        "w_trace_m": 0.001113,
        "sub_h_m": 0.000508,
        "length_m": 0.008,
        "copper_thickness_m": 17.0e-6,
        "eps_r_sub": 3.66,
        "tan_delta_sub": 0.0037,
        "x_half_m": 0.0050,
        "air_h_top_m": 0.0030,
        "nx_side": 2,
        "nx_trace": 2,
        "ny_sub": 2,
        "ny_air_top": 2,
        "nz": 4,
    }
    ms_path = tmp_path / "ms_50.json"
    ms_path.write_text(json.dumps(ms_spec), encoding="utf-8")
    out_ms = tmp_path / "ms_mod.s2p"
    rc_ms = cli.main(
        [
            "solve-geom",
            "--spec",
            str(ms_path),
            "--f-start",
            "2e9",
            "--f-stop",
            "8e9",
            "--n-freqs",
            "3",
            "--out",
            str(out_ms),
            "--json",
        ]
    )
    assert rc_ms == 0
    pms = json.loads(capsys.readouterr().out)
    assert pms["port_normalization"] == "modal"
    assert 35.0 <= pms["port_modal_z0_ohms"][0] <= 60.0
    assert math.isclose(pms["port_z0_ohms"][0], pms["port_modal_z0_ohms"][0], rel_tol=1e-6)
    assert math.isclose(
        read_touchstone(out_ms).port_z[0], pms["port_modal_z0_ohms"][0], rel_tol=1e-5
    )

    # Invalid --renorm-ohm exits 2
    assert cli.main(["solve-geom", "--spec", str(sp_path), "--renorm-ohm", "bad_val"]) == 2
    capsys.readouterr()


def test_solve_mesh_non_50ohm_port_z_propagation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    msh_path = tmp_path / "coax.msh"
    spec_dict = {
        "archetype": "coax_ogrid",
        "r_inner_m": 0.00050,
        "r_outer_m": 0.001675,
        "length_m": 0.008,
        "eps_r": 2.1,
        "n_radial": 2,
        "n_theta_per_quad": 3,
        "n_z": 3,
    }
    sp_path = tmp_path / "coax.json"
    sp_path.write_text(json.dumps(spec_dict), encoding="utf-8")
    rc_mg = cli.main(["mesh-gen", "--spec", str(sp_path), "--out", str(msh_path), "--json"])
    assert rc_mg == 0
    capsys.readouterr()

    ports_cfg = {
        "materials": {"1": {"eps_r": 2.1, "tan_delta": 0.0}},
        "pec_tags": [10, 13],
        "ports": [
            {"id": 1, "surface_tag": 11, "z0_ohm": 75.0, "port_axis_dir": [1.0, 0.0, 0.0]},
            {"id": 2, "surface_tag": 12, "z0_ohm": 75.0, "port_axis_dir": [1.0, 0.0, 0.0]},
        ],
    }
    ports_path = tmp_path / "ports_utf16.json"
    ports_path.write_bytes(json.dumps(ports_cfg).encode("utf-16"))
    out_ts = tmp_path / "mesh_75.s2p"

    rc_sm = cli.main(
        [
            "solve-mesh",
            str(msh_path),
            "--ports",
            str(ports_path),
            "--f-start",
            "5e9",
            "--f-stop",
            "9e9",
            "--n-freqs",
            "3",
            "--out",
            str(out_ts),
            "--json",
        ]
    )
    assert rc_sm == 0
    psm = json.loads(capsys.readouterr().out)
    assert psm["port_z0_ohms"] == [75.0, 75.0]
    assert psm["port_normalization"] == "kurokawa_renorm"
    assert psm["accounting"]["peak_rss_mb"] > 0.0
    assert read_touchstone(out_ts).port_z[0] == pytest.approx(75.0)


def test_prism_board_z0_overrides_coupled_and_waveguide() -> None:
    freqs = np.linspace(2.0e9, 4.0e9, 3, dtype=np.float64)
    res_cf = run_board_case("coupled_filter", freqs, spec_overrides={"z0_ohms": 75.0})
    assert list(res_cf["model"].port_z0_ohms) == [75.0, 75.0]

    res_wg = run_board_case("waveguide_prism", np.linspace(9.0e9, 11.0e9, 3), spec_overrides={
        "port_z0_ohm": [50.0, 75.0]
    })
    assert list(res_wg["model"].port_z0_ohms) == [50.0, 75.0]


def test_peak_rss_solve_hb_deterministic_schema_and_bom_io(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert get_peak_rss_mb() > 0.0

    # BOM-safe decoding helper coverage
    sample_obj = {"hello": "射频", "val": 1.25}
    raw_txt = json.dumps(sample_obj, ensure_ascii=False)
    for enc in ("utf-8", "utf-8-sig", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"):
        bom = {
            "utf-8": b"",
            "utf-8-sig": b"",  # Python's utf-8-sig encoder prepends EF BB BF itself
            "utf-16-le": b"\xff\xfe",
            "utf-16-be": b"\xfe\xff",
            "utf-32-le": b"\xff\xfe\x00\x00",
            "utf-32-be": b"\x00\x00\xfe\xff",
        }[enc]
        decoded = decode_text_bytes(bom + raw_txt.encode(enc))
        assert json.loads(decoded) == sample_obj

    mask_p = tmp_path / "mask_utf16.json"
    mask_p.write_bytes(
        json.dumps({"schema_version": "1.0", "bands": []}).encode("utf-16")
    )
    assert load_contract_mask(mask_p)["schema_version"] == "1.0"
    assert json.loads(read_text_bom_safe(mask_p))["schema_version"] == "1.0"

    # solve-board with UTF-16 LE BOM spec + peak_rss_mb
    board_spec = tmp_path / "board_utf16.json"
    board_spec.write_bytes(
        json.dumps({"case": "microstrip_50ohm", "length_m": 0.008}).encode("utf-16")
    )
    rc_b = cli.main(
        [
            "solve-board",
            "--spec",
            str(board_spec),
            "--f-start",
            "0",
            "--f-stop",
            "10e9",
            "--n-freqs",
            "5",
            "--json",
        ]
    )
    assert rc_b == 0
    pb = json.loads(capsys.readouterr().out)
    assert pb["peak_rss_mb"] > 0.0

    # solve-hb with UTF-16 LE BOM spec + --deterministic + peak_rss_mb
    hb_spec = tmp_path / "hb_utf16.json"
    hb_spec.write_bytes(
        json.dumps(
            {
                "name": "diode_bom_min",
                "device_kind": "shockley_diode",
                "f0_hz": 2.4e9,
                "n_harmonics": 3,
                "pin_dbm": 0.0,
                "z0_ohm": 50.0,
                "v_bias_dc": 0.35,
                "r_series": [4.0],
                "y_em_re": [[[0.02]], [[0.02]], [[0.02]], [[0.02]]],
                "y_em_im": [[[0.0]], [[0.0]], [[0.0]], [[0.0]]],
            }
        ).encode("utf-16")
    )
    rc_hb = cli.main(["solve-hb", "--spec", str(hb_spec), "--deterministic", "--json"])
    assert rc_hb == 0
    phb = json.loads(capsys.readouterr().out)
    assert phb["deterministic"] is True
    assert phb["peak_rss_mb"] > 0.0

    # benchmark peak_rss_mb > 0
    rc_bm = cli.main(["benchmark", "--case", "cavity_2p5d", "--n-freqs", "11", "--json"])
    assert rc_bm == 0
    pbm = json.loads(capsys.readouterr().out)
    assert pbm["accounting"]["peak_rss_mb"] > 0.0

    # Enriched schema --target geom + --out writing
    sch_out = tmp_path / "geom_schema.json"
    rc_sc = cli.main(["schema", "--target", "geom", "--out", str(sch_out)])
    assert rc_sc == 0
    sc_doc = json.loads(capsys.readouterr().out)
    assert sc_doc == json.loads(sch_out.read_text(encoding="utf-8"))
    defs = sc_doc["json_schema"]["$defs"]
    assert "z_ref_ohm" in defs["multilayer_microstrip"]["properties"]
    assert "z_ref_ohm" in defs["coax_ogrid"]["properties"]
    assert "z_ref_ohm" in defs["patch_antenna"]["properties"]
    extra_items = defs["multilayer_microstrip"]["properties"]["extra_sub_layers"]["items"]
    assert "thickness_m" in extra_items["properties"]
    ir_def = defs["layout_ir"]
    assert "solve-board --layout-file" in ir_def["description"]
    for key in ("layers", "traces", "vias", "trace_polys", "antipads", "ports"):
        assert "properties" in ir_def["properties"][key]["items"]
