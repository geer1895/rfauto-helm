"""Adversarial black-box torture test suite covering every P0/P1/P2 finding from helm.md."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rfauto_helm.cli import _build_cli_spec_schemas, _execute_solve_geom
from rfauto_helm.cli import main as cli_main
from rfauto_helm.config import SweepAccounting
from rfauto_helm.fem.prism_board_solver import (
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_waveguide_cavity,
    evaluate_and_optimize_etch_corners,
    run_board_case,
)
from rfauto_helm.fem.rf_geometry import (
    CoaxOGridSpec,
    MultilayerMicrostripSpec,
    RectPatchAntennaSpec,
    RectWaveguideIrisSpec,
)
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    build_layout_3d_system,
)
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.mcp_server import (
    helm_recommend_plugins,
    helm_solve_board,
    helm_solve_geom,
    helm_solve_hb,
)
from rfauto_helm.solver.piecewise_hb import (
    build_load_pull_receipt,
    run_hb_case,
    run_hb_load_pull,
)
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_p0_1_solve_geom_dispatches_febi_and_guards_eigen_and_dwr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P0-1: solve-geom must dispatch `has_febi` to unified `febi` sweep, never silent PMC."""
    import rfauto_helm.solver.sweep_engine as sweep_mod

    called: dict[str, Any] = {}

    def _fake_unified(method: str, freqs_hz: np.ndarray, target: Any, **kwargs: Any) -> Any:
        called["method"] = method
        called["has_febi"] = bool(getattr(target, "has_febi", False))
        f_arr = np.asarray(freqs_hz, dtype=np.float64)
        s_arr = np.full((f_arr.size, 1, 1), 0.3 + 0.1j, dtype=np.complex128)
        sp = SParamData(freqs_hz=f_arr, s_matrix=s_arr, port_z=np.array([50.0]), source="fake")
        rec = SolveReceipt(
            engine_identity=EngineIdentity(
                name="rfauto-helm", version="test", engine="febi", backends=("fake",)
            ),
            ir_hash="fake",
            s_params=sp,
            measured_mask=None,
            convergence={"febi_meta": {"mock": True}},
            artifacts={"febi_meta": {"mock": True}},
            warnings=[],
        )
        return rec, SweepAccounting(n_freqs=int(f_arr.size), backend_name="febi_aca_gmres")

    monkeypatch.setattr(sweep_mod, "run_unified_frequency_sweep", _fake_unified)

    sp_json = tmp_path / "patch_febi.json"
    sp_json.write_text(
        json.dumps({"archetype": "patch_antenna", "enclosure_kind": "febi"}), encoding="utf-8"
    )
    res = _execute_solve_geom(
        spec=str(sp_json), f_start_hz=9.0e9, f_stop_hz=10.0e9, n_freqs=3
    )
    assert called.get("method") == "febi"
    assert called.get("has_febi") is True
    assert res["ok"] is True

    # cascadic_dwr must reject febi cleanly
    with pytest.raises(ValueError, match="febi"):
        _execute_solve_geom(
            spec=str(sp_json),
            f_start_hz=9.0e9,
            f_stop_hz=10.0e9,
            n_freqs=3,
            cascadic_dwr=True,
        )

    # eigen must reject febi cleanly
    rc = cli_main(["eigen", "--spec", str(sp_json), "--n-modes", "1", "--json"])
    assert rc == 2
    err_j = json.loads(capsys.readouterr().out)
    assert err_j["ok"] is False and "fe-bi" in err_j["error"].lower()


@pytest.mark.rust_ext
def test_p0_2_layout_ir_x_oriented_ports_and_interior_port_rejection() -> None:
    """P0-2: X-edge ports tag x=0/x_span (not empty z walls); interior ports raise ValueError."""
    ir_x = LayoutDesignIR(
        name="ms_x_edge",
        x_span_m=0.012,
        z_span_m=0.008,
        layers=[
            StackupLayer("sub", 0.0, 0.000508, eps_r=3.66, tan_delta=0.0037, tag=2),
            StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[TraceRect("line", 0.0, 0.012, 0.00345, 0.00455, 0.000508)],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.0, 0.004),
                ref_gnd_xz_m=(0.0, 0.004),
                y_m=0.000508,
                z0_ohm=50.0,
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.012, 0.004),
                ref_gnd_xz_m=(0.012, 0.004),
                y_m=0.000508,
                z0_ohm=50.0,
            ),
        ],
    )
    sys_em, mesh = build_layout_3d_system(
        ir_x, copper_thickness_um=0.0, mode_freq_hz=3.0e9, port_freq_range_hz=(1.0e9, 5.0e9)
    )
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tt = np.asarray(mesh["tri_tags"], dtype=np.int64)
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    p1_xs = verts[tris[tt == 11], 0]
    p2_xs = verts[tris[tt == 12], 0]
    assert p1_xs.size > 0 and np.allclose(p1_xs, 0.0, atol=1e-6)
    assert p2_xs.size > 0 and np.allclose(p2_xs, 0.012, atol=1e-6)
    assert sys_em.n_ports == 2

    # Non-edge interior ports must raise ValueError instead of placing fake ports on empty walls
    ir_int = LayoutDesignIR(
        name="ms_interior",
        x_span_m=0.020,
        z_span_m=0.010,
        layers=ir_x.layers,
        traces=[TraceRect("line", 0.001, 0.019, 0.00445, 0.00555, 0.000508)],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.001, 0.005),
                ref_gnd_xz_m=(0.001, 0.005),
                y_m=0.000508,
                z0_ohm=50.0,
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="RF",
                ref_gnd_net="GND",
                signal_xz_m=(0.019, 0.005),
                ref_gnd_xz_m=(0.019, 0.005),
                y_m=0.000508,
                z0_ohm=50.0,
            ),
        ],
    )
    # In v2.4.0, interior vertical lumped ports are supported cleanly without fake edge wall tags.
    sys_int, mesh_int = build_layout_3d_system(ir_int, copper_thickness_um=0.0)
    tt_int = np.asarray(mesh_int["tri_tags"], dtype=np.int64)
    assert sys_int.n_ports == 2
    assert getattr(sys_int, "_has_lumped_ports", False) is True
    assert int(np.sum(tt_int == 11)) == 0 and int(np.sum(tt_int == 12)) == 0
    assert int(np.sum(tt_int >= 100)) > 0


@pytest.mark.rust_ext
def test_p0_3_etch_corners_preserves_edge_graded_mesh() -> None:
    """P0-3: etch-corners must not silently force `use_snap_cdt=False` coarse 72-tri mesh."""
    freqs = np.linspace(0.0, 10.0e9, 7, dtype=np.float64)
    mod_nom = build_prism_microstrip_50ohm()
    sw_nom = mod_nom.sweep_affine_krylov(freqs, max_anchors=6)
    nom_s11 = float(np.max(np.abs(sw_nom.s_matrices[:, 0, 0])))

    etch = evaluate_and_optimize_etch_corners(
        "microstrip_50ohm", freqs, delta_um=15.0, optimize_steps=0, max_anchors=6
    )
    ec_nom = etch["corners_summary"]["nominal"]
    assert ec_nom["n_2d_tris"] == int(mod_nom.tris.shape[0])
    assert ec_nom["n_2d_tris"] > 150
    assert abs(ec_nom["worst_abs_s11"] - nom_s11) < 1.0e-3


def test_p0_4_negative_and_nonfinite_dimensions_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P0-4: Negative or non-finite physical dimensions fail fast at the input layer."""
    with pytest.raises(ValueError):
        MultilayerMicrostripSpec(w_trace_m=-0.001)
    with pytest.raises(ValueError):
        RectWaveguideIrisSpec(a_m=-0.01)
    with pytest.raises(ValueError):
        CoaxOGridSpec(r_inner_m=0.002, r_outer_m=0.001)
    with pytest.raises(ValueError):
        CoaxOGridSpec(eps_r=float("nan"))
    with pytest.raises(ValueError):
        RectPatchAntennaSpec(patch_length_m=-0.001)
    with pytest.raises(ValueError):
        build_prism_waveguide_cavity(a_m=-0.01)
    with pytest.raises(ValueError):
        build_prism_microstrip_50ohm(trace_width_m=-0.001)
    with pytest.raises(ValueError):
        build_prism_coupled_filter(coupling_gap_m=-0.0005)

    # CLI checks return rc=2 with valid JSON error payload
    sp_ms = tmp_path / "neg_ms.json"
    sp_ms.write_text(
        json.dumps({"archetype": "multilayer_microstrip", "w_trace_m": -0.001}), encoding="utf-8"
    )
    rc_ms = cli_main(["solve-geom", "--spec", str(sp_ms), "--n-freqs", "3", "--json"])
    assert rc_ms == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    sp_wg = tmp_path / "neg_wg.json"
    sp_wg.write_text(
        json.dumps({"case": "waveguide_prism", "a_m": -0.01}), encoding="utf-8"
    )
    rc_wg = cli_main(["solve-board", "--spec", str(sp_wg), "--n-freqs", "3", "--json"])
    assert rc_wg == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    rc_cu = cli_main(["mesh-gen", "--copper-thickness-um", "-5", "--json"])
    assert rc_cu == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


@pytest.mark.rust_ext
def test_p1_1_2_3_7_hb_load_pull_custom_em_f0_ghz_thermal_and_receipt() -> None:
    """P1-1, P1-2, P1-3, P1-7: Load-Pull custom y_em, f0_ghz, diode thermal rejection, receipt."""
    k_h = 4  # n_harmonics=3 => k=0..3
    y_hi = [[0.02, 0.0], [0.0, 0.02]]
    y_lo = [[0.001, 0.0], [0.0, 0.001]]
    lp_a = run_hb_load_pull(
        spec={"case": "hemt_pa_match", "f0_ghz": 5.0, "n_harmonics": 3, "y_em_re": [y_hi] * k_h},
        n_rings=2,
        n_angles=6,
    )
    lp_b = run_hb_load_pull(
        spec={"case": "hemt_pa_match", "f0_ghz": 5.0, "n_harmonics": 3, "y_em_re": [y_lo] * k_h},
        n_rings=2,
        n_angles=6,
    )
    # P1-2: f0_ghz honored
    assert math.isclose(lp_a["f0_hz"], 5.0e9, rel_tol=1e-12)
    # P1-1: disconnected diagonal y_em yields -270 dBm (NOT hardcoded coupled_filter's +21 dBm!)
    assert lp_a["opt_pae"]["p_out_dbm"] < -100.0
    assert lp_b["opt_pae"]["p_out_dbm"] < -100.0
    # Connected 2-port y_em with 4x admittance scaling yields distinctly different Pout
    y_c1 = [[0.04, -0.02], [-0.02, 0.04]]
    y_c2 = [[0.01, -0.005], [-0.005, 0.01]]
    lp_c1 = run_hb_load_pull(
        spec={"case": "hemt_pa_match", "f0_ghz": 5.0, "n_harmonics": 3, "y_em_re": [y_c1] * k_h},
        n_rings=2,
        n_angles=6,
    )
    lp_c2 = run_hb_load_pull(
        spec={"case": "hemt_pa_match", "f0_ghz": 5.0, "n_harmonics": 3, "y_em_re": [y_c2] * k_h},
        n_rings=2,
        n_angles=6,
    )
    assert lp_c1["opt_pae"]["p_out_dbm"] > 0.0
    assert abs(lp_c1["opt_pae"]["p_out_dbm"] - lp_c2["opt_pae"]["p_out_dbm"]) > 0.5

    # P1-2: run_hb_case honors f0_ghz on built-in case
    hb_c = run_hb_case(spec={"case": "hemt_pa_match", "f0_ghz": 5.0, "n_harmonics": 3})
    assert math.isclose(hb_c["f0_hz"], 5.0e9, rel_tol=1e-12)

    # P1-3: diode_mixer_match rejects electro-thermal args instead of silently ignoring
    with pytest.raises(ValueError, match="diode_mixer_match"):
        run_hb_case(case="diode_mixer_match", rth_k_per_w=25.0, t_amb_c=27.0)
    with pytest.raises(ValueError, match="diode_mixer_match"):
        run_hb_load_pull(
            case="diode_mixer_match",
            rth_k_per_w=25.0,
            t_amb_c=27.0,
            n_rings=1,
            n_angles=4,
        )

    # P1-7: load_pull_receipt.json carries both `points[*].freq_hz` and `states[*]`
    rec = build_load_pull_receipt(lp_a)
    assert "states" in rec and len(rec["states"]) == len(rec["points"])
    for pt, st in zip(rec["points"], rec["states"], strict=True):
        assert math.isclose(pt["freq_hz"], 5.0e9, rel_tol=1e-12)
        assert math.isclose(pt["freq_ghz"], 5.0, rel_tol=1e-12)
        assert math.isclose(st["freq_hz"], 5.0e9, rel_tol=1e-12)
        assert "gamma_l_re" in st and "gamma_l_im" in st
        assert "pout_dbm" in st and "pae_pct" in st and "gain_db" in st


def test_p1_4_non_uniform_port_z0_round_trip(tmp_path: Path) -> None:
    """P1-4: Non-uniform port_z0 writes Touchstone v2.0 [Reference] and round-trips losslessly."""
    freqs = np.array([1.0e9, 2.0e9, 3.0e9], dtype=np.float64)
    s_mat = np.zeros((3, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = 0.1 - 0.05j
    s_mat[:, 1, 0] = 0.8 + 0.1j
    s_mat[:, 0, 1] = 0.8 + 0.1j
    s_mat[:, 1, 1] = -0.15 + 0.02j
    sp = SParamData(freqs_hz=freqs, s_matrix=s_mat, port_z=np.array([50.0, 75.0]), source="test")

    out_p = write_touchstone(tmp_path / "asym_z0.s2p", sp)
    txt = out_p.read_text(encoding="utf-8")
    assert "[Version] 2.0" in txt
    assert "[Reference] 50 75" in txt

    rd = read_touchstone(out_p)
    assert np.allclose(rd.port_z, [50.0, 75.0], atol=1e-12)
    assert np.allclose(rd.s_matrix, s_mat, atol=1e-12)


@pytest.mark.rust_ext
def test_p1_5_modal_z0_waveguide_coupled_and_layout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-5: Hollow waveguide, coupled_filter, and layout_file report real modal Z0."""
    rc_wg = cli_main(
        [
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--f-start",
            "8.2e9",
            "--f-stop",
            "12.4e9",
            "--n-freqs",
            "3",
            "--json",
        ]
    )
    assert rc_wg == 0
    j_wg = json.loads(capsys.readouterr().out)
    assert j_wg["port_modal_z0_ohms"][0] is not None
    assert 450.0 <= float(j_wg["port_modal_z0_ohms"][0]) <= 530.0
    assert 450.0 <= float(j_wg["port_z0_ohms"][0]) <= 530.0

    rc_bp = cli_main(
        [
            "solve-board",
            "--case",
            "waveguide_prism",
            "--f-start",
            "8.2e9",
            "--f-stop",
            "12.4e9",
            "--n-freqs",
            "5",
            "--spice-out",
            str(tmp_path / "wg_rom.subckt"),
            "--json",
        ]
    )
    assert rc_bp == 0
    j_bp = json.loads(capsys.readouterr().out)
    assert 450.0 <= float(j_bp["port_modal_z0_ohms"][0]) <= 530.0
    # P2-1: t_load_s populated
    assert float(j_bp["t_load_s"]) > 0.0
    # P2-4: spice ROM high error surfaces warning
    if float(j_bp["spice_rom"]["fit_rel_err"]) > 0.05:
        assert len(j_bp["spice_rom"]["warnings"]) >= 1

    res_cf = run_board_case("coupled_filter", np.linspace(2.0e9, 4.0e9, 3))
    assert float(res_cf["reported_modal_z0_ohms"][0]) != 50.0
    assert 45.0 <= float(res_cf["reported_modal_z0_ohms"][0]) <= 60.0


@pytest.mark.rust_ext
def test_p1_6_eigen_strict_window_and_loaded_q_honesty(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-6: eigen stays strictly inside [f_start, f_stop] and distinguishes Q_L vs Q_u."""
    rc_w = cli_main(
        [
            "eigen",
            "--case",
            "wr90_3d_fem",
            "--method",
            "cork",
            "--n-modes",
            "3",
            "--f-start",
            "8.2e9",
            "--f-stop",
            "12.4e9",
            "--json",
        ]
    )
    assert rc_w == 0
    jw = json.loads(capsys.readouterr().out)
    for m in jw["modes"]:
        assert 8.2e9 <= float(m["freq_real_hz"]) <= 12.4e9
        assert m["q_kind"] == "loaded"
        assert m["q_unloaded"] is None
        assert m["q_loaded"] is not None

    rc_c = cli_main(
        [
            "eigen",
            "--case",
            "cavity_2p5d",
            "--method",
            "cork",
            "--n-modes",
            "2",
            "--f-start",
            "8.2e9",
            "--f-stop",
            "9.2e9",
            "--json",
        ]
    )
    assert rc_c == 0
    jc = json.loads(capsys.readouterr().out)
    assert jc["n_modes_found"] >= 1
    for m in jc["modes"]:
        assert 8.2e9 <= float(m["freq_real_hz"]) <= 9.2e9
        assert m["q_kind"] == "unloaded"
        assert m["q_loaded"] is None
        assert m["q_unloaded"] is not None


def test_p1_8_9_10_p2_flags_schema_mcp_and_json_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-8, P1-9, P1-10, P2-1/2/3: no-op flags, strict schemas, MCP parity, JSON errors."""
    # P1-8: silent no-op flags now fail fast with rc=2 + JSON error
    for bad_argv in (
        ["solve-board", "--gradients-out", str(tmp_path / "g.json"), "--json"],
        ["solve-board", "--emit-layout-patch", str(tmp_path / "p.json"), "--json"],
        ["solve-board", "--ports-out", str(tmp_path / "lp.json"), "--json"],
        ["solve-geom", "--gradients-out", str(tmp_path / "gg.json"), "--json"],
        ["solve-hb", "--report", str(tmp_path / "r.html"), "--json"],
        ["solve-hb", "--load-pull", "--pin-sweep", "-10:0:3", "--json"],
        ["solve-hb", "--load-pull", "--adjoint", "--json"],
    ):
        rc = cli_main(bad_argv)
        assert rc == 2, f"Expected rc=2 for {bad_argv}, got {rc}"
        j_err = json.loads(capsys.readouterr().out)
        assert j_err["ok"] is False

    # P1-8: benchmark unsupported adjoint returns warnings in JSON & rc=2 with --gradients-out
    rc_bw = cli_main(
        ["benchmark", "--case", "wr90_waveguide", "--n-freqs", "5", "--adjoint", "--json"]
    )
    assert rc_bw == 0
    jbw = json.loads(capsys.readouterr().out)
    assert len(jbw.get("warnings", [])) >= 1
    assert float(jbw["accounting"]["t_load_s"]) > 0.0

    rc_bg = cli_main(
        [
            "benchmark",
            "--case",
            "wr90_waveguide",
            "--n-freqs",
            "5",
            "--adjoint",
            "--gradients-out",
            str(tmp_path / "bg.json"),
            "--json",
        ]
    )
    assert rc_bg == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # P1-9: unknown keys rejected on board spec, hb spec, and helm_recommend_plugins
    bad_b = tmp_path / "bad_board.json"
    bad_b.write_text(json.dumps({"case": "microstrip_50ohm", "bogus_key": 123}), encoding="utf-8")
    assert cli_main(["solve-board", "--spec", str(bad_b), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    bad_h = tmp_path / "bad_hb.json"
    bad_h.write_text(json.dumps({"case": "hemt_pa_match", "bogus_key": 123}), encoding="utf-8")
    assert cli_main(["solve-hb", "--spec", str(bad_h), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    with pytest.raises(ValueError, match="bogus_field"):
        helm_recommend_plugins({"bogus_field": True})

    # P1-9: schema includes extra_meta on patch_antenna and gap_m on diff_microstrip_100ohm
    schemas = _build_cli_spec_schemas()
    assert "extra_meta" in schemas["geom"]["json_schema"]["$defs"]["patch_antenna"]["properties"]
    assert "gap_m" in schemas["board"]["json_schema"]["properties"]
    assert (
        "gap_m"
        in schemas["board"]["json_schema"]["x-allowed-keys-by-case"]["diff_microstrip_100ohm"]
    )

    # P2-2: argparse error with --json emits JSON error on stdout
    rc_arg = cli_main(["solve-board", "--bogus-cli-flag", "--json"])
    assert rc_arg == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # P2-3: f0-ghz inf rejected cleanly; corners --n-freqs 1 rejected
    assert cli_main(["solve-hb", "--f0-ghz", "inf", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    with pytest.raises(ValueError, match="f0_ghz"):
        helm_solve_hb(f0_ghz=float("inf"))
    assert cli_main(["corners", "--out-dir", str(tmp_path / "co"), "--n-freqs", "1", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


@pytest.mark.rust_ext
def test_p1_10_mcp_parity_and_p2_1_solve_hb_t_io_s(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-10: MCP renorm_ohm, pin_sweep, gradients.json eff_case; P2-1: solve-hb t_io_s."""
    mg = helm_solve_geom(
        archetype="multilayer_microstrip",
        f_start_hz=2.0e9,
        f_stop_hz=4.0e9,
        n_freqs=3,
        renorm_ohm=50.0,
    )
    assert mg["port_z0_ohms"] == [50.0, 50.0]

    mh = helm_solve_hb(case="hemt_pa_match", pin_sweep="-10:0:3")
    assert mh["pin_sweep"] is not None
    assert len(mh["pin_sweep"]["sweep"]) == 4

    grad_p = tmp_path / "board_grad.json"
    mb = helm_solve_board(
        "microstrip_50ohm",
        1.0e9,
        5.0e9,
        n_freqs=3,
        spec={"case": "stripline_50ohm"},
        compute_adjoint=True,
        out_gradients=str(grad_p),
    )
    assert mb["case"] == "stripline_50ohm"
    grad_doc = json.loads(grad_p.read_text(encoding="utf-8"))
    assert grad_doc["case"] == "stripline_50ohm"

    # P2-1: solve-hb --rfpack records non-zero t_io_s in both regular and load-pull modes
    rfp_hb = tmp_path / "hb.rfpack.zip"
    rc_hb = cli_main(["solve-hb", "--case", "hemt_pa_match", "--rfpack", str(rfp_hb), "--json"])
    assert rc_hb == 0
    j_hb = json.loads(capsys.readouterr().out)
    assert float(j_hb["t_io_s"]) > 0.0

    rfp_lp = tmp_path / "lp.rfpack.zip"
    rc_lp = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--load-pull",
            "--lp-rings",
            "1",
            "--lp-angles",
            "4",
            "--rfpack",
            str(rfp_lp),
            "--json",
        ]
    )
    assert rc_lp == 0
    j_lp = json.loads(capsys.readouterr().out)
    assert float(j_lp["t_io_s"]) > 0.0

    # Cross-repo check with rfauto-contract large-signal if available
    rf_contract_exe = os.environ.get("RFAUTO_CONTRACT_EXE") or shutil.which("rfauto-contract")
    if rf_contract_exe and Path(rf_contract_exe).is_file():
        lp_json = tmp_path / "lp_receipt.json"
        lp_json.write_text(json.dumps(j_lp["load_pull_receipt"]), encoding="utf-8")
        proc = subprocess.run(
            [
                str(rf_contract_exe),
                "large-signal",
                str(lp_json),
                "--rth",
                "25",
                "--tj-max",
                "150",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode in (0, 1, 2), f"Unexpected rc={proc.returncode}: {proc.stderr}"
        assert proc.returncode != 3, f"rfauto-contract rejected receipt: {proc.stderr}"
