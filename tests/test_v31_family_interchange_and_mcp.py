"""Tests for neutral §10 interchange, CLI workflows, sensitivity SVG & optional MCP."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm import __version__, cli
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.io.rfpack import (
    export_gradients_json,
    export_rfpack,
    export_sensitivity_vtk,
    load_rfpack,
)
from rfauto_helm.mcp_server import (
    helm_audit_snp,
    helm_export_rfpack,
    helm_info,
    helm_recommend_plugins,
    helm_solve_case,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.report_html import render_sweep_report_html
from rfauto_helm.solver.contract_mask import (
    apply_solver_hints,
    compute_band_tau_abs,
    evaluate_fsi_early_kill,
    load_contract_mask,
)
from rfauto_helm.spi import SParamData

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_tagged_waveguide_msh(path: Path) -> Path:
    """Write a tiny tagged Gmsh v4.1 ASCII WR-90 box mesh with PEC walls & 2 waveports."""
    a_m, b_m, l_m = 0.02286, 0.01016, 0.020
    verts, tets = build_structured_tet_box(2, 1, 2, a_m, b_m, l_m, mirror_symmetric=True)
    tol = 1e-9
    tris_pec: list[list[int]] = []
    tris_p1: list[list[int]] = []
    tris_p2: list[list[int]] = []
    for nd in tets:
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pts = verts[tri]
            if np.all(np.abs(pts[:, 2] - 0.0) <= tol):
                tris_p1.append(tri)
            elif np.all(np.abs(pts[:, 2] - l_m) <= tol):
                tris_p2.append(tri)
            elif (
                np.all(np.abs(pts[:, 0] - 0.0) <= tol)
                or np.all(np.abs(pts[:, 0] - a_m) <= tol)
                or np.all(np.abs(pts[:, 1] - 0.0) <= tol)
                or np.all(np.abs(pts[:, 1] - b_m) <= tol)
            ):
                tris_pec.append(tri)

    n_v = int(verts.shape[0])
    n_t = int(tets.shape[0])
    n_f = len(tris_pec) + len(tris_p1) + len(tris_p2)
    lines: list[str] = [
        "$MeshFormat",
        "4.1 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        "4",
        '2 10 "pec_walls"',
        '2 11 "port1"',
        '2 12 "port2"',
        '3 1 "air"',
        "$EndPhysicalNames",
        "$Entities",
        "0 0 3 1",
        "10 0 0 0 1 1 1 1 10 0",
        "11 0 0 0 1 1 0 1 11 0",
        "12 0 0 1 1 1 1 1 12 0",
        "1 0 0 0 1 1 1 1 1 0",
        "$EndEntities",
        "$Nodes",
        f"1 {n_v} 1 {n_v}",
        f"3 1 0 {n_v}",
    ]
    for i in range(n_v):
        lines.append(str(i + 1))
    for i in range(n_v):
        lines.append(f"{verts[i, 0]:.12g} {verts[i, 1]:.12g} {verts[i, 2]:.12g}")
    lines.append("$EndNodes")
    lines.append("$Elements")
    lines.append(f"4 {n_f + n_t} 1 {n_f + n_t}")
    eid = 1
    for etag, tlist in ((10, tris_pec), (11, tris_p1), (12, tris_p2)):
        lines.append(f"2 {etag} 2 {len(tlist)}")
        for t in tlist:
            lines.append(f"{eid} {t[0] + 1} {t[1] + 1} {t[2] + 1}")
            eid += 1
    lines.append(f"3 1 4 {n_t}")
    for tet in tets:
        lines.append(f"{eid} {tet[0] + 1} {tet[1] + 1} {tet[2] + 1} {tet[3] + 1}")
        eid += 1
    lines.append("$EndElements")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_ast_zero_vdot_and_zero_rfauto_in_v31_modules() -> None:
    for rel in (
        "python/rfauto_helm/solver/contract_mask.py",
        "python/rfauto_helm/io/rfpack.py",
        "python/rfauto_helm/mcp_server.py",
        "python/rfauto_helm/cli/__init__.py",
        "python/rfauto_helm/report_html.py",
    ):
        p = REPO_ROOT / rel
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        vdot_hits = [
            n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "vdot"
        ]
        assert not vdot_hits, f"Forbidden .vdot in {rel}:{vdot_hits}"
        rfauto_hits = [
            n.lineno
            for n in ast.walk(tree)
            if (
                isinstance(n, ast.Import)
                and any(a.name.split(".")[0] == "rfauto" for a in n.names)
            )
            or (
                isinstance(n, ast.ImportFrom)
                and n.level == 0
                and n.module is not None
                and n.module.split(".")[0] == "rfauto"
            )
        ]
        assert not rfauto_hits, f"Forbidden top-level import rfauto in {rel}:{rfauto_hits}"


def test_solve_mesh_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    msh = _write_synthetic_tagged_waveguide_msh(tmp_path / "wg.msh")
    ports_json = tmp_path / "ports.json"
    ports_json.write_text(
        json.dumps(
            {
                "ports": [
                    {"id": 1, "surface_tag": 11, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                    {"id": 2, "surface_tag": 12, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                ],
                "materials": {"1": {"eps_r": 1.0, "tan_delta": 0.0}},
                "pec_tags": [10],
                "pmc_tags": [],
                "abc_tags": [],
            }
        ),
        encoding="utf-8",
    )
    out_s2p = tmp_path / "out.s2p"
    out_manifest = tmp_path / "run.json"
    out_html = tmp_path / "rep.html"
    out_rfpack = tmp_path / "bundle.rfpack.zip"
    rc = cli.main(
        [
            "solve-mesh",
            str(msh),
            "--ports",
            str(ports_json),
            "--f-start",
            "8.5e9",
            "--f-stop",
            "11.5e9",
            "--n-freqs",
            "5",
            "--out",
            str(out_s2p),
            "--manifest",
            str(out_manifest),
            "--report",
            str(out_html),
            "--rfpack",
            str(out_rfpack),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["n_ports"] == 2
    assert out_s2p.exists() and out_manifest.exists() and out_html.exists()
    bundle = load_rfpack(out_rfpack)
    assert bundle["manifest"]["bundle_type"] == "rfauto_rfpack"
    assert "accuracy_certificate" in bundle["files"]
    sp = read_touchstone(out_s2p)
    assert sp.s_matrix.shape == (5, 2, 2)
    assert np.all(np.isfinite(sp.s_matrix))


def test_contract_mask_fsi_early_kill_and_solver_hints(tmp_path: Path) -> None:
    mask_path = tmp_path / "contract_mask.json"
    mask_data = {
        "schema_version": "1.0",
        "source": "rfauto-contract",
        "bands": [
            {
                "id": "passband_il",
                "f_min_hz": 9.8e9,
                "f_max_hz": 10.2e9,
                "metric": "s_db",
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -3.0,
                "weight": 3.0,
            }
        ],
        "fsi_window_hz": 1.0e9,
    }
    mask_path.write_text(json.dumps(mask_data), encoding="utf-8")
    loaded = load_contract_mask(mask_path)

    freqs = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    tau = compute_band_tau_abs(freqs, loaded, default_tau_abs=1e-3)
    in_band = (freqs >= 9.8e9) & (freqs <= 10.2e9)
    assert np.all(tau[in_band] == pytest.approx(1e-3 / 4.0))
    assert np.all(tau[~in_band] == pytest.approx(1e-3))

    # Shifted passband centered at 10.6 GHz should NOT be killed (FSI shift-invariant!)
    s_shift = np.zeros((21, 2, 2), dtype=np.complex128)
    s_shift[:, 1, 0] = np.where((freqs >= 10.3e9) & (freqs <= 11.0e9), 0.95, 0.1)
    fsi_pass = evaluate_fsi_early_kill(freqs, s_shift, loaded)
    assert fsi_pass["should_prune"] is False
    assert fsi_pass["min_margin_db"] is not None and fsi_pass["min_margin_db"] > 0.0

    # Everywhere attenuated (-20 dB) SHOULD be pruned
    s_bad = np.full((21, 2, 2), 0.1, dtype=np.complex128)
    fsi_bad = evaluate_fsi_early_kill(freqs, s_bad, loaded)
    assert fsi_bad["should_prune"] is True
    assert fsi_bad["min_margin_db"] is not None and fsi_bad["min_margin_db"] < 0.0

    # solver_hints advisory application (clamping + unknown plugin warning)
    hints = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "template": "cavity_2p5d",
        "recommended_plugins": ["curved_isoparametric_tet", "nonexistent_magic_plugin"],
        "seed_anchors_hz": [10.0e9, 99.0e9],
        "source_asset_ids": ["asset_01"],
    }
    seed_ids, new_cfg, hmeta = apply_solver_hints(hints, freqs, SolverConfig())
    assert seed_ids is not None and len(seed_ids) == 2
    assert "curved_isoparametric_tet" in hmeta["recognized_plugins"]
    assert "nonexistent_magic_plugin" in hmeta["ignored_plugins"]

    # End-to-end plugin wiring
    rec = rfauto_helm_solver.solve(
        {
            "case": "cavity_2p5d",
            "freqs_hz": freqs,
            "nz": 60,
            "nx": 10,
            "pml_cells": 15,
            "contract_mask": mask_path,
            "solver_hints": hints,
        }
    )
    assert rec.convergence["contract_mask_applied"] is True
    assert "fsi_early_kill" in rec.convergence
    assert rec.convergence["solver_hints_applied"]["applied"] is True


def test_gradients_json_vtk_and_rfpack_roundtrip_and_security(tmp_path: Path) -> None:
    freqs = np.array([9.0e9, 10.5e9, 11.8e9], dtype=np.float64)
    rec = rfauto_helm_solver.solve(
        {
            "case": "wr90_3d_fem",
            "freqs_hz": freqs,
            "nx": 2,
            "ny": 1,
            "nz": 3,
            "order": 2,
        },
        compute_adjoint=True,
    )
    grad_path = export_gradients_json(rec, tmp_path / "gradients.json", case="wr90_3d_fem")
    grad_d = json.loads(grad_path.read_text(encoding="utf-8"))
    assert grad_d["schema_version"] == "1.0"
    assert grad_d["provenance"] == "exact_adjoint_helm"
    assert "length_m" in grad_d["params"] and "eps_r" in grad_d["params"]
    assert "max_abs_dS" in grad_d["params"]["length_m"]
    assert len(grad_d["params"]["length_m"]["dS_real"]) == 3

    # VTK export check
    verts, tets = build_structured_tet_box(2, 1, 2, 0.02, 0.01, 0.02, mirror_symmetric=True)
    sens = np.linspace(0.0, 1.0, tets.shape[0], dtype=np.float64)
    vtk_path = export_sensitivity_vtk(tmp_path / "sens.vtk", verts, tets, sens)
    vtk_txt = vtk_path.read_text(encoding="utf-8")
    assert "DATASET UNSTRUCTURED_GRID" in vtk_txt
    assert f"CELL_TYPES {tets.shape[0]}" in vtk_txt
    assert "SCALARS sensitivity double 1" in vtk_txt

    # rfpack round-trip
    cm_path = tmp_path / "contract_mask.json"
    cm_path.write_text(json.dumps({"schema_version": "1.0", "bands": []}), encoding="utf-8")
    rfp_path = export_rfpack(
        tmp_path / "test.rfpack.zip",
        rec,
        gradients_path=grad_path,
        contract_mask_path=cm_path,
    )
    loaded = load_rfpack(rfp_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["bundle_type"] == "rfauto_rfpack"
    assert "gradients" in loaded["files"]
    assert "contract_mask" in loaded["files"]
    assert "accuracy_certificate" in loaded["files"]

    # Reject SHA-256 tamper
    tampered = tmp_path / "tampered.rfpack.zip"
    with (
        zipfile.ZipFile(rfp_path, "r") as zin,
        zipfile.ZipFile(tampered, "w") as zout,
    ):
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".s2p"):
                data = data + b"! tampered\n"
            zout.writestr(item.filename, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(tampered)

    # Reject zip-slip traversal
    slip = tmp_path / "slip.rfpack.zip"
    with zipfile.ZipFile(slip, "w") as zf:
        zf.writestr("../evil.txt", b"boom")
    with pytest.raises(ValueError, match="Unsafe traversal"):
        load_rfpack(slip)

    # Report HTML sensitivity ranking SVG + tooltips + glossary + smart timing note (zero CDN)
    from rfauto_helm.config import SweepAccounting

    acc = SweepAccounting(n_freqs=3, n_anchors=2, n_variational_skips=1, t_total_e2e_s=0.05)
    html_out = render_sweep_report_html(rec, acc, title="Sensitivity Check")
    assert "Parameter sensitivity ranking chart" in html_out
    assert "length_m" in html_out and "eps_r" in html_out
    assert "http://" not in html_out and "https://" not in html_out
    assert html_out.count('class="term-tip"') == 8
    assert 'class="card panel glossary"' in html_out
    assert 'data-i18n="timing_only_total"' in html_out
    assert 'data-i18n="v_sym_yes"' in html_out
    assert 'data-i18n-title="tip_anchor"' in html_out
    assert 'data-i18n="footer_note"' in html_out
    assert "Bench Dark" in html_out and "Lab Paper" in html_out

    # Non-zero sub-stage timing renders SVG breakdown bars
    acc_bars = SweepAccounting(
        n_freqs=3, n_anchors=2, n_variational_skips=1, t_total_e2e_s=0.05, t_assemble_s=0.01
    )
    html_bars = render_sweep_report_html(rec, acc_bars, title="Timing Bars")
    assert 'data-i18n="t_asm"' in html_bars
    assert 'data-i18n="timing_only_total"' not in html_bars


def test_corners_deembed_and_benchmark_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. corners CLI
    cdir = tmp_path / "corners"
    rc_c = cli.main(
        [
            "corners",
            "--case",
            "wr90_3d_fem",
            "--n-corners",
            "2",
            "--sigma-frac",
            "0.01",
            "--n-freqs",
            "5",
            "--seed",
            "42",
            "--out-dir",
            str(cdir),
            "--json",
        ]
    )
    assert rc_c == 0
    _ = capsys.readouterr()
    cman = json.loads((cdir / "corner_manifest.json").read_text(encoding="utf-8"))
    assert cman["schema_version"] == "1.0"
    assert cman["source"] == "rfauto-helm"
    assert (cdir / cman["nominal_path"]).exists()
    assert len(cman["corners"]) == 2
    for item in cman["corners"]:
        assert (cdir / item["path"]).exists()

    # 2. deembed CLI round-trip (verify exact phase shift & NO silent passivity clip!)
    freqs = np.linspace(1.0e9, 5.0e9, 5, dtype=np.float64)
    delay_ps = 25.0
    s_in = np.zeros((5, 2, 2), dtype=np.complex128)
    # Intentionally slightly >1 passive test value to prove zero silent passivity enforcement
    phase = np.exp(-2j * np.pi * freqs * delay_ps * 1e-12)
    s_in[:, 1, 0] = 1.05 * phase
    s_in[:, 0, 1] = 1.05 * phase
    in_ts = write_touchstone(
        tmp_path / "delayed.s2p",
        SParamData(freqs_hz=freqs, s_matrix=s_in, port_z=np.array([50.0, 50.0]), source="test"),
    )
    out_ts = tmp_path / "deembedded.s2p"
    rc_d = cli.main(
        ["deembed", str(in_ts), "--delay-ps", "12.5", "--out", str(out_ts), "--json"]
    )
    assert rc_d == 0
    d_pay = json.loads(capsys.readouterr().out)
    assert d_pay["zero_silent_passivity_enforcement"] is True
    assert d_pay["passivity_max_sv"] > 1.04
    sp_de = read_touchstone(out_ts)
    assert np.allclose(sp_de.s_matrix[:, 1, 0], 1.05 + 0.0j, atol=1e-12)

    # 3. benchmark CLI with --adjoint --gradients-out --rfpack --contract-mask --solver-hints
    cm_p = tmp_path / "bm_mask.json"
    cm_p.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "bands": [
                    {
                        "id": "b0",
                        "f_min_hz": 9.5e9,
                        "f_max_hz": 10.5e9,
                        "metric": "s_db",
                        "port_out": 2,
                        "port_in": 1,
                        "op": ">=",
                        "limit_db": -20.0,
                        "weight": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sh_p = tmp_path / "bm_hints.json"
    sh_p.write_text(
        json.dumps({"schema_version": "1.0", "seed_anchors_hz": [10.0e9]}), encoding="utf-8"
    )
    grad_out = tmp_path / "bm_grad.json"
    rfp_out = tmp_path / "bm.rfpack.zip"
    rc_b = cli.main(
        [
            "benchmark",
            "--case",
            "cavity_2p5d",
            "--n-freqs",
            "7",
            "--adjoint",
            "--gradients-out",
            str(grad_out),
            "--rfpack",
            str(rfp_out),
            "--contract-mask",
            str(cm_p),
            "--solver-hints",
            str(sh_p),
            "--json",
        ]
    )
    assert rc_b == 0
    b_pay = json.loads(capsys.readouterr().out)
    assert b_pay["adjoint"]["mode"] == "exact_2p5d_parametric_adjoint"
    assert "fsi_early_kill" in b_pay
    assert "solver_hints_applied" in b_pay
    assert grad_out.exists()
    b_loaded = load_rfpack(rfp_out)
    assert "gradients" in b_loaded["files"] and "contract_mask" in b_loaded["files"]


def test_mcp_tools_direct_callable_without_mcp_sdk(tmp_path: Path) -> None:
    info = helm_info()
    assert info["version"] == __version__
    assert info["uses_llm"] is False
    assert json.dumps(info, allow_nan=False)

    rec_p = helm_recommend_plugins({"has_curved_geometry": True, "min_freq_hz": 1e3})
    assert "curved_isoparametric_tet" in rec_p["recommended_specialized"]
    assert "curved_isoparametric_tet" in rec_p["recommended_specialized"]
    assert json.dumps(rec_p, allow_nan=False)

    ts_path = tmp_path / "mcp_out.s2p"
    solved = helm_solve_case(
        "wr90_3d_fem",
        8.5e9,
        11.5e9,
        5,
        compute_adjoint=True,
        out_touchstone=str(ts_path),
    )
    assert solved["ok"] is True
    assert "gradients" in solved
    assert ts_path.exists()
    assert json.dumps(solved, allow_nan=False)

    aud = helm_audit_snp(str(ts_path))
    assert aud["n_freqs"] == 5 and aud["n_ports"] == 2
    assert json.dumps(aud, allow_nan=False)

    rfp_zip = tmp_path / "mcp.rfpack.zip"
    exp = helm_export_rfpack(
        str(rfp_zip),
        "wr90_3d_fem",
        8.5e9,
        11.5e9,
        5,
        compute_adjoint=True,
    )
    assert exp["ok"] is True and exp["has_gradients"] is True
    assert json.dumps(exp, allow_nan=False)
    loaded = load_rfpack(rfp_zip)
    assert "gradients" in loaded["files"]


def test_cli_invalid_inputs_return_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    freqs = np.array([1.0e9, 2.0e9], dtype=np.float64)
    ts = write_touchstone(
        tmp_path / "in.s2p",
        SParamData(
            freqs_hz=freqs,
            s_matrix=np.zeros((2, 2, 2), dtype=np.complex128),
            port_z=np.array([50.0, 50.0]),
            source="t",
        ),
    )
    assert (
        cli.main(["deembed", str(ts), "--delay-ps", "nan", "--out", str(tmp_path / "o.s2p")]) == 2
    )
    assert (
        cli.main(
            ["corners", "--case", "wr90_3d_fem", "--sigma-frac", "nan", "--out-dir", str(tmp_path)]
        )
        == 2
    )
    msh = _write_synthetic_tagged_waveguide_msh(tmp_path / "bad.msh")
    bad_ports = tmp_path / "bad_ports.json"
    bad_ports.write_text('{"ports": "not-a-list"}', encoding="utf-8")
    assert (
        cli.main(
            [
                "solve-mesh",
                str(msh),
                "--ports",
                str(bad_ports),
                "--f-start",
                "8.5e9",
                "--f-stop",
                "11.5e9",
                "--out",
                str(tmp_path / "bad.s2p"),
            ]
        )
        == 2
    )
    _ = capsys.readouterr()
