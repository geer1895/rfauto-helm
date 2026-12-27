"""Agent-Native CLI schema, runnable example specs, and deterministic error-code tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from rfauto_helm import __version__, cli, mcp_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS_DIR = REPO_ROOT / "examples" / "specs"


def test_cli_schema_all_and_individual_targets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`rfauto-helm schema --target {all,board,hb,geom}` emits valid JSON Schemas + examples."""
    out_all = tmp_path / "all_schemas.json"
    rc = cli.main(["schema", "--target", "all", "--out", str(out_all), "--json"])
    assert rc == 0
    doc_all = json.loads(capsys.readouterr().out)
    assert doc_all == json.loads(out_all.read_text(encoding="utf-8"))
    assert doc_all["schema_version"] == "3.0"
    assert doc_all["engine_version"] == __version__
    assert doc_all["target"] == "all"
    assert set(doc_all["targets"].keys()) == {"board", "hb", "geom", "mesh"}
    rc_mesh = cli.main(["schema", "--target", "mesh"])
    assert rc_mesh == 0
    doc_mesh = json.loads(capsys.readouterr().out)
    assert doc_mesh["target"] == "mesh"

    expected_files = {
        "board": "board_microstrip_min.json",
        "hb": "hb_diode_min.json",
        "geom": "geom_waveguide_min.json",
    }
    for tgt, fname in expected_files.items():
        rc_t = cli.main(["schema", "--target", tgt])
        assert rc_t == 0
        doc_t = json.loads(capsys.readouterr().out)
        assert doc_t["schema_version"] == "3.0"
        assert doc_t["target"] == tgt
        assert doc_t["json_schema"]["$schema"].startswith("https://json-schema.org/draft/2020-12")
        assert doc_t["example_file"] == f"examples/specs/{fname}"

        disk_example = json.loads((SPECS_DIR / fname).read_text(encoding="utf-8"))
        assert doc_t["example"] == disk_example
        assert doc_all["targets"][tgt]["example"] == disk_example

    # Explicit scope honesty note on solve-hb analytical models
    hb_notes = " ".join(doc_all["targets"]["hb"]["notes"]).lower()
    assert "verilog-a" in hb_notes or "osdi" in hb_notes


def test_runnable_example_specs_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    """All 3 minimal runnable spec templates under examples/specs/ must pass exit_code == 0."""
    # 1. Board 2.5D prism spec
    board_spec = SPECS_DIR / "board_microstrip_min.json"
    assert board_spec.is_file()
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
            "9",
            "--json",
        ]
    )
    assert rc_b == 0
    pb = json.loads(capsys.readouterr().out)
    assert pb["ok"] is True
    assert pb["case"] == "microstrip_50ohm"
    assert pb["n_freqs"] == 9

    # 2. Piecewise HB diode spec (honors spec f0_hz=2.4 GHz and n_harmonics=3!)
    hb_spec = SPECS_DIR / "hb_diode_min.json"
    assert hb_spec.is_file()
    rc_h = cli.main(["solve-hb", "--spec", str(hb_spec), "--json"])
    assert rc_h == 0
    ph = json.loads(capsys.readouterr().out)
    assert ph["ok"] is True
    assert ph["converged"] is True
    assert abs(float(ph["f0_hz"]) - 2.4e9) < 1.0
    assert int(ph["n_harmonics"]) == 3

    # 3. 3D parametric geometry spec
    geom_spec = SPECS_DIR / "geom_waveguide_min.json"
    assert geom_spec.is_file()
    rc_g = cli.main(
        [
            "solve-geom",
            "--spec",
            str(geom_spec),
            "--n-freqs",
            "7",
            "--json",
        ]
    )
    assert rc_g == 0
    pg = json.loads(capsys.readouterr().out)
    assert pg["ok"] is True
    assert pg["archetype"] == "rect_waveguide_iris"
    assert pg["n_freqs"] == 7


def test_cli_help_discoverability_and_deterministic_error_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Subcommand --help must reference `schema --target` & `examples/specs/`; missing
    inputs must return deterministic exit code 2 (never uncaught crash or silent 0)."""
    parser = cli.build_parser()
    for sub_name, target_key, spec_name in (
        ("solve-board", "board", "board_microstrip_min.json"),
        ("solve-hb", "hb", "hb_diode_min.json"),
        ("solve-geom", "geom", "geom_waveguide_min.json"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([sub_name, "--help"])
        assert exc_info.value.code == 0
        help_txt = capsys.readouterr().out
        assert f"schema --target {target_key}" in help_txt
        assert f"examples/specs/{spec_name}" in help_txt

    missing = str(tmp_path / "does_not_exist.json")
    assert cli.main(["solve-board", "--spec", missing]) == 2
    assert cli.main(["solve-hb", "--spec", missing]) == 2
    assert cli.main(["solve-geom", "--spec", missing]) == 2
    assert cli.main(["benchmark", "--case", "cavity_2p5d", "--contract-mask", missing]) == 2
    assert cli.main(["benchmark", "--case", "cavity_2p5d", "--solver-hints", missing]) == 2
    capsys.readouterr()


def test_agent_native_docs_classifier_skills_and_mcp_parity() -> None:
    """Verify byte-identical SKILL.md mirrors, Beta classifier, sequential README Quickstart,
    and backward-compatible 7-tool MCP surface."""
    sk_a = (REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    sk_b = (REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert sk_a == sk_b

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Development Status :: 4 - Beta" in pyproject_txt
    assert "Development Status :: 5 - Production/Stable" not in pyproject_txt

    # Verify sequential Quickstart numbering 0..7 in both README.md and README_zh.md
    for readme_name in ("README.md", "README_zh.md"):
        txt = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
        qs = txt.split("## Quickstart" if readme_name == "README.md" else "## 快速开始", 1)[1]
        qs_block = qs.split("```bash", 1)[1].split("```", 1)[0]
        nums = [int(m.group(1)) for m in re.finditer(r"^# (\d+)\.", qs_block, flags=re.M)]
        assert nums == list(range(8)), f"{readme_name} Quickstart numbering mismatch: {nums}"

    # Verify 12 MCP tools (incl. helm_mesh_gen, helm_solve_geom, helm_verify_cam_equiv)
    mcp_tools = [name for name in mcp_server.__all__ if name.startswith("helm_")]
    assert len(mcp_tools) == 12
