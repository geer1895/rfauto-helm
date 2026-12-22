"""T-16: CLI (`info`, `self-test`, `benchmark`) & Zero-CDN Loop Bench v3.1 HTML report checks."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rfauto_helm import cli


def test_t16_cli_and_zero_cdn_html_report(tmp_path: Path, capsys) -> None:
    """T-16: Verify CLI exit codes, JSON payloads, Zero-CDN HTML, and valid inline SVGs."""
    # 1. info --json
    assert cli.main(["info", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["standalone"] is True
    assert info["uses_llm"] is False
    assert "rust_helm_core" in info["backends"]

    # 2. self-test --json
    assert cli.main(["self-test", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["ok"] is True
    assert st["checks"]["cavity_2p5d_51f"]["e_max_db"] <= -55.0

    # 3. benchmark --case wr90_waveguide --n-freqs 21 --out ... --report ...
    s2p = tmp_path / "wr90.s2p"
    html_out = tmp_path / "report.html"
    rc = cli.main(
        [
            "benchmark",
            "--case",
            "wr90_waveguide",
            "--n-freqs",
            "21",
            "--out",
            str(s2p),
            "--report",
            str(html_out),
            "--json",
        ]
    )
    assert rc == 0
    bm = json.loads(capsys.readouterr().out)
    assert bm["ok"] is True
    assert s2p.is_file() and html_out.is_file()

    content = html_out.read_text(encoding="utf-8")
    # Zero-CDN enforcement
    assert "http://" not in content and "https://" not in content
    # Dual-theme tokens & dark <select> fix
    assert 'data-theme="dark"' in content
    assert 'data-theme="light"' in content
    assert "select option" in content
    assert "#EA580C" in content and "#FB923C" in content
    # Parse every embedded SVG via ElementTree (strict XML validity!)
    svgs = re.findall(r"<svg\b.*?</svg>", content, flags=re.DOTALL)
    assert len(svgs) == 2
    for svg in svgs:
        ET.fromstring(svg)
