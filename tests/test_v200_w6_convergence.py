"""Wave W6 (`rfauto-helm 2.0.0rc1` / Cargo `2.0.0-rc.1`, Contract `C-200-1`) convergence tests."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rfauto_helm import __version__, _helm_core, cli


def test_w6_pep440_cargo_semver_version_alignment(capsys) -> None:
    """Verify PEP 440 and Cargo SemVer normalize identically for pre-release & release versions."""
    rust_ver = str(_helm_core.core_version())
    assert cli._normalize_version_pep440(rust_ver) == cli._normalize_version_pep440(__version__)
    assert cli._normalize_version_pep440("2.0.0-rc.1") == "2.0.0rc1"
    assert cli._normalize_version_pep440("2.0.0-alpha.2") == "2.0.0a2"
    assert cli._normalize_version_pep440("2.0.0-beta.3") == "2.0.0b3"

    rc = cli.main(["self-test", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["version"] == __version__
    rc_info = payload["checks"]["rust_core"]
    assert rc_info["passed"] is True
    assert rc_info["version"] == rust_ver
    assert rc_info["normalized_version"] == cli._normalize_version_pep440(rust_ver)
    assert rc_info["version_match"] is True


def test_w6_refreshed_svgs_and_skill_mirror_integrity() -> None:
    """Verify all 8 W6 SVGs (XML/zero-ext-URL/UTF-8 no-BOM LF) and byte-identical SKILL mirrors."""
    repo_root = Path(__file__).resolve().parents[1]
    assets_dir = repo_root / "assets"
    if not assets_dir.is_dir():
        return

    expected_svgs = [
        "rfauto-ecosystem-light.svg",
        "rfauto-ecosystem-dark.svg",
        "rfauto-ecosystem-zh-light.svg",
        "rfauto-ecosystem-zh-dark.svg",
        "helm-architecture-light.svg",
        "helm-architecture-dark.svg",
        "helm-architecture-zh-light.svg",
        "helm-architecture-zh-dark.svg",
    ]
    for name in expected_svgs:
        svg_path = assets_dir / name
        assert svg_path.is_file(), f"Missing SVG asset: {name}"
        raw = svg_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {name}"
        assert b"\r\n" not in raw, f"CRLF found in {name}"
        text = raw.decode("utf-8")
        ET.fromstring(text)
        stripped = text.replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"https?://", stripped), f"External URL found in {name}"

    skill_a = repo_root / "skills" / "rfauto-helm" / "SKILL.md"
    skill_b = repo_root / ".agents" / "skills" / "rfauto-helm" / "SKILL.md"
    if skill_a.is_file() and skill_b.is_file():
        ba = skill_a.read_bytes()
        bb = skill_b.read_bytes()
        assert ba == bb
        assert hashlib.sha256(ba).hexdigest() == hashlib.sha256(bb).hexdigest()
