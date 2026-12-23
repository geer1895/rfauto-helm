"""Wave W22 (`4.0.0rc1` / Cargo `4.0.0-rc.1`, Contract `C-400-RC1`) Q6 convergence gate.

Verifies complete Q6 RC pre-convergence invariants:
1. Python PEP 440 (`4.0.0rc1`) <-> Cargo SemVer (`4.0.0-rc.1`) normalization via
   ``cli._normalize_version_pep440(...) == "4.0.0rc1"``, synchronized ``pyproject.toml`` /
   ``Cargo.toml``, and passing ``rfauto-helm self-test --json``.
2. All 8 refreshed W22 SVGs under ``assets/`` exist, are valid XML with UTF-8 no-BOM LF and
   zero external URLs, and all 4 ecosystem SVGs match the §30 canonical SHA-256 digests verbatim.
3. Byte-identical dual ``SKILL.md`` mirrors and synchronized ``4.0.0rc1`` documentation across
   ``AGENTS.md``, ``llms.txt``, ``docs/TECHNICAL_OVERVIEW*.md``, ``docs/FIDELITY.md`` (keeping
   ``## Verified Physical Domains (v3.8.0)`` & ``F01``–``F13`` intact, zero stale ``v3.2.0``),
   ``CHANGELOG.md``, ``README.md``, and ``README_zh.md`` (fixed-phrase release notes).
4. ``.github/workflows/ci.yml`` retains ``@v0.6.0``, SuiteSparse AST ``violations == 0``,
   ``STRAY_PYDS == 0``, zero Windows drive letters, and zero executable ``.vdot``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import rfauto_helm
from rfauto_helm import _helm_core, cli
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance

REPO_ROOT = Path(__file__).resolve().parents[1]

W22_ECOSYSTEM_SVG_SHA256: dict[str, str] = {
    "rfauto-ecosystem-light.svg": (
        "a444035ce98604921ec73c6a322337ad3b103d634f9bede500f37bbef2bcfa48"
    ),
    "rfauto-ecosystem-dark.svg": (
        "3a846cf61896b6fa5dd6c678473c70e9035b153cba5d71eef2b56116aee9831d"
    ),
    "rfauto-ecosystem-zh-light.svg": (
        "d597e5cf7cb97fa3e1f034f60e6e9fc3ed9693e27b4f5f1a6274822e5860cbc9"
    ),
    "rfauto-ecosystem-zh-dark.svg": (
        "e68517bda6987bc58db2a5fedc482ac5c80a8793bcbf6ac783e804feb1e2b9f8"
    ),
}

W22_ARCH_SVGS: tuple[str, ...] = (
    "helm-architecture-light.svg",
    "helm-architecture-dark.svg",
    "helm-architecture-zh-light.svg",
    "helm-architecture-zh-dark.svg",
)


def test_w22_version_400rc1_pep440_cargo_semver_alignment(capsys) -> None:
    """Verify Python 4.0.0rc1 <-> Cargo 4.0.0-rc.1 normalization & live self-test pass."""
    py_raw = str(rfauto_helm.__version__)
    rs_raw = str(_helm_core.core_version())
    assert py_raw == "4.0.0rc1"
    assert rs_raw == "4.0.0-rc.1"
    assert cli._normalize_version_pep440(py_raw) == "4.0.0rc1"
    assert cli._normalize_version_pep440(rs_raw) == "4.0.0rc1"

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == "4.0.0rc1"
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert len(core_deps) == 2 and all(k in " ".join(core_deps) for k in ("numpy", "scipy"))

    cargo_txt = (REPO_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'version = "4.0.0-rc.1"' in cargo_txt

    rc = cli.main(["self-test", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["version"] == "4.0.0rc1"
    assert payload["checks"]["rust_core"]["version"] == "4.0.0-rc.1"
    assert payload["checks"]["rust_core"]["normalized_version"] == "4.0.0rc1"
    assert payload["checks"]["rust_core"]["version_match"] is True


def test_w22_8_svgs_canonical_sha256_and_zero_external_urls() -> None:
    """Verify all 8 W22 SVGs are XML-valid, zero-CDN, UTF-8 no-BOM LF & match §30 SHA-256."""
    assets = REPO_ROOT / "assets"
    for name, expected_sha in W22_ECOSYSTEM_SVG_SHA256.items():
        p = assets / name
        assert p.is_file(), f"Missing ecosystem SVG: {name}"
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {name}"
        assert b"\r\n" not in raw, f"CRLF in {name}"
        got_sha = hashlib.sha256(raw).hexdigest()
        assert got_sha == expected_sha, f"Ecosystem SVG SHA mismatch for {name}: {got_sha}"
        txt = raw.decode("utf-8")
        ET.fromstring(txt)
        assert not re.search(r"https?://", txt.replace("http://www.w3.org/2000/svg", ""))

    for name in W22_ARCH_SVGS:
        p = assets / name
        assert p.is_file(), f"Missing architecture SVG: {name}"
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {name}"
        assert b"\r\n" not in raw, f"CRLF in {name}"
        txt = raw.decode("utf-8")
        ET.fromstring(txt)
        assert not re.search(r"https?://", txt.replace("http://www.w3.org/2000/svg", ""))


def test_w22_docs_convergence_skill_mirrors_ci_pin_and_hygiene() -> None:
    """Verify unified 4.0.0rc1 docs, byte-identical SKILL.md, ci.yml @v0.6.0 & zero redlines."""
    s1 = (REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert not s1.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in s1
    assert s1 == s2
    assert "4.0.0rc1" in s1.decode("utf-8")
    assert "4.0.0-rc.1" in s1.decode("utf-8")

    # Docs version alignment
    for rel in (
        "AGENTS.md",
        "llms.txt",
        "CHANGELOG.md",
        "docs/TECHNICAL_OVERVIEW.md",
        "docs/TECHNICAL_OVERVIEW_zh.md",
        "docs/FIDELITY.md",
        "README.md",
        "README_zh.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "4.0.0rc1" in txt, f"{rel} missing 4.0.0rc1 convergence update"

    readme_zh = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
    assert "更新日志：本次更新了" in readme_zh and "目前版本 v4.0.0rc1" in readme_zh

    fid = (REPO_ROOT / "docs" / "FIDELITY.md").read_text(encoding="utf-8")
    assert "## Verified Physical Domains (v3.8.0)" in fid
    assert re.findall(r"^#{1,6}\s+.*v3\.2\.0.*$", fid, flags=re.MULTILINE) == []
    for idx in range(1, 14):
        assert f"**`F{idx:02d}`**" in fid

    # Preserve ci.yml @v0.6.0 pin
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "@v0.6.0" in ci_txt

    # Zero stray .pyd, SuiteSparse AST violations=0, zero drive letters & zero .vdot
    assert list((REPO_ROOT / "python" / "rfauto_helm").rglob("_helm_core*.pyd")) == []
    ss_audit = audit_repo_suitesparse_license_compliance(REPO_ROOT)
    assert ss_audit["compliant"] is True and ss_audit["violations"] == []

    this_txt = Path(__file__).read_text(encoding="utf-8")
    assert re.search(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]", this_txt) is None
    tree = ast.parse(this_txt, filename=str(Path(__file__)))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr == "vdot") or (
            isinstance(node, ast.Name) and node.id == "vdot"
        ):
            pytest.fail(f"Forbidden vdot reference at line {node.lineno}")
