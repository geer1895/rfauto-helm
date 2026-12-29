"""Automated doc-hygiene regression tests for `rfauto-helm`."""

from __future__ import annotations

import ast
import hashlib
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REMOVED_GHOSTS = (
    "PDSessionPool",
    "patch_array_fss",
    "package_via_diff",
    "low_freq_ephi",
    "LowFreqEPhiSystem",
)


def _doc_files() -> list[Path]:
    files: list[Path] = []
    for pat in ("README*.md", "AGENTS.md", "llms.txt", "docs/**/*.md", "skills/**/*.md"):
        files.extend(p for p in ROOT.glob(pat) if p.is_file())
    return sorted(set(files))


def test_no_ghost_symbols_in_primary_docs() -> None:
    targets = [
        ROOT / "README.md",
        ROOT / "README_zh.md",
        ROOT / "AGENTS.md",
        ROOT / "llms.txt",
    ]
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for sym in REMOVED_GHOSTS:
            if sym in text:
                hits.append(f"{path.name}: contains removed symbol {sym!r}")
    assert not hits, "Ghost symbols found:\n" + "\n".join(hits)


def test_python_doc_code_blocks_import_cleanly() -> None:
    fence_re = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
    broken: list[str] = []
    for path in _doc_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in fence_re.finditer(text):
            code = match.group(1)
            if "rfauto_helm" not in code:
                continue
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "rfauto_helm" or alias.name.startswith("rfauto_helm."):
                            try:
                                importlib.import_module(alias.name)
                            except Exception as exc:  # noqa: BLE001
                                broken.append(
                                    f"{path.relative_to(ROOT)}: import {alias.name}: {exc}"
                                )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "rfauto_helm" or mod.startswith("rfauto_helm."):
                        try:
                            m = importlib.import_module(mod)
                        except Exception as exc:  # noqa: BLE001
                            broken.append(f"{path.relative_to(ROOT)}: from {mod}: {exc}")
                            continue
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            if not hasattr(m, alias.name):
                                try:
                                    importlib.import_module(f"{mod}.{alias.name}")
                                except Exception:  # noqa: BLE001
                                    broken.append(
                                        f"{path.relative_to(ROOT)}: from {mod} import {alias.name}"
                                    )
    assert not broken, "Broken Python doc imports:\n" + "\n".join(broken)


def test_no_broken_relative_markdown_links() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
    broken: list[str] = []
    for path in _doc_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in link_re.finditer(line):
                tgt = match.group(1).strip()
                if not tgt or tgt.startswith(("http://", "https://", "mailto:", "file://", "#")):
                    continue
                if not (path.parent / tgt).exists() and not (ROOT / tgt).exists():
                    broken.append(f"{path.relative_to(ROOT)}:{lineno}: {tgt}")
    assert not broken, "Broken relative markdown links:\n" + "\n".join(broken)


def test_dual_skill_mirrors_identical_lf() -> None:
    a = (ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    b = (ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert b"\r\n" not in a and b"\r\n" not in b
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()
