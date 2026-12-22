"""T-01: Clean-room Apache-2.0 legal boundary, zero-`rfauto` isolation & metadata guards."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.spi import (
    EngineIdentity,
    SolveReceipt,
    SParamData,
    build_partial_measured_mask,
    normalize_measured_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BANNED_IMPORTS = {
    "emerge",
    "sparta_solver",
    "sparta",
    "corvid",
    "corvid_solver",
    "egglog",
    "rfauto",
}


def test_t01_no_gpl_agpl_or_banned_imports_in_python() -> None:
    """T-01: Verify zero GPL/AGPL, banned solvers, or `import rfauto` in python/rfauto_helm."""
    py_root = REPO_ROOT / "python" / "rfauto_helm"
    violations: list[str] = []
    for py_file in py_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in BANNED_IMPORTS:
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in BANNED_IMPORTS:
                    violations.append(f"{py_file}: from {node.module} import ...")
    assert not violations, f"Clean-room / isolation violations found: {violations}"


def test_t01_no_gpl_or_openmp_in_manifests() -> None:
    """T-01: Verify pyproject.toml and Cargo.toml contain zero GPL/AGPL deps or OpenMP."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    cargo = (REPO_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8").lower()

    for token in ("emerge", "sparta-solver", "corvid-solver", "egglog"):
        assert token not in pyproject, f"Forbidden dependency {token!r} in pyproject.toml"
        assert token not in cargo, f"Forbidden dependency {token!r} in Cargo.toml"
    assert "openmp" not in cargo and "libiomp" not in cargo


def test_t01_pyproject_metadata_integrity() -> None:
    """T-01: Guard against TOML table swallowing under [project] (Master Standard §5.2)."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert "dependencies" in proj and "numpy>=1.26" in proj["dependencies"]
    assert "requires-python" in proj and proj["requires-python"] == ">=3.11"
    assert "urls" in proj and "Repository" in proj["urls"]
    assert "entry-points" in proj and "rfauto.solvers" in proj["entry-points"]
    assert proj["entry-points"]["rfauto.solvers"]["rfauto_helm"] == (
        "rfauto_helm.plugin:rfauto_helm_solver"
    )
    assert "scripts" in proj and "rfauto-helm" in proj["scripts"]


def test_t01_plugin_singleton_and_spi_duck_typing() -> None:
    """T-01: Pre-instantiated singleton plugin + duck-typed SolveReceipt + #314 mask checks."""
    caps = rfauto_helm_solver.capabilities()
    assert caps["standalone"] is True
    assert caps["uses_llm"] is False
    assert caps["license"] == "Apache-2.0"

    freqs = np.array([1e9, 2e9, 3e9], dtype=np.float64)
    s_mat = np.zeros((3, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = 0.9
    receipt = rfauto_helm_solver.solve(
        {"freqs_hz": freqs, "s_matrix": s_mat, "excited_ports": [0]}
    )
    assert isinstance(receipt, SolveReceipt)
    assert isinstance(receipt.s_params, SParamData)
    assert isinstance(receipt.engine_identity, EngineIdentity)
    assert receipt.measured_mask is not None
    assert receipt.measured_mask.shape == (2, 2)
    assert bool(receipt.measured_mask[0, 0]) and bool(receipt.measured_mask[1, 0])
    assert not bool(receipt.measured_mask[0, 1]) and not bool(receipt.measured_mask[1, 1])

    # #314 mask normalization edge cases
    assert normalize_measured_mask(None, 2) is None
    assert np.array_equal(
        normalize_measured_mask([(1, 1), (2, 1)], 2),
        build_partial_measured_mask([0], 2),
    )
    with pytest.raises(ValueError, match="out of range"):
        normalize_measured_mask([(3, 1)], 2)
    with pytest.raises(ValueError, match="strictly ascending"):
        SParamData(
            freqs_hz=np.array([2e9, 1e9]),
            s_matrix=np.zeros((2, 1, 1), dtype=np.complex128),
            port_z=np.array([50.0]),
            source="bad",
        )
    with pytest.raises(TypeError, match="Mapping"):
        rfauto_helm_solver.solve(object())


def test_t01_public_docs_hygiene() -> None:
    """T-01: Verify public docs are UTF-8 (no BOM / U+FFFD), no hype words, no local paths."""
    banned_tokens = (
        "\ufffd",
        "empower",
        "seamless",
        "next-generation",
        "all-in-one",
        "game-changing",
        "赋能",
        "一站式",
        "全链路",
        "颠覆性",
        "无缝衔接",
        "d:\\rfautohelm",
        "e:\\hfss_connect",
        "d:\\rfcontract",
        "c:\\users\\",
    )
    docs = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README_zh.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "THIRD_PARTY_LICENSES.md",
        REPO_ROOT / "docs" / "ARCHITECTURE.md",
        REPO_ROOT / "docs" / "FIDELITY.md",
        REPO_ROOT / "docs" / "MATHEMATICAL_SPEC.md",
        REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md",
    ]
    for path in docs:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {path.name}"
        text = raw.decode("utf-8").lower()
        for tok in banned_tokens:
            assert tok not in text, f"Forbidden token {tok!r} found in {path.name}"
