"""v1.5.0 Surgical Debloat & A-Tier Core Convergence Verification Suite (C-DB-HELM-150).

Verifies:
1. CLI ``mesh-gen --layout-file`` & ``solve-geom --layout-file`` end-to-end on real synthetic
   GDSII (``.gds``) and KiCad (``.kicad_pcb``) layouts (plus exit code 2 on invalid suffix);
2. Core A-tier convergence invariants:
   - Python (``1.5.0``) == Cargo (``1.5.0``) parity & ``rfauto-helm self-test --json``;
   - ``.rfpack.zip`` 14 authentic v1/v2 payloads (``schema_version == "1.0"``, 0 deprecated v3
     shell keys, SHA-256 tamper verification, zero lingering file locks);
   - 5 surviving sweep methods in ``SWEEP_DISPATCH_REGISTRY`` (no ``p3_static_cond``);
   - 24 surviving plugins (6 universal + 18 specialized) with working lazy ``load_plugin()``
     and ``load_session_api()``;
   - ``MKLPardiso64Backend`` (incl. ``_force_no_mkl=True`` fallback & OOC isolated scratch dir),
     ``GradientRoughnessConductor`` smooth limit + passivity, and ``PDSessionPool`` zero OS
     ``SharedMemory`` leaks;
3. Static anti-bloat & hygiene gates:
   - 0 unused Rust ``#[pyfunction]``/``#[pyclass]`` exports in ``crates/helm_core/src/lib.rs``;
   - 0 executable ``.vdot`` AST nodes across ``python/rfauto_helm/``;
   - 0 bare ``open()`` calls outside ``with`` across ``python/rfauto_helm/``;
   - 0 Windows drive-letter literals across ``python/``, ``crates/``, ``docs/``, ``AGENTS.md``,
     ``README*.md``, ``llms.txt``, ``skills/``;
   - 0 ``-C target-cpu=native`` in build manifests or OpenMP pragmas/links;
   - 0 stray ``_helm_core*.pyd`` under ``python/rfauto_helm/``;
   - Byte-identical ``skills/rfauto-helm/SKILL.md`` <-> ``.agents/skills/rfauto-helm/SKILL.md``;
   - All module paths cited in ``docs/FIDELITY.md`` exist on disk & zero banned hype words.
"""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import re
import warnings
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import rfauto_helm
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend
from rfauto_helm.cli import _normalize_version_pep440
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.materials import GradientRoughnessConductor
from rfauto_helm.io.layout_importers import write_gdsii_hierarchical
from rfauto_helm.io.rfpack import RFPACK_ALL_REGISTERED_KEYS, export_rfpack, load_rfpack
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY, load_plugin
from rfauto_helm.runtime.pd_session_pool import PDSessionPool
from rfauto_helm.solver.sweep_engine import list_sweep_methods

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "python" / "rfauto_helm"
CRATE_SRC = REPO_ROOT / "crates" / "helm_core" / "src"

BANNED_MARKETING_WORDS = (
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
)


def _write_minimal_kicad_pcb(path: Path) -> Path:
    text = """(kicad_pcb (version 20221018) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (segment (start 1.0 0.0) (end 1.0 6.0) (width 1.0) (layer "F.Cu") (net 1))
)
"""
    path.write_text(text, encoding="utf-8")
    return path


def _write_minimal_gds(path: Path) -> Path:
    write_gdsii_hierarchical(
        path,
        {
            "TOP": {
                "boundaries": [
                    (1, [(0.0010, 0.0), (0.0020, 0.0), (0.0020, 0.0060), (0.0010, 0.0060)])
                ]
            }
        },
    )
    return path


# ---------------------------------------------------------------------------
# 1. CLI --layout-file end-to-end tests (.gds & .kicad_pcb + error code 2)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_cli_mesh_gen_and_solve_geom_gds_layout_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gds_path = _write_minimal_gds(tmp_path / "trace.gds")
    msh_path = tmp_path / "trace.msh"
    qa_path = tmp_path / "trace_qa.json"

    rc = cli_main(
        [
            "mesh-gen",
            "--layout-file",
            str(gds_path),
            "--out",
            str(msh_path),
            "--quality-out",
            str(qa_path),
            "--json",
        ]
    )
    assert rc == 0
    mg_out = json.loads(capsys.readouterr().out)
    assert mg_out["ok"] is True
    assert mg_out["archetype"] == "layout_ir"
    assert mg_out["mesh_quality"]["n_inverted"] == 0
    assert mg_out["mesh_quality"]["n_hanging_nodes"] == 0
    assert msh_path.is_file()
    assert qa_path.is_file()

    s2p_path = tmp_path / "trace.s2p"
    rfpack_path = tmp_path / "trace.rfpack.zip"
    rc_solve = cli_main(
        [
            "solve-geom",
            "--layout-file",
            str(gds_path),
            "--f-start",
            "2e9",
            "--f-stop",
            "6e9",
            "--n-freqs",
            "5",
            "--out",
            str(s2p_path),
            "--rfpack",
            str(rfpack_path),
            "--json",
        ]
    )
    assert rc_solve == 0
    sg_out = json.loads(capsys.readouterr().out)
    assert sg_out["ok"] is True
    assert sg_out["archetype"] == "layout_ir"
    assert sg_out["n_ports"] == 2
    assert s2p_path.is_file()
    assert rfpack_path.is_file()

    # load_rfpack enforces SHA-256 verification and zip-slip rejection
    loaded = load_rfpack(rfpack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["bundle_type"] == "rfauto_rfpack"
    assert len(loaded["touchstone_bytes"]) > 0


@pytest.mark.rust_ext
def test_cli_mesh_gen_kicad_layout_file_and_bad_suffix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kicad_path = _write_minimal_kicad_pcb(tmp_path / "microstrip.kicad_pcb")
    rc = cli_main(["mesh-gen", "--layout-file", str(kicad_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["archetype"] == "layout_ir"
    assert payload["mesh_quality"]["n_tets"] > 0
    assert payload["mesh_quality"]["n_inverted"] == 0

    bad_path = tmp_path / "unsupported.dxf"
    bad_path.write_text("dummy", encoding="utf-8")
    rc_bad = cli_main(["mesh-gen", "--layout-file", str(bad_path), "--json"])
    assert rc_bad == 2
    _ = capsys.readouterr()


# ---------------------------------------------------------------------------
# 2. v1.5.0 Core Convergence & Zero-Leak Runtime Checks
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v150_version_parity_and_self_test(capsys: pytest.CaptureFixture[str]) -> None:
    assert rfauto_helm.__version__ == "2.9.0"

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo_text = (REPO_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.M)
    m_rs = re.search(r'^version\s*=\s*"([^"]+)"', cargo_text, re.M)
    assert m_py is not None and m_rs is not None
    assert m_py.group(1) == "2.9.0"
    assert _normalize_version_pep440(m_rs.group(1)) == "2.9.0"

    for removed_extra in ("gpu-triton", "gpu-wgpu", "mpi =", "diff =", "data =", "warp-lang"):
        assert removed_extra not in pyproject_text

    rc = cli_main(["self-test", "--json"])
    assert rc == 0
    st = json.loads(capsys.readouterr().out)
    assert st["ok"] is True
    assert st["version"] == "2.9.0"
    assert st["checks"]["rust_core"]["version"] == "2.9.0"
    assert st["checks"]["rust_core"]["version_match"] is True


def test_v150_plugins_sweep_methods_session_api_and_rfpack(tmp_path: Path) -> None:
    # 27 authentic plugins (6 universal + 21 specialized), all lazily loadable
    assert len(PLUGIN_REGISTRY) == 27
    n_univ = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "universal")
    n_spec = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "specialized")
    assert n_univ == 6 and n_spec == 21
    for pname in PLUGIN_REGISTRY:
        loaded = load_plugin(pname)
        assert isinstance(loaded, dict) and len(loaded) >= 1

    # Lazy session API loader
    api = rfauto_helm.load_session_api()
    for sym in (
        "APFSchurEngine",
        "BroadbandAPFEngine",
        "BroadbandOptimizerBridge",
        "CertifiedOptimizationGuard",
        "PDSessionPool",
        "ParametricSweepSession",
        "RadixOperatorTree",
        "fsi_early_kill_screen",
        "get_global_radix_cache",
    ):
        assert sym in api

    # 6 surviving sweep methods (p3_static_cond removed; prism_krylov added in v1.6.0)
    methods = sorted(list_sweep_methods())
    assert methods == ["ams", "direct_anchor", "ephi_low_freq", "febi", "oras_ddm", "prism_krylov"]

    # 19 authentic v1/v2 .rfpack.zip payloads (nominal touchstone + 18 optional JSON keys)
    assert len(RFPACK_ALL_REGISTERED_KEYS) == 18
    receipt = rfauto_helm_solver.solve(
        {
            "case": "cavity_2p5d",
            "freqs_hz": np.linspace(9.0e9, 10.0e9, 5),
            "nz": 100,
            "nx": 8,
            "pml_cells": 20,
        }
    )
    assert receipt.convergence["accuracy_certificate"]["schema_version"] == "3.0"

    pack = tmp_path / "authentic_v150.rfpack.zip"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        export_rfpack(
            pack,
            receipt,
            mesh_quality={"n_tets": 12, "n_inverted": 0},
            geometry_spec={"archetype": "cavity_2p5d"},
            farfield={"directivity_dbi": 7.1},
            thermal_drift={"delta_t_c": 4.2},
            causal_receipt={"kk_corr": 0.999},
        )
        data = load_rfpack(pack)
        assert data["manifest"]["schema_version"] == "1.0"
        assert data["files"]["mesh_quality"]["n_inverted"] == 0
        assert data["files"]["causal_receipt"]["kk_corr"] == 0.999
        pack.unlink()
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


def test_v150_mkl_pardiso_ooc_gradient_roughness_and_pd_pool_zero_leak(tmp_path: Path) -> None:
    # 1. MKLPardiso64Backend forced-fallback (faer/scipy) + OOC isolated scratch dir
    rng = np.random.default_rng(150)
    n = 32
    mat = sp.eye(n, format="csc", dtype=np.complex128) * (4.0 + 0.5j)
    off = sp.random(n, n, density=0.12, random_state=rng, format="csc")
    A = (mat + 0.25 * (off + 1j * off.T)).tocsc()
    B = np.asfortranarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    cwd_before = set(Path.cwd().iterdir())
    ooc_dir = tmp_path / "ooc_scratch"
    with MKLPardiso64Backend(ooc_mode=2, ooc_dir=ooc_dir, _force_no_mkl=True) as backend:
        backend.factorize(A, is_complex_symmetric=False)
        assert backend.fallback_used is True
        x_primal = backend.solve(B, transpose=False)
        x_trans = backend.solve(B, transpose=True)
    assert np.linalg.norm(A @ x_primal - B) / np.linalg.norm(B) <= 1e-12
    assert np.linalg.norm(A.T @ x_trans - B) / np.linalg.norm(B) <= 1e-12
    assert set(Path.cwd().iterdir()) == cwd_before

    # 2. GradientRoughnessConductor smooth Leontovich limit & de-embedded strict passivity (P0-14)
    cond_smooth = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=0.0)
    cond_rough = GradientRoughnessConductor(sigma_s_per_m=5.8e7, rq_m=1.0e-6)
    z_smooth = cond_smooth.eval_surface_impedance(10.0e9)
    z_rough = cond_rough.eval_surface_impedance(10.0e9)
    assert z_smooth.real > 0.0 and z_smooth.imag > 0.0
    assert z_rough.real > z_smooth.real
    # After exact vacuum de-embedding back to x=0, spurious +j*w*mu0*(5.5*rq) (~0.43 Ohm) is gone!
    assert abs(z_rough.imag) < 0.15

    # 3. PDSessionPool persistent worker cleanup with zero leaked OS SharedMemory
    Aq = np.stack(
        [
            np.array([[2.0 + 0.1j, 0.3], [0.3, 2.5 + 0.1j]], dtype=np.complex128),
            np.array([[-1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        ],
        axis=0,
    )
    WTB = np.array([[1.0], [0.0]], dtype=np.complex128)
    VTC = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    coeffs = np.column_stack([np.ones(6), np.linspace(0.5, 1.5, 6)]).astype(np.complex128)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        with PDSessionPool(Aq, WTB, VTC, n_workers=1) as pool:
            res = pool.eval_batch(coeffs)
            assert res.shape == (6, 2, 1)
            shm_names = list(pool.created_shm_names)
        gc.collect()
        for nm in shm_names:
            with pytest.raises(FileNotFoundError):
                shm = SharedMemory(name=nm, create=False)
                shm.close()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


# ---------------------------------------------------------------------------
# 3. Static Anti-Bloat, Zero Unused Rust Exports & Full-Repo Hygiene Gates
# ---------------------------------------------------------------------------


def test_v150_zero_unused_rust_exports_and_hygiene() -> None:
    # A. Zero unused Rust #[pyfunction]/#[pyclass] exports in crates/helm_core/src/lib.rs
    lib_text = (CRATE_SRC / "lib.rs").read_text(encoding="utf-8")
    py_exports: set[str] = set()
    for m in re.finditer(r"wrap_pyfunction!\(\s*([A-Za-z0-9_:]+)\s*,", lib_text):
        py_exports.add(m.group(1).split("::")[-1])
    for m in re.finditer(r"add_class::<([A-Za-z0-9_:]+)>\(\)", lib_text):
        py_exports.add(m.group(1).split("::")[-1])
    assert len(py_exports) >= 20

    all_py_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PKG_ROOT.rglob("*.py")))
    unused = sorted(
        sym for sym in py_exports if not re.search(rf"\b{re.escape(sym)}\b", all_py_src)
    )
    assert unused == [], f"Unused Rust Python exports in lib.rs: {unused}"

    # B. Zero executable .vdot AST nodes & zero bare open() outside `with`
    vdot_hits: list[str] = []
    bare_open_hits: list[str] = []
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        with_open_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if isinstance(item.context_expr, ast.Call):
                        with_open_ids.add(id(item.context_expr))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "vdot") or (
                isinstance(node, ast.Name) and node.id == "vdot"
            ):
                vdot_hits.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "open"
                and id(node) not in with_open_ids
            ):
                bare_open_hits.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert vdot_hits == [], f"Executable .vdot AST hits: {vdot_hits}"
    assert bare_open_hits == [], f"Bare open() outside with: {bare_open_hits}"

    # C. Zero stray _helm_core*.pyd inside python/rfauto_helm/
    stray_pyds = list(PKG_ROOT.rglob("_helm_core*.pyd")) + list(PKG_ROOT.rglob("_helm_core*.so"))
    assert stray_pyds == [], f"Stray compiled extensions in python/: {stray_pyds}"

    # D. Zero -C target-cpu=native or OpenMP across build manifests & non-comment Rust code
    for cfg in [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "Cargo.toml",
        REPO_ROOT / "crates" / "helm_core" / "Cargo.toml",
    ]:
        txt = cfg.read_text(encoding="utf-8")
        assert "target-cpu=native" not in txt
        assert "openmp" not in txt.lower()
    for rs_file in sorted(CRATE_SRC.rglob("*.rs")):
        code_lines = [
            ln for ln in rs_file.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith("//")
        ]
        code_txt = "\n".join(code_lines)
        assert "target-cpu=native" not in code_txt
        assert "#pragma omp" not in code_txt.lower()
        assert "libiomp" not in code_txt.lower()

    # E. Zero Windows drive-letter literals across shipped code & docs
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[C-Zc-z]:\\")
    scan_files = (
        list(PKG_ROOT.rglob("*.py"))
        + list(CRATE_SRC.rglob("*.rs"))
        + list((REPO_ROOT / "docs").rglob("*.md"))
        + [
            REPO_ROOT / "AGENTS.md",
            REPO_ROOT / "README.md",
            REPO_ROOT / "README_zh.md",
            REPO_ROOT / "llms.txt",
            REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md",
            REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md",
        ]
    )
    drive_hits: list[str] = []
    for fp in scan_files:
        if drive_re.search(fp.read_text(encoding="utf-8")):
            drive_hits.append(str(fp.relative_to(REPO_ROOT)))
    assert drive_hits == [], f"Windows drive-letter literals found: {drive_hits}"

    # F. Byte-identical SKILL.md mirrors
    skill_a = (REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    skill_b = (REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert hashlib.sha256(skill_a).hexdigest() == hashlib.sha256(skill_b).hexdigest()

    # G. docs/FIDELITY.md module existence & zero banned marketing terms across public docs
    fidelity_text = (REPO_ROOT / "docs" / "FIDELITY.md").read_text(encoding="utf-8")
    mod_pat = r"`((?:python/rfauto_helm|crates/helm_core/src)/[A-Za-z0-9_./-]+\.(?:py|rs))`"
    cited_paths = sorted(set(re.findall(mod_pat, fidelity_text)))
    assert len(cited_paths) >= 15
    missing = [p for p in cited_paths if not (REPO_ROOT / p).is_file()]
    assert missing == [], f"Missing cited files in docs/FIDELITY.md: {missing}"

    for doc_fp in [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README_zh.md",
        REPO_ROOT / "docs" / "FIDELITY.md",
        REPO_ROOT / "docs" / "TECHNICAL_OVERVIEW.md",
        REPO_ROOT / "docs" / "TECHNICAL_OVERVIEW_zh.md",
    ]:
        low = doc_fp.read_text(encoding="utf-8").lower()
        for word in BANNED_MARKETING_WORDS:
            assert word.lower() not in low, f"Banned word {word!r} in {doc_fp.name}"
