"""Wave W21 (`v3.9.0 / C-390-1`, Q5 Milestone) hygiene, leak-zeroing & perf regression guard.

Enforces permanent repo-wide engineering hygiene and deterministic regression baselines:
1. Full-repo static AST & build-hygiene audit:
   - Zero executable ``.vdot`` attribute/name references across ALL ``python/rfauto_helm/**/*.py``
     (verifying the 8 text-matching files are docstring-only negative statements; 0 misuse in
     bilinear/adjoint/port paths);
   - Zero bare ``open()`` calls outside ``with`` context managers in ``python/rfauto_helm/**/*.py``;
   - Zero Windows drive letters across all Python/Rust sources and public Markdown docs;
   - Zero ``-C target-cpu=native`` in Cargo/pyproject manifests (and no ``.cargo/config.toml``
     enabling it), zero OpenMP in Rust code/manifests, ``STRAY_PYDS == 0``;
   - Full-repo SuiteSparse GPL license firewall AST audit (``compliant=True, violations=[]``).
2. Resource-handle, ``SharedMemory`` & OOC isolation zero-leak verification:
   - ``PDSessionPool`` (2 persistent spawn workers) matches direct solve ``<= 1e-13`` and leaves
     0 lingering OS ``SharedMemory`` segments after context exit;
   - ``MKLPardiso64Backend(ooc_mode=2, ooc_dir=...)`` solves both ``A x = b`` and strict
     non-conjugate ``A^T y = b`` (``<= 1e-12``) with zero CWD file pollution;
   - ``export_rfpack`` / ``load_rfpack`` round-trips SHA-256 cleanly and leaves zero file locks
     on immediate ``unlink()``;
   - Zero ``ResourceWarning`` emitted across the entire lifecycle.
3. Lightweight deterministic performance, memory & physical accuracy regression snapshot:
   - ``cavity_2p5d`` (51 freqs), ``SparseTensorIR`` (``512x512`` ``SELL-C-sigma``), and
     Kirby-Logg Rust ``rayon`` ``p=2`` tet assembly (``576`` tets / ``4,468`` DOFs).
4. Synchronized ``3.9.0`` Python/Cargo version lock, ``ci.yml`` ``@v0.6.0`` pin & byte-identical
   ``SKILL.md`` dual mirrors.
"""

from __future__ import annotations

import ast
import gc
import hashlib
import os
import re
import tempfile
import time
import tomllib
import tracemalloc
import warnings
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance
from rfauto_helm.fem.nedelec_p2_ref import assemble_nedelec_p2_ref, extract_tet_p2_dofs
from rfauto_helm.fem.rf_mesher import _generate_graded_box_fast
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.runtime.pd_session_pool import PDSessionPool
from rfauto_helm.solver.sparse_tensor_ir import (
    SparseTensorIR,
    bilin_contract_gold_ref,
    spmv_gold_ref,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w21_static_ast_vdot_open_license_and_build_hygiene() -> None:
    """Audit ALL 137+ Python files, 36+ Rust files, manifests & public docs for zero violations."""
    py_files = sorted((REPO_ROOT / "python" / "rfauto_helm").rglob("*.py"))
    rs_files = sorted((REPO_ROOT / "crates" / "helm_core" / "src").rglob("*.rs"))
    assert len(py_files) >= 137
    assert len(rs_files) >= 36

    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    vdot_ast_calls: list[str] = []
    bare_opens: list[str] = []
    drive_hits: list[str] = []
    openmp_hits: list[str] = []

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        txt = py_path.read_text(encoding="utf-8")
        if drive_re.search(txt):
            drive_hits.append(rel)
        tree = ast.parse(txt, filename=rel)

        # Collect Call nodes managed directly by a `with` statement
        managed_call_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if isinstance(item.context_expr, ast.Call):
                        managed_call_ids.add(id(item.context_expr))

        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "vdot") or (
                isinstance(node, ast.Name) and node.id == "vdot"
            ):
                vdot_ast_calls.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Call) and id(node) not in managed_call_ids:
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id == "open":
                    bare_opens.append(f"{rel}:{node.lineno}")

    assert vdot_ast_calls == [], f"Executable .vdot found in python/rfauto_helm: {vdot_ast_calls}"
    assert bare_opens == [], f"Bare open() outside 'with' found: {bare_opens}"

    for rs_path in rs_files:
        rel = rs_path.relative_to(REPO_ROOT).as_posix()
        txt = rs_path.read_text(encoding="utf-8")
        if drive_re.search(txt):
            drive_hits.append(rel)
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            low = stripped.lower()
            if "openmp" in low or "libiomp" in low:
                openmp_hits.append(f"{rel}:{lineno}: {stripped}")

    assert openmp_hits == [], f"Forbidden OpenMP code references in Rust: {openmp_hits}"

    # Check public markdown docs for zero drive letters
    public_docs = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README_zh.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "llms.txt",
        REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
    ]
    for doc_path in public_docs:
        if doc_path.is_file():
            rel = doc_path.relative_to(REPO_ROOT).as_posix()
            if drive_re.search(doc_path.read_text(encoding="utf-8")):
                drive_hits.append(rel)
    assert drive_hits == [], f"Windows drive letters found in repo files: {drive_hits}"

    # Zero -C target-cpu=native & zero OpenMP in build manifests
    for rel_manifest in ("Cargo.toml", "crates/helm_core/Cargo.toml", "pyproject.toml"):
        mtxt = (REPO_ROOT / rel_manifest).read_text(encoding="utf-8").lower()
        assert "target-cpu=native" not in mtxt, f"target-cpu=native in {rel_manifest}"
        assert "openmp" not in mtxt and "libiomp" not in mtxt
    cargo_cfg = REPO_ROOT / ".cargo" / "config.toml"
    if cargo_cfg.is_file():
        assert "target-cpu=native" not in cargo_cfg.read_text(encoding="utf-8").lower()

    # Zero untracked/stray _helm_core*.pyd inside python/rfauto_helm
    stray_pyds = list((REPO_ROOT / "python" / "rfauto_helm").rglob("_helm_core*.pyd"))
    assert stray_pyds == [], f"Stray compiled extension(s) inside source tree: {stray_pyds}"

    # Full-repo SuiteSparse GPL AST license firewall audit
    ss_audit = audit_repo_suitesparse_license_compliance(REPO_ROOT)
    assert ss_audit["compliant"] is True
    assert ss_audit["violations"] == []
    assert int(ss_audit["files_scanned"]) >= 137


def test_w21_zero_handle_leak_pd_pool_ooc_and_rfpack() -> None:
    """Verify zero SharedMemory leaks, zero OOC CWD pollution, zero lock leaks & 0 warnings."""
    rng = np.random.default_rng(20261223)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        # 1. PDSessionPool (2 persistent workers): exact numerical parity + 0 leaked SharedMemory
        Aq = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
        for q in range(3):
            Aq[q] = 0.5 * (Aq[q] + Aq[q].T) + 4.5 * np.eye(6)
        WTB = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
        VTC = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
        coeffs = np.column_stack(
            [np.ones(16), np.linspace(0.5, 1.5, 16), np.linspace(0.2, 0.8, 16)]
        )
        A_ref = np.einsum("mq,qij->mij", coeffs, Aq, optimize=True)
        Y_ref = np.linalg.solve(A_ref, np.broadcast_to(WTB, (16, 6, 2)))
        S_ref = np.einsum("kj,mki->mji", VTC, Y_ref, optimize=True)

        with PDSessionPool(Aq, WTB, VTC, n_workers=2) as pool:
            s1 = pool.eval_batch(coeffs)
            s2 = pool.eval_batch(coeffs)
            assert pool.pool_spawns == 1
            assert pool.batches_evaluated == 2
            shm_names = list(pool.created_shm_names)

        assert float(np.max(np.abs(s1 - S_ref))) <= 1.0e-13
        assert float(np.max(np.abs(s2 - S_ref))) <= 1.0e-13
        assert len(shm_names) == 3

        leaked_shms: list[str] = []
        for name in shm_names:
            try:
                seg = SharedMemory(name=name)
                seg.close()
                leaked_shms.append(name)
            except FileNotFoundError:
                pass
        assert leaked_shms == [], f"Leaked OS SharedMemory segments: {leaked_shms}"

        # 2. pardiso_64 OOC isolated directory: exact A & A^T solves + zero CWD file pollution
        cwd_before = set(os.listdir(REPO_ROOT))
        with tempfile.TemporaryDirectory() as ooc_td:
            n_ooc = 48
            sub = np.full(n_ooc - 1, -1.0 + 0.04j, dtype=np.complex128)
            sup = np.full(n_ooc - 1, -0.85 + 0.12j, dtype=np.complex128)
            diag = np.full(n_ooc, 4.0 - 0.25j, dtype=np.complex128)
            A_ooc = sparse.diags([sub, diag, sup], [-1, 0, 1], format="csr")
            b_ooc = rng.normal(size=n_ooc) + 1j * rng.normal(size=n_ooc)
            with MKLPardiso64Backend(ooc_mode=2, ooc_dir=ooc_td) as solver64:
                solver64.factorize(A_ooc, is_complex_symmetric=False)
                x_fwd = solver64.solve(b_ooc)
                x_tr = solver64.solve(b_ooc, transpose=True)
            res_fwd = float(np.linalg.norm(A_ooc @ x_fwd - b_ooc) / np.linalg.norm(b_ooc))
            res_tr = float(np.linalg.norm(A_ooc.T @ x_tr - b_ooc) / np.linalg.norm(b_ooc))
            assert res_fwd <= 1.0e-12
            assert res_tr <= 1.0e-12
        cwd_after = set(os.listdir(REPO_ROOT))
        assert sorted(cwd_after - cwd_before) == [], (
            f"OOC solve polluted repo CWD: {sorted(cwd_after - cwd_before)}"
        )

        # 3. .rfpack.zip v3 export/load + immediate Windows unlink (zero open ZIP locks)
        rec = rfauto_helm_solver.solve(
            {"case": "cavity_2p5d", "freqs_hz": np.linspace(8.2e9, 12.4e9, 11)}
        )
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "w21_hygiene.rfpack.zip"
            export_rfpack(
                zp,
                rec,
                extra_payloads={"mesh_quality": {"n_inverted": 0, "n_hanging_nodes": 0}},
            )
            loaded = load_rfpack(zp)
            assert loaded["manifest"]["schema_version"] == "1.0"
            assert loaded["files"]["mesh_quality"]["n_inverted"] == 0
            zp.unlink()
            assert not zp.exists()

        gc.collect()
        resource_warns = [str(w.message) for w in caught]
        assert resource_warns == [], f"Unexpected ResourceWarning(s): {resource_warns}"


def test_w21_core_perf_memory_regression_snapshot() -> None:
    """Capture & guard deterministic timing, memory & physical accuracy on 3 core workloads."""
    # Workload A: cavity_2p5d 51-freq sweep (passivity, anchor reuse, traced memory)
    tracemalloc.start()
    t0 = time.perf_counter()
    rec = rfauto_helm_solver.solve(
        {"case": "cavity_2p5d", "freqs_hz": np.linspace(8.2e9, 12.4e9, 51)}
    )
    t_cavity_ms = (time.perf_counter() - t0) * 1.0e3
    _, peak_cav_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_sv = float(np.max(np.linalg.svd(rec.s_params.s_matrix, compute_uv=False)))
    assert max_sv <= 1.0005, f"Non-passive cavity_2p5d sweep: max_sv={max_sv}"
    assert int(rec.convergence["n_anchors"]) <= 15
    assert int(rec.convergence["n_variational_skips"]) >= 50
    assert t_cavity_ms < 5000.0
    assert peak_cav_bytes / 1.0e6 < 150.0

    # Workload B: SparseTensorIR 512x512 SELL-C-sigma Rust SpMV & non-conjugate bilinear dot
    rng = np.random.default_rng(42)
    n = 512
    d0 = (5.0 - 0.2j) + rng.normal(0.0, 0.1, n)
    d1 = (-1.0 + 0.05j) + 0.02 * rng.normal(size=n - 1)
    d4 = (0.25 - 0.03j) + 0.01 * rng.normal(size=n - 4)
    A = sparse.diags([d4, d1, d0, d1, d4], [-4, -1, 0, 1, 4], format="csr")
    u = rng.normal(size=n) + 1j * rng.normal(size=n)
    v = rng.normal(size=n) + 1j * rng.normal(size=n)

    t0 = time.perf_counter()
    ir = SparseTensorIR(A, sparse_format="sell_c_sigma", n_rhs_hint=2, slice_c=8, sigma=32)
    y = ir.spmv(v)
    b_val = complex(ir.bilin_contract(u, v))
    t_ir_ms = (time.perf_counter() - t0) * 1.0e3

    assert ir.uses_rust is True
    y_g = spmv_gold_ref(A, v)
    b_g = complex(bilin_contract_gold_ref(A, u, v))
    spmv_err = float(np.linalg.norm(y - y_g) / np.linalg.norm(y_g))
    bilin_err = abs(b_val - b_g) / max(abs(b_g), 1.0e-15)
    assert spmv_err <= 1.0e-13
    assert bilin_err <= 1.0e-13
    assert t_ir_ms < 500.0

    # Workload C: Kirby-Logg Rust rayon p=2 tet assembly (576 tets / 4,468 DOFs)
    xs = np.linspace(0.0, 0.02286, 7)
    ys = np.linspace(0.0, 0.01016, 5)
    zs = np.linspace(0.0, 0.02000, 5)
    verts, tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    tets = np.ascontiguousarray(tets, dtype=np.int64)
    _, _, edofs, esigns, n_dofs = extract_tet_p2_dofs(tets)
    n_tets = int(tets.shape[0])
    eps_re = np.ones(n_tets, dtype=np.float64)
    eps_im = np.full(n_tets, -0.002, dtype=np.float64)
    mu_re = np.ones(n_tets, dtype=np.float64)
    mu_im = np.zeros(n_tets, dtype=np.float64)

    t0 = time.perf_counter()
    res_rs = _helm_core.assemble_nedelec_p2_tet_csr(
        verts,
        tets,
        np.ascontiguousarray(edofs, dtype=np.int64),
        np.ascontiguousarray(esigns, dtype=np.float64),
        int(n_dofs),
        eps_re,
        eps_im,
        mu_re,
        mu_im,
    )
    t_asm_ms = (time.perf_counter() - t0) * 1.0e3
    assert len(res_rs["k_re"]) > 0
    assert t_asm_ms < 1000.0

    # Exact FP64 parity vs 36-pt Duffy golden reference on first 4 tets
    t_sub = tets[:4]
    _, _, ed_sub, es_sub, n_sub = extract_tet_p2_dofs(t_sub)
    K_gold, M_gold, _ = assemble_nedelec_p2_ref(
        verts, t_sub, eps_r=eps_re[:4] + 1j * eps_im[:4], inv_mu_r=mu_re[:4] + 1j * mu_im[:4]
    )
    sub_rs = _helm_core.assemble_nedelec_p2_tet_csr(
        verts,
        t_sub,
        np.ascontiguousarray(ed_sub, dtype=np.int64),
        np.ascontiguousarray(es_sub, dtype=np.float64),
        int(n_sub),
        eps_re[:4],
        eps_im[:4],
        mu_re[:4],
        mu_im[:4],
    )
    K_rs = sparse.csr_matrix(
        (sub_rs["k_re"] + 1j * sub_rs["k_im"], sub_rs["indices"], sub_rs["indptr"]),
        shape=(n_sub, n_sub),
    )
    M_rs = sparse.csr_matrix(
        (sub_rs["m_re"] + 1j * sub_rs["m_im"], sub_rs["indices"], sub_rs["indptr"]),
        shape=(n_sub, n_sub),
    )
    err_k = float(sparse.linalg.norm(K_rs - K_gold) / sparse.linalg.norm(K_gold))
    err_m = float(sparse.linalg.norm(M_rs - M_gold) / sparse.linalg.norm(M_gold))
    assert err_k <= 1.0e-13
    assert err_m <= 1.0e-13

    print(
        f"\n[W21-PERF] cavity_2p5d_51f={t_cavity_ms:.2f}ms peak={peak_cav_bytes / 1e6:.2f}MB "
        f"max_sv={max_sv:.6f} anc={rec.convergence['n_anchors']} "
        f"skips={rec.convergence['n_variational_skips']} | "
        f"sparse_ir_512={t_ir_ms:.2f}ms spmv={spmv_err:.2e} bilin={bilin_err:.2e} | "
        f"asm_p2_{n_tets}tets_{n_dofs}dofs={t_asm_ms:.2f}ms errK={err_k:.2e} errM={err_m:.2e}"
    )


def test_w21_version_390_lock_skill_mirrors_and_ci_pin() -> None:
    """Verify synchronized Python/Cargo PEP 440 parity, ci.yml @v0.6.0 pin & SKILL.md mirrors."""
    from rfauto_helm.cli import _normalize_version_pep440

    py_ver = _normalize_version_pep440(rfauto_helm.__version__)
    rs_ver = _normalize_version_pep440(_helm_core.core_version())
    assert py_ver == rs_ver

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _normalize_version_pep440(str(pyproj["project"]["version"])) == py_ver
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert len(core_deps) == 2 and all(k in " ".join(core_deps) for k in ("numpy", "scipy"))

    cargo_text = (REPO_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert f'version = "{_helm_core.core_version()}"' in cargo_text

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "@v0.6.0" in ci_text

    s1 = (REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert not s1.startswith(b"\xef\xbb\xbf")
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()
