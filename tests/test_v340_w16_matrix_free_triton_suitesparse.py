"""Wave W16 (`v3.4.0 / C-340-1`) verification suite:

1. High-order `p=2..6` 3D H(curl) sum-factorization (`matrix_free.rs`, `matrix_free_hcurl.py`)
   + Low-Order Refined (LOR) `p=1` preconditioning + honest CSR vs matrix-free memory comparison;
2. Optional `[gpu-triton]` fused complex split-SoA SpMV/SpMM/non-conjugate bilinear-dot kernels
   (`backends/triton_kernels.py`, transparent CPU fallback, zero `.vdot`);
3. SuiteSparse strict license-split adapter (`backends/suitesparse_adapter.py`):
   ONLY Apache-2.0 GraphBLAS & BSD-3 AMD/COLAMD permitted; runtime + full-repo AST CI veto on
   GPL/LGPL UMFPACK, SPQR, CHOLMOD, KLU, BTF, CXSparse, LDL;
4. Version `3.4.0` parity & static hygiene (zero `.vdot`, zero drive letters, optional extra).
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.suitesparse_adapter import (
    ALLOWED_PERMISSIVE_SUITESPARSE,
    FORBIDDEN_GPL_SUITESPARSE,
    SuiteSparseLicenseViolationError,
    audit_repo_suitesparse_license_compliance,
    compute_fill_reducing_ordering,
    graphblas_spmv_soa,
    validate_suitesparse_component,
)
from rfauto_helm.backends.triton_kernels import (
    fused_bilinear_dot_soa,
    fused_csr_spmm_soa,
    fused_csr_spmv_soa,
)
from rfauto_helm.fem.matrix_free_hcurl import (
    HexHCurlGridSpec,
    apply_hcurl_hex_sumfact,
    assemble_hcurl_hex_csr_gold_ref,
    check_hcurl_sumfact_complex_symmetry,
    compare_matrix_free_vs_csr_memory,
    solve_hcurl_matrix_free_lor,
)


def test_w16_hcurl_hex_sumfact_p2_to_p6_gold_parity_and_complex_symmetry() -> None:
    """Verify p=2..6 Rust rayon H(curl) sum-factorization <= 1e-12 vs explicit FP64 CSR gold."""
    rng = np.random.default_rng(3401)
    for order in (2, 3, 4, 5, 6):
        # Multi-element grid for p<=4, 1x2x1 for p=5,6 (keeps gold CSR assembly fast)
        nx, ny, nz = (2, 1, 2) if order <= 3 else (1, 1, 2) if order == 4 else (1, 1, 1)
        n_e = nx * ny * nz
        eps_r = (1.5 + 2.5 * rng.random(n_e)) - 1j * (0.08 + 0.25 * rng.random(n_e))
        inv_mu = (0.8 + 0.4 * rng.random(n_e)) + 0.0j
        spec = HexHCurlGridSpec(
            nx=nx,
            ny=ny,
            nz=nz,
            order=order,
            dx_elem=np.linspace(0.008, 0.012, nx),
            dy_elem=np.linspace(0.006, 0.009, ny),
            dz_elem=np.linspace(0.010, 0.014, nz),
            k0_sq=450.0,
            eps_r=eps_r,
            inv_mu_r=inv_mu,
            pec_walls=True,
        )
        a_gold = assemble_hcurl_hex_csr_gold_ref(spec)
        x = rng.standard_normal(spec.n_dofs) + 1j * rng.standard_normal(spec.n_dofs)
        y_gold = np.asarray(a_gold @ x, dtype=np.complex128)
        y_mf, backend = apply_hcurl_hex_sumfact(spec, x, use_rust=True)
        assert backend == "rust_rayon_sumfact"
        rel_err = float(np.linalg.norm(y_mf - y_gold) / max(np.linalg.norm(y_gold), 1.0e-30))
        assert rel_err <= 1.0e-12, f"p={order} sum-fact vs CSR gold rel_err={rel_err:.3e}"

        sym_err = check_hcurl_sumfact_complex_symmetry(spec, seed=3401 + order, use_rust=True)
        assert sym_err <= 1.0e-12, f"p={order} complex symmetry err={sym_err:.3e}"


def test_w16_hcurl_lor_preconditioning_and_honest_memory_footprint() -> None:
    """Verify LOR p=1 preconditioning speeds up GMRES & honest CSR/MF memory >= 10x at p=5,6."""
    rng = np.random.default_rng(3402)
    # 1. LOR preconditioning convergence speedup across p=2, 3, 4 on complex lossy H(curl)
    for order in (2, 3, 4):
        spec = HexHCurlGridSpec.uniform_box(
            nx=2,
            ny=1,
            nz=2,
            order=order,
            lx_m=0.02286,
            ly_m=0.01016,
            lz_m=0.02286,
            k0_sq=-1200.0,  # Shifted-Laplacian / lossy H(curl) regime: K + 1200*(1 - 0.2j) M
            eps_r=1.0 - 0.20j,
            pec_walls=True,
        )
        rhs = rng.standard_normal(spec.n_dofs) + 1j * rng.standard_normal(spec.n_dofs)
        sol_no_lor = solve_hcurl_matrix_free_lor(
            spec, rhs, rtol=1.0e-9, maxiter=150, use_lor=False, use_rust=True
        )
        sol_lor = solve_hcurl_matrix_free_lor(
            spec, rhs, rtol=1.0e-9, maxiter=80, use_lor=True, use_rust=True
        )
        assert sol_lor["converged"], f"LOR GMRES failed at p={order}: res={sol_lor['rel_residual']}"
        assert sol_lor["rel_residual"] <= 1.0e-8
        assert sol_lor["iterations"] < sol_no_lor["iterations"], (
            f"LOR did not reduce GMRES iterations at p={order}: "
            f"lor={sol_lor['iterations']} vs unprecond={sol_no_lor['iterations']}"
        )
        assert sol_lor["iterations"] <= 35, f"LOR iterations grew too large at p={order}"

    # 2. Honest CSR vs Matrix-Free memory byte comparison across p=2..6
    mem_by_p = {p: compare_matrix_free_vs_csr_memory(p, nx=2, ny=2, nz=2) for p in (2, 3, 4, 5, 6)}
    assert mem_by_p[2]["csr_to_mf_ratio"] < mem_by_p[4]["csr_to_mf_ratio"]
    assert mem_by_p[4]["csr_to_mf_ratio"] < mem_by_p[6]["csr_to_mf_ratio"]
    assert mem_by_p[5]["csr_to_mf_ratio"] >= 10.0, (
        f"Expected >= 10x memory savings at p=5, got {mem_by_p[5]['csr_to_mf_ratio']:.2f}x"
    )
    assert mem_by_p[6]["csr_to_mf_ratio"] >= 10.0, (
        f"Expected >= 10x memory savings at p=6, got {mem_by_p[6]['csr_to_mf_ratio']:.2f}x"
    )


def test_w16_triton_soa_kernels_cpu_fallback_parity_and_nonconjugate() -> None:
    """Verify Triton split-SoA SpMV/SpMM/bilinear-dot <= 1e-12 vs FP64 gold & != .vdot."""
    rng = np.random.default_rng(3403)
    n = 128
    dens = sparse.random(n, n, density=0.08, format="csr", random_state=3403)
    a_c = (dens + 1j * sparse.random(n, n, density=0.06, format="csr", random_state=3404)).tocsr()
    ip = np.ascontiguousarray(a_c.indptr, dtype=np.int32)
    idx = np.ascontiguousarray(a_c.indices, dtype=np.int32)
    vr = np.ascontiguousarray(a_c.data.real, dtype=np.float64)
    vi = np.ascontiguousarray(a_c.data.imag, dtype=np.float64)

    # 1. SpMV
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    y_gold = np.asarray(a_c @ x, dtype=np.complex128)
    out_mv = fused_csr_spmv_soa(ip, idx, vr, vi, x.real, x.imag, prefer_triton=True)
    assert out_mv["backend_used"] in ("triton_gpu", "rust_cpu_fallback", "numpy_cpu_fallback")
    rel_mv = float(np.linalg.norm(out_mv["y"] - y_gold) / max(np.linalg.norm(y_gold), 1.0e-30))
    assert rel_mv <= 1.0e-12

    # 2. Multi-RHS SpMM
    x_mat = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))
    y_mat_gold = np.asarray(a_c @ x_mat, dtype=np.complex128)
    out_mm = fused_csr_spmm_soa(ip, idx, vr, vi, x_mat.real, x_mat.imag, prefer_triton=True)
    rel_mm = float(
        np.linalg.norm(out_mm["y"] - y_mat_gold) / max(np.linalg.norm(y_mat_gold), 1.0e-30)
    )
    assert rel_mm <= 1.0e-12

    # 3. Strictly non-conjugate bilinear dot product vs wrong conjugate .vdot
    u = rng.standard_normal(n) + 1j * (1.8 + rng.standard_normal(n))
    v = rng.standard_normal(n) + 1j * (1.4 + rng.standard_normal(n))
    out_dot = fused_bilinear_dot_soa(u.real, u.imag, v.real, v.imag, prefer_triton=True)
    assert out_dot["non_conjugate"] is True
    gold_bilin = complex(np.sum(u * v))
    wrong_conj = complex(np.sum(np.conj(u) * v))
    assert abs(out_dot["value"] - gold_bilin) / max(abs(gold_bilin), 1.0e-30) <= 1.0e-13
    assert abs(out_dot["value"] - wrong_conj) / max(abs(gold_bilin), 1.0e-30) > 0.5


def test_w16_suitesparse_license_firewall_and_full_repo_ast_audit() -> None:
    """Verify Apache-2.0/BSD-3 whitelist, runtime GPL veto & full-repo AST compliance audit."""
    # 1. Permissive whitelist allowed
    for comp, expected_lic in ALLOWED_PERMISSIVE_SUITESPARSE.items():
        meta = validate_suitesparse_component(comp)
        assert meta["allowed"] is True
        assert meta["copyleft"] is False
        assert meta["license"] == expected_lic

    # 2. All GPL/LGPL SuiteSparse sub-libraries & unaudited names hard-blocked at runtime
    for bad in (*FORBIDDEN_GPL_SUITESPARSE.keys(), "UMFPACK", "CHOLMOD-Supernodal", "unknown_pkg"):
        with pytest.raises(SuiteSparseLicenseViolationError):
            validate_suitesparse_component(bad)

    # 3. Ordering allowed ONLY for amd / colamd; blocked for umfpack / spqr / cholmod
    n = 40
    mat = (sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n)) + sparse.eye(n)).tocsr()
    for method in ("amd", "colamd"):
        ord_res = compute_fill_reducing_ordering(mat, method=method)
        perm = ord_res["perm"]
        assert perm.size == n
        assert set(perm.tolist()) == set(range(n))
        assert ord_res["license"] == "BSD-3-Clause"
        assert np.array_equal(ord_res["inv_perm"][perm], np.arange(n))
    for bad_method in ("umfpack", "spqr", "cholmod", "klu"):
        with pytest.raises(SuiteSparseLicenseViolationError):
            compute_fill_reducing_ordering(mat, method=bad_method)

    # 4. GraphBLAS Apache-2.0 SpMV (with transparent Rust/SciPy fallback)
    rng = np.random.default_rng(3405)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    gb_res = graphblas_spmv_soa(mat.astype(np.complex128), x, allow_fallback=True)
    assert gb_res["license"] == "Apache-2.0"
    rel_gb = float(np.linalg.norm(gb_res["y"] - (mat @ x)) / max(np.linalg.norm(mat @ x), 1.0e-30))
    assert rel_gb <= 1.0e-13

    # 5. Full-repository static AST + pyproject.toml CI license audit
    repo_root = Path(__file__).resolve().parents[1]
    audit = audit_repo_suitesparse_license_compliance(repo_root)
    assert audit["files_scanned"] >= 100
    assert audit["compliant"] is True, f"SuiteSparse GPL violations found: {audit['violations']}"
    assert audit["violations"] == []


def test_w16_version_340_optional_extra_and_static_hygiene() -> None:
    """Verify Python/Cargo parity, optional gpu-triton extra, zero `.vdot` & zero drive letters."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(_helm_core.core_version()) == _normalize_version_pep440(
        rfauto_helm.__version__
    )

    repo_root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert not any("triton" in d for d in core_deps)
    opt_deps = pyproj["project"]["optional-dependencies"]
    assert "gpu-triton" in opt_deps
    assert any("triton" in str(d).lower() for d in opt_deps["gpu-triton"])

    w16_files = [
        repo_root / "python/rfauto_helm/fem/matrix_free_hcurl.py",
        repo_root / "python/rfauto_helm/backends/triton_kernels.py",
        repo_root / "python/rfauto_helm/backends/suitesparse_adapter.py",
    ]
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    for fpath in w16_files:
        text = fpath.read_text(encoding="utf-8")
        assert drive_re.search(text) is None, f"Drive letter found in {fpath}"
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Forbidden .vdot attribute access in {fpath}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "vdot":
                pytest.fail(f"Forbidden vdot reference in {fpath}:{node.lineno}")
