"""Wave W17 (`v3.5.0 / C-350-1`) verification suite:

1. Zero-PCIe-ping-pong GPU-resident sweep pipeline (`backends/gpu_resident_backend.py`):
   `h2d_pre_sweep_count >= 1`, `host_device_transfers_in_sweep == 0`, `d2h_post_sweep_count == 1`,
   `<= 1e-12` parity vs SciPy FP64 golden ref, strict passivity, illegal in-sweep transfer guard;
2. `wgpu`/Metal cross-platform compute backend prototype (`backends/wgpu_metal_backend.py`):
   optional `[gpu-wgpu]` extra, clean-room WGSL shaders, `<= 1e-12` CPU fallback parity,
   strictly non-conjugate bilinear dot separated from wrong `.vdot`;
3. Optional `[mpi]` distributed DDM backend (`backends/distributed_ddm.py`):
   permissive BSD/MIT/Apache-2.0 whitelist (`local_rayon_ddm`, `petsc`, `slepc`, `hypre`,
   `trilinos`, `scalapack`), hard `DistributedDDMLicenseError` veto on GPL/unaudited solvers,
   `LocalMPICommunicator` + `DistributedDDMSolver` `n_ranks=2, 4` `<= 1e-10` vs direct solve;
4. Version `3.5.0` parity, optional extras (`gpu-wgpu`, `mpi`), SuiteSparse AST 0 violations,
   zero `.vdot`, zero Windows drive letters.
"""

from __future__ import annotations

import ast
import math
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.distributed_ddm import (
    ALLOWED_DISTRIBUTED_BACKENDS,
    FORBIDDEN_DISTRIBUTED_BACKENDS,
    DistributedDDMLicenseError,
    DistributedDDMSolver,
    LocalMPICommunicator,
    validate_distributed_backend,
)
from rfauto_helm.backends.gpu_resident_backend import (
    C_0,
    GpuResidentWorkspace,
    run_gpu_resident_sweep,
)
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance
from rfauto_helm.backends.wgpu_metal_backend import (
    WGSL_BILINEAR_DOT_SHADER,
    WGSL_COMPLEX_SPMV_SHADER,
    probe_wgpu_metal_device,
    wgpu_bilinear_dot_soa,
    wgpu_csr_spmv_soa,
)


def _build_passive_lossy_helmholtz_2port(
    n: int = 64,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Build a passive, reciprocal, lossy 1D/2D complex-symmetric Helmholtz 2-port operator."""
    # 1D lossy transmission-line / resonator chain: A(f) = K + j*k0*C_rad - k0^2*eps*M
    # where K is SPD (h^-1 tridiagonal), C_rad >= 0 (port radiation damping), eps = 2.2 - 0.08j.
    h = 0.02 / float(n + 1)
    main_k = np.full(n, 2.0 / h, dtype=np.complex128)
    off_k = np.full(n - 1, -1.0 / h, dtype=np.complex128)
    a0 = sparse.diags([off_k, main_k, off_k], [-1, 0, 1], format="csr")

    # Positive real damping term A1 = +j * C_rad at ports & interior radiation boundary
    rad_diag = np.zeros(n, dtype=np.complex128)
    rad_diag[0] = 1.0j * 0.5
    rad_diag[-1] = 1.0j * 0.5
    a1 = sparse.diags([rad_diag], [0], format="csr")

    # Complex lossy mass A2 = -eps_r * M (eps_r = 2.2 - 0.12j -> Im(A2) = +0.12*h > 0 passive!)
    eps_c = 2.2 - 0.12j
    a2 = sparse.diags([np.full(n, -eps_c * h, dtype=np.complex128)], [0], format="csr")

    # 2-port localized excitation matrix B (real, symmetric ports at ends)
    b_ports = np.zeros((n, 2), dtype=np.complex128)
    b_ports[0, 0] = 1.0
    b_ports[-1, 1] = 1.0
    return a0, a1, a2, b_ports


def test_w17_gpu_resident_sweep_zero_pcie_transfers_and_fp64_parity() -> None:
    """Verify host_device_transfers_in_sweep==0, <=1e-12 vs SciPy FP64 gold & strict passivity."""
    a0, a1, a2, b_ports = _build_passive_lossy_helmholtz_2port(n=72)
    freqs = np.linspace(4.0e9, 12.0e9, 17)
    port_z = np.array([1.0, 1.0], dtype=np.float64)

    res = run_gpu_resident_sweep(
        freqs,
        a0,
        a1,
        a2,
        b_ports,
        port_z=port_z,
        prefer_gpu=True,
        tol=1.0e-13,
        n_anchors=3,
    )
    assert res["h2d_pre_sweep_count"] >= 1
    assert res["host_device_transfers_in_sweep"] == 0
    assert res["d2h_post_sweep_count"] == 1
    assert res["non_conjugate_verified"] is True
    assert res["backend_mode"] in ("cuda_gpu_resident", "cpu_resident_mirror")
    assert res["max_singular_value"] <= 1.0 + 1.0e-4

    # Independent SciPy FP64 direct golden reference across all frequencies
    s_gold = np.zeros_like(res["s_matrix"])
    y_gold = np.zeros_like(res["y_reactions"])
    eye2 = np.eye(2, dtype=np.complex128)
    for fi, f in enumerate(freqs):
        k0 = 2.0 * math.pi * float(f) / C_0
        a_f = (a0 + k0 * a1 + (k0 * k0) * a2).tocsc()
        x_f = np.column_stack([spla.spsolve(a_f, b_ports[:, p]) for p in range(2)])
        # Strictly non-conjugate B^T X
        y_f = b_ports.T @ x_f
        y_gold[fi] = y_f
        s_gold[fi] = np.linalg.solve(eye2 + y_f, eye2 - y_f)

    rel_y = float(
        np.linalg.norm(res["y_reactions"] - y_gold) / max(np.linalg.norm(y_gold), 1.0e-30)
    )
    rel_s = float(np.linalg.norm(res["s_matrix"] - s_gold) / max(np.linalg.norm(s_gold), 1.0e-30))
    assert rel_y <= 1.0e-12, f"GPU-resident Y parity failed: {rel_y:.3e}"
    assert rel_s <= 1.0e-12, f"GPU-resident S parity failed: {rel_s:.3e}"

    # Negative guard: verify illegal H2D/D2H inside active sweep raises immediately
    ws = GpuResidentWorkspace(prefer_gpu=False, strict_zero_pingpong=True)
    buf = ws.upload_pre_sweep("seed", np.ones(4, dtype=np.float64))
    ws.begin_sweep()
    with pytest.raises(RuntimeError, match="Illegal H2D upload"):
        ws.upload_pre_sweep("illegal", np.zeros(4, dtype=np.float64))
    with pytest.raises(RuntimeError, match="Illegal D2H download"):
        ws.download_post_sweep(buf)
    assert ws.host_device_transfers_in_sweep == 2
    ws.end_sweep()


def test_w17_wgpu_metal_wgsl_shaders_and_nonconjugate_cpu_fallback() -> None:
    """Verify wgpu/Metal probe, clean-room WGSL shaders, <=1e-12 CPU fallback & != .vdot."""
    probe = probe_wgpu_metal_device()
    assert "available" in probe and "backend_api" in probe and "fallback_backend" in probe
    assert "@compute" in WGSL_COMPLEX_SPMV_SHADER and "val_re" in WGSL_COMPLEX_SPMV_SHADER
    assert "@compute" in WGSL_BILINEAR_DOT_SHADER and "workgroupBarrier" in WGSL_BILINEAR_DOT_SHADER

    rng = np.random.default_rng(3501)
    n = 96
    a_c = (
        sparse.random(n, n, density=0.1, format="csr", random_state=3501)
        + 1j * sparse.random(n, n, density=0.08, format="csr", random_state=3502)
    ).tocsr()
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    y_gold = np.asarray(a_c @ x, dtype=np.complex128)
    out_mv = wgpu_csr_spmv_soa(
        a_c.indptr, a_c.indices, a_c.data.real, a_c.data.imag, x.real, x.imag, prefer_wgpu=True
    )
    assert out_mv["wgsl_shader_ready"] is True
    rel_mv = float(np.linalg.norm(out_mv["y"] - y_gold) / max(np.linalg.norm(y_gold), 1.0e-30))
    assert rel_mv <= 1.0e-12

    u = rng.standard_normal(n) + 1j * (1.7 + rng.standard_normal(n))
    v = rng.standard_normal(n) + 1j * (1.3 + rng.standard_normal(n))
    out_dot = wgpu_bilinear_dot_soa(u.real, u.imag, v.real, v.imag, prefer_wgpu=True)
    assert out_dot["non_conjugate"] is True
    assert out_dot["wgsl_shader_ready"] is True
    gold_bilin = complex(np.sum(u * v))
    wrong_conj = complex(np.sum(np.conj(u) * v))
    assert abs(out_dot["value"] - gold_bilin) / max(abs(gold_bilin), 1.0e-30) <= 1.0e-13
    assert abs(out_dot["value"] - wrong_conj) / max(abs(gold_bilin), 1.0e-30) > 0.5


def test_w17_distributed_ddm_license_firewall_and_multirank_accuracy() -> None:
    """Verify BSD/MIT distributed whitelist, GPL veto, and n_ranks=2,4 <= 1e-10 vs direct solve."""
    # 1. Whitelist & GPL/unaudited firewall
    for bk, lic in ALLOWED_DISTRIBUTED_BACKENDS.items():
        meta = validate_distributed_backend(bk)
        assert meta["allowed"] is True and meta["copyleft"] is False and meta["license"] == lic
    for bad in (*FORBIDDEN_DISTRIBUTED_BACKENDS.keys(), "MUMPS-GPL", "unknown_mpi_solver"):
        with pytest.raises(DistributedDDMLicenseError):
            validate_distributed_backend(bad)

    # 2. LocalMPICommunicator collective sanity
    comm = LocalMPICommunicator(n_ranks=2)
    red = comm.allreduce_sum([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
    assert np.allclose(red, [4.0, 6.0])
    assert comm.bytes_exchanged > 0 and comm.n_collective_ops == 1

    # 3. 2.5D/3D complex-symmetric Helmholtz multi-rank DDM (n_ranks=2, 4) vs direct FP64
    nx, ny = 12, 10
    n = nx * ny
    hx, hy = 0.02 / nx, 0.015 / ny
    d1x = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx), format="csr") / (hx * hx)
    d1y = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(ny, ny), format="csr") / (hy * hy)
    k_2d = sparse.kron(d1x, sparse.eye(ny), format="csr") + sparse.kron(
        sparse.eye(nx), d1y, format="csr"
    )
    k0 = 2.0 * math.pi * 8.0e9 / C_0
    eps_c = 2.1 - 0.15j
    a_mat = (k_2d.astype(np.complex128) - (k0 * k0 * eps_c) * sparse.eye(n, format="csr")).tocsr()
    # Verify complex-symmetric A^T = A != A^H
    assert sparse.linalg.norm(a_mat - a_mat.T) <= 1.0e-12

    rng = np.random.default_rng(3503)
    rhs = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x_direct = np.asarray(spla.spsolve(a_mat.tocsc(), rhs), dtype=np.complex128)

    for n_ranks in (2, 4):
        solver = DistributedDDMSolver(
            a_mat,
            n_ranks=n_ranks,
            backend="local_rayon_ddm",
            overlap_layers=2,
            k0=k0,
            use_geneo=True,
            use_rust=True,
        )
        res = solver.solve(rhs, tol=1.0e-12, max_iter=80)
        assert res.converged is True
        assert res.n_ranks == n_ranks
        assert res.license == "Apache-2.0"
        assert sum(res.rank_core_dofs) == n
        assert res.bytes_exchanged > 0 and res.n_halo_exchanges >= 2
        rel_err = float(np.linalg.norm(res.x - x_direct) / max(np.linalg.norm(x_direct), 1.0e-30))
        assert rel_err <= 1.0e-10, f"Distributed DDM n_ranks={n_ranks} err={rel_err:.3e}"

    # Verify permissive external contract (e.g. petsc BSD-2) falls back cleanly on single node
    petsc_solver = DistributedDDMSolver(a_mat, n_ranks=2, backend="petsc", use_rust=True)
    petsc_res = petsc_solver.solve(rhs, tol=1.0e-12)
    assert petsc_res.license == "BSD-2-Clause"
    assert petsc_res.converged is True


def test_w17_version_350_optional_extras_and_static_hygiene() -> None:
    """Verify >=3.5.0 parity, optional [gpu-wgpu]/[mpi] extras, SuiteSparse AST & zero .vdot."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(rfauto_helm.__version__) == _normalize_version_pep440(
        _helm_core.core_version()
    )

    repo_root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert not any(tok in d for d in core_deps for tok in ("wgpu", "mpi4py", "triton"))
    opt_deps = pyproj["project"]["optional-dependencies"]
    assert "gpu-wgpu" in opt_deps and "mpi" in opt_deps

    # Full-repo SuiteSparse GPL AST compliance remains clean (violations == 0)
    ss_audit = audit_repo_suitesparse_license_compliance(repo_root)
    assert ss_audit["compliant"] is True and ss_audit["violations"] == []

    w17_files = [
        repo_root / "python/rfauto_helm/backends/gpu_resident_backend.py",
        repo_root / "python/rfauto_helm/backends/wgpu_metal_backend.py",
        repo_root / "python/rfauto_helm/backends/distributed_ddm.py",
    ]
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    for fpath in w17_files:
        text = fpath.read_text(encoding="utf-8")
        assert drive_re.search(text) is None, f"Drive letter found in {fpath}"
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Forbidden .vdot attribute access in {fpath}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "vdot":
                pytest.fail(f"Forbidden vdot reference in {fpath}:{node.lineno}")
