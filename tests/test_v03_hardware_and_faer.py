"""Gate T-20: Universal hardware auto-router, pure-Rust `faer` sparse LU pool, and ROCm contract."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend, FaerSymbolicPool
from rfauto_helm.backends.rocm_backend import ROCmBackend
from rfauto_helm.cli import main as cli_main
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.hardware import detect_hardware_profile, resolve_runtime_plan
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate


def test_t20_hardware_profile_router_and_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    prof = detect_hardware_profile()
    assert prof.physical_cores >= 1
    assert prof.logical_cores >= prof.physical_cores
    assert prof.recommended_backend in prof.available_backends
    assert "faer_sparse" in prof.available_backends
    assert "scipy" in prof.available_backends

    plan_small = resolve_runtime_plan(
        SolverConfig(backend="auto", anchor_precision="auto"), n_dof=12000, n_subspaces=2
    )
    assert plan_small.anchor_precision in ("complex64", "complex128")
    plan_large = resolve_runtime_plan(
        SolverConfig(backend="auto", anchor_precision="auto"), n_dof=120000, n_subspaces=2
    )
    assert plan_large.anchor_precision == "complex64"

    rc = cli_main(["info", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "hardware" in payload
    assert payload["hardware"]["recommended_backend"] == prof.recommended_backend


def test_t20_faer_sparse_lu_pool_and_nonreciprocal_transpose() -> None:
    assert FaerSparseBackend.is_available()
    sys_em = build_high_q_iris_cavity_2p5d(nz=64, nx=10, pml_cells=16, pml_strength=5.0)
    freqs = [8.5e9, 10.2e9, 12.1e9]

    # Single-matrix backend in FP64
    A0 = sys_em.assemble(freqs[0]).tocsc()
    bk = FaerSparseBackend()
    bk.factorize(A0, is_complex_symmetric=True, precision="complex128")
    X_faer = bk.solve(np.asfortranarray(sys_em.B))
    X_ref = spla.spsolve(A0, sys_em.B)
    assert float(np.linalg.norm(X_faer - X_ref) / np.linalg.norm(X_ref)) <= 1e-12
    bk.close()

    # Symbolic reuse pool in complex128 across 3 frequencies
    A0_csc = A0.copy()
    A0_csc.sum_duplicates()
    A0_csc.sort_indices()
    with FaerSymbolicPool(
        A0_csc.shape[0], A0_csc.shape[1], A0_csc.indptr, A0_csc.indices, precision="complex128"
    ) as pool:
        for f_hz in freqs:
            Af = sys_em.assemble(f_hz).tocsc()
            Af.sum_duplicates()
            Af.sort_indices()
            sl = pool.factorize_values(Af.data)
            X_p = sl.solve(np.asfortranarray(sys_em.B))
            X_r = spla.spsolve(Af, sys_em.B)
            assert float(np.linalg.norm(X_p - X_r) / np.linalg.norm(X_r)) <= 1e-12

    # Complex64 + FP64 iterative refinement
    A0_eq, d0 = symmetric_diagonal_equilibrate(A0)
    bk32 = FaerSparseBackend()
    bk32.factorize(A0_eq, is_complex_symmetric=True, precision="complex64")
    X_ir = np.zeros_like(sys_em.B)
    for _ in range(8):
        R = sys_em.B - A0 @ X_ir
        if float(np.linalg.norm(R) / np.linalg.norm(sys_em.B)) <= 1e-12:
            break
        X_ir = X_ir + d0[:, np.newaxis] * bk32.solve(np.asfortranarray(d0[:, np.newaxis] * R))
    assert float(np.linalg.norm(X_ir - X_ref) / np.linalg.norm(X_ref)) <= 1e-11
    bk32.close()

    # Non-reciprocal matrix: transpose=True must solve A^T x = b (NEVER A^H x = b!)
    rng = np.random.default_rng(17)
    n_nr = 28
    A_nr = sparse.diags(
        [np.full(n_nr - 1, -1.0 + 0.4j), np.full(n_nr, 5.0 - 0.3j), np.full(n_nr - 1, -0.2 - 0.9j)],
        offsets=[-1, 0, 1],
        format="csc",
    )
    b_nr = rng.standard_normal((n_nr, 2)) + 1j * rng.standard_normal((n_nr, 2))
    bk_nr = FaerSparseBackend()
    bk_nr.factorize(A_nr, is_complex_symmetric=False, precision="complex128")
    X_t = bk_nr.solve(np.asfortranarray(b_nr), transpose=True)
    X_t_ref = spla.spsolve(A_nr.T.tocsc(), b_nr)
    X_h_wrong = spla.spsolve(A_nr.conj().T.tocsc(), b_nr)
    assert float(np.linalg.norm(X_t - X_t_ref) / np.linalg.norm(X_t_ref)) <= 1e-12
    assert float(np.linalg.norm(X_t - X_h_wrong) / np.linalg.norm(X_h_wrong)) > 1e-2
    bk_nr.close()


def test_t20_rocm_backend_contract_and_batched_fallback() -> None:
    rocm = ROCmBackend()
    rng = np.random.default_rng(3)
    A_b = rng.standard_normal((8, 4, 4)) + 1j * rng.standard_normal((8, 4, 4))
    B_b = rng.standard_normal((8, 4, 2)) + 1j * rng.standard_normal((8, 4, 2))
    X_b = rocm.batched_dense_solve(A_b, B_b)
    assert np.max(np.abs(X_b - np.linalg.solve(A_b, B_b))) <= 1e-12

    if not ROCmBackend.is_available():
        with pytest.raises(RuntimeError, match="ROCm"):
            rocm.factorize(sparse.eye(4, format="csr"), is_complex_symmetric=True)
    # Iron Rule 4: reject C-order 2D RHS before solving
    with pytest.raises(ValueError, match="Fortran"):
        rocm.solve(np.zeros((4, 2), dtype=np.complex128, order="C"))
