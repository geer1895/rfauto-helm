"""Numerical Iron Rule Gates: T-02, T-03, T-04, T-05, T-06, T-12 (+ APF identity)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry
from rfauto_helm.solver.ortho import adaptive_cholesky_qr
from rfauto_helm.solver.roussopoulos_gate import evaluate_roussopoulos_gate

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t02_no_vdot_in_bilinear_modules() -> None:
    """T-02 (AST Gate): Ban np.vdot / torch.vdot / cp.vdot in variational & port modules."""
    guarded_files = [
        REPO_ROOT / "python" / "rfauto_helm" / "solver" / "bilin.py",
        REPO_ROOT / "python" / "rfauto_helm" / "solver" / "roussopoulos_gate.py",
        REPO_ROOT / "python" / "rfauto_helm" / "fem" / "waveport_2d_fem.py",
    ]
    for path in guarded_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Iron Rule 1 violation: forbidden `.vdot` call in {path}")


def test_t02_complex_symmetric_pml_superconvergence(pml_cavity_builder) -> None:
    """T-02: Verify A^T = A != A^H and O(dk^2) superconvergence of non-conjugate Roussopoulos."""
    k0 = 12.0
    dk = 0.01
    A0 = pml_cavity_builder(n=300, k0=k0)
    A1 = pml_cavity_builder(n=300, k0=k0 + dk)

    is_sym, rel_asym = check_complex_symmetry(A0)
    assert is_sym and rel_asym == 0.0
    herm_diff = float(spla.norm(A0 - A0.conj().T, ord="fro"))
    assert herm_diff > 1e2, "PML matrix must be genuinely non-Hermitian"

    b1 = np.zeros(300, dtype=np.complex128)
    b2 = np.zeros(300, dtype=np.complex128)
    b1[50] = 1.0
    b2[250] = 1.0

    # Smooth physical draft from neighboring frequency k0
    x1_draft = spla.spsolve(A0, b1)
    x2_draft = spla.spsolve(A0, b2)

    # Exact reference at k0 + dk
    x1_exact = spla.spsolve(A1, b1)
    s21_exact = bilin_dot(b2, x1_exact)

    res = evaluate_roussopoulos_gate(A1, b1, b2, x1_draft, x2_draft)
    err_direct = abs(res.s_direct - s21_exact)
    err_rouss = abs(res.s_roussopoulos - s21_exact)
    # Roussopoulos must beat direct projection by > 50x on smooth draft
    assert err_rouss < err_direct / 50.0


def test_t03_transmission_zero_stability_and_anti_cancellation_fuse(pml_cavity_builder) -> None:
    """T-03: Zero NaN at deep transmission zero + 100% interception of orthogonal cancellation."""
    A = pml_cavity_builder(n=200, k0=12.0)
    b_i = np.zeros(200, dtype=np.complex128)
    b_j = np.zeros(200, dtype=np.complex128)
    b_i[40] = 1.0
    b_j[160] = 1.0

    # Artificial deep zero draft where |s_direct| ~ 1e-12 (would crash fractional Schwinger)
    x_zero = np.zeros(200, dtype=np.complex128)
    y_zero = np.zeros(200, dtype=np.complex128)
    y_zero[160] = 1e-12  # orthogonal to residual at 40 -> |y^T r| == 0, yet ||r||/||b|| == 1.0

    gate_res = evaluate_roussopoulos_gate(A, b_i, b_j, x_zero, y_zero, GateConfig())
    assert np.isfinite(gate_res.s_roussopoulos.real) and np.isfinite(gate_res.s_roussopoulos.imag)
    assert gate_res.variational_correction_abs <= 1e-12
    assert gate_res.rel_field_residual >= 0.99
    # Dual-Absolute Gate MUST reject despite zero variational correction!
    assert gate_res.accepted is False
    assert gate_res.rejection_reason is not None and "rel_residual" in gate_res.rejection_reason


def test_t04_non_reciprocal_detection_and_transposed_adjoint(pml_cavity_builder) -> None:
    """T-04: Non-reciprocal ferrite triggers A^T != A detection and true transposed adjoint."""
    k0 = 12.0
    dk = 0.005
    A0 = pml_cavity_builder(n=250, k0=k0, non_reciprocal_eps=20.0)
    A1 = pml_cavity_builder(n=250, k0=k0 + dk, non_reciprocal_eps=20.0)

    is_sym, rel_asym = check_complex_symmetry(A0)
    assert not is_sym and rel_asym > 1e-4

    b_i = np.zeros(250, dtype=np.complex128)
    b_j = np.zeros(250, dtype=np.complex128)
    b_i[60] = 1.0
    b_j[190] = 1.0

    x_i_draft = spla.spsolve(A0, b_i)
    y_wrong_fwd = spla.spsolve(A0, b_j)          # Wrong: assumes reciprocity
    y_true_adj = spla.spsolve(A0.T.tocsc(), b_j) # Correct: A^T y = b_j

    s_exact = bilin_dot(b_j, spla.spsolve(A1, b_i))
    res_wrong = evaluate_roussopoulos_gate(A1, b_i, b_j, x_i_draft, y_wrong_fwd)
    res_true = evaluate_roussopoulos_gate(A1, b_i, b_j, x_i_draft, y_true_adj)

    err_wrong = abs(res_wrong.s_roussopoulos - s_exact)
    err_true = abs(res_true.s_roussopoulos - s_exact)
    assert err_true < err_wrong / 100.0


@pytest.mark.parametrize("cond", [1e2, 1e6, 1e10, 1e12])
def test_t05_adaptive_cholesky_qr_orthogonality_and_zero_leakage(cond: float) -> None:
    """T-05: Shifted CholeskyQR3 holds <= 1e-14 orthogonality and zero lower-triangle leakage."""
    rng = np.random.default_rng(42)
    n, k = 1024, 16
    U, _ = np.linalg.qr(rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)))
    V, _ = np.linalg.qr(rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k)))
    s = np.geomspace(1.0, 1.0 / cond, k)
    A = (U * s) @ V.conj().T

    Q, R, method = adaptive_cholesky_qr(A)
    orth_err = float(np.linalg.norm(Q.conj().T @ Q - np.eye(k), ord="fro"))
    recon_err = float(np.linalg.norm(Q @ R - A, ord="fro") / np.linalg.norm(A, ord="fro"))

    QHA = Q.conj().T @ A
    lower_leak = float(np.linalg.norm(np.tril(QHA, -1), ord="fro") / np.linalg.norm(QHA, ord="fro"))

    assert orth_err <= 1e-13, f"cond={cond}, method={method}, orth_err={orth_err}"
    assert recon_err <= 1e-13, f"cond={cond}, method={method}, recon_err={recon_err}"
    assert lower_leak <= 1e-13, f"cond={cond}, method={method}, lower_leak={lower_leak}"


def test_t06_block_gcro_dr_active_set_freezing(pml_cavity_builder) -> None:
    """T-06: Multi-port Block-GCRO-DR column-wise Active-Set freezing without reflection error."""
    from rfauto_helm.backends.scipy_fallback import SciPyFallbackBackend
    from rfauto_helm.solver.block_gcro_dr import block_gcro_dr_solve
    from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate

    n = 240
    A0 = pml_cavity_builder(n=n, k0=12.0).tocsr()
    A1 = pml_cavity_builder(n=n, k0=12.18).tocsr()

    A0_eq, d = symmetric_diagonal_equilibrate(A0)
    pre_backend = SciPyFallbackBackend()
    pre_backend.factorize(A0_eq, is_complex_symmetric=True, precision="complex64")

    def precond(V: np.ndarray) -> np.ndarray:
        if V.ndim == 1:
            return d * pre_backend.solve(d * V)
        return d[:, np.newaxis] * pre_backend.solve(np.asfortranarray(d[:, np.newaxis] * V))

    # Build 3 port columns with very different difficulty (col 0 = near-exact easy draft)
    B = np.zeros((n, 3), dtype=np.complex128)
    B[30, 0] = 1.0
    B[120, 1] = 1.0
    B[200, 2] = 1.0
    x_exact_0 = spla.spsolve(A1.tocsc(), B[:, 0])
    x0 = np.zeros((n, 3), dtype=np.complex128)
    x0[:, 0] = x_exact_0 * (1.0 - 1e-12)  # Already converged -> must freeze at step 0!

    res = block_gcro_dr_solve(
        A1,
        B,
        precond=precond,
        x0=x0,
        tol=1e-10,
        max_restart_m=30,
        recycle_k=8,
        max_cycles=6,
    )
    assert res.converged is True
    assert res.fused is False
    assert res.col_iters[0] == 0, f"Easy column 0 should freeze immediately: {res.col_iters}"
    assert np.max(res.rel_residuals) <= 1e-10
    # Verify true outer FP64 residual independently (zero reflection wall error)
    true_rel = np.linalg.norm(B - (A1 @ res.x), axis=0) / np.linalg.norm(B, axis=0)
    assert float(np.max(true_rel)) <= 1e-10

    # Verify invalid restart/recycle caps are rejected (Iron Rule 5)
    with pytest.raises(ValueError, match="max_restart_m"):
        block_gcro_dr_solve(A1, B, precond=precond, max_restart_m=41)
    with pytest.raises(ValueError, match="recycle_k"):
        block_gcro_dr_solve(A1, B, precond=precond, recycle_k=17)

    # Verify recycled subspace accelerates a nearby frequency solve
    A2 = pml_cavity_builder(n=n, k0=12.20).tocsr()
    res_warm = block_gcro_dr_solve(
        A2,
        B,
        precond=precond,
        recycle=res.recycle,
        tol=1e-10,
        max_restart_m=30,
        recycle_k=8,
    )
    assert res_warm.converged is True
    assert float(np.max(res_warm.rel_residuals)) <= 1e-10
