"""Backend Iron Rule Gates: T-09 (Warp STRICT/SoA), T-10 (cuDSS F-order), T-11 (Roofline FSM)."""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.backends.base import assert_fortran_rhs
from rfauto_helm.backends.scipy_fallback import SciPyFallbackBackend
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate


def test_t10_cudss_rejects_c_order_multi_rhs() -> None:
    """T-10: Iron Rule 4 must reject C-order multi-RHS before touching cuDSS."""
    B_c = np.ascontiguousarray(np.ones((64, 4), dtype=np.complex128))
    with pytest.raises(ValueError, match="Fortran column-major"):
        assert_fortran_rhs(B_c)

    B_f = np.asfortranarray(B_c)
    assert assert_fortran_rhs(B_f).flags.f_contiguous


def test_t10_equilibrated_complex64_anchor_refinement(pml_cavity_builder) -> None:
    """T-10: Equilibrated complex64 anchor + FP64 iterative refinement reaches <= 1e-10."""
    A = pml_cavity_builder(n=200, k0=12.0).tocsr()
    # Inject 10^6 diagonal contrast mimicking thin copper foil
    d_scale = np.ones(200, dtype=np.float64)
    d_scale[80:90] = 1e3
    from scipy import sparse

    S = sparse.diags(d_scale, format="csr")
    A_thin = (S @ A @ S).tocsr()
    b = np.zeros(200, dtype=np.complex128)
    b[40] = 1.0

    A_eq, d = symmetric_diagonal_equilibrate(A_thin)
    b_eq = d * b

    backend = SciPyFallbackBackend()
    backend.factorize(A_eq, is_complex_symmetric=True, precision="complex64")

    # 3 steps of FP64 iterative refinement using complex64 anchor
    x_eq = np.zeros_like(b_eq)
    for _ in range(3):
        r_eq = b_eq - (A_eq @ x_eq)
        x_eq = x_eq + backend.solve(r_eq)

    x = d * x_eq
    rel_res = float(np.linalg.norm(b - A_thin @ x) / np.linalg.norm(b))
    assert rel_res <= 1e-10


@pytest.mark.rust_ext
def test_t11_rust_roofline_fsm_bindings() -> None:
    """T-11: Verify compiled Rust RooflineFsm bindings via PyO3."""
    from rfauto_helm._helm_core import RooflineFsm

    # Large t_fact isolates the 3-step stall fuse trigger (rho > 0.92)
    fsm = RooflineFsm(1000.0, 0.05, 0.005, 0.65, 0.92, 3, 2, 2)
    # Frequency 1: 3 consecutive stalled steps -> reanchor_now
    assert fsm.begin_frequency() == "continue_iter"
    assert fsm.observe_step(1.0, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.95, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.91, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.88, 1e-8, 0.05) == "reanchor_now"

    # Frequency 2: trips again -> activates hysteresis passthrough window
    assert fsm.begin_frequency() == "continue_iter"
    assert fsm.observe_step(1.0, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.96, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.93, 1e-8, 0.05) == "continue_iter"
    assert fsm.observe_step(0.90, 1e-8, 0.05) == "reanchor_now"

    # Frequencies 3 & 4: direct passthrough; Frequency 5: probes again
    assert fsm.begin_frequency() == "direct_passthrough"
    assert fsm.begin_frequency() == "direct_passthrough"
    assert fsm.begin_frequency() == "continue_iter"

    # Cost-budget fuse check (elapsed + est_rem * t_iter > gamma * t_fact)
    fsm_cost = RooflineFsm(0.5, 0.05, 0.005, 0.65, 0.99, 10, 2, 2)
    assert fsm_cost.begin_frequency() == "continue_iter"
    assert fsm_cost.observe_step(1.0, 1e-10, 0.05) == "continue_iter"
    assert fsm_cost.observe_step(0.9, 1e-10, 0.05) == "reanchor_now"


def test_t10_mkl_pardiso_complex_symmetric_and_nonreciprocal_transpose(pml_cavity_builder) -> None:
    """T-10: Live dynamic oneMKL PARDISO mtype=6 and mtype=13 non-conjugate transpose check."""
    from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend

    if not MKLPardisoBackend.is_available():
        pytest.skip("oneMKL mkl_rt shared library not available")

    # 1. Complex-symmetric mtype=6 with equilibrated complex64 + FP64 refinement
    A_sym = pml_cavity_builder(n=180, k0=12.0).tocsr()
    A_eq, d = symmetric_diagonal_equilibrate(A_sym)
    b = np.zeros((180, 2), dtype=np.complex128, order="F")
    b[35, 0] = 1.0 + 0.2j
    b[145, 1] = -0.8 + 0.4j
    b_eq = np.asfortranarray(d[:, np.newaxis] * b)

    mkl_sym = MKLPardisoBackend()
    mkl_sym.factorize(A_eq, is_complex_symmetric=True, precision="complex64")
    x_eq = np.zeros_like(b_eq, order="F")
    for _ in range(4):
        r_eq = np.asfortranarray(b_eq - (A_eq @ x_eq))
        x_eq = np.asfortranarray(x_eq + mkl_sym.solve(r_eq))
    mkl_sym.close()
    x = d[:, np.newaxis] * x_eq
    rel_sym = float(np.linalg.norm(b - A_sym @ x) / np.linalg.norm(b))
    assert rel_sym <= 1e-10, f"MKL mtype=6 refinement residual too high: {rel_sym}"

    # 2. Non-reciprocal mtype=13: verify transpose=True solves A^T x = b (NOT A^H x = b!)
    A_nr = pml_cavity_builder(n=180, k0=12.0, non_reciprocal_eps=25.0).tocsr()
    mkl_nr = MKLPardisoBackend()
    mkl_nr.factorize(A_nr, is_complex_symmetric=False, precision="complex128")
    x_tr = mkl_nr.solve(b, transpose=True)
    mkl_nr.close()

    rel_tr = float(np.linalg.norm(b - A_nr.T @ x_tr) / np.linalg.norm(b))
    rel_herm = float(np.linalg.norm(b - A_nr.conj().T @ x_tr) / np.linalg.norm(b))
    assert rel_tr <= 1e-11, f"MKL mtype=13 A^T solve failed: {rel_tr}"
    assert rel_herm > 1e-2, "Matrix must distinguish A^T from A^H!"
