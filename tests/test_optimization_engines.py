"""T-15: Exact full-term adjoint sensitivities (reciprocal & non-reciprocal) & APF Schur engine."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.adjoint import compute_s_sensitivities
from rfauto_helm.solver.apf_schur import APFSchurEngine
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_t15_adjoint_reciprocal_and_nonreciprocal_vs_finite_diff(pml_cavity_builder) -> None:
    """T-15: Verify full-term adjoint (including dB/dtheta, dC/dtheta) vs central FD <= 1e-7."""
    # Optimal central FD step balancing truncation O(h^2) and cancellation O(eps_mach*||A||/h)
    eps_fd = 1e-4
    n = 120

    for non_rec in (0.0, 20.0):
        A = pml_cavity_builder(n=n, k0=12.0, non_reciprocal_eps=non_rec).tocsr()
        dA = sparse.diags(
            [np.where(np.abs(np.arange(n) - 60) < 5, 1.0 - 0.1j, 0.0)],
            offsets=[0],
            shape=(n, n),
            format="csr",
        )
        B = np.zeros((n, 2), dtype=np.complex128)
        B[30, 0] = 1.0 + 0.2j
        B[90, 1] = -0.5 + 0.7j
        dB = np.zeros_like(B)
        dB[30, 0] = 0.05 - 0.02j
        C = B.copy()
        dC = np.zeros_like(C)
        dC[90, 1] = 0.03 + 0.04j

        X = spla.spsolve(A.tocsc(), B)
        dS_adj = compute_s_sensitivities(
            A, B, C, X, dA, dB_dtheta=dB, dC_dtheta=dC, is_complex_symmetric=(non_rec == 0.0)
        )

        # Central finite difference reference
        Xp = spla.spsolve((A + eps_fd * dA).tocsc(), B + eps_fd * dB)
        Xm = spla.spsolve((A - eps_fd * dA).tocsc(), B - eps_fd * dB)
        Sp = bilin_batch_dot(C + eps_fd * dC, Xp)
        Sm = bilin_batch_dot(C - eps_fd * dC, Xm)
        dS_fd = (Sp - Sm) / (2.0 * eps_fd)

        rel_err = float(np.linalg.norm(dS_adj - dS_fd) / np.linalg.norm(dS_fd))
        assert rel_err <= 1e-7, f"Adjoint mismatch (non_rec={non_rec}): {rel_err}"


def test_t15_apf_schur_20_round_local_tuning_exactness(pml_cavity_builder) -> None:
    """T-15: 20 rounds of local Woodbury tuning match full solve <= 1e-12 & verify SPI slots."""
    n = 150
    A_bg = pml_cavity_builder(n=n, k0=12.0).tocsr()
    opt_dofs = list(range(68, 78))
    B = np.zeros((n, 2), dtype=np.complex128)
    B[30, 0] = 1.0
    B[120, 1] = 1.0

    apf = APFSchurEngine()
    apf.prepare_local_tuning(A_bg, opt_dofs, B)

    # Also test SchurReanalysisProtocol extract_schur / woodbury_reanalyze identity
    E_opt = np.zeros((n, len(opt_dofs)), dtype=np.complex128)
    E_opt[opt_dofs, np.arange(len(opt_dofs))] = 1.0
    G = apf.extract_schur(A_bg, E_opt, E_opt)
    delta_mat = np.diag(np.linspace(0.2, 0.8, len(opt_dofs)) - 0.05j)
    G_upd = apf.woodbury_reanalyze(G, delta_mat)
    A_pert = (A_bg + sparse.csr_matrix(E_opt @ delta_mat @ E_opt.T)).tocsc()
    G_ref = -(E_opt.T @ spla.spsolve(A_pert, E_opt))
    assert float(np.linalg.norm(G_upd - G_ref) / np.linalg.norm(G_ref)) <= 1e-12

    rng = np.random.default_rng(314)
    for _ in range(20):
        delta = rng.uniform(-0.8, 0.8, len(opt_dofs)) - 1j * rng.uniform(0.0, 0.2, len(opt_dofs))
        S_apf = apf.evaluate_delta(delta)
        D_full = sparse.coo_matrix(
            (delta, (opt_dofs, opt_dofs)), shape=(n, n), dtype=np.complex128
        ).tocsc()
        X_ref = spla.spsolve(A_bg.tocsc() + D_full, B)
        S_ref = bilin_batch_dot(B, X_ref)
        rel = float(np.linalg.norm(S_apf - S_ref) / np.linalg.norm(S_ref))
        assert rel <= 1e-12, f"APF Woodbury mismatch: {rel}"

    # Verify SolveReceipt carries optional `fields` & `gradients` slots compatible with rfauto SPI
    receipt = SolveReceipt(
        engine_identity=EngineIdentity("rfauto-helm", "0.1.0", "apf", ("mkl_pardiso",)),
        ir_hash="",
        s_params=SParamData(
            freqs_hz=np.array([10e9]),
            s_matrix=np.zeros((1, 2, 2), dtype=np.complex128),
            port_z=np.array([50.0, 50.0]),
            source="rfauto-helm:test",
        ),
        measured_mask=None,
        convergence={"gradients": {"d_iris": 0.12}},
        artifacts={"fields": "memory:e_field", "gradients": "memory:gradients"},
        warnings=[],
    )
    assert receipt.artifacts["fields"] == "memory:e_field"
    assert receipt.artifacts["gradients"] == "memory:gradients"
