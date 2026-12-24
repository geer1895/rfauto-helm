"""Non-circular Operation Bug-Zero (Batch 1) regression tests for Rust + Solvers/LA/DDM/HB.

Every test directly verifies the exact mathematical/physical invariant that failed prior to
the P0/P1 root-cause fixes (zero mocks masking broken math, zero tautologies).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.backends.cudss_backend import CuDSSBackend
from rfauto_helm.config import SolverConfig
from rfauto_helm.runtime.pd_session_pool import PDSessionPool
from rfauto_helm.solver.affine_rational_krylov import AffineGramResidualCertifier
from rfauto_helm.solver.block_gcro_dr import block_gcro_dr_solve
from rfauto_helm.solver.ddm_3d import ORASDDMSolver3D, SubdomainSchur3D
from rfauto_helm.solver.geometric_adjoint import compute_operator_adjoint_sweep
from rfauto_helm.solver.gsm_brick_cache import GSMBrick, redheffer_star_cascade
from rfauto_helm.solver.gsm_cascade import GSMBlock, redheffer_star
from rfauto_helm.solver.nonlinear_eigen import (
    _polish_candidates_sparse_newton,
    _SparseNonlinearOperatorPool,
)
from rfauto_helm.solver.piecewise_hb import (
    build_single_tone_grid,
    build_two_tone_grid,
    dsparam_to_dyparam,
    run_hb_case,
    solve_piecewise_hb,
    sparam_to_yparam,
)
from rfauto_helm.solver.pixel_schur_3d import LocalPatchSchur3D
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.sweep_engine import _AMSP2SweepPlugin, run_frequency_sweep


def _make_ill_conditioned_sym_csc(n: int = 24) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Build an ill-conditioned (kappa ~ 1e6) complex-symmetric banded sparse matrix."""
    rng = np.random.default_rng(101)
    # Build banded complex-symmetric matrix with wide dynamic range across rows
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []
    diag_scales = np.geomspace(1.0, 1.0e6, n)
    for i in range(n):
        d_i = diag_scales[i] * (2.5 - 0.15j)
        rows.append(i)
        cols.append(i)
        vals.append(d_i)
        if i + 1 < n:
            c_ij = -0.45 * np.sqrt(diag_scales[i] * diag_scales[i + 1]) * (1.0 - 0.05j)
            rows.extend([i, i + 1])
            cols.extend([i + 1, i])
            vals.extend([c_ij, c_ij])
        if i + 2 < n:
            c2 = 0.08 * np.sqrt(diag_scales[i] * diag_scales[i + 2]) * (1.0 + 0.03j)
            rows.extend([i, i + 2])
            cols.extend([i + 2, i])
            vals.extend([c2, c2])
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128)
    b = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    return A, b


# ---------------------------------------------------------------------------
# P0-1 & P1-3: csc_ruiz.rs GMRES-IR immutable x0 + c32 RHS inf-norm scaling
# ---------------------------------------------------------------------------


def test_p0_1_and_p1_3_csc_ruiz_gmres_ir_and_extreme_f32_rhs_scaling() -> None:
    A_full, b_base = _make_ill_conditioned_sym_csc(28)
    A_upper = sparse.triu(A_full, format="csc")
    A_upper.sort_indices()
    x_exact = np.column_stack([spla.spsolve(A_full, b_base[:, j]) for j in range(b_base.shape[1])])
    a_inf = float(sparse.linalg.norm(A_full, ord=np.inf))

    # P0-1: Multi-step GMRES-IR on FP32 factor must keep x0 immutable and converge to <= 1e-10
    res = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
        A_full.shape[0],
        np.ascontiguousarray(A_upper.indptr, dtype=np.int64),
        np.ascontiguousarray(A_upper.indices, dtype=np.int64),
        np.ascontiguousarray(A_upper.data.real, dtype=np.float64),
        np.ascontiguousarray(A_upper.data.imag, dtype=np.float64),
        np.ascontiguousarray(b_base.real, dtype=np.float64),
        np.ascontiguousarray(b_base.imag, dtype=np.float64),
        "c32_gmres_ir",
        8,
        1e-12,
        16,
    )
    x_sol = np.asarray(res["x_re"] + 1j * res["x_im"], dtype=np.complex128)
    assert float(res["rel_backward_error_inf"]) <= 1e-10
    for j in range(b_base.shape[1]):
        r_j = b_base[:, j] - A_full @ x_sol[:, j]
        bwd = float(np.max(np.abs(r_j))) / (
            a_inf * float(np.max(np.abs(x_sol[:, j]))) + float(np.max(np.abs(b_base[:, j])))
        )
        assert bwd <= 1e-10
    rel_sol_err = float(np.linalg.norm(x_sol - x_exact) / np.linalg.norm(x_exact))
    assert rel_sol_err <= 1e-9

    # P1-3: Extreme RHS magnitudes outside IEEE-754 f32 range (1e-50 underflow / 1e45 overflow)
    for scale in (1.0e-50, 1.0e45):
        b_scaled = b_base * scale
        res_s = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
            A_full.shape[0],
            np.ascontiguousarray(A_upper.indptr, dtype=np.int64),
            np.ascontiguousarray(A_upper.indices, dtype=np.int64),
            np.ascontiguousarray(A_upper.data.real, dtype=np.float64),
            np.ascontiguousarray(A_upper.data.imag, dtype=np.float64),
            np.ascontiguousarray(b_scaled.real, dtype=np.float64),
            np.ascontiguousarray(b_scaled.imag, dtype=np.float64),
            "c32_gmres_ir",
            8,
            1e-11,
            16,
        )
        x_s = np.asarray(res_s["x_re"] + 1j * res_s["x_im"], dtype=np.complex128)
        assert np.all(np.isfinite(x_s))
        err_s = float(np.linalg.norm(x_s - x_exact * scale) / np.linalg.norm(x_exact * scale))
        assert err_s <= 1e-9


# ---------------------------------------------------------------------------
# P0-2: gsm_brick_cache.redheffer_star_cascade non-commuting multi-mode parity
# ---------------------------------------------------------------------------


def test_p0_2_gsm_brick_redheffer_star_non_commuting_modes() -> None:
    rng = np.random.default_rng(202)
    freqs = np.array([8.5e9, 10.0e9, 11.5e9], dtype=np.float64)
    n_f, m = freqs.size, 2

    def _rand_passive_block() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s11 = np.empty((n_f, m, m), dtype=np.complex128)
        s12 = np.empty((n_f, m, m), dtype=np.complex128)
        s21 = np.empty((n_f, m, m), dtype=np.complex128)
        s22 = np.empty((n_f, m, m), dtype=np.complex128)
        for fi in range(n_f):
            M = (rng.normal(size=(2 * m, 2 * m)) + 1j * rng.normal(size=(2 * m, 2 * m))) * 0.18
            s11[fi] = M[:m, :m]
            s12[fi] = M[:m, m:]
            s21[fi] = M[m:, :m]
            s22[fi] = M[m:, m:]
        return s11, s12, s21, s22

    a11, a12, a21, a22 = _rand_passive_block()
    b11, b12, b21, b22 = _rand_passive_block()
    # Ensure A22 and B11 strongly fail to commute so d2 != d3
    assert float(np.linalg.norm(a22[0] @ b11[0] - b11[0] @ a22[0])) > 1e-3

    left = GSMBrick(
        key="left_brick", freqs_hz=freqs, s11=a11, s12=a12, s21=a21, s22=a22, metadata={}
    )
    right = GSMBrick(
        key="right_brick", freqs_hz=freqs, s11=b11, s12=b12, s21=b21, s22=b22, metadata={}
    )
    casc = redheffer_star_cascade(left, right)

    for fi in range(n_f):
        blk_a = GSMBlock(s11=a11[fi], s12=a12[fi], s21=a21[fi], s22=a22[fi])
        blk_b = GSMBlock(s11=b11[fi], s12=b12[fi], s21=b21[fi], s22=b22[fi])
        S_ref = redheffer_star(blk_a, blk_b).to_full()
        S_got = np.block([[casc.s11[fi], casc.s12[fi]], [casc.s21[fi], casc.s22[fi]]])
        assert float(np.max(np.abs(S_got - S_ref))) < 1e-14


# ---------------------------------------------------------------------------
# P0-3, P1-6, P1-7: sweep_engine speculative_k loop, rec_err, seed_anchor, AMS
# ---------------------------------------------------------------------------


def test_p0_3_sweep_engine_speculative_k_partial_ports_and_ams_convergence() -> None:
    n = 16
    rng = np.random.default_rng(303)
    K_raw = rng.normal(size=(n, n)) * 0.2
    K_mat = sparse.csr_matrix(0.5 * (K_raw + K_raw.T) + np.diag(np.linspace(4.0, 12.0, n)))
    M_mat = sparse.csr_matrix(np.diag(np.linspace(0.5, 1.5, n)))
    R_mat = sparse.csr_matrix(np.diag(np.full(n, 0.25)))
    comps = [K_mat, R_mat, M_mat]

    def coeff_fn(f_hz: float) -> list[complex]:
        w = f_hz / 1.0e9
        return [1.0 + 0j, 1j * w, -(w * w) + 0j]

    def asm_fn(f_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = coeff_fn(f_hz)
        return (c0 * K_mat + c1 * R_mat + c2 * M_mat).tocsr()

    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    freqs = np.linspace(1.0e9, 4.0e9, 25)

    # P0-3: speculative_k=3 + max_anchors=2 must NOT infinite-loop when allow_k == 0!
    cfg = SolverConfig(
        backend="faer_sparse",
        speculative_k=3,
        max_anchors=2,
        outer_tol=1e-10,
    )
    rec, _acc = run_frequency_sweep(
        freqs,
        asm_fn,
        B,
        config=cfg,
        semi_affine_components=comps,
        coeff_fn=coeff_fn,
    )
    s_mat = rec.s_params.s_matrix
    S_ref = np.empty_like(s_mat)
    for fi, fh in enumerate(freqs):
        X_ref = np.column_stack(
            [spla.spsolve(asm_fn(float(fh)).tocsc(), B[:, j]) for j in range(2)]
        )
        S_ref[fi] = B.T @ X_ref
    assert float(np.max(np.abs(s_mat - S_ref))) < cfg.gate.tau_abs

    # P1-7: Partial excited_ports=[0] must NOT flag false non-reciprocity from unexcited zero col
    rec_p0, _acc_p0 = run_frequency_sweep(
        freqs[:7],
        asm_fn,
        B,
        excited_ports=[0],
        config=SolverConfig(backend="scipy"),
    )
    cert = rec_p0.convergence["accuracy_certificate"]
    assert float(cert["reciprocity_max_err"]) == 0.0

    # P0-3 (_AMSP2SweepPlugin): Must accurately report non-converged count + warn
    plugin = _AMSP2SweepPlugin()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _rec_ams, acc_ams = plugin.run(
            freqs[:3],
            {
                "assemble_fn": asm_fn,
                "rhs": B,
                "build_ams": lambda _A, _f: (lambda v: v * 0.01),  # deliberately weak precond
            },
            config=SolverConfig(max_restart_m=2, recycle_k=0),
            tol=1e-15,
            max_cycles=1,
        )
    assert acc_ams.n_iter_converged < 3
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)


# ---------------------------------------------------------------------------
# P0-4: oras_ddm.rs exact non-conjugate transpose y^T (M x) == (M^T y)^T x
# ---------------------------------------------------------------------------


def test_p0_4_oras_transpose_bilinear_adjoint_identity() -> None:
    rng = np.random.default_rng(404)
    n_global = 10
    # Two overlapping subdomains sharing DOFs {4, 5}: PoU weights 1.0 interior, 0.5 overlap
    sub0 = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    pou0 = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float64)
    sub1 = np.array([4, 5, 6, 7, 8, 9], dtype=np.int64)
    pou1 = np.array([0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    def _rand_nonsym_csc(m: int) -> sparse.csc_matrix:
        M = (
            rng.normal(size=(m, m))
            + 1j * rng.normal(size=(m, m))
            + np.diag(np.full(m, 4.0 + 1.5j))
        )
        return sparse.csc_matrix(M, dtype=np.complex128)

    pool = _helm_core.OrasSubdomainPool(n_global)
    for dofs, pou in ((sub0, pou0), (sub1, pou1)):
        A_loc = _rand_nonsym_csc(dofs.size)
        pool.add_subdomain(
            dofs,
            pou,
            np.ascontiguousarray(A_loc.indptr, dtype=np.int64),
            np.ascontiguousarray(A_loc.indices, dtype=np.int64),
            np.ascontiguousarray(A_loc.data.real, dtype=np.float64),
            np.ascontiguousarray(A_loc.data.imag, dtype=np.float64),
        )
    pool.factorize_all()

    # 1D apply_oras check
    x = rng.normal(size=n_global) + 1j * rng.normal(size=n_global)
    y = rng.normal(size=n_global) + 1j * rng.normal(size=n_global)
    mx_r, mx_i = pool.apply_oras(x.real.copy(), x.imag.copy(), False)
    mty_r, mty_i = pool.apply_oras(y.real.copy(), y.imag.copy(), True)
    Mx = np.asarray(mx_r + 1j * mx_i)
    MTy = np.asarray(mty_r + 1j * mty_i)
    lhs = complex(np.dot(y, Mx))
    rhs = complex(np.dot(MTy, x))
    assert abs(lhs - rhs) / max(abs(lhs), 1e-30) < 1e-13

    # 2D apply_oras_batch check
    X = rng.normal(size=(n_global, 3)) + 1j * rng.normal(size=(n_global, 3))
    Y = rng.normal(size=(n_global, 3)) + 1j * rng.normal(size=(n_global, 3))
    mX_r, mX_i = pool.apply_oras_batch(
        np.ascontiguousarray(X.real), np.ascontiguousarray(X.imag), False
    )
    mTY_r, mTY_i = pool.apply_oras_batch(
        np.ascontiguousarray(Y.real), np.ascontiguousarray(Y.imag), True
    )
    MX = np.asarray(mX_r + 1j * mX_i)
    MTY = np.asarray(mTY_r + 1j * mTY_i)
    lhs_m = Y.T @ MX
    rhs_m = MTY.T @ X
    assert float(np.linalg.norm(lhs_m - rhs_m) / np.linalg.norm(lhs_m)) < 1e-13


# ---------------------------------------------------------------------------
# P0-5: CuDSSBackend refuses silent transpose=True drop
# ---------------------------------------------------------------------------


def test_p0_5_cudss_refuses_silent_transpose_drop() -> None:
    class _NoTransposeSolver:
        def solve(self, rhs: np.ndarray) -> np.ndarray:
            return rhs * 2.0

    bk = CuDSSBackend()
    b = np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=np.complex128)
    out_fwd = bk._call_raw_solve(_NoTransposeSolver(), b, transpose=False)
    np.testing.assert_allclose(out_fwd, b * 2.0)
    with pytest.raises(RuntimeError, match="transpose=True"):
        bk._call_raw_solve(_NoTransposeSolver(), b, transpose=True)


# ---------------------------------------------------------------------------
# P0-6 & P2-2: Non-reciprocal SubdomainSchur3D, LocalPatchSchur3D, ORAS GenEO
# ---------------------------------------------------------------------------


def test_p0_6_and_p2_2_non_reciprocal_ddm_and_pixel_schur(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 20
    part = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    # Build strongly NON-RECIPROCAL A (A^T != A) with one-way asymmetric cross-subdomain coupling
    A_dense = np.diag(np.full(n, 5.0 - 0.3j))
    for i in range(n - 1):
        A_dense[i, i + 1] = -0.7 + 0.2j
        A_dense[i + 1, i] = -0.3 - 0.4j
    # Pure one-way A_gi entry (gamma row 10 coupled to sub-0 interior col 3, with A[3, 10] == 0!)
    A_dense[10, 3] = 0.65 - 0.25j
    A_dense[3, 10] = 0.0
    A_csr = sparse.csr_matrix(A_dense)

    B = np.zeros((n, 2), dtype=np.complex128)
    B[1, 0] = 1.0 + 0.2j  # intentionally OMITTED from port_dofs_override!
    B[18, 1] = 0.9 - 0.1j
    B[9, 0] = 0.4

    X_mono = np.column_stack([spla.spsolve(A_csr.tocsc(), B[:, j]) for j in range(2)])
    S_mono = B.T @ X_mono

    for mode in ("dense", "implicit_krylov"):
        with SubdomainSchur3D(
            A_csr,
            B,
            part,
            mode=mode,  # type: ignore[arg-type]
            port_dofs_override=np.array([9, 18], dtype=np.int64),  # omits DOF 1 where B != 0!
        ) as ddm:
            S_ddm = ddm.solve_raw_s()
        assert float(np.max(np.abs(S_ddm - S_mono))) < 1e-11

    # Non-reciprocal LocalPatchSchur3D (both eval_mask and eval_mask_incremental)
    freqs = np.array([5.0e9, 6.0e9], dtype=np.float64)
    patch_groups = [np.array([4, 5]), np.array([6, 7]), np.array([13, 14])]

    def _asm_nr(f_hz: float) -> sparse.csr_matrix:
        scale = 1.0 + 0.05 * ((f_hz - 5.0e9) / 1.0e9)
        return (A_csr * scale).tocsr()

    lps = LocalPatchSchur3D(_asm_nr, B, patch_groups, freqs)
    for mask in (
        np.array([True, False, True]),
        np.array([True, True, True]),
        np.array([False, True, True]),
    ):
        S_eval = lps.eval_mask(mask)
        S_inc = lps.eval_mask_incremental(mask)
        pinned = np.unique(
            np.concatenate([g for g, flag in zip(patch_groups, mask, strict=True) if flag])
        )
        free = np.setdiff1d(np.arange(n), pinned)
        for fi, fh in enumerate(freqs):
            A_f = _asm_nr(float(fh))
            A_ff = A_f[free, :][:, free].tocsc()
            B_f = B[free, :]
            X_f = np.column_stack([spla.spsolve(A_ff, B_f[:, j]) for j in range(2)])
            S_ref = B_f.T @ X_f
            assert float(np.max(np.abs(S_eval[fi] - S_ref))) < 1e-11
            assert float(np.max(np.abs(S_inc[fi] - S_ref))) < 1e-11

    # P2-2: ORASDDMSolver3D with use_rust=True + use_geneo=True must NOT call spla.splu!
    def _forbid_splu(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ORASDDMSolver3D GenEO must reuse Rust OrasSubdomainPool, not splu!")

    monkeypatch.setattr(spla, "splu", _forbid_splu)
    with ORASDDMSolver3D(A_csr, part, use_geneo=True, use_rust=True) as oras:
        assert oras._using_rust
        assert oras.n_coarse_dofs > 0
        X_oras = oras.solve(B, tol=1e-10)
    assert float(np.linalg.norm(A_csr @ X_oras - B) / np.linalg.norm(B)) < 1e-9


# ---------------------------------------------------------------------------
# P0-7: AffineGramResidualCertifier guards normal-equation cancellation
# ---------------------------------------------------------------------------


def test_p0_7_affine_gram_certifier_no_cancellation_false_zero() -> None:
    rng = np.random.default_rng(707)
    n, r, p = 64, 4, 2
    A0 = sparse.csr_matrix(np.diag(np.linspace(1.0, 5.0, n)) + 0.05 * rng.normal(size=(n, n)))
    A1 = sparse.csr_matrix(np.diag(np.linspace(0.5, 2.0, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, r)))

    # Force pure Gram path (qr_col_limit=0) where ax_sq - 2*cross + b_sq would cancel!
    # Choose B_near = A0 V x_true + tiny_orth so true rel residual is ~2e-7 (~1e-14 in sq!)
    x_true = np.ones((r, p), dtype=np.complex128)
    u_near = (A0 @ V @ np.ones((r, p))).real + 2.0e-7 * rng.normal(size=(n, p))
    cert_near = AffineGramResidualCertifier([A0, A1], V, port_mode_vecs=u_near, qr_col_limit=0)
    assert not cert_near.use_qr
    c_zero1 = np.array([1.0 + 0j, 0.0 + 0j], dtype=np.complex128)
    amps1 = np.ones(p, dtype=np.complex128)
    true_res = float(
        np.linalg.norm(u_near - (A0 @ V @ x_true)) / np.linalg.norm(u_near)
    )
    assert true_res > 1e-9

    got_single = cert_near.eval_rel_residual(c_zero1, x_true, port_amps=amps1)
    got_batch = cert_near.eval_rel_residual_batch(
        c_zero1[np.newaxis, :], x_true[np.newaxis, :, :], amps1[np.newaxis, :]
    )[0]
    assert got_single > 0.0
    assert abs(got_single - true_res) / true_res < 1e-10
    assert abs(got_batch - true_res) / true_res < 1e-10


# ---------------------------------------------------------------------------
# P0-8 & P1-4: Block-GCRO-DR async Ritz, partial breakdown, singular H_top
# ---------------------------------------------------------------------------


def test_p0_8_and_p1_4_block_gcro_dr_and_singular_htop_harmonic_ritz() -> None:
    rng = np.random.default_rng(808)
    n = 40
    # Indefinite complex-symmetric operator forcing multiple restart cycles
    diag_vals = np.concatenate([-np.linspace(1.0, 4.0, 12), np.linspace(1.0, 8.0, n - 12)])
    A_dense = np.diag(diag_vals - 0.1j)
    for i in range(n - 1):
        A_dense[i, i + 1] = A_dense[i + 1, i] = 0.25
    A = sparse.csr_matrix(A_dense)
    B = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    inv_diag = 1.0 / np.diag(A_dense)

    res = block_gcro_dr_solve(
        A,
        B,
        precond=lambda v: inv_diag[:, np.newaxis] * v if v.ndim == 2 else inv_diag * v,
        tol=1e-10,
        max_restart_m=8,
        recycle_k=4,
        max_cycles=12,
        async_ritz=True,
    )
    assert res.converged
    assert res.recycle is not None
    C = res.recycle.C
    assert float(np.linalg.norm(C.conj().T @ C - np.eye(C.shape[1]))) < 1e-12
    assert float(np.linalg.norm(B - A @ res.x) / np.linalg.norm(B)) < 1e-10

    # Partial-port happy breakdown: col 0 is exact eigenvector of diagonal block, col 1 is general
    A_diag = sparse.csr_matrix(np.diag(np.linspace(1.0, 10.0, 20) - 0.1j))
    B_bd = np.zeros((20, 2), dtype=np.complex128)
    B_bd[0, 0] = 3.0  # converges in 1 step with identity precond -> W[:, 0] == 0!
    B_bd[:, 1] = rng.normal(size=20) + 1j * rng.normal(size=20)
    res_bd = block_gcro_dr_solve(
        A_diag,
        B_bd,
        precond=lambda v: v,
        tol=1e-11,
        max_restart_m=12,
        recycle_k=2,
        max_cycles=6,
    )
    assert res_bd.converged
    assert float(np.linalg.norm(B_bd - A_diag @ res_bd.x) / np.linalg.norm(B_bd)) < 1e-11

    # P1-4: Singular H_top in Rust harmonic_ritz_vectors_complex128 must NOT produce NaN/Inf
    H_sing = np.array([[0.2 + 0j, 0.0], [0.0, 0.0], [0.0, 1.0 + 0j]], dtype=np.complex128)
    p_re, p_im, lam_re, lam_im = _helm_core.harmonic_ritz_vectors_complex128(
        np.ascontiguousarray(H_sing.real),
        np.ascontiguousarray(H_sing.imag),
        1,
    )
    P = np.asarray(p_re + 1j * p_im)
    lam = np.asarray(lam_re + 1j * lam_im)
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(lam))
    assert abs(lam[0] - 0.2) < 1e-12
    assert abs(abs(P[0, 0]) - 1.0) < 1e-12 and abs(P[1, 0]) < 1e-12


# ---------------------------------------------------------------------------
# P0-9: SemiAffineReducedBasis SRHT resize, in-place B cache, non-sym pairing
# ---------------------------------------------------------------------------


def test_p0_9_reduced_basis_srht_growth_inplace_b_and_nonsym_pairing() -> None:
    rng = np.random.default_rng(909)
    n = 2048
    A0 = sparse.diags(np.linspace(1.0, 3.0, n), format="csr").astype(np.complex128)
    A1 = sparse.diags(np.linspace(0.2, 0.8, n), format="csr").astype(np.complex128)

    rb = SemiAffineReducedBasis(
        [A0, A1], is_complex_symmetric=True, max_basis=64, enable_srht_prescreen=True
    )
    rb._srht_m = 4
    B = np.zeros((n, 2), dtype=np.complex128)
    B[:10, 0] = 1.0
    B[10:20, 1] = 1.0
    coeffs = np.array([[1.0 + 0j, 0.2 + 0j], [1.0 + 0j, 0.5 + 0j]], dtype=np.complex128)

    # Grow basis across 3 sequential add_snapshots calls so self._qr_fwd.s increases each time!
    for _k in range(3):
        X_snap = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
        rb.add_snapshots(X_snap)
        out = rb.predict_roussopoulos_r2_batch(coeffs, B, tau_res_hint=1e-2)
        assert out is not None

    # Mutate B IN-PLACE and confirm content-hashed cache invalidates cleanly (no stale id(B)!)
    out1 = rb.predict_roussopoulos_r2_batch(coeffs, B)
    assert out1 is not None
    scale_factor = 3.5 + 1.2j
    B *= scale_factor
    out2 = rb.predict_roussopoulos_r2_batch(coeffs, B)
    assert out2 is not None
    # S_pred = B^T X scales quadratically with B (B -> s B => X -> s X => B^T X -> s^2 S)
    np.testing.assert_allclose(out2[0], out1[0] * (scale_factor**2), rtol=1e-11, atol=1e-11)

    # Non-reciprocal: W_add == 0 new cols must NOT discard V_add!
    A_nr = sparse.diags(
        [np.ones(32) * 3.0, np.ones(31) * 0.4, np.ones(31) * -0.1],
        [0, 1, -1],
        format="csr",
    ).astype(np.complex128)
    rb_nr = SemiAffineReducedBasis([A_nr], is_complex_symmetric=False, max_basis=24)
    X_f1 = rng.normal(size=(32, 2)) + 1j * rng.normal(size=(32, 2))
    X_a1 = rng.normal(size=(32, 2)) + 1j * rng.normal(size=(32, 2))
    assert rb_nr.add_snapshots(X_f1, X_a1) == 2
    # Now add 2 brand-new forward snapshots while X_adj repeats X_a1 (so raw W_add has 0 cols!)
    X_f2 = rng.normal(size=(32, 2)) + 1j * rng.normal(size=(32, 2))
    added = rb_nr.add_snapshots(X_f2, X_a1)
    assert added == 2
    assert rb_nr.size == 4


# ---------------------------------------------------------------------------
# P0-10: Rust & Python safety guards
# ---------------------------------------------------------------------------


def test_p0_10_guards_simd_symmetry_schur_adjoint_pd_pool_nleig() -> None:
    # 1. simd_kernels empty-slice guard (must NOT panic in rayon par_chunks_mut(0))
    hr, hi, xr, xi = _helm_core.fused_cgs2_project_subtract_soa(
        8,
        0,
        2,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.ones(16, dtype=np.float64),
        np.zeros(16, dtype=np.float64),
        False,
    )
    assert hr.size == 0 and xr.size == 16

    # 2. symmetry.rs fold_symmetric_csr with reversed sign involution S^2 == I
    A_sym4 = sparse.csr_matrix(
        np.array(
            [
                [4.0 + 0.2j, -0.5, -0.3, 0.0],
                [-0.5, 4.0 + 0.2j, 0.0, 0.3],
                [-0.3, 0.0, 5.0 + 0.1j, -0.4],
                [0.0, 0.3, -0.4, 5.0 + 0.1j],
            ],
            dtype=np.complex128,
        )
    )
    subs = _helm_core.fold_symmetric_csr(
        np.ascontiguousarray(A_sym4.indptr, dtype=np.int64),
        np.ascontiguousarray(A_sym4.indices, dtype=np.int64),
        np.ascontiguousarray(A_sym4.data.real, dtype=np.float64),
        np.ascontiguousarray(A_sym4.data.imag, dtype=np.float64),
        [np.array([1, 0, 3, 2], dtype=np.int64)],
        [np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)],
    )
    assert len(subs) == 2 and sum(int(s["n_red"]) for s in subs) == 4

    # 3. schur_hotbox bounds + singular LU guards
    with pytest.raises(ValueError, match="out of bounds"):
        _helm_core.woodbury_update_sym_rs(
            np.array([99], dtype=np.int64),
            np.ones((1, 1)),
            np.zeros((1, 1)),
            np.ones((4, 1)),
            np.zeros((4, 1)),
            np.ones((4, 1)),
            np.zeros((4, 1)),
        )
    with pytest.raises(ValueError, match="Singular"):
        _helm_core.solve_schur_hotbox_rs(
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.ones((2, 1)),
            np.zeros((2, 1)),
        )

    # 4. geometric_adjoint FD step scaling on tiny dS_raw ~ 1e-12
    A_tiny = sparse.csr_matrix(np.diag([2.0 - 0.1j, 3.0 - 0.1j]))
    B_tiny = np.eye(2, dtype=np.complex128)
    dA_tiny = sparse.csr_matrix(np.diag([1.0e-12, -2.0e-12]))
    _, dS_dp, _ = compute_operator_adjoint_sweep(
        np.array([1.0e9]),
        lambda _f: A_tiny,
        B_tiny,
        None,
        {"p": {"dA": dA_tiny}},
        s_postprocess_fn=lambda _f, s: s @ s,
    )
    s0 = np.diag([1.0 / (2.0 - 0.1j), 1.0 / (3.0 - 0.1j)])
    ds_raw = -s0 @ dA_tiny.toarray() @ s0
    ds_exact = s0 @ ds_raw + ds_raw @ s0
    np.testing.assert_allclose(dS_dp["p"][0], ds_exact, rtol=1e-6, atol=1e-20)

    # 5. PDSessionPool empty batch & singular slice safety
    Aq = np.array([[[2.0 + 0j, 0.0], [0.0, 3.0 + 0j]]], dtype=np.complex128)
    WTB = np.eye(2, dtype=np.complex128)
    VTC = np.eye(2, dtype=np.complex128)
    with PDSessionPool(Aq, WTB, VTC, n_workers=1) as pool:
        empty_out = pool.eval_batch(np.empty((0, 1), dtype=np.complex128))
        assert empty_out.shape == (0, 2, 2)
        sing_out = pool.eval_batch(np.array([[0.0 + 0j], [1.0 + 0j]], dtype=np.complex128))
        assert sing_out.shape == (2, 2, 2)
        assert np.all(np.isfinite(sing_out[1]))

    # 6. nonlinear_eigen non-finite df guard
    K0 = sparse.csr_matrix(np.diag([1.0, 2.0]))
    pool_nl = _SparseNonlinearOperatorPool([K0], lambda _f: [1.0 + 0j])
    try:
        modes = _polish_candidates_sparse_newton(
            pool_nl,
            [(0.0, complex(np.nan, 0.0), np.array([1.0, 0.0], dtype=np.complex128))],
            1.0e9,
            2.0e9,
            0.5e9,
            n_modes=1,
            residual_tol=1e-8,
            max_newton_iters=4,
        )
        assert modes == []
    finally:
        pool_nl.close()


# ---------------------------------------------------------------------------
# P0-28: Piecewise HB Anderson cap, singular S->Y, two-tone guard, P1dB, custom spec
# ---------------------------------------------------------------------------


def test_p0_28_piecewise_hb_anderson_cap_s2y_twotone_p1db_and_custom_spec() -> None:
    # 1. Shockley diode with n_harmonics=1 (n=3 unknowns) & anderson_m=5 > n: ZERO panic!
    freqs, phases = build_single_tone_grid(3.5e9, n_harmonics=1)
    y_em = np.zeros((2, 1, 1), dtype=np.complex128)
    y_em[0, 0, 0] = 0.04 + 0j
    y_em[1, 0, 0] = 0.02 + 0.01j
    i_src = np.array([[0.01 + 0j], [0.06 + 0j]], dtype=np.complex128)
    hb_res = solve_piecewise_hb(
        freqs,
        phases,
        y_em,
        i_src,
        device_kind="shockley_diode",
        use_source_stepping=False,
        use_anderson=True,
        anderson_m=5,
        tol_rel=1e-10,
    )
    assert hb_res.converged
    assert hb_res.rel_residual <= 1e-9

    # 2. Singular (I + S) raises clean ValueError in S->Y and dS->dY
    s_short = np.array([[-1.0 + 0j]], dtype=np.complex128)
    with pytest.raises(ValueError, match="Singular"):
        sparam_to_yparam(s_short)
    with pytest.raises(ValueError, match="Singular"):
        dsparam_to_dyparam(s_short, np.array([[0.1 + 0j]], dtype=np.complex128))

    # 3. Two-tone grid rejects df >= 2/3 f0 (where 2*f1 - f2 <= 0)
    with pytest.raises(ValueError, match="2/3 f0"):
        build_two_tone_grid(f0_hz=3.0e9, df_hz=2.0e9)
    with pytest.raises(ValueError, match="2/3 f0"):
        build_two_tone_grid(f0_hz=3.0e9, df_hz=2.2e9)

    # 4. P1dB sweep starting at already-compressed first point still brackets against p_small
    rec_hemt = run_hb_case(
        case="hemt_pa_match",
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=6.0,
        pin_sweep=[14.0, 18.0],  # first sweep point is already compressed!
        compute_adjoint=False,
    )
    assert rec_hemt["pin_sweep"] is not None
    assert rec_hemt["pin_sweep"]["p_in_1db_dbm"] is not None

    # 5. Custom HEMT spec with custom i_src_re + pin_sweep + d_y_em_dp at DC -> exact dPAE/dp!
    freqs3, _ = build_single_tone_grid(3.5e9, n_harmonics=3)
    k_f = freqs3.size

    def _build_custom_spec(g_dc_drain: float, include_grad: bool = True) -> dict[str, Any]:
        y = np.zeros((k_f, 2, 2), dtype=np.complex128)
        y[0, 0, 0] = 0.05
        y[0, 1, 1] = g_dc_drain
        for k in range(1, k_f):
            y[k, 0, 0] = 0.02 + 0.005j * k
            y[k, 1, 1] = 0.02 - 0.004j * k
        dy = np.zeros((k_f, 2, 2), dtype=np.complex128)
        dy[0, 1, 1] = 1.0  # derivative w.r.t. g_dc_drain
        spec: dict[str, Any] = {
            "device_kind": "angelov_hemt",
            "y_em_re": y.real.tolist(),
            "y_em_im": y.imag.tolist(),
            "v_gg_dc": -0.30,
            "v_dd_dc": 5.00,
        }
        if include_grad:
            spec["d_y_em_dp"] = {"g_dc": {"re": dy.real.tolist(), "im": dy.imag.tolist()}}
        return spec

    g0 = 0.25
    eps = 1.0e-5
    r0 = run_hb_case(
        case="custom",
        spec=_build_custom_spec(g0, include_grad=True),
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=4.0,
        compute_adjoint=True,
    )
    rp = run_hb_case(
        case="custom",
        spec=_build_custom_spec(g0 + eps, include_grad=False),
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=4.0,
        compute_adjoint=False,
    )
    rm = run_hb_case(
        case="custom",
        spec=_build_custom_spec(g0 - eps, include_grad=False),
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=4.0,
        compute_adjoint=False,
    )
    fd_dpae = (rp["metrics"]["pae_pct"] - rm["metrics"]["pae_pct"]) / (2.0 * eps)
    adj_dpae = r0["layout_adjoint_gradients"]["d_pae_dp"]["g_dc"]
    assert abs(adj_dpae - fd_dpae) / max(abs(fd_dpae), 1e-6) < 1e-3

    # Also test custom i_src_re smooth scaling during pin_sweep (monotonic P_out growth, no jump)
    spec_i = _build_custom_spec(g0, include_grad=False)
    i_src_custom = np.zeros((k_f, 2), dtype=np.complex128)
    i_src_custom[0, 0] = -0.30 * 0.05
    i_src_custom[0, 1] = 5.00 * g0
    i_src_custom[1, 0] = 0.03 + 0.01j  # non-standard RF amplitude at pin_dbm=0.0
    spec_i["i_src_re"] = i_src_custom.real.tolist()
    spec_i["i_src_im"] = i_src_custom.imag.tolist()
    r_sw = run_hb_case(
        case="custom",
        spec=spec_i,
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=0.0,
        pin_sweep=[-6.0, 0.0, 6.0],
        compute_adjoint=False,
    )
    sweep_list = r_sw["pin_sweep"].get("sweep", r_sw["pin_sweep"].get("rows", []))
    pouts = [row["p_out_dbm"] for row in sweep_list]
    assert len(pouts) == 3 and pouts[0] < pouts[1] < pouts[2]
