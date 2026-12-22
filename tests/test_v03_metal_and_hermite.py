"""Gates T-21 & T-22: Runtime SIMD fusion, SymCSR, batch_r2, Rust MKL bridge, QR Arena, Hermite."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import (
    MKLPardisoBackend,
    _load_mkl_rt,
    _prepare_upper_csr_with_explicit_diag,
)
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t21_simd_cgs2_symcsr_batch_r2_and_rust_mkl_bridge() -> None:
    """T-21: Verify Rust SIMD/SymCSR/batch_r2/MKL-bridge match FP64 golden references."""
    rng = np.random.default_rng(101)
    n, s, p = 257, 6, 4
    Q, _ = np.linalg.qr(rng.standard_normal((n, s)) + 1j * rng.standard_normal((n, s)))
    X = rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))
    q_f = np.asfortranarray(Q)
    x_f = np.asfortranarray(X)

    # Golden 2-pass CGS2
    h1 = Q.conj().T @ X
    Xr = X - Q @ h1
    h2 = Q.conj().T @ Xr
    Xr = Xr - Q @ h2
    H_ref = h1 + h2

    for force_scalar in (False, True):
        hr, hi, xro, xio = _helm_core.fused_cgs2_project_subtract_soa(
            n,
            s,
            p,
            np.ascontiguousarray(q_f.real.ravel(order="F")),
            np.ascontiguousarray(q_f.imag.ravel(order="F")),
            np.ascontiguousarray(x_f.real.ravel(order="F")),
            np.ascontiguousarray(x_f.imag.ravel(order="F")),
            force_scalar,
        )
        H_rs = (hr + 1j * hi).reshape((s, p), order="F")
        X_rs = (xro + 1j * xio).reshape((n, p), order="F")
        assert np.max(np.abs(H_rs - H_ref)) <= 1e-12
        assert np.max(np.abs(X_rs - Xr)) <= 1e-12

    # SymCSR upper-only SpMM vs full CSR SpMM
    sys_em = build_high_q_iris_cavity_2p5d(nz=64, nx=10, pml_cells=16, pml_strength=5.0)
    A = sys_em.assemble(10.0e9).tocsr()
    Au = _prepare_upper_csr_with_explicit_diag(A)
    X_mv = rng.standard_normal((A.shape[0], 3)) + 1j * rng.standard_normal((A.shape[0], 3))
    yr_u, yi_u = _helm_core.sym_csr_upper_spmm_soa_complex128(
        np.ascontiguousarray(Au.indptr, dtype=np.int64),
        np.ascontiguousarray(Au.indices, dtype=np.int64),
        np.ascontiguousarray(Au.data.real, dtype=np.float64),
        np.ascontiguousarray(Au.data.imag, dtype=np.float64),
        np.ascontiguousarray(X_mv.real, dtype=np.float64),
        np.ascontiguousarray(X_mv.imag, dtype=np.float64),
    )
    Y_sym = yr_u + 1j * yi_u
    Y_ref = A @ X_mv
    assert float(np.linalg.norm(Y_sym - Y_ref) / np.linalg.norm(Y_ref)) <= 1e-13

    # Rust libloading MKL bridge (mtype=6 & mtype=13 transpose)
    if MKLPardisoBackend.is_available():
        lib_path = _load_mkl_rt()._name
        A_eq, d = symmetric_diagonal_equilibrate(A)
        Au_eq = _prepare_upper_csr_with_explicit_diag(A_eq)
        pool = _helm_core.RustMklSymbolicPool(
            lib_path,
            Au_eq.shape[0],
            np.ascontiguousarray(Au_eq.indptr, dtype=np.int32),
            np.ascontiguousarray(Au_eq.indices, dtype=np.int32),
            True,
            "complex128",
            4,
        )
        mnum = pool.factorize_values(
            np.ascontiguousarray(Au_eq.data.real, dtype=np.float64),
            np.ascontiguousarray(Au_eq.data.imag, dtype=np.float64),
        )
        b_eq = d[:, np.newaxis] * sys_em.B
        xr, xi = pool.solve_slot_f(
            mnum,
            np.ascontiguousarray(b_eq.real, dtype=np.float64),
            np.ascontiguousarray(b_eq.imag, dtype=np.float64),
            False,
        )
        X_rs_mkl = d[:, np.newaxis] * (xr + 1j * xi)
        X_lu = spla.spsolve(A.tocsc(), sys_em.B)
        assert float(np.linalg.norm(X_rs_mkl - X_lu) / np.linalg.norm(X_lu)) <= 1e-12
        pool.close()

        # Non-reciprocal mtype=13 transpose=True (strict A^T!)
        n_nr = 24
        A_nr = sparse.diags(
            [
                np.full(n_nr - 1, -1.0 + 0.5j),
                np.full(n_nr, 4.0 - 0.2j),
                np.full(n_nr - 1, -0.3 - 0.7j),
            ],
            offsets=[-1, 0, 1],
            format="csr",
        )
        A_nr.sum_duplicates()
        A_nr.sort_indices()
        b_nr = rng.standard_normal((n_nr, 2)) + 1j * rng.standard_normal((n_nr, 2))
        pool_nr = _helm_core.RustMklSymbolicPool(
            lib_path,
            n_nr,
            np.ascontiguousarray(A_nr.indptr, dtype=np.int32),
            np.ascontiguousarray(A_nr.indices, dtype=np.int32),
            False,
            "complex128",
            4,
        )
        m_nr = pool_nr.factorize_values(
            np.ascontiguousarray(A_nr.data.real, dtype=np.float64),
            np.ascontiguousarray(A_nr.data.imag, dtype=np.float64),
        )
        xtr, xti = pool_nr.solve_slot_f(
            m_nr,
            np.ascontiguousarray(b_nr.real, dtype=np.float64),
            np.ascontiguousarray(b_nr.imag, dtype=np.float64),
            True,
        )
        X_t_ref = spla.spsolve(A_nr.T.tocsc(), b_nr)
        assert float(np.linalg.norm((xtr + 1j * xti) - X_t_ref) / np.linalg.norm(X_t_ref)) <= 1e-12
        pool_nr.close()


def test_t22_incremental_qr_and_hermite_sweeps() -> None:
    """T-22: Incremental QR matches full SciPy QR; Hermite order=1/2 hits ultra-low error."""
    sys_em = build_high_q_iris_cavity_2p5d(nz=120, nx=16, pml_cells=30, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 101, dtype=np.float64)
    all_c = np.array([sys_em.coeff_fn(float(f)) for f in freqs], dtype=np.complex128)

    # Incremental QR vs full SciPy Householder QR residual norm
    rb_inc = SemiAffineReducedBasis(
        [sys_em.K, sys_em.M], is_complex_symmetric=True, max_basis=24, enable_mla_latent=True
    )
    for fi in (0, 50, 100):
        rb_inc.add_snapshots(spla.spsolve(sys_em.assemble(float(freqs[fi])).tocsc(), sys_em.B))
    _, rel_inc, _, val_inc = rb_inc.predict_roussopoulos_r2_batch(all_c, sys_em.B)  # type: ignore[misc]
    assert bool(np.all(val_inc))

    # Compare orthogonality of incremental QR basis
    Q_inc = rb_inc._qr_fwd.get_Q()
    assert float(np.linalg.norm(Q_inc.conj().T @ Q_inc - np.eye(Q_inc.shape[1]))) <= 1e-12

    # Reference full residual norm at 5 points
    for fi in (10, 30, 50, 70, 90):
        X_d = rb_inc.predict(all_c[fi], sys_em.B)
        assert X_d is not None
        R_full = sys_em.B - sys_em.assemble(float(freqs[fi])) @ X_d
        rel_full = float(np.max(np.linalg.norm(R_full, axis=0) / np.linalg.norm(sys_em.B, axis=0)))
        assert abs(rel_inc[fi] - rel_full) <= 1e-11 * max(rel_full, 1.0)

    # Verify Hermite order=1 and order=2 sweeps with Roofline auto-precision + Speculative-K
    check_ids = np.linspace(0, 100, 11, dtype=int)
    S_ref = {}
    for fi in check_ids:
        f_hz = float(freqs[fi])
        S_ref[int(fi)] = sys_em.s_postprocess(
            f_hz, bilin_batch_dot(sys_em.B, spla.spsolve(sys_em.assemble(f_hz).tocsc(), sys_em.B))
        )

    for h_ord in (1, 2):
        cfg = SolverConfig(
            backend="auto",
            anchor_precision="auto",
            hermite_order=h_ord,
            speculative_k=2,
            enable_symmetry_folding=True,
            enable_mla_latent=True,
            gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
        )
        rec, acc = run_frequency_sweep(
            freqs,
            sys_em.assemble,
            sys_em.B,
            config=cfg,
            semi_affine_components=(sys_em.K, sys_em.M),
            coeff_fn=sys_em.coeff_fn,
            symmetry_perms_signs=sys_em.symmetry_pair,
            s_postprocess_fn=sys_em.s_postprocess,
            s_error_scale_fn=sys_em.s_error_scale,
        )
        e_max = max(float(np.max(np.abs(rec.s_params.s_matrix[fi] - S_ref[fi]))) for fi in S_ref)
        e_db = float(20.0 * np.log10(max(e_max, 1e-30)))
        assert e_db <= -80.0, f"Hermite order={h_ord} E_max_dB={e_db:.2f}"
        # With Hermite order=1/2 (speculative_k=2), total anchors stay tiny & zero GMRES needed
        assert acc.n_anchors <= 12, f"Hermite order={h_ord} used {acc.n_anchors} anchors"
        assert acc.n_iter_converged == 0
