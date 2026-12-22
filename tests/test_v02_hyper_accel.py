"""Verification gates T-17, T-18, T-19 for v0.2 hyper-acceleration mechanisms."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import (
    MKLPardisoBackend,
    MKLPardisoSymbolicPool,
    _prepare_upper_csr_with_explicit_diag,
)
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import (
    build_high_q_iris_cavity_2p5d,
    build_parametric_iris_cavity_2p5d,
)
from rfauto_helm.solver.apf_schur import APFSchurEngine, BroadbandAPFEngine
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.equilibration import symmetric_diagonal_equilibrate
from rfauto_helm.solver.parametric_session import ParametricSweepSession
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.roussopoulos_gate import evaluate_roussopoulos_gate


def _refine_slot(
    A: sparse.spmatrix,
    B: np.ndarray,
    slot: object,
    d: np.ndarray,
    *,
    transpose: bool = False,
) -> np.ndarray:
    A_op = A.T.tocsr() if transpose else A
    X = np.zeros_like(B, dtype=np.complex128)
    for _ in range(8):
        R = B - A_op @ X
        if float(np.linalg.norm(R) / np.linalg.norm(B)) <= 1e-12:
            break
        rhs_eq = np.asfortranarray(d[:, np.newaxis] * R)
        sol_eq = slot.solve(rhs_eq, transpose=transpose)  # type: ignore[attr-defined]
        X = X + d[:, np.newaxis] * sol_eq
    return X


def test_t17_rust_batch_fold_mkl_pool_and_batched_r2() -> None:
    """T-17: batch symmetry folding, MKL symbolic pool reuse, and batched O(r^2) gate."""
    sys_em = build_high_q_iris_cavity_2p5d(nz=80, nx=12, pml_cells=20, pml_strength=5.0)
    perms, signs = sys_em.symmetry_pair  # type: ignore[misc]
    perms_arr = [np.ascontiguousarray(p, dtype=np.int64) for p in perms]
    signs_arr = [np.ascontiguousarray(s, dtype=np.float64) for s in signs]

    comps = [sys_em.K.tocsr(), sys_em.M.tocsr()]
    ref_list = [
        _helm_core.fold_symmetric_csr(
            c.indptr.astype(np.int64),
            c.indices.astype(np.int64),
            np.ascontiguousarray(c.data.real),
            np.ascontiguousarray(c.data.imag),
            perms_arr,
            signs_arr,
        )
        for c in comps
    ]
    ip_l = [np.ascontiguousarray(c.indptr, dtype=np.int64) for c in comps]
    ix_l = [np.ascontiguousarray(c.indices, dtype=np.int64) for c in comps]
    vr_l = [np.ascontiguousarray(c.data.real, dtype=np.float64) for c in comps]
    vi_l = [np.ascontiguousarray(c.data.imag, dtype=np.float64) for c in comps]

    batch_first = _helm_core.fold_symmetric_csr_batch(
        ip_l, ix_l, vr_l, vi_l, perms_arr, signs_arr
    )
    assert len(batch_first) == len(ref_list[0])
    for s_idx, meta in enumerate(batch_first):
        for q in range(2):
            rm = ref_list[q][s_idx]
            bm = meta["components"][q]
            assert np.array_equal(bm["indptr"], rm["indptr"])
            assert np.array_equal(bm["indices"], rm["indices"])
            diff_c = (bm["val_re"] + 1j * bm["val_im"]) - (rm["val_re"] + 1j * rm["val_im"])
            assert np.max(np.abs(diff_c)) <= 1e-15

    # Bit-for-bit determinism across 5 runs
    for _ in range(5):
        again = _helm_core.fold_symmetric_csr_batch(
            ip_l, ix_l, vr_l, vi_l, perms_arr, signs_arr
        )
        for s_idx in range(len(batch_first)):
            for q in range(2):
                assert np.array_equal(
                    again[s_idx]["components"][q]["val_re"],
                    batch_first[s_idx]["components"][q]["val_re"],
                )
                assert np.array_equal(
                    again[s_idx]["components"][q]["val_im"],
                    batch_first[s_idx]["components"][q]["val_im"],
                )

    # MKL PARDISO Symbolic Pool reuse (mtype=6 reciprocal + mtype=13 non-reciprocal transpose)
    if MKLPardisoBackend.is_available():
        freqs_p = [8.5e9, 10.0e9, 11.8e9]
        A0 = sys_em.assemble(freqs_p[0]).tocsr()
        A0_eq, _ = symmetric_diagonal_equilibrate(A0)
        A0_u = _prepare_upper_csr_with_explicit_diag(A0_eq)
        with MKLPardisoSymbolicPool(
            A0_u.shape[0],
            A0_u.indptr,
            A0_u.indices,
            is_complex_symmetric=True,
            precision="complex64",
            maxfct=4,
            a_init=A0_u.data,
        ) as pool:
            slots = []
            eqs = []
            for f_hz in freqs_p:
                Af = sys_em.assemble(f_hz).tocsr()
                Af_eq, df = symmetric_diagonal_equilibrate(Af)
                Af_u = _prepare_upper_csr_with_explicit_diag(Af_eq)
                slots.append(pool.factorize_values(Af_u.data))
                eqs.append((Af, df))
            for slot, (Af, df) in zip(slots, eqs, strict=True):
                X_mkl = _refine_slot(Af, sys_em.B, slot, df, transpose=False)
                X_ref = spla.spsolve(Af.tocsc(), sys_em.B)
                rel_err = float(np.linalg.norm(X_mkl - X_ref) / np.linalg.norm(X_ref))
                assert rel_err <= 1e-12

        # Non-reciprocal mtype=13 pool: transpose=True must solve A^T x = b (NOT A^H x = b!)
        rng = np.random.default_rng(7)
        n_nr = 32
        base_nr = sparse.diags(
            [
                np.full(n_nr - 1, -1.0 + 0.2j),
                np.full(n_nr, 4.0 - 0.5j),
                np.full(n_nr - 1, -0.3 + 0.8j),
            ],
            offsets=[-1, 0, 1],
            format="csr",
        )
        A_nr_list = [base_nr + (k * 0.5 + 0.2j) * sparse.eye(n_nr, format="csr") for k in range(3)]
        b_nr = rng.standard_normal((n_nr, 2)) + 1j * rng.standard_normal((n_nr, 2))
        with MKLPardisoSymbolicPool(
            n_nr,
            A_nr_list[0].indptr,
            A_nr_list[0].indices,
            is_complex_symmetric=False,
            precision="complex128",
            maxfct=4,
            a_init=A_nr_list[0].data,
        ) as nr_pool:
            for A_nr in A_nr_list:
                A_nr_csr = A_nr.tocsr()
                A_nr_csr.sum_duplicates()
                A_nr_csr.sort_indices()
                sl = nr_pool.factorize_values(A_nr_csr.data)
                X_t = sl.solve(np.asfortranarray(b_nr), transpose=True)
                X_t_ref = spla.spsolve(A_nr_csr.T.tocsc(), b_nr)
                assert float(np.linalg.norm(X_t - X_t_ref) / np.linalg.norm(X_t_ref)) <= 1e-12

    # Batched O(r^2) Roussopoulos vs full-space evaluate_roussopoulos_gate (3 regimes)
    f_anchors = [8.4e9, 10.2e9, 12.1e9]
    f_tests = np.linspace(8.7e9, 11.7e9, 5)
    c_tests = np.array([sys_em.coeff_fn(float(f)) for f in f_tests], dtype=np.complex128)
    gate = GateConfig(tau_abs=1e-3, tau_res=2e-2)

    # (a) Reciprocal full-port
    rb_sym = SemiAffineReducedBasis([sys_em.K, sys_em.M], is_complex_symmetric=True, max_basis=16)
    for f_a in f_anchors:
        rb_sym.add_snapshots(spla.spsolve(sys_em.assemble(f_a).tocsc(), sys_em.B))
    S_b, rel_b, var_b, valid_b = rb_sym.predict_roussopoulos_r2_batch(c_tests, sys_em.B)  # type: ignore[misc]
    assert bool(np.all(valid_b))
    for m, f_t in enumerate(f_tests):
        A_t = sys_em.assemble(float(f_t))
        X_d = rb_sym.predict(c_tests[m], sys_em.B)
        assert X_d is not None
        worst_r = 0.0
        worst_v = 0.0
        for i in range(2):
            for j in range(2):
                gr = evaluate_roussopoulos_gate(
                    A_t, sys_em.B[:, i], sys_em.B[:, j], X_d[:, i], X_d[:, j], gate
                )
                assert abs(S_b[m, j, i] - gr.s_roussopoulos) <= 1e-11 * max(
                    abs(gr.s_roussopoulos), 1.0
                )
                worst_r = max(worst_r, gr.rel_field_residual)
                worst_v = max(worst_v, gr.variational_correction_abs)
        assert abs(rel_b[m] - worst_r) <= 1e-6 * max(worst_r, 1.0)
        # v3.0 S1 fix: O(r^2) var_b is now a non-vanishing Petrov-Galerkin dual-residual bound
        # (no longer identically ~1e-17 on exact Galerkin solves), so it strictly dominates worst_v.
        assert var_b[m] >= worst_v - 1e-15
        assert np.isfinite(var_b[m])
        if rel_b[m] > 1e-4:
            assert var_b[m] > 1e-12

    # (b) Reciprocal partial-port (#314: excite port 0 only, observe both ports 0 & 1)
    B_exc0 = sys_em.B[:, :1]
    S_p, rel_p, var_p, valid_p = rb_sym.predict_roussopoulos_r2_batch(
        c_tests, B_exc0, obs_C=sys_em.B
    )  # type: ignore[misc]
    assert bool(np.all(valid_p))
    assert S_p.shape == (5, 2, 1)
    for m, f_t in enumerate(f_tests):
        A_t = sys_em.assemble(float(f_t))
        X_d = rb_sym.predict(c_tests[m], B_exc0)
        Y_d = rb_sym.predict(c_tests[m], sys_em.B)
        assert X_d is not None and Y_d is not None
        worst_r = 0.0
        for j in range(2):
            gr = evaluate_roussopoulos_gate(
                A_t, B_exc0[:, 0], sys_em.B[:, j], X_d[:, 0], Y_d[:, j], gate
            )
            assert abs(S_p[m, j, 0] - gr.s_roussopoulos) <= 1e-11 * max(
                abs(gr.s_roussopoulos), 1.0
            )
            worst_r = max(worst_r, gr.rel_field_residual)
        assert rel_p[m] >= worst_r - 1e-6

    # (c) Non-reciprocal ferrite operator
    rng2 = np.random.default_rng(13)
    n_f = 24
    K_nr = sparse.diags(
        [np.full(n_f - 1, -1.0 + 0.3j), np.full(n_f, 5.0 - 0.1j), np.full(n_f - 1, -0.2 - 0.7j)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    M_nr = sparse.eye(n_f, format="csr", dtype=np.complex128)
    B_nr = rng2.standard_normal((n_f, 2)) + 1j * rng2.standard_normal((n_f, 2))
    C_nr = rng2.standard_normal((n_f, 2)) + 1j * rng2.standard_normal((n_f, 2))
    rb_nr = SemiAffineReducedBasis([K_nr, M_nr], is_complex_symmetric=False, max_basis=16)
    for c1 in (-0.5, -1.5, -2.5):
        A_a = (K_nr + c1 * M_nr).tocsc()
        rb_nr.add_snapshots(spla.spsolve(A_a, B_nr), spla.spsolve(A_a.T.tocsc(), C_nr))
    c_nr_tests = np.array([[1.0, -0.8], [1.0, -1.9], [1.0, -2.2]], dtype=np.complex128)
    S_nr, rel_nr, _, valid_nr = rb_nr.predict_roussopoulos_r2_batch(c_nr_tests, B_nr, obs_C=C_nr)  # type: ignore[misc]
    assert bool(np.all(valid_nr))
    for m in range(3):
        A_t = (K_nr + c_nr_tests[m, 1] * M_nr).tocsr()
        X_d = rb_nr.predict(c_nr_tests[m], B_nr)
        Y_d = rb_nr.predict_adjoint(c_nr_tests[m], C_nr)
        assert X_d is not None and Y_d is not None
        for i in range(2):
            for j in range(2):
                gr = evaluate_roussopoulos_gate(
                    A_t, B_nr[:, i], C_nr[:, j], X_d[:, i], Y_d[:, j], gate
                )
                assert abs(S_nr[m, j, i] - gr.s_roussopoulos) <= 1e-11 * max(
                    abs(gr.s_roussopoulos), 1.0
                )
        assert float(rel_nr[m]) >= 0.0


def test_t18_native_bordered_apf_and_broadband_engine() -> None:
    """T-18: Native bordered APF (`iparm[35]=1`) with unsorted DOFs + BroadbandAPFEngine."""
    sys_em = build_high_q_iris_cavity_2p5d(nz=80, nx=16, pml_cells=20, pml_strength=5.0)
    f0 = 10.0e9
    A_bg = sys_em.assemble(f0).tocsr()
    iris_z = sys_em.nz // 2 - 12
    # Intentionally unsorted opt_dofs to verify permutation restoration!
    opt_sorted = [iris_z * sys_em.nx + ix for ix in range(sys_em.nx)]
    rng = np.random.default_rng(99)
    opt_dofs = list(rng.permutation(opt_sorted))

    apf = APFSchurEngine(backend_name="auto", precision="complex128")
    S0 = apf.prepare_local_tuning(A_bg, opt_dofs, sys_em.B)
    if MKLPardisoBackend.is_available():
        assert apf.used_native_bordered

    X0 = spla.spsolve(A_bg.tocsc(), sys_em.B)
    assert np.max(np.abs(S0 - bilin_batch_dot(sys_em.B, X0))) <= 1e-12

    deltas = np.array(
        [
            rng.uniform(-400.0, 400.0, len(opt_dofs)) - 1j * rng.uniform(0.0, 15.0, len(opt_dofs))
            for _ in range(10)
        ]
    )
    S_batch = apf.evaluate_batch(deltas)
    for r in range(10):
        S_one = apf.evaluate_delta(deltas[r])
        D_mat = sparse.coo_matrix(
            (deltas[r], (opt_dofs, opt_dofs)), shape=A_bg.shape, dtype=np.complex128
        ).tocsc()
        Xr = spla.spsolve(A_bg.tocsc() + D_mat, sys_em.B)
        S_ref = bilin_batch_dot(sys_em.B, Xr)
        err_one = float(np.max(np.abs(S_one - S_ref)))
        err_bat = float(np.max(np.abs(S_batch[r] - S_ref)))
        assert err_one <= 1e-12
        assert err_bat <= 1e-12

    # Broadband APF (51 freqs, frequency-dependent perturbation!)
    freqs_51 = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    d_base = rng.uniform(-300.0, 300.0, len(opt_dofs))
    k0_sq_arr = (2.0 * np.pi * freqs_51 / 299792458.0) ** 2
    d_freq = (d_base[np.newaxis, :] * (k0_sq_arr / k0_sq_arr[0])[:, np.newaxis]).astype(
        np.complex128
    )

    bb_ex = BroadbandAPFEngine(backend_name="auto", precision="complex128")
    bb_ex.prepare_broadband(
        freqs_51,
        sys_em.assemble,
        opt_dofs,
        sys_em.B,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        mode="exact",
    )
    S_ex = bb_ex.evaluate_broadband(d_freq, s_postprocess_fn=sys_em.s_postprocess)

    # Verify against SuperLU at 11 evenly spaced points (including endpoints & midband)
    check_ids = np.linspace(0, 50, 11, dtype=int)
    max_ex_err = 0.0
    for fi in check_ids:
        f_hz = float(freqs_51[fi])
        Af = sys_em.assemble(f_hz).tocsc()
        Df = sparse.coo_matrix(
            (d_freq[fi], (opt_dofs, opt_dofs)), shape=Af.shape, dtype=np.complex128
        ).tocsc()
        S_ref = sys_em.s_postprocess(
            f_hz, bilin_batch_dot(sys_em.B, spla.spsolve(Af + Df, sys_em.B))
        )
        max_ex_err = max(max_ex_err, float(np.max(np.abs(S_ex[fi] - S_ref))))
    e_ex_db = float(20.0 * np.log10(max(max_ex_err, 1e-30)))
    assert e_ex_db <= -200.0, f"Broadband exact E_max_dB={e_ex_db:.2f}"

    if MKLPardisoBackend.is_available():
        bb_aaa = BroadbandAPFEngine(backend_name="auto", precision="complex128")
        info_aaa = bb_aaa.prepare_broadband(
            freqs_51,
            sys_em.assemble,
            opt_dofs,
            sys_em.B,
            semi_affine_components=(sys_em.K, sys_em.M),
            coeff_fn=sys_em.coeff_fn,
            mode="adaptive_aaa",
            aaa_tol=1e-6,
            max_aaa_anchors=30,
        )
        S_aaa = bb_aaa.evaluate_broadband(d_freq, s_postprocess_fn=sys_em.s_postprocess)
        max_aaa_err = max(
            float(np.max(np.abs(S_aaa[fi] - S_ex[fi]))) for fi in range(freqs_51.size)
        )
        e_aaa_db = float(20.0 * np.log10(max(max_aaa_err, 1e-30)))
        assert info_aaa["n_anchors"] < 30
        assert e_aaa_db <= -70.0, f"Broadband AAA E_max_dB={e_aaa_db:.2f}"


def test_t19_parametric_sweep_session_and_pod_compression() -> None:
    """T-19: Cross-round ParametricSweepSession anchor decay & POD compression accuracy."""
    psys = build_parametric_iris_cavity_2p5d(nz=120, nx=16, pml_cells=30, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 101, dtype=np.float64)
    eps_vals = [11.0, 12.5, 14.0, 15.5, 17.0, 13.2, 14.8, 16.1]
    loss_vals = [1e-4, 2e-4, 1e-4, 3e-4, 5e-4, 1.5e-4, 2.5e-4, 4e-4]

    cfg = SolverConfig(
        backend="auto",
        anchor_precision="complex64",
        outer_tol=1e-10,
        enable_symmetry_folding=True,
        enable_reduced_basis=True,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )

    anchors_per_round: list[int] = []
    with ParametricSweepSession(
        (psys.K, psys.M_cavity, psys.M_iris),
        psys.B,
        config=cfg,
        symmetry_perms_signs=psys.symmetry_pair,
        max_basis=64,
        pod_target_r=36,
    ) as sess:
        for r_idx, (ie, lt) in enumerate(zip(eps_vals, loss_vals, strict=True)):
            receipt, acc = sess.sweep(
                freqs,
                psys.make_coeff_fn(ie, loss_tan=lt),
                s_postprocess_fn=psys.s_postprocess,
                s_error_scale_fn=psys.s_error_scale,
            )
            anchors_per_round.append(acc.n_anchors)
            # Verify accuracy against SuperLU at 3 frequencies every round
            for fi in (0, 50, 100):
                f_hz = float(freqs[fi])
                Af = psys.assemble(f_hz, ie, loss_tan=lt).tocsc()
                S_ref = psys.s_postprocess(
                    f_hz, bilin_batch_dot(psys.B, spla.spsolve(Af, psys.B))
                )
                err = float(np.max(np.abs(receipt.s_params.s_matrix[fi] - S_ref)))
                e_db = float(20.0 * np.log10(max(err, 1e-30)))
                assert e_db <= -60.0, f"Round {r_idx} f={f_hz:.2e} E_max_dB={e_db:.2f}"

    # Late rounds reuse persistent basis and add dramatically fewer anchors than round 0
    assert max(anchors_per_round[5:]) <= max(2, anchors_per_round[0] // 2)

    # Explicitly exercise POD compression (max_basis=16, pod_target_r=10)
    with ParametricSweepSession(
        (psys.K, psys.M_cavity, psys.M_iris),
        psys.B,
        config=cfg,
        symmetry_perms_signs=psys.symmetry_pair,
        max_basis=16,
        pod_target_r=10,
    ) as sess_pod:
        for r_idx in range(6):
            ie = eps_vals[r_idx]
            lt = loss_vals[r_idx]
            receipt, _ = sess_pod.sweep(
                freqs,
                psys.make_coeff_fn(ie, loss_tan=lt),
                s_postprocess_fn=psys.s_postprocess,
                s_error_scale_fn=psys.s_error_scale,
            )
            for fi in (20, 50, 80):
                f_hz = float(freqs[fi])
                Af = psys.assemble(f_hz, ie, loss_tan=lt).tocsc()
                S_ref = psys.s_postprocess(
                    f_hz, bilin_batch_dot(psys.B, spla.spsolve(Af, psys.B))
                )
                err = float(np.max(np.abs(receipt.s_params.s_matrix[fi] - S_ref)))
                e_db = float(20.0 * np.log10(max(err, 1e-30)))
                assert e_db <= -60.0, f"POD Round {r_idx} f={f_hz:.2e} E_max_dB={e_db:.2f}"
        assert all(sz <= 16 for sz in sess_pod.stats["basis_sizes"])
