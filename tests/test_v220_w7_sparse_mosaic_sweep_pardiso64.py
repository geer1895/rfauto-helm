"""Wave W7 (`rfauto-helm 2.2.0`, Contract `C-220-1`) comprehensive verification suite.

Covers all 4 W7 deliverables with FP64 golden references:
1. Clean-room format-agnostic Sparse Tensor IR (`CSR`/`BCSR`/`SELL-C-sigma`, auto-selection,
   lossless round-trip, `rayon` split-SoA SpMV/SpMM/non-conjugate `u^T A v` <= 1e-13).
2. Mosaic roofline cost-model operator->kernel binder (`OperatorSpec`, `BackendCapability`,
   `KernelCandidate`, 21 red-card bans, i32 nnz limit -> `pardiso_64`, OOC escalation).
3. Unified `sweep_engine.py` dispatch registry covering all 6 sweep methods (`direct_anchor`,
   `febi`, `oras_ddm`, `ams`, `p3_static_cond`, `ephi_low_freq`) + `mesh_solver_3d.sweep_febi`
   delegation + `.rfpack.zip v3` all 10 §15.1 optional keys & unknown-key passthrough.
4. `mkl_bridge.rs` 64-bit `pardiso_64` (`i64`) + Out-of-Core (OOC `iparm[59]=2`) + strict
   non-conjugate `A^T` (`iparm[11]=2`) + graceful pure-Rust `faer` fallback when MKL absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import __version__, _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardiso64Backend, MKLPardisoBackend
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_wr90_waveguide_2p5d
from rfauto_helm.fem.low_freq_ephi import build_low_freq_ephi_box
from rfauto_helm.fem.nedelec_p2_ref import assemble_nedelec_p2_ref, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_p3 import assemble_nedelec_p3_condensed
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.hardware.mosaic_binder import (
    I32_NNZ_LIMIT,
    BackendCapability,
    KernelCandidate,
    MosaicOperatorBinder,
    OperatorSpec,
    bind_operator,
    probe_backend_capabilities,
)
from rfauto_helm.io.rfpack import (
    RFPACK_V3_OPTIONAL_KEYS,
    export_rfpack,
    load_rfpack,
)
from rfauto_helm.solver.ams_precond import HierarchicalP2AMSPreconditioner
from rfauto_helm.solver.ddm_3d import ORASDDMSolver3D, partition_dofs_by_coord_axis
from rfauto_helm.solver.sparse_tensor_ir import (
    SparseTensorIR,
    bilin_contract_gold_ref,
    choose_optimal_sparse_format,
    spmm_gold_ref,
    spmv_gold_ref,
)
from rfauto_helm.solver.sweep_engine import (
    list_sweep_methods,
    run_unified_frequency_sweep,
)


def _build_lossy_p2_fem_matrix() -> tuple[sparse.csr_matrix, dict[str, Any]]:
    """Build a real lossy 3D `p=2` Nedelec FEM complex-symmetric matrix (A^T == A != A^H)."""
    verts, tets = build_structured_tet_box(nx=2, ny=2, nz=2, lx=0.02, ly=0.015, lz=0.02)
    n_tets = int(tets.shape[0])
    eps_r = np.full(n_tets, 2.5 - 0.12j, dtype=np.complex128)
    edges_p2, _faces, elem_dofs, _elem_signs, _n_d = extract_tet_p2_dofs(tets)
    K_mat, M_mat, n_dofs = assemble_nedelec_p2_ref(verts, tets, eps_r=eps_r)
    k0 = 2.0 * np.pi * 10e9 / 299_792_458.0
    A = (K_mat - (k0**2) * M_mat + 0.05j * sparse.eye(n_dofs, format="csr")).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    meta = {
        "vertices": verts,
        "tets": tets,
        "edges": edges_p2,
        "elem_dofs": elem_dofs,
        "n_dofs": n_dofs,
        "K": K_mat,
        "M": M_mat,
    }
    return A, meta


def test_w7_sparse_tensor_ir_csr_bcsr_sell_parity_and_autoselect() -> None:
    """Verify CSR/BCSR/SELL-C-sigma lossless round-trip, <=1e-13 parity & auto-selection."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert tuple(int(p) for p in __version__.split(".")[:2]) >= (2, 2)
    assert _normalize_version_pep440(str(_helm_core.core_version())) == _normalize_version_pep440(
        __version__
    )

    A_fem, _ = _build_lossy_p2_fem_matrix()
    n = int(A_fem.shape[0])
    rng = np.random.default_rng(220)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    u = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    X = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))
    U = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))

    y_gold = spmv_gold_ref(A_fem, x)
    Y_gold = spmm_gold_ref(A_fem, X)
    b_vec_gold = bilin_contract_gold_ref(A_fem, u, x)
    b_mat_gold = bilin_contract_gold_ref(A_fem, U, X)
    assert isinstance(b_vec_gold, complex)
    assert isinstance(b_mat_gold, np.ndarray)

    # Purely imaginary non-conjugate sign verification (Iron Rule 1: i^2 = -1, NOT +1!)
    imag_ones = 1j * np.ones(n, dtype=np.complex128)
    expected_imag_bilin = -complex(A_fem.sum())

    for fmt in ("csr", "bcsr", "sell_c_sigma"):
        ir = SparseTensorIR(
            A_fem, sparse_format=fmt, block_r=3, block_c=3, slice_c=8, sigma=64
        )
        assert ir.uses_rust is True
        assert ir.format_name == fmt
        st = ir.stats()
        assert st["orig_nnz"] == A_fem.nnz

        # 1. Lossless round-trip to CSR
        A_rt = ir.to_csr()
        diff_rt = float(np.max(np.abs((A_rt - A_fem).data))) if (A_rt - A_fem).nnz > 0 else 0.0
        assert diff_rt <= 1e-14, f"{fmt} roundtrip err={diff_rt}"

        # 2. SpMV <= 1e-13
        y_ir = ir.spmv(x)
        err_spmv = float(np.linalg.norm(y_ir - y_gold) / np.linalg.norm(y_gold))
        assert err_spmv <= 1e-13, f"{fmt} spmv err={err_spmv}"

        # 3. SpMM (nrhs=4) <= 1e-13
        Y_ir = ir.spmm(X)
        err_spmm = float(np.linalg.norm(Y_ir - Y_gold) / np.linalg.norm(Y_gold))
        assert err_spmm <= 1e-13, f"{fmt} spmm err={err_spmm}"

        # 4. Strictly non-conjugate bilinear scalar & matrix contraction <= 1e-13
        b_vec = ir.bilin_contract(u, x)
        assert isinstance(b_vec, complex)
        err_bv = abs(b_vec - b_vec_gold) / max(abs(b_vec_gold), 1e-30)
        assert err_bv <= 1e-13, f"{fmt} bilin_vec err={err_bv}"

        b_mat = ir.bilin_contract(U, X)
        assert isinstance(b_mat, np.ndarray)
        err_bm = float(np.linalg.norm(b_mat - b_mat_gold) / np.linalg.norm(b_mat_gold))
        assert err_bm <= 1e-13, f"{fmt} bilin_mat err={err_bm}"

        # Confirm NO complex conjugation happened
        b_im = ir.bilin_contract(imag_ones, imag_ones)
        assert isinstance(b_im, complex)
        assert abs(b_im - expected_imag_bilin) / max(abs(expected_imag_bilin), 1e-30) <= 1e-13

    # 5. Deterministic auto-selector checks:
    # (a) Irregular p=2 FEM -> SELL-C-sigma
    sel_fem = choose_optimal_sparse_format(A_fem, n_rhs_hint=4, block_r=2, block_c=2)
    assert sel_fem["format"] == "sell_c_sigma"
    assert sel_fem["sell_padding_ratio"] <= 0.35
    ir_auto_fem = SparseTensorIR(A_fem, sparse_format="auto", n_rhs_hint=4)
    assert ir_auto_fem.format_name == "sell_c_sigma"

    # (b) Dense 4x4 block-structured matrix -> BCSR
    blocks = [
        sparse.csr_matrix(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        for _ in range(16)
    ]
    A_blk = sparse.block_diag(blocks, format="csr")
    sel_blk = choose_optimal_sparse_format(A_blk, n_rhs_hint=2, block_r=4, block_c=4)
    assert sel_blk["format"] == "bcsr"
    assert sel_blk["bcsr_fill_density"] >= 0.99

    # (c) Tiny matrix -> CSR
    A_tiny = sparse.eye(6, format="csr", dtype=np.complex128)
    sel_tiny = choose_optimal_sparse_format(A_tiny)
    assert sel_tiny["format"] == "csr"


def test_w7_mosaic_operator_binder_cost_model_and_redcards() -> None:
    """Verify Mosaic cost-driven binding, i64/OOC escalation, red-cards & extensibility."""
    caps = probe_backend_capabilities()
    assert caps["rust_sell_c_sigma"].available is True
    assert caps["rust_bcsr"].available is True
    assert caps["faer_sparse"].available is True

    # 1. Irregular multi-RHS SpMM binds to SELL-C-sigma
    dec_sell = bind_operator(
        OperatorSpec(
            op_kind="spmm",
            n_dof=25_000,
            nnz=1_200_000,
            n_rhs=4,
            block_density=0.10,
            row_nnz_cv=0.35,
        ),
        capabilities=caps,
    )
    assert dec_sell.selected_backend == "rust_sell_c_sigma"
    assert dec_sell.selected_format == "sell_c_sigma"
    assert dec_sell.arithmetic_intensity_flops_per_byte > 0.0

    # 2. High block-density SpMV binds to BCSR
    dec_bcsr = bind_operator(
        OperatorSpec(
            op_kind="spmv",
            n_dof=10_000,
            nnz=320_000,
            n_rhs=1,
            block_density=0.92,
            row_nnz_cv=0.05,
        ),
        capabilities=caps,
    )
    assert dec_bcsr.selected_backend == "rust_bcsr"
    assert dec_bcsr.selected_format == "bcsr"

    # 3. > 2.14e9 nnz rejects 32-bit pardiso and escalates to i64 backend
    sim_caps = dict(caps)
    sim_caps["mkl_pardiso"] = BackendCapability(
        "mkl_pardiso", True, 200.0, 55.0, 128 * 1024**3, False, False, ("direct_lu",), "csr"
    )
    sim_caps["mkl_pardiso_64"] = BackendCapability(
        "mkl_pardiso_64", True, 200.0, 58.0, 128 * 1024**3, True, False, ("direct_lu",), "csr"
    )
    sim_caps["mkl_pardiso_64_ooc"] = BackendCapability(
        "mkl_pardiso_64_ooc", True, 190.0, 55.0, 512 * 1024**3, True, True, ("direct_lu",), "csr"
    )
    dec_i64 = bind_operator(
        OperatorSpec(
            op_kind="direct_lu",
            n_dof=5_000_000,
            nnz=I32_NNZ_LIMIT + 1000,
            memory_budget_bytes=512 * 1024**3,
        ),
        capabilities=sim_caps,
    )
    assert dec_i64.use_i64_index is True
    assert dec_i64.selected_backend in ("mkl_pardiso_64", "mkl_pardiso_64_ooc")
    mkl32_eval = [c for c in dec_i64.ranked_candidates if c["backend_name"] == "mkl_pardiso"][0]
    assert mkl32_eval["feasible"] is False
    assert "i32" in mkl32_eval["reason"]

    # 4. Tight RAM budget escalates automatically to OOC pardiso_64
    dec_ooc = bind_operator(
        OperatorSpec(
            op_kind="direct_lu",
            n_dof=250_000,
            nnz=12_000_000,
            memory_budget_bytes=128 * 1024**2,  # 128 MB forces OOC!
        ),
        capabilities=sim_caps,
    )
    assert dec_ooc.selected_backend == "mkl_pardiso_64_ooc"
    assert dec_ooc.ooc_enabled is True
    assert dec_ooc.to_dict()["ooc_enabled"] is True

    # 5. All red-card algorithms hard-rejected with ValueError
    for bad in ("fp8", "mxfp8", "int8_lu", "gauss_3m", "laser_omega", "alphaevolve_48m", "muon"):
        with pytest.raises(ValueError, match="Red-card"):
            OperatorSpec(op_kind="direct_lu", n_dof=100, nnz=500, precision_mode=bad)
        with pytest.raises(ValueError, match="Red-card"):
            OperatorSpec(op_kind="spmv", n_dof=100, nnz=500, algorithm_hint=bad)

    # 6. Registry extensibility (custom kernel registered with zero binder code changes)
    custom_binder = MosaicOperatorBinder()
    custom_binder.register_candidate(
        KernelCandidate(
            backend_name="custom_fast_kernel",
            supported_ops=("bilin_contract",),
            evaluator=lambda op, cap: (
                __import__(
                    "rfauto_helm.hardware.mosaic_binder", fromlist=["CandidateEvaluation"]
                ).CandidateEvaluation(
                    cap.name, "sell_c_sigma", True, 1e-9, 1024, 2.0, False, True, "custom_fast"
                )
            ),
        )
    )
    ext_caps = dict(caps)
    ext_caps["custom_fast_kernel"] = BackendCapability(
        "custom_fast_kernel", True, 5000.0, 1000.0, 64 * 1024**3, True, False, ("bilin_contract",)
    )
    dec_custom = custom_binder.bind(
        OperatorSpec(op_kind="bilin_contract", n_dof=1024, nnz=16384),
        capabilities=ext_caps,
    )
    assert dec_custom.selected_backend == "custom_fast_kernel"


def test_w7_unified_sweep_engine_all_6_methods_and_rfpack_v3(tmp_path: Path) -> None:
    """Verify unified `sweep_engine` routes all 6 methods + `.rfpack.zip v3` 10 keys."""
    methods = list_sweep_methods()
    for required in ("direct_anchor", "febi", "oras_ddm", "ams", "p3_static_cond", "ephi_low_freq"):
        assert required in methods

    # 1. direct_anchor
    wr90 = build_wr90_waveguide_2p5d()
    freqs_wr = np.linspace(8.5e9, 11.5e9, 7)
    rec_da, acc_da = run_unified_frequency_sweep(
        "direct_anchor",
        freqs_wr,
        {
            "assemble_fn": wr90.assemble,
            "rhs": wr90.B,
            "semi_affine_components": (wr90.K, wr90.M),
            "coeff_fn": wr90.coeff_fn,
            "s_postprocess_fn": wr90.s_postprocess,
            "s_error_scale_fn": wr90.s_error_scale,
        },
        config=SolverConfig(),
    )
    assert rec_da.convergence["sweep_method"] == "direct_anchor"
    assert rec_da.convergence["accuracy_certificate"]["schema_version"] == "3.0"
    assert acc_da.n_freqs == 7

    # 2. febi (delegated via General3DPortSystem.sweep_febi through unified hub)
    from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
    from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec

    spec_febi = RectPatchAntennaSpec(
        patch_length_m=0.0080,
        patch_width_m=0.0095,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0020,
        air_margin_xy_m=0.0025,
        air_top_m=0.0030,
        air_bot_m=0.0015,
        feed_inset_from_edge_m=0.0022,
        feed_width_m=0.0008,
        enclosure_kind="febi",
        n_patch_x=2,
        n_patch_y=2,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=1,
        n_air_bot=1,
    )
    sys_febi, _febi_mesh = build_rf_system_from_spec(spec_febi, mode_freq_hz=10.0e9)
    assert sys_febi.has_febi
    freqs_fb = np.array([9.5e9, 10.5e9], dtype=np.float64)
    s_fb, meta_fb = sys_febi.sweep_febi(freqs_fb, tol=1e-7, maxiter=40)
    assert meta_fb["unified_dispatch"] is True
    assert meta_fb["accuracy_certificate"]["schema_version"] == "3.0"
    assert s_fb.shape == (2, 1, 1)
    assert float(np.max(np.abs(s_fb))) <= 1.0 + 1e-4

    # 3. oras_ddm
    A_fem, fem_meta = _build_lossy_p2_fem_matrix()
    n_fem = int(A_fem.shape[0])
    part = partition_dofs_by_coord_axis(
        fem_meta["vertices"],
        fem_meta["tets"],
        fem_meta["elem_dofs"],
        np.arange(n_fem, dtype=np.int64),
        axis=2,
        n_subdomains=4,
    )
    rhs_1 = np.zeros((n_fem, 1), dtype=np.complex128)
    rhs_1[0, 0] = 1.0
    K_fem, M_fem = fem_meta["K"], fem_meta["M"]
    freqs_3d = np.array([9.0e9, 10.0e9], dtype=np.float64)

    def _build_oras(f_hz: float) -> ORASDDMSolver3D:
        k0 = 2.0 * np.pi * f_hz / 299_792_458.0
        Af = (K_fem - (k0**2) * M_fem + 0.05j * sparse.eye(n_fem, format="csr")).tocsr()
        return ORASDDMSolver3D(Af, part, overlap_layers=1, k0=k0, use_geneo=True, use_rust=True)

    rec_oras, acc_oras = run_unified_frequency_sweep(
        "oras_ddm",
        freqs_3d,
        {"build_oras": _build_oras, "rhs": rhs_1},
        tol=1e-8,
    )
    assert rec_oras.convergence["sweep_method"] == "oras_ddm"
    assert rec_oras.convergence["accuracy_certificate"]["schema_version"] == "3.0"
    assert acc_oras.max_rel_residual <= 1e-7

    # 4. ams (Hierarchical p=2 AMS + Block-GCRO-DR in H(curl) curl-free nullspace regime)
    free_dofs_all = np.arange(n_fem, dtype=np.int64)
    freqs_ams = np.array([1.5e9, 2.0e9], dtype=np.float64)

    def _asm_fem(f_hz: float) -> sparse.csr_matrix:
        k0 = 2.0 * np.pi * f_hz / 299_792_458.0
        return (K_fem + (k0**2) * (1.0 + 0.15j) * M_fem).tocsr()

    def _build_ams(Af: sparse.csr_matrix, _f_hz: float) -> HierarchicalP2AMSPreconditioner:
        return HierarchicalP2AMSPreconditioner(
            Af,
            vertices=fem_meta["vertices"],
            edges=fem_meta["edges"],
            free_dofs=free_dofs_all,
            coarse_solver="amg",
            use_rust_smoother=True,
        )

    rec_ams, acc_ams = run_unified_frequency_sweep(
        "ams",
        freqs_ams,
        {"assemble_fn": _asm_fem, "build_ams": _build_ams, "rhs": rhs_1},
        tol=1e-8,
        max_cycles=6,
    )
    assert rec_ams.convergence["sweep_method"] == "ams"
    assert rec_ams.convergence["accuracy_certificate"]["schema_version"] == "3.0"
    assert acc_ams.max_rel_residual <= 1e-7

    # 5. p3_static_cond (Rust rayon p=3 static condensation)
    verts_p3, tets_p3 = build_structured_tet_box(nx=1, ny=1, nz=1, lx=0.015, ly=0.015, lz=0.015)
    eps_p3 = np.full(tets_p3.shape[0], 2.2 - 0.08j, dtype=np.complex128)
    op0 = assemble_nedelec_p3_condensed(verts_p3, tets_p3, 150.0, eps_r=eps_p3, use_rust=True)
    rhs_p3 = np.zeros((op0.n_skeleton_dofs, 1), dtype=np.complex128)
    rhs_p3[0, 0] = 1.0

    def _asm_p3(f_hz: float) -> Any:
        k0 = 2.0 * np.pi * f_hz / 299_792_458.0
        op = assemble_nedelec_p3_condensed(verts_p3, tets_p3, k0, eps_r=eps_p3, use_rust=True)
        op.A_condensed = (
            op.A_condensed + 0.1j * sparse.eye(op.n_skeleton_dofs, format="csr")
        ).tocsr()
        return op

    rec_p3, acc_p3 = run_unified_frequency_sweep(
        "p3_static_cond",
        freqs_3d,
        {"assemble_p3": _asm_p3, "rhs": rhs_p3},
    )
    assert rec_p3.convergence["sweep_method"] == "p3_static_cond"
    assert rec_p3.convergence["n_interior_bubbles_eliminated"] > 0
    assert acc_p3.max_rel_residual <= 1e-11

    # 6. ephi_low_freq (broadband 100 Hz -> 100 MHz)
    ephi_sys = build_low_freq_ephi_box(nx=2, ny=1, nz=2)
    freqs_lf = np.array([100.0, 1e6, 1e8], dtype=np.float64)
    rec_ephi, acc_ephi = run_unified_frequency_sweep(
        "ephi_low_freq",
        freqs_lf,
        ephi_sys,
        solver_method="schur_gmres",
        tol=1e-10,
    )
    assert rec_ephi.convergence["sweep_method"] == "ephi_low_freq"
    assert rec_ephi.convergence["accuracy_certificate"]["schema_version"] == "3.0"
    assert acc_ephi.max_rel_residual <= 1e-9

    # 7. `.rfpack.zip v3` all 10 §15.1 optional keys + unknown-key passthrough
    assert len(RFPACK_V3_OPTIONAL_KEYS) == 10
    v3_kwargs = {
        k: {"schema_version": "1.0", "key": k, "verified": True} for k in RFPACK_V3_OPTIONAL_KEYS
    }
    zip_out = tmp_path / "w7_v3_bundle.rfpack.zip"
    export_rfpack(
        zip_out,
        rec_da,
        extra_payloads={"future_unknown_v4_key": {"schema_version": "1.0", "ok": True}},
        **v3_kwargs,
    )
    loaded = load_rfpack(zip_out)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["bundle_type"] == "rfauto_rfpack"
    for k in RFPACK_V3_OPTIONAL_KEYS:
        assert k in loaded["files"]
        assert loaded["files"][k]["key"] == k
    assert loaded["files"]["future_unknown_v4_key"]["ok"] is True

    # Reject NaN payloads strictly (`allow_nan=False`)
    with pytest.raises(ValueError):
        export_rfpack(
            tmp_path / "nan.rfpack.zip",
            rec_da,
            si_pi_com={"schema_version": "1.0", "com_db": float("nan")},
        )


def test_w7_mkl_pardiso_64_ic_ooc_transpose_and_faer_fallback(tmp_path: Path) -> None:
    """Verify `pardiso_64` (i64 IC + OOC `iparm[59]=2`), non-conjugate `A^T` & faer fallback."""
    rng = np.random.default_rng(777)
    n = 64
    # 1. Complex-symmetric matrix (A^T == A != A^H)
    M_rand = sparse.random(n, n, density=0.12, random_state=777, format="csr")
    A_sym = (
        (M_rand + M_rand.T).astype(np.complex128)
        + 1j * 0.4 * (M_rand + M_rand.T).astype(np.complex128)
        + (6.0 - 1.5j) * sparse.eye(n, format="csr", dtype=np.complex128)
    ).tocsr()

    # 2. Complex unsymmetric non-reciprocal matrix (A^T != A AND A^T != A^H!)
    M_u = sparse.random(n, n, density=0.14, random_state=778, format="csr")
    A_unsym = (
        M_u.astype(np.complex128)
        + 1j * 0.7 * sparse.random(n, n, density=0.14, random_state=779, format="csr")
        + (7.5 - 2.0j) * sparse.eye(n, format="csr", dtype=np.complex128)
    ).tocsr()

    B = np.asfortranarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    X_sym_gold = spla.spsolve(A_sym.tocsc(), B)
    X_unsym_gold = spla.spsolve(A_unsym.tocsc(), B)
    X_unsym_T_gold = spla.spsolve(A_unsym.T.tocsc(), B)
    X_unsym_H_gold = spla.spsolve(A_unsym.conj().T.tocsc(), B)
    # Sanity check that A^T and A^H are genuinely distinct!
    assert float(np.linalg.norm(X_unsym_T_gold - X_unsym_H_gold)) > 1e-2

    # Path A: Live pardiso_64 IC (ooc_mode=0) & OOC (ooc_mode=2) if MKL is installed
    if MKLPardisoBackend.has_pardiso_64():
        # In-Core pardiso_64
        with MKLPardiso64Backend(ooc_mode=0) as bk_ic:
            bk_ic.factorize(A_sym, is_complex_symmetric=True, precision="complex128")
            assert bk_ic.uses_i64 is True
            assert bk_ic.fallback_used is False
            assert bk_ic.active_backend == "mkl_pardiso_64"
            X_ic = bk_ic.solve(B)
            err_sym = float(np.linalg.norm(X_ic - X_sym_gold) / np.linalg.norm(X_sym_gold))
            assert err_sym <= 1e-12

            # Non-reciprocal normal & strict non-conjugate transpose A^T (iparm[11]=2)
            bk_ic.factorize(A_unsym, is_complex_symmetric=False, precision="complex128")
            X_u = bk_ic.solve(B, transpose=False)
            X_ut = bk_ic.solve(B, transpose=True)
            assert float(np.linalg.norm(X_u - X_unsym_gold) / np.linalg.norm(X_unsym_gold)) <= 1e-12
            assert (
                float(np.linalg.norm(X_ut - X_unsym_T_gold) / np.linalg.norm(X_unsym_T_gold))
                <= 1e-12
            )

        # Out-of-Core pardiso_64 (ooc_mode=2, isolated scratch dir)
        ooc_dir = tmp_path / "mkl_ooc_scratch"
        with MKLPardiso64Backend(ooc_mode=2, ooc_dir=ooc_dir, ooc_max_core_mb=32) as bk_ooc:
            bk_ooc.factorize(A_unsym, is_complex_symmetric=False, precision="complex128")
            assert bk_ooc.uses_i64 is True
            assert bk_ooc.ooc_mode == 2
            assert bk_ooc.active_backend == "mkl_pardiso_64_ooc"
            X_ooc = bk_ooc.solve(B, transpose=False)
            X_ooc_t = bk_ooc.solve(B, transpose=True)
            assert (
                float(np.linalg.norm(X_ooc - X_unsym_gold) / np.linalg.norm(X_unsym_gold)) <= 1e-12
            )
            assert (
                float(np.linalg.norm(X_ooc_t - X_unsym_T_gold) / np.linalg.norm(X_unsym_T_gold))
                <= 1e-12
            )
        # Config file cleaned up on close; zero CWD pollution
        assert not (ooc_dir / "pardiso_ooc.cfg").exists()
        assert not Path("pardiso_ooc.cfg").exists()

    # Path B: Graceful fallback to pure-Rust faer when MKL is absent (must never panic!)
    with MKLPardiso64Backend(ooc_mode=2, _force_no_mkl=True) as bk_fb:
        bk_fb.factorize(A_unsym, is_complex_symmetric=False, precision="complex128")
        assert bk_fb.fallback_used is True
        assert bk_fb.active_backend == "faer_sparse"
        X_fb = bk_fb.solve(B, transpose=False)
        X_fb_t = bk_fb.solve(B, transpose=True)
        assert float(np.linalg.norm(X_fb - X_unsym_gold) / np.linalg.norm(X_unsym_gold)) <= 1e-12
        assert (
            float(np.linalg.norm(X_fb_t - X_unsym_T_gold) / np.linalg.norm(X_unsym_T_gold))
            <= 1e-12
        )

    # Non-panicking Rust probe on nonexistent library path
    assert _helm_core.has_pardiso_64("nonexistent_mkl_rt_xyz.dll") is False
