"""Wave W3 (v1.4.0, Contract C-140-1) comprehensive verification suite:
1. Sparse implicit Krylov-CORK & contour-integral FEAST (including 100k+ DOF sparse cavity,
   `< 1e-6` accuracy on `f0` and `Q_u`, zero dense `(d*n) x (d*n)` matrices).
2. True `p=2` hierarchical Hiptmair-Xu AMS + pure-algebraic aggregation AMG V-cycle wired
   into `block_gcro_dr_solve` (`preconditioner="ams_p2"`, FP64 outer residual, `m<=40, k<=16`).
3. Genuine two-channel 2nd-order Robin ORAS-DDM + GenEO coarse space + Rust `rayon`
   `OrasSubdomainPool` (replacing artificial diagonal damping).
4. Deterministic `rf_mesher.rs` GSM brick cache (Blacklist #16 safe), `iSAM2`-style dirty-subtree
   elimination trees (`EliminationTreeSchur3D` + `LocalPatchSchur3D.eval_mask_incremental`),
   and cross-session disk-persistent `RadixOperatorTree`.
5. `HarmonicALEMorpher` (`faer`/`MKL` cached solve) + `ParametricMorphSession` opt-in
   `solver_mode="iterative"` with recycled Krylov subspaces & exact bilinear adjoint.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.solver.ams_precond import (
    AlgebraicAMGVcycle,
    HierarchicalP2AMSPreconditioner,
)
from rfauto_helm.solver.block_gcro_dr import block_gcro_dr_solve
from rfauto_helm.solver.ddm_3d import (
    EliminationTreeSchur3D,
    ORASDDMSolver3D,
    SubdomainSchur3D,
    partition_dofs_by_coord_axis,
)
from rfauto_helm.solver.gsm_brick_cache import (
    GSMBrickCache,
    make_deterministic_rf_mesher_key,
    redheffer_star_cascade,
)
from rfauto_helm.solver.nonlinear_eigen import (
    solve_nonlinear_eigen_cork,
    solve_nonlinear_eigen_feast,
)
from rfauto_helm.solver.pixel_schur_3d import LocalPatchSchur3D
from rfauto_helm.solver.radix_cache import (
    RadixOperatorTree,
    compute_algebraic_operator_key,
    compute_algebraic_topology_key,
)


def _build_1d_sparse_cavity_ops(
    n: int, length_m: float = 0.030
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build exact sparse 1D Dirichlet Helmholtz stiffness `K` & mass `M` with analytical modes."""
    h = length_m / float(n + 1)
    main_k = np.full(n, 2.0 / h, dtype=np.complex128)
    off_k = np.full(n - 1, -1.0 / h, dtype=np.complex128)
    K = sparse.diags([off_k, main_k, off_k], offsets=[-1, 0, 1], format="csr", dtype=np.complex128)
    # Lumped mass gives exact discrete eigenvalue 4/h^2 sin^2(pi / (2*(n+1)))
    M = sparse.diags(np.full(n, h, dtype=np.complex128), format="csr", dtype=np.complex128)
    return K, M


def test_sparse_cork_and_feast_small_and_100k_dof_lossy_dispersive() -> None:
    """Sparse CORK & FEAST extract exact f0 & Q_u (< 1e-6) on both small and 100k-DOF cavities."""
    # 1. Small dispersive lossy cavity: T(f) = K - k0^2 * eps_r(f) * M + j * k0 * loss_s * M
    #    where eps_r(f) = 2.2 * (1 - j * 0.01) + 0.15 / (1 + j * f / 15e9)
    n_sm = 120
    L_m = 0.020
    K_sm, M_sm = _build_1d_sparse_cavity_ops(n_sm, L_m)
    h_sm = L_m / float(n_sm + 1)
    lam1_sm = (4.0 / (h_sm**2)) * (np.sin(np.pi / (2.0 * (n_sm + 1))) ** 2)

    def _eps_disp(f_c: complex) -> complex:
        return complex(2.2, -0.022) + 0.15 / (1.0 + 1j * f_c / 15.0e9)

    def _coeff_sm(f_c: complex) -> tuple[complex, complex]:
        k0 = 2.0 * np.pi * f_c / C0_M_PER_S
        return (1.0 + 0.0j, -(k0**2) * _eps_disp(f_c))

    # Exact scalar root of lam1_sm - (2*pi*f/c0)^2 * eps_disp(f) = 0 via Newton
    f_ex = complex(C0_M_PER_S * np.sqrt(lam1_sm) / (2.0 * np.pi * np.sqrt(2.3)))
    for _ in range(25):
        k0 = 2.0 * np.pi * f_ex / C0_M_PER_S
        val = lam1_sm - (k0**2) * _eps_disp(f_ex)
        dh = 1.0e3
        k0p = 2.0 * np.pi * (f_ex + dh) / C0_M_PER_S
        dval = ((lam1_sm - (k0p**2) * _eps_disp(f_ex + dh)) - val) / dh
        f_ex -= val / dval
    q_ex = abs(f_ex.real) / (2.0 * abs(f_ex.imag))

    f_win = (0.85 * f_ex.real, 1.15 * f_ex.real)
    modes_cork = solve_nonlinear_eigen_cork(
        [K_sm, M_sm], _coeff_sm, f_win, n_modes=2, poly_deg=6, residual_tol=1e-10, method="cork"
    )
    modes_feast = solve_nonlinear_eigen_feast(
        [K_sm, M_sm], _coeff_sm, f_win, n_modes=2, n_contour_pts=12, residual_tol=1e-10
    )
    assert len(modes_cork) >= 1 and len(modes_feast) >= 1
    for m_list, tag in ((modes_cork, "cork"), (modes_feast, "feast")):
        m0 = m_list[0]
        f_err = abs(m0.freq_real_hz - f_ex.real) / f_ex.real
        q_err = abs(m0.q_unloaded - q_ex) / q_ex
        assert f_err < 1e-6, f"{tag} f0 err={f_err:.3e}"
        assert q_err < 1e-6, f"{tag} Q_u err={q_err:.3e}"
        assert m0.rel_residual <= 1e-9

    # 2. Large-scale 100,000-DOF sparse lossy/dispersive benchmark (zero dense allocation!)
    n_big = 100_000
    L_big = 0.020
    K_big, M_big = _build_1d_sparse_cavity_ops(n_big, L_big)
    h_big = L_big / float(n_big + 1)
    lam1_big = (4.0 / (h_big**2)) * (np.sin(np.pi / (2.0 * (n_big + 1))) ** 2)
    f_big_ex = complex(C0_M_PER_S * np.sqrt(lam1_big) / (2.0 * np.pi * np.sqrt(2.3)))
    for _ in range(25):
        k0 = 2.0 * np.pi * f_big_ex / C0_M_PER_S
        val = lam1_big - (k0**2) * _eps_disp(f_big_ex)
        dh = 1.0e3
        k0p = 2.0 * np.pi * (f_big_ex + dh) / C0_M_PER_S
        dval = ((lam1_big - (k0p**2) * _eps_disp(f_big_ex + dh)) - val) / dh
        f_big_ex -= val / dval
    q_big_ex = abs(f_big_ex.real) / (2.0 * abs(f_big_ex.imag))

    f_win_big = (0.85 * f_big_ex.real, 1.15 * f_big_ex.real)
    modes_big = solve_nonlinear_eigen_cork(
        [K_big, M_big],
        _coeff_sm,
        f_win_big,
        n_modes=1,
        poly_deg=5,
        subspace_dim=12,
        residual_tol=1e-9,
        method="cork",
    )
    assert len(modes_big) >= 1
    mb0 = modes_big[0]
    assert abs(mb0.freq_real_hz - f_big_ex.real) / f_big_ex.real < 1e-6
    assert abs(mb0.q_unloaded - q_big_ex) / q_big_ex < 1e-6


def test_p2_hierarchical_ams_amg_wired_into_block_gcro_dr() -> None:
    """True p=2 hierarchical Hiptmair-Xu AMS + pure-algebraic AMG accelerates Block-GCRO-DR."""
    from rfauto_helm import _helm_core

    verts, tets = build_structured_tet_box(4, 3, 4, 0.020, 0.015, 0.020, mirror_symmetric=True)
    edges, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_t = int(tets.shape[0])
    eps_re = np.full((n_t, 3), 2.2, dtype=np.float64)
    eps_im = np.full((n_t, 3), -0.04, dtype=np.float64)
    imu_re = np.ones((n_t, 3), dtype=np.float64)
    imu_im = np.zeros((n_t, 3), dtype=np.float64)
    out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts, tets, elem_dofs, elem_signs, n_dofs, eps_re, eps_im, imu_re, imu_im
    )
    K = sparse.csr_matrix(
        (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    M = sparse.csr_matrix(
        (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    # Regularized lossy low-frequency H(curl) operator where curl-curl nullspace dominates
    # (exact target regime of Hiptmair-Xu AMS: K + alpha*M with large curl-free kernel)
    k0 = 2.0 * np.pi * 2.0e9 / C0_M_PER_S
    A = (K + (k0**2) * (1.0 + 0.15j) * M).tocsr()

    # Check multi-level pure-algebraic aggregation AMG V-cycle directly
    ams = HierarchicalP2AMSPreconditioner(
        A,
        verts,
        edges,
        np.arange(n_dofs, dtype=np.int64),
        coarse_solver="amg",
        amg_coarse_limit=64,
        use_rust_smoother=True,
    )
    assert ams.n_p1_dofs > 0 and ams.n_ho_dofs > 0
    assert isinstance(ams._p1_ams._solver_g, AlgebraicAMGVcycle)
    assert ams.amg_levels_g >= 2 or ams.amg_levels_pi >= 2

    rng = np.random.default_rng(1402)
    B = rng.normal(size=(n_dofs, 2)) + 1j * rng.normal(size=(n_dofs, 2))
    X_ref = spla.spsolve(A.tocsc(), B)

    # Solve with diagonal Jacobi vs opt-in `preconditioner="ams_p2"` inside Block-GCRO-DR!
    diag = A.diagonal()
    inv_d = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)
    res_jac = block_gcro_dr_solve(
        A,
        B,
        precond=lambda v: inv_d[:, None] * v,
        tol=1e-9,
        max_restart_m=32,
        recycle_k=8,
        max_cycles=6,
        async_ritz=False,
    )
    res_ams = block_gcro_dr_solve(
        A,
        B,
        preconditioner="ams_p2",
        ams_context={
            "vertices": verts,
            "edges": edges,
            "free_dofs": np.arange(n_dofs, dtype=np.int64),
            "coarse_solver": "amg",
            "amg_coarse_limit": 64,
        },
        tol=1e-9,
        max_restart_m=32,
        recycle_k=8,
        max_cycles=6,
        async_ritz=False,
    )
    assert res_ams.converged is True
    assert float(np.max(res_ams.rel_residuals)) <= 1e-9
    sol_err = float(np.linalg.norm(res_ams.x - X_ref)) / max(float(np.linalg.norm(X_ref)), 1e-30)
    assert sol_err <= 1e-8
    assert res_ams.iterations < res_jac.iterations, (
        f"Expected AMS p=2 ({res_ams.iterations}) < Jacobi ({res_jac.iterations})"
    )


def test_oras_two_channel_robin_geneo_rust_rayon_and_ddm_delegation() -> None:
    """Two-channel 2nd-order Robin ORAS + GenEO runs in Rust rayon & matches monolithic LU."""
    from rfauto_helm import _helm_core

    verts, tets = build_structured_tet_box(2, 2, 6, 0.012, 0.010, 0.030, mirror_symmetric=True)
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_t = int(tets.shape[0])
    o = np.ones((n_t, 3), dtype=np.float64)
    z = np.zeros((n_t, 3), dtype=np.float64)
    out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts, tets, elem_dofs, elem_signs, n_dofs, o, -0.02 * o, o, z
    )
    K = sparse.csr_matrix(
        (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    M = sparse.csr_matrix(
        (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    k0 = 2.0 * np.pi * 8.0e9 / C0_M_PER_S
    A = (K - (k0**2) * M + 1j * 25.0 * sparse.eye(n_dofs, format="csr")).tocsr()
    part = partition_dofs_by_coord_axis(
        verts, tets, elem_dofs, np.arange(n_dofs, dtype=np.int64), axis=2, n_subdomains=4
    )
    B = np.zeros((n_dofs, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[n_dofs - 1, 1] = 1.0
    X_ref = spla.spsolve(A.tocsc(), B)
    S_ref = B.T @ X_ref

    with ORASDDMSolver3D(
        A, part, M_mass=M, overlap_layers=1, k0=k0, use_geneo=True, geneo_modes_per_sub=4
    ) as oras_2lvl:
        assert oras_2lvl._using_rust is True
        assert oras_2lvl.n_coarse_dofs > 0
        # Exact partition-of-unity check: sum_i R_i^T D_i R_i == I
        pou_sum = np.zeros(n_dofs, dtype=np.float64)
        for om, w in zip(oras_2lvl.sub_dofs, oras_2lvl.sub_pou, strict=True):
            pou_sum[om] += w
        assert np.allclose(pou_sum, 1.0, atol=1e-14)
        X_oras = oras_2lvl.solve(B, tol=1e-10)
        it_2lvl = oras_2lvl.last_krylov_iters
        assert oras_2lvl.last_rel_residual <= 1e-9

    with ORASDDMSolver3D(A, part, M_mass=M, overlap_layers=1, k0=k0, use_geneo=False) as oras_1lvl:
        _ = oras_1lvl.solve(B, tol=1e-10)
        it_1lvl = oras_1lvl.last_krylov_iters

    err_x = float(np.linalg.norm(X_oras - X_ref)) / max(float(np.linalg.norm(X_ref)), 1e-30)
    assert err_x <= 1e-8
    assert it_2lvl > 0 and it_1lvl > 0

    # Subdomain-scalability proof: on a 16-subdomain elongated lossy Helmholtz waveguide,
    # 2-level ORAS+GenEO strictly beats 1-level ORAS (weakly independent of subdomain count!)
    nx_w, ny_w = 160, 16
    n_w = nx_w * ny_w
    h_w = 0.16 / nx_w
    ex_w, ey_w = np.ones(nx_w), np.ones(ny_w)
    Lx_w = sparse.diags([-ex_w[:-1], 2.0 * ex_w, -ex_w[:-1]], [-1, 0, 1], shape=(nx_w, nx_w)) / (
        h_w**2
    )
    Ly_w = sparse.diags([-ey_w[:-1], 2.0 * ey_w, -ey_w[:-1]], [-1, 0, 1], shape=(ny_w, ny_w)) / (
        h_w**2
    )
    K_w = (sparse.kron(Lx_w, sparse.eye(ny_w)) + sparse.kron(sparse.eye(nx_w), Ly_w)).tocsr()
    M_w = sparse.eye(n_w, format="csr", dtype=np.complex128)
    A_w = (K_w - (60.0**2) * complex(1.0, -0.01) * M_w).tocsr()
    part16 = np.repeat(np.arange(16, dtype=np.int64), n_w // 16)
    b_w = np.zeros(n_w, dtype=np.complex128)
    b_w[:ny_w] = 1.0
    with ORASDDMSolver3D(A_w, part16, M_mass=M_w, overlap_layers=2, k0=60.0, use_geneo=False) as o1:
        _ = o1.solve(b_w, tol=1e-9, maxiter=150)
        it_w1 = o1.last_krylov_iters
    with ORASDDMSolver3D(
        A_w, part16, M_mass=M_w, overlap_layers=2, k0=60.0, use_geneo=True, geneo_modes_per_sub=4
    ) as o2:
        x_w2 = o2.solve(b_w, tol=1e-9, maxiter=150)
        it_w2 = o2.last_krylov_iters
        assert o2.last_rel_residual <= 1e-8
    x_w_ref = spla.spsolve(A_w.tocsc(), b_w)
    assert float(np.linalg.norm(x_w2 - x_w_ref)) / float(np.linalg.norm(x_w_ref)) <= 1e-8
    assert it_w2 < it_w1, f"Expected 2-level GenEO ({it_w2}) < 1-level ORAS ({it_w1})"

    # SubdomainSchur3D(mode="oras_robin") delegates cleanly to ORASDDMSolver3D
    with SubdomainSchur3D(A, B, part, mode="oras_robin", k0=k0, M_mass=M) as ddm:
        assert ddm._oras is not None
        S_oras = ddm.solve_raw_s()
    assert float(np.max(np.abs(S_oras - S_ref))) / max(float(np.max(np.abs(S_ref))), 1e-30) <= 1e-9


def test_deterministic_gsm_cache_isam2_elim_trees_and_radix_disk(tmp_path: Path) -> None:
    """Blacklist #16 GSM cache, iSAM2 elimination trees (DDM & pixel), and persistent Radix."""
    # 1. Blacklist #16 guard on GSMBrickCache + real deterministic rf_mesher brick cache hit
    with pytest.raises(ValueError, match="Blacklist #16"):
        make_deterministic_rf_mesher_key("gmsh_external", {"msh_path": "foo.msh"}, [10e9])
    with pytest.raises(ValueError, match="Blacklist #16"):
        make_deterministic_rf_mesher_key("rect_waveguide_iris", {"msh_path": "x.msh"}, [10e9])

    wg_spec = RectWaveguideIrisSpec(
        a_m=0.02286, b_m=0.01016, length_m=0.010, nx=2, ny=2, nz=2
    )
    freqs = np.linspace(9.0e9, 11.0e9, 5)
    cache = GSMBrickCache(tmp_path / "gsm_cache")
    b1, hit1 = cache.solve_or_load_rf_brick("rect_waveguide_iris", wg_spec, freqs)
    assert hit1 is False and cache.misses == 1
    t0 = time.perf_counter()
    b2, hit2 = cache.solve_or_load_rf_brick("rect_waveguide_iris", wg_spec, freqs)
    t_hit = time.perf_counter() - t0
    assert hit2 is True and cache.hits == 1 and t_hit < 0.2
    assert np.array_equal(b1.s21, b2.s21) and np.array_equal(b1.s11, b2.s11)
    casc = redheffer_star_cascade(b1, b2)
    assert float(np.max(np.abs(casc.s21))) <= 1.0 + 1e-5
    assert float(np.min(np.abs(casc.s21))) > 0.95

    # 2. iSAM2 dirty-subtree binary elimination tree (`EliminationTreeSchur3D`, S=8 subdomains)
    n_chain = 640
    K_c, M_c = _build_1d_sparse_cavity_ops(n_chain, 0.08)
    k0_c = 2.0 * np.pi * 5.0e9 / C0_M_PER_S
    A0 = (K_c - (k0_c**2) * (1.0 - 0.02j) * M_c).tocsr()
    B0 = np.zeros((n_chain, 2), dtype=np.complex128)
    B0[0, 0] = 1.0
    B0[-1, 1] = 1.0
    part8 = np.repeat(np.arange(8, dtype=np.int64), n_chain // 8)

    etree = EliminationTreeSchur3D(A0, B0, part8)
    S_init = etree.solve_raw_s()
    S_ref0 = B0.T @ spla.spsolve(A0.tocsc(), B0)
    assert float(np.linalg.norm(S_init - S_ref0)) / float(np.linalg.norm(S_ref0)) <= 1e-12
    full_factored = etree.last_nodes_factored  # all 15 nodes in 8-leaf binary tree

    # Mutate ONLY subdomain 3 (1/8 leaves): re-factors 4/15 nodes, reuses 3 clean subtrees!
    diag_delta = np.zeros(n_chain, dtype=np.complex128)
    diag_delta[part8 == 3] = 50.0 + 10.0j
    A1 = (A0 + sparse.diags(diag_delta, format="csr")).tocsr()
    etree.update_dirty_subdomains([3], A1)
    S_upd = etree.solve_raw_s()
    S_ref1 = B0.T @ spla.spsolve(A1.tocsc(), B0)
    assert float(np.linalg.norm(S_upd - S_ref1)) / float(np.linalg.norm(S_ref1)) <= 1e-12
    assert etree.last_nodes_factored < full_factored
    assert etree.last_nodes_reused >= 3

    # 3. LocalPatchSchur3D iSAM2-style incremental pixel update (`<= 1e-12` vs full `eval_mask`)
    groups = [np.arange(10 + 4 * g, 14 + 4 * g, dtype=np.int64) for g in range(16)]
    lps = LocalPatchSchur3D(
        lambda f: (K_c - ((2.0 * np.pi * f / C0_M_PER_S) ** 2) * (1.0 - 0.02j) * M_c).tocsr(),
        B0,
        groups,
        np.array([4.0e9, 5.0e9, 6.0e9]),
    )
    m0 = np.array([i % 2 == 0 for i in range(16)], dtype=bool)
    m1 = m0.copy()
    m1[3] = True  # add 1 pixel
    m2 = m1.copy()
    m2[4] = False  # remove 1 pixel
    S_inc0 = lps.eval_mask_incremental(m0)
    S_inc1 = lps.eval_mask_incremental(m1)
    S_inc2 = lps.eval_mask_incremental(m2)
    assert lps.full_refactors == 1 and lps.incremental_updates == 2
    for s_inc, mask_i in ((S_inc0, m0), (S_inc1, m1), (S_inc2, m2)):
        err_i = float(np.linalg.norm(s_inc - lps.eval_mask(mask_i))) / float(np.linalg.norm(s_inc))
        assert err_i <= 1e-12

    # 4. Cross-session disk-persistent RadixOperatorTree (JSON + NPZ, zero pickle!)
    rad_dir = tmp_path / "radix_disk"
    tkey = compute_algebraic_topology_key([K_c, M_c], symmetry_tag="none")
    okey = compute_algebraic_operator_key([K_c, M_c], symmetry_tag="none")
    basis_arr = np.arange(12, dtype=np.complex128).reshape(6, 2) + 0.5j
    tree1 = RadixOperatorTree(max_entries=16, persist_dir=rad_dir)
    tree1.put([tkey, okey], {"basis": basis_arr, "rank": 2, "tag": "w3_test"})
    assert tree1.disk_saves >= 1

    # Fresh session hydrates automatically from disk!
    tree2 = RadixOperatorTree(max_entries=16, persist_dir=rad_dir)
    val = tree2.get([tkey, okey])
    assert val is not None
    assert val["rank"] == 2 and val["tag"] == "w3_test"
    assert np.array_equal(val["basis"], basis_arr)
    assert tree2.disk_loads >= 1


def test_harmonic_ale_faer_mkl_and_iterative_morph_session() -> None:
    """HarmonicALEMorpher uses faer/MKL & ParametricMorphSession iterative path matches direct."""
    wg_spec = RectWaveguideIrisSpec(
        a_m=0.02286,
        b_m=0.01016,
        length_m=0.020,
        iris_positions_z_m=(0.010,),
        iris_gap_m=0.011,
        eps_r=1.0,
        tan_delta=0.01,
        nx=4,
        ny=2,
        nz=4,
    )
    mesh, mats, bcs = mesh_rect_waveguide_iris(wg_spec, hilbert_order=False)
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh, mats, bcs, mode_freq_hz=10.0e9, port_freq_range_hz=(9.0e9, 11.0e9)
    )
    rigid = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [10, 11, 12])
    morpher = HarmonicALEMorpher(mesh["vertices"], mesh["tets"], rigid_mask=rigid)

    # Drive interior iris vertices (z == 0.010, not on outer rigid walls) along +z
    verts = mesh["vertices"]
    driven = (~rigid) & (np.abs(verts[:, 2] - 0.010) <= 1e-6)
    assert int(np.sum(driven)) > 0
    v_mode = morpher.add_mode("iris_z", driven, np.array([0.0, 0.0, 1.0]))
    assert v_mode.shape == verts.shape
    assert morpher.last_mode_solver_backend in ("faer_sparse", "mkl_pardiso", "scipy_splu")
    # Calling again with identical bc_mask hits factor cache
    n_cached_before = len(morpher._lap_factor_cache)
    _ = morpher.solve_harmonic_mode(driven, np.array([0.0, 0.0, 0.5]))
    assert len(morpher._lap_factor_cache) == n_cached_before

    freqs = np.array([9.5e9, 10.0e9, 10.5e9])
    thetas = [{"iris_z": 0.0}, {"iris_z": 1.5e-4}, {"iris_z": 3.0e-4}]
    with (
        ParametricMorphSession(sys_em, morpher, solver_mode="direct") as sess_dir,
        ParametricMorphSession(
            sys_em, morpher, solver_mode="iterative", iterative_tol=1e-10
        ) as sess_it,
    ):
        for th in thetas:
            r_dir = sess_dir.evaluate(freqs, th, compute_gradients=True)
            r_it = sess_it.evaluate(freqs, th, compute_gradients=True)
            s_err = float(np.linalg.norm(r_it.s_matrix - r_dir.s_matrix)) / max(
                float(np.linalg.norm(r_dir.s_matrix)), 1e-30
            )
            g_err = float(
                np.linalg.norm(r_it.dS_dtheta["iris_z"] - r_dir.dS_dtheta["iris_z"])
            ) / max(float(np.linalg.norm(r_dir.dS_dtheta["iris_z"])), 1e-30)
            assert s_err <= 1e-8, f"Iterative vs direct S diff={s_err:.3e}"
            assert g_err <= 1e-7, f"Iterative vs direct adjoint diff={g_err:.3e}"
        acc_it = sess_it._accounting.to_dict()
        assert acc_it["solver_mode"] == "iterative"
        assert acc_it["n_iterative_solves"] == 6  # 2 subsequent geom steps * 3 freqs
        assert acc_it["total_iterative_iters"] > 0
        # Iterative mode needed ONLY 3 anchor factorizations (vs 9 in direct mode!)
        assert sess_it._total_factorizations == 3 and sess_dir._total_factorizations == 9
    morpher.close()


def test_adaptive_solver_hints_and_refine_windows_contract_seam() -> None:
    """Verify adaptive rfauto-contract 0.9.5 solver_hints & refine_windows_hz seam."""
    from rfauto_helm.config import SolverConfig
    from rfauto_helm.solver.contract_mask import (
        apply_solver_hints,
        compute_band_tau_abs,
        load_contract_mask,
        load_solver_hints,
    )

    freqs = np.linspace(8.2e9, 12.4e9, 22, dtype=np.float64)

    # 1. Adaptive solver_hints payload with priority_anchor_freqs_hz, refinement_bands_hz,
    #    and suggested_tol_rel (plus overlapping seed_anchors_hz for deduplication check)
    raw_hints = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "seed_anchors_hz": [9.0e9],
        "priority_anchor_freqs_hz": [9.0e9, 10.2e9, 11.4e9],
        "refinement_bands_hz": [[9.8e9, 10.6e9]],
        "suggested_tol_rel": 2.5e-4,
    }
    loaded_hints = load_solver_hints(raw_hints)
    assert loaded_hints["seed_anchors_hz"] == [9.0e9, 10.2e9, 11.4e9]
    assert loaded_hints["refinement_bands_hz"] == [[9.8e9, 10.6e9]]
    assert loaded_hints["suggested_tol_rel"] == pytest.approx(2.5e-4)

    base_cfg = SolverConfig()
    assert base_cfg.gate.tau_abs == pytest.approx(1e-3)
    seed_ids, new_cfg, meta = apply_solver_hints(raw_hints, freqs, base_cfg)
    assert seed_ids is not None and len(seed_ids) == 3
    assert new_cfg.gate.tau_abs == pytest.approx(2.5e-4)
    assert base_cfg.gate.tau_abs == pytest.approx(1e-3)  # caller config not mutated
    assert meta["suggested_tol_rel"] == pytest.approx(2.5e-4)
    assert meta["refinement_bands_hz"] == [[9.8e9, 10.6e9]]

    # Looser suggested_tol_rel never relaxes gate.tau_abs
    _, looser_cfg, _ = apply_solver_hints(
        {"priority_anchor_freqs_hz": [10.0e9], "suggested_tol_rel": 5e-3},
        freqs,
        base_cfg,
    )
    assert looser_cfg.gate.tau_abs == pytest.approx(1e-3)

    # 2. Adaptive contract_mask with refine_windows_hz ([f_lo, f_hi, weight])
    raw_mask = {
        "schema_version": "1.0",
        "bands": [],
        "refine_windows_hz": [[9.6e9, 10.4e9, 4.0]],
    }
    loaded_mask = load_contract_mask(raw_mask)
    assert loaded_mask["refine_windows_hz"] == [[9.6e9, 10.4e9, 4.0]]
    tau = compute_band_tau_abs(freqs, loaded_mask, default_tau_abs=1e-3)
    in_win = (freqs >= 9.6e9) & (freqs <= 10.4e9)
    assert bool(np.any(in_win))
    assert np.allclose(tau[in_win], 1e-3 / 5.0)
    assert np.allclose(tau[~in_win], 1e-3)

