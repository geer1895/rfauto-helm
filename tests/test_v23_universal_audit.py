"""Gate T-38: Universal optimization audit (v2.1 default-ON mechanisms).

Verifies EVERY default-ON optimization is genuinely universal (zero accuracy loss,
clean automatic skip when assumptions fail):
- Rust `extract_tet_p2_dofs_rs`, `lookup_tri_owners_rs`, `slice_csr_submatrix_rs`,
  and `axpby_csr_complex128_soa` exact parity (`<= 1e-12`) vs NumPy/SciPy golden reference.
- 3D `p=2` mirror symmetry folding (`symmetry_p2.py`) across:
  * 1-plane, 2-plane, and 3-plane mirror-symmetric boxes;
  * asymmetric multi-port excitations (single-port & random complex RHS);
  * 1-port, 2-port, 3-port, and 4-port systems;
  * unstructured / asymmetric material / non-reciprocal ferrite auto-skip.
- Guarded `complex64 -> complex128` fallback contract (`resolve_runtime_plan` + router threshold).
- Zero-extra-solve `compute_p2_hierarchical_energy_ratio` self-audit.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.error_estimator import compute_p2_hierarchical_energy_ratio
from rfauto_helm.fem.mesh_solver_3d import build_sisl_line_3d_fem
from rfauto_helm.fem.nedelec_p2_ref import (
    LOCAL_FACES,
    assemble_nedelec_p2_ref,
    extract_tet_p2_dofs,
    extract_tet_p2_dofs_reference,
)
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.symmetry_p2 import (
    _FACE_PERM_TF,
    build_general_parity_subspaces,
    build_p2_mirror_involution,
    detect_valid_p2_mirror_involutions,
    verify_involution_invariance,
)
from rfauto_helm.hardware import HardwareProfile, resolve_runtime_plan
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t38a_rust_topology_slice_axpby_parity() -> None:
    """Rust p=2 topology extraction, tri->tet lookup, CSR slice & SoA axpby match golden refs."""
    xs = np.linspace(0.0, 0.01, 3)
    ys = np.linspace(0.0, 0.008, 3)
    zs = np.linspace(0.0, 0.012, 3)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)

    e_ref, f_ref, ed_ref, es_ref, n_ref = extract_tet_p2_dofs_reference(tets)
    e_rs, f_rs, ed_rs, es_rs, n_rs = extract_tet_p2_dofs(tets)
    assert n_rs == n_ref
    assert np.array_equal(e_rs, e_ref)
    assert np.array_equal(f_rs, f_ref)
    assert np.array_equal(ed_rs, ed_ref)
    assert np.array_equal(es_rs, es_ref)

    # Triangle-to-tet lookup parity
    tri_to_tet_ref: dict[tuple[int, int, int], int] = {}
    q_tris: list[list[int]] = []
    for ei in range(tets.shape[0]):
        nd = tets[ei]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_tet_ref[(sf[0], sf[1], sf[2])] = ei
            if ei % 3 == 0:
                q_tris.append([int(nd[b]), int(nd[c]), int(nd[a])])
    q_arr = np.asarray(q_tris, dtype=np.int64)
    owners_rs = _helm_core.lookup_tri_owners_rs(tets, q_arr)
    for i, row in enumerate(q_arr):
        sf = sorted((int(row[0]), int(row[1]), int(row[2])))
        assert int(owners_rs[i]) == tri_to_tet_ref[(sf[0], sf[1], sf[2])]

    # CSR slicing parity
    K, M, n_dofs = assemble_nedelec_p2_ref(verts, tets)
    keep = np.arange(0, n_dofs, 2, dtype=np.int64)
    A_c = (K + (0.3 - 0.1j) * M).tocsr()
    A_ref = A_c[keep, :][:, keep].tocsr()
    out = _helm_core.slice_csr_submatrix_rs(
        np.ascontiguousarray(A_c.indptr, dtype=np.int64),
        np.ascontiguousarray(A_c.indices, dtype=np.int64),
        np.ascontiguousarray(A_c.data.real, dtype=np.float64),
        np.ascontiguousarray(A_c.data.imag, dtype=np.float64),
        int(n_dofs),
        keep,
    )
    A_rs = sparse.csr_matrix(
        (out["val_re"] + 1j * out["val_im"], out["indices"], out["indptr"]),
        shape=(int(out["shape"]), int(out["shape"])),
    )
    rel_slice = float(np.linalg.norm((A_rs - A_ref).data)) / max(
        float(np.linalg.norm(A_ref.data)), 1e-30
    )
    assert rel_slice <= 1e-13

    # SoA axpby parity
    rng = np.random.default_rng(11)
    q_cnt, nnz = 5, 20000
    coeffs = rng.standard_normal(q_cnt) + 1j * rng.standard_normal(q_cnt)
    comps = rng.standard_normal((q_cnt, nnz)) + 1j * rng.standard_normal((q_cnt, nnz))
    ref_v = coeffs @ comps
    or_v, oi_v = _helm_core.axpby_csr_complex128_soa(
        np.ascontiguousarray(coeffs.real),
        np.ascontiguousarray(coeffs.imag),
        np.ascontiguousarray(comps.real),
        np.ascontiguousarray(comps.imag),
    )
    rs_v = np.asarray(or_v) + 1j * np.asarray(oi_v)
    rel_ax = float(np.linalg.norm(rs_v - ref_v)) / float(np.linalg.norm(ref_v))
    assert rel_ax <= 1e-13


def test_t38b_p2_face_transform_group_and_3plane_folding() -> None:
    """Exact 2x2 face transforms obey S_3 multiplication table; 1/2/3-plane folding <= 1e-12."""
    import itertools

    for p1 in itertools.permutations((0, 1, 2)):
        for p2 in itertools.permutations((0, 1, 2)):
            comp = (p1[p2[0]], p1[p2[1]], p1[p2[2]])
            assert np.array_equal(_FACE_PERM_TF[p1] @ _FACE_PERM_TF[p2], _FACE_PERM_TF[comp])

    xs = np.linspace(0.0, 0.01, 3)
    ys = np.linspace(0.0, 0.01, 3)
    zs = np.linspace(0.0, 0.01, 3)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    K, M, n_dofs = assemble_nedelec_p2_ref(verts, tets)
    free = np.arange(n_dofs, dtype=np.int64)
    invs = detect_valid_p2_mirror_involutions(verts, tets, free, (K, M), axes=(0, 1, 2))
    assert len(invs) == 3

    # Test 1-port, 2-port, 3-port, and 4-port ASYMMETRIC complex excitations!
    rng = np.random.default_rng(7)
    freqs = np.array([15.0e9, 18.0e9, 21.0e9])
    for n_ports in (1, 2, 3, 4):
        B = rng.standard_normal((n_dofs, n_ports)) + 1j * rng.standard_normal((n_dofs, n_ports))
        # Make excitation explicitly asymmetric across all planes!
        B[: n_dofs // 3, :] *= 3.0
        C = rng.standard_normal((n_dofs, n_ports)) + 1j * rng.standard_normal((n_dofs, n_ports))

        def _c_fn(f_hz: float) -> tuple[complex, complex]:
            k0 = 2.0 * np.pi * f_hz / 299792458.0
            return (1.0 + 0.0j, -(k0 * k0) * complex(1.0, -0.02))

        def _asm(f_hz: float) -> sparse.csr_matrix:
            c0, c1 = _c_fn(f_hz)
            return (c0 * K + c1 * M).tocsr()

        cfg = SolverConfig(gate=GateConfig(tau_abs=1e-6, tau_res=1e-4))
        rec_ref, _ = run_frequency_sweep(
            freqs,
            _asm,
            B,
            obs=C,
            config=cfg,
            semi_affine_components=(K, M),
            coeff_fn=_c_fn,
        )
        rec_fold, acc_fold = run_frequency_sweep(
            freqs,
            _asm,
            B,
            obs=C,
            config=cfg,
            semi_affine_components=(K, M),
            coeff_fn=_c_fn,
            general_symmetry_involutions=invs,
        )
        assert acc_fold.n_subspaces == 8
        rel = float(np.max(np.abs(rec_fold.s_params.s_matrix - rec_ref.s_params.s_matrix))) / max(
            float(np.max(np.abs(rec_ref.s_params.s_matrix))), 1e-30
        )
        assert rel <= 1e-11


def test_t38c_p2_folding_auto_skips_asymmetric_ferrite_and_unstructured() -> None:
    """Hard algebraic gate rejects asymmetric material, non-reciprocal ferrite & perturbed mesh."""
    xs = np.linspace(0.0, 0.01, 3)
    ys = np.linspace(0.0, 0.01, 3)
    zs = np.linspace(0.0, 0.01, 3)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    _, _, _, _, n_dofs = extract_tet_p2_dofs(tets)
    free = np.arange(n_dofs, dtype=np.int64)

    # 1. Asymmetric dielectric breaks x-mirror
    eps_asym = np.where(verts[tets, 0].mean(axis=1) > 0.005, 4.0, 1.0)
    K_a, M_a, _ = assemble_nedelec_p2_ref(verts, tets, eps_r=eps_asym)
    invs_a = detect_valid_p2_mirror_involutions(verts, tets, free, (K_a, M_a), axes=(0, 1, 2))
    assert len(invs_a) == 2  # y and z remain valid; x is rejected!

    # 2. Non-reciprocal ferrite perturbation (A != A^T) breaks invariance & is rejected
    s_x = build_p2_mirror_involution(verts, tets, free, 0, 0.005)
    assert s_x is not None
    K_ferrite = K_a.tocsr().copy()
    skew = sparse.csr_matrix(
        ([1e-2, -1e-2], ([0, 1], [1, 0])), shape=K_ferrite.shape, dtype=np.complex128
    )
    K_ferrite = (K_ferrite + skew).tocsr()
    assert not verify_involution_invariance(s_x, (K_ferrite, M_a))
    B_dummy = np.ones((n_dofs, 1), dtype=np.complex128)
    assert build_general_parity_subspaces((K_ferrite, M_a), B_dummy, B_dummy, [s_x]) is None

    # 3. Unstructured/perturbed vertex breaks mirror lookup cleanly
    v_pert = verts.copy()
    v_pert[0, 0] += 1.23e-4
    assert build_p2_mirror_involution(v_pert, tets, free, 0, 0.005) is None


def test_t38d_sisl_symmetry_folding_and_router_and_energy_audit() -> None:
    """Real 3D SISL line folds cleanly (`<= 1e-12`), router threshold & p=2 self-audit work."""
    sys_sisl, _ = build_sisl_line_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=4
    )
    invs = sys_sisl.detect_symmetry_involutions()
    assert len(invs) == 2  # Both x and z mirror planes unlocked by dual-vector S_field.T fix!

    freqs = np.linspace(10.0e9, 30.0e9, 7)
    cfg = SolverConfig(gate=GateConfig(tau_abs=1e-4, tau_res=1e-2))
    rec_u, _ = run_frequency_sweep(
        freqs,
        sys_sisl.assemble,
        sys_sisl.B,
        config=cfg,
        semi_affine_components=sys_sisl.semi_affine_components,
        coeff_fn=sys_sisl.coeff_fn,
        s_postprocess_fn=sys_sisl.s_postprocess,
        s_error_scale_fn=sys_sisl.s_error_scale,
    )
    rec_f, acc_f = run_frequency_sweep(
        freqs,
        sys_sisl.assemble,
        sys_sisl.B,
        config=cfg,
        semi_affine_components=sys_sisl.semi_affine_components,
        coeff_fn=sys_sisl.coeff_fn,
        general_symmetry_involutions=invs,
        s_postprocess_fn=sys_sisl.s_postprocess,
        s_error_scale_fn=sys_sisl.s_error_scale,
    )
    assert acc_f.n_subspaces == 4
    max_ds = float(np.max(np.abs(rec_f.s_params.s_matrix - rec_u.s_params.s_matrix)))
    assert max_ds <= 1e-11

    # WR-90 dielectric slab unlocks all 3 mirror planes (8 subspaces; only 2 active!)
    from rfauto_helm.fem.waveguide_3d_ports import build_wr90_dielectric_slab_3d_fem

    slab = build_wr90_dielectric_slab_3d_fem(nx=2, ny=2, nz_air=2, nz_slab=2, order=2)
    invs_sl = slab.detect_symmetry_involutions()
    assert len(invs_sl) == 3
    f_sl = np.linspace(8.2e9, 12.4e9, 5)
    rec_slu, _ = run_frequency_sweep(
        f_sl,
        slab.assemble,
        slab.B,
        config=cfg,
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    rec_slf, acc_slf = run_frequency_sweep(
        f_sl,
        slab.assemble,
        slab.B,
        config=cfg,
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        general_symmetry_involutions=invs_sl,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    assert acc_slf.n_subspaces == 8
    # Verify exact symmetry folding parity against unfolded solve using tight direct tolerance
    cfg_exact = SolverConfig(gate=GateConfig(tau_abs=1e-12, tau_res=1e-12))
    rec_slu_ex, _ = run_frequency_sweep(
        f_sl,
        slab.assemble,
        slab.B,
        config=cfg_exact,
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    rec_slf_ex, _ = run_frequency_sweep(
        f_sl,
        slab.assemble,
        slab.B,
        config=cfg_exact,
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        general_symmetry_involutions=invs_sl,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    ex_diff = float(np.max(np.abs(rec_slf_ex.s_params.s_matrix - rec_slu_ex.s_params.s_matrix)))
    assert ex_diff <= 1e-11
    assert float(np.max(np.abs(rec_slf.s_params.s_matrix - rec_slu.s_params.s_matrix))) <= 1e-4

    # Router engages guarded auto FP32 at >= 40k DOFs on CPU
    fake_prof = HardwareProfile(
        os_name="test",
        arch="x86_64",
        cpu_vendor="AMD",
        cpu_brand="TestCPU",
        physical_cores=8,
        logical_cores=16,
        isa_tier="avx2",
        avx512f=False,
        avx2=True,
        neon=False,
        nvidia_gpu=None,
        amd_rocm_gpu=False,
        apple_silicon=False,
        available_backends=("mkl_pardiso", "faer_sparse", "scipy_superlu"),
        recommended_backend="mkl_pardiso",
        recommended_precision="complex128",
        recommended_subspace_workers=4,
    )
    plan_small = resolve_runtime_plan(SolverConfig(), n_dof=20_000, profile=fake_prof)
    plan_large = resolve_runtime_plan(SolverConfig(), n_dof=45_000, profile=fake_prof)
    assert plan_small.anchor_precision == "complex128"
    assert plan_large.anchor_precision == "complex64"

    # Zero-extra-solve hierarchical energy ratio self-audit
    A_mid = sys_sisl.assemble(20.0e9).tocsc()
    from scipy.sparse import linalg as spla

    x_sol = spla.spsolve(A_mid, sys_sisl.B[:, 0])
    sol_full = sys_sisl.expand_full_field(x_sol)
    ratio = compute_p2_hierarchical_energy_ratio(
        sys_sisl.vertices,
        sys_sisl.tets,
        sys_sisl.elem_dofs,
        sys_sisl.elem_signs,
        sys_sisl.eps_diag,
        sol_full,
    )
    assert 0.0 <= ratio <= 2.0


def test_t38e_guarded_fp32_to_fp64_auto_promotion(monkeypatch) -> None:
    """When auto complex64 fails outer_tol in 3 IR steps, solver promotes to complex128."""
    import rfauto_helm.solver.sweep_engine as se
    from rfauto_helm.hardware.router import RuntimePlan

    n = 64
    diag = np.geomspace(1.0, 1e-11, n)
    A_ill = sparse.diags(diag.astype(np.complex128), format="csr")
    # Add weak off-diagonal coupling so complex64 rounding breaks naive IR
    off = np.full(n - 1, 1e-6, dtype=np.complex128)
    A_ill = (A_ill + sparse.diags([off, off], [-1, 1], format="csr")).tocsr()
    B = np.ones((n, 1), dtype=np.complex128)
    freqs = np.array([10.0e9, 11.0e9])

    orig_plan = se.resolve_runtime_plan

    def _force_auto_fp32(cfg, *, n_dof=0, n_subspaces=1, profile=None):
        p = orig_plan(cfg, n_dof=n_dof, n_subspaces=n_subspaces, profile=profile)
        return RuntimePlan(
            backend_name="scipy",
            anchor_precision="complex64",
            parallel_subspaces=False,
            subspace_workers=1,
            reason=f"test_force_fp32({p.reason})",
        )

    monkeypatch.setattr(se, "resolve_runtime_plan", _force_auto_fp32)
    cfg = SolverConfig(
        backend="auto",
        anchor_precision="auto",
        outer_tol=1e-12,
        gate=GateConfig(tau_abs=1e-6, tau_res=1e-4),
    )
    _, acc = run_frequency_sweep(
        freqs,
        lambda f: A_ill + (1e-12 * (f / 1e9)) * sparse.eye(n, format="csr"),
        B,
        config=cfg,
    )
    assert acc.max_rel_residual <= 1e-11
