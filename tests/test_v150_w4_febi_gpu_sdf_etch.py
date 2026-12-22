"""Wave W4 (`rfauto-helm 1.5.0`, Contract `C-150-1`) comprehensive verification suite.

Validates all four W4 technical pillars with zero external GPU/Gmsh/GPL dependencies:
1. Full-vector tangential RWG/Nedelec EFIE/CFIE (Wilton 1984 / Duffy singular quadrature) +
   Rust `rayon` octree ACA/H2-Matrix (`<= 1e-12` vs FP64 golden reference, exact complex
   symmetry `L^T=L, K^T=K`) formally coupled into `mesh_solver_3d.py` (`bc_kind="febi"`),
   verifying `>= 50%` patch antenna air-box & total DOF reduction with converging S11, strict
   passivity (`max|S11| <= 1 + 1e-5`), and broadside 7-pt Dunavant Huygens directivity.
2. Production GPU closure with CPU-safe CI contracts:
   - `CuDSSBackend` real `nvmath.sparse.advanced.DirectSolver` option passthrough (honoring
     Blacklist #3 while allowing lossless CRT `ozaki2_fp64_emulation`) + `CuDSSSymbolicPool`;
   - `ROCmBackend` GPU CSR topology & factor handle caching (zero redundant uploads);
   - `WarpP2AssemblySession` / `assemble_nedelec_p2_tet_warp` `p=2` Kirby-Logg STRICT SoA GPU
     kernel + CUDA Graph with transparent CPU fallback matching FP64 golden ref `<= 1e-12`.
3. Differentiable SDF/CSG 3D implicit geometry primitives (`fem/sdf_csg.py`) + curvature-adapted
   conforming tetrahedral meshing (`mesh_sdf_csg_domain`, `n_inverted == 0`).
4. Photonics erosion-dilation (`+/- 15 um`) etch-robust topology optimization (`diff_pixel_schur`)
   with KS smooth minimax, exact non-conjugate adjoint (`< 1e-6` vs centered FD), and CBF MFS/DRC
   guard passing microstrip filter contract masks across all three corners (`-15/0/+15 um`).
"""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.backends.cudss_backend import CuDSSBackend, CuDSSSymbolicPool
from rfauto_helm.backends.rocm_backend import ROCmBackend
from rfauto_helm.fem.mesh_gold_ref import design_rect_patch_cavity
from rfauto_helm.fem.mesh_solver_3d import build_sisl_pixel_patch_3d_fem
from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import (
    audit_tet_mesh_quality,
    build_rf_system_from_spec,
    mesh_sdf_csg_domain,
)
from rfauto_helm.fem.sdf_csg import (
    SDFBox,
    SDFCylinder,
    SDFDielectricLens,
    SDFHornFlare,
    SDFSphere,
    SDFTuningScrew,
    SDFWaveguideTwist,
    chamfer,
    fillet,
    project_points_to_sdf,
    smooth_intersect,
    smooth_subtract,
    smooth_union,
)
from rfauto_helm.fem.warp_assembler import (
    WarpP2AssemblySession,
    assemble_nedelec_p2_kirby_logg_cpu_ref,
    assemble_nedelec_p2_tet_warp,
    compute_p2_kirby_logg_reference_tensors,
)
from rfauto_helm.radiation.febi_aca import (
    RWGFEBIACAOperator,
    assemble_rwg_efie_mfie_gold_ref,
    extract_rwg_topology,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    evaluate_huygens_farfield,
    extract_huygens_currents_p2,
)
from rfauto_helm.solver.diff_pixel_schur import (
    DifferentiablePixelSchur,
    build_cone_filter_weights,
    calibrate_etch_thresholds,
    enforce_cbf_mfs_binary_projection,
    evaluate_mfs_drc_guard,
)

pytestmark = pytest.mark.rust_ext


def _make_closed_box_surface(
    nx: int, ny: int, nz: int, lx: float, ly: float, lz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight triangulated surface of a 3D box `[0, lx] x [0, ly] x [0, lz]`."""
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=False)
    from collections import defaultdict

    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES

    fmap: dict[tuple[int, int, int], list[list[int]]] = defaultdict(list)
    for row in tets:
        for a, b, c in LOCAL_FACES:
            tri = [int(row[a]), int(row[b]), int(row[c])]
            sk = sorted(tri)
            fmap[(sk[0], sk[1], sk[2])].append(tri)
    btris = np.asarray([fl[0] for fl in fmap.values() if len(fl) == 1], dtype=np.int64)
    return verts, btris


def test_w4_rwg_efie_mfie_rust_vs_gold_and_aca_h2_compression() -> None:
    """Rust RWG Wilton/Duffy EFIE/MFIE matches FP64 gold <= 1e-12 & compresses via octree ACA/H2."""
    verts, btris = _make_closed_box_surface(1, 1, 1, 0.010, 0.010, 0.010)
    topo = extract_rwg_topology(verts, btris)
    assert topo.is_closed
    assert topo.n_edges == 18

    k0 = 2.0 * np.pi * 10.0e9 / 299_792_458.0
    L_gold, K_gold = assemble_rwg_efie_mfie_gold_ref(topo, k0, compute_k=True)
    idx = np.arange(topo.n_edges, dtype=np.int64)
    rs_blk = _helm_core.assemble_rwg_efie_mfie_block_rs(
        topo.vertices,
        topo.tris,
        topo.edge_tri_pos,
        topo.edge_tri_neg,
        topo.edge_free_pos,
        topo.edge_free_neg,
        topo.edge_lengths,
        topo.edge_centers,
        idx,
        idx,
        k0,
        1.5,
        True,
    )
    L_rs = rs_blk["l_re"] + 1j * rs_blk["l_im"]
    K_rs = rs_blk["k_re"] + 1j * rs_blk["k_im"]

    err_l = float(np.linalg.norm(L_rs - L_gold) / np.linalg.norm(L_gold))
    err_k = float(np.linalg.norm(K_rs - K_gold) / np.linalg.norm(K_gold))
    sym_l = float(np.linalg.norm(L_rs - L_rs.T) / np.linalg.norm(L_rs))
    sym_k = float(np.linalg.norm(K_rs - K_rs.T) / np.linalg.norm(K_rs))
    assert err_l <= 1e-12, f"Rust EFIE L vs gold error {err_l:.3e}"
    assert err_k <= 1e-12, f"Rust MFIE K vs gold error {err_k:.3e}"
    assert sym_l <= 1e-13 and sym_k <= 1e-13

    # EFIE passivity: Re(x^H L x) > 0 for arbitrary non-zero surface current x
    rng = np.random.default_rng(123)
    x_probe = rng.standard_normal(topo.n_edges) + 1j * rng.standard_normal(topo.n_edges)
    p_rad = float(np.real(np.sum(np.conj(x_probe) * (L_rs @ x_probe))))
    assert p_rad > 0.0

    # Larger surface (12x4x4 box -> 672 RWG edges) for Rust rayon octree ACA/H2 compression test
    v_big, t_big = _make_closed_box_surface(12, 4, 4, 0.080, 0.020, 0.020)
    topo_big = extract_rwg_topology(v_big, t_big)
    assert topo_big.is_closed and topo_big.n_edges >= 600
    op = RWGFEBIACAOperator(
        topo_big, k0, tol=1e-4, eta=1.0, leaf_size=32, build_k=True, enable_h2=True
    )
    assert op.backend == "rust_rayon_aca_h2"
    stats = op.compression_stats()
    assert stats["n_low_rank_blocks"] > 0
    assert stats["compression_ratio"] > 1.8

    # Verify matvec_L == to_dense_L @ x and exact symmetry of Jin-Sheng FE-BI admittance Y_11
    x_big = rng.standard_normal(topo_big.n_edges) + 1j * rng.standard_normal(topo_big.n_edges)
    y_mv = op.matvec_L(x_big)
    L_big = op.to_dense_L()
    assert float(np.linalg.norm(y_mv - (L_big @ x_big)) / np.linalg.norm(y_mv)) <= 1e-12
    assert float(np.linalg.norm(L_big - L_big.T) / np.linalg.norm(L_big)) <= 1e-12

    # Spot-check ACA approximation error vs exact Rust dense evaluation on 8 rows
    sample_rows = np.linspace(0, topo_big.n_edges - 1, 8, dtype=np.int64)
    all_cols = np.arange(topo_big.n_edges, dtype=np.int64)
    ex_blk = _helm_core.assemble_rwg_efie_mfie_block_rs(
        topo_big.vertices,
        topo_big.tris,
        topo_big.edge_tri_pos,
        topo_big.edge_tri_neg,
        topo_big.edge_free_pos,
        topo_big.edge_free_neg,
        topo_big.edge_lengths,
        topo_big.edge_centers,
        sample_rows,
        all_cols,
        k0,
        1.5,
        False,
    )
    L_ex_rows = ex_blk["l_re"] + 1j * ex_blk["l_im"]
    aca_err = float(
        np.linalg.norm(L_big[sample_rows, :] - L_ex_rows) / np.linalg.norm(L_ex_rows)
    )
    assert aca_err <= 2e-4, f"ACA relative row error too large: {aca_err:.3e}"

    # Verify CFIE action and Jin-Sheng symmetric admittance on the small closed box
    op_sm = RWGFEBIACAOperator(topo, k0, tol=1e-6, build_k=True)
    y_cfie = op_sm.matvec_cfie(x_probe, alpha=0.5)
    assert np.all(np.isfinite(y_cfie)) and float(np.linalg.norm(y_cfie)) > 0.0
    Y_febi = op_sm.assemble_symmetric_febi_admittance()
    assert float(np.linalg.norm(Y_febi - Y_febi.T) / np.linalg.norm(Y_febi)) <= 1e-13


def test_w4_patch_antenna_febi_dof_reduction_and_farfield() -> None:
    """Compact FE-BI 10 GHz patch antenna cuts air-box & total DOFs >= 50% with passive S11 & D0."""
    des = design_rect_patch_cavity(10.0e9, eps_r=3.48, sub_height_m=0.000762, z_target_ohm=50.0)
    inset_m = 0.28 * des.patch_length_m

    spec_abc = RectPatchAntennaSpec(
        patch_length_m=des.patch_length_m,
        patch_width_m=des.patch_width_m,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0040,
        air_margin_xy_m=0.0080,
        air_top_m=0.0095,
        air_bot_m=0.0040,
        feed_inset_from_edge_m=inset_m,
        feed_width_m=0.0008,
        enclosure_kind="abc",
        n_patch_x=4,
        n_patch_y=4,
        n_sub_z=1,
        n_air_xy=2,
        n_air_top=3,
        n_air_bot=1,
    )
    spec_febi = RectPatchAntennaSpec(
        patch_length_m=des.patch_length_m,
        patch_width_m=des.patch_width_m,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0020,
        air_margin_xy_m=0.0020,
        air_top_m=0.0025,
        air_bot_m=0.0015,
        feed_inset_from_edge_m=inset_m,
        feed_width_m=0.0008,
        enclosure_kind="febi",
        n_patch_x=4,
        n_patch_y=4,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=1,
        n_air_bot=1,
    )

    sys_abc, mesh_abc = build_rf_system_from_spec(spec_abc, mode_freq_hz=10.0e9)
    sys_febi, mesh_febi = build_rf_system_from_spec(spec_febi, mode_freq_hz=10.0e9)
    assert sys_febi.has_febi

    air_abc = int(np.sum(mesh_abc["tet_tags"] == 1))
    air_febi = int(np.sum(mesh_febi["tet_tags"] == 1))
    air_cut_pct = 100.0 * (1.0 - air_febi / air_abc)
    dof_cut_pct = 100.0 * (1.0 - sys_febi.n_free_dofs / sys_abc.n_free_dofs)
    assert air_cut_pct >= 50.0, f"Expected air-box reduction >= 50%, got {air_cut_pct:.1f}%"
    assert dof_cut_pct >= 50.0, f"Expected total DOF reduction >= 50%, got {dof_cut_pct:.1f}%"

    # Compare full-wave FE-BI vs large-box ABC at patch resonance (9.4 GHz)
    f_res = 9.4e9
    _, s_abc, _ = sys_abc.solve_febi_at_freq(f_res)
    x_febi, s_febi, info_febi = sys_febi.solve_febi_at_freq(f_res, tol=1e-7)
    assert info_febi["febi"] is True
    assert info_febi["max_rel_res"] < 1e-6

    s11_abc = complex(s_abc[0, 0])
    s11_febi = complex(s_febi[0, 0])
    assert abs(s11_febi) <= 1.0 + 1e-5, f"FE-BI passivity violation: |S11|={abs(s11_febi):.6f}"
    db_abc = 20.0 * np.log10(max(abs(s11_abc), 1e-15))
    db_febi = 20.0 * np.log10(max(abs(s11_febi), 1e-15))
    assert db_abc < -15.0 and db_febi < -15.0

    # Verify broadside 7-pt Dunavant Huygens far-field on the compact FE-BI box!
    sol_full = sys_febi.expand_full_field(x_febi[:, 0])
    pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
        sys_febi.vertices,
        sys_febi.tets,
        sys_febi.elem_dofs,
        sys_febi.elem_signs,
        sys_febi.inv_mu_diag,
        sol_full,
        mesh_febi["huygens_tris"],
        f_res,
        quadrature_order=7,
        outward_center=mesh_febi["huygens_box_center"],
    )
    th_cut = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 91, dtype=np.float64)
    ff_e = evaluate_huygens_farfield(
        pos, nrm, wts, e_t, h_t, f_res, np.abs(th_cut), np.where(th_cut >= 0.0, 0.0, np.pi)
    )
    peak_deg = float(np.degrees(th_cut[int(np.argmax(ff_e.directivity_dbi))]))
    assert abs(peak_deg) <= 10.0, f"FE-BI broadside peak tilted to {peak_deg:.1f} deg"
    assert 4.0 <= ff_e.max_directivity_dbi <= 10.5
    assert ff_e.radiated_power_w > 0.0


def test_w4_gpu_closure_cudss_rocm_and_warp_p2_cpu_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cuDSS option passthrough + SymbolicPool, ROCm CSR reuse, and Warp p=2 CPU fallback."""
    # 1. CuDSSBackend real nvmath option passthrough + CuDSSSymbolicPool + Blacklist #3
    captured_calls: list[dict[str, Any]] = []
    freed_count = [0]

    class _FakeDirectSolver:
        def __init__(self, A: sparse.spmatrix, options: dict[str, Any] | None = None) -> None:
            self._A = A.tocsc()
            self._lu = spla.splu(self._A)
            self.options = dict(options or {})
            captured_calls.append(dict(self.options))

        def plan(self) -> None:
            pass

        def factorize(self) -> None:
            self._lu = spla.splu(self._A)

        def reset_operands(self, *, a: sparse.spmatrix) -> None:
            self._A = a.tocsc()

        def solve(self, rhs: np.ndarray, transpose: bool = False) -> np.ndarray:
            arr = np.asarray(rhs, dtype=np.complex128)
            trans = "T" if transpose else "N"
            if arr.ndim == 1:
                return np.asarray(self._lu.solve(arr, trans=trans), dtype=np.complex128)
            out = np.empty_like(arr, order="F")
            for c in range(arr.shape[1]):
                out[:, c] = self._lu.solve(arr[:, c], trans=trans)
            return out

        def free(self) -> None:
            freed_count[0] += 1

    fake_adv = types.ModuleType("nvmath.sparse.advanced")
    fake_adv.DirectSolver = _FakeDirectSolver  # type: ignore[attr-defined]
    fake_sp = types.ModuleType("nvmath.sparse")
    fake_sp.advanced = fake_adv  # type: ignore[attr-defined]
    fake_nv = types.ModuleType("nvmath")
    fake_nv.sparse = fake_sp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nvmath", fake_nv)
    monkeypatch.setitem(sys.modules, "nvmath.sparse", fake_sp)
    monkeypatch.setitem(sys.modules, "nvmath.sparse.advanced", fake_adv)

    n = 16
    A1 = sparse.diags([4.0 + 0.5j] * n, 0, format="csr") + sparse.diags(
        [-1.0 + 0.1j] * (n - 1), 1, format="csr"
    ) + sparse.diags([-1.0 + 0.1j] * (n - 1), -1, format="csr")
    A2 = 1.25 * A1  # Identical sparsity pattern -> must hit CuDSSSymbolicPool!
    A3 = sparse.diags([5.0 + 0.2j] * n, 0, format="csr")  # Distinct pattern -> evicts LRU!

    with CuDSSSymbolicPool(max_entries=1) as pool:
        bk = CuDSSBackend(
            ozaki2_fp64_emulation="force_on",
            hybrid_memory=False,
            batched=False,
            symbolic_pool=pool,
        )
        bk.factorize(A1, is_complex_symmetric=True, precision="complex128")
        assert bk.last_symbolic_cache_hit is False
        assert bk.applied_options["sparse_system_type"] == "SYMMETRIC"
        assert bk.applied_options["ozaki2_fp64_emulation"] is True
        assert bk.applied_options["cublas_emulation_mode"] == "ozaki2_crt_fp64"
        assert bk.applied_options["precision"] == "complex128"
        assert captured_calls[-1]["ozaki2_fp64_emulation"] is True

        # Same sparsity pattern hits symbolic pool (zero new DirectSolver construction!)
        bk.factorize(A2, is_complex_symmetric=True, precision="complex128")
        assert bk.last_symbolic_cache_hit is True
        assert pool.symbolic_hits == 1
        assert len(captured_calls) == 1

        B_f = np.asfortranarray(np.ones((n, 2), dtype=np.complex128))
        X_f = bk.solve(B_f)
        assert X_f.flags.f_contiguous
        assert float(np.linalg.norm(A2 @ X_f - B_f) / np.linalg.norm(B_f)) <= 1e-12

        # C-order multi-RHS rejected (Iron Rule 4!)
        with pytest.raises(ValueError, match="Fortran|column-major|F-order"):
            bk.solve(np.ascontiguousarray(B_f))

        # Blacklist #3 lossy FP8/INT8 rejected!
        with pytest.raises(ValueError, match="Red-card"):
            bk.factorize(A1, is_complex_symmetric=True, precision="fp8")

        # Distinct pattern triggers LRU eviction & frees old handle
        bk.factorize(A3, is_complex_symmetric=True, precision="complex128")
        assert pool.evictions == 1 and freed_count[0] >= 1
    assert freed_count[0] >= 2

    # 2. ROCmBackend cached GPU CSR topology + factor reuse (CPU-safe mock device factory)
    csr_uploads = [0]

    class _MockXpSparse:
        @staticmethod
        def csr_matrix(mat: Any) -> sparse.csr_matrix:
            csr_uploads[0] += 1
            return sparse.csr_matrix(mat)

    class _MockXpLinalg:
        @staticmethod
        def factorized(mat: sparse.spmatrix) -> Any:
            lu = spla.splu(mat.tocsc())
            return lu.solve

        @staticmethod
        def spsolve(mat: sparse.spmatrix, b: np.ndarray) -> np.ndarray:
            return np.asarray(spla.spsolve(mat.tocsc(), b), dtype=np.complex128)

    with ROCmBackend(device_factory=lambda: (np, _MockXpSparse, _MockXpLinalg)) as rbk:
        rbk.factorize(A1, is_complex_symmetric=True, precision="complex128")
        assert rbk.csr_topology_uploads == 1 and csr_uploads[0] == 1
        for _ in range(3):
            x_r = rbk.solve(B_f)
            assert float(np.linalg.norm(A1 @ x_r - B_f) / np.linalg.norm(B_f)) <= 1e-12
        # Zero redundant CSR uploads across 3 repeated solves!
        assert rbk.csr_topology_uploads == 1 and csr_uploads[0] == 1
        assert rbk.factor_reuses >= 3

        # Re-factorize with identical sparsity pattern updates values in-place (zero new upload!)
        rbk.factorize(A2, is_complex_symmetric=True, precision="complex128")
        assert rbk.csr_topology_uploads == 1 and rbk.value_updates == 1
        x_r2 = rbk.solve(B_f)
        assert float(np.linalg.norm(A2 @ x_r2 - B_f) / np.linalg.norm(B_f)) <= 1e-12

        with pytest.raises(ValueError, match="Red-card"):
            rbk.factorize(A1, is_complex_symmetric=True, precision="int8")

    # 3. Warp p=2 Kirby-Logg STRICT SoA kernel + transparent CPU fallback <= 1e-12
    t_m, t_c = compute_p2_kirby_logg_reference_tensors()
    assert t_m.shape == (6, 210) and t_c.shape == (6, 105)
    v_b, t_b = build_graded_tet_box(
        np.linspace(0.0, 0.01, 3), np.linspace(0.0, 0.01, 3), np.linspace(0.0, 0.01, 3)
    )
    _, _, edofs, esigns, nd = extract_tet_p2_dofs(t_b)
    rng = np.random.default_rng(17)
    eps_aniso = (1.5 + rng.uniform(0.0, 2.0, (len(t_b), 3))) - 1j * rng.uniform(
        0.0, 0.2, (len(t_b), 3)
    )
    imu_aniso = (0.8 + rng.uniform(0.0, 0.4, (len(t_b), 3))) + 1j * rng.uniform(
        0.0, 0.05, (len(t_b), 3)
    )
    K_gold, M_gold = assemble_nedelec_p2_kirby_logg_cpu_ref(
        v_b, t_b, edofs, esigns, eps_aniso, imu_aniso, nd
    )
    sess = WarpP2AssemblySession(t_b, edofs, esigns, nd, device="auto", prefer_cpu_fallback=True)
    K_w, M_w = sess.assemble(v_b, eps_aniso, imu_aniso)
    K_w2, M_w2 = assemble_nedelec_p2_tet_warp(
        v_b, t_b, edofs, esigns, eps_aniso, imu_aniso, nd, device="auto", prefer_cpu_fallback=True
    )
    assert float(spla.norm(K_w - K_gold) / spla.norm(K_gold)) <= 1e-12
    assert float(spla.norm(M_w - M_gold) / spla.norm(M_gold)) <= 1e-12
    assert float(spla.norm(K_w2 - K_gold) / spla.norm(K_gold)) <= 1e-12
    assert float(spla.norm(M_w2 - M_gold) / spla.norm(M_gold)) <= 1e-12
    assert float(spla.norm(K_w - K_w.T) / spla.norm(K_w)) <= 1e-13
    assert float(spla.norm(M_w - M_w.T) / spla.norm(M_w)) <= 1e-13


def test_w4_sdf_csg_primitives_gradients_and_conforming_meshing() -> None:
    """Verify all 7 RF SDF primitives, smooth CSG/fillet/chamfer, analytical derivs, 0 invs."""
    # Exercise all 7 primitives & smooth CSG combinators
    box = SDFBox((0.0, 0.0, 0.0), (0.01143, 0.00508, 0.015), name="cav")
    sph = SDFSphere((0.0, 0.0, 0.0), 0.004, name="sph")
    cyl = SDFCylinder((0.0, 0.0, 0.0), 0.002, 0.006, axis=2, name="cyl")
    horn = SDFHornFlare(0.0, 0.030, 0.020, 0.010, 0.045, 0.030, profile="exponential")
    twist = SDFWaveguideTwist(0.0, 0.030, 0.020, 0.010, 0.5 * np.pi)
    screw = SDFTuningScrew(
        0.0, 0.0, 0.00508, radius=0.0018, penetration_depth=0.0030, chamfer_radius=0.0003,
        axis=1, direction=-1, name="screw",
    )
    lens = SDFDielectricLens((0.0, 0.0, 0.0), radius=0.015, thickness=0.008, conic_k=-0.2)

    pts = np.array([[0.0, 0.0, 0.0], [0.005, 0.002, 0.010], [0.02, 0.02, 0.02]], dtype=np.float64)
    for node in (
        box, sph, cyl, horn, twist, screw, lens,
        smooth_union(sph, cyl, 0.0005),
        smooth_intersect(box, sph, 0.0005),
        fillet(sph, 0.0002),
        chamfer(box, sph, 0.0005),
    ):
        vals = node.eval(pts)
        grads = node.grad(pts)
        assert vals.shape == (3,) and grads.shape == (3, 3)
        assert np.all(np.isfinite(vals)) and np.all(np.isfinite(grads))

    # Analytical spatial gradient & parameter sensitivity vs centered FD on smooth CSG cavity+screw
    tree = smooth_subtract(box, screw, k=0.0005)
    pts_probe = np.array(
        [[0.0, 0.00208, 0.0], [0.0018, 0.0035, 0.0002], [0.005, 0.004, 0.003]], dtype=np.float64
    )
    d_an = tree.param_deriv(pts_probe, "screw.penetration_depth")
    h_fd = 1e-7
    s_hi = SDFTuningScrew(
        0.0, 0.0, 0.00508, radius=0.0018, penetration_depth=0.0030 + h_fd,
        chamfer_radius=0.0003, axis=1, direction=-1, name="screw",
    )
    s_lo = SDFTuningScrew(
        0.0, 0.0, 0.00508, radius=0.0018, penetration_depth=0.0030 - h_fd,
        chamfer_radius=0.0003, axis=1, direction=-1, name="screw",
    )
    d_fd = (
        smooth_subtract(box, s_hi, k=0.0005).eval(pts_probe)
        - smooth_subtract(box, s_lo, k=0.0005).eval(pts_probe)
    ) / (2.0 * h_fd)
    assert float(np.linalg.norm(d_an - d_fd) / max(float(np.linalg.norm(d_fd)), 1e-12)) < 1e-6

    # Newton projection drives |phi| -> 0 on curved sphere
    p_init = np.array([[0.0046, 0.0004, -0.0003], [0.0, 0.0035, 0.0]], dtype=np.float64)
    p_proj = project_points_to_sdf(sph, p_init)
    assert float(np.max(np.abs(sph.eval(p_proj)))) < 1e-10

    # Curvature-adaptive sizing field stays strictly within [h_min, h_max]
    h_vals = tree.sizing_field(pts_probe, h_min=0.001, h_max=0.004)
    assert bool(np.all((h_vals >= 0.001 - 1e-12) & (h_vals <= 0.004 + 1e-12)))

    # Conforming 3D tetrahedral meshing via `mesh_sdf_csg_domain` -> ZERO inverted tets!
    mesh_sdf = mesh_sdf_csg_domain(
        tree,
        (-0.012, -0.006, -0.016),
        (0.012, 0.006, 0.016),
        h_min=0.0020,
        h_max=0.0040,
        max_cells_per_axis=12,
    )
    qa = audit_tet_mesh_quality(mesh_sdf)
    assert qa["passed"] and qa["n_inverted"] == 0 and qa["n_hanging_nodes"] == 0


def test_w4_photonics_etch_robust_15um_filter_and_cbf_drc() -> None:
    """Verify +/-15um 3-field KS adjoint (<1e-6 FD), CBF DRC guard, & 3-corner filter mask pass."""
    # 1. Etch threshold calibration & radius guardrail
    eta_d, eta_n, eta_e = calibrate_etch_thresholds(etch_bias_um=15.0, filter_radius_um=90.0)
    assert 0.0 < eta_d < eta_n == 0.5 < eta_e < 1.0
    assert abs((eta_e - 0.5) - (0.5 - eta_d)) < 1e-12
    with pytest.raises(ValueError, match="filter_radius_um"):
        calibrate_etch_thresholds(etch_bias_um=15.0, filter_radius_um=25.0)

    # 2. CBF MFS/DRC guard catches 1-pixel sub-MFS sliver and projects cleanly to DRC-valid
    bad_mask = np.array(
        [[0, 0, 0, 0], [1, 1, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool
    ).ravel()
    rep_bad = evaluate_mfs_drc_guard(
        bad_mask, pixel_pitch_um=60.0, min_feature_um=120.0, grid_shape=(4, 4)
    )
    assert rep_bad["drc_passed"] is False and rep_bad["n_violations"] > 0
    repaired, intervened = enforce_cbf_mfs_binary_projection(
        bad_mask, pixel_pitch_um=60.0, min_feature_um=120.0, grid_shape=(4, 4)
    )
    assert intervened is True
    rep_ok = evaluate_mfs_drc_guard(
        repaired, pixel_pitch_um=60.0, min_feature_um=120.0, grid_shape=(4, 4)
    )
    assert rep_ok["drc_passed"] is True

    # 3. 3D p=2 SISL/microstrip pixel filter: exact KS+CBF adjoint vs centered FD (< 1e-6!)
    sisl, groups = build_sisl_pixel_patch_3d_fem(
        nx_side=1, nx_trace=3, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=6, mode_freq_hz=28.0e9
    )
    n_px = len(groups)
    freqs_f = np.array([22.0e9, 28.0e9, 34.0e9], dtype=np.float64)
    eng = DifferentiablePixelSchur(
        sisl.assemble,
        sisl.B,
        groups,
        freqs_f,
        s_postprocess_fn=sisl.s_postprocess,
        y_max=5000.0,
        simp_p=4.0,
    )
    gy, gx = np.meshgrid(np.arange(4) * 60e-6, np.arange(4) * 60e-6, indexing="ij")
    W_filt = build_cone_filter_weights(np.column_stack([gx.ravel(), gy.ravel()]), 90e-6)

    def _filter_loss(S_all: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.0
        dL = np.zeros_like(S_all)
        for fi in range(S_all.shape[0]):
            s11 = S_all[fi, 0, 0]
            s21 = S_all[fi, 1, 0]
            mag21 = max(abs(s21), 1e-12)
            loss += float(abs(s11) ** 2 + (1.0 - mag21) ** 2)
            dL[fi, 0, 0] = 2.0 * np.conj(s11)
            dL[fi, 1, 0] = -2.0 * (1.0 - mag21) * (np.conj(s21) / mag21)
        return loss, dL

    rng = np.random.default_rng(42)
    rho_chk = rng.uniform(0.25, 0.75, size=n_px)
    _, g_an, _, _ = eng.eval_three_field_robust_with_grad(
        rho_chk,
        _filter_loss,
        beta=6.0,
        eta_dilated=eta_d,
        eta_eroded=eta_e,
        filter_weights=W_filt,
        ks_gamma=10.0,
        cbf_mfs_weight=0.5,
        grid_shape=(4, 4),
    )
    g_fd = np.zeros_like(g_an)
    eps = 1e-6
    for i in range(n_px):
        rp = rho_chk.copy()
        rp[i] += eps
        rm = rho_chk.copy()
        rm[i] -= eps
        vp = eng.eval_three_field_robust_with_grad(
            rp,
            _filter_loss,
            beta=6.0,
            eta_dilated=eta_d,
            eta_eroded=eta_e,
            filter_weights=W_filt,
            ks_gamma=10.0,
            cbf_mfs_weight=0.5,
            grid_shape=(4, 4),
        )[0]
        vm = eng.eval_three_field_robust_with_grad(
            rm,
            _filter_loss,
            beta=6.0,
            eta_dilated=eta_d,
            eta_eroded=eta_e,
            filter_weights=W_filt,
            ks_gamma=10.0,
            cbf_mfs_weight=0.5,
            grid_shape=(4, 4),
        )[0]
        g_fd[i] = (vp - vm) / (2.0 * eps)
    grad_err = float(np.linalg.norm(g_an - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12))
    assert grad_err < 1e-6, f"Three-field KS+CBF adjoint error {grad_err:.3e}"

    # 4. Optimize +/-15um etch-robust topology -> ALL 3 corners pass mask & strict passivity!
    rho0 = np.array([[0.15] * 4, [0.80] * 4, [0.80] * 4, [0.15] * 4], dtype=np.float64).ravel()
    res = eng.optimize_etch_robust_topology(
        _filter_loss,
        rho0=rho0,
        etch_bias_um=15.0,
        filter_radius_um=90.0,
        pixel_pitch_um=60.0,
        min_feature_um=60.0,
        grid_shape=(4, 4),
        betas=(2.0, 6.0, 16.0, 48.0),
        binary_penalty=0.05,
        cbf_mfs_weight=0.5,
        iters_per_stage=25,
    )
    assert res.drc_passed_all is True
    for cname, s_c in (
        ("eroded", res.s_eroded),
        ("nominal", res.s_nominal),
        ("dilated", res.s_dilated),
    ):
        s21_db = [20.0 * np.log10(max(abs(s_c[fi, 1, 0]), 1e-15)) for fi in range(len(freqs_f))]
        s11_db = [20.0 * np.log10(max(abs(s_c[fi, 0, 0]), 1e-15)) for fi in range(len(freqs_f))]
        max_sv = max(
            float(np.linalg.svd(s_c[fi], compute_uv=False)[0]) for fi in range(len(freqs_f))
        )
        assert min(s21_db) >= -1.0, f"Corner {cname} failed S21 mask: {s21_db}"
        assert max(s11_db) <= -15.0, f"Corner {cname} failed S11 mask: {s11_db}"
        assert max_sv <= 1.0 + 1e-5, f"Corner {cname} passivity violation: max_sv={max_sv}"
