"""Wave W2 (v1.3.0) verification suite:
1. Rust 11-pt Keast curved isoparametric `p=2` tet & curved surface Jacobian (`<= 1e-12` parity)
   + >= 1 order-of-magnitude geometric error drop on a circular cylindrical cavity & coax sweep.
2. Rust arbitrary `tagged_mesh` multi-port stabilized `E-phi` (`p=1`/`p=2`) + block-Schur
   preconditioner stable from DC/1 Hz -> kHz -> MHz -> GHz (`<= 1e-12` assembly parity).
3. Rust Robin convection (`<= 1e-12` parity) + bidirectional 3D EM-Thermal-ALE fixed-point loop
   on a high-power WR-90 cavity + cold pre-distortion + `.rfpack.zip` `thermal_drift.json`.
4. Persistent `PDSessionPool` warm reuse speedup (`>= 5x`) & zero leaked `SharedMemory`.
"""

from __future__ import annotations

import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_csr,
    assemble_curved_surface_mass_p2,
    build_p2_curved_geometry_nodes,
    curve_cylindrical_surface_nodes,
    upgrade_tagged_mesh_to_curved_cylinders,
)
from rfauto_helm.fem.low_freq_ephi import (
    C0_M_PER_S,
    assemble_ephi_c_p1,
    assemble_ephi_c_p2,
    build_low_freq_ephi_from_tagged_mesh,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box, extract_tet_edges
from rfauto_helm.fem.rf_geometry import (
    CoaxOGridSpec,
    MultilayerMicrostripSpec,
    RectWaveguideIrisSpec,
)
from rfauto_helm.fem.rf_mesher import (
    mesh_coax_ogrid,
    mesh_multilayer_microstrip,
    mesh_rect_waveguide_iris,
)
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.multiphysics.electro_thermal import (
    MU0_H_PER_M,
    ElectroThermalCoupler,
    assemble_thermal_robin_bc_p1,
    solve_steady_state_thermal,
)
from rfauto_helm.runtime.pd_session_pool import PDSessionPool
from rfauto_helm.solver.sweep_engine import run_frequency_sweep
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def _rel_sparse_err(a: sparse.spmatrix, b: sparse.spmatrix) -> float:
    diff = (a - b).tocsr()
    num = float(np.linalg.norm(diff.data)) if diff.nnz > 0 else 0.0
    den = max(float(np.linalg.norm(b.tocsr().data)), 1e-30)
    return num / den


def test_curved_p2_rust_golden_ref_parity_and_inversion_guard() -> None:
    """Rust 11-pt Keast curved P2 volume & 7-pt curved surface mass match Python golden ref."""
    spec = CoaxOGridSpec(
        r_inner_m=0.0015,
        r_outer_m=0.0035,
        length_m=0.006,
        n_radial=2,
        n_theta_per_quad=2,
        n_z=2,
    )
    mesh, _, _ = mesh_coax_ogrid(spec, hilbert_order=False)
    curved = upgrade_tagged_mesh_to_curved_cylinders(
        mesh, [((0.0, 0.0), spec.r_inner_m), ((0.0, 0.0), spec.r_outer_m)], tol_rel=0.10
    )
    v10 = np.asarray(curved["verts10"], dtype=np.float64)
    t10 = np.asarray(curved["tets10"], dtype=np.int64)
    assert int(curved["n_curved_nodes_moved"]) > 0

    n_t = int(t10.shape[0])
    rng = np.random.default_rng(1301)
    eps_aniso = (2.0 + rng.uniform(0.0, 0.5, size=(n_t, 3))) - 1j * rng.uniform(
        0.01, 0.05, size=(n_t, 3)
    )
    imu_aniso = (0.9 + rng.uniform(0.0, 0.2, size=(n_t, 3))) - 1j * rng.uniform(
        0.0, 0.02, size=(n_t, 3)
    )

    t0 = time.perf_counter()
    K_rs, M_rs, elem_dofs, elem_signs, n_dofs = assemble_curved_p2_nedelec_csr(
        v10, t10, eps_r=eps_aniso, inv_mu_r=imu_aniso, strict_positive_det=True, use_rust=True
    )
    t_rs = time.perf_counter() - t0

    t1 = time.perf_counter()
    K_py, M_py, _, _, _ = assemble_curved_p2_nedelec_csr(
        v10, t10, eps_r=eps_aniso, inv_mu_r=imu_aniso, strict_positive_det=True, use_rust=False
    )
    t_py = time.perf_counter() - t1

    err_k = _rel_sparse_err(K_rs, K_py)
    err_m = _rel_sparse_err(M_rs, M_py)
    assert err_k <= 1e-12, f"Curved P2 K Rust vs Python rel err={err_k:.3e}"
    assert err_m <= 1e-12, f"Curved P2 M Rust vs Python rel err={err_m:.3e}"
    assert t_py > t_rs

    # Curved 6-node surface mass parity on outer curved shield (tag 10)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    outer_tris = tris[tri_tags == 10]
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    for e in range(n_t):
        nd = t10[e, :4]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_tet[(sf[0], sf[1], sf[2])] = e

    tw = rng.uniform(0.5, 1.5, size=outer_tris.shape[0])
    Ms_rs, b_rs, area_rs = assemble_curved_surface_mass_p2(
        v10,
        t10,
        elem_dofs,
        elem_signs,
        n_dofs,
        tri_to_tet,
        outer_tris,
        weight_scalar=1.25,
        tri_weights=tw,
        pol_dir=(0.0, 0.0, 1.0),
        emit_lumped_rhs=True,
        use_rust=True,
    )
    Ms_py, b_py, area_py = assemble_curved_surface_mass_p2(
        v10,
        t10,
        elem_dofs,
        elem_signs,
        n_dofs,
        tri_to_tet,
        outer_tris,
        weight_scalar=1.25,
        tri_weights=tw,
        pol_dir=(0.0, 0.0, 1.0),
        emit_lumped_rhs=True,
        use_rust=False,
    )
    assert b_rs is not None and b_py is not None
    assert _rel_sparse_err(Ms_rs, Ms_py) <= 1e-12
    assert float(np.linalg.norm(b_rs - b_py)) / max(float(np.linalg.norm(b_py)), 1e-30) <= 1e-12
    exact_area = 2.0 * np.pi * spec.r_outer_m * spec.length_m
    assert abs(area_rs - area_py) / exact_area <= 1e-12
    # Curved quadratic cylinder area matches 2*pi*R*L far better than 8-sided polygon!
    assert abs(area_rs - exact_area) / exact_area < 2e-3

    # Folded curved mid-edge node must trigger ValueError in Rust (zero silent bad Jacobians)
    v_bad = v10.copy()
    mid_idx = int(t10[0, 4])
    v_bad[mid_idx] = v10[int(t10[0, 2])] + 2.0 * (v10[int(t10[0, 2])] - v10[int(t10[0, 0])])
    with pytest.raises(ValueError, match="Inverted|degenerate|Negative"):
        assemble_curved_p2_nedelec_csr(v_bad, t10, strict_positive_det=True, use_rust=True)


def test_curved_p2_cylindrical_cavity_tm010_and_coax_mesh_solver_3d() -> None:
    """Curved P2 cuts cylindrical TM010 error >= 10x vs flat P1 & integrates with 3D FEM."""
    from rfauto_helm import _helm_core

    r_cyl = 0.01148  # TM010 exact f0 ~ 9.9977 GHz
    h_cyl = 0.008
    j01 = 2.404825557695773
    f_tm010_exact = C0_M_PER_S * j01 / (2.0 * np.pi * r_cyl)
    k0_exact_sq = (2.0 * np.pi * f_tm010_exact / C0_M_PER_S) ** 2

    raw = _helm_core.generate_coax_ogrid_tet_mesh_rs(
        0.45 * r_cyl, r_cyl, h_cyl, 2, 2, 2, 1.0, True, 0.55
    )
    verts = np.asarray(raw["vertices"], dtype=np.float64)
    tets = np.asarray(raw["tets"], dtype=np.int64)
    tris = np.asarray(raw["tris"], dtype=np.int64)
    tri_tags = np.asarray(raw["tri_tags"], dtype=np.int64)

    # Outer PEC shell = tags 10 (cylinder wall), 11/14 (z=0), 12/15 (z=H); omit interior tag 13!
    pec_tris = tris[np.isin(tri_tags, [10, 11, 12, 14, 15])]
    edges, faces, _, _, n_dofs = extract_tet_p2_dofs(tets)
    n_edges = int(edges.shape[0])
    edge_lookup = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}
    face_lookup = {
        (int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])): i for i in range(faces.shape[0])
    }
    on_pec = np.zeros(n_dofs, dtype=bool)
    for row in pec_tris:
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        for u, v in ((a, b), (b, c), (c, a)):
            eid = edge_lookup.get((u, v) if u < v else (v, u))
            if eid is not None:
                on_pec[eid] = True
                on_pec[n_edges + eid] = True
        fk = sorted((a, b, c))
        fid = face_lookup.get((fk[0], fk[1], fk[2]))
        if fid is not None:
            on_pec[2 * n_edges + 2 * fid] = True
            on_pec[2 * n_edges + 2 * fid + 1] = True
    free_dofs = np.flatnonzero(~on_pec)

    v10_flat, t10 = build_p2_curved_geometry_nodes(verts, tets)
    v10_curved = v10_flat.copy()
    moved = curve_cylindrical_surface_nodes(v10_curved, (0.0, 0.0), r_cyl, tol_rel=0.10)
    assert moved > 0

    def _solve_tm010_hz(v_in: np.ndarray) -> float:
        K_c, M_c, _, _, _ = assemble_curved_p2_nedelec_csr(
            v_in, t10, eps_r=1.0, inv_mu_r=1.0, strict_positive_det=True, use_rust=True
        )
        K_f = K_c[free_dofs, :][:, free_dofs].real.tocsc()
        M_f = M_c[free_dofs, :][:, free_dofs].real.tocsc()
        evals, _ = spla.eigsh(K_f, k=2, M=M_f, sigma=k0_exact_sq, which="LM")
        evals_pos = np.sort(np.real(evals[np.real(evals) > 0.2 * k0_exact_sq]))
        k0_num = float(np.sqrt(evals_pos[0]))
        return k0_num * C0_M_PER_S / (2.0 * np.pi)

    f_flat = _solve_tm010_hz(v10_flat)
    f_curved = _solve_tm010_hz(v10_curved)
    err_flat = abs(f_flat - f_tm010_exact) / f_tm010_exact
    err_curved = abs(f_curved - f_tm010_exact) / f_tm010_exact
    err_ratio = err_flat / max(err_curved, 1e-15)
    assert err_flat > 0.015, f"Expected coarse 8-gon flat error > 1.5%, got {err_flat:.4%}"
    assert err_curved < 0.002, f"Expected curved P2 error < 0.2%, got {err_curved:.4%}"
    assert err_ratio >= 10.0, (
        f"Expected >= 10x error reduction (flat={err_flat:.4%}, curved={err_curved:.4%}, "
        f"ratio={err_ratio:.1f}x)"
    )

    # End-to-end curved_geometry=True integration inside build_general_3d_fem_from_tagged_mesh
    coax_spec = CoaxOGridSpec(
        r_inner_m=0.0013,
        r_outer_m=0.0030,
        length_m=0.008,
        eps_r=1.0,
        n_radial=2,
        n_theta_per_quad=2,
        n_z=2,
    )
    cmesh, cmats, cbcs = mesh_coax_ogrid(coax_spec, hilbert_order=False)
    cmesh_curved = upgrade_tagged_mesh_to_curved_cylinders(
        cmesh,
        [((0.0, 0.0), coax_spec.r_inner_m), ((0.0, 0.0), coax_spec.r_outer_m)],
        tol_rel=0.10,
    )
    sys_c = build_general_3d_fem_from_tagged_mesh(
        cmesh_curved,
        cmats,
        cbcs,
        mode_freq_hz=10e9,
        port_freq_range_hz=(8e9, 12e9),
        curved_geometry=True,
        name="curved_coax_w2",
    )
    rec, _ = run_frequency_sweep(
        np.linspace(8e9, 12e9, 5),
        sys_c.assemble,
        sys_c.B,
        semi_affine_components=sys_c.semi_affine_components,
        coeff_fn=sys_c.coeff_fn,
        s_postprocess_fn=sys_c.s_postprocess,
        s_error_scale_fn=sys_c.s_error_scale,
    )
    s = rec.s_params.s_matrix
    max_sv = max(float(np.linalg.svd(s[i], compute_uv=False)[0]) for i in range(s.shape[0]))
    assert max_sv <= 1.0 + 1e-5
    assert float(np.min(np.abs(s[:, 1, 0]))) > 0.98
    assert float(np.max(np.abs(s[:, 0, 0]))) < 0.05


def test_ephi_rust_parity_and_tagged_mesh_dc_to_ghz_schur() -> None:
    """Rust E-phi C_eps matches golden ref <= 1e-12 & multi-port tagged_mesh solves 1 Hz..1 GHz."""
    verts, tets = build_structured_tet_box(2, 2, 2, 0.008, 0.005, 0.008, mirror_symmetric=True)
    n_t = int(tets.shape[0])
    eps_vec = np.full(n_t, 4.2 - 0.08j, dtype=np.complex128)
    edges1, elem_edges1, elem_signs1 = extract_tet_edges(tets)
    C1_rs = assemble_ephi_c_p1(
        verts, tets, elem_edges1, elem_signs1, eps_vec, int(edges1.shape[0]), use_rust=True
    )
    C1_py = assemble_ephi_c_p1(
        verts, tets, elem_edges1, elem_signs1, eps_vec, int(edges1.shape[0]), use_rust=False
    )
    assert _rel_sparse_err(C1_rs, C1_py) <= 1e-12

    edges2, _, elem_dofs2, elem_signs2, n_dofs2 = extract_tet_p2_dofs(tets)
    C2_rs = assemble_ephi_c_p2(
        verts, tets, edges2, elem_dofs2, elem_signs2, eps_vec, n_dofs2, use_rust=True
    )
    C2_py = assemble_ephi_c_p2(
        verts, tets, edges2, elem_dofs2, elem_signs2, eps_vec, n_dofs2, use_rust=False
    )
    assert _rel_sparse_err(C2_rs, C2_py) <= 1e-12

    # Multi-material, 2-port tagged_mesh (FR4 + air multilayer microstrip) across 1 Hz -> 1 GHz
    ms_spec = MultilayerMicrostripSpec(
        w_trace_m=0.0012,
        sub_h_m=0.0008,
        copper_thickness_m=0.0,
        air_h_top_m=0.0024,
        x_half_m=0.0036,
        length_m=0.006,
        eps_r_sub=4.2,
        tan_delta_sub=0.02,
        nx_trace=2,
        nx_side=2,
        ny_sub=1,
        ny_air_top=2,
        nz=2,
        side_top_bc="pec",
    )
    mesh, mats, bcs = mesh_multilayer_microstrip(ms_spec, hilbert_order=False)
    # Mark ports as lumped_port to exercise lumped-port + multi-material path
    bcs_lp = dict(bcs)
    bcs_lp[11] = BoundarySpec(
        kind="lumped_port",
        port_index=0,
        z_ref_ohm=50.0,
        lumped_height_m=ms_spec.sub_h_m,
        lumped_width_m=ms_spec.w_trace_m,
        port_axis_dir=(0.0, 1.0, 0.0),
    )
    bcs_lp[12] = BoundarySpec(
        kind="lumped_port",
        port_index=1,
        z_ref_ohm=50.0,
        lumped_height_m=ms_spec.sub_h_m,
        lumped_width_m=ms_spec.w_trace_m,
        port_axis_dir=(0.0, 1.0, 0.0),
    )

    for order in (1, 2):
        sys_ephi = build_low_freq_ephi_from_tagged_mesh(
            mesh, mats, bcs_lp, order=order, use_rust=True
        )
        assert sys_ephi.n_ports == 2
        assert sys_ephi.n_free_edges > 0 and sys_ephi.n_free_nodes > 0
        for freq_hz in (1.0, 1e3, 1e6, 1e9):
            out_dir = sys_ephi.solve_at_freq(freq_hz, method="direct")
            out_sch = sys_ephi.solve_at_freq(freq_hz, method="schur_gmres", tol=1e-12)
            assert out_dir["rel_residual"] <= 1e-10, (
                f"order={order} f={freq_hz} direct res={out_dir['rel_residual']:.3e}"
            )
            assert out_sch["rel_residual"] <= 1e-10, (
                f"order={order} f={freq_hz} schur res={out_sch['rel_residual']:.3e}"
            )
            assert out_sch["gmres_iters"] <= 25, (
                f"Expected fast AL-Schur convergence, got {out_sch['gmres_iters']} iters"
            )
            x_d = out_dir["solution"]
            x_s = out_sch["solution"]
            assert np.all(np.isfinite(x_d)) and np.all(np.isfinite(x_s))
            sol_diff = float(np.linalg.norm(x_s - x_d)) / max(float(np.linalg.norm(x_d)), 1e-30)
            sol_tol = 1e-4 if freq_hz < 1e2 else 1e-7
            assert sol_diff <= sol_tol, f"order={order} f={freq_hz} sol_diff={sol_diff:.3e}"
            # Non-conjugate bilinear reaction matrix agrees to <= 1e-11 & stays symmetric!
            R = out_dir["reaction_matrix"]
            R_s = out_sch["reaction_matrix"]
            r_diff = float(np.linalg.norm(R_s - R)) / max(float(np.linalg.norm(R)), 1e-30)
            assert r_diff <= 1e-11, f"order={order} f={freq_hz} R_diff={r_diff:.3e}"
            sym_err = float(np.linalg.norm(R - R.T)) / max(float(np.linalg.norm(R)), 1e-30)
            assert sym_err <= 1e-10


def test_robin_rust_parity_and_wr90_two_way_em_thermal_ale_rfpack(tmp_path: Path) -> None:
    """Rust Robin BC matches golden ref <= 1e-12 & WR-90 cavity EM-Thermal-ALE converges."""
    from rfauto_helm import _helm_core

    # 1. Robin convection Rust parity & pure-Robin energy balance (zero Dirichlet pins!)
    verts_b, tets_b = build_structured_tet_box(2, 2, 2, 0.01, 0.01, 0.01)
    tol = 1e-9
    conv_tris_list = []
    for e in range(tets_b.shape[0]):
        nd = tets_b[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            if np.all(np.abs(verts_b[tri, 2] - 0.01) <= tol):
                conv_tris_list.append(tri)
    conv_tris_b = np.asarray(conv_tris_list, dtype=np.int64)
    h_arr = np.linspace(15.0, 35.0, conv_tris_b.shape[0])
    K_r_rs, b_r_rs = assemble_thermal_robin_bc_p1(
        verts_b, conv_tris_b, h_arr, t_ambient_c=25.0, use_rust=True
    )
    K_r_py, b_r_py = assemble_thermal_robin_bc_p1(
        verts_b, conv_tris_b, h_arr, t_ambient_c=25.0, use_rust=False
    )
    assert _rel_sparse_err(K_r_rs, K_r_py) <= 1e-12
    b_err = float(np.linalg.norm(b_r_rs - b_r_py)) / max(float(np.linalg.norm(b_r_py)), 1e-30)
    assert b_err <= 1e-12

    # Pure-Robin energy balance: total convective heat flux out == volumetric heat in!
    k_th_b = np.full(tets_b.shape[0], 10.0, dtype=np.float64)
    q_vol_b = np.full(tets_b.shape[0], 5.0e6, dtype=np.float64)  # 5e6 * (0.01)^3 = 5.0 W
    T_node_b, _ = solve_steady_state_thermal(
        verts_b,
        tets_b,
        k_th_b,
        q_vol_b,
        dirichlet_nodes=None,
        t_ambient_c=25.0,
        conv_tris=conv_tris_b,
        h_conv=25.0,
    )
    p_in_exact = 5.0e6 * (0.01**3)
    p_out_conv = 0.0
    for ti in range(conv_tris_b.shape[0]):
        i0, i1, i2 = conv_tris_b[ti]
        e01 = verts_b[i1] - verts_b[i0]
        e02 = verts_b[i2] - verts_b[i0]
        area = 0.5 * float(np.linalg.norm(np.cross(e01, e02)))
        t_avg = (T_node_b[i0] + T_node_b[i1] + T_node_b[i2]) / 3.0
        p_out_conv += 25.0 * area * (t_avg - 25.0)
    assert abs(p_out_conv - p_in_exact) / p_in_exact <= 1e-11

    # 2. High-power WR-90 lossy inductive-iris cavity two-way EM <-> Thermal <-> ALE fixed-point
    wg_spec = RectWaveguideIrisSpec(
        a_m=0.02286,
        b_m=0.01016,
        length_m=0.024,
        iris_positions_z_m=(0.004, 0.020),
        iris_gap_m=0.011,
        eps_r=2.2,
        tan_delta=0.008,
        sibc_sigma=5.8e7,
        nx=4,
        ny=2,
        nz=6,
    )
    mesh, mats, bcs = mesh_rect_waveguide_iris(wg_spec, hilbert_order=False)
    sys_base = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        mode_freq_hz=7.5e9,
        port_freq_range_hz=(5.5e9, 9.5e9),
        name="wr90_cavity_thermal",
    )
    verts0 = np.asarray(mesh["vertices"], dtype=np.float64)
    tets0 = np.asarray(mesh["tets"], dtype=np.int64)
    tris0 = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags0 = np.asarray(mesh["tri_tags"], dtype=np.int64)
    sibc_tris = tris0[np.isin(tri_tags0, [10, 13])]
    conv_tris = tris0[tri_tags0 == 10]
    flange_tris = tris0[np.isin(tri_tags0, [11, 12])]
    flange_nodes = np.unique(flange_tris.ravel())

    free_dofs = sys_base.free_dofs
    n_field = int(free_dofs.size)
    n_free_tot = int(sys_base.n_free_dofs)
    n_aux = n_free_tot - n_field
    n_tot_dofs = int(sys_base.n_total_dofs)
    elem_dofs = sys_base.elem_dofs
    elem_signs = sys_base.elem_signs
    eps_base = sys_base.eps_diag.copy()
    imu_base = sys_base.inv_mu_diag.copy()
    # Keep full bordered waveport operator (n_free_tot x n_free_tot) for exact Poynting balance!
    P_tot = sys_base.P_groups[0].tocsr()
    for pg in sys_base.P_groups[1:]:
        P_tot = (P_tot + pg).tocsr()
    M_sibc_tot = sys_base.M_sibc.tocsr() if sys_base.M_sibc is not None else None
    b_p0 = np.asarray(sys_base.B[:, 0], dtype=np.complex128)
    k0_guess = 2.0 * np.pi * 6.1e9 / C0_M_PER_S
    beta_port_ref = float(np.real(sys_base._port_betas_at(6.1e9)[0]))

    def _pad_bordered(mat: sparse.csr_matrix) -> sparse.csr_matrix:
        if n_aux <= 0:
            return mat
        z_r = sparse.csr_matrix((n_field, n_aux), dtype=np.complex128)
        z_b = sparse.csr_matrix((n_aux, n_free_tot), dtype=np.complex128)
        return sparse.vstack([sparse.hstack([mat, z_r]), z_b], format="csr")

    tau_eps = -4.0e-5
    stress_hook_calls = [0]

    def _custom_stress(v0: np.ndarray, v1: np.ndarray, dT: np.ndarray) -> dict[str, float]:
        stress_hook_calls[0] += 1
        max_dt = float(np.max(np.abs(dT)))
        strain = 1.7e-5 * max_dt
        return {
            "max_thermal_strain": strain,
            "von_mises_proxy_mpa": 117.0e3 * strain,
            "youngs_modulus_gpa": 117.0,
            "max_disp_um": float(np.max(np.linalg.norm(v1 - v0, axis=1))) * 1e6,
        }

    def _em_eval(
        v_cur: np.ndarray, dT_tets: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        eps_cur = eps_base * (1.0 + tau_eps * dT_tets[:, np.newaxis])
        out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
            np.ascontiguousarray(v_cur, dtype=np.float64),
            tets0,
            elem_dofs,
            elem_signs,
            n_tot_dofs,
            np.ascontiguousarray(eps_cur.real, dtype=np.float64),
            np.ascontiguousarray(eps_cur.imag, dtype=np.float64),
            np.ascontiguousarray(imu_base.real, dtype=np.float64),
            np.ascontiguousarray(imu_base.imag, dtype=np.float64),
        )
        K_full = sparse.csr_matrix(
            (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]),
            shape=(n_tot_dofs, n_tot_dofs),
        )
        M_full = sparse.csr_matrix(
            (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]),
            shape=(n_tot_dofs, n_tot_dofs),
        )
        K_f = K_full[free_dofs, :][:, free_dofs].tocsr()
        M_f = M_full[free_dofs, :][:, free_dofs].tocsr()
        # Exact cavity TE101 eigenfrequency via shift-invert on real lossless part
        evals, _ = spla.eigsh(
            K_f.real.tocsc(), k=1, M=M_f.real.tocsc(), sigma=k0_guess**2, which="LM"
        )
        k0_res = float(np.sqrt(max(float(np.real(evals[0])), 1.0)))
        f0_hz = k0_res * C0_M_PER_S / (2.0 * np.pi)
        # Driven field at f0_hz using full bordered waveport operator + copper SIBC impedance
        omega = 2.0 * np.pi * f0_hz
        beta_f0 = complex(sys_base._port_betas_at(f0_hz)[0])
        A_drv = (
            _pad_bordered(K_f) - (k0_res**2) * _pad_bordered(M_f) + (1j * beta_f0) * P_tot
        ).tocsr()
        if M_sibc_tot is not None:
            r_s = float(np.sqrt(omega * MU0_H_PER_M / (2.0 * 5.8e7)))
            sibc_c = complex(1.0, 1.0) * (omega * MU0_H_PER_M / (2.0 * max(r_s, 1e-30)))
            A_drv = (A_drv + sibc_c * M_sibc_tot).tocsr()
        x_free = spla.spsolve(A_drv.tocsc(), b_p0)
        sol_full = sys_base.expand_full_field(x_free)
        return f0_hz, sol_full, eps_cur, imu_base

    coupler = ElectroThermalCoupler(
        alpha_cte_per_c=1.7e-5,
        tau_eps_per_c=tau_eps,
        t_ambient_c=25.0,
        stress_hook=_custom_stress,
    )
    k_thermal = np.full(tets0.shape[0], 15.0, dtype=np.float64)  # ceramic-loaded cavity k=15 W/mK
    fp_res = coupler.run_fixed_point_em_thermal_ale(
        _em_eval,
        verts0,
        tets0,
        elem_dofs,
        elem_signs,
        k_thermal,
        p_in_watts=100.0,
        dirichlet_nodes=flange_nodes,
        conv_tris=conv_tris,
        h_conv=25.0,
        sibc_tris=sibc_tris,
        sibc_sigma_s_per_m=5.8e7,
        max_iters=8,
        tol_rel_f0=1e-5,
        relaxation=0.85,
        port_beta_rad_per_m=beta_port_ref,
    )
    assert fp_res.converged is True
    assert 2 <= fp_res.n_iters <= 8
    assert 1.0 < fp_res.max_delta_t_c < 250.0
    assert fp_res.p_dielectric_w > 0.0 and fp_res.p_sibc_w > 0.0
    # Strict passive energy conservation: dissipated power <= incident 100 W!
    assert 0.5 < fp_res.p_dissipated_w < fp_res.p_in_watts
    assert fp_res.min_det_ratio >= 0.25
    # With alpha_cte > 0 and tau_eps < 0, net frequency drift must be non-zero & finite
    assert abs(fp_res.delta_f0_hz) > 1.0e4
    assert abs(fp_res.cold_predistortion_hz + fp_res.delta_f0_hz) <= 1e-9
    assert stress_hook_calls[0] == 1
    assert fp_res.stress_summary["von_mises_proxy_mpa"] > 0.0

    # Round-trip §9.1 `thermal_drift.json` inside `.rfpack.zip` (`schema_version="1.0"`)
    freqs = np.sort(np.array([fp_res.f0_cold_hz, fp_res.f0_hot_hz], dtype=np.float64))
    s_dummy = np.zeros((2, 2, 2), dtype=np.complex128)
    s_dummy[:, 1, 0] = 0.9
    s_dummy[:, 0, 1] = 0.9
    receipt = SolveReceipt(
        engine_identity=EngineIdentity(name="rfauto-helm", version="1.3.0", engine="rfauto_helm"),
        ir_hash="wr90_thermal_w2",
        s_params=SParamData(
            freqs_hz=freqs,
            s_matrix=s_dummy,
            port_z=np.array([50.0, 50.0]),
            source="rfauto_helm_thermal_w2",
        ),
    )
    zip_path = tmp_path / "wr90_thermal.rfpack.zip"
    export_rfpack(zip_path, receipt, thermal_drift=fp_res.to_thermal_drift_payload())
    loaded = load_rfpack(zip_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    td = loaded["files"]["thermal_drift"]
    assert td["converged"] is True
    assert abs(td["cold_predistortion_hz"] - fp_res.cold_predistortion_hz) <= 1e-9
    assert abs(td["delta_f0_hz"] - fp_res.delta_f0_hz) <= 1e-9


def test_pd_session_pool_persistent_warm_speedup_and_zero_shm_leak() -> None:
    """Persistent PDSessionPool reuses warm workers (>= 5x warm speedup) & leaks 0 SharedMemory."""
    rng = np.random.default_rng(1304)
    Q, r, n_ports = 4, 16, 2
    Aq = rng.normal(size=(Q, r, r)) + 1j * rng.normal(size=(Q, r, r))
    Aq += np.eye(r)[np.newaxis, :, :] * 5.0
    WTB = rng.normal(size=(r, n_ports)) + 1j * rng.normal(size=(r, n_ports))
    VTC = rng.normal(size=(r, n_ports)) + 1j * rng.normal(size=(r, n_ports))

    batches = [
        rng.normal(size=(128, Q)) + 1j * rng.normal(size=(128, Q))
        for _ in range(5)
    ]

    def _ref_eval(C: np.ndarray) -> np.ndarray:
        A_b = np.einsum("mq,qij->mij", C, Aq, optimize=True)
        Y_b = np.linalg.solve(A_b, np.broadcast_to(WTB, (C.shape[0], r, n_ports)))
        return np.asarray(np.einsum("kj,mki->mji", VTC, Y_b, optimize=True), dtype=np.complex128)

    timings_ms: list[float] = []
    shm_names: list[str] = []
    with PDSessionPool(Aq, WTB, VTC, n_workers=2) as pool:
        shm_names = list(pool.created_shm_names)
        for C in batches:
            t0 = time.perf_counter()
            S_pool = pool.eval_batch(C)
            timings_ms.append((time.perf_counter() - t0) * 1e3)
            S_ref = _ref_eval(C)
            num_e = float(np.linalg.norm(S_pool - S_ref))
            rel_err = num_e / max(float(np.linalg.norm(S_ref)), 1e-30)
            assert rel_err <= 1e-13
        assert pool.pool_spawns == 1
        assert pool.batches_evaluated == 5

    cold_ms = timings_ms[0]
    warm_med_ms = float(np.median(timings_ms[1:]))
    assert warm_med_ms < 150.0, f"Warm persistent batch too slow: {warm_med_ms:.2f} ms"
    assert cold_ms / max(warm_med_ms, 1e-3) >= 5.0, (
        f"Expected >= 5x warm reuse speedup over cold spawn "
        f"(cold={cold_ms:.1f} ms, warm_med={warm_med_ms:.2f} ms)"
    )

    # Zero leaked SharedMemory segments after context exit
    assert len(shm_names) == 3
    for name in shm_names:
        with pytest.raises(FileNotFoundError):
            shm_chk = SharedMemory(name=name)
            shm_chk.close()
