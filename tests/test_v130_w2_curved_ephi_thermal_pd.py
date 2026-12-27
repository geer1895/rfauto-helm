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
)
from rfauto_helm.fem.rf_mesher import (
    mesh_coax_ogrid,
    mesh_multilayer_microstrip,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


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




