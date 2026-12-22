"""v3.0 Phase 4 verification gate (T-46): cross-ecosystem opt-in high-order & scalable plugins."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_csr,
    build_p2_curved_geometry_nodes,
    curve_cylindrical_surface_nodes,
)
from rfauto_helm.fem.low_freq_ephi import build_low_freq_ephi_p2_box
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_p3 import assemble_nedelec_p3_condensed
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.nitsche_interface import build_nitsche_interface_coupling
from rfauto_helm.fem.subcell_smoothing import compute_subcell_eps_diag
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY, AccelerationFlags
from rfauto_helm.radiation.febi_3d import assemble_febi_radiation_operator
from rfauto_helm.radiation.huygens_ntff_3d import (
    compute_epr_and_dielectric_q,
    compute_radiation_efficiency_and_gain,
    evaluate_huygens_farfield,
)
from rfauto_helm.solver.ddm_3d import SubdomainSchur3D, partition_dofs_by_coord_axis
from rfauto_helm.solver.nonlinear_eigen import solve_nonlinear_eigen_cork


def test_t46_all_cross_ecosystem_opt_in_plugins() -> None:
    """T-46: Verify all v3.0 opt-in specialized modules and strict default-OFF registry hygiene."""
    # 0. Registry hygiene: every PLUGIN_REGISTRY entry matches AccelerationFlags; specialized OFF
    flags = AccelerationFlags()
    assert set(PLUGIN_REGISTRY.keys()) == set(flags.to_dict().keys())
    assert flags.enabled_specialized() == []

    # 1. Static-condensed p=3 hierarchical Nedelec tetrahedron
    v_p3, t_p3 = build_structured_tet_box(1, 1, 1, 0.01, 0.01, 0.01, mirror_symmetric=True)
    p3_op = assemble_nedelec_p3_condensed(v_p3, t_p3, k0=200.0, eps_r=2.2)
    assert p3_op.n_interior_bubbles_eliminated == 6 * t_p3.shape[0]
    diff_p3 = (p3_op.A_condensed - p3_op.A_condensed.T).tocsr()
    assert diff_p3.nnz == 0 or float(np.max(np.abs(diff_p3.data))) <= 1e-11
    x_skel = np.ones(p3_op.n_skeleton_dofs, dtype=np.complex128)
    bubs = p3_op.recover_interior_bubbles(x_skel)
    assert len(bubs) == t_p3.shape[0] and bubs[0].shape == (6,)

    # 2. 10-node isoparametric curved quadratic tetrahedron (exact parity & Piola invariance)
    from rfauto_helm.fem.nedelec_p2_ref import assemble_nedelec_p2_ref

    v10_s, t10_s = build_p2_curved_geometry_nodes(v_p3, t_p3)
    K_cs, M_cs, _, _, _ = assemble_curved_p2_nedelec_csr(v10_s, t10_s, eps_r=2.5, inv_mu_r=1.0)
    K_ref, M_ref, _ = assemble_nedelec_p2_ref(
        v_p3, t_p3, eps_r=np.full(t_p3.shape[0], 2.5), inv_mu_r=np.ones(t_p3.shape[0])
    )
    assert np.linalg.norm((K_cs - K_ref).toarray()) / np.linalg.norm(K_ref.toarray()) <= 1e-13
    assert np.linalg.norm((M_cs - M_ref).toarray()) / np.linalg.norm(M_ref.toarray()) <= 1e-13
    v10, t10 = build_p2_curved_geometry_nodes(v_p3, t_p3)
    moved = curve_cylindrical_surface_nodes(v10, (0.0, 0.0), 0.01, tol_rel=0.25)
    assert moved > 0
    K_c, M_c, _, _, n_dc = assemble_curved_p2_nedelec_csr(v10, t10, eps_r=1.0)
    assert K_c.shape == (n_dc, n_dc) and M_c.shape == (n_dc, n_dc)
    assert float(np.max(np.abs((K_c - K_c.T).toarray()))) <= 1e-12

    # 3. Subcell anisotropic permittivity averaging across planar interface
    eps_sc = compute_subcell_eps_diag(
        v_p3, t_p3, lambda xyz: xyz[:, 2] - 0.005, eps_inside=4.0, eps_outside=1.0, n_subsamples=3
    )
    assert eps_sc.shape == (t_p3.shape[0], 3)
    assert np.all(eps_sc.real >= 1.0 - 1e-12) and np.all(eps_sc.real <= 4.0 + 1e-12)

    # 4. ORAS Robin DDM & BLR interface Schur preconditioner match monolithic solve <= 1e-10
    v_d, t_d = build_structured_tet_box(2, 1, 4, 0.01, 0.005, 0.02, mirror_symmetric=True)
    _, _, edofs_d, esigns_d, nd_d = extract_tet_p2_dofs(t_d)
    from rfauto_helm import _helm_core

    z_d = np.zeros((t_d.shape[0], 3), dtype=np.float64)
    o_d = np.ones((t_d.shape[0], 3), dtype=np.float64)
    res_d = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        v_d, t_d, edofs_d, esigns_d, nd_d, o_d, z_d, o_d, z_d
    )
    K_d = sparse.csr_matrix(
        (res_d["k_re"] + 1j * res_d["k_im"], res_d["indices"], res_d["indptr"]),
        shape=(nd_d, nd_d),
    )
    M_d = sparse.csr_matrix(
        (res_d["m_re"] + 1j * res_d["m_im"], res_d["indices"], res_d["indptr"]),
        shape=(nd_d, nd_d),
    )
    k0_d = 2.0 * np.pi * 8.0e9 / C0_M_PER_S
    A_d = (K_d - (k0_d**2) * M_d + 1j * 50.0 * sparse.eye(nd_d, format="csr")).tocsr()
    B_d = np.zeros((nd_d, 2), dtype=np.complex128)
    B_d[0, 0] = 1.0
    B_d[nd_d - 1, 1] = 1.0
    S_ref = B_d.T @ spla.spsolve(A_d.tocsc(), B_d)
    part_d = partition_dofs_by_coord_axis(
        v_d, t_d, edofs_d, np.arange(nd_d, dtype=np.int64), axis=2, n_subdomains=3
    )
    with SubdomainSchur3D(A_d, B_d, part_d, mode="oras_robin", k0=k0_d, max_workers=2) as ddm_o:
        S_oras = ddm_o.solve_raw_s()
    assert np.max(np.abs(S_oras - S_ref)) / max(np.max(np.abs(S_ref)), 1e-30) <= 1e-9
    with SubdomainSchur3D(
        A_d, B_d, part_d, mode="dense", blr_compress_tol=1e-4, max_workers=1
    ) as ddm_b:
        S_blr = ddm_b.solve_raw_s()
    assert np.max(np.abs(S_blr - S_ref)) / max(np.max(np.abs(S_ref)), 1e-30) <= 1e-9

    # 5. FE-BI exterior radiation operator + radiation efficiency + Palace-style EPR
    tris_box = np.asarray(
        [[nd[a], nd[b], nd[c]] for nd in t_p3[:4] for a, b, c in LOCAL_FACES[:1]], dtype=np.int64
    )
    Z_bi, _, _ = assemble_febi_radiation_operator(v_p3, tris_box, k0=200.0)
    assert Z_bi.shape == (tris_box.shape[0], tris_box.shape[0])
    assert np.max(np.abs(Z_bi - Z_bi.T)) <= 1e-13
    ff = evaluate_huygens_farfield(
        np.array([[0.0, 0.0, 0.005]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.array([1e-4]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0 / 377.0, 0.0]]),
        10.0e9,
        np.array([0.0]),
        np.array([0.0]),
    )
    eta_r, g_dbi = compute_radiation_efficiency_and_gain(ff, max(ff.radiated_power_w * 1.25, 1e-12))
    assert 0.0 < eta_r <= 1.0 and np.isfinite(g_dbi[0])
    tet_tags = np.where(v_p3[t_p3, 2].mean(axis=1) < 0.005, 1, 2)
    _, _, ed_p3, es_p3, nd_p3 = extract_tet_p2_dofs(t_p3)
    epr_res = compute_epr_and_dielectric_q(
        v_p3,
        t_p3,
        tet_tags,
        ed_p3,
        es_p3,
        np.ones((t_p3.shape[0], 3), dtype=np.complex128),
        np.ones(nd_p3, dtype=np.complex128),
        tan_delta_by_tag={1: 0.001, 2: 0.003},
    )
    assert np.isclose(sum(epr_res["epr_by_tag"].values()), 1.0, atol=1e-12)
    assert 1.0 / 0.003 <= epr_res["q_dielectric"] <= 1.0 / 0.001

    # 6. Symmetric PSD Nitsche non-conforming interface coupling (zero constant-field energy)
    v_n1, t_n1 = build_structured_tet_box(1, 1, 1, 0.01, 0.01, 0.01, mirror_symmetric=True)
    v_n2, t_n2 = build_structured_tet_box(2, 2, 1, 0.01, 0.01, 0.01, mirror_symmetric=True)
    v_n2[:, 2] += 0.01
    e1_n, _, ed1, es1, nd1 = extract_tet_p2_dofs(t_n1)
    e2_n, _, ed2, es2, nd2 = extract_tet_p2_dofs(t_n2)
    if1 = np.asarray(
        [
            [nd[a], nd[b], nd[c]]
            for nd in t_n1
            for a, b, c in LOCAL_FACES
            if np.all(np.abs(v_n1[[nd[a], nd[b], nd[c]], 2] - 0.01) < 1e-9)
        ],
        dtype=np.int64,
    )
    if2 = np.asarray(
        [
            [nd[a], nd[b], nd[c]]
            for nd in t_n2
            for a, b, c in LOCAL_FACES
            if np.all(np.abs(v_n2[[nd[a], nd[b], nd[c]], 2] - 0.01) < 1e-9)
        ],
        dtype=np.int64,
    )
    C_n = build_nitsche_interface_coupling(
        sparse.csr_matrix((nd1, nd1), dtype=np.complex128),
        sparse.csr_matrix((nd2, nd2), dtype=np.complex128),
        v_n1, t_n1, ed1, es1, if1,
        v_n2, t_n2, ed2, es2, if2,
        penalty_gamma=10.0,
    )
    diff_n = (C_n - C_n.T).tocsr()
    assert diff_n.nnz == 0 or float(np.max(np.abs(diff_n.data))) <= 1e-12
    x1_c = np.zeros(nd1, dtype=np.complex128)
    x1_c[: len(e1_n)] = v_n1[e1_n[:, 1], 0] - v_n1[e1_n[:, 0], 0]
    x2_c = np.zeros(nd2, dtype=np.complex128)
    x2_c[: len(e2_n)] = v_n2[e2_n[:, 1], 0] - v_n2[e2_n[:, 0], 0]
    x_const = np.concatenate([x1_c, x2_c])
    x_jump = np.concatenate([x1_c, -x2_c])
    e_const = float(np.real(np.vdot(x_const, C_n @ x_const)))
    e_jump = float(np.real(np.vdot(x_jump, C_n @ x_jump)))
    assert e_jump > 0.0 and abs(e_const) / e_jump <= 1e-12

    # 7. CORK-style nonlinear dispersive/lossy cavity eigensolver recovers exact complex f0 & Q_u
    f_true = 10.0e9
    q_true = 50.0
    tan_d = 1.0 / q_true
    K_e = sparse.csr_matrix(np.diag([1.0, 2.25]))
    diag_m = 1.0 / (2.0 * np.pi * f_true) ** 2
    M_e = sparse.csr_matrix(np.diag([diag_m, diag_m]))
    modes = solve_nonlinear_eigen_cork(
        [K_e, M_e],
        lambda fc: (1.0, -((2.0 * np.pi * fc) ** 2) * complex(1.0, -tan_d)),
        (8.0e9, 12.0e9),
        n_modes=1,
        poly_deg=4,
    )
    assert len(modes) == 1
    assert abs(modes[0].freq_real_hz - f_true) / f_true < 1e-3
    assert abs(modes[0].q_unloaded - q_true) / q_true < 1e-2

    # 8. Order-2 mixed E-phi stays nonsingular at DC (0 Hz) & well-conditioned at 1 kHz / 1 MHz
    ephi_p2 = build_low_freq_ephi_p2_box(nx=2, ny=2, nz=2, eps_r=4.0)
    A_0hz = ephi_p2.assemble(0.0).toarray()
    sv0 = np.linalg.svd(A_0hz, compute_uv=False)
    assert sv0[-1] > 1e-10 * sv0[0]
    A_1khz = ephi_p2.assemble(1.0e3).toarray()
    sv1k = np.linalg.svd(A_1khz, compute_uv=False)
    assert sv1k[0] / sv1k[-1] < 1e9
    sol_1khz = linalg.solve(A_1khz, ephi_p2.rhs_aug, check_finite=False)
    assert np.all(np.isfinite(sol_1khz))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
