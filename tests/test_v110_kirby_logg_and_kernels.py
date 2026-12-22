"""M0 & M1 verification suite: bug fixes, FP64 mesh gold ref, Kirby-Logg p=2, analytic shape
derivatives, 3D surface mass, and single-pass fused SymCSR Dual-Gate kernels.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm.fem.mesh_gold_ref import (
    audit_tet_mesh_reference,
    design_rect_patch_cavity,
    patch_antenna_cavity_reference,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    _assemble_surface_mass_on_tris,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.multiaxis_ale import MultiAxisTensorALE3D
from rfauto_helm.fem.nedelec_p2_ref import (
    LOCAL_FACES,
    assemble_nedelec_p2_ref,
    assemble_nedelec_p2_tet_aniso_reference,
    extract_tet_p2_dofs,
)
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.radiation.huygens_ntff_3d import extract_huygens_currents_p2
from rfauto_helm.solver.bilin import bilin_batch_dot

pytestmark = pytest.mark.rust_ext


def test_m0_multiaxis_ale_lumped_port_dimensions() -> None:
    """M0-1: MultiAxisTensorALE3D matches dimensions cleanly on lumped-port systems (n_aux=0)."""
    verts, tets = build_structured_tet_box(2, 2, 2, lx=0.01, ly=0.01, lz=0.01)
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)
    tris_l: list[list[int]] = []
    tags_l: list[int] = []
    tol = 1e-10
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris_l.append(tri)
                tags_l.append(11)
            elif np.all(np.abs(pt[:, 2] - 0.01) <= tol):
                tris_l.append(tri)
                tags_l.append(14)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - 0.01) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - 0.01) <= tol)
            ):
                tris_l.append(tri)
                tags_l.append(10)
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_l, dtype=np.int64),
        "tri_tags": np.asarray(tags_l, dtype=np.int64),
    }
    sys_lp = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=2.2)},
        {
            10: BoundarySpec(kind="pec"),
            14: BoundarySpec(kind="abc"),
            11: BoundarySpec(
                kind="lumped_port",
                port_index=0,
                z_ref_ohm=50.0,
                port_axis_dir=(0.0, 1.0, 0.0),
                lumped_width_m=0.01,
                lumped_height_m=0.01,
            ),
        },
        mode_freq_hz=10.0e9,
    )
    assert sys_lp.n_ports == 1
    assert sys_lp.n_free_dofs == len(sys_lp.free_dofs)

    ale = MultiAxisTensorALE3D(sys_lp, [np.ones(sys_lp.n_tets, dtype=bool)])
    A0 = sys_lp.assemble(10.0e9)
    A_s = ale.assemble_at_scales(10.0e9, np.array([[1.0, 1.0, 1.0]]))
    assert A_s.shape == A0.shape
    rel = float(sparse.linalg.norm(A_s - A0) / max(sparse.linalg.norm(A0), 1e-30))
    assert rel <= 1e-13

    # Verify analytic derivative vs centered FD on lumped-port system
    eps = 1e-5
    Ap = ale.assemble_at_scales(10.0e9, np.array([[1.0 + eps, 1.0, 1.0]]))
    Am = ale.assemble_at_scales(10.0e9, np.array([[1.0 - eps, 1.0, 1.0]]))
    dA_fd = (Ap - Am) / (2.0 * eps)
    dA_an = ale.assemble_derivative(10.0e9, np.array([[1.0, 1.0, 1.0]]), 0, 0)
    assert float(sparse.linalg.norm(dA_an - dA_fd) / sparse.linalg.norm(dA_fd)) <= 1e-7


def test_m0_huygens_7pt_dunavant_and_patch_cavity_ref() -> None:
    """M0-2 & M0-3: 7-point Dunavant Huygens extraction & Balanis patch cavity reference."""
    verts, tets = build_structured_tet_box(2, 2, 2, lx=0.02, ly=0.02, lz=0.02)
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    # Extract outer boundary triangles
    b_tris: list[list[int]] = []
    tol = 1e-10
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - 0.02) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - 0.02) <= tol)
                or np.all(np.abs(pt[:, 2]) <= tol)
                or np.all(np.abs(pt[:, 2] - 0.02) <= tol)
            ):
                b_tris.append(tri)
    ht = np.asarray(b_tris, dtype=np.int64)
    rng = np.random.default_rng(42)
    sol = rng.standard_normal(n_dofs) + 1j * rng.standard_normal(n_dofs)
    imu = np.ones((tets.shape[0], 3), dtype=np.complex128)
    pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
        verts, tets, elem_dofs, elem_signs, imu, sol, ht, 10.0e9
    )
    assert pos.shape == (ht.shape[0] * 7, 3)
    assert e_t.shape == (ht.shape[0] * 7, 3)
    assert h_t.shape == (ht.shape[0] * 7, 3)
    # Total integrated surface area of 0.02m cube = 6 * 0.02^2 = 0.0024 m^2
    assert abs(float(np.sum(wts)) - 6.0 * 0.02 * 0.02) <= 1e-12
    # Tangential projections strictly orthogonal to unit normals
    assert float(np.max(np.abs(np.sum(e_t * nrm, axis=1)))) <= 1e-12
    assert float(np.max(np.abs(np.sum(h_t * nrm, axis=1)))) <= 1e-12

    # M0-3 mesh gold ref + Balanis patch cavity reference
    rep = audit_tet_mesh_reference(
        verts,
        tets,
        expected_volume_m3=0.02**3,
        tris=ht,
        tri_tags=np.ones(ht.shape[0], dtype=np.int64),
    )
    assert rep.passed
    assert rep.n_inverted == 0
    assert rep.n_hanging_nodes == 0
    assert rep.volume_error_rel is not None and rep.volume_error_rel <= 1e-12

    des = design_rect_patch_cavity(10.0e9, 3.48, 0.000762, z_target_ohm=50.0)
    assert abs(des.f0_hz - 10.0e9) / 10.0e9 <= 1e-6
    assert abs(des.r_in_feed_ohm - 50.0) <= 1e-3
    assert 5.0 <= des.directivity_dbi <= 9.0
    chk = patch_antenna_cavity_reference(
        des.patch_length_m, des.patch_width_m, 0.000762, 3.48, feed_inset_m=des.feed_inset_m
    )
    assert abs(chk.f0_hz - des.f0_hz) <= 1e-3


def test_m1_kirby_logg_parity_iso_aniso_and_shape_deriv() -> None:
    """M1-1 & M1-2: Kirby-Logg Rust p=2 assembly <= 1e-13 vs 36-pt Duffy ref + exact shape deriv."""
    from rfauto_helm import _helm_core

    verts, tets = build_structured_tet_box(2, 2, 3, lx=0.015, ly=0.011, lz=0.019)
    # Perturb interior vertices slightly so tets are general non-axis-aligned shapes!
    rng = np.random.default_rng(123)
    verts = verts + rng.uniform(-3e-4, 3e-4, size=verts.shape)
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_t = tets.shape[0]

    # 1. Isotropic complex lossy parity
    eps_iso = rng.uniform(1.0, 5.0, size=n_t) - 1j * rng.uniform(0.0, 0.2, size=n_t)
    imu_iso = rng.uniform(0.8, 1.2, size=n_t) - 1j * rng.uniform(0.0, 0.05, size=n_t)
    K_ref, M_ref, _ = assemble_nedelec_p2_ref(verts, tets, eps_r=eps_iso, inv_mu_r=imu_iso)
    out_iso = _helm_core.assemble_nedelec_p2_tet_csr(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps_iso.real),
        np.ascontiguousarray(eps_iso.imag),
        np.ascontiguousarray(imu_iso.real),
        np.ascontiguousarray(imu_iso.imag),
    )
    K_rs = sparse.csr_matrix(
        (out_iso["k_re"] + 1j * out_iso["k_im"], out_iso["indices"], out_iso["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    M_rs = sparse.csr_matrix(
        (out_iso["m_re"] + 1j * out_iso["m_im"], out_iso["indices"], out_iso["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    assert float(sparse.linalg.norm(K_rs - K_ref) / sparse.linalg.norm(K_ref)) <= 1e-13
    assert float(sparse.linalg.norm(M_rs - M_ref) / sparse.linalg.norm(M_ref)) <= 1e-13

    # 2. Diagonal complex anisotropic / UPML parity
    eps_a = rng.uniform(1.0, 4.5, size=(n_t, 3)) - 1j * rng.uniform(0.0, 0.4, size=(n_t, 3))
    imu_a = rng.uniform(0.7, 1.3, size=(n_t, 3)) - 1j * rng.uniform(0.0, 0.2, size=(n_t, 3))
    Ka_ref, Ma_ref, _ = assemble_nedelec_p2_tet_aniso_reference(
        verts, tets, eps_diag=eps_a, inv_mu_diag=imu_a
    )
    out_a = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps_a.real),
        np.ascontiguousarray(eps_a.imag),
        np.ascontiguousarray(imu_a.real),
        np.ascontiguousarray(imu_a.imag),
    )
    Ka_rs = sparse.csr_matrix(
        (out_a["k_re"] + 1j * out_a["k_im"], out_a["indices"], out_a["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    Ma_rs = sparse.csr_matrix(
        (out_a["m_re"] + 1j * out_a["m_im"], out_a["indices"], out_a["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    assert float(sparse.linalg.norm(Ka_rs - Ka_ref) / sparse.linalg.norm(Ka_ref)) <= 1e-13
    assert float(sparse.linalg.norm(Ma_rs - Ma_ref) / sparse.linalg.norm(Ma_ref)) <= 1e-13

    # 3. Analytic 6-scalar shape derivative vs centered finite difference
    dverts = rng.uniform(-0.5, 0.5, size=verts.shape)
    out_d = _helm_core.assemble_nedelec_p2_shape_deriv_csr(
        verts,
        dverts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps_a.real),
        np.ascontiguousarray(eps_a.imag),
        np.ascontiguousarray(imu_a.real),
        np.ascontiguousarray(imu_a.imag),
    )
    dK_an = sparse.csr_matrix(
        (out_d["dk_re"] + 1j * out_d["dk_im"], out_d["indices"], out_d["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    dM_an = sparse.csr_matrix(
        (out_d["dm_re"] + 1j * out_d["dm_im"], out_d["indices"], out_d["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    h = 1e-7
    op = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts + h * dverts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps_a.real),
        np.ascontiguousarray(eps_a.imag),
        np.ascontiguousarray(imu_a.real),
        np.ascontiguousarray(imu_a.imag),
    )
    om = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts - h * dverts,
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        np.ascontiguousarray(eps_a.real),
        np.ascontiguousarray(eps_a.imag),
        np.ascontiguousarray(imu_a.real),
        np.ascontiguousarray(imu_a.imag),
    )
    Kp = sparse.csr_matrix(
        (op["k_re"] + 1j * op["k_im"], op["indices"], op["indptr"]), shape=(n_dofs, n_dofs)
    )
    Km = sparse.csr_matrix(
        (om["k_re"] + 1j * om["k_im"], om["indices"], om["indptr"]), shape=(n_dofs, n_dofs)
    )
    Mp = sparse.csr_matrix(
        (op["m_re"] + 1j * op["m_im"], op["indices"], op["indptr"]), shape=(n_dofs, n_dofs)
    )
    Mm = sparse.csr_matrix(
        (om["m_re"] + 1j * om["m_im"], om["indices"], om["indptr"]), shape=(n_dofs, n_dofs)
    )
    dK_fd = (Kp - Km) / (2.0 * h)
    dM_fd = (Mp - Mm) / (2.0 * h)
    assert float(sparse.linalg.norm(dK_an - dK_fd) / sparse.linalg.norm(dK_fd)) <= 1e-7
    assert float(sparse.linalg.norm(dM_an - dM_fd) / sparse.linalg.norm(dM_fd)) <= 1e-7


def test_m1_surface_mass_rust_matches_python_ref() -> None:
    """M1-3: Rust 3-scalar affine surface mass <= 1e-13 vs Python 7-pt Dunavant reference."""
    from rfauto_helm import _helm_core

    verts, tets = build_structured_tet_box(2, 2, 2, lx=0.012, ly=0.008, lz=0.015)
    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    surf_tris: list[list[int]] = []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            sk = sorted(tri)
            tri_to_tet[(sk[0], sk[1], sk[2])] = e
            if np.all(np.abs(verts[tri, 2]) <= 1e-10):
                surf_tris.append(tri)
    st = np.asarray(surf_tris, dtype=np.int64)
    owners = np.asarray(_helm_core.lookup_tri_owners_rs(tets, st), dtype=np.int64)
    tw = np.linspace(1.0, 2.5, st.shape[0], dtype=np.float64)

    # Compare undirected ABC/SIBC and directed lumped port (with RHS) against Python path
    orig_fn = _helm_core.assemble_surface_mass_p2_rs
    for pol_dir, emit_rhs in [(None, False), ((0.3, 0.95, 0.0), True), (None, True)]:
        out_rs = orig_fn(
            verts,
            tets,
            elem_dofs,
            elem_signs,
            n_dofs,
            st,
            owners,
            2.75,
            tw,
            list(pol_dir) if pol_dir is not None else None,
            emit_rhs,
        )
        M_rs = sparse.csr_matrix(
            (out_rs["val_re"] + 1j * out_rs["val_im"], out_rs["indices"], out_rs["indptr"]),
            shape=(n_dofs, n_dofs),
        )
        # Temporarily hide Rust kernel to verify exact parity against Python 7-pt Dunavant ref
        try:
            delattr(_helm_core, "assemble_surface_mass_p2_rs")
            M_py, b_py = _assemble_surface_mass_on_tris(
                verts,
                tets,
                elem_dofs,
                elem_signs,
                n_dofs,
                tri_to_tet,
                st,
                weight_scalar=2.75,
                tri_weights=tw,
                pol_dir=pol_dir,
                emit_lumped_rhs=emit_rhs,
            )
        finally:
            _helm_core.assemble_surface_mass_p2_rs = orig_fn
        assert (
            float(sparse.linalg.norm(M_rs - M_py) / max(sparse.linalg.norm(M_py), 1e-30)) <= 1e-13
        )
        assert M_rs.nnz > 0
        # Verify exact symmetry M_s^T == M_s
        assert float(sparse.linalg.norm(M_rs - M_rs.T) / sparse.linalg.norm(M_rs)) <= 1e-14
        if emit_rhs:
            b_rs = np.asarray(out_rs["b_re"], dtype=np.complex128)
            assert b_py is not None
            assert float(np.linalg.norm(b_rs - b_py) / np.linalg.norm(b_py)) <= 1e-13


def test_m1_fused_sym_csr_dualgate_exact_non_conjugate() -> None:
    """M1-4: Single-pass fused SymCSR SpMM+residual+Dual-Gate <= 1e-13 vs NumPy/SciPy ref."""
    from rfauto_helm import _helm_core

    rng = np.random.default_rng(77)
    n = 180
    nrhs = 3
    nobs = 4
    G = sparse.random(n, n, density=0.06, random_state=77, format="csr")
    A_re = (G + G.T) * 0.5 + sparse.diags(rng.uniform(2.0, 5.0, n))
    H = sparse.random(n, n, density=0.05, random_state=78, format="csr")
    A_im = (H + H.T) * 0.5 - sparse.diags(rng.uniform(0.1, 1.0, n))
    A = (A_re + 1j * A_im).tocsr()
    A_u = sparse.triu(A, k=0, format="csr")
    A_u.sum_duplicates()
    A_u.sort_indices()

    X = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))
    B = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))
    Y = rng.standard_normal((n, nobs)) + 1j * rng.standard_normal((n, nobs))

    res = _helm_core.fused_sym_csr_spmm_residual_dualgate_soa(
        np.ascontiguousarray(A_u.indptr, dtype=np.int64),
        np.ascontiguousarray(A_u.indices, dtype=np.int64),
        np.ascontiguousarray(A_u.data.real, dtype=np.float64),
        np.ascontiguousarray(A_u.data.imag, dtype=np.float64),
        np.ascontiguousarray(X.real, dtype=np.float64),
        np.ascontiguousarray(X.imag, dtype=np.float64),
        np.ascontiguousarray(B.real, dtype=np.float64),
        np.ascontiguousarray(B.imag, dtype=np.float64),
        np.ascontiguousarray(Y.real, dtype=np.float64),
        np.ascontiguousarray(Y.imag, dtype=np.float64),
    )

    AX_ref = A @ X
    R_ref = B - AX_ref
    AX_rs = res["ax_re"] + 1j * res["ax_im"]
    R_rs = res["r_re"] + 1j * res["r_im"]
    V_rs = res["var_re"] + 1j * res["var_im"]
    V_ref = bilin_batch_dot(Y, R_ref)  # Strict NON-CONJUGATE Y^T R
    V_herm = Y.conj().T @ R_ref

    assert float(np.linalg.norm(AX_rs - AX_ref) / np.linalg.norm(AX_ref)) <= 1e-13
    assert float(np.linalg.norm(R_rs - R_ref) / np.linalg.norm(R_ref)) <= 1e-13
    assert float(np.linalg.norm(res["res_norms"] - np.linalg.norm(R_ref, axis=0))) <= 1e-13
    assert float(np.linalg.norm(res["b_norms"] - np.linalg.norm(B, axis=0))) <= 1e-13
    assert float(np.linalg.norm(V_rs - V_ref) / np.linalg.norm(V_ref)) <= 1e-13
    # Iron Rule 1 sanity check: strictly distinct from Hermitian Y^H R
    assert float(np.linalg.norm(V_rs - V_herm) / np.linalg.norm(V_ref)) > 0.1
