"""Full 9-scalar non-reciprocal & bianisotropic tensor tests (`assembly_p2.rs`, `curved_p2.rs`)
and mandatory non-reciprocal transposed adjoint guard (`compute_s_sensitivities_audited`).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_full_tensor_csr,
    build_p2_curved_geometry_nodes,
)
from rfauto_helm.fem.nedelec_p2_ref import (
    assemble_nedelec_p2_full_tensor_csr,
    assemble_nedelec_p2_full_tensor_reference,
    extract_tet_p2_dofs,
)
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.solver.adjoint import compute_s_sensitivities_audited
from rfauto_helm.solver.bilin import check_complex_symmetry


def _make_nonreciprocal_tensors(
    n_tets: int, seed: int = 280
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Gyrotropic complex non-symmetric inverse permeability tensor (mu != mu^T)
    mu_val = complex(0.88, -0.02)
    kap_val = complex(0.32, -0.01)
    det_xy = mu_val * mu_val - kap_val * kap_val
    pold_inv_mu = np.array(
        [
            [mu_val / det_xy, 1j * kap_val / det_xy, 0.0],
            [-1j * kap_val / det_xy, mu_val / det_xy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.complex128,
    )
    eps9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    imu9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    xi9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    zeta9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    for e in range(n_tets):
        eps9[e] = np.diag([14.0 - 0.1j, 13.5 - 0.08j, 14.5 - 0.05j]) + 0.2 * (
            rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        )
        imu9[e] = pold_inv_mu + 0.03 * (
            rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        )
        xi9[e] = (0.05 - 0.12j) * np.eye(3) + 0.02 * rng.standard_normal((3, 3))
        zeta9[e] = (0.04 + 0.11j) * np.eye(3) + 0.02 * rng.standard_normal((3, 3))
    return eps9, imu9, xi9, zeta9


def test_assembly_p2_full9_polder_chiral_tellegen_vs_fp64_gold() -> None:
    """`assembly_p2.rs` 9-scalar non-reciprocal & bianisotropic CSR matches FP64 gold <= 1e-13."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.010, b_m=0.008, length_m=0.012, nx=2, ny=1, nz=1)
    )
    v, t = mesh["vertices"], mesh["tets"]
    n_t = len(t)
    eps9, imu9, xi9, zeta9 = _make_nonreciprocal_tensors(n_t, seed=2801)

    K_rs, M_rs, C_rs, n_dofs = assemble_nedelec_p2_full_tensor_csr(
        v, t, eps_tensor=eps9, inv_mu_tensor=imu9, xi_tensor=xi9, zeta_tensor=zeta9, use_rust=True
    )
    K_g, M_g, C_g, _ = assemble_nedelec_p2_full_tensor_reference(
        v, t, eps_tensor=eps9, inv_mu_tensor=imu9, xi_tensor=xi9, zeta_tensor=zeta9
    )
    assert float(sparse.linalg.norm(K_rs - K_g) / sparse.linalg.norm(K_g)) <= 1.0e-13
    assert float(sparse.linalg.norm(M_rs - M_g) / sparse.linalg.norm(M_g)) <= 1.0e-13
    assert float(sparse.linalg.norm(C_rs - C_g) / sparse.linalg.norm(C_g)) <= 1.0e-13
    assert not check_complex_symmetry(K_rs, tol=1e-12)[0]
    assert not check_complex_symmetry(C_rs, tol=1e-12)[0]

    # Check backward-compatible 6-scalar diagonal fast path parity against diagonal 9-scalar
    _, _, elem_dofs, elem_signs, _ = extract_tet_p2_dofs(t)
    eps_diag = np.tile(np.array([3.48 - 0.02j, 2.2 - 0.01j, 4.1 - 0.03j]), (n_t, 1))
    imu_diag = np.tile(np.array([0.95 + 0.01j, 1.05, 1.12]), (n_t, 1))
    out6 = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        v,
        t,
        elem_dofs,
        elem_signs,
        int(n_dofs),
        np.ascontiguousarray(eps_diag.real),
        np.ascontiguousarray(eps_diag.imag),
        np.ascontiguousarray(imu_diag.real),
        np.ascontiguousarray(imu_diag.imag),
    )
    K6 = sparse.csr_matrix(
        (out6["k_re"] + 1j * out6["k_im"], out6["indices"], out6["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    M6 = sparse.csr_matrix(
        (out6["m_re"] + 1j * out6["m_im"], out6["indices"], out6["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    eps_d9 = np.array([np.diag(row) for row in eps_diag], dtype=np.complex128)
    imu_d9 = np.array([np.diag(row) for row in imu_diag], dtype=np.complex128)
    K9, M9, C9, _ = assemble_nedelec_p2_full_tensor_csr(
        v, t, eps_tensor=eps_d9, inv_mu_tensor=imu_d9, use_rust=True
    )
    assert float(sparse.linalg.norm(K6 - K9) / sparse.linalg.norm(K6)) <= 1.0e-13
    assert float(sparse.linalg.norm(M6 - M9) / sparse.linalg.norm(M6)) <= 1.0e-13
    assert float(sparse.linalg.norm(C9)) == 0.0

    # Check Pasteur chiral reciprocity (C^T == C) vs Tellegen non-reciprocity (C^T == -C)
    id3 = np.eye(3, dtype=np.complex128)
    _, _, C_past, _ = assemble_nedelec_p2_full_tensor_csr(
        v,
        t,
        eps_tensor=2.5 * id3,
        inv_mu_tensor=id3,
        xi_tensor=(-0.2j) * id3,
        zeta_tensor=(0.2j) * id3,
        use_rust=True,
    )
    assert check_complex_symmetry(C_past, tol=1e-13)[0]
    _, _, C_tell, _ = assemble_nedelec_p2_full_tensor_csr(
        v,
        t,
        eps_tensor=2.5 * id3,
        inv_mu_tensor=id3,
        xi_tensor=0.25 * id3,
        zeta_tensor=0.25 * id3,
        use_rust=True,
    )
    skew_err = float(sparse.linalg.norm(C_tell + C_tell.T) / sparse.linalg.norm(C_tell))
    assert skew_err <= 1.0e-13


def test_curved_p2_full9_nonreciprocal_and_bianisotropic_vs_fp64_gold() -> None:
    """`curved_p2.rs` 9-scalar non-reciprocal/bianisotropic assembly matches FP64 gold <= 1e-13."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.010, b_m=0.008, length_m=0.012, nx=2, ny=1, nz=1)
    )
    v, t = mesh["vertices"], mesh["tets"]
    v10, t10 = build_p2_curved_geometry_nodes(v, t)
    rng = np.random.default_rng(2802)
    v10[len(v) :] += 1.5e-4 * rng.standard_normal((len(v10) - len(v), 3))
    eps9, imu9, xi9, zeta9 = _make_nonreciprocal_tensors(len(t), seed=2803)

    Kc_rs, Mc_rs, Cc_rs, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
        v10,
        t10,
        eps_tensor=eps9,
        inv_mu_tensor=imu9,
        xi_tensor=xi9,
        zeta_tensor=zeta9,
        strict_positive_det=True,
        use_rust=True,
    )
    Kc_g, Mc_g, Cc_g, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
        v10,
        t10,
        eps_tensor=eps9,
        inv_mu_tensor=imu9,
        xi_tensor=xi9,
        zeta_tensor=zeta9,
        strict_positive_det=True,
        use_rust=False,
    )
    assert float(sparse.linalg.norm(Kc_rs - Kc_g) / sparse.linalg.norm(Kc_g)) <= 1.0e-13
    assert float(sparse.linalg.norm(Mc_rs - Mc_g) / sparse.linalg.norm(Mc_g)) <= 1.0e-13
    assert float(sparse.linalg.norm(Cc_rs - Cc_g) / sparse.linalg.norm(Cc_g)) <= 1.0e-13
    is_sym, rel_asym = check_complex_symmetry(Kc_rs, tol=1e-12)
    assert not is_sym and rel_asym > 1e-2


def test_adjoint_auto_disables_reciprocal_shortcut_and_rejects_hermitian() -> None:
    """`compute_s_sensitivities_audited` unconditionally solves `A^T Y = C` when `A^T != A`."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.010, b_m=0.008, length_m=0.012, nx=2, ny=1, nz=1)
    )
    v, t = mesh["vertices"], mesh["tets"]
    eps9, imu9, xi9, zeta9 = _make_nonreciprocal_tensors(len(t), seed=2809)
    K_nr, M_nr, C_nr, n_dofs = assemble_nedelec_p2_full_tensor_csr(
        v, t, eps_tensor=eps9, inv_mu_tensor=imu9, xi_tensor=xi9, zeta_tensor=zeta9, use_rust=True
    )
    k0 = 150.0
    A = (K_nr - (k0 * k0) * M_nr + (1j * k0) * C_nr + (2.0 - 0.5j) * sparse.eye(n_dofs)).tocsr()
    rng = np.random.default_rng(2810)
    B = rng.standard_normal((n_dofs, 2)) + 1j * rng.standard_normal((n_dofs, 2))
    C = B.copy()
    dA = (-(k0 * k0) * M_nr).tocsr()

    bk = FaerSparseBackend()
    bk.factorize(A, is_complex_symmetric=False, precision="complex128")
    X = np.asarray(bk.solve(np.asfortranarray(B)), dtype=np.complex128)
    bk.close()

    # Even if caller erroneously passes is_complex_symmetric=True, hard guard must override!
    audit = compute_s_sensitivities_audited(
        A, B, C, X, dA, is_complex_symmetric=True, symmetry_tol=1e-12
    )
    assert audit["is_reciprocal"] is False
    assert audit["rel_asymmetry"] > 1e-2
    assert audit["used_reciprocal_shortcut"] is False
    assert audit["used_transposed_adjoint"] is True

    # Central FD reference on S(p) = C^T (A + p dA)^{-1} B
    step = 1e-6
    def _eval_s(delta: float) -> np.ndarray:
        bk_i = FaerSparseBackend()
        bk_i.factorize((A + delta * dA).tocsr(), is_complex_symmetric=False, precision="complex128")
        x_i = np.asarray(bk_i.solve(np.asfortranarray(B)), dtype=np.complex128)
        bk_i.close()
        return C.T @ x_i

    dS_fd = (_eval_s(step) - _eval_s(-step)) / (2.0 * step)
    rel_ok = float(np.linalg.norm(audit["dS"] - dS_fd) / np.linalg.norm(dS_fd))
    assert rel_ok < 1.0e-6

    # Negative control 1: erroneous reciprocal shortcut Y = X fails (> 1e-2)
    dS_wrong_recip = -(X.T @ (dA @ X))
    assert float(np.linalg.norm(dS_wrong_recip - dS_fd) / np.linalg.norm(dS_fd)) > 1.0e-2

    # Negative control 2: wrong Hermitian adjoint A^H Y = C fails (> 1e-2)
    bk_h = FaerSparseBackend()
    bk_h.factorize(A.conj().T.tocsr(), is_complex_symmetric=False, precision="complex128")
    y_herm = np.asarray(bk_h.solve(np.asfortranarray(C)), dtype=np.complex128)
    bk_h.close()
    dS_wrong_herm = -(y_herm.T @ (dA @ X))
    assert float(np.linalg.norm(dS_wrong_herm - dS_fd) / np.linalg.norm(dS_fd)) > 1.0e-2
