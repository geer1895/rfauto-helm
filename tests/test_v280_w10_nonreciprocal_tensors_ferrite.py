"""Wave W10 (`2.8.0` / `C-280-1`) tests:
1. Full 9-scalar non-reciprocal & bianisotropic tensors (Polder ferrite / chiral Pasteur /
   Tellegen) across `assembly_p2.rs`, `curved_p2.rs`, and `nedelec_p3.rs` (including unsymmetric
   6x6 interior-bubble static condensation) verified to `<= 1e-13` vs pure-NumPy FP64 gold;
2. Mandatory non-reciprocal detection (`||A - A^T||_F / ||A||_F > 1e-12`) auto-disabling
   reciprocal shortcuts and solving explicit non-conjugate transposed adjoint `A^T Y = C`;
3. True 3D full-wave `p=2` magnetized Polder ferrite Y-junction circulator benchmark
   (`S21 ~ 0 dB`, reverse isolation `< -18 dB`, strict passivity `sigma_max <= 1 + 1e-4`,
   exact bias reversal `S(-H0) == S(+H0)^T`, and exact non-reciprocal transposed adjoint `< 1e-6`
   vs centered FD with wrong-reciprocal-shortcut negative control `> 1e-2`).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_full_tensor_csr,
    build_p2_curved_geometry_nodes,
)
from rfauto_helm.fem.devices.ferrite_circulator import (
    build_ferrite_circulator_3d_fem,
    build_ferrite_circulator_3port,
    compute_ferrite_circulator_3d_adjoint,
    polder_permeability_tensor,
)
from rfauto_helm.fem.nedelec_p2_ref import (
    assemble_nedelec_p2_full_tensor_csr,
    assemble_nedelec_p2_full_tensor_reference,
    extract_tet_p2_dofs,
)
from rfauto_helm.fem.nedelec_p3 import (
    assemble_nedelec_p3_condensed_full_tensor,
    assemble_nedelec_p3_condensed_full_tensor_ref,
)
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.solver.adjoint import compute_s_sensitivities_audited
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep


def _make_nonreciprocal_tensors(
    n_tets: int, seed: int = 280
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pold = polder_permeability_tensor(10.0e9, h0_a_per_m=63_662.0, ms_a_per_m=95_493.0)
    eps9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    imu9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    xi9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    zeta9 = np.zeros((n_tets, 3, 3), dtype=np.complex128)
    for e in range(n_tets):
        eps9[e] = np.diag([14.0 - 0.1j, 13.5 - 0.08j, 14.5 - 0.05j]) + 0.2 * (
            rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        )
        imu9[e] = pold["inv_mu_tensor"] + 0.03 * (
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


def test_nedelec_p3_full9_unsymmetric_static_condensation_vs_fp64_gold() -> None:
    """`nedelec_p3.rs` 9-scalar unsymmetric bubble condensation matches FP64 gold <= 1e-13."""
    mesh, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.010, b_m=0.008, length_m=0.012, nx=1, ny=1, nz=1)
    )
    v, t = mesh["vertices"], mesh["tets"]
    eps9, imu9, xi9, zeta9 = _make_nonreciprocal_tensors(len(t), seed=2804)
    k0 = 2.0 * np.pi * 10.0e9 / 299_792_458.0

    op_rs = assemble_nedelec_p3_condensed_full_tensor(
        v,
        t,
        k0,
        eps_tensor=eps9,
        inv_mu_tensor=imu9,
        xi_tensor=xi9,
        zeta_tensor=zeta9,
        use_rust=True,
    )
    op_g = assemble_nedelec_p3_condensed_full_tensor_ref(
        v, t, k0, eps_tensor=eps9, inv_mu_tensor=imu9, xi_tensor=xi9, zeta_tensor=zeta9
    )
    err_acc = float(
        sparse.linalg.norm(op_rs.A_condensed - op_g.A_condensed)
        / sparse.linalg.norm(op_g.A_condensed)
    )
    assert err_acc <= 1.0e-13

    assert op_rs.bubble_aei is not None
    aei_rs = np.asarray(op_rs.bubble_aei)
    aei_g = np.asarray(op_g.bubble_aei)
    aie_rs = np.asarray(op_rs.bubble_aie)
    assert float(np.linalg.norm(aei_rs - aei_g) / np.linalg.norm(aei_g)) <= 1.0e-13
    # Non-reciprocal element blocks must NOT satisfy A_ei == A_ie^T
    assert float(np.linalg.norm(aei_rs - np.swapaxes(aie_rs, 1, 2)) / np.linalg.norm(aei_rs)) > 0.05

    is_sym, rel_asym = check_complex_symmetry(op_rs.A_condensed, tol=1e-12)
    assert not is_sym and rel_asym > 1e-2

    # Verify both primal and transposed-adjoint bubble recovery execute cleanly
    rng = np.random.default_rng(2805)
    x_sk = rng.standard_normal(op_rs.n_skeleton_dofs) + 1j * rng.standard_normal(
        op_rs.n_skeleton_dofs
    )
    bub_fwd = op_rs.recover_interior_bubbles(x_sk)
    bub_adj = op_rs.recover_adjoint_interior_bubbles(x_sk)
    assert len(bub_fwd) == len(t) and len(bub_adj) == len(t)
    # Because A_ei != A_ie^T and A_ii != A_ii^T, primal vs adjoint recovered bubbles differ!
    assert float(np.linalg.norm(bub_fwd[0] - bub_adj[0])) > 1e-6

    # Verify _P3StaticCondSweepPlugin honestly reports is_complex_symmetric=False
    rhs = np.zeros((op_rs.n_skeleton_dofs, 1), dtype=np.complex128)
    rhs[0, 0] = 1.0
    _, acc = run_unified_frequency_sweep(
        method="p3_static_cond",
        target={
            "assemble_p3": lambda _f: op_rs,
            "rhs": rhs,
            "obs": rhs,
        },
        freqs_hz=np.array([10.0e9], dtype=np.float64),
    )
    assert acc.is_complex_symmetric is False


def test_adjoint_auto_disables_reciprocal_shortcut_and_rejects_hermitian() -> None:
    """`compute_s_sensitivities_audited` unconditionally solves `A^T Y = C` when `A^T != A`."""
    circ = build_ferrite_circulator_3d_fem(f0_hz=10.0e9, n_sectors=12, n_radial=2, n_z=1)
    sol = circ.solve_at_freq()
    A = sol["A"]
    B = sol["B"]
    C = sol["C_obs"]
    X = sol["X"]
    k0 = sol["k0"]

    # Derivative wrt eps_r
    zero3 = np.zeros((3, 3), dtype=np.complex128)
    d_eps = complex(1.0, -circ.tan_delta) * np.eye(3, dtype=np.complex128)
    _, dM_tot, _, _ = assemble_nedelec_p2_full_tensor_csr(
        circ.vertices, circ.tets, eps_tensor=d_eps, inv_mu_tensor=zero3, use_rust=True
    )
    dA = (-(k0 * k0) * dM_tot[circ.free_dofs][:, circ.free_dofs]).tocsr()

    # Even if caller erroneously passes is_complex_symmetric=True, hard guard must override!
    audit = compute_s_sensitivities_audited(
        A, B, C, X, dA, is_complex_symmetric=True, symmetry_tol=1e-12
    )
    assert audit["is_reciprocal"] is False
    assert audit["rel_asymmetry"] > 1e-2
    assert audit["used_reciprocal_shortcut"] is False
    assert audit["used_transposed_adjoint"] is True

    # Central FD reference
    step = 1e-4
    sp = circ.solve_at_freq(eps_r=circ.eps_r + step)["S"]
    sm = circ.solve_at_freq(eps_r=circ.eps_r - step)["S"]
    dS_fd = (sp - sm) / (2.0 * step)
    rel_ok = float(np.linalg.norm(audit["dS"] - dS_fd) / np.linalg.norm(dS_fd))
    assert rel_ok < 1.0e-6

    # Negative control 1: erroneous reciprocal shortcut Y = X / (2j*k0*y_port) fails (> 1e-2)
    y_wrong = X / (2j * k0 * circ.y_port)
    dS_wrong_recip = -(y_wrong.T @ (dA @ X))
    assert float(np.linalg.norm(dS_wrong_recip - dS_fd) / np.linalg.norm(dS_fd)) > 1.0e-2

    # Negative control 2: wrong Hermitian adjoint A^H Y = C (not A^T Y = C) fails (> 1e-2)
    bk = FaerSparseBackend()
    bk.factorize(A.conj().T.tocsc(), is_complex_symmetric=False, precision="complex128")
    y_herm = np.asarray(bk.solve(np.asfortranarray(C, dtype=np.complex128)), dtype=np.complex128)
    bk.close()
    dS_wrong_herm = -(y_herm.T @ (dA @ X))
    assert float(np.linalg.norm(dS_wrong_herm - dS_fd) / np.linalg.norm(dS_fd)) > 1.0e-2


def test_ferrite_circulator_3d_fullwave_polder_circulation_and_bias_reversal() -> None:
    """True 3D Polder ferrite Y-junction circulator: S21~0 dB, isolation<-18 dB, bias flip exact."""
    circ = build_ferrite_circulator_3d_fem(f0_hz=10.0e9, n_sectors=18, n_radial=3, n_z=1)
    assert len(circ.tets) >= 200
    assert circ.n_free_dofs >= 1000

    # Verify positive Jacobian on every 3D tetrahedron
    v = circ.vertices
    t = circ.tets
    e1 = v[t[:, 1]] - v[t[:, 0]]
    e2 = v[t[:, 2]] - v[t[:, 0]]
    e3 = v[t[:, 3]] - v[t[:, 0]]
    dets = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
    assert int(np.sum(dets <= 0.0)) == 0

    sol_pos = circ.solve_at_freq()
    S_pos = sol_pos["S"]
    assert sol_pos["is_reciprocal"] is False
    assert sol_pos["rel_asymmetry"] > 1e-2
    assert sol_pos["sigma_max"] <= 1.0 + 1.0e-4  # Strict passivity, zero clamping!
    assert abs(S_pos[1, 0] - S_pos[0, 1]) > 0.8

    # Forward path 1 -> 2 -> 3 -> 1 near 0 dB
    assert sol_pos["s21_db"] >= -1.5
    assert sol_pos["s32_db"] >= -1.5
    assert sol_pos["s13_db"] >= -1.5
    # Reverse isolation & port return loss strictly < -18 dB
    assert sol_pos["s12_db"] < -18.0
    assert sol_pos["s23_db"] < -18.0
    assert sol_pos["s31_db"] < -18.0
    assert sol_pos["s11_db"] < -18.0

    # Exact C_3 rotational symmetry across all 3 ports
    assert abs(S_pos[1, 0] - S_pos[2, 1]) < 1e-10
    assert abs(S_pos[2, 1] - S_pos[0, 2]) < 1e-10
    assert abs(S_pos[0, 1] - S_pos[1, 2]) < 1e-10

    # Bias reversal +H0 -> -H0 must EXACTLY transpose S (1->3->2->1 circulation!)
    sol_neg = circ.solve_at_freq(h0_a_per_m=-circ.h0_a_per_m)
    assert float(np.max(np.abs(sol_neg["S"] - S_pos.T))) < 1e-11
    assert sol_neg["s12_db"] >= -1.5
    assert sol_neg["s21_db"] < -18.0
    assert sol_neg["sigma_max"] <= 1.0 + 1.0e-4

    # Legacy 12-DOF ring junction stays 100% backward compatible
    legacy = build_ferrite_circulator_3port(12)
    s_leg = legacy.solve_sparam(np.array([10.0e9]))
    assert s_leg.shape == (1, 3, 3)
    assert abs(s_leg[0, 1, 0] - s_leg[0, 0, 1]) > 0.1


def test_ferrite_circulator_3d_nonreciprocal_transposed_adjoint_vs_fd() -> None:
    """3D ferrite adjoint wrt H0, kappa & eps_r matches FD < 1e-6 (wrong shortcut > 1e-2)."""
    circ = build_ferrite_circulator_3d_fem(f0_hz=10.0e9, n_sectors=18, n_radial=3, n_z=1)
    sol0 = circ.solve_at_freq()

    for pname, step in (("h0_a_per_m", 10.0), ("kappa", 1.0e-5), ("eps_r", 1.0e-4)):
        adj = compute_ferrite_circulator_3d_adjoint(circ, param=pname)
        assert adj["is_reciprocal"] is False
        assert adj["used_transposed_adjoint"] is True
        assert adj["used_reciprocal_shortcut"] is False

        if pname == "h0_a_per_m":
            sp = circ.solve_at_freq(h0_a_per_m=circ.h0_a_per_m + step)["S"]
            sm = circ.solve_at_freq(h0_a_per_m=circ.h0_a_per_m - step)["S"]
        elif pname == "eps_r":
            sp = circ.solve_at_freq(eps_r=circ.eps_r + step)["S"]
            sm = circ.solve_at_freq(eps_r=circ.eps_r - step)["S"]
        else:
            pold = sol0["polder"]
            mu0, kap0 = pold["mu"], pold["kappa"]

            def _solve_k(kap_val: complex, mu_val: complex = mu0) -> np.ndarray:
                det_xy = mu_val * mu_val - kap_val * kap_val
                imu = np.array(
                    [
                        [mu_val / det_xy, 1j * kap_val / det_xy, 0.0],
                        [-1j * kap_val / det_xy, mu_val / det_xy, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.complex128,
                )
                asm = circ.assemble_operator(inv_mu_override=imu)
                bk = FaerSparseBackend()
                bk.factorize(asm["A"].tocsc(), is_complex_symmetric=False, precision="complex128")
                X_k = np.asarray(
                    bk.solve(np.asfortranarray(asm["B"], dtype=np.complex128)), dtype=np.complex128
                )
                bk.close()
                return asm["C_obs"].T @ X_k - np.eye(3, dtype=np.complex128)

            sp = _solve_k(kap0 + step)
            sm = _solve_k(kap0 - step)

        dS_fd = (sp - sm) / (2.0 * step)
        rel_ok = float(np.linalg.norm(adj["dS"] - dS_fd) / np.linalg.norm(dS_fd))
        rel_bad = float(
            np.linalg.norm(adj["dS_wrong_reciprocal"] - dS_fd) / np.linalg.norm(dS_fd)
        )
        assert rel_ok < 1.0e-6, f"Adjoint {pname} rel_err {rel_ok} >= 1e-6"
        assert rel_bad > 1.0e-2, f"Wrong reciprocal shortcut {pname} should fail ({rel_bad})"


def test_v280_version_alignment_and_w10_hygiene() -> None:
    """Verify Python/Rust >= 2.8 alignment, zero .vdot(, and zero Windows drive literals in W10."""
    from rfauto_helm.cli import _normalize_version_pep440

    parts = [int(p) for p in rfauto_helm.__version__.split(".")[:2]]
    assert tuple(parts) >= (2, 8)
    assert _normalize_version_pep440(str(_helm_core.core_version())) == _normalize_version_pep440(
        rfauto_helm.__version__
    )

    repo_root = Path(__file__).resolve().parents[1]
    w10_files = [
        repo_root / "crates" / "helm_core" / "src" / "assembly_p2.rs",
        repo_root / "crates" / "helm_core" / "src" / "curved_p2.rs",
        repo_root / "crates" / "helm_core" / "src" / "nedelec_p3.rs",
        repo_root / "python" / "rfauto_helm" / "fem" / "nedelec_p2_ref.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "curved_tet_p2.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "nedelec_p3.py",
        repo_root / "python" / "rfauto_helm" / "fem" / "devices" / "ferrite_circulator.py",
        repo_root / "python" / "rfauto_helm" / "solver" / "adjoint.py",
    ]
    drive_re = re.compile(r"[A-Za-z]:\\")
    for p in w10_files:
        txt = p.read_text(encoding="utf-8")
        if p.suffix == ".py":
            tree = ast.parse(txt)
            vdot_nodes = [
                n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "vdot"
            ]
            assert not vdot_nodes, f"Forbidden .vdot AST access found in {p.name}"
        else:
            assert ".vdot(" not in txt, f"Forbidden .vdot( found in {p.name}"
        assert drive_re.search(txt) is None, f"Windows drive literal found in {p.name}"
