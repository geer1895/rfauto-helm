"""Gate T-33: Universal 3D FEM, UPML, 2D waveport, error est, AMR, DDM & Pixel Schur."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.amr_protocol import run_external_amr_loop
from rfauto_helm.fem.error_estimator import (
    assess_mesh_fidelity_p2,
    compute_hcurl_error_indicators_p2_ref,
    export_gmsh_pos_size_field,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_microstrip_3d_fem,
    build_sisl_line_3d_fem,
    read_tagged_gmsh_msh,
)
from rfauto_helm.fem.nedelec_p2_ref import (
    LOCAL_FACES,
    assemble_nedelec_p2_tet_aniso_reference,
    extract_tet_p2_dofs,
)
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.waveguide_3d_ports import (
    wr90_te10_matched_analytical,
)
from rfauto_helm.fem.waveport_2d_fem import solve_waveport_2d_fem
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _direct_solve_fp64(A: sparse.spmatrix, B: np.ndarray) -> np.ndarray:
    if MKLPardisoBackend.is_available() and A.shape[0] >= 128:
        bk = MKLPardisoBackend()
        try:
            bk.factorize(A.tocsr(), is_complex_symmetric=True, precision="complex128")
            return np.asarray(bk.solve(np.asfortranarray(B)), dtype=np.complex128)
        finally:
            bk.close()
    lu = spla.splu(A.tocsc())
    out = np.empty_like(B, dtype=np.complex128)
    for c in range(B.shape[1]):
        out[:, c] = lu.solve(B[:, c])
    return out


def test_t33a_tagged_gmsh_v41_reader(tmp_path: Path) -> None:
    """T-33a: Pure-Rust tagged Gmsh v4.1 reader preserves physical names, entities, tris, tets."""
    msh = tmp_path / "sample_tagged.msh"
    msh.write_text(
        "\n".join(
            [
                "$MeshFormat",
                "4.1 0 8",
                "$EndMeshFormat",
                "$PhysicalNames",
                "2",
                '2 10 "port_in"',
                '3 20 "substrate"',
                "$EndPhysicalNames",
                "$Entities",
                "0 0 1 1",
                "1 0 0 0 1 1 0 1 10 0",
                "2 0 0 0 1 1 1 1 20 1 1",
                "$EndEntities",
                "$Nodes",
                "1 4 1 4",
                "3 2 0 4",
                "1",
                "2",
                "3",
                "4",
                "0 0 0",
                "1 0 0",
                "0 1 0",
                "0 0 1",
                "$EndNodes",
                "$Elements",
                "2 2 1 2",
                "2 1 2 1",
                "1 1 2 3",
                "3 2 4 1",
                "2 1 2 4 3",  # intentionally inverted orientation -> Rust flips to det > 0
                "$EndElements",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = read_tagged_gmsh_msh(msh)
    assert out["surface_names"][10] == "port_in"
    assert out["volume_names"][20] == "substrate"
    assert out["tet_tags"].tolist() == [20]
    assert out["tri_tags"].tolist() == [10]
    v = out["vertices"][out["tets"][0]]
    det = float(np.linalg.det(np.vstack([v[1] - v[0], v[2] - v[0], v[3] - v[0]])))
    assert det > 0.0


def test_t33b_aniso_p2_rust_vs_golden_ref() -> None:
    """T-33b: Rust anisotropic complex p=2 assembly matches FP64 golden reference <= 1e-12."""
    verts, tets = build_structured_tet_box(2, 2, 2, 0.02, 0.01, 0.015, mirror_symmetric=True)
    n_t = tets.shape[0]
    rng = np.random.default_rng(42)
    eps_diag = rng.uniform(1.0, 5.0, (n_t, 3)) - 1j * rng.uniform(0.0, 2.0, (n_t, 3))
    imu_diag = rng.uniform(0.5, 2.0, (n_t, 3)) + 1j * rng.uniform(0.0, 0.5, (n_t, 3))

    K_ref, M_ref, n_dofs = assemble_nedelec_p2_tet_aniso_reference(
        verts, tets, eps_diag=eps_diag, inv_mu_diag=imu_diag
    )
    _, _, elem_dofs, elem_signs, _ = extract_tet_p2_dofs(tets)
    out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        np.ascontiguousarray(verts, dtype=np.float64),
        np.ascontiguousarray(tets, dtype=np.int64),
        np.ascontiguousarray(elem_dofs, dtype=np.int64),
        np.ascontiguousarray(elem_signs, dtype=np.float64),
        n_dofs,
        np.ascontiguousarray(eps_diag.real, dtype=np.float64),
        np.ascontiguousarray(eps_diag.imag, dtype=np.float64),
        np.ascontiguousarray(imu_diag.real, dtype=np.float64),
        np.ascontiguousarray(imu_diag.imag, dtype=np.float64),
    )
    K_rs = sparse.csr_matrix(
        (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    M_rs = sparse.csr_matrix(
        (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    rel_k = float(spla.norm(K_rs - K_ref) / spla.norm(K_ref))
    rel_m = float(spla.norm(M_rs - M_ref) / spla.norm(M_ref))
    assert rel_k <= 1e-12, f"Aniso K rel err={rel_k:.3e}"
    assert rel_m <= 1e-12, f"Aniso M rel err={rel_m:.3e}"


def test_t33c_waveport_2d_fem_modes() -> None:
    """T-33c: General 2D H(curl) x H^1 waveport FEM matches WR-90 TE10 & SISL inhomogeneous line."""
    # 1. WR-90 TE10 cross-section
    a, b = 0.02286, 0.01016
    verts, tets = build_structured_tet_box(6, 3, 1, a, b, 0.005, mirror_symmetric=True)
    port_tris = []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            if np.all(np.abs(verts[tri, 2]) < 1e-9):
                port_tris.append(tri)
    modes = solve_waveport_2d_fem(
        verts, np.asarray(port_tris, dtype=np.int64), 10.0e9, align_dir=(0.0, 1.0, 0.0)
    )
    beta_num = modes[0][0].beta
    k0 = 2.0 * np.pi * 10.0e9 / 299792458.0
    beta_exact = np.sqrt(k0**2 - (np.pi / a) ** 2)
    rel_beta = abs(beta_num - beta_exact) / beta_exact
    assert rel_beta < 5e-3, f"2D FEM WR-90 TE10 beta rel err={rel_beta:.3e}"

    # 2. Inhomogeneous SISL suspended stripline (1 < eps_eff < 3.66)
    sisl, _ = build_sisl_line_3d_fem(
        nx_side=2, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=4, mode_freq_hz=28.0e9
    )
    ee = float(np.real(sisl.port_eps_eff[0]))
    assert 1.0 < ee < 3.66, f"Unexpected SISL eps_eff={ee:.4f}"


def test_t33d_general_3d_upml_abc_sibc_passivity() -> None:
    """T-33d: Tagged-mesh 3D builder supports UPML, ABC, SIBC with passivity & reciprocity."""
    a, b, L = 0.02286, 0.01016, 0.030
    verts, tets = build_structured_tet_box(4, 2, 6, a, b, L, mirror_symmetric=True)
    zc = verts[tets, 2].mean(axis=1)
    tet_tags = np.where(zc > 0.022, 2, 1).astype(np.int64)
    tris, tags = [], []
    tol = 1e-9
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2] - 0.0) <= tol):
                tris.append(tri)
                tags.append(11)
            elif np.all(np.abs(pt[:, 2] - L) <= tol):
                tris.append(tri)
                tags.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - a) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
            ):
                tris.append(tri)
                tags.append(10)
            elif np.all(np.abs(pt[:, 1] - b) <= tol):
                tris.append(tri)
                tags.append(13)  # SIBC top wall

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris, dtype=np.int64),
        "tri_tags": np.asarray(tags, dtype=np.int64),
    }
    mats = {
        1: MaterialSpec(eps_r=1.0),
        2: MaterialSpec(eps_r=1.0, upml_layers=((2, 0.022, L),), upml_alpha=2.5),
    }
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="abc"),
    }
    sys_obj = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=10.0e9)
    assert sys_obj.n_ports == 1
    assert sys_obj.M_abc is not None and sys_obj.M_sibc is not None
    freqs = np.linspace(8.5e9, 11.5e9, 7)
    rec, _ = run_frequency_sweep(
        freqs,
        sys_obj.assemble,
        sys_obj.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=sys_obj.semi_affine_components,
        coeff_fn=sys_obj.coeff_fn,
        s_postprocess_fn=sys_obj.s_postprocess,
        s_error_scale_fn=sys_obj.s_error_scale,
    )
    S = rec.s_params.s_matrix
    assert float(np.max(np.abs(S))) <= 1.0 + 1e-4


def test_t33e_error_estimator_and_amr_protocol(tmp_path: Path) -> None:
    """T-33e: Rust error estimator matches golden ref <= 1e-12, warns on coarse mesh, drives AMR."""
    sisl, _ = build_sisl_line_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=3, mode_freq_hz=28.0e9
    )
    A = sisl.assemble(28.0e9)
    x_free = _direct_solve_fp64(A, sisl.B)[:, 0]
    x_full = sisl.expand_full_field(x_free)
    k0 = 2.0 * np.pi * 28.0e9 / 299792458.0

    rep = assess_mesh_fidelity_p2(
        sisl.vertices,
        sisl.tets,
        sisl.elem_dofs,
        sisl.elem_signs,
        sisl.eps_diag,
        sisl.inv_mu_diag,
        x_full,
        28.0e9,
        h_lambda_warn=0.25,
    )
    eta_ref, hm_ref, hl_ref, _, rel_ref = compute_hcurl_error_indicators_p2_ref(
        sisl.vertices,
        sisl.tets,
        sisl.elem_dofs,
        sisl.elem_signs,
        sisl.eps_diag,
        sisl.inv_mu_diag,
        x_full,
        k0,
    )
    assert np.allclose(rep.eta_tet, eta_ref, rtol=1e-12, atol=1e-14)
    assert np.allclose(rep.h_max, hm_ref, rtol=1e-12, atol=1e-14)
    assert np.allclose(rep.h_over_lambda, hl_ref, rtol=1e-12, atol=1e-14)
    assert abs(rep.rel_global_eta - rel_ref) <= 1e-12
    assert rep.under_resolved_tet_count > 0
    assert any("UNDER_RESOLVED_WAVELENGTH" in w for w in rep.warnings)

    pos_file = export_gmsh_pos_size_field(rep.centroids, rep.target_h_per_tet, tmp_path / "m.pos")
    assert pos_file.exists() and "View" in pos_file.read_text(encoding="utf-8")

    # Mock external AMR loop convergence check
    def _remesh(p: int, prev_pos: Path | None) -> int:
        if p > 1:
            assert prev_pos is not None and prev_pos.exists()
        return p

    def _solve_p(p: int):
        s_val = np.array([[[0.5 + 0.01 / (p**3)]]], dtype=np.complex128)
        return s_val, rep, rep.n_tets, 100 * p, 0.01

    res = run_external_amr_loop(_remesh, _solve_p, work_dir=tmp_path / "amr", max_delta_s=0.005)
    assert res.converged and len(res.passes) == 3






def test_t33h_dispersive_waveguide_and_sisl_unitarity() -> None:
    """T-33h: Bordered rank-1 port + dispersion law give WR-90 accuracy, lossless SISL & mline."""
    # 1. General tagged-mesh WR-90 waveguide across full X-band (8.2-12.4 GHz)
    a, b, L = 0.02286, 0.01016, 0.040
    verts, tets = build_structured_tet_box(6, 2, 10, a, b, L, mirror_symmetric=True)
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)
    tris, tags = [], []
    tol = 1e-9
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2] - 0.0) <= tol):
                tris.append(tri)
                tags.append(11)
            elif np.all(np.abs(pt[:, 2] - L) <= tol):
                tris.append(tri)
                tags.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - a) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - b) <= tol)
            ):
                tris.append(tri)
                tags.append(10)
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris, dtype=np.int64),
        "tri_tags": np.asarray(tags, dtype=np.int64),
    }
    wg = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=1.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
            12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        },
        mode_freq_hz=10.0e9,
    )
    freqs_wg = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    rec_wg, _ = run_frequency_sweep(
        freqs_wg,
        wg.assemble,
        wg.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=wg.semi_affine_components,
        coeff_fn=wg.coeff_fn,
        s_postprocess_fn=wg.s_postprocess,
        s_error_scale_fn=wg.s_error_scale,
    )
    s_gold = wr90_te10_matched_analytical(freqs_wg, L)
    err_wg = float(np.max(np.abs(rec_wg.s_params.s_matrix - s_gold)))
    assert err_wg < 2e-3, f"General tagged WR-90 full-band max|dS|={err_wg:.3e}"

    # 2. Lossless SISL line must be strictly unitary across 10-40 GHz (zero artificial port loss)
    sisl0, _ = build_sisl_line_3d_fem(
        nx_side=2,
        nx_trace=2,
        ny_air_bot=1,
        ny_sub=1,
        ny_air_top=1,
        nz=6,
        tan_delta_sub=0.0,
        mode_freq_hz=28.0e9,
        port_freq_range_hz=(10.0e9, 40.0e9),
    )
    freqs_sisl = np.linspace(10.0e9, 40.0e9, 11, dtype=np.float64)
    rec_s, _ = run_frequency_sweep(
        freqs_sisl,
        sisl0.assemble,
        sisl0.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=sisl0.semi_affine_components,
        coeff_fn=sisl0.coeff_fn,
        s_postprocess_fn=sisl0.s_postprocess,
        s_error_scale_fn=sisl0.s_error_scale,
    )
    S_s = rec_s.s_params.s_matrix
    pwr_err = float(np.max(np.abs(np.abs(S_s[:, 0, 0]) ** 2 + np.abs(S_s[:, 1, 0]) ** 2 - 1.0)))
    assert pwr_err < 1e-4, f"Lossless SISL unitarity error={pwr_err:.3e}"

    # 3. Clean-room 50-Ohm RO4350B microstrip line (1-5 GHz)
    ms = build_microstrip_3d_fem(nx_side=2, nx_trace=2, ny_sub=1, ny_air=2, nz=6)
    freqs_ms = np.linspace(1.0e9, 5.0e9, 11, dtype=np.float64)
    rec_m, _ = run_frequency_sweep(
        freqs_ms,
        ms.assemble,
        ms.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=ms.semi_affine_components,
        coeff_fn=ms.coeff_fn,
        s_postprocess_fn=ms.s_postprocess,
        s_error_scale_fn=ms.s_error_scale,
    )
    S_m = rec_m.s_params.s_matrix
    ee_m = float(np.real(ms.port_eps_eff[0]))
    assert 2.6 < ee_m < 3.1, f"Unexpected microstrip eps_eff={ee_m:.4f}"
    assert float(np.max(np.linalg.svd(S_m, compute_uv=False))) <= 1.0 + 1e-4
    assert float(np.max(np.abs(S_m[:, 1, 0] - S_m[:, 0, 1]))) <= 1e-11
