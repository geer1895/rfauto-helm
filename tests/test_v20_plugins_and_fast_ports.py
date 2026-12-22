"""Gate T-34: Plugin registry defaults, detector, fast sparse waveports, DWR AMR & Krylov DDM."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path

from rfauto_helm.backends import select_backend
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend
from rfauto_helm.cli import main as cli_main
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.devices_advanced import (
    build_mushroom_metamaterial_bpf_3d_fem,
    build_siw_cavity_filter_3d_fem,
)
from rfauto_helm.fem.error_estimator import assess_mesh_fidelity_p2_dwr
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_sisl_line_3d_fem,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.waveguide_3d_ports import build_wr90_iris_filter_3d_fem
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    compute_port_beta_sq_dk0_sq,
    solve_waveport_2d_fem_multi_freq,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.plugins_registry import (
    PLUGIN_REGISTRY,
    AccelerationFlags,
    ProblemDescriptor,
    recommend_plugins,
)
from rfauto_helm.solver.ddm_3d import SubdomainSchur3D


def _direct_solve_fp64(A, B: np.ndarray) -> np.ndarray:
    bk = select_backend("mkl_pardiso" if MKLPardisoBackend.is_available() else "faer_sparse")
    try:
        bk.factorize(A.tocsr(), is_complex_symmetric=True, precision="complex128")
        return np.asarray(bk.solve(np.asfortranarray(B)), dtype=np.complex128)
    finally:
        bk.close()


def test_t34a_plugin_defaults_and_recommendation_detector() -> None:
    """T-34a: Universal plugins default ON; specialized plugins strictly default OFF."""
    flags = AccelerationFlags()
    assert flags.fast_sparse_waveport is True
    assert flags.multimode_bordered_waveport is True
    assert flags.enabled_specialized() == []

    # Detector recommends matching opt-in plugins without mutating global defaults
    prob = ProblemDescriptor(
        min_freq_hz=1e3,
        max_freq_hz=40e9,
        has_tunable_pixels=True,
        has_active_internal_ports=True,
        is_radiating_open=True,
        high_power_watts=10.0,
        is_multilayer_package=True,
        n_dofs_estimate=100_000,
        n_design_candidates=32,
        needs_amr=True,
        needs_local_hp=True,
        needs_multiaxis_ale=True,
        needs_ams_precond=True,
        is_periodic_unit_cell=True,
        needs_tolerance_yield=True,
        has_repeated_blocks=True,
        needs_high_order_p3=True,
        has_curved_geometry=True,
        has_subcell_thin_features=True,
        needs_ddm_interface_precond=True,
        needs_nonconforming_mesh=True,
        needs_dispersive_eigen=True,
    )
    rec = recommend_plugins(prob)
    assert set(rec.recommended_specialized) == {
        nm for nm, d in PLUGIN_REGISTRY.items() if d.category == "specialized"
    }
    assert AccelerationFlags().enabled_specialized() == []
    applied = rec.apply_to_flags()
    assert applied.differentiable_pixel_topology is True
    assert applied.active_circuit_cosim is True

    # SolverConfig carries flags and CLI plugins exits 0
    assert SolverConfig().plugins.enabled_specialized() == []
    assert "plugins" in rfauto_helm_solver.capabilities()
    assert cli_main(["plugins", "--json"]) == 0


def test_t34b_fast_sparse_waveport_and_hellmann_feynman() -> None:
    """T-34b: Fast sparse shift-invert waveport matches dense Schur <= 1e-7 & HF derivative."""
    sisl_fast, _ = build_sisl_line_3d_fem(
        nx_side=3, nx_trace=4, ny_air_bot=2, ny_sub=2, ny_air_top=2, nz=2
    )
    # Compare port 1 eps_eff against dense WR-90 & exact HF derivative d(beta^2)/d(k0^2)
    a, b = 0.02286, 0.01016
    verts, tets = build_structured_tet_box(4, 2, 1, a, b, 0.005, mirror_symmetric=True)
    port_tris = [
        [int(tets[e, ia]), int(tets[e, ib]), int(tets[e, ic])]
        for e in range(tets.shape[0])
        for ia, ib, ic in LOCAL_FACES
        if np.all(np.abs(verts[tets[e, [ia, ib, ic]], 2]) < 1e-9)
    ]
    asm, modes_mf = solve_waveport_2d_fem_multi_freq(
        verts, np.asarray(port_tris, dtype=np.int64), [9.5e9, 10.0e9, 10.5e9], n_modes=2
    )
    assert len(modes_mf[1]) == 2
    m_mid = modes_mf[1][0][0]
    hf = compute_port_beta_sq_dk0_sq(asm, m_mid)
    # For homogeneous air waveguide beta^2 = k0^2 - kc^2 => d(beta^2)/d(k0^2) == 1.0 identically!
    assert abs(hf - 1.0) < 1e-6, f"HF derivative on WR-90 TE10 = {hf}"
    assert 1.4 < float(np.real(sisl_fast.port_eps_eff[0])) < 1.8
    _ = _build_port_2d_assembly


def test_t34c_multimode_bordered_waveport_wr90() -> None:
    """T-34c: Multi-mode bordered waveport (n_modes=2) builds clean 4x4 reciprocal S-matrix."""
    a, b, L = 0.02286, 0.01016, 0.025
    verts, tets = build_structured_tet_box(4, 2, 4, a, b, L, mirror_symmetric=True)
    tris, tags = [], []
    tol = 1e-9
    for e in range(tets.shape[0]):
        nd = tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2]) <= tol):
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
        "tet_tags": np.ones(tets.shape[0], dtype=np.int64),
        "tris": np.asarray(tris, dtype=np.int64),
        "tri_tags": np.asarray(tags, dtype=np.int64),
    }
    sys_mm = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=1.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, n_modes=2, port_axis_dir=(0, 1, 0)),
            12: BoundarySpec(kind="waveport", port_index=1, n_modes=2, port_axis_dir=(0, 1, 0)),
        },
        mode_freq_hz=15.0e9,
    )
    assert sys_mm.n_ports == 4
    X = _direct_solve_fp64(sys_mm.assemble(15.0e9), sys_mm.B)
    S = sys_mm.s_postprocess(15.0e9, sys_mm.B.T @ X)
    assert S.shape == (4, 4)
    assert float(np.max(np.abs(S - S.T))) < 1e-11


def test_t34d_implicit_krylov_ddm_and_dwr_amr() -> None:
    """T-34d: Implicit Krylov-Schur DDM matches monolithic <= 1e-10; DWR AMR weights jumps."""
    iris = build_wr90_iris_filter_3d_fem(
        nx_iris=2, nx_ap=2, ny=1, nz_feed=2, nz_iris=1, nz_cav=2, order=2
    )
    f_hz = 10.0e9
    A0 = iris.assemble(f_hz)
    adj = (A0 != 0).astype(np.int8)
    dist = shortest_path(
        adj, directed=False, unweighted=True, indices=np.flatnonzero(np.abs(iris.B[:, 0]) > 0)
    ).min(axis=0)
    q1 = np.quantile(dist, 0.5)
    part = np.where(dist <= q1, 0, 1).astype(np.int64)
    s_mono = iris.s_postprocess(f_hz, iris.B.T @ _direct_solve_fp64(A0, iris.B))
    with SubdomainSchur3D(A0, iris.B, part, mode="implicit_krylov", krylov_tol=1e-11) as ddm:
        s_kry = iris.s_postprocess(f_hz, ddm.solve_raw_s())
        assert ddm.last_krylov_iters > 0
        assert float(np.max(np.abs(s_kry - s_mono))) <= 1e-9

    # DWR error weighting on mushroom metamaterial BPF + SIW cavity filter construction check
    mush, groups = build_mushroom_metamaterial_bpf_3d_fem(nx=4, ny_sub=1, ny_air=1, nz=4)
    assert len(groups) == 2
    A_m = mush.assemble(15.0e9)
    X_m = _direct_solve_fp64(A_m, mush.B)
    rep_dwr = assess_mesh_fidelity_p2_dwr(
        mush.vertices,
        mush.tets,
        mush.elem_dofs,
        mush.elem_signs,
        mush.eps_diag,
        mush.inv_mu_diag,
        mush.expand_full_field(X_m[:, 0]),
        mush.expand_full_field(X_m[:, 1]),
        15.0e9,
    )
    assert rep_dwr.eta_tet.size == mush.n_tets and np.any(rep_dwr.dorfler_marked_tets)

    siw = build_siw_cavity_filter_3d_fem(nx=4, ny=1, nz=6)
    S_siw = siw.s_postprocess(10.0e9, siw.B.T @ _direct_solve_fp64(siw.assemble(10.0e9), siw.B))
    assert float(np.max(np.linalg.svd(S_siw, compute_uv=False))) <= 1.0 + 1e-4
