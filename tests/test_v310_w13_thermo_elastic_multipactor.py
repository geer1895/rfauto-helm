"""W13 (v3.1.0 / C-310-1): 3D P2 thermo-elastic FEA, transient/rad/CHT & Multipactor/Paschen."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.fem.curved_tet_p2 import build_p2_curved_geometry_nodes
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.multiphysics.electro_thermal import (
    ElectroThermalCoupler,
    solve_radiation_thermal,
    solve_steady_state_thermal,
    solve_transient_thermal,
)
from rfauto_helm.multiphysics.multipactor import (
    PASCHEN_GASES,
    SEY_MATERIALS,
    eval_paschen_breakdown_voltage,
    eval_vaughan_sey,
    evaluate_multipactor_and_corona,
    extract_3d_p2_peak_efield,
    find_paschen_minimum,
    find_sey_crossovers,
)
from rfauto_helm.multiphysics.thermo_elastic_p2 import (
    assemble_thermo_elastic_p2,
    assemble_thermo_elastic_p2_gold_ref,
    eval_thermo_elastic_p2_stress,
    solve_thermo_elastic_p2,
)
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_w13_p2_thermo_elastic_rust_vs_fp64_gold() -> None:
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, 10.0e-3, 3),
        np.linspace(0.0, 8.0e-3, 3),
        np.linspace(0.0, 6.0e-3, 3),
    )
    v10, t10 = build_p2_curved_geometry_nodes(verts, tets)
    rng = np.random.default_rng(1301)
    n_t = int(t10.shape[0])
    e_pa = rng.uniform(70.0e9, 130.0e9, size=n_t)
    nu = rng.uniform(0.24, 0.36, size=n_t)
    alpha = rng.uniform(1.0e-5, 2.5e-5, size=n_t)
    dt_nodes = 20.0 + 40.0 * (v10[:, 0] / 10.0e-3) + 15.0 * (v10[:, 2] / 6.0e-3) ** 2

    K_rs, f_rs, bk = assemble_thermo_elastic_p2(v10, t10, e_pa, nu, alpha, dt_nodes, use_rust=True)
    K_py, f_py = assemble_thermo_elastic_p2_gold_ref(v10, t10, e_pa, nu, alpha, dt_nodes)
    assert bk == "rust_rayon"

    k_err = float(np.linalg.norm((K_rs - K_py).toarray()) / np.linalg.norm(K_py.toarray()))
    f_err = float(np.linalg.norm(f_rs - f_py) / np.linalg.norm(f_py))
    sym_err = float(np.linalg.norm((K_rs - K_rs.T).toarray()) / np.linalg.norm(K_rs.toarray()))
    assert k_err <= 1e-13, f"Rust vs Gold K_el error too large: {k_err}"
    assert f_err <= 1e-13, f"Rust vs Gold f_th error too large: {f_err}"
    assert sym_err <= 1e-14, f"K_el asymmetry too large: {sym_err}"

    # Verify Rust vs Python stress evaluation parity
    u_test = rng.standard_normal(3 * v10.shape[0]) * 1e-6
    s_rs = eval_thermo_elastic_p2_stress(
        v10, t10, e_pa, nu, alpha, dt_nodes, u_test, use_rust=True
    )
    s_py = eval_thermo_elastic_p2_stress(
        v10, t10, e_pa, nu, alpha, dt_nodes, u_test, use_rust=False
    )
    sig_err = float(
        np.linalg.norm(s_rs["stress_voigt_pa"] - s_py["stress_voigt_pa"])
        / np.linalg.norm(s_py["stress_voigt_pa"])
    )
    vm_err = float(
        np.linalg.norm(s_rs["von_mises_elem_max_mpa"] - s_py["von_mises_elem_max_mpa"])
        / np.linalg.norm(s_py["von_mises_elem_max_mpa"])
    )
    assert sig_err <= 1e-13
    assert vm_err <= 1e-13


def test_w13_p2_thermo_elastic_analytical_free_and_constrained_benchmarks() -> None:
    lx, ly, lz = 10.0e-3, 8.0e-3, 6.0e-3
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, lx, 3),
        np.linspace(0.0, ly, 3),
        np.linspace(0.0, lz, 3),
    )
    E_pa = 117.0e9
    nu = 0.34
    alpha = 1.7e-5
    dT = 80.0
    dt_p1 = np.full(verts.shape[0], dT, dtype=np.float64)

    # Benchmark 1: Free uniform thermal expansion (only 6 rigid-body modes removed)
    res_free = solve_thermo_elastic_p2(
        verts,
        tets,
        dt_p1,
        youngs_modulus_pa=E_pa,
        poisson_ratio=nu,
        alpha_cte_per_c=alpha,
        t_ambient_c=25.0,
    )
    assert res_free.converged and res_free.backend == "rust_rayon"
    p0 = res_free.verts10[res_free.anchor_node]
    u_exact = alpha * dT * (res_free.verts10 - p0[np.newaxis, :])
    u_rel_err = float(
        np.linalg.norm(res_free.displacement_nodes_m - u_exact) / np.linalg.norm(u_exact)
    )
    assert u_rel_err < 1e-12, f"Free expansion displacement error: {u_rel_err}"
    assert res_free.von_mises_max_mpa < 1e-9, (
        f"Free expansion spurious stress: {res_free.von_mises_max_mpa} MPa"
    )

    # Benchmark 2a: Uniaxially constrained along Z (u_z = 0 on z=0 & z=lz, free lateral x,y)
    v10, t10 = build_p2_curved_geometry_nodes(verts, tets)
    tol = 1e-9
    z_faces = np.flatnonzero((v10[:, 2] <= tol) | (v10[:, 2] >= lz - tol))
    # Fix u_z = 0 on both z faces + remove 3 in-plane xy rigid-body modes cleanly
    n0 = int(np.flatnonzero((v10[:, 0] <= tol) & (v10[:, 1] <= tol) & (v10[:, 2] <= tol))[0])
    n1 = int(np.flatnonzero((v10[:, 0] >= lx - tol) & (v10[:, 1] <= tol) & (v10[:, 2] <= tol))[0])
    d_dofs = list(3 * z_faces + 2) + [3 * n0, 3 * n0 + 1, 3 * n1 + 1]
    res_uni = solve_thermo_elastic_p2(
        verts,
        tets,
        dt_p1,
        youngs_modulus_pa=E_pa,
        poisson_ratio=nu,
        alpha_cte_per_c=alpha,
        dirichlet_dofs=np.asarray(sorted(set(d_dofs)), dtype=np.int64),
        verts10=v10,
        tets10=t10,
    )
    sig_zz_exact_pa = -E_pa * alpha * dT
    sig_zz_rel = float(
        np.max(np.abs(res_uni.stress_voigt_pa[:, 2] - sig_zz_exact_pa)) / abs(sig_zz_exact_pa)
    )
    vm_uni_exact_mpa = abs(sig_zz_exact_pa) * 1e-6
    vm_uni_rel = abs(res_uni.von_mises_max_mpa - vm_uni_exact_mpa) / vm_uni_exact_mpa
    assert sig_zz_rel < 1e-10, f"Uniaxial sigma_zz error: {sig_zz_rel}"
    assert vm_uni_rel < 1e-10, f"Uniaxial von Mises error: {vm_uni_rel}"

    # Benchmark 2b: Fully constrained hydrostatic thermal block (all u = 0 on all 6 faces)
    on_bnd = np.flatnonzero(
        (v10[:, 0] <= tol)
        | (v10[:, 0] >= lx - tol)
        | (v10[:, 1] <= tol)
        | (v10[:, 1] >= ly - tol)
        | (v10[:, 2] <= tol)
        | (v10[:, 2] >= lz - tol)
    )
    res_hyd = solve_thermo_elastic_p2(
        verts,
        tets,
        dt_p1,
        youngs_modulus_pa=E_pa,
        poisson_ratio=nu,
        alpha_cte_per_c=alpha,
        fixed_nodes=on_bnd,
        verts10=v10,
        tets10=t10,
    )
    sig_h_exact_pa = -(E_pa / (1.0 - 2.0 * nu)) * alpha * dT
    hyd_err = float(
        np.max(np.abs(res_hyd.stress_voigt_pa[:, :3] - sig_h_exact_pa)) / abs(sig_h_exact_pa)
    )
    assert hyd_err < 1e-10, f"Hydrostatic thermal stress error: {hyd_err}"
    assert res_hyd.von_mises_max_mpa < 1e-9


def test_w13_transient_radiation_and_cht_thermal_solvers() -> None:
    # 1. Transient Backward-Euler lumped convective cooling (Biot << 1)
    L = 0.01  # 10 mm cube of high-conductivity copper (Bi = h*L/k = 20*0.01/400 = 5e-4 << 1)
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, L, 3), np.linspace(0.0, L, 3), np.linspace(0.0, L, 3)
    )
    tol = 1e-9
    outer_tris = []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if any(
                np.all(np.abs(pt[:, ax]) <= tol) or np.all(np.abs(pt[:, ax] - L) <= tol)
                for ax in range(3)
            ):
                outer_tris.append(tri)
    conv_tris = np.asarray(outer_tris, dtype=np.int64)
    k_th = np.full(tets.shape[0], 400.0, dtype=np.float64)
    rho_cp = 3.45e6  # J/(m^3 K) copper
    h_conv = 25.0  # W/(m^2 K)
    t_amb = 25.0
    t_init = 100.0

    # Analytical lumped time constant tau = rho*cp*V / (h * A_s) = rho*cp*L / (6*h)
    tau_s = (rho_cp * L) / (6.0 * h_conv)
    n_steps = 80
    dt_s = tau_s / float(n_steps)
    tr = solve_transient_thermal(
        verts,
        tets,
        k_th,
        rho_cp,
        np.zeros(tets.shape[0], dtype=np.float64),
        dt_s=dt_s,
        n_steps=n_steps,
        t_init_c=t_init,
        t_ambient_c=t_amb,
        conv_tris=conv_tris,
        h_conv=h_conv,
    )
    t_exact_end = t_amb + (t_init - t_amb) * float(np.exp(-1.0))
    t_mean_end = float(tr["t_mean_history_c"][-1])
    rel_tr_err = abs(t_mean_end - t_exact_end) / (t_init - t_amb)
    assert tr["thermal_mode"] == "transient"
    assert rel_tr_err < 1e-2, f"Transient cooling error vs analytic: {rel_tr_err}"

    # 2. Nonlinear Stefan-Boltzmann radiation vs pure convection
    q_vol = np.full(tets.shape[0], 8.0e6, dtype=np.float64)  # 8 W total in 1 cm^3
    t_conv_only, _ = solve_steady_state_thermal(
        verts, tets, k_th, q_vol, t_ambient_c=t_amb, conv_tris=conv_tris, h_conv=10.0
    )
    rad_res = solve_radiation_thermal(
        verts,
        tets,
        k_th,
        q_vol,
        rad_tris=conv_tris,
        emissivity=0.85,
        t_ambient_c=t_amb,
        conv_tris=conv_tris,
        h_conv=10.0,
    )
    assert rad_res["converged"] and rad_res["thermal_mode"] == "radiation"
    assert rad_res["n_iters"] <= 12
    assert rad_res["t_max_c"] < float(np.max(t_conv_only)) - 5.0

    # 3. CHT conjugate heat transfer callback hook
    def _cht_hook(t_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g_cht = np.full(t_nodes.shape[0], 2.0e-3, dtype=np.float64)  # W/K per node
        return g_cht * (t_nodes - t_amb), g_cht

    cht_res = solve_radiation_thermal(
        verts,
        tets,
        k_th,
        q_vol,
        rad_tris=conv_tris,
        emissivity=0.85,
        t_ambient_c=t_amb,
        conv_tris=conv_tris,
        h_conv=10.0,
        cht_flux_hook=_cht_hook,
    )
    assert cht_res["converged"] and cht_res["thermal_mode"] == "cht"
    assert cht_res["t_max_c"] < rad_res["t_max_c"]


def test_w13_vaughan_sey_and_paschen_corona_curves() -> None:
    # Verify all 6 built-in Vaughan SEY curves and exact crossover roots
    for name, mat in SEY_MATERIALS.items():
        assert float(eval_vaughan_sey(mat.e0_ev, name)) == 0.0
        assert abs(float(eval_vaughan_sey(mat.e_max_ev, name)) - mat.delta_max) < 1e-12
        e1, e2 = find_sey_crossovers(name)
        assert e1 is not None and e2 is not None
        assert mat.e0_ev < e1 < mat.e_max_ev < e2
        assert abs(float(eval_vaughan_sey(e1, name)) - 1.0) < 1e-8
        assert abs(float(eval_vaughan_sey(e2, name)) - 1.0) < 1e-8

    # Anti-multipactor coating (TiN) must exhibit higher threshold power than bare copper
    mp_cu = evaluate_multipactor_and_corona(
        freq_ghz=10.0, gap_mm=0.35, p_operating_w=100.0, material="copper", impedance_ohm=50.0
    )
    mp_tin = evaluate_multipactor_and_corona(
        freq_ghz=10.0,
        gap_mm=0.35,
        p_operating_w=100.0,
        material="titanium_nitride",
        impedance_ohm=50.0,
    )
    assert mp_tin.p_threshold_w > mp_cu.p_threshold_w

    # Verify canonical air Paschen minimum (pd_min ~= 0.567 Torr*cm, V_min ~= 327 V)
    pd_air, v_air = find_paschen_minimum("air")
    assert abs(pd_air - 0.567) < 0.015, f"Air pd_min={pd_air}"
    assert abs(v_air - 327.0) < 1.0, f"Air V_min={v_air}"

    # Verify U-shaped Paschen curve for air, N2, SF6 and SF6 superior dielectric strength
    for gas_name in PASCHEN_GASES:
        pd_m, v_m = find_paschen_minimum(gas_name)
        v_at_min = eval_paschen_breakdown_voltage(pd_m / 0.1, 1.0, gas_name)
        v_left = eval_paschen_breakdown_voltage((0.55 * pd_m) / 0.1, 1.0, gas_name)
        v_right = eval_paschen_breakdown_voltage((5.0 * pd_m) / 0.1, 1.0, gas_name)
        assert v_at_min is not None and v_left is not None and v_right is not None
        assert abs(v_at_min - v_m) < 1e-9
        assert v_left > v_m and v_right > v_m

    v_air_1atm = eval_paschen_breakdown_voltage(760.0, 1.0, "air")
    v_sf6_1atm = eval_paschen_breakdown_voltage(760.0, 1.0, "sf6")
    assert v_air_1atm is not None and v_sf6_1atm is not None
    assert v_sf6_1atm > 2.0 * v_air_1atm


def test_w13_end_to_end_3d_em_thermo_elastic_multipactor_and_rfpack(tmp_path: Path) -> None:
    spec = RectWaveguideIrisSpec(
        a_m=22.86e-3, b_m=10.16e-3, length_m=16.0e-3, nx=4, ny=2, nz=4
    )
    mesh, _, _ = mesh_rect_waveguide_iris(spec, hilbert_order=False)
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    _, _, elem_dofs, elem_signs, n_dofs_full = extract_tet_p2_dofs(tets)

    f0 = 10.0e9
    mats = {1: MaterialSpec(eps_r=1.0, tan_delta=0.002)}
    bcs = {
        10: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7),
        11: BoundarySpec(kind="waveport", port_index=0),
        12: BoundarySpec(kind="waveport", port_index=1),
    }
    sys_wg = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, mode_freq_hz=f0)
    A = sys_wg.assemble(f0).tocsc()
    X = np.asarray(spla.spsolve(A, sys_wg.B), dtype=np.complex128)
    s_mat = sys_wg.s_postprocess(f0, sys_wg.B.T @ X)
    sol_full = np.zeros(n_dofs_full, dtype=np.complex128)
    sol_full[sys_wg.free_dofs] = X[: sys_wg.free_dofs.size, 0]
    beta0 = float(np.real(sys_wg._port_betas_at(f0)[0]))

    # 1. ElectroThermalCoupler now executes real 3D P2 thermo-elastic FEA by default
    coupler = ElectroThermalCoupler(use_3d_p2_fea=True, yield_strength_mpa=210.0)
    dir_nodes = np.unique(tris[tri_tags == 11].ravel())
    conv_tris = tris[tri_tags == 10]
    et_res = coupler.run_coupled_step(
        verts,
        tets,
        np.full(tets.shape[0], 1.0 - 0.002j, dtype=np.complex128),
        np.full(tets.shape[0], 200.0, dtype=np.float64),
        np.full(tets.shape[0], 5.0e6, dtype=np.float64),
        dirichlet_nodes=dir_nodes,
        conv_tris=conv_tris,
        h_conv=25.0,
    )
    ms_payload = et_res.stress_summary
    assert ms_payload["source"] == "3d_p2_thermo_elastic_fea"
    assert ms_payload["schema_version"] == "1.0"
    assert ms_payload["von_mises_max_mpa"] > 0.0
    assert ms_payload["surface_rms_um"] > 0.0
    assert ms_payload["converged"] is True

    # 2. Extract 3D p=2 E-field envelope and evaluate Multipactor + Paschen corona
    ef_info = extract_3d_p2_peak_efield(
        verts,
        tets,
        elem_dofs,
        elem_signs,
        sol_full,
        p_operating_w=100.0,
        freq_hz=f0,
        port_beta_rad_per_m=beta0,
    )
    assert ef_info["e_peak_v_per_m"] > 0.0 and ef_info["e_peak_per_sqrt_w"] > 0.0

    # Safe vacuum operating point -> PASS
    mp_pass = evaluate_multipactor_and_corona(
        freq_ghz=10.0,
        gap_mm=1.0,
        p_operating_w=1.0,
        material="copper",
        e_peak_per_sqrt_w=ef_info["e_peak_per_sqrt_w"],
        pressure_torr=0.0,
    )
    assert mp_pass.status == "PASS" and mp_pass.margin_db >= 6.0
    assert mp_pass.breakdown_mode == "vacuum_multipactor"

    # Over-driven vacuum power -> honest HARD_VIOLATION (< 0 dB, zero clamping!)
    p_over = mp_pass.p_threshold_w * 4.0
    mp_viol = evaluate_multipactor_and_corona(
        freq_ghz=10.0,
        gap_mm=1.0,
        p_operating_w=p_over,
        material="copper",
        e_peak_per_sqrt_w=ef_info["e_peak_per_sqrt_w"],
        pressure_torr=0.0,
    )
    assert mp_viol.margin_db < 0.0 and mp_viol.status == "HARD_VIOLATION"

    # Gas corona & combined regimes
    mp_cor = evaluate_multipactor_and_corona(
        freq_ghz=10.0,
        gap_mm=1.0,
        p_operating_w=500.0,
        material="copper",
        e_peak_per_sqrt_w=ef_info["e_peak_per_sqrt_w"],
        pressure_torr=5.67,
        gas="air",
    )
    assert mp_cor.breakdown_mode == "paschen_corona"
    assert mp_cor.corona_threshold_w is not None and mp_cor.corona_margin_db is not None

    mp_comb = evaluate_multipactor_and_corona(
        freq_ghz=10.0,
        gap_mm=10.0,
        p_operating_w=500.0,
        material="copper",
        e_peak_per_sqrt_w=ef_info["e_peak_per_sqrt_w"],
        pressure_torr=0.567,
        gas="air",
    )
    assert mp_comb.breakdown_mode == "combined"
    assert mp_comb.corona_threshold_w is not None
    assert mp_comb.p_threshold_w == min(mp_comb.p_multipactor_w, mp_comb.corona_threshold_w)

    # 3. Export BOTH §15.1 payloads directly into .rfpack.zip and verify SHA-256 reload
    sp = SParamData(
        freqs_hz=np.array([f0], dtype=np.float64),
        s_matrix=s_mat[np.newaxis, :, :],
        port_z=np.array([50.0, 50.0], dtype=np.float64),
        source="rfauto-helm-w13-test",
    )
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=rfauto_helm.__version__,
            engine="mesh_solver_3d_p2",
            backends=("rust_rayon",),
        ),
        ir_hash="w13_wr90_space_filter",
        s_params=sp,
        convergence={"accuracy_certificate": {"schema_version": "3.0"}},
    )
    pack_path = tmp_path / "space_filter_w13.rfpack.zip"
    export_rfpack(
        pack_path,
        rec,
        multiphysics_stress=ms_payload,
        multipactor_margin=mp_pass.to_multipactor_margin_payload(),
    )
    loaded = load_rfpack(pack_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["files"]["multiphysics_stress"]["source"] == "3d_p2_thermo_elastic_fea"
    assert loaded["files"]["multiphysics_stress"]["surface_rms_um"] > 0.0
    assert loaded["files"]["multipactor_margin"]["status"] == "PASS"
    assert loaded["files"]["multipactor_margin"]["breakdown_mode"] == "vacuum_multipactor"


def test_w13_version_310_and_static_hygiene() -> None:
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(rfauto_helm.__version__) == _normalize_version_pep440(
        str(_helm_core.core_version())
    )

    repo_root = Path(__file__).resolve().parents[1]
    audit_files = [
        repo_root / "python" / "rfauto_helm" / "multiphysics" / "thermo_elastic_p2.py",
        repo_root / "python" / "rfauto_helm" / "multiphysics" / "electro_thermal.py",
        repo_root / "python" / "rfauto_helm" / "multiphysics" / "multipactor.py",
        Path(__file__).resolve(),
    ]
    for p in audit_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                raise AssertionError(f"Forbidden .vdot reference in {p.name}:{node.lineno}")
        for ch in ("C", "D", "E"):
            drive = f"{ch}:" + chr(92)
            assert drive not in src, f"Forbidden Windows drive literal {drive} in {p.name}"
