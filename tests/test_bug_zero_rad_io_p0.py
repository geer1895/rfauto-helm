"""Non-circular regression tests for Operation Bug-Zero Batch 2B (P0-29..P0-38 + Critical P1s).

Covers FE-BI, Huygens NTFF, Electro-Thermal, RF Signoff causality, GDSII/KiCad/Gmsh `.geo`,
SPICE ROM, Touchstone / `.rfpack.zip`, HTML report, and CLI/MCP/Plugin honesty.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.sparse import linalg as spla

from rfauto_helm import cli
from rfauto_helm.fem.mesh_solver_3d import (
    C0_M_PER_S,
    MU0_H_PER_M,
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.prism_board_solver import PrismBoardModel
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    write_gdsii_polygons,
    write_gdsii_rectangles,
)
from rfauto_helm.io.layout_ir import (
    CircularAntipad,
    LayoutDesignIR,
    StackupLayer,
    TracePoly,
    TraceRect,
    ViaCyl,
    export_layout_ir_to_gmsh_geo,
)
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.io.passive_spice_rom import (
    _enforce_passivity_first_order_hamiltonian,
    build_passive_spice_rom,
    export_passive_spice_subckt,
)
from rfauto_helm.io.rfpack import export_rfpack
from rfauto_helm.mcp_server import helm_solve_hb
from rfauto_helm.multiphysics.electro_thermal import (
    ElectroThermalCoupler,
    compute_waveport_field_power_scale,
    project_em_losses_p2_to_thermal,
    solve_radiation_thermal,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.radiation.febi_3d import assemble_febi_radiation_operator
from rfauto_helm.radiation.febi_aca import (
    RWGFEBIACAOperator,
    assemble_rwg_efie_mfie_gold_ref,
    assemble_rwg_gram_matrices,
    extract_rwg_topology,
)
from rfauto_helm.radiation.huygens_ntff_3d import (
    compute_radiation_efficiency_and_gain,
    evaluate_huygens_farfield,
    extract_huygens_currents_p2,
)
from rfauto_helm.report_html import _build_hotspot_canvas_section, _build_sparam_svg
from rfauto_helm.signoff.rf_signoff import audit_sparam_physics
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def _closed_cube_surface(side: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented triangular surface mesh of a cube `[0, side]^3`."""
    s = float(side)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [s, 0.0, 0.0],
            [s, s, 0.0],
            [0.0, s, 0.0],
            [0.0, 0.0, s],
            [s, 0.0, s],
            [s, s, s],
            [0.0, s, s],
        ],
        dtype=np.float64,
    )
    # All 12 triangles oriented with outward normals
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # z = 0 (-z)
            [4, 5, 6],
            [4, 6, 7],  # z = s (+z)
            [0, 1, 5],
            [0, 5, 4],  # y = 0 (-y)
            [3, 7, 6],
            [3, 6, 2],  # y = s (+y)
            [0, 4, 7],
            [0, 7, 3],  # x = 0 (-x)
            [1, 2, 6],
            [1, 6, 5],  # x = s (+x)
        ],
        dtype=np.int64,
    )
    return verts, tris


# ---------------------------------------------------------------------------
# P0-29: Electro-thermal Affine-POD waveport power scaling & no silent fallback
# ---------------------------------------------------------------------------


def test_p0_29_electro_thermal_affine_pod_power_scaling() -> None:
    """Lossy WR-90 10 W dissipation must match S-parameter energy balance for BOTH
    standard unit waveport excitation AND Affine-POD augmented excitation."""
    a_m, b_m, length_m = 0.02286, 0.01016, 0.030
    tan_delta = 0.01
    f0 = 10.0e9
    p_in = 10.0

    mesh, _mats0, _bcs0 = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(
            a_m=a_m,
            b_m=b_m,
            length_m=length_m,
            nx=4,
            ny=2,
            nz=4,
        )
    )
    mats = {1: MaterialSpec(eps_r=1.0, tan_delta=tan_delta)}
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    sys_pod = build_general_3d_fem_from_tagged_mesh(
        mesh, mats, bcs, mode_freq_hz=f0, enable_affine_pod_ports=True
    )
    sys_unit = build_general_3d_fem_from_tagged_mesh(
        mesh, mats, bcs, mode_freq_hz=f0, enable_affine_pod_ports=False
    )

    k0 = 2.0 * math.pi * f0 / C0_M_PER_S
    kc = math.pi / a_m
    beta = float(np.real(sys_pod._port_betas_at(f0)[0]))

    # 1. Solve Affine-POD augmented system directly
    x_pod_free = spla.spsolve(sys_pod.assemble(f0).tocsc(), sys_pod.B)
    s_pod = sys_pod.s_postprocess(f0, sys_pod.B.T @ x_pod_free)
    sol_pod_full = sys_pod.expand_full_field(x_pod_free[:, 0])

    # 2. Solve standard non-POD system directly
    x_unit_free = spla.spsolve(sys_unit.assemble(f0).tocsc(), sys_unit.B)
    s_unit = sys_unit.s_postprocess(f0, sys_unit.B.T @ x_unit_free)
    sol_unit_full = sys_unit.expand_full_field(x_unit_free[:, 0])

    np.testing.assert_allclose(s_pod, s_unit, rtol=1e-9, atol=1e-9)

    # Exact S-params from FEM solve -> energy balance P_diss = P_in * (1 - |S11|^2 - |S21|^2)
    p_s_balance = p_in * float(1.0 - abs(s_pod[0, 0]) ** 2 - abs(s_pod[1, 0]) ** 2)

    # Analytic TE10 lossy guide dissipation: 10 W * (1 - exp(-2 * alpha * L)) ~ 0.795 W
    gamma = np.sqrt(complex(kc * kc - (k0 * k0) * complex(1.0, -tan_delta)))
    alpha = float(gamma.real)
    p_analytic = p_in * (1.0 - math.exp(-2.0 * alpha * length_m))
    assert abs(p_s_balance - p_analytic) / p_analytic < 0.05

    eps_r = np.full(mesh["tets"].shape[0], complex(1.0, -tan_delta), dtype=np.complex128)
    inv_mu = np.ones(mesh["tets"].shape[0], dtype=np.complex128)

    loss_pod = project_em_losses_p2_to_thermal(
        sys_pod.vertices,
        sys_pod.tets,
        sys_pod.elem_dofs,
        sys_pod.elem_signs,
        eps_r,
        inv_mu,
        sol_pod_full,
        f0,
        p_in_watts=p_in,
        port_beta_rad_per_m=beta,
        affine_pod_ports=True,
    )
    loss_unit = project_em_losses_p2_to_thermal(
        sys_unit.vertices,
        sys_unit.tets,
        sys_unit.elem_dofs,
        sys_unit.elem_signs,
        eps_r,
        inv_mu,
        sol_unit_full,
        f0,
        p_in_watts=p_in,
        port_beta_rad_per_m=beta,
        affine_pod_ports=False,
    )

    # Both scalings must match the FEM S-parameter energy balance within 1%
    assert abs(loss_pod["p_dielectric_w"] - p_s_balance) / p_s_balance < 1e-2
    assert abs(loss_unit["p_dielectric_w"] - p_s_balance) / p_s_balance < 1e-2
    # Relative difference between real-beta pod/unit is O((alpha/beta)^2) ~ 7.7e-5 for tan_d=0.01
    assert abs(loss_pod["p_dielectric_w"] - loss_unit["p_dielectric_w"]) / p_s_balance < 1e-3

    # Verify explicit formula relation: scale_pod = scale_unit / beta^2
    s_unit_sc = compute_waveport_field_power_scale(p_in, f0, beta, affine_pod_ports=False)
    s_pod_sc = compute_waveport_field_power_scale(p_in, f0, beta, affine_pod_ports=True)
    omega = 2.0 * math.pi * f0
    assert abs(s_pod_sc - (8.0 * p_in * omega * MU0_H_PER_M / beta)) / s_pod_sc < 1e-12
    assert abs(s_unit_sc / (beta * beta) - s_pod_sc) / s_pod_sc < 1e-12

    # Omitting both field_power_scale and port_beta_rad_per_m MUST raise ValueError
    with pytest.raises(ValueError, match="field_power_scale.*port_beta_rad_per_m"):
        project_em_losses_p2_to_thermal(
            sys_pod.vertices,
            sys_pod.tets,
            sys_pod.elem_dofs,
            sys_pod.elem_signs,
            eps_r,
            inv_mu,
            sol_pod_full,
            f0,
            p_in_watts=p_in,
        )


# ---------------------------------------------------------------------------
# P0-30: Cold pre-distortion sign, Newton radiation convergence, aniso eps, stress source
# ---------------------------------------------------------------------------


def test_p0_30_electro_thermal_cold_scale_newton_aniso_stress() -> None:
    """Verify cold_scale_factor shrinks cavity when heated f0 drops, Newton line-search
    failure does not claim convergence, anisotropic eps_r works, and stress source is honest."""
    mesh, _m0, _b0 = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.01, b_m=0.01, length_m=0.01, nx=2, ny=2, nz=2)
    )
    verts = mesh["vertices"]
    tets = mesh["tets"]
    n_t = tets.shape[0]
    k_th = np.full(n_t, 50.0, dtype=np.float64)
    q_vol = np.full(n_t, 1.0e7, dtype=np.float64)
    dir_nodes = np.flatnonzero(verts[:, 2] <= 1e-12)

    coupler = ElectroThermalCoupler(alpha_cte_per_c=2.0e-5, tau_eps_per_c=-5.0e-5)

    # 1. Anisotropic (N_tets, 3) eps_r_ref broadcast + honest analytical_1d_estimate source
    eps_aniso = np.column_stack(
        [
            np.full(n_t, 3.0 - 0.01j, dtype=np.complex128),
            np.full(n_t, 3.5 - 0.01j, dtype=np.complex128),
            np.full(n_t, 4.0 - 0.01j, dtype=np.complex128),
        ]
    )
    step_res = coupler.run_coupled_step(verts, tets, eps_aniso, k_th, q_vol, dir_nodes)
    assert step_res.eps_r_shifted.shape == (n_t, 3)
    dT_tet = step_res.t_tets_c - coupler.t_ambient_c
    expected_aniso = eps_aniso * (1.0 + coupler.tau_eps * dT_tet[:, np.newaxis])
    np.testing.assert_allclose(step_res.eps_r_shifted, expected_aniso, rtol=1e-12, atol=1e-12)
    assert step_res.stress_summary["source"] == "analytical_1d_estimate"

    # 2. Cold scale factor: heating expands cavity -> f0_hot < f0_cold (delta_f0 < 0)
    #    -> cold cavity MUST shrink (cold_scale_factor < 1.0) so hot expansion lands on f0_cold.
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=2.2, tan_delta=0.02)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
            12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
        },
        mode_freq_hz=15.0e9,
    )
    sol_dummy = np.ones(sys_em.n_total_dofs, dtype=np.complex128) * 1e-2
    eps_lossy = np.full(n_t, 2.2 - 0.05j, dtype=np.complex128)
    imu = np.ones(n_t, dtype=np.complex128)

    def _toy_em(
        v_cur: np.ndarray, dT_t: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        del dT_t
        # Resonance scales inversely with linear cavity size L
        span_cur = float(np.max(v_cur[:, 0]) - np.min(v_cur[:, 0]))
        span_ref = float(np.max(verts[:, 0]) - np.min(verts[:, 0]))
        f_res = 10.0e9 * (span_ref / span_cur)
        return f_res, sol_dummy, eps_lossy, imu

    fp = coupler.run_fixed_point_em_thermal_ale(
        _toy_em,
        verts,
        tets,
        sys_em.elem_dofs,
        sys_em.elem_signs,
        k_th,
        p_in_watts=100.0,
        dirichlet_nodes=dir_nodes,
        field_power_scale=1.0e8,
        max_iters=4,
    )
    assert fp.delta_f0_hz < 0.0
    assert fp.cold_scale_factor < 1.0
    expected_scale = fp.f0_cold_hz / (fp.f0_cold_hz - fp.delta_f0_hz)
    assert abs(fp.cold_scale_factor - expected_scale) < 1e-12
    # Shrink cold cavity by cold_scale_factor, then heat-expand by (1 + alpha*dT) -> recovers 1.0
    assert abs(fp.cold_scale_factor * (fp.f0_cold_hz / fp.f0_hot_hz) - 1.0) < 1e-4
    assert fp.stress_summary["source"] == "analytical_1d_estimate"
    assert fp.to_multiphysics_stress_payload()["source"] == "analytical_1d_estimate"

    # 3. Newton radiation line-search: valid case converges, hostile hook MUST NOT claim converged
    rad_tris = mesh["tris"][mesh["tri_tags"] == 10]
    ok_rad = solve_radiation_thermal(
        verts, tets, k_th, q_vol, rad_tris=rad_tris, dirichlet_nodes=dir_nodes
    )
    assert ok_rad["converged"] is True

    def _hostile_cht(T_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Wrong-sign Jacobian causes every Newton step to increase residual
        q_c = 1.0e4 * (T_c - 25.0)
        h_c = np.full_like(T_c, -1.0e6)
        return q_c, h_c

    bad_rad = solve_radiation_thermal(
        verts,
        tets,
        k_th,
        q_vol,
        rad_tris=rad_tris,
        dirichlet_nodes=dir_nodes,
        cht_flux_hook=_hostile_cht,
        max_iters=5,
    )
    assert bad_rad["converged"] is False


# ---------------------------------------------------------------------------
# P0-31: RWGFEBIACAOperator.matvec_cfie minus sign on K operator
# ---------------------------------------------------------------------------


def test_p0_31_febi_aca_cfie_sign() -> None:
    """matvec_cfie MUST equal eta0 * (alpha * L + (1 - alpha) * (0.5 * G_cross - K))."""
    verts, tris = _closed_cube_surface(side=0.03)
    topo = extract_rwg_topology(verts, tris)
    k0 = 2.0 * math.pi * 3.0e9 / C0_M_PER_S
    op = RWGFEBIACAOperator(topo, k0, tol=1e-10, build_k=True, use_rust=True)

    L_ref, K_ref = assemble_rwg_efie_mfie_gold_ref(topo, k0, compute_k=True)
    assert K_ref is not None
    _, G_cross = assemble_rwg_gram_matrices(topo)

    rng = np.random.default_rng(42)
    x = rng.standard_normal(topo.n_edges) + 1j * rng.standard_normal(topo.n_edges)
    alpha = 0.4

    y_cfie = op.matvec_cfie(x, alpha=alpha)
    y_expected = ETA0_OHM * (
        alpha * (L_ref @ x) + (1.0 - alpha) * (0.5 * (G_cross @ x) - (K_ref @ x))
    )
    y_wrong_sign = ETA0_OHM * (
        alpha * (L_ref @ x) + (1.0 - alpha) * (0.5 * (G_cross @ x) + (K_ref @ x))
    )

    rel_err = float(np.linalg.norm(y_cfie - y_expected) / np.linalg.norm(y_expected))
    rel_wrong = float(np.linalg.norm(y_cfie - y_wrong_sign) / np.linalg.norm(y_expected))
    assert rel_err < 1e-8
    assert rel_wrong > 1e-2  # Verify K is non-trivial so the sign test is non-vacuous


# ---------------------------------------------------------------------------
# P0-32: FEBIBoundaryCoupler b_ho_dofs Schur complement & partial-active GMRES
# ---------------------------------------------------------------------------


def test_p0_32_febi_coupler_b_ho_and_partial_active_gmres() -> None:
    """Forcing _R12_dense=None must NOT drop b_ho_dofs, and forcing GMRES H-matrix path
    with partial active_rwg_edges must match dense LU path."""
    mesh, _m0, _b0 = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.02, b_m=0.02, length_m=0.02, nx=2, ny=2, nz=2)
    )
    # Use all 6 outer faces as FE-BI (tag 20) plus an interior PEC baffle triangle
    # touching an interior FE-BI edge so active_rwg_edges is a strict subset of topo.n_edges.
    mesh_febi = dict(mesh)
    tris_base = mesh["tris"]
    tri_tags_base = np.full(tris_base.shape[0], 20, dtype=np.int64)
    # Find one interior edge of the FE-BI surface and attach an interior PEC fin triangle to it
    e_v0, e_v1 = int(tris_base[0, 0]), int(tris_base[0, 1])
    # Pick any third vertex in the mesh not equal to e_v0 or e_v1
    v2_fin = next(
        i for i in range(mesh["vertices"].shape[0]) if i not in (e_v0, e_v1)
    )
    mesh_febi["tris"] = np.vstack([tris_base, np.array([[e_v0, e_v1, v2_fin]], dtype=np.int64)])
    mesh_febi["tri_tags"] = np.concatenate([tri_tags_base, np.array([11], dtype=np.int64)])

    f0 = 6.0e9
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh_febi,
        {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)},
        {
            11: BoundarySpec(kind="pec"),
            20: BoundarySpec(kind="febi"),
        },
        mode_freq_hz=f0,
    )
    coupler = sys_em.febi_coupler
    assert coupler is not None
    assert coupler.b_ho_dofs.size > 0
    assert coupler.b_p1_dofs.size > 0
    assert not coupler._all_edges_active

    # 1. Compare assemble_boundary_csr with dense _R12_dense vs forced _R12_dense = None
    assert coupler._R12_dense is not None
    y_with_dense = coupler.assemble_boundary_csr(f0).toarray()

    coupler._R12_dense = None
    coupler._S22_dense = None
    coupler._csr_cache.clear()
    y_without_dense = coupler.assemble_boundary_csr(f0).toarray()

    rel_diff = float(
        np.linalg.norm(y_without_dense - y_with_dense) / np.linalg.norm(y_with_dense)
    )
    assert rel_diff < 1e-11
    # Verify higher-order block is genuinely non-zero (not silently dropped to PMC)
    ho_block = y_without_dense[np.ix_(coupler.b_ho_dofs, coupler.b_ho_dofs)]
    assert float(np.linalg.norm(ho_block)) > 1e-6

    # 2. Compare _apply_y11_hmat dense LU path vs forced GMRES H-matrix path on partial active edges
    rng = np.random.default_rng(7)
    x_act = rng.standard_normal(coupler.active_rwg_edges.size) + 1j * rng.standard_normal(
        coupler.active_rwg_edges.size
    )
    y_lu = coupler._apply_y11_hmat(f0, x_act)

    coupler._dense_lu_threshold = 0
    coupler._l_lu_cache.clear()
    coupler._y11_cache.clear()
    y_gmres = coupler._apply_y11_hmat(f0, x_act)

    rel_gmres = float(np.linalg.norm(y_gmres - y_lu) / np.linalg.norm(y_lu))
    assert rel_gmres < 1e-5


# ---------------------------------------------------------------------------
# P0-33: Board adjoint honest single-frequency export & zero double-sweep in plugin
# ---------------------------------------------------------------------------


def test_p0_33_board_adjoint_honest_1f_and_no_plugin_double_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """plugin.solve(board) runs sweep_affine_krylov ONCE and emits 1-freq adjoint shape;
    CLI solve-board --adjoint --gradients-out emits honest single-frequency gradients.json."""
    call_count = 0
    orig_sweep = PrismBoardModel.sweep_affine_krylov

    def _counted_sweep(self: PrismBoardModel, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return orig_sweep(self, *args, **kwargs)

    monkeypatch.setattr(PrismBoardModel, "sweep_affine_krylov", _counted_sweep)

    freqs = np.linspace(0.0, 12.0e9, 11)
    rec = rfauto_helm_solver.solve(
        {"case": "coupled_filter", "freqs_hz": freqs, "compute_adjoint": True}
    )
    assert call_count == 1
    assert "adjoint_dS_dp" in rec.artifacts
    assert "adjoint_freqs_hz" in rec.artifacts
    ds = rec.artifacts["adjoint_dS_dp"]["buffer_shape_param"]
    adj_f = rec.artifacts["adjoint_freqs_hz"]
    assert ds.shape == (1, 2, 2)
    assert adj_f.shape == (1,)
    assert abs(float(adj_f[0]) - float(rec.convergence["adjoint"]["freq_hz"])) < 1.0

    # CLI solve-board --adjoint --gradients-out
    grad_path = tmp_path / "board_grads.json"
    out_s2p = tmp_path / "board.s2p"
    rc = cli.main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--n-freqs",
            "9",
            "--adjoint",
            "--out",
            str(out_s2p),
            "--gradients-out",
            str(grad_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    gdoc = json.loads(grad_path.read_text(encoding="utf-8"))
    assert len(gdoc["freqs_hz"]) == 1
    assert abs(float(gdoc["freqs_hz"][0]) - float(payload["adjoint"]["freq_hz"])) < 1.0
    assert len(gdoc["params"]["buffer_shape_param"]["dS_real"]) == 1


# ---------------------------------------------------------------------------
# P0-34: solve-hb JSON spec precedence & refusal to fabricate zero nominal.s2p
# ---------------------------------------------------------------------------


def test_p0_34_solve_hb_spec_precedence_and_no_zero_rfpack(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Omitting --f0-ghz / --n-harmonics honors JSON spec; --rfpack refuses all-zero fallback."""
    h_spec = 3
    f0_spec = 2.4e9
    n_k = h_spec + 1
    y_re = [[[0.02]] for _ in range(n_k)]
    y_im = [[[0.0]] for _ in range(n_k)]
    spec_doc = {
        "name": "custom_diode_2p4g",
        "device_kind": "shockley_diode",
        "f0_hz": f0_spec,
        "n_harmonics": h_spec,
        "pin_dbm": 0.0,
        "z0_ohm": 50.0,
        "y_em_re": y_re,
        "y_em_im": y_im,
    }
    spec_file = tmp_path / "hb_spec.json"
    spec_file.write_text(json.dumps(spec_doc), encoding="utf-8")

    # MCP direct tool call without f0_ghz / n_harmonics
    mcp_res = helm_solve_hb(spec_path=str(spec_file))
    assert mcp_res["converged"] is True
    assert abs(float(mcp_res["f0_hz"]) - f0_spec) < 1.0
    assert int(mcp_res["n_harmonics"]) == h_spec

    # CLI solve-hb --spec without --f0-ghz / --n-harmonics
    rc_ok = cli.main(["solve-hb", "--spec", str(spec_file), "--json"])
    assert rc_ok == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert abs(float(cli_res["f0_hz"]) - f0_spec) < 1.0
    assert int(cli_res["n_harmonics"]) == h_spec

    # v2.2.0: Valid passive custom y_em spec converts Y->S via Cayley transform (`rc == 0`)
    spec_doc_100 = dict(spec_doc, y_em_re=[[[0.01]] for _ in range(n_k)])
    spec_100_file = tmp_path / "hb_spec_100ohm.json"
    spec_100_file.write_text(json.dumps(spec_doc_100), encoding="utf-8")
    rfpack_ok = tmp_path / "ok_hb.rfpack.zip"
    rc_rfp_ok = cli.main(
        ["solve-hb", "--spec", str(spec_100_file), "--rfpack", str(rfpack_ok), "--json"]
    )
    assert rc_rfp_ok == 0
    _ = capsys.readouterr()
    assert rfpack_ok.is_file()

    # Degenerate custom y_em where (I + Z0*Y) is singular has no s_em_nominal -> rc == 2
    spec_sing = dict(spec_doc, y_em_re=[[[-0.02]] for _ in range(n_k)])
    spec_sing_file = tmp_path / "hb_spec_singular_s.json"
    spec_sing_file.write_text(json.dumps(spec_sing), encoding="utf-8")
    rfpack_out = tmp_path / "bad_hb.rfpack.zip"
    rc_rfp = cli.main(["solve-hb", "--spec", str(spec_sing_file), "--rfpack", str(rfpack_out)])
    err_txt = capsys.readouterr().err
    assert rc_rfp == 2
    assert "s_em_nominal" in err_txt
    assert not rfpack_out.exists()


# ---------------------------------------------------------------------------
# P0-35: Causality audit catches pure anti-causal advance on baseband & band-limited sweeps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("f_start", "f_stop"),
    [(0.0, 20.0e9), (5.0e9, 15.0e9)],
)
def test_p0_35_causality_catches_anticausal_advance(f_start: float, f_stop: float) -> None:
    """Pure anti-causal advance exp(+j*2*pi*f*tau) must be flagged on BOTH baseband and
    band-limited sweeps, while causal delay exp(-j*2*pi*f*tau) passes."""
    freqs = np.linspace(f_start, f_stop, 201)
    tau = 0.5e-9

    s_causal = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_causal[:, 1, 0] = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s_causal[:, 0, 1] = s_causal[:, 1, 0]
    aud_c = audit_sparam_physics(freqs, s_causal)
    assert aud_c.causality_violation_rms < 0.05
    assert aud_c.kramers_kronig_score > 0.90

    s_anti = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_anti[:, 1, 0] = np.exp(+1j * 2.0 * math.pi * freqs * tau)
    s_anti[:, 0, 1] = s_anti[:, 1, 0]
    aud_a = audit_sparam_physics(freqs, s_anti)
    assert aud_a.causality_violation_rms > 0.70
    assert aud_a.kramers_kronig_score < 0.30
    assert any("causality" in w.lower() for w in aud_a.warnings)


# ---------------------------------------------------------------------------
# P0-36: GDSII IBM excess-64 Real8 UNITS encoding & round-trip across scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("unit_m", "dbu_per_unit"), [(1e-6, 1000.0), (1e-3, 10.0)])
def test_p0_36_gdsii_real8_roundtrip_scales(
    tmp_path: Path, unit_m: float, dbu_per_unit: float
) -> None:
    """GDSII writer must emit standard IBM excess-64 Real8 UNITS so arbitrary scales
    (including dbu = 1e-4 m) round-trip cleanly without 1e8x IEEE/IBM corruption."""
    layers_std = [StackupLayer("sub", 0.0, 0.001, 3.5, 0.002, 1)]
    rect_gds = tmp_path / f"rect_{unit_m:.0e}.gds"
    write_gdsii_rectangles(
        rect_gds,
        [(1, 0.001, 0.002, 0.005, 0.008)],
        unit_m=unit_m,
        dbu_per_unit=dbu_per_unit,
    )
    ir_r = import_gdsii_to_layout_ir(rect_gds, {1: 0.001}, layers_std)
    assert len(ir_r.traces) == 1
    tr = ir_r.traces[0]
    assert abs((tr.x_max_m - tr.x_min_m) - 0.004) < 1e-6
    assert abs((tr.z_max_m - tr.z_min_m) - 0.006) < 1e-6

    poly_gds = tmp_path / f"poly_{unit_m:.0e}.gds"
    pts_in = [(0.001, 0.001), (0.006, 0.001), (0.004, 0.005)]
    write_gdsii_polygons(
        poly_gds,
        [(1, pts_in)],
        unit_m=unit_m,
        dbu_per_unit=dbu_per_unit,
    )
    ir_p = import_gdsii_to_layout_ir(poly_gds, {1: 0.001}, layers_std)
    assert len(ir_p.trace_polys) == 1
    xs = [p[0] for p in ir_p.trace_polys[0].vertices_xz_m]
    zs = [p[1] for p in ir_p.trace_polys[0].vertices_xz_m]
    assert abs((max(xs) - min(xs)) - 0.005) < 1e-6
    assert abs((max(zs) - min(zs)) - 0.004) < 1e-6


# ---------------------------------------------------------------------------
# P0-37: KiCad Y-down rotation handedness -> (x, z)
# ---------------------------------------------------------------------------


def test_p0_37_kicad_rotation_y_down_handedness(tmp_path: Path) -> None:
    """In KiCad Y-down coordinates, a +90 deg footprint at (0, 0) maps local pad (1, 0) mm
    to (0, -1) mm -> (x=0, z=-1e-3 m)."""
    kicad_text = """
(kicad_pcb (version 20221018) (generator pcbnew)
  (footprint "TestFP" (layer "F.Cu")
    (at 5 5 90)
    (pad "0" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu"))
    (pad "1" smd rect (at 1 0) (size 0.4 0.2) (layers "F.Cu"))
  )
)
"""
    pcb = tmp_path / "rot90.kicad_pcb"
    pcb.write_text(kicad_text, encoding="utf-8")
    layers_std = [StackupLayer("sub", 0.0, 0.001, 3.5, 0.002, 1)]
    ir = import_kicad_pcb_to_layout_ir(pcb, {"F.Cu": 0.001}, layers_std)
    # Compute relative vector from pad 0 (origin) to pad 1 (local (+1, 0) mm):
    # Under KiCad Y-down +90 deg CCW rotation, local (+1, 0) -> (0, -1) mm -> (dx=0, dz=-1e-3 m).
    centroids: dict[str, tuple[float, float]] = {}
    for tr in ir.traces:
        centroids[tr.name] = (0.5 * (tr.x_min_m + tr.x_max_m), 0.5 * (tr.z_min_m + tr.z_max_m))
    for tp in ir.trace_polys:
        pts = np.asarray(tp.vertices_xz_m, dtype=np.float64)
        centroids[tp.name] = (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))
    assert len(centroids) == 2
    p0 = next(v for k, v in centroids.items() if "_0" in k)
    p1 = next(v for k, v in centroids.items() if "_1" in k)
    assert abs((p1[0] - p0[0]) - 0.0) < 1e-6
    assert abs((p1[1] - p0[1]) - (-1.0e-3)) < 1e-6


# ---------------------------------------------------------------------------
# P0-38: Gmsh .geo Rectangle & Disk rotated into horizontal X-Z planes
# ---------------------------------------------------------------------------


def test_p0_38_gmsh_geo_horizontal_rotations(tmp_path: Path) -> None:
    """OpenCASCADE Rectangle and Disk must be rotated by Pi/2 about X into horizontal X-Z planes."""
    ir = LayoutDesignIR(
        name="rot_geo_test",
        x_span_m=0.01,
        z_span_m=0.01,
        layers=[StackupLayer("sub", 0.0, 0.001, 3.5, 0.002, 1)],
        traces=[TraceRect("t1", 0.002, 0.008, 0.003, 0.007, 0.001)],
        trace_polys=[
            TracePoly("p1", [(0.001, 0.001), (0.002, 0.001), (0.0015, 0.002)], 0.001)
        ],
        vias=[ViaCyl("v1", 0.005, 0.005, 0.0, 0.001, 0.0003)],
        antipads=[CircularAntipad("ap1", 0.005, 0.005, 0.001, 0.0006)],
    )
    geo_path = export_layout_ir_to_gmsh_geo(ir, tmp_path / "rot_test.geo")
    geo = geo_path.read_text(encoding="utf-8")
    assert "Rectangle(" in geo
    assert "Disk(" in geo
    assert geo.count("Rotate {{1, 0, 0}") >= 2
    assert "Pi/2" in geo


# ---------------------------------------------------------------------------
# Critical P1s: Huygens normals/power/eta, SPICE GND/reciprocity/odd-viol,
#               Touchstone wrap/param/noise, rfpack manifest guard, febi_3d, report_html
# ---------------------------------------------------------------------------


def test_critical_p1_huygens_spice_touchstone_rfpack_febi_html(tmp_path: Path) -> None:
    """Verify all Critical P1 fixes across Huygens, SPICE ROM, Touchstone, rfpack, FE-BI, HTML."""
    # 1. Huygens non-convex outer normal via v_opp (Rust == Python), zero-power, unclipped eta
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, 0.01],
        ],
        dtype=np.float64,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    # Intentionally flip winding of z=0 face [0, 1, 2] so naive cross product points +z (INWARD!)
    tris = np.array([[0, 1, 2]], dtype=np.int64)
    tri_tags = np.array([20], dtype=np.int64)
    tet_mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": np.array([1], dtype=np.int64),
        "tris": tris,
        "tri_tags": tri_tags,
    }
    sys_tet = build_general_3d_fem_from_tagged_mesh(
        tet_mesh,
        {1: MaterialSpec(eps_r=1.0)},
        {20: BoundarySpec(kind="abc")},
        mode_freq_hz=10.0e9,
    )
    rng = np.random.default_rng(123)
    sol = rng.standard_normal(sys_tet.n_total_dofs) + 1j * rng.standard_normal(sys_tet.n_total_dofs)
    imu_tet = np.ones((1, 3), dtype=np.complex128)
    pos_rs, nrm_rs, w_rs, et_rs, ht_rs = extract_huygens_currents_p2(
        sys_tet.vertices,
        sys_tet.tets,
        sys_tet.elem_dofs,
        sys_tet.elem_signs,
        imu_tet,
        sol,
        tris,
        10.0e9,
        outward_center=None,
        use_rust=True,
    )
    pos_py, nrm_py, w_py, et_py, ht_py = extract_huygens_currents_p2(
        sys_tet.vertices,
        sys_tet.tets,
        sys_tet.elem_dofs,
        sys_tet.elem_signs,
        imu_tet,
        sol,
        tris,
        10.0e9,
        outward_center=None,
        use_rust=False,
    )
    # Normal must point outward (-z, away from opposite vertex (0, 0, 0.01))
    assert np.all(nrm_rs[:, 2] < -0.999)
    np.testing.assert_allclose(pos_rs, pos_py, atol=1e-12)
    np.testing.assert_allclose(nrm_rs, nrm_py, atol=1e-12)
    np.testing.assert_allclose(w_rs, w_py, atol=1e-12)
    np.testing.assert_allclose(et_rs, et_py, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(ht_rs, ht_py, rtol=1e-11, atol=1e-12)

    # Zero-current farfield must report radiated_power_w == 0.0 (no fake mean(U)*4*pi)
    th_grid = np.linspace(0.0, math.pi, 9)
    ph_grid = np.zeros_like(th_grid)
    ff0 = evaluate_huygens_farfield(
        pos_rs,
        nrm_rs,
        w_rs,
        np.zeros_like(et_rs),
        np.zeros_like(ht_rs),
        10.0e9,
        th_grid,
        ph_grid,
    )
    assert ff0.radiated_power_w == 0.0
    assert float(np.max(ff0.directivity_linear)) == 0.0

    # Efficiency > 1.0 must NOT be silently clamped to 1.0
    ff_over = dataclasses.replace(ff0, radiated_power_w=1.25)
    eta_over, _gain_db = compute_radiation_efficiency_and_gain(ff_over, accepted_power_w=1.0)
    assert eta_over > 1.2

    # 2. SPICE ROM: V(...,GND), non-reciprocal rejection, odd-length viol_w handling
    f_sp = np.linspace(0.0, 5.0e9, 21)
    s_rec = np.zeros((f_sp.size, 2, 2), dtype=np.complex128)
    s_rec[:, 1, 0] = 0.8 * np.exp(-1j * 2.0 * math.pi * f_sp * 50e-12)
    s_rec[:, 0, 1] = s_rec[:, 1, 0]
    rom = build_passive_spice_rom(f_sp, s_rec, n_real_poles=2, n_cplx_pairs=2)
    subckt = export_passive_spice_subckt(rom)
    assert "V(P1,GND)" in subckt
    assert "V(P1)" not in subckt
    assert "V(X1,GND)" in subckt
    assert "V(X1)" not in subckt

    s_nonrec = s_rec.copy()
    s_nonrec[:, 0, 1] *= -1.0
    with pytest.raises(ValueError, match="reciprocal"):
        build_passive_spice_rom(f_sp, s_nonrec)

    # Trigger single-crossing / odd-length Hamiltonian violation perturbation
    C_pert, _iters, is_p, _vw, max_sv = _enforce_passivity_first_order_hamiltonian(
        np.array([[-1.0e9]], dtype=np.float64),
        np.array([[1.0e9]], dtype=np.float64),
        np.array([[1.05]], dtype=np.float64),
        np.array([[0.0]], dtype=np.float64),
        np.array([[1.0 + 0.0j]], dtype=np.complex128),
        max_iters=10,
    )
    assert is_p is True
    assert max_sv <= 1.0 + 1e-6
    assert abs(float(C_pert[0, 0])) <= 1.0 + 1e-5

    # 3. Touchstone: 6-port 4-pair wrap round-trip, reject Y-params, ignore 2-port noise block
    f_ts = np.array([1.0e9, 2.0e9], dtype=np.float64)
    s6 = np.zeros((2, 6, 6), dtype=np.complex128)
    for i in range(6):
        s6[:, i, i] = 0.1 * (i + 1) + 0.01j * (i + 1)
    p6 = tmp_path / "six.s6p"
    sp6 = SParamData(
        freqs_hz=f_ts,
        s_matrix=s6,
        port_z=np.full(6, 50.0, dtype=np.float64),
        source="test_6port",
    )
    write_touchstone(p6, sp6)
    # Every numeric data line has at most 9 tokens (freq + 4*2 = 9, or continuation 4*2 = 8)
    for ln in p6.read_text(encoding="utf-8").splitlines():
        s_ln = ln.strip()
        if not s_ln or s_ln.startswith(("!", "#")):
            continue
        assert len(s_ln.split()) <= 9
    sp6_rt = read_touchstone(p6)
    np.testing.assert_allclose(sp6_rt.freqs_hz, f_ts, rtol=1e-12)
    np.testing.assert_allclose(sp6_rt.s_matrix, s6, rtol=1e-8, atol=1e-8)

    y_file = tmp_path / "bad_y.s2p"
    y_file.write_text("# GHZ Y RI R 50\n1.0 0.02 0 0 0 0 0 0.02 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Touchstone parameter type 'Y'"):
        read_touchstone(y_file)

    noise_file = tmp_path / "with_noise.s2p"
    noise_file.write_text(
        "# GHZ S RI R 50\n"
        "1.0 0.1 0.0 0.8 0.0 0.8 0.0 0.1 0.0\n"
        "2.0 0.2 0.0 0.7 0.0 0.7 0.0 0.2 0.0\n"
        "1.0 1.5 0.3 45.0 0.2\n"
        "2.0 1.8 0.4 60.0 0.25\n",
        encoding="utf-8",
    )
    spn_rt = read_touchstone(noise_file)
    assert spn_rt.freqs_hz.size == 2
    assert abs(spn_rt.s_matrix[0, 0, 0] - 0.1) < 1e-12
    assert abs(spn_rt.s_matrix[1, 1, 0] - 0.7) < 1e-12

    # 4. rfpack: reject reserved 'manifest' / 'manifest.json' in extra_payloads
    dummy_rec = SolveReceipt(
        engine_identity=EngineIdentity("rfauto-helm", "1.8.1", "test", ("cpu",)),
        ir_hash="",
        s_params=SParamData(
            freqs_hz=f_ts,
            s_matrix=s_rec[:2],
            port_z=np.array([50.0, 50.0]),
            source="test",
        ),
        measured_mask=None,
        convergence={"accuracy_certificate": {"schema_version": "3.0", "passed": True}},
        artifacts={},
        warnings=[],
    )
    with pytest.raises(ValueError, match="reserved"):
        export_rfpack(tmp_path / "bad.rfpack.zip", dummy_rec, extra_payloads={"manifest": {"a": 1}})
    with pytest.raises(ValueError, match="reserved"):
        export_rfpack(
            tmp_path / "bad2.rfpack.zip", dummy_rec, extra_payloads={"manifest.json": {"a": 1}}
        )

    # 5. febi_3d: tiny |k * a_eq| uses Taylor fallback; coincident centroids raise ValueError
    tiny_v = np.array([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0]], dtype=np.float64)
    tiny_t = np.array([[0, 1, 2]], dtype=np.int64)
    z_tiny, _, _ = assemble_febi_radiation_operator(tiny_v, tiny_t, k0=1.0)
    assert np.all(np.isfinite(z_tiny))

    dup_t = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="Coincident triangle centroids"):
        assemble_febi_radiation_operator(tiny_v, dup_t, k0=10.0)

    # 6. report_html: empty freqs, active +20 dB ceiling expansion, NaN/Inf hotspot filtering
    empty_rec: Any = SimpleNamespace(
        s_params=SimpleNamespace(
            freqs_hz=np.zeros(0, dtype=np.float64),
            s_matrix=np.zeros((0, 2, 2), dtype=np.complex128),
        )
    )
    empty_svg = _build_sparam_svg(empty_rec)
    assert "No S-parameter" in empty_svg

    s_gain = np.zeros((3, 2, 2), dtype=np.complex128)
    s_gain[:, 1, 0] = 10.0  # +20 dB
    gain_sp = SParamData(
        freqs_hz=np.array([1e9, 2e9, 3e9], dtype=np.float64),
        s_matrix=s_gain,
        port_z=np.array([50.0, 50.0]),
        source="gain",
    )
    gain_rec = dataclasses.replace(dummy_rec, s_params=gain_sp)
    gain_svg = _build_sparam_svg(gain_rec)
    assert "20 dB" in gain_svg

    hs_html = _build_hotspot_canvas_section(
        (
            np.array([[0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [1.0, 1.0, 1.0]]),
            np.array([1.0, 2.0, float("inf")]),
        )
    )
    assert "nan" not in hs_html.lower()
    assert "inf" not in hs_html.lower()
    assert "DATA = [[0.0000,0.0000,0.0000,0.0000]]" in hs_html
