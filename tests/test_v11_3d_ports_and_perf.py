"""Gate T-31: Real 3D p=2 modal Robin port EM sweeps, SPI field/grad slots & BLAS-3 speed path."""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_parametric_iris_cavity_2p5d
from rfauto_helm.fem.waveguide_3d_ports import (
    build_parallel_plate_3d_fem,
    build_wr90_waveguide_3d_fem,
    parallel_plate_tem_analytical,
    wr90_te10_matched_analytical,
    wr90_te10_modal_analytical,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.solver.parametric_session import ParametricSweepSession
from rfauto_helm.solver.sweep_engine import run_frequency_sweep
from rfauto_helm.spi import SParamData


def test_t31_real_3d_p2_wr90_waveguide_matched_and_50ohm() -> None:
    """T-31a: Real 3D p=2 Nedelec WR-90 modal Robin port sweep vs exact closed-form & contract."""
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    cfg = SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))

    # 1. Wave-impedance matched (S11 ~ 0, S21 ~ exp(-j beta L))
    wg_m = build_wr90_waveguide_3d_fem(nx=4, ny=2, nz=8, order=2, z_ref_ohm=None)
    rec_m, acc_m = run_frequency_sweep(
        freqs,
        wg_m.assemble,
        wg_m.B,
        config=cfg,
        semi_affine_components=wg_m.semi_affine_components,
        coeff_fn=wg_m.coeff_fn,
        s_postprocess_fn=wg_m.s_postprocess,
        s_error_scale_fn=wg_m.s_error_scale,
    )
    s_gold_m = wr90_te10_matched_analytical(freqs, wg_m.length_m, a_m=wg_m.a_m)
    err_m = float(np.max(np.abs(rec_m.s_params.s_matrix - s_gold_m)))
    assert err_m <= 0.02, f"3D p=2 WR-90 matched max |dS|={err_m:.4e} > 0.02"
    assert acc_m.n_anchors <= 12

    # 2. 50-Ohm reference impedance (strong nontrivial reflection |S11| ~ 0.8 + half-wave null)
    wg_50 = build_wr90_waveguide_3d_fem(nx=8, ny=2, nz=12, order=2, z_ref_ohm=50.0)
    rec_50, acc_50 = run_frequency_sweep(
        freqs,
        wg_50.assemble,
        wg_50.B,
        config=cfg,
        semi_affine_components=wg_50.semi_affine_components,
        coeff_fn=wg_50.coeff_fn,
        s_postprocess_fn=wg_50.s_postprocess,
        s_error_scale_fn=wg_50.s_error_scale,
    )
    s_gold_50 = wr90_te10_modal_analytical(freqs, wg_50.length_m, a_m=wg_50.a_m, z_ref_ohm=50.0)
    err_50 = float(np.max(np.abs(rec_50.s_params.s_matrix - s_gold_50)))
    assert err_50 <= 0.02, f"3D p=2 WR-90 50-Ohm max |dS|={err_50:.4e} > 0.02"
    assert acc_50.n_anchors <= 12

    # 3. Verify through rfauto-contract physics referee when installed
    rfauto_contract = pytest.importorskip("rfauto_contract")
    from rfauto_contract.checks.arbitration import arbitrate_solvers
    from rfauto_contract.core.enums import CheckStatus
    from rfauto_contract.plugins.rfauto import network_from_rfauto
    from rfauto_contract.services.diagnosis import diagnose_network

    assert rfauto_contract.__version__
    net_50, mask_50 = network_from_rfauto(rec_50)
    rep_50 = diagnose_network(net_50, origin="em_simulation", measured_mask=mask_50)
    assert rep_50.forensics_clean is True
    sp_g_50 = SParamData(
        freqs_hz=freqs, s_matrix=s_gold_50, port_z=np.array([50.0, 50.0]), source="gold_wr90"
    )
    net_g, _ = network_from_rfauto(sp_g_50)
    arb = arbitrate_solvers(net_50, net_g, max_mag_diff_db=0.5, max_complex_rel_err=0.05)
    assert arb.status == CheckStatus.PASS, f"WR-90 3D arbitration failed: {arb.message}"


def test_t31_real_3d_p2_parallel_plate_tem_mismatched() -> None:
    """T-31b: Real 3D p=2 parallel-plate TEM (Z0~30.1 Ohm vs 50 Ohm, |S11|~0.25) vs analytical."""
    freqs = np.linspace(1.0e9, 10.0e9, 51, dtype=np.float64)
    cfg = SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))

    pp = build_parallel_plate_3d_fem(nx=3, ny=2, nz=8, order=2, z_ref_ohm=50.0)
    rec, acc = run_frequency_sweep(
        freqs,
        pp.assemble,
        pp.B,
        config=cfg,
        semi_affine_components=pp.semi_affine_components,
        coeff_fn=pp.coeff_fn,
        s_postprocess_fn=pp.s_postprocess,
        s_error_scale_fn=pp.s_error_scale,
    )
    s_gold = parallel_plate_tem_analytical(
        freqs,
        length_m=pp.length_m,
        width_m=pp.a_m,
        height_m=pp.b_m,
        eps_r=pp.eps_r,
        z_ref_ohm=50.0,
    )
    err = float(np.max(np.abs(rec.s_params.s_matrix - s_gold)))
    assert err <= 0.02, f"3D p=2 parallel-plate TEM max |dS|={err:.4e} > 0.02"
    assert acc.n_anchors <= 12

    rfauto_contract = pytest.importorskip("rfauto_contract")
    from rfauto_contract.checks.arbitration import arbitrate_solvers
    from rfauto_contract.core.enums import CheckStatus
    from rfauto_contract.plugins.rfauto import network_from_rfauto
    from rfauto_contract.services.diagnosis import diagnose_network

    assert rfauto_contract.__version__
    net, mask = network_from_rfauto(rec)
    rep = diagnose_network(net, origin="em_simulation", measured_mask=mask)
    assert rep.forensics_clean is True
    sp_g_pp = SParamData(
        freqs_hz=freqs, s_matrix=s_gold, port_z=np.array([50.0, 50.0]), source="gold_pp"
    )
    net_g, _ = network_from_rfauto(sp_g_pp)
    arb = arbitrate_solvers(net, net_g, max_mag_diff_db=0.5, max_complex_rel_err=0.05)
    assert arb.status == CheckStatus.PASS, f"Parallel-plate arbitration failed: {arb.message}"


def test_t31_plugin_spi_slots_and_persistent_executor_session() -> None:
    """T-31c: Plugin return_fields/return_gradients SPI slots + persistent executor session."""
    freqs = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    rec = rfauto_helm_solver.solve(
        {
            "case": "wr90_3d_fem",
            "freqs_hz": freqs,
            "return_fields": True,
            "return_gradients": True,
        }
    )
    assert "fields" in rec.artifacts
    assert "gradients" in rec.artifacts and "dS_df_max_abs" in rec.artifacts["gradients"]

    # Persistent ThreadPoolExecutor across multiple rounds inside ParametricSweepSession
    psys = build_parametric_iris_cavity_2p5d(nz=80, nx=12, pml_cells=20, pml_strength=5.0)
    cfg = SolverConfig(hermite_order=1, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2))
    with ParametricSweepSession(
        (psys.K, psys.M_cavity, psys.M_iris),
        psys.B,
        config=cfg,
        symmetry_perms_signs=psys.symmetry_pair,
        max_basis=40,
    ) as sess:
        for ie in (13.0, 14.0, 15.0):
            r_i, _ = sess.sweep(
                freqs,
                psys.make_coeff_fn(ie),
                s_postprocess_fn=psys.s_postprocess,
                s_error_scale_fn=psys.s_error_scale,
            )
            assert r_i.s_params.s_matrix.shape == (21, 2, 2)
    assert sess._executor is None
