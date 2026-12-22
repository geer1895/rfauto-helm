"""T-14: Live `rfauto-contract` physics referee, analytical arbitration & #314 mask check."""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.fem.analytical_gold import wr90_te10_analytical
from rfauto_helm.fem.waveport_2d import solve_rectangular_waveport_2d
from rfauto_helm.plugin import rfauto_helm_solver


@pytest.mark.contract
def test_t14_rfauto_contract_referee_and_wr90_arbitration() -> None:
    """T-14: Verify WR-90 TE10, high-Q cavity & #314 partial mask through rfauto-contract."""
    rfauto_contract = pytest.importorskip("rfauto_contract")
    from rfauto_contract.checks.arbitration import arbitrate_solvers
    from rfauto_contract.core.enums import CheckStatus
    from rfauto_contract.plugins.rfauto import network_from_rfauto
    from rfauto_contract.services.diagnosis import diagnose_network

    assert rfauto_contract.__version__

    # 1. WR-90 TE10 2.5D FDFD vs exact closed-form analytical solution
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    rec_wg = rfauto_helm_solver.solve({"case": "wr90_waveguide", "freqs_hz": freqs})
    net_wg, mask_wg = network_from_rfauto(rec_wg)
    rep_wg = diagnose_network(net_wg, origin="em_simulation", measured_mask=mask_wg)
    assert rep_wg.forensics_clean is True

    # Port separation in default build_wr90_waveguide_2p5d()
    from rfauto_helm.fem.fdfd_2p5d import build_wr90_waveguide_2p5d

    wg = build_wr90_waveguide_2p5d()
    s_gold = wr90_te10_analytical(freqs, wg.port_sep_m, a_m=wg.a_m)
    net_gold, _ = network_from_rfauto(s_gold)
    arb = arbitrate_solvers(net_wg, net_gold, max_mag_diff_db=0.5, max_complex_rel_err=0.15)
    assert arb.status == CheckStatus.PASS, f"WR-90 arbitration failed: {arb.message}"

    # 2. High-Q dual-iris cavity physical axioms check
    rec_cav = rfauto_helm_solver.solve({"case": "cavity_2p5d", "freqs_hz": freqs})
    net_cav, mask_cav = network_from_rfauto(rec_cav)
    rep_cav = diagnose_network(net_cav, origin="em_simulation", measured_mask=mask_cav)
    assert rep_cav.forensics_clean is True

    # 3. #314 partial port excitation -> reciprocity MUST be OUT_OF_SCOPE (never false FAIL!)
    rec_part = rfauto_helm_solver.solve(
        {"case": "wr90_waveguide", "freqs_hz": freqs[:11], "excited_ports": [0]}
    )
    net_part, mask_part = network_from_rfauto(rec_part)
    assert mask_part is not None
    rep_part = diagnose_network(net_part, origin="em_simulation", measured_mask=mask_part)
    rec_checks = [r for r in rep_part.results if "reciprocity" in r.rule_id]
    assert len(rec_checks) == 1
    assert rec_checks[0].status == CheckStatus.OUT_OF_SCOPE

    # 4. 2D dispersive waveport cutoff frequency accuracy vs analytical WR-90 TE10 (6.557 GHz)
    wp2d = solve_rectangular_waveport_2d(0.02286, 0.01016, 24, 12, 10.0e9, n_modes=3)
    fc_te10_ref = 299_792_458.0 / (2.0 * 0.02286)
    rel_fc_err = abs(float(wp2d.fc_hz[0]) - fc_te10_ref) / fc_te10_ref
    assert rel_fc_err <= 5e-3, f"WR-90 TE10 2D cutoff error: {rel_fc_err:.4e}"
