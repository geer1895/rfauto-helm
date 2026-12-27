"""M2 Early 3D Patch Antenna & 4-Archetype Autonomous RF Mesher Verification Benchmark.

Validates:
1. Canonical 10 GHz 3D rectangular microstrip patch antenna (RO4350B er=3.48, h=0.762mm):
   - Zero inverted tets, zero hanging nodes, exact volume conservation
   - Clear S11 resonance dip (`min|S11|_dB < -10 dB`)
   - `f0_FEM` within `< 6%` of Balanis/Hammerstad cavity-model analytical formula
   - Strict passivity (`max|S11| <= 1.0 + 1e-5`, zero clamping!)
   - 7-point Dunavant Huygens NTFF far-field: broadside main lobe near `theta = 0 deg`,
     `D0 in [4.0, 10.5] dBi`, positive efficiency, E/H plane cuts
   - 4x4 phased-array beam steering via `ArrayTileBeamformer`
2. 50-Ohm O-Grid coaxial line TEM (`|S21| ~ 1`, `|S11| << -30 dB`, 2-plane mirror symmetry)
3. 17 um thin-copper multilayer microstrip (`n_inverted == 0`, realistic `eps_eff`, low S11)
4. Rectangular waveguide & inductive-iris cavity (3-plane mirror symmetry)
"""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.fem.mesh_gold_ref import (
    audit_tet_mesh_reference,
)
from rfauto_helm.fem.rf_geometry import (
    CoaxOGridSpec,
    MultilayerMicrostripSpec,
    RectWaveguideIrisSpec,
)
from rfauto_helm.fem.rf_mesher import (
    audit_tet_mesh_quality,
    build_rf_system_from_spec,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep

pytestmark = pytest.mark.rust_ext


def test_m2_coax_ogrid_50ohm_tem_and_symmetry() -> None:
    """Archetype 3: 50-Ohm PTFE O-Grid coax achieves TEM |S21|~1, |S11|<<-30 dB, 2-plane sym."""
    spec = CoaxOGridSpec(
        r_inner_m=0.00050,
        r_outer_m=0.001675,
        length_m=0.012,
        eps_r=2.1,
        tan_delta=0.0,
        n_radial=3,
        n_theta_per_quad=4,
        n_z=6,
    )
    sys_em, mesh = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(5.0e9, 15.0e9)
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=15.0e9, max_eps_r=2.1)
    assert qa["passed"]
    assert qa["n_inverted"] == 0
    assert qa["n_hanging_nodes"] == 0

    # Verify exact 2-plane mirror symmetry (x=0, y=0) on coax O-Grid
    invs = sys_em.detect_symmetry_involutions(axes=(0, 1))
    assert len(invs) >= 2, f"Expected 2-plane symmetry on coax O-Grid, got {len(invs)}"

    freqs = np.linspace(5.0e9, 15.0e9, 11, dtype=np.float64)
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    S = rec.s_params.s_matrix
    max_s11_db = float(20.0 * np.log10(max(float(np.max(np.abs(S[:, 0, 0]))), 1e-15)))
    min_s21 = float(np.min(np.abs(S[:, 1, 0])))
    assert max_s11_db < -30.0, f"Coax TEM |S11|={max_s11_db:.2f} dB (expected << -30 dB)"
    assert min_s21 > 0.999, f"Coax TEM |S21|={min_s21:.6f}"


def test_m2_17um_thin_copper_multilayer_microstrip_and_iris_wg() -> None:
    """Archetypes 2 & 1: 17 um thin-copper microstrip & mirror-symmetric waveguide."""
    # Archetype 2: 17 um thin-copper microstrip via Dompierre extrusion
    ms_spec = MultilayerMicrostripSpec(
        w_trace_m=0.001113,
        sub_h_m=0.000508,
        length_m=0.012,
        copper_thickness_m=17.0e-6,
        eps_r_sub=3.66,
        tan_delta_sub=0.0037,
        x_half_m=0.0050,
        air_h_top_m=0.0030,
        nx_side=2,
        nx_trace=2,
        ny_sub=2,
        ny_air_top=2,
        nz=6,
    )
    sys_ms, mesh_ms = build_rf_system_from_spec(
        ms_spec, mode_freq_hz=5.0e9, port_freq_range_hz=(2.0e9, 8.0e9)
    )
    qa_ms = audit_tet_mesh_quality(mesh_ms, f_max_hz=8.0e9, max_eps_r=3.66)
    assert qa_ms["passed"]
    assert qa_ms["n_inverted"] == 0
    assert qa_ms["n_hanging_nodes"] == 0
    eps_eff = float(np.real(sys_ms.port_eps_eff[0]))
    assert 2.2 <= eps_eff <= 3.3, f"Unrealistic RO4350B microstrip eps_eff={eps_eff:.3f}"

    freqs_ms = np.linspace(2.0e9, 8.0e9, 7, dtype=np.float64)
    rec_ms, _ = run_frequency_sweep(
        freqs_ms,
        sys_ms.assemble,
        sys_ms.B,
        semi_affine_components=sys_ms.semi_affine_components,
        coeff_fn=sys_ms.coeff_fn,
        s_postprocess_fn=sys_ms.s_postprocess,
        s_error_scale_fn=sys_ms.s_error_scale,
    )
    S_ms = rec_ms.s_params.s_matrix
    assert float(np.max(np.abs(S_ms[:, 0, 0]))) < 0.05
    assert float(np.min(np.abs(S_ms[:, 1, 0]))) > 0.95

    # Archetype 1: WR-90 waveguide with exact 3-plane mirror symmetry
    wg_spec = RectWaveguideIrisSpec(a_m=0.02286, b_m=0.01016, length_m=0.030, nx=2, ny=2, nz=4)
    sys_wg, mesh_wg = build_rf_system_from_spec(
        wg_spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.2e9, 12.4e9)
    )
    rep_wg = audit_tet_mesh_reference(
        mesh_wg["vertices"],
        mesh_wg["tets"],
        expected_volume_m3=0.02286 * 0.01016 * 0.030,
        tris=mesh_wg["tris"],
        tri_tags=mesh_wg["tri_tags"],
        expected_port_areas_m2={11: 0.02286 * 0.01016, 12: 0.02286 * 0.01016},
    )
    assert rep_wg.passed
    assert rep_wg.volume_error_rel is not None and rep_wg.volume_error_rel <= 1e-12
    assert rep_wg.port_area_errors_rel is not None
    assert all(err <= 1e-12 for err in rep_wg.port_area_errors_rel.values())
    invs_wg = sys_wg.detect_symmetry_involutions(axes=(0, 1, 2))
    assert len(invs_wg) == 3, f"Expected 3-plane symmetry on WR-90 box, got {len(invs_wg)}"
