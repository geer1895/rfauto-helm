"""Operation True Gold (v2.12.0) end-to-end verification tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, _helm_core, cli
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.materials import polder_ferrite_mu_inv_tensor
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.operators.floquet import (
    BlochFloquetUnitCellSpec,
    solve_bloch_floquet_unit_cell,
)
from rfauto_helm.fem.prism_board_solver import run_board_case
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.io import importers, layout_importers
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.signoff.thermal_noise import compute_twiss_bosma_noise_correlation
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.piecewise_hb import (
    _build_dual_pa_network,
    build_single_tone_grid,
    run_hb_case,
    solve_autonomous_oscillator_hb,
    yparam_to_sparam,
)


def test_v2100_rfjit_cache_dir_end_to_end_cold_warm_and_corrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--rfjit-cache-dir` persists V_real via RfJitSchurCache and hits on warm solve."""
    cache_dir = tmp_path / "board_rfjit"
    freqs = np.linspace(1.0e9, 10.0e9, 11)

    cold = run_board_case(
        "microstrip_50ohm", freqs, max_anchors=6, rfjit_cache_dir=cache_dir
    )
    assert cold["rfjit_cache_hit"] is False
    assert cold["rfjit_key"] is not None
    rfjit_files = list(cache_dir.glob("*.rfjit"))
    assert len(rfjit_files) == 1

    warm = run_board_case(
        "microstrip_50ohm", freqs, max_anchors=6, rfjit_cache_dir=cache_dir
    )
    assert warm["rfjit_cache_hit"] is True
    assert warm["rfjit_key"] == cold["rfjit_key"]
    assert warm["sweep"].saved_factorizations > 0
    rel_s = float(
        np.linalg.norm(warm["sweep"].s_matrices - cold["sweep"].s_matrices)
        / max(np.linalg.norm(cold["sweep"].s_matrices), 1.0e-30)
    )
    assert rel_s < 1.0e-11

    # Corrupt cache file must transparently fall back to cold solve
    raw = bytearray(rfjit_files[0].read_bytes())
    raw[0] ^= 0xFF
    rfjit_files[0].write_bytes(bytes(raw))
    after_corrupt = run_board_case(
        "microstrip_50ohm", freqs, max_anchors=6, rfjit_cache_dir=cache_dir
    )
    assert after_corrupt["rfjit_cache_hit"] is False
    rel_corrupt = float(
        np.linalg.norm(after_corrupt["sweep"].s_matrices - cold["sweep"].s_matrices)
        / max(np.linalg.norm(cold["sweep"].s_matrices), 1.0e-30)
    )
    assert rel_corrupt < 1.0e-12

    # CLI solve-board --rfjit-cache-dir reports cold -> warm in JSON
    cli_cache = tmp_path / "cli_rfjit"
    rc1 = cli.main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "7",
            "--rfjit-cache-dir",
            str(cli_cache),
            "--json",
        ]
    )
    j1 = json.loads(capsys.readouterr().out)
    assert rc1 == 0 and j1["rfjit_cache_hit"] is False
    rc2 = cli.main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "7",
            "--rfjit-cache-dir",
            str(cli_cache),
            "--json",
        ]
    )
    j2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0 and j2["rfjit_cache_hit"] is True
    assert j2["saved_factorizations"] > 0


def test_v2100_autonomous_oscillator_diode_and_colpitts_hemt_and_plugin_guard() -> None:
    """Real nonlinear diode_resonator & 2-node Angelov colpitts_hemt converge + no fake S."""
    d_res = solve_autonomous_oscillator_hb(
        topology="diode_resonator",
        r_ohm=100.0,
        l_h=1.0e-9,
        c_f=1.0e-12,
        g_neg_s=0.02,
        n_harmonics=7,
        tol_rel=1.0e-10,
    )
    assert d_res["topology"] == "diode_resonator"
    assert d_res["converged"] is True
    assert d_res["rel_residual"] <= 1.0e-10
    assert d_res["v_fund_amp_v"] > 0.05
    assert d_res["demir_c_white"] > 0.0 and math.isfinite(d_res["demir_c_white"])

    c_res = solve_autonomous_oscillator_hb(
        topology="colpitts_hemt",
        n_harmonics=5,
        tol_rel=1.0e-9,
    )
    assert c_res["topology"] == "colpitts_hemt"
    assert c_res["converged"] is True
    assert c_res["rel_residual"] <= 1.0e-9
    assert c_res["v_fund_amp_v"] > 0.5
    assert 2.5e9 < c_res["f_osc_hz"] < 5.0e9
    assert c_res["dc_operating_point"]["g_m_s"] > 0.0
    assert 0.0 < c_res["demir_c_white"] < 1.0e-15
    assert all(math.isfinite(v) for v in c_res["phase_noise_white_dbc_hz"])

    # plugin.py must never return a fake all-zero 1x1 SParamData for autonomous oscillators
    with pytest.raises(ValueError, match="fake all-zero 1x1"):
        rfauto_helm_solver.solve({"mode": "hb_oscillator"})


def test_v2100_polder_ferrite_3d_waveguide_nonreciprocal_solve() -> None:
    """Real 3D FEM solve of off-center magnetized Polder ferrite slab proves S21 != S12."""
    f_hz = 10.0e9
    mesh_wg, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.02286, b_m=0.01016, length_m=0.016, nx=4, ny=2, nz=4)
    )
    verts, tets = mesh_wg["vertices"], mesh_wg["tets"]
    cents = verts[tets].mean(axis=1)
    mesh_wg["tet_tags"] = np.where(
        (cents[:, 0] >= 0.003) & (cents[:, 0] <= 0.010), 2, 1
    ).astype(np.int64)
    mu_inv = polder_ferrite_mu_inv_tensor(
        f_hz,
        h0_a_per_m=1.0e5,
        ms_a_per_m=1.4e5,
        delta_h_a_per_m=2.0e3,
        bias_axis=(0.0, 1.0, 0.0),
    )
    mats = {
        1: MaterialSpec(eps_r=1.0),
        2: MaterialSpec(eps_r=12.0, tan_delta=0.002, mu_inv_tensor=mu_inv),
    }
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0),
        12: BoundarySpec(kind="waveport", port_index=1),
    }
    sys_f = build_general_3d_fem_from_tagged_mesh(mesh_wg, mats, bcs, mode_freq_hz=f_hz)
    a_f = sys_f.assemble(f_hz)
    is_sym, rel_asym = check_complex_symmetry(a_f, tol=1.0e-12)
    assert not is_sym and rel_asym > 0.05

    bk = FaerSparseBackend()
    bk.factorize(a_f, is_complex_symmetric=False, precision="complex128")
    x_f = np.asarray(bk.solve(np.asfortranarray(sys_f.B)), dtype=np.complex128)
    bk.close()
    s_f = sys_f.s_postprocess(f_hz, sys_f.B.T @ x_f)

    assert abs(s_f[1, 0] - s_f[0, 1]) > 0.1
    assert float(np.linalg.svd(s_f, compute_uv=False)[0]) <= 1.0 + 1.0e-6


def test_v2100_bosma_passive_noise_honesty_and_active_rejection(tmp_path: Path) -> None:
    """`solve-board --noise-out` labels passive Bosma matrix & rejects non-passive S."""
    noise_path = tmp_path / "bosma.json"
    rc = cli.main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "5",
            "--noise-out",
            str(noise_path),
            "--json",
        ]
    )
    assert rc == 0
    doc = json.loads(noise_path.read_text(encoding="utf-8"))
    assert doc["mode"] == "bosma_passive_thermal_noise_matrix"
    assert doc["method"] == "bosma_passive_thermal_noise_matrix"
    assert doc["derived"] is True
    assert doc["passive_thermal_only"] is True
    assert doc["active_device_noise_included"] is False
    assert doc["is_psd"] is True

    # Active amplifying 2-port (|S21| = 2.0) must be rejected when require_passive=True
    s_active = np.array([[[0.0, 0.0], [2.0, 0.0]]], dtype=np.complex128)
    with pytest.raises(ValueError, match="passive network"):
        compute_twiss_bosma_noise_correlation(
            np.array([2.0e9]), s_active, t0_k=290.0, require_passive=True
        )


def test_v2100_floquet_lumped_probe_phased_array_excitation() -> None:
    """3D p=2 Bloch-Floquet lumped_probe feed is passive and scan-angle dependent."""
    spec = BlochFloquetUnitCellSpec(
        dx_m=0.012,
        dz_m=0.012,
        length_y_m=0.015,
        nx=2,
        ny=4,
        nz=2,
        sub_thickness_m=0.005,
        sub_eps_r=2.2,
        grounded_slab=True,
        n_harmonics_x=0,
        n_harmonics_z=0,
        feed_mode="lumped_probe",
        probe_z0_ohm=50.0,
    )
    r0 = solve_bloch_floquet_unit_cell(spec, np.array([10.0e9]), theta_deg=0.0)
    r40 = solve_bloch_floquet_unit_cell(spec, np.array([10.0e9]), theta_deg=40.0)
    assert r0["feed_mode"] == "lumped_probe"
    assert r40["is_complex_symmetric"] is False
    # Passivity: Re(Z_in) >= 0 and |Gamma_active| <= 1
    assert float(np.real(r0["z_in_ohm"][0])) >= -1.0e-9
    assert float(np.real(r40["z_in_ohm"][0])) > 0.1
    assert abs(complex(r0["gamma_active"][0])) <= 1.0 + 1.0e-9
    assert abs(complex(r40["gamma_active"][0])) < 0.99
    assert abs(complex(r40["z_in_ohm"][0]) - complex(r0["z_in_ohm"][0])) > 1.0


def test_v2100_balanced_pa_dispersive_branch_line_hybrid() -> None:
    """Balanced PA uses exact frequency-dispersive 90-degree branch-line coupler."""
    f0 = 3.5e9
    freqs, _ = build_single_tone_grid(f0, 3)
    y_em, _, _, _, meta = _build_dual_pa_network("balanced_pa_match", freqs, pin_dbm=8.0)
    g_load = float(meta["g_load"][1])
    idx3 = (1, 3, 4)

    def _s3_at(k: int) -> np.ndarray:
        yk = y_em[k][np.ix_(idx3, idx3)].copy()
        yk[2, 2] -= g_load
        return yparam_to_sparam(yk, z0_ohm=50.0)

    s_f0 = _s3_at(1)
    s_2f0 = _s3_at(2)
    # At f0: equal ~-3 dB split, 90 deg quadrature, strong output match
    assert abs(abs(s_f0[2, 0]) - (1.0 / math.sqrt(2.0))) < 0.01
    assert abs(abs(s_f0[2, 1]) - (1.0 / math.sqrt(2.0))) < 0.01
    dphi_f0 = abs(np.degrees(np.angle(s_f0[2, 0] / s_f0[2, 1])))
    assert abs(dphi_f0 - 90.0) < 0.5
    assert abs(s_f0[2, 2]) < 0.01
    # Off-f0 (2*f0): genuine frequency dispersion (not a constant matrix!)
    assert abs(abs(s_2f0[2, 0]) - abs(s_f0[2, 0])) > 0.15
    assert abs(s_2f0[2, 2]) > 0.3

    bp = run_hb_case("balanced_pa_match", f0_hz=f0, n_harmonics=3, pin_dbm=8.0)
    assert bp["converged"] is True and bp["rel_residual"] <= 1.0e-10


def test_v2100_modular_importers_facade_and_version_parity() -> None:
    """`layout_importers.py` is a thin facade over `io/importers/` & versions match 2.12.0."""
    assert __version__ == "2.14.0"
    assert rfauto_helm.__version__ == "2.14.0"
    assert str(_helm_core.core_version()) == "2.14.0"

    facade = Path(layout_importers.__file__)
    assert len(facade.read_text(encoding="utf-8").splitlines()) < 100
    for name in importers.__all__:
        assert getattr(layout_importers, name) is getattr(importers, name)
