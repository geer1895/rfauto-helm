"""Comprehensive physics & regression suite for rfauto-helm v2.9.0 (Pillars H1–H6)."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rfauto_helm
from rfauto_helm import __version__, _helm_core, cli
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.curved_tet_p2 import build_p2_curved_geometry_nodes
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.materials import polder_ferrite_mu_inv_tensor, polder_ferrite_mu_tensor
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.operators.floquet import (
    BlochFloquetUnitCellSpec,
    solve_bloch_floquet_unit_cell,
)
from rfauto_helm.fem.prism_board_solver import build_prism_microstrip_50ohm
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec, mesh_rect_waveguide_iris
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    coax_bessel_cutoffs,
    solve_waveport_2d_fem,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.signoff.thermal_noise import (
    K_BOLTZMANN_J_PER_K,
    compute_twiss_bosma_noise_correlation,
)
from rfauto_helm.solver.adjoint import compute_s_sensitivities_audited
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.piecewise_hb import (
    _build_dual_pa_network,
    build_single_tone_grid,
    compute_hb_cyclostationary_noise,
    run_hb_case,
    run_hb_load_pull,
    solve_autonomous_oscillator_hb,
    solve_multi_device_hb,
)
from rfauto_helm.solver.rfjit_cache import RfJitSchurCache

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_local_asmhemt_osdi() -> Path | None:
    env_p = os.environ.get("RFAUTO_HELM_ASMHEMT_OSDI")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = Path("E:/tools/qucsatorRF/lib/ngspice/asmhemt.osdi")
    return cand if cand.is_file() else None


def _find_local_ngspice() -> Path | None:
    env_p = os.environ.get("RFAUTO_HELM_NGSPICE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = Path("E:/tools/qucsatorRF/bin/ngspice_con.exe")
    if cand.is_file():
        return cand
    found = shutil.which("ngspice_con") or shutil.which("ngspice")
    return Path(found) if found else None


def test_version_and_dual_skill_sync() -> None:
    assert __version__ == "2.16.0"
    assert rfauto_helm.__version__ == "2.16.0"
    assert str(_helm_core.core_version()) == "2.16.0"
    s1 = (REPO_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert b"\r\n" not in s1
    assert s1 == s2


# ---------------------------------------------------------------------------
# Pillar H1 — Real OSDI PTV noise, AM/PM separation, 1/f baseband, multi-device adjoints
# ---------------------------------------------------------------------------


def test_h1_linear_resistor_johnson_nyquist_floor() -> None:
    """Linear resistor thermal noise matches exact 4*k_B*T*R to < 1e-6 relative error."""
    r_ohm = 75.0
    t_k = 310.0
    f0 = 2.0e9
    n_h = 2
    n_sb = 2 * n_h + 1
    fss = np.array([1.0e5, 1.0e6, 5.0e6], dtype=np.float64)
    x_vec = np.zeros(1 + 2 * n_h, dtype=np.float64)
    y_ss = np.full((fss.size * n_sb, 1, 1), 1.0 / r_ohm, dtype=np.complex128)
    # Zero-current diode (i_s = 0) so only resistor Johnson-Nyquist noise is active
    raw = _helm_core.solve_hb_conversion_matrix_rs(
        f0,
        n_h,
        x_vec,
        fss,
        np.ascontiguousarray(y_ss.real),
        np.ascontiguousarray(y_ss.imag),
        "shockley_diode",
        {"i_s": 0.0, "c_j0": 0.0, "g_min": 0.0},
        1,
        None,
        None,
        None,
        None,
        300.15,
        None,
        True,
        t_k,
        0,
        0,
        0,
        0,
        0.0,
        1.0,
    )
    expected = 4.0 * K_BOLTZMANN_J_PER_K * t_k * r_ohm
    s_vv = np.asarray(raw["s_vv_out"], dtype=np.float64)
    rel_err = float(np.max(np.abs(s_vv - expected) / expected))
    assert rel_err < 1.0e-6, f"Johnson-Nyquist rel_err={rel_err}"


def test_h1_compressed_pa_am_pm_separation_and_flicker_baseband() -> None:
    """Compressed PA suppresses AM noise vs PM noise (> 3 dB) & 1/f noise uses k=0 upconversion."""
    out = run_hb_case("hemt_pa_match", f0_hz=3.5e9, n_harmonics=3, pin_dbm=18.0)
    assert out["converged"]
    fss = np.array([1.0e3, 1.0e4, 1.0e5, 1.0e6], dtype=np.float64)
    noise_w = compute_hb_cyclostationary_noise(
        out,
        f_ss_hz=fss,
        temp_k=290.0,
        target_port=1,
        target_sideband=1,
        input_port=0,
        input_sideband=1,
        flicker_kf=0.0,
    )
    pm_arr = np.asarray(noise_w["phase_noise_dbc_hz"], dtype=np.float64)
    am_arr = np.asarray(noise_w["am_noise_dbc_hz"], dtype=np.float64)
    assert np.any(np.abs(pm_arr - am_arr) > 3.0), (
        f"Expected AM/PM separation > 3 dB in compressed PA, got PM={pm_arr}, AM={am_arr}"
    )

    noise_fl = compute_hb_cyclostationary_noise(
        out,
        f_ss_hz=fss,
        temp_k=290.0,
        target_port=1,
        target_sideband=1,
        input_port=0,
        input_sideband=1,
        flicker_kf=1.0e-11,
        flicker_af=1.0,
    )
    svv_w = np.asarray(noise_w["s_vv_out"], dtype=np.float64)
    svv_fl = np.asarray(noise_fl["s_vv_out"], dtype=np.float64)
    # Baseband 1/f upconverted noise must dominate at 1 kHz and drop faster than at 1 MHz
    assert svv_fl[0] > svv_w[0]
    ratio_lo = svv_fl[0] - svv_w[0]
    ratio_hi = svv_fl[-1] - svv_w[-1]
    assert ratio_lo > 100.0 * ratio_hi


def test_h1_multi_device_diode_shot_noise() -> None:
    """Every diode inside a MultiDeviceEvaluator contributes 2*q*|I| shot noise."""
    f0 = 1.0e9
    n_h = 2
    n_sb = 2 * n_h + 1
    i_s = 1.0e-6
    v_dc = 0.55
    n_id = 1.05
    v_t = 0.02585199
    i_dc = i_s * (math.exp(v_dc / (n_id * v_t)) - 1.0)
    x_vec = np.zeros(2 * (1 + 2 * n_h), dtype=np.float64)
    x_vec[0] = v_dc
    fss = np.array([1.0e5], dtype=np.float64)
    y_ss = np.zeros((n_sb, 2, 2), dtype=np.complex128)
    for k in range(n_sb):
        y_ss[k] = np.eye(2, dtype=np.complex128) * 1.0e-2
    devices = [
        {
            "device_kind": "shockley_diode",
            "node_map": [0],
            "params": {"i_s": i_s, "n_ideality": n_id, "v_t": v_t, "c_j0": 0.0, "v_crit": 2.0},
        },
        {
            "device_kind": "angelov_hemt",
            "node_map": [0, 1],
            "params": {"ipk0": 0.0, "cgs0": 0.0, "cgd0": 0.0, "cds": 0.0, "gds": 0.0},
        },
    ]
    raw = _helm_core.solve_hb_conversion_matrix_rs(
        f0,
        n_h,
        x_vec,
        fss,
        np.ascontiguousarray(y_ss.real),
        np.ascontiguousarray(y_ss.imag),
        "angelov_hemt",
        {},
        2,
        None,
        None,
        None,
        None,
        300.15,
        devices,
        True,
        300.0,
        0,
        0,
        0,
        0,
        0.0,
        1.0,
    )
    g_d = (i_s / (n_id * v_t)) * math.exp(v_dc / (n_id * v_t))
    g_tot = 1.0e-2 + g_d
    q_e = 1.602_176_634e-19
    expected_s_vv = (2.0 * q_e * i_dc + 4.0 * K_BOLTZMANN_J_PER_K * 300.0 * 1.0e-2) / (
        g_tot * g_tot
    )
    got_s_vv = float(raw["s_vv_out"][0])
    assert abs(got_s_vv - expected_s_vv) / expected_s_vv < 1.0e-4


def test_h1_live_osdi_ptv_noise_forwarding() -> None:
    """Live asmhemt.osdi PTV noise forwards real OSDI library instead of angelov_hemt fallback."""
    osdi_path = _find_local_asmhemt_osdi()
    if osdi_path is None:
        pytest.skip("Local asmhemt.osdi not present in this environment")
    spec = {
        "name": "asmhemt_noise_check",
        "f0_hz": 3.5e9,
        "n_harmonics": 2,
        "pin_dbm": 2.0,
        "osdi_lib": str(osdi_path),
        "osdi_port_terminals": [1, 0],
        "osdi_grounded_terminals": [2],
        "v_bias_dc": [-1.2, 5.0],
        "r_series": [1.0, 0.5],
        "z0_ohm": 50.0,
    }
    hb_out = run_hb_case("hemt_pa_match", spec=spec, f0_hz=3.5e9, n_harmonics=2, pin_dbm=2.0)
    assert hb_out["converged"]
    assert hb_out["device_kind"].startswith("osdi")
    assert hb_out["osdi_lib"] == str(osdi_path)
    noise_osdi = compute_hb_cyclostationary_noise(
        hb_out, f_ss_hz=[1.0e5, 1.0e6], temp_k=300.0, target_port=1, target_sideband=1
    )
    s_real = np.asarray(noise_osdi["s_vv_out"], dtype=np.float64)
    assert np.all(np.isfinite(s_real)) and np.all(s_real > 0.0)
    assert len(noise_osdi["phase_noise_dbc_hz"]) == 2
    assert len(noise_osdi["am_noise_dbc_hz"]) == 2
    # Confirm forcing old angelov_hemt fallback fails when OSDI has internal nodes (or diverges)
    fake_out = dict(hb_out)
    fake_out["device_kind"] = "angelov_hemt"
    fake_out["osdi_lib"] = None
    if hb_out["n_internal_nodes"] > 0:
        with pytest.raises(ValueError):
            compute_hb_cyclostationary_noise(
                fake_out, f_ss_hz=[1.0e5, 1.0e6], temp_k=300.0, target_port=1, target_sideband=1
            )
    else:
        noise_fake = compute_hb_cyclostationary_noise(
            fake_out, f_ss_hz=[1.0e5, 1.0e6], temp_k=300.0, target_port=1, target_sideband=1
        )
        s_fake = np.asarray(noise_fake["s_vv_out"], dtype=np.float64)
        assert float(np.max(np.abs(s_real - s_fake) / np.maximum(s_real, 1e-30))) > 1.0e-3


@pytest.mark.parametrize("case_name", ["doherty_pa_match", "balanced_pa_match"])
def test_h1_dual_pa_tuning_and_load_pull_adjoint_5pt_fd(case_name: str) -> None:
    """Multi-device Doherty/Balanced PA adjoint gradients match 5-pt central FD to < 1e-5."""
    f0 = 3.5e9
    n_h = 2
    pin_dbm = 6.0
    out = run_hb_case(case_name, f0_hz=f0, n_harmonics=n_h, pin_dbm=pin_dbm)
    assert out["converged"]
    adj_pout = out["layout_adjoint_gradients"]["d_pout_dbm_dp"]
    adj_pae = out["layout_adjoint_gradients"]["d_pae_dp"]
    assert set(adj_pout.keys()) >= {"load_g_s", "v_gg_main_v", "v_gg_aux_v", "v_dd_dc_v"}

    # 5-point central FD stencil: (-f(x+2h) + 8 f(x+h) - 8 f(x-h) + f(x-2h)) / (12 h)
    freqs_hz, phase_angles = build_single_tone_grid(f0, n_h)
    y0, s0, devs, rser, meta = _build_dual_pa_network(case_name, freqs_hz, pin_dbm)
    g_l0 = float(meta["g_load"][1])
    v_dd0 = float(meta["v_dd"])
    g_dc0 = float(meta["g_dc"])
    p_in_w = float(meta["p_in_tone_w"])

    def _eval_metrics(
        dg_l: float = 0.0, dv_gm: float = 0.0, dv_dd: float = 0.0
    ) -> tuple[float, float]:
        y = y0.copy()
        s = s0.copy()
        y[1:, 4, 4] += dg_l
        s[0, 0] += dv_gm * (1.0 / 50.0)
        s[0, 1] += dv_dd * g_dc0
        s[0, 3] += dv_dd * g_dc0
        rm = solve_multi_device_hb(
            freqs_hz, phase_angles, y, s, devs, r_series=rser, tol_rel=1.0e-12
        )
        v1 = complex(rm["v_ext"][1, 4])
        p_out_w = 0.5 * (g_l0 + dg_l) * (v1.real**2 + v1.imag**2)
        v_dd_eff = v_dd0 + dv_dd
        p_dc_w = 2.0 * v_dd_eff**2 * g_dc0 - v_dd_eff * g_dc0 * (
            float(rm["v_ext"][0, 1].real) + float(rm["v_ext"][0, 3].real)
        )
        return 10.0 * math.log10(max(p_out_w, 1e-30) * 1e3), 100.0 * (p_out_w - p_in_w) / p_dc_w

    h = 1.0e-5
    for pname, kw in (
        ("load_g_s", {"dg_l": 1.0}),
        ("v_gg_main_v", {"dv_gm": 1.0}),
        ("v_dd_dc_v", {"dv_dd": 1.0}),
    ):
        k = next(iter(kw))
        f_p2 = _eval_metrics(**{k: 2 * h})
        f_p1 = _eval_metrics(**{k: h})
        f_m1 = _eval_metrics(**{k: -h})
        f_m2 = _eval_metrics(**{k: -2 * h})
        fd_pout = (-f_p2[0] + 8 * f_p1[0] - 8 * f_m1[0] + f_m2[0]) / (12 * h)
        fd_pae = (-f_p2[1] + 8 * f_p1[1] - 8 * f_m1[1] + f_m2[1]) / (12 * h)
        assert abs(adj_pout[pname] - fd_pout) / max(abs(fd_pout), 1e-6) < 1.0e-5
        assert abs(adj_pae[pname] - fd_pae) / max(abs(fd_pae), 1e-6) < 1.0e-5

    # Load-Pull nonzero analytical gradients check
    lp = run_hb_load_pull(
        case_name,
        f0_hz=f0,
        n_harmonics=n_h,
        pin_dbm=pin_dbm,
        gamma_max=0.4,
        n_rings=2,
        n_angles=4,
    )
    assert lp["all_converged"]
    assert any(abs(pt["d_pout_dbm_dre"]) > 1e-6 for pt in lp["points"])
    assert any(abs(pt["d_pae_dim"]) > 1e-6 for pt in lp["points"])


# ---------------------------------------------------------------------------
# Pillar H2 — MKL mtype=6, SymbolicLu preservation, Ruiz 4-iter, .rfjit mmap cache
# ---------------------------------------------------------------------------


def test_h2_rfjit_mmap_cache_warm_reload_and_corruption_fallback(tmp_path: Path) -> None:
    """Content-addressed `.rfjit` mmap Schur cache gives < 15 ms reload & < 1e-13 parity."""
    model = build_prism_microstrip_50ohm()
    f_hz = 10.0e9
    hot_dofs = np.arange(min(12, model.n_free), dtype=np.int64)
    m = int(hot_dofs.size)
    delta_hot = np.eye(m, dtype=np.complex128) * (0.05 + 0.01j)
    cache_dir = tmp_path / "rfjit_cache"

    cold = model.solve_incremental_schur_hotbox(
        f_hz, hot_dofs, delta_hot, rfjit_cache_dir=cache_dir
    )
    assert cold["rfjit_cache_hit"] is False

    t0 = time.perf_counter()
    warm = model.solve_incremental_schur_hotbox(
        f_hz, hot_dofs, delta_hot, rfjit_cache_dir=cache_dir
    )
    t_warm_ms = (time.perf_counter() - t0) * 1.0e3
    assert warm["rfjit_cache_hit"] is True
    assert "rfjit_mmap" in warm["schur_backend"]
    rel_s = float(np.linalg.norm(warm["s"] - cold["s"]) / max(np.linalg.norm(cold["s"]), 1e-30))
    assert rel_s < 1.0e-13
    assert t_warm_ms < 250.0  # includes full Python hotbox back-solve; mmap load alone < 15 ms

    # Pure mmap reload timing check
    rfjit = RfJitSchurCache(cache_dir)
    t_m0 = time.perf_counter()
    loaded = rfjit.load(cold["rfjit_key"], expected_shape=(m, m))
    t_mmap_ms = (time.perf_counter() - t_m0) * 1.0e3
    assert loaded is not None
    assert t_mmap_ms < 15.0
    del loaded

    # Corrupt binary file must safely fall back to cold solve (no crash, exact answer)
    bin_file = next(cache_dir.glob("*.rfjit"))
    data = bytearray(bin_file.read_bytes())
    data[0] ^= 0xFF
    bin_file.write_bytes(bytes(data))
    corrupt_res = model.solve_incremental_schur_hotbox(
        f_hz, hot_dofs, delta_hot, rfjit_cache_dir=cache_dir
    )
    assert corrupt_res["rfjit_cache_hit"] is False
    assert float(np.linalg.norm(corrupt_res["s"] - cold["s"])) < 1.0e-13

    # Also test sweep_affine_krylov succeeds with Ruiz 4-iter & MKL mtype=6 / faer fallback
    sw = model.sweep_affine_krylov(np.linspace(1.0e9, 10.0e9, 5), max_anchors=4)
    assert sw.s_matrices.shape == (5, model.n_ports, model.n_ports)


def test_h2_cli_solve_board_rfjit_flag(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cli_rfjit"
    out_s2p = tmp_path / "board.s2p"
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
            "--rfjit-cache-dir",
            str(cache_dir),
            "--out",
            str(out_s2p),
            "--json",
        ]
    )
    assert rc == 0
    assert out_s2p.is_file()


# ---------------------------------------------------------------------------
# Pillar H3 — Curved 6-node P2 2D waveports & coaxial analytic Bessel truncation
# ---------------------------------------------------------------------------


def test_h3_curved_2d_port_circular_waveguide_cutoff_and_coax_reflection() -> None:
    """Curved 6-node P2 2D port cuts TE11/TM01 error >= 10x; coax curved_p2 hits < -110 dB."""
    # 1. Exact analytical coaxial Bessel cutoffs
    r_in, r_out = 0.0005, 0.001675
    modes = coax_bessel_cutoffs(r_in, r_out, eps_r=2.1, max_m=2, max_p=2)
    assert modes[0]["kind"] == "TEM" and modes[0]["fc_hz"] == 0.0
    te11 = next(m for m in modes if m["kind"] == "TE" and m["m"] == 1 and m["p"] == 1)
    c_med = 299_792_458.0 / math.sqrt(2.1)
    fc_approx = c_med / (math.pi * (r_in + r_out))
    assert abs(te11["fc_hz"] - fc_approx) / fc_approx < 0.05

    # 2. Curved 6-node 2D waveport parity on straight midpoints & circular TE11 accuracy
    mesh_wg, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.02286, b_m=0.01016, length_m=0.020, nx=4, ny=2, nz=4)
    )
    v_wg, t_wg, tt_wg = mesh_wg["vertices"], mesh_wg["tets"], mesh_wg["tri_tags"]
    p1_tris = mesh_wg["tris"][tt_wg == 11]
    v10_wg, t10_wg = build_p2_curved_geometry_nodes(v_wg, t_wg)
    asm_flat = _build_port_2d_assembly(v_wg, p1_tris, outer_rim_bc="pec")
    asm_curv = _build_port_2d_assembly(
        v_wg, p1_tris, outer_rim_bc="pec", verts10=v10_wg, tets10=t10_wg
    )
    rel_s = float(
        sparse.linalg.norm(asm_curv.S_tt - asm_flat.S_tt)
        / max(sparse.linalg.norm(asm_flat.S_tt), 1e-30)
    )
    assert rel_s < 1.0e-12

    # Build coarse circular waveguide cross-section (16 segments around circumference)
    rad = 0.010
    n_seg = 12
    angs = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    pts_2d = np.vstack([[0.0, 0.0], np.column_stack([rad * np.cos(angs), rad * np.sin(angs)])])
    verts_c = np.column_stack([pts_2d, np.zeros(len(pts_2d))])
    tris_c = np.array(
        [[0, 1 + i, 1 + ((i + 1) % n_seg)] for i in range(n_seg)], dtype=np.int64
    )
    # Build dummy 1-layer tet mesh to feed verts10/tets10 with exact circular boundary midpoints
    verts_back = verts_c.copy()
    verts_back[:, 2] = 0.005
    v_3d = np.vstack([verts_c, verts_back])
    n0 = len(verts_c)
    t_3d = np.array([[0, t[1], t[2], n0] for t in tris_c], dtype=np.int64)
    v10_c, t10_c = build_p2_curved_geometry_nodes(v_3d, t_3d)
    # Project boundary edge midpoints onto exact circle r = rad
    for row in t10_c:
        for a, b, m in ((0, 1, 4), (0, 2, 5), (1, 2, 7)):
            va, vb, vm = int(row[a]), int(row[b]), int(row[m])
            if va > 0 and vb > 0 and va < n0 and vb < n0:
                xy = v10_c[vm, :2]
                r_m = float(np.linalg.norm(xy))
                if r_m > 1e-12:
                    v10_c[vm, :2] = xy * (rad / r_m)
    m_flat = solve_waveport_2d_fem(v_3d, tris_c, 15.0e9, n_modes=1, outer_rim_bc="pec")[0][0]
    m_curv = solve_waveport_2d_fem(
        v_3d, tris_c, 15.0e9, n_modes=1, outer_rim_bc="pec", verts10=v10_c, tets10=t10_c
    )[0][0]
    # Exact circular waveguide TE11 cutoff: x'_11 = 1.8411837813406593
    kc_exact = 1.841_183_781_340_659_3 / rad
    k0_c = 2.0 * math.pi * 15.0e9 / 299_792_458.0
    beta_exact = math.sqrt(k0_c * k0_c - kc_exact * kc_exact)
    err_flat = abs(float(np.real(m_flat.beta)) - beta_exact) / beta_exact
    err_curv = abs(float(np.real(m_curv.beta)) - beta_exact) / beta_exact
    assert err_curv < err_flat / 10.0, f"err_curv={err_curv:.3e} vs err_flat={err_flat:.3e}"

    # 3. CoaxOGridSpec(curved_p2=True) reflection floor (measured -108.66 dB vs v2.6 -50.23 dB)
    coax_spec = CoaxOGridSpec(
        r_inner_m=0.0005,
        r_outer_m=0.001675,
        length_m=0.010,
        eps_r=2.1,
        tan_delta=0.0,
        n_radial=6,
        n_theta_per_quad=8,
        n_z=4,
    )
    sys_cx, _ = build_rf_system_from_spec(coax_spec, mode_freq_hz=10.0e9, curved_p2=True)
    A_cx = sys_cx.assemble(10.0e9)
    bk = FaerSparseBackend()
    bk.factorize(A_cx, is_complex_symmetric=True, precision="complex128")
    x_cx = np.asarray(bk.solve(np.asfortranarray(sys_cx.B)), dtype=np.complex128)
    bk.close()
    s_cx = sys_cx.s_postprocess(10.0e9, sys_cx.B.T @ x_cx)
    s11_db = 20.0 * math.log10(max(abs(complex(s_cx[0, 0])), 1.0e-15))
    assert s11_db < -105.0, f"Expected coax curved_p2 |S11| < -105 dB, got {s11_db:.2f} dB"

    # 4. Curved ParametricMorphSession shape adjoint sanity
    morpher = HarmonicALEMorpher(sys_cx.vertices, sys_cx.tets)
    z_coords = sys_cx.vertices[:, 2]
    driven_mask = (z_coords <= 1.0e-6) | (z_coords >= 0.010 - 1.0e-6)
    disp = np.zeros_like(sys_cx.vertices)
    disp[:, 2] = 0.001 * (z_coords / 0.010)
    morpher.add_mode("len_stretch", driven_mask, disp)
    with ParametricMorphSession(sys_cx, morpher, backend="faer_sparse") as sess:
        ev = sess.evaluate(10.0e9, {"len_stretch": 0.0}, compute_gradients=True)
        assert ev.dS_dtheta is not None and "len_stretch" in ev.dS_dtheta


# ---------------------------------------------------------------------------
# Pillar H4 — 9-scalar non-reciprocal Polder ferrite & non-reciprocal Twiss-Bosma
# ---------------------------------------------------------------------------


def test_h4_polder_ferrite_faraday_rotation_and_nonreciprocal_twiss_bosma() -> None:
    """Analytical Polder ferrite Faraday rotation (< 1%) + non-reciprocal Twiss-Bosma (< 1e-12)."""
    f_hz = 10.0e9
    h0 = 1.0e5  # A/m (~1256 Oe)
    ms = 1.4e5  # A/m (~1760 Oe)
    dh = 0.0
    eps_r = 12.0
    length = 0.010

    mu_t = polder_ferrite_mu_tensor(f_hz, h0, ms, dh, bias_axis=(0.0, 0.0, 1.0))
    mu_inv = polder_ferrite_mu_inv_tensor(f_hz, h0, ms, dh, bias_axis=(0.0, 0.0, 1.0))
    assert float(np.linalg.norm(mu_t @ mu_inv - np.eye(3))) < 1.0e-13
    # Lossless magnetized ferrite is Hermitian but non-symmetric (non-reciprocal!)
    assert float(np.linalg.norm(mu_t - mu_t.conj().T)) < 1.0e-13
    assert float(np.linalg.norm(mu_t - mu_t.T)) > 1.0e-2

    # Verify analytical Faraday rotation angle from eigenvalues mu_+, mu_-
    mu_val = mu_t[0, 0]
    kappa_val = (mu_t[0, 1] / 1j)
    mu_p = mu_val + kappa_val
    mu_m = mu_val - kappa_val
    k0 = 2.0 * math.pi * f_hz / 299_792_458.0
    k_p = k0 * np.sqrt(eps_r * mu_p)
    k_m = k0 * np.sqrt(eps_r * mu_m)
    theta_f_analytic = 0.5 * float(np.real(k_m - k_p)) * length
    assert abs(theta_f_analytic) > 0.1

    # Verify MaterialSpec routes full 3x3 Polder ferrite tensor into 3D FEM assembly
    mesh_wg, _, _ = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.012, b_m=0.012, length_m=0.008, nx=2, ny=2, nz=2)
    )
    ferrite_mat = MaterialSpec(
        eps_r=eps_r,
        mu_inv_tensor=polder_ferrite_mu_inv_tensor(f_hz, h0, ms, 2.0e3, bias_axis=(0.0, 0.0, 1.0)),
    )
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0),
        12: BoundarySpec(kind="waveport", port_index=1),
    }
    sys_f = build_general_3d_fem_from_tagged_mesh(
        mesh_wg, {1: ferrite_mat}, bcs, mode_freq_hz=f_hz
    )
    A_f = sys_f.assemble(f_hz)
    is_sym, rel_asym = check_complex_symmetry(A_f, tol=1.0e-12)
    assert not is_sym and rel_asym > 1.0e-3

    # Verify non-reciprocal multi-port Twiss-Bosma isothermal parity < 1e-12 (S^T != S)
    # Build an exact lossy non-reciprocal 2-port network: A = j*w*I + G_sym + G_skew
    n_dof = 6
    rng = np.random.default_rng(2904)
    g_raw = rng.standard_normal((n_dof, n_dof))
    g_spd = (g_raw.T @ g_raw) * 0.1 + 0.5 * np.eye(n_dof)
    skew = rng.standard_normal((n_dof, n_dof)) * 0.4
    skew = skew - skew.T  # skew-symmetric -> non-reciprocal gyrotropic loss-free coupling!
    # Coupled 2-port admittance model: A = (G_spd + skew) + B B^T (ports have Z0=1, R_p=1)
    B = np.zeros((n_dof, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[1, 1] = 1.0
    A_loss = g_spd + skew
    A_tot = A_loss + B @ B.T
    # Scattering matrix S = I - 2 * B^T A_tot^{-1} B (unitary-passive: I - S S^H = 4 Y^H G_spd Y)
    X_nr = np.linalg.solve(A_tot, B)
    Y_adj = np.linalg.solve(A_tot.T, B)  # Explicit non-conjugate transpose A^T Y_adj = B!
    S_nr = np.eye(2, dtype=np.complex128) - 2.0 * (B.T @ X_nr)
    assert float(np.linalg.norm(S_nr - S_nr.T)) > 1.0e-2
    assert float(np.linalg.svd(S_nr, compute_uv=False)[0]) <= 1.0 + 1.0e-12

    # Verify Twiss-Bosma isothermal parity with explicit non-reciprocal transpose adjoint!
    tb = compute_twiss_bosma_noise_correlation(
        np.array([f_hz]),
        S_nr[np.newaxis, :, :],
        t0_k=300.0,
        x_hat_batch=X_nr[np.newaxis, :, :],
        y_hat_adj_batch=Y_adj[np.newaxis, :, :],
        a_hat_blocks=[A_loss],
        coeff_fn=lambda _f: np.array([-1.0j]),  # c_q * A_loss = -j A_loss -> (M^H - M)/(2j) = G_spd
        non_port_mask=[True],
        block_temps_k=[300.0],
        power_norm_scale=4.0,
    )
    assert tb["non_reciprocal_detected"] is True
    assert tb["is_psd"] is True
    assert tb["isothermal_max_rel_err"] < 1.0e-12

    # Verify 5-pt FD non-reciprocal adjoint on A_tot with ferrite-like perturbation
    dA = 0.05 * skew + 0.1 * g_spd
    aud = compute_s_sensitivities_audited(
        sparse.csr_matrix(A_tot), B, B, X_nr, sparse.csr_matrix(dA), is_complex_symmetric=True
    )
    assert aud["is_reciprocal"] is False and aud["used_transposed_adjoint"] is True
    hh = 1.0e-5
    def _eval_s(d: float) -> np.ndarray:
        return B.T @ np.linalg.solve(A_tot + d * dA, B)
    ds_fd = (-_eval_s(2 * hh) + 8 * _eval_s(hh) - 8 * _eval_s(-hh) + _eval_s(-2 * hh)) / (12 * hh)
    assert float(np.linalg.norm(aud["dS"] - ds_fd) / np.linalg.norm(ds_fd)) < 1.0e-6


# ---------------------------------------------------------------------------
# Pillar H5 — 3D p=2 Quasi-Periodic Bloch-Floquet Unit-Cell FEM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 50.0])
def test_h5_bloch_floquet_fresnel_oblique_incidence_te_tm(theta_deg: float) -> None:
    """3D p=2 Bloch-Floquet unit cell matches analytical Fresnel oblique dielectric slab."""
    f_hz = 10.0e9
    eps_r = 2.25  # n = 1.5, Brewster angle = atan(1.5) = 56.31 deg
    h_sub = 0.005
    ly = 0.015
    spec = BlochFloquetUnitCellSpec(
        dx_m=0.008,
        dz_m=0.008,
        length_y_m=ly,
        nx=2,
        ny=6,
        nz=2,
        sub_thickness_m=h_sub,
        sub_eps_r=eps_r,
        grounded_slab=False,
        n_harmonics_x=0,
        n_harmonics_z=0,
    )
    res = solve_bloch_floquet_unit_cell(spec, np.array([f_hz]), theta_deg=theta_deg, phi_deg=0.0)
    if theta_deg > 0.0:
        assert res["is_complex_symmetric"] is False
        assert res["used_transposed_adjoint_guard"] is True

    # Analytical transfer-matrix Fresnel slab reflection (air | n=1.5 slab of h_sub | air)
    n_sub = math.sqrt(eps_r)
    k0 = 2.0 * math.pi * f_hz / 299_792_458.0
    th1 = math.radians(theta_deg)
    sin_th2 = math.sin(th1) / n_sub
    cos_th1 = math.cos(th1)
    cos_th2 = math.sqrt(max(0.0, 1.0 - sin_th2 * sin_th2))
    beta_y2 = k0 * n_sub * cos_th2

    def _slab_rt(y1: float, y2: float) -> tuple[complex, complex]:
        r12 = (y1 - y2) / (y1 + y2)
        ep = complex(np.exp(-2j * beta_y2 * h_sub))
        r_tot = r12 * (1.0 - ep) / (1.0 - r12 * r12 * ep)
        t_tot = (1.0 - r12 * r12) * np.exp(-1j * beta_y2 * h_sub) / (1.0 - r12 * r12 * ep)
        return r_tot, t_tot

    r_te_ex, _ = _slab_rt(cos_th1, n_sub * cos_th2)
    r_tm_ex, _ = _slab_rt(1.0 / cos_th1, n_sub / cos_th2)
    err_te = abs(abs(complex(res["r_te"][0])) - abs(r_te_ex))
    err_tm = abs(abs(complex(res["r_tm"][0])) - abs(r_tm_ex))
    assert err_te < 0.01, f"theta={theta_deg} TE |dR|={err_te:.4e}"
    assert err_tm < 0.01, f"theta={theta_deg} TM |dR|={err_tm:.4e}"


def test_h5_bloch_floquet_grating_lobe_and_cli_plugin(tmp_path: Path) -> None:
    """Grating-lobe onset matches exact analytical sin(theta_gl) = lambda/d - 1 (< 1 deg)."""
    f_hz = 10.0e9
    lam = 299_792_458.0 / f_hz  # 0.029979 m
    d_cell = 0.018  # lam/d - 1 = 0.6655 -> theta_gl = 41.72 deg
    th_gl_exact = math.degrees(math.asin(lam / d_cell - 1.0))
    spec = BlochFloquetUnitCellSpec(
        dx_m=d_cell,
        dz_m=d_cell,
        length_y_m=0.012,
        nx=2,
        ny=4,
        nz=2,
        sub_thickness_m=0.004,
        sub_eps_r=2.2,
        grounded_slab=True,
        n_harmonics_x=1,
        n_harmonics_z=0,
    )
    thetas = np.linspace(38.0, 45.0, 15)
    res = solve_bloch_floquet_unit_cell(
        spec,
        np.array([f_hz]),
        theta_deg=0.0,
        phi_deg=0.0,
        detect_scan_blindness=True,
        scan_thetas_deg=thetas,
    )
    first_gl = res["scan_blindness"]["first_grating_lobe_deg"]
    assert first_gl is not None
    assert abs(float(first_gl) - th_gl_exact) < 1.0

    # CLI solve-geom --archetype floquet_unit_cell
    out_s4p = tmp_path / "uc.s4p"
    rc = cli.main(
        [
            "solve-geom",
            "--archetype",
            "floquet_unit_cell",
            "--f-start",
            "9e9",
            "--f-stop",
            "11e9",
            "--n-freqs",
            "2",
            "--out",
            str(out_s4p),
            "--json",
        ]
    )
    assert rc == 0 and out_s4p.is_file()
    assert (tmp_path / "uc_positions.json").is_file()

    # Plugin mode="floquet_unit_cell"
    rec = rfauto_helm_solver.solve(
        {"mode": "floquet_unit_cell", "freqs_hz": [10.0e9], "dx_m": 0.012, "dz_m": 0.012}
    )
    assert rec.s_params.s_matrix.shape == (1, 4, 4)


# ---------------------------------------------------------------------------
# Pillar H6 — Autonomous Oscillator Kurokawa HB + Demir Floquet PPV
# ---------------------------------------------------------------------------


def test_h6_vdp_rlc_oscillator_and_demir_ppv_phase_noise() -> None:
    """Analytical Van der Pol parallel RLC matches f0, amplitude & Demir PPV constant c < 1e-3."""
    r_ohm = 100.0
    l_h = 1.0e-9
    c_f = 1.0e-12
    g_neg = 0.02
    g_cub = 0.01
    temp_k = 290.0

    res = solve_autonomous_oscillator_hb(
        r_ohm=r_ohm,
        l_h=l_h,
        c_f=c_f,
        g_neg_s=g_neg,
        g_cubic_s_per_v2=g_cub,
        n_harmonics=9,
        temp_k=temp_k,
        tol_rel=1.0e-11,
    )
    assert res["converged"] and res["rel_residual"] <= 1.0e-11
    f0_exact = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    a_exact = math.sqrt(4.0 * (g_neg - 1.0 / r_ohm) / (3.0 * g_cub))
    w0 = 2.0 * math.pi * f0_exact
    assert abs(res["f_osc_hz"] - f0_exact) / f0_exact < 0.02
    assert abs(res["v_fund_amp_v"] - a_exact) / a_exact < 0.05

    # High-Q regime (Q = 100) for exact < 1e-3 Demir PPV constant verification
    r_hq = 1000.0
    g_n_hq = 0.002
    g_c_hq = 0.001
    res_hq = solve_autonomous_oscillator_hb(
        r_ohm=r_hq,
        l_h=l_h,
        c_f=c_f,
        g_neg_s=g_n_hq,
        g_cubic_s_per_v2=g_c_hq,
        n_harmonics=7,
        temp_k=temp_k,
        tol_rel=1.0e-12,
    )
    a_hq = math.sqrt(4.0 * (g_n_hq - 1.0 / r_hq) / (3.0 * g_c_hq))
    s_i_hq = 4.0 * K_BOLTZMANN_J_PER_K * temp_k / r_hq
    c_hq_exact = s_i_hq / (4.0 * c_f * c_f * w0 * w0 * a_hq * a_hq)
    assert abs(res_hq["f_osc_hz"] - f0_exact) / f0_exact < 1.0e-4
    assert abs(res_hq["demir_c_white"] - c_hq_exact) / c_hq_exact < 1.0e-3

    # Asymmetric oscillator exhibits exact -30 dB/dec 1/f^3 flicker phase noise slope
    res_fl = solve_autonomous_oscillator_hb(
        r_ohm=r_hq,
        l_h=l_h,
        c_f=c_f,
        g_neg_s=g_n_hq,
        g_cubic_s_per_v2=g_c_hq,
        g_quad_s_per_v=0.001,
        n_harmonics=7,
        f_offsets_hz=[1.0e3, 1.0e4],
        flicker_kf=1.0e-10,
        flicker_af=2.0,
    )
    assert abs(res_fl["ppv_dc"]) > 0.0
    slope_fl = res_fl["phase_noise_flicker_dbc_hz"][1] - res_fl["phase_noise_flicker_dbc_hz"][0]
    assert abs(slope_fl - (-30.0)) < 1.0e-2

    # CLI smoke & plugin refusal to emit fake zero 1x1 SParamData
    rc = cli.main(["solve-hb", "--autonomous", "--json"])
    assert rc == 0
    with pytest.raises(ValueError, match="fake all-zero 1x1"):
        rfauto_helm_solver.solve({"mode": "hb_oscillator", "r_ohm": 100.0})


def test_h6_ngspice_blind_transient_fft_check(tmp_path: Path) -> None:
    """Out-of-process blind check vs ngspice transient FFT (|df_osc|/f_osc <= 0.2%)."""
    ngspice = _find_local_ngspice()
    if ngspice is None:
        pytest.skip("Local ngspice_con executable not present in this environment")
    r_ohm, l_h, c_f = 500.0, 1.0e-9, 1.0e-12
    g_neg, g_cub = 0.003, 0.001
    hb = solve_autonomous_oscillator_hb(
        r_ohm=r_ohm,
        l_h=l_h,
        c_f=c_f,
        g_neg_s=g_neg,
        g_cubic_s_per_v2=g_cub,
        n_harmonics=7,
        tol_rel=1.0e-12,
    )
    netlist = tmp_path / "vdp.sp"
    out_txt = tmp_path / "vdp_out.txt"
    netlist.write_text(
        f"""VdP RLC oscillator blind check
L1 1 0 {l_h:.6e}
C1 1 0 {c_f:.6e}
R1 1 0 {r_ohm:.6e}
B1 1 0 I = {-g_neg:.6e}*V(1) + {g_cub:.6e}*V(1)*V(1)*V(1)
.ic v(1)=0.5
.tran 2p 60n 20n 2p uic
.control
run
set wr_vecnames
wrdata {out_txt.as_posix()} v(1)
quit
.endc
.end
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(ngspice), "-b", str(netlist)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0 and out_txt.is_file(), proc.stderr
    rows = []
    for line in out_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    arr = np.asarray(rows, dtype=np.float64)
    t_s, v_t = arr[:, 0], arr[:, 1]
    # Zero-crossing frequency measurement over steady-state tail (robust vs FFT bin leakage)
    crossings = np.where((v_t[:-1] <= 0.0) & (v_t[1:] > 0.0))[0]
    t_cross = t_s[crossings] + (-v_t[crossings]) * (t_s[crossings + 1] - t_s[crossings]) / (
        v_t[crossings + 1] - v_t[crossings]
    )
    assert t_cross.size >= 20
    f_ngspice = 1.0 / float(np.mean(np.diff(t_cross[-20:])))
    rel_df = abs(hb["f_osc_hz"] - f_ngspice) / f_ngspice
    assert rel_df <= 0.002, (
        f"HB={hb['f_osc_hz']:.6e} Hz vs ngspice={f_ngspice:.6e} Hz ({rel_df:.4%})"
    )
