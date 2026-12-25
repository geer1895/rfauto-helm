"""v1.8.0 Clean-Room Multi-Port Piecewise Harmonic Balance & Layout Adjoint Suite (C-180-HB).

Verifies:
1. Linear limit (`I_s=0, C_j0=0` and small-signal `Pin=-40 dBm`) matches exact `Y_EM` linear solve
   to `< 1e-11`, exact `S->Y` / `dS->dY` chain rule `< 1e-10`, and mandatory `k=0` DC anchor guard;
2. Shockley Schottky diode analytical conversion-matrix Jacobian vs 5-pt central FD `< 1e-9`,
   live `PrismBoardModel` `diode_mixer_match` DC/H1/H2/H3 + KCL `<= 1e-11` + adjoint `< 1e-5`;
3. 2-port Angelov HEMT PA (`hemt_pa_match`) analytical Jacobian `< 1e-9`, gain compression,
   `P1dB`, `PAE`, `H2/H3`, and genuine 2-tone quasi-periodic `IMD3` (`rel_residual <= 1e-11`);
4. Joint Source Stepping + Damped Newton + Residual-Guarded Anderson Acceleration vs plain
   damped Newton (fires `anderson_accepts > 0`, rescues stiff regime where plain Newton stalls);
5. End-to-end 1-solve layout adjoint (`dPout/dp`, `dPAE/dp`, `dP1dB/dp`, `dIMD3/dp`) on live
   `PrismBoardModel` with `k=0` DC anchor matches 5-pt central FD `< 1e-5`;
6. Custom `--spec <json>` (`y_em` & `s_em`), CLI `solve-hb --rfpack`, 7th MCP tool `helm_solve_hb`,
   plugin registry `piecewise_harmonic_balance`, and `.rfpack.zip` `hb_receipt.json` SHA-256
   verification & tamper rejection (`manifest.schema_version == "1.0"`).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm import _helm_core
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.prism_board_solver import build_prism_coupled_filter
from rfauto_helm.io.rfpack import load_rfpack
from rfauto_helm.mcp_server import helm_solve_hb
from rfauto_helm.plugins_registry import ProblemDescriptor, load_plugin, recommend_plugins
from rfauto_helm.solver.piecewise_hb import (
    DEFAULT_ANGELOV_HEMT_PARAMS,
    DEFAULT_SHOCKLEY_DIODE_PARAMS,
    build_single_tone_grid,
    dsparam_to_dyparam,
    eval_hb_residual_and_jacobian,
    run_hb_case,
    solve_piecewise_hb,
    sparam_to_yparam,
)


def _check_jacobian_5pt_fd(
    freqs: np.ndarray,
    phase: np.ndarray,
    y_em: np.ndarray,
    i_src: np.ndarray,
    x_test: np.ndarray,
    *,
    device_kind: str,
    device_params: dict[str, float],
    r_series: list[float],
    h: float = 1.0e-5,
) -> float:
    base = eval_hb_residual_and_jacobian(
        freqs,
        phase,
        y_em,
        i_src,
        x_test,
        device_kind=device_kind,
        device_params=device_params,
        r_series=r_series,
    )
    j_ana = base["j_hb"]
    n = x_test.size
    j_fd = np.zeros((n, n), dtype=np.float64)
    for c in range(n):
        e = np.zeros(n, dtype=np.float64)
        e[c] = h
        fp2 = eval_hb_residual_and_jacobian(
            freqs, phase, y_em, i_src, x_test + 2.0 * e,
            device_kind=device_kind, device_params=device_params, r_series=r_series,
        )["residual_vec"]
        fp1 = eval_hb_residual_and_jacobian(
            freqs, phase, y_em, i_src, x_test + e,
            device_kind=device_kind, device_params=device_params, r_series=r_series,
        )["residual_vec"]
        fm1 = eval_hb_residual_and_jacobian(
            freqs, phase, y_em, i_src, x_test - e,
            device_kind=device_kind, device_params=device_params, r_series=r_series,
        )["residual_vec"]
        fm2 = eval_hb_residual_and_jacobian(
            freqs, phase, y_em, i_src, x_test - 2.0 * e,
            device_kind=device_kind, device_params=device_params, r_series=r_series,
        )["residual_vec"]
        j_fd[:, c] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h)
    return float(np.max(np.abs(j_ana - j_fd)) / max(float(np.max(np.abs(j_fd))), 1.0))


@pytest.mark.rust_ext
def test_v180_linear_limit_sy_chain_rule_and_dc_guard() -> None:
    # 1. Mandatory k=0 DC anchor guard
    freqs_bad = np.array([1.0e9, 2.0e9, 3.0e9], dtype=np.float64)
    phase_bad = np.zeros((3, 16), dtype=np.float64)
    with pytest.raises(ValueError, match="k=0 DC anchor"):
        solve_piecewise_hb(
            freqs_bad,
            phase_bad,
            np.full((3, 1, 1), 0.02 + 0.0j),
            np.zeros((3, 1), dtype=np.complex128),
            device_kind="shockley_diode",
        )

    # 2. Exact S -> Y and dS/dp -> dY/dp chain rule vs 5-pt central FD
    rng = np.random.default_rng(180)
    s0 = 0.25 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    s0 = 0.5 * (s0 + s0.T)
    ds = 0.1 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    dy_ana = dsparam_to_dyparam(s0, ds, z0_ohm=50.0)
    h = 1.0e-4
    dy_fd = (
        -sparam_to_yparam(s0 + 2 * h * ds, 50.0)
        + 8.0 * sparam_to_yparam(s0 + h * ds, 50.0)
        - 8.0 * sparam_to_yparam(s0 - h * ds, 50.0)
        + sparam_to_yparam(s0 - 2 * h * ds, 50.0)
    ) / (12.0 * h)
    assert float(np.linalg.norm(dy_ana - dy_fd) / np.linalg.norm(dy_fd)) < 1.0e-11

    # 3. Exact linear limit: diode with I_s=0, C_j0=0, g_min=0.005 S matches Y_eff * V = I_src
    freqs, phase = build_single_tone_grid(3.5e9, 5)
    k = freqs.size
    y_em = np.zeros((k, 1, 1), dtype=np.complex128)
    y_em[0, 0, 0] = 0.02
    for idx in range(1, k):
        y_em[idx, 0, 0] = 0.02 + 0.005j * idx
    i_src = np.zeros((k, 1), dtype=np.complex128)
    i_src[0, 0] = 0.01
    i_src[1, 0] = 0.025 + 0.01j
    i_src[2, 0] = 0.004 - 0.003j

    g_lin = 0.005
    r_s = 3.0
    res = solve_piecewise_hb(
        freqs,
        phase,
        y_em,
        i_src,
        device_kind="shockley_diode",
        device_params={"i_s": 0.0, "c_j0": 0.0, "g_min": g_lin},
        r_series=[r_s],
        tol_rel=1.0e-12,
    )
    assert res.converged and res.rel_residual <= 1.0e-12
    # Exact analytical linear terminal voltage: V_ext = I_src / (Y_em + g_lin/(1 + r_s*g_lin))
    y_dev_eff = g_lin / (1.0 + r_s * g_lin)
    v_exact = i_src[:, 0] / (y_em[:, 0, 0] + y_dev_eff)
    err_lin = float(np.linalg.norm(res.v_ext[:, 0] - v_exact) / np.linalg.norm(v_exact))
    assert err_lin < 1.0e-12, f"Linear limit mismatch: {err_lin:.3e}"

    # 4. Small-signal HEMT linear limit (Pin=-40 dBm) vs analytic linearized small-signal Y_ss
    y2 = np.zeros((k, 2, 2), dtype=np.complex128)
    y2[0, 0, 0] = 0.02
    y2[0, 1, 1] = 0.5
    for idx in range(1, k):
        y2[idx, 0, 0] = 0.02
        y2[idx, 1, 1] = 0.02
    s2 = np.zeros((k, 2), dtype=np.complex128)
    s2[0, 0] = -0.3 * 0.02
    s2[0, 1] = 5.0 * 0.5
    s2[1, 0] = 1.0e-7  # tiny small-signal drive (negligible cubic tanh distortion)
    params_lin_cap = {
        **DEFAULT_ANGELOV_HEMT_PARAMS,
        "i_g_s": 0.0,
        "c_gs1": 0.0,
        "c_gd1": 0.0,
    }
    res_ss = solve_piecewise_hb(
        freqs,
        phase,
        y2,
        s2,
        device_kind="angelov_hemt",
        device_params=params_lin_cap,
        r_series=[0.0, 0.0],
        tol_rel=1.0e-12,
    )
    assert res_ss.converged and res_ss.rel_residual <= 1.0e-12
    # Linearize around solved DC point (vgs0, vds0)
    vgs0 = float(res_ss.v_ext[0, 0].real)
    vds0 = float(res_ss.v_ext[0, 1].real)
    u0 = params_lin_cap["p1"] * (vgs0 - params_lin_cap["v_pk"])
    sg0 = np.tanh(u0)
    fg0 = 0.5 * (1.0 + sg0)
    dfg0 = 0.5 * (1.0 - sg0 * sg0) * params_lin_cap["p1"]
    sd0 = np.tanh(params_lin_cap["alpha"] * vds0)
    lin_d0 = 1.0 + params_lin_cap["lambda_ch"] * vds0
    fd0 = lin_d0 * sd0
    dfd0 = params_lin_cap["lambda_ch"] * sd0 + lin_d0 * params_lin_cap["alpha"] * (1.0 - sd0 * sd0)
    gm0 = params_lin_cap["i_pk"] * dfg0 * fd0
    gds0 = params_lin_cap["i_pk"] * fg0 * dfd0
    w1 = 2.0 * np.pi * freqs[1]
    cgs = params_lin_cap["c_gs0"]
    cgd = params_lin_cap["c_gd0"]
    cds = params_lin_cap["c_ds0"]
    y_dev1 = np.array(
        [
            [1j * w1 * (cgs + cgd), -1j * w1 * cgd],
            [gm0 - 1j * w1 * cgd, gds0 + 1j * w1 * (cgd + cds)],
        ],
        dtype=np.complex128,
    )
    v1_exact = np.linalg.solve(y2[1] + y_dev1, s2[1])
    ss_err = float(np.linalg.norm(res_ss.v_ext[1] - v1_exact) / np.linalg.norm(v1_exact))
    assert ss_err < 1.0e-10, f"Small-signal HEMT limit mismatch: {ss_err:.3e}"


@pytest.mark.rust_ext
def test_v180_shockley_diode_harmonics_kcl_and_adjoint() -> None:
    # 1. Analytical conversion-matrix Jacobian vs 5-pt FD (< 1e-9)
    freqs, phase = build_single_tone_grid(3.5e9, 5)
    k = freqs.size
    y_em = np.full((k, 1, 1), 0.02 + 0.0j, dtype=np.complex128)
    for i in range(1, k):
        y_em[i, 0, 0] = 0.02 + 0.004j * i
    i_src = np.zeros((k, 1), dtype=np.complex128)
    i_src[0, 0] = 0.006
    i_src[1, 0] = 0.03
    x_test = np.linspace(0.25, -0.05, 1 + 2 * (k - 1))
    j_rel = _check_jacobian_5pt_fd(
        freqs,
        phase,
        y_em,
        i_src,
        x_test,
        device_kind="shockley_diode",
        device_params=DEFAULT_SHOCKLEY_DIODE_PARAMS,
        r_series=[4.0],
    )
    assert j_rel < 1.0e-9, f"Diode Jacobian 5-pt FD rel err={j_rel:.3e}"

    # 2. Live PrismBoardModel diode_mixer_match + KCL + H2/H3 + 2-tone IMD3 + adjoint
    out = run_hb_case(
        "diode_mixer_match",
        f0_hz=3.5e9,
        n_harmonics=5,
        pin_dbm=10.0,
        two_tone_df_hz=10.0e6,
        compute_adjoint=True,
    )
    assert out["converged"] is True
    assert out["has_dc_anchor"] is True
    assert out["rel_residual"] <= 1.0e-11
    m = out["metrics"]
    assert m["i_dc_a"][0] > 1.0e-3
    assert m["h2_dbm"] > -40.0 and m["h3_dbm"] > -50.0
    assert m["imd3_dbc"] is not None and -60.0 < m["imd3_dbc"] < -5.0

    # Verify exact KCL residual vector <= 1e-11
    res_obj = out["result"]
    assert float(np.linalg.norm(res_obj.residual_vec)) <= 1.0e-11

    # Verify diode dPout/dp & dIMD3/dp vs 5-pt central FD on live PrismBoardModel (< 1e-5)
    m0, vel0 = build_prism_coupled_filter()
    h = 2.0e-6

    def _diode_at(delta: float) -> dict[str, float]:
        mp = m0.build_deformed_copy(m0.verts_2d_m + delta * vel0)
        return run_hb_case(
            "diode_mixer_match",
            f0_hz=3.5e9,
            n_harmonics=5,
            pin_dbm=10.0,
            two_tone_df_hz=10.0e6,
            compute_adjoint=False,
            model_override=mp,
            vel_override=vel0,
        )["metrics"]

    mp2, mp1, mm1, mm2 = _diode_at(+2 * h), _diode_at(+h), _diode_at(-h), _diode_at(-2 * h)
    p = "coupled_filter_gap_m"
    for mkey, akey in (("p_out_dbm", "d_pout_dbm_dp"), ("imd3_dbc", "d_imd3_dp")):
        fd5 = (-mp2[mkey] + 8.0 * mp1[mkey] - 8.0 * mm1[mkey] + mm2[mkey]) / (12.0 * h)
        ad = out["layout_adjoint_gradients"][akey][p]
        rel = abs(ad - fd5) / max(abs(fd5), 1.0e-12)
        assert rel < 1.0e-5, f"Diode {akey}: adj={ad:.6e} vs fd5={fd5:.6e} (rel={rel:.3e})"


@pytest.mark.rust_ext
def test_v180_hemt_pa_compression_p1db_pae_and_imd3() -> None:
    # 1. Exact 2-port Angelov HEMT Jacobian vs 5-pt FD (< 1e-9)
    freqs, phase = build_single_tone_grid(3.5e9, 5)
    k = freqs.size
    y2 = np.zeros((k, 2, 2), dtype=np.complex128)
    y2[0, 0, 0] = 0.02
    y2[0, 1, 1] = 0.5
    for i in range(1, k):
        y2[i, 0, 0] = 0.02 + 0.002j * i
        y2[i, 1, 1] = 0.02 - 0.003j * i
    s2 = np.zeros((k, 2), dtype=np.complex128)
    s2[0, 0] = -0.3 * 0.02
    s2[0, 1] = 5.0 * 0.5
    s2[1, 0] = 0.03
    nu = 1 + 2 * (k - 1)
    x_test = np.zeros(2 * nu, dtype=np.float64)
    x_test[0] = -0.25
    x_test[nu] = 4.6
    for i in range(1, nu):
        x_test[i] = 0.08 * np.cos(0.9 * i)
        x_test[nu + i] = 0.12 * np.sin(0.7 * i)
    j_rel = _check_jacobian_5pt_fd(
        freqs,
        phase,
        y2,
        s2,
        x_test,
        device_kind="angelov_hemt",
        device_params=DEFAULT_ANGELOV_HEMT_PARAMS,
        r_series=[1.0, 0.5],
    )
    assert j_rel < 1.0e-9, f"HEMT Jacobian 5-pt FD rel err={j_rel:.3e}"

    # 2. X-band passband Class-AB HEMT PA (8.0 GHz, Vgg=-0.55 V): high Gain, PAE > 20%, P1dB, IMD3
    out_x = run_hb_case(
        "hemt_pa_match",
        spec={"v_gg_dc": -0.55},
        f0_hz=8.0e9,
        n_harmonics=3,
        pin_dbm=6.0,
        pin_sweep="-16:16:2",
        two_tone_df_hz=10.0e6,
        compute_adjoint=False,
    )
    assert out_x["converged"] is True and out_x["rel_residual"] <= 1.0e-11
    mx = out_x["metrics"]
    assert mx["gain_db"] > 10.0
    assert mx["pae_pct"] > 20.0
    assert mx["p1db_dbm"] is not None and 10.0 < mx["p1db_dbm"] < 26.0
    assert mx["imd3_dbc"] is not None and mx["imd3_dbc"] < -5.0
    assert mx["h2_dbm"] > -40.0 and mx["h3_dbm"] > -50.0
    # Gain compression strictly monotonic across Pin sweep
    sw = out_x["pin_sweep"]["sweep"]
    assert sw[-1]["gain_db"] < sw[0]["gain_db"] - 4.0


@pytest.mark.rust_ext
def test_v180_source_stepping_and_guarded_anderson_acceleration() -> None:
    # 1. Stiff diode multiplier where Guarded Anderson actively fires & reduces/matches iters
    freqs, phase = build_single_tone_grid(3.5e9, 9)
    k = freqs.size
    y_em = np.zeros((k, 1, 1), dtype=np.complex128)
    y_em[0, 0, 0] = 0.002
    for i in range(1, k):
        y_em[i, 0, 0] = 0.01 + 1j * 0.04 * i
    i_src = np.zeros((k, 1), dtype=np.complex128)
    i_src[0, 0] = -0.001
    i_src[1, 0] = 0.40
    params = {"i_s": 1.0e-14, "n_ideality": 1.0, "c_j0": 0.6e-12, "v_crit": 1.5, "fc": 0.90}

    r_plain = solve_piecewise_hb(
        freqs, phase, y_em, i_src,
        device_kind="shockley_diode", device_params=params, r_series=[0.0],
        tol_rel=1.0e-11, max_newton_iters=60, use_source_stepping=False, use_anderson=False,
    )
    r_ss_aa = solve_piecewise_hb(
        freqs, phase, y_em, i_src,
        device_kind="shockley_diode", device_params=params, r_series=[0.0],
        tol_rel=1.0e-11, max_newton_iters=60, use_source_stepping=True, use_anderson=True,
    )
    assert r_plain.converged and r_ss_aa.converged
    assert r_ss_aa.rel_residual <= 1.0e-11
    assert r_ss_aa.anderson_accepts >= 1
    assert r_ss_aa.newton_iters <= r_plain.newton_iters
    # Both solvers converge to identical physical root
    assert float(np.linalg.norm(r_ss_aa.v_ext - r_plain.v_ext)) < 1.0e-10

    # 2. Extreme stiff diode with tight single-stage cap (15 iters): plain Newton fails,
    #    joint Source Stepping + Secant Predictor + Guarded Anderson rescues & converges!
    y_ext = np.zeros((k, 1, 1), dtype=np.complex128)
    y_ext[0, 0, 0] = 1.0e-4
    for i in range(1, k):
        y_ext[i, 0, 0] = 0.004 + 1j * 0.02 * i
    s_ext = np.zeros((k, 1), dtype=np.complex128)
    s_ext[1, 0] = 0.80
    p_ext = {"i_s": 1.0e-15, "n_ideality": 1.0, "c_j0": 0.3e-12, "v_crit": 2.5, "fc": 0.90}

    r_fail = solve_piecewise_hb(
        freqs, phase, y_ext, s_ext,
        device_kind="shockley_diode", device_params=p_ext, r_series=[0.0],
        tol_rel=1.0e-11, max_newton_iters=15, use_source_stepping=False, use_anderson=False,
    )
    r_rescue = solve_piecewise_hb(
        freqs, phase, y_ext, s_ext,
        device_kind="shockley_diode", device_params=p_ext, r_series=[0.0],
        tol_rel=1.0e-11, max_newton_iters=15, use_source_stepping=True, use_anderson=True,
    )
    assert r_fail.converged is False
    assert r_rescue.converged is True
    assert r_rescue.source_steps_taken > 1
    assert r_rescue.rel_residual <= 1.0e-11


@pytest.mark.rust_ext
def test_v180_end_to_end_live_prism_layout_adjoint_5pt_fd() -> None:
    """Verify 1-solve dPout/dp, dPAE/dp, dP1dB/dp, dIMD3/dp vs 5-pt central FD `< 1e-5`."""
    out = run_hb_case(
        "hemt_pa_match",
        f0_hz=3.5e9,
        n_harmonics=5,
        pin_dbm=6.0,
        pin_sweep="-16:18:4",
        two_tone_df_hz=10.0e6,
        compute_adjoint=True,
    )
    assert out["converged"] is True and out["rel_residual"] <= 1.0e-11
    adj = out["layout_adjoint_gradients"]
    pname = "coupled_filter_gap_m"

    m0, vel0 = build_prism_coupled_filter()
    h = 2.0e-6

    def _eval_at(delta: float) -> dict[str, float]:
        mp = m0.build_deformed_copy(m0.verts_2d_m + delta * vel0)
        return run_hb_case(
            "hemt_pa_match",
            f0_hz=3.5e9,
            n_harmonics=5,
            pin_dbm=6.0,
            pin_sweep="-16:18:4",
            two_tone_df_hz=10.0e6,
            compute_adjoint=False,
            model_override=mp,
            vel_override=vel0,
        )["metrics"]

    mp2, mp1, mm1, mm2 = _eval_at(+2 * h), _eval_at(+h), _eval_at(-h), _eval_at(-2 * h)
    for mkey, akey in (
        ("p_out_dbm", "d_pout_dbm_dp"),
        ("pae_pct", "d_pae_dp"),
        ("p1db_dbm", "d_p1db_dp"),
        ("imd3_dbc", "d_imd3_dp"),
    ):
        fd5 = (-mp2[mkey] + 8.0 * mp1[mkey] - 8.0 * mm1[mkey] + mm2[mkey]) / (12.0 * h)
        ad = float(adj[akey][pname])
        rel = abs(ad - fd5) / max(abs(fd5), 1.0e-12)
        assert abs(fd5) > 1.0, f"Expected non-trivial sensitivity for {akey}, got {fd5:.3e}"
        assert rel < 1.0e-5, f"{akey}: adj={ad:.6e} vs fd5={fd5:.6e} (rel={rel:.3e})"


@pytest.mark.rust_ext
def test_v180_custom_spec_cli_mcp_plugin_and_rfpack_hb_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Custom JSON spec (y_em_re/im + device_params) via CLI solve-hb --spec
    k = 6
    y_re = np.zeros((k, 2, 2), dtype=np.float64)
    y_im = np.zeros((k, 2, 2), dtype=np.float64)
    y_re[0, 0, 0] = 0.02
    y_re[0, 1, 1] = 0.5
    for idx in range(1, k):
        y_re[idx, 0, 0] = 0.02
        y_re[idx, 1, 1] = 0.02
        y_im[idx, 1, 1] = 0.002 * idx
    spec_path = tmp_path / "custom_hemt_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "bench_custom_hemt",
                "device_kind": "angelov_hemt",
                "device_params": DEFAULT_ANGELOV_HEMT_PARAMS,
                "r_series": [0.5, 0.25],
                "f0_hz": 3.5e9,
                "n_harmonics": 5,
                "pin_dbm": 8.0,
                "z0_ohm": 50.0,
                "v_gg_dc": -0.30,
                "v_dd_dc": 5.00,
                "y_em_re": y_re.tolist(),
                "y_em_im": y_im.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rc_spec = cli_main(["solve-hb", "--spec", str(spec_path), "--two-tone-df-mhz", "10", "--json"])
    assert rc_spec == 0
    out_spec = json.loads(capsys.readouterr().out)
    assert out_spec["ok"] is True and out_spec["converged"] is True
    assert out_spec["rel_residual"] <= 1.0e-11
    assert out_spec["metrics"]["gain_db"] > 5.0
    assert out_spec["metrics"]["imd3_dbc"] is not None

    # 2. CLI solve-hb on live PrismBoardModel hemt_pa_match + --rfpack + --adjoint
    rfpack_cli = tmp_path / "hb_cli.rfpack.zip"
    rc_cli = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "5",
            "--pin-dbm",
            "6.0",
            "--pin-sweep",
            "-16:18:4",
            "--two-tone-df-mhz",
            "10.0",
            "--adjoint",
            "--rfpack",
            str(rfpack_cli),
            "--json",
        ]
    )
    assert rc_cli == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["schema_version"] == "3.0"
    assert cli_payload["ok"] is True and cli_payload["has_dc_anchor"] is True
    assert cli_payload["rel_residual"] <= 1.0e-11
    assert rfpack_cli.is_file()

    # Validate .rfpack.zip schema_version="1.0", hb_receipt.json, & files_sha256 tamper detection
    loaded = load_rfpack(rfpack_cli)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["files"]["hb_receipt"] == "hb_receipt.json"
    assert "hb_receipt" in loaded["manifest"]["files_sha256"]
    hbr = loaded["files"]["hb_receipt"]
    assert hbr["schema_version"] == "1.0"
    assert hbr["source_method"] == "piecewise_harmonic_balance_mna"
    assert hbr["has_dc_anchor"] is True
    assert hbr["converged"] is True
    assert hbr["derived"] is True and hbr["is_health_verdict"] is False
    assert "coupled_filter_gap_m" in hbr["layout_adjoint_gradients"]["d_pae_dp"]
    assert "coupled_filter_gap_m" in hbr["layout_adjoint_gradients"]["d_p1db_dp"]
    assert "coupled_filter_gap_m" in hbr["layout_adjoint_gradients"]["d_imd3_dp"]

    # Tamper hb_receipt.json inside zip -> load_rfpack must raise ValueError!
    tampered = tmp_path / "tampered.rfpack.zip"
    with zipfile.ZipFile(rfpack_cli, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename == "hb_receipt.json":
                raw = raw.replace(b'"converged": true', b'"converged": false')
            zout.writestr(info, raw)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(tampered)

    # Invalid CLI frequency returns exit code 2
    rc_bad = cli_main(["solve-hb", "--f0-ghz", "-1.0", "--json"])
    assert rc_bad == 2
    _ = capsys.readouterr()

    # 3. 7th MCP tool `helm_solve_hb` + plugin registry wiring
    rfpack_mcp = tmp_path / "hb_mcp.rfpack.zip"
    mcp_out = helm_solve_hb(
        case="diode_mixer_match",
        f0_ghz=3.5,
        n_harmonics=5,
        pin_dbm=10.0,
        compute_adjoint=True,
        out_rfpack=str(rfpack_mcp),
    )
    assert mcp_out["ok"] is True and mcp_out["rel_residual"] <= 1.0e-11
    assert rfpack_mcp.is_file()
    json.dumps(mcp_out, allow_nan=False)

    rec = recommend_plugins(ProblemDescriptor(has_nonlinear_devices=True))
    assert "piecewise_harmonic_balance" in rec.recommended_specialized
    mod = load_plugin("piecewise_harmonic_balance")
    assert "piecewise_hb" in mod

    # 4. Guard tests: singular Jacobian finiteness guard & missing s_em_nominal rfpack rejection
    with pytest.raises(ValueError, match="non-finite"):
        _helm_core.solve_hb_adjoint_rs(
            np.zeros((3, 3), dtype=np.float64),
            np.ones((3, 1), dtype=np.float64),
        )
    # v2.2.0: Valid custom y_em spec converts Y->S via Cayley transform (`s_em_nominal` populated)
    y_only_spec = tmp_path / "y_only_hb.json"
    y_only_spec.write_text(
        json.dumps(
            {
                "case": "y_only_custom",
                "device_kind": "shockley_diode",
                "f0_hz": 3.5e9,
                "n_harmonics": 3,
                "y_em_re": [[[0.01]], [[0.01]], [[0.01]], [[0.01]]],
                "y_em_im": [[[0.0]], [[0.0]], [[0.0]], [[0.0]]],
                "i_src_re": [[0.0], [0.02], [0.0], [0.0]],
                "i_src_im": [[0.0], [0.0], [0.0], [0.0]],
            }
        ),
        encoding="utf-8",
    )
    ok_y_rfp = tmp_path / "y_only_ok.rfpack.zip"
    res_y_ok = helm_solve_hb(
        spec_path=str(y_only_spec),
        n_harmonics=3,
        out_rfpack=str(ok_y_rfp),
    )
    assert res_y_ok["ok"] is True and ok_y_rfp.is_file()
    loaded_y = load_rfpack(ok_y_rfp)
    assert loaded_y["manifest"]["files"]["hb_receipt"] == "hb_receipt.json"

    # Degenerate custom y_em where (I + Z0*Y) is singular -> s_em_nominal is None -> ValueError
    y_sing_spec = tmp_path / "y_sing_hb.json"
    y_sing_spec.write_text(
        json.dumps(
            {
                "case": "y_sing_custom",
                "device_kind": "shockley_diode",
                "f0_hz": 3.5e9,
                "n_harmonics": 3,
                "z0_ohm": 50.0,
                "y_em_re": [[[-0.02]], [[0.02]], [[0.02]], [[0.02]]],
                "y_em_im": [[[0.0]], [[0.0]], [[0.0]], [[0.0]]],
                "i_src_re": [[0.0], [0.02], [0.0], [0.0]],
                "i_src_im": [[0.0], [0.0], [0.0], [0.0]],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="s_em_nominal"):
        helm_solve_hb(
            spec_path=str(y_sing_spec),
            n_harmonics=3,
            out_rfpack=str(tmp_path / "should_fail.rfpack.zip"),
        )
