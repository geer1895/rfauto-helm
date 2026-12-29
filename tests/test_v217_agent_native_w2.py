"""Regression tests for rfauto-helm v2.17.0 Agent-Native Wave 2 (§64 Contracts 1, 4, 5, 6).

Covers:
1. Item 7: `--contract-mask` wired into `solve-geom` and `solve-hb`; `smooth_contract_loss_and_grad`
   analytical gradient vs 5-pt central FD `< 1e-6`; `close_board_to_contract` + `--verify-full-cold`
   exact `e_max_db_cold`.
2. Item 8: Honest `loss_waterfall` (`schema_version="1.0"`, `derived=True`,
   `power_balance_residual < 1e-4` with separated blocks; `None` buckets when unseparated).
3. Item 9: 2.5D `model_validity` radar (`out_of_regime` on thick substrate / oversized box,
   `in_regime` on nominal 50-ohm RO4350B microstrip, `h_over_lambda_g=None` on `waveguide_prism`).
4. Item 10: 2-solve adjoint CEGIS `hunt_worst_case_corner` (`n_solves=2`, matches independent cold
   solve, degrades >= mean of 20 random Monte Carlo corners).
5. Item 11: `--baseline` `regression_diff` catches passband PASS->FAIL (`critical=True`) and
   newly appearing out-of-band spurious spikes (`pareto_status`), including mismatched grids.
6. `SKILL.md` byte-identical LF-only mirror parity, zero stray `.pyd`, zero `.vdot` AST nodes.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.prism_board_solver import run_board_case
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.signoff.loss_waterfall import (
    check_board_model_validity,
    compute_loss_waterfall,
)
from rfauto_helm.signoff.regression_diff import compute_regression_diff
from rfauto_helm.solver.contract_closure import (
    close_board_to_contract,
    hunt_worst_case_corner,
    smooth_contract_loss_and_grad,
)
from rfauto_helm.spi import SParamData

_ROOT = Path(__file__).resolve().parent.parent


def test_w2_smooth_contract_loss_grad_matches_5pt_fd() -> None:
    freqs = np.array([2.0e9, 4.0e9, 6.0e9], dtype=np.float64)
    rng = np.random.default_rng(7)
    s_mat = (rng.uniform(0.1, 0.7, (3, 2, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (3, 2, 2))))
    mask = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "rl",
                "f_min_hz": 1.0e9,
                "f_max_hz": 7.0e9,
                "port_out": 1,
                "port_in": 1,
                "op": "<=",
                "limit_db": -12.0,
                "weight": 1.5,
            },
            {
                "id": "il",
                "f_min_hz": 1.0e9,
                "f_max_hz": 7.0e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -2.0,
                "weight": 2.0,
            },
        ],
    }
    loss0, grad_s, meta = smooth_contract_loss_and_grad(freqs, s_mat, mask, beta=2.5)
    assert loss0 > 0.0
    assert meta["worst_margin_db"] is not None

    # 5-point central finite difference check across real and imag components
    eps = 1.0e-5
    max_err = 0.0
    for fi in range(3):
        for po, pi in ((0, 0), (1, 0)):
            for is_imag in (False, True):
                d = (1j * eps) if is_imag else eps
                s_m2 = s_mat.copy()
                s_m1 = s_mat.copy()
                s_p1 = s_mat.copy()
                s_p2 = s_mat.copy()
                s_m2[fi, po, pi] -= 2.0 * d
                s_m1[fi, po, pi] -= d
                s_p1[fi, po, pi] += d
                s_p2[fi, po, pi] += 2.0 * d
                lm2, _, _ = smooth_contract_loss_and_grad(freqs, s_m2, mask, beta=2.5)
                lm1, _, _ = smooth_contract_loss_and_grad(freqs, s_m1, mask, beta=2.5)
                lp1, _, _ = smooth_contract_loss_and_grad(freqs, s_p1, mask, beta=2.5)
                lp2, _, _ = smooth_contract_loss_and_grad(freqs, s_p2, mask, beta=2.5)
                fd = (-lp2 + 8.0 * lp1 - 8.0 * lm1 + lm2) / (12.0 * eps)
                ana = float(grad_s[fi, po, pi].imag if is_imag else grad_s[fi, po, pi].real)
                rel = abs(ana - fd) / max(abs(fd), 1.0)
                max_err = max(max_err, rel)
    assert max_err < 1.0e-6, f"smooth contract grad FD rel err {max_err:.3e} >= 1e-6"


def test_w2_loss_waterfall_and_model_validity_radar() -> None:
    freqs = np.linspace(0.0, 10.0e9, 11, dtype=np.float64)
    res = run_board_case("microstrip_50ohm", freqs, deterministic=True)
    model = res["model"]
    sw = res["sweep"]

    wf = compute_loss_waterfall(
        sw.freqs_hz,
        sw.s_matrices,
        model=model,
        x_hat_batch=sw.x_hat_batch,
        v_real=sw.v_real,
    )
    assert wf["schema_version"] == "1.0"
    assert wf["derived"] is True
    assert wf["power_balance_residual"] < 1.0e-4
    # Must report real dielectric/conductor buckets or honest None
    assert wf["dielectric_loss_db"] is not None
    assert wf["mismatch_loss_db"] >= 0.0

    # Honest null buckets when no separated model blocks are supplied
    wf_bare = compute_loss_waterfall(sw.freqs_hz, sw.s_matrices)
    assert wf_bare["dielectric_loss_db"] is None
    assert wf_bare["conductor_loss_db"] is None
    assert wf_bare["radiation_loss_db"] is None
    assert wf_bare["unseparated_loss_db"] >= 0.0

    # Model validity radar: normal RO4350B microstrip stays in_regime
    v_ok = check_board_model_validity(
        "microstrip_50ohm",
        np.linspace(1.0e9, 10.0e9, 5),
        spec_overrides={
            "sub_height_m": 0.000508,
            "board_width_m": 0.006,
            "air_height_m": 0.0025,
            "eps_r": 3.48,
            "length_m": 0.020,
        },
    )
    assert v_ok["status"] == "in_regime"
    assert v_ok["upgrade_recommended"] is None

    # Thick substrate & oversized box MUST trigger out_of_regime
    v_thick = check_board_model_validity(
        "microstrip_50ohm",
        np.linspace(1.0e9, 25.0e9, 5),
        spec_overrides={"sub_height_m": 0.004, "eps_r": 4.5, "board_width_m": 0.006},
    )
    assert v_thick["status"] == "out_of_regime"
    assert v_thick["upgrade_recommended"] == "solve_geom_3d"

    v_box = check_board_model_validity(
        "microstrip_50ohm",
        np.linspace(1.0e9, 20.0e9, 5),
        spec_overrides={"board_width_m": 0.020, "sub_height_m": 0.0005, "eps_r": 3.48},
    )
    assert v_box["status"] == "out_of_regime"
    assert v_box["checks"]["f_over_fc_box"] >= 0.95

    # Closed waveguide_prism exempts h_over_lambda_g
    v_wg = check_board_model_validity("waveguide_prism", np.linspace(8.2e9, 12.4e9, 5))
    assert v_wg["checks"]["h_over_lambda_g"] is None


def test_w2_closure_cold_verify_and_2solve_worst_case_corner(tmp_path: Path) -> None:
    freqs = np.linspace(1.0e9, 10.0e9, 7, dtype=np.float64)
    mask = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "thru",
                "f_min_hz": 1.0e9,
                "f_max_hz": 10.0e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -0.5,
                "weight": 1.0,
            }
        ],
    }
    res = run_board_case("microstrip_50ohm", freqs, deterministic=True)
    cl = close_board_to_contract(
        res["model"],
        res["sweep"],
        freqs,
        mask,
        verify_full_cold=True,
        case_name="microstrip_50ohm",
    )
    assert cl["verified_full_cold"] is True
    assert cl["final_loss"] < cl["initial_loss"]
    assert cl["n_iters"] >= 1
    assert cl["drift_indicator"] == pytest.approx(cl["max_rel_err_cold"], abs=1e-5)
    # Moving eps_r inside the frozen Krylov basis causes honest drift -> flags reground_recommended
    assert cl["reground_recommended"] == (cl["e_max_db_cold"] > -30.0)
    assert np.isfinite(cl["e_max_db_cold"]) and cl["e_max_db_cold"] < 0.0

    # 2-solve adversarial worst-case corner hunter
    wc = hunt_worst_case_corner(
        "microstrip_50ohm",
        freqs,
        model=res["model"],
        sweep=res["sweep"],
        mask=mask,
        sigma_frac=0.05,
        out_dir=tmp_path / "adv_corner",
    )
    assert wc["n_solves"] == 2
    assert (tmp_path / "adv_corner" / "corner_manifest.json").is_file()

    # Verify adversarial corner matches independent cold solve at those exact params
    adv_cold = run_board_case(
        "microstrip_50ohm",
        np.array([wc["worst_freq_hz"], wc["worst_freq_hz"] * 1.0001]),
        spec_overrides=wc["adversarial_corner_params"],
        deterministic=True,
    )
    s21_adv_db = float(20.0 * np.log10(max(abs(adv_cold["sweep"].s_matrices[0, 1, 0]), 1e-30)))
    assert (s21_adv_db - (-0.5)) == pytest.approx(wc["verified_worst_margin_db"], abs=1e-2)

    # Compare against 20 random Monte Carlo corners (using fast direct LU at f_worst)
    rng = np.random.default_rng(42)
    nom_er = 3.48
    nom_td = 0.0037
    mc_margins = []
    from rfauto_helm.fem.prism_board_solver import build_prism_microstrip_50ohm

    for _ in range(20):
        ov_mc = {
            "eps_r": max(1.0, nom_er * (1.0 + rng.uniform(-0.05, 0.05))),
            "tan_delta": max(0.0, nom_td * (1.0 + rng.uniform(-0.05, 0.05))),
        }
        m_mc_obj = build_prism_microstrip_50ohm(**ov_mc)
        d_mc = m_mc_obj.solve_direct_ruiz(wc["worst_freq_hz"], precision="c64_direct")
        m_mc = float(20.0 * np.log10(max(abs(d_mc["s"][1, 0]), 1e-30))) + 0.5
        mc_margins.append(m_mc)
    assert wc["verified_worst_margin_db"] <= float(np.mean(mc_margins)) + 1e-3


def test_w2_regression_diff_and_cli_contract_mask_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_f = np.linspace(1.0e9, 10.0e9, 19, dtype=np.float64)
    base_s = np.zeros((base_f.size, 2, 2), dtype=np.complex128)
    base_s[:, 1, 0] = 0.90  # -0.92 dB passband, -20 dB OOB below
    base_s[:, 0, 1] = 0.90
    oob = base_f > 7.0e9
    base_s[oob, 1, 0] = 0.10  # -20 dB OOB
    base_s[oob, 0, 1] = 0.10
    base_snp = tmp_path / "base.s2p"
    write_touchstone(
        base_snp,
        SParamData(
            freqs_hz=base_f,
            s_matrix=base_s,
            port_z=np.array([50.0, 50.0]),
            source="test_w2",
        ),
    )

    # Candidate on DIFFERENT grid with passband PASS->FAIL regression + OOB spurious spike
    cand_f = np.linspace(1.0e9, 10.0e9, 37, dtype=np.float64)
    cand_s = np.zeros((cand_f.size, 2, 2), dtype=np.complex128)
    cand_s[:, 1, 0] = 0.50  # -6.02 dB (FAILS >= -2.0 dB!)
    cand_s[:, 0, 1] = 0.50
    oob_c = cand_f > 7.0e9
    cand_s[oob_c, 1, 0] = 0.10
    cand_s[oob_c, 0, 1] = 0.10
    spike_idx = int(np.argmin(np.abs(cand_f - 8.5e9)))
    cand_s[spike_idx, 1, 0] = 0.80  # huge +18 dB spurious spike
    cand_s[spike_idx, 0, 1] = 0.80

    mask = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "passband",
                "f_min_hz": 1.0e9,
                "f_max_hz": 6.0e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -2.0,
            }
        ],
    }
    rd = compute_regression_diff(base_snp, cand_f, cand_s, contract_mask=mask)
    assert rd["pareto_status"] == "strictly_worse"
    assert len(rd["regressed_bands"]) == 1
    assert rd["regressed_bands"][0]["critical"] is True
    assert len(rd["new_spurious_peaks"]) >= 1
    assert rd["new_spurious_peaks"][0]["freq_hz"] == pytest.approx(8.5e9, abs=0.3e9)

    # CLI wiring: solve-geom passes tau_abs_per_freq & solve-hb is honest on unmatched s_db mask
    mask_path = tmp_path / "mask.json"
    mask_path.write_text(json.dumps(mask), encoding="utf-8")
    rc_hb = cli_main(
        [
            "solve-hb",
            "--case",
            "diode_mixer_match",
            "--contract-mask",
            str(mask_path),
            "--json",
        ]
    )
    hb_out = json.loads(capsys.readouterr().out)
    assert rc_hb == 0
    assert hb_out["contract_mask_eval"]["applied"] is True
    # Standard s_db mask has 0 matching HB scalar metrics -> NEVER claim all_passed=True!
    assert hb_out["contract_mask_eval"]["status"] == "out_of_scope"
    assert hb_out["contract_mask_eval"]["all_passed"] is None
    assert len(hb_out["contract_mask_eval"]["unmatched_bands"]) == 1

    # HB mask with a matching scalar metric at f0_hz evaluates honestly
    f0_hb = float(hb_out["f0_hz"])
    hb_scalar_mask = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "gain_chk",
                "f_min_hz": f0_hb * 0.5,
                "f_max_hz": f0_hb * 1.5,
                "metric": "conversion_gain_db",
                "op": ">=",
                "limit_db": -100.0,
            }
        ],
    }
    hb_mask_p = tmp_path / "hb_mask.json"
    hb_mask_p.write_text(json.dumps(hb_scalar_mask), encoding="utf-8")
    rc_hb2 = cli_main(
        [
            "solve-hb",
            "--case",
            "diode_mixer_match",
            "--contract-mask",
            str(hb_mask_p),
            "--json",
        ]
    )
    hb_out2 = json.loads(capsys.readouterr().out)
    assert rc_hb2 == 0
    assert hb_out2["contract_mask_eval"]["status"] in ("pass", "fail", "out_of_scope")

    wg_mask = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "xband",
                "f_min_hz": 8.2e9,
                "f_max_hz": 12.4e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -3.0,
                "weight": 1.0,
            }
        ],
    }
    wg_mask_path = tmp_path / "wg_mask.json"
    wg_mask_path.write_text(json.dumps(wg_mask), encoding="utf-8")
    rc_gm = cli_main(
        [
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--n-freqs",
            "3",
            "--contract-mask",
            str(wg_mask_path),
            "--json",
        ]
    )
    gm_out = json.loads(capsys.readouterr().out)
    assert rc_gm == 0
    assert gm_out["contract_mask_applied"] is True
    assert gm_out["contract_tau_abs_min"] == pytest.approx(5.0e-4, rel=1e-6)
    assert "loss_waterfall" in gm_out

    # --close-to-contract without --contract-mask MUST fail with exit_code=2
    rc_no_mask = cli_main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "3",
            "--close-to-contract",
            "--json",
        ]
    )
    assert rc_no_mask == 2
    capsys.readouterr()

    # 1-port spurious spike detection + disjoint frequency grid rejection + §64 band keys
    f_1p = np.linspace(1.0e9, 10.0e9, 19, dtype=np.float64)
    s_1p_b = np.full((f_1p.size, 1, 1), 0.10, dtype=np.complex128)
    s_1p_c = s_1p_b.copy()
    s_1p_c[14, 0, 0] = 0.90  # +19 dB spurious spike at S11
    b_1p = tmp_path / "base1.s1p"
    write_touchstone(
        b_1p,
        SParamData(freqs_hz=f_1p, s_matrix=s_1p_b, port_z=np.array([50.0]), source="test_w2"),
    )
    rd_1p = compute_regression_diff(b_1p, f_1p, s_1p_c)
    assert len(rd_1p["new_spurious_peaks"]) >= 1
    assert rd_1p["new_spurious_peaks"][0]["port"] == "S11"
    assert {"f_start_hz", "f_stop_hz", "metric"} <= set(rd["regressed_bands"][0].keys())

    from rfauto_helm.limits import HelmStructuredError, compact_payload

    with pytest.raises(HelmStructuredError) as exc_dj:
        compute_regression_diff(b_1p, np.linspace(20.0e9, 30.0e9, 5), s_1p_c[:5])
    assert exc_dj.value.error_code == "DISJOINT_FREQUENCY_GRIDS"

    # Bare non-passive loss_waterfall residual & diagnostic inline preservation
    s_active = np.zeros((3, 2, 2), dtype=np.complex128)
    s_active[:, 1, 0] = 1.2
    wf_np = compute_loss_waterfall(np.array([1e9, 2e9, 3e9]), s_active)
    assert wf_np["power_balance_residual"] > 0.4
    diag_p = compact_payload(
        {"ok": True, "loss_waterfall": wf_np, "big": list(range(200))},
        detail="diagnostic",
        artifact_dir=tmp_path / "art",
    )
    assert "loss_waterfall" in diag_p
    assert "loss_waterfall" not in diag_p.get("artifacts_on_disk", {})

    # Model validity radar reads real via length from ir_obj / model.snap_meta
    from types import SimpleNamespace

    ir_via = SimpleNamespace(
        x_span_m=0.008,
        z_span_m=0.010,
        layers=[SimpleNamespace(y_bot_m=0.0, y_top_m=0.000508)],
        vias=[SimpleNamespace(y_bot_m=0.0, y_top_m=0.0016)],
    )
    mv_via = check_board_model_validity(
        "microstrip_50ohm", np.array([1e9, 5e9]), ir_obj=ir_via
    )
    assert mv_via["checks"]["l_via_over_lambda_g"] is not None
    assert mv_via["checks"]["l_via_over_lambda_g"] > 0.0

    # SKILL.md byte-identical LF-only & zero .vdot / stray .pyd
    s1 = (_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert b"\r\n" not in s1
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()
    pkg = _ROOT / "python" / "rfauto_helm"
    assert list(pkg.rglob("_helm_core*.pyd")) == []
    vdot_hits = sum(
        1
        for p in pkg.rglob("*.py")
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if (isinstance(n, ast.Attribute) and n.attr == "vdot")
        or (isinstance(n, ast.Name) and n.id == "vdot")
    )
    assert vdot_hits == 0


def test_w2_board_diel_adjoint_fd_parity_and_real_closure_step() -> None:
    """Verify (1 - j*tan_delta) exactness on FR4-loss microstrip & strict L-BFGS-B descent."""
    from rfauto_helm.fem.prism_board_solver import build_prism_microstrip_50ohm
    from rfauto_helm.solver.contract_closure import _eval_dS_dtheta_board_diel

    er0, td0 = 4.4, 0.05
    f0 = 5.0e9
    m0 = build_prism_microstrip_50ohm(eps_r=er0, tan_delta=td0)
    d0 = m0.solve_direct_ruiz(f0, precision="c64_direct")
    ana = _eval_dS_dtheta_board_diel(m0, f0, d0["x"], direct_info=d0)

    for pname, nom_v, h_step in (("eps_r", er0, 1.0e-3), ("tan_delta", td0, 1.0e-4)):
        vals_s = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            ov = {"eps_r": er0, "tan_delta": td0}
            ov[pname] = nom_v + mult * h_step
            mi = build_prism_microstrip_50ohm(**ov)
            di = mi.solve_direct_ruiz(f0, precision="c64_direct")
            vals_s.append(np.asarray(di["s"], dtype=np.complex128))
        fd = (-vals_s[3] + 8.0 * vals_s[2] - 8.0 * vals_s[1] + vals_s[0]) / (12.0 * h_step)
        rel = float(np.linalg.norm(ana[pname] - fd) / max(float(np.linalg.norm(fd)), 1.0e-30))
        assert rel < 1.0e-7, f"dS/d{pname} 5-pt FD rel err {rel:.3e} >= 1e-7"

    # Real closure step MUST strictly decrease loss on a mismatched trace with tight S11 spec
    freqs = np.linspace(1.0e9, 8.0e9, 7, dtype=np.float64)
    res_mm = run_board_case(
        "microstrip_50ohm",
        freqs,
        spec_overrides={"trace_width_m": 0.00022, "eps_r": 3.48, "tan_delta": 0.0037},
        deterministic=True,
    )
    mask_s11 = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "rl",
                "f_min_hz": 2.0e9,
                "f_max_hz": 7.0e9,
                "port_out": 1,
                "port_in": 1,
                "op": "<=",
                "limit_db": -25.0,
                "weight": 1.0,
            }
        ],
    }
    cl = close_board_to_contract(
        res_mm["model"],
        res_mm["sweep"],
        freqs,
        mask_s11,
        verify_full_cold=True,
        case_name="microstrip_50ohm",
        spec_overrides={"trace_width_m": 0.00022, "eps_r": 3.48, "tan_delta": 0.0037},
    )
    assert cl["final_loss"] < cl["initial_loss"]
    assert cl["optimized_params"]["eps_r"] != pytest.approx(3.48, abs=1e-4)
    assert cl["verified_full_cold"] is True
    assert cl["e_max_db_cold"] < -20.0


def test_w2_diagnostic_baseline_inline_under_long_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ensure `--baseline --contract-mask --detail diagnostic` stays < 2048 B with inline diff."""
    deep = tmp_path / "long_sandbox_segment_abc123_def456"
    deep.mkdir(parents=True, exist_ok=True)
    assert len(str(deep)) >= 120
    assert len(str(deep)) <= 190
    monkeypatch.setenv("TEMP", str(deep))
    monkeypatch.setenv("TMP", str(deep))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(deep))

    # Build a synthetic baseline with 5 huge spurious-delta spikes + failing passband (worst-case)
    freqs = np.linspace(1.0e9, 10.0e9, 19, dtype=np.float64)
    base_s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    base_s[:, 1, 0] = 0.999  # ~ -0.009 dB passband (PASSES >= -0.05 dB)
    base_s[:, 0, 1] = 0.999
    oob = freqs > 6.0e9
    base_s[oob, 1, 0] = 0.05  # -26 dB OOB so real microstrip (~0 dB) triggers 5 huge spikes
    base_s[oob, 0, 1] = 0.05
    base_snp = deep / "baseline_spurious.s2p"
    write_touchstone(
        base_snp,
        SParamData(
            freqs_hz=freqs,
            s_matrix=base_s,
            port_z=np.array([50.0, 50.0]),
            source="test_w2_diag",
        ),
    )
    mask_obj = {
        "schema_version": "1.0",
        "bands": [
            {
                "id": "passband",
                "f_min_hz": 1.0e9,
                "f_max_hz": 5.5e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -0.05,
                "weight": 1.0,
            }
        ],
    }
    mask_file = deep / "mask.json"
    mask_file.write_text(json.dumps(mask_obj), encoding="utf-8")

    rc = cli_main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "10e9",
            "--n-freqs",
            "19",
            "--baseline",
            str(base_snp),
            "--contract-mask",
            str(mask_file),
            "--detail",
            "diagnostic",
            "--json",
        ]
    )
    out_raw = capsys.readouterr().out
    assert rc == 0
    stdout_bytes = out_raw.strip().encode("utf-8")
    assert len(stdout_bytes) < 2048, f"diagnostic stdout {len(stdout_bytes)} B >= 2048 B"
    payload = json.loads(out_raw)
    assert "regression_diff" in payload
    assert payload["regression_diff"]["pareto_status"] == "strictly_worse"
    assert len(payload["regression_diff"]["new_spurious_peaks"]) >= 1
    assert "_index" not in payload.get("artifacts_on_disk", {})
    assert "regression_diff" not in payload.get("artifacts_on_disk", {})
