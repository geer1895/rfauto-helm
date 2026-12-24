"""v2.0 Wave B Verification Suite: OSDI v0.3/v0.4 Loader, External .sNp, Load-Pull & FAER LRU.

Verifies:
1. `V2-01` Clean-room Apache-2.0 OSDI v0.3 (240 B) & v0.4 (328 B) dynamic loader via a
   minimal pure-Rust `cdylib` test fixture (zero OpenVAF / ngspice CI dependency):
   - Multi-descriptor stride stepping (`cleanroom_diode_rs` + `cleanroom_resistor`),
     `osdi_log` callback safety, `max_abs_lim_rhs == 0.0`;
   - Exact `< 1e-12` equivalence vs built-in `ShockleyDiodeDevice` WITH active internal
     node `a_int` (`r_s = 4.0 Ohm`, `n_internal_nodes == 1`) AND collapsible node elimination
     (`r_s = 0.0`, `n_internal_nodes == 0`);
   - Exact 1-solve transpose adjoint (`dPout/dp`, `dIMD3/dp`) with OSDI internal node
     vs 5-pt FD `< 1e-5`;
   - `ENH-02`: External Touchstone `.sNp` (`--em-snp`) + `--osdi-lib` / `--osdi-model` /
     `--osdi-params` through `run_hb_case`, CLI `solve-hb`, `schema --target hb`, and MCP
     `helm_solve_hb`.
2. `V2-02` + `ENH-03` Smith-Chart Load-Pull / Source-Pull:
   - Single-point `embed_load_pull_point` + `solve_hb_adjoint_rs` (1 LU!) with explicit
     `dG_L/dGamma_L`, `dY_L/dGamma_L`, `dY_eq`, `dH_L`, `dI_eq`: verifies `grad_{Gamma_L}`
     for `PAE`, `Pout`, `IMD3` AND Source-Pull `grad_{Gamma_S}` vs 5-pt central FD `< 1e-5`;
   - Batched `run_hb_load_pull` outward radial-MST tangent continuation up to `|Gamma_L| = 0.90`
     (100% convergence, `max_rel_residual <= 1e-11`, tangent gradient matches 5-pt FD `< 1e-5`);
   - CLI `solve-hb --load-pull --report <html> --rfpack <zip>`, MCP `helm_load_pull`,
     `load_pull_receipt.json` SHA-256 tamper rejection, and Zero-CDN Loop Bench HTML checks.
3. `V2-10` FAER In-RAM LRU Slot Eviction & Ruiz Symbolic/Numeric Factor Reuse:
   - `FaerSymbolicPool(max_live_slots=2)` caps `n_live_slots <= 2`, evicts LRU, lazily
     re-factorizes on revisit with `< 1e-12` primal & transpose solve accuracy;
   - `ParametricSweepSession` releases per-round numeric slots while keeping `SymbolicLu`;
   - `PrismBoardModel.sweep_affine_krylov` reuses `RuizFaerSymbolicPool` (1 `SymbolicLu`
     across all anchors, 1 numeric `Lu` per `(x, dx)` anchor) with identical S-parameters.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core, cli
from rfauto_helm.backends.faer_sparse_backend import FaerSymbolicPool
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.prism_board_solver import (
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_stripline_50ohm,
)
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.io.rfpack import load_rfpack
from rfauto_helm.mcp_server import helm_load_pull, helm_solve_hb
from rfauto_helm.report_html import render_load_pull_report_html
from rfauto_helm.solver.parametric_session import ParametricSweepSession
from rfauto_helm.solver.piecewise_hb import (
    DEFAULT_ANGELOV_HEMT_PARAMS,
    DEFAULT_SHOCKLEY_DIODE_PARAMS,
    _eval_prism_y_and_dy,
    build_single_tone_grid,
    build_two_tone_grid,
    compute_single_tone_metrics_and_adjoint,
    compute_two_tone_imd3_and_adjoint,
    embed_load_pull_point,
    inspect_osdi_library,
    run_hb_case,
    run_hb_load_pull,
    solve_piecewise_hb,
)
from rfauto_helm.spi import SParamData

REPO_ROOT = Path(__file__).resolve().parents[1]
OSDI_FIXTURE_RS = REPO_ROOT / "tests" / "fixtures" / "cleanroom_osdi_diode.rs"


def _find_rustc() -> str | None:
    exe = shutil.which("rustc")
    if exe:
        return exe
    cand = REPO_ROOT / ".toolchain" / "cargo" / "bin" / (
        "rustc.exe" if sys.platform == "win32" else "rustc"
    )
    return str(cand) if cand.is_file() else None


def _compile_cleanroom_osdi(tmp_path: Path, *, v03_layout: bool = False) -> Path:
    rustc = _find_rustc()
    if rustc is None:
        pytest.skip("rustc not found in PATH or .toolchain; skipping OSDI cdylib compile test")
    suffix = (
        ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    )
    tag = "v03_240b" if v03_layout else "v04_328b"
    out_lib = tmp_path / f"cleanroom_osdi_{tag}{suffix}"
    cmd = [
        rustc,
        "--edition=2021",
        "--crate-type=cdylib",
        "-O",
        str(OSDI_FIXTURE_RS),
        "-o",
        str(out_lib),
    ]
    if v03_layout:
        cmd.extend(["--cfg", "osdi_v03"])
    env = os.environ.copy()
    local_rustup = REPO_ROOT / ".toolchain" / "rustup"
    local_cargo = REPO_ROOT / ".toolchain" / "cargo"
    if local_rustup.is_dir():
        env.setdefault("RUSTUP_HOME", str(local_rustup))
    if local_cargo.is_dir():
        env.setdefault("CARGO_HOME", str(local_cargo))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        pytest.skip(f"rustc cdylib compilation unavailable in test env: {proc.stderr[:300]}")
    assert out_lib.is_file()
    return out_lib


# ---------------------------------------------------------------------------
# 1. V2-01 + ENH-02: Clean-room OSDI v0.3 (240B) & v0.4 (328B) + External .sNp
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v201_osdi_v03_and_v04_dynamic_loader_internal_nodes_and_adjoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib_v04 = _compile_cleanroom_osdi(tmp_path, v03_layout=False)
    lib_v03 = _compile_cleanroom_osdi(tmp_path, v03_layout=True)

    # 1. Inspect ABI version, stride stepping (328B vs 240B), and multi-descriptor table
    meta_v04 = inspect_osdi_library(lib_v04)
    assert meta_v04["version_major"] == 0 and meta_v04["version_minor"] == 4
    assert meta_v04["descriptor_size"] == 328
    assert meta_v04["num_descriptors"] == 2
    assert [m["name"] for m in meta_v04["models"]] == [
        "cleanroom_diode_rs",
        "cleanroom_resistor",
    ]

    meta_v03 = inspect_osdi_library(lib_v03)
    assert meta_v03["version_major"] == 0 and meta_v03["version_minor"] == 3
    assert meta_v03["descriptor_size"] == 240
    assert [m["name"] for m in meta_v03["models"]] == [
        "cleanroom_diode_rs",
        "cleanroom_resistor",
    ]

    # 2. Exact machine-precision (< 1e-12) match vs built-in ShockleyDiodeDevice WITH
    #    active internal series-resistance node `a_int` (`r_s = 4.0 Ohm`, `n_internal_nodes == 1`)!
    freqs, phase = build_single_tone_grid(3.5e9, 5)
    k = freqs.size
    y_em = np.zeros((k, 1, 1), dtype=np.complex128)
    y_em[0, 0, 0] = 0.02
    for i in range(1, k):
        y_em[i, 0, 0] = 0.02 + 0.004j * i
    i_src = np.zeros((k, 1), dtype=np.complex128)
    i_src[0, 0] = 0.007
    i_src[1, 0] = 0.032

    res_builtin = solve_piecewise_hb(
        freqs,
        phase,
        y_em,
        i_src,
        device_kind="shockley_diode",
        device_params=DEFAULT_SHOCKLEY_DIODE_PARAMS,
        r_series=[4.0],
        tol_rel=1.0e-12,
    )
    for lib_path in (lib_v04, lib_v03):
        res_osdi = solve_piecewise_hb(
            freqs,
            phase,
            y_em,
            i_src,
            device_params={"r_s": 4.0},
            r_series=[0.0],
            tol_rel=1.0e-12,
            osdi_lib=lib_path,
            osdi_model="cleanroom_diode_rs",
        )
        assert res_osdi.converged and res_osdi.rel_residual <= 1.0e-12
        assert res_osdi.n_internal_nodes == 1
        assert res_osdi.max_abs_lim_rhs == 0.0
        rel_v = float(
            np.linalg.norm(res_osdi.v_ext - res_builtin.v_ext) / np.linalg.norm(res_builtin.v_ext)
        )
        assert rel_v < 1.0e-12, f"OSDI vs built-in mismatch ({lib_path.name}): {rel_v:.3e}"

    # 3. Collapsible internal node: `r_s = 0.0` collapses `a_int -> A` (`n_internal_nodes == 0`)
    res_col = solve_piecewise_hb(
        freqs,
        phase,
        y_em,
        i_src,
        device_params={"r_s": 0.0},
        r_series=[0.0],
        tol_rel=1.0e-12,
        osdi_lib=lib_v04,
        osdi_model="cleanroom_diode_rs",
    )
    res_bi_rs0 = solve_piecewise_hb(
        freqs,
        phase,
        y_em,
        i_src,
        device_kind="shockley_diode",
        device_params=DEFAULT_SHOCKLEY_DIODE_PARAMS,
        r_series=[0.0],
        tol_rel=1.0e-12,
    )
    assert res_col.converged and res_col.n_internal_nodes == 0
    assert float(np.linalg.norm(res_col.v_ext - res_bi_rs0.v_ext)) < 1.0e-12

    # 4. Second descriptor at stride +328B (`cleanroom_resistor` with instance param `r=100.0 Ohm`)
    res_r = solve_piecewise_hb(
        freqs,
        phase,
        y_em,
        i_src,
        device_params={"r": 100.0},
        r_series=[0.0],
        tol_rel=1.0e-12,
        osdi_lib=lib_v04,
        osdi_model="cleanroom_resistor",
    )
    assert res_r.converged
    v_exact_r = i_src[:, 0] / (y_em[:, 0, 0] + 0.01)
    assert float(np.linalg.norm(res_r.v_ext[:, 0] - v_exact_r)) < 1.0e-12

    # 5. Live PrismBoardModel 1-solve transpose adjoint (`dPout/dp`, `dIMD3/dp`) with OSDI node
    out_osdi = run_hb_case(
        "diode_mixer_match",
        f0_hz=3.5e9,
        n_harmonics=5,
        pin_dbm=10.0,
        two_tone_df_hz=10.0e6,
        compute_adjoint=True,
        osdi_lib=lib_v04,
        osdi_model="cleanroom_diode_rs",
        osdi_params={"r_s": 4.0},
    )
    assert out_osdi["converged"] and out_osdi["n_internal_nodes"] == 1
    assert out_osdi["max_abs_lim_rhs"] == 0.0
    m0, vel0 = build_prism_coupled_filter()
    h = 2.0e-6

    def _eval_osdi_at(delta: float) -> dict[str, float]:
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
            osdi_lib=lib_v04,
            osdi_model="cleanroom_diode_rs",
            osdi_params={"r_s": 4.0},
        )["metrics"]

    mp2 = _eval_osdi_at(+2 * h)
    mp1 = _eval_osdi_at(+h)
    mm1 = _eval_osdi_at(-h)
    mm2 = _eval_osdi_at(-2 * h)
    p = "coupled_filter_gap_m"
    for mkey, akey in (("p_out_dbm", "d_pout_dbm_dp"), ("imd3_dbc", "d_imd3_dp")):
        fd5 = (-mp2[mkey] + 8.0 * mp1[mkey] - 8.0 * mm1[mkey] + mm2[mkey]) / (12.0 * h)
        ad = float(out_osdi["layout_adjoint_gradients"][akey][p])
        rel = abs(ad - fd5) / max(abs(fd5), 1.0e-12)
        assert rel < 1.0e-5, (
            f"OSDI internal-node {akey}: adj={ad:.6e} vs fd5={fd5:.6e} (rel={rel:.3e})"
        )

    # 6. ENH-02: External Touchstone `.s2p` (`--em-snp`) + `--osdi-lib` via CLI & MCP
    snp_path = tmp_path / "ext_filter.s2p"
    f_snp = np.linspace(0.0, 20.0e9, 41, dtype=np.float64)
    s_snp = np.zeros((f_snp.size, 2, 2), dtype=np.complex128)
    s_snp[:, 0, 0] = 0.15 * np.exp(-1j * 2.0 * np.pi * f_snp * 20.0e-12)
    s_snp[:, 1, 1] = s_snp[:, 0, 0]
    s_snp[:, 1, 0] = 0.85 * np.exp(-1j * 2.0 * np.pi * f_snp * 35.0e-12)
    s_snp[:, 0, 1] = s_snp[:, 1, 0]
    s_snp[0] = np.real(s_snp[0])
    write_touchstone(snp_path, SParamData(f_snp, s_snp, np.array([50.0, 50.0]), "synth"))

    rfpack_snp = tmp_path / "osdi_snp.rfpack.zip"
    rc = cli.main(
        [
            "solve-hb",
            "--case",
            "diode_mixer_match",
            "--em-snp",
            str(snp_path),
            "--osdi-lib",
            str(lib_v04),
            "--osdi-model",
            "cleanroom_diode_rs",
            "--osdi-params",
            "r_s=4.0,i_s=5e-6",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "5",
            "--pin-dbm",
            "8.0",
            "--rfpack",
            str(rfpack_snp),
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True and cli_out["device_kind"] == "osdi:cleanroom_diode_rs"
    assert rfpack_snp.is_file()

    mcp_out = helm_solve_hb(
        case="diode_mixer_match",
        em_snp=str(snp_path),
        osdi_lib=str(lib_v04),
        osdi_model="cleanroom_diode_rs",
        osdi_params="r_s=4.0",
        f0_ghz=3.5,
        n_harmonics=5,
        pin_dbm=8.0,
    )
    assert mcp_out["ok"] is True and mcp_out["converged"] is True


# ---------------------------------------------------------------------------
# 2. V2-02 + ENH-03: Smith-Chart Load-Pull / Source-Pull & dG_L/dGamma_L Adjoint
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v202_load_pull_and_source_pull_adjoint_dgl_5pt_fd() -> None:
    """Verify exact 1-solve `solve_hb_adjoint_rs` gradients w.r.t. `(Re Gamma, Im Gamma)`
    including explicit `dG_L/dGamma_L` match 5-pt central FD `< 1e-5` (Load-Pull & Source-Pull)."""
    m_in = build_prism_stripline_50ohm()
    m_cf, _ = build_prism_coupled_filter()

    # 1-tone Load-Pull (PAE & Pout) and Source-Pull (PAE & Pout) at high-VSWR Gamma = 0.55 - 0.35j
    freqs, phase = build_single_tone_grid(8.0e9, 3)
    y_in, _, _ = _eval_prism_y_and_dy(m_in, freqs, vel=None)
    y_out, _, _ = _eval_prism_y_and_dy(m_cf, freqs, vel=None)
    gamma0 = 0.55 - 0.35j
    h = 2.0e-5

    for pull_mode in ("load", "source"):
        emb0 = embed_load_pull_point(
            freqs,
            gamma0,
            y_in=y_in,
            y_out=y_out,
            pin_dbm=6.0,
            pull_mode=pull_mode,
            v_gg_dc=-0.55,
            v_dd_dc=5.0,
            z0_ohm=m_cf.z0_ohms,
        )
        res0 = solve_piecewise_hb(
            freqs,
            phase,
            emb0["y_em"],
            emb0["i_src"],
            device_kind="angelov_hemt",
            device_params=DEFAULT_ANGELOV_HEMT_PARAMS,
            r_series=[1.0, 0.5],
            tol_rel=1.0e-12,
        )
        assert res0.converged
        _m0, grads0, _ = compute_single_tone_metrics_and_adjoint(res0, emb0, compute_adjoint=True)

        def _eval_g(g_c: complex, pm: str = pull_mode) -> dict[str, float]:
            e = embed_load_pull_point(
                freqs,
                g_c,
                y_in=y_in,
                y_out=y_out,
                pin_dbm=6.0,
                pull_mode=pm,
                v_gg_dc=-0.55,
                v_dd_dc=5.0,
                z0_ohm=m_cf.z0_ohms,
            )
            r = solve_piecewise_hb(
                freqs,
                phase,
                e["y_em"],
                e["i_src"],
                device_kind="angelov_hemt",
                device_params=DEFAULT_ANGELOV_HEMT_PARAMS,
                r_series=[1.0, 0.5],
                tol_rel=1.0e-12,
            )
            mm, _, _ = compute_single_tone_metrics_and_adjoint(r, e, compute_adjoint=False)
            return mm

        for axis, step_c in (("gamma_re", h + 0.0j), ("gamma_im", 1j * h)):
            mp2 = _eval_g(gamma0 + 2.0 * step_c)
            mp1 = _eval_g(gamma0 + step_c)
            mm1 = _eval_g(gamma0 - step_c)
            mm2 = _eval_g(gamma0 - 2.0 * step_c)
            for mkey, akey in (("p_out_dbm", "d_pout_dbm_dp"), ("pae_pct", "d_pae_dp")):
                fd5 = (-mp2[mkey] + 8.0 * mp1[mkey] - 8.0 * mm1[mkey] + mm2[mkey]) / (12.0 * h)
                ad = float(grads0[akey][axis])
                rel = abs(ad - fd5) / max(abs(fd5), 1.0e-12)
                assert rel < 1.0e-5, (
                    f"{pull_mode}-pull {akey}[{axis}]: "
                    f"adj={ad:.6e} vs fd5={fd5:.6e} (rel={rel:.3e})"
                )

    # 2-tone IMD3 Load-Pull 1-solve adjoint vs 5-pt FD (< 1e-5)
    f2, ph2, _pairs, imap = build_two_tone_grid(8.0e9, 10.0e6, max_order=3)
    y_in2, _, _ = _eval_prism_y_and_dy(m_in, f2, vel=None)
    y_out2, _, _ = _eval_prism_y_and_dy(m_cf, f2, vel=None)
    bins2 = (imap["f1"], imap["f2"], imap["im3_lo"], imap["im3_hi"])
    emb2_0 = embed_load_pull_point(
        f2,
        gamma0,
        y_in=y_in2,
        y_out=y_out2,
        pin_dbm=6.0,
        drive_bins=(imap["f1"], imap["f2"]),
        tuned_bins=bins2,
        pull_mode="load",
        v_gg_dc=-0.55,
        v_dd_dc=5.0,
        z0_ohm=m_cf.z0_ohms,
    )
    res2_0 = solve_piecewise_hb(
        f2,
        ph2,
        emb2_0["y_em"],
        emb2_0["i_src"],
        device_kind="angelov_hemt",
        device_params=DEFAULT_ANGELOV_HEMT_PARAMS,
        r_series=[1.0, 0.5],
        tol_rel=1.0e-12,
    )
    _m2, g2_imd3 = compute_two_tone_imd3_and_adjoint(res2_0, emb2_0, imap, compute_adjoint=True)

    def _eval_imd3(g_c: complex) -> float:
        e = embed_load_pull_point(
            f2,
            g_c,
            y_in=y_in2,
            y_out=y_out2,
            pin_dbm=6.0,
            drive_bins=(imap["f1"], imap["f2"]),
            tuned_bins=bins2,
            pull_mode="load",
            v_gg_dc=-0.55,
            v_dd_dc=5.0,
            z0_ohm=m_cf.z0_ohms,
        )
        r = solve_piecewise_hb(
            f2,
            ph2,
            e["y_em"],
            e["i_src"],
            device_kind="angelov_hemt",
            device_params=DEFAULT_ANGELOV_HEMT_PARAMS,
            r_series=[1.0, 0.5],
            tol_rel=1.0e-12,
        )
        mm, _ = compute_two_tone_imd3_and_adjoint(r, e, imap, compute_adjoint=False)
        return float(mm["imd3_dbc"])

    for axis, step_c in (("gamma_re", h + 0.0j), ("gamma_im", 1j * h)):
        fd5 = (
            -_eval_imd3(gamma0 + 2.0 * step_c)
            + 8.0 * _eval_imd3(gamma0 + step_c)
            - 8.0 * _eval_imd3(gamma0 - step_c)
            + _eval_imd3(gamma0 - 2.0 * step_c)
        ) / (12.0 * h)
        ad = float(g2_imd3[axis])
        rel = abs(ad - fd5) / max(abs(fd5), 1.0e-12)
        assert rel < 1.0e-5, (
            f"Load-pull dIMD3[{axis}]: adj={ad:.6e} vs fd5={fd5:.6e} (rel={rel:.3e})"
        )


@pytest.mark.rust_ext
def test_v202_batched_smith_load_pull_gamma_090_cli_mcp_rfpack_and_html(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Batched tangent-continuation Load-Pull up to |Gamma_L| = 0.90 (4 rings x 12 + center = 49)
    lp = run_hb_load_pull(
        "hemt_pa_match",
        spec={"v_gg_dc": -0.55},
        f0_hz=8.0e9,
        n_harmonics=3,
        pin_dbm=6.0,
        gamma_max=0.90,
        n_rings=4,
        n_angles=12,
    )
    assert lp["all_converged"] is True
    assert lp["n_converged"] == lp["n_points"] == 49
    assert lp["gamma_max"] == pytest.approx(0.90, abs=1e-6)
    assert lp["max_rel_residual"] <= 1.0e-11
    assert lp["opt_pae"]["pae_pct"] > 20.0
    assert lp["opt_pout"]["p_out_dbm"] > 15.0

    # Verify high-VSWR (|Gamma|=0.90) point gradient from batched tangent solve matches 5-pt FD!
    hi_pt = max(lp["points"], key=lambda p: p["gamma_mag"])
    assert hi_pt["gamma_mag"] >= 0.899
    g_hi = complex(hi_pt["gamma_re"], hi_pt["gamma_im"])
    h = 2.0e-5
    sub_gammas = [g_hi + 2 * h, g_hi + h, g_hi - h, g_hi - 2 * h]
    lp_fd = run_hb_load_pull(
        "hemt_pa_match",
        spec={"v_gg_dc": -0.55},
        f0_hz=8.0e9,
        n_harmonics=3,
        pin_dbm=6.0,
        gammas=sub_gammas,
    )
    pts_fd = lp_fd["points"]
    fd_pae = (
        -pts_fd[0]["pae_pct"] + 8.0 * pts_fd[1]["pae_pct"]
        - 8.0 * pts_fd[2]["pae_pct"] + pts_fd[3]["pae_pct"]
    ) / (12.0 * h)
    rel_hi = abs(hi_pt["d_pae_dre"] - fd_pae) / max(abs(fd_pae), 1.0e-12)
    assert rel_hi < 1.0e-5, f"|Gamma|=0.90 tangent grad mismatch: {rel_hi:.3e}"

    # 2. Zero-CDN Loop Bench HTML Smith-chart report
    html_str = render_load_pull_report_html(lp)
    assert "http://" not in html_str and "https://" not in html_str
    assert "Bench Dark" in html_str and "Lab Paper" in html_str
    assert 'id="smithSvg"' in html_str
    assert 'id="contourLayer"' in html_str and 'id="arrowLayer"' in html_str
    assert 'id="optMarker"' in html_str

    # 3. CLI `solve-hb --load-pull --report <html > --rfpack <zip>` + SHA-256 tamper check
    rep_html = tmp_path / "lp_smith.html"
    rfp_zip = tmp_path / "lp_bundle.rfpack.zip"
    rc = cli.main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "8.0",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "6.0",
            "--load-pull",
            "--gamma-max",
            "0.90",
            "--lp-rings",
            "3",
            "--lp-angles",
            "8",
            "--report",
            str(rep_html),
            "--rfpack",
            str(rfp_zip),
            "--json",
        ]
    )
    assert rc == 0
    cli_lp = json.loads(capsys.readouterr().out)
    assert cli_lp["ok"] is True and cli_lp["mode"] == "load_pull"
    assert cli_lp["n_converged"] == cli_lp["n_points"] == 25
    assert rep_html.is_file() and rfp_zip.is_file()

    loaded = load_rfpack(rfp_zip)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["files"]["load_pull_receipt"] == "load_pull_receipt.json"
    assert "load_pull_receipt" in loaded["manifest"]["files_sha256"]
    assert loaded["files"]["load_pull_receipt"]["schema_version"] == "1.0"

    tampered = tmp_path / "lp_tampered.rfpack.zip"
    with zipfile.ZipFile(rfp_zip, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "load_pull_receipt.json":
                data = data.replace(b'"pull_mode": "load"', b'"pull_mode": "fake"')
            zout.writestr(info, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(tampered)

    # 4. 8th MCP tool `helm_load_pull`
    mcp_lp = helm_load_pull(
        case="hemt_pa_match",
        f0_ghz=8.0,
        n_harmonics=3,
        pin_dbm=6.0,
        gamma_max=0.90,
        n_rings=2,
        n_angles=8,
    )
    assert mcp_lp["ok"] is True and mcp_lp["n_converged"] == 17
    json.dumps(mcp_lp, allow_nan=False)


# ---------------------------------------------------------------------------
# 3. V2-10: FAER In-RAM LRU Slot Eviction & Ruiz Symbolic/Numeric Factor Reuse
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v210_faer_lru_eviction_parametric_cleanup_and_ruiz_reuse() -> None:
    # 1. FaerSymbolicPool bounded LRU (max_live_slots=2) with lazy refactorization
    rng = np.random.default_rng(210)
    n = 40
    base = sparse.diags(
        [-0.4 * np.ones(n - 1), 3.0 * np.ones(n), -0.4 * np.ones(n - 1)],
        offsets=[-1, 0, 1],
        format="csc",
        dtype=np.complex128,
    )
    rhs = np.asfortranarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    mats: list[sparse.csc_matrix] = []
    slots = []
    with FaerSymbolicPool(
        n, n, base.indptr, base.indices, precision="complex128", max_live_slots=2
    ) as pool:
        for k in range(6):
            mk = (base + sparse.eye(n, format="csc") * (0.25 * k + 0.1j * (k + 1))).tocsc()
            mats.append(mk)
            slots.append(pool.factorize_values(mk.data))
            assert pool.n_live_slots <= 2
        assert pool.n_slots == 6
        assert pool.n_live_slots == 2
        assert pool.n_evictions == 4
        assert pool.n_refactorizations == 0

        # Revisit evicted slot 0 (both primal and non-conjugate transpose A^T!)
        x0 = slots[0].solve(rhs, transpose=False)
        x0_t = slots[0].solve(rhs, transpose=True)
        assert pool.n_live_slots == 2
        assert pool.n_refactorizations == 1
        assert float(np.linalg.norm(mats[0] @ x0 - rhs) / np.linalg.norm(rhs)) < 1.0e-12
        assert float(np.linalg.norm(mats[0].T @ x0_t - rhs) / np.linalg.norm(rhs)) < 1.0e-12

    # 2. ParametricSweepSession clears per-round numeric slots while keeping SymbolicLu
    comp0 = base.tocsr()
    comp1 = sparse.eye(n, format="csr", dtype=np.complex128)
    rhs_s = np.zeros((n, 1), dtype=np.complex128)
    rhs_s[0, 0] = 1.0
    cfg = SolverConfig(
        backend="faer_sparse", anchor_precision="complex128", enable_symmetry_folding=False
    )
    sess = ParametricSweepSession([comp0, comp1], rhs_s, config=cfg)
    try:
        freqs = np.linspace(1.0e9, 5.0e9, 15, dtype=np.float64)
        for rnd in range(3):
            shift = 0.2 * rnd
            rec, _acc = sess.sweep(freqs, lambda f, sh=shift: [1.0, (f / 5e9) + 0.1j + sh])
            assert rec.s_params.s_matrix.shape == (15, 1, 1)
            for st in sess._subspaces:
                for p in st.pools:
                    if isinstance(p, FaerSymbolicPool):
                        assert p.n_live_slots == 0
    finally:
        sess.close()

    # 3. RuizFaerSymbolicPool factor reuse: 1 SymbolicLu, 1 numeric Lu per anchor across (x, dx)
    m_ms = build_prism_microstrip_50ohm()
    freqs_ms = np.linspace(0.0, 10.0e9, 11, dtype=np.float64)
    sw = m_ms.sweep_affine_krylov(freqs_ms, max_anchors=5, min_anchors=3)
    assert sw.has_dc_anchor is True
    assert sw.s_matrices.shape == (11, 2, 2)
    # Cross-check against independent direct solve at f = 5 GHz
    s_ref = m_ms.solve_direct_ruiz(5.0e9, precision="c64_direct")["s"]
    idx5 = int(np.argmin(np.abs(freqs_ms - 5.0e9)))
    err_ms = float(np.max(np.abs(sw.s_matrices[idx5] - s_ref)))
    assert err_ms < 1.0e-4, f"Microstrip Ruiz-pool sweep error={err_ms:.3e}"

    # Direct RuizFaerSymbolicPool counter check: 1 factorization -> 2 solves (x, dx)
    a_mat, da_mat = m_ms.assemble_at(5.0e9)
    b_mat = m_ms.port_rhs_at(5.0e9)
    from rfauto_helm.fem.prism_board_solver import _full_sym_csr_to_upper_csc

    cp, ri, vals = _full_sym_csr_to_upper_csc(a_mat)
    rpool = _helm_core.RuizFaerSymbolicPool(m_ms.n_free, cp, ri, "c64_direct", 8, 1.0e-11, 8)
    rpool.factorize_anchor(
        np.ascontiguousarray(vals.real, dtype=np.float64),
        np.ascontiguousarray(vals.imag, dtype=np.float64),
    )
    r1 = rpool.solve_rhs(
        np.ascontiguousarray(b_mat.real, dtype=np.float64),
        np.ascontiguousarray(b_mat.imag, dtype=np.float64),
    )
    x_sol = np.asarray(r1["x_re"]) + 1j * np.asarray(r1["x_im"])
    rhs_d = -(da_mat @ x_sol)
    r2 = rpool.solve_rhs(
        np.ascontiguousarray(rhs_d.real, dtype=np.float64),
        np.ascontiguousarray(rhs_d.imag, dtype=np.float64),
    )
    assert rpool.n_factorizations == 1
    assert rpool.n_solves == 2
    assert float(r1["rel_backward_error_inf"]) < 1.0e-11
    assert float(r2["rel_backward_error_inf"]) < 1.0e-11
    rpool.clear()

    # 4. Sweep engine c32 -> c128 auto-promotion closes stale c32 FaerSymbolicPool cleanly
    # Build an equilibration-resistant ill-conditioned 20x20 block-diagonal system (diag=1,
    # off-diag = 1 - 1e-8 -> cond ~ 2e8 > 1/eps_fp32) so complex64 LU fails IR and promotes!
    n_ill = 20
    a0_dense = np.eye(n_ill, dtype=np.complex128)
    for k_blk in range(0, n_ill, 2):
        a0_dense[k_blk, k_blk + 1] = 1.0 - 1.0e-8
        a0_dense[k_blk + 1, k_blk] = 1.0 - 1.0e-8
    a0_ill = sparse.csr_matrix(a0_dense)
    a1_ill = sparse.eye(n_ill, format="csr", dtype=np.complex128) * (1.0e-9 + 1.0e-9j)
    rhs_ill = np.ones((n_ill, 1), dtype=np.complex128)
    rhs_ill[1::2, 0] = -1.0
    freqs_ill = np.linspace(1.0e9, 2.0e9, 5, dtype=np.float64)
    cfg_auto = SolverConfig(
        backend="faer_sparse",
        anchor_precision="complex64",
        outer_tol=1.0e-12,
        enable_symmetry_folding=False,
    )
    sess_ill = ParametricSweepSession([a0_ill, a1_ill], rhs_ill, config=cfg_auto)
    try:
        with pytest.warns(RuntimeWarning, match="promoting to complex128"):
            rec_ill, _acc_ill = sess_ill.sweep(
                freqs_ill, lambda f: [1.0, float(f / 2.0e9)]
            )
        assert rec_ill.s_params.s_matrix.shape == (5, 1, 1)
        assert np.all(np.isfinite(rec_ill.s_params.s_matrix))
        # Verify NO stale complex64 FaerSymbolicPool remains after promotion!
        for st in sess_ill._subspaces:
            faer_pools = [p for p in st.pools if isinstance(p, FaerSymbolicPool)]
            assert len(faer_pools) >= 1
            assert all(p.precision == "complex128" for p in faer_pools)
            assert all(p.n_live_slots == 0 for p in faer_pools)
    finally:
        sess_ill.close()
