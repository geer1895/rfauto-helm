"""v2.1.0 RFExam & feature regression suite (`C-210HELM-RFEXAM`).

Covers IDEA-21/77 (edge-graded microstrip + QTEM), IDEA-29 (WR-90 2-plane symmetry &
memory/speed), IDEA-27 (perturbed 3D Delaunay sliver elimination > 20 deg), IDEA-23/78
(KiCad SMD .s2p & tunable R/L/C N-port Schur cascade + analytical gradients), IDEA-24
(electro-thermal Foster/Cauer HB & Load-Pull + 5-pt FD), IDEA-22 (differentiable KiCad
edge-sensitivity patch & safe copy apply), IDEA-82 (antenna far-field gain/efficiency/
F-B/AR + .rfpack.zip), IDEA-83 (board PEC/PMC mirror symmetry folding), IDEA-80
(--deterministic bit-exact hashes), and IDEA-52 (.s<N>p auto-suffix normalization).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm import __version__
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.fdfd_2p5d import build_wr90_waveguide_2p5d
from rfauto_helm.fem.prism_board_solver import (
    build_prism_microstrip_50ohm,
    build_prism_stripline_50ohm,
)
from rfauto_helm.fem.smd_schur_cascade import (
    BoardSmdSchurTuner,
    SmdBindingSpec,
    eval_rlc_1port_s_and_deriv,
    eval_rlc_series_2port_s_and_deriv,
    schur_cascade_sparams_and_gradients,
)
from rfauto_helm.io.layout_importers import (
    apply_kicad_layout_patch,
    import_kicad_pcb_to_layout_ir,
    parse_kicad_sexpr,
)
from rfauto_helm.io.layout_ir import StackupLayer
from rfauto_helm.io.neutral_contract import resolve_touchstone_path, write_touchstone
from rfauto_helm.mcp_server import helm_load_pull, helm_solve_board, helm_solve_hb
from rfauto_helm.solver.piecewise_hb import (
    eval_compact_thermal_admittance,
    run_hb_case,
    run_hb_load_pull,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep
from rfauto_helm.spi import SParamData

SYNTHETIC_KICAD_PCB = """(kicad_pcb (version 20221018) (generator pcbnew)
  (general (thickness 0.508))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.018))
      (layer "dielectric 1" (type "core") (thickness 0.508) (epsilon_r 3.48) (loss_tangent 0.0037))
      (layer "B.Cu" (type "copper") (thickness 0.018))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_IN")
  (net 3 "RF_MID")
  (net 4 "RF_OUT")
  (gr_rect (start 0 0) (end 16 10) (layer "Edge.Cuts") (width 0.1))
  (footprint "Connector_Coaxial:SMA" (layer "F.Cu") (at 1.0 5.0)
    (fp_text reference "J1" (at 0 -2))
    (pad "1" smd rect (at 0 0) (size 1.1 1.1) (layers "F.Cu") (net 2 "RF_IN"))
    (pad "2" smd rect (at 0 -2.0) (size 1.0 1.0) (layers "F.Cu") (net 1 "GND"))
  )
  (footprint "Connector_Coaxial:SMA" (layer "F.Cu") (at 15.0 5.0)
    (fp_text reference "J2" (at 0 -2))
    (pad "1" smd rect (at 0 0) (size 1.1 1.1) (layers "F.Cu") (net 4 "RF_OUT"))
    (pad "2" smd rect (at 0 -2.0) (size 1.0 1.0) (layers "F.Cu") (net 1 "GND"))
  )
  (footprint "Capacitor_SMD:C_0603" (layer "F.Cu") (at 6.0 5.0)
    (fp_text reference "C1" (at 0 -1.5))
    (fp_text value "10pF" (at 0 1.5))
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu") (net 2 "RF_IN"))
    (pad "2" smd rect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu") (net 3 "RF_MID"))
  )
  (footprint "Inductor_SMD:L_0603" (layer "F.Cu") (at 10.5 5.0)
    (fp_text reference "L1" (at 0 -1.5))
    (fp_text value "3.3nH" (at 0 1.5))
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu") (net 3 "RF_MID"))
    (pad "2" smd rect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu") (net 4 "RF_OUT"))
  )
  (segment (start 1.0 5.0) (end 5.2 5.0) (width 1.1) (layer "F.Cu") (net 2))
  (segment (start 6.8 5.0) (end 9.7 5.0) (width 1.1) (layer "F.Cu") (net 3))
  (segment (start 11.3 5.0) (end 15.0 5.0) (width 1.1) (layer "F.Cu") (net 4))
)
"""


def test_v210_idea21_77_microstrip_edge_grading_and_idea83_board_symmetry() -> None:
    """IDEA-21/77 + IDEA-83: Edge-graded microstrip accuracy + exact PEC/PMC folding parity."""
    assert __version__ == "2.12.0"
    freqs = np.linspace(1.0e9, 10.0e9, 19, dtype=np.float64)
    model = build_prism_microstrip_50ohm(
        board_width_m=0.006,
        trace_width_m=0.0011,
        sub_height_m=0.000508,
        air_height_m=0.0025,
        length_m=0.008,
        eps_r=3.48,
        tan_delta=0.0037,
    )
    assert model.snap_meta.get("edge_grading") is True
    sw_fold = model.sweep_affine_krylov(freqs, max_anchors=8, enable_symmetry_folding=True)
    sw_full = model.sweep_affine_krylov(freqs, max_anchors=8, enable_symmetry_folding=False)

    fold_diff = float(np.max(np.abs(sw_fold.s_matrices - sw_full.s_matrices)))
    assert fold_diff < 1e-11, f"Board PEC/PMC folding mismatch: {fold_diff}"
    sym_meta = model.snap_meta.get("symmetry_folding")
    assert isinstance(sym_meta, dict)
    assert sym_meta["n_planes"] == 2 and sym_meta["n_subspaces_active"] == 2

    s11_max = max(float(np.max(np.abs(sw_fold.s_matrices[:, 0, 0]))), 1e-15)
    s21_min = max(float(np.min(np.abs(sw_fold.s_matrices[:, 1, 0]))), 1e-15)
    max_s11_db = float(20.0 * np.log10(s11_max))
    min_s21_db = float(20.0 * np.log10(s21_min))
    assert max_s11_db < -25.0, f"Unexpected high microstrip reflection: {max_s11_db} dB"
    assert min_s21_db > -0.20, f"Unexpected high microstrip insertion loss: {min_s21_db} dB"
    assert sw_fold.poynting_audit.passed is True
    assert sw_fold.poynting_audit.max_power_balance_residual < 1e-10

    # Also verify stripline_50ohm symmetry folding parity
    sl = build_prism_stripline_50ohm()
    f_sl = np.linspace(0.0, 10.0e9, 11, dtype=np.float64)
    sl_fold = sl.sweep_affine_krylov(f_sl, max_anchors=6, enable_symmetry_folding=True)
    sl_full = sl.sweep_affine_krylov(f_sl, max_anchors=6, enable_symmetry_folding=False)
    assert float(np.max(np.abs(sl_fold.s_matrices - sl_full.s_matrices))) < 1e-11
    assert sl.snap_meta["symmetry_folding"]["n_planes"] >= 1


def test_v210_microstrip_sensitivity_map_symmetric_breathing_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Symmetric microstrip sensitivity map uses width-breathing mode with zero cancellation."""
    sens_path = tmp_path / "ms_sens.json"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "0",
            "--f-stop",
            "10e9",
            "--n-freqs",
            "7",
            "--sensitivity-map",
            str(sens_path),
            "--json",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    assert float(sens["dS_dp_total_norm"]) > 1e-2
    assert float(sens["sum_consistency_err"]) < 1e-10
    assert all(float(r["relative_share"]) < 10.0 for r in sens["ranked_regions"])


def test_v210_idea29_wr90_waveguide_2plane_symmetry_and_te10_accuracy() -> None:
    """IDEA-29: WR-90 2.5D waveguide uses 2-plane symmetry and achieves E_max <= -55 dB."""
    sys_em = build_wr90_waveguide_2p5d()
    assert sys_em.sym_perm_z is not None and sys_em.sym_perm_x is not None
    assert isinstance(sys_em.symmetry_pair, tuple) and len(sys_em.symmetry_pair) == 2
    assert len(sys_em.symmetry_pair[0]) == 2 and len(sys_em.symmetry_pair[1]) == 2

    freqs = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    rec, _acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    # Exact analytical TE10 propagation constant for WR-90 (a = 22.86 mm)
    c0 = 299792458.0
    kc = math.pi / sys_em.a_m
    k0 = 2.0 * math.pi * freqs / c0
    beta = np.sqrt(k0**2 - kc**2)
    s_ref = np.zeros_like(rec.s_params.s_matrix)
    s21_ref = np.exp(-1j * beta * sys_em.port_sep_m)
    s_ref[:, 1, 0] = s21_ref
    s_ref[:, 0, 1] = s21_ref

    err = float(np.max(np.abs(rec.s_params.s_matrix - s_ref)))
    e_max_db = 20.0 * math.log10(max(err, 1e-15))
    assert e_max_db <= -55.0, f"WR-90 E_max_db regressed: {e_max_db:.2f} dB"


@pytest.mark.rust_ext
def test_v210_idea27_delaunay_3d_perturbed_sliver_elimination_above_20deg() -> None:
    """IDEA-27: Perturbed 3D point clouds achieve min_dihedral > 20 deg with 0 inversions."""
    from rfauto_helm import _helm_core

    rng = np.random.default_rng(20260210)
    for n_side, jitter in ((12, 0.20), (16, 0.22)):
        g = np.linspace(0.0, 1.0, n_side, dtype=np.float64)
        dx = 1.0 / (n_side - 1)
        xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
        pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        interior = (
            (pts[:, 0] > 1e-9)
            & (pts[:, 0] < 1.0 - 1e-9)
            & (pts[:, 1] > 1e-9)
            & (pts[:, 1] < 1.0 - 1e-9)
            & (pts[:, 2] > 1e-9)
            & (pts[:, 2] < 1.0 - 1e-9)
        )
        pts[interior] += rng.uniform(-jitter * dx, jitter * dx, size=(int(np.sum(interior)), 3))
        pts_c = np.ascontiguousarray(pts, dtype=np.float64)

        t0 = time.perf_counter()
        res = _helm_core.tetrahedralize_3d_delaunay_rs(pts_c, None, None, True, 22.0)
        dt = max(time.perf_counter() - t0, 1e-9)
        n_tets = int(res["tets"].shape[0])
        if (n_tets / dt) < 60_000.0:
            # Guard against transient Rayon/OS thread-wake jitter (best-of-2)
            t1 = time.perf_counter()
            res = _helm_core.tetrahedralize_3d_delaunay_rs(pts_c, None, None, True, 22.0)
            dt = min(dt, max(time.perf_counter() - t1, 1e-9))
            n_tets = int(res["tets"].shape[0])
        min_dih = float(res["min_dihedral_deg"])
        n_inv = int(res["n_inverted"])
        audit = _helm_core.audit_tet_mesh_quality_rs(
            np.asarray(res["vertices"], dtype=np.float64),
            np.asarray(res["tets"], dtype=np.int64),
            None,
            None,
            10.0e9,
            1.0,
        )
        n_hang = int(audit["n_hanging_nodes"])
        tets_per_s = n_tets / dt
        assert n_tets > 0
        assert n_inv == 0
        assert n_hang == 0
        assert min_dih > 20.0, f"Perturbed min_dihedral={min_dih:.2f} deg <= 20 deg"
        assert tets_per_s > 35_000.0, f"Delaunay speed too slow: {tets_per_s:.0f} tet/s"


def test_v210_idea23_78_smd_s2p_and_schur_cascade_matching_gradients(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """IDEA-23/78: Schur complement N-port cascade, exact 5-pt FD gradients, & KiCad CLI/MCP."""
    freqs = np.linspace(0.5e9, 4.5e9, 9, dtype=np.float64)
    # Build a synthetic passive symmetric 4-port EM network (2 external + 2 internal ports)
    rng = np.random.default_rng(78)
    s_em = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    for k, fk in enumerate(freqs):
        a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        a = 0.5 * (a + a.T)
        # Cayley-like strictly passive complex-symmetric S matrix
        u, sv, _ = np.linalg.svd(a)
        s_em[k] = 0.65 * (a / max(float(sv[0]), 1.0)) * np.exp(-1j * 0.2 * fk / 1e9)
        s_em[k] = 0.5 * (s_em[k] + s_em[k].T)

    # 1. Exact analytical dS/dp vs 5-pt central FD for 1-port C and 2-port series L
    c_val = 2.2e-12
    l_val = 4.7e-9
    s_c, ds_c = eval_rlc_1port_s_and_deriv(freqs, "C", c_val, 50.0)
    s_l, ds_l = eval_rlc_series_2port_s_and_deriv(freqs, "L", l_val, 50.0)
    # Use 1-port R at internal port 0 (ext=2) and 1-port C at internal port 1
    r_val = 33.0
    s_r, ds_r = eval_rlc_1port_s_and_deriv(freqs, "R", r_val, 50.0)
    s_loaded, grads = schur_cascade_sparams_and_gradients(
        s_em,
        2,
        [((0,), s_r), ((1,), s_c)],
        ds_dev_dp_blocks={"R1": [((0,), ds_r)], "C1": [((1,), ds_c)]},
    )
    # Verify passivity & reciprocity preservation
    assert float(np.max(np.abs(s_loaded - np.swapaxes(s_loaded, 1, 2)))) < 1e-13
    assert float(np.max(np.linalg.svd(s_loaded, compute_uv=False))) <= 1.0 + 1e-12

    # Verify dS/dR and dS/dC against 5-point central finite differences (< 1e-7!)
    for name, val, _kind, slot in (("R1", r_val, "R", 0), ("C1", c_val, "C", 1)):
        h = 1e-4 * val
        evals = []
        for mult in (-2, -1, 1, 2):
            v_p = val + mult * h
            sr_p, _ = eval_rlc_1port_s_and_deriv(freqs, "R", v_p if slot == 0 else r_val, 50.0)
            sc_p, _ = eval_rlc_1port_s_and_deriv(freqs, "C", v_p if slot == 1 else c_val, 50.0)
            sl_p, _ = schur_cascade_sparams_and_gradients(s_em, 2, [((0,), sr_p), ((1,), sc_p)])
            evals.append(sl_p)
        fd = (evals[0] - 8.0 * evals[1] + 8.0 * evals[2] - evals[3]) / (12.0 * h)
        rel = float(np.max(np.abs(grads[name] - fd))) / max(float(np.max(np.abs(fd))), 1e-12)
        assert rel < 1e-7, f"Schur gradient {name} FD mismatch: {rel}"

    # Verify BoardSmdSchurTuner tunes in milliseconds with 0 extra EM solves
    tuner = BoardSmdSchurTuner(
        freqs,
        s_em,
        2,
        [
            (SmdBindingSpec(name="L1", kind="L", value_si=l_val, tunable=True), (0, 1)),
        ],
    )
    # Also check 2-port L derivative via 5-pt FD
    cas_l = tuner.cascade(compute_gradients=True)
    h_l = 1e-4 * l_val
    el = [tuner.cascade({"L1": l_val + m * h_l})["s_matrix"] for m in (-2, -1, 1, 2)]
    fd_l = (el[0] - 8.0 * el[1] + 8.0 * el[2] - el[3]) / (12.0 * h_l)
    rel_l = float(np.max(np.abs(cas_l["dS_dp"]["L1"] - fd_l))) / max(
        float(np.max(np.abs(fd_l))), 1e-12
    )
    assert rel_l < 1e-7
    tune_res = tuner.tune_matching()
    assert tune_res["n_em_resolves"] == 0
    assert tune_res["wall_time_ms"] < 500.0
    assert tune_res["optimized_s11_l2"] <= tune_res["initial_s11_l2"] + 1e-12

    # 2. End-to-end synthetic KiCad PCB with vendor .s2p + tunable SMD via CLI & MCP
    pcb_path = tmp_path / "synth_rf.kicad_pcb"
    pcb_path.write_text(SYNTHETIC_KICAD_PCB, encoding="utf-8")
    f_v = np.linspace(0.0, 5.0e9, 21, dtype=np.float64)
    s_cap_v, _ = eval_rlc_series_2port_s_and_deriv(f_v, "C", 10.0e-12, 50.0)
    cap_s2p = write_touchstone(
        tmp_path / "cap_10pf.s2p",
        SParamData(freqs_hz=f_v, s_matrix=s_cap_v, port_z=np.array([50.0, 50.0]), source="vendor"),
    )
    bind_file = tmp_path / "smd_bind.json"
    bind_file.write_text(
        json.dumps({"C1": str(cap_s2p), "L1": {"kind": "L", "value_si": 3.3e-9, "tunable": True}}),
        encoding="utf-8",
    )
    out_ts = tmp_path / "synth.s4p"  # mismatched suffix intentionally to verify IDEA-52!
    rc = cli_main(
        [
            "solve-board",
            "--layout-file",
            str(pcb_path),
            "--f-start",
            "0.5e9",
            "--f-stop",
            "3.0e9",
            "--n-freqs",
            "7",
            "--smd-bind",
            str(bind_file),
            "--smd-tune",
            "--out",
            str(out_ts),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["smd_schur"] is not None
    assert payload["smd_schur"]["n_em_resolves"] == 0
    assert payload["smd_schur"]["tuned"] is True
    assert Path(payload["out"]).suffix == f".s{payload['n_ports']}p"

    # Also exercise MCP helm_solve_board with layout_file + smd_bindings
    mcp_res = helm_solve_board(
        f_start_hz=0.5e9,
        f_stop_hz=3.0e9,
        n_freqs=5,
        layout_file=str(pcb_path),
        smd_bindings={"C1": str(cap_s2p), "L1": "3.3nH"},
        smd_tune=True,
    )
    assert mcp_res["ok"] is True
    assert mcp_res["smd_schur"]["n_em_resolves"] == 0


def test_v210_idea24_electro_thermal_hb_and_load_pull_foster_cauer_adjoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """IDEA-24: Electro-thermal Foster/Cauer HB, Load-Pull, PAE derating & 5-pt FD < 1e-5."""
    f_chk = np.array([0.0, 1.0e6, 1.0e9], dtype=np.float64)
    stages = [(15.0, 2.0e-8), (10.0, 2.0e-7)]
    for topo in ("foster", "cauer"):
        y_th, dy_dr = eval_compact_thermal_admittance(
            f_chk, 25.0, foster_stages=stages, topology=topo
        )
        assert abs(y_th[0] - 1.0 / 25.0) < 1e-14
        h = 1e-3
        y_p, _ = eval_compact_thermal_admittance(
            f_chk, 25.0 + h, foster_stages=stages, topology=topo
        )
        y_m, _ = eval_compact_thermal_admittance(
            f_chk, 25.0 - h, foster_stages=stages, topology=topo
        )
        fd_y = (y_p - y_m) / (2.0 * h)
        assert float(np.max(np.abs(dy_dr - fd_y))) / float(np.max(np.abs(fd_y))) < 1e-7

    # Isothermal baseline vs self-heated electro-thermal (Foster & Cauer)
    res_iso = run_hb_case(case="hemt_pa_match", f0_hz=3.5e9, n_harmonics=3, pin_dbm=4.0)
    for topo in ("foster", "cauer"):
        res_et = run_hb_case(
            case="hemt_pa_match",
            f0_hz=3.5e9,
            n_harmonics=3,
            pin_dbm=4.0,
            compute_adjoint=True,
            rth_k_per_w=25.0,
            t_amb_c=27.0,
            foster_stages=stages,
            thermal_topology=topo,
        )
        assert res_et["converged"] and res_et["rel_residual"] < 1e-10
        m = res_et["metrics"]
        g = res_et["layout_adjoint_gradients"]
        assert m["t_j_c"] > 27.5
        assert m["pae_pct"] < res_iso["metrics"]["pae_pct"]  # thermal PAE derating
        assert res_et["hb_receipt"]["metrics"]["t_j_c"] == pytest.approx(m["t_j_c"])
        assert "rth_k_per_w" in res_et["hb_receipt"]["layout_adjoint_gradients"]["d_tj_c_dp"]

        # 5-pt central FD wrt rth_k_per_w (< 1e-5!)
        h_r = 2.0e-2
        rows = [
            run_hb_case(
                case="hemt_pa_match",
                f0_hz=3.5e9,
                n_harmonics=3,
                pin_dbm=4.0,
                rth_k_per_w=25.0 + mult * h_r,
                t_amb_c=27.0,
                foster_stages=stages,
                thermal_topology=topo,
            )["metrics"]
            for mult in (-2, -1, 1, 2)
        ]
        for key_m, key_g in (
            ("pae_pct", "d_pae_dp"),
            ("p_out_dbm", "d_pout_dbm_dp"),
            ("t_j_c", "d_tj_c_dp"),
        ):
            vals = [r[key_m] for r in rows]
            fd = (vals[0] - 8.0 * vals[1] + 8.0 * vals[2] - vals[3]) / (12.0 * h_r)
            rel = abs(g[key_g]["rth_k_per_w"] - fd) / max(abs(fd), 1e-12)
            assert rel < 1e-5, f"{topo} {key_g} FD rel_err={rel:.2e}"

    # Electro-thermal Load-Pull via Python, CLI, and MCP
    lp = run_hb_load_pull(
        case="hemt_pa_match",
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=4.0,
        gamma_max=0.5,
        n_rings=2,
        n_angles=6,
        rth_k_per_w=25.0,
        t_amb_c=27.0,
    )
    assert lp["all_converged"] is True
    assert lp["thermal_summary"]["max_t_j_c"] > 27.5
    assert lp["opt_pae"]["t_j_c"] > 27.5

    rc = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "4.0",
            "--rth-k-per-w",
            "25.0",
            "--t-amb-c",
            "30.0",
            "--cth",
            "1e-7",
            "--adjoint",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["metrics"]["t_j_c"] > 30.5

    mcp_hb = helm_solve_hb(
        case="hemt_pa_match", f0_ghz=3.5, n_harmonics=3, pin_dbm=4.0, rth_k_per_w=20.0, t_amb_c=25.0
    )
    assert mcp_hb["ok"] is True and mcp_hb["metrics"]["t_j_c"] > 25.5
    mcp_lp = helm_load_pull(
        case="hemt_pa_match",
        f0_ghz=3.5,
        n_harmonics=3,
        pin_dbm=4.0,
        gamma_max=0.4,
        n_rings=1,
        n_angles=4,
        rth_k_per_w=20.0,
        t_amb_c=25.0,
    )
    assert mcp_lp["ok"] is True and mcp_lp["thermal_summary"]["max_t_j_c"] > 25.5


def test_v210_idea22_kicad_edge_sensitivity_patch_and_safe_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """IDEA-22: Actionable KiCad per-segment edge sensitivity + DRC-bounded patch round-trip."""
    pcb_src = tmp_path / "orig.kicad_pcb"
    pcb_src.write_text(SYNTHETIC_KICAD_PCB, encoding="utf-8")
    src_sha_before = hashlib.sha256(pcb_src.read_bytes()).hexdigest()

    sens_json = tmp_path / "sens.json"
    patch_json = tmp_path / "patch.json"
    rc = cli_main(
        [
            "solve-board",
            "--layout-file",
            str(pcb_src),
            "--f-start",
            "1.0e9",
            "--f-stop",
            "4.0e9",
            "--n-freqs",
            "5",
            "--adjoint",
            "--sensitivity-map",
            str(sens_json),
            "--emit-layout-patch",
            str(patch_json),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert patch_json.is_file() and sens_json.is_file()

    patch = json.loads(patch_json.read_text(encoding="utf-8"))
    assert patch["schema_version"] == "1.0"
    assert patch["drc_all_legal"] is True
    assert len(patch["segment_patches"]) >= 1
    for ed in patch["segment_patches"]:
        assert ed["new_width_mm"] >= patch["min_trace_width_mm"] - 1e-9
        assert abs(ed["delta_width_mm"]) <= patch["max_shift_mm"] + 1e-9

    pcb_dst = tmp_path / "patched.kicad_pcb"
    app = apply_kicad_layout_patch(pcb_src, patch, pcb_dst)
    assert app["n_patches_applied"] >= 1
    # Original file MUST remain strictly untouched
    assert hashlib.sha256(pcb_src.read_bytes()).hexdigest() == src_sha_before
    # Patched file must parse cleanly as valid KiCad S-expr and re-import to LayoutDesignIR
    sexpr = parse_kicad_sexpr(pcb_dst.read_text(encoding="utf-8"))
    assert sexpr[0][0] == "kicad_pcb"
    layers = [
        StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.002508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    ir_patched = import_kicad_pcb_to_layout_ir(pcb_dst, {"F.Cu": 0.000508, "B.Cu": 0.0}, layers)
    assert len(ir_patched.trace_segments) == 3


def test_v210_idea82_farfield_metrics_idea80_deterministic_and_idea52_suffix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """IDEA-82 (farfield), IDEA-80 (--deterministic), and IDEA-52 (.s<N>p suffix consistency)."""
    # 1. IDEA-52 path normalization unit checks
    assert resolve_touchstone_path("foo.s2p", 1).name == "foo.s1p"
    assert resolve_touchstone_path("foo.s2p", 4).name == "foo.s4p"
    assert resolve_touchstone_path("foo.s3p", 3).name == "foo.s3p"
    assert resolve_touchstone_path("foo.ts", 4).name == "foo.ts"

    # 2. IDEA-82 + IDEA-52 via solve-geom --archetype patch_antenna --farfield --rfpack
    ff_json = tmp_path / "patch_ff.json"
    rfp = tmp_path / "patch.rfpack.zip"
    req_out = tmp_path / "patch.s2p"  # intentionally wrong port count -> auto-fixed to .s1p
    rc = cli_main(
        [
            "solve-geom",
            "--archetype",
            "patch_antenna",
            "--n-freqs",
            "5",
            "--farfield",
            str(ff_json),
            "--out",
            str(req_out),
            "--rfpack",
            str(rfp),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert Path(out["out"]).name == "patch.s1p"
    assert (tmp_path / "patch.s1p").is_file()
    ff = json.loads(ff_json.read_text(encoding="utf-8"))
    for key in (
        "max_directivity_dbi",
        "gain_dbi",
        "realized_gain_dbi",
        "rad_efficiency",
        "front_to_back_db",
        "axial_ratio_db",
    ):
        assert key in ff and math.isfinite(float(ff[key]))
        assert key in out["farfield"]
    assert 0.2 <= float(ff["rad_efficiency"]) <= 1.25
    assert float(ff["axial_ratio_db"]) >= 0.0

    with zipfile.ZipFile(rfp) as zf:
        man = json.loads(zf.read("manifest.json"))
        assert man["schema_version"] == "1.0"
        assert man["touchstone"] == "nominal.s1p"
        ff_in = json.loads(zf.read("farfield.json"))
        for key in ("gain_dbi", "rad_efficiency", "front_to_back_db", "axial_ratio_db"):
            assert key in ff_in

    # 3. IDEA-80 --deterministic bit-exact SHA-256 across repeated sweeps
    h_bench = []
    for i in range(2):
        o_b = tmp_path / f"wr90_{i}.s2p"
        assert (
            cli_main(
                [
                    "benchmark",
                    "--case",
                    "wr90_waveguide",
                    "--n-freqs",
                    "11",
                    "--deterministic",
                    "--out",
                    str(o_b),
                    "--json",
                ]
            )
            == 0
        )
        _ = capsys.readouterr()
        h_bench.append(hashlib.sha256(o_b.read_bytes()).hexdigest())
    assert h_bench[0] == h_bench[1]

    h_board = []
    for i in range(2):
        o_bd = tmp_path / f"ms_{i}.s2p"
        assert (
            cli_main(
                [
                    "solve-board",
                    "--case",
                    "stripline_50ohm",
                    "--f-start",
                    "0",
                    "--f-stop",
                    "10e9",
                    "--n-freqs",
                    "9",
                    "--deterministic",
                    "--out",
                    str(o_bd),
                    "--json",
                ]
            )
            == 0
        )
        _ = capsys.readouterr()
        h_board.append(hashlib.sha256(o_bd.read_bytes()).hexdigest())
    assert h_board[0] == h_board[1]
