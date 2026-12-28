"""Regression tests for v2.4.0 E2E timing, microstrip accuracy, determinism & FE-BI Woodbury."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    build_layout_3d_system,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.solver.sweep_engine import run_frequency_sweep, run_unified_frequency_sweep


def _hj_eps_eff(w_m: float, h_m: float, er: float) -> float:
    """Hammerstad-Jensen quasi-static effective permittivity for zero-thickness microstrip."""
    u = w_m / h_m
    a = (
        1.0
        + (1.0 / 49.0) * np.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432))
        + (1.0 / 18.7) * np.log(1.0 + (u / 18.1) ** 3)
    )
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    return float(0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u) ** (-a * b))


def test_e2e_wall_timing_closure_on_plugin_and_board() -> None:
    freqs = np.linspace(1.0e9, 4.0e9, 5)
    t0 = time.perf_counter()
    rec = rfauto_helm_solver.solve(
        {"case": "microstrip_50ohm", "freqs_hz": freqs, "max_anchors": 4}
    )
    dt = time.perf_counter() - t0
    conv = rec.convergence
    assert conv["t_total_e2e_s"] >= conv["t_sweep_only_s"] > 0.0
    assert conv["t_load_s"] >= 0.0
    # E2E timer must track real wall clock closely without gross under-reporting
    assert conv["t_total_e2e_s"] >= 0.5 * dt


def test_layout_ir_microstrip_eps_eff_matches_hammerstad_jensen() -> None:
    # 50-Ohm microstrip on er=3.66, h=0.508mm, w=1.113mm
    er, h_m, w_m, length_m = 3.66, 0.508e-3, 1.113e-3, 18.0e-3
    hj_eps = _hj_eps_eff(w_m, h_m, er)
    ir = LayoutDesignIR(
        name="ms_hj_check",
        x_span_m=12.0e-3,
        z_span_m=length_m,
        layers=[
            StackupLayer("sub", 0.0, h_m, eps_r=er, tan_delta=0.0, tag=2),
            StackupLayer("air", h_m, h_m + 4.5e-3, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[TraceRect("sig", 6.0e-3 - 0.5 * w_m, 6.0e-3 + 0.5 * w_m, 0.0, length_m, y_m=h_m)],
        ports=[
            AutoPortSpec(1, "P1", "S", "G", (6.0e-3, 0.0), (6.0e-3, 0.0), h_m, 50.0, width_m=w_m),
            AutoPortSpec(
                2, "P2", "S", "G", (6.0e-3, length_m), (6.0e-3, length_m), h_m, 50.0, width_m=w_m
            ),
        ],
        enclosure_kind="abc",
    )
    freqs = np.linspace(1.0e9, 6.0e9, 11)
    sys_em, _ = build_layout_3d_system(
        ir, copper_thickness_um=0.0, mode_freq_hz=3.5e9, port_freq_range_hz=(1.0e9, 6.0e9)
    )
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        port_z=sys_em.port_z_refs,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    S = rec.s_params.s_matrix
    assert float(np.max(np.abs(S[:, 0, 0]))) < 0.25
    uw = np.unwrap(np.angle(S[:, 1, 0]))
    df = np.diff(freqs)
    tau_g = -np.diff(uw) / (2.0 * np.pi * df)
    eps_eff_est = float(np.median((299_792_458.0 * tau_g / length_m) ** 2))
    rel_err = abs(eps_eff_est - hj_eps) / hj_eps
    assert rel_err < 0.03, f"eps_eff_est={eps_eff_est:.4f} vs HJ={hj_eps:.4f} (rel={rel_err:.4%})"


def _resolve_cli_cmd() -> list[str]:
    py_path = Path(sys.executable)
    for cand in (
        py_path.with_name("rfauto-helm.exe"),
        py_path.parent / "Scripts" / "rfauto-helm.exe",
        py_path.with_name("rfauto-helm"),
    ):
        if cand.is_file():
            return [str(cand)]
    which_exe = shutil.which("rfauto-helm")
    if which_exe:
        return [which_exe]
    return [sys.executable, "-m", "rfauto_helm.cli"]


def _first_diff_line(a: bytes, b: bytes) -> str:
    la = a.decode("utf-8", errors="replace").splitlines()
    lb = b.decode("utf-8", errors="replace").splitlines()
    for idx, (x, y) in enumerate(zip(la, lb, strict=False), start=1):
        if x != y:
            return f"line {idx}: {x!r} != {y!r}"
    return f"length mismatch: {len(la)} vs {len(lb)} lines"


def test_deterministic_cli_bit_exact_sha256(tmp_path: Path) -> None:
    cli_cmd = _resolve_cli_cmd()

    s2p_cmds = [
        (
            "benchmark",
            [
                *cli_cmd, "benchmark", "--case", "wr90_waveguide", "--n-freqs", "11",
                "--deterministic", "--out",
            ],
            "wg.s2p",
        ),
        (
            "solve-geom",
            [
                *cli_cmd, "solve-geom", "--archetype", "coax_ogrid", "--n-freqs", "7",
                "--deterministic", "--out",
            ],
            "cx.s2p",
        ),
        (
            "solve-board",
            [
                *cli_cmd, "solve-board", "--case", "microstrip_50ohm", "--n-freqs", "7",
                "--deterministic", "--out",
            ],
            "ms.s2p",
        ),
    ]
    for label, prefix, fname in s2p_cmds:
        hashes: list[str] = []
        blobs: list[bytes] = []
        for idx in range(2):
            out_p = tmp_path / f"{label}_{idx}_{fname}"
            cmd = [*prefix, str(out_p), "--json"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            assert proc.returncode == 0, f"{label} run {idx} failed: {proc.stderr}"
            raw = out_p.read_bytes()
            blobs.append(raw)
            hashes.append(hashlib.sha256(raw).hexdigest())
        assert hashes[0] == hashes[1], (
            f"{label} --deterministic SHA-256 mismatch: {hashes}; "
            f"first diff: {_first_diff_line(blobs[0], blobs[1])}"
        )

    # solve-hb embeds wall_time_ms/zip timestamps in .rfpack.zip; verify exact numerical JSON parity
    import json

    hb_snaps: list[dict[str, object]] = []
    for _idx in range(2):
        proc = subprocess.run(
            [
                *cli_cmd, "solve-hb", "--case", "diode_mixer_match", "--pin-dbm", "0.0",
                "--deterministic", "--json",
            ],
            capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, f"solve-hb failed: {proc.stderr}"
        j = json.loads(proc.stdout)
        hb_snaps.append(
            {
                "metrics": j.get("metrics"),
                "rel_residual": j.get("rel_residual"),
                "newton_iters": j.get("newton_iters"),
            }
        )
    assert hb_snaps[0] == hb_snaps[1], f"solve-hb --deterministic mismatch: {hb_snaps}"


def test_febi_woodbury_anchor_schur_accuracy_and_determinism() -> None:
    # Compact coarse patch mesh keeps test fast while exercising exact Woodbury Anchor-Schur K_a
    spec = RectPatchAntennaSpec(
        enclosure_kind="febi",
        n_patch_x=2,
        n_patch_y=2,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=1,
        n_air_bot=1,
    )
    freqs = np.linspace(9.0e9, 10.2e9, 5)
    sys_em, _ = build_rf_system_from_spec(
        spec, mode_freq_hz=9.6e9, port_freq_range_hz=(9.0e9, 10.2e9)
    )
    assert getattr(sys_em, "has_febi", False)
    cfg = SolverConfig(deterministic=True)

    rec1, _ = run_unified_frequency_sweep("febi", freqs, sys_em, config=cfg)
    rec2, _ = run_unified_frequency_sweep("febi", freqs, sys_em, config=cfg)

    S1 = rec1.s_params.s_matrix
    S2 = rec2.s_params.s_matrix
    assert float(np.max(np.abs(S1))) <= 1.0 + 1e-6
    assert float(np.max(np.abs(S1 - S2))) == 0.0
    max_rel_res = float(rec1.convergence.get("max_rel_res", 0.0))
    assert max_rel_res < 1e-10, f"FE-BI max_rel_res={max_rel_res:.2e} exceeded 1e-10"
