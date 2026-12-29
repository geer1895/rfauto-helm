"""Regression & contract tests for rfauto-helm v2.17.0 Agent-Native Wave 1.

Covers:
1. Rust thread budget (`set_num_threads_rs` / `get_num_threads_rs`) + deterministic precedence.
2. `limits.py` (`ResourceLimits`, `parse_duration_s`, `load_limits`, `resource_guard`,
   `check_memory_budget`, `format_error_envelope`, `compact_payload` `<500 B` / `<2 KB`).
3. Multi-process atomic `.rfjit` / `.rfjit.op` writes + LRU eviction.
4. `< 20 ms` `--dry-run` preflight unit checks + `0.162 um` spatial slit detection.
5. Concurrent `batch-eval` 3-stage funnel (Stage 0 reject, Stage 1 Iron-Law-9 FSI shift-invariant
   retention, Stage 2 Top-K, NDJSON stream, atomic `batch_state.json`, worker env propagation,
   cancel token).
6. Anti-Tool-Bloat MCP `compact` (5 tools, >= 70% smaller schema+docstring than `full` 13 tools)
   + CLI `--json` `error_envelope_v1`.
7. Top-level `preflight_spec` / `batch_evaluate`, `2.17.0` version parity, zero stray `.pyd`,
   zero `.vdot` AST nodes.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, _helm_core, batch_evaluate, preflight_spec
from rfauto_helm.backends.determinism import deterministic_execution
from rfauto_helm.cli import main as cli_main
from rfauto_helm.io.layout_ir import LayoutDesignIR, StackupLayer, TracePoly, TraceRect
from rfauto_helm.limits import (
    ERROR_ENVELOPE_SCHEMA,
    ResourceLimitExceeded,
    check_memory_budget,
    compact_payload,
    format_error_envelope,
    get_thread_budget,
    load_limits,
    parse_duration_s,
    resource_guard,
    set_thread_budget,
)
from rfauto_helm.mcp_server import build_mcp_server, helm_solve_board
from rfauto_helm.solver.rfjit_cache import RfJitSchurCache

_ROOT = Path(__file__).resolve().parent.parent


def test_v217_version_parity_and_rust_thread_budget() -> None:
    assert __version__ == "2.17.0"
    assert rfauto_helm.__version__ == "2.17.0"
    assert _helm_core.core_version() == "2.17.0"
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert re.search(r'^version\s*=\s*"2\.17\.0"', pyproject, re.M)
    assert re.search(r'^version\s*=\s*"2\.17\.0"', cargo, re.M)

    prev = get_thread_budget()
    try:
        old = set_thread_budget(2)
        assert old == prev
        assert get_thread_budget() == 2
        with resource_guard(threads=1):
            assert get_thread_budget() == 1
            assert os.environ.get("RAYON_NUM_THREADS") == "1"
        assert get_thread_budget() == 2
        # Deterministic always overrides thread budget -> 1 thread
        with deterministic_execution(True), resource_guard(threads=4, deterministic=True):
            assert get_thread_budget() == 1
    finally:
        set_thread_budget(prev)


def test_v217_limits_duration_memory_envelope_and_compactor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_duration_s("30s") == pytest.approx(30.0)
    assert parse_duration_s("10min") == pytest.approx(600.0)
    assert parse_duration_s("2h") == pytest.approx(7200.0)
    assert parse_duration_s("250ms") == pytest.approx(0.25)
    assert parse_duration_s(12.5) == pytest.approx(12.5)
    with pytest.raises(ValueError):
        parse_duration_s("not_a_duration")

    monkeypatch.setenv("RFAUTO_HELM_THREADS", "3")
    monkeypatch.setenv("RFAUTO_HELM_TOOL_TIMEOUT_S", "5min")
    monkeypatch.setenv("RFAUTO_HELM_RFJIT_CACHE_MAX_GB", "1.5")
    lim = load_limits()
    assert lim.default_threads == 3
    assert lim.tool_timeout_s == pytest.approx(300.0)
    assert lim.rfjit_cache_max_gb == pytest.approx(1.5)

    with pytest.raises(ResourceLimitExceeded) as exc_info:
        check_memory_budget(50_000, nnz=1_200_000, max_rss_mb=10.0)
    env = format_error_envelope(exc_info.value)
    assert env["schema_version"] == ERROR_ENVELOPE_SCHEMA
    assert env["ok"] is False
    assert env["error_code"] == "MEMORY_BUDGET_EXCEEDED"
    assert env["field"] == "max_rss_mb"
    assert env["remediation"]
    assert env["exit_code"] == 2

    # Compactor: full unchanged, verdict < 500 B, diagnostic < 2 KB with disk offload
    big_payload: dict[str, Any] = {
        "ok": True,
        "case": "microstrip_50ohm",
        "n_free_dofs": 2400,
        "n_ports": 2,
        "n_freqs": 51,
        "passivity_max_sv": 0.9991,
        "t_total_e2e_s": 0.123,
        "huge_array": [float(i) * 0.1 for i in range(500)],
        "huge_subdict": {f"k{i}": f"value_{i}_" * 8 for i in range(50)},
    }
    full = compact_payload(big_payload, detail="full")
    assert full == big_payload

    verdict = compact_payload(big_payload, detail="verdict")
    v_bytes = len(json.dumps(verdict, separators=(",", ":")).encode("utf-8"))
    assert verdict["ok"] is True
    assert v_bytes < 500, f"verdict too big: {v_bytes} B"

    diag = compact_payload(big_payload, detail="diagnostic", artifact_dir=tmp_path / "arts")
    d_bytes = len(json.dumps(diag, separators=(",", ":")).encode("utf-8"))
    assert d_bytes < 2048, f"diagnostic too big: {d_bytes} B"
    assert "artifacts_on_disk" in diag
    assert Path(diag["artifacts_on_disk"]["huge_array"]["path"]).is_file()
    assert len(diag["artifacts_on_disk"]["huge_array"]["sha256"]) == 64

    # Non-finite floats sanitized cleanly; bool and fractional int rejected
    diag_nan = compact_payload(
        {"ok": True, "val": float("nan"), "inf": float("inf"), "big": [1.0] * 200},
        detail="diagnostic",
        artifact_dir=tmp_path / "arts_nan",
    )
    assert diag_nan["val"] is None
    assert diag_nan["inf"] is None
    json.dumps(diag_nan, allow_nan=False)
    with pytest.raises(ValueError):
        load_limits({"default_threads": True})
    with pytest.raises(ValueError):
        load_limits({"default_threads": 2.9})
    with pytest.raises(ValueError):
        load_limits({"max_rss_mb": True})


def test_v217_rfjit_atomic_multiprocess_and_lru_eviction(tmp_path: Path) -> None:
    cache_dir = tmp_path / "rfjit_lru"
    # Tiny cap (~1200 bytes) forces LRU eviction of older entries
    cache = RfJitSchurCache(cache_dir, max_cache_bytes=1200)
    rng = np.random.default_rng(1)
    keys = [f"{i:064x}" for i in range(5)]

    def _save_one(idx: int) -> dict[str, Any]:
        arr = (rng.standard_normal((8, 4)) + 1j * rng.standard_normal((8, 4))).astype(np.complex128)
        return cache.save(keys[idx], arr, freq_hz=float(1e9 * (idx + 1)))

    # Concurrent saves must leave zero stray .tmp files
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_save_one, i) for i in range(5)]
        for f in futs:
            assert f.result()["n_bytes"] == 512

    assert list(cache_dir.glob("*.tmp")) == []
    # Also verify hotbox atomic save leaves zero .tmp files
    hb_cache = RfJitSchurCache(tmp_path / "rfjit_hb")
    x0 = np.ones((6, 2), dtype=np.complex128)
    w = np.ones((6, 3), dtype=np.complex128)
    bg = np.ones((3, 2), dtype=np.complex128)
    hb_cache.save_hotbox_factors("a" * 64, x0, w, bg)
    assert list((tmp_path / "rfjit_hb").glob("*.tmp")) == []
    loaded = hb_cache.load_hotbox_factors("a" * 64, 6, 3, 2)
    assert loaded is not None
    np.testing.assert_allclose(loaded[0], x0)

    # Confirm LRU eviction actually pruned oldest `.rfjit` entries
    remaining = sorted(cache_dir.glob("*.rfjit"))
    assert len(remaining) < 5

    # Corrupt target + PermissionError MUST raise (never silently swallow corruption)
    from rfauto_helm.solver import rfjit_cache as _rc

    corrupt_path = tmp_path / "corrupt.rfjit"
    corrupt_path.write_bytes(b"CORRUPT")
    orig_replace = os.replace

    def _deny_replace(_src: Any, _dst: Any) -> None:
        raise PermissionError("simulated Windows lock")

    try:
        os.replace = _deny_replace  # type: ignore[assignment]
        with pytest.raises(PermissionError):
            _rc._atomic_write_bytes_win_safe(
                corrupt_path, b"GOOD_DATA", expected_sha256="f" * 64
            )
    finally:
        os.replace = orig_replace


def test_v217_preflight_unit_blunders_and_0162um_slit_fast() -> None:
    # LLM unit blunders caught immediately
    bad_freq = preflight_spec(
        {"case": "microstrip_50ohm", "f_start_hz": 1.0, "f_stop_hz": 10.0, "n_freqs": 21},
        mode="board",
    )
    assert bad_freq["ok"] is False
    assert any(e["error_code"] == "UNIT_BLUNDER_FREQ_HZ" for e in bad_freq["errors"])

    bad_sub = preflight_spec(
        {"case": "microstrip_50ohm", "sub_height_m": 0.508, "eps_r": -3.0, "tan_delta": -0.01},
        mode="board",
    )
    codes = {e["error_code"] for e in bad_sub["errors"]}
    assert "UNIT_BLUNDER_LENGTH_M" in codes
    assert "INVALID_EPS_R" in codes
    assert "INVALID_TAN_DELTA" in codes

    bad_hb = preflight_spec({"f0_ghz": 3.5e9, "n_harmonics": 0}, mode="hb")
    hb_codes = {e["error_code"] for e in bad_hb["errors"]}
    assert "UNIT_BLUNDER_F0_GHZ" in hb_codes
    assert "INVALID_N_HARMONICS" in hb_codes

    # Non-numeric & bool unit inputs handled cleanly (no unhandled crash)
    bad_str = preflight_spec(
        {"sub_height_m": "abc", "n_harmonics": "bad", "eps_r": True}, mode="hb"
    )
    assert bad_str["ok"] is False
    bad_codes = {e["error_code"] for e in bad_str["errors"]}
    assert {"INVALID_LENGTH_M", "INVALID_N_HARMONICS", "INVALID_EPS_R"} <= bad_codes

    # 0.162 um slit regression caught in < 20 ms without meshing (incl. §64 keys)
    slit_m = 0.162e-6
    ir = LayoutDesignIR(
        name="slit_reg",
        x_span_m=0.010,
        z_span_m=0.010,
        layers=[StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2)],
        traces=[TraceRect("t1", 0.002, 0.008, slit_m, 0.004, 0.000508)],
        trace_polys=[
            TracePoly(
                name="p_slit",
                vertices_xz_m=[
                    (0.002, 0.005),
                    (0.008, 0.005),
                    (0.008, 0.008),
                    (0.002, 0.008),
                ],
                y_m=0.000508,
            )
        ],
    )
    t0 = time.perf_counter()
    pf_slit = preflight_spec({"layout_ir": ir, "f_start_hz": 1e9, "f_stop_hz": 10e9}, mode="board")
    dt_ms = (time.perf_counter() - t0) * 1.0e3
    assert dt_ms < 20.0 or pf_slit["elapsed_ms"] < 20.0
    assert pf_slit["command"] == "solve-board"
    assert isinstance(pf_slit["est_dofs"], int)
    assert pf_slit["recommended_path"] == "prism_2p5d"
    assert isinstance(pf_slit["unit_checks"], list)
    sh = pf_slit["spatial_health"]
    assert sh is not None
    assert sh["has_sub_micron_slit"] is True
    assert sh["min_gap_um"] == pytest.approx(0.162, abs=1e-3)
    assert sh["top_slits"][0]["gap_um"] == pytest.approx(0.162, abs=1e-3)
    assert isinstance(sh["port_attachments"], list)

    # Single-polygon U-shape 0.162 um self-slit detection
    u_poly = TracePoly(
        name="u_slit",
        vertices_xz_m=[
            (0.002, 0.002),
            (0.008, 0.002),
            (0.008, 0.006),
            (0.005 + slit_m, 0.006),
            (0.005 + slit_m, 0.003),
            (0.005, 0.003),
            (0.005, 0.006),
            (0.002, 0.006),
        ],
        y_m=0.000508,
    )
    ir_u = LayoutDesignIR(
        name="u_self_slit",
        x_span_m=0.010,
        z_span_m=0.010,
        layers=[StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2)],
        trace_polys=[u_poly],
    )
    pf_u = preflight_spec({"layout_ir": ir_u}, mode="board")
    assert pf_u["spatial_health"]["has_sub_micron_slit"] is True
    assert pf_u["spatial_health"]["min_gap_um"] == pytest.approx(0.162, abs=1e-3)

    # Direct MCP dry_run flag works identically
    mcp_pf = helm_solve_board(
        case="microstrip_50ohm", f_start_hz=1.0, f_stop_hz=10.0, dry_run=True
    )
    assert mcp_pf["ok"] is False
    assert mcp_pf["dry_run"] is True


def test_v217_cli_error_envelope_and_batch_eval_funnel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_dry = cli_main(["solve-board", "--f-start", "1", "--f-stop", "10", "--dry-run", "--json"])
    pf_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 2
    assert pf_out["ok"] is False
    assert any(e["error_code"] == "UNIT_BLUNDER_FREQ_HZ" for e in pf_out["errors"])

    rc = cli_main(["solve-board", "--f-start", "20", "--f-stop", "10", "--json"])
    out = capsys.readouterr().out.strip()
    env = json.loads(out.splitlines()[-1])
    assert rc == 2
    assert env["schema_version"] == ERROR_ENVELOPE_SCHEMA
    assert env["ok"] is False
    assert "error" in env
    assert env["exit_code"] == 2

    # Iron Rule 9: shifted high-Q resonance inside extended FSI window is NOT killed
    from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill

    f_grid = np.linspace(8.0e9, 12.0e9, 81)
    # High-Q bandpass peak centered at 10.6 GHz (shifted outside [9.5, 9.7] GHz, inside +-1.2 GHz)
    s21 = 0.98 / (1.0 + 1j * 10.0 * (f_grid - 10.6e9) / 1.0e9)
    s_mat = np.zeros((f_grid.size, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    mask = {
        "schema_version": "1.0",
        "fsi_window_hz": 1.2e9,
        "bands": [
            {
                "id": "passband",
                "f_min_hz": 9.5e9,
                "f_max_hz": 9.7e9,
                "port_out": 2,
                "port_in": 1,
                "op": ">=",
                "limit_db": -3.5,
            }
        ],
    }
    fsi_res = evaluate_fsi_early_kill(f_grid, s_mat, mask)
    assert fsi_res["shift_invariant"] is True
    assert fsi_res["should_prune"] is False

    # Batch eval funnel: 1 Stage-0 bad unit candidate + 2 valid board candidates
    ndjson_file = tmp_path / "stream.ndjson"
    state_file = tmp_path / "batch_state.json"
    cands = [
        {
            "id": "bad_unit",
            "mode": "board",
            "case": "microstrip_50ohm",
            "f_start_hz": 2.0,
            "f_stop_hz": 5.0,
        },
        {
            "id": "good_a",
            "mode": "board",
            "case": "microstrip_50ohm",
            "f_start_hz": 0.0,
            "f_stop_hz": 5e9,
            "n_freqs": 5,
        },
        {
            "id": "good_b",
            "mode": "board",
            "case": "stripline_50ohm",
            "f_start_hz": 0.0,
            "f_stop_hz": 5e9,
            "n_freqs": 5,
        },
    ]
    res = batch_evaluate(
        cands,
        workers=2,
        threads_per_worker=1,
        top_k=1,
        objective="passivity",
        coarse_n_freqs=3,
        stream_ndjson=ndjson_file,
        state_out=state_file,
        deterministic=True,
        detail="verdict",
    )
    assert res["n_stage0_rejected"] == 1
    assert res["n_stage1_evaluated"] == 2
    assert res["n_stage2_completed"] == 1
    assert res["stage2_results"][0]["worker_threads_env"] == "1"
    assert state_file.is_file()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["phase"] == "done"
    lines = [
        json.loads(ln)
        for ln in ndjson_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 4  # 1 rejected + 2 coarse + 1 full

    # Cooperative cancel token stops immediately
    cancel_res = batch_evaluate(cands, cancel_token=lambda: True)
    assert cancel_res["cancelled"] is True
    assert cancel_res["n_stage2_completed"] == 0

    # max_rss_mb refusal enforced on batch_evaluate, solve-hb CLI/MCP, and non-JSON CLI
    with pytest.raises(ResourceLimitExceeded):
        batch_evaluate(cands[1:], max_rss_mb=1.0)

    rc_hb = cli_main(["solve-hb", "--case", "diode_mixer_match", "--max-rss-mb", "1", "--json"])
    hb_env = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc_hb == 2
    assert hb_env["error_code"] == "MEMORY_BUDGET_EXCEEDED"

    rc_plain = cli_main(["solve-board", "--max-rss-mb", "1"])
    plain_io = capsys.readouterr()
    assert rc_plain == 2
    assert "MEMORY_BUDGET_EXCEEDED" in plain_io.err
    assert "Traceback" not in plain_io.err

    # mode=hb and bad Stage-1 failure ok=False
    hb_batch = batch_evaluate(
        [
            {
                "id": "hb1",
                "mode": "hb",
                "case": "diode_mixer_match",
                "f0_ghz": 3.5,
                "n_harmonics": 3,
            }
        ],
        workers=1,
        detail="verdict",
    )
    assert hb_batch["ok"] is True
    assert hb_batch["stage2_results"][0]["mode"] == "hb"

    # mode=geom dispatches to rect_waveguide_iris (NOT silently microstrip_50ohm!)
    geom_batch = batch_evaluate(
        [
            {
                "id": "g1",
                "mode": "geom",
                "archetype": "rect_waveguide_iris",
                "f_start_hz": 8.2e9,
                "f_stop_hz": 12.4e9,
                "n_freqs": 3,
                "spec": {"nx": 2, "ny": 2, "nz": 3},
            }
        ],
        workers=1,
        detail="verdict",
    )
    assert geom_batch["ok"] is True
    assert geom_batch["stage2_results"][0]["archetype"] == "rect_waveguide_iris"

    bad_batch = batch_evaluate(
        [{"id": "x1", "mode": "board", "case": "totally_nonexistent_case"}],
        workers=1,
        top_k=1,
        objective="passivity",
    )
    assert bad_batch["ok"] is False


def test_v217_mcp_compact_profile_footprint_and_invariants() -> None:
    import inspect
    import sys
    import types

    from rfauto_helm import mcp_server as ms

    # Register via lightweight FastMCP stub so test never skips without optional `mcp` dep
    class _FakeFastMCP:
        def __init__(self, _name: str) -> None:
            self.tools: dict[str, Any] = {}

        def tool(self) -> Any:
            def _dec(fn: Any) -> Any:
                self.tools[fn.__name__] = fn
                return fn

            return _dec

        def run(self, transport: str = "stdio") -> None:
            _ = transport

    fake_mcp = types.ModuleType("mcp")
    fake_server = types.ModuleType("mcp.server")
    fake_fastmcp = types.ModuleType("mcp.server.fastmcp")
    fake_fastmcp.FastMCP = _FakeFastMCP  # type: ignore[attr-defined]
    prev_mods = {k: sys.modules.get(k) for k in ("mcp", "mcp.server", "mcp.server.fastmcp")}
    sys.modules["mcp"] = fake_mcp
    sys.modules["mcp.server"] = fake_server
    sys.modules["mcp.server.fastmcp"] = fake_fastmcp
    try:
        srv_full = build_mcp_server("full")
        srv_compact = build_mcp_server("compact")
    finally:
        for k, v in prev_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    assert len(srv_full.tools) == 13
    assert len(srv_compact.tools) == 5
    assert set(srv_compact.tools) == {
        "helm_info",
        "helm_solve",
        "helm_audit",
        "helm_batch_eval",
        "helm_get_schema",
    }

    # Verify FastMCP boundary wraps exceptions in error_envelope_v1
    err_env = srv_compact.tools["helm_solve"]("unknown_mode", {})
    assert err_env["schema_version"] == ERROR_ENVELOPE_SCHEMA
    assert err_env["ok"] is False
    # Verify _compact_solve honors dry_run/threads/max_rss_mb/detail on case, load_pull, eigen
    for md in ("case", "load_pull", "eigen"):
        pf_m = ms._compact_solve(md, {"dry_run": True, "f_start_hz": 1.0, "f_stop_hz": 2.0})
        assert pf_m["ok"] is False and pf_m["dry_run"] is True
    c_verdict = ms._compact_solve(
        "case",
        {
            "case": "wr90_waveguide",
            "f_start_hz": 8.2e9,
            "f_stop_hz": 12.4e9,
            "n_freqs": 3,
            "threads": 1,
            "detail": "verdict",
        },
    )
    assert c_verdict["ok"] is True and c_verdict["detail"] == "verdict"
    # Verify direct Python calls still raise ValueError
    with pytest.raises(ValueError):
        ms._compact_solve("unknown_mode", {})

    def _footprint(tool_map: dict[str, Any]) -> int:
        payload = [
            {
                "name": name,
                "description": fn.__doc__ or "",
                "params": {
                    k: str(v.annotation) for k, v in inspect.signature(fn).parameters.items()
                },
            }
            for name, fn in tool_map.items()
        ]
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    fp_full = _footprint(srv_full.tools)
    fp_compact = _footprint(srv_compact.tools)
    reduction = 1.0 - (fp_compact / max(fp_full, 1))
    assert reduction >= 0.70, (
        f"compact footprint reduction {reduction:.2%} < 70% ({fp_compact}/{fp_full})"
    )

    # Verify zero stray .pyd and zero .vdot AST nodes
    pkg = _ROOT / "python" / "rfauto_helm"
    assert list(pkg.rglob("_helm_core*.pyd")) == []
    assert list(pkg.rglob("_helm_core*.so")) == []
    vdot_hits = 0
    for py_file in pkg.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "vdot") or (
                isinstance(node, ast.Name) and node.id == "vdot"
            ):
                vdot_hits += 1
    assert vdot_hits == 0
