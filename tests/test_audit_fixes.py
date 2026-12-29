"""Regression tests for audit fixes: on-demand hybrid p=1/p=2, GPU honesty & backend routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm.backends.cudss_backend import CuDSSBackend
from rfauto_helm.backends.mkl_pardiso_backend import _iter_mkl_candidates
from rfauto_helm.backends.registry import backend_registry
from rfauto_helm.backends.rocm_backend import ROCmBackend
from rfauto_helm.backends.strumpack_backend import StrumpackROCmBackend
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.mesh_solver_3d import build_general_3d_fem_from_tagged_mesh
from rfauto_helm.fem.rf_mesher import (
    RectPatchAntennaSpec,
    RectWaveguideIrisSpec,
    build_rf_system_from_spec,
    mesh_rect_waveguide_iris,
)
from rfauto_helm.hardware.profile import detect_hardware_profile


def test_on_demand_hybrid_p1_p2_matches_full_p2_slice_exact() -> None:
    spec = RectWaveguideIrisSpec(
        length_m=0.04, iris_positions_z_m=(), nx=4, ny=2, nz=6
    )
    mesh, mats, bcs = mesh_rect_waveguide_iris(spec)
    sys_full = build_general_3d_fem_from_tagged_mesh(
        mesh, mats, bcs, name="wr90_full", mode_freq_hz=10.3e9, order_mode="2"
    )
    # Pure p=1 on-demand Rust assembly vs post-sliced full p=2
    sys_p1_ondemand = build_general_3d_fem_from_tagged_mesh(
        mesh, mats, bcs, name="wr90_p1", mode_freq_hz=10.3e9, order_mode="1"
    )
    hyb_ref = build_hybrid_p1_p2_subsystem(
        sys_full, np.array([], dtype=np.int64), keep_port_p2=False
    )
    sys_p1_ref = hyb_ref.system
    assert sys_p1_ondemand.n_free_dofs == sys_p1_ref.n_free_dofs
    assert mesh["hybrid_hp_stats"]["true_on_demand_assembly"] is True
    assert mesh["hybrid_hp_stats"]["n_p1_only_tets"] == mesh["tets"].shape[0]

    a_od = sys_p1_ondemand.assemble(10.3e9)
    a_rf = sys_p1_ref.assemble(10.3e9)
    diff = (a_od - a_rf).tocoo()
    rel_err = float(np.linalg.norm(diff.data) / max(float(np.linalg.norm(a_rf.data)), 1e-30))
    assert rel_err <= 1e-12, f"On-demand p=1 mismatch vs slice: {rel_err:.3e}"


def test_patch_antenna_order_mixed_reduces_dofs_on_demand() -> None:
    spec = RectPatchAntennaSpec()
    sys_p2, mesh_p2 = build_rf_system_from_spec(spec, mode_freq_hz=9.8e9, order_mode="2")
    sys_mix, mesh_mix = build_rf_system_from_spec(spec, mode_freq_hz=9.8e9, order_mode="mixed")
    stats = mesh_mix["hybrid_hp_stats"]
    assert stats["enabled"] is True
    assert stats["true_on_demand_assembly"] is True
    assert stats["n_p1_only_tets"] > 0
    assert sys_mix.n_free_dofs < sys_p2.n_free_dofs
    assert stats["dof_reduction_pct"] > 5.0
    assert sys_mix.n_tets == mesh_p2["tets"].shape[0]


def test_hybrid_subsystem_preserves_series_rlc_admittance_and_reports() -> None:
    spec = RectWaveguideIrisSpec(length_m=0.04, iris_positions_z_m=(), nx=2, ny=2, nz=4)
    mesh, mats, bcs = mesh_rect_waveguide_iris(spec)
    sys_full = build_general_3d_fem_from_tagged_mesh(mesh, mats, bcs, name="wr90_rep")
    dummy_m = sparse.csr_matrix((sys_full.n_free_dofs, sys_full.n_free_dofs), dtype=np.complex128)
    sys_full.rlc_series_groups = ((50.0, 1e-9, 1e-12, 1.0, dummy_m),)
    sys_full.admittance_groups = ((lambda _f: 0.02 + 0.0j, 1.0, dummy_m),)
    hyb = build_hybrid_p1_p2_subsystem(
        sys_full, np.array([0], dtype=np.int64), keep_port_p2=True
    )
    assert len(hyb.system.rlc_series_groups) == 1
    assert len(hyb.system.admittance_groups) == 1
    assert len(hyb.system.port_mode_reports) == len(sys_full.port_mode_reports)


def test_gpu_backends_honesty_and_iron_rule_4() -> None:
    with pytest.raises(ValueError, match="Iron Rule 4"):
        CuDSSBackend(hybrid_memory=True, batched=True)

    bk_cu = CuDSSBackend()
    bk_st = StrumpackROCmBackend()
    bk_ro = ROCmBackend()
    A = sparse.eye(4, format="csr", dtype=np.complex128)
    if not CuDSSBackend.is_available():
        with pytest.raises(RuntimeError, match="unavailable"):
            bk_cu.factorize(A, is_complex_symmetric=True, precision="complex128")
    if not StrumpackROCmBackend.is_available():
        with pytest.raises(RuntimeError, match="unavailable"):
            bk_st.factorize(A, is_complex_symmetric=True, precision="complex128")
    with pytest.raises(RuntimeError, match="probe only"):
        bk_ro.factorize(A, is_complex_symmetric=True, precision="complex128")

    # Check registry honest_probe_only flags
    rows = {r["name"]: r for r in backend_registry.probe_all()}
    assert rows["rocm"]["honest_probe_only"] is True
    assert rows["cudss"]["honest_probe_only"] is False
    assert rows["strumpack_rocm"]["honest_probe_only"] is False


def test_hardware_profile_exposes_amd_and_guidance() -> None:
    prof = detect_hardware_profile().to_dict()
    assert "amd_gpu_name" in prof
    assert "backend_guidance" in prof
    assert isinstance(prof["backend_guidance"], list)
    # On non-GPU hosts, cudss must not be falsely recommended
    if "cudss" not in prof["available_backends"]:
        assert prof["recommended_backend"] != "cudss"


def test_mkl_candidate_discovery_includes_so3_and_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_mkl = tmp_path / "lib"
    fake_mkl.mkdir()
    so3 = fake_mkl / "libmkl_rt.so.3"
    so3.write_bytes(b"")
    monkeypatch.setenv("MKLROOT", str(tmp_path))
    cands = _iter_mkl_candidates()
    assert str(so3) in cands


def test_audit_9070xt_round2_regressions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys

    from rfauto_helm.cli import main as cli_main
    from rfauto_helm.cli.common import _write_touchstone_cli, resolve_spec_path
    from rfauto_helm.spi import SParamData

    # (a) rect_waveguide_iris --renorm-ohm 50 applies real Kurokawa renorm (not just header label)
    out_wg50 = tmp_path / "wg50.s2p"
    rc = cli_main(
        [
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--renorm-ohm",
            "50",
            "--f-start",
            "10e9",
            "--f-stop",
            "10.5e9",
            "--n-freqs",
            "3",
            "--out",
            str(out_wg50),
            "--json",
        ]
    )
    assert rc == 0
    iris_out = json.loads(capsys.readouterr().out)
    assert iris_out["port_z0_ohms"] == [50.0, 50.0]
    assert iris_out["port_normalization"] == "kurokawa_renorm"
    assert isinstance(iris_out.get("backend_name"), str)
    # Physical check: matched empty WR-90 (~488 Ohm) renormed to 50 Ohm is non-zero passive load
    from rfauto_helm.io.neutral_contract import read_touchstone

    sp50 = read_touchstone(out_wg50)
    assert float(np.max(np.abs(sp50.s_matrix[:, 0, 0]))) > 0.3
    assert float(np.max(np.linalg.svd(sp50.s_matrix, compute_uv=False))) <= 1.0 + 1e-6

    # (b) solve-board --backend faer_sparse reports exact backend_name
    rc_b = cli_main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "3",
            "--backend",
            "faer_sparse",
            "--json",
        ]
    )
    assert rc_b == 0
    bd_out = json.loads(capsys.readouterr().out)
    assert bd_out["backend_name"] == "faer_sparse"
    assert "t_signoff_s" in bd_out and "t_unaccounted_s" in bd_out

    # (c) unavailable explicit backend fails fast before assembly
    rc_bad = cli_main(
        [
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--backend",
            "cudss",
            "--n-freqs",
            "3",
            "--json",
        ]
    )
    if not CuDSSBackend.is_available():
        assert rc_bad == 2
        capsys.readouterr()

    # (d) hardware profile reports friendly CPU brand & valid physical_cores
    detect_hardware_profile.cache_clear()
    prof = detect_hardware_profile()
    assert 1 <= prof.physical_cores <= prof.logical_cores
    if sys.platform == "win32":
        assert "Family" not in prof.cpu_brand

    # (e) resolve_spec_path finds bundled examples/specs JSON from an empty cwd
    monkeypatch.chdir(tmp_path)
    resolved = resolve_spec_path("examples/specs/board_microstrip_min.json")
    assert resolved.is_file() and resolved.name == "board_microstrip_min.json"

    # (f) _write_touchstone_cli reports touchstone_version ("1.1" vs "2.0")
    f_arr = np.array([1.0e9, 2.0e9], dtype=np.float64)
    s2 = np.zeros((2, 2, 2), dtype=np.complex128)
    _, m11 = _write_touchstone_cli(
        tmp_path / "u.s2p",
        SParamData(freqs_hz=f_arr, s_matrix=s2, port_z=np.array([50.0, 50.0]), source="t"),
    )
    _, m20 = _write_touchstone_cli(
        tmp_path / "n.s2p",
        SParamData(freqs_hz=f_arr, s_matrix=s2, port_z=np.array([50.0, 75.0]), source="t"),
    )
    assert m11["touchstone_version"] == "1.1"
    assert m20["touchstone_version"] == "2.0"

    # (g) benchmark --json includes n_free_dofs and backend_name
    rc_bm = cli_main(["benchmark", "--case", "cavity_2p5d", "--n-freqs", "5", "--json"])
    assert rc_bm == 0
    bm_out = json.loads(capsys.readouterr().out)
    assert isinstance(bm_out.get("n_free_dofs"), int) and bm_out["n_free_dofs"] > 0
    assert isinstance(bm_out.get("backend_name"), str)

    # (h) README*.md never combines --pin-sweep and --load-pull on one command line
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("README.md", "README_zh.md"):
        for ln in (repo_root / name).read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("rfauto-helm solve-hb"):
                assert not ("--pin-sweep" in ln and "--load-pull" in ln), ln


def test_strumpack_route_b_defaults_validation_and_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rfauto_helm import _helm_core
    from rfauto_helm.backends import mkl_pardiso_backend, strumpack_backend
    from rfauto_helm.backends.strumpack_backend import probe_strumpack_rocm

    # (1) Honest probe exposes default none/complex128 + disable_gpu + MAGMA note
    info = probe_strumpack_rocm(lib_path="__missing_strumpack_route_b__.so")
    assert info["available"] is False
    assert info["default_compression"] == "none"
    assert info["default_precision"] == "complex128"
    assert info["has_disable_gpu_symbol"] is False
    assert "none" in info["supported_compressions"]
    assert "complex128" in info["supported_precisions"]
    assert "MAGMA" in info["gpu_solve_note"]
    assert "NONE" in info["compression_mode"]

    # (2) Invalid compression / precision / tolerances rejected loudly
    with pytest.raises(ValueError, match="compression"):
        StrumpackROCmBackend(compression="hodlr")
    with pytest.raises(ValueError, match="blr_rel_tol"):
        StrumpackROCmBackend(blr_rel_tol=0.0)
    with pytest.raises(ValueError, match="tol_backward"):
        StrumpackROCmBackend(tol_backward=-1e-6)
    with pytest.raises(ValueError, match="max_ir_iters"):
        StrumpackROCmBackend(max_ir_iters=0)

    bk_bad = StrumpackROCmBackend()
    A = sparse.eye(2, format="csc", dtype=np.complex128)
    with pytest.raises(ValueError, match="precision"):
        bk_bad.factorize(A, is_complex_symmetric=True, precision="fp16")

    # (3) factorize forwards compression/precision/enable_gpu; solve preserves last_solve_stats
    captured: dict[str, object] = {}

    class _FakeHandle:
        def __init__(self, *args: object, **kwargs: object) -> None:
            _ = args
            captured.update(kwargs)
            self.fail_next = False

        def solve(self, rhs_re: np.ndarray, rhs_im: np.ndarray) -> dict[str, object]:
            if self.fail_next:
                return {
                    "x_re": rhs_re,
                    "x_im": rhs_im,
                    "rel_backward_error_inf": 0.125,
                    "converged": False,
                    "ir_iters": 3,
                    "ir_steps": 3,
                    "compression": captured["compression"],
                    "precision": captured["precision"],
                    "enable_gpu_requested": captured["enable_gpu"],
                    "gpu_enabled_effective": False,
                }
            return {
                "x_re": rhs_re,
                "x_im": rhs_im,
                "rel_backward_error_inf": 1.0e-14,
                "converged": True,
                "ir_iters": 1,
                "ir_steps": 1,
                "compression": captured["compression"],
                "precision": captured["precision"],
                "enable_gpu_requested": captured["enable_gpu"],
                "gpu_enabled_effective": False,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        strumpack_backend,
        "probe_strumpack_rocm",
        lambda lib_path=None: {"available": True, "reason": "fake"},
    )
    monkeypatch.setattr(_helm_core, "StrumpackRocmFactorHandle", _FakeHandle)

    bk = StrumpackROCmBackend(
        compression="none",
        enable_gpu=False,
        tol_backward=1.0e-10,
        max_ir_iters=3,
    )
    bk.factorize(A, is_complex_symmetric=True, precision="complex128")
    assert captured["compression"] == "none"
    assert captured["precision"] == "complex128"
    assert captured["enable_gpu"] is False

    x_ok = bk.solve(np.array([1.0 + 0.0j, 2.0 + 0.0j]))
    assert x_ok.shape == (2,)
    assert bk.last_solve_stats is not None
    assert bk.last_solve_stats["converged"] is True
    assert bk.last_solve_stats["ir_iters"] == 1
    assert bk.last_solve_stats["gpu_enabled_effective"] is False

    bk._handle.fail_next = True
    with pytest.raises(RuntimeError, match="did not converge"):
        bk.solve(np.array([1.0 + 0.0j, 2.0 + 0.0j]))
    assert bk.last_solve_stats is not None
    assert bk.last_solve_stats["converged"] is False
    assert bk.last_solve_stats["ir_iters"] == 3
    assert bk.last_solve_stats["rel_backward_error_inf"] == pytest.approx(0.125)

    # (4) Backend priority & hardware recommendation prefer mkl_pardiso over strumpack_rocm
    rows = {r["name"]: r for r in backend_registry.probe_all()}
    assert rows["mkl_pardiso"]["priority"] < rows["strumpack_rocm"]["priority"]
    assert rows["mkl_pardiso_64_ooc"]["priority"] < rows["strumpack_rocm"]["priority"]
    assert rows["strumpack_rocm"]["priority"] < rows["faer_sparse"]["priority"]

    monkeypatch.setattr(
        mkl_pardiso_backend.MKLPardisoBackend,
        "is_available",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        strumpack_backend.StrumpackROCmBackend,
        "is_available",
        staticmethod(lambda: True),
    )
    detect_hardware_profile.cache_clear()
    try:
        prof = detect_hardware_profile()
        assert prof.recommended_backend == "mkl_pardiso"
        assert prof.recommended_precision == "complex128"
    finally:
        detect_hardware_profile.cache_clear()
