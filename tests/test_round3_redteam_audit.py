"""Round-3 Red-Team regression tests for `rfauto-helm`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import get_mkl_rt_path
from rfauto_helm.backends.rocm_backend import _parse_rocminfo_gpu_name, probe_rocm_libraries
from rfauto_helm.cli.common import _extract_port_impedance_telemetry
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.prism_board_solver import evaluate_and_optimize_etch_corners
from rfauto_helm.io.layout_ir import (
    LayoutDesignIR,
    StackupLayer,
    extrude_layout_ir_to_3d_tagged_mesh,
)
from rfauto_helm.solver.piecewise_hb import run_hb_case, run_hb_load_pull


def test_assembly_p2_bounds_checks_raise_value_error_no_panic() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bad_tets = np.array([[0, 1, 2, 99]], dtype=np.int64)
    elem_dofs = np.zeros((1, 20), dtype=np.int64)
    elem_signs = np.ones((1, 20), dtype=np.float64)
    ones = np.ones(1, dtype=np.float64)
    zeros = np.zeros(1, dtype=np.float64)

    with pytest.raises(ValueError, match="out of bounds"):
        _helm_core.assemble_nedelec_p2_tet_csr(
            verts, bad_tets, elem_dofs, elem_signs, 20, ones, zeros, ones, zeros
        )

    good_tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    bad_mat = np.ones(2, dtype=np.float64)
    with pytest.raises(ValueError, match="length n_tets"):
        _helm_core.assemble_nedelec_p2_tet_csr(
            verts, good_tets, elem_dofs, elem_signs, 20, bad_mat, zeros, ones, zeros
        )

    bad_dofs = np.zeros((1, 20), dtype=np.int64)
    bad_dofs[0, 0] = -1
    with pytest.raises(ValueError, match="out of bounds"):
        _helm_core.assemble_nedelec_p2_tet_csr(
            verts, good_tets, bad_dofs, elem_signs, 20, ones, zeros, ones, zeros
        )


def test_mkl_bridge_rejects_released_slot() -> None:
    mkl_path = get_mkl_rt_path()
    if not (mkl_path and _helm_core.has_pardiso_64(mkl_path)):
        pytest.skip("MKL pardiso_64 not installed on this host")
    indptr = np.array([0, 1, 2], dtype=np.int64)
    indices = np.array([0, 1], dtype=np.int64)
    val_re = np.array([2.0, 3.0], dtype=np.float64)
    val_im = np.array([0.0, 0.0], dtype=np.float64)
    pool = _helm_core.RustMklSymbolicPool64(
        mkl_path, 2, indptr, indices, True, "complex128", 4, 0, None, 128
    )
    try:
        mnum = pool.factorize_values(val_re, val_im)
        pool.release_slot(mnum)
        rhs_re = np.ones((2, 1), dtype=np.float64)
        rhs_im = np.zeros((2, 1), dtype=np.float64)
        with pytest.raises(RuntimeError, match="released"):
            pool.solve_slot_f(mnum, rhs_re, rhs_im, False)
    finally:
        pool.close()


def test_etch_corners_rejects_unsupported_case_and_layout() -> None:
    freqs = np.linspace(1.0e9, 5.0e9, 5)
    with pytest.raises(ValueError, match="only supported"):
        evaluate_and_optimize_etch_corners("waveguide_prism", freqs, delta_um=10.0)
    with pytest.raises(ValueError, match="not supported with --layout-file"):
        evaluate_and_optimize_etch_corners(
            "microstrip_50ohm", freqs, delta_um=10.0, layout_file="dummy.kicad_pcb"
        )


def test_dry_run_without_json_does_not_crash() -> None:
    for cmd in (
        [sys.executable, "-m", "rfauto_helm.cli", "solve-board", "--dry-run"],
        [
            sys.executable,
            "-m",
            "rfauto_helm.cli",
            "solve-geom",
            "--archetype",
            "rect_waveguide_iris",
            "--dry-run",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{cmd} failed: {proc.stderr}"
        assert "est_dofs=" in proc.stdout


def test_lumped_port_modal_z0_is_none() -> None:
    class _FakeDisp:
        kind = "waveguide"
        z0_sample_ohm = ()

        @staticmethod
        def eval_beta(freq_hz: float) -> complex:
            return complex(2.0 * np.pi * freq_hz / 299_792_458.0, 0.0)

    class _FakeSys:
        port_z_refs = np.array([50.0])
        port_dispersion = (_FakeDisp(),)
        port_renorm_enabled = (False,)
        port_is_lumped = (True,)
        port_mode_reports = ()

    tel = _extract_port_impedance_telemetry(_FakeSys(), ref_freq_hz=10.0e9)
    assert tel["port_modal_z0_ohms"] == [None]
    assert tel["port_normalization"] == "lumped"


def test_harmonic_ale_rejects_unsupported_backend() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    morpher = HarmonicALEMorpher(verts, tets)

    _verts = verts
    _tets = tets

    class _FakeSys:
        vertices = _verts
        tets = _tets
        n_free_dofs = 1
        free_dofs = np.array([0], dtype=np.int64)
        B = np.ones((1, 1), dtype=np.complex128)
        semi_affine_components: list[object] = []

    with pytest.raises(ValueError, match="ParametricMorphSession supports backends"):
        ParametricMorphSession(_FakeSys(), morpher, backend="scipy")  # type: ignore[arg-type]


def test_rocminfo_parser_ignores_amd_cpu_returns_gpu() -> None:
    sample = """
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 7700 8-Core Processor
  Marketing Name:          AMD Ryzen 7 7700 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1201
  Marketing Name:          AMD Radeon RX 9070 XT
  Device Type:             GPU
"""
    assert _parse_rocminfo_gpu_name(sample) == "gfx1201"
    cpu_only = sample.split("Agent 2")[0]
    assert _parse_rocminfo_gpu_name(cpu_only) is None


def test_probe_rocm_windows_hip_mock() -> None:
    with (
        patch(
            "rfauto_helm.backends.rocm_backend._detect_amd_gpu",
            return_value="AMD Radeon RX 9070 XT",
        ),
        patch("ctypes.util.find_library", return_value=None),
    ):
        info = probe_rocm_libraries()
    assert info["amd_gpu_name"] == "AMD Radeon RX 9070 XT"
    assert info["available"] is False


def test_layout_ir_rejects_upml_enclosure() -> None:
    ir = LayoutDesignIR(
        name="bad_upml",
        x_span_m=0.01,
        z_span_m=0.01,
        layers=[
            StackupLayer(
                name="sub",
                y_bot_m=0.0,
                y_top_m=0.0005,
                eps_r=3.5,
                tan_delta=0.003,
                tag=1,
            )
        ],
        enclosure_kind="upml",
    )
    with pytest.raises(ValueError, match="enclosure_kind"):
        extrude_layout_ir_to_3d_tagged_mesh(ir)


def test_dual_pa_rejects_source_pull_and_two_tone() -> None:
    with pytest.raises(ValueError, match="pull_mode"):
        run_hb_load_pull(case="doherty_pa_match", pull_mode="source", n_rings=1, n_angles=4)
    with pytest.raises(ValueError, match="Two-tone"):
        run_hb_case(case="doherty_pa_match", two_tone_df_hz=1.0e6)


def test_solve_hb_load_pull_resolves_bundled_spec_from_tmp_cwd(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rfauto_helm.cli",
            "solve-hb",
            "--case",
            "diode_mixer_match",
            "--spec",
            "examples/specs/hb_diode_min.json",
            "--load-pull",
            "--lp-rings",
            "1",
            "--lp-angles",
            "4",
            "--json",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
