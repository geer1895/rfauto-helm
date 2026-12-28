"""Regression tests for rfauto-helm v2.16.0.

Covers:
1. Objective A: Exact Greedy Reduced-Basis + Roussopoulos dual-gate FE-BI sweep vs
   brute-force exact reference (complex error <= -90 dB, max_rel_res <= 1e-10,
   bit-exact determinism under deterministic=True).
2. Objective B: Conformal non-uniform periodic grid in 3D Bloch-Floquet (`floquet.py`)
   for `ms_ring_patch` (ring_w = 0.4910 mm): exact snapping to every rectangle boundary,
   merge within 1e-9*dx, exact periodic endpoints, 0 inverted tets, 0 unmatched periodic
   entities, and lossless energy conservation (max_sv <= 1 + 1e-12).
3. Version parity (`2.16.0`), LF-only byte-identical `SKILL.md` mirrors, zero stray `.pyd`,
   and zero `.vdot` AST nodes.
"""

from __future__ import annotations

import ast
import hashlib
import math
import pathlib
import re

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, _helm_core
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.operators.floquet import (
    BlochFloquetUnitCellSpec,
    _build_conformal_axis_coords,
    solve_bloch_floquet_unit_cell,
)
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

_ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.mark.rust_ext
def test_v2160_febi_greedy_rb_roussopoulos_matches_exact() -> None:
    """Greedy RB + Roussopoulos dual-gate FE-BI sweep matches brute-force exact to <= -90 dB."""
    spec = RectPatchAntennaSpec(
        enclosure_kind="febi",
        n_patch_x=2,
        n_patch_y=2,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=1,
        n_air_bot=1,
    )
    freqs = np.linspace(9.2e9, 10.0e9, 7, dtype=np.float64)
    sys_em, _ = build_rf_system_from_spec(
        spec, mode_freq_hz=9.6e9, port_freq_range_hz=(9.2e9, 10.0e9)
    )
    assert getattr(sys_em, "has_febi", False)

    rec_ref, acc_ref = run_unified_frequency_sweep(
        "febi",
        freqs,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=False, deterministic=True),
    )
    sys_em.febi_coupler.clear_caches()
    rec_rb1, acc_rb1 = run_unified_frequency_sweep(
        "febi",
        freqs,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=True, deterministic=True),
    )
    sys_em.febi_coupler.clear_caches()
    rec_rb2, _ = run_unified_frequency_sweep(
        "febi",
        freqs,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=True, deterministic=True),
    )

    s_ref = rec_ref.s_params.s_matrix
    s_rb1 = rec_rb1.s_params.s_matrix
    s_rb2 = rec_rb2.s_params.s_matrix
    meta_rb = rec_rb1.artifacts["febi_meta"]

    assert meta_rb["rb_enabled"] is True
    assert meta_rb["n_exact_solves"] >= 3
    assert acc_ref.max_rel_residual <= 1.0e-10
    assert acc_rb1.max_rel_residual <= 1.0e-10
    assert float(np.max(np.abs(s_rb1))) <= 1.0 + 1.0e-6
    assert float(np.max(np.abs(s_rb1 - s_rb2))) == 0.0

    max_err = float(np.max(np.abs(s_rb1 - s_ref)))
    e_max_db = 20.0 * math.log10(max(max_err, 1.0e-18))
    assert e_max_db <= -90.0, f"FE-BI RB error {e_max_db:.2f} dB exceeded -90 dB"

    # Wideband (9 freqs >= 8) exercises Roussopoulos dual-gate speculative skipping
    freqs_wb = np.linspace(9.2e9, 10.0e9, 9, dtype=np.float64)
    sys_em.febi_coupler.clear_caches()
    rec_wb_ref, acc_wb_ref = run_unified_frequency_sweep(
        "febi",
        freqs_wb,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=False, deterministic=True),
    )
    sys_em.febi_coupler.clear_caches()
    rec_wb_rb, _ = run_unified_frequency_sweep(
        "febi",
        freqs_wb,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=True, deterministic=True),
    )
    meta_wb = rec_wb_rb.artifacts["febi_meta"]
    assert meta_wb["n_rb_skips"] >= 1, f"Expected RB skips on 9 freqs, got {meta_wb}"
    assert meta_wb["max_exact_solve_rel_res"] <= 1.0e-10
    assert 0.0 < meta_wb["max_var_s_err"] <= 1.0e-3
    assert acc_wb_ref.max_rel_residual <= 1.0e-10
    wb_err = float(np.max(np.abs(rec_wb_rb.s_params.s_matrix - rec_wb_ref.s_params.s_matrix)))
    wb_db = 20.0 * math.log10(max(wb_err, 1.0e-18))
    assert wb_db <= -90.0, f"Wideband FE-BI RB error {wb_db:.2f} dB exceeded -90 dB"

    # Ultra-wideband (>26% BW) cleanly disables RB zig-zagging & keeps exact <=1e-10 residual
    freqs_uwb = np.linspace(8.0e9, 11.0e9, 11, dtype=np.float64)
    sys_em.febi_coupler.clear_caches()
    rec_uwb, acc_uwb = run_unified_frequency_sweep(
        "febi",
        freqs_uwb,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10, enable_reduced_basis=True, deterministic=True),
    )
    assert rec_uwb.artifacts["febi_meta"]["rb_enabled"] is False
    assert acc_uwb.max_rel_residual <= 1.0e-10


def test_v2160_conformal_axis_coord_merging_and_endpoints() -> None:
    """Near-coincident breakpoints within 1e-9*span merge while preserving exact endpoints."""
    span = 0.015
    breaks = [1.0e-12, 0.002, 0.002 + 5.0e-12, 0.002491, 0.015 - 1.0e-12]
    coords = _build_conformal_axis_coords(span, 4, breaks)
    assert coords[0] == 0.0
    assert coords[-1] == span
    assert np.all(np.diff(coords) > 1.0e-9 * span)
    assert any(abs(c - 0.002) <= 1.0e-12 for c in coords)
    assert any(abs(c - 0.002491) <= 1.0e-12 for c in coords)


def test_v2160_floquet_conformal_ms_ring_patch_energy_and_matching() -> None:
    """Conformal periodic grid snaps to all ms_ring_patch (0.491 mm) boundaries & conserves E."""
    f0_ghz = 10.0
    er = 3.66
    c0 = 299_792_458.0
    lam0_mm = c0 / (f0_ghz * 1.0e9) * 1.0e3
    lamg_mm = lam0_mm / math.sqrt(0.5 * (1.0 + er))
    void_mm = round(0.4 * lam0_mm, 4)
    ring_w_mm = round(lamg_mm / 40.0, 4)
    assert abs(ring_w_mm - 0.491) < 0.001
    ring_outer_mm = round(void_mm + 2.0 * ring_w_mm, 4)
    period_mm = max(ring_outer_mm * 1.15, 0.5 * lam0_mm)
    px_mm = min(8.5406, max(0.1, void_mm - 0.1))

    dx = period_mm * 1.0e-3
    dz = period_mm * 1.0e-3
    cx, cz = 0.5 * dx, 0.5 * dz
    hv = 0.5 * void_mm * 1.0e-3
    ho = 0.5 * ring_outer_mm * 1.0e-3
    hp = 0.5 * px_mm * 1.0e-3

    ring_rects = (
        (cx - ho, cx + ho, cz + hv, cz + ho),
        (cx - ho, cx + ho, cz - ho, cz - hv),
        (cx - ho, cx - hv, cz - hv, cz + hv),
        (cx + hv, cx + ho, cz - hv, cz + hv),
        (cx - hp, cx + hp, cz - hp, cz + hp),
    )
    exp_x = sorted({v for r in ring_rects for v in (r[0], r[1])})
    exp_z = sorted({v for r in ring_rects for v in (r[2], r[3])})

    spec_conf = BlochFloquetUnitCellSpec(
        dx_m=dx,
        dz_m=dz,
        length_y_m=0.012,
        nx=2,
        ny=4,
        nz=2,
        sub_thickness_m=0.001524,
        sub_eps_r=er,
        sub_tan_delta=0.0,
        grounded_slab=True,
        patch_rects_xz=ring_rects,
        conformal_patch_grid=True,
        n_harmonics_x=0,
        n_harmonics_z=0,
        name="ms_ring_patch",
    )
    freqs = np.array([8.0e9, 10.0e9, 12.0e9], dtype=np.float64)
    res = solve_bloch_floquet_unit_cell(spec_conf, freqs, theta_deg=0.0, phi_deg=0.0)

    assert res["conformal_patch_grid"] is True
    assert res["n_inverted_tets"] == 0
    assert res["unmatched_periodic_entities"] == 0

    xs = np.asarray(res["grid_xs_m"], dtype=np.float64)
    zs = np.asarray(res["grid_zs_m"], dtype=np.float64)
    assert xs[0] == 0.0 and xs[-1] == dx
    assert zs[0] == 0.0 and zs[-1] == dz
    for bx in exp_x:
        assert float(np.min(np.abs(xs - bx))) <= 1.0e-9 * dx
    for bz in exp_z:
        assert float(np.min(np.abs(zs - bz))) <= 1.0e-9 * dz

    max_sv = max(float(np.max(np.linalg.svd(s, compute_uv=False))) for s in res["s_matrices"])
    assert max_sv <= 1.0 + 1.0e-12, f"Energy conservation violated: max_sv={max_sv}"

    # Verify opt-out restores uniform grid
    spec_uni = BlochFloquetUnitCellSpec(
        dx_m=dx,
        dz_m=dz,
        length_y_m=0.012,
        nx=4,
        ny=4,
        nz=4,
        sub_thickness_m=0.001524,
        sub_eps_r=er,
        grounded_slab=True,
        patch_rects_xz=ring_rects,
        conformal_patch_grid=False,
        n_harmonics_x=0,
        n_harmonics_z=0,
    )
    res_uni = solve_bloch_floquet_unit_cell(spec_uni, np.array([10.0e9]), theta_deg=0.0)
    assert res_uni["conformal_patch_grid"] is False
    assert np.allclose(res_uni["grid_xs_m"], np.linspace(0.0, dx, 5))


def test_v2160_version_mirrors_and_hygiene() -> None:
    assert __version__ == "2.16.0"
    assert rfauto_helm.__version__ == "2.16.0"
    assert _helm_core.core_version() == "2.16.0"

    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert re.search(r'^version\s*=\s*"2\.16\.0"', pyproject, re.M)
    assert re.search(r'^version\s*=\s*"2\.16\.0"', cargo, re.M)

    s1 = (_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert b"\r\n" not in s1
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()

    assert len(list((_ROOT / "python" / "rfauto_helm").glob("_helm_core*.pyd"))) == 0

    vdot_hits = 0
    for py_file in (_ROOT / "python" / "rfauto_helm").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "vdot")
                or (isinstance(node.func, ast.Name) and node.func.id == "vdot")
            ):
                vdot_hits += 1
    assert vdot_hits == 0


def test_v2160_combline_and_fdfd_z_mirror_symmetry_guard() -> None:
    """Combline posts preserve exact z-mirror symmetry; asymmetric eps_grid disables sym_perm_z."""
    from scipy.sparse.linalg import spsolve

    from rfauto_helm.fem.devices.combline_cavity import build_combline_cavity_filter
    from rfauto_helm.fem.fdfd_2p5d import _assemble_2p5d_system

    # 1. Combline cavity Z-mirror parity matches direct spsolve
    comb = build_combline_cavity_filter()
    base = comb.base
    assert base.sym_perm_z is not None
    perm = base.sym_perm_z
    m_diag = base.M.diagonal()
    assert float(np.max(np.abs(m_diag - m_diag[perm]))) == 0.0
    f_hz = 10.0e9
    A_f = comb.assemble(f_hz)
    x_dir = spsolve(A_f.tocsc(), base.B)
    s_dir = base.s_postprocess(f_hz, base.B.T @ x_dir)
    # Verify port reciprocity/symmetry S11 == S22
    assert abs(s_dir[0, 0] - s_dir[1, 1]) < 1.0e-12

    # 2. Asymmetric eps_grid automatically disables sym_perm_z (no silent wrong folding!)
    nz, nx, pml = 64, 8, 16
    eps_asym = np.ones((nz, nx), dtype=np.complex128)
    eps_asym[20:23, 3:5] = 9.8
    sys_asym = _assemble_2p5d_system(
        nz, nx, 0.02286, 0.110, pml, pml + 2, nz - pml - 3, eps_asym, symmetric_z=True
    )
    assert sys_asym.sym_perm_z is None

    # 3. Asymmetric port placement disables sym_perm_z even with symmetric eps_grid
    eps_sym = np.ones((nz, nx), dtype=np.complex128)
    sys_p_asym = _assemble_2p5d_system(
        nz, nx, 0.02286, 0.110, pml, pml + 2, nz - pml - 4, eps_sym, symmetric_z=True
    )
    assert sys_p_asym.sym_perm_z is None
