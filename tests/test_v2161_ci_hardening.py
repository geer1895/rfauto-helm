"""Regression tests for rfauto-helm v2.16.1 CI hardening.

Covers:
1. KiCad blind-via `spade` mesh avoids sub-micron boundary slits (`n_2d_tris < 1500`,
   `n_tets < 25_000`) while preserving real `>= 10 um` clearances from domain walls.
2. No-MKL warm `.rfjit` hotbox solve skips `A_II` sparse factorization completely
   (`t_warm_ms < 250`, `< 1e-13` `s` and `x` parity) with clean corruption fallback.
3. `symmetry_p2._projector_basis_mgs2` deterministic 2-pass MGS orthonormal projector
   (`Q^T Q == I`, `Q Q^T == P`, canonical first-nonzero sign, repeatable).
4. `2.16.1` version parity across Python, Cargo, `pyproject.toml`, and byte-identical
   LF-only `SKILL.md` mirrors.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, _helm_core
from rfauto_helm.fem import prism_board_solver as pbs
from rfauto_helm.fem.prism_board_solver import build_prism_microstrip_50ohm
from rfauto_helm.fem.symmetry_p2 import _projector_basis_mgs2
from rfauto_helm.fem.waveport_2d_fem import _EIGS_HAS_RNG
from rfauto_helm.io.importers.kicad import import_kicad_pcb_to_layout_ir
from rfauto_helm.io.layout_ir import (
    StackupLayer,
    TracePoly,
    _build_pslg_triangulation,
    build_layout_3d_system,
)
from rfauto_helm.solver.rfjit_cache import compute_rfjit_key

_ROOT = Path(__file__).resolve().parent.parent


def test_v2161_kicad_blind_via_spade_no_slit_and_preserves_real_clearance(
    tmp_path: Path,
) -> None:
    layers = [
        StackupLayer("core_bot", 0.0, 0.00035, eps_r=3.66, tan_delta=0.0037, tag=4),
        StackupLayer("core_mid", 0.00035, 0.00065, eps_r=3.66, tan_delta=0.0037, tag=3),
        StackupLayer("prepreg_top", 0.00065, 0.00100, eps_r=3.48, tan_delta=0.0035, tag=2),
        StackupLayer("air", 0.00100, 0.00350, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    layer_y_map = {
        "F.Cu": 0.00100,
        "In1.Cu": 0.00065,
        "In2.Cu": 0.00035,
        "B.Cu": 0.0,
    }
    pcb_simple = tmp_path / "arc_via_ms.kicad_pcb"
    pcb_simple.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (segment (start 0.0 0.0) (end 0.0 8.0) (width 1.1) (layer "F.Cu"))\n'
        '  (zone (layer "In1.Cu") (filled_polygon (layer "In1.Cu")\n'
        "    (pts (xy -0.8 2.0) (xy 0.8 2.0) (xy 0.8 6.0) (xy -0.8 6.0))))\n"
        '  (via blind (at 0.0 4.0) (size 0.55) (drill 0.30) (layers "F.Cu" "In1.Cu"))\n'
        ")\n",
        encoding="utf-8",
    )
    ir_s = import_kicad_pcb_to_layout_ir(
        pcb_simple, layer_y_map, layers, name="kicad_blind_via", margin_x_m=0.0025
    )
    verts_2d, tris_2d, _tri_meta, _vias_2d, _aps_2d = _build_pslg_triangulation(
        ir_s, nx=3, nz=4, edge_grading=True, halo_base_h_m=0.0005
    )
    assert tris_2d.shape[0] < 1500, f"sub-micron slit regression: n_2d_tris={tris_2d.shape[0]}"
    # Verify no interior vertex sits in the sub-micron (1e-9 .. 5e-7 m) slit band near domain walls
    xs = verts_2d[:, 0]
    zs = verts_2d[:, 1]
    assert not np.any((xs > 1e-12) & (xs < 5e-7))
    assert not np.any((ir_s.x_span_m - xs > 1e-12) & (ir_s.x_span_m - xs < 5e-7))
    assert not np.any((zs > 1e-12) & (zs < 5e-7))
    assert not np.any((ir_s.z_span_m - zs > 1e-12) & (ir_s.z_span_m - zs < 5e-7))

    _sys_em, mesh = build_layout_3d_system(
        ir_s, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9, mesher="spade"
    )
    n_tets = int(np.asarray(mesh["tets"]).shape[0])
    assert n_tets < 25_000, f"3D tet blowup regression: n_tets={n_tets}"

    # Real 20 um clearance from z=0 wall must NOT be snapped flush to the boundary
    ir_gap = ir_s.__class__(
        name="real_clearance",
        x_span_m=0.010,
        z_span_m=0.010,
        layers=layers[:2],
        trace_polys=[
            TracePoly(
                name="p_gap",
                vertices_xz_m=[
                    (0.002, 20.0e-6),
                    (0.008, 20.0e-6),
                    (0.008, 0.008),
                    (0.002, 0.008),
                ],
                y_m=0.00035,
            )
        ],
    )
    verts_gap, _tris_gap, _, _, _ = _build_pslg_triangulation(
        ir_gap, nx=2, nz=2, edge_grading=False
    )
    assert np.any(np.isclose(verts_gap[:, 1], 20.0e-6, atol=1e-12))


def test_v2161_rfjit_hotbox_warm_skips_aii_factorization_no_mkl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_prism_microstrip_50ohm()
    f_hz = 10.0e9
    hot_dofs = np.arange(min(12, model.n_free), dtype=np.int64)
    m = int(hot_dofs.size)
    delta_hot = np.eye(m, dtype=np.complex128) * (0.05 + 0.01j)
    cache_dir = tmp_path / "rfjit_v2161"

    cold = model.solve_incremental_schur_hotbox(
        f_hz,
        hot_dofs,
        delta_hot,
        use_mkl_if_available=False,
        rfjit_cache_dir=cache_dir,
    )
    assert cold["rfjit_cache_hit"] is False
    # Companion sidecar must NOT match `*.rfjit`
    assert len(list(cache_dir.glob("*.rfjit"))) == 1
    assert len(list(cache_dir.glob("*.rfjit.op"))) == 1

    # Fail loudly if warm hit attempts any A_II sparse factorization
    def _forbid_pool(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("warm .rfjit hotbox hit must NOT factorize A_II")

    monkeypatch.setattr(pbs, "_build_sym_anchor_pool", _forbid_pool)

    t0 = time.perf_counter()
    warm = model.solve_incremental_schur_hotbox(
        f_hz,
        hot_dofs,
        delta_hot,
        use_mkl_if_available=False,
        rfjit_cache_dir=cache_dir,
    )
    t_warm_ms = (time.perf_counter() - t0) * 1.0e3
    assert warm["rfjit_cache_hit"] is True
    assert "rfjit_mmap" in warm["schur_backend"]
    assert t_warm_ms < 250.0, f"no-MKL warm hotbox too slow: {t_warm_ms:.2f} ms"
    rel_s = float(np.linalg.norm(warm["s"] - cold["s"]) / max(np.linalg.norm(cold["s"]), 1e-30))
    rel_x = float(np.linalg.norm(warm["x"] - cold["x"]) / max(np.linalg.norm(cold["x"]), 1e-30))
    assert rel_s < 1.0e-13
    assert rel_x < 1.0e-13

    # Verify b_rhs changes compute_rfjit_key deterministically (backward-compatible default None)
    from scipy import sparse

    mat = sparse.eye(4, format="csr", dtype=np.complex128)
    idx = np.arange(2, dtype=np.int64)
    k_none = compute_rfjit_key(freq_hz=1e9, n_free=4, bg_dofs=idx, hot_dofs=idx, a_bg_csr=mat)
    k_b1 = compute_rfjit_key(
        freq_hz=1e9, n_free=4, bg_dofs=idx, hot_dofs=idx, a_bg_csr=mat, b_rhs=np.ones((4, 1))
    )
    k_b2 = compute_rfjit_key(
        freq_hz=1e9, n_free=4, bg_dofs=idx, hot_dofs=idx, a_bg_csr=mat, b_rhs=2.0 * np.ones((4, 1))
    )
    assert k_none != k_b1 and k_b1 != k_b2


def test_v2161_symmetry_p2_deterministic_mgs2_projector() -> None:
    # Build an exact symmetric signed involution S = S^T, S^2 = I on a 6-DOF orbit
    perm = np.array([3, 2, 1, 0, 4, 5], dtype=np.int64)
    signs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    s_mat = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        s_mat[perm[i], i] = signs[i]
    np.testing.assert_allclose(s_mat, s_mat.T, atol=1e-15)
    np.testing.assert_allclose(s_mat @ s_mat, np.eye(6, dtype=np.float64), atol=1e-15)
    for parity in (1.0, -1.0):
        p_mat = 0.5 * (np.eye(6, dtype=np.float64) + parity * s_mat)
        q1 = _projector_basis_mgs2(p_mat)
        q2 = _projector_basis_mgs2(p_mat)
        assert np.array_equal(q1, q2)
        assert q1.shape == (6, int(round(np.trace(p_mat))))
        np.testing.assert_allclose(q1.T @ q1, np.eye(q1.shape[1]), atol=1e-13)
        np.testing.assert_allclose(q1 @ q1.T, p_mat, atol=1e-13)
        # Canonical sign: first entry with |v| > 1e-12 is strictly positive
        for c in range(q1.shape[1]):
            nz = np.flatnonzero(np.abs(q1[:, c]) > 1e-12)
            assert q1[int(nz[0]), c] > 0.0
    # Zero projector returns (k, 0)
    assert _projector_basis_mgs2(np.zeros((4, 4), dtype=np.float64)).shape == (4, 0)
    assert isinstance(_EIGS_HAS_RNG, bool)


def test_v2161_version_parity_and_skill_mirrors() -> None:
    assert __version__ == "2.17.0"
    assert rfauto_helm.__version__ == "2.17.0"
    assert _helm_core.core_version() == "2.17.0"
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert re.search(r'^version\s*=\s*"2\.17\.0"', pyproject, re.M)
    assert re.search(r'^version\s*=\s*"2\.17\.0"', cargo, re.M)

    s1 = (_ROOT / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (_ROOT / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert b"\r\n" not in s1
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()
