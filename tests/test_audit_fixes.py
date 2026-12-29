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
