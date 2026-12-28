"""Comprehensive regression tests for rfauto-helm v2.14.0 (HELM-01..HELM-08)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__, cli
from rfauto_helm.config import SolverConfig, SweepAccounting
from rfauto_helm.fem.error_estimator import run_adaptive_max_delta_s_3d
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    PortDispersionSpec,
    PortModeReport,
    build_general_3d_fem_from_tagged_mesh,
    retune_lumped_loads,
)
from rfauto_helm.fem.rf_mesher import (
    audit_tagged_mesh,
    mesh_multilayer_microstrip,
    mesh_rect_waveguide_iris,
    write_tagged_gmsh_msh,
)
from rfauto_helm.fem.waveport_2d_fem import (
    _build_port_2d_assembly,
    _classify_conductor_islands,
    _should_flip_phase_loss_safe,
    _solve_port_at_freq,
    compute_port_modal_impedance,
)
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    build_layout_3d_system,
    extrude_layout_ir_to_3d_tagged_mesh,
)
from rfauto_helm.io.neutral_contract import (
    export_touchstone,
    read_touchstone,
    write_touchstone,
)
from rfauto_helm.solver.memory_estimator import MemoryEstimate, estimate_peak_memory
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.rfjit_cache import RfJitSchurCache
from rfauto_helm.solver.sweep_engine import _merge_subspace_batch
from rfauto_helm.spi import SParamData


def test_helm08_touchstone_wrapping_db_and_rfjit_tmp(tmp_path: Path) -> None:
    freqs = np.array([1.0e9, 2.0e9], dtype=np.float64)
    for n_p in (3, 4, 5):
        s_mat = np.zeros((2, n_p, n_p), dtype=np.complex128)
        for fi in range(2):
            for r in range(n_p):
                for c in range(n_p):
                    s_mat[fi, r, c] = (0.05 + 0.01 * fi) * np.exp(1j * (0.2 * r - 0.15 * c))
        sp = SParamData(freqs_hz=freqs, s_matrix=s_mat, port_z=np.full(n_p, 50.0), source="test")
        out_p = write_touchstone(
            tmp_path / f"net.v1.test.s{n_p}p",
            sp,
            fmt="DB",
            port_names=[f"P{k + 1}" for k in range(n_p)],
            z0_notes=["nominal 50 ohm"],
        )
        assert export_touchstone is write_touchstone
        txt = out_p.read_text(encoding="utf-8")
        assert "! Port[1] = P1" in txt
        assert "! Z0 note: nominal 50 ohm" in txt
        assert "# GHz S DB R 50" in txt
        data_lines = [
            ln for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith(("!", "#"))
        ]
        # N=3 -> 2*3=6 lines, N=4 -> 2*4=8 lines, N=5 -> 2*5*2=20 lines
        expected_lines = 2 * n_p * math.ceil(n_p / 4)
        assert len(data_lines) == expected_lines
        rt = read_touchstone(out_p)
        np.testing.assert_allclose(rt.s_matrix, s_mat, rtol=1e-11, atol=1e-11)

    # Verify RfJitSchurCache uses safe `.rfjit.json.tmp` sibling naming (no double `.rfjit`)
    cache = RfJitSchurCache(tmp_path / "rfjit")
    arr = np.eye(4, dtype=np.complex128)
    key = "a" * 64
    meta = cache.save(key, arr, freq_hz=5.0e9)
    assert meta["shape"] == [4, 4]
    assert not list((tmp_path / "rfjit").glob("*.rfjit.rfjit.*"))
    loaded = cache.load(key, expected_shape=(4, 4))
    assert loaded is not None
    np.testing.assert_allclose(np.asarray(loaded[0]), arr)


def test_helm03_06_port_dispersion_cache_z_pi_z_pv_and_polarity_lock() -> None:
    ds = PortDispersionSpec(
        kind="quasi_tem",
        sample_freqs_hz=(1.0e9, 3.0e9, 5.0e9),
        sample_ee_re=(2.8, 2.85, 2.9),
        sample_ee_im=(0.0, -0.005, -0.01),
        z0_sample_ohm=(49.0, 50.0, 51.0),
    )
    v1 = ds.eval_eps_eff(2.0e9)
    assert ds._pchip_re is not None and ds._pchip_im is not None
    p_obj = ds._pchip_re
    v2 = ds.eval_eps_eff(4.0e9)
    assert ds._pchip_re is p_obj  # cached interpolator reused
    assert 2.8 < v1.real < v2.real < 2.9
    assert ds.eval_z0_ohm(3.0e9) == pytest.approx(50.0)

    # Lossy 45-degree phase guard
    assert not _should_flip_phase_loss_safe(complex(0.1, 1.0))
    assert _should_flip_phase_loss_safe(complex(-0.2, 1.0))
    assert _should_flip_phase_loss_safe(complex(-1.0, 0.2))

    # Microstrip port Z_pi vs Z_pv agreement (< 10%) via variational Ampere-Dunavant + GL-64
    er, h_m, w_m, length_m = 3.66, 0.508e-3, 1.113e-3, 12.0e-3
    ir = LayoutDesignIR(
        name="ms_z_check",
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
    sys_em, _ = build_layout_3d_system(
        ir, copper_thickness_um=0.0, mode_freq_hz=3.5e9, port_freq_range_hz=(1.0e9, 6.0e9)
    )
    assert len(sys_em.port_mode_reports) == 2
    rep0 = sys_em.port_mode_reports[0]
    assert isinstance(rep0, PortModeReport)
    assert rep0.z_pi_ohm is not None and rep0.z_pv_ohm is not None and rep0.z_vi_ohm is not None
    assert 40.0 <= rep0.z_pi_ohm.real <= 56.0
    assert 40.0 <= rep0.z_pv_ohm.real <= 56.0
    assert rep0.z0_discrepancy_pct is not None and rep0.z0_discrepancy_pct < 10.0

    # Verify integration_line polarity lock on extruded mesh port
    mesh = extrude_layout_ir_to_3d_tagged_mesh(ir, copper_thickness_um=0.0)
    verts, tris, tri_tags = mesh["vertices"], mesh["tris"], mesh["tri_tags"]
    pec_v = np.zeros(len(verts), dtype=bool)
    pec_e: set[tuple[int, int]] = set()
    for tg in (10, 13, 15):
        for r in tris[tri_tags == tg]:
            pec_v[list(r)] = True
            for a, b in ((r[0], r[1]), (r[1], r[2]), (r[2], r[0])):
                pec_e.add((int(min(a, b)), int(max(a, b))))
    p_tris = tris[tri_tags == 11]
    tri_eps = np.array(
        [er if verts[r, 1].mean() < h_m else 1.0 for r in p_tris], dtype=np.complex128
    )
    asm = _build_port_2d_assembly(
        verts,
        p_tris,
        tri_eps_r=tri_eps,
        pec_vertex_mask_global=pec_v,
        pec_edge_set_global=pec_e,
        outer_rim_bc="abc",
    )
    modes_up, _ = _solve_port_at_freq(
        asm,
        3.5e9,
        integration_line=((6.0e-3, 0.0, 0.0), (6.0e-3, h_m, 0.0)),
    )
    assert modes_up[0][0].polarity_source == "integration_line"
    assert modes_up[0][0].v_integration_line is not None
    assert modes_up[0][0].v_integration_line.real > 0.0
    # Reversed line must flip mode polarity cleanly
    modes_dn, _ = _solve_port_at_freq(
        asm,
        3.5e9,
        integration_line=((6.0e-3, h_m, 0.0), (6.0e-3, 0.0, 0.0)),
    )
    assert modes_dn[0][0].polarity_source == "integration_line"
    assert modes_dn[0][0].v_integration_line is not None
    assert modes_dn[0][0].v_integration_line.real > 0.0
    assert float(np.real(np.sum(modes_up[0][0].e_t_full * np.conj(modes_dn[0][0].e_t_full)))) < 0.0

    # Verify 3+ island classification helper merges outer-rim ground islands
    gnd_c, sigs_c = _classify_conductor_islands(asm, [{0, 1}, {2, 3}, {15, 16}])
    assert len(gnd_c) >= 2 and len(sigs_c) >= 1
    zinfo_m = compute_port_modal_impedance(asm, modes_up[0][0])
    assert zinfo_m.z_pi_ohm is not None and zinfo_m.z_pv_ohm is not None


def test_helm04_3d_rlc_validation_series_admittance_and_retune() -> None:
    # Strict validation checks
    with pytest.raises(ValueError, match="kind='pec'"):
        BoundarySpec(kind="lumped_rlc", r_ohm=0.0)
    with pytest.raises(ValueError):
        BoundarySpec(kind="lumped_rlc", r_ohm=-50.0)
    with pytest.raises(ValueError):
        BoundarySpec(kind="lumped_rlc", l_h=-1e-9)
    with pytest.raises(ValueError):
        BoundarySpec(kind="lumped_rlc", c_f=-1e-12)

    from rfauto_helm.fem.rf_geometry import MultilayerMicrostripSpec

    mesh, mats, bcs = mesh_multilayer_microstrip(
        MultilayerMicrostripSpec(nx_side=2, nx_trace=2, nz=3)
    )
    # Replace one port tag or add series RLC on an existing internal strip tag if present
    tris = mesh["tris"]
    tri_tags = mesh["tri_tags"]
    rlc_tag = 99
    # Pick 2 faces on port 2 as synthetic shunt strip? Better: reuse tag 11/12 on separate test
    extra_tris = tris[tri_tags == 12][:2].copy()
    mesh_rlc = dict(mesh)
    mesh_rlc["tris"] = np.vstack([tris, extra_tris])
    mesh_rlc["tri_tags"] = np.concatenate(
        [tri_tags, np.full(len(extra_tris), rlc_tag, dtype=np.int64)]
    )
    bcs_s = dict(bcs)
    bcs_s[rlc_tag] = BoundarySpec(
        kind="lumped_rlc",
        r_ohm=50.0,
        l_h=1.0e-9,
        c_f=1.0e-12,
        rlc_topology="series",
        port_axis_dir=(0.0, 1.0, 0.0),
    )
    sys_s = build_general_3d_fem_from_tagged_mesh(
        mesh_rlc, mats, bcs_s, name="series_rlc_test", mode_freq_hz=5.0e9
    )
    assert len(sys_s.rlc_series_groups) == 1
    a_s = sys_s.assemble(5.0e9)
    # Preserves complex symmetry A^T == A and 0 extra RHS columns
    sym_err = float(np.max(np.abs((a_s - a_s.T).data))) if a_s.nnz > 0 else 0.0
    assert sym_err < 1e-12
    assert sys_s.n_ports == 2

    # Custom admittance_fn
    bcs_y = dict(bcs)
    bcs_y[rlc_tag] = BoundarySpec(
        kind="lumped_rlc",
        admittance_fn=lambda f: complex(0.02, 2.0 * np.pi * f * 1.0e-12),
        port_axis_dir=(0.0, 1.0, 0.0),
    )
    sys_y = build_general_3d_fem_from_tagged_mesh(
        mesh_rlc, mats, bcs_y, name="adm_rlc_test", mode_freq_hz=5.0e9
    )
    assert len(sys_y.admittance_groups) == 1

    # retune_loads & retune_lumped_loads
    f_arr = np.linspace(1e9, 3e9, 5)
    s_3p = np.zeros((5, 3, 3), dtype=np.complex128)
    s_3p[:, 0, 1] = s_3p[:, 1, 0] = 0.7
    s_3p[:, 0, 2] = s_3p[:, 2, 0] = 0.5
    s_3p[:, 1, 2] = s_3p[:, 2, 1] = 0.2
    sp_ret = retune_lumped_loads(s_3p, f_arr, {2: {"kind": "r", "r_ohm": 50.0}}, z0_ports=50.0)
    assert sp_ret.s_matrix.shape == (5, 2, 2)
    np.testing.assert_allclose(sp_ret.s_matrix[:, 0, 1], 0.7, atol=1e-12)


def test_helm05_accounting_parallel_merge_and_new_fields() -> None:
    a1 = SweepAccounting(t_anchor_factor_s=0.4, t_iter_s=0.2, t_symmetry_fold_s=0.05)
    a2 = SweepAccounting(t_anchor_factor_s=0.4, t_iter_s=0.2, t_fallback_solve_s=0.05)
    dst = SweepAccounting(n_freqs=11)
    _merge_subspace_batch(dst, [a1, a2], wall_elapsed_s=0.65, is_parallel=True)
    assert dst.t_thread_cpu_s == pytest.approx(1.3, rel=1e-6)
    merged_sum = (
        dst.t_anchor_factor_s
        + dst.t_iter_s
        + dst.t_symmetry_fold_s
        + dst.t_fallback_solve_s
    )
    assert merged_sum == pytest.approx(0.65, rel=1e-3)
    d = dst.to_dict()
    for k in ("t_symmetry_fold_s", "t_fallback_solve_s", "t_thread_cpu_s", "t_unaccounted_s"):
        assert k in d


def test_helm01_adaptive_amr_caps_and_multi_freq() -> None:
    from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec

    mesh, mats, bcs = mesh_rect_waveguide_iris(RectWaveguideIrisSpec(nx=2, ny=1, nz=4))
    freqs = np.linspace(8.2e9, 12.4e9, 7)
    res = run_adaptive_max_delta_s_3d(
        mesh,
        mats,
        bcs,
        freqs,
        max_delta_s=1e-6,
        max_passes=3,
        max_dofs=1,  # triggers safety cap after pass 1
        adapt_freqs_hz=[8.5e9, 10.3e9, 12.0e9],
        config=SolverConfig(backend="faer_sparse"),
    )
    assert res.stopped_reason == "max_dofs_cap"
    assert res.n_passes == 1
    assert res.receipt.s_params.freqs_hz.size == 7  # final full-band sweep still ran!
    summ = res.to_summary_dict()
    assert summ["stopped_reason"] == "max_dofs_cap"


def test_helm02_memory_estimator_config_ooc_and_reduced_basis() -> None:
    mem = estimate_peak_memory(10_000, available_ram_mb=16_384.0)
    assert isinstance(mem, MemoryEstimate)
    assert mem.est_peak_total_mb > 0.0
    assert mem.risk_level in ("low", "moderate", "high", "critical")
    mem_crit = estimate_peak_memory(500_000, available_ram_mb=1024.0)
    assert mem_crit.risk_level == "critical"
    assert len(mem_crit.recommendations) >= 1

    cfg = SolverConfig(backend="mkl_pardiso_64_ooc", ooc_mode=2, ooc_max_core_mb=1024)
    assert cfg.backend == "mkl_pardiso_64_ooc"
    assert cfg.ooc_mode == 2

    # Purely real matrices skip allocating zero imaginary SoA buffers in SemiAffineReducedBasis
    k_real = sparse.eye(32, format="csr", dtype=np.float64) * 2.0
    m_real = sparse.eye(32, format="csr", dtype=np.float64)
    rb = SemiAffineReducedBasis([k_real, m_real], is_complex_symmetric=True, max_basis=16)
    assert rb._soa_fwd[0] is None and rb._soa_fwd[1] is None
    b = np.eye(32, 2, dtype=np.complex128)
    rb.add_snapshots(b)
    rb.compress_basis(2)
    assert rb._V_flat_cache is None and rb._qr_fwd._Q_flat_cache is None


def test_helm07_audit_mesh_cli_and_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert __version__ == "2.15.0"
    from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec

    mesh, mats, bcs = mesh_rect_waveguide_iris(RectWaveguideIrisSpec(nx=2, ny=1, nz=3))
    # Include a zero-triangle lumped_rlc tag to verify warning
    bcs_w = dict(bcs)
    bcs_w[777] = BoundarySpec(kind="lumped_rlc", r_ohm=50.0)
    rep = audit_tagged_mesh(mesh, mats, bcs_w, f_max_hz=12.4e9)
    assert "surfaces_by_tag" in rep
    assert "untagged_exterior_face_count" in rep
    assert rep["worst_dihedral_deg"] > 0.0
    assert rep["shortest_edge_midpoint_m"] is not None
    assert any("ZERO triangles" in w for w in rep["warnings"])
    v0 = next(iter(rep["volumes_by_tag"].values()))
    assert "volume_mm3" in v0 and "tet_count" in v0 and "bbox_thickness_mm" in v0

    msh_path = write_tagged_gmsh_msh(mesh, tmp_path / "wg.msh")
    ports_path = tmp_path / "ports.json"
    ports_path.write_text(
        json.dumps(
            {
                "materials": {"1": {"eps_r": 1.0}},
                "pec_tags": [10],
                "ports": [
                    {"id": 1, "surface_tag": 11, "mode": "waveport", "z0_mode": "z_pi"},
                    {"id": 2, "surface_tag": 12, "mode": "waveport", "z0_mode": "z_pi"},
                ],
                "lumped_rlc_tags": [
                    {"surface_tag": 777, "r_ohm": 50.0, "rlc_topology": "parallel"}
                ],
            }
        ),
        encoding="utf-8",
    )
    rc = cli.main(
        ["audit-mesh", str(msh_path), "--ports", str(ports_path), "--estimate-memory", "--json"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert "memory_estimate" in out
    assert any("ZERO triangles" in w for w in out["warnings"])
