"""Regression tests for v2.5.0: Ruiz equilibration, FE-BI Krylov recycling,
conformal hybrid p=1/p=2, layout_ir probe/air/farfield/dispersion/adjoint, and PHD X-params.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.cli import main as cli_main
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher
from rfauto_helm.fem.hybrid_p_fem import (
    build_hybrid_p1_p2_subsystem,
    select_layout_p2_upgrade_tets,
)
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    _compute_lumped_port_sheets,
    build_layout_3d_system,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.radiation.huygens_ntff_3d import rotate_y_up_to_z_up
from rfauto_helm.solver.equilibration import (
    csr_dynamic_range_ratio,
    symmetric_ruiz_equilibrate,
)
from rfauto_helm.solver.piecewise_hb import (
    build_single_tone_grid,
    extract_phd_x_parameters,
    run_hb_case,
    solve_piecewise_hb,
)
from rfauto_helm.solver.sweep_engine import (
    run_frequency_sweep,
    run_unified_frequency_sweep,
)


def _make_open_layout_microstrip(*, air_top_m: float = 0.004, enc: str = "abc") -> LayoutDesignIR:
    """Compact 2-port waveport microstrip layout IR for fast 3D tests."""
    h_sub = 0.0005
    layers = [
        StackupLayer(name="sub", y_bot_m=0.0, y_top_m=h_sub, eps_r=3.5, tan_delta=0.002, tag=2),
    ]
    if air_top_m > 0.0:
        layers.append(
            StackupLayer(
                name="air",
                y_bot_m=h_sub,
                y_top_m=h_sub + air_top_m,
                eps_r=1.0,
                tan_delta=0.0,
                tag=1,
            )
        )
    x_span = 0.008
    z_span = 0.010
    w_tr = 0.0011
    return LayoutDesignIR(
        name="v250_ms",
        x_span_m=x_span,
        z_span_m=z_span,
        layers=layers,
        traces=[
            TraceRect(
                name="line",
                x_min_m=0.5 * (x_span - w_tr),
                x_max_m=0.5 * (x_span + w_tr),
                z_min_m=0.0,
                z_max_m=z_span,
                y_m=h_sub,
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.5 * x_span, 0.0),
                ref_gnd_xz_m=(0.5 * x_span, 0.0),
                y_m=h_sub,
                z0_ohm=50.0,
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.5 * x_span, z_span),
                ref_gnd_xz_m=(0.5 * x_span, z_span),
                y_m=h_sub,
                z0_ohm=50.0,
            ),
        ],
        enclosure_kind=enc,
    )


def _make_open_layout_probe_patch() -> LayoutDesignIR:
    """Compact 1-port interior probe-fed patch layout IR for farfield/probe tests."""
    h_sub = 0.001
    x_span = 0.024
    z_span = 0.024
    return LayoutDesignIR(
        name="v250_probe_patch",
        x_span_m=x_span,
        z_span_m=z_span,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=h_sub, eps_r=2.2, tan_delta=0.001, tag=2),
            StackupLayer(name="air", y_bot_m=h_sub, y_top_m=h_sub + 0.006, eps_r=1.0, tag=1),
        ],
        traces=[
            TraceRect(
                name="patch",
                x_min_m=0.005,
                x_max_m=0.019,
                z_min_m=0.006,
                z_max_m=0.018,
                y_m=h_sub,
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="PATCH",
                ref_gnd_net="GND",
                signal_xz_m=(0.012, 0.009),
                ref_gnd_xz_m=(0.012, 0.009),
                y_m=h_sub,
                z0_ohm=50.0,
                width_m=0.0024,
                orientation_deg=90.0,
            )
        ],
        enclosure_kind="abc",
    )


# ---------------------------------------------------------------------------
# 1. Improvement 1: Multi-step symmetric Ruiz equilibration & sticky FP64
# ---------------------------------------------------------------------------


def test_v250_symmetric_ruiz_equilibration_and_sticky_fp64() -> None:
    assert __version__ == "2.11.0"
    rng = np.random.default_rng(2501)
    n = 40
    # Build block-diagonal ill-conditioned complex-symmetric sparse matrix spanning > 1e12
    # (mirrors real FEM where weak static/low-freq blocks coexist with stiff bulk blocks)
    n1 = n // 2
    n2 = n - n1
    M1 = sparse.random(n1, n1, density=0.25, random_state=rng, format="csr")
    M1 = 0.5 * (M1 + M1.T) + sparse.diags(np.linspace(1.0, 2.0, n1), format="csr")
    M2 = sparse.random(n2, n2, density=0.25, random_state=rng, format="csr")
    M2 = 0.5 * (M2 + M2.T) + sparse.diags(np.linspace(1.0, 2.0, n2), format="csr")
    M1_c = M1.astype(np.complex128) + 1j * 0.05 * M1.astype(np.complex128)
    M2_c = M2.astype(np.complex128) + 1j * 0.05 * M2.astype(np.complex128)
    A = sparse.block_diag([1.0e-6 * M1_c, 1.0e6 * M2_c], format="csr")

    A_eq, d_scale, dyn_ratio = symmetric_ruiz_equilibrate(A, n_iters=4)
    assert dyn_ratio > 1.0e11
    assert math.isclose(dyn_ratio, csr_dynamic_range_ratio(A), rel_tol=1e-12)
    # Exact complex symmetry preserved
    sym_err = np.linalg.norm((A_eq - A_eq.T).toarray()) / np.linalg.norm(A_eq.toarray())
    assert sym_err < 1.0e-15
    # Matches exact D A D
    D_mat = sparse.diags(d_scale, format="csr")
    dad = (D_mat @ A @ D_mat).toarray()
    assert np.linalg.norm(A_eq.toarray() - dad) / np.linalg.norm(dad) < 1.0e-13
    # Dynamic range compressed strongly
    assert csr_dynamic_range_ratio(A_eq) < 100.0

    # Empty row safety
    A_emp = A.tolil()
    A_emp[5, :] = 0.0
    A_emp[:, 5] = 0.0
    A_emp_eq, d_emp, dyn_emp = symmetric_ruiz_equilibrate(A_emp.tocsr(), n_iters=4)
    assert np.all(np.isfinite(d_emp)) and np.all(np.isfinite(A_emp_eq.data))
    assert dyn_emp > 1.0e11

    # Sweep engine: auto precision on dyn_ratio > 1e11 silently promotes to complex128
    # with ZERO RuntimeWarning and n_fp64_promotions >= 1
    freqs = np.linspace(1.0e9, 1.2e9, 3)
    B = np.zeros((n, 1), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 0] = 1.0

    def asm(f: float) -> sparse.csr_matrix:
        scale = 1.0 + 0.02 * (f / 1.0e9 - 1.0)
        return (A * scale).tocsr()

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec, acc = run_frequency_sweep(
            freqs,
            asm,
            B,
            config=SolverConfig(anchor_precision="auto", backend="faer_sparse"),
        )
    # Zero warnings about complex64 promotion
    c64_warns = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "complex64" in str(w.message)
    ]
    assert len(c64_warns) == 0
    assert acc.max_rel_residual < 1.0e-11
    # Verify exact parity vs direct numpy solve
    for fi, fh in enumerate(freqs):
        x_ref = np.linalg.solve(asm(float(fh)).toarray(), B)
        s_ref = B.T @ x_ref
        rel_err = float(
            np.linalg.norm(rec.s_params.s_matrix[fi] - s_ref) / max(np.linalg.norm(s_ref), 1.0)
        )
        assert rel_err < 1.0e-12
    assert "n_fp64_promotions" in acc.to_dict()

    # Force complex64 pre-promotion path directly on small problem by mocking resolve_runtime_plan
    from dataclasses import replace as _replace
    from unittest.mock import patch

    from rfauto_helm.hardware import resolve_runtime_plan

    base_plan = resolve_runtime_plan(
        SolverConfig(anchor_precision="auto", backend="faer_sparse"),
        n_dof=n,
        n_subspaces=1,
    )
    fake_plan = _replace(base_plan, backend_name="faer_sparse", anchor_precision="complex64")
    with (
        patch("rfauto_helm.solver.sweep_engine.resolve_runtime_plan", return_value=fake_plan),
        warnings.catch_warnings(record=True) as caught2,
    ):
        warnings.simplefilter("always")
        rec2, acc2 = run_frequency_sweep(
            freqs,
            asm,
            B,
            config=SolverConfig(anchor_precision="auto", backend="faer_sparse"),
        )
    c64_warns2 = [
        w
        for w in caught2
        if issubclass(w.category, RuntimeWarning) and "complex64" in str(w.message)
    ]
    assert len(c64_warns2) == 0
    assert acc2.n_fp64_promotions >= 1
    assert acc2.max_rel_residual < 1.0e-11
    rel_err2 = float(
        np.linalg.norm(rec2.s_params.s_matrix - rec.s_params.s_matrix)
        / max(np.linalg.norm(rec.s_params.s_matrix), 1.0)
    )
    assert rel_err2 < 1.0e-12


# ---------------------------------------------------------------------------
# 2. Improvement 2: 3D Woodbury FE-BI cross-frequency Krylov recycling
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v250_febi_woodbury_krylov_recycling_parity() -> None:
    spec = RectPatchAntennaSpec(
        enclosure_kind="febi",
        n_patch_x=2,
        n_patch_y=2,
    )
    sys_em, _mesh = build_rf_system_from_spec(spec, mode_freq_hz=3.5e9)
    assert sys_em.has_febi

    freqs = np.linspace(3.40e9, 3.60e9, 5, dtype=np.float64)
    rec, acc = run_unified_frequency_sweep(
        "febi",
        freqs,
        sys_em,
        config=SolverConfig(outer_tol=1.0e-10),
    )
    assert acc.max_rel_residual < 1.0e-9
    s_rec = rec.s_params.s_matrix
    assert s_rec.shape == (5, 1, 1)

    # Compare endpoint and midband against fresh unrecycled solve_febi_at_freq
    for fi in (0, 2, 4):
        _, s_ref, info_ref = sys_em.solve_febi_at_freq(
            float(freqs[fi]), tol=1.0e-10, maxiter=80
        )
        assert info_ref["max_rel_res"] < 1.0e-9
        err = float(np.max(np.abs(s_rec[fi] - s_ref)))
        assert err < 1.0e-9, f"FE-BI recycle parity mismatch at fi={fi}: {err:.3e}"

    # Verify MGS2 orthogonality property (zero .vdot)
    rng = np.random.default_rng(2502)
    q_vecs: list[np.ndarray] = []
    for _ in range(8):
        v = rng.standard_normal(25) + 1j * rng.standard_normal(25)
        for _p in range(2):
            for q in q_vecs:
                v = v - complex(np.sum(np.conj(q) * v)) * q
        q_vecs.append(v / np.linalg.norm(v))
    Q = np.column_stack(q_vecs)
    assert np.linalg.norm(Q.conj().T @ Q - np.eye(8)) < 1.0e-13


# ---------------------------------------------------------------------------
# 3. Improvement 3: Conformal hybrid p=1 / p=2 (--hybrid-hp)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v250_hybrid_hp_layout_ir_dof_reduction_and_cli(tmp_path: Path) -> None:
    ir = _make_open_layout_microstrip(air_top_m=0.006, enc="abc")
    sys_full, mesh_full = build_layout_3d_system(
        ir, nx=4, nz=6, ny_per_layer=1, mode_freq_hz=5.0e9, hybrid_hp=False
    )
    sys_hyb, mesh_hyb = build_layout_3d_system(
        ir, nx=4, nz=6, ny_per_layer=1, mode_freq_hz=5.0e9, hybrid_hp=True
    )
    stats = mesh_hyb["hybrid_hp_stats"]
    assert stats["enabled"] is True
    assert stats["n_full_dofs"] == sys_full.n_free_dofs
    assert stats["n_hybrid_dofs"] == sys_hyb.n_free_dofs
    assert stats["n_hybrid_dofs"] < stats["n_full_dofs"]
    assert stats["dof_reduction_pct"] > 0.0
    assert stats["n_order1_kept"] > 0 and stats["n_order2_kept"] > 0

    # Direct selector sanity check
    upg = select_layout_p2_upgrade_tets(mesh_full, ir.layers)
    assert 0 < upg.size < mesh_full["tets"].shape[0]
    hyb_sub = build_hybrid_p1_p2_subsystem(sys_full, upg, keep_port_p2=True)
    assert hyb_sub.system.n_free_dofs == sys_hyb.n_free_dofs

    # S-parameter agreement check
    freqs = np.linspace(4.0e9, 6.0e9, 3)
    rec_full, _ = run_frequency_sweep(
        freqs,
        sys_full.assemble,
        sys_full.B,
        semi_affine_components=sys_full.semi_affine_components,
        coeff_fn=sys_full.coeff_fn,
        s_postprocess_fn=sys_full.s_postprocess,
    )
    rec_hyb, _ = run_frequency_sweep(
        freqs,
        sys_hyb.assemble,
        sys_hyb.B,
        semi_affine_components=sys_hyb.semi_affine_components,
        coeff_fn=sys_hyb.coeff_fn,
        s_postprocess_fn=sys_hyb.s_postprocess,
    )
    max_ds = float(np.max(np.abs(rec_hyb.s_params.s_matrix - rec_full.s_params.s_matrix)))
    assert max_ds < 0.05, f"Hybrid p=1/p=2 diverged from full p=2: max |dS|={max_ds:.4f}"

    # CLI solve-geom --hybrid-hp wiring
    ir_path = tmp_path / "ms_ir.json"
    ir_path.write_text(ir.to_json(), encoding="utf-8")
    out_s2p = tmp_path / "ms_hyb.s2p"
    rc = cli_main(
        [
            "solve-geom",
            "--archetype",
            "layout_ir",
            "--spec",
            str(ir_path),
            "--f-start",
            "4e9",
            "--f-stop",
            "6e9",
            "--n-freqs",
            "3",
            "--hybrid-hp",
            "--out",
            str(out_s2p),
            "--json",
        ]
    )
    assert rc == 0
    assert out_s2p.exists()


# ---------------------------------------------------------------------------
# 4. Improvement 4: Probe port, air cushion, Huygens +y->+z, disp/Huray, adjoint
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v250_layout_ir_probe_air_farfield_dispersion_huray_and_adjoint() -> None:
    # 4a. Probe port explicit width_m & orientation_deg=90 (+ JSON round-trip)
    ir_probe = _make_open_layout_probe_patch()
    ir_rt = LayoutDesignIR.from_json(ir_probe.to_json())
    assert ir_rt.ports[0].orientation_deg == 90.0
    sheets = _compute_lumped_port_sheets(ir_rt)
    assert len(sheets) == 1
    sh = sheets[0]
    assert sh["wall"] == "interior"
    assert math.isclose(sh["width_m"], 0.0024, rel_tol=1e-9)
    # 90 deg => oriented along x (z constant)
    assert math.isclose(sh["p0"][1], sh["p1"][1], abs_tol=1e-12)
    assert math.isclose(abs(sh["p1"][0] - sh["p0"][0]), 0.0024, rel_tol=1e-9)

    # 4b. Non-destructive auto_air_cushion on open abc layout with NO air layer
    ir_no_air = _make_open_layout_microstrip(air_top_m=0.0, enc="abc")
    assert len(ir_no_air.layers) == 1
    _sys_ac, mesh_ac = build_layout_3d_system(
        ir_no_air, nx=4, nz=4, mode_freq_hz=5.0e9, auto_air_cushion=True
    )
    # Caller IR must NOT be mutated
    assert len(ir_no_air.layers) == 1
    y_max_mesh = float(np.max(mesh_ac["vertices"][:, 1]))
    assert y_max_mesh - 0.0005 >= 0.002 - 1e-9

    # 4c. Closed Huygens box + right-handed +y -> +z rotation
    assert "huygens_tris" in mesh_ac
    assert mesh_ac["huygens_up_axis"] == "y"
    assert mesh_ac["huygens_tris"].shape[0] > 0
    pos = np.array([[0.0, 1.0, 2.0]], dtype=np.float64)
    nrm = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    e_t = np.array([[1.0 + 0j, 0.0 + 0j, 0.0 + 0j]])
    h_t = np.array([[0.0 + 0j, 0.0 + 0j, 1.0 + 0j]])
    rp, rn, re_, rh = rotate_y_up_to_z_up(pos, nrm, e_t, h_t)
    assert np.allclose(rn, [[0.0, 0.0, 1.0]])
    assert np.allclose(rp, [[0.0, -2.0, 1.0]])
    # det = +1 preserves cross product
    assert np.allclose(np.cross(rn, re_), np.array([[0.0, 1.0, 0.0]]))
    assert np.allclose(np.cross(rn, rh), np.array([[1.0, 0.0, 0.0]]))

    # 4d. Plugin far-field + dispersion_kind + huray_radius_m + hybrid_hp
    ir_disp = _make_open_layout_microstrip(air_top_m=0.003, enc="abc")
    ir_disp.layers[0].dispersion_kind = "djordjevic_sarkar"
    ir_disp.layers[0].dispersion_f_ref_hz = 5.0e9
    rec_ff = rfauto_helm_solver.solve(
        {
            "layout_ir": ir_disp,
            "freqs_hz": np.linspace(4.5e9, 5.5e9, 3),
            "nx": 4,
            "nz": 4,
            "huray_radius_m": 1.2e-6,
            "hybrid_hp": True,
            "compute_farfield": True,
        }
    )
    assert rec_ff.convergence["hybrid_hp"]["enabled"] is True
    assert "farfield" in rec_ff.artifacts
    assert math.isfinite(float(rec_ff.convergence["farfield"]["max_directivity_dbi"]))

    # 4e. Real 3D layout_ir adjoint via plugin.py verified against central FD
    ir_adj = _make_open_layout_microstrip(air_top_m=0.003, enc="abc")
    f_adj = np.array([5.0e9], dtype=np.float64)
    rec_adj = rfauto_helm_solver.solve(
        {
            "layout_ir": ir_adj,
            "freqs_hz": f_adj,
            "nx": 4,
            "nz": 4,
            "copper_thickness_um": 0.0,
            "compute_adjoint": True,
        }
    )
    adj_meta = rec_adj.convergence["adjoint"]
    assert adj_meta["supported"] is True
    assert adj_meta["mode"] == "harmonic_ale_exact_p2_adjoint"
    ds_adj = rec_adj.artifacts["adjoint_dS_dp"]["interior_z_shift"][0]

    # Independent central FD check using exact same morpher & copper thickness
    from rfauto_helm.fem.harmonic_ale import ParametricMorphSession

    sys_m, mesh_m = build_layout_3d_system(
        ir_adj, copper_thickness_um=0.0, nx=4, nz=4, mode_freq_hz=5.0e9
    )
    verts = sys_m.vertices
    rigid = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh_m, [10, 11, 12, 14, 16])
    z_mid = 0.5 * (float(np.min(verts[:, 2])) + float(np.max(verts[:, 2])))
    z_span = max(float(np.max(verts[:, 2]) - np.min(verts[:, 2])), 1e-6)
    driven = (np.abs(verts[:, 2] - z_mid) <= 0.12 * z_span) & (~rigid)
    morpher = HarmonicALEMorpher(verts, sys_m.tets, rigid_mask=rigid, min_det_ratio=0.25)
    morpher.add_mode("interior_z_shift", driven, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    h_fd = 1.0e-6
    with ParametricMorphSession(sys_m, morpher, backend="faer_sparse") as sess:
        sp_p = sess.evaluate(
            f_adj, {"interior_z_shift": h_fd}, compute_gradients=False
        ).s_matrix[0]
        sp_m = sess.evaluate(
            f_adj, {"interior_z_shift": -h_fd}, compute_gradients=False
        ).s_matrix[0]
    ds_fd = (sp_p - sp_m) / (2.0 * h_fd)
    rel_fd_err = float(np.linalg.norm(ds_adj - ds_fd) / max(np.linalg.norm(ds_fd), 1e-12))
    assert rel_fd_err < 1.0e-5, f"3D layout_ir adjoint vs FD error too large: {rel_fd_err:.3e}"


# ---------------------------------------------------------------------------
# 5. Improvement 5: PHD / X-parameters extraction & CLI --xparam-out
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v250_phd_x_parameters_fd_and_small_signal_and_cli(tmp_path: Path) -> None:
    f0 = 3.5e9
    n_h = 3
    z0 = 50.0
    freqs, ph = build_single_tone_grid(f0, n_h)
    n_k = int(freqs.size)
    y_em = np.zeros((n_k, 2, 2), dtype=np.complex128)
    for k in range(n_k):
        y_em[k, 0, 0] = 1.0 / z0
        y_em[k, 1, 1] = 1.0 / z0
    i_src = np.zeros((n_k, 2), dtype=np.complex128)
    i_src[0, 0] = -0.3 / z0
    i_src[0, 1] = 3.0 / z0
    pin_w = 10.0 ** ((6.0 - 30.0) / 10.0)
    a1_amp = math.sqrt(pin_w)
    i_src[1, 0] = (2.0 / math.sqrt(z0)) * a1_amp * np.exp(1j * 0.45)

    hb_res = solve_piecewise_hb(freqs, ph, y_em, i_src, device_kind="angelov_hemt", tol_rel=1e-12)
    assert hb_res.converged
    xp = extract_phd_x_parameters(hb_res, z0_ohm=z0)
    assert xp.x_fb.shape == (2, n_k)
    assert xp.x_s.shape == (2, n_k, 2, n_k)
    assert xp.x_t.shape == (2, n_k, 2, n_k)
    d_xp = xp.to_dict()
    json.dumps(d_xp, allow_nan=False)

    # 5a. Central finite-difference perturbation validation across both ports and harmonics
    eps_a = 1.0e-6
    for q, m, da in (
        (0, 1, eps_a * (1.0 + 0.5j)),
        (1, 1, eps_a * (-0.7 + 0.9j)),
        (1, 2, eps_a * (0.4 - 0.6j)),
    ):
        i_p = i_src.copy()
        i_m = i_src.copy()
        i_p[m, q] += (2.0 / math.sqrt(z0)) * da
        i_m[m, q] -= (2.0 / math.sqrt(z0)) * da
        r_p = solve_piecewise_hb(freqs, ph, y_em, i_p, device_kind="angelov_hemt", tol_rel=1e-13)
        r_m = solve_piecewise_hb(freqs, ph, y_em, i_m, device_kind="angelov_hemt", tol_rel=1e-13)
        assert r_p.converged and r_m.converged
        inv2sz = 1.0 / (2.0 * math.sqrt(z0))
        da_act = ((r_p.v_ext.T + z0 * r_p.i_nl.T) - (r_m.v_ext.T + z0 * r_m.i_nl.T)) * inv2sz
        db_act = ((r_p.v_ext.T - z0 * r_p.i_nl.T) - (r_m.v_ext.T - z0 * r_m.i_nl.T)) * inv2sz
        db_pred = np.zeros_like(db_act)
        P = xp.phase_ref
        for p in range(2):
            for k in range(n_k):
                acc_v = 0.0 + 0.0j
                for qq in range(2):
                    for mm in range(n_k):
                        acc_v += (
                            xp.x_s[p, k, qq, mm] * (P ** (k - mm)) * da_act[qq, mm]
                            + xp.x_t[p, k, qq, mm] * (P ** (k + mm)) * np.conj(da_act[qq, mm])
                        )
                db_pred[p, k] = acc_v
        rel_err = float(np.linalg.norm(db_act - db_pred) / max(np.linalg.norm(db_act), 1e-12))
        assert rel_err < 1.0e-7, f"PHD X-param FD check failed for ({q},{m}): err={rel_err:.3e}"

    # 5b. Small-signal limit: X_T -> 0 relative to X_S
    i_ss = i_src.copy()
    i_ss[1, 0] = (2.0 / math.sqrt(z0)) * math.sqrt(10.0 ** ((-40.0 - 30.0) / 10.0))
    r_ss = solve_piecewise_hb(freqs, ph, y_em, i_ss, device_kind="angelov_hemt", tol_rel=1e-12)
    xp_ss = extract_phd_x_parameters(r_ss, z0_ohm=z0)
    assert np.linalg.norm(xp_ss.x_t[:, 1, :, 1]) < 1.0e-4 * np.linalg.norm(xp_ss.x_s[:, 1, :, 1])

    # 5c. Phase invariance (use H=9 to eliminate DFT aliasing on strongly driven +6 dBm HEMT)
    f_pi, ph_pi = build_single_tone_grid(f0, 9)
    nk_pi = int(f_pi.size)
    y_pi = np.zeros((nk_pi, 2, 2), dtype=np.complex128)
    for k in range(nk_pi):
        y_pi[k, 0, 0] = 1.0 / z0
        y_pi[k, 1, 1] = 1.0 / z0
    i_pi = np.zeros((nk_pi, 2), dtype=np.complex128)
    i_pi[0, 0] = -0.3 / z0
    i_pi[0, 1] = 3.0 / z0
    i_pi[1, 0] = (2.0 / math.sqrt(z0)) * a1_amp * np.exp(1j * 0.45)
    i_pi_rot = i_pi.copy()
    i_pi_rot[1, 0] *= np.exp(1j * 1.1)
    r_p1 = solve_piecewise_hb(f_pi, ph_pi, y_pi, i_pi, device_kind="angelov_hemt", tol_rel=1e-12)
    r_p2 = solve_piecewise_hb(
        f_pi, ph_pi, y_pi, i_pi_rot, device_kind="angelov_hemt", tol_rel=1e-12
    )
    xp_p1 = extract_phd_x_parameters(r_p1, z0_ohm=z0, max_harmonic=3)
    xp_p2 = extract_phd_x_parameters(r_p2, z0_ohm=z0, max_harmonic=3)
    assert np.max(np.abs(xp_p2.x_fb - xp_p1.x_fb)) < 1.0e-9
    assert np.max(np.abs(xp_p2.x_s - xp_p1.x_s)) < 1.0e-6
    assert np.max(np.abs(xp_p2.x_t - xp_p1.x_t)) < 1.0e-6

    # 5d. CLI solve-hb --xparam-out check
    xp_json = tmp_path / "hemt_xparam.json"
    rc = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--pin-dbm",
            "6.0",
            "--xparam-out",
            str(xp_json),
            "--json",
        ]
    )
    assert rc == 0
    assert xp_json.exists()
    loaded = json.loads(xp_json.read_text(encoding="utf-8"))
    assert loaded["model_kind"] == "phd_x_parameters"
    assert loaded["n_ports"] == 2
    assert run_hb_case("hemt_pa_match", pin_dbm=6.0)["converged"] is True
