"""Regression tests for v2.4.0 3D N-port/RLC/backdrill, 2.5D RSS/Debye/MAC & multi-device HB."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.operators.dispersive import DebyeModel, DjordjevicSarkarModel
from rfauto_helm.fem.prism_board_solver import (
    PrismLayerSpec,
    build_prism_diff_microstrip_100ohm,
)
from rfauto_helm.fem.rf_mesher import _generate_graded_box_fast
from rfauto_helm.fem.waveport_2d_fem import track_modes_by_mac
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    LumpedElement,
    StackupLayer,
    TracePoly,
    TraceRect,
    ViaCyl,
    build_layout_3d_system,
    extrude_layout_ir_to_3d_tagged_mesh,
)
from rfauto_helm.solver.piecewise_hb import (
    DEFAULT_ANGELOV_HEMT_PARAMS,
    DEFAULT_SHOCKLEY_DIODE_PARAMS,
    build_single_tone_grid,
    compute_hb_conversion_matrix,
    export_ndf_stability_json,
    solve_multi_device_hb,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _solve_3d(sys_em: object, freqs: np.ndarray) -> np.ndarray:
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,  # type: ignore[attr-defined]
        sys_em.B,  # type: ignore[attr-defined]
        port_z=sys_em.port_z_refs,  # type: ignore[attr-defined]
        semi_affine_components=sys_em.semi_affine_components,  # type: ignore[attr-defined]
        coeff_fn=sys_em.coeff_fn,  # type: ignore[attr-defined]
        s_postprocess_fn=sys_em.s_postprocess,  # type: ignore[attr-defined]
        s_error_scale_fn=sys_em.s_error_scale,  # type: ignore[attr-defined]
    )
    return np.asarray(rec.s_params.s_matrix, dtype=np.complex128)


@pytest.mark.parametrize(
    ("kind", "val_si", "ref_fn"),
    [
        ("R", 100.0, lambda f, v: (v - 50.0) / (v + 50.0) + 0.0j),
        (
            "L",
            2.0e-9,
            lambda f, v: (1j * 2.0 * math.pi * f * v - 50.0)
            / (1j * 2.0 * math.pi * f * v + 50.0),
        ),
        (
            "C",
            0.5e-12,
            lambda f, v: (1.0 / (1j * 2.0 * math.pi * f * v) - 50.0)
            / (1.0 / (1j * 2.0 * math.pi * f * v) + 50.0),
        ),
    ],
)
def test_lumped_rlc_exact_tem_reflection_parity(kind: str, val_si: float, ref_fn: object) -> None:
    # 50-Ohm parallel-plate TEM section terminated by lumped RLC at z = L
    # Z0 = eta0 * h / w = 50 Ohm -> w = eta0 * h / 50
    eta0 = 376.730313668
    h_m = 0.5e-3
    w_m = eta0 * h_m / 50.0
    len_m = 4.0e-3
    xs = np.linspace(0.0, w_m, 3)
    ys = np.linspace(0.0, h_m, 2)
    zs = np.linspace(0.0, len_m, 5)
    verts, tets = _generate_graded_box_fast(xs, ys, zs, mirror_symmetric=True)
    tet_tags = np.ones(tets.shape[0], dtype=np.int64)
    tol = 1e-9
    tris_l: list[list[int]] = []
    tags_l: list[int] = []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 1]) <= tol) or np.all(np.abs(pt[:, 1] - h_m) <= tol):
                tris_l.append(tri)
                tags_l.append(10)
            elif np.all(np.abs(pt[:, 0]) <= tol) or np.all(np.abs(pt[:, 0] - w_m) <= tol):
                tris_l.append(tri)
                tags_l.append(16)
            elif np.all(np.abs(pt[:, 2]) <= tol):
                tris_l.append(tri)
                tags_l.append(11)
            elif np.all(np.abs(pt[:, 2] - len_m) <= tol):
                tris_l.append(tri)
                tags_l.append(20)
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_l, dtype=np.int64),
        "tri_tags": np.asarray(tags_l, dtype=np.int64),
        "volume_names": {1: "air"},
        "surface_names": {10: "pec", 16: "pmc", 11: "port1", 20: "rlc_load"},
    }
    rlc_bc = BoundarySpec(
        kind="lumped_rlc",
        r_ohm=val_si if kind == "R" else None,
        l_h=val_si if kind == "L" else None,
        c_f=val_si if kind == "C" else None,
        lumped_width_m=w_m,
        lumped_height_m=h_m,
        port_axis_dir=(0.0, 1.0, 0.0),
    )
    bcs = {
        10: BoundarySpec(kind="pec"),
        16: BoundarySpec(kind="pmc"),
        11: BoundarySpec(
            kind="lumped_port", port_index=0, z_ref_ohm=50.0,
            lumped_width_m=w_m, lumped_height_m=h_m, port_axis_dir=(0.0, 1.0, 0.0),
        ),
        20: rlc_bc,
    }
    freqs = np.linspace(2.0e9, 10.0e9, 5)
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh, {1: MaterialSpec(eps_r=1.0)}, bcs, name=f"rlc_{kind}", mode_freq_hz=6.0e9
    )
    S = _solve_3d(sys_em, freqs)[:, 0, 0]
    for f, s11 in zip(freqs, S, strict=True):
        beta = 2.0 * math.pi * float(f) / 299_792_458.0
        g_ref = ref_fn(float(f), val_si) * np.exp(-2j * beta * len_m)  # type: ignore[operator]
        err = abs(s11 - g_ref)
        assert err < 1e-5, f"{kind} @ {f/1e9:.1f}GHz err={err:.2e}"
        assert abs(s11) <= 1.0 + 1e-8


def test_edge_lumped_port_pmc_walls_and_duplicate_trace_poly_dedupe() -> None:
    # Lossless 3-port layout with duplicate TracePoly matching TraceRect:
    # verifies (1) fast CDT without halo explosion, (2) PMC on port walls preserves power > 95%.
    h_m, w_m = 0.508e-3, 1.113e-3
    tr_rect = TraceRect("main", 5.4435e-3, 6.5565e-3, 0.0, 18.0e-3, y_m=h_m)
    dup_poly = TracePoly(
        "main_dup",
        [(5.4435e-3, 0.0), (6.5565e-3, 0.0), (6.5565e-3, 18.0e-3), (5.4435e-3, 18.0e-3)],
        y_m=h_m,
    )
    ir = LayoutDesignIR(
        name="ms3_pmc_check",
        x_span_m=12.0e-3,
        z_span_m=18.0e-3,
        layers=[
            StackupLayer("sub", 0.0, h_m, eps_r=3.66, tan_delta=0.0, tag=2),
            StackupLayer("air", h_m, h_m + 4.5e-3, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[tr_rect],
        trace_polys=[dup_poly],
        ports=[
            AutoPortSpec(1, "P1", "S", "G", (6.0e-3, 0.0), (6.0e-3, 0.0), h_m, 50.0, width_m=w_m),
            AutoPortSpec(
                2, "P2", "S", "G", (6.0e-3, 18.0e-3), (6.0e-3, 18.0e-3), h_m, 50.0, width_m=w_m
            ),
            AutoPortSpec(
                3, "P3", "S", "G", (12.0e-3, 9.0e-3), (12.0e-3, 9.0e-3), h_m, 50.0, width_m=w_m
            ),
        ],
        enclosure_kind="abc",
    )
    sys_em, mesh = build_layout_3d_system(
        ir, copper_thickness_um=0.0, nx=4, nz=6, mode_freq_hz=2.5e9
    )
    tri_tags_arr = np.asarray(mesh["tri_tags"])
    assert int(np.sum(tri_tags_arr == 16)) > 0  # Local PMC collar around port
    assert int(np.sum(tri_tags_arr == 14)) > 0  # ABC remains on rest of outer boundary
    S = _solve_3d(sys_em, np.array([2.5e9]))[0]
    pwr = float(np.sum(np.abs(S[:, 0]) ** 2))
    assert pwr > 0.95, f"Expected lossless port power conservation > 0.95, got {pwr:.4f}"
    assert float(np.linalg.norm(S - S.T)) < 1e-9


def test_layout_ir_3d_nport_wilkinson_and_backdrill() -> None:
    # 1) Compact 3-port Wilkinson with 100-Ohm isolation resistor (fast passive + reciprocal check)
    h_m = 0.508e-3
    ir_w = LayoutDesignIR(
        name="wilk_test",
        x_span_m=40.0e-3,
        z_span_m=30.0e-3,
        layers=[
            StackupLayer("sub", 0.0, h_m, eps_r=3.66, tan_delta=0.0037, tag=2),
            StackupLayer("air", h_m, h_m + 4.5e-3, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[
            TraceRect("in", 0.0, 10.0e-3, 14.44e-3, 15.56e-3, h_m),
            TraceRect("junc", 10.0e-3, 10.6e-3, 10.4e-3, 19.6e-3, h_m),
            TraceRect("arm1", 10.0e-3, 28.1e-3, 19.0e-3, 19.6e-3, h_m),
            TraceRect("arm2", 10.0e-3, 28.1e-3, 10.4e-3, 11.0e-3, h_m),
            TraceRect("out1", 28.1e-3, 40.0e-3, 18.74e-3, 19.86e-3, h_m),
            TraceRect("out2", 28.1e-3, 40.0e-3, 10.14e-3, 11.26e-3, h_m),
        ],
        lumped_elements=[
            LumpedElement(
                "R_iso", "R", 100.0, (28.1e-3, 11.0e-3), (28.1e-3, 19.0e-3), h_m, width_m=0.6e-3
            )
        ],
        ports=[
            AutoPortSpec(
                1, "P1", "S", "G", (0.0, 15.0e-3), (0.0, 15.0e-3), h_m, 50.0, width_m=1.11e-3
            ),
            AutoPortSpec(
                2,
                "P2",
                "S",
                "G",
                (40.0e-3, 19.3e-3),
                (40.0e-3, 19.3e-3),
                h_m,
                50.0,
                width_m=1.11e-3,
            ),
            AutoPortSpec(
                3,
                "P3",
                "S",
                "G",
                (40.0e-3, 10.7e-3),
                (40.0e-3, 10.7e-3),
                h_m,
                50.0,
                width_m=1.11e-3,
            ),
        ],
        enclosure_kind="abc",
    )
    sys_w, _ = build_layout_3d_system(ir_w, copper_thickness_um=0.0, nx=5, nz=5, mode_freq_hz=2.5e9)
    Sw = _solve_3d(sys_w, np.array([2.2e9, 2.5e9]))
    for k in range(Sw.shape[0]):
        assert float(np.linalg.svd(Sw[k], compute_uv=False).max()) <= 1.0 + 1e-6
        assert float(np.linalg.norm(Sw[k] - Sw[k].T)) < 1e-9
    assert abs(20.0 * math.log10(max(abs(Sw[0, 1, 0]), 1e-12)) - (-3.5)) < 1.5
    assert abs(20.0 * math.log10(max(abs(Sw[0, 2, 0]), 1e-12)) - (-3.5)) < 1.5

    # 2) Via backdrill removes 3.5mm stub notch and tags air cavity 99
    def _via_case(bd: bool) -> tuple[np.ndarray, bool]:
        ir_v = LayoutDesignIR(
            name="via_bd" if bd else "via_stub",
            x_span_m=12.0e-3,
            z_span_m=16.0e-3,
            layers=[
                StackupLayer("sub_low", 0.0, 0.508e-3, eps_r=3.66, tan_delta=0.002, tag=2),
                StackupLayer("sub_cap", 0.508e-3, 4.008e-3, eps_r=3.66, tan_delta=0.002, tag=3),
                StackupLayer("air", 4.008e-3, 7.508e-3, eps_r=1.0, tan_delta=0.0, tag=1),
            ],
            traces=[TraceRect("t_main", 5.445e-3, 6.555e-3, 0.0, 16.0e-3, y_m=0.508e-3)],
            vias=[
                ViaCyl(
                    name="v_stub", x_m=6.0e-3, z_m=8.0e-3,
                    y_bot_m=0.508e-3, y_top_m=4.008e-3, radius_m=0.25e-3, n_sides=12,
                    backdrill_y_bot_m=(0.608e-3 if bd else None),
                    backdrill_y_top_m=(4.008e-3 if bd else None),
                    backdrill_radius_m=(0.45e-3 if bd else None),
                )
            ],
            ports=[
                AutoPortSpec(1, "P1", "S", "G", (6.0e-3, 0.0), (6.0e-3, 0.0), 0.508e-3, 50.0),
                AutoPortSpec(
                    2, "P2", "S", "G", (6.0e-3, 16.0e-3), (6.0e-3, 16.0e-3), 0.508e-3, 50.0
                ),
            ],
            enclosure_kind="abc",
        )
        mesh_v = extrude_layout_ir_to_3d_tagged_mesh(ir_v, copper_thickness_um=0.0, nx=5, nz=6)
        has_99 = bool(np.any(np.asarray(mesh_v["tet_tags"]) == 99))
        sys_v, _ = build_layout_3d_system(
            ir_v, copper_thickness_um=0.0, nx=5, nz=6, mode_freq_hz=11.0e9
        )
        return _solve_3d(sys_v, np.array([10.5e9])), has_99

    s_stub, tag_stub = _via_case(False)
    s_bd, tag_bd = _via_case(True)
    assert not tag_stub and tag_bd
    s21_stub_db = 20.0 * math.log10(max(abs(s_stub[0, 1, 0]), 1e-12))
    s21_bd_db = 20.0 * math.log10(max(abs(s_bd[0, 1, 0]), 1e-12))
    assert s21_stub_db < -6.0 and s21_bd_db > -1.5


def test_prism_debye_dispersion_c32_auto_and_mac_hungarian() -> None:
    d_mod = DebyeModel(eps_inf=3.2, delta_eps=0.5, tau_s=1.0e-11)
    ds_mod = DjordjevicSarkarModel(eps_r_ref=3.66, tan_d_ref=0.0037, f_ref_hz=5.0e9)
    l1 = PrismLayerSpec(z_bot_m=0.0, z_top_m=0.5e-3, eps_r=3.7, dispersive=d_mod)
    l2 = PrismLayerSpec(z_bot_m=0.0, z_top_m=0.5e-3, eps_r=3.66, dispersive=ds_mod)
    assert isinstance(l1.dispersive, DebyeModel) and isinstance(
        l2.dispersive, DjordjevicSarkarModel
    )

    # Verify auto c32_gmres_ir parity vs c64_direct on >= 20k DOF board case
    model = build_prism_diff_microstrip_100ohm()
    freqs = np.array([5.0e9, 10.0e9])
    res_auto = model.sweep_affine_krylov(freqs, precision="auto", max_anchors=2, min_anchors=2)
    res_c64 = model.sweep_affine_krylov(freqs, precision="c64_direct", max_anchors=2, min_anchors=2)
    diff = float(np.max(np.abs(res_auto.s_matrices - res_c64.s_matrices)))
    assert diff < 1e-5, f"auto c32_gmres_ir vs c64_direct diff={diff:.2e}"

    # Verify optimal Hungarian mode tracking unscrambles swapped modes
    from types import SimpleNamespace

    from scipy import sparse

    asm = SimpleNamespace(
        M_tt=sparse.eye(2, format="csr", dtype=np.complex128), free_v=np.array([0, 1])
    )
    e0 = np.array([1.0, 0.0], dtype=np.complex128)
    e1 = np.array([0.0, 1.0], dtype=np.complex128)
    ref = [
        (SimpleNamespace(mode_index=0, e_t_full=e0, e_z_full=e0), np.array([0, 1])),
        (SimpleNamespace(mode_index=1, e_t_full=e1, e_z_full=e1), np.array([0, 1])),
    ]
    swapped = [
        (
            SimpleNamespace(mode_index=10, e_t_full=-e1.copy(), e_z_full=-e1.copy()),
            np.array([0, 1]),
        ),
        (
            SimpleNamespace(mode_index=11, e_t_full=1j * e0.copy(), e_z_full=1j * e0.copy()),
            np.array([0, 1]),
        ),
    ]
    tracked = track_modes_by_mac(asm, ref, swapped)
    assert tracked[0][0].mode_index == 11 and tracked[1][0].mode_index == 10


def test_multi_device_hb_overdrive_conversion_matrix_and_ndf(tmp_path: Path) -> None:
    f0 = 2.0e9
    freqs, ph = build_single_tone_grid(f0, 5)
    k_f = len(freqs)
    y_em = np.zeros((k_f, 4, 4), dtype=np.complex128)
    i_src = np.zeros((k_f, 4), dtype=np.complex128)
    r_g, r_l = 50.0, 50.0
    v_gg, v_dd = -0.35, 3.0
    v_amp = 1.2
    for k in range(k_f):
        y_em[k, 0, 0] = y_em[k, 2, 2] = 1.0 / r_g
        y_em[k, 1, 1] = y_em[k, 3, 3] = 1.0 / (2.0 if k == 0 else r_l)
    i_src[0, 0] = i_src[0, 2] = v_gg / r_g
    i_src[0, 1] = i_src[0, 3] = v_dd / 2.0
    i_src[1, 0] = v_amp / r_g
    i_src[1, 2] = -v_amp / r_g

    hemt_p = dict(DEFAULT_ANGELOV_HEMT_PARAMS)
    devs = [
        {"device_kind": "angelov_hemt", "params": hemt_p, "node_map": [0, 1]},
        {"device_kind": "angelov_hemt", "params": hemt_p, "node_map": [2, 3]},
    ]
    res = solve_multi_device_hb(freqs, ph, y_em, i_src, devs, tol_rel=1e-11, max_newton_iters=80)
    assert res["converged"] is True
    assert float(res["rel_residual"]) < 1e-10
    vd1, vd2 = res["v_ext"][:, 1], res["v_ext"][:, 3]
    # Odd harmonics anti-phase; even harmonics in-phase
    assert float(np.max(np.abs(vd1[1::2] + vd2[1::2]))) < 1e-10
    assert float(np.max(np.abs(vd1[0::2] - vd2[0::2]))) < 1e-10

    # Passive diode conversion matrix & Platzker NDF export matching rfauto-contract schema
    d_p = dict(DEFAULT_SHOCKLEY_DIODE_PARAMS)
    y_d = np.full((len(freqs), 1, 1), 1.0 / 50.0, dtype=np.complex128)
    s_d = np.zeros((len(freqs), 1), dtype=np.complex128)
    s_d[1, 0] = 0.2 / 50.0
    res_d = solve_multi_device_hb(
        freqs, ph, y_d, s_d, [{"device_kind": "shockley_diode", "params": d_p, "node_map": [0]}],
        tol_rel=1e-11,
    )
    assert res_d["converged"] is True
    f_ss = np.array([0.1e9, 0.25e9, 0.5e9])
    n_sb = 2 * 5 + 1
    y_ss = np.full((len(f_ss), n_sb, 1, 1), 1.0 / 50.0, dtype=np.complex128)
    cm = compute_hb_conversion_matrix(
        f0, 5, np.asarray(res_d["x_vec"], dtype=np.float64), f_ss, y_ss,
        device_kind="shockley_diode", device_params=d_p, n_ext_ports=1,
    )
    ndf = np.asarray(cm["ndf"], dtype=np.complex128)
    assert ndf.shape == f_ss.shape
    assert np.all(np.isfinite(ndf))
    ndf_p = export_ndf_stability_json(f_ss, ndf, tmp_path / "ndf.json")
    loaded = json.loads(ndf_p.read_text(encoding="utf-8"))
    assert list(loaded.keys()) == ["freqs_hz", "ndf"]
    assert len(loaded["freqs_hz"]) == len(loaded["ndf"]) == 3
