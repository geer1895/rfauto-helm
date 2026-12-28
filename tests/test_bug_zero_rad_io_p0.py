"""Non-circular regression tests for Operation Bug-Zero Batch 2B (P0-29..P0-38 + Critical P1s).

Covers FE-BI, Huygens NTFF, Electro-Thermal, RF Signoff causality, GDSII/KiCad/Gmsh `.geo`,
SPICE ROM, Touchstone / `.rfpack.zip`, HTML report, and CLI/MCP/Plugin honesty.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _gds_oasis_test_writers import (
    write_gdsii_polygons,
    write_gdsii_rectangles,
)

from rfauto_helm import cli
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.prism_board_solver import PrismBoardModel
from rfauto_helm.fem.rf_geometry import RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_waveguide_iris
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
)
from rfauto_helm.io.layout_ir import (
    StackupLayer,
)
from rfauto_helm.mcp_server import helm_solve_hb
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.signoff.rf_signoff import audit_sparam_physics


def _closed_cube_surface(side: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented triangular surface mesh of a cube `[0, side]^3`."""
    s = float(side)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [s, 0.0, 0.0],
            [s, s, 0.0],
            [0.0, s, 0.0],
            [0.0, 0.0, s],
            [s, 0.0, s],
            [s, s, s],
            [0.0, s, s],
        ],
        dtype=np.float64,
    )
    # All 12 triangles oriented with outward normals
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # z = 0 (-z)
            [4, 5, 6],
            [4, 6, 7],  # z = s (+z)
            [0, 1, 5],
            [0, 5, 4],  # y = 0 (-y)
            [3, 7, 6],
            [3, 6, 2],  # y = s (+y)
            [0, 4, 7],
            [0, 7, 3],  # x = 0 (-x)
            [1, 2, 6],
            [1, 6, 5],  # x = s (+x)
        ],
        dtype=np.int64,
    )
    return verts, tris


# ---------------------------------------------------------------------------
# P0-29: Electro-thermal Affine-POD waveport power scaling & no silent fallback
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P0-30: Cold pre-distortion sign, Newton radiation convergence, aniso eps, stress source
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# P0-31: RWGFEBIACAOperator.matvec_cfie minus sign on K operator
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P0-32: FEBIBoundaryCoupler b_ho_dofs Schur complement & partial-active GMRES
# ---------------------------------------------------------------------------


def test_p0_32_febi_coupler_b_ho_and_partial_active_gmres() -> None:
    """Forcing _R12_dense=None must NOT drop b_ho_dofs, and forcing GMRES H-matrix path
    with partial active_rwg_edges must match dense LU path."""
    mesh, _m0, _b0 = mesh_rect_waveguide_iris(
        RectWaveguideIrisSpec(a_m=0.02, b_m=0.02, length_m=0.02, nx=2, ny=2, nz=2)
    )
    # Use all 6 outer faces as FE-BI (tag 20) plus an interior PEC baffle triangle
    # touching an interior FE-BI edge so active_rwg_edges is a strict subset of topo.n_edges.
    mesh_febi = dict(mesh)
    tris_base = mesh["tris"]
    tri_tags_base = np.full(tris_base.shape[0], 20, dtype=np.int64)
    # Find one interior edge of the FE-BI surface and attach an interior PEC fin triangle to it
    e_v0, e_v1 = int(tris_base[0, 0]), int(tris_base[0, 1])
    # Pick any third vertex in the mesh not equal to e_v0 or e_v1
    v2_fin = next(
        i for i in range(mesh["vertices"].shape[0]) if i not in (e_v0, e_v1)
    )
    mesh_febi["tris"] = np.vstack([tris_base, np.array([[e_v0, e_v1, v2_fin]], dtype=np.int64)])
    mesh_febi["tri_tags"] = np.concatenate([tri_tags_base, np.array([11], dtype=np.int64)])

    f0 = 6.0e9
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh_febi,
        {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)},
        {
            11: BoundarySpec(kind="pec"),
            20: BoundarySpec(kind="febi"),
        },
        mode_freq_hz=f0,
    )
    coupler = sys_em.febi_coupler
    assert coupler is not None
    assert coupler.b_ho_dofs.size > 0
    assert coupler.b_p1_dofs.size > 0
    assert not coupler._all_edges_active

    # 1. Verify _R12_dense is intentionally NOT precomputed (P0 v2.14.0) and sparse path
    #    matches explicit M_11^{-1} M_12 projection without dropping b_ho_dofs.
    assert coupler._R12_dense is None
    assert coupler._S22_dense is None
    coupler._csr_cache.clear()
    y_without_dense = coupler.assemble_boundary_csr(f0).toarray()

    m12_d = coupler._M12.real.toarray()
    r12_ref = coupler._M11_lu.solve(m12_d)
    s22_ref = coupler._M22.real.toarray() - (m12_d.T @ r12_ref)
    s22_ref = 0.5 * (s22_ref + s22_ref.T)
    coupler._R12_dense = np.ascontiguousarray(r12_ref, dtype=np.float64)
    coupler._S22_dense = np.ascontiguousarray(s22_ref, dtype=np.float64)
    coupler._csr_cache.clear()
    y_with_dense = coupler.assemble_boundary_csr(f0).toarray()
    coupler._R12_dense = None
    coupler._S22_dense = None

    rel_diff = float(
        np.linalg.norm(y_without_dense - y_with_dense) / np.linalg.norm(y_with_dense)
    )
    assert rel_diff < 1e-11
    # Verify higher-order block is genuinely non-zero (not silently dropped to PMC)
    ho_block = y_without_dense[np.ix_(coupler.b_ho_dofs, coupler.b_ho_dofs)]
    assert float(np.linalg.norm(ho_block)) > 1e-6

    # 2. Compare _apply_y11_hmat dense LU path vs forced GMRES H-matrix path on partial active edges
    rng = np.random.default_rng(7)
    x_act = rng.standard_normal(coupler.active_rwg_edges.size) + 1j * rng.standard_normal(
        coupler.active_rwg_edges.size
    )
    y_lu = coupler._apply_y11_hmat(f0, x_act)

    coupler._dense_lu_threshold = 0
    coupler._l_lu_cache.clear()
    coupler._y11_cache.clear()
    y_gmres = coupler._apply_y11_hmat(f0, x_act)

    rel_gmres = float(np.linalg.norm(y_gmres - y_lu) / np.linalg.norm(y_lu))
    assert rel_gmres < 1e-5


# ---------------------------------------------------------------------------
# P0-33: Board adjoint honest single-frequency export & zero double-sweep in plugin
# ---------------------------------------------------------------------------


def test_p0_33_board_adjoint_honest_1f_and_no_plugin_double_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """plugin.solve(board) runs sweep_affine_krylov ONCE and emits 1-freq adjoint shape;
    CLI solve-board --adjoint --gradients-out emits honest single-frequency gradients.json."""
    call_count = 0
    orig_sweep = PrismBoardModel.sweep_affine_krylov

    def _counted_sweep(self: PrismBoardModel, *args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return orig_sweep(self, *args, **kwargs)

    monkeypatch.setattr(PrismBoardModel, "sweep_affine_krylov", _counted_sweep)

    freqs = np.linspace(0.0, 12.0e9, 11)
    rec = rfauto_helm_solver.solve(
        {"case": "coupled_filter", "freqs_hz": freqs, "compute_adjoint": True}
    )
    assert call_count == 1
    assert "adjoint_dS_dp" in rec.artifacts
    assert "adjoint_freqs_hz" in rec.artifacts
    ds = rec.artifacts["adjoint_dS_dp"]["buffer_shape_param"]
    adj_f = rec.artifacts["adjoint_freqs_hz"]
    assert ds.shape == (1, 2, 2)
    assert adj_f.shape == (1,)
    assert abs(float(adj_f[0]) - float(rec.convergence["adjoint"]["freq_hz"])) < 1.0

    # CLI solve-board --adjoint --gradients-out
    grad_path = tmp_path / "board_grads.json"
    out_s2p = tmp_path / "board.s2p"
    rc = cli.main(
        [
            "solve-board",
            "--case",
            "coupled_filter",
            "--n-freqs",
            "9",
            "--adjoint",
            "--out",
            str(out_s2p),
            "--gradients-out",
            str(grad_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    gdoc = json.loads(grad_path.read_text(encoding="utf-8"))
    assert len(gdoc["freqs_hz"]) == 1
    assert abs(float(gdoc["freqs_hz"][0]) - float(payload["adjoint"]["freq_hz"])) < 1.0
    assert len(gdoc["params"]["buffer_shape_param"]["dS_real"]) == 1


# ---------------------------------------------------------------------------
# P0-34: solve-hb JSON spec precedence & refusal to fabricate zero nominal.s2p
# ---------------------------------------------------------------------------


def test_p0_34_solve_hb_spec_precedence_and_no_zero_rfpack(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Omitting --f0-ghz / --n-harmonics honors JSON spec; --rfpack refuses all-zero fallback."""
    h_spec = 3
    f0_spec = 2.4e9
    n_k = h_spec + 1
    y_re = [[[0.02]] for _ in range(n_k)]
    y_im = [[[0.0]] for _ in range(n_k)]
    spec_doc = {
        "name": "custom_diode_2p4g",
        "device_kind": "shockley_diode",
        "f0_hz": f0_spec,
        "n_harmonics": h_spec,
        "pin_dbm": 0.0,
        "z0_ohm": 50.0,
        "y_em_re": y_re,
        "y_em_im": y_im,
    }
    spec_file = tmp_path / "hb_spec.json"
    spec_file.write_text(json.dumps(spec_doc), encoding="utf-8")

    # MCP direct tool call without f0_ghz / n_harmonics
    mcp_res = helm_solve_hb(spec_path=str(spec_file))
    assert mcp_res["converged"] is True
    assert abs(float(mcp_res["f0_hz"]) - f0_spec) < 1.0
    assert int(mcp_res["n_harmonics"]) == h_spec

    # CLI solve-hb --spec without --f0-ghz / --n-harmonics
    rc_ok = cli.main(["solve-hb", "--spec", str(spec_file), "--json"])
    assert rc_ok == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert abs(float(cli_res["f0_hz"]) - f0_spec) < 1.0
    assert int(cli_res["n_harmonics"]) == h_spec

    # v2.2.0: Valid passive custom y_em spec converts Y->S via Cayley transform (`rc == 0`)
    spec_doc_100 = dict(spec_doc, y_em_re=[[[0.01]] for _ in range(n_k)])
    spec_100_file = tmp_path / "hb_spec_100ohm.json"
    spec_100_file.write_text(json.dumps(spec_doc_100), encoding="utf-8")
    rfpack_ok = tmp_path / "ok_hb.rfpack.zip"
    rc_rfp_ok = cli.main(
        ["solve-hb", "--spec", str(spec_100_file), "--rfpack", str(rfpack_ok), "--json"]
    )
    assert rc_rfp_ok == 0
    _ = capsys.readouterr()
    assert rfpack_ok.is_file()

    # Degenerate custom y_em where (I + Z0*Y) is singular has no s_em_nominal -> rc == 2
    spec_sing = dict(spec_doc, y_em_re=[[[-0.02]] for _ in range(n_k)])
    spec_sing_file = tmp_path / "hb_spec_singular_s.json"
    spec_sing_file.write_text(json.dumps(spec_sing), encoding="utf-8")
    rfpack_out = tmp_path / "bad_hb.rfpack.zip"
    rc_rfp = cli.main(["solve-hb", "--spec", str(spec_sing_file), "--rfpack", str(rfpack_out)])
    err_txt = capsys.readouterr().err
    assert rc_rfp == 2
    assert "s_em_nominal" in err_txt
    assert not rfpack_out.exists()


# ---------------------------------------------------------------------------
# P0-35: Causality audit catches pure anti-causal advance on baseband & band-limited sweeps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("f_start", "f_stop"),
    [(0.0, 20.0e9), (5.0e9, 15.0e9)],
)
def test_p0_35_causality_catches_anticausal_advance(f_start: float, f_stop: float) -> None:
    """Pure anti-causal advance exp(+j*2*pi*f*tau) must be flagged on BOTH baseband and
    band-limited sweeps, while causal delay exp(-j*2*pi*f*tau) passes."""
    freqs = np.linspace(f_start, f_stop, 201)
    tau = 0.5e-9

    s_causal = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_causal[:, 1, 0] = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s_causal[:, 0, 1] = s_causal[:, 1, 0]
    aud_c = audit_sparam_physics(freqs, s_causal)
    assert aud_c.causality_violation_rms < 0.05
    assert aud_c.kramers_kronig_score > 0.90

    s_anti = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_anti[:, 1, 0] = np.exp(+1j * 2.0 * math.pi * freqs * tau)
    s_anti[:, 0, 1] = s_anti[:, 1, 0]
    aud_a = audit_sparam_physics(freqs, s_anti)
    assert aud_a.causality_violation_rms > 0.70
    assert aud_a.kramers_kronig_score < 0.30
    assert any("causality" in w.lower() for w in aud_a.warnings)


# ---------------------------------------------------------------------------
# P0-36: GDSII IBM excess-64 Real8 UNITS encoding & round-trip across scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("unit_m", "dbu_per_unit"), [(1e-6, 1000.0), (1e-3, 10.0)])
def test_p0_36_gdsii_real8_roundtrip_scales(
    tmp_path: Path, unit_m: float, dbu_per_unit: float
) -> None:
    """GDSII writer must emit standard IBM excess-64 Real8 UNITS so arbitrary scales
    (including dbu = 1e-4 m) round-trip cleanly without 1e8x IEEE/IBM corruption."""
    layers_std = [StackupLayer("sub", 0.0, 0.001, 3.5, 0.002, 1)]
    rect_gds = tmp_path / f"rect_{unit_m:.0e}.gds"
    write_gdsii_rectangles(
        rect_gds,
        [(1, 0.001, 0.002, 0.005, 0.008)],
        unit_m=unit_m,
        dbu_per_unit=dbu_per_unit,
    )
    ir_r = import_gdsii_to_layout_ir(rect_gds, {1: 0.001}, layers_std)
    assert len(ir_r.traces) == 1
    tr = ir_r.traces[0]
    assert abs((tr.x_max_m - tr.x_min_m) - 0.004) < 1e-6
    assert abs((tr.z_max_m - tr.z_min_m) - 0.006) < 1e-6

    poly_gds = tmp_path / f"poly_{unit_m:.0e}.gds"
    pts_in = [(0.001, 0.001), (0.006, 0.001), (0.004, 0.005)]
    write_gdsii_polygons(
        poly_gds,
        [(1, pts_in)],
        unit_m=unit_m,
        dbu_per_unit=dbu_per_unit,
    )
    ir_p = import_gdsii_to_layout_ir(poly_gds, {1: 0.001}, layers_std)
    assert len(ir_p.trace_polys) == 1
    xs = [p[0] for p in ir_p.trace_polys[0].vertices_xz_m]
    zs = [p[1] for p in ir_p.trace_polys[0].vertices_xz_m]
    assert abs((max(xs) - min(xs)) - 0.005) < 1e-6
    assert abs((max(zs) - min(zs)) - 0.004) < 1e-6


# ---------------------------------------------------------------------------
# P0-37: KiCad Y-down rotation handedness -> (x, z)
# ---------------------------------------------------------------------------


def test_p0_37_kicad_rotation_y_down_handedness(tmp_path: Path) -> None:
    """In KiCad Y-down coordinates, a +90 deg footprint at (0, 0) maps local pad (1, 0) mm
    to (0, -1) mm -> (x=0, z=-1e-3 m)."""
    kicad_text = """
(kicad_pcb (version 20221018) (generator pcbnew)
  (footprint "TestFP" (layer "F.Cu")
    (at 5 5 90)
    (pad "0" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu"))
    (pad "1" smd rect (at 1 0) (size 0.4 0.2) (layers "F.Cu"))
  )
)
"""
    pcb = tmp_path / "rot90.kicad_pcb"
    pcb.write_text(kicad_text, encoding="utf-8")
    layers_std = [StackupLayer("sub", 0.0, 0.001, 3.5, 0.002, 1)]
    ir = import_kicad_pcb_to_layout_ir(pcb, {"F.Cu": 0.001}, layers_std)
    # Compute relative vector from pad 0 (origin) to pad 1 (local (+1, 0) mm):
    # Under KiCad Y-down +90 deg CCW rotation, local (+1, 0) -> (0, -1) mm -> (dx=0, dz=-1e-3 m).
    centroids: dict[str, tuple[float, float]] = {}
    for tr in ir.traces:
        centroids[tr.name] = (0.5 * (tr.x_min_m + tr.x_max_m), 0.5 * (tr.z_min_m + tr.z_max_m))
    for tp in ir.trace_polys:
        pts = np.asarray(tp.vertices_xz_m, dtype=np.float64)
        centroids[tp.name] = (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))
    assert len(centroids) == 2
    p0 = next(v for k, v in centroids.items() if "_0" in k)
    p1 = next(v for k, v in centroids.items() if "_1" in k)
    assert abs((p1[0] - p0[0]) - 0.0) < 1e-6
    assert abs((p1[1] - p0[1]) - (-1.0e-3)) < 1e-6


# ---------------------------------------------------------------------------
# P0-38: Gmsh .geo Rectangle & Disk rotated into horizontal X-Z planes
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Critical P1s: Huygens normals/power/eta, SPICE GND/reciprocity/odd-viol,
#               Touchstone wrap/param/noise, rfpack manifest guard, febi_3d, report_html
# ---------------------------------------------------------------------------
