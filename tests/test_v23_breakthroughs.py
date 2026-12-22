"""Gate T-40: v2.3 breakthrough opt-in plugins & Zero-CDN 3D hotspot HTML report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.config import SweepAccounting
from rfauto_helm.fem.hybrid_p_fem import build_hybrid_p1_p2_subsystem
from rfauto_helm.fem.mesh_solver_3d import build_sisl_line_3d_fem
from rfauto_helm.fem.multiaxis_ale import MultiAxisTensorALE3D
from rfauto_helm.fem.nedelec_ref import assemble_nedelec_tet_reference, build_graded_tet_box
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    write_gdsii_rectangles,
)
from rfauto_helm.io.layout_ir import StackupLayer
from rfauto_helm.report_html import render_sweep_report_html
from rfauto_helm.solver.ams_precond import (
    AMSPreconditioner,
    build_discrete_gradient,
    build_vector_nodal_interp,
)
from rfauto_helm.solver.gsm_brick_cache import (
    GSMBrick,
    GSMBrickCache,
    make_brick_key,
    redheffer_star_cascade,
)
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_t40a_hybrid_p1_p2_subsystem() -> None:
    """Conformal hybrid p=1/p=2 subsystem strictly reduces DOFs & solves cleanly."""
    sys_p2, _ = build_sisl_line_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=4
    )
    upg = np.arange(0, sys_p2.n_tets // 4, dtype=np.int64)
    hyb = build_hybrid_p1_p2_subsystem(sys_p2, upg)
    assert hyb.system.n_free_dofs < sys_p2.n_free_dofs
    assert hyb.n_order1_kept > 0 and hyb.n_order2_kept > 0

    A_h = hyb.system.assemble(20.0e9).tocsc()
    x_h = spla.spsolve(A_h, hyb.B[:, 0])
    rel = float(np.linalg.norm(A_h @ x_h - hyb.B[:, 0])) / float(np.linalg.norm(hyb.B[:, 0]))
    assert rel <= 1e-11


def test_t40b_multiaxis_tensor_ale_analytic_derivative() -> None:
    """MultiAxisTensorALE3D analytic dA/ds matches central finite differences <= 1e-7."""
    sys_p2, _ = build_sisl_line_3d_fem(
        nx_side=1, nx_trace=2, ny_air_bot=1, ny_sub=1, ny_air_top=1, nz=3
    )
    zc = sys_p2.vertices[sys_p2.tets, 2].mean(axis=1)
    mask0 = zc < 0.005
    ale = MultiAxisTensorALE3D(sys_p2, [mask0])
    scales = np.array([[1.08, 0.96, 1.12]], dtype=np.float64)
    f0 = 20.0e9
    eps = 1e-5
    for ax in (0, 1, 2):
        sp = scales.copy()
        sm = scales.copy()
        sp[0, ax] += eps
        sm[0, ax] -= eps
        dA_fd = (ale.assemble_at_scales(f0, sp) - ale.assemble_at_scales(f0, sm)) / (2.0 * eps)
        dA_an = ale.assemble_derivative(f0, scales, 0, ax)
        rel = float(np.linalg.norm((dA_an - dA_fd).data)) / max(
            float(np.linalg.norm(dA_fd.data)), 1e-30
        )
        assert rel <= 1e-7


def test_t40c_ams_preconditioner_accelerates_gmres() -> None:
    """Additive Hiptmair-Xu AMS-lite preconditioner dramatically lowers GMRES iteration count."""
    xs = np.linspace(0.0, 0.02, 4)
    ys = np.linspace(0.0, 0.02, 4)
    zs = np.linspace(0.0, 0.02, 4)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    K, M, _, _, edges = assemble_nedelec_tet_reference(verts, tets)
    n_edges = int(edges.shape[0])
    # SPD-like shifted curl-curl + small mass term (low-frequency regime where Jacobi stalls!)
    A = (K + 1e-2 * M).tocsr()
    G = build_discrete_gradient(edges, verts.shape[0])
    Pi = build_vector_nodal_interp(verts, edges)
    ams = AMSPreconditioner(A, G, Pi)

    rng = np.random.default_rng(1)
    b = rng.standard_normal(n_edges) + 1j * rng.standard_normal(n_edges)
    iters_no = [0]
    iters_yes = [0]
    spla.gmres(
        A,
        b,
        rtol=1e-6,
        maxiter=80,
        callback=lambda _r: iters_no.__setitem__(0, iters_no[0] + 1),
        callback_type="pr_norm",
    )
    x_yes, info = spla.gmres(
        A,
        b,
        M=ams.as_linear_operator(),
        rtol=1e-6,
        maxiter=80,
        callback=lambda _r: iters_yes.__setitem__(0, iters_yes[0] + 1),
        callback_type="pr_norm",
    )
    assert info == 0
    assert float(np.linalg.norm(A @ x_yes - b)) / float(np.linalg.norm(b)) <= 1e-5
    assert iters_yes[0] < iters_no[0]


def test_t40d_gsm_brick_cache_and_redheffer_cascade(tmp_path: Path) -> None:
    """Disk-backed GSM brick cache round-trips cleanly & Redheffer cascade matches analytic."""
    freqs = np.array([10.0e9, 12.0e9])
    z = np.zeros((2, 2, 2), dtype=np.complex128)
    ph = np.exp(-1j * np.array([0.4, 0.7]))[:, None, None] * np.eye(2, dtype=np.complex128)[None]
    b1 = GSMBrick(
        key=make_brick_key({"cell": "line_a", "len_mm": 5.0}),
        freqs_hz=freqs,
        s11=z,
        s12=ph,
        s21=ph,
        s22=z,
        metadata={"kind": "wg"},
    )
    cache = GSMBrickCache(tmp_path / "gsm")
    cache.put(b1)
    loaded = cache.get(b1.key)
    assert loaded is not None
    assert np.allclose(loaded.s21, b1.s21)

    casc = redheffer_star_cascade(loaded, loaded)
    assert np.allclose(casc.s21, ph @ ph, atol=1e-14)
    assert np.allclose(casc.s11, 0.0, atol=1e-14)


def test_t40e_gdsii_kicad_importers_and_hotspot_html(tmp_path: Path) -> None:
    """Pure-stdlib GDSII/KiCad importers parse into LayoutDesignIR; HTML hotspot viewer renders."""
    layers = [StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.66, tag=1)]
    gds_file = write_gdsii_rectangles(
        tmp_path / "test.gds", [(1, 0.0, 0.0, 0.002, 0.005)]
    )
    ir_gds = import_gdsii_to_layout_ir(gds_file, {1: 0.0005}, layers)
    assert len(ir_gds.traces) == 1
    assert np.isclose(ir_gds.x_span_m, 0.002, rtol=1e-5)

    pcb_txt = """(kicad_pcb (version 20221018)
      (segment (start 0 0) (end 10 0) (width 0.5) (layer "F.Cu") (net 1))
      (via (at 5 0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
    )"""
    pcb_file = tmp_path / "demo.kicad_pcb"
    pcb_file.write_text(pcb_txt, encoding="utf-8")
    ir_pcb = import_kicad_pcb_to_layout_ir(pcb_file, {"F.Cu": 0.0005}, layers)
    assert len(ir_pcb.traces) == 1 and len(ir_pcb.vias) == 1

    # Zero-CDN 3D hotspot Canvas explorer
    freqs = np.array([10.0e9, 12.0e9])
    s_mat = np.zeros((2, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = 0.9
    rec = SolveReceipt(
        engine_identity=EngineIdentity(name="rfauto-helm", version="2.3.0", engine="test"),
        ir_hash="",
        s_params=SParamData(
            freqs_hz=freqs, s_matrix=s_mat, port_z=np.array([50.0, 50.0]), source="test"
        ),
    )
    pts = np.random.default_rng(0).standard_normal((50, 3))
    vals = np.linalg.norm(pts, axis=1)
    html_out = render_sweep_report_html(
        rec, SweepAccounting(n_freqs=2), field_hotspots=(pts, vals)
    )
    assert "hsCanvas" in html_out
    assert "http://" not in html_out and "https://" not in html_out
