"""Wave W1 (`v1.2.0`) Verification Suite: Pure-Rust `spade` 2D CDT + Ruppert + Dompierre,
Arbitrary Polygons (`TracePoly`), `CircularAntipad`, True Cylindrical `ViaCyl`,
Rust Offloading Kernels (Waveport RHS / Huygens / EPR `<= 1e-12` parity), and `.rfpack.zip v2`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.fem.mesh_gold_ref import design_rect_patch_cavity
from rfauto_helm.fem.mesh_solver_3d import _assemble_surface_mass_on_tris
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality, build_rf_system_from_spec
from rfauto_helm.io.layout_importers import (
    import_gdsii_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    write_gdsii_polygons,
)
from rfauto_helm.io.layout_ir import (
    CircularAntipad,
    LayoutDesignIR,
    StackupLayer,
    TracePoly,
    ViaCyl,
    build_layout_3d_system,
    extrude_layout_ir_to_3d_tagged_mesh,
)
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.radiation.huygens_ntff_3d import (
    compute_epr_and_dielectric_q,
    extract_huygens_currents_p2,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep

pytestmark = pytest.mark.rust_ext


def test_v120_waveport_rhs_rust_matches_python_golden_ref() -> None:
    """`assemble_waveport_rhs_p2_rs` matches pure-Python 7-pt Dunavant golden ref to `<= 1e-12`."""
    spec = CoaxOGridSpec(
        r_inner_m=0.0005,
        r_outer_m=0.001675,
        length_m=0.006,
        eps_r=2.1,
        n_radial=2,
        n_theta_per_quad=4,
        n_z=3,
    )
    sys_em, mesh = build_rf_system_from_spec(spec, mode_freq_hz=10.0e9)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    p1_tris = np.asarray(mesh["tris"], dtype=np.int64)[tri_tags == 11]
    assert p1_tris.shape[0] > 0

    # Rebuild tri_to_tet map matching mesh_solver_3d
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES

    tri_to_tet: dict[tuple[int, int, int], int] = {}
    for e in range(sys_em.tets.shape[0]):
        nd = sys_em.tets[e]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_tet[(sf[0], sf[1], sf[2])] = e

    # Re-solve port 1 2D waveport mode (complex inv_mu_r supported)
    from rfauto_helm.fem.waveport_2d_fem import solve_waveport_2d_fem

    pec_tris = np.asarray(mesh["tris"], dtype=np.int64)[(tri_tags == 10) | (tri_tags == 13)]
    pec_v_mask = np.zeros(sys_em.vertices.shape[0], dtype=bool)
    pec_edges: set[tuple[int, int]] = set()
    for t in pec_tris:
        v0, v1, v2 = int(t[0]), int(t[1]), int(t[2])
        pec_v_mask[v0] = True
        pec_v_mask[v1] = True
        pec_v_mask[v2] = True
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            pec_edges.add((a, b) if a < b else (b, a))

    p1_eps = np.full(p1_tris.shape[0], 2.1 - 0.004j, dtype=np.complex128)
    p1_imu = np.full(p1_tris.shape[0], 1.0 - 0.001j, dtype=np.complex128)
    modes = solve_waveport_2d_fem(
        sys_em.vertices,
        p1_tris,
        freq_hz=10.0e9,
        tri_eps_r=p1_eps,
        tri_inv_mu_r=p1_imu,
        pec_vertex_mask_global=pec_v_mask,
        pec_edge_set_global=pec_edges,
        n_modes=1,
    )
    mode, l2g = modes[0]

    n_total_dofs = int(sys_em.elem_dofs.max()) + 1
    M_rs, b_rs = _assemble_surface_mass_on_tris(
        sys_em.vertices,
        sys_em.tets,
        sys_em.elem_dofs,
        sys_em.elem_signs,
        n_total_dofs,
        tri_to_tet,
        p1_tris,
        port_mode=(mode, l2g),
        weight_scalar=1.35,
        use_rust=True,
    )
    M_py, b_py = _assemble_surface_mass_on_tris(
        sys_em.vertices,
        sys_em.tets,
        sys_em.elem_dofs,
        sys_em.elem_signs,
        n_total_dofs,
        tri_to_tet,
        p1_tris,
        port_mode=(mode, l2g),
        weight_scalar=1.35,
        use_rust=False,
    )
    assert b_rs is not None and b_py is not None
    m_den = max(float(np.linalg.norm(M_py.data)), 1e-30)
    m_diff = float(np.linalg.norm((M_rs - M_py).data)) / m_den
    b_diff = float(np.linalg.norm(b_rs - b_py)) / max(float(np.linalg.norm(b_py)), 1e-30)
    assert m_diff <= 1e-12, f"Surface mass Rust vs Python mismatch: {m_diff:.3e}"
    assert b_diff <= 1e-12, f"Waveport RHS Rust vs Python mismatch: {b_diff:.3e}"


def test_v120_huygens_and_epr_rust_match_python_golden_ref() -> None:
    """`extract_huygens_currents_p2_rs` and `compute_epr_p2_rs` match Python FP64 to `<= 1e-12`."""
    des = design_rect_patch_cavity(10.0e9, eps_r=3.48, sub_height_m=0.000762, z_target_ohm=50.0)
    spec = RectPatchAntennaSpec(
        patch_length_m=des.patch_length_m,
        patch_width_m=des.patch_width_m,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0030,
        air_margin_xy_m=0.0060,
        air_top_m=0.0070,
        air_bot_m=0.0030,
        feed_inset_from_edge_m=0.28 * des.patch_length_m,
        feed_width_m=0.0008,
        n_patch_x=4,
        n_patch_y=4,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=2,
        n_air_bot=1,
    )
    sys_em, mesh = build_rf_system_from_spec(spec, mode_freq_hz=10.0e9)
    f_eval = 9.8e9
    bk = FaerSparseBackend()
    bk.factorize(sys_em.assemble(f_eval), is_complex_symmetric=True, precision="complex128")
    x_free = np.asarray(bk.solve(sys_em.B[:, 0]), dtype=np.complex128)
    bk.close()
    sol_full = sys_em.expand_full_field(x_free)
    h_tris = np.asarray(mesh["huygens_tris"], dtype=np.int64)
    h_cen = mesh.get("huygens_box_center")

    # 1. Huygens surface current extraction parity (both 7-pt Dunavant and 1-pt centroid)
    for q_ord in (7, 1):
        pos_r, nrm_r, wts_r, et_r, ht_r = extract_huygens_currents_p2(
            sys_em.vertices,
            sys_em.tets,
            sys_em.elem_dofs,
            sys_em.elem_signs,
            sys_em.inv_mu_diag,
            sol_full,
            h_tris,
            f_eval,
            quadrature_order=q_ord,
            outward_center=h_cen,
            use_rust=True,
        )
        pos_p, nrm_p, wts_p, et_p, ht_p = extract_huygens_currents_p2(
            sys_em.vertices,
            sys_em.tets,
            sys_em.elem_dofs,
            sys_em.elem_signs,
            sys_em.inv_mu_diag,
            sol_full,
            h_tris,
            f_eval,
            quadrature_order=q_ord,
            outward_center=h_cen,
            use_rust=False,
        )
        assert float(np.max(np.abs(pos_r - pos_p))) <= 1e-14
        assert float(np.max(np.abs(nrm_r - nrm_p))) <= 1e-14
        assert float(np.max(np.abs(wts_r - wts_p))) <= 1e-14
        et_err = float(np.linalg.norm(et_r - et_p)) / max(float(np.linalg.norm(et_p)), 1e-30)
        ht_err = float(np.linalg.norm(ht_r - ht_p)) / max(float(np.linalg.norm(ht_p)), 1e-30)
        assert et_err <= 1e-12, f"Huygens E_tan parity failed (q={q_ord}): {et_err:.3e}"
        assert ht_err <= 1e-12, f"Huygens H_tan parity failed (q={q_ord}): {ht_err:.3e}"

    # 2. Multi-tag dielectric EPR & Q_diel parity
    tan_d = {1: 0.0, 2: 0.0037}
    epr_rs = compute_epr_and_dielectric_q(
        sys_em.vertices,
        sys_em.tets,
        mesh["tet_tags"],
        sys_em.elem_dofs,
        sys_em.elem_signs,
        sys_em.eps_diag,
        sol_full,
        tan_delta_by_tag=tan_d,
        use_rust=True,
    )
    epr_py = compute_epr_and_dielectric_q(
        sys_em.vertices,
        sys_em.tets,
        mesh["tet_tags"],
        sys_em.elem_dofs,
        sys_em.elem_signs,
        sys_em.eps_diag,
        sol_full,
        tan_delta_by_tag=tan_d,
        use_rust=False,
    )
    tot_err = abs(epr_rs["total_electric_energy"] - epr_py["total_electric_energy"]) / max(
        epr_py["total_electric_energy"], 1e-30
    )
    assert tot_err <= 1e-12, f"EPR total energy mismatch: {tot_err:.3e}"
    assert set(epr_rs["epr_by_tag"].keys()) == set(epr_py["epr_by_tag"].keys())
    for tg, val_p in epr_py["epr_by_tag"].items():
        assert abs(epr_rs["epr_by_tag"][tg] - val_p) <= 1e-12
    q_den = max(epr_py["q_dielectric"], 1e-30)
    q_err = abs(epr_rs["q_dielectric"] - epr_py["q_dielectric"]) / q_den
    assert q_err <= 1e-12, f"Q_diel mismatch: {q_err:.3e}"


def test_v120_spade_cdt_45deg_trace_antipad_and_cylindrical_via_3d_solve() -> None:
    """Zero-Gmsh 3D `p=2` solve of 45-deg diagonal trace + circular antipad + 16-sided ViaCyl."""
    layers = [
        StackupLayer("substrate", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    # Continuous 45-deg mitered diagonal microstrip connecting Port 1 (z=0) to Port 2 (z=10mm)
    # Launch at x=2.5mm (width 1.1mm), 45-deg jog from z=2.5mm..6.5mm to x=6.5mm, exit to z=10mm
    diag_poly = TracePoly(
        name="mitered_45deg_line",
        vertices_xz_m=[
            (0.00195, 0.0),
            (0.00305, 0.0),
            (0.00305, 0.0022),
            (0.00705, 0.0062),
            (0.00705, 0.0100),
            (0.00595, 0.0100),
            (0.00595, 0.0068),
            (0.00195, 0.0028),
        ],
        y_m=0.000508,
    )
    # Test 1: Through 45-deg diagonal trace + off-trace circular antipad in ground plane
    ap_gnd = CircularAntipad(
        name="gnd_antipad", x_m=0.0020, z_m=0.0078, y_m=0.0, radius_m=0.0005, n_sides=16
    )
    ir_thru = LayoutDesignIR(
        name="diag45_thru",
        x_span_m=0.009,
        z_span_m=0.010,
        layers=layers,
        trace_polys=[diag_poly],
        antipads=[ap_gnd],
    )
    # Test 2: Same 45-deg diagonal trace + true 16-sided cylindrical shunt via on the diagonal
    r_via = 0.00028
    h_via = 0.000508
    via_cyl = ViaCyl(
        name="cyl_shunt_via",
        x_m=0.0045,
        z_m=0.0045,
        y_bot_m=0.0,
        y_top_m=h_via,
        radius_m=r_via,
        n_sides=16,
    )
    ir_via = LayoutDesignIR(
        name="diag45_shunt_cyl_via",
        x_span_m=0.009,
        z_span_m=0.010,
        layers=layers,
        trace_polys=[diag_poly],
        vias=[via_cyl],
        antipads=[ap_gnd],
    )

    # Verify JSON round-trip preserves TracePoly, CircularAntipad, and ViaCyl.n_sides
    ir_rt = LayoutDesignIR.from_json(ir_via.to_json())
    assert len(ir_rt.trace_polys) == 1
    assert len(ir_rt.antipads) == 1
    assert len(ir_rt.vias) == 1
    assert ir_rt.vias[0].n_sides == 16

    # Check true 16-sided cylindrical via lateral wall area (retiring square-prism approximation!)
    mesh_sheet = extrude_layout_ir_to_3d_tagged_mesh(ir_via, copper_thickness_um=0.0, nx=3, nz=4)
    assert mesh_sheet["mesher_backend"] == "spade_cdt_dompierre"
    qa_sheet = audit_tet_mesh_quality(mesh_sheet, f_max_hz=8.0e9, max_eps_r=3.48)
    assert qa_sheet["passed"] is True
    assert qa_sheet["n_inverted"] == 0
    assert qa_sheet["n_hanging_nodes"] == 0
    assert qa_sheet["is_conformal"] is True

    verts = mesh_sheet["vertices"]
    via_tris = mesh_sheet["tris"][mesh_sheet["tri_tags"] == 15]
    assert via_tris.shape[0] > 0
    lat_area = 0.0
    for tri in via_tris:
        p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        nvec = np.cross(p1 - p0, p2 - p0)
        area = 0.5 * float(np.linalg.norm(nvec))
        # Lateral cylinder wall faces have near-horizontal normals (|n_y| << 1)
        if area > 0.0 and abs(float(nvec[1])) / (2.0 * area) < 0.2:
            lat_area += area
    exp_16gon_lat = 2.0 * 16 * r_via * math.sin(math.pi / 16.0) * h_via
    exp_circle_lat = 2.0 * math.pi * r_via * h_via
    assert abs(lat_area - exp_16gon_lat) / exp_16gon_lat <= 1e-10, (
        f"16-sided ViaCyl lateral area mismatch: got {lat_area:.6e}, exp {exp_16gon_lat:.6e}"
    )
    assert abs(lat_area - exp_circle_lat) / exp_circle_lat < 0.01, (
        "16-sided ViaCyl must match true circular cylinder within <1% (square prism retired)"
    )

    # Full zero-Gmsh 3D p=2 EM solve for both through 45-deg trace and shunt cylindrical via
    sys_thru, mesh_thru = build_layout_3d_system(
        ir_thru, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    sys_via, mesh_via = build_layout_3d_system(
        ir_via, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    assert audit_tet_mesh_quality(mesh_thru, f_max_hz=8.0e9, max_eps_r=3.48)["passed"]
    assert audit_tet_mesh_quality(mesh_via, f_max_hz=8.0e9, max_eps_r=3.48)["passed"]

    freqs = np.linspace(3.0e9, 7.0e9, 5, dtype=np.float64)
    rec_thru, _ = run_frequency_sweep(
        freqs,
        sys_thru.assemble,
        sys_thru.B,
        semi_affine_components=sys_thru.semi_affine_components,
        coeff_fn=sys_thru.coeff_fn,
        s_postprocess_fn=sys_thru.s_postprocess,
        s_error_scale_fn=sys_thru.s_error_scale,
    )
    rec_via, _ = run_frequency_sweep(
        freqs,
        sys_via.assemble,
        sys_via.B,
        semi_affine_components=sys_via.semi_affine_components,
        coeff_fn=sys_via.coeff_fn,
        s_postprocess_fn=sys_via.s_postprocess,
        s_error_scale_fn=sys_via.s_error_scale,
    )
    S_t = rec_thru.s_params.s_matrix
    S_v = rec_via.s_params.s_matrix
    # Strict passivity (zero silent clamping) and reciprocity
    assert float(np.max(np.linalg.svd(S_t, compute_uv=False))) <= 1.0 + 1e-5
    assert float(np.max(np.linalg.svd(S_v, compute_uv=False))) <= 1.0 + 1e-5
    assert float(np.max(np.abs(S_t[:, 0, 1] - S_t[:, 1, 0]))) <= 1e-6
    assert float(np.max(np.abs(S_v[:, 0, 1] - S_v[:, 1, 0]))) <= 1e-6
    # Physical transmission on 45-deg mitered line vs strong shunt reflection with cylindrical via
    assert float(np.mean(np.abs(S_t[:, 1, 0]))) > 0.75
    assert float(np.mean(np.abs(S_v[:, 0, 0]))) > 0.50


def test_v120_gdsii_kicad_diagonal_import_and_rfpack_v2_optional_keys(tmp_path: Path) -> None:
    """GDSII arbitrary polygon + KiCad 45-deg segment/via -> CDT 3D solve -> `.rfpack.zip v2`."""
    layers = [
        StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]

    # 1. GDSII binary stream containing a 45-deg mitered polygon (not axis-aligned!)
    gds_path = tmp_path / "diag_miter.gds"
    poly_45 = [
        (0.0, 0.0),
        (0.0011, 0.0),
        (0.0011, 0.0020),
        (0.0041, 0.0050),
        (0.0041, 0.0080),
        (0.0030, 0.0080),
        (0.0030, 0.0055),
        (0.0, 0.0025),
    ]
    write_gdsii_polygons(gds_path, [(1, poly_45)])
    ir_gds = import_gdsii_to_layout_ir(
        gds_path, {1: 0.000508}, layers, name="gds_45deg", margin_x_m=0.0025
    )
    assert len(ir_gds.traces) == 0
    assert len(ir_gds.trace_polys) == 1
    assert len(ir_gds.trace_polys[0].vertices_xz_m) == 8

    # 2. KiCad `.kicad_pcb` with straight + 45-deg diagonal segment + circular via
    pcb_path = tmp_path / "diag_via.kicad_pcb"
    pcb_path.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (segment (start 0.0 0.0) (end 0.0 3.0) (width 1.1) (layer "F.Cu"))\n'
        '  (segment (start 0.0 3.0) (end 3.0 6.0) (width 1.1) (layer "F.Cu"))\n'
        '  (segment (start 3.0 6.0) (end 3.0 9.0) (width 1.1) (layer "F.Cu"))\n'
        "  (via (at 1.5 4.5) (size 0.55) (drill 0.30))\n"
        ")\n",
        encoding="utf-8",
    )
    ir_kc = import_kicad_pcb_to_layout_ir(
        pcb_path,
        {"F.Cu": 0.000508},
        layers,
        name="kicad_45deg_via",
        margin_x_m=0.0025,
        via_y_span=(0.0, 0.000525),
    )
    assert len(ir_kc.traces) == 2
    assert len(ir_kc.trace_polys) == 1
    assert len(ir_kc.vias) == 1 and ir_kc.vias[0].n_sides == 16

    sys_kc, mesh_kc = build_layout_3d_system(
        ir_kc, copper_thickness_um=17.0, nx=3, nz=4, mode_freq_hz=5.0e9
    )
    qa_kc = audit_tet_mesh_quality(mesh_kc, f_max_hz=7.0e9, max_eps_r=3.48)
    assert qa_kc["passed"] is True
    assert qa_kc["n_inverted"] == 0
    assert qa_kc["n_hanging_nodes"] == 0

    freqs = np.linspace(3.0e9, 7.0e9, 3, dtype=np.float64)
    rec_kc, _ = run_frequency_sweep(
        freqs,
        sys_kc.assemble,
        sys_kc.B,
        semi_affine_components=sys_kc.semi_affine_components,
        coeff_fn=sys_kc.coeff_fn,
        s_postprocess_fn=sys_kc.s_postprocess,
        s_error_scale_fn=sys_kc.s_error_scale,
    )

    # 3. Export `.rfpack.zip` with all 5 W1 v2 optional payload keys (`schema_version = "1.0"`)
    rp_path = tmp_path / "w1_v2_bundle.rfpack.zip"
    export_rfpack(
        rp_path,
        rec_kc,
        mesh_quality=qa_kc,
        geometry_spec=mesh_kc["geometry_spec"],
        farfield={"schema_version": "3.0", "max_directivity_dbi": 6.4, "freq_hz": 5.0e9},
        budget_context={"chain_gain_db": 14.2, "nf_db": 2.1, "iip3_dbm": 5.0},
        thermal_drift={"delta_t_k": 25.0, "delta_f_mhz": -12.4},
        calibration_profile={"method": "trl_deembed", "ref_plane_mm": 1.25},
        causal_receipt={"fdr_passed": True, "max_violation_db": -68.5},
    )
    loaded = load_rfpack(rp_path)
    assert loaded["manifest"]["schema_version"] == "1.0"
    for key in (
        "mesh_quality",
        "geometry_spec",
        "farfield",
        "budget_context",
        "thermal_drift",
        "calibration_profile",
        "causal_receipt",
    ):
        assert key in loaded["manifest"]["files"], f"Missing v2 rfpack key {key}"
        assert key in loaded["files"], f"Failed to load v2 rfpack payload {key}"
    assert loaded["files"]["farfield"]["max_directivity_dbi"] == 6.4
    assert loaded["files"]["causal_receipt"]["fdr_passed"] is True


def test_v120_plugin_solve_archetype_and_neutral_si_layout_dict() -> None:
    """`rfauto_helm_solver.solve` accepts neutral `archetype` and SI layout dicts."""
    from rfauto_helm.plugin import rfauto_helm_solver

    caps = rfauto_helm_solver.capabilities()
    assert caps["supports_ir_v2"] is True
    assert caps["supports_layout_ir"] is True

    # 1. Neutral archetype='coax_ogrid' with um metadata + dielectric layer
    rec_cx = rfauto_helm_solver.solve(
        {
            "archetype": "coax_ogrid",
            "freqs_hz": np.linspace(5.0e9, 12.0e9, 5, dtype=np.float64),
            "layers": [{"name": "ptfe", "kind": "dielectric", "er": 2.1, "tan_d": 0.0002}],
            "metadata": {"r_inner_um": 500.0, "r_outer_um": 1675.0, "length_um": 8000.0},
            "ir_hash": "neutral-coax-001",
        }
    )
    S_cx = rec_cx.s_params.s_matrix
    assert S_cx.shape == (5, 2, 2)
    assert float(np.max(np.linalg.svd(S_cx, compute_uv=False))) <= 1.0 + 1e-5
    assert float(np.min(np.abs(S_cx[:, 1, 0]))) > 0.98
    assert rec_cx.artifacts["mesh_quality"]["passed"] is True
    assert rec_cx.artifacts["geometry_spec"]["archetype"] == "coax_ogrid"

    # 2. Neutral SI layout dict (x_min_m/z_min_m offset, z_bottom_m/thickness_m layers,
    #    GroundPlane exclusion, 45-deg TracePoly, and 16-sided cylindrical ViaCyl)
    rec_ly = rfauto_helm_solver.solve(
        {
            "name": "neutral_ir_v2_diag_via",
            "freqs_hz": np.linspace(3.0e9, 7.0e9, 3, dtype=np.float64),
            "x_min_m": -0.0045,
            "x_span_m": 0.0090,
            "z_min_m": -0.0050,
            "z_span_m": 0.0100,
            "layers": [
                {
                    "name": "ro4350b",
                    "kind": "dielectric",
                    "z_bottom_m": 0.0,
                    "thickness_m": 0.000508,
                    "er": 3.48,
                    "tan_d": 0.0037,
                }
            ],
            "traces": [
                # Full-span GroundPlane box must be auto-excluded (already outer PEC)
                {
                    "name": "GroundPlane",
                    "role": "ground",
                    "x_min_m": -0.0045,
                    "x_max_m": 0.0045,
                    "z_min_m": -0.0050,
                    "z_max_m": 0.0050,
                    "y_m": 0.0,
                }
            ],
            "trace_polys": [
                {
                    "name": "diag_sig",
                    "y_m": 0.000508,
                    "vertices_xz_m": [
                        (-0.00255, -0.0050),
                        (-0.00145, -0.0050),
                        (-0.00145, -0.0028),
                        (0.00255, 0.0012),
                        (0.00255, 0.0050),
                        (0.00145, 0.0050),
                        (0.00145, 0.0018),
                        (-0.00255, -0.0022),
                    ],
                }
            ],
            "vias": [
                {
                    "name": "shunt_v",
                    "x_m": 0.0,
                    "z_m": -0.0005,
                    "y_bottom_m": 0.0,
                    "y_top_m": 0.000508,
                    "radius_m": 0.00028,
                    "n_sides": 16,
                }
            ],
            "copper_thickness_um": 17.0,
            "ir_hash": "neutral-layout-002",
        }
    )
    S_ly = rec_ly.s_params.s_matrix
    assert S_ly.shape == (3, 2, 2)
    assert float(np.max(np.linalg.svd(S_ly, compute_uv=False))) <= 1.0 + 1e-5
    assert float(np.mean(np.abs(S_ly[:, 0, 0]))) > 0.50
    assert rec_ly.artifacts["mesh_quality"]["passed"] is True
    assert rec_ly.artifacts["mesh_quality"]["n_inverted"] == 0
    assert rec_ly.artifacts["geometry_spec"]["archetype"] == "layout_ir"
    assert rec_ly.artifacts["geometry_spec"]["mesher_backend"] == "spade_cdt_dompierre"

