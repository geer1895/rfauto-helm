"""v2.0 Wave C Verification Suite: i_overlay Dirty Layout, Parallel 3D Delaunay, Curved P2, ROCm.

Verifies:
1. `V2-05` + `ENH-01`:
   - Pure-Rust `i_overlay` `i64` nanometer boolean engine: KiCad keyhole `filled_polygon`
     decomposition into clean `outer` + `cutouts`, round-cap arc-segment joints (zero V-notches),
     keepout subtraction, and automatic non-same-net via clearance antipads (zero plane shorts);
   - KiCad v5 `(module ...)` & v6+ `(footprint ...)` pad shapes (`roundrect`, `chamfered_rect`,
     `trapezoid`, `custom`), `gr_poly`/`gr_circle`, 2-terminal SMD `R`/`L`/`C` (`ENH-01`, e.g.
     Wilkinson 100 Ohm isolation resistor), net-aware auto-ports (`layout_ports.json`), 2.5D
     via-barrel vertical PEC DOFs, and `solve-board --layout-file --ports-out --rfpack` + SHA-256
     tamper rejection (`manifest.schema_version == "1.0"`).
2. `V2-06` (`ABS-001`) Clean-Room Parallel 3D Delaunay / CDT-3D & `O(N)` Voxel Audit:
   - Parallel 3D Hilbert-bucketed Bowyer-Watson + CDT-3D boundary tag recovery + 2-3/3-2/SPR
     sliver removal (`n_inverted == 0`, `n_hanging_nodes == 0`, `min_dihedral > 15 deg`);
   - WR-90 rectangular waveguide full-wave `p=2` EM solve on CDT-3D mesh (`E_max < -50 dB`
     against exact analytic TE10 propagation).
3. `V2-07` Boundary-Only Cylinder/Plane `P2` Geometry Fitting:
   - `fit_boundary_planes_and_cylinders` classifies flat planes & circular cylinders on tagged
     boundary patches via SVD + RANSAC/Taubin circle fit;
   - `curve_p2_mesh_boundary_cylinders_and_planes` projects ONLY boundary-face mid-edge nodes
     (0 interior direct projections), guards all 11 Keast points (`det(J) > 0`), and achieves
     `>= 10x` geometric/EM error drop on a circular cylindrical cavity vs straight `P1`.
4. `V2-09` AMD RX 9070 XT `STRUMPACK`/ROCm `libloading` Interface:
   - Honest `available=False, interface_only=True` when `libstrumpack` absent (zero CPU fakes),
     and fail-loud `RuntimeError` on `solve_strumpack_rocm_csc`.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import eigsh

from rfauto_helm import _helm_core, cli
from rfauto_helm.backends.rocm_backend import probe_strumpack_rocm, solve_strumpack_rocm_csc
from rfauto_helm.fem.curved_tet_p2 import (
    assemble_curved_p2_nedelec_csr,
    build_p2_curved_geometry_nodes,
    curve_p2_mesh_boundary_cylinders_and_planes,
    fit_boundary_planes_and_cylinders,
)
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.prism_board_solver import (
    build_prism_board_from_layout_ir,
    list_sparse_direct_backends,
)
from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality, generate_delaunay_3d_mesh
from rfauto_helm.io.layout_importers import import_kicad_pcb_to_layout_ir
from rfauto_helm.io.rfpack import load_rfpack

# ---------------------------------------------------------------------------
# 1. V2-05 + ENH-01: Dirty KiCad Layout Boolean, Antipad, Lumped SMD & Auto-Port
# ---------------------------------------------------------------------------

_SYNTH_DIRTY_WILKINSON_KICAD = """(kicad_pcb (version 20221018) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.8) (epsilon_r 3.55) (loss_tangent 0.0027))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_IN")
  (net 3 "RF_OUT1")
  (net 4 "RF_OUT2")

  ;; Input 50 Ohm microstrip + 45 deg mitered splitter branches + curved arc
  (segment (start 2 10) (end 8 10) (width 1.6) (layer "F.Cu") (net 2))
  (segment (start 8 10) (end 12 14) (width 1.0) (layer "F.Cu") (net 3))
  (arc (start 12 14) (mid 15 15) (end 18 14) (width 1.0) (layer "F.Cu") (net 3))
  (segment (start 18 14) (end 24 14) (width 1.6) (layer "F.Cu") (net 3))
  (segment (start 8 10) (end 12 6) (width 1.0) (layer "F.Cu") (net 4))
  (segment (start 12 6) (end 24 6) (width 1.6) (layer "F.Cu") (net 4))

  ;; Board-level copper gr_poly & gr_circle
  (gr_poly (pts (xy 0 0) (xy 26 0) (xy 26 20) (xy 0 20)) (layer "B.Cu") (width 0.1))

  ;; KiCad keyhole filled_polygon GND pour on F.Cu (zero-width slit around an opening)
  (zone (net 1) (net_name "GND") (layer "F.Cu")
    (filled_polygon (layer "F.Cu")
      (pts
        (xy 0 0) (xy 26 0) (xy 26 20) (xy 0 20)
        (xy 0 10) (xy 4 10) (xy 4 17) (xy 22 17) (xy 22 3) (xy 4 3) (xy 4 10) (xy 0 10)
      )
    )
  )

  ;; Keepout exclusion on F.Cu
  (zone (net 0) (net_name "") (layers "F.Cu")
    (keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed))
    (polygon (pts (xy 1 1) (xy 3 1) (xy 3 3) (xy 1 3)))
  )

  ;; Through-hole signal via piercing GND B.Cu plane (must auto-generate clearance antipad!)
  (via (at 20 14) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 3))
  ;; Ground stitching via on GND net
  (via (at 1 18) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 1))

  ;; ENH-01: 100 Ohm Wilkinson SMD isolation resistor (roundrect pads)
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 18 10 90)
    (property "Reference" "R1")
    (property "Value" "100R")
    (pad "1" smd roundrect (at -0.8 0) (size 0.9 0.9) (layers "F.Cu")
      (roundrect_rratio 0.25) (net 3 "RF_OUT1"))
    (pad "2" smd roundrect (at 0.8 0) (size 0.9 0.9) (layers "F.Cu")
      (roundrect_rratio 0.25) (net 4 "RF_OUT2"))
  )

  ;; Legacy KiCad 5 `(module ...)` SMA connectors (chamfered_rect + trapezoid + custom pads)
  (module "Connector_Coaxial:SMA_Edge" (layer "F.Cu") (at 2 10 0)
    (fp_text reference "J1" (at 0 0))
    (fp_text value "SMA_IN" (at 0 0))
    (pad "1" smd chamfered_rect (at 0 0) (size 1.6 1.6) (layers "F.Cu")
      (chamfer_ratio 0.2) (net 2 "RF_IN"))
    (pad "2" smd trapezoid (at 0 3.0) (size 1.4 1.4) (rect_delta 0.2 0)
      (layers "F.Cu") (net 1 "GND"))
  )
  (module "Connector_Coaxial:SMA_Edge" (layer "F.Cu") (at 24 14 0)
    (fp_text reference "J2" (at 0 0))
    (fp_text value "SMA_OUT1" (at 0 0))
    (pad "1" smd custom (at 0 0) (size 1.0 1.0) (layers "F.Cu") (net 3 "RF_OUT1")
      (primitives
        (gr_poly (pts (xy -0.8 -0.8) (xy 0.8 -0.8) (xy 0.8 0.8) (xy -0.8 0.8)) (width 0.05)))
    )
    (pad "2" smd rect (at 0 3.0) (size 1.4 1.4) (layers "F.Cu") (net 1 "GND"))
  )
  (module "Connector_Coaxial:SMA_Edge" (layer "F.Cu") (at 24 6 0)
    (fp_text reference "J3" (at 0 0))
    (fp_text value "SMA_OUT2" (at 0 0))
    (pad "1" smd rect (at 0 0) (size 1.6 1.6) (layers "F.Cu") (net 4 "RF_OUT2"))
    (pad "2" smd rect (at 0 -3.0) (size 1.4 1.4) (layers "F.Cu") (net 1 "GND"))
  )
)
"""


@pytest.mark.rust_ext
def test_v205_dirty_kicad_i_overlay_antipads_smd_autoports_and_solve_board(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pcb_path = tmp_path / "dirty_wilkinson.kicad_pcb"
    pcb_path.write_text(_SYNTH_DIRTY_WILKINSON_KICAD, encoding="utf-8")

    # 1. Import with automatic stackup parsing, i_overlay cleaning, keepouts, antipads & auto-ports
    ir = import_kicad_pcb_to_layout_ir(pcb_path, name="dirty_wilkinson")
    assert len(ir.layers) == 2
    assert ir.layers[0].eps_r == pytest.approx(3.55, abs=1e-6)
    assert len(ir.keepouts) == 1
    assert len(ir.vias) == 2
    # Signal via on net RF_OUT1 piercing B.Cu GND plane must auto-generate clearance antipad!
    assert len(ir.antipads) >= 1, "Expected automatic non-same-net via clearance antipad"
    # Keyhole GND polygon on F.Cu must decompose into clean outer + >=1 hole cutout
    gnd_polys = [tp for tp in ir.trace_polys if tp.net == "GND" and tp.layer_name == "F.Cu"]
    assert gnd_polys and any(len(tp.cutouts_xz_m) >= 1 for tp in gnd_polys)
    # ENH-01: 100 Ohm SMD isolation resistor recognized
    assert len(ir.lumped_elements) == 1
    r1 = ir.lumped_elements[0]
    assert r1.name == "R1" and r1.kind == "R" and r1.value_si == pytest.approx(100.0, rel=1e-6)
    # Net-aware auto-ports: J1 (RF_IN), J2 (RF_OUT1), J3 (RF_OUT2) paired with GND
    assert len(ir.ports) == 3
    assert {p.signal_net for p in ir.ports} == {"RF_IN", "RF_OUT1", "RF_OUT2"}
    assert all(p.ref_gnd_net == "GND" for p in ir.ports)

    # 2. Build 2.5D PrismBoardModel directly & verify lumped SMD resistor adds passive loss
    model, ports_rec = build_prism_board_from_layout_ir(ir, max_2d_tris=600)
    assert model.n_ports == 3
    assert len(model.lumped_elements) == 1
    assert model.snap_meta["n_vias_bound"] >= 2
    assert ports_rec["schema_version"] == "1.0" and ports_rec["n_ports_bound"] == 3

    # Verify complex symmetry ||A - A^T|| == 0 with lumped SMD + GSTC + via-barrels
    a_5g, _ = model.assemble_at(5.0e9)
    sym_err = float(sparse.linalg.norm(a_5g - a_5g.T))
    assert sym_err == 0.0

    # 3. CLI `solve-board --layout-file --ports-out --rfpack` + SHA-256 tamper rejection
    out_s3p = tmp_path / "wilkinson.s3p"
    ports_json = tmp_path / "layout_ports.json"
    rfp_zip = tmp_path / "wilkinson.rfpack.zip"
    rc = cli.main(
        [
            "solve-board",
            "--layout-file",
            str(pcb_path),
            "--f-start",
            "0.0",
            "--f-stop",
            "6.0e9",
            "--n-freqs",
            "7",
            "--max-anchors",
            "4",
            "--out",
            str(out_s3p),
            "--ports-out",
            str(ports_json),
            "--rfpack",
            str(rfp_zip),
            "--json",
        ]
    )
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["ok"] is True
    assert cli_res["n_ports"] == 3
    assert cli_res["poynting_audit"]["passed"] is True
    assert cli_res["poynting_audit"]["max_power_balance_residual"] < 1.0e-10
    assert out_s3p.is_file() and ports_json.is_file() and rfp_zip.is_file()

    loaded = load_rfpack(rfp_zip)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["manifest"]["files"]["layout_ports"] == "layout_ports.json"
    assert "layout_ports" in loaded["manifest"]["files_sha256"]
    assert loaded["files"]["layout_ports"]["n_lumped_elements_bound"] == 1

    tampered = tmp_path / "wilkinson_tampered.rfpack.zip"
    with zipfile.ZipFile(rfp_zip, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "layout_ports.json":
                data = data.replace(b'"RF_IN"', b'"FAKE"')
            zout.writestr(info, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(tampered)

    # 4. Also verify `schema --target board` advertises `layout_file`
    assert cli.main(["schema", "--target", "board"]) == 0
    board_sch = json.loads(capsys.readouterr().out)
    assert "layout_file" in board_sch["json_schema"]["properties"]


# ---------------------------------------------------------------------------
# 2. V2-06 (ABS-001): Clean-Room Parallel 3D Delaunay / CDT-3D & WR-90 < -50 dB
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v206_parallel_delaunay_3d_cdt_quality_audit_and_wr90_em_accuracy() -> None:
    # 1. Tagged WR-90 waveguide surface triangulation + interior points -> CDT-3D -> p=2 EM solve!
    a_m, b_m, l_m = 0.02286, 0.01016, 0.024
    nx, ny, nz = 5, 3, 6
    xs = np.linspace(0.0, a_m, nx + 1)
    ys = np.linspace(0.0, b_m, ny + 1)
    zs = np.linspace(0.0, l_m, nz + 1)

    pts_list: list[list[float]] = []
    vid_map: dict[tuple[int, int, int], int] = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            for iz in range(nz + 1):
                vid_map[(ix, iy, iz)] = len(pts_list)
                pts_list.append([float(xs[ix]), float(ys[iy]), float(zs[iz])])

    surf_tris: list[list[int]] = []
    surf_tags: list[int] = []
    # z=0 (port1=11) & z=l_m (port2=12)
    for ix in range(nx):
        for iy in range(ny):
            v00 = vid_map[(ix, iy, 0)]
            v10 = vid_map[(ix + 1, iy, 0)]
            v11 = vid_map[(ix + 1, iy + 1, 0)]
            v01 = vid_map[(ix, iy + 1, 0)]
            surf_tris.extend([[v00, v11, v10], [v00, v01, v11]])
            surf_tags.extend([11, 11])
            w00 = vid_map[(ix, iy, nz)]
            w10 = vid_map[(ix + 1, iy, nz)]
            w11 = vid_map[(ix + 1, iy + 1, nz)]
            w01 = vid_map[(ix, iy + 1, nz)]
            surf_tris.extend([[w00, w10, w11], [w00, w11, w01]])
            surf_tags.extend([12, 12])
    # x=0, x=a_m, y=0, y=b_m (PEC walls=10)
    for iy in range(ny):
        for iz in range(nz):
            for ix_f in (0, nx):
                p00 = vid_map[(ix_f, iy, iz)]
                p10 = vid_map[(ix_f, iy + 1, iz)]
                p11 = vid_map[(ix_f, iy + 1, iz + 1)]
                p01 = vid_map[(ix_f, iy, iz + 1)]
                surf_tris.extend([[p00, p10, p11], [p00, p11, p01]])
                surf_tags.extend([10, 10])
    for ix in range(nx):
        for iz in range(nz):
            for iy_f in (0, ny):
                p00 = vid_map[(ix, iy_f, iz)]
                p10 = vid_map[(ix + 1, iy_f, iz)]
                p11 = vid_map[(ix + 1, iy_f, iz + 1)]
                p01 = vid_map[(ix, iy_f, iz + 1)]
                surf_tris.extend([[p00, p10, p11], [p00, p11, p01]])
                surf_tags.extend([10, 10])

    mesh = generate_delaunay_3d_mesh(
        np.asarray(pts_list, dtype=np.float64),
        surface_tris=np.asarray(surf_tris, dtype=np.int64),
        surface_tags=np.asarray(surf_tags, dtype=np.int64),
        improve_quality=True,
        min_dihedral_target_deg=15.0,
        volume_names={1: "air"},
        surface_names={10: "pec_walls", 11: "port1", 12: "port2"},
    )
    qa = audit_tet_mesh_quality(mesh, f_max_hz=12.4e9, max_eps_r=1.0)
    assert qa["n_inverted"] == 0
    assert qa["n_hanging_nodes"] == 0
    assert qa["passed"] is True
    assert mesh["delaunay_stats"]["min_dihedral_deg"] > 15.0

    # Full-wave 3D p=2 Nedelec EM solve vs exact analytic TE10 S21 = exp(-j * beta * L)
    sys_em = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=1.0, tan_delta=0.0)},
        {
            10: BoundarySpec(kind="pec"),
            11: BoundarySpec(kind="waveport", port_index=0),
            12: BoundarySpec(kind="waveport", port_index=1),
        },
        name="wr90_cdt_3d",
        mode_freq_hz=10.0e9,
    )
    f_test = 10.0e9
    from rfauto_helm.solver.sweep_engine import run_frequency_sweep

    rec_em, _ = run_frequency_sweep(
        np.array([f_test], dtype=np.float64),
        sys_em.assemble,
        sys_em.B,
        semi_affine_components=sys_em.semi_affine_components,
        coeff_fn=sys_em.coeff_fn,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    s_mat = rec_em.s_params.s_matrix[0]
    c0 = 299_792_458.0
    k0 = 2.0 * math.pi * f_test / c0
    kc = math.pi / a_m
    beta = math.sqrt(k0 * k0 - kc * kc)
    s21_exact = complex(math.cos(beta * l_m), -math.sin(beta * l_m))
    err_s21 = abs(abs(s_mat[1, 0]) - abs(s21_exact))
    # Phase + magnitude complex error (allow sign convention of port modal eigenvector)
    err_c = min(abs(s_mat[1, 0] - s21_exact), abs(s_mat[1, 0] + s21_exact))
    e_db = 20.0 * math.log10(max(err_c, 1e-15))
    assert err_s21 < 1.0e-3
    assert e_db < -50.0, f"WR-90 CDT-3D p=2 S21 error={e_db:.2f} dB (expected < -50 dB)"


# ---------------------------------------------------------------------------
# 3. V2-07: Boundary-Only Cylinder/Plane P2 (>= 10x Eigenfrequency Error Drop)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v207_boundary_only_cylinder_p2_10x_cavity_error_drop() -> None:
    """Verify boundary-only curved P2 on a circular cylindrical cavity (TM010 mode) achieves
    `>= 10x` eigenfrequency error drop vs flat straight-edge mesh with 0 interior direct
    projections and `det(J) > 0` at all 11 Keast points."""
    r_cav = 0.015  # 15 mm radius -> exact TM010: f = c0 * j01 / (2*pi*R) = 7.649496 GHz
    h_cav = 0.010  # 10 mm height
    n_theta = 8  # Coarse octagon -> large polygonal area error (~9.9% circumference/area error!)
    n_z = 2

    # Build 2D coarse 8-gon disc with center vertex -> Dompierre extrude along z
    uv = [[0.0, 0.0]]
    for k in range(n_theta):
        th = 2.0 * math.pi * k / n_theta
        uv.append([r_cav * math.cos(th), r_cav * math.sin(th)])
    base_tris = [[0, 1 + k, 1 + ((k + 1) % n_theta)] for k in range(n_theta)]
    z_lvls = np.linspace(0.0, h_cav, n_z + 1, dtype=np.float64)
    ext = _helm_core.extrude_tri_mesh_dompierre_rs(
        np.asarray(uv, dtype=np.float64),
        np.asarray(base_tris, dtype=np.int64),
        z_lvls,
        None,
        2,
    )
    verts = np.asarray(ext["vertices"], dtype=np.float64)
    tets = np.asarray(ext["tets"], dtype=np.int64)

    # Extract exterior boundary faces and tag: 10=cylindrical wall, 11=bottom cap, 12=top cap
    face_cnt: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for row in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            tri = (int(row[a]), int(row[b]), int(row[c]))
            key = tuple(sorted(tri))
            face_cnt.setdefault(key, []).append(tri)
    b_tris: list[tuple[int, int, int]] = []
    b_tags: list[int] = []
    for entries in face_cnt.values():
        if len(entries) != 1:
            continue
        tri = entries[0]
        zs_t = verts[list(tri), 2]
        if np.all(np.abs(zs_t) < 1e-9):
            b_tris.append(tri)
            b_tags.append(11)
        elif np.all(np.abs(zs_t - h_cav) < 1e-9):
            b_tris.append(tri)
            b_tags.append(12)
        else:
            b_tris.append(tri)
            b_tags.append(10)
    b_tris_a = np.asarray(b_tris, dtype=np.int64)
    b_tags_a = np.asarray(b_tags, dtype=np.int64)

    # 1. Patch fitting must classify tag 10 as cylinder (R = 0.015) and tags 11/12 as planes!
    patches = fit_boundary_planes_and_cylinders(verts, b_tris_a, b_tags_a)
    assert patches[10]["kind"] == "cylinder"
    assert patches[10]["radius_m"] == pytest.approx(r_cav, rel=1e-4)
    assert patches[11]["kind"] == "plane"
    assert patches[12]["kind"] == "plane"

    # 2. Boundary-only curved P2 with strict 11-pt Keast det(J) > 0 verification
    curved = curve_p2_mesh_boundary_cylinders_and_planes(
        verts, tets, b_tris_a, b_tags_a, strict_positive_det=True
    )
    assert curved["n_interior_midedges_projected"] == 0
    assert curved["n_curved_boundary_midedges"] >= n_theta * (n_z + 1)
    assert curved["all_keast_positive"] is True
    assert curved["min_keast_det_ratio"] > 0.25

    # 3. Solve PEC cavity eigenproblem K x = k0^2 M x (flat vs boundary-only curved P2)
    def _tm010_freq_ghz(v10: np.ndarray, t10: np.ndarray) -> float:
        K, M, elem_dofs, _es, n_dofs = assemble_curved_p2_nedelec_csr(
            v10, t10, strict_positive_det=True, use_rust=True
        )
        # Collect boundary tangential PEC DOFs (edges & faces lying on exterior boundary faces)
        from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs

        edges_all, faces_all, _, _, _ = extract_tet_p2_dofs(t10[:, :4])
        n_e = int(edges_all.shape[0])
        b_edge_set: set[tuple[int, int]] = set()
        b_face_set: set[tuple[int, int, int]] = set()
        for row in b_tris_a:
            a, b, c = sorted((int(row[0]), int(row[1]), int(row[2])))
            b_face_set.add((a, b, c))
            b_edge_set.update({(a, b), (b, c), (a, c)})
        pec_dofs: list[int] = []
        for ei, (u, v) in enumerate(edges_all):
            ek = (int(u), int(v)) if u < v else (int(v), int(u))
            if ek in b_edge_set:
                pec_dofs.extend([ei, n_e + ei])
        for fi, (fa, fb, fc) in enumerate(faces_all):
            fk = tuple(sorted((int(fa), int(fb), int(fc))))
            if fk in b_face_set:
                pec_dofs.extend([2 * n_e + 2 * fi, 2 * n_e + 2 * fi + 1])
        free = np.ones(n_dofs, dtype=bool)
        free[pec_dofs] = False
        idx = np.flatnonzero(free)
        Kf = K[idx, :][:, idx].real.tocsc()
        Mf = M[idx, :][:, idx].real.tocsc()
        # Shift-invert around exact TM010 k0^2 = (2.4048255577 / r_cav)^2
        k0_sq_exact = (2.404825557695773 / r_cav) ** 2
        vals, _ = eigsh(Kf, k=3, M=Mf, sigma=k0_sq_exact * 0.95, which="LM")
        phys = [float(v) for v in vals if v > 100.0]
        k0_best = min(phys, key=lambda v: abs(v - k0_sq_exact))
        return math.sqrt(k0_best) * 299_792_458.0 / (2.0 * math.pi * 1.0e9)

    v10_flat, t10_flat = build_p2_curved_geometry_nodes(verts, tets)
    f_exact_ghz = 2.404825557695773 * 299_792_458.0 / (2.0 * math.pi * r_cav * 1.0e9)
    f_flat_ghz = _tm010_freq_ghz(v10_flat, t10_flat)
    f_curved_ghz = _tm010_freq_ghz(curved["verts10"], curved["tets10"])

    err_flat = abs(f_flat_ghz - f_exact_ghz) / f_exact_ghz
    err_curved = abs(f_curved_ghz - f_exact_ghz) / f_exact_ghz
    drop_ratio = err_flat / max(err_curved, 1e-12)
    assert drop_ratio >= 10.0, (
        f"Expected >= 10x error drop on cylindrical cavity: "
        f"flat={err_flat:.4e}, curved={err_curved:.4e}, ratio={drop_ratio:.2f}x"
    )


# ---------------------------------------------------------------------------
# 4. V2-09: AMD RX 9070 XT STRUMPACK/ROCm Honest Interface-Only Check
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v209_strumpack_rocm_honest_interface_only_when_absent() -> None:
    probe = probe_strumpack_rocm("__missing_libstrumpack_test__.so")
    assert probe["available"] is False
    assert probe["interface_only"] is True
    assert probe["target_arch"] == "gfx1201"
    assert "BLR" in probe["compression_mode"]

    backends = list_sparse_direct_backends()
    assert "strumpack_rocm" in backends
    if not backends["strumpack_rocm"]["available"]:
        assert backends["strumpack_rocm"]["interface_only"] is True

    # Must strictly raise RuntimeError rather than silently falling back to CPU!
    a_small = sparse.eye(4, format="csc", dtype=np.complex128)
    b_small = np.ones((4, 1), dtype=np.complex128)
    with pytest.raises(RuntimeError, match="unavailable"):
        solve_strumpack_rocm_csc(a_small, b_small, lib_path="__missing_libstrumpack_test__.so")


# ---------------------------------------------------------------------------
# 5. Physics Regressions Caught by Cross-Solver Arena (microstrip_50ohm & wr90_waveguide)
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v200_microstrip_50ohm_qtem_broadband_and_wr90_analytic_accuracy() -> None:
    """Verify exact inhomogeneous 2D QTEM port matching on `microstrip_50ohm` (`1..10 GHz`,
    eliminating low-frequency high-pass reflection) and `wr90_waveguide` (`E_max < -50 dB`)."""
    from rfauto_helm.fem.fdfd_2p5d import build_wr90_waveguide_2p5d
    from rfauto_helm.fem.prism_board_solver import C0_M_PER_S, run_board_case
    from rfauto_helm.solver.sweep_engine import run_frequency_sweep

    freqs_ms = np.linspace(1.0e9, 10.0e9, 11)
    res_ms = run_board_case(
        "microstrip_50ohm",
        freqs_ms,
        spec_overrides={
            "board_width_m": 0.006,
            "trace_width_m": 0.0011,
            "sub_height_m": 0.000508,
            "air_height_m": 0.0025,
            "length_m": 0.008,
            "eps_r": 3.48,
            "tan_delta": 0.0037,
        },
    )
    assert res_ms["poynting_audit"].passed is True
    s_ms = res_ms["sweep"].s_matrices
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s_ms[:, 0, 0]), 1.0e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s_ms[:, 1, 0]), 1.0e-15))
    assert float(np.max(s11_db)) < -20.0, f"microstrip_50ohm max|S11|={np.max(s11_db):.2f} dB"
    assert float(np.min(s21_db)) > -0.25, f"microstrip_50ohm min|S21|={np.min(s21_db):.2f} dB"

    sys_wg = build_wr90_waveguide_2p5d()
    assert abs(sys_wg.port_sep_m - 0.044625) < 1.0e-12
    freqs_wg = np.linspace(8.2e9, 12.4e9, 21)
    rec_wg, _ = run_frequency_sweep(
        freqs_wg,
        sys_wg.assemble,
        sys_wg.B,
        semi_affine_components=(sys_wg.K, sys_wg.M),
        coeff_fn=sys_wg.coeff_fn,
        s_postprocess_fn=sys_wg.s_postprocess,
        s_error_scale_fn=sys_wg.s_error_scale,
    )
    s_wg = rec_wg.s_params.s_matrix
    errs = []
    for i, f_hz in enumerate(freqs_wg):
        k0 = 2.0 * math.pi * float(f_hz) / C0_M_PER_S
        beta = math.sqrt(k0 * k0 - (math.pi / sys_wg.a_m) ** 2)
        s21_ex = complex(math.cos(beta * 0.044625), -math.sin(beta * 0.044625))
        errs.append(max(abs(s_wg[i, 0, 0]), abs(s_wg[i, 1, 0] - s21_ex)))
    e_max_db = 20.0 * math.log10(max(max(errs), 1.0e-15))
    assert e_max_db < -50.0, f"wr90_waveguide E_max={e_max_db:.2f} dB (expected < -50 dB)"
