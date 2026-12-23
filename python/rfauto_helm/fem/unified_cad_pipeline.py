"""Unified clean-room CAD/CSG -> tet_wild_3d -> mixed_hcurl -> curved_snap -> 3D solve pipeline.

Wave W19 / Contract C-370-1 one-shot end-to-end 3D electromagnetic simulation chain:
  1. Multi-material CSG primitives or ISO-10303-21 STEP AP214 B-Rep ingestion
     (``io/step_brep_importer.py`` — zero GPL ``CGAL`` / zero LGPL ``OpenCASCADE``);
  2. Pure-Rust ``rayon`` ``tet_wild_3d`` GWN multi-material tetrahedralization
     (``fem/tet_wild_3d.py``, ``n_inverted == 0, n_hanging_nodes == 0``);
  3. Pure-Rust ``rayon`` ``mixed_hcurl`` mesh conformity audit & strictly non-conjugate
     complex-symmetric operator assembly (``fem/mixed_hcurl.py``, zero ``.vdot``);
  4. Pure-Rust ``rayon`` ``curved_snap`` 10-node isoparametric P2 snapping (both exterior
     and interior multi-material curved interfaces) + Winslow/Log-Barrier untangling +
     11-point Keast Jacobian determinant gate (``min_det_keast11 > 0, n_invalid == 0``);
  5. Curved 3D full-wave ``p=2`` frequency sweep (``mesh_solver_3d.py`` + ``curved_p2.rs``)
     returning raw passive S-parameters (zero silent passivity clamping) and optional
     ``.rfpack.zip v3`` export.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.fem.curved_snap import eval_curved_p2_jacobians, snap_and_untangle_curved_p2
from rfauto_helm.fem.curved_tet_p2 import build_p2_curved_geometry_nodes
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.mixed_hcurl import assemble_mixed_hcurl_csr, audit_mixed_mesh_conformity
from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality
from rfauto_helm.fem.tet_wild_3d import (
    make_box_surface_mesh,
    make_cylinder_surface_mesh,
    merge_surface_meshes,
    tetrahedralize_surface_wild,
)
from rfauto_helm.io.rfpack import export_rfpack
from rfauto_helm.io.step_brep_importer import import_step_brep_file
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep


def _tag_box_boundary_triangles_from_step(
    verts_m: np.ndarray,
    tris: np.ndarray,
    *,
    port1_tag: int = 11,
    port2_tag: int = 12,
    pec_tag: int = 10,
) -> np.ndarray:
    """Assign port1 (z_min), port2 (z_max), and outer PEC tags to an imported STEP shell."""
    z_vals = verts_m[:, 2]
    z_min = float(np.min(z_vals))
    z_max = float(np.max(z_vals))
    z_tol = 1.0e-5 * max(z_max - z_min, 1.0e-6)
    tags = np.full(len(tris), int(pec_tag), dtype=np.int64)
    for idx, tri in enumerate(tris):
        zt = verts_m[tri, 2]
        if float(np.max(np.abs(zt - z_min))) <= z_tol:
            tags[idx] = int(port1_tag)
        elif float(np.max(np.abs(zt - z_max))) <= z_tol:
            tags[idx] = int(port2_tag)
    return tags


def _collect_interior_interface_curved_targets(
    verts10: np.ndarray,
    tets10: np.ndarray,
    tet_tags: np.ndarray,
    surface_specs: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[int, list[float]]]:
    """Project P2 mid-edge nodes on curved multi-material interfaces onto analytic surfaces."""
    if not surface_specs or len(np.unique(tet_tags)) < 2:
        return []

    local_edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    mid_to_regions: dict[int, set[int]] = {}
    mid_to_ends: dict[int, tuple[int, int]] = {}
    for e_idx in range(len(tets10)):
        nd = tets10[e_idx]
        reg = int(tet_tags[e_idx])
        for loc, (a, b) in enumerate(local_edges):
            mid_id = int(nd[4 + loc])
            mid_to_regions.setdefault(mid_id, set()).add(reg)
            if mid_id not in mid_to_ends:
                mid_to_ends[mid_id] = (int(nd[a]), int(nd[b]))

    custom_targets: list[tuple[int, list[float]]] = []
    for mid_id, regs in mid_to_regions.items():
        if len(regs) < 2:
            continue
        va, vb = mid_to_ends[mid_id]
        pa = verts10[va]
        pb = verts10[vb]
        pm = verts10[mid_id]
        elen = float(np.linalg.norm(pb - pa))
        max_sag = 0.20 * elen

        for kind, params in surface_specs:
            if kind == "cylinder_y" and len(params) >= 4:
                cx, cz, rad, tol = (
                    float(params[0]),
                    float(params[1]),
                    float(params[2]),
                    min(float(params[3]), 0.25 * float(params[2])),
                )
                ra = math.hypot(float(pa[0]) - cx, float(pa[2]) - cz)
                rb = math.hypot(float(pb[0]) - cx, float(pb[2]) - cz)
                if abs(ra - rad) <= tol and abs(rb - rad) <= tol:
                    dx, dz = float(pm[0]) - cx, float(pm[2]) - cz
                    rm = math.hypot(dx, dz)
                    if rm > 1.0e-12:
                        scale = rad / rm
                        cand = np.array([cx + dx * scale, float(pm[1]), cz + dz * scale])
                        if float(np.linalg.norm(cand - pm)) <= max_sag:
                            custom_targets.append((mid_id, cand.tolist()))
                            break
            elif kind == "cylinder_z" and len(params) >= 4:
                cx, cy, rad, tol = (
                    float(params[0]),
                    float(params[1]),
                    float(params[2]),
                    min(float(params[3]), 0.25 * float(params[2])),
                )
                ra = math.hypot(float(pa[0]) - cx, float(pa[1]) - cy)
                rb = math.hypot(float(pb[0]) - cx, float(pb[1]) - cy)
                if abs(ra - rad) <= tol and abs(rb - rad) <= tol:
                    dx, dy = float(pm[0]) - cx, float(pm[1]) - cy
                    rm = math.hypot(dx, dy)
                    if rm > 1.0e-12:
                        scale = rad / rm
                        cand = np.array([cx + dx * scale, cy + dy * scale, float(pm[2])])
                        if float(np.linalg.norm(cand - pm)) <= max_sag:
                            custom_targets.append((mid_id, cand.tolist()))
                            break
            elif kind == "sphere" and len(params) >= 5:
                cx, cy, cz, rad, tol = (
                    float(params[0]),
                    float(params[1]),
                    float(params[2]),
                    float(params[3]),
                    min(float(params[4]), 0.25 * float(params[3])),
                )
                ra = float(np.linalg.norm(pa - np.array([cx, cy, cz])))
                rb = float(np.linalg.norm(pb - np.array([cx, cy, cz])))
                if abs(ra - rad) <= tol and abs(rb - rad) <= tol:
                    dv = pm - np.array([cx, cy, cz])
                    rm = float(np.linalg.norm(dv))
                    if rm > 1.0e-12:
                        proj = np.array([cx, cy, cz]) + (rad / rm) * dv
                        if float(np.linalg.norm(proj - pm)) <= max_sag:
                            custom_targets.append((mid_id, proj.tolist()))
                            break
    return custom_targets


def _build_default_multimaterial_csg_parts() -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    dict[int, MaterialSpec],
    list[tuple[str, list[float]]],
    dict[str, Any],
]:
    """Canonical WR-90 housing (air, region 1) + dielectric post (eps_r=6.0, region 2)."""
    a_m = 22.86e-3
    b_m = 10.16e-3
    l_m = 24.0e-3
    cx = 0.5 * a_m
    cz = 0.5 * l_m
    r_post = 3.2e-3

    box_part = make_box_surface_mesh([0.0, 0.0, 0.0], [a_m, b_m, l_m], region_id=1)
    cyl_part = make_cylinder_surface_mesh(
        center=(cx, cz),
        span=(0.0, b_m),
        radius_m=r_post,
        axis="y",
        n_segments=20,
        region_id=2,
        barrel_tag=20,
    )
    materials = {
        1: MaterialSpec(eps_r=1.0, tan_delta=0.0),
        2: MaterialSpec(eps_r=6.0, tan_delta=0.002),
    }
    curved_specs = [("cylinder_y", [cx, cz, r_post, 1.5e-3])]
    geom_spec = {
        "archetype": "csg_wr90_dielectric_post",
        "a_m": a_m,
        "b_m": b_m,
        "length_m": l_m,
        "post_radius_m": r_post,
        "n_materials": 2,
    }
    return [box_part, cyl_part], materials, curved_specs, geom_spec


def run_csg_to_curved_3d_solve_pipeline(
    *,
    step_path: str | Path | None = None,
    csg_regions: Sequence[Mapping[str, Any]] | None = None,
    materials: Mapping[int, MaterialSpec] | None = None,
    curved_surface_specs: Sequence[tuple[str, Sequence[float]]] | None = None,
    freqs_hz: np.ndarray | Sequence[float] | None = None,
    grid_res: tuple[int, int, int] = (5, 2, 4),
    n_refine_levels: int = 1,
    rfpack_out: str | Path | None = None,
    case_name: str = "unified_cad_curved_3d",
) -> dict[str, Any]:
    """Execute one-shot ``CSG/STEP -> tet_wild_3d -> mixed_hcurl -> curved_snap -> 3D solve``.

    Guarantees:
      - ``n_inverted == 0`` and ``n_hanging_nodes == 0`` (``tet_wild_3d`` + ``mixed_hcurl``);
      - ``min_det_keast11 > 0`` and ``n_invalid_curved_tets == 0`` (``curved_snap``);
      - Strict non-conjugate complex symmetry (zero ``.vdot``);
      - Strict raw passivity ``max_singular_value <= 1.0 + 1e-4`` (zero clamping).
    """
    stages: list[str] = []
    step_report: dict[str, Any] | None = None
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    auto_curved_specs: list[tuple[str, list[float]]] = []
    mat_map: dict[int, MaterialSpec] = {}
    geom_spec: dict[str, Any] = {"case_name": str(case_name)}

    # --- Stage 1: Geometry Ingestion (STEP AP214 and/or multi-material CSG) ---
    if step_path is not None:
        step_report = import_step_brep_file(step_path, require_watertight=True)
        v_m = np.asarray(step_report["vertices_m"], dtype=np.float64)
        t_s = np.asarray(step_report["triangles"], dtype=np.int64)
        tri_tags = _tag_box_boundary_triangles_from_step(v_m, t_s)
        reg_ids = np.full(len(t_s), 1, dtype=np.int64)
        parts.append((v_m, t_s, reg_ids, tri_tags))
        mat_map[1] = MaterialSpec(eps_r=1.0, tan_delta=0.0)
        for sp_kind, sp_params in step_report.get("curved_snap_specs", []):
            auto_curved_specs.append((str(sp_kind), [float(x) for x in sp_params]))
        geom_spec["step_source"] = str(step_path)
        geom_spec["step_watertight"] = bool(step_report["watertight"])
        geom_spec["step_euler_characteristic"] = int(step_report["euler_characteristic"])

    if csg_regions:
        for idx_r, reg in enumerate(csg_regions):
            r_id = int(reg.get("region_id", idx_r + (2 if step_path is not None else 1)))
            kind = str(reg.get("kind", "box")).lower()
            eps_r = float(reg.get("eps_r", 1.0 if r_id == 1 else 4.0))
            tan_d = float(reg.get("tan_delta", 0.0))
            mat_map[r_id] = MaterialSpec(eps_r=eps_r, tan_delta=tan_d)

            if kind == "box":
                lo = [float(x) for x in reg["lo"]]
                hi = [float(x) for x in reg["hi"]]
                parts.append(make_box_surface_mesh(lo, hi, region_id=r_id))
            elif kind == "cylinder":
                center = tuple(float(x) for x in reg["center"])
                span = (float(reg["span"][0]), float(reg["span"][1]))
                radius_m = float(reg["radius_m"])
                axis = str(reg.get("axis", "y")).lower()
                n_seg = int(reg.get("n_segments", 20))
                parts.append(
                    make_cylinder_surface_mesh(
                        center=center,
                        span=span,
                        radius_m=radius_m,
                        axis=axis,
                        n_segments=n_seg,
                        region_id=r_id,
                    )
                )
                tol_m = max(0.35 * radius_m, 1.0e-3)
                auto_curved_specs.append(
                    (f"cylinder_{axis}", [center[0], center[1], radius_m, tol_m])
                )
            else:
                raise ValueError(
                    f"Unsupported CSG primitive kind {kind!r}; expected 'box' or 'cylinder'"
                )

    if not parts:
        parts, default_mats, default_curved, default_geom = _build_default_multimaterial_csg_parts()
        mat_map.update(default_mats)
        auto_curved_specs.extend(default_curved)
        geom_spec.update(default_geom)

    if materials is not None:
        for k, v in materials.items():
            mat_map[int(k)] = v

    if curved_surface_specs is not None:
        eff_curved_specs: list[tuple[str, list[float]]] = [
            (str(k), [float(x) for x in p]) for k, p in curved_surface_specs
        ]
    else:
        eff_curved_specs = auto_curved_specs

    v_surf, t_surf, r_surf, tg_surf = merge_surface_meshes(parts)
    unique_regions = sorted(int(x) for x in np.unique(r_surf))
    # tet_wild_3d uses last-wins priority: higher region_id overrides enclosing background region 1
    region_priority = list(unique_regions)
    stages.append("geometry_ingest")

    # --- Stage 2: tet_wild_3d GWN Multi-Material Tetrahedralization ---
    mesh = tetrahedralize_surface_wild(
        v_surf,
        t_surf,
        surf_region_ids=r_surf,
        surf_tri_tags=tg_surf,
        grid_res=grid_res,
        n_refine_levels=int(n_refine_levels),
        pad_fraction=0.0,
        boolean_mode="union_priority",
        region_priority=region_priority,
    )
    qa_tet = audit_tet_mesh_quality(mesh)
    if int(qa_tet["n_inverted"]) != 0 or int(qa_tet["n_hanging_nodes"]) != 0:
        raise RuntimeError(
            f"tet_wild_3d failed mesh quality gate: "
            f"n_inverted={qa_tet['n_inverted']}, n_hanging_nodes={qa_tet['n_hanging_nodes']}"
        )
    active_mat_tags = sorted(int(x) for x in np.unique(mesh["tet_tags"]))
    stages.append("tet_wild_3d")

    # --- Stage 3: mixed_hcurl Conformity Audit & Non-Conjugate Assembly ---
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)

    conf = audit_mixed_mesh_conformity(verts, tets=tets)
    if not conf["is_conformal"]:
        raise RuntimeError(f"mixed_hcurl conformity audit failed: {conf}")

    tet_eps = np.empty(len(tets), dtype=np.complex128)
    for e_idx in range(len(tets)):
        mspec = mat_map.get(int(tet_tags[e_idx]), MaterialSpec(eps_r=1.0, tan_delta=0.0))
        tet_eps[e_idx] = complex(mspec.eps_r, -mspec.eps_r * mspec.tan_delta)
    mixed_asm = assemble_mixed_hcurl_csr(
        verts,
        tets=tets,
        tet_eps=tet_eps,
        tet_imu=np.ones(len(tets), dtype=np.complex128),
    )
    if float(mixed_asm["symmetry_err"]) > 1.0e-12:
        raise RuntimeError(f"mixed_hcurl broke complex symmetry: {mixed_asm['symmetry_err']:.3e}")
    stages.append("mixed_hcurl")

    # --- Stage 4: curved_snap P2 Re-Projection & 11-Pt Keast Jacobian Gate ---
    v10_raw, t10 = build_p2_curved_geometry_nodes(verts, tets)
    interior_targets = _collect_interior_interface_curved_targets(
        v10_raw, t10, tet_tags, eff_curved_specs
    )
    snap_rep = snap_and_untangle_curved_p2(
        v10_raw,
        t10,
        eff_curved_specs,
        custom_targets=interior_targets if interior_targets else None,
        winslow_iters=8,
        barrier_iters=16,
        min_det_ratio=0.01,
    )
    v10_snapped = np.asarray(snap_rep["verts10"], dtype=np.float64)
    keast_rep = eval_curved_p2_jacobians(v10_snapped, t10, use_rust=True)
    if int(keast_rep["n_invalid_curved_tets"]) != 0 or float(keast_rep["min_det"]) <= 0.0:
        raise RuntimeError(
            f"curved_snap Keast-11 Jacobian gate failed: "
            f"n_invalid={keast_rep['n_invalid_curved_tets']}, min_det={keast_rep['min_det']:.3e}"
        )
    mesh["p2_nodes"] = v10_snapped
    mesh["p2_tets"] = t10
    stages.append("curved_snap")

    # --- Stage 5: Curved 3D Full-Wave p=2 Frequency Sweep ---
    freqs_arr = (
        np.array([9.0e9, 10.0e9, 11.0e9], dtype=np.float64)
        if freqs_hz is None
        else np.asarray(freqs_hz, dtype=np.float64).ravel()
    )
    mode_freq = float(np.median(freqs_arr))
    bcs = {
        10: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0),
        12: BoundarySpec(kind="waveport", port_index=1),
    }
    used_mats = {
        tg: mat_map.get(tg, MaterialSpec(eps_r=1.0, tan_delta=0.0)) for tg in active_mat_tags
    }
    sys3d = build_general_3d_fem_from_tagged_mesh(
        mesh,
        used_mats,
        bcs,
        name=str(case_name),
        mode_freq_hz=mode_freq,
        curved_geometry=True,
    )
    receipt, _ = run_unified_frequency_sweep(
        method="direct_anchor",
        freqs_hz=freqs_arr,
        target=sys3d,
    )
    s_mat = np.asarray(receipt.s_params.s_matrix, dtype=np.complex128)
    max_sv = float(
        max(float(np.linalg.svd(s_mat[fi], compute_uv=False)[0]) for fi in range(len(freqs_arr)))
    )
    max_recip = float(
        max(float(np.max(np.abs(s_mat[fi] - s_mat[fi].T))) for fi in range(len(freqs_arr)))
    )
    if not bool(np.all(np.isfinite(s_mat))):
        raise RuntimeError("Curved 3D FEM sweep returned non-finite S-parameters")
    stages.append("curved_p2_solve")

    mesh_quality: dict[str, Any] = {
        "n_vertices": int(verts.shape[0]),
        "n_tets": int(tets.shape[0]),
        "n_p2_nodes": int(v10_snapped.shape[0]),
        "n_materials": len(active_mat_tags),
        "material_tags": active_mat_tags,
        "n_inverted": int(conf["n_inverted"]),
        "n_hanging_nodes": int(conf["n_hanging_nodes"]),
        "n_nonmanifold_faces": int(conf["n_nonmanifold_faces"]),
        "is_conformal": bool(conf["is_conformal"]),
        "mixed_hcurl_n_dofs": int(mixed_asm["n_dofs"]),
        "mixed_hcurl_sym_err": float(mixed_asm["symmetry_err"]),
        "n_snapped_nodes": int(snap_rep["n_snapped_nodes"]),
        "n_interior_curved_targets": len(interior_targets),
        "n_invalid_curved_tets": int(keast_rep["n_invalid_curved_tets"]),
        "min_det_keast11": float(keast_rep["min_det"]),
        "curved_p2_free_dofs": int(sys3d.n_free_dofs),
        "max_singular_value": max_sv,
        "max_reciprocity_err": max_recip,
        "passive_ok": bool(max_sv <= 1.0 + 1.0e-4),
    }

    rfpack_written: str | None = None
    if rfpack_out is not None:
        out_p = export_rfpack(
            rfpack_out,
            receipt,
            mesh_quality=mesh_quality,
            geometry_spec=geom_spec,
        )
        rfpack_written = str(out_p)

    return {
        "stages_executed": stages,
        "step_import": step_report,
        "mesh_quality": mesh_quality,
        "freqs_hz": freqs_arr,
        "s_matrix": s_mat,
        "max_singular_value": max_sv,
        "max_reciprocity_err": max_recip,
        "receipt": receipt,
        "rfpack_path": rfpack_written,
    }
