"""Advanced clean-room 3D RF device testbeds (`Mushroom` metamaterial BPF & `SIW` cavity filter).

Built strictly on top of ``mesh_solver_3d.build_general_3d_fem_from_tagged_mesh`` with matching
2D ``p=2`` waveports and zero commercial/GPL dependencies.
"""

from __future__ import annotations

import numpy as np

from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    General3DPortSystem,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box


def build_mushroom_metamaterial_bpf_3d_fem(
    *,
    w_cav_m: float = 0.0040,
    h_cav_m: float = 0.0020,
    sub_h_m: float = 0.000508,
    length_m: float = 0.012,
    eps_r_sub: float = 3.66,
    tan_delta_sub: float = 0.0037,
    nx: int = 4,
    ny_sub: int = 1,
    ny_air: int = 1,
    nz: int = 6,
    mode_freq_hz: float = 15.0e9,
    port_freq_range_hz: tuple[float, float] = (8.0e9, 22.0e9),
    via_radius_m: float = 0.0,
    copper_thickness_m: float = 0.0,
) -> tuple[General3DPortSystem, list[np.ndarray]]:
    """Build a 3D shielded mushroom-type metamaterial BPF with vertical shorting-via pixels.

    Fixes M1: collects BOTH edge DOFs AND `p=2` face DOFs on every mushroom patch triangle,
    and optionally supports finite-radius metallic prism vias (`via_radius_m > 0`) and finite
    solid copper patch thickness (`copper_thickness_m > 0`).
    """
    xs = np.linspace(0.0, w_cav_m, nx + 1)
    if copper_thickness_m > 0.0 and sub_h_m + copper_thickness_m < h_cav_m:
        ys = np.concatenate(
            [
                np.linspace(0.0, sub_h_m, ny_sub + 1)[:-1],
                np.array([sub_h_m], dtype=np.float64),
                np.linspace(sub_h_m + copper_thickness_m, h_cav_m, ny_air + 1),
            ]
        )
    else:
        ys = np.concatenate(
            [
                np.linspace(0.0, sub_h_m, ny_sub + 1)[:-1],
                np.linspace(sub_h_m, h_cav_m, ny_air + 1),
            ]
        )
    zs = np.linspace(0.0, length_m, nz + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    yc = verts[tets, 1].mean(axis=1)
    tet_tags = np.where(yc < sub_h_m, 2, 1).astype(np.int64)

    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_int: set[tuple[int, int, int]] = set()
    w_feed = 0.5 * w_cav_m
    x_fl = 0.5 * (w_cav_m - w_feed)
    x_fr = x_fl + w_feed
    z_f = length_m / nz
    y_patch_top = sub_h_m + max(float(copper_thickness_m), 0.0)

    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2] - 0.0) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pt[:, 2] - length_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - w_cav_m) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - h_cav_m) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(10)
            elif (
                (
                    np.all(np.abs(pt[:, 1] - sub_h_m) <= tol)
                    or (copper_thickness_m > 0.0 and np.all(np.abs(pt[:, 1] - y_patch_top) <= tol))
                )
                and np.all(pt[:, 0] >= x_fl - tol)
                and np.all(pt[:, 0] <= x_fr + tol)
                and (np.all(pt[:, 2] <= z_f + tol) or np.all(pt[:, 2] >= length_m - z_f - tol))
            ):
                key = tuple(sorted(tri))
                if key not in seen_int:
                    seen_int.add((key[0], key[1], key[2]))
                    tris_list.append(tri)
                    tags_list.append(13)

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }
    mats = {
        1: MaterialSpec(eps_r=1.0),
        2: MaterialSpec(eps_r=eps_r_sub, tan_delta=tan_delta_sub),
    }
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    sys_obj = build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name="mushroom_metamaterial_bpf_3d",
        mode_freq_hz=mode_freq_hz,
        port_freq_range_hz=port_freq_range_hz,
    )

    # Identify two tunable mushroom cell groups (top patch edges + p=2 faces + vertical via)
    edges, faces, _, _, _ = extract_tet_p2_dofs(tets)
    n_edges = int(edges.shape[0])
    free_map = {int(g): loc for loc, g in enumerate(sys_obj.free_dofs)}
    cell_groups: dict[int, set[int]] = {0: set(), 1: set()}
    z_mid = 0.5 * length_m
    via_centers = [(0.5 * w_cav_m, 0.5 * z_mid), (0.5 * w_cav_m, 0.5 * (z_mid + length_m))]
    r_via = max(float(via_radius_m), 0.0)

    for ei in range(n_edges):
        pu, pv = verts[int(edges[ei, 0])], verts[int(edges[ei, 1])]
        mid = 0.5 * (pu + pv)
        if mid[2] <= z_f + tol or mid[2] >= length_m - z_f - tol:
            continue
        if mid[0] <= tol or mid[0] >= w_cav_m - tol:
            continue
        cid = 0 if mid[2] < z_mid else 1
        vcx, vcz = via_centers[cid]
        is_patch = (
            (abs(pu[1] - sub_h_m) <= tol and abs(pv[1] - sub_h_m) <= tol)
            or (
                copper_thickness_m > 0.0
                and pu[1] >= sub_h_m - tol
                and pv[1] >= sub_h_m - tol
                and pu[1] <= y_patch_top + tol
                and pv[1] <= y_patch_top + tol
            )
        )
        if r_via > 0.0:
            is_via = (
                max(pu[1], pv[1]) <= sub_h_m + tol
                and abs(mid[0] - vcx) <= r_via + tol
                and abs(mid[2] - vcz) <= r_via + tol
            )
        else:
            is_via = (
                abs(pu[0] - pv[0]) <= tol
                and abs(pu[2] - pv[2]) <= tol
                and min(pu[1], pv[1]) <= tol
                and max(pu[1], pv[1]) <= sub_h_m + tol
            )
        if not (is_patch or is_via):
            continue
        if ei not in free_map:
            continue
        cell_groups[cid].add(free_map[ei])
        if (n_edges + ei) in free_map:
            cell_groups[cid].add(free_map[n_edges + ei])

    # Include ALL p=2 face DOFs on mushroom top patches & finite-radius via walls (M1 fix!)
    for fi in range(faces.shape[0]):
        tri_v = verts[faces[fi]]
        cen = tri_v.mean(axis=0)
        if cen[2] <= z_f + tol or cen[2] >= length_m - z_f - tol:
            continue
        if cen[0] <= tol or cen[0] >= w_cav_m - tol:
            continue
        cid = 0 if cen[2] < z_mid else 1
        vcx, vcz = via_centers[cid]
        is_patch_f = np.all(np.abs(tri_v[:, 1] - sub_h_m) <= tol) or (
            copper_thickness_m > 0.0
            and np.all(tri_v[:, 1] >= sub_h_m - tol)
            and np.all(tri_v[:, 1] <= y_patch_top + tol)
        )
        is_via_f = (
            r_via > 0.0
            and np.all(tri_v[:, 1] <= sub_h_m + tol)
            and np.all(np.abs(tri_v[:, 0] - vcx) <= r_via + tol)
            and np.all(np.abs(tri_v[:, 2] - vcz) <= r_via + tol)
        )
        if not (is_patch_f or is_via_f):
            continue
        g0 = 2 * n_edges + 2 * fi
        if g0 in free_map:
            cell_groups[cid].add(free_map[g0])
        if (g0 + 1) in free_map:
            cell_groups[cid].add(free_map[g0 + 1])

    groups = [np.array(sorted(s), dtype=np.int64) for s in cell_groups.values() if s]
    return sys_obj, groups


def build_siw_cavity_filter_3d_fem(
    *,
    w_siw_m: float = 0.012,
    sub_h_m: float = 0.000508,
    length_m: float = 0.020,
    eps_r_sub: float = 3.66,
    tan_delta_sub: float = 0.0037,
    nx: int = 6,
    ny: int = 1,
    nz: int = 8,
    mode_freq_hz: float = 10.0e9,
    port_freq_range_hz: tuple[float, float] = (8.0e9, 13.0e9),
) -> General3DPortSystem:
    """Build a 3D Substrate Integrated Waveguide (SIW) cavity filter with interior iris baffles."""
    xs = np.linspace(0.0, w_siw_m, nx + 1)
    ys = np.linspace(0.0, sub_h_m, ny + 1)
    zs = np.linspace(0.0, length_m, nz + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    tet_tags = np.full(tets.shape[0], 1, dtype=np.int64)

    tol = 1e-9
    tris_list: list[list[int]] = []
    tags_list: list[int] = []
    seen_iris: set[tuple[int, int, int]] = set()
    z_i1 = length_m * 0.25
    z_i2 = length_m * 0.75
    w_ap = w_siw_m * 0.34
    x_al = 0.5 * (w_siw_m - w_ap)
    x_ar = x_al + w_ap

    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            pt = verts[tri]
            if np.all(np.abs(pt[:, 2] - 0.0) <= tol):
                tris_list.append(tri)
                tags_list.append(11)
            elif np.all(np.abs(pt[:, 2] - length_m) <= tol):
                tris_list.append(tri)
                tags_list.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - w_siw_m) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - sub_h_m) <= tol)
            ):
                tris_list.append(tri)
                tags_list.append(10)
            elif (
                np.all(np.abs(pt[:, 2] - z_i1) <= tol)
                or np.all(np.abs(pt[:, 2] - z_i2) <= tol)
            ) and (np.all(pt[:, 0] <= x_al + tol) or np.all(pt[:, 0] >= x_ar - tol)):
                key = tuple(sorted(tri))
                if key not in seen_iris:
                    seen_iris.add((key[0], key[1], key[2]))
                    tris_list.append(tri)
                    tags_list.append(13)

    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_list, dtype=np.int64),
        "tri_tags": np.asarray(tags_list, dtype=np.int64),
    }
    mats = {1: MaterialSpec(eps_r=eps_r_sub, tan_delta=tan_delta_sub)}
    bcs = {
        10: BoundarySpec(kind="pec"),
        13: BoundarySpec(kind="pec"),
        11: BoundarySpec(kind="waveport", port_index=0, port_axis_dir=(0.0, 1.0, 0.0)),
        12: BoundarySpec(kind="waveport", port_index=1, port_axis_dir=(0.0, 1.0, 0.0)),
    }
    return build_general_3d_fem_from_tagged_mesh(
        mesh,
        mats,
        bcs,
        name="siw_cavity_filter_3d",
        mode_freq_hz=mode_freq_hz,
        port_freq_range_hz=port_freq_range_hz,
    )


__all__ = [
    "build_mushroom_metamaterial_bpf_3d_fem",
    "build_siw_cavity_filter_3d_fem",
]
