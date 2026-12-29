"""Opt-in conformal hybrid `p=1 / p=2` H(curl) subsystem builder.

Because `rfauto-helm`'s 20-DOF `p=2` Nedelec space is strictly hierarchical (`DOFs 0..6` are the
exact order-1 Whitney edge modes, `6..12` are order-2 gradient edges, and `12..20` are order-2
face modes), dropping higher-order DOFs outside `upgrade_tets` preserves exact tangential
continuity across `p=1` / `p=2` element interfaces with zero hanging nodes!
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.fem.mesh_solver_3d import General3DPortSystem, _slice_csr_fast


@dataclass(slots=True)
class HybridSubsystem:
    """Sliced conformal `p=1 / p=2` subsystem mapped into a `General3DPortSystem`."""

    keep_aug_dofs: np.ndarray
    keep_field_free_dofs: np.ndarray
    n_order1_kept: int
    n_order2_kept: int
    n_full_dofs: int
    components: tuple[sparse.csr_matrix, ...]
    B: np.ndarray
    system: General3DPortSystem


def select_layout_p2_upgrade_tets(
    mesh: Mapping[str, Any],
    layers: Sequence[Any],
    *,
    air_buffer_m: float | None = None,
) -> np.ndarray:
    """Select tetrahedra to retain at ``p=2`` in conformal hybrid ``p=1 / p=2`` layout FEM.

    Retains ``p=2`` on:
    - All non-air dielectric layers (``eps_r > 1.05`` or non-air layer name).
    - The 1-ring vertex neighborhood of metal traces (``tri_tags == 13``), via walls
      (``tri_tags == 15``), wave/lumped ports (``{11, 12}`` or ``100 <= tag < 200``), and
      lumped RLC strips (``tag >= 200``).
    - Near-field air tetrahedra within vertical distance ``air_buffer_m`` (default ``1.5 * h_sub``)
      of any horizontal metal plane.
    Far-field uniform air-box tetrahedra remain at ``p=1`` (6 Whitney edge DOFs).
    """
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    n_tets = int(tets.shape[0])
    if n_tets == 0:
        return np.empty(0, dtype=np.int64)

    keep_mask = np.zeros(n_tets, dtype=bool)
    diel_tags = [
        int(ly.tag)
        for ly in layers
        if float(ly.eps_r) > 1.05 or "air" not in str(ly.name).lower()
    ]
    if diel_tags:
        keep_mask |= np.isin(tet_tags, np.asarray(diel_tags, dtype=np.int64))

    hot_tri_mask = (
        (tri_tags == 13)
        | (tri_tags == 15)
        | (tri_tags == 11)
        | (tri_tags == 12)
        | ((tri_tags >= 100) & (tri_tags < 200))
        | (tri_tags >= 200)
    )
    if bool(np.any(hot_tri_mask)):
        hot_verts = np.zeros(verts.shape[0], dtype=bool)
        hot_verts[tris[hot_tri_mask].ravel()] = True
        keep_mask |= np.any(hot_verts[tets], axis=1)

    metal_tri_mask = (tri_tags == 13) | (tri_tags >= 200)
    if bool(np.any(metal_tri_mask)):
        metal_ys = np.unique(
            np.round(np.mean(verts[tris[metal_tri_mask], 1], axis=1), decimals=9)
        )
        y_lo = (
            min(float(ly.y_bot_m) for ly in layers)
            if layers
            else float(np.min(verts[:, 1]))
        )
        h_sub = max(float(np.max(metal_ys)) - y_lo, 1.0e-4)
        buf = float(air_buffer_m) if air_buffer_m is not None else 1.5 * h_sub
        if buf >= 0.0:
            y_cen = np.mean(verts[tets, 1], axis=1)
            dist = np.min(np.abs(y_cen[:, np.newaxis] - metal_ys[np.newaxis, :]), axis=1)
            keep_mask |= dist <= buf

    return np.flatnonzero(keep_mask).astype(np.int64)


def select_mesh_p2_upgrade_tets(
    mesh: Mapping[str, Any],
    materials_by_tag: Mapping[int, Any],
    boundaries_by_tag: Mapping[int, Any],
    *,
    air_buffer_m: float | None = None,
) -> np.ndarray:
    """Physics-aware `p=2` upgrade selector for any tagged 3D RF mesh or archetype.

    Retains `p=2` on:
    - All dielectric/non-air volume tags (`eps_r > 1.05` or `tan_delta > 0` or `mu_r != 1`).
    - All 1-ring tetrahedra touching ports, lumped RLC, SIBC, or interior PEC surfaces.
    - For uniform waveguides/coax with no dielectric (e.g. WR-90), retains `p=2` near ports
      and irises while allowing homogeneous interior or air-box far-field tets at `p=1`.
    - For open radiating meshes (containing `abc`/`febi` tags) with dielectric substrate,
      keeps near-field air within `air_buffer_m` (default `1.5 * sub_height`) at `p=2` and
      leaves the outer air box at `p=1`.
    """
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    n_tets = int(tets.shape[0])
    if n_tets == 0:
        return np.empty(0, dtype=np.int64)

    keep_mask = np.zeros(n_tets, dtype=bool)
    diel_tags = [
        int(tag)
        for tag, mat in materials_by_tag.items()
        if (
            abs(float(getattr(mat, "eps_r", 1.0)) - 1.0) > 0.05
            or abs(float(getattr(mat, "tan_delta", 0.0))) > 0.0
            or abs(float(getattr(mat, "mu_r", 1.0)) - 1.0) > 0.05
            or bool(getattr(mat, "upml_layers", ()))
        )
    ]
    if diel_tags:
        keep_mask |= np.isin(tet_tags, np.asarray(diel_tags, dtype=np.int64))

    hot_bc_tags = [
        int(tag)
        for tag, bc in boundaries_by_tag.items()
        if str(getattr(bc, "kind", ""))
        in ("waveport", "lumped_port", "lumped_rlc", "sibc")
    ]
    has_open = any(
        str(getattr(bc, "kind", "")) in ("abc", "febi")
        for bc in boundaries_by_tag.values()
    )
    if hot_bc_tags and tris.shape[0] > 0:
        hot_mask = np.isin(tri_tags, np.asarray(hot_bc_tags, dtype=np.int64))
        if bool(np.any(hot_mask)):
            hot_verts = np.zeros(verts.shape[0], dtype=bool)
            hot_verts[tris[hot_mask].ravel()] = True
            keep_mask |= np.any(hot_verts[tets], axis=1)

    # For open radiating/microstrip meshes, also keep 1-ring of interior conductor (non-outer-box)
    # PEC triangles and near-field air cushion above substrate.
    if has_open and tris.shape[0] > 0:
        pec_tags = [
            int(tag)
            for tag, bc in boundaries_by_tag.items()
            if str(getattr(bc, "kind", "")) == "pec"
        ]
        if pec_tags:
            pec_mask = np.isin(tri_tags, np.asarray(pec_tags, dtype=np.int64))
            if bool(np.any(pec_mask)):
                pec_tris = tris[pec_mask]
                bb_min = np.min(verts, axis=0)
                bb_max = np.max(verts, axis=0)
                span = np.maximum(bb_max - bb_min, 1.0e-6)
                tri_cen = np.mean(verts[pec_tris], axis=1)
                on_outer = np.any(
                    (np.abs(tri_cen - bb_min) <= 1.0e-6 * span)
                    | (np.abs(tri_cen - bb_max) <= 1.0e-6 * span),
                    axis=1,
                )
                int_pec_tris = pec_tris[~on_outer]
                if int_pec_tris.shape[0] > 0:
                    int_verts = np.zeros(verts.shape[0], dtype=bool)
                    int_verts[int_pec_tris.ravel()] = True
                    keep_mask |= np.any(int_verts[tets], axis=1)
                    if air_buffer_m is None or air_buffer_m >= 0.0:
                        if bool(np.any(keep_mask)) and diel_tags:
                            diel_v = verts[tets[np.isin(tet_tags, np.asarray(diel_tags))]]
                            d_span = np.ptp(diel_v.reshape(-1, 3), axis=0)
                            thin_axis = int(np.argmin(d_span))
                            h_sub = max(float(d_span[thin_axis]), 1.0e-4)
                        else:
                            thin_axis = 1
                            h_sub = max(float(span[thin_axis]) * 0.1, 1.0e-4)
                        buf = float(air_buffer_m) if air_buffer_m is not None else 1.5 * h_sub
                        int_coords = np.unique(
                            np.round(np.mean(verts[int_pec_tris, thin_axis], axis=1), decimals=8)
                        )
                        t_cen = np.mean(verts[tets, thin_axis], axis=1)
                        dist = np.min(
                            np.abs(t_cen[:, np.newaxis] - int_coords[np.newaxis, :]), axis=1
                        )
                        keep_mask |= dist <= buf

    return np.flatnonzero(keep_mask).astype(np.int64)


def build_hybrid_p1_p2_subsystem(
    sys_p2: General3DPortSystem,
    upgrade_tets: np.ndarray,
    *,
    keep_port_p2: bool = True,
) -> HybridSubsystem:
    """Slice a conformal `p=1 / p=2` H(curl) subspace from a full `p=2` `General3DPortSystem`.

    - Retains ALL order-1 Whitney edge DOFs (`global_id < n_edges`) everywhere.
    - Retains ALL order-2 gradient-edge and face DOFs belonging to `upgrade_tets`.
    - Optionally retains order-2 DOFs touching nonzero port columns (`keep_port_p2=True`).
    - Retains all trailing bordered waveport scalar DOFs.
    """
    n_edges = int(np.max(sys_p2.elem_dofs[:, :6]) + 1) if sys_p2.elem_dofs.size > 0 else 0
    upg = np.asarray(upgrade_tets, dtype=np.int64).ravel()
    upg = upg[(upg >= 0) & (upg < sys_p2.n_tets)]

    keep_global = np.zeros(sys_p2.n_total_dofs, dtype=bool)
    keep_global[:n_edges] = True
    if upg.size > 0:
        hi_dofs = sys_p2.elem_dofs[upg, 6:].ravel()
        hi_dofs = hi_dofs[(hi_dofs >= 0) & (hi_dofs < sys_p2.n_total_dofs)]
        keep_global[hi_dofs] = True

    n_field = sys_p2.n_field_free_dofs
    field_keep_mask = keep_global[sys_p2.free_dofs]
    if keep_port_p2 and sys_p2.n_ports > 0:
        b_field = sys_p2.B[:n_field, :]
        port_touch = np.any(np.abs(b_field) > 0.0, axis=1)
        field_keep_mask = field_keep_mask | port_touch

    keep_field_free = np.flatnonzero(field_keep_mask).astype(np.int64)
    port_aux = np.arange(n_field, sys_p2.n_free_dofs, dtype=np.int64)
    keep_aug = np.concatenate([keep_field_free, port_aux])

    # Count order-1 vs order-2 retained field DOFs
    kept_gids = sys_p2.free_dofs[keep_field_free]
    n_o1 = int(np.sum(kept_gids < n_edges))
    n_o2 = int(kept_gids.size - n_o1)

    K_h = _slice_csr_fast(sys_p2.K, keep_aug)
    M_h = _slice_csr_fast(sys_p2.M, keep_aug)
    Mp_h = _slice_csr_fast(sys_p2.M_ports, keep_aug)
    Ma_h = _slice_csr_fast(sys_p2.M_abc, keep_aug) if sys_p2.M_abc is not None else None
    Ms_h = _slice_csr_fast(sys_p2.M_sibc, keep_aug) if sys_p2.M_sibc is not None else None
    P_h = tuple(_slice_csr_fast(pg, keep_aug) for pg in sys_p2.P_groups)
    # Propagate dispersive, CFS-PML, SIBC, RLC (parallel/series), admittance, POD & reports
    sibc_h = tuple((cond, _slice_csr_fast(mat_s, keep_aug)) for cond, mat_s in sys_p2.sibc_groups)
    rlc_h = tuple(
        (inv_r, inv_l, c_f, _slice_csr_fast(mat_r, keep_aug))
        for inv_r, inv_l, c_f, mat_r in sys_p2.rlc_groups
    )
    rlc_series_h = tuple(
        (rs, ls, cs, hw, _slice_csr_fast(mat_rs, keep_aug))
        for rs, ls, cs, hw, mat_rs in getattr(sys_p2, "rlc_series_groups", ())
    )
    admittance_h = tuple(
        (yfn, hw, _slice_csr_fast(mat_y, keep_aug))
        for yfn, hw, mat_y in getattr(sys_p2, "admittance_groups", ())
    )
    disp_h = tuple((dmod, _slice_csr_fast(mat_d, keep_aug)) for dmod, mat_d in sys_p2.disp_groups)
    pml_h = tuple(
        (fn_q, _slice_csr_fast(mat_p, keep_aug)) for fn_q, mat_p in sys_p2.pml_eim_components
    )
    apod_h = tuple(
        (fn_p, _slice_csr_fast(mat_a, keep_aug)) for fn_p, mat_a in sys_p2.affine_pod_components
    )
    B_h = np.ascontiguousarray(sys_p2.B[keep_aug, :], dtype=np.complex128)

    # Remap FE-BI coupler (order-1 RWG edges remain in keep_field_free!) if present
    febi_h: Any | None = None
    orig_febi = getattr(sys_p2, "febi_coupler", None)
    if orig_febi is not None:
        old_to_new = np.full(sys_p2.n_free_dofs, -1, dtype=np.int64)
        old_to_new[keep_aug] = np.arange(keep_aug.size, dtype=np.int64)
        mapped_b = old_to_new[np.asarray(orig_febi.b_p1_free, dtype=np.int64)]
        valid_rwg = mapped_b >= 0
        if bool(np.all(valid_rwg)):
            from rfauto_helm.radiation.febi_aca import FEBIBoundaryCoupler

            febi_h = FEBIBoundaryCoupler(
                orig_febi.rwg_topo,
                np.asarray(orig_febi.active_rwg, dtype=np.int64),
                mapped_b,
                _slice_csr_fast(orig_febi.M_abc_equiv, keep_aug),
                int(keep_aug.size),
                tol=float(getattr(orig_febi, "tol", 1e-5)),
                eta=float(getattr(orig_febi, "eta", 0.8)),
                leaf_size=int(getattr(orig_febi, "leaf_size", 24)),
                enable_h2=bool(getattr(orig_febi, "enable_h2", True)),
            )

    hyb_sys = General3DPortSystem(
        name=f"{sys_p2.name}_hybrid_hp",
        order=2,
        n_total_dofs=sys_p2.n_total_dofs,
        n_free_dofs=int(keep_aug.size),
        n_tets=sys_p2.n_tets,
        n_ports=sys_p2.n_ports,
        K=K_h,
        M=M_h,
        M_ports=Mp_h,
        M_abc=Ma_h,
        M_sibc=Ms_h,
        B=B_h,
        port_eps_eff=sys_p2.port_eps_eff.copy(),
        port_betas_ref=sys_p2.port_betas_ref.copy(),
        port_mode_freq_hz=sys_p2.port_mode_freq_hz,
        port_z_refs=sys_p2.port_z_refs.copy(),
        free_dofs=sys_p2.free_dofs[keep_field_free],
        vertices=sys_p2.vertices,
        tets=sys_p2.tets,
        elem_dofs=sys_p2.elem_dofs,
        elem_signs=sys_p2.elem_signs,
        eps_diag=sys_p2.eps_diag,
        inv_mu_diag=sys_p2.inv_mu_diag,
        eps_diag_static=sys_p2.eps_diag_static,
        inv_mu_diag_static=sys_p2.inv_mu_diag_static,
        sibc_sigma=sys_p2.sibc_sigma,
        n_field_free_dofs=int(keep_field_free.size),
        port_dispersion=list(sys_p2.port_dispersion),
        port_group_indices=list(sys_p2.port_group_indices),
        P_groups=P_h,
        port_is_lumped=tuple(sys_p2.port_is_lumped),
        port_deembed_m=tuple(sys_p2.port_deembed_m),
        port_renorm_enabled=tuple(sys_p2.port_renorm_enabled),
        sibc_groups=sibc_h,
        rlc_groups=rlc_h,
        rlc_series_groups=rlc_series_h,
        admittance_groups=admittance_h,
        port_mode_reports=tuple(getattr(sys_p2, "port_mode_reports", ())),
        disp_groups=disp_h,
        pml_eim_components=pml_h,
        affine_pod_ports=bool(sys_p2.affine_pod_ports),
        affine_pod_components=apod_h,
        febi_coupler=febi_h,
    )
    return HybridSubsystem(
        keep_aug_dofs=keep_aug,
        keep_field_free_dofs=keep_field_free,
        n_order1_kept=n_o1,
        n_order2_kept=n_o2,
        n_full_dofs=sys_p2.n_free_dofs,
        components=hyb_sys.semi_affine_components,
        B=B_h,
        system=hyb_sys,
    )


__all__ = [
    "HybridSubsystem",
    "build_hybrid_p1_p2_subsystem",
    "select_layout_p2_upgrade_tets",
    "select_mesh_p2_upgrade_tets",
]
