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
    # P0-16: Propagate dispersive, CFS-PML, SIBC, RLC, Affine-POD, and port metadata cleanly!
    sibc_h = tuple((cond, _slice_csr_fast(mat_s, keep_aug)) for cond, mat_s in sys_p2.sibc_groups)
    rlc_h = tuple(
        (inv_r, inv_l, c_f, _slice_csr_fast(mat_r, keep_aug))
        for inv_r, inv_l, c_f, mat_r in sys_p2.rlc_groups
    )
    disp_h = tuple((dmod, _slice_csr_fast(mat_d, keep_aug)) for dmod, mat_d in sys_p2.disp_groups)
    pml_h = tuple(
        (fn_q, _slice_csr_fast(mat_p, keep_aug)) for fn_q, mat_p in sys_p2.pml_eim_components
    )
    apod_h = tuple(
        (fn_p, _slice_csr_fast(mat_a, keep_aug)) for fn_p, mat_a in sys_p2.affine_pod_components
    )
    B_h = np.ascontiguousarray(sys_p2.B[keep_aug, :], dtype=np.complex128)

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
        disp_groups=disp_h,
        pml_eim_components=pml_h,
        affine_pod_ports=bool(sys_p2.affine_pod_ports),
        affine_pod_components=apod_h,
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
]
