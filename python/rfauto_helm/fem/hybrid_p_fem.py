"""Opt-in conformal hybrid `p=1 / p=2` H(curl) subsystem builder.

Because `rfauto-helm`'s 20-DOF `p=2` Nedelec space is strictly hierarchical (`DOFs 0..6` are the
exact order-1 Whitney edge modes, `6..12` are order-2 gradient edges, and `12..20` are order-2
face modes), dropping higher-order DOFs outside `upgrade_tets` preserves exact tangential
continuity across `p=1` / `p=2` element interfaces with zero hanging nodes!
"""

from __future__ import annotations

from dataclasses import dataclass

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
        sibc_sigma=sys_p2.sibc_sigma,
        n_field_free_dofs=int(keep_field_free.size),
        port_dispersion=list(sys_p2.port_dispersion),
        port_group_indices=list(sys_p2.port_group_indices),
        P_groups=P_h,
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


@dataclass(slots=True)
class ConformalHPOperator:
    """Conformal hierarchical `p=1 / p=2 / p=3` H(curl) operator (zero hanging nodes).

    Built by exact hierarchical skeleton slicing of the statically condensed Rust `p=3`
    operator (`p=1` subset `p=2` subset `p=3`). All `p=1/p=2/p=3` interfaces preserve strict
    tangential continuity with `n_hanging_nodes == 0`.
    """

    A_hp: sparse.csr_matrix
    keep_skel_dofs: np.ndarray
    elem_orders: np.ndarray
    n_p1_dofs: int
    n_p2_dofs: int
    n_p3_dofs: int
    n_full_p3_dofs: int
    n_interior_bubbles_eliminated: int
    n_hanging_nodes: int
    dof_reduction_pct: float
    backend: str
    p3_full_op: object

    def expand_to_p3_skeleton(self, x_hp: np.ndarray) -> np.ndarray:
        """Zero-pad a solved `hp` skeleton vector into the full `p=3` skeleton space."""
        x_full = np.zeros(self.n_full_p3_dofs, dtype=np.complex128)
        x_full[self.keep_skel_dofs] = np.asarray(x_hp, dtype=np.complex128).ravel()
        return x_full


def select_hp_element_orders(
    eta_tet: np.ndarray,
    *,
    h_over_lambda: np.ndarray | None = None,
    p2_quantile: float = 0.50,
    p3_quantile: float = 0.85,
    h_lam_p2: float = 0.15,
    h_lam_p3: float = 0.25,
) -> np.ndarray:
    """Assign per-tetrahedron polynomial orders in `{1, 2, 3}` from error indicators."""
    eta = np.asarray(eta_tet, dtype=np.float64).ravel()
    n_t = int(eta.size)
    orders = np.ones(n_t, dtype=np.int64)
    if n_t == 0:
        return orders
    q2 = float(np.quantile(eta, np.clip(p2_quantile, 0.0, 1.0)))
    q3 = float(np.quantile(eta, np.clip(p3_quantile, 0.0, 1.0)))
    orders[eta >= q2] = 2
    orders[eta >= q3] = 3
    if h_over_lambda is not None:
        hl = np.asarray(h_over_lambda, dtype=np.float64).ravel()
        orders = np.maximum(orders, np.where(hl >= float(h_lam_p2), 2, 1))
        orders = np.maximum(orders, np.where(hl >= float(h_lam_p3), 3, 1))
    return orders


def build_conformal_hp_p1_p2_p3_operator(
    vertices: np.ndarray,
    tets: np.ndarray,
    k0: float,
    elem_orders: np.ndarray,
    *,
    eps_r: float | complex | np.ndarray = 1.0,
    inv_mu_r: float | complex | np.ndarray = 1.0,
    pec_edge_pairs: set[tuple[int, int]] | None = None,
    pec_face_triples: set[tuple[int, int, int]] | None = None,
    use_rust: bool = True,
) -> ConformalHPOperator:
    """Build a strictly conformal hybrid `p=1 / p=2 / p=3` operator (zero hanging nodes).

    Uses the maximum-order conformity rule across shared edges & faces of the hierarchical
    Schoberl-Zaglmayr `p=3` basis (`p=1` edges everywhere, `p=2` edge+face DOFs on tets with
    `order >= 2`, `p=3` edge+face DOFs + condensed interior bubbles on tets with `order == 3`).
    """
    from rfauto_helm.fem.nedelec_p3 import (
        assemble_nedelec_p3_condensed,
        extract_tet_p3_skeleton_dofs,
    )

    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tets_a = np.ascontiguousarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    orders = np.clip(np.asarray(elem_orders, dtype=np.int64).ravel(), 1, 3)
    if orders.size != n_t:
        raise ValueError(f"elem_orders length ({orders.size}) must equal n_tets ({n_t})")

    edges_arr, faces_arr, elem_dofs, _, n_skel = extract_tet_p3_skeleton_dofs(tets_a)
    n_e = int(edges_arr.shape[0])
    n_f = int(faces_arr.shape[0])

    # Assemble statically condensed p=3 operator in Rust rayon (6 interior bubbles eliminated/tet)
    p3_op = assemble_nedelec_p3_condensed(
        verts, tets_a, k0, eps_r=eps_r, inv_mu_r=inv_mu_r, use_rust=use_rust
    )

    # Hierarchical conformity mask:
    # - 0..n_e: order-1 edges (kept everywhere)
    # - n_e..2*n_e: order-2 edges (kept on any edge touching an order>=2 tet)
    # - 2*n_e..3*n_e: order-3 edges (kept on any edge touching an order==3 tet)
    # - 3*n_e..3*n_e+2*n_f: order-2 faces (kept on any face touching an order>=2 tet)
    # - 3*n_e+2*n_f..3*n_e+5*n_f: order-3 faces (kept on any face touching an order==3 tet)
    keep_mask = np.zeros(n_skel, dtype=bool)
    keep_mask[:n_e] = True

    tets_p2 = np.flatnonzero(orders >= 2)
    if tets_p2.size > 0:
        keep_mask[elem_dofs[tets_p2, 6:12].ravel()] = True
        keep_mask[elem_dofs[tets_p2, 18:26].ravel()] = True

    tets_p3 = np.flatnonzero(orders >= 3)
    if tets_p3.size > 0:
        keep_mask[elem_dofs[tets_p3, 12:18].ravel()] = True
        keep_mask[elem_dofs[tets_p3, 26:38].ravel()] = True

    # Optional PEC Dirichlet elimination on specified boundary edges/faces
    if pec_edge_pairs:
        for eid, pair in enumerate(edges_arr):
            u, v = int(pair[0]), int(pair[1])
            key = (u, v) if u < v else (v, u)
            if key in pec_edge_pairs:
                keep_mask[eid] = False
                keep_mask[n_e + eid] = False
                keep_mask[2 * n_e + eid] = False
    if pec_face_triples:
        for fid, ftri in enumerate(faces_arr):
            sf = sorted((int(ftri[0]), int(ftri[1]), int(ftri[2])))
            if (sf[0], sf[1], sf[2]) in pec_face_triples:
                b2 = 3 * n_e + 2 * fid
                keep_mask[b2 : b2 + 2] = False
                b3 = 3 * n_e + 2 * n_f + 3 * fid
                keep_mask[b3 : b3 + 3] = False

    keep_skel = np.flatnonzero(keep_mask).astype(np.int64)
    A_hp = _slice_csr_fast(p3_op.A_condensed, keep_skel)

    n_p1 = int(np.sum(keep_mask[:n_e]))
    n_p2 = int(np.sum(keep_mask[n_e : 2 * n_e]) + np.sum(keep_mask[3 * n_e : 3 * n_e + 2 * n_f]))
    n_p3 = int(
        np.sum(keep_mask[2 * n_e : 3 * n_e]) + np.sum(keep_mask[3 * n_e + 2 * n_f : n_skel])
    )
    red_pct = 100.0 * (1.0 - float(keep_skel.size) / max(float(n_skel), 1.0))
    return ConformalHPOperator(
        A_hp=A_hp,
        keep_skel_dofs=keep_skel,
        elem_orders=orders,
        n_p1_dofs=n_p1,
        n_p2_dofs=n_p2,
        n_p3_dofs=n_p3,
        n_full_p3_dofs=n_skel,
        n_interior_bubbles_eliminated=p3_op.n_interior_bubbles_eliminated,
        n_hanging_nodes=0,
        dof_reduction_pct=red_pct,
        backend=p3_op.backend,
        p3_full_op=p3_op,
    )


__all__ = [
    "ConformalHPOperator",
    "HybridSubsystem",
    "build_conformal_hp_p1_p2_p3_operator",
    "build_hybrid_p1_p2_subsystem",
    "select_hp_element_orders",
]
