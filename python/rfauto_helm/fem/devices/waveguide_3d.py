"""3D WR-90 rectangular waveguide testbed with hierarchical p=1/p=2 Nedelec FEM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_p2_ref import assemble_nedelec_p2_ref, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import (
    assemble_nedelec_tet_reference,
    build_structured_tet_box,
    extract_tet_edges,
)


@dataclass(slots=True)
class Waveguide3DSystem:
    """Assembled 3D WR-90 interior box system (PEC walls, supports p=1 and p=2)."""

    order: int
    a_m: float
    b_m: float
    length_m: float
    vertices: np.ndarray
    tets: np.ndarray
    K: sparse.csr_matrix
    M: sparse.csr_matrix
    free_dofs: np.ndarray
    n_total_dofs: int
    f_te101_analytic_hz: float

    def assemble_interior(self, freq_hz: float) -> sparse.csr_matrix:
        k0_sq = (2.0 * np.pi * float(freq_hz) / C0_M_PER_S) ** 2
        K_f = self.K[self.free_dofs, :][:, self.free_dofs]
        M_f = self.M[self.free_dofs, :][:, self.free_dofs]
        return (K_f - k0_sq * M_f).tocsr()

    def reduced_km(self) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        return (
            self.K[self.free_dofs, :][:, self.free_dofs].tocsr(),
            self.M[self.free_dofs, :][:, self.free_dofs].tocsr(),
        )


def build_wr90_cavity_3d(
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    *,
    order: int = 2,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    length_m: float = 0.030,
) -> Waveguide3DSystem:
    """Build 3D WR-90 PEC resonant waveguide cavity (`TE101` analytic benchmark)."""
    verts, tets = build_structured_tet_box(nx, ny, nz, a_m, b_m, length_m, mirror_symmetric=True)
    tol = 1e-10
    is_bnd_v = (
        (verts[:, 0] < tol)
        | (verts[:, 0] > a_m - tol)
        | (verts[:, 1] < tol)
        | (verts[:, 1] > b_m - tol)
        | (verts[:, 2] < tol)
        | (verts[:, 2] > length_m - tol)
    )

    if order == 1:
        edges, _, _ = extract_tet_edges(tets)
        K, M, _, _, _ = assemble_nedelec_tet_reference(verts, tets)
        n_dofs = int(edges.shape[0])
        on_bnd = np.zeros(n_dofs, dtype=bool)
        for ei, (u, v) in enumerate(edges):
            if is_bnd_v[u] and is_bnd_v[v]:
                mid = 0.5 * (verts[u] + verts[v])
                if (
                    mid[0] < tol
                    or mid[0] > a_m - tol
                    or mid[1] < tol
                    or mid[1] > b_m - tol
                    or mid[2] < tol
                    or mid[2] > length_m - tol
                ):
                    on_bnd[ei] = True
    elif order == 2:
        edges, faces, _, _, n_dofs = extract_tet_p2_dofs(tets)
        K, M, _ = assemble_nedelec_p2_ref(verts, tets)
        n_edges = edges.shape[0]
        on_bnd = np.zeros(n_dofs, dtype=bool)
        for ei, (u, v) in enumerate(edges):
            if is_bnd_v[u] and is_bnd_v[v]:
                mid = 0.5 * (verts[u] + verts[v])
                if (
                    mid[0] < tol
                    or mid[0] > a_m - tol
                    or mid[1] < tol
                    or mid[1] > b_m - tol
                    or mid[2] < tol
                    or mid[2] > length_m - tol
                ):
                    on_bnd[ei] = True
                    on_bnd[n_edges + ei] = True
        for fi, (i, j, k) in enumerate(faces):
            if is_bnd_v[i] and is_bnd_v[j] and is_bnd_v[k]:
                cen = (verts[i] + verts[j] + verts[k]) / 3.0
                if (
                    cen[0] < tol
                    or cen[0] > a_m - tol
                    or cen[1] < tol
                    or cen[1] > b_m - tol
                    or cen[2] < tol
                    or cen[2] > length_m - tol
                ):
                    on_bnd[2 * n_edges + 2 * fi] = True
                    on_bnd[2 * n_edges + 2 * fi + 1] = True
    else:
        raise ValueError(f"Unsupported Nedelec order {order}; expected 1 or 2")

    free_dofs = np.flatnonzero(~on_bnd)
    f_te101 = float(0.5 * C0_M_PER_S * np.sqrt((1.0 / a_m) ** 2 + (1.0 / length_m) ** 2))
    return Waveguide3DSystem(
        order=order,
        a_m=a_m,
        b_m=b_m,
        length_m=length_m,
        vertices=verts,
        tets=tets,
        K=K,
        M=M,
        free_dofs=free_dofs,
        n_total_dofs=n_dofs,
        f_te101_analytic_hz=f_te101,
    )


__all__ = ["Waveguide3DSystem", "build_wr90_cavity_3d"]
