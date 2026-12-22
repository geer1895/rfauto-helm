"""Opt-in Auxiliary-Space Maxwell Preconditioner (AMS-lite) for iterative H(curl) solves.

Implements the Hiptmair-Xu subspace decomposition for order-1 Nedelec edge matrices `A`:
    `M^{-1} = S_jac + G (G^T A G)^{-1} G^T + Pi (Pi^T A Pi)^{-1} Pi^T`
where:
- `S_jac` is a damped Jacobi edge smoother capturing oscillatory curls;
- `G` is the exact discrete gradient operator mapping nodal `H^1` potentials to edges,
  removing the entire gradient nullspace of `curl-curl`;
- `Pi` is the vector-nodal interpolation operator mapping 3D nodal vector fields to edges.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


def build_discrete_gradient(
    edges: np.ndarray,
    n_vertices: int,
    *,
    free_edges: np.ndarray | None = None,
    free_vertices: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Build exact incidence discrete gradient matrix `G` with `G[e, v]=+1, G[e, u]=-1`."""
    ed = np.asarray(edges, dtype=np.int64)
    n_e = int(ed.shape[0])
    rows = np.concatenate([np.arange(n_e), np.arange(n_e)])
    cols = np.concatenate([ed[:, 1], ed[:, 0]])
    vals = np.concatenate([np.ones(n_e), -np.ones(n_e)])
    G = sparse.csr_matrix((vals, (rows, cols)), shape=(n_e, int(n_vertices)), dtype=np.complex128)
    if free_edges is not None:
        G = G[np.asarray(free_edges, dtype=np.int64), :]
    if free_vertices is not None:
        G = G[:, np.asarray(free_vertices, dtype=np.int64)]
    return G.tocsr()


def build_vector_nodal_interp(
    vertices: np.ndarray,
    edges: np.ndarray,
    *,
    free_edges: np.ndarray | None = None,
    free_vertices: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Build Hiptmair-Xu vector nodal interpolation `Pi` (line integral of average nodal E)."""
    verts = np.asarray(vertices, dtype=np.float64)
    ed = np.asarray(edges, dtype=np.int64)
    n_e = int(ed.shape[0])
    n_v = int(verts.shape[0])
    dl = 0.5 * (verts[ed[:, 1]] - verts[ed[:, 0]])  # (n_e, 3)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    e_ids = np.arange(n_e, dtype=np.int64)
    for ax in range(3):
        rows.extend([e_ids, e_ids])
        cols.extend([3 * ed[:, 0] + ax, 3 * ed[:, 1] + ax])
        vals.extend([dl[:, ax], dl[:, ax]])

    Pi = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_e, 3 * n_v),
        dtype=np.complex128,
    )
    if free_edges is not None:
        Pi = Pi[np.asarray(free_edges, dtype=np.int64), :]
    if free_vertices is not None:
        fv = np.asarray(free_vertices, dtype=np.int64)
        fv3 = np.concatenate([3 * fv, 3 * fv + 1, 3 * fv + 2])
        fv3.sort()
        Pi = Pi[:, fv3]
    return Pi.tocsr()


class AMSPreconditioner:
    """Additive Hiptmair-Xu Auxiliary-Space Maxwell preconditioner as a `LinearOperator`."""

    def __init__(
        self,
        A: sparse.spmatrix,
        G: sparse.spmatrix,
        Pi: sparse.spmatrix | None = None,
        *,
        omega_jacobi: float = 0.65,
        n_smooth: int = 1,
        reg_shift: float = 1e-10,
    ) -> None:
        self.A = A.tocsr().astype(np.complex128, copy=False)
        self.n = int(self.A.shape[0])
        self.G = G.tocsr().astype(np.complex128, copy=False)
        self.G_t = self.G.T.tocsr()
        self.Pi = Pi.tocsr().astype(np.complex128, copy=False) if Pi is not None else None
        self.Pi_t = self.Pi.T.tocsr() if self.Pi is not None else None
        self.omega = float(omega_jacobi)
        self.n_smooth = max(1, int(n_smooth))

        diag = self.A.diagonal()
        self.inv_diag = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)

        # Scalar nodal auxiliary coarse matrix: A_g = G^T A G (relative shift, never floor to 1.0!)
        A_g = (self.G_t @ self.A @ self.G).tocsc()
        if A_g.shape[0] > 0:
            d_g = float(np.max(np.abs(A_g.diagonal())))
            shift = float(reg_shift) * max(d_g, 1e-30)
            A_g = (A_g + shift * sparse.eye(A_g.shape[0], format="csc")).tocsc()
            self._lu_g: spla.SuperLU | None = spla.splu(A_g)
        else:
            self._lu_g = None

        # Vector nodal auxiliary coarse matrix: A_pi = Pi^T A Pi
        if self.Pi is not None and self.Pi_t is not None and self.Pi.shape[1] > 0:
            A_p = (self.Pi_t @ self.A @ self.Pi).tocsc()
            d_p = float(np.max(np.abs(A_p.diagonal())))
            shift_p = float(reg_shift) * max(d_p, 1e-30)
            A_p = (A_p + shift_p * sparse.eye(A_p.shape[0], format="csc")).tocsc()
            self._lu_p: spla.SuperLU | None = spla.splu(A_p)
        else:
            self._lu_p = None

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply symmetric multiplicative Hiptmair-Xu AMS preconditioner to vector `r`."""
        rhs = np.asarray(r, dtype=np.complex128).ravel()
        # 1. Pre-smoothing (damped Jacobi)
        x = np.zeros_like(rhs)
        for _ in range(self.n_smooth):
            res = rhs - (self.A @ x)
            x += self.omega * (self.inv_diag * res)
        # 2. Exact scalar nodal gradient subspace correction
        if self._lu_g is not None:
            res = rhs - (self.A @ x)
            x += self.G @ self._lu_g.solve(self.G_t @ res)
        # 3. Vector nodal subspace correction
        if self._lu_p is not None and self.Pi is not None and self.Pi_t is not None:
            res = rhs - (self.A @ x)
            x += self.Pi @ self._lu_p.solve(self.Pi_t @ res)
        # 4. Post-smoothing (damped Jacobi)
        for _ in range(self.n_smooth):
            res = rhs - (self.A @ x)
            x += self.omega * (self.inv_diag * res)
        return x

    def as_linear_operator(self) -> spla.LinearOperator:
        return spla.LinearOperator((self.n, self.n), matvec=self.apply, dtype=np.complex128)


__all__ = [
    "AMSPreconditioner",
    "build_discrete_gradient",
    "build_vector_nodal_interp",
]
