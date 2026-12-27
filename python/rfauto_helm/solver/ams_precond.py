"""Auxiliary-Space Maxwell Preconditioner (Hiptmair-Xu AMS) with `p=2` hierarchical splitting
and pure-algebraic aggregation AMG V-cycle coarse solver (`v1.4.0`).

Strictly obeys Iron Rule 1: all coarse projections `G^T A G`, `Pi^T A Pi`, and Galerkin
AMG operators `P^T A P` use **non-conjugate transpose `.T`** (zero `.conj().T` / `.vdot(`)
so complex-symmetric lossy / PML Maxwell systems preserve exact symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


def _symmetric_gs_smooth(
    A_csr: sparse.csr_matrix,
    inv_diag: np.ndarray,
    x: np.ndarray,
    rhs: np.ndarray,
    *,
    omega: float = 0.8,
    n_sweeps: int = 1,
    use_rust: bool = True,
) -> np.ndarray:
    """Apply exact symmetric Gauss-Seidel smoothing via compiled SciPy triangular sweeps."""
    del use_rust
    n = int(A_csr.shape[0])
    out = np.array(x, dtype=np.complex128, copy=True)
    if n == 0:
        return out
    w = float(omega)
    diag = np.asarray(A_csr.diagonal(), dtype=np.complex128)
    safe_diag = np.where(np.abs(diag) > 1.0e-30, diag, 1.0 + 0.0j)
    l_mat = sparse.tril(A_csr, k=-1, format="csr")
    u_mat = sparse.triu(A_csr, k=1, format="csr")
    d_w = sparse.diags(safe_diag / w, format="csr", dtype=np.complex128)
    lower = (d_w + l_mat).tocsr()
    upper = (d_w + u_mat).tocsr()
    for _ in range(max(1, int(n_sweeps))):
        r_fwd = rhs - A_csr @ out
        if r_fwd.ndim == 1 or r_fwd.shape[1] == 1:
            r1 = r_fwd.ravel()
            dx_fwd = spla.spsolve_triangular(lower, r1, lower=True, overwrite_b=False)
            out = out + dx_fwd.reshape(out.shape)
            r_bwd = (rhs - A_csr @ out).ravel()
            dx_bwd = spla.spsolve_triangular(upper, r_bwd, lower=False, overwrite_b=False)
            out = out + dx_bwd.reshape(out.shape)
        else:
            for col in range(r_fwd.shape[1]):
                dx_fwd = spla.spsolve_triangular(lower, r_fwd[:, col], lower=True)
                out[:, col] = out[:, col] + dx_fwd
            r_bwd = rhs - A_csr @ out
            for col in range(r_bwd.shape[1]):
                dx_bwd = spla.spsolve_triangular(upper, r_bwd[:, col], lower=False)
                out[:, col] = out[:, col] + dx_bwd
    del inv_diag
    return out


@dataclass(slots=True)
class _AMGLevel:
    A: sparse.csr_matrix
    inv_diag: np.ndarray
    P: sparse.csr_matrix | None
    P_t: sparse.csr_matrix | None


class AlgebraicAMGVcycle:
    """Pure-algebraic strength-of-connection aggregation AMG V-cycle for complex-symmetric ops.

    Replaces monolithic SuperLU on auxiliary nodal matrices `A_g = G^T A G` and `A_pi = Pi^T A Pi`
    at large DOF counts, switching to exact sparse LU only at the tiny bottom coarse level
    (`n <= coarse_size_limit`, default `256`). Uses strictly non-conjugate Galerkin `P^T A P`.
    """

    def __init__(
        self,
        A: sparse.spmatrix,
        *,
        theta_strength: float = 0.15,
        coarse_size_limit: int = 256,
        max_levels: int = 8,
        omega: float = 0.85,
        n_smooth: int = 1,
        use_rust: bool = True,
    ) -> None:
        self.omega = float(omega)
        self.n_smooth = max(1, int(n_smooth))
        self.use_rust = bool(use_rust)
        self.levels: list[_AMGLevel] = []

        A_cur = A.tocsr().astype(np.complex128, copy=False)
        A_cur.sum_duplicates()
        A_cur.sort_indices()
        self.n = int(A_cur.shape[0])

        for _ in range(max(1, int(max_levels))):
            n_cur = int(A_cur.shape[0])
            diag = A_cur.diagonal()
            inv_d = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)
            if n_cur <= max(16, int(coarse_size_limit)):
                self.levels.append(_AMGLevel(A=A_cur, inv_diag=inv_d, P=None, P_t=None))
                break
            P = self._build_aggregation_prolongator(A_cur, theta=float(theta_strength))
            if P is None or P.shape[1] >= int(0.88 * n_cur) or P.shape[1] == 0:
                self.levels.append(_AMGLevel(A=A_cur, inv_diag=inv_d, P=None, P_t=None))
                break
            # Strictly non-conjugate Galerkin coarse operator P^T A P (Iron Rule 1!)
            P_t = P.T.tocsr()
            self.levels.append(_AMGLevel(A=A_cur, inv_diag=inv_d, P=P, P_t=P_t))
            A_cur = (P_t @ A_cur @ P).tocsr()
            A_cur.sum_duplicates()
            A_cur.sort_indices()

        # Exact sparse LU on tiny coarsest level
        A_bot = self.levels[-1].A.tocsc()
        d_bot = float(np.max(np.abs(A_bot.diagonal()))) if A_bot.shape[0] > 0 else 1.0
        A_bot_reg = (A_bot + (1e-12 * max(d_bot, 1e-30)) * sparse.eye(A_bot.shape[0], format="csc"))
        self._coarse_lu: Any = spla.splu(A_bot_reg.tocsc()) if A_bot.shape[0] > 0 else None

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def coarse_size(self) -> int:
        return int(self.levels[-1].A.shape[0]) if self.levels else 0

    @staticmethod
    def _build_aggregation_prolongator(
        A_csr: sparse.csr_matrix, *, theta: float
    ) -> sparse.csr_matrix | None:
        """Greedy strength-of-connection piecewise-constant aggregation prolongator `P`."""
        n = int(A_csr.shape[0])
        if n <= 2:
            return None
        abs_diag = np.maximum(np.abs(A_csr.diagonal()), 1e-30)
        indptr = A_csr.indptr
        indices = A_csr.indices
        abs_data = np.abs(A_csr.data)

        agg = np.full(n, -1, dtype=np.int64)
        n_agg = 0

        # Pass 1: greedy root-node aggregation over strong connections
        for i in range(n):
            if agg[i] != -1:
                continue
            s, e = int(indptr[i]), int(indptr[i + 1])
            strong_unassigned: list[int] = []
            di = abs_diag[i]
            for p in range(s, e):
                j = int(indices[p])
                if j == i or agg[j] != -1:
                    continue
                if abs_data[p] >= theta * np.sqrt(di * abs_diag[j]):
                    strong_unassigned.append(j)
            agg[i] = n_agg
            for j in strong_unassigned:
                agg[j] = n_agg
            n_agg += 1

        # Pass 2: merge singleton aggregates into strongest neighbor aggregate when possible
        counts = np.bincount(agg, minlength=n_agg)
        for i in range(n):
            aid = int(agg[i])
            if counts[aid] > 1:
                continue
            s, e = int(indptr[i]), int(indptr[i + 1])
            best_agg = -1
            best_w = 0.0
            for p in range(s, e):
                j = int(indices[p])
                if j != i and agg[j] != aid and abs_data[p] > best_w:
                    best_w = float(abs_data[p])
                    best_agg = int(agg[j])
            if best_agg >= 0:
                agg[i] = best_agg
                counts[aid] -= 1
                counts[best_agg] += 1

        # Compress aggregate IDs to contiguous 0..n_c-1
        uniq, inv = np.unique(agg, return_inverse=True)
        n_c = int(uniq.size)
        if n_c == 0 or n_c >= n:
            return None
        rows = np.arange(n, dtype=np.int64)
        vals = np.ones(n, dtype=np.complex128)
        return sparse.csr_matrix((vals, (rows, inv.astype(np.int64))), shape=(n, n_c))

    def _vcycle(self, lvl_idx: int, rhs: np.ndarray) -> np.ndarray:
        lvl = self.levels[lvl_idx]
        if lvl.P is None or lvl.P_t is None or lvl_idx == len(self.levels) - 1:
            if self._coarse_lu is None:
                return np.zeros_like(rhs)
            return np.asarray(self._coarse_lu.solve(rhs), dtype=np.complex128)

        # 1. Pre-smooth
        x = np.zeros_like(rhs, dtype=np.complex128)
        x = _symmetric_gs_smooth(
            lvl.A,
            lvl.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust,
        )
        # 2. Restrict residual (non-conjugate P^T!) & recurse
        r_c = lvl.P_t @ (rhs - lvl.A @ x)
        e_c = self._vcycle(lvl_idx + 1, r_c)
        # 3. Prolongate correction
        x = x + (lvl.P @ e_c)
        # 4. Post-smooth
        x = _symmetric_gs_smooth(
            lvl.A,
            lvl.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust,
        )
        return x

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        arr = np.asarray(rhs, dtype=np.complex128)
        if arr.ndim == 1:
            return self._vcycle(0, arr)
        out = np.empty_like(arr, dtype=np.complex128)
        for c in range(arr.shape[1]):
            out[:, c] = self._vcycle(0, arr[:, c])
        return out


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


def build_p2_hierarchical_ams_operators(
    vertices: np.ndarray,
    edges: np.ndarray,
    free_dofs: np.ndarray,
    *,
    n_free_total: int | None = None,
    free_vertices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build hierarchical `p=2` AMS prolongation operators `(R_p1, G_p1, Pi_p1)`.

    Splits `p=2` free DOFs into:
    - `p1_local_idx`: lowest-order Nedelec edge DOFs (`free_dofs < n_edges`)
    - `ho_local_idx`: high-order gradient-edge & face-bubble DOFs (`free_dofs >= n_edges`)
    and constructs exact discrete gradient `G_p1` and vector nodal `Pi_p1` on `p1_local_idx`,
    lifted to the full `p=2` free vector via embedding `E_p1` (`E_p1^T` restricts to `p=1`).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    ed = np.asarray(edges, dtype=np.int64)
    fd = np.asarray(free_dofs, dtype=np.int64).ravel()
    n_e = int(ed.shape[0])
    n_v = int(verts.shape[0])
    n_tot = int(n_free_total) if n_free_total is not None else int(fd.size)

    p1_mask = fd < n_e
    p1_local_idx = np.flatnonzero(p1_mask).astype(np.int64)
    ho_local_idx = np.flatnonzero(~p1_mask).astype(np.int64)
    p1_global_edges = fd[p1_local_idx]

    if free_vertices is None:
        # Infer interior/non-PEC vertices from vertices touching at least one free p=1 edge
        used_v = np.zeros(n_v, dtype=bool)
        if p1_global_edges.size > 0:
            used_v[ed[p1_global_edges, 0]] = True
            used_v[ed[p1_global_edges, 1]] = True
        # Exclude vertices that ONLY touch PEC edges (all incident edges constrained)
        all_free_edge_mask = np.zeros(n_e, dtype=bool)
        all_free_edge_mask[p1_global_edges] = True
        pec_v = np.zeros(n_v, dtype=bool)
        pec_edges = np.flatnonzero(~all_free_edge_mask)
        if pec_edges.size > 0:
            pec_v[ed[pec_edges, 0]] = True
            pec_v[ed[pec_edges, 1]] = True
        fv_arr = np.flatnonzero(used_v & (~pec_v))
        if fv_arr.size == 0:
            fv_arr = np.flatnonzero(used_v)
    else:
        fv_arr = np.asarray(free_vertices, dtype=np.int64).ravel()

    G_p1 = build_discrete_gradient(ed, n_v, free_edges=p1_global_edges, free_vertices=fv_arr)
    Pi_p1 = build_vector_nodal_interp(
        verts, ed, free_edges=p1_global_edges, free_vertices=fv_arr
    )
    # Embedding operator E_p1: maps p=1 free edges -> full p=2 free vector (n_tot x n_p1)
    n_p1 = int(p1_local_idx.size)
    E_p1 = sparse.csr_matrix(
        (np.ones(n_p1, dtype=np.complex128), (p1_local_idx, np.arange(n_p1, dtype=np.int64))),
        shape=(n_tot, n_p1),
    )
    return {
        "E_p1": E_p1,
        "G_p1": G_p1,
        "Pi_p1": Pi_p1,
        "G_full": (E_p1 @ G_p1).tocsr(),
        "Pi_full": (E_p1 @ Pi_p1).tocsr(),
        "p1_local_idx": p1_local_idx,
        "ho_local_idx": ho_local_idx,
        "free_vertices": fv_arr,
    }


class AMSPreconditioner:
    """Hiptmair-Xu Auxiliary-Space Maxwell preconditioner (`p=1` or lifted `p=2`).

    Supports both exact sparse LU (`coarse_solver="direct"`) and pure-algebraic aggregation
    AMG V-cycle (`coarse_solver="amg"`, default for `n_coarse > 256`) on `G^T A G` and
    `Pi^T A Pi` using strictly non-conjugate `.T` projections (Iron Rule 1).
    """

    def __init__(
        self,
        A: sparse.spmatrix,
        G: sparse.spmatrix,
        Pi: sparse.spmatrix | None = None,
        *,
        omega_jacobi: float = 0.75,
        n_smooth: int = 1,
        reg_shift: float = 1e-10,
        coarse_solver: Literal["auto", "amg", "direct"] = "auto",
        amg_coarse_limit: int = 256,
        use_rust_smoother: bool = True,
    ) -> None:
        self.A = A.tocsr().astype(np.complex128, copy=False)
        self.A.sum_duplicates()
        self.A.sort_indices()
        self.n = int(self.A.shape[0])
        self.G = G.tocsr().astype(np.complex128, copy=False)
        self.G_t = self.G.T.tocsr()
        self.Pi = Pi.tocsr().astype(np.complex128, copy=False) if Pi is not None else None
        self.Pi_t = self.Pi.T.tocsr() if self.Pi is not None else None
        self.omega = float(omega_jacobi)
        self.n_smooth = max(1, int(n_smooth))
        self.use_rust_smoother = bool(use_rust_smoother)

        diag = self.A.diagonal()
        self.inv_diag = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)

        def _build_aux(M_aux: sparse.csr_matrix) -> Any:
            if M_aux.shape[0] == 0:
                return None
            d_m = float(np.max(np.abs(M_aux.diagonal())))
            shift = float(reg_shift) * max(d_m, 1e-30)
            M_reg = (M_aux + shift * sparse.eye(M_aux.shape[0], format="csr")).tocsr()
            use_amg = coarse_solver == "amg" or (
                coarse_solver == "auto" and M_reg.shape[0] > int(amg_coarse_limit)
            )
            if use_amg:
                return AlgebraicAMGVcycle(
                    M_reg,
                    coarse_size_limit=int(amg_coarse_limit),
                    omega=0.85,
                    n_smooth=1,
                    use_rust=self.use_rust_smoother,
                )
            return spla.splu(M_reg.tocsc())

        # Strictly non-conjugate auxiliary matrices A_g = G^T A G and A_pi = Pi^T A Pi
        A_g = (self.G_t @ self.A @ self.G).tocsr()
        self._solver_g = _build_aux(A_g)
        self._solver_p = (
            _build_aux((self.Pi_t @ self.A @ self.Pi).tocsr())
            if (self.Pi is not None and self.Pi_t is not None and self.Pi.shape[1] > 0)
            else None
        )
        # Keep legacy attributes for compatibility
        self._lu_g = self._solver_g if isinstance(self._solver_g, spla.SuperLU) else None
        self._lu_p = self._solver_p if isinstance(self._solver_p, spla.SuperLU) else None

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply symmetric multiplicative Hiptmair-Xu AMS preconditioner (1D or 2D batch)."""
        arr = np.asarray(r, dtype=np.complex128)
        if arr.ndim == 2:
            out = np.empty_like(arr, dtype=np.complex128)
            for c in range(arr.shape[1]):
                out[:, c] = self._apply_1d(arr[:, c])
            return out
        return self._apply_1d(arr.ravel())

    def _apply_1d(self, rhs: np.ndarray) -> np.ndarray:
        x = np.zeros_like(rhs, dtype=np.complex128)
        # 1. Pre-smooth full space (symmetric GS in Rust or damped Jacobi)
        x = _symmetric_gs_smooth(
            self.A,
            self.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust_smoother,
        )
        # 2. Scalar nodal gradient subspace correction (AMG or direct)
        if self._solver_g is not None:
            res = rhs - (self.A @ x)
            x = x + self.G @ self._solver_g.solve(self.G_t @ res)
        # 3. Vector nodal subspace correction (AMG or direct)
        if self._solver_p is not None and self.Pi is not None and self.Pi_t is not None:
            res = rhs - (self.A @ x)
            x = x + self.Pi @ self._solver_p.solve(self.Pi_t @ res)
        # 4. Post-smooth full space
        x = _symmetric_gs_smooth(
            self.A,
            self.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust_smoother,
        )
        return x

    def as_linear_operator(self) -> spla.LinearOperator:
        return spla.LinearOperator((self.n, self.n), matvec=self.apply, dtype=np.complex128)


class HierarchicalP2AMSPreconditioner:
    """True `p=2` Hierarchical Hiptmair-Xu AMS + Pure-Algebraic Aggregation AMG V-cycle.

    Combines:
    1. Symmetric Gauss-Seidel smoothing on the full `p=2` space (plus targeted high-order
       gradient-edge / face-bubble block relaxation on `I_2`);
    2. Exact restriction onto the lowest-order `p=1` edge subspace `I_1` (`E_p1^T`);
    3. Hiptmair-Xu scalar (`G^T A_{11} G`) & vector (`Pi^T A_{11} Pi`) auxiliary solves via
       `AlgebraicAMGVcycle` (strictly non-conjugate `.T`);
    4. Symmetric post-smoothing on the full `p=2` space.
    """

    def __init__(
        self,
        A: sparse.spmatrix,
        vertices: np.ndarray,
        edges: np.ndarray,
        free_dofs: np.ndarray,
        *,
        free_vertices: np.ndarray | None = None,
        omega_smooth: float = 0.85,
        n_smooth: int = 1,
        coarse_solver: Literal["auto", "amg", "direct"] = "amg",
        amg_coarse_limit: int = 256,
        reg_shift: float = 1e-10,
        use_rust_smoother: bool = True,
    ) -> None:
        self.A = A.tocsr().astype(np.complex128, copy=False)
        self.A.sum_duplicates()
        self.A.sort_indices()
        self.n = int(self.A.shape[0])
        self.omega = float(omega_smooth)
        self.n_smooth = max(1, int(n_smooth))
        self.use_rust_smoother = bool(use_rust_smoother)

        diag = self.A.diagonal()
        self.inv_diag = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)

        ops = build_p2_hierarchical_ams_operators(
            vertices, edges, free_dofs, n_free_total=self.n, free_vertices=free_vertices
        )
        self.E_p1: sparse.csr_matrix = ops["E_p1"]
        self.E_p1_t: sparse.csr_matrix = self.E_p1.T.tocsr()
        self.p1_local_idx: np.ndarray = ops["p1_local_idx"]
        self.ho_local_idx: np.ndarray = ops["ho_local_idx"]

        # High-order bubble block A_22 smoother
        if self.ho_local_idx.size > 0:
            self.A_ho: sparse.csr_matrix | None = self.A[self.ho_local_idx, :][
                :, self.ho_local_idx
            ].tocsr()
            d_ho = self.A_ho.diagonal()
            self.inv_diag_ho: np.ndarray | None = np.where(np.abs(d_ho) > 1e-30, 1.0 / d_ho, 1.0)
        else:
            self.A_ho = None
            self.inv_diag_ho = None

        # Lowest-order p=1 operator A_11 = E_p1^T A E_p1 with Hiptmair-Xu AMS + AMG
        A_11 = (self.E_p1_t @ self.A @ self.E_p1).tocsr()
        self._p1_ams = AMSPreconditioner(
            A_11,
            ops["G_p1"],
            ops["Pi_p1"],
            omega_jacobi=self.omega,
            n_smooth=self.n_smooth,
            reg_shift=reg_shift,
            coarse_solver=coarse_solver,
            amg_coarse_limit=amg_coarse_limit,
            use_rust_smoother=use_rust_smoother,
        )

    @property
    def n_p1_dofs(self) -> int:
        return int(self.p1_local_idx.size)

    @property
    def n_ho_dofs(self) -> int:
        return int(self.ho_local_idx.size)

    @property
    def amg_levels_g(self) -> int:
        sg = self._p1_ams._solver_g
        return sg.n_levels if isinstance(sg, AlgebraicAMGVcycle) else 1

    @property
    def amg_levels_pi(self) -> int:
        sp = self._p1_ams._solver_p
        return sp.n_levels if isinstance(sp, AlgebraicAMGVcycle) else 1

    def _apply_1d(self, rhs: np.ndarray) -> np.ndarray:
        x = np.zeros_like(rhs, dtype=np.complex128)
        # 1. Pre-smooth full p=2 space
        x = _symmetric_gs_smooth(
            self.A,
            self.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust_smoother,
        )
        # 2. High-order p=2 bubble subspace relaxation
        if self.A_ho is not None and self.inv_diag_ho is not None:
            res_ho = (rhs - self.A @ x)[self.ho_local_idx]
            e_ho = _symmetric_gs_smooth(
                self.A_ho,
                self.inv_diag_ho,
                np.zeros_like(res_ho),
                res_ho,
                omega=self.omega,
                n_sweeps=1,
                use_rust=self.use_rust_smoother,
            )
            x[self.ho_local_idx] += e_ho
        # 3. Lowest-order p=1 Hiptmair-Xu AMS + AMG V-cycle correction
        if self.p1_local_idx.size > 0:
            res_1 = self.E_p1_t @ (rhs - self.A @ x)
            e_1 = self._p1_ams.apply(res_1)
            x = x + (self.E_p1 @ e_1)
        # 4. Post-smooth full p=2 space
        x = _symmetric_gs_smooth(
            self.A,
            self.inv_diag,
            x,
            rhs,
            omega=self.omega,
            n_sweeps=self.n_smooth,
            use_rust=self.use_rust_smoother,
        )
        return x

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply hierarchical `p=2` AMS + AMG V-cycle to 1D vector or 2D multi-RHS block."""
        arr = np.asarray(r, dtype=np.complex128)
        if arr.ndim == 2:
            out = np.empty_like(arr, dtype=np.complex128)
            for c in range(arr.shape[1]):
                out[:, c] = self._apply_1d(arr[:, c])
            return out
        return self._apply_1d(arr.ravel())

    def as_linear_operator(self) -> spla.LinearOperator:
        return spla.LinearOperator((self.n, self.n), matvec=self.apply, dtype=np.complex128)


__all__ = [
    "AMSPreconditioner",
    "AlgebraicAMGVcycle",
    "HierarchicalP2AMSPreconditioner",
    "build_discrete_gradient",
    "build_p2_hierarchical_ams_operators",
    "build_vector_nodal_interp",
]
