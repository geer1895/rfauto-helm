"""Exact 3D Subdomain Schur Domain Decomposition (`SubdomainSchur3D`).

Supports two modes:
- ``mode="dense"`` (default): exact explicit condensation of each interior block into the
  separator Schur complement ``S_Gamma``. Best for repeated small-interface solves.
- ``mode="implicit_krylov"`` (opt-in plugin ``implicit_krylov_schur_ddm``): caches ONLY
  sparse subdomain factorizations (zero dense ``Gamma x Gamma`` blocks) and solves the
  interface equation via diagonal-preconditioned GMRES using matrix-free Schur matvecs.

Modifying a single subdomain (``update_subdomain_operator``) re-factors ONLY that subdomain
while reusing all untouched factors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend


@dataclass(slots=True)
class _SubdomainCache:
    interior_idx: np.ndarray
    iface_idx_local: np.ndarray
    S_contrib: np.ndarray
    b_contrib: np.ndarray


class _SparseFactor:
    """Reusable sparse direct solver handle (MKL PARDISO or SuperLU fallback)."""

    def __init__(self, A_ii: sparse.csr_matrix) -> None:
        self._n = int(A_ii.shape[0])
        self._mkl: MKLPardisoBackend | None = None
        self._lu: Any = None
        if self._n == 0:
            return
        if MKLPardisoBackend.is_available() and self._n >= 128:
            bk = MKLPardisoBackend()
            bk.factorize(A_ii.tocsr(), is_complex_symmetric=True, precision="complex128")
            self._mkl = bk
        else:
            self._lu = spla.splu(A_ii.tocsc())

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self._n == 0 or rhs.shape[1] == 0:
            return np.zeros((self._n, rhs.shape[1]), dtype=np.complex128)
        if self._mkl is not None:
            return np.asarray(self._mkl.solve(np.asfortranarray(rhs)), dtype=np.complex128)
        out = np.empty_like(rhs, dtype=np.complex128)
        for col in range(rhs.shape[1]):
            out[:, col] = self._lu.solve(rhs[:, col])
        return out

    def close(self) -> None:
        if self._mkl is not None:
            self._mkl.close()
            self._mkl = None
        self._lu = None


@dataclass(slots=True)
class _ImplicitSubdomain:
    interior_idx: np.ndarray
    iface_idx_local: np.ndarray
    A_ig: sparse.csr_matrix
    A_gi: sparse.csr_matrix
    b_contrib: np.ndarray
    factor: _SparseFactor | None


def _solve_sparse_block(A_ii: sparse.csc_matrix, rhs: np.ndarray) -> np.ndarray:
    if rhs.shape[1] == 0:
        return np.zeros((A_ii.shape[0], 0), dtype=np.complex128)
    fac = _SparseFactor(A_ii.tocsr())
    try:
        return fac.solve(rhs)
    finally:
        fac.close()


class SubdomainSchur3D:
    """Exact non-overlapping 3D Schur DDM with parallel factoring & incremental mutation."""

    def __init__(
        self,
        A: sparse.spmatrix,
        B: np.ndarray,
        dof_partition: np.ndarray,
        *,
        port_dofs_override: np.ndarray | None = None,
        max_workers: int = 4,
        mode: Literal["dense", "implicit_krylov", "oras_robin"] = "dense",
        krylov_tol: float = 1e-11,
        robin_eta: complex | None = None,
        k0: float = 0.0,
        blr_compress_tol: float | None = None,
    ) -> None:
        if mode not in ("dense", "implicit_krylov", "oras_robin"):
            raise ValueError(f"Unknown DDM mode {mode!r}")
        A_csr = A.tocsr()
        n = int(A_csr.shape[0])
        part = np.asarray(dof_partition, dtype=np.int64).ravel()
        if part.size != n:
            raise ValueError(f"dof_partition length {part.size} != matrix size {n}")
        B_arr = np.asarray(B, dtype=np.complex128)
        if B_arr.ndim == 1:
            B_arr = B_arr[:, np.newaxis]

        is_gamma = np.zeros(n, dtype=bool)
        indptr, indices = A_csr.indptr, A_csr.indices
        for r in range(n):
            pr = part[r]
            cols = indices[indptr[r] : indptr[r + 1]]
            if bool(np.any(part[cols] != pr)):
                is_gamma[r] = True
        if port_dofs_override is not None:
            is_gamma[np.asarray(port_dofs_override, dtype=np.int64)] = True
        else:
            is_gamma |= np.any(np.abs(B_arr) > 0.0, axis=1)

        self.n_dofs = n
        self.n_ports = int(B_arr.shape[1])
        self.max_workers = max(1, int(max_workers))
        self.mode: Literal["dense", "implicit_krylov", "oras_robin"] = mode
        self.krylov_tol = float(krylov_tol)
        self.robin_eta: complex = (
            complex(robin_eta) if robin_eta is not None else complex(max(float(k0), 1.0))
        )
        self.blr_compress_tol = blr_compress_tol
        self.gamma_idx = np.flatnonzero(is_gamma)
        self.n_gamma = int(self.gamma_idx.size)
        self.sub_labels = sorted(int(x) for x in np.unique(part))

        self._A = A_csr
        self._B = B_arr
        self._sub_interiors: list[np.ndarray] = []
        self._sub_gamma_local: list[np.ndarray] = []
        self._sub_gamma_global: list[np.ndarray] = []
        self._caches: list[_SubdomainCache] = []
        self._impl: list[_ImplicitSubdomain] = []

        for lbl in self.sub_labels:
            i_idx = np.flatnonzero((part == lbl) & (~is_gamma))
            self._sub_interiors.append(i_idx)
            if i_idx.size > 0:
                A_ig = A_csr[i_idx, :][:, self.gamma_idx]
                used_g_loc = np.unique(A_ig.indices).astype(np.int64)
            else:
                used_g_loc = np.empty(0, dtype=np.int64)
            self._sub_gamma_local.append(used_g_loc)
            self._sub_gamma_global.append(self.gamma_idx[used_g_loc])
            self._caches.append(
                _SubdomainCache(
                    interior_idx=i_idx,
                    iface_idx_local=used_g_loc,
                    S_contrib=np.zeros((0, 0), dtype=np.complex128),
                    b_contrib=np.zeros((used_g_loc.size, self.n_ports), dtype=np.complex128),
                )
            )
            self._impl.append(
                _ImplicitSubdomain(
                    interior_idx=i_idx,
                    iface_idx_local=used_g_loc,
                    A_ig=sparse.csr_matrix((0, 0), dtype=np.complex128),
                    A_gi=sparse.csr_matrix((0, 0), dtype=np.complex128),
                    b_contrib=np.zeros((used_g_loc.size, self.n_ports), dtype=np.complex128),
                    factor=None,
                )
            )

        self.n_factorizations: int = 0
        self.last_krylov_iters: int = 0
        self._condense_subdomains(list(range(len(self.sub_labels))))

    def __enter__(self) -> SubdomainSchur3D:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        for item in self._impl:
            if item.factor is not None:
                item.factor.close()
                item.factor = None

    def _condense_one(self, m: int) -> None:
        i_idx = self._sub_interiors[m]
        g_gl = self._sub_gamma_global[m]
        g_loc = self._sub_gamma_local[m]
        if self.mode in ("implicit_krylov", "oras_robin"):
            old = self._impl[m]
            if old.factor is not None:
                old.factor.close()
            if i_idx.size == 0 or g_gl.size == 0:
                self._impl[m] = _ImplicitSubdomain(
                    interior_idx=i_idx,
                    iface_idx_local=g_loc,
                    A_ig=sparse.csr_matrix((i_idx.size, g_gl.size), dtype=np.complex128),
                    A_gi=sparse.csr_matrix((g_gl.size, i_idx.size), dtype=np.complex128),
                    b_contrib=np.zeros((g_loc.size, self.n_ports), dtype=np.complex128),
                    factor=None,
                )
                return
            A_ii = self._A[i_idx, :][:, i_idx].tocsr()
            A_ig = self._A[i_idx, :][:, g_gl].tocsr()
            A_gi = self._A[g_gl, :][:, i_idx].tocsr()
            fac = _SparseFactor(A_ii)
            b_contrib = A_gi @ fac.solve(self._B[i_idx, :])
            self._impl[m] = _ImplicitSubdomain(
                interior_idx=i_idx,
                iface_idx_local=g_loc,
                A_ig=A_ig,
                A_gi=A_gi,
                b_contrib=b_contrib,
                factor=fac,
            )
            return

        if i_idx.size == 0 or g_gl.size == 0:
            self._caches[m] = _SubdomainCache(
                interior_idx=i_idx,
                iface_idx_local=g_loc,
                S_contrib=np.zeros((g_loc.size, g_loc.size), dtype=np.complex128),
                b_contrib=np.zeros((g_loc.size, self.n_ports), dtype=np.complex128),
            )
            return
        A_ii_c = self._A[i_idx, :][:, i_idx].tocsc()
        A_ig_d = self._A[i_idx, :][:, g_gl].toarray()
        A_gi_d = self._A[g_gl, :][:, i_idx].toarray()
        rhs_all = np.hstack([A_ig_d, self._B[i_idx, :]])
        sol_all = _solve_sparse_block(A_ii_c, rhs_all)
        k_g = g_gl.size
        self._caches[m] = _SubdomainCache(
            interior_idx=i_idx,
            iface_idx_local=g_loc,
            S_contrib=A_gi_d @ sol_all[:, :k_g],
            b_contrib=A_gi_d @ sol_all[:, k_g:],
        )

    def _condense_subdomains(self, indices: list[int]) -> None:
        if len(indices) == 1 or self.max_workers == 1:
            for m in indices:
                self._condense_one(m)
        else:
            import os as _os

            from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

            n_w = min(self.max_workers, len(indices))
            phys_est = max((_os.cpu_count() or 2) // 2, 1)
            quota = max(1, phys_est // n_w)

            def _cond_q(m_idx: int, _q: int = quota) -> None:
                with mkl_local_threads(_q):
                    self._condense_one(m_idx)

            with ThreadPoolExecutor(max_workers=n_w) as ex:
                list(ex.map(_cond_q, indices))
        self.n_factorizations += len(indices)

    def _build_blr_precond(self, S_gam: np.ndarray, tol: float) -> spla.LinearOperator:
        """STRUMPACK-style Block Low-Rank (BLR) SVD compressed interface preconditioner."""
        n = int(S_gam.shape[0])
        bs = max(16, min(64, n // 4 if n >= 64 else n))
        # Exact diagonal blocks + SVD low-rank compressed off-diagonal blocks
        S_approx = np.zeros_like(S_gam, dtype=np.complex128)
        for r0 in range(0, n, bs):
            r1 = min(r0 + bs, n)
            for c0 in range(0, n, bs):
                c1 = min(c0 + bs, n)
                blk = S_gam[r0:r1, c0:c1]
                if r0 == c0:
                    S_approx[r0:r1, c0:c1] = blk
                else:
                    u, sv, vh = linalg.svd(blk, full_matrices=False, check_finite=False)
                    if sv.size > 0 and sv[0] > 0.0:
                        keep = int(np.sum(sv >= tol * sv[0]))
                        keep = max(1, keep)
                        S_approx[r0:r1, c0:c1] = (u[:, :keep] * sv[:keep]) @ vh[:keep, :]
        lu, piv = linalg.lu_factor(S_approx, check_finite=False)
        return spla.LinearOperator(
            (n, n),
            matvec=lambda v: linalg.lu_solve((lu, piv), v, check_finite=False),
            dtype=np.complex128,
        )

    def solve_raw_s(self) -> np.ndarray:
        """Solve condensed interface Schur system and return `B^T X`."""
        if self.mode == "implicit_krylov":
            return self._solve_raw_s_implicit(use_oras_robin=False)
        if self.mode == "oras_robin":
            return self._solve_raw_s_implicit(use_oras_robin=True)
        S_gam = self._A[self.gamma_idx, :][:, self.gamma_idx].toarray()
        b_gam = self._B[self.gamma_idx, :].copy()
        for c in self._caches:
            gl = c.iface_idx_local
            if gl.size == 0:
                continue
            S_gam[np.ix_(gl, gl)] -= c.S_contrib
            b_gam[gl, :] -= c.b_contrib
        if self.blr_compress_tol is not None and self.n_gamma >= 16:
            M_blr = self._build_blr_precond(S_gam, float(self.blr_compress_tol))
            op = spla.LinearOperator(
                (self.n_gamma, self.n_gamma), matvec=lambda v: S_gam @ v, dtype=np.complex128
            )
            x_gam = np.empty((self.n_gamma, self.n_ports), dtype=np.complex128)
            total_it = 0
            for p in range(self.n_ports):
                it_box = [0]

                def _cb(_rk: object, _box: list[int] = it_box) -> None:
                    _box[0] += 1

                xp, info = spla.gmres(
                    op,
                    b_gam[:, p],
                    M=M_blr,
                    rtol=self.krylov_tol,
                    atol=0.0,
                    restart=40,
                    maxiter=max(10, self.n_gamma),
                    callback=_cb,
                    callback_type="pr_norm",
                )
                if info != 0:
                    xp = linalg.solve(S_gam, b_gam[:, p], check_finite=False)
                x_gam[:, p] = xp
                total_it += it_box[0]
            self.last_krylov_iters = total_it
            return self._B[self.gamma_idx, :].T @ x_gam
        x_gam = linalg.solve(S_gam, b_gam, check_finite=False)
        return self._B[self.gamma_idx, :].T @ x_gam

    def _solve_raw_s_implicit(self, *, use_oras_robin: bool = False) -> np.ndarray:
        A_gg = self._A[self.gamma_idx, :][:, self.gamma_idx].tocsr()
        b_gam = self._B[self.gamma_idx, :].copy()
        for item in self._impl:
            if item.iface_idx_local.size > 0:
                b_gam[item.iface_idx_local, :] -= item.b_contrib
        ng = self.n_gamma

        def _matvec(v: np.ndarray) -> np.ndarray:
            vc = np.asarray(v, dtype=np.complex128).ravel()
            out = A_gg @ vc
            for item in self._impl:
                if item.factor is None or item.iface_idx_local.size == 0:
                    continue
                v_loc = vc[item.iface_idx_local]
                rhs = (item.A_ig @ v_loc)[:, np.newaxis]
                sol = item.factor.solve(rhs)[:, 0]
                out[item.iface_idx_local] -= item.A_gi @ sol
            return out

        diag = A_gg.diagonal().astype(np.complex128)
        if use_oras_robin:
            # Robin-damped interface preconditioner (HPDDM/ORAS style: avoids Dirichlet resonance!)
            eff_d = diag + 1j * self.robin_eta * np.maximum(np.abs(diag) * 1e-2, 1.0)
            inv_diag = np.where(np.abs(eff_d) > 1e-18, 1.0 / eff_d, 1.0)
        else:
            inv_diag = np.where(np.abs(diag) > 1e-18, 1.0 / diag, 1.0)
        M_pre = spla.LinearOperator(
            (ng, ng), matvec=lambda v: inv_diag * v, dtype=np.complex128
        )
        op = spla.LinearOperator((ng, ng), matvec=_matvec, dtype=np.complex128)

        x_gam = np.empty((ng, self.n_ports), dtype=np.complex128)
        total_it = 0
        for p in range(self.n_ports):
            it_box = [0]

            def _cb(_rk: object, _box: list[int] = it_box) -> None:
                _box[0] += 1

            xp, info = spla.gmres(
                op,
                b_gam[:, p],
                M=M_pre,
                rtol=self.krylov_tol,
                atol=0.0,
                restart=40,
                maxiter=max(10, ng),
                callback=_cb,
                callback_type="pr_norm",
            )
            if info != 0:
                raise RuntimeError(
                    f"Implicit Krylov-Schur DDM GMRES did not converge (port={p}, info={info})"
                )
            x_gam[:, p] = xp
            total_it += it_box[0]
        self.last_krylov_iters = total_it
        return self._B[self.gamma_idx, :].T @ x_gam

    def update_subdomain_operator(self, subdomain_idx: int, A_new: sparse.spmatrix) -> None:
        """Re-factor ONLY `subdomain_idx` while reusing all untouched subdomains."""
        self._A = A_new.tocsr()
        self._condense_subdomains([int(subdomain_idx)])


def partition_dofs_by_coord_axis(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    free_dofs: np.ndarray,
    *,
    axis: int = 2,
    n_subdomains: int = 3,
) -> np.ndarray:
    """Assign each free 3D DOF to a slab subdomain along coordinate `axis` (`0=x, 1=y, 2=z`)."""
    cen = vertices[tets, axis].mean(axis=1)
    lo, hi = float(np.min(cen)), float(np.max(cen))
    span = max(hi - lo, 1e-18)
    tet_part = np.clip(
        np.floor((cen - lo) / span * n_subdomains).astype(np.int64), 0, n_subdomains - 1
    )
    n_tot = int(np.max(elem_dofs)) + 1
    dof_part_full = np.full(n_tot, -1, dtype=np.int64)
    for e in range(tets.shape[0]):
        p = int(tet_part[e])
        for gd in elem_dofs[e]:
            if dof_part_full[gd] == -1:
                dof_part_full[gd] = p
    return np.maximum(dof_part_full[free_dofs], 0)


__all__ = ["SubdomainSchur3D", "partition_dofs_by_coord_axis"]
