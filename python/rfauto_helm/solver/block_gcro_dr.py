"""Recycled Block-FGMRES / Block-GCRO-DR (Iron Rule 5).

Key invariants:
- Outer SpMM residual (`r = b - A x`) and solution accumulation strictly use `complex128`.
- Inner preconditioner (`precond`) may use equilibrated `complex64` anchor factors.
- Hard caps: `2 <= max_restart_m <= 40`, `0 <= recycle_k <= 16`.
- Uses 3-tier `adaptive_cholesky_qr` (`CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR`).
- Column-wise (port/frequency) Active-Set freezing ONLY (spatial subdomain freezing is banned).
- Asynchronous CPU-thread harmonic Ritz eigensolve via Rust `_helm_core` (`faer`, GIL released).
"""

from __future__ import annotations

import atexit
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import linalg, sparse

from rfauto_helm.solver.ortho import adaptive_cholesky_qr

_RITZ_EXECUTOR: ThreadPoolExecutor | None = None
_RITZ_LOCK = threading.Lock()


def _get_ritz_executor() -> ThreadPoolExecutor:
    global _RITZ_EXECUTOR
    with _RITZ_LOCK:
        if _RITZ_EXECUTOR is None:
            _RITZ_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="helm-ritz")
            atexit.register(_RITZ_EXECUTOR.shutdown, wait=False)
        return _RITZ_EXECUTOR


class _CachedSoACsr:
    """Pre-split complex128 CSR SoA buffers eliminating per-matvec allocation."""

    __slots__ = ("has_rust", "indices", "indptr", "mat", "val_im", "val_re")

    def __init__(self, A: sparse.spmatrix | np.ndarray) -> None:
        self.mat = A
        self.has_rust = False
        self.indptr: np.ndarray | None = None
        self.indices: np.ndarray | None = None
        self.val_re: np.ndarray | None = None
        self.val_im: np.ndarray | None = None
        if sparse.issparse(A) and A.shape[0] >= 64:
            try:
                import rfauto_helm._helm_core  # noqa: F401

                A_csr = sparse.csr_matrix(A)
                self.indptr = np.ascontiguousarray(A_csr.indptr, dtype=np.int64)
                self.indices = np.ascontiguousarray(A_csr.indices, dtype=np.int64)
                self.val_re = np.ascontiguousarray(A_csr.data.real, dtype=np.float64)
                self.val_im = np.ascontiguousarray(A_csr.data.imag, dtype=np.float64)
                self.has_rust = True
            except ImportError:
                pass

    def matvec(self, X: np.ndarray) -> np.ndarray:
        X_f64 = np.asarray(X, dtype=np.complex128)
        if self.has_rust and X_f64.ndim == 2 and X_f64.shape[1] >= 2:
            from rfauto_helm import _helm_core

            assert self.indptr is not None and self.indices is not None
            assert self.val_re is not None and self.val_im is not None
            xr = np.ascontiguousarray(X_f64.real, dtype=np.float64)
            xi = np.ascontiguousarray(X_f64.imag, dtype=np.float64)
            yr, yi = _helm_core.csr_spmm_soa_complex128(
                self.indptr, self.indices, self.val_re, self.val_im, xr, xi
            )
            return np.asarray(yr + 1j * yi, dtype=np.complex128)
        return np.asarray(self.mat @ X_f64, dtype=np.complex128)


def _harmonic_ritz_vectors(H: np.ndarray, k: int) -> np.ndarray | None:
    """Compute `k` smallest-magnitude harmonic Ritz vectors from block Hessenberg `H`."""
    rows, m = H.shape
    if k <= 0 or m == 0 or rows < m:
        return None
    k_eff = min(k, m)
    try:
        from rfauto_helm import _helm_core

        pr, pi, _, _ = _helm_core.harmonic_ritz_vectors_complex128(
            np.ascontiguousarray(H.real, dtype=np.float64),
            np.ascontiguousarray(H.imag, dtype=np.float64),
            k_eff,
        )
        P = np.asarray(pr + 1j * pi, dtype=np.complex128)
        if np.all(np.isfinite(P)):
            return P
    except (ImportError, ValueError, RuntimeError):
        pass

    # Pure SciPy fallback
    H_top = H[:m, :m]
    G = H.conj().T @ H
    B = H_top.conj().T
    try:
        evals, evecs = linalg.eig(G, B, check_finite=False)
    except linalg.LinAlgError:
        return None
    finite = np.isfinite(evals)
    if not np.any(finite):
        return None
    idx_all = np.nonzero(finite)[0]
    idx_sorted = idx_all[np.argsort(np.abs(evals[idx_all]))][:k_eff]
    return np.asarray(evecs[:, idx_sorted], dtype=np.complex128)


@dataclass(slots=True)
class RecycleSubspace:
    """Recycled subspace pair `(U, C)` satisfying `C = A U` (approx) and `C^H C = I`."""

    U: np.ndarray  # (n, k) preconditioned search basis
    C: np.ndarray  # (n, k) orthonormal image basis C^H C = I


@dataclass(slots=True)
class BlockGCRODRResult:
    """Result envelope for a multi-RHS Block-GCRO-DR solve."""

    x: np.ndarray
    converged: bool
    fused: bool
    iterations: int
    rel_residuals: np.ndarray
    col_iters: list[int]
    recycle: RecycleSubspace | None
    elapsed_s: float
    ortho_methods: list[str] = field(default_factory=list)


def _solve_ls(H: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Solve small `(rows, m) x = (rows, nrhs)` least squares via Rust `faer` or SciPy."""
    try:
        from rfauto_helm import _helm_core

        xr, xi = _helm_core.solve_small_ls_complex128(
            np.ascontiguousarray(H.real, dtype=np.float64),
            np.ascontiguousarray(H.imag, dtype=np.float64),
            np.ascontiguousarray(g.real, dtype=np.float64),
            np.ascontiguousarray(g.imag, dtype=np.float64),
        )
        out = np.asarray(xr + 1j * xi, dtype=np.complex128)
        if np.all(np.isfinite(out)):
            return out
    except (ImportError, ValueError, RuntimeError):
        pass
    out_sp, *_ = linalg.lstsq(H, g, check_finite=False)
    return np.asarray(out_sp, dtype=np.complex128)


def _refresh_recycle_space(
    A_op: _CachedSoACsr,
    U_raw: np.ndarray,
    recycle_k: int,
) -> RecycleSubspace | None:
    """Orthonormalize `C = A U_raw` via adaptive CholeskyQR so `C^H C = I`."""
    if recycle_k <= 0 or U_raw.shape[1] == 0:
        return None
    if U_raw.shape[1] > recycle_k:
        U_raw = U_raw[:, :recycle_k]
    AU = A_op.matvec(U_raw)
    norms = np.linalg.norm(AU, axis=0)
    max_n = max(float(np.max(norms)), 1e-30)
    keep = norms > 1e-12 * max_n
    if not np.any(keep):
        return None
    U_keep = U_raw[:, keep] / norms[keep][np.newaxis, :]
    AU_keep = AU[:, keep] / norms[keep][np.newaxis, :]
    C, R, _ = adaptive_cholesky_qr(AU_keep)
    # Transform U to maintain A U = C
    try:
        U_new = linalg.solve_triangular(R.T, U_keep.T, lower=True, check_finite=False).T
    except linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(U_new)) and np.all(np.isfinite(C))):
        return None
    return RecycleSubspace(U=U_new, C=C)


def _update_active_set(
    R: np.ndarray,
    b_norms: np.ndarray,
    active_idx: list[int],
    tol: float,
    step_num: int,
    col_iters: list[int],
) -> tuple[list[int], np.ndarray, float]:
    """Compute column-wise relative residuals and freeze converged columns."""
    r_norms = np.linalg.norm(R, axis=0)
    rel = r_norms / b_norms
    new_active: list[int] = []
    for j in active_idx:
        if rel[j] <= tol:
            if col_iters[j] < 0:
                col_iters[j] = step_num
        else:
            new_active.append(j)
    worst = float(np.max(rel[new_active])) if new_active else float(np.max(rel))
    return new_active, rel, worst


def _project_and_deflate(
    X: np.ndarray,
    R: np.ndarray,
    recycle: RecycleSubspace,
) -> tuple[np.ndarray, np.ndarray]:
    """Project initial residual onto recycled subspace `C` (exact minimum-residual update)."""
    coeff = recycle.C.conj().T @ R
    X = X + recycle.U @ coeff
    R = R - recycle.C @ coeff
    return X, R


def block_gcro_dr_solve(
    A: sparse.spmatrix | np.ndarray,
    B: np.ndarray,
    *,
    precond: Callable[[np.ndarray], np.ndarray] | None = None,
    preconditioner: str = "custom",
    ams_context: dict[str, Any] | None = None,
    x0: np.ndarray | None = None,
    warm_start_guard: bool = False,
    recycle: RecycleSubspace | None = None,
    tol: float = 1e-10,
    max_restart_m: int = 40,
    recycle_k: int = 16,
    max_cycles: int = 8,
    fsm: Any | None = None,
    async_ritz: bool = True,
) -> BlockGCRODRResult:
    """Solve `A X = B` with recycled Block-FGMRES/GCRO-DR & column-wise Active-Set freezing.

    Supports opt-in `preconditioner="ams_p2"` / `"ams_p1"` (passing mesh topology via
    `ams_context={"vertices", "edges", "free_dofs", ...}`) while strictly keeping outer
    residuals in FP64 (`complex128`) and locking `2 <= max_restart_m <= 40, 0 <= recycle_k <= 16`.
    """
    if max_restart_m > 40 or max_restart_m < 2:
        raise ValueError(
            f"Iron Rule 5: max_restart_m must satisfy 2 <= m <= 40, got {max_restart_m}"
        )
    if recycle_k > 16 or recycle_k < 0:
        raise ValueError(f"Iron Rule 5: recycle_k must satisfy 0 <= k <= 16, got {recycle_k}")

    eff_precond: Callable[[np.ndarray], np.ndarray]
    if precond is not None:
        eff_precond = precond
    elif preconditioner == "ams_p2":
        if not sparse.issparse(A) or ams_context is None:
            raise ValueError("preconditioner='ams_p2' requires sparse A and ams_context")
        from rfauto_helm.solver.ams_precond import HierarchicalP2AMSPreconditioner

        ams_p2 = HierarchicalP2AMSPreconditioner(
            A,
            ams_context["vertices"],
            ams_context["edges"],
            ams_context["free_dofs"],
            free_vertices=ams_context.get("free_vertices"),
            omega_smooth=float(ams_context.get("omega_smooth", 0.85)),
            n_smooth=int(ams_context.get("n_smooth", 1)),
            coarse_solver=ams_context.get("coarse_solver", "amg"),
            amg_coarse_limit=int(ams_context.get("amg_coarse_limit", 256)),
        )
        eff_precond = ams_p2.apply
    elif preconditioner == "ams_p1":
        if not sparse.issparse(A) or ams_context is None:
            raise ValueError("preconditioner='ams_p1' requires sparse A and ams_context")
        from rfauto_helm.solver.ams_precond import (
            AMSPreconditioner,
            build_discrete_gradient,
            build_vector_nodal_interp,
        )

        verts = ams_context["vertices"]
        edges = ams_context["edges"]
        fe = ams_context.get("free_edges", ams_context.get("free_dofs"))
        fv = ams_context.get("free_vertices")
        G = build_discrete_gradient(edges, int(verts.shape[0]), free_edges=fe, free_vertices=fv)
        Pi = build_vector_nodal_interp(verts, edges, free_edges=fe, free_vertices=fv)
        ams_p1 = AMSPreconditioner(
            A,
            G,
            Pi,
            coarse_solver=ams_context.get("coarse_solver", "amg"),
            amg_coarse_limit=int(ams_context.get("amg_coarse_limit", 256)),
        )
        eff_precond = ams_p1.apply
    else:
        raise ValueError(
            "Provide either `precond` callable or `preconditioner` in {'ams_p2', 'ams_p1'}"
        )

    t0 = time.perf_counter()
    B_arr = np.asarray(B, dtype=np.complex128)
    is_1d = B_arr.ndim == 1
    B_mat = B_arr[:, np.newaxis] if is_1d else B_arr
    n, p = B_mat.shape

    X = (
        np.zeros((n, p), dtype=np.complex128)
        if x0 is None
        else np.asarray(x0, dtype=np.complex128).reshape(n, p).copy()
    )
    b_norms = np.maximum(np.linalg.norm(B_mat, axis=0), 1e-30)

    col_iters = [-1] * p
    ortho_methods: list[str] = []
    total_iters = 0
    fused = False
    active_idx = list(range(p))

    A_op = _CachedSoACsr(A)
    R = B_mat - A_op.matvec(X)
    # Opt-in Blacklist #7 anti-phase warm-start guard: discard any x0 column that worsens ||r||
    if warm_start_guard and x0 is not None:
        r0_norms = np.linalg.norm(R, axis=0)
        bad_cols = (~np.isfinite(r0_norms)) | (r0_norms >= b_norms)
        if np.any(bad_cols):
            X[:, bad_cols] = 0.0
            R[:, bad_cols] = B_mat[:, bad_cols]
    # Apply incoming recycled subspace immediately against current matrix A
    cur_recycle: RecycleSubspace | None = None
    if recycle is not None and recycle_k > 0 and recycle.U.shape[1] > 0:
        cur_recycle = _refresh_recycle_space(A_op, recycle.U, recycle_k)
        if cur_recycle is not None:
            X, R = _project_and_deflate(X, R, cur_recycle)
            # Recompute true FP64 residual (Iron Rule 5)
            R = B_mat - A_op.matvec(X)

    active_idx, rel_res, _ = _update_active_set(R, b_norms, active_idx, tol, 0, col_iters)
    if not active_idx:
        if fsm is not None:
            fsm.mark_iter_converged()
        return BlockGCRODRResult(
            x=X[:, 0] if is_1d else X,
            converged=True,
            fused=False,
            iterations=0,
            rel_residuals=rel_res,
            col_iters=[max(c, 0) for c in col_iters],
            recycle=cur_recycle,
            elapsed_s=time.perf_counter() - t0,
            ortho_methods=ortho_methods,
        )

    use_async = bool(async_ritz and recycle_k > 0 and max_cycles > 1)
    pending_ritz: Future[np.ndarray | None] | None = None
    pending_Z: np.ndarray | None = None

    for _cycle in range(max_cycles):
        if not active_idx or fused:
            break

        # Collect any completed async harmonic Ritz job from previous cycle
        # P0-8: H_bar has width == pending_Z.shape[1] (deflated Z_eff = Z_mat - U B_c),
        # so P.shape[0] matches pending_Z.shape[1] cleanly on every cycle!
        if pending_ritz is not None:
            P = pending_ritz.result()
            pending_ritz = None
            if P is not None and pending_Z is not None and P.shape[0] == pending_Z.shape[1]:
                cur_recycle = _refresh_recycle_space(A_op, pending_Z @ P, recycle_k)

        # Restrict work strictly to unconverged active columns (column-wise Active-Set)
        R_act = R[:, active_idx]
        n_act = len(active_idx)
        step_cap = max(1, max_restart_m // n_act)

        V_blocks: list[np.ndarray] = []
        Z_blocks: list[np.ndarray] = []
        W_blocks: list[np.ndarray] = []

        V0, beta_blk, m0 = adaptive_cholesky_qr(R_act)
        if m0 == "householder_qr":
            q0_p, r0_p, piv0 = linalg.qr(R_act, mode="economic", pivoting=True, check_finite=False)
            d0 = np.abs(np.diag(r0_p))
            d0_max = float(d0[0]) if d0.size > 0 else 0.0
            rk0 = int(np.sum(d0 > 1e-13 * max(d0_max, 1e-30)))
            if rk0 == 0:
                break
            r0_unpiv = np.zeros_like(r0_p)
            r0_unpiv[:, piv0] = r0_p
            V0 = q0_p[:, :rk0]
            beta_blk = r0_unpiv[:rk0, :]
        ortho_methods.append(m0)
        V_blocks.append(V0)

        # RHS in projected Krylov space: g = [beta_blk; 0; ...]
        g_rows = int(V0.shape[1])
        H_cols: list[np.ndarray] = []
        C_H_cols: list[np.ndarray] = []
        total_dim = 0

        for _step in range(step_cap):
            t_step = time.perf_counter()
            V_cur = V_blocks[-1]
            # Inner preconditioning (may run in complex64 or hierarchical p=2 AMS)
            Z_cur = np.asarray(eff_precond(V_cur), dtype=np.complex128)
            # Outer FP64 matvec (Iron Rule 5)
            W = A_op.matvec(Z_cur)

            # Orthogonalize W against recycled C basis (C^H C = I)
            if cur_recycle is not None and cur_recycle.C.shape[1] > 0:
                c_proj = cur_recycle.C.conj().T @ W
                W = W - cur_recycle.C @ c_proj
                # CGS2 refinement
                c_proj2 = cur_recycle.C.conj().T @ W
                W = W - cur_recycle.C @ c_proj2
                c_proj = c_proj + c_proj2
            else:
                c_proj = np.empty((0, Z_cur.shape[1]), dtype=np.complex128)

            # Block Arnoldi orthogonalization against V_blocks (two-pass CGS2)
            h_entries: list[np.ndarray] = []
            for V_j in V_blocks:
                hj = V_j.conj().T @ W
                W = W - V_j @ hj
                hj2 = V_j.conj().T @ W
                W = W - V_j @ hj2
                h_entries.append(hj + hj2)

            # Adaptive CholeskyQR on the residual block W
            # P0-8: On partial/full happy breakdown (rank-deficient W), use column-pivoted QR +
            # re-orthogonalization against C and V_blocks so Householder dummy columns never
            # corrupt Arnoldi orthogonality ||V^H V - I||!
            V_next, H_sub, m_tag = adaptive_cholesky_qr(W)
            happy_breakdown = False
            if m_tag == "householder_qr":
                q_p, r_p, piv = linalg.qr(W, mode="economic", pivoting=True, check_finite=False)
                r_diag = np.abs(np.diag(r_p))
                r_max = float(r_diag[0]) if r_diag.size > 0 else 0.0
                rank_w = int(np.sum(r_diag > 1e-13 * max(r_max, 1e-30)))
                if rank_w == 0:
                    V_next = np.empty((n, 0), dtype=np.complex128)
                    H_sub = np.empty((0, Z_cur.shape[1]), dtype=np.complex128)
                    happy_breakdown = True
                else:
                    r_unpiv = np.zeros_like(r_p)
                    r_unpiv[:, piv] = r_p
                    V_cand = q_p[:, :rank_w].copy()
                    # Re-orthogonalize kept range columns against C and V_blocks
                    if cur_recycle is not None and cur_recycle.C.shape[1] > 0:
                        V_cand = V_cand - cur_recycle.C @ (cur_recycle.C.conj().T @ V_cand)
                    for V_j in V_blocks:
                        V_cand = V_cand - V_j @ (V_j.conj().T @ V_cand)
                    V_next, R_fix = linalg.qr(V_cand, mode="economic", check_finite=False)
                    H_sub = R_fix @ r_unpiv[:rank_w, :]
            ortho_methods.append(m_tag)

            Z_blocks.append(Z_cur)
            W_blocks.append(W)
            if not happy_breakdown:
                V_blocks.append(V_next)
            C_H_cols.append(c_proj)
            H_cols.append(np.vstack(h_entries + ([H_sub] if not happy_breakdown else [])))
            total_iters += 1

            # Assemble current block Hessenberg matrix H_bar of shape (rows, cols)
            b_cols = sum(c.shape[1] for c in H_cols)
            b_rows = sum(v.shape[1] for v in V_blocks)
            H_bar = np.zeros((b_rows, b_cols), dtype=np.complex128)
            col_pos = 0
            for h_blk in H_cols:
                w_j = h_blk.shape[1]
                H_bar[: h_blk.shape[0], col_pos : col_pos + w_j] = h_blk
                col_pos += w_j

            g_vec = np.zeros((b_rows, n_act), dtype=np.complex128)
            g_vec[:g_rows, :] = beta_blk
            y_sol = _solve_ls(H_bar, g_vec)

            # Monitor projected residual norm against tolerance and Roofline FSM
            proj_res = np.linalg.norm(g_vec - H_bar @ y_sol, axis=0) / b_norms[active_idx]
            worst_proj = float(np.max(proj_res))
            step_dt = time.perf_counter() - t_step
            total_dim = b_cols

            # Early exit if all active columns appear converged or full happy breakdown occurred
            if happy_breakdown or worst_proj <= tol:
                break
            if fsm is not None:
                action = fsm.observe_step(worst_proj, tol, step_dt)
                if action == "reanchor_now":
                    fused = True
                    break
            if total_dim + int(V_blocks[-1].shape[1]) > max_restart_m:
                break

        # Recover full FP64 solution update from Z and recycled U
        Z_mat = np.hstack(Z_blocks)
        b_cols = Z_mat.shape[1]
        b_rows = sum(v.shape[1] for v in V_blocks)
        H_bar = np.zeros((b_rows, b_cols), dtype=np.complex128)
        col_pos = 0
        for h_blk in H_cols:
            w_j = h_blk.shape[1]
            H_bar[: h_blk.shape[0], col_pos : col_pos + w_j] = h_blk
            col_pos += w_j
        g_vec = np.zeros((b_rows, n_act), dtype=np.complex128)
        g_vec[:g_rows, :] = beta_blk
        y_sol = _solve_ls(H_bar, g_vec)

        if cur_recycle is not None and cur_recycle.C.shape[1] > 0:
            B_mat_c = np.hstack(C_H_cols)
            Z_eff = Z_mat - cur_recycle.U @ B_mat_c
        else:
            Z_eff = Z_mat
        dX_act = Z_eff @ y_sol

        X[:, active_idx] = X[:, active_idx] + dX_act
        # True outer FP64 residual check (Iron Rule 5)
        R = B_mat - A_op.matvec(X)
        active_idx, rel_res, _ = _update_active_set(
            R, b_norms, active_idx, tol, total_iters, col_iters
        )

        # Dispatch harmonic Ritz only when more cycles remain and not yet converged
        if recycle_k > 0 and H_bar.shape[1] >= 1 and active_idx and not fused:
            if use_async:
                pending_Z = Z_eff
                pending_ritz = _get_ritz_executor().submit(
                    _harmonic_ritz_vectors, H_bar, min(recycle_k, H_bar.shape[1])
                )
            else:
                P = _harmonic_ritz_vectors(H_bar, min(recycle_k, H_bar.shape[1]))
                if P is not None and P.shape[0] == Z_eff.shape[1]:
                    cur_recycle = _refresh_recycle_space(A_op, Z_eff @ P, recycle_k)
        elif recycle_k > 0 and H_bar.shape[1] >= 1 and not active_idx and not fused:
            # Fast synchronous recycle refresh for next frequency only if cheap
            P = _harmonic_ritz_vectors(H_bar, min(recycle_k, H_bar.shape[1]))
            if P is not None and P.shape[0] == Z_eff.shape[1]:
                cur_recycle = _refresh_recycle_space(A_op, Z_eff @ P, recycle_k)

    # Finalize any pending async harmonic Ritz task
    if pending_ritz is not None:
        P = pending_ritz.result()
        if P is not None and pending_Z is not None and P.shape[0] == pending_Z.shape[1]:
            cur_recycle = _refresh_recycle_space(A_op, pending_Z @ P, recycle_k)

    converged = len(active_idx) == 0
    if converged and fsm is not None:
        fsm.mark_iter_converged()
    return BlockGCRODRResult(
        x=X[:, 0] if is_1d else X,
        converged=converged,
        fused=fused,
        iterations=total_iters,
        rel_residuals=rel_res,
        col_iters=[c if c >= 0 else total_iters for c in col_iters],
        recycle=cur_recycle,
        elapsed_s=time.perf_counter() - t0,
        ortho_methods=ortho_methods,
    )


__all__ = ["BlockGCRODRResult", "RecycleSubspace", "block_gcro_dr_solve"]
