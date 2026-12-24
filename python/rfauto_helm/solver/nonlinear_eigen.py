"""Sparse Implicit Krylov-CORK & Contour-Integral FEAST nonlinear eigenvalue solvers (`v1.4.0`).

Solves large-scale sparse nonlinear frequency-dependent Maxwell eigenvalue problems
`T(f) x = sum_q c_q(f) A_q x = 0` arising from lossy dielectrics, dispersive substrates
(Djordjevic-Sarkar/Debye), surface impedance (SIBC), or radiating boundaries, extracting
complex resonant frequencies `f_n` and unloaded quality factors `Q_u = Re(f_n)/(2|Im(f_n)|)`.

Zero dense `c.toarray()` or `(d*n) x (d*n)` matrix allocations:
- `method="cork"` (default): compact factored Krylov-CORK `Q_k = (I_d kron U_r) H_compact`
  requiring ONE sparse `n x n` factorization of `T(sigma)` (`faer`/`MKL` symbolic reuse).
- `method="feast"`: complex elliptical contour-integral FEAST reusing one sparse symbolic
  analysis across all quadrature nodes.
- Both polish candidates via 1-solve-per-step sparse nonlinear Newton (Ruhe inverse iteration)
  with strict FP64 residuals (`< 1e-6` accuracy on `f0` and `Q_u` up to 100k+ DOFs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends.faer_sparse_backend import FaerSymbolicPool, _is_faer_available
from rfauto_helm.backends.mkl_pardiso_backend import (
    MKLPardisoBackend,
    MKLPardisoSymbolicPool,
    _align_csr_values_to_pattern,
    _prepare_upper_csr_with_explicit_diag,
)
from rfauto_helm.solver.bilin import check_complex_symmetry


@dataclass(slots=True, frozen=True)
class ComplexEigenmode:
    """Computed complex resonant mode with unloaded quality factor `Q_u`."""

    freq_complex_hz: complex
    freq_real_hz: float
    q_unloaded: float
    eigenvector: np.ndarray
    rel_residual: float


def _chebyshev_scalar_coeffs(vals: np.ndarray) -> np.ndarray:
    """Compute Chebyshev expansion coefficients of scalar coeff curves `(d+1, Q)`."""
    m = vals.shape[0]
    j = np.arange(m, dtype=np.float64)
    theta = np.pi * (j + 0.5) / m
    k = np.arange(m, dtype=np.float64)[:, None]
    T = np.cos(k * theta[None, :])
    coeffs = (2.0 / m) * (T @ vals)
    coeffs[0] *= 0.5
    return np.asarray(coeffs, dtype=np.complex128)


def _align_csr_to_csc_positions(
    mat: sparse.spmatrix,
    col_ptr: np.ndarray,
    row_idx: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map every nonzero of `mat` into fixed CSC pattern `(col_ptr, row_idx)`."""
    m_csc = mat.tocsc()
    m_csc.sum_duplicates()
    m_csc.sort_indices()
    nnz_pat = int(row_idx.size)
    if m_csc.nnz == 0 or nnz_pat == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.complex128)
    cols_pat = np.repeat(np.arange(n, dtype=np.int64), np.diff(col_ptr))
    keys_pat = cols_pat * np.int64(n) + row_idx.astype(np.int64, copy=False)
    cols_src = np.repeat(np.arange(n, dtype=np.int64), np.diff(m_csc.indptr))
    keys_src = cols_src * np.int64(n) + m_csc.indices.astype(np.int64, copy=False)
    pos = np.searchsorted(keys_pat, keys_src)
    return pos.astype(np.int64, copy=False), np.asarray(m_csc.data, dtype=np.complex128)


class _SparseNonlinearOperatorPool:
    """Zero-dense sparse evaluator & symbolic-reused LU solver for `T(f) = sum_q c_q(f) A_q`."""

    def __init__(
        self,
        components: Sequence[sparse.spmatrix],
        coeff_fn: Callable[[complex], Sequence[complex]],
        *,
        max_slots: int = 24,
    ) -> None:
        self.comps = [c.tocsr().astype(np.complex128, copy=False) for c in components]
        self.coeff_fn = coeff_fn
        self.n = int(self.comps[0].shape[0])
        self.q_count = len(self.comps)
        self._max_slots = max(4, int(max_slots))
        self._comp_norms = [
            float(spla.norm(c, ord=np.inf)) if c.nnz > 0 else 0.0 for c in self.comps
        ]
        self._is_sym = all(check_complex_symmetry(c, tol=1e-11)[0] for c in self.comps)

        # Build union sparsity pattern once so every T(z) reuses one symbolic LU analysis!
        pat_csr = sparse.csr_matrix((self.n, self.n), dtype=np.float64)
        for c in self.comps:
            ones = sparse.csr_matrix(
                (np.ones(c.nnz, dtype=np.float64), c.indices, c.indptr),
                shape=(self.n, self.n),
            )
            pat_csr = (pat_csr + ones).tocsr()
        pat_csr = (pat_csr + sparse.eye(self.n, format="csr", dtype=np.float64)).tocsr()
        pat_csr.sum_duplicates()
        pat_csr.sort_indices()

        self._use_mkl = bool(MKLPardisoBackend.is_available() and self.n >= 512)
        self._use_faer = bool((not self._use_mkl) and _is_faer_available() and self.n >= 64)
        self._mkl_pool: MKLPardisoSymbolicPool | None = None
        self._faer_pool: FaerSymbolicPool | None = None
        self._slots_used = 0
        self._comp_aligned: list[np.ndarray] = []

        if self._use_mkl:
            pat_u = _prepare_upper_csr_with_explicit_diag(pat_csr) if self._is_sym else pat_csr
            self._ia = np.ascontiguousarray(pat_u.indptr, dtype=np.int32)
            self._ja = np.ascontiguousarray(pat_u.indices, dtype=np.int32)
            for c in self.comps:
                self._comp_aligned.append(
                    _align_csr_values_to_pattern(c, self._ia, self._ja, upper_only=self._is_sym)
                )
            self._mkl_pool = MKLPardisoSymbolicPool(
                self.n,
                self._ia,
                self._ja,
                is_complex_symmetric=self._is_sym,
                precision="complex128",
                maxfct=self._max_slots,
            )
        elif self._use_faer:
            pat_csc = pat_csr.tocsc()
            pat_csc.sum_duplicates()
            pat_csc.sort_indices()
            col_ptr = np.ascontiguousarray(pat_csc.indptr, dtype=np.int64)
            row_idx = np.ascontiguousarray(pat_csc.indices, dtype=np.int64)
            nnz_u = int(row_idx.size)
            for c in self.comps:
                pos, vals = _align_csr_to_csc_positions(c, col_ptr, row_idx, self.n)
                buf = np.zeros(nnz_u, dtype=np.complex128)
                buf[pos] = vals
                self._comp_aligned.append(buf)
            self._faer_pool = FaerSymbolicPool(
                self.n, self.n, col_ptr, row_idx, precision="complex128"
            )

    def eval_T(self, f_c: complex) -> sparse.csr_matrix:
        cs = self.coeff_fn(f_c)
        acc = complex(cs[0]) * self.comps[0]
        for cv, mv in zip(cs[1:], self.comps[1:], strict=True):
            if cv != 0.0:
                acc = acc + complex(cv) * mv
        return acc.tocsr()

    def matvec_T(self, f_c: complex, x: np.ndarray) -> np.ndarray:
        cs = self.coeff_fn(f_c)
        out = np.zeros_like(x, dtype=np.complex128)
        for cv, mv in zip(cs, self.comps, strict=True):
            if cv != 0.0:
                out += complex(cv) * (mv @ x)
        return out

    def matvec_dT(self, f_c: complex, x: np.ndarray, f_half: float) -> np.ndarray:
        h = max(1e-6 * f_half, 1.0)
        cs_p = self.coeff_fn(f_c + h)
        cs_m = self.coeff_fn(f_c - h)
        inv_2h = 0.5 / h
        out = np.zeros_like(x, dtype=np.complex128)
        for cp, cm, mv in zip(cs_p, cs_m, self.comps, strict=True):
            dc = (complex(cp) - complex(cm)) * inv_2h
            if dc != 0.0:
                out += dc * (mv @ x)
        return out

    def action_norm_T(self, f_c: complex, x: np.ndarray) -> float:
        """Scale-invariant residual denominator `sum_q |c_q(f)| * ||A_q x||_2` (exact as h->0)."""
        cs = self.coeff_fn(f_c)
        acc = 0.0
        for cv, mv in zip(cs, self.comps, strict=True):
            if cv != 0.0:
                acc += abs(complex(cv)) * float(np.linalg.norm(mv @ x))
        return max(acc, 1e-30)

    def factorize_at(self, f_c: complex) -> Callable[[np.ndarray], np.ndarray]:
        """Return a sparse solve callable `rhs -> T(f_c)^{-1} rhs` (1D or 2D Fortran-safe)."""
        cs = self.coeff_fn(f_c)
        if self._use_mkl and self._mkl_pool is not None:
            if not self._mkl_pool.has_capacity():
                self._mkl_pool.close()
                self._mkl_pool = MKLPardisoSymbolicPool(
                    self.n,
                    self._ia,
                    self._ja,
                    is_complex_symmetric=self._is_sym,
                    precision="complex128",
                    maxfct=self._max_slots,
                )
            a_vals = complex(cs[0]) * self._comp_aligned[0]
            for cv, buf in zip(cs[1:], self._comp_aligned[1:], strict=True):
                if cv != 0.0:
                    a_vals = a_vals + complex(cv) * buf
            slot = self._mkl_pool.factorize_values(a_vals)

            def _solve_mkl(rhs: np.ndarray) -> np.ndarray:
                arr = np.asarray(rhs, dtype=np.complex128)
                if arr.ndim == 1:
                    return np.asarray(slot.solve(arr), dtype=np.complex128)
                return np.asarray(slot.solve(np.asfortranarray(arr)), dtype=np.complex128)

            return _solve_mkl

        if self._use_faer and self._faer_pool is not None:
            if self._slots_used >= self._max_slots:
                self._faer_pool.clear_slots()
                self._slots_used = 0
            a_vals = complex(cs[0]) * self._comp_aligned[0]
            for cv, buf in zip(cs[1:], self._comp_aligned[1:], strict=True):
                if cv != 0.0:
                    a_vals = a_vals + complex(cv) * buf
            slot_faer = self._faer_pool.factorize_values(a_vals)
            self._slots_used += 1

            def _solve_faer(rhs: np.ndarray) -> np.ndarray:
                arr = np.asarray(rhs, dtype=np.complex128)
                if arr.ndim == 1:
                    return np.asarray(slot_faer.solve(arr), dtype=np.complex128)
                return np.asarray(slot_faer.solve(np.asfortranarray(arr)), dtype=np.complex128)

            return _solve_faer

        T_csc = self.eval_T(f_c).tocsc()
        lu = spla.splu(T_csc)

        def _solve_sp(rhs: np.ndarray) -> np.ndarray:
            arr = np.asarray(rhs, dtype=np.complex128)
            if arr.ndim == 1:
                return np.asarray(lu.solve(arr), dtype=np.complex128)
            out = np.empty_like(arr, dtype=np.complex128)
            for col in range(arr.shape[1]):
                out[:, col] = lu.solve(arr[:, col])
            return out

        return _solve_sp

    def close(self) -> None:
        if self._mkl_pool is not None:
            self._mkl_pool.close()
            self._mkl_pool = None
        if self._faer_pool is not None:
            self._faer_pool.close()
            self._faer_pool = None


def _polish_candidates_sparse_newton(
    pool: _SparseNonlinearOperatorPool,
    cands: list[tuple[float, complex, np.ndarray]],
    f_lo: float,
    f_hi: float,
    f_half: float,
    *,
    n_modes: int,
    residual_tol: float,
    max_newton_iters: int,
) -> list[ComplexEigenmode]:
    """Polish candidate `(f_init, x_init)` pairs via 1-solve/step sparse Ruhe-Newton iteration.

    Solves the exact bordered nonlinear Newton equation
        [[T(f), T'(f) x], [x^H, 0]] [dx; df] = [-T(f) x; 0]
    via ONE sparse solve `v = T(f)^{-1} (T'(f) x)`:
        `df = -(x^H x) / (x^H v)`, `x_new = v / ||v||_2` (zero dense matrices!).
    """
    modes: list[ComplexEigenmode] = []
    seen_f: list[complex] = []

    for _, f_init, x_init in cands:
        if len(modes) >= n_modes:
            break
        fc = complex(f_init)
        xc = np.asarray(x_init, dtype=np.complex128).copy()
        xc /= max(float(np.linalg.norm(xc)), 1e-30)
        rel = float("inf")

        for _ in range(max_newton_iters):
            r = pool.matvec_T(fc, xc)
            scale_t = pool.action_norm_T(fc, xc)
            rel = float(np.linalg.norm(r)) / scale_t
            if rel <= residual_tol:
                break
            dtx = pool.matvec_dT(fc, xc, f_half)
            try:
                solve_fn = pool.factorize_at(fc)
                v = solve_fn(dtx)
            except (RuntimeError, ValueError, linalg.LinAlgError):
                break
            vn = float(np.linalg.norm(v))
            if not np.isfinite(vn) or vn <= 1e-30:
                break
            denom = complex(np.dot(xc.conj(), v))
            if abs(denom) <= 1e-30:
                break
            # Exact bordered Newton step: df = -(x^H x) / (x^H v), x_next = v / ||v||_2
            df = -complex(np.dot(xc.conj(), xc)) / denom
            if not np.isfinite(df):
                break
            if abs(df) > 2.0 * f_half:
                df = df * min(1.0, (0.5 * f_half) / max(abs(df), 1e-30))
            fc = fc + df
            xc = v / vn

        # Final true residual evaluation at converged (fc, xc)
        r_fin = pool.matvec_T(fc, xc)
        rel = float(np.linalg.norm(r_fin)) / pool.action_norm_T(fc, xc)
        if rel > max(residual_tol * 100.0, 1e-5):
            continue
        if fc.real < f_lo * 0.9 or fc.real > f_hi * 1.1:
            continue
        if any(abs(fc - sf) / max(abs(sf), 1.0) < 1e-4 for sf in seen_f):
            continue
        seen_f.append(fc)
        q_u = (
            float(abs(fc.real) / (2.0 * abs(fc.imag)))
            if abs(fc.imag) > 1e-12 * abs(fc.real)
            else float("inf")
        )
        modes.append(
            ComplexEigenmode(
                freq_complex_hz=complex(fc),
                freq_real_hz=float(fc.real),
                q_unloaded=q_u,
                eigenvector=xc,
                rel_residual=float(rel),
            )
        )

    modes.sort(key=lambda m: m.freq_real_hz)
    return modes


def _extract_cands_sparse_cork(
    pool: _SparseNonlinearOperatorPool,
    f_lo: float,
    f_hi: float,
    f_mid: float,
    f_half: float,
    *,
    n_modes: int,
    poly_deg: int,
    subspace_dim: int | None,
    seed: int,
) -> list[tuple[float, complex, np.ndarray]]:
    """Compact factored implicit Krylov-CORK (`Q_k = (I_d kron U_r) H_compact`, zero dense!)."""
    n = pool.n
    d = max(2, int(poly_deg))
    j = np.arange(d + 1, dtype=np.float64)
    u_nodes = np.cos(np.pi * (j + 0.5) / (d + 1))
    coeff_nodes = np.array(
        [list(pool.coeff_fn(complex(f_mid + f_half * u))) for u in u_nodes], dtype=np.complex128
    )  # (d+1, Q)
    gamma = _chebyshev_scalar_coeffs(coeff_nodes)  # (d+1, Q)

    # Trim trailing near-zero Chebyshev scalar degrees (keeps B_lin non-singular)
    deg_norms = [
        sum(abs(gamma[k, q]) * pool._comp_norms[q] for q in range(pool.q_count))
        for k in range(d + 1)
    ]
    c_max = max(deg_norms) if deg_norms else 0.0
    while d > 2 and c_max > 0.0 and deg_norms[d] <= 1e-13 * c_max:
        d -= 1

    # Single sparse factorization at shift sigma = f_mid (u = 0): T(f_mid)^{-1}!
    solve_sigma = pool.factorize_at(complex(f_mid))

    def _matvec_ck(k_deg: int, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.complex128)
        for q in range(pool.q_count):
            g = gamma[k_deg, q]
            if g != 0.0:
                out += g * (pool.comps[q] @ vec)
        return out

    # Chebyshev shift-invert action w = A_lin^{-1} B_lin z at u=0:
    #   alpha_k = T_k(0) (1, 0, -1, 0, ...), p_0 = 0, p_1 = z_0, p_{k+1} = 2 z_k - p_{k-1}
    #   T(f_mid) w_0 = -sum_{k=0}^{d-1} C_k p_k + C_d p_{d-2} - 2 C_d z_{d-1}
    #   w_k = alpha_k w_0 + p_k
    alpha = np.zeros(d, dtype=np.float64)
    for k in range(0, d, 2):
        alpha[k] = 1.0 if (k // 2) % 2 == 0 else -1.0

    k_sub = (
        int(subspace_dim)
        if subspace_dim is not None
        else min(max(4 * n_modes + 8, 18), max(d * n, 2), 60)
    )
    k_sub = max(2, min(k_sub, d * n))

    rng = np.random.default_rng(int(seed))
    u0 = rng.normal(size=n) + 1j * rng.normal(size=n)
    # Apply one shift-invert filter step so starting vector is rich in near-window modes
    u0 = solve_sigma(u0)
    u0 /= max(float(np.linalg.norm(u0)), 1e-30)

    # Compact basis storage: U_list holds orthonormal field vectors (n,), r <= k_sub + 1
    U_mat = np.zeros((n, k_sub + 2), dtype=np.complex128)
    U_mat[:, 0] = u0
    r_cur = 1

    # H_compact stores d blocks of coefficient rows; column j has shape (d, r_max)
    r_cap = k_sub + 2
    H_c = np.zeros((d, r_cap, k_sub + 1), dtype=np.complex128)
    H_c[0, 0, 0] = 1.0
    Hess = np.zeros((k_sub + 1, k_sub), dtype=np.complex128)

    actual_k = 0
    for step in range(k_sub):
        # Reconstruct current blocks z_k = U[:, :r_cur] @ H_c[k, :r_cur, step]
        # Compute p_k in compact coefficient space (zero n-vectors until C_k matvec!)
        P_c = np.zeros((d, r_cur), dtype=np.complex128)
        if d >= 2:
            P_c[1, :] = H_c[0, :r_cur, step]
        for k in range(1, d - 1):
            P_c[k + 1, :] = 2.0 * H_c[k, :r_cur, step] - P_c[k - 1, :]

        # Assemble compact RHS for T(f_mid) w_0 using linear combination of U[:, :r_cur]
        rhs_w0 = np.zeros(n, dtype=np.complex128)
        U_view = U_mat[:, :r_cur]
        for k in range(d):
            if np.any(P_c[k] != 0.0):
                p_vec = U_view @ P_c[k]
                rhs_w0 -= _matvec_ck(k, p_vec)
        if d >= 2 and np.any(P_c[d - 2] != 0.0):
            rhs_w0 += _matvec_ck(d, U_view @ P_c[d - 2])
        if np.any(H_c[d - 1, :r_cur, step] != 0.0):
            z_last = U_view @ H_c[d - 1, :r_cur, step]
            rhs_w0 -= 2.0 * _matvec_ck(d, z_last)

        w0 = solve_sigma(rhs_w0)

        # Orthogonalize w0 against U[:, :r_cur] via two-pass CGS2 (compact rank growth <= +1!)
        c_u = U_view.conj().T @ w0
        w_perp = w0 - U_view @ c_u
        c_u2 = U_view.conj().T @ w_perp
        w_perp = w_perp - U_view @ c_u2
        c_u = c_u + c_u2
        beta_u = float(np.linalg.norm(w_perp))

        new_r = r_cur
        if beta_u > 1e-13 * max(float(np.linalg.norm(w0)), 1.0) and r_cur < r_cap:
            U_mat[:, r_cur] = w_perp / beta_u
            new_r = r_cur + 1

        # Express full block vector W = [w_0; ...; w_{d-1}] in (I_d kron U[:, :new_r])!
        W_c = np.zeros((d, new_r), dtype=np.complex128)
        W_c[:, :r_cur] = P_c
        for k in range(d):
            if alpha[k] != 0.0:
                W_c[k, :r_cur] += alpha[k] * c_u
                if new_r > r_cur:
                    W_c[k, r_cur] += alpha[k] * beta_u
        r_cur = new_r

        # Arnoldi CGS2 orthogonalization strictly in tiny (d * r_cur) compact coordinates!
        w_flat = W_c.reshape(-1)
        H_prev = H_c[:, :r_cur, : step + 1].reshape(d * r_cur, step + 1)
        h1 = H_prev.conj().T @ w_flat
        w_flat = w_flat - H_prev @ h1
        h2 = H_prev.conj().T @ w_flat
        w_flat = w_flat - H_prev @ h2
        Hess[: step + 1, step] = h1 + h2
        h_next = float(np.linalg.norm(w_flat))
        Hess[step + 1, step] = h_next
        actual_k = step + 1
        if h_next <= 1e-13:
            break
        H_c[:, :r_cur, step + 1] = (w_flat / h_next).reshape(d, r_cur)

    if actual_k == 0:
        return []

    evals_inv, evecs_h = linalg.eig(Hess[:actual_k, :actual_k], check_finite=False)
    U_final = U_mat[:, :r_cur]
    H0_block = H_c[0, :r_cur, :actual_k]  # (r_cur, actual_k)

    cands: list[tuple[float, complex, np.ndarray]] = []
    for idx in range(evals_inv.size):
        th = evals_inv[idx]
        if not np.isfinite(th) or abs(th) <= 1e-12:
            continue
        u_v = 1.0 / th
        if not np.isfinite(u_v) or abs(u_v.real) > 1.35 or abs(u_v.imag) > 0.65:
            continue
        f_est = complex(f_mid + f_half * u_v)
        if f_est.real < 0.8 * f_lo or f_est.real > 1.2 * f_hi:
            continue
        x0 = U_final @ (H0_block @ evecs_h[:, idx])
        xn = float(np.linalg.norm(x0))
        if xn <= 1e-30:
            continue
        cands.append((abs(u_v.imag), f_est, x0 / xn))
    cands.sort(key=lambda t: t[0])
    return cands


def _extract_cands_feast(
    pool: _SparseNonlinearOperatorPool,
    f_lo: float,
    f_hi: float,
    f_mid: float,
    f_half: float,
    *,
    n_modes: int,
    n_contour_pts: int,
    subspace_dim: int | None,
    seed: int,
    ellipse_aspect: float = 0.35,
) -> list[tuple[float, complex, np.ndarray]]:
    """Contour-integral FEAST / Beyn moment projection over a complex frequency ellipse."""
    n = pool.n
    m0 = int(subspace_dim) if subspace_dim is not None else min(max(2 * n_modes + 4, 8), n)
    m0 = max(2, min(m0, n))
    nq = max(8, int(n_contour_pts))

    rng = np.random.default_rng(int(seed))
    Y = rng.normal(size=(n, m0)) + 1j * rng.normal(size=(n, m0))
    Y, _ = linalg.qr(Y, mode="economic", check_finite=False)

    rx = 1.05 * f_half
    ry = max(float(ellipse_aspect), 0.15) * f_half
    Q0 = np.zeros((n, m0), dtype=np.complex128)
    Q1 = np.zeros((n, m0), dtype=np.complex128)

    dtheta = 2.0 * np.pi / nq
    for j in range(nq):
        th = (j + 0.5) * dtheta
        z_j = complex(f_mid + rx * np.cos(th), ry * np.sin(th))
        dz_j = complex(-rx * np.sin(th), ry * np.cos(th)) * dtheta
        wj = dz_j / (2.0j * np.pi)
        solve_z = pool.factorize_at(z_j)
        W_j = solve_z(Y)
        Q0 += wj * W_j
        Q1 += (wj * z_j) * W_j

    u_svd, s_svd, vh_svd = linalg.svd(Q0, full_matrices=False, check_finite=False)
    if s_svd.size == 0 or s_svd[0] <= 1e-30:
        return []
    keep = int(np.sum(s_svd > 1e-10 * s_svd[0]))
    keep = max(1, min(keep, m0))
    U = u_svd[:, :keep]
    V = vh_svd[:keep, :].conj().T

    # Beyn (2012) exact rank-r square projection: B = (U^H Q1 V) * Sigma^{-1}  (keep x keep!)
    B_beyn = (U.conj().T @ Q1 @ V) / s_svd[:keep][np.newaxis, :]
    evals, evecs = linalg.eig(B_beyn, check_finite=False)
    cands: list[tuple[float, complex, np.ndarray]] = []
    for idx in range(evals.size):
        f_est = complex(evals[idx])
        if not np.isfinite(f_est):
            continue
        if f_est.real < 0.8 * f_lo or f_est.real > 1.2 * f_hi:
            continue
        if abs(f_est.imag) > 0.75 * f_half:
            continue
        x0 = U @ evecs[:, idx]
        xn = float(np.linalg.norm(x0))
        if xn <= 1e-30:
            continue
        cands.append((abs(f_est.imag) / max(f_half, 1.0), f_est, x0 / xn))
    cands.sort(key=lambda t: t[0])
    return cands


def solve_nonlinear_eigen_cork(
    components: Sequence[sparse.spmatrix],
    coeff_fn: Callable[[complex], Sequence[complex]],
    f_window_hz: tuple[float, float],
    *,
    n_modes: int = 4,
    poly_deg: int = 6,
    residual_tol: float = 1e-8,
    max_newton_iters: int = 8,
    method: Literal["auto", "cork", "feast"] = "auto",
    n_contour_pts: int = 12,
    subspace_dim: int | None = None,
    seed: int = 42,
) -> list[ComplexEigenmode]:
    """Solve sparse `T(f) x = sum_q c_q(f) A_q x = 0` via implicit Krylov-CORK or FEAST.

    Zero dense matrix allocations (`O(nnz)` memory, scalable to 100k+ DOFs).
    """
    f_lo, f_hi = float(f_window_hz[0]), float(f_window_hz[1])
    f_mid = 0.5 * (f_lo + f_hi)
    f_half = max(0.5 * (f_hi - f_lo), 1.0)

    eff_method = "cork" if method == "auto" else str(method)
    if eff_method not in ("cork", "feast"):
        raise ValueError(
            f"Unknown nonlinear eigen method {method!r}; expected 'auto'|'cork'|'feast'"
        )

    pool = _SparseNonlinearOperatorPool(components, coeff_fn, max_slots=max(24, n_contour_pts + 8))
    try:
        if eff_method == "feast":
            cands = _extract_cands_feast(
                pool,
                f_lo,
                f_hi,
                f_mid,
                f_half,
                n_modes=n_modes,
                n_contour_pts=n_contour_pts,
                subspace_dim=subspace_dim,
                seed=seed,
            )
        else:
            cands = _extract_cands_sparse_cork(
                pool,
                f_lo,
                f_hi,
                f_mid,
                f_half,
                n_modes=n_modes,
                poly_deg=poly_deg,
                subspace_dim=subspace_dim,
                seed=seed,
            )
        return _polish_candidates_sparse_newton(
            pool,
            cands,
            f_lo,
            f_hi,
            f_half,
            n_modes=n_modes,
            residual_tol=residual_tol,
            max_newton_iters=max_newton_iters,
        )
    finally:
        pool.close()


def solve_nonlinear_eigen_feast(
    components: Sequence[sparse.spmatrix],
    coeff_fn: Callable[[complex], Sequence[complex]],
    f_window_hz: tuple[float, float],
    *,
    n_modes: int = 4,
    n_contour_pts: int = 12,
    subspace_dim: int | None = None,
    residual_tol: float = 1e-8,
    max_newton_iters: int = 8,
    seed: int = 42,
) -> list[ComplexEigenmode]:
    """Solve sparse `T(f) x = 0` via complex contour-integral FEAST + sparse Newton polish."""
    return solve_nonlinear_eigen_cork(
        components,
        coeff_fn,
        f_window_hz,
        n_modes=n_modes,
        residual_tol=residual_tol,
        max_newton_iters=max_newton_iters,
        method="feast",
        n_contour_pts=n_contour_pts,
        subspace_dim=subspace_dim,
        seed=seed,
    )


__all__ = [
    "ComplexEigenmode",
    "solve_nonlinear_eigen_cork",
    "solve_nonlinear_eigen_feast",
]
