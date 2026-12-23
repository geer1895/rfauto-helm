"""Clean-room format-agnostic Sparse Tensor IR (`CSR` / `BCSR` / `SELL-C-sigma`) wrapper.

Provides:
1. Pure NumPy/SciPy FP64 golden reference functions (`spmv_gold_ref`, `spmm_gold_ref`,
   `bilin_contract_gold_ref`) per Iron Rule 10.
2. `SparseTensorIR` delegating to Rust `rayon` `_helm_core.SparseTensorIrRs` (split real/imag SoA,
   zero OpenMP, zero conjugation in bilinear contractions `u^T A v` / `U^T A V` per Iron Rule 1).
3. Deterministic format auto-selection (`choose_optimal_sparse_format`) across `csr`, `bcsr`,
   and `sell_c_sigma`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.solver.bilin import bilin_batch_dot, bilin_dot


def spmv_gold_ref(A: sparse.spmatrix, x: np.ndarray) -> np.ndarray:
    """Pure NumPy/SciPy FP64 golden reference for complex SpMV `y = A x`."""
    A_csr = A.tocsr().astype(np.complex128, copy=False)
    xv = np.asarray(x, dtype=np.complex128).ravel()
    return np.asarray(A_csr @ xv, dtype=np.complex128)


def spmm_gold_ref(A: sparse.spmatrix, X: np.ndarray) -> np.ndarray:
    """Pure NumPy/SciPy FP64 golden reference for complex SpMM `Y = A X`."""
    A_csr = A.tocsr().astype(np.complex128, copy=False)
    Xm = np.asarray(X, dtype=np.complex128)
    if Xm.ndim == 1:
        Xm = Xm[:, np.newaxis]
    return np.asarray(A_csr @ Xm, dtype=np.complex128)


def bilin_contract_gold_ref(
    A: sparse.spmatrix,
    u: np.ndarray,
    v: np.ndarray,
) -> complex | np.ndarray:
    """Pure NumPy/SciPy FP64 golden reference for non-conjugate bilinear `u^T A v` / `U^T A V`.

    Strictly obeys Iron Rule 1: ZERO complex conjugation (uses `bilin_dot` / `bilin_batch_dot`).
    """
    ua = np.asarray(u, dtype=np.complex128)
    va = np.asarray(v, dtype=np.complex128)
    if ua.ndim == 1 and va.ndim == 1:
        w = spmv_gold_ref(A, va)
        return complex(bilin_dot(ua, w))
    U = ua[:, np.newaxis] if ua.ndim == 1 else ua
    V = va[:, np.newaxis] if va.ndim == 1 else va
    W = spmm_gold_ref(A, V)
    return np.asarray(bilin_batch_dot(U, W), dtype=np.complex128)


def choose_optimal_sparse_format(
    A: sparse.spmatrix,
    *,
    n_rhs_hint: int = 1,
    block_r: int = 2,
    block_c: int = 2,
    slice_c: int = 8,
    sigma: int = 64,
) -> dict[str, Any]:
    """Deterministically recommend `'csr'`, `'bcsr'`, or `'sell_c_sigma'` for matrix `A`."""
    A_csr = A.tocsr().astype(np.complex128, copy=False)
    A_csr.sum_duplicates()
    A_csr.sort_indices()
    nrows, ncols = int(A_csr.shape[0]), int(A_csr.shape[1])
    ip = np.ascontiguousarray(A_csr.indptr, dtype=np.int64)
    idx = np.ascontiguousarray(A_csr.indices, dtype=np.int64)

    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "choose_optimal_sparse_format_rs", None)
        if fn is not None:
            return dict(
                fn(
                    nrows,
                    ncols,
                    ip,
                    idx,
                    int(n_rhs_hint),
                    int(block_r),
                    int(block_c),
                    int(slice_c),
                    int(sigma),
                )
            )
    except ImportError:
        pass

    nnz = int(idx.size)
    row_lens = np.diff(ip).astype(np.float64) if nrows > 0 else np.zeros(0, dtype=np.float64)
    mean = float(np.mean(row_lens)) if row_lens.size else 0.0
    cv = float(np.std(row_lens) / mean) if mean > 1e-12 else 0.0
    is_sell = nrows >= 16 and mean >= 6.0 and (n_rhs_hint >= 2 or cv >= 0.15)
    fmt = "sell_c_sigma" if is_sell else "csr"
    return {
        "format": fmt,
        "nrows": nrows,
        "ncols": ncols,
        "nnz": nnz,
        "mean_nnz_per_row": mean,
        "row_nnz_cv": cv,
        "max_nnz_per_row": int(np.max(row_lens)) if row_lens.size else 0,
        "bcsr_block_r": int(block_r),
        "bcsr_block_c": int(block_c),
        "bcsr_fill_density": 0.0,
        "sell_slice_c": int(slice_c),
        "sell_sigma": int(sigma),
        "sell_padding_ratio": 0.0,
        "reason": f"python_fallback_{fmt}",
    }


class SparseTensorIR:
    """Format-agnostic complex128 sparse operator backed by Rust `SparseTensorIrRs`."""

    def __init__(
        self,
        A: sparse.spmatrix,
        *,
        sparse_format: str = "auto",
        n_rhs_hint: int = 1,
        block_r: int = 2,
        block_c: int = 2,
        slice_c: int = 8,
        sigma: int = 64,
        use_rust: bool = True,
    ) -> None:
        A_csr = A.tocsr().astype(np.complex128, copy=False)
        A_csr.sum_duplicates()
        A_csr.sort_indices()
        self._nrows = int(A_csr.shape[0])
        self._ncols = int(A_csr.shape[1])
        self._csr_fallback: sparse.csr_matrix | None = None
        self._rs: Any = None

        if use_rust:
            try:
                from rfauto_helm import _helm_core

                cls_rs = getattr(_helm_core, "SparseTensorIrRs", None)
                if cls_rs is not None:
                    ip = np.ascontiguousarray(A_csr.indptr, dtype=np.int64)
                    idx = np.ascontiguousarray(A_csr.indices, dtype=np.int64)
                    vr = np.ascontiguousarray(A_csr.data.real, dtype=np.float64)
                    vi = np.ascontiguousarray(A_csr.data.imag, dtype=np.float64)
                    self._rs = cls_rs(
                        self._nrows,
                        self._ncols,
                        ip,
                        idx,
                        vr,
                        vi,
                        str(sparse_format),
                        int(n_rhs_hint),
                        int(block_r),
                        int(block_c),
                        int(slice_c),
                        int(sigma),
                    )
            except ImportError:
                pass

        if self._rs is None:
            self._csr_fallback = A_csr.copy()
            self._fallback_format = (
                "csr" if sparse_format == "auto" else str(sparse_format).lower()
            )

    @property
    def shape(self) -> tuple[int, int]:
        return (self._nrows, self._ncols)

    @property
    def format_name(self) -> str:
        if self._rs is not None:
            return str(self._rs.format_name())
        return self._fallback_format

    @property
    def uses_rust(self) -> bool:
        return self._rs is not None

    def stats(self) -> dict[str, Any]:
        if self._rs is not None:
            return dict(self._rs.stats())
        assert self._csr_fallback is not None
        return {
            "format": self._fallback_format,
            "nrows": self._nrows,
            "ncols": self._ncols,
            "orig_nnz": int(self._csr_fallback.nnz),
            "stored_entries": int(self._csr_fallback.nnz),
            "padding_ratio": 0.0,
            "selection_reason": "scipy_fallback",
        }

    def to_csr(self) -> sparse.csr_matrix:
        """Convert stored format losslessly back to canonical SciPy complex128 CSR."""
        if self._rs is not None:
            d = self._rs.to_csr()
            data = np.asarray(d["val_re"], dtype=np.float64) + 1j * np.asarray(
                d["val_im"], dtype=np.float64
            )
            return sparse.csr_matrix(
                (
                    data,
                    np.asarray(d["indices"], dtype=np.int64),
                    np.asarray(d["indptr"], dtype=np.int64),
                ),
                shape=(int(d["nrows"]), int(d["ncols"])),
                dtype=np.complex128,
            )
        assert self._csr_fallback is not None
        return self._csr_fallback.copy()

    def spmv(self, x: np.ndarray) -> np.ndarray:
        """Compute `y = A x` in FP64 complex128."""
        xv = np.asarray(x, dtype=np.complex128).ravel()
        if self._rs is not None:
            yr, yi = self._rs.spmv(
                np.ascontiguousarray(xv.real, dtype=np.float64),
                np.ascontiguousarray(xv.imag, dtype=np.float64),
            )
            return np.asarray(yr, dtype=np.float64) + 1j * np.asarray(yi, dtype=np.float64)
        assert self._csr_fallback is not None
        return spmv_gold_ref(self._csr_fallback, xv)

    def spmm(self, X: np.ndarray) -> np.ndarray:
        """Compute `Y = A X` for `(ncols, nrhs)` in FP64 complex128."""
        Xm = np.asarray(X, dtype=np.complex128)
        was_1d = Xm.ndim == 1
        if was_1d:
            Xm = Xm[:, np.newaxis]
        if self._rs is not None:
            yr, yi = self._rs.spmm(
                np.ascontiguousarray(Xm.real, dtype=np.float64),
                np.ascontiguousarray(Xm.imag, dtype=np.float64),
            )
            out = np.asarray(yr, dtype=np.float64) + 1j * np.asarray(yi, dtype=np.float64)
            return out[:, 0] if was_1d else out
        assert self._csr_fallback is not None
        out = spmm_gold_ref(self._csr_fallback, Xm)
        return out[:, 0] if was_1d else out

    def bilin_contract(self, u: np.ndarray, v: np.ndarray) -> complex | np.ndarray:
        """Compute strictly non-conjugate bilinear contraction `u^T A v` or `U^T A V`."""
        ua = np.asarray(u, dtype=np.complex128)
        va = np.asarray(v, dtype=np.complex128)
        if ua.ndim == 1 and va.ndim == 1:
            if self._rs is not None:
                re_v, im_v = self._rs.bilin_contract_vec(
                    np.ascontiguousarray(ua.real, dtype=np.float64),
                    np.ascontiguousarray(ua.imag, dtype=np.float64),
                    np.ascontiguousarray(va.real, dtype=np.float64),
                    np.ascontiguousarray(va.imag, dtype=np.float64),
                )
                return complex(float(re_v), float(im_v))
            assert self._csr_fallback is not None
            return bilin_contract_gold_ref(self._csr_fallback, ua, va)

        U = ua[:, np.newaxis] if ua.ndim == 1 else ua
        V = va[:, np.newaxis] if va.ndim == 1 else va
        if self._rs is not None:
            or_m, oi_m = self._rs.bilin_contract_mat(
                np.ascontiguousarray(U.real, dtype=np.float64),
                np.ascontiguousarray(U.imag, dtype=np.float64),
                np.ascontiguousarray(V.real, dtype=np.float64),
                np.ascontiguousarray(V.imag, dtype=np.float64),
            )
            return np.asarray(or_m, dtype=np.float64) + 1j * np.asarray(oi_m, dtype=np.float64)
        assert self._csr_fallback is not None
        return bilin_contract_gold_ref(self._csr_fallback, U, V)


__all__ = [
    "SparseTensorIR",
    "bilin_contract_gold_ref",
    "choose_optimal_sparse_format",
    "spmm_gold_ref",
    "spmv_gold_ref",
]
