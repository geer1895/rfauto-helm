"""Optional `[gpu-triton]` fused complex split-SoA kernels with transparent Rust/NumPy CPU fallback.

Strictly follows Iron Rule 1:
- ``fused_bilinear_dot_soa`` computes the **non-conjugate** complex bilinear dot product
  ``sum_i (u_re[i]*v_re[i] - u_im[i]*v_im[i]) + j * sum_i (u_re[i]*v_im[i] + u_im[i]*v_re[i])``
  (ZERO Hermitian conjugation, ZERO ``.vdot``!).
- Optional dependency ``triton>=3.0`` (MIT license) is lazily imported only when available on a
  CUDA-capable host; standard CPU CI transparently executes the exact Rust ``helm_core`` or
  NumPy FP64 fallback (`<= 1e-12` parity vs FP64 golden reference).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np


def is_triton_gpu_available() -> bool:
    """Return True only when both optional ``triton`` and a CUDA GPU runtime are available."""
    if importlib.util.find_spec("triton") is None or importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _get_triton_kernels() -> tuple[Any, Any, Any]:
    """Lazily compile fused Triton split-SoA kernels (invoked only when CUDA + Triton exist)."""
    import triton
    import triton.language as tl

    @triton.jit
    def _csr_spmv_soa_kernel(
        indptr_ptr,
        indices_ptr,
        val_re_ptr,
        val_im_ptr,
        x_re_ptr,
        x_im_ptr,
        y_re_ptr,
        y_im_ptr,
        n_rows,
        BLOCK_ROW: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
        mask = row < n_rows
        r_start = tl.load(indptr_ptr + row, mask=mask, other=0)
        r_end = tl.load(indptr_ptr + row + 1, mask=mask, other=0)
        max_len = tl.max(r_end - r_start, axis=0)
        acc_r = tl.zeros([BLOCK_ROW], dtype=tl.float64)
        acc_i = tl.zeros([BLOCK_ROW], dtype=tl.float64)
        for k in range(0, max_len):
            ptr = r_start + k
            active = mask & (ptr < r_end)
            col = tl.load(indices_ptr + ptr, mask=active, other=0)
            ar = tl.load(val_re_ptr + ptr, mask=active, other=0.0)
            ai = tl.load(val_im_ptr + ptr, mask=active, other=0.0)
            xr = tl.load(x_re_ptr + col, mask=active, other=0.0)
            xi = tl.load(x_im_ptr + col, mask=active, other=0.0)
            acc_r += ar * xr - ai * xi
            acc_i += ar * xi + ai * xr
        tl.store(y_re_ptr + row, acc_r, mask=mask)
        tl.store(y_im_ptr + row, acc_i, mask=mask)

    @triton.jit
    def _bilinear_dot_soa_kernel(
        u_re_ptr,
        u_im_ptr,
        v_re_ptr,
        v_im_ptr,
        out_re_ptr,
        out_im_ptr,
        n_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        ur = tl.load(u_re_ptr + offs, mask=mask, other=0.0)
        ui = tl.load(u_im_ptr + offs, mask=mask, other=0.0)
        vr = tl.load(v_re_ptr + offs, mask=mask, other=0.0)
        vi = tl.load(v_im_ptr + offs, mask=mask, other=0.0)
        # Strictly NON-CONJUGATE complex bilinear product (NEVER conjugate u!)
        part_r = tl.sum(ur * vr - ui * vi, axis=0)
        part_i = tl.sum(ur * vi + ui * vr, axis=0)
        tl.store(out_re_ptr + pid, part_r)
        tl.store(out_im_ptr + pid, part_i)

    return _csr_spmv_soa_kernel, _bilinear_dot_soa_kernel, triton


def fused_csr_spmv_soa(
    indptr: np.ndarray,
    indices: np.ndarray,
    val_re: np.ndarray,
    val_im: np.ndarray,
    x_re: np.ndarray,
    x_im: np.ndarray,
    *,
    prefer_triton: bool = True,
) -> dict[str, Any]:
    """Evaluate split-SoA complex128 CSR SpMV ``y = A x`` via Triton GPU or Rust/NumPy fallback."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    vr = np.ascontiguousarray(val_re, dtype=np.float64)
    vi = np.ascontiguousarray(val_im, dtype=np.float64)
    xr = np.ascontiguousarray(x_re, dtype=np.float64).ravel()
    xi = np.ascontiguousarray(x_im, dtype=np.float64).ravel()
    n_rows = int(ip.size - 1)

    if prefer_triton and is_triton_gpu_available():
        import torch

        spmv_k, _, triton = _get_triton_kernels()
        ip_t = torch.from_numpy(ip).cuda()
        idx_t = torch.from_numpy(idx).cuda()
        vr_t = torch.from_numpy(vr).cuda()
        vi_t = torch.from_numpy(vi).cuda()
        xr_t = torch.from_numpy(xr).cuda()
        xi_t = torch.from_numpy(xi).cuda()
        yr_t = torch.empty(n_rows, dtype=torch.float64, device="cuda")
        yi_t = torch.empty(n_rows, dtype=torch.float64, device="cuda")
        block_row = 64
        grid = (triton.cdiv(n_rows, block_row),)
        spmv_k[grid](ip_t, idx_t, vr_t, vi_t, xr_t, xi_t, yr_t, yi_t, n_rows, BLOCK_ROW=block_row)
        yr = yr_t.cpu().numpy()
        yi = yi_t.cpu().numpy()
        return {
            "y_re": yr,
            "y_im": yi,
            "y": yr + 1j * yi,
            "backend_used": "triton_gpu",
        }

    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "csr_spmv_soa_complex128", None)
        if fn is not None:
            yr, yi = fn(
                np.ascontiguousarray(ip, dtype=np.int64),
                np.ascontiguousarray(idx, dtype=np.int64),
                vr,
                vi,
                xr,
                xi,
            )
            yr_a = np.asarray(yr, dtype=np.float64)
            yi_a = np.asarray(yi, dtype=np.float64)
            return {
                "y_re": yr_a,
                "y_im": yi_a,
                "y": yr_a + 1j * yi_a,
                "backend_used": "rust_cpu_fallback",
            }
    except ImportError:
        pass

    from scipy import sparse

    a_c = sparse.csr_matrix((vr + 1j * vi, idx, ip), shape=(n_rows, xr.size))
    y_c = np.asarray(a_c @ (xr + 1j * xi), dtype=np.complex128)
    return {
        "y_re": np.ascontiguousarray(y_c.real, dtype=np.float64),
        "y_im": np.ascontiguousarray(y_c.imag, dtype=np.float64),
        "y": y_c,
        "backend_used": "numpy_cpu_fallback",
    }


def fused_csr_spmm_soa(
    indptr: np.ndarray,
    indices: np.ndarray,
    val_re: np.ndarray,
    val_im: np.ndarray,
    x_re: np.ndarray,
    x_im: np.ndarray,
    *,
    prefer_triton: bool = True,
) -> dict[str, Any]:
    """Evaluate split-SoA complex128 CSR multi-RHS SpMM ``Y = A X`` (Triton or Rust/NumPy)."""
    ip = np.ascontiguousarray(indptr, dtype=np.int32)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    vr = np.ascontiguousarray(val_re, dtype=np.float64)
    vi = np.ascontiguousarray(val_im, dtype=np.float64)
    xr = np.ascontiguousarray(x_re, dtype=np.float64)
    xi = np.ascontiguousarray(x_im, dtype=np.float64)
    if xr.ndim != 2 or xi.ndim != 2 or xr.shape != xi.shape:
        raise ValueError("x_re and x_im must be 2D arrays of identical shape (N, K)")
    n_rows = int(ip.size - 1)
    n_rhs = int(xr.shape[1])

    if prefer_triton and is_triton_gpu_available():
        yr_cols: list[np.ndarray] = []
        yi_cols: list[np.ndarray] = []
        for col in range(n_rhs):
            out_c = fused_csr_spmv_soa(ip, idx, vr, vi, xr[:, col], xi[:, col], prefer_triton=True)
            yr_cols.append(out_c["y_re"])
            yi_cols.append(out_c["y_im"])
        yr_m = np.column_stack(yr_cols) if n_rhs > 0 else np.zeros((n_rows, 0), dtype=np.float64)
        yi_m = np.column_stack(yi_cols) if n_rhs > 0 else np.zeros((n_rows, 0), dtype=np.float64)
        return {
            "y_re": yr_m,
            "y_im": yi_m,
            "y": yr_m + 1j * yi_m,
            "backend_used": "triton_gpu",
        }

    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "csr_spmm_soa_complex128", None)
        if fn is not None:
            yr, yi = fn(
                np.ascontiguousarray(ip, dtype=np.int64),
                np.ascontiguousarray(idx, dtype=np.int64),
                vr,
                vi,
                xr,
                xi,
            )
            yr_a = np.asarray(yr, dtype=np.float64)
            yi_a = np.asarray(yi, dtype=np.float64)
            return {
                "y_re": yr_a,
                "y_im": yi_a,
                "y": yr_a + 1j * yi_a,
                "backend_used": "rust_cpu_fallback",
            }
    except ImportError:
        pass

    from scipy import sparse

    a_c = sparse.csr_matrix((vr + 1j * vi, idx, ip), shape=(n_rows, xr.shape[0]))
    y_c = np.asarray(a_c @ (xr + 1j * xi), dtype=np.complex128)
    return {
        "y_re": np.ascontiguousarray(y_c.real, dtype=np.float64),
        "y_im": np.ascontiguousarray(y_c.imag, dtype=np.float64),
        "y": y_c,
        "backend_used": "numpy_cpu_fallback",
    }


def fused_bilinear_dot_soa(
    u_re: np.ndarray,
    u_im: np.ndarray,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    prefer_triton: bool = True,
) -> dict[str, Any]:
    """Evaluate strictly NON-CONJUGATE bilinear dot ``u^T v = sum_i u_i * v_i`` (ZERO `.vdot`)."""
    ur = np.ascontiguousarray(u_re, dtype=np.float64).ravel()
    ui = np.ascontiguousarray(u_im, dtype=np.float64).ravel()
    vr = np.ascontiguousarray(v_re, dtype=np.float64).ravel()
    vi = np.ascontiguousarray(v_im, dtype=np.float64).ravel()
    if not (ur.size == ui.size == vr.size == vi.size):
        raise ValueError("All split-SoA vectors u_re, u_im, v_re, v_im must have identical length")
    n = int(ur.size)

    if prefer_triton and is_triton_gpu_available() and n > 0:
        import torch

        _, dot_k, triton = _get_triton_kernels()
        block = 1024
        n_blocks = triton.cdiv(n, block)
        out_r = torch.empty(n_blocks, dtype=torch.float64, device="cuda")
        out_i = torch.empty(n_blocks, dtype=torch.float64, device="cuda")
        dot_k[(n_blocks,)](
            torch.from_numpy(ur).cuda(),
            torch.from_numpy(ui).cuda(),
            torch.from_numpy(vr).cuda(),
            torch.from_numpy(vi).cuda(),
            out_r,
            out_i,
            n,
            BLOCK=block,
        )
        re_val = float(out_r.sum().item())
        im_val = float(out_i.sum().item())
        return {
            "real": re_val,
            "imag": im_val,
            "value": complex(re_val, im_val),
            "non_conjugate": True,
            "backend_used": "triton_gpu",
        }

    # Exact FP64 non-conjugate bilinear reduction (strictly u^T v, never u^H v)
    re_val = float(np.dot(ur, vr) - np.dot(ui, vi))
    im_val = float(np.dot(ur, vi) + np.dot(ui, vr))
    return {
        "real": re_val,
        "imag": im_val,
        "value": complex(re_val, im_val),
        "non_conjugate": True,
        "backend_used": "numpy_cpu_fallback",
    }
