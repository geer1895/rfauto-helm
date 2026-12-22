"""NVIDIA Warp zero-nvcc GPU/CPU semi-affine assembler (Iron Rule 3).

Mandatory invariants:
- Lazily imports `warp` and IMMEDIATELY locks `LaunchArrayAccessMode.STRICT` to prevent
  HMM silent host heap corruption.
- Uses split real/imaginary SoA arrays (`val_re`, `val_im`) instead of AoS `wp.vec2d`.
- Uses Rust-generated Gather-by-DOF mapping / element coloring to eliminate FP64 `atomic_add`
  contention completely.
- Never uses `wp.Tape` autograd through sparse solves or Tile kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse


def import_warp_strict() -> Any:
    """Lazily import NVIDIA Warp and enforce STRICT array access mode on line 1."""
    import warp as wp

    wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.STRICT
    wp.init()
    return wp


def _get_kernels(wp: Any) -> tuple[Any, Any, Any]:
    """Define and cache Warp SoA assembly & semi-affine kernels (lazy, STRICT-safe)."""
    cache_key = "_rfauto_helm_kernels_v1"
    cached = getattr(wp, cache_key, None)
    if cached is not None:
        return cached

    @wp.kernel
    def nedelec_tet_local_km_kernel(
        vertices: wp.array(dtype=wp.float64),  # (N_v * 3,)
        tets: wp.array(dtype=wp.int64),  # (E * 4,)
        elem_signs: wp.array(dtype=wp.float64),  # (E * 6,)
        eps_re: wp.array(dtype=wp.float64),
        eps_im: wp.array(dtype=wp.float64),
        imu_re: wp.array(dtype=wp.float64),
        imu_im: wp.array(dtype=wp.float64),
        out_k_re: wp.array(dtype=wp.float64),  # (E * 36,)
        out_k_im: wp.array(dtype=wp.float64),
        out_m_re: wp.array(dtype=wp.float64),
        out_m_im: wp.array(dtype=wp.float64),
    ) -> None:
        e = wp.tid()
        t0 = tets[e * 4 + 0] * wp.int64(3)
        t1 = tets[e * 4 + 1] * wp.int64(3)
        t2 = tets[e * 4 + 2] * wp.int64(3)
        t3 = tets[e * 4 + 3] * wp.int64(3)

        v0x = vertices[t0 + wp.int64(0)]
        v0y = vertices[t0 + wp.int64(1)]
        v0z = vertices[t0 + wp.int64(2)]
        e1x = vertices[t1 + wp.int64(0)] - v0x
        e1y = vertices[t1 + wp.int64(1)] - v0y
        e1z = vertices[t1 + wp.int64(2)] - v0z
        e2x = vertices[t2 + wp.int64(0)] - v0x
        e2y = vertices[t2 + wp.int64(1)] - v0y
        e2z = vertices[t2 + wp.int64(2)] - v0z
        e3x = vertices[t3 + wp.int64(0)] - v0x
        e3y = vertices[t3 + wp.int64(1)] - v0y
        e3z = vertices[t3 + wp.int64(2)] - v0z

        # Cross products for barycentric gradients
        c23x = e2y * e3z - e2z * e3y
        c23y = e2z * e3x - e2x * e3z
        c23z = e2x * e3y - e2y * e3x
        c31x = e3y * e1z - e3z * e1y
        c31y = e3z * e1x - e3x * e1z
        c31z = e3x * e1y - e3y * e1x
        c12x = e1y * e2z - e1z * e2y
        c12y = e1z * e2x - e1x * e2z
        c12z = e1x * e2y - e1y * e2x

        det = e1x * c23x + e1y * c23y + e1z * c23z
        vol = wp.abs(det) / wp.float64(6.0)
        inv_det = wp.float64(1.0) / det

        gx = wp.vector(
            -(c23x + c31x + c12x) * inv_det,
            c23x * inv_det,
            c31x * inv_det,
            c12x * inv_det,
        )
        gy = wp.vector(
            -(c23y + c31y + c12y) * inv_det,
            c23y * inv_det,
            c31y * inv_det,
            c12y * inv_det,
        )
        gz = wp.vector(
            -(c23z + c31z + c12z) * inv_det,
            c23z * inv_det,
            c31z * inv_det,
            c12z * inv_det,
        )

        # Canonical local edge table: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
        ei = wp.vec4i(0, 0, 0, 1)  # unused directly; explicit branch helper below
        _ = ei

        kr = imu_re[e]
        ki = imu_im[e]
        er = eps_re[e]
        ei_mat = eps_im[e]
        m_factor = vol / wp.float64(20.0)
        base_out = e * 36
        base_s = e * 6

        for a in range(6):
            ia = 0
            ja = 1
            if a == 1:
                ia = 0
                ja = 2
            elif a == 2:
                ia = 0
                ja = 3
            elif a == 3:
                ia = 1
                ja = 2
            elif a == 4:
                ia = 1
                ja = 3
            elif a == 5:
                ia = 2
                ja = 3
            sa = elem_signs[base_s + a]
            cax = wp.float64(2.0) * sa * (gy[ia] * gz[ja] - gz[ia] * gy[ja])
            cay = wp.float64(2.0) * sa * (gz[ia] * gx[ja] - gx[ia] * gz[ja])
            caz = wp.float64(2.0) * sa * (gx[ia] * gy[ja] - gy[ia] * gx[ja])

            for b in range(6):
                ib = 0
                jb = 1
                if b == 1:
                    ib = 0
                    jb = 2
                elif b == 2:
                    ib = 0
                    jb = 3
                elif b == 3:
                    ib = 1
                    jb = 2
                elif b == 4:
                    ib = 1
                    jb = 3
                elif b == 5:
                    ib = 2
                    jb = 3
                sb = elem_signs[base_s + b]
                cbx = wp.float64(2.0) * sb * (gy[ib] * gz[jb] - gz[ib] * gy[jb])
                cby = wp.float64(2.0) * sb * (gz[ib] * gx[jb] - gx[ib] * gz[jb])
                cbz = wp.float64(2.0) * sb * (gx[ib] * gy[jb] - gy[ib] * gx[jb])

                k_val = vol * (cax * cbx + cay * cby + caz * cbz)

                g_jl = gx[ja] * gx[jb] + gy[ja] * gy[jb] + gz[ja] * gz[jb]
                g_jk = gx[ja] * gx[ib] + gy[ja] * gy[ib] + gz[ja] * gz[ib]
                g_il = gx[ia] * gx[jb] + gy[ia] * gy[jb] + gz[ia] * gz[jb]
                g_ik = gx[ia] * gx[ib] + gy[ia] * gy[ib] + gz[ia] * gz[ib]

                w_ik = wp.float64(1.0)
                if ia == ib:
                    w_ik = wp.float64(2.0)
                w_il = wp.float64(1.0)
                if ia == jb:
                    w_il = wp.float64(2.0)
                w_jk = wp.float64(1.0)
                if ja == ib:
                    w_jk = wp.float64(2.0)
                w_jl = wp.float64(1.0)
                if ja == jb:
                    w_jl = wp.float64(2.0)

                m_val = m_factor * sa * sb * (
                    w_ik * g_jl - w_il * g_jk - w_jk * g_il + w_jl * g_ik
                )

                slot = base_out + a * 6 + b
                out_k_re[slot] = k_val * kr
                out_k_im[slot] = k_val * ki
                out_m_re[slot] = m_val * er
                out_m_im[slot] = m_val * ei_mat

    @wp.kernel
    def gather_by_dof_csr_kernel(
        dof_ptr: wp.array(dtype=wp.int64),
        elem_ids: wp.array(dtype=wp.int64),
        local_pos: wp.array(dtype=wp.int64),
        elem_dofs: wp.array(dtype=wp.int64),  # (E * 6,)
        elem_k_re: wp.array(dtype=wp.float64),
        elem_k_im: wp.array(dtype=wp.float64),
        elem_m_re: wp.array(dtype=wp.float64),
        elem_m_im: wp.array(dtype=wp.float64),
        indptr: wp.array(dtype=wp.int64),
        indices: wp.array(dtype=wp.int64),
        csr_k_re: wp.array(dtype=wp.float64),
        csr_k_im: wp.array(dtype=wp.float64),
        csr_m_re: wp.array(dtype=wp.float64),
        csr_m_im: wp.array(dtype=wp.float64),
    ) -> None:
        # One thread exclusively owns one CSR row -> ZERO FP64 atomics!
        row = wp.tid()
        r_start = indptr[row]
        r_end = indptr[row + 1]
        for z in range(int(r_start), int(r_end)):
            csr_k_re[z] = wp.float64(0.0)
            csr_k_im[z] = wp.float64(0.0)
            csr_m_re[z] = wp.float64(0.0)
            csr_m_im[z] = wp.float64(0.0)

        g_start = int(dof_ptr[row])
        g_end = int(dof_ptr[row + 1])
        for p in range(g_start, g_end):
            e = int(elem_ids[p])
            a = int(local_pos[p])
            for b in range(6):
                col = elem_dofs[e * 6 + b]
                slot = e * 36 + a * 6 + b
                # Binary search sorted CSR row for `col`
                lo = int(r_start)
                hi = int(r_end) - 1
                found = int(-1)  # noqa: UP018
                while lo <= hi:
                    mid = (lo + hi) // 2
                    mc = indices[mid]
                    if mc == col:
                        found = int(mid)
                        break
                    elif mc < col:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if found >= 0:
                    csr_k_re[found] = csr_k_re[found] + elem_k_re[slot]
                    csr_k_im[found] = csr_k_im[found] + elem_k_im[slot]
                    csr_m_re[found] = csr_m_re[found] + elem_m_re[slot]
                    csr_m_im[found] = csr_m_im[found] + elem_m_im[slot]

    @wp.kernel
    def semi_affine_combine_soa_kernel(
        k_re: wp.array(dtype=wp.float64),
        k_im: wp.array(dtype=wp.float64),
        m_re: wp.array(dtype=wp.float64),
        m_im: wp.array(dtype=wp.float64),
        c0_re: wp.float64,
        c0_im: wp.float64,
        c1_re: wp.float64,
        c1_im: wp.float64,
        out_re: wp.array(dtype=wp.float64),
        out_im: wp.array(dtype=wp.float64),
    ) -> None:
        i = wp.tid()
        kr = k_re[i]
        ki = k_im[i]
        mr = m_re[i]
        mi = m_im[i]
        out_re[i] = (c0_re * kr - c0_im * ki) + (c1_re * mr - c1_im * mi)
        out_im[i] = (c0_re * ki + c0_im * kr) + (c1_re * mi + c1_im * mr)

    bundle = (
        nedelec_tet_local_km_kernel,
        gather_by_dof_csr_kernel,
        semi_affine_combine_soa_kernel,
    )
    setattr(wp, cache_key, bundle)
    return bundle


def assemble_nedelec_tet_warp(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_r: np.ndarray,
    inv_mu_r: np.ndarray,
    n_dofs: int,
    *,
    device: str | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble complex-symmetric Whitney 1-form `(K, M)` via Warp STRICT SoA zero-atomic kernels.

    Falls back gracefully to Warp `"cpu"` device when no CUDA device is available.
    """
    from rfauto_helm import _helm_core

    wp = import_warp_strict()
    dev = device if device is not None else ("cuda" if wp.is_cuda_available() else "cpu")
    k_local, k_gather, _ = _get_kernels(wp)

    n_elems = int(tets.shape[0])
    # Deterministic Gather-by-DOF map and sorted CSR sparsity skeleton via Rust (zero atomics!)
    dof_ptr_np, elem_ids_np, local_pos_np = _helm_core.build_gather_by_dof_map(
        np.ascontiguousarray(elem_dofs, dtype=np.int64), n_dofs
    )
    indptr_rows: list[int] = [0]
    indices_list: list[np.ndarray] = []
    elem_dofs_np = np.ascontiguousarray(elem_dofs, dtype=np.int64)
    for row in range(n_dofs):
        s = int(dof_ptr_np[row])
        e = int(dof_ptr_np[row + 1])
        if e > s:
            nbr_elems = elem_ids_np[s:e]
            cols = np.unique(elem_dofs_np[nbr_elems].ravel())
        else:
            cols = np.empty(0, dtype=np.int64)
        indices_list.append(cols)
        indptr_rows.append(indptr_rows[-1] + int(cols.size))
    indptr_np = np.asarray(indptr_rows, dtype=np.int64)
    indices_np = (
        np.concatenate(indices_list).astype(np.int64)
        if indices_list
        else np.empty(0, dtype=np.int64)
    )
    nnz = int(indices_np.size)

    v_flat = np.ascontiguousarray(vertices, dtype=np.float64).ravel()
    t_flat = np.ascontiguousarray(tets, dtype=np.int64).ravel()
    s_flat = np.ascontiguousarray(elem_signs, dtype=np.float64).ravel()
    d_flat = elem_dofs_np.ravel()
    er_re = np.ascontiguousarray(np.asarray(eps_r, dtype=np.complex128).real, dtype=np.float64)
    er_im = np.ascontiguousarray(np.asarray(eps_r, dtype=np.complex128).imag, dtype=np.float64)
    mu_re = np.ascontiguousarray(np.asarray(inv_mu_r, dtype=np.complex128).real, dtype=np.float64)
    mu_im = np.ascontiguousarray(np.asarray(inv_mu_r, dtype=np.complex128).imag, dtype=np.float64)

    with wp.ScopedDevice(dev):
        wp_v = wp.array(v_flat, dtype=wp.float64)
        wp_t = wp.array(t_flat, dtype=wp.int64)
        wp_s = wp.array(s_flat, dtype=wp.float64)
        wp_er = wp.array(er_re, dtype=wp.float64)
        wp_ei = wp.array(er_im, dtype=wp.float64)
        wp_mr = wp.array(mu_re, dtype=wp.float64)
        wp_mi = wp.array(mu_im, dtype=wp.float64)

        elem_k_re = wp.zeros(n_elems * 36, dtype=wp.float64)
        elem_k_im = wp.zeros(n_elems * 36, dtype=wp.float64)
        elem_m_re = wp.zeros(n_elems * 36, dtype=wp.float64)
        elem_m_im = wp.zeros(n_elems * 36, dtype=wp.float64)

        wp.launch(
            k_local,
            dim=n_elems,
            inputs=[
                wp_v,
                wp_t,
                wp_s,
                wp_er,
                wp_ei,
                wp_mr,
                wp_mi,
                elem_k_re,
                elem_k_im,
                elem_m_re,
                elem_m_im,
            ],
        )

        wp_dof_ptr = wp.array(dof_ptr_np, dtype=wp.int64)
        wp_elem_ids = wp.array(elem_ids_np, dtype=wp.int64)
        wp_local_pos = wp.array(local_pos_np, dtype=wp.int64)
        wp_elem_dofs = wp.array(d_flat, dtype=wp.int64)
        wp_indptr = wp.array(indptr_np, dtype=wp.int64)
        wp_indices = wp.array(indices_np, dtype=wp.int64)

        csr_k_re = wp.zeros(nnz, dtype=wp.float64)
        csr_k_im = wp.zeros(nnz, dtype=wp.float64)
        csr_m_re = wp.zeros(nnz, dtype=wp.float64)
        csr_m_im = wp.zeros(nnz, dtype=wp.float64)

        wp.launch(
            k_gather,
            dim=n_dofs,
            inputs=[
                wp_dof_ptr,
                wp_elem_ids,
                wp_local_pos,
                wp_elem_dofs,
                elem_k_re,
                elem_k_im,
                elem_m_re,
                elem_m_im,
                wp_indptr,
                wp_indices,
                csr_k_re,
                csr_k_im,
                csr_m_re,
                csr_m_im,
            ],
        )
        wp.synchronize()

        k_data = csr_k_re.numpy() + 1j * csr_k_im.numpy()
        m_data = csr_m_re.numpy() + 1j * csr_m_im.numpy()

    k_csr = sparse.csr_matrix((k_data, indices_np, indptr_np), shape=(n_dofs, n_dofs))
    m_csr = sparse.csr_matrix((m_data, indices_np, indptr_np), shape=(n_dofs, n_dofs))
    return k_csr, m_csr


def capture_and_launch_warp_graph(
    fn: Any,
    *,
    enable_cuda_graph: bool = True,
    cached_graph: Any = None,
) -> Any:
    """Capture & launch repeated Warp GPU work via CUDA Graph (no-op fallback on CPU).

    Inspired by Lightening-FDTD persistent CUDA Graph launches: eliminates microsecond-level
    per-step kernel launch jitter during wideband frequency sweeps on NVIDIA GPUs.
    """
    wp = import_warp_strict()
    dev = wp.get_device()
    can_graph = bool(enable_cuda_graph and getattr(dev, "is_cuda", False))
    if not can_graph:
        fn()
        return None
    if cached_graph is not None:
        wp.capture_launch(cached_graph)
        return cached_graph
    with wp.ScopedCapture() as cap:
        fn()
    wp.capture_launch(cap.graph)
    return cap.graph


__all__ = ["assemble_nedelec_tet_warp", "capture_and_launch_warp_graph", "import_warp_strict"]
