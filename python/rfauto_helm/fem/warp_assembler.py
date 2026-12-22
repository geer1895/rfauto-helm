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


# ---------------------------------------------------------------------------
# v1.5.0: p=2 Kirby-Logg STRICT SoA GPU Kernel + CUDA Graph + CPU Fallback
# ---------------------------------------------------------------------------

_P2_LOCAL_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_P2_LOCAL_FACES: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
_P2_CURL_DOFS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19)
_GL4_X = np.array(
    [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262],
    dtype=np.float64,
)
_GL4_W = np.array(
    [0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692],
    dtype=np.float64,
)
_GL3_X = np.array([0.11270166537925831, 0.5, 0.8872983346207417], dtype=np.float64)
_GL3_W = np.array([0.2777777777777778, 0.4444444444444444, 0.2777777777777778], dtype=np.float64)

_REF_TENSORS_P2_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def compute_p2_kirby_logg_reference_tensors() -> tuple[np.ndarray, np.ndarray]:
    """Compute exact L1 FP64 Kirby-Logg reference tensors `(T_mass, T_curl)` for `p=2` tets.

    - `T_mass`: shape `(6, 210)` (upper triangle of 20x20 local mass matrix, ~9.8 KB)
    - `T_curl`: shape `(6, 105)` (upper triangle of 14x14 nonzero-curl DOFs, ~4.9 KB)
    Matches `crates/helm_core/src/assembly_p2.rs` to machine precision (`<= 1e-15`).
    """
    global _REF_TENSORS_P2_CACHE
    if _REF_TENSORS_P2_CACHE is not None:
        return _REF_TENSORS_P2_CACHE

    grad_l = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    edge_curl = np.array([2.0 * np.cross(grad_l[a], grad_l[b]) for a, b in _P2_LOCAL_EDGES])
    face_cross = [
        (np.cross(grad_l[b], grad_l[c]), np.cross(grad_l[c], grad_l[a]))
        for a, b, c in _P2_LOCAL_FACES
    ]

    t_mass = np.zeros((6, 210), dtype=np.float64)
    t_curl = np.zeros((6, 105), dtype=np.float64)
    phi = np.zeros((20, 3), dtype=np.float64)
    cphi = np.zeros((20, 3), dtype=np.float64)

    for iu in range(4):
        u, wu = float(_GL4_X[iu]), float(_GL4_W[iu])
        omu = 1.0 - u
        for iv in range(3):
            v, wv = float(_GL3_X[iv]), float(_GL3_W[iv])
            omv = 1.0 - v
            for iw in range(3):
                w, ww = float(_GL3_X[iw]), float(_GL3_W[iw])
                l1 = u
                l2 = omu * v
                l3 = omu * omv * w
                l0 = 1.0 - l1 - l2 - l3
                lv = (l0, l1, l2, l3)
                wq = (wu * wv * ww) * (omu * omu) * omv

                for loc, (a, b) in enumerate(_P2_LOCAL_EDGES):
                    phi[loc] = lv[a] * grad_l[b] - lv[b] * grad_l[a]
                    cphi[loc] = edge_curl[loc]
                    phi[6 + loc] = lv[a] * grad_l[b] + lv[b] * grad_l[a]
                    cphi[6 + loc] = 0.0
                for fl, (i0, i1, i2) in enumerate(_P2_LOCAL_FACES):
                    g12, g20 = face_cross[fl]
                    idx1 = 12 + 2 * fl
                    t1 = lv[i1] * grad_l[i2] - lv[i2] * grad_l[i1]
                    phi[idx1] = lv[i0] * t1
                    cphi[idx1] = np.cross(grad_l[i0], t1) + 2.0 * lv[i0] * g12
                    t2 = lv[i2] * grad_l[i0] - lv[i0] * grad_l[i2]
                    phi[idx1 + 1] = lv[i1] * t2
                    cphi[idx1 + 1] = np.cross(grad_l[i1], t2) + 2.0 * lv[i1] * g20

                p = 0
                for i in range(20):
                    u_v = phi[i]
                    for j in range(i, 20):
                        v_v = phi[j]
                        t_mass[0, p] += wq * (u_v[0] * v_v[0])
                        t_mass[1, p] += wq * (u_v[0] * v_v[1] + u_v[1] * v_v[0])
                        t_mass[2, p] += wq * (u_v[0] * v_v[2] + u_v[2] * v_v[0])
                        t_mass[3, p] += wq * (u_v[1] * v_v[1])
                        t_mass[4, p] += wq * (u_v[1] * v_v[2] + u_v[2] * v_v[1])
                        t_mass[5, p] += wq * (u_v[2] * v_v[2])
                        p += 1

                pc = 0
                for ci in range(14):
                    u_v = cphi[_P2_CURL_DOFS[ci]]
                    for cj in range(ci, 14):
                        v_v = cphi[_P2_CURL_DOFS[cj]]
                        t_curl[0, pc] += wq * (u_v[0] * v_v[0])
                        t_curl[1, pc] += wq * (u_v[0] * v_v[1] + u_v[1] * v_v[0])
                        t_curl[2, pc] += wq * (u_v[0] * v_v[2] + u_v[2] * v_v[0])
                        t_curl[3, pc] += wq * (u_v[1] * v_v[1])
                        t_curl[4, pc] += wq * (u_v[1] * v_v[2] + u_v[2] * v_v[1])
                        t_curl[5, pc] += wq * (u_v[2] * v_v[2])
                        pc += 1

    _REF_TENSORS_P2_CACHE = (
        np.ascontiguousarray(t_mass, dtype=np.float64),
        np.ascontiguousarray(t_curl, dtype=np.float64),
    )
    return _REF_TENSORS_P2_CACHE


def _face_perm_matrix_2x2(n_a: int, n_b: int, n_c: int) -> np.ndarray | None:
    if n_a < n_b:
        if n_b < n_c:
            return None
        perm = (0, 2, 1) if n_a < n_c else (2, 0, 1)
    elif n_a < n_c:
        perm = (1, 0, 2)
    elif n_b < n_c:
        perm = (1, 2, 0)
    else:
        perm = (2, 1, 0)
    table = {
        (0, 2, 1): np.array([[-1.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        (1, 0, 2): np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64),
        (1, 2, 0): np.array([[0.0, 1.0], [-1.0, -1.0]], dtype=np.float64),
        (2, 0, 1): np.array([[-1.0, -1.0], [1.0, 0.0]], dtype=np.float64),
        (2, 1, 0): np.array([[1.0, 1.0], [0.0, -1.0]], dtype=np.float64),
    }
    return table[perm]


def _normalize_material_diag(arr: np.ndarray, n_elems: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 1:
        if a.size != n_elems:
            raise ValueError(f"Expected material length {n_elems}, got {a.size}")
        return np.ascontiguousarray(np.repeat(a[:, np.newaxis], 3, axis=1), dtype=np.complex128)
    if a.shape != (n_elems, 3):
        raise ValueError(f"Expected material shape ({n_elems}, 3), got {a.shape}")
    return np.ascontiguousarray(a, dtype=np.complex128)


def assemble_nedelec_p2_kirby_logg_cpu_ref(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_r: np.ndarray,
    inv_mu_r: np.ndarray,
    n_dofs: int,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Pure NumPy FP64 Kirby-Logg reference-tensor contraction for `p=2` tets (golden fallback)."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tets_a = np.ascontiguousarray(tets, dtype=np.int64)
    dofs_a = np.ascontiguousarray(elem_dofs, dtype=np.int64)
    signs_a = np.ascontiguousarray(elem_signs, dtype=np.float64)
    n_elems = int(tets_a.shape[0])
    eps_d = _normalize_material_diag(eps_r, n_elems)
    imu_d = _normalize_material_diag(inv_mu_r, n_elems)
    t_mass, t_curl = compute_p2_kirby_logg_reference_tensors()

    triu_20 = np.triu_indices(20)
    triu_14 = np.triu_indices(14)
    curl_idx = np.asarray(_P2_CURL_DOFS, dtype=np.int64)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    k_vals_l: list[np.ndarray] = []
    m_vals_l: list[np.ndarray] = []
    ii20, jj20 = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii20_f, jj20_f = ii20.ravel(), jj20.ravel()

    for e in range(n_elems):
        nd = tets_a[e]
        v0 = verts[nd[0]]
        J = np.column_stack([verts[nd[1]] - v0, verts[nd[2]] - v0, verts[nd[3]] - v0])
        abs_det = abs(float(np.linalg.det(J)))
        J_inv = np.linalg.inv(J)

        # 6 symmetric metric scalars: G_mass = |det J| J^{-1} diag(eps) J^{-T},
        # G_curl = (1/|det J|) J^T diag(inv_mu) J
        G_m = abs_det * ((J_inv * eps_d[e][np.newaxis, :]) @ J_inv.T)
        G_c = (1.0 / abs_det) * ((J.T * imu_d[e][np.newaxis, :]) @ J)
        gm_vec = np.array(
            [G_m[0, 0], G_m[0, 1], G_m[0, 2], G_m[1, 1], G_m[1, 2], G_m[2, 2]],
            dtype=np.complex128,
        )
        gc_vec = np.array(
            [G_c[0, 0], G_c[0, 1], G_c[0, 2], G_c[1, 1], G_c[1, 2], G_c[2, 2]],
            dtype=np.complex128,
        )

        m_upper = gm_vec @ t_mass  # (210,)
        M_loc = np.zeros((20, 20), dtype=np.complex128)
        M_loc[triu_20] = m_upper
        M_loc[(triu_20[1], triu_20[0])] = m_upper

        k_upper = gc_vec @ t_curl  # (105,)
        K_14 = np.zeros((14, 14), dtype=np.complex128)
        K_14[triu_14] = k_upper
        K_14[(triu_14[1], triu_14[0])] = k_upper
        K_loc = np.zeros((20, 20), dtype=np.complex128)
        K_loc[np.ix_(curl_idx, curl_idx)] = K_14

        # Apply canonical order-1 edge signs (0..5) and 2x2 face permutation matrices (12..19)
        s6 = signs_a[e, :6]
        M_loc[:6, :] *= s6[:, np.newaxis]
        M_loc[:, :6] *= s6[np.newaxis, :]
        K_loc[:6, :] *= s6[:, np.newaxis]
        K_loc[:, :6] *= s6[np.newaxis, :]

        for fl, (fa, fb, fc) in enumerate(_P2_LOCAL_FACES):
            pmat = _face_perm_matrix_2x2(int(nd[fa]), int(nd[fb]), int(nd[fc]))
            if pmat is None:
                continue
            s0, s1 = 12 + 2 * fl, 14 + 2 * fl
            M_loc[s0:s1, :] = pmat @ M_loc[s0:s1, :]
            M_loc[:, s0:s1] = M_loc[:, s0:s1] @ pmat.T
            K_loc[s0:s1, :] = pmat @ K_loc[s0:s1, :]
            K_loc[:, s0:s1] = K_loc[:, s0:s1] @ pmat.T

        gd = dofs_a[e]
        rows_l.append(gd[ii20_f])
        cols_l.append(gd[jj20_f])
        k_vals_l.append(K_loc.ravel())
        m_vals_l.append(M_loc.ravel())

    if not rows_l:
        z = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
        return z, z
    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    K_csr = sparse.csr_matrix((np.concatenate(k_vals_l), (r_all, c_all)), shape=(n_dofs, n_dofs))
    M_csr = sparse.csr_matrix((np.concatenate(m_vals_l), (r_all, c_all)), shape=(n_dofs, n_dofs))
    K_csr.sum_duplicates()
    M_csr.sum_duplicates()
    return K_csr, M_csr


def _get_p2_warp_kernels(wp: Any) -> tuple[Any, Any]:
    """Define and cache `p=2` Kirby-Logg STRICT SoA local & zero-atomic gather kernels."""
    cache_key = "_rfauto_helm_p2_kl_kernels_v150"
    cached = getattr(wp, cache_key, None)
    if cached is not None:
        return cached

    @wp.kernel
    def nedelec_p2_kirby_logg_local_kernel(
        gm_re: wp.array(dtype=wp.float64),  # (E * 6,)
        gm_im: wp.array(dtype=wp.float64),
        gc_re: wp.array(dtype=wp.float64),  # (E * 6,)
        gc_im: wp.array(dtype=wp.float64),
        t_mass: wp.array(dtype=wp.float64),  # (6 * 210,)
        t_curl: wp.array(dtype=wp.float64),  # (6 * 105,)
        triu20_r: wp.array(dtype=wp.int64),  # (210,)
        triu20_c: wp.array(dtype=wp.int64),  # (210,)
        triu14_r: wp.array(dtype=wp.int64),  # (105,) mapped into 0..19
        triu14_c: wp.array(dtype=wp.int64),  # (105,) mapped into 0..19
        elem_trans: wp.array(dtype=wp.float64),  # (E * 400,) row-major orientation transform T_e
        out_k_re: wp.array(dtype=wp.float64),  # (E * 400,)
        out_k_im: wp.array(dtype=wp.float64),
        out_m_re: wp.array(dtype=wp.float64),
        out_m_im: wp.array(dtype=wp.float64),
    ) -> None:
        e = wp.tid()
        base6 = e * 6
        base400 = e * 400
        # Zero local 20x20 scratch in global SoA slot (no heap alloc, exclusive per thread)
        for idx in range(400):
            out_k_re[base400 + idx] = wp.float64(0.0)
            out_k_im[base400 + idx] = wp.float64(0.0)
            out_m_re[base400 + idx] = wp.float64(0.0)
            out_m_im[base400 + idx] = wp.float64(0.0)

        # Contract 6 metric scalars with L1 constant T_mass (210 upper entries)
        for p in range(210):
            mr = wp.float64(0.0)
            mi = wp.float64(0.0)
            for c in range(6):
                tv = t_mass[c * 210 + p]
                mr = mr + gm_re[base6 + c] * tv
                mi = mi + gm_im[base6 + c] * tv
            ri = int(triu20_r[p])
            ci = int(triu20_c[p])
            out_m_re[base400 + ri * 20 + ci] = mr
            out_m_im[base400 + ri * 20 + ci] = mi
            out_m_re[base400 + ci * 20 + ri] = mr
            out_m_im[base400 + ci * 20 + ri] = mi

        # Contract 6 metric scalars with constant T_curl (105 upper entries, 14 curl DOFs)
        for p in range(105):
            kr = wp.float64(0.0)
            ki = wp.float64(0.0)
            for c in range(6):
                tv = t_curl[c * 105 + p]
                kr = kr + gc_re[base6 + c] * tv
                ki = ki + gc_im[base6 + c] * tv
            ri = int(triu14_r[p])
            ci = int(triu14_c[p])
            out_k_re[base400 + ri * 20 + ci] = kr
            out_k_im[base400 + ri * 20 + ci] = ki
            out_k_re[base400 + ci * 20 + ri] = kr
            out_k_im[base400 + ci * 20 + ri] = ki

        # Apply orientation transform T_e (diagonal signs on 0..5 + 2x2 face perms on 12..19)
        for i in range(6):
            si = elem_trans[base400 + i * 20 + i]
            for j in range(20):
                out_m_re[base400 + i * 20 + j] = out_m_re[base400 + i * 20 + j] * si
                out_m_im[base400 + i * 20 + j] = out_m_im[base400 + i * 20 + j] * si
                out_k_re[base400 + i * 20 + j] = out_k_re[base400 + i * 20 + j] * si
                out_k_im[base400 + i * 20 + j] = out_k_im[base400 + i * 20 + j] * si
        for j in range(6):
            sj = elem_trans[base400 + j * 20 + j]
            for i in range(20):
                out_m_re[base400 + i * 20 + j] = out_m_re[base400 + i * 20 + j] * sj
                out_m_im[base400 + i * 20 + j] = out_m_im[base400 + i * 20 + j] * sj
                out_k_re[base400 + i * 20 + j] = out_k_re[base400 + i * 20 + j] * sj
                out_k_im[base400 + i * 20 + j] = out_k_im[base400 + i * 20 + j] * sj
        for fl in range(4):
            s0 = 12 + 2 * fl
            s1 = s0 + 1
            p00 = elem_trans[base400 + s0 * 20 + s0]
            p01 = elem_trans[base400 + s0 * 20 + s1]
            p10 = elem_trans[base400 + s1 * 20 + s0]
            p11 = elem_trans[base400 + s1 * 20 + s1]
            for j in range(20):
                mr0 = out_m_re[base400 + s0 * 20 + j]
                mr1 = out_m_re[base400 + s1 * 20 + j]
                mi0 = out_m_im[base400 + s0 * 20 + j]
                mi1 = out_m_im[base400 + s1 * 20 + j]
                out_m_re[base400 + s0 * 20 + j] = p00 * mr0 + p01 * mr1
                out_m_re[base400 + s1 * 20 + j] = p10 * mr0 + p11 * mr1
                out_m_im[base400 + s0 * 20 + j] = p00 * mi0 + p01 * mi1
                out_m_im[base400 + s1 * 20 + j] = p10 * mi0 + p11 * mi1
                kr0 = out_k_re[base400 + s0 * 20 + j]
                kr1 = out_k_re[base400 + s1 * 20 + j]
                ki0 = out_k_im[base400 + s0 * 20 + j]
                ki1 = out_k_im[base400 + s1 * 20 + j]
                out_k_re[base400 + s0 * 20 + j] = p00 * kr0 + p01 * kr1
                out_k_re[base400 + s1 * 20 + j] = p10 * kr0 + p11 * kr1
                out_k_im[base400 + s0 * 20 + j] = p00 * ki0 + p01 * ki1
                out_k_im[base400 + s1 * 20 + j] = p10 * ki0 + p11 * ki1
            for i in range(20):
                mr0 = out_m_re[base400 + i * 20 + s0]
                mr1 = out_m_re[base400 + i * 20 + s1]
                mi0 = out_m_im[base400 + i * 20 + s0]
                mi1 = out_m_im[base400 + i * 20 + s1]
                out_m_re[base400 + i * 20 + s0] = mr0 * p00 + mr1 * p01
                out_m_re[base400 + i * 20 + s1] = mr0 * p10 + mr1 * p11
                out_m_im[base400 + i * 20 + s0] = mi0 * p00 + mi1 * p01
                out_m_im[base400 + i * 20 + s1] = mi0 * p10 + mi1 * p11
                kr0 = out_k_re[base400 + i * 20 + s0]
                kr1 = out_k_re[base400 + i * 20 + s1]
                ki0 = out_k_im[base400 + i * 20 + s0]
                ki1 = out_k_im[base400 + i * 20 + s1]
                out_k_re[base400 + i * 20 + s0] = kr0 * p00 + kr1 * p01
                out_k_re[base400 + i * 20 + s1] = kr0 * p10 + kr1 * p11
                out_k_im[base400 + i * 20 + s0] = ki0 * p00 + ki1 * p01
                out_k_im[base400 + i * 20 + s1] = ki0 * p10 + ki1 * p11

    @wp.kernel
    def gather_by_dof_p2_csr_kernel(
        dof_ptr: wp.array(dtype=wp.int64),
        elem_ids: wp.array(dtype=wp.int64),
        local_pos: wp.array(dtype=wp.int64),
        elem_dofs: wp.array(dtype=wp.int64),  # (E * 20,)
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
            for b in range(20):
                col = elem_dofs[e * 20 + b]
                slot = e * 400 + a * 20 + b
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

    bundle = (nedelec_p2_kirby_logg_local_kernel, gather_by_dof_p2_csr_kernel)
    setattr(wp, cache_key, bundle)
    return bundle


def _is_warp_available() -> bool:
    try:
        import warp  # noqa: F401

        return True
    except (ImportError, OSError, RuntimeError):
        return False


class WarpP2AssemblySession:
    """Reusable `p=2` Kirby-Logg STRICT SoA Warp assembly session with CUDA Graph & CPU fallback."""

    def __init__(
        self,
        tets: np.ndarray,
        elem_dofs: np.ndarray,
        elem_signs: np.ndarray,
        n_dofs: int,
        *,
        device: str | None = None,
        enable_cuda_graph: bool = True,
        prefer_cpu_fallback: bool = False,
    ) -> None:
        self.tets = np.ascontiguousarray(tets, dtype=np.int64)
        self.elem_dofs = np.ascontiguousarray(elem_dofs, dtype=np.int64)
        self.elem_signs = np.ascontiguousarray(elem_signs, dtype=np.float64)
        self.n_elems = int(self.tets.shape[0])
        self.n_dofs = int(n_dofs)
        self.device = device
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.prefer_cpu_fallback = bool(prefer_cpu_fallback)

        self.last_backend: str = "uninitialized"
        self.strict_mode_verified: bool = False
        self.cuda_graph_captured: bool = False
        self.n_assemblies: int = 0
        self._cached_graph: Any = None
        self._wp_state: dict[str, Any] | None = None

    def _compute_element_metrics_and_trans(
        self,
        vertices: np.ndarray,
        eps_diag: np.ndarray,
        imu_diag: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        gm_re = np.empty((self.n_elems, 6), dtype=np.float64)
        gm_im = np.empty((self.n_elems, 6), dtype=np.float64)
        gc_re = np.empty((self.n_elems, 6), dtype=np.float64)
        gc_im = np.empty((self.n_elems, 6), dtype=np.float64)
        trans = np.zeros((self.n_elems, 20, 20), dtype=np.float64)
        for e in range(self.n_elems):
            nd = self.tets[e]
            v0 = verts[nd[0]]
            J = np.column_stack([verts[nd[1]] - v0, verts[nd[2]] - v0, verts[nd[3]] - v0])
            abs_det = abs(float(np.linalg.det(J)))
            J_inv = np.linalg.inv(J)
            Gm = abs_det * ((J_inv * eps_diag[e][np.newaxis, :]) @ J_inv.T)
            Gc = (1.0 / abs_det) * ((J.T * imu_diag[e][np.newaxis, :]) @ J)
            gm_v = np.array([Gm[0, 0], Gm[0, 1], Gm[0, 2], Gm[1, 1], Gm[1, 2], Gm[2, 2]])
            gc_v = np.array([Gc[0, 0], Gc[0, 1], Gc[0, 2], Gc[1, 1], Gc[1, 2], Gc[2, 2]])
            gm_re[e] = gm_v.real
            gm_im[e] = gm_v.imag
            gc_re[e] = gc_v.real
            gc_im[e] = gc_v.imag
            for i in range(6):
                trans[e, i, i] = self.elem_signs[e, i]
            for fl, (fa, fb, fc) in enumerate(_P2_LOCAL_FACES):
                s0 = 12 + 2 * fl
                pmat = _face_perm_matrix_2x2(int(nd[fa]), int(nd[fb]), int(nd[fc]))
                if pmat is None:
                    trans[e, s0, s0] = 1.0
                    trans[e, s0 + 1, s0 + 1] = 1.0
                else:
                    trans[e, s0 : s0 + 2, s0 : s0 + 2] = pmat
        return gm_re.ravel(), gm_im.ravel(), gc_re.ravel(), gc_im.ravel(), trans.ravel()

    def assemble(
        self,
        vertices: np.ndarray,
        eps_r: np.ndarray,
        inv_mu_r: np.ndarray,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """Assemble `(K_csr, M_csr)` using Warp STRICT SoA GPU/CPU or transparent Rust/NumPy CPU."""
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        eps_d = _normalize_material_diag(eps_r, self.n_elems)
        imu_d = _normalize_material_diag(inv_mu_r, self.n_elems)
        self.n_assemblies += 1

        use_warp = (not self.prefer_cpu_fallback) and _is_warp_available()
        if use_warp and self.device == "auto":
            wp_probe = import_warp_strict()
            if not wp_probe.is_cuda_available():
                use_warp = False

        if not use_warp:
            # Transparent CPU fallback: pure-Rust Kirby-Logg rayon kernel -> NumPy FP64 golden ref
            try:
                from rfauto_helm import _helm_core

                fn_rs = getattr(_helm_core, "assemble_nedelec_p2_tet_aniso_csr", None)
                if fn_rs is not None:
                    out = fn_rs(
                        verts,
                        self.tets,
                        self.elem_dofs,
                        self.elem_signs,
                        self.n_dofs,
                        np.ascontiguousarray(eps_d.real, dtype=np.float64),
                        np.ascontiguousarray(eps_d.imag, dtype=np.float64),
                        np.ascontiguousarray(imu_d.real, dtype=np.float64),
                        np.ascontiguousarray(imu_d.imag, dtype=np.float64),
                    )
                    self.last_backend = "rust_cpu_fallback"
                    K_c = sparse.csr_matrix(
                        (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]),
                        shape=(self.n_dofs, self.n_dofs),
                    )
                    M_c = sparse.csr_matrix(
                        (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]),
                        shape=(self.n_dofs, self.n_dofs),
                    )
                    return K_c, M_c
            except ImportError:
                pass
            self.last_backend = "numpy_cpu_fallback"
            return assemble_nedelec_p2_kirby_logg_cpu_ref(
                verts, self.tets, self.elem_dofs, self.elem_signs, eps_d, imu_d, self.n_dofs
            )

        # Warp STRICT SoA zero-atomic Kirby-Logg p=2 path (+ optional CUDA Graph replay)
        from rfauto_helm import _helm_core

        wp = import_warp_strict()
        self.strict_mode_verified = (
            wp.config.launch_array_access_mode == wp.config.LaunchArrayAccessMode.STRICT
        )
        dev = (
            self.device
            if self.device is not None and self.device != "auto"
            else ("cuda" if wp.is_cuda_available() else "cpu")
        )
        k_local, k_gather = _get_p2_warp_kernels(wp)
        gm_re, gm_im, gc_re, gc_im, trans_flat = self._compute_element_metrics_and_trans(
            verts, eps_d, imu_d
        )

        with wp.ScopedDevice(dev):
            if self._wp_state is None:
                dof_ptr_np, elem_ids_np, local_pos_np = _helm_core.build_gather_by_dof_map(
                    self.elem_dofs, self.n_dofs
                )
                indptr_rows: list[int] = [0]
                indices_list: list[np.ndarray] = []
                for row in range(self.n_dofs):
                    s, e_end = int(dof_ptr_np[row]), int(dof_ptr_np[row + 1])
                    cols = (
                        np.unique(self.elem_dofs[elem_ids_np[s:e_end]].ravel())
                        if e_end > s
                        else np.empty(0, dtype=np.int64)
                    )
                    indices_list.append(cols)
                    indptr_rows.append(indptr_rows[-1] + int(cols.size))
                indptr_np = np.asarray(indptr_rows, dtype=np.int64)
                indices_np = (
                    np.concatenate(indices_list).astype(np.int64)
                    if indices_list
                    else np.empty(0, dtype=np.int64)
                )
                nnz = int(indices_np.size)
                t_mass, t_curl = compute_p2_kirby_logg_reference_tensors()
                tr20_r, tr20_c = np.triu_indices(20)
                tr14_r_raw, tr14_c_raw = np.triu_indices(14)
                c_lut = np.asarray(_P2_CURL_DOFS, dtype=np.int64)
                self._wp_state = {
                    "indptr_np": indptr_np,
                    "indices_np": indices_np,
                    "wp_gm_re": wp.array(gm_re, dtype=wp.float64),
                    "wp_gm_im": wp.array(gm_im, dtype=wp.float64),
                    "wp_gc_re": wp.array(gc_re, dtype=wp.float64),
                    "wp_gc_im": wp.array(gc_im, dtype=wp.float64),
                    "wp_tm": wp.array(t_mass.ravel(), dtype=wp.float64),
                    "wp_tc": wp.array(t_curl.ravel(), dtype=wp.float64),
                    "wp_tr20_r": wp.array(tr20_r.astype(np.int64), dtype=wp.int64),
                    "wp_tr20_c": wp.array(tr20_c.astype(np.int64), dtype=wp.int64),
                    "wp_tr14_r": wp.array(c_lut[tr14_r_raw], dtype=wp.int64),
                    "wp_tr14_c": wp.array(c_lut[tr14_c_raw], dtype=wp.int64),
                    "wp_trans": wp.array(trans_flat, dtype=wp.float64),
                    "elem_k_re": wp.zeros(self.n_elems * 400, dtype=wp.float64),
                    "elem_k_im": wp.zeros(self.n_elems * 400, dtype=wp.float64),
                    "elem_m_re": wp.zeros(self.n_elems * 400, dtype=wp.float64),
                    "elem_m_im": wp.zeros(self.n_elems * 400, dtype=wp.float64),
                    "wp_dof_ptr": wp.array(dof_ptr_np, dtype=wp.int64),
                    "wp_elem_ids": wp.array(elem_ids_np, dtype=wp.int64),
                    "wp_local_pos": wp.array(local_pos_np, dtype=wp.int64),
                    "wp_elem_dofs": wp.array(self.elem_dofs.ravel(), dtype=wp.int64),
                    "wp_indptr": wp.array(indptr_np, dtype=wp.int64),
                    "wp_indices": wp.array(indices_np, dtype=wp.int64),
                    "csr_k_re": wp.zeros(nnz, dtype=wp.float64),
                    "csr_k_im": wp.zeros(nnz, dtype=wp.float64),
                    "csr_m_re": wp.zeros(nnz, dtype=wp.float64),
                    "csr_m_im": wp.zeros(nnz, dtype=wp.float64),
                }
            else:
                st = self._wp_state
                wp.copy(st["wp_gm_re"], wp.array(gm_re, dtype=wp.float64))
                wp.copy(st["wp_gm_im"], wp.array(gm_im, dtype=wp.float64))
                wp.copy(st["wp_gc_re"], wp.array(gc_re, dtype=wp.float64))
                wp.copy(st["wp_gc_im"], wp.array(gc_im, dtype=wp.float64))
                wp.copy(st["wp_trans"], wp.array(trans_flat, dtype=wp.float64))

            st = self._wp_state

            def _launch_pair() -> None:
                wp.launch(
                    k_local,
                    dim=self.n_elems,
                    inputs=[
                        st["wp_gm_re"],
                        st["wp_gm_im"],
                        st["wp_gc_re"],
                        st["wp_gc_im"],
                        st["wp_tm"],
                        st["wp_tc"],
                        st["wp_tr20_r"],
                        st["wp_tr20_c"],
                        st["wp_tr14_r"],
                        st["wp_tr14_c"],
                        st["wp_trans"],
                        st["elem_k_re"],
                        st["elem_k_im"],
                        st["elem_m_re"],
                        st["elem_m_im"],
                    ],
                )
                wp.launch(
                    k_gather,
                    dim=self.n_dofs,
                    inputs=[
                        st["wp_dof_ptr"],
                        st["wp_elem_ids"],
                        st["wp_local_pos"],
                        st["wp_elem_dofs"],
                        st["elem_k_re"],
                        st["elem_k_im"],
                        st["elem_m_re"],
                        st["elem_m_im"],
                        st["wp_indptr"],
                        st["wp_indices"],
                        st["csr_k_re"],
                        st["csr_k_im"],
                        st["csr_m_re"],
                        st["csr_m_im"],
                    ],
                )

            self._cached_graph = capture_and_launch_warp_graph(
                _launch_pair,
                enable_cuda_graph=self.enable_cuda_graph,
                cached_graph=self._cached_graph,
            )
            wp.synchronize()
            self.cuda_graph_captured = self._cached_graph is not None
            self.last_backend = f"warp_{dev}"
            k_data = st["csr_k_re"].numpy() + 1j * st["csr_k_im"].numpy()
            m_data = st["csr_m_re"].numpy() + 1j * st["csr_m_im"].numpy()
            indptr_np = st["indptr_np"]
            indices_np = st["indices_np"]

        return (
            sparse.csr_matrix((k_data, indices_np, indptr_np), shape=(self.n_dofs, self.n_dofs)),
            sparse.csr_matrix((m_data, indices_np, indptr_np), shape=(self.n_dofs, self.n_dofs)),
        )


def assemble_nedelec_p2_tet_warp(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_r: np.ndarray,
    inv_mu_r: np.ndarray,
    n_dofs: int,
    *,
    device: str | None = "auto",
    enable_cuda_graph: bool = True,
    prefer_cpu_fallback: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble 3D `p=2` Nedelec `(K, M)` via Kirby-Logg STRICT SoA Warp GPU kernel with
    automatic transparent CPU Rust/NumPy fallback (`<= 1e-12` vs FP64 golden reference).
    """
    sess = WarpP2AssemblySession(
        tets,
        elem_dofs,
        elem_signs,
        n_dofs,
        device=device,
        enable_cuda_graph=enable_cuda_graph,
        prefer_cpu_fallback=prefer_cpu_fallback,
    )
    return sess.assemble(vertices, eps_r, inv_mu_r)


__all__ = [
    "WarpP2AssemblySession",
    "assemble_nedelec_p2_kirby_logg_cpu_ref",
    "assemble_nedelec_p2_tet_warp",
    "assemble_nedelec_tet_warp",
    "capture_and_launch_warp_graph",
    "compute_p2_kirby_logg_reference_tensors",
    "import_warp_strict",
]
