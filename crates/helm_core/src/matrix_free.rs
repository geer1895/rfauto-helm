//! Matrix-free `rayon` split-SoA operators for 2.5D PML FDFD & 3D structured hex lattices.
//!
//! Avoids storing explicit CSR index/value arrays for extreme-scale memory-bound sweeps
//! while matching assembled CSR matrix-vector products to machine precision (`<= 1e-12`).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

type SoaPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Apply the 5-point stretched-coordinate PML 2.5D Helmholtz operator without storing a matrix:
/// `(A x)_{iz,ix}` matches `fdfd_2p5d._assemble_2p5d_system` exactly:
///   `K_z` (1D stretched PML in z) + `K_x` (Dirichlet 1D in x) - `(k0^2 eps_r - kc_h^2) x`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn apply_fdfd_2p5d_stencil_soa<'py>(
    py: Python<'py>,
    nz: usize,
    nx: usize,
    sz_node_re: PyReadonlyArray1<'py, f64>,
    sz_node_im: PyReadonlyArray1<'py, f64>,
    inv_sz_half_re: PyReadonlyArray1<'py, f64>,
    inv_sz_half_im: PyReadonlyArray1<'py, f64>,
    hz: f64,
    hx: f64,
    kc_h_sq: f64,
    k0_sq: f64,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray1<'py, f64>,
    x_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<SoaPair<'py>> {
    let n = nz * nx;
    let sz_r = sz_node_re.as_slice()?;
    let sz_i = sz_node_im.as_slice()?;
    let isz_r = inv_sz_half_re.as_slice()?;
    let isz_i = inv_sz_half_im.as_slice()?;
    let er = eps_re.as_slice()?;
    let ei = eps_im.as_slice()?;
    let xr = x_re.as_slice()?;
    let xi = x_im.as_slice()?;

    if xr.len() != n || xi.len() != n || er.len() != n || ei.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input vector lengths must equal nz * nx",
        ));
    }

    let inv_hz2 = 1.0 / (hz * hz);
    let inv_hx2 = 1.0 / (hx * hx);

    // Precompute scaled z-direction stencil coefficients (d_z, sub_z, sup_z)
    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];

    out_re
        .par_chunks_mut(nx)
        .zip(out_im.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(iz, (row_r, row_i))| {
            // c_p = inv_sz_half[iz] / hz^2 for interior interfaces (iz < nz-1),
            // or (1/sz[nz-1]) / hz^2 at right Dirichlet boundary (matches fdfd_2p5d.py!)
            let (cp_r, cp_i) = if iz + 1 < nz {
                (isz_r[iz] * inv_hz2, isz_i[iz] * inv_hz2)
            } else {
                let d = sz_r[iz] * sz_r[iz] + sz_i[iz] * sz_i[iz];
                ((sz_r[iz] / d) * inv_hz2, (-sz_i[iz] / d) * inv_hz2)
            };
            let (cm_r, cm_i) = if iz > 0 {
                (isz_r[iz - 1] * inv_hz2, isz_i[iz - 1] * inv_hz2)
            } else {
                let d = sz_r[0] * sz_r[0] + sz_i[0] * sz_i[0];
                ((sz_r[0] / d) * inv_hz2, (-sz_i[0] / d) * inv_hz2)
            };
            let sr = sz_r[iz];
            let si = sz_i[iz];
            let base = iz * nx;

            for ix in 0..nx {
                let idx = base + ix;
                let x0r = xr[idx];
                let x0i = xi[idx];

                // z second difference (unscaled)
                let mut dz_r = (cp_r + cm_r) * x0r - (cp_i + cm_i) * x0i;
                let mut dz_i = (cp_r + cm_r) * x0i + (cp_i + cm_i) * x0r;
                if iz > 0 {
                    let xmr = xr[idx - nx];
                    let xmi = xi[idx - nx];
                    dz_r -= cm_r * xmr - cm_i * xmi;
                    dz_i -= cm_r * xmi + cm_i * xmr;
                }
                if iz + 1 < nz {
                    let xpr = xr[idx + nx];
                    let xpi = xi[idx + nx];
                    dz_r -= cp_r * xpr - cp_i * xpi;
                    dz_i -= cp_r * xpi + cp_i * xpr;
                }

                // x second difference (Dirichlet walls outside [0, nx-1])
                let mut dx_r = 2.0 * x0r;
                let mut dx_i = 2.0 * x0i;
                if ix > 0 {
                    dx_r -= xr[idx - 1];
                    dx_i -= xi[idx - 1];
                }
                if ix + 1 < nx {
                    dx_r -= xr[idx + 1];
                    dx_i -= xi[idx + 1];
                }
                dx_r *= inv_hx2;
                dx_i *= inv_hx2;

                // Multiply K_x + (kc_h^2 - k0^2 eps) by sz_node[iz] (complex-symmetric weak form!)
                let m_r = kc_h_sq - k0_sq * er[idx];
                let m_i = -k0_sq * ei[idx];
                let lx_r = dx_r + m_r * x0r - m_i * x0i;
                let lx_i = dx_i + m_r * x0i + m_i * x0r;

                row_r[ix] = dz_r + (sr * lx_r - si * lx_i);
                row_i[ix] = dz_i + (sr * lx_i + si * lx_r);
            }
        });

    Ok((
        PyArray1::from_vec(py, out_re),
        PyArray1::from_vec(py, out_im),
    ))
}
/// Matrix-free 3D structured scalar Helmholtz operator on `(nx, ny, nz)` (Dirichlet walls),
/// evaluating `y = (K_3d - k0^2 eps_r) x` via separable 1D tensor-product sweeps (zero CSR).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn apply_helmholtz_3d_mf_soa<'py>(
    py: Python<'py>,
    nx: usize,
    ny: usize,
    nz: usize,
    hx: f64,
    hy: f64,
    hz: f64,
    k0_sq: f64,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray1<'py, f64>,
    x_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<SoaPair<'py>> {
    let n = nx * ny * nz;
    let er = eps_re.as_slice()?;
    let ei = eps_im.as_slice()?;
    let xr = x_re.as_slice()?;
    let xi = x_im.as_slice()?;
    if xr.len() != n || xi.len() != n || er.len() != n || ei.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input vector lengths must equal nx * ny * nz",
        ));
    }

    let ix2 = 1.0 / (hx * hx);
    let iy2 = 1.0 / (hy * hy);
    let iz2 = 1.0 / (hz * hz);
    let stride_x = ny * nz;
    let stride_y = nz;

    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];

    out_re
        .par_chunks_mut(stride_x)
        .zip(out_im.par_chunks_mut(stride_x))
        .enumerate()
        .for_each(|(ix, (slab_r, slab_i))| {
            for iy in 0..ny {
                let row_off = iy * stride_y;
                for iz in 0..nz {
                    let idx = ix * stride_x + row_off + iz;
                    let c_r = xr[idx];
                    let c_i = xi[idx];

                    let mut lap_r = 2.0 * (ix2 + iy2 + iz2) * c_r;
                    let mut lap_i = 2.0 * (ix2 + iy2 + iz2) * c_i;
                    if ix > 0 {
                        lap_r -= ix2 * xr[idx - stride_x];
                        lap_i -= ix2 * xi[idx - stride_x];
                    }
                    if ix + 1 < nx {
                        lap_r -= ix2 * xr[idx + stride_x];
                        lap_i -= ix2 * xi[idx + stride_x];
                    }
                    if iy > 0 {
                        lap_r -= iy2 * xr[idx - stride_y];
                        lap_i -= iy2 * xi[idx - stride_y];
                    }
                    if iy + 1 < ny {
                        lap_r -= iy2 * xr[idx + stride_y];
                        lap_i -= iy2 * xi[idx + stride_y];
                    }
                    if iz > 0 {
                        lap_r -= iz2 * xr[idx - 1];
                        lap_i -= iz2 * xi[idx - 1];
                    }
                    if iz + 1 < nz {
                        lap_r -= iz2 * xr[idx + 1];
                        lap_i -= iz2 * xi[idx + 1];
                    }
                    let mr = -k0_sq * er[idx];
                    let mi = -k0_sq * ei[idx];
                    slab_r[row_off + iz] = lap_r + (mr * c_r - mi * c_i);
                    slab_i[row_off + iz] = lap_i + (mr * c_i + mi * c_r);
                }
            }
        });

    Ok((
        PyArray1::from_vec(py, out_re),
        PyArray1::from_vec(py, out_im),
    ))
}

/// 3D separable forward tensor contraction:
/// `out[qx, qy, qz] = sum_{i,j,k} a[qx, i] * b[qy, j] * c[qz, k] * inp[i, j, k]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn contract_3d_fwd(
    a_mat: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    na: usize,
    nb: usize,
    nc: usize,
    q: usize,
    inp: &[f64],
    t1: &mut [f64],
    t2: &mut [f64],
    out: &mut [f64],
) {
    // Pass 1: contract axis 0 (na -> q), t1[qx, j, k]
    for qx in 0..q {
        let a_row = &a_mat[qx * na..(qx + 1) * na];
        for j in 0..nb {
            for k in 0..nc {
                let mut acc = 0.0f64;
                for (i, &av) in a_row.iter().enumerate() {
                    acc += av * inp[(i * nb + j) * nc + k];
                }
                t1[(qx * nb + j) * nc + k] = acc;
            }
        }
    }
    // Pass 2: contract axis 1 (nb -> q), t2[qx, qy, k]
    for qx in 0..q {
        for qy in 0..q {
            let b_row = &b_mat[qy * nb..(qy + 1) * nb];
            for k in 0..nc {
                let mut acc = 0.0f64;
                for (j, &bv) in b_row.iter().enumerate() {
                    acc += bv * t1[(qx * nb + j) * nc + k];
                }
                t2[(qx * q + qy) * nc + k] = acc;
            }
        }
    }
    // Pass 3: contract axis 2 (nc -> q), out[qx, qy, qz]
    for qx in 0..q {
        for qy in 0..q {
            let t2_row = &t2[(qx * q + qy) * nc..(qx * q + qy + 1) * nc];
            let out_base = (qx * q + qy) * q;
            for qz in 0..q {
                let c_row = &c_mat[qz * nc..(qz + 1) * nc];
                let mut acc = 0.0f64;
                for k in 0..nc {
                    acc += c_row[k] * t2_row[k];
                }
                out[out_base + qz] = acc;
            }
        }
    }
}

/// Exact algebraic transpose of `contract_3d_fwd`, accumulating `sign * A^T B^T C^T q_in`:
/// `out_add[i, j, k] += sign * sum_{qx,qy,qz} a[qx, i] * b[qy, j] * c[qz, k] * q_in[qx, qy, qz]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn contract_3d_adj_acc(
    a_mat: &[f64],
    b_mat: &[f64],
    c_mat: &[f64],
    na: usize,
    nb: usize,
    nc: usize,
    q: usize,
    q_in: &[f64],
    sign: f64,
    t1: &mut [f64],
    t2: &mut [f64],
    out_add: &mut [f64],
) {
    // Pass 1: contract axis 2 (q -> nc), t1[qx, qy, k]
    for qx in 0..q {
        for qy in 0..q {
            let q_row = &q_in[(qx * q + qy) * q..(qx * q + qy + 1) * q];
            let t1_base = (qx * q + qy) * nc;
            for k in 0..nc {
                let mut acc = 0.0f64;
                for qz in 0..q {
                    acc += c_mat[qz * nc + k] * q_row[qz];
                }
                t1[t1_base + k] = acc;
            }
        }
    }
    // Pass 2: contract axis 1 (q -> nb), t2[qx, j, k]
    for qx in 0..q {
        for j in 0..nb {
            for k in 0..nc {
                let mut acc = 0.0f64;
                for qy in 0..q {
                    acc += b_mat[qy * nb + j] * t1[(qx * q + qy) * nc + k];
                }
                t2[(qx * nb + j) * nc + k] = acc;
            }
        }
    }
    // Pass 3: contract axis 0 (q -> na), accumulate into out_add[i, j, k]
    for i in 0..na {
        for j in 0..nb {
            for k in 0..nc {
                let mut acc = 0.0f64;
                for qx in 0..q {
                    acc += a_mat[qx * na + i] * t2[(qx * nb + j) * nc + k];
                }
                out_add[(i * nb + j) * nc + k] += sign * acc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_hcurl_hex_elem_sumfact(
    p: usize,
    q: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    b_nod: &[f64],
    d_nod: &[f64],
    b_edg: &[f64],
    w_gl: &[f64],
    k0_sq: f64,
    eps_r: (f64, f64),
    inv_mu: (f64, f64),
    ux_re: &[f64],
    ux_im: &[f64],
    uy_re: &[f64],
    uy_im: &[f64],
    uz_re: &[f64],
    uz_im: &[f64],
) -> (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let p1 = p + 1;
    let n_comp = p * p1 * p1;
    let q3 = q * q * q;
    let work_len = q * p1 * p1;
    let mut t1 = vec![0.0f64; work_len.max(q * q * p1)];
    let mut t2 = vec![0.0f64; work_len.max(q * q * p1)];

    // Forward quadrature evaluations (strictly real 1D basis contractions on split Re/Im SoA)
    let mut ex_r = vec![0.0f64; q3];
    let mut ex_i = vec![0.0f64; q3];
    let mut dex_dy_r = vec![0.0f64; q3];
    let mut dex_dy_i = vec![0.0f64; q3];
    let mut dex_dz_r = vec![0.0f64; q3];
    let mut dex_dz_i = vec![0.0f64; q3];

    contract_3d_fwd(b_edg, b_nod, b_nod, p, p1, p1, q, ux_re, &mut t1, &mut t2, &mut ex_r);
    contract_3d_fwd(b_edg, b_nod, b_nod, p, p1, p1, q, ux_im, &mut t1, &mut t2, &mut ex_i);
    contract_3d_fwd(b_edg, d_nod, b_nod, p, p1, p1, q, ux_re, &mut t1, &mut t2, &mut dex_dy_r);
    contract_3d_fwd(b_edg, d_nod, b_nod, p, p1, p1, q, ux_im, &mut t1, &mut t2, &mut dex_dy_i);
    contract_3d_fwd(b_edg, b_nod, d_nod, p, p1, p1, q, ux_re, &mut t1, &mut t2, &mut dex_dz_r);
    contract_3d_fwd(b_edg, b_nod, d_nod, p, p1, p1, q, ux_im, &mut t1, &mut t2, &mut dex_dz_i);

    let mut ey_r = vec![0.0f64; q3];
    let mut ey_i = vec![0.0f64; q3];
    let mut dey_dx_r = vec![0.0f64; q3];
    let mut dey_dx_i = vec![0.0f64; q3];
    let mut dey_dz_r = vec![0.0f64; q3];
    let mut dey_dz_i = vec![0.0f64; q3];

    contract_3d_fwd(b_nod, b_edg, b_nod, p1, p, p1, q, uy_re, &mut t1, &mut t2, &mut ey_r);
    contract_3d_fwd(b_nod, b_edg, b_nod, p1, p, p1, q, uy_im, &mut t1, &mut t2, &mut ey_i);
    contract_3d_fwd(d_nod, b_edg, b_nod, p1, p, p1, q, uy_re, &mut t1, &mut t2, &mut dey_dx_r);
    contract_3d_fwd(d_nod, b_edg, b_nod, p1, p, p1, q, uy_im, &mut t1, &mut t2, &mut dey_dx_i);
    contract_3d_fwd(b_nod, b_edg, d_nod, p1, p, p1, q, uy_re, &mut t1, &mut t2, &mut dey_dz_r);
    contract_3d_fwd(b_nod, b_edg, d_nod, p1, p, p1, q, uy_im, &mut t1, &mut t2, &mut dey_dz_i);

    let mut ez_r = vec![0.0f64; q3];
    let mut ez_i = vec![0.0f64; q3];
    let mut dez_dx_r = vec![0.0f64; q3];
    let mut dez_dx_i = vec![0.0f64; q3];
    let mut dez_dy_r = vec![0.0f64; q3];
    let mut dez_dy_i = vec![0.0f64; q3];

    contract_3d_fwd(b_nod, b_nod, b_edg, p1, p1, p, q, uz_re, &mut t1, &mut t2, &mut ez_r);
    contract_3d_fwd(b_nod, b_nod, b_edg, p1, p1, p, q, uz_im, &mut t1, &mut t2, &mut ez_i);
    contract_3d_fwd(d_nod, b_nod, b_edg, p1, p1, p, q, uz_re, &mut t1, &mut t2, &mut dez_dx_r);
    contract_3d_fwd(d_nod, b_nod, b_edg, p1, p1, p, q, uz_im, &mut t1, &mut t2, &mut dez_dx_i);
    contract_3d_fwd(b_nod, d_nod, b_edg, p1, p1, p, q, uz_re, &mut t1, &mut t2, &mut dez_dy_r);
    contract_3d_fwd(b_nod, d_nod, b_edg, p1, p1, p, q, uz_im, &mut t1, &mut t2, &mut dez_dy_i);

    // Physical affine hex metric weights (non-conjugate complex-symmetric bilinear form):
    // alpha_c = inv_mu * 2 * h_c / (h_a * h_b),  beta_c = (-k0^2 * eps_r) * (h_a * h_b) / (2 * h_c)
    let gx_c = 2.0 * dx / (dy * dz);
    let gy_c = 2.0 * dy / (dz * dx);
    let gz_c = 2.0 * dz / (dx * dy);
    let gx_m = 0.5 * dy * dz / dx;
    let gy_m = 0.5 * dz * dx / dy;
    let gz_m = 0.5 * dx * dy / dz;

    let (im_r, im_i) = inv_mu;
    let (mr_base, mi_base) = (-k0_sq * eps_r.0, -k0_sq * eps_r.1);

    let mut pcx_r = vec![0.0f64; q3];
    let mut pcx_i = vec![0.0f64; q3];
    let mut pcy_r = vec![0.0f64; q3];
    let mut pcy_i = vec![0.0f64; q3];
    let mut pcz_r = vec![0.0f64; q3];
    let mut pcz_i = vec![0.0f64; q3];
    let mut pmx_r = vec![0.0f64; q3];
    let mut pmx_i = vec![0.0f64; q3];
    let mut pmy_r = vec![0.0f64; q3];
    let mut pmy_i = vec![0.0f64; q3];
    let mut pmz_r = vec![0.0f64; q3];
    let mut pmz_i = vec![0.0f64; q3];

    for (qx, &wx) in w_gl.iter().enumerate().take(q) {
        for (qy, &wy) in w_gl.iter().enumerate().take(q) {
            let wxy = wx * wy;
            let base = (qx * q + qy) * q;
            for (qz, &wz) in w_gl.iter().enumerate().take(q) {
                let idx = base + qz;
                let w = wxy * wz;

                let cx_r = dez_dy_r[idx] - dey_dz_r[idx];
                let cx_i = dez_dy_i[idx] - dey_dz_i[idx];
                let cy_r = dex_dz_r[idx] - dez_dx_r[idx];
                let cy_i = dex_dz_i[idx] - dez_dx_i[idx];
                let cz_r = dey_dx_r[idx] - dex_dy_r[idx];
                let cz_i = dey_dx_i[idx] - dex_dy_i[idx];

                let ax = w * gx_c;
                let ay = w * gy_c;
                let az = w * gz_c;
                pcx_r[idx] = ax * (im_r * cx_r - im_i * cx_i);
                pcx_i[idx] = ax * (im_r * cx_i + im_i * cx_r);
                pcy_r[idx] = ay * (im_r * cy_r - im_i * cy_i);
                pcy_i[idx] = ay * (im_r * cy_i + im_i * cy_r);
                pcz_r[idx] = az * (im_r * cz_r - im_i * cz_i);
                pcz_i[idx] = az * (im_r * cz_i + im_i * cz_r);

                let bx = w * gx_m;
                let by = w * gy_m;
                let bz = w * gz_m;
                pmx_r[idx] = bx * (mr_base * ex_r[idx] - mi_base * ex_i[idx]);
                pmx_i[idx] = bx * (mr_base * ex_i[idx] + mi_base * ex_r[idx]);
                pmy_r[idx] = by * (mr_base * ey_r[idx] - mi_base * ey_i[idx]);
                pmy_i[idx] = by * (mr_base * ey_i[idx] + mi_base * ey_r[idx]);
                pmz_r[idx] = bz * (mr_base * ez_r[idx] - mi_base * ez_i[idx]);
                pmz_i[idx] = bz * (mr_base * ez_i[idx] + mi_base * ez_r[idx]);
            }
        }
    }

    // Exact transpose contraction back to element H(curl) DOFs
    let mut yx_re = vec![0.0f64; n_comp];
    let mut yx_im = vec![0.0f64; n_comp];
    let mut yy_re = vec![0.0f64; n_comp];
    let mut yy_im = vec![0.0f64; n_comp];
    let mut yz_re = vec![0.0f64; n_comp];
    let mut yz_im = vec![0.0f64; n_comp];

    // yx: mass(B_edg,B_nod,B_nod) + pcy(B_edg,B_nod,D_nod) - pcz(B_edg,D_nod,B_nod)
    contract_3d_adj_acc(b_edg, b_nod, b_nod, p, p1, p1, q, &pmx_r, 1.0, &mut t1, &mut t2, &mut yx_re);
    contract_3d_adj_acc(b_edg, b_nod, b_nod, p, p1, p1, q, &pmx_i, 1.0, &mut t1, &mut t2, &mut yx_im);
    contract_3d_adj_acc(b_edg, b_nod, d_nod, p, p1, p1, q, &pcy_r, 1.0, &mut t1, &mut t2, &mut yx_re);
    contract_3d_adj_acc(b_edg, b_nod, d_nod, p, p1, p1, q, &pcy_i, 1.0, &mut t1, &mut t2, &mut yx_im);
    contract_3d_adj_acc(b_edg, d_nod, b_nod, p, p1, p1, q, &pcz_r, -1.0, &mut t1, &mut t2, &mut yx_re);
    contract_3d_adj_acc(b_edg, d_nod, b_nod, p, p1, p1, q, &pcz_i, -1.0, &mut t1, &mut t2, &mut yx_im);

    // yy: mass(B_nod,B_edg,B_nod) + pcz(D_nod,B_edg,B_nod) - pcx(B_nod,B_edg,D_nod)
    contract_3d_adj_acc(b_nod, b_edg, b_nod, p1, p, p1, q, &pmy_r, 1.0, &mut t1, &mut t2, &mut yy_re);
    contract_3d_adj_acc(b_nod, b_edg, b_nod, p1, p, p1, q, &pmy_i, 1.0, &mut t1, &mut t2, &mut yy_im);
    contract_3d_adj_acc(d_nod, b_edg, b_nod, p1, p, p1, q, &pcz_r, 1.0, &mut t1, &mut t2, &mut yy_re);
    contract_3d_adj_acc(d_nod, b_edg, b_nod, p1, p, p1, q, &pcz_i, 1.0, &mut t1, &mut t2, &mut yy_im);
    contract_3d_adj_acc(b_nod, b_edg, d_nod, p1, p, p1, q, &pcx_r, -1.0, &mut t1, &mut t2, &mut yy_re);
    contract_3d_adj_acc(b_nod, b_edg, d_nod, p1, p, p1, q, &pcx_i, -1.0, &mut t1, &mut t2, &mut yy_im);

    // yz: mass(B_nod,B_nod,B_edg) + pcx(B_nod,D_nod,B_edg) - pcy(D_nod,B_nod,B_edg)
    contract_3d_adj_acc(b_nod, b_nod, b_edg, p1, p1, p, q, &pmz_r, 1.0, &mut t1, &mut t2, &mut yz_re);
    contract_3d_adj_acc(b_nod, b_nod, b_edg, p1, p1, p, q, &pmz_i, 1.0, &mut t1, &mut t2, &mut yz_im);
    contract_3d_adj_acc(b_nod, d_nod, b_edg, p1, p1, p, q, &pcx_r, 1.0, &mut t1, &mut t2, &mut yz_re);
    contract_3d_adj_acc(b_nod, d_nod, b_edg, p1, p1, p, q, &pcx_i, 1.0, &mut t1, &mut t2, &mut yz_im);
    contract_3d_adj_acc(d_nod, b_nod, b_edg, p1, p1, p, q, &pcy_r, -1.0, &mut t1, &mut t2, &mut yz_re);
    contract_3d_adj_acc(d_nod, b_nod, b_edg, p1, p1, p, q, &pcy_i, -1.0, &mut t1, &mut t2, &mut yz_im);

    (yx_re, yx_im, yy_re, yy_im, yz_re, yz_im)
}

/// Matrix-free `rayon`-parallel `p=2..6` 3D $H(\text{curl})$ hexahedral sum-factorization
/// operator in split-SoA complex128 arithmetic (`(curl u, inv_mu curl v) - k0^2 (u, eps_r v)`).
///
/// Strictly non-conjugate complex-symmetric bilinear form (`A^T = A != A^H`); uses `O(p^4)`
/// FLOPs and `O(p^3)` element working memory with zero CSR storage and zero C/C++ OpenMP.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (nx, ny, nz, order, dx_elem, dy_elem, dz_elem, b_nod, d_nod, b_edg, w_gl, k0_sq, eps_re, eps_im, inv_mu_re, inv_mu_im, x_re, x_im, pec_mask=None))]
pub fn apply_hcurl_hex_sumfact_soa_rs<'py>(
    py: Python<'py>,
    nx: usize,
    ny: usize,
    nz: usize,
    order: usize,
    dx_elem: PyReadonlyArray1<'py, f64>,
    dy_elem: PyReadonlyArray1<'py, f64>,
    dz_elem: PyReadonlyArray1<'py, f64>,
    b_nod: PyReadonlyArray2<'py, f64>,
    d_nod: PyReadonlyArray2<'py, f64>,
    b_edg: PyReadonlyArray2<'py, f64>,
    w_gl: PyReadonlyArray1<'py, f64>,
    k0_sq: f64,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    inv_mu_re: PyReadonlyArray1<'py, f64>,
    inv_mu_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray1<'py, f64>,
    x_im: PyReadonlyArray1<'py, f64>,
    pec_mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<SoaPair<'py>> {
    if !(1..=8).contains(&order) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "order p must be in 1..=8 (primary W16 range p=2..6)",
        ));
    }
    let dx_s = dx_elem.as_slice()?;
    let dy_s = dy_elem.as_slice()?;
    let dz_s = dz_elem.as_slice()?;
    let bn_s = b_nod.as_slice()?;
    let dn_s = d_nod.as_slice()?;
    let be_s = b_edg.as_slice()?;
    let w_s = w_gl.as_slice()?;
    let er_s = eps_re.as_slice()?;
    let ei_s = eps_im.as_slice()?;
    let imr_s = inv_mu_re.as_slice()?;
    let imi_s = inv_mu_im.as_slice()?;
    let xr_s = x_re.as_slice()?;
    let xi_s = x_im.as_slice()?;
    let mask_s = match &pec_mask {
        Some(m) => Some(m.as_slice()?),
        None => None,
    };

    let p = order;
    let p1 = p + 1;
    let q = w_s.len();
    let n_elem = nx * ny * nz;
    if dx_s.len() != nx || dy_s.len() != ny || dz_s.len() != nz {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "dx_elem/dy_elem/dz_elem lengths must match nx/ny/nz",
        ));
    }
    if bn_s.len() != q * p1 || dn_s.len() != q * p1 || be_s.len() != q * p {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "1D basis tables must have shapes (q, p+1) and (q, p)",
        ));
    }
    if er_s.len() != n_elem || ei_s.len() != n_elem || imr_s.len() != n_elem || imi_s.len() != n_elem
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eps/inv_mu arrays must have length nx * ny * nz",
        ));
    }

    let mx = nx * p;
    let my = ny * p;
    let mz = nz * p;
    let ngx = mx + 1;
    let ngy = my + 1;
    let ngz = mz + 1;
    let n_ex = mx * ngy * ngz;
    let n_ey = ngx * my * ngz;
    let n_ez = ngx * ngy * mz;
    let n_dofs = n_ex + n_ey + n_ez;
    if xr_s.len() != n_dofs || xi_s.len() != n_dofs {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x_re/x_im lengths must match total H(curl) hex DOFs",
        ));
    }
    if let Some(ms) = mask_s {
        if ms.len() != n_dofs {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pec_mask length must match total H(curl) hex DOFs",
            ));
        }
    }

    let off_y = n_ex;
    let off_z = n_ex + n_ey;
    let n_comp = p * p1 * p1;

    // Parallel per-element sum-factorization (zero atomics, deterministic scatter)
    let elem_results: Vec<(usize, usize, usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> =
        (0..n_elem)
            .into_par_iter()
            .map(|e| {
                let ex = e / (ny * nz);
                let rem = e % (ny * nz);
                let ey = rem / nz;
                let ez = rem % nz;

                let mut ux_r = vec![0.0f64; n_comp];
                let mut ux_i = vec![0.0f64; n_comp];
                let mut uy_r = vec![0.0f64; n_comp];
                let mut uy_i = vec![0.0f64; n_comp];
                let mut uz_r = vec![0.0f64; n_comp];
                let mut uz_i = vec![0.0f64; n_comp];

                // Gather local Ex[a, j, k]
                for a in 0..p {
                    let gx = ex * p + a;
                    for j in 0..p1 {
                        let gy = ey * p + j;
                        for k in 0..p1 {
                            let gz = ez * p + k;
                            let gid = (gx * ngy + gy) * ngz + gz;
                            if mask_s.is_some_and(|ms| ms[gid]) {
                                continue;
                            }
                            let lid = (a * p1 + j) * p1 + k;
                            ux_r[lid] = xr_s[gid];
                            ux_i[lid] = xi_s[gid];
                        }
                    }
                }
                // Gather local Ey[i, b, k]
                for i in 0..p1 {
                    let gx = ex * p + i;
                    for b in 0..p {
                        let gy = ey * p + b;
                        for k in 0..p1 {
                            let gz = ez * p + k;
                            let gid = off_y + (gx * my + gy) * ngz + gz;
                            if mask_s.is_some_and(|ms| ms[gid]) {
                                continue;
                            }
                            let lid = (i * p + b) * p1 + k;
                            uy_r[lid] = xr_s[gid];
                            uy_i[lid] = xi_s[gid];
                        }
                    }
                }
                // Gather local Ez[i, j, c]
                for i in 0..p1 {
                    let gx = ex * p + i;
                    for j in 0..p1 {
                        let gy = ey * p + j;
                        for c in 0..p {
                            let gz = ez * p + c;
                            let gid = off_z + (gx * ngy + gy) * mz + gz;
                            if mask_s.is_some_and(|ms| ms[gid]) {
                                continue;
                            }
                            let lid = (i * p1 + j) * p + c;
                            uz_r[lid] = xr_s[gid];
                            uz_i[lid] = xi_s[gid];
                        }
                    }
                }

                let (yx_r, yx_i, yy_r, yy_i, yz_r, yz_i) = eval_hcurl_hex_elem_sumfact(
                    p,
                    q,
                    dx_s[ex],
                    dy_s[ey],
                    dz_s[ez],
                    bn_s,
                    dn_s,
                    be_s,
                    w_s,
                    k0_sq,
                    (er_s[e], ei_s[e]),
                    (imr_s[e], imi_s[e]),
                    &ux_r,
                    &ux_i,
                    &uy_r,
                    &uy_i,
                    &uz_r,
                    &uz_i,
                );
                (ex, ey, ez, yx_r, yx_i, yy_r, yy_i, yz_r, yz_i)
            })
            .collect();

    let mut out_re = vec![0.0f64; n_dofs];
    let mut out_im = vec![0.0f64; n_dofs];
    for (ex, ey, ez, yx_r, yx_i, yy_r, yy_i, yz_r, yz_i) in elem_results {
        for a in 0..p {
            let gx = ex * p + a;
            for j in 0..p1 {
                let gy = ey * p + j;
                for k in 0..p1 {
                    let gz = ez * p + k;
                    let gid = (gx * ngy + gy) * ngz + gz;
                    let lid = (a * p1 + j) * p1 + k;
                    out_re[gid] += yx_r[lid];
                    out_im[gid] += yx_i[lid];
                }
            }
        }
        for i in 0..p1 {
            let gx = ex * p + i;
            for b in 0..p {
                let gy = ey * p + b;
                for k in 0..p1 {
                    let gz = ez * p + k;
                    let gid = off_y + (gx * my + gy) * ngz + gz;
                    let lid = (i * p + b) * p1 + k;
                    out_re[gid] += yy_r[lid];
                    out_im[gid] += yy_i[lid];
                }
            }
        }
        for i in 0..p1 {
            let gx = ex * p + i;
            for j in 0..p1 {
                let gy = ey * p + j;
                for c in 0..p {
                    let gz = ez * p + c;
                    let gid = off_z + (gx * ngy + gy) * mz + gz;
                    let lid = (i * p1 + j) * p + c;
                    out_re[gid] += yz_r[lid];
                    out_im[gid] += yz_i[lid];
                }
            }
        }
    }

    if let Some(ms) = mask_s {
        for gid in 0..n_dofs {
            if ms[gid] {
                out_re[gid] = 0.0;
                out_im[gid] = 0.0;
            }
        }
    }

    Ok((
        PyArray1::from_vec(py, out_re),
        PyArray1::from_vec(py, out_im),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hcurl_hex_sumfact_complex_symmetry_exact() {
        // Order p=2 single hex with 3-point Gauss-Legendre quadrature on [-1, 1]
        let p = 2usize;
        let q = 3usize;
        let gll = [-1.0f64, 0.0, 1.0];
        let gl_t = [-(0.6f64).sqrt(), 0.0, (0.6f64).sqrt()];
        let gl_w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

        // Lagrange basis & derivatives on gll=[-1,0,1]
        let mut bn = vec![0.0f64; q * 3];
        let mut dn = vec![0.0f64; q * 3];
        let mut be = vec![0.0f64; q * 2];
        for (m, &t) in gl_t.iter().enumerate() {
            bn[m * 3] = 0.5 * t * (t - 1.0);
            bn[m * 3 + 1] = 1.0 - t * t;
            bn[m * 3 + 2] = 0.5 * t * (t + 1.0);
            dn[m * 3] = t - 0.5;
            dn[m * 3 + 1] = -2.0 * t;
            dn[m * 3 + 2] = t + 0.5;
            // Histopolation: h_0 = -l_0'(t), h_1 = l_2'(t)
            be[m * 2] = -dn[m * 3];
            be[m * 2 + 1] = dn[m * 3 + 2];
        }
        let _ = gll;

        let n_comp = p * 3 * 3;
        let mut ux_a = (vec![0.0; n_comp], vec![0.0; n_comp]);
        let mut uy_a = (vec![0.0; n_comp], vec![0.0; n_comp]);
        let mut uz_a = (vec![0.0; n_comp], vec![0.0; n_comp]);
        let mut ux_b = (vec![0.0; n_comp], vec![0.0; n_comp]);
        let mut uy_b = (vec![0.0; n_comp], vec![0.0; n_comp]);
        let mut uz_b = (vec![0.0; n_comp], vec![0.0; n_comp]);
        for i in 0..n_comp {
            let f = (i as f64 + 1.0) * 0.13;
            ux_a.0[i] = f.sin();
            ux_a.1[i] = (1.7 * f).cos();
            uy_a.0[i] = (2.1 * f).sin();
            uy_a.1[i] = -(0.8 * f).cos();
            uz_a.0[i] = (0.5 * f).cos();
            uz_a.1[i] = (1.3 * f).sin();
            ux_b.0[i] = (1.1 * f + 0.3).cos();
            ux_b.1[i] = (0.7 * f - 0.2).sin();
            uy_b.0[i] = -(0.9 * f).sin();
            uy_b.1[i] = (1.5 * f).cos();
            uz_b.0[i] = (2.3 * f).cos();
            uz_b.1[i] = -(1.2 * f).sin();
        }

        let ya = eval_hcurl_hex_elem_sumfact(
            p,
            q,
            0.011,
            0.007,
            0.015,
            &bn,
            &dn,
            &be,
            &gl_w,
            400.0,
            (3.48, -0.15),
            (1.0, 0.0),
            &ux_a.0,
            &ux_a.1,
            &uy_a.0,
            &uy_a.1,
            &uz_a.0,
            &uz_a.1,
        );
        let yb = eval_hcurl_hex_elem_sumfact(
            p,
            q,
            0.011,
            0.007,
            0.015,
            &bn,
            &dn,
            &be,
            &gl_w,
            400.0,
            (3.48, -0.15),
            (1.0, 0.0),
            &ux_b.0,
            &ux_b.1,
            &uy_b.0,
            &uy_b.1,
            &uz_b.0,
            &uz_b.1,
        );

        // Strictly NON-CONJUGATE bilinear symmetry: b^T A a == a^T A b
        let mut lhs = (0.0f64, 0.0f64);
        let mut rhs = (0.0f64, 0.0f64);
        for i in 0..n_comp {
            let pairs_l = [
                (ux_b.0[i], ux_b.1[i], ya.0[i], ya.1[i]),
                (uy_b.0[i], uy_b.1[i], ya.2[i], ya.3[i]),
                (uz_b.0[i], uz_b.1[i], ya.4[i], ya.5[i]),
            ];
            let pairs_r = [
                (ux_a.0[i], ux_a.1[i], yb.0[i], yb.1[i]),
                (uy_a.0[i], uy_a.1[i], yb.2[i], yb.3[i]),
                (uz_a.0[i], uz_a.1[i], yb.4[i], yb.5[i]),
            ];
            for (ur, ui, vr, vi) in pairs_l {
                lhs.0 += ur * vr - ui * vi;
                lhs.1 += ur * vi + ui * vr;
            }
            for (ur, ui, vr, vi) in pairs_r {
                rhs.0 += ur * vr - ui * vi;
                rhs.1 += ur * vi + ui * vr;
            }
        }
        let diff = ((lhs.0 - rhs.0).powi(2) + (lhs.1 - rhs.1).powi(2)).sqrt();
        let norm = (lhs.0.powi(2) + lhs.1.powi(2)).sqrt();
        assert!(diff / norm < 1e-14, "Complex symmetry broken: rel={}", diff / norm);
    }
}
