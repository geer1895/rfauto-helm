//! Matrix-free `rayon` split-SoA operators for 2.5D PML FDFD & 3D structured hex lattices.
//!
//! Avoids storing explicit CSR index/value arrays for extreme-scale memory-bound sweeps
//! while matching assembled CSR matrix-vector products to machine precision (`<= 1e-12`).

use numpy::{PyArray1, PyReadonlyArray1};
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
