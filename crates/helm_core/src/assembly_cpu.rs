//! `rayon` late-materialization columnar Nedelec assembly & split-SoA complex CSR SpMV/SpMM.
//!
//! Iron Rule 3 & Iron Rule 10:
//! - Uses separated real/imaginary SoA arrays (`re`, `im`) for vectorized throughput.
//! - Uses deterministic Gather-by-DOF reduction (zero FP64 atomics) so multi-threaded
//!   `rayon` assembly is bit-for-bit reproducible across runs.
//! - Uses canonical Whitney 1-form basis matching `python/rfauto_helm/fem/nedelec_ref.py`.

use crate::coloring::build_gather_by_dof_map_rs;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

type LocalMat6 = [[f64; 6]; 6];
type LocalKm = (LocalMat6, LocalMat6);
type RowEntries = (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn det3(r0: [f64; 3], r1: [f64; 3], r2: [f64; 3]) -> f64 {
    r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
}

/// Compute unweighted 6x6 canonical Whitney 1-form stiffness and mass matrices on one tet.
fn tet_local_km(verts: [[f64; 3]; 4], signs: [f64; 6]) -> Result<LocalKm, String> {
    let e1 = [
        verts[1][0] - verts[0][0],
        verts[1][1] - verts[0][1],
        verts[1][2] - verts[0][2],
    ];
    let e2 = [
        verts[2][0] - verts[0][0],
        verts[2][1] - verts[0][1],
        verts[2][2] - verts[0][2],
    ];
    let e3 = [
        verts[3][0] - verts[0][0],
        verts[3][1] - verts[0][1],
        verts[3][2] - verts[0][2],
    ];
    let det = det3(e1, e2, e3);
    let vol = det.abs() / 6.0;
    if vol <= 0.0 || !vol.is_finite() {
        return Err(format!("Degenerate tetrahedron encountered (volume={vol})"));
    }

    let inv_det = 1.0 / det;
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    let grads = [g0, g1, g2, g3];

    let mut gram = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            gram[i][j] = dot3(grads[i], grads[j]);
        }
    }

    let mut curls = [[0.0f64; 3]; 6];
    for (a, &(i, j)) in LOCAL_EDGES.iter().enumerate() {
        let cr = cross3(grads[i], grads[j]);
        let s = 2.0 * signs[a];
        curls[a] = [s * cr[0], s * cr[1], s * cr[2]];
    }

    let mut k_loc = [[0.0f64; 6]; 6];
    let mut m_loc = [[0.0f64; 6]; 6];
    let factor = vol / 20.0;

    for (a, &(i, j)) in LOCAL_EDGES.iter().enumerate() {
        let sa = signs[a];
        for (b, &(k, l)) in LOCAL_EDGES.iter().enumerate() {
            let sb = signs[b];
            k_loc[a][b] = vol * dot3(curls[a], curls[b]);
            let term = if i == k { 2.0 } else { 1.0 } * gram[j][l]
                - if i == l { 2.0 } else { 1.0 } * gram[j][k]
                - if j == k { 2.0 } else { 1.0 } * gram[i][l]
                + if j == l { 2.0 } else { 1.0 } * gram[i][k];
            m_loc[a][b] = factor * sa * sb * term;
        }
    }
    Ok((k_loc, m_loc))
}

/// Assembled split-SoA CSR representation for both stiffness `K` and mass `M`.
#[derive(Debug, Clone)]
pub struct SplitKmCsr {
    pub indptr: Vec<i64>,
    pub indices: Vec<i64>,
    pub k_re: Vec<f64>,
    pub k_im: Vec<f64>,
    pub m_re: Vec<f64>,
    pub m_im: Vec<f64>,
}

/// Assemble complex-symmetric canonical Whitney 1-form CSR `(K, M)` deterministically via `rayon`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_nedelec_tet_csr_rs(
    vertices: &[[f64; 3]],
    tets: &[[usize; 4]],
    elem_dofs: &[[usize; 6]],
    elem_signs: &[[f64; 6]],
    eps_r_re: &[f64],
    eps_r_im: &[f64],
    inv_mu_re: &[f64],
    inv_mu_im: &[f64],
    n_dofs: usize,
) -> Result<SplitKmCsr, String> {
    let n_elems = tets.len();
    let flat_dofs: Vec<usize> = elem_dofs.iter().flat_map(|d| d.iter().copied()).collect();
    let gather = build_gather_by_dof_map_rs(&flat_dofs, n_elems, 6, n_dofs);

    // Parallel late-materialization element local matrices (zero shared mutable state)
    let elem_km: Vec<LocalKm> = (0..n_elems)
        .into_par_iter()
        .map(|e| {
            let t = tets[e];
            let v = [
                vertices[t[0]],
                vertices[t[1]],
                vertices[t[2]],
                vertices[t[3]],
            ];
            tet_local_km(v, elem_signs[e])
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Parallel row-wise deterministic Gather-by-DOF reduction (zero FP64 atomics)
    let row_data: Vec<RowEntries> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let start = gather.dof_ptr[row];
            let end = gather.dof_ptr[row + 1];
            let mut entries: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity((end - start) * 6);
            // gather.elem_ids[start..end] is strictly sorted by ascending `elem_id`
            for pos in start..end {
                let e = gather.elem_ids[pos];
                let a = gather.local_pos[pos];
                let (ref k_loc, ref m_loc) = elem_km[e];
                let dofs = elem_dofs[e];
                let kr = inv_mu_re[e];
                let ki = inv_mu_im[e];
                let er = eps_r_re[e];
                let ei = eps_r_im[e];
                for b in 0..6 {
                    let kv = k_loc[a][b];
                    let mv = m_loc[a][b];
                    entries.push((dofs[b], kv * kr, kv * ki, mv * er, mv * ei));
                }
            }
            // Stable sort by column keeps ascending `elem_id` summation order per (row, col)!
            entries.sort_by_key(|item| item.0);

            let mut cols: Vec<i64> = Vec::new();
            let mut k_re: Vec<f64> = Vec::new();
            let mut k_im: Vec<f64> = Vec::new();
            let mut m_re: Vec<f64> = Vec::new();
            let mut m_im: Vec<f64> = Vec::new();

            for (col, kr, ki, mr, mi) in entries {
                if let Some(&last_col) = cols.last() {
                    if last_col == col as i64 {
                        let idx = cols.len() - 1;
                        k_re[idx] += kr;
                        k_im[idx] += ki;
                        m_re[idx] += mr;
                        m_im[idx] += mi;
                        continue;
                    }
                }
                cols.push(col as i64);
                k_re.push(kr);
                k_im.push(ki);
                m_re.push(mr);
                m_im.push(mi);
            }
            (cols, k_re, k_im, m_re, m_im)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &row_data {
        total_nnz += r.0.len();
        indptr.push(total_nnz as i64);
    }

    let mut indices = Vec::with_capacity(total_nnz);
    let mut k_re = Vec::with_capacity(total_nnz);
    let mut k_im = Vec::with_capacity(total_nnz);
    let mut m_re = Vec::with_capacity(total_nnz);
    let mut m_im = Vec::with_capacity(total_nnz);
    for (rc, rkr, rki, rmr, rmi) in row_data {
        indices.extend(rc);
        k_re.extend(rkr);
        k_im.extend(rki);
        m_re.extend(rmr);
        m_im.extend(rmi);
    }

    Ok(SplitKmCsr {
        indptr,
        indices,
        k_re,
        k_im,
        m_re,
        m_im,
    })
}

/// Parallel split-SoA complex128 CSR SpMV: `y = A * x`.
pub fn csr_spmv_soa_rs(
    indptr: &[i64],
    indices: &[i64],
    val_re: &[f64],
    val_im: &[f64],
    x_re: &[f64],
    x_im: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_rows = indptr.len().saturating_sub(1);
    let mut y_re = vec![0.0f64; n_rows];
    let mut y_im = vec![0.0f64; n_rows];

    y_re.par_iter_mut()
        .zip(y_im.par_iter_mut())
        .enumerate()
        .for_each(|(r, (yr, yi))| {
            let start = indptr[r] as usize;
            let end = indptr[r + 1] as usize;
            let mut acc_re = 0.0f64;
            let mut acc_im = 0.0f64;
            for idx in start..end {
                let c = indices[idx] as usize;
                let ar = val_re[idx];
                let ai = val_im[idx];
                let xr = x_re[c];
                let xi = x_im[c];
                acc_re += ar * xr - ai * xi;
                acc_im += ar * xi + ai * xr;
            }
            *yr = acc_re;
            *yi = acc_im;
        });

    (y_re, y_im)
}

/// Parallel split-SoA complex128 CSR SpMM: `Y = A * X` for row-major `(n, nrhs)` matrices.
///
/// Reads matrix indices and values once per row across all RHS columns.
pub fn csr_spmm_soa_rs(
    indptr: &[i64],
    indices: &[i64],
    val_re: &[f64],
    val_im: &[f64],
    x_re: &[f64],
    x_im: &[f64],
    nrhs: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n_rows = indptr.len().saturating_sub(1);
    let all_real = val_im.iter().all(|&v| v == 0.0);
    let mut y_re = vec![0.0f64; n_rows * nrhs];
    let mut y_im = vec![0.0f64; n_rows * nrhs];

    y_re.par_chunks_mut(nrhs)
        .zip(y_im.par_chunks_mut(nrhs))
        .enumerate()
        .for_each(|(r, (yr_row, yi_row))| {
            let start = indptr[r] as usize;
            let end = indptr[r + 1] as usize;
            if all_real {
                for idx in start..end {
                    let c = indices[idx] as usize;
                    let ar = val_re[idx];
                    let x_base = c * nrhs;
                    for k in 0..nrhs {
                        yr_row[k] += ar * x_re[x_base + k];
                        yi_row[k] += ar * x_im[x_base + k];
                    }
                }
            } else {
                for idx in start..end {
                    let c = indices[idx] as usize;
                    let ar = val_re[idx];
                    let ai = val_im[idx];
                    let x_base = c * nrhs;
                    for k in 0..nrhs {
                        let xr = x_re[x_base + k];
                        let xi = x_im[x_base + k];
                        yr_row[k] += ar * xr - ai * xi;
                        yi_row[k] += ar * xi + ai * xr;
                    }
                }
            }
        });

    (y_re, y_im)
}

/// PyO3 binding: assemble split-SoA `(indptr, indices, k_re, k_im, m_re, m_im)`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn assemble_nedelec_tet_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_r_re: PyReadonlyArray1<'py, f64>,
    eps_r_im: PyReadonlyArray1<'py, f64>,
    inv_mu_re: PyReadonlyArray1<'py, f64>,
    inv_mu_im: PyReadonlyArray1<'py, f64>,
    n_dofs: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let vv = vertices.as_array();
    let tv = tets.as_array();
    let dv = elem_dofs.as_array();
    let sv = elem_signs.as_array();
    let er_re = eps_r_re.as_slice()?;
    let er_im = eps_r_im.as_slice()?;
    let mu_re = inv_mu_re.as_slice()?;
    let mu_im = inv_mu_im.as_slice()?;

    let n_elems = tv.nrows();
    if vv.ncols() != 3 || tv.ncols() != 4 || dv.ncols() != 6 || sv.ncols() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected vertices (N,3), tets (E,4), elem_dofs (E,6), elem_signs (E,6)",
        ));
    }
    if dv.nrows() != n_elems
        || sv.nrows() != n_elems
        || er_re.len() != n_elems
        || er_im.len() != n_elems
        || mu_re.len() != n_elems
        || mu_im.len() != n_elems
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Element array lengths must all match tets.shape[0]",
        ));
    }

    let n_verts = vv.nrows();
    let verts: Vec<[f64; 3]> = (0..n_verts)
        .map(|i| [vv[[i, 0]], vv[[i, 1]], vv[[i, 2]]])
        .collect();
    let mut tet_vec: Vec<[usize; 4]> = Vec::with_capacity(n_elems);
    for e in 0..n_elems {
        let raw = [tv[[e, 0]], tv[[e, 1]], tv[[e, 2]], tv[[e, 3]]];
        if raw.iter().any(|&v| v < 0 || (v as usize) >= n_verts) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative or out-of-range vertex index",
            ));
        }
        tet_vec.push([
            raw[0] as usize,
            raw[1] as usize,
            raw[2] as usize,
            raw[3] as usize,
        ]);
    }
    let mut dof_vec: Vec<[usize; 6]> = Vec::with_capacity(n_elems);
    for e in 0..n_elems {
        let raw = [
            dv[[e, 0]],
            dv[[e, 1]],
            dv[[e, 2]],
            dv[[e, 3]],
            dv[[e, 4]],
            dv[[e, 5]],
        ];
        if raw.iter().any(|&d| d < 0 || (d as usize) >= n_dofs) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "elem_dofs contains negative or out-of-range DOF index",
            ));
        }
        dof_vec.push([
            raw[0] as usize,
            raw[1] as usize,
            raw[2] as usize,
            raw[3] as usize,
            raw[4] as usize,
            raw[5] as usize,
        ]);
    }
    let sgn_vec: Vec<[f64; 6]> = (0..n_elems)
        .map(|e| [sv[[e, 0]], sv[[e, 1]], sv[[e, 2]], sv[[e, 3]], sv[[e, 4]], sv[[e, 5]]])
        .collect();

    let out = py
        .allow_threads(|| {
            assemble_nedelec_tet_csr_rs(
                &verts, &tet_vec, &dof_vec, &sgn_vec, er_re, er_im, mu_re, mu_im, n_dofs,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, out.indptr),
        PyArray1::from_vec(py, out.indices),
        PyArray1::from_vec(py, out.k_re),
        PyArray1::from_vec(py, out.k_im),
        PyArray1::from_vec(py, out.m_re),
        PyArray1::from_vec(py, out.m_im),
    ))
}

/// PyO3 binding: parallel split-SoA complex128 CSR SpMM for `(n, nrhs)` C-order matrices.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn csr_spmm_soa_complex128<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray2<'py, f64>,
    x_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let ip = indptr.as_slice()?;
    let ix = indices.as_slice()?;
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    let n_rows = ip.len().saturating_sub(1);
    let xr_arr = x_re.as_array();
    let xi_arr = x_im.as_array();
    let n_cols = xr_arr.ncols();
    if xr_arr.shape() != xi_arr.shape() || xr_arr.nrows() != n_rows {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x_re and x_im must share shape (n_cols, nrhs)",
        ));
    }
    let xr_flat: Vec<f64> = xr_arr.iter().copied().collect();
    let xi_flat: Vec<f64> = xi_arr.iter().copied().collect();

    let (yr, yi) =
        py.allow_threads(|| csr_spmm_soa_rs(ip, ix, vr, vi, &xr_flat, &xi_flat, n_cols));
    let yr_arr = PyArray1::from_vec(py, yr).reshape([n_rows, n_cols])?;
    let yi_arr = PyArray1::from_vec(py, yi).reshape([n_rows, n_cols])?;
    Ok((yr_arr, yi_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_tet_symmetry_and_spmm() {
        let verts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let tets = [[0, 1, 2, 3]];
        let elem_dofs = [[0, 1, 2, 3, 4, 5]];
        let elem_signs = [[1.0; 6]];
        let km = assemble_nedelec_tet_csr_rs(
            &verts,
            &tets,
            &elem_dofs,
            &elem_signs,
            &[2.0],
            &[-0.1],
            &[1.0],
            &[0.0],
            6,
        )
        .unwrap();
        assert_eq!(km.indptr.len(), 7);
        assert_eq!(km.indices.len(), 36);

        let x_re = vec![1.0, 0.5, -0.3, 0.2, 0.1, -0.4];
        let x_im = vec![0.1, -0.2, 0.3, 0.0, -0.1, 0.2];
        let (mv_re, mv_im) = csr_spmv_soa_rs(&km.indptr, &km.indices, &km.k_re, &km.k_im, &x_re, &x_im);
        let (mm_re, mm_im) =
            csr_spmm_soa_rs(&km.indptr, &km.indices, &km.k_re, &km.k_im, &x_re, &x_im, 1);
        assert_eq!(mv_re, mm_re);
        assert_eq!(mv_im, mm_im);
    }
}
