//! Pure-Rust `faer` Dense Complex-Symmetric Schur Hotbox, Woodbury Low-Rank Update,
//! and Zero-Extra-Solve Reciprocal Complex-Symmetric Port Gradient (`A^T = A`).
//!
//! Strictly unconjugated `^T` everywhere (Iron Rule 1, zero `.vdot(`, zero OpenMP).
//! Supports optional dynamic Intel oneMKL `pardiso_64` `iparm[35]` native Schur complement
//! extraction with automatic exact `faer::sparse` fallback.

use crate::csc_ruiz::CscSymComplex;
use crate::mkl_bridge::extract_schur_mkl64_sym;
use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{c64, Conj, Mat};
use num_complex::Complex64;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type ComplexMatPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

/// Zero-extra-solve exact complex-symmetric gradient (`A^T = A`) over deformed buffer prisms:
/// `dS / dp_k = -2 * R_port^{1/2} * X_local^T * (dA_local / dp_k) * X_local * R_port^{1/2}`.
/// Strictly unconjugated transpose `^T`!
pub fn compute_reciprocal_port_s_gradient_core(
    n_ports: usize,
    port_sqrt_z_weights: &[f64],
    local_dofs: &[usize],
    da_local_upper_tri: &[(usize, usize, Complex64)],
    full_port_solutions_col_major: &[Complex64],
    total_dim: usize,
) -> Vec<Complex64> {
    assert_eq!(port_sqrt_z_weights.len(), n_ports);
    let mut grad_s = vec![Complex64::new(0.0, 0.0); n_ports * n_ports];

    for &(li, lj, da_val) in da_local_upper_tri {
        let gi = local_dofs[li];
        let gj = local_dofs[lj];
        for q in 0..n_ports {
            let x_gj_q = full_port_solutions_col_major[q * total_dim + gj];
            let x_gi_q = full_port_solutions_col_major[q * total_dim + gi];
            for p in 0..n_ports {
                let x_gi_p = full_port_solutions_col_major[p * total_dim + gi];
                let x_gj_p = full_port_solutions_col_major[p * total_dim + gj];
                let quad_term = if li == lj {
                    x_gi_p * da_val * x_gi_q
                } else {
                    (x_gi_p * x_gj_q + x_gj_p * x_gi_q) * da_val
                };
                let scale = -2.0 * port_sqrt_z_weights[p] * port_sqrt_z_weights[q];
                grad_s[q * n_ports + p] += quad_term * scale;
            }
        }
    }
    grad_s
}

/// Expose zero-extra-solve complex-symmetric reciprocal gradient (`A^T = A`) to Python.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn compute_reciprocal_port_s_gradient_rs<'py>(
    py: Python<'py>,
    port_sqrt_z_weights: PyReadonlyArray1<'py, f64>,
    local_dofs: PyReadonlyArray1<'py, i64>,
    local_i: PyReadonlyArray1<'py, i64>,
    local_j: PyReadonlyArray1<'py, i64>,
    da_re: PyReadonlyArray1<'py, f64>,
    da_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray2<'py, f64>,
    x_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<ComplexMatPair<'py>> {
    let w = port_sqrt_z_weights.as_slice()?;
    let n_ports = w.len();
    let ld: Vec<usize> = local_dofs.as_slice()?.iter().map(|&v| v as usize).collect();
    let li = local_i.as_slice()?;
    let lj = local_j.as_slice()?;
    let dr = da_re.as_slice()?;
    let di = da_im.as_slice()?;
    if li.len() != lj.len() || li.len() != dr.len() || li.len() != di.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "local_i/local_j/da_re/da_im length mismatch",
        ));
    }
    let xr = x_re.as_array();
    let xi = x_im.as_array();
    if xr.ncols() != n_ports || xi.shape() != xr.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x_re/x_im must have shape (total_dim, n_ports)",
        ));
    }
    let total_dim = xr.nrows();
    let mut x_col = Vec::with_capacity(total_dim * n_ports);
    for p in 0..n_ports {
        for r in 0..total_dim {
            x_col.push(Complex64::new(xr[[r, p]], xi[[r, p]]));
        }
    }
    let tri: Vec<(usize, usize, Complex64)> = (0..li.len())
        .map(|k| {
            (
                li[k] as usize,
                lj[k] as usize,
                Complex64::new(dr[k], di[k]),
            )
        })
        .collect();

    let grad = py.allow_threads(|| {
        compute_reciprocal_port_s_gradient_core(n_ports, w, &ld, &tri, &x_col, total_dim)
    });

    let mut gr = vec![0.0_f64; n_ports * n_ports];
    let mut gi = vec![0.0_f64; n_ports * n_ports];
    for p in 0..n_ports {
        for q in 0..n_ports {
            let z = grad[q * n_ports + p];
            gr[p * n_ports + q] = z.re;
            gi[p * n_ports + q] = z.im;
        }
    }
    Ok((
        PyArray1::from_vec(py, gr).reshape([n_ports, n_ports])?,
        PyArray1::from_vec(py, gi).reshape([n_ports, n_ports])?,
    ))
}

/// Pure-Rust `faer` Woodbury low-rank incremental update (`k <= 300` local modified DOFs):
/// Given baseline solution `X_0 = A_0^{-1} B` (`N x P`), baseline Green columns
/// `Y_u = A_0^{-1} E_local` (`N x k`), and dense symmetric perturbation `Delta_A` (`k x k`)
/// supported on `local_dofs`, computes exact `X_new = (A_0 + E_local Delta_A E_local^T)^{-1} B`
/// via `(I_k + Delta_A Y_u[local_dofs, :]) W = Delta_A X_0[local_dofs, :]`, `X_new = X_0 - Y_u W`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn woodbury_update_sym_rs<'py>(
    py: Python<'py>,
    local_dofs: PyReadonlyArray1<'py, i64>,
    delta_re: PyReadonlyArray2<'py, f64>,
    delta_im: PyReadonlyArray2<'py, f64>,
    x0_re: PyReadonlyArray2<'py, f64>,
    x0_im: PyReadonlyArray2<'py, f64>,
    yu_re: PyReadonlyArray2<'py, f64>,
    yu_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<ComplexMatPair<'py>> {
    let ld_raw = local_dofs.as_slice()?;
    let k = ld_raw.len();
    let dr = delta_re.as_array();
    let di = delta_im.as_array();
    let xr = x0_re.as_array();
    let xi = x0_im.as_array();
    let yr = yu_re.as_array();
    let yi = yu_im.as_array();

    let n = xr.nrows();
    let nrhs = xr.ncols();
    if dr.shape() != [k, k]
        || di.shape() != [k, k]
        || xi.shape() != [n, nrhs]
        || yr.shape() != [n, k]
        || yi.shape() != [n, k]
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Dimension mismatch in woodbury_update_sym_rs",
        ));
    }
    let mut ld = Vec::with_capacity(k);
    for &v in ld_raw {
        if v < 0 || (v as usize) >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "local_dofs entry {v} out of bounds for n={n}"
            )));
        }
        ld.push(v as usize);
    }

    let dr_v: Vec<f64> = dr.iter().copied().collect();
    let di_v: Vec<f64> = di.iter().copied().collect();
    let xr_v: Vec<f64> = xr.iter().copied().collect();
    let xi_v: Vec<f64> = xi.iter().copied().collect();
    let yr_v: Vec<f64> = yr.iter().copied().collect();
    let yi_v: Vec<f64> = yi.iter().copied().collect();

    let (out_r, out_i) = py
        .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>), String> {
            let delta =
                Mat::<c64>::from_fn(k, k, |i, j| c64::new(dr_v[i * k + j], di_v[i * k + j]));
            let yu_loc = Mat::<c64>::from_fn(k, k, |i, j| {
                let gi = ld[i];
                c64::new(yr_v[gi * k + j], yi_v[gi * k + j])
            });
            let x0_loc = Mat::<c64>::from_fn(k, nrhs, |i, p| {
                let gi = ld[i];
                c64::new(xr_v[gi * nrhs + p], xi_v[gi * nrhs + p])
            });

            // Capacitance matrix C = I_k + Delta_A * Y_u[local, :]
            let mut cap = &delta * &yu_loc;
            for i in 0..k {
                cap[(i, i)] += c64::new(1.0, 0.0);
            }
            let mut rhs = &delta * &x0_loc;
            cap.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, rhs.as_mut());
            for i in 0..k {
                for p in 0..nrhs {
                    let v = rhs[(i, p)];
                    if !v.re.is_finite() || !v.im.is_finite() {
                        return Err(
                            "Singular capacitance matrix in woodbury_update_sym_rs (non-finite LU output)"
                                .to_string(),
                        );
                    }
                }
            }

            // X_new = X_0 - Y_u * W
            let yu_full =
                Mat::<c64>::from_fn(n, k, |i, j| c64::new(yr_v[i * k + j], yi_v[i * k + j]));
            let corr = &yu_full * &rhs;
            let mut out_r = vec![0.0_f64; n * nrhs];
            let mut out_i = vec![0.0_f64; n * nrhs];
            for i in 0..n {
                for p in 0..nrhs {
                    let c_ip = corr[(i, p)];
                    out_r[i * nrhs + p] = xr_v[i * nrhs + p] - c_ip.re;
                    out_i[i * nrhs + p] = xi_v[i * nrhs + p] - c_ip.im;
                }
            }
            Ok((out_r, out_i))
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, out_r).reshape([n, nrhs])?,
        PyArray1::from_vec(py, out_i).reshape([n, nrhs])?,
    ))
}

/// Extract dense complex-symmetric `m x m` Schur complement `S = A_GG - A_GI A_II^{-1} A_IG`
/// for the trailing `n_schur = m` DOFs of upper-triangular CSC `A` (`dim = n_I + m`).
///
/// Uses dynamic Intel oneMKL `pardiso_64` `mtype = 6` + `iparm[35] = 2` native Schur export
/// when `mkl_lib_path` is provided and exports `pardiso_64`; otherwise falls back cleanly to
/// exact pure-Rust `faer::sparse` LU (`S = A_GG - A_GI * solve(A_II, A_IG)`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    dim,
    col_ptr,
    row_idx,
    val_re,
    val_im,
    n_schur,
    mkl_lib_path = None,
))]
pub fn extract_dense_schur_sym_rs<'py>(
    py: Python<'py>,
    dim: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    n_schur: usize,
    mkl_lib_path: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    if n_schur == 0 || n_schur > dim {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid n_schur={n_schur} for dim={dim}"
        )));
    }
    let cp: Vec<usize> = col_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
    let ri: Vec<usize> = row_idx.as_slice()?.iter().map(|&v| v as usize).collect();
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    let vals: Vec<Complex64> = vr
        .iter()
        .zip(vi.iter())
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();

    let (s_re, s_im, backend_used) = py
        .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>, &'static str), String> {
            let a_sym = CscSymComplex::new(dim, cp, ri, vals)?;
            let n_int = dim - n_schur;

            // Optional Tier-2 dynamic MKL pardiso_64 native iparm[35] Schur export
            if let Some(ref lib_path) = mkl_lib_path {
                if let Ok((sr, si)) = extract_schur_mkl64_sym(lib_path, &a_sym, n_schur) {
                    return Ok((sr, si, "mkl_pardiso_iparm35"));
                }
            }

            // Tier-0 exact pure-Rust MIT faer::sparse Schur complement
            let mut s_mat = Mat::<c64>::zeros(n_schur, n_schur);
            // Populate A_GG (symmetric)
            for j in n_int..dim {
                for idx in a_sym.col_ptr[j]..a_sym.col_ptr[j + 1] {
                    let i = a_sym.row_idx[idx];
                    if i >= n_int {
                        let v = a_sym.values[idx];
                        let gi = i - n_int;
                        let gj = j - n_int;
                        s_mat[(gi, gj)] = c64::new(v.re, v.im);
                        if gi != gj {
                            s_mat[(gj, gi)] = c64::new(v.re, v.im);
                        }
                    }
                }
            }

            if n_int > 0 {
                // Build A_II full symmetric CSC & dense A_IG (n_int x n_schur)
                let mut aii_cp = vec![0usize; n_int + 1];
                let mut aii_ri = Vec::new();
                let mut aii_val = Vec::new();
                for j in 0..n_int {
                    for idx in a_sym.col_ptr[j]..a_sym.col_ptr[j + 1] {
                        let i = a_sym.row_idx[idx];
                        if i <= j {
                            aii_ri.push(i);
                            aii_val.push(a_sym.values[idx]);
                        }
                    }
                    aii_cp[j + 1] = aii_ri.len();
                }
                let aii_sym = CscSymComplex::new(n_int, aii_cp, aii_ri, aii_val)?;
                let (f_cp, f_ri, f_val) = aii_sym.to_full_csc();
                let f_c64: Vec<c64> = f_val.iter().map(|z| c64::new(z.re, z.im)).collect();
                let sym_mat =
                    SymbolicSparseColMatRef::new_checked(n_int, n_int, &f_cp, None, &f_ri);
                let sym = SymbolicLu::try_new(sym_mat)
                    .map_err(|e| format!("faer Schur SymbolicLu failed: {e}"))?;
                let mat = SparseColMatRef::new(sym_mat, &f_c64);
                let lu = Lu::try_new_with_symbolic(sym, mat)
                    .map_err(|e| format!("faer Schur Lu failed: {e}"))?;

                let mut a_ig = Mat::<c64>::zeros(n_int, n_schur);
                for j in n_int..dim {
                    for idx in a_sym.col_ptr[j]..a_sym.col_ptr[j + 1] {
                        let i = a_sym.row_idx[idx];
                        if i < n_int {
                            let v = a_sym.values[idx];
                            a_ig[(i, j - n_int)] = c64::new(v.re, v.im);
                        }
                    }
                }
                let mut sol = a_ig.clone();
                lu.solve_in_place_with_conj(Conj::No, sol.as_mut());

                // S = A_GG - A_IG^T * sol (STRICTLY unconjugated transpose ^T!)
                for p in 0..n_schur {
                    for q in 0..n_schur {
                        let mut acc = c64::new(0.0, 0.0);
                        for r in 0..n_int {
                            acc += a_ig[(r, p)] * sol[(r, q)];
                        }
                        s_mat[(p, q)] -= acc;
                    }
                }
            }

            let mut sr = vec![0.0_f64; n_schur * n_schur];
            let mut si = vec![0.0_f64; n_schur * n_schur];
            for i in 0..n_schur {
                for j in 0..n_schur {
                    let v = s_mat[(i, j)];
                    sr[i * n_schur + j] = v.re;
                    si[i * n_schur + j] = v.im;
                }
            }
            Ok((sr, si, "faer_sparse_schur"))
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "s_re",
        PyArray1::from_vec(py, s_re).reshape([n_schur, n_schur])?,
    )?;
    out.set_item(
        "s_im",
        PyArray1::from_vec(py, s_im).reshape([n_schur, n_schur])?,
    )?;
    out.set_item("backend", backend_used)?;
    Ok(out)
}

/// Solve the condensed dense complex-symmetric Schur hotbox system `(S_bg + S_hot) X_gamma = B_gamma`
/// in pure-Rust `faer` dense `c64` LU.
#[pyfunction]
pub fn solve_schur_hotbox_rs<'py>(
    py: Python<'py>,
    s_bg_re: PyReadonlyArray2<'py, f64>,
    s_bg_im: PyReadonlyArray2<'py, f64>,
    s_hot_re: PyReadonlyArray2<'py, f64>,
    s_hot_im: PyReadonlyArray2<'py, f64>,
    b_re: PyReadonlyArray2<'py, f64>,
    b_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<ComplexMatPair<'py>> {
    let sbr = s_bg_re.as_array();
    let sbi = s_bg_im.as_array();
    let shr = s_hot_re.as_array();
    let shi = s_hot_im.as_array();
    let br = b_re.as_array();
    let bi = b_im.as_array();
    let m = sbr.nrows();
    let nrhs = br.ncols();
    if sbr.ncols() != m
        || sbi.shape() != [m, m]
        || shr.shape() != [m, m]
        || shi.shape() != [m, m]
        || br.nrows() != m
        || bi.shape() != [m, nrhs]
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in solve_schur_hotbox_rs",
        ));
    }
    let a_re: Vec<f64> = sbr.iter().zip(shr.iter()).map(|(&a, &b)| a + b).collect();
    let a_im: Vec<f64> = sbi.iter().zip(shi.iter()).map(|(&a, &b)| a + b).collect();
    let b_rv: Vec<f64> = br.iter().copied().collect();
    let b_iv: Vec<f64> = bi.iter().copied().collect();

    let (xr, xi) = py
        .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>), String> {
            let a = Mat::<c64>::from_fn(m, m, |i, j| c64::new(a_re[i * m + j], a_im[i * m + j]));
            let mut rhs = Mat::<c64>::from_fn(m, nrhs, |i, j| {
                c64::new(b_rv[i * nrhs + j], b_iv[i * nrhs + j])
            });
            a.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, rhs.as_mut());
            let mut xr = vec![0.0_f64; m * nrhs];
            let mut xi = vec![0.0_f64; m * nrhs];
            for i in 0..m {
                for j in 0..nrhs {
                    let v = rhs[(i, j)];
                    if !v.re.is_finite() || !v.im.is_finite() {
                        return Err(
                            "Singular Schur hotbox system in solve_schur_hotbox_rs (non-finite LU output)"
                                .to_string(),
                        );
                    }
                    xr[i * nrhs + j] = v.re;
                    xi[i * nrhs + j] = v.im;
                }
            }
            Ok((xr, xi))
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, xr).reshape([m, nrhs])?,
        PyArray1::from_vec(py, xi).reshape([m, nrhs])?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reciprocal_gradient_matches_central_fd() {
        // 4x4 complex-symmetric lossy matrix A(p) = A0 + p * dA, port 0 & 1 excited
        let n = 4usize;
        let p_vec = [0usize, 1usize];
        let mut a0 = Mat::<c64>::zeros(n, n);
        for i in 0..n {
            a0[(i, i)] = c64::new(3.0 + (i as f64) * 0.4, 0.25 + (i as f64) * 0.05);
            if i + 1 < n {
                a0[(i, i + 1)] = c64::new(-0.7, 0.08);
                a0[(i + 1, i)] = c64::new(-0.7, 0.08);
            }
        }
        let da_entries = vec![
            (1usize, 1usize, Complex64::new(0.9, 0.12)),
            (1usize, 2usize, Complex64::new(-0.4, 0.05)),
            (2usize, 2usize, Complex64::new(0.6, 0.09)),
        ];
        let mut b = Mat::<c64>::zeros(n, 2);
        b[(p_vec[0], 0)] = c64::new(1.0, 0.0);
        b[(p_vec[1], 1)] = c64::new(1.0, 0.0);

        let solve_s = |p: f64| -> Mat<c64> {
            let mut a = a0.clone();
            for &(i, j, v) in &da_entries {
                a[(i, j)] += c64::new(p * v.re, p * v.im);
                if i != j {
                    a[(j, i)] += c64::new(p * v.re, p * v.im);
                }
            }
            let mut x = b.clone();
            a.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, x.as_mut());
            // S = 2 * R^{1/2} X_p R^{1/2} - I with R^{1/2} = [1.2, 0.8]
            let w = [1.2_f64, 0.8_f64];
            let mut s = Mat::<c64>::zeros(2, 2);
            for r in 0..2 {
                for c in 0..2 {
                    s[(r, c)] = c64::new(2.0 * w[r] * w[c], 0.0) * x[(p_vec[r], c)];
                }
                s[(r, r)] -= c64::new(1.0, 0.0);
            }
            s
        };

        let mut x0 = b.clone();
        a0.partial_piv_lu()
            .solve_in_place_with_conj(Conj::No, x0.as_mut());
        let mut x_col = Vec::with_capacity(n * 2);
        for c in 0..2 {
            for r in 0..n {
                let v = x0[(r, c)];
                x_col.push(Complex64::new(v.re, v.im));
            }
        }
        let grad = compute_reciprocal_port_s_gradient_core(
            2,
            &[1.2, 0.8],
            &[0, 1, 2, 3],
            &da_entries,
            &x_col,
            n,
        );
        let h = 1.0e-6;
        let sp = solve_s(h);
        let sm = solve_s(-h);
        for r in 0..2 {
            for c in 0..2 {
                let fd = (sp[(r, c)] - sm[(r, c)]) / c64::new(2.0 * h, 0.0);
                let an = grad[c * 2 + r];
                let err = (Complex64::new(fd.re, fd.im) - an).norm();
                assert!(err < 1.0e-10, "grad mismatch ({r},{c}): err={err:.3e}");
            }
        }
    }
}
