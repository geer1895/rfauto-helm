//! `faer`-backed `m x m` small dense complex least-squares and harmonic Ritz eigensolver.
//!
//! Designed to be invoked asynchronously from a dedicated CPU thread while releasing the
//! Python GIL (`py.allow_threads`), avoiding any GPU HBM contention with main Krylov sweeps.

use faer::linalg::solvers::SolveLstsqCore;
use faer::{Conj, Mat};
use num_complex::Complex64;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;

/// Solve complex128 dense least-squares problem `min ||A X - B||_F` using `faer` QR.
pub fn solve_small_ls_rs(
    a_re: &[f64],
    a_im: &[f64],
    m: usize,
    n: usize,
    b_re: &[f64],
    b_im: &[f64],
    nrhs: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if m < n {
        return Err(format!("Expected tall/square matrix m >= n, got ({m}, {n})"));
    }
    let a = Mat::from_fn(m, n, |i, j| {
        Complex64::new(a_re[i * n + j], a_im[i * n + j])
    });
    let mut rhs = Mat::from_fn(m, nrhs, |i, j| {
        Complex64::new(b_re[i * nrhs + j], b_im[i * nrhs + j])
    });

    let qr = a.qr();
    qr.solve_lstsq_in_place_with_conj(Conj::No, rhs.as_mut());

    let mut x_re = vec![0.0f64; n * nrhs];
    let mut x_im = vec![0.0f64; n * nrhs];
    for i in 0..n {
        for j in 0..nrhs {
            let val = rhs[(i, j)];
            x_re[i * nrhs + j] = val.re;
            x_im[i * nrhs + j] = val.im;
        }
    }
    Ok((x_re, x_im))
}

/// `(p_re, p_im, lam_re, lam_im, k_eff)` returned by `harmonic_ritz_vectors_rs`.
pub type HarmonicRitzOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, usize);

/// Compute the `k` harmonic Ritz vectors corresponding to the smallest-magnitude harmonic
/// Ritz values from an `(m_plus_b) x m` generalized block Hessenberg matrix `H`.
///
/// Solves the `m x m` standard eigenvalue problem:
///   `(H^H H) g = theta (H_top^H g)`  =>  `((H_top^H)^{-1} (H^H H)) g = theta g`
/// falling back gracefully with Tikhonov regularization if `H_top` is near-singular.
pub fn harmonic_ritz_vectors_rs(
    h_re: &[f64],
    h_im: &[f64],
    rows: usize,
    m: usize,
    k: usize,
) -> Result<HarmonicRitzOutput, String> {
    if k == 0 || m == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0));
    }
    if rows < m {
        return Err(format!("Expected rows >= m for Hessenberg H, got ({rows}, {m})"));
    }
    let k_eff = k.min(m);

    let h = Mat::from_fn(rows, m, |i, j| {
        Complex64::new(h_re[i * m + j], h_im[i * m + j])
    });
    let h_top = Mat::from_fn(m, m, |i, j| h[(i, j)]);

    // Form G = H^H H (m x m Hermitian positive semi-definite) and B = H_top^H
    let mut g_mat = Mat::<Complex64>::zeros(m, m);
    let mut b_mat = Mat::<Complex64>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            let mut sum = Complex64::new(0.0, 0.0);
            for r in 0..rows {
                sum += h[(r, i)].conj() * h[(r, j)];
            }
            g_mat[(i, j)] = sum;
            b_mat[(i, j)] = h_top[(j, i)].conj();
        }
    }

    // P1-4: Solve well-posed inverted eigenproblem M_inv = (H^H H)^{-1} H_top^H where mu = 1/theta!
    // Even when H_top is singular (infinite harmonic Ritz value), G = H^H H is positive definite
    // whenever H has full column rank, so singular H_top cleanly yields mu = 0 instead of NaN.
    let mut max_diag = 0.0f64;
    for i in 0..m {
        let d = g_mat[(i, i)].norm();
        if d > max_diag {
            max_diag = d;
        }
    }
    let shift = 1e-13 * max_diag.max(1.0);
    let g_qr = g_mat.qr();
    let m_inv = {
        let mut candidate = b_mat.clone();
        g_qr.solve_lstsq_in_place_with_conj(Conj::No, candidate.as_mut());
        let has_bad = (0..m).any(|i| (0..m).any(|j| !candidate[(i, j)].is_finite()));
        if has_bad {
            let mut g_reg = g_mat.clone();
            for i in 0..m {
                g_reg[(i, i)] += Complex64::new(shift, 0.0);
            }
            let mut rhs_reg = b_mat.clone();
            g_reg
                .qr()
                .solve_lstsq_in_place_with_conj(Conj::No, rhs_reg.as_mut());
            rhs_reg
        } else {
            candidate
        }
    };

    let eigen = m_inv
        .eigen()
        .map_err(|_| "faer complex eigendecomposition failed to converge".to_string())?;
    let mu_vals = eigen.S();
    let evecs = eigen.U();

    // Smallest |theta| = 1 / |mu| corresponds to LARGEST |mu| (descending sort)!
    let mut order: Vec<(f64, usize)> = (0..m)
        .map(|i| {
            let mag = mu_vals[i].norm();
            (if mag.is_finite() { mag } else { -1.0 }, i)
        })
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut p_re = vec![0.0f64; m * k_eff];
    let mut p_im = vec![0.0f64; m * k_eff];
    let mut lam_re = vec![0.0f64; k_eff];
    let mut lam_im = vec![0.0f64; k_eff];

    for (out_col, &(_, eig_idx)) in order.iter().take(k_eff).enumerate() {
        let mu = mu_vals[eig_idx];
        let theta = if mu.norm() > 1e-300 {
            Complex64::new(1.0, 0.0) / mu
        } else {
            Complex64::new(1e30, 0.0)
        };
        lam_re[out_col] = theta.re;
        lam_im[out_col] = theta.im;
        let mut norm2 = 0.0f64;
        for r in 0..m {
            norm2 += evecs[(r, eig_idx)].norm_sqr();
        }
        let inv_norm = if norm2 > 0.0 { 1.0 / norm2.sqrt() } else { 1.0 };
        for r in 0..m {
            let val = evecs[(r, eig_idx)] * inv_norm;
            p_re[r * k_eff + out_col] = val.re;
            p_im[r * k_eff + out_col] = val.im;
        }
    }

    Ok((p_re, p_im, lam_re, lam_im, k_eff))
}

/// PyO3 binding: solve small complex128 least-squares `min ||A X - B||_F` (releases GIL).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn solve_small_ls_complex128<'py>(
    py: Python<'py>,
    a_re: PyReadonlyArray2<'py, f64>,
    a_im: PyReadonlyArray2<'py, f64>,
    b_re: PyReadonlyArray2<'py, f64>,
    b_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let ar = a_re.as_array();
    let ai = a_im.as_array();
    let br = b_re.as_array();
    let bi = b_im.as_array();
    let m = ar.nrows();
    let n = ar.ncols();
    let nrhs = br.ncols();
    if ai.shape() != ar.shape() || bi.shape() != br.shape() || br.nrows() != m {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in solve_small_ls_complex128",
        ));
    }
    let a_re_v: Vec<f64> = ar.iter().copied().collect();
    let a_im_v: Vec<f64> = ai.iter().copied().collect();
    let b_re_v: Vec<f64> = br.iter().copied().collect();
    let b_im_v: Vec<f64> = bi.iter().copied().collect();

    let (xr, xi) = py
        .allow_threads(|| solve_small_ls_rs(&a_re_v, &a_im_v, m, n, &b_re_v, &b_im_v, nrhs))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        PyArray1::from_vec(py, xr).reshape([n, nrhs])?,
        PyArray1::from_vec(py, xi).reshape([n, nrhs])?,
    ))
}

/// PyO3 binding: compute `k` smallest harmonic Ritz vectors & eigenvalues (releases GIL).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn harmonic_ritz_vectors_complex128<'py>(
    py: Python<'py>,
    h_re: PyReadonlyArray2<'py, f64>,
    h_im: PyReadonlyArray2<'py, f64>,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let hr = h_re.as_array();
    let hi = h_im.as_array();
    let rows = hr.nrows();
    let m = hr.ncols();
    if hi.shape() != hr.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "h_re and h_im must share shape (rows, m)",
        ));
    }
    let hr_v: Vec<f64> = hr.iter().copied().collect();
    let hi_v: Vec<f64> = hi.iter().copied().collect();

    let (pr, pi, lr, li, k_eff) = py
        .allow_threads(|| harmonic_ritz_vectors_rs(&hr_v, &hi_v, rows, m, k))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, pr).reshape([m, k_eff])?,
        PyArray1::from_vec(py, pi).reshape([m, k_eff])?,
        PyArray1::from_vec(py, lr),
        PyArray1::from_vec(py, li),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_small_ls_exact_solution() {
        // 3x2 complex overdetermined system with exact solution x = [1+i, 2-i]
        let a_re = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let a_im = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b_re = vec![1.0, 2.0, 3.0];
        let b_im = vec![1.0, -1.0, 0.0];
        let (xr, xi) = solve_small_ls_rs(&a_re, &a_im, 3, 2, &b_re, &b_im, 1).unwrap();
        assert!((xr[0] - 1.0).abs() < 1e-13);
        assert!((xi[0] - 1.0).abs() < 1e-13);
        assert!((xr[1] - 2.0).abs() < 1e-13);
        assert!((xi[1] + 1.0).abs() < 1e-13);
    }
}
