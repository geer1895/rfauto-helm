//! Concrete Complex-Symmetric Upper-Triangular CSC Matrix (`A^T = A`), In-Place Symmetric
//! `l_inf` Ruiz Equilibration, Unified `SparseDirectBackend` Trait & Mixed-Precision
//! `c32`/`c64` GMRES Iterative Refinement (`tol_backward < 1e-10`).
//!
//! Strictly `f64` / `Complex64` (plus `c32` for inner mixed-precision factorizations):
//! zero `HyperDual` generics, zero OpenMP, zero fake GPU stubs.
//! `BackendKind::CuDss` remains an interface-only declaration until tested on real NVIDIA GPU hardware.

use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{c32, c64, Conj, Mat};
use num_complex::Complex64;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Physical non-dimensionalization reference constants (`L_0 = 1 mm`, vacuum `Z_0`, `c_0`).
pub const L0_METERS: f64 = 1.0e-3;
pub const Z0_OHMS: f64 = 376.730_313_668;
pub const C0_M_PER_S: f64 = 299_792_458.0;

/// Sparse direct backend identifier (honest interface separation — zero CPU-as-GPU fakes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Zero-C-dependency pure-Rust MIT `faer::sparse` default backend.
    FaerSparsePureRust,
    /// Dynamic runtime `libloading` Intel oneMKL `pardiso_64` (`mtype = 6` + `iparm[35]` Schur).
    MklPardisoDynamicPlugin,
    /// Interface-only declaration for runtime `dlopen` NVIDIA cuDSS.
    CuDss,
}

impl BackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FaerSparsePureRust => "faer_sparse",
            Self::MklPardisoDynamicPlugin => "mkl_pardiso",
            Self::CuDss => "cudss",
        }
    }
}

/// Factorization precision strategy for Ruiz-equilibrated complex-symmetric solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorPrecision {
    /// Full complex `c32` LU factorization + outer `Complex64` GMRES iterative refinement.
    Complex32WithFp64GmresIr,
    /// Direct `Complex64` LU factorization + optional residual polish.
    Complex64Direct,
}

impl FactorPrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complex32WithFp64GmresIr => "c32_gmres_ir",
            Self::Complex64Direct => "c64_direct",
        }
    }
}

/// Accounting summary returned by `SparseDirectBackend::solve_multi_rhs`.
#[derive(Debug, Clone)]
pub struct SolveReport {
    pub backend: BackendKind,
    pub precision: FactorPrecision,
    pub gmres_ir_steps: usize,
    pub rel_backward_error_inf: f64,
}

/// Real positive diagonal scaling `D` such that `A_bal = D * A * D` preserves `A_bal^T = A_bal`
/// and normalizes row/column infinity norms toward `1.0`.
#[derive(Debug, Clone)]
pub struct RuizScaling {
    pub diag: Vec<f64>,
    pub max_row_norm_after: f64,
    pub min_row_norm_after: f64,
}

/// Upper-triangular Compressed Sparse Column (CSC) storage for complex-symmetric `A^T = A`.
/// For every column `j`, `row_idx[col_ptr[j]..col_ptr[j+1]]` stores sorted rows `i <= j`.
#[derive(Debug, Clone)]
pub struct CscSymComplex {
    pub dim: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<Complex64>,
}

impl CscSymComplex {
    pub fn new(
        dim: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<Complex64>,
    ) -> Result<Self, String> {
        if col_ptr.len() != dim + 1 {
            return Err(format!(
                "Expected col_ptr length {}, got {}",
                dim + 1,
                col_ptr.len()
            ));
        }
        let nnz = col_ptr[dim];
        if row_idx.len() != nnz || values.len() != nnz {
            return Err(format!(
                "Expected row_idx/values length {nnz}, got {}/{}",
                row_idx.len(),
                values.len()
            ));
        }
        for j in 0..dim {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            if end < start || end > nnz {
                return Err(format!("Invalid col_ptr range [{start}, {end}) at col {j}"));
            }
            let mut prev_row: Option<usize> = None;
            for &i in &row_idx[start..end] {
                if i > j {
                    return Err(format!(
                        "Upper-triangular CSC requires i <= j, found ({i}, {j})"
                    ));
                }
                if let Some(pr) = prev_row {
                    if i <= pr {
                        return Err(format!(
                            "Row indices in column {j} must be strictly sorted, found {pr} then {i}"
                        ));
                    }
                }
                prev_row = Some(i);
            }
        }
        Ok(Self {
            dim,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Matrix infinity norm `||A||_inf = max_i sum_j |A_{ij}|` including symmetric lower mirror.
    pub fn inf_norm(&self) -> f64 {
        let mut row_sums = vec![0.0_f64; self.dim];
        for j in 0..self.dim {
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[idx];
                let a = self.values[idx].norm();
                row_sums[i] += a;
                if i < j {
                    row_sums[j] += a;
                }
            }
        }
        row_sums.into_iter().fold(0.0_f64, f64::max)
    }

    /// Symmetric unconjugated (`A^T = A`) matrix-vector product `y = A * x`.
    pub fn sym_matvec(&self, x: &[Complex64], y_out: &mut [Complex64]) {
        assert_eq!(x.len(), self.dim);
        assert_eq!(y_out.len(), self.dim);
        y_out.fill(Complex64::new(0.0, 0.0));

        for j in 0..self.dim {
            let x_j = x[j];
            let mut sum_j = Complex64::new(0.0, 0.0);
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[idx];
                let a_ij = self.values[idx]; // Strictly unconjugated! A_{ji} == A_{ij}
                if i < j {
                    y_out[i] += a_ij * x_j;
                    sum_j += a_ij * x[i];
                } else {
                    y_out[j] += a_ij * x_j;
                }
            }
            y_out[j] += sum_j;
        }
    }

    /// Perform `num_iters` (typically `6..=8`) of in-place symmetric `l_inf` Ruiz equilibration.
    /// Produces real positive diagonal `D` with `A_bal = D * A * D` (`A_bal^T == A_bal`).
    pub fn apply_ruiz_equilibration_in_place(&mut self, num_iters: usize) -> RuizScaling {
        let n = self.dim;
        let mut d_cum = vec![1.0_f64; n];
        let mut row_max = vec![0.0_f64; n];

        for _ in 0..num_iters {
            row_max.fill(0.0);
            for j in 0..n {
                for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                    let i = self.row_idx[idx];
                    let v_abs = self.values[idx].norm();
                    if v_abs > row_max[i] {
                        row_max[i] = v_abs;
                    }
                    if v_abs > row_max[j] {
                        row_max[j] = v_abs;
                    }
                }
            }

            for k in 0..n {
                let r = if row_max[k] > 1.0e-30 {
                    row_max[k]
                } else {
                    1.0
                };
                let step_d = 1.0 / r.sqrt();
                d_cum[k] *= step_d;
                row_max[k] = step_d;
            }

            let cp_ref = &self.col_ptr;
            let ri_ref = &self.row_idx;
            let scale_vec = &row_max;
            if crate::is_deterministic_mode() || n < 2048 {
                for j in 0..n {
                    let dj = scale_vec[j];
                    for idx in cp_ref[j]..cp_ref[j + 1] {
                        let i = ri_ref[idx];
                        self.values[idx] *= scale_vec[i] * dj;
                    }
                }
            } else {
                // Parallelize across disjoint CSC columns via rayon (zero locks, zero atomics!)
                let mut col_starts = Vec::with_capacity(n);
                for j in 0..n {
                    col_starts.push((j, cp_ref[j], cp_ref[j + 1]));
                }
                let val_ptr = self.values.as_mut_ptr() as usize;
                col_starts.into_par_iter().for_each(|(j, start, end)| {
                    let dj = scale_vec[j];
                    let ptr = val_ptr as *mut Complex64;
                    for (offset, &i) in ri_ref[start..end].iter().enumerate() {
                        unsafe {
                            let v = &mut *ptr.add(start + offset);
                            *v *= scale_vec[i] * dj;
                        }
                    }
                });
            }
        }

        // Final norm audit
        row_max.fill(0.0);
        for j in 0..n {
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[idx];
                let v_abs = self.values[idx].norm();
                row_max[i] = row_max[i].max(v_abs);
                row_max[j] = row_max[j].max(v_abs);
            }
        }
        let max_after = row_max.iter().copied().fold(0.0_f64, f64::max);
        let min_after = row_max
            .iter()
            .copied()
            .filter(|&v| v > 0.0)
            .fold(f64::INFINITY, f64::min);

        RuizScaling {
            diag: d_cum,
            max_row_norm_after: max_after,
            min_row_norm_after: if min_after.is_finite() {
                min_after
            } else {
                0.0
            },
        }
    }

    /// Expand upper-triangular symmetric CSC to full symmetric CSC (`A_{ji} = A_{ij}`, sorted rows)
    /// for general sparse LU backends such as `faer::sparse`.
    pub fn to_full_csc(&self) -> (Vec<usize>, Vec<usize>, Vec<Complex64>) {
        let n = self.dim;
        let mut counts = vec![0usize; n];
        for j in 0..n {
            for &i in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                counts[j] += 1;
                if i < j {
                    counts[i] += 1;
                }
            }
        }
        let mut full_cp = vec![0usize; n + 1];
        for j in 0..n {
            full_cp[j + 1] = full_cp[j] + counts[j];
        }
        let full_nnz = full_cp[n];
        let mut full_ri = vec![0usize; full_nnz];
        let mut full_val = vec![Complex64::new(0.0, 0.0); full_nnz];
        let mut cursor = full_cp[..n].to_vec();

        // Pass 1: upper entries (rows i <= j are already ascending within col j)
        for j in 0..n {
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[idx];
                let pos = cursor[j];
                full_ri[pos] = i;
                full_val[pos] = self.values[idx];
                cursor[j] += 1;
            }
        }
        // Pass 2: strictly lower mirror entries (j > i inserted in ascending j order into col i!)
        for j in 0..n {
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[idx];
                if i < j {
                    let pos = cursor[i];
                    full_ri[pos] = j;
                    full_val[pos] = self.values[idx]; // Strictly unconjugated!
                    cursor[i] += 1;
                }
            }
        }
        (full_cp, full_ri, full_val)
    }
}

/// Minimal trait wrapping mature sparse direct solvers without leaking internal pivoting details.
pub trait SparseDirectBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn supports_native_schur_return(&self) -> bool;

    fn factorize(
        &mut self,
        matrix_bal: &CscSymComplex,
        precision: FactorPrecision,
    ) -> Result<(), String>;

    fn solve_multi_rhs(
        &self,
        matrix_bal: &CscSymComplex,
        rhs_bal_col_major: &[Complex64],
        sol_bal_col_major_out: &mut [Complex64],
        nrhs: usize,
        tol_backward: f64,
        max_gmres_iters: usize,
    ) -> Result<SolveReport, String>;
}

enum FaerFactor {
    C32(Lu<usize, c32>),
    C64(Lu<usize, c64>),
}

/// Tier-0 pure-Rust MIT `faer::sparse` backend with `c32`/`c64` factorization + `c64` GMRES-IR.
pub struct FaerRuizDirectBackend {
    dim: usize,
    precision: FactorPrecision,
    factor: Option<FaerFactor>,
}

impl Default for FaerRuizDirectBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl FaerRuizDirectBackend {
    pub fn new() -> Self {
        Self {
            dim: 0,
            precision: FactorPrecision::Complex64Direct,
            factor: None,
        }
    }

    fn apply_precond_batch(
        &self,
        rhs_col_major: &[Complex64],
        out_col_major: &mut [Complex64],
        nrhs: usize,
    ) -> Result<(), String> {
        if nrhs == 0 {
            return Ok(());
        }
        if nrhs == 1 {
            return self.apply_precond(rhs_col_major, out_col_major);
        }
        let n = self.dim;
        let factor = self
            .factor
            .as_ref()
            .ok_or_else(|| "FaerRuizDirectBackend: factorize() must be called first".to_string())?;
        match factor {
            FaerFactor::C32(lu) => {
                let mut scales = vec![0.0_f64; nrhs];
                let mut inv_scales = vec![0.0_f64; nrhs];
                for col in 0..nrhs {
                    let s = vec_inf_norm(&rhs_col_major[col * n..(col + 1) * n]);
                    scales[col] = s;
                    inv_scales[col] = if s > 1e-300 { 1.0 / s } else { 0.0 };
                }
                let mut m = Mat::<c32>::from_fn(n, nrhs, |i, col| {
                    let inv_s = inv_scales[col];
                    if inv_s == 0.0 {
                        c32::new(0.0, 0.0)
                    } else {
                        let z = rhs_col_major[col * n + i];
                        c32::new((z.re * inv_s) as f32, (z.im * inv_s) as f32)
                    }
                });
                lu.solve_in_place_with_conj(Conj::No, m.as_mut());
                for col in 0..nrhs {
                    let s = scales[col];
                    if s <= 1e-300 {
                        out_col_major[col * n..(col + 1) * n].fill(Complex64::new(0.0, 0.0));
                    } else {
                        for i in 0..n {
                            let v = m[(i, col)];
                            out_col_major[col * n + i] =
                                Complex64::new((v.re as f64) * s, (v.im as f64) * s);
                        }
                    }
                }
            }
            FaerFactor::C64(lu) => {
                let mut m = Mat::<c64>::from_fn(n, nrhs, |i, col| {
                    let z = rhs_col_major[col * n + i];
                    c64::new(z.re, z.im)
                });
                lu.solve_in_place_with_conj(Conj::No, m.as_mut());
                for col in 0..nrhs {
                    for i in 0..n {
                        let v = m[(i, col)];
                        out_col_major[col * n + i] = Complex64::new(v.re, v.im);
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_precond(&self, rhs: &[Complex64], out: &mut [Complex64]) -> Result<(), String> {
        let n = self.dim;
        let factor = self
            .factor
            .as_ref()
            .ok_or_else(|| "FaerRuizDirectBackend: factorize() must be called first".to_string())?;
        match factor {
            FaerFactor::C32(lu) => {
                // P1-3: Scale RHS by inf-norm before f32 cast to prevent <1e-38 underflow / >1e38 overflow
                let scale = vec_inf_norm(rhs);
                if scale <= 1e-300 {
                    out.fill(Complex64::new(0.0, 0.0));
                    return Ok(());
                }
                let inv_scale = 1.0 / scale;
                let mut m = Mat::<c32>::from_fn(n, 1, |i, _| {
                    c32::new(
                        (rhs[i].re * inv_scale) as f32,
                        (rhs[i].im * inv_scale) as f32,
                    )
                });
                lu.solve_in_place_with_conj(Conj::No, m.as_mut());
                for i in 0..n {
                    let v = m[(i, 0)];
                    out[i] = Complex64::new((v.re as f64) * scale, (v.im as f64) * scale);
                }
            }
            FaerFactor::C64(lu) => {
                let mut m = Mat::<c64>::from_fn(n, 1, |i, _| c64::new(rhs[i].re, rhs[i].im));
                lu.solve_in_place_with_conj(Conj::No, m.as_mut());
                for i in 0..n {
                    let v = m[(i, 0)];
                    out[i] = Complex64::new(v.re, v.im);
                }
            }
        }
        Ok(())
    }
}

/// Standard Hermitian 2-norm inner product (Krylov orthogonalization ONLY — Iron Rule 1 & 5).
#[inline]
fn herm_dot(u: &[Complex64], v: &[Complex64]) -> Complex64 {
    let mut acc = Complex64::new(0.0, 0.0);
    for (ui, vi) in u.iter().zip(v.iter()) {
        acc += ui.conj() * vi;
    }
    acc
}

#[inline]
fn vec_l2_norm(v: &[Complex64]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

#[inline]
fn vec_inf_norm(v: &[Complex64]) -> f64 {
    v.iter().map(|z| z.norm()).fold(0.0_f64, f64::max)
}

/// Solve small `(k+1) x k` upper-Hessenberg least squares `min ||H y - beta e_1||_2` via Givens.
fn solve_hessenberg_ls(h: &[Vec<Complex64>], k: usize, beta: f64) -> Vec<Complex64> {
    let mut r = vec![vec![Complex64::new(0.0, 0.0); k]; k + 1];
    for j in 0..k {
        for i in 0..=j + 1 {
            r[i][j] = h[j][i];
        }
    }
    let mut g = vec![Complex64::new(0.0, 0.0); k + 1];
    g[0] = Complex64::new(beta, 0.0);

    for j in 0..k {
        let a = r[j][j];
        let b = r[j + 1][j];
        let denom = (a.norm_sqr() + b.norm_sqr()).sqrt();
        if denom <= 1e-300 {
            continue;
        }
        // Unitary Givens rotation G = [[c, s], [-conj(s), c]] zeroing r[j+1][j]
        let c = a.norm() / denom;
        let phase = if a.norm() > 0.0 {
            a / a.norm()
        } else {
            Complex64::new(1.0, 0.0)
        };
        let s = phase * b.conj() / denom;
        for col in j..k {
            let t0 = c * r[j][col] + s * r[j + 1][col];
            let t1 = -s.conj() * r[j][col] + c * r[j + 1][col];
            r[j][col] = t0;
            r[j + 1][col] = t1;
        }
        let g0 = c * g[j] + s * g[j + 1];
        let g1 = -s.conj() * g[j] + c * g[j + 1];
        g[j] = g0;
        g[j + 1] = g1;
    }

    let mut y = vec![Complex64::new(0.0, 0.0); k];
    for i in (0..k).rev() {
        let mut sum = g[i];
        for j in (i + 1)..k {
            sum -= r[i][j] * y[j];
        }
        if r[i][i].norm() > 1e-300 {
            y[i] = sum / r[i][i];
        }
    }
    y
}

impl SparseDirectBackend for FaerRuizDirectBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::FaerSparsePureRust
    }

    fn supports_native_schur_return(&self) -> bool {
        false
    }

    fn factorize(
        &mut self,
        matrix_bal: &CscSymComplex,
        precision: FactorPrecision,
    ) -> Result<(), String> {
        let n = matrix_bal.dim;
        let (full_cp, full_ri, full_vals) = matrix_bal.to_full_csc();
        let sym_mat = SymbolicSparseColMatRef::new_checked(n, n, &full_cp, None, &full_ri);
        let sym = SymbolicLu::try_new(sym_mat)
            .map_err(|e| format!("FaerRuizDirectBackend SymbolicLu failed: {e}"))?;

        let factor = match precision {
            FactorPrecision::Complex32WithFp64GmresIr => {
                let vals32: Vec<c32> = full_vals
                    .iter()
                    .map(|z| c32::new(z.re as f32, z.im as f32))
                    .collect();
                let mat = SparseColMatRef::new(sym_mat, &vals32);
                let lu = Lu::try_new_with_symbolic(sym, mat)
                    .map_err(|e| format!("FaerRuizDirectBackend Lu(c32) failed: {e}"))?;
                FaerFactor::C32(lu)
            }
            FactorPrecision::Complex64Direct => {
                let vals64: Vec<c64> = full_vals.iter().map(|z| c64::new(z.re, z.im)).collect();
                let mat = SparseColMatRef::new(sym_mat, &vals64);
                let lu = Lu::try_new_with_symbolic(sym, mat)
                    .map_err(|e| format!("FaerRuizDirectBackend Lu(c64) failed: {e}"))?;
                FaerFactor::C64(lu)
            }
        };
        self.dim = n;
        self.precision = precision;
        self.factor = Some(factor);
        Ok(())
    }

    fn solve_multi_rhs(
        &self,
        matrix_bal: &CscSymComplex,
        rhs_bal_col_major: &[Complex64],
        sol_bal_col_major_out: &mut [Complex64],
        nrhs: usize,
        tol_backward: f64,
        max_gmres_iters: usize,
    ) -> Result<SolveReport, String> {
        let n = matrix_bal.dim;
        if rhs_bal_col_major.len() != n * nrhs || sol_bal_col_major_out.len() != n * nrhs {
            return Err("RHS/solution buffer size mismatch in solve_multi_rhs".to_string());
        }
        let a_inf = matrix_bal.inf_norm().max(1e-30);
        let mut worst_err = 0.0_f64;
        let mut max_steps_used = 0usize;

        let mut x = vec![Complex64::new(0.0, 0.0); n];
        let mut ax = vec![Complex64::new(0.0, 0.0); n];
        let mut r = vec![Complex64::new(0.0, 0.0); n];
        let mut z = vec![Complex64::new(0.0, 0.0); n];

        // Batched initial solve X_0 = M^{-1} B across all RHS columns in one faer call
        self.apply_precond_batch(rhs_bal_col_major, sol_bal_col_major_out, nrhs)?;

        for col in 0..nrhs {
            let b = &rhs_bal_col_major[col * n..(col + 1) * n];
            let b_inf = vec_inf_norm(b);
            if b_inf <= 1e-300 {
                sol_bal_col_major_out[col * n..(col + 1) * n].fill(Complex64::new(0.0, 0.0));
                continue;
            }

            // Use batched initial guess x_0 = M^{-1} b in Complex64
            x.copy_from_slice(&sol_bal_col_major_out[col * n..(col + 1) * n]);
            matrix_bal.sym_matvec(&x, &mut ax);
            for i in 0..n {
                r[i] = b[i] - ax[i];
            }
            let mut rel_err = vec_inf_norm(&r) / (a_inf * vec_inf_norm(&x) + b_inf);
            let mut steps = 0usize;

            // Left-preconditioned Complex64 GMRES-IR for residual equation M^{-1} A dx = M^{-1} r
            if rel_err > tol_backward && max_gmres_iters > 0 {
                let m_max = max_gmres_iters.min(n.max(1));
                self.apply_precond(&r, &mut z)?;
                let beta = vec_l2_norm(&z);
                if beta > 1e-300 {
                    let mut basis: Vec<Vec<Complex64>> = Vec::with_capacity(m_max + 1);
                    let mut v0 = vec![Complex64::new(0.0, 0.0); n];
                    for i in 0..n {
                        v0[i] = z[i] / beta;
                    }
                    basis.push(v0);
                    let mut h_cols: Vec<Vec<Complex64>> = Vec::with_capacity(m_max);
                    let mut w_tmp = vec![Complex64::new(0.0, 0.0); n];
                    let mut w = vec![Complex64::new(0.0, 0.0); n];

                    // P0-1: Keep immutable initial iterate x0 fixed for the entire GMRES-IR Krylov cycle!
                    let x0 = x.clone();
                    for k in 0..m_max {
                        matrix_bal.sym_matvec(&basis[k], &mut w_tmp);
                        self.apply_precond(&w_tmp, &mut w)?;

                        // Two-pass Modified Gram-Schmidt (MGS2) in FP64
                        let mut h_col = vec![Complex64::new(0.0, 0.0); k + 2];
                        for _pass in 0..2 {
                            for j in 0..=k {
                                let proj = herm_dot(&basis[j], &w);
                                h_col[j] += proj;
                                for i in 0..n {
                                    w[i] -= proj * basis[j][i];
                                }
                            }
                        }
                        let h_next = vec_l2_norm(&w);
                        h_col[k + 1] = Complex64::new(h_next, 0.0);
                        h_cols.push(h_col);

                        let y_ls = solve_hessenberg_ls(&h_cols, k + 1, beta);
                        let mut x_cand = x0.clone();
                        for (j, &yj) in y_ls.iter().enumerate() {
                            for i in 0..n {
                                x_cand[i] += yj * basis[j][i];
                            }
                        }
                        matrix_bal.sym_matvec(&x_cand, &mut ax);
                        for i in 0..n {
                            r[i] = b[i] - ax[i];
                        }
                        let cand_err = vec_inf_norm(&r) / (a_inf * vec_inf_norm(&x_cand) + b_inf);
                        steps = k + 1;
                        if cand_err < rel_err {
                            x = x_cand;
                            rel_err = cand_err;
                        }
                        if rel_err <= tol_backward || h_next <= 1e-300 {
                            break;
                        }
                        let mut v_next = vec![Complex64::new(0.0, 0.0); n];
                        for i in 0..n {
                            v_next[i] = w[i] / h_next;
                        }
                        basis.push(v_next);
                    }
                }
            }

            worst_err = worst_err.max(rel_err);
            max_steps_used = max_steps_used.max(steps);
            sol_bal_col_major_out[col * n..(col + 1) * n].copy_from_slice(&x);
        }

        Ok(SolveReport {
            backend: self.kind(),
            precision: self.precision,
            gmres_ir_steps: max_steps_used,
            rel_backward_error_inf: worst_err,
        })
    }
}

/// Equilibrate upper-triangular complex-symmetric CSC `A` via in-place Ruiz `l_inf` scaling
/// and solve `A X = B` using `FaerRuizDirectBackend` (`c32_gmres_ir` or `c64_direct`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    dim,
    col_ptr,
    row_idx,
    val_re,
    val_im,
    b_re,
    b_im,
    precision = "c32_gmres_ir",
    num_ruiz_iters = 4,
    tol_backward = 1.0e-10,
    max_gmres_iters = 10,
))]
pub fn ruiz_equilibrate_and_solve_sym_csc_rs<'py>(
    py: Python<'py>,
    dim: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    b_re: PyReadonlyArray2<'py, f64>,
    b_im: PyReadonlyArray2<'py, f64>,
    precision: &str,
    num_ruiz_iters: usize,
    tol_backward: f64,
    max_gmres_iters: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cp: Vec<usize> = col_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
    let ri: Vec<usize> = row_idx.as_slice()?.iter().map(|&v| v as usize).collect();
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    if vr.len() != vi.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "val_re and val_im length mismatch",
        ));
    }
    let vals: Vec<Complex64> = vr
        .iter()
        .zip(vi.iter())
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();

    let br_arr = b_re.as_array();
    let bi_arr = b_im.as_array();
    if br_arr.nrows() != dim || bi_arr.shape() != br_arr.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "b_re/b_im must have shape (dim, nrhs)",
        ));
    }
    let nrhs = br_arr.ncols();
    let mut b_col = Vec::with_capacity(dim * nrhs);
    for c in 0..nrhs {
        for r in 0..dim {
            b_col.push(Complex64::new(br_arr[[r, c]], bi_arr[[r, c]]));
        }
    }

    let prec = match precision {
        "c32_gmres_ir" | "complex64" => FactorPrecision::Complex32WithFp64GmresIr,
        "c64_direct" | "complex128" => FactorPrecision::Complex64Direct,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported precision {other:?}; expected 'c32_gmres_ir' or 'c64_direct'"
            )));
        }
    };

    let (x_col, ruiz, report, unscaled_err) = py
        .allow_threads(|| {
            crate::with_thread_budget(
                || -> Result<(Vec<Complex64>, RuizScaling, SolveReport, f64), String> {
                    let a_orig = CscSymComplex::new(dim, cp, ri, vals)?;
                    let mut a_bal = a_orig.clone();
                    let ruiz = a_bal.apply_ruiz_equilibration_in_place(num_ruiz_iters);

                    let mut b_bal = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    for c in 0..nrhs {
                        for i in 0..dim {
                            b_bal[c * dim + i] = b_col[c * dim + i] * ruiz.diag[i];
                        }
                    }

                    let mut solver = FaerRuizDirectBackend::new();
                    solver.factorize(&a_bal, prec)?;
                    let mut y_bal = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    let report = solver.solve_multi_rhs(
                        &a_bal,
                        &b_bal,
                        &mut y_bal,
                        nrhs,
                        tol_backward,
                        max_gmres_iters,
                    )?;

                    // Unscale x = D y and audit exact unscaled relative backward error
                    let mut x_col = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    let a_inf = a_orig.inf_norm().max(1e-30);
                    let mut ax = vec![Complex64::new(0.0, 0.0); dim];
                    let mut worst_unscaled = 0.0_f64;
                    for c in 0..nrhs {
                        for i in 0..dim {
                            x_col[c * dim + i] = y_bal[c * dim + i] * ruiz.diag[i];
                        }
                        let xc = &x_col[c * dim..(c + 1) * dim];
                        let bc = &b_col[c * dim..(c + 1) * dim];
                        a_orig.sym_matvec(xc, &mut ax);
                        let mut r_inf = 0.0_f64;
                        for i in 0..dim {
                            r_inf = r_inf.max((bc[i] - ax[i]).norm());
                        }
                        let denom = a_inf * vec_inf_norm(xc) + vec_inf_norm(bc);
                        if denom > 0.0 {
                            worst_unscaled = worst_unscaled.max(r_inf / denom);
                        }
                    }
                    Ok((x_col, ruiz, report, worst_unscaled))
                },
            )
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let mut xr_row = vec![0.0_f64; dim * nrhs];
    let mut xi_row = vec![0.0_f64; dim * nrhs];
    for c in 0..nrhs {
        for r in 0..dim {
            let z = x_col[c * dim + r];
            xr_row[r * nrhs + c] = z.re;
            xi_row[r * nrhs + c] = z.im;
        }
    }

    let out = PyDict::new(py);
    out.set_item("x_re", PyArray1::from_vec(py, xr_row).reshape([dim, nrhs])?)?;
    out.set_item("x_im", PyArray1::from_vec(py, xi_row).reshape([dim, nrhs])?)?;
    out.set_item("diag", PyArray1::from_vec(py, ruiz.diag))?;
    out.set_item("max_row_norm_after", ruiz.max_row_norm_after)?;
    out.set_item("min_row_norm_after", ruiz.min_row_norm_after)?;
    out.set_item("gmres_ir_steps", report.gmres_ir_steps)?;
    out.set_item("rel_backward_error_bal_inf", report.rel_backward_error_inf)?;
    out.set_item("rel_backward_error_inf", unscaled_err)?;
    out.set_item("backend", report.backend.as_str())?;
    out.set_item("precision", report.precision.as_str())?;
    Ok(out)
}

/// Return honest capability metadata for all declared `SparseDirectBackend` targets.
/// Explicitly flags `cudss` as an interface-only declaration (never faked on CPU).
#[pyfunction]
pub fn list_sparse_direct_backends_rs<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);

    let d_faer = PyDict::new(py);
    d_faer.set_item("available", true)?;
    d_faer.set_item("interface_only", false)?;
    d_faer.set_item("supports_native_schur", false)?;
    d_faer.set_item("license", "MIT")?;
    out.set_item(BackendKind::FaerSparsePureRust.as_str(), d_faer)?;

    let d_mkl = PyDict::new(py);
    d_mkl.set_item("available", "runtime_probe")?;
    d_mkl.set_item("interface_only", false)?;
    d_mkl.set_item("supports_native_schur", true)?;
    d_mkl.set_item("license", "runtime_dlopen")?;
    out.set_item(BackendKind::MklPardisoDynamicPlugin.as_str(), d_mkl)?;

    let d_cudss = PyDict::new(py);
    d_cudss.set_item("available", false)?;
    d_cudss.set_item("interface_only", true)?;
    d_cudss.set_item("supports_native_schur", true)?;
    d_cudss.set_item("license", "runtime_dlopen")?;
    d_cudss.set_item("target_hardware", "NVIDIA CUDA (optional runtime plugin)")?;
    out.set_item(BackendKind::CuDss.as_str(), d_cudss)?;

    Ok(out)
}

/// Reusable pure-Rust `faer` Ruiz-equilibrated symbolic LU anchor pool (`V2-10`).
///
/// Computes `SymbolicLu` ONCE across all anchor frequencies of a board sweep and reuses
/// a single active numerical `Lu` factor across multiple RHS solves (e.g., `(x, dx)`),
/// dropping the previous anchor's numerical `Lu` before factorizing the next so peak RAM
/// never exceeds 1 live numerical factor.
#[pyclass]
pub struct RuizFaerSymbolicPool {
    dim: usize,
    upper_col_ptr: Vec<usize>,
    upper_row_idx: Vec<usize>,
    full_col_ptr: Vec<usize>,
    full_row_idx: Vec<usize>,
    /// Mapping from each upper-CSC entry index to `(pos_upper, Option<pos_lower>)` in full CSC.
    upper_to_full: Vec<(usize, Option<usize>)>,
    symbolic: SymbolicLu<usize>,
    precision: FactorPrecision,
    num_ruiz_iters: usize,
    tol_backward: f64,
    max_gmres_iters: usize,
    active_a_orig_inf_norm: f64,
    active_a_bal: Option<CscSymComplex>,
    active_ruiz: Option<RuizScaling>,
    active_backend: Option<FaerRuizDirectBackend>,
    n_factorizations: usize,
    n_solves: usize,
}

#[pymethods]
impl RuizFaerSymbolicPool {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        dim,
        col_ptr,
        row_idx,
        precision = "c64_direct",
        num_ruiz_iters = 4,
        tol_backward = 1.0e-11,
        max_gmres_iters = 8
    ))]
    pub fn new(
        py: Python<'_>,
        dim: usize,
        col_ptr: PyReadonlyArray1<'_, i64>,
        row_idx: PyReadonlyArray1<'_, i64>,
        precision: &str,
        num_ruiz_iters: usize,
        tol_backward: f64,
        max_gmres_iters: usize,
    ) -> PyResult<Self> {
        let cp: Vec<usize> = col_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
        let ri: Vec<usize> = row_idx.as_slice()?.iter().map(|&v| v as usize).collect();
        let prec = match precision {
            "c32_gmres_ir" | "complex64" => FactorPrecision::Complex32WithFp64GmresIr,
            "c64_direct" | "complex128" => FactorPrecision::Complex64Direct,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported precision {other:?}; expected 'c32_gmres_ir' or 'c64_direct'"
                )));
            }
        };

        let (full_cp, full_ri, upper_to_full, symbolic) = py
            .allow_threads(|| -> Result<_, String> {
                let dummy = vec![Complex64::new(0.0, 0.0); ri.len()];
                let pat = CscSymComplex::new(dim, cp.clone(), ri.clone(), dummy)?;
                let mut counts = vec![0usize; dim];
                for j in 0..dim {
                    for &i in &pat.row_idx[pat.col_ptr[j]..pat.col_ptr[j + 1]] {
                        counts[j] += 1;
                        if i < j {
                            counts[i] += 1;
                        }
                    }
                }
                let mut f_cp = vec![0usize; dim + 1];
                for j in 0..dim {
                    f_cp[j + 1] = f_cp[j] + counts[j];
                }
                let full_nnz = f_cp[dim];
                let mut f_ri = vec![0usize; full_nnz];
                let mut cursor = f_cp[..dim].to_vec();
                let mut u2f = vec![(0usize, None); ri.len()];
                for j in 0..dim {
                    for idx in pat.col_ptr[j]..pat.col_ptr[j + 1] {
                        let i = pat.row_idx[idx];
                        let pos = cursor[j];
                        f_ri[pos] = i;
                        u2f[idx].0 = pos;
                        cursor[j] += 1;
                    }
                }
                for j in 0..dim {
                    for idx in pat.col_ptr[j]..pat.col_ptr[j + 1] {
                        let i = pat.row_idx[idx];
                        if i < j {
                            let pos = cursor[i];
                            f_ri[pos] = j;
                            u2f[idx].1 = Some(pos);
                            cursor[i] += 1;
                        }
                    }
                }
                let sym_mat = SymbolicSparseColMatRef::new_checked(dim, dim, &f_cp, None, &f_ri);
                let sym = SymbolicLu::try_new(sym_mat)
                    .map_err(|e| format!("RuizFaerSymbolicPool SymbolicLu failed: {e}"))?;
                Ok((f_cp, f_ri, u2f, sym))
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        Ok(Self {
            dim,
            upper_col_ptr: cp,
            upper_row_idx: ri,
            full_col_ptr: full_cp,
            full_row_idx: full_ri,
            upper_to_full,
            symbolic,
            precision: prec,
            num_ruiz_iters,
            tol_backward,
            max_gmres_iters,
            active_a_orig_inf_norm: 0.0,
            active_a_bal: None,
            active_ruiz: None,
            active_backend: None,
            n_factorizations: 0,
            n_solves: 0,
        })
    }

    #[getter]
    pub fn n_factorizations(&self) -> usize {
        self.n_factorizations
    }

    #[getter]
    pub fn n_solves(&self) -> usize {
        self.n_solves
    }

    /// Equilibrate and numerically factorize one anchor reusing cached `SymbolicLu`.
    /// Drops any previous anchor's numerical `Lu` BEFORE allocating the new one.
    pub fn factorize_anchor<'py>(
        &mut self,
        py: Python<'py>,
        val_re: PyReadonlyArray1<'py, f64>,
        val_im: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let vr = val_re.as_slice()?;
        let vi = val_im.as_slice()?;
        if vr.len() != self.upper_row_idx.len() || vi.len() != self.upper_row_idx.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "val_re/val_im length must match upper_row_idx length",
            ));
        }

        // Release previous numerical Lu factor BEFORE allocating the next one (peak = 1 factor)
        self.active_backend = None;
        self.active_a_orig_inf_norm = 0.0;
        self.active_a_bal = None;
        self.active_ruiz = None;

        let vals: Vec<Complex64> = vr
            .iter()
            .zip(vi.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect();
        let dim = self.dim;
        let cp = self.upper_col_ptr.clone();
        let ri = self.upper_row_idx.clone();
        let full_cp = &self.full_col_ptr;
        let full_ri = &self.full_row_idx;
        let u2f = &self.upper_to_full;
        let sym = self.symbolic.clone();
        let prec = self.precision;
        let num_ruiz = self.num_ruiz_iters;

        let (a_orig_inf_norm, a_bal, ruiz, backend) = py
            .allow_threads(|| {
                crate::with_thread_budget(|| -> Result<_, String> {
                    let mut a_bal = CscSymComplex::new(dim, cp, ri, vals)?;
                    let a_orig_inf_norm = a_bal.inf_norm().max(1e-30);
                    let ruiz = a_bal.apply_ruiz_equilibration_in_place(num_ruiz);
                    let sym_mat =
                        SymbolicSparseColMatRef::new_checked(dim, dim, full_cp, None, full_ri);
                    let full_nnz = full_ri.len();
                    let factor = match prec {
                        FactorPrecision::Complex32WithFp64GmresIr => {
                            let mut full_vals = vec![c32::new(0.0, 0.0); full_nnz];
                            for (idx, &z) in a_bal.values.iter().enumerate() {
                                let v = c32::new(z.re as f32, z.im as f32);
                                let (p_u, p_l_opt) = u2f[idx];
                                full_vals[p_u] = v;
                                if let Some(p_l) = p_l_opt {
                                    full_vals[p_l] = v;
                                }
                            }
                            let mat = SparseColMatRef::new(sym_mat, &full_vals);
                            let lu = Lu::try_new_with_symbolic(sym, mat)
                                .map_err(|e| format!("RuizFaerSymbolicPool Lu(c32) failed: {e}"))?;
                            FaerFactor::C32(lu)
                        }
                        FactorPrecision::Complex64Direct => {
                            let mut full_vals = vec![c64::new(0.0, 0.0); full_nnz];
                            for (idx, &z) in a_bal.values.iter().enumerate() {
                                let v = c64::new(z.re, z.im);
                                let (p_u, p_l_opt) = u2f[idx];
                                full_vals[p_u] = v;
                                if let Some(p_l) = p_l_opt {
                                    full_vals[p_l] = v;
                                }
                            }
                            let mat = SparseColMatRef::new(sym_mat, &full_vals);
                            let lu = Lu::try_new_with_symbolic(sym, mat)
                                .map_err(|e| format!("RuizFaerSymbolicPool Lu(c64) failed: {e}"))?;
                            FaerFactor::C64(lu)
                        }
                    };
                    let backend = FaerRuizDirectBackend {
                        dim,
                        precision: prec,
                        factor: Some(factor),
                    };
                    Ok((a_orig_inf_norm, a_bal, ruiz, backend))
                })
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        let max_after = ruiz.max_row_norm_after;
        let min_after = ruiz.min_row_norm_after;
        self.active_a_orig_inf_norm = a_orig_inf_norm;
        self.active_a_bal = Some(a_bal);
        self.active_ruiz = Some(ruiz);
        self.active_backend = Some(backend);
        self.n_factorizations += 1;

        let out = PyDict::new(py);
        out.set_item("max_row_norm_after", max_after)?;
        out.set_item("min_row_norm_after", min_after)?;
        out.set_item("n_factorizations", self.n_factorizations)?;
        Ok(out)
    }

    /// Solve `A X = B` reusing the currently factorized anchor `Lu` + Ruiz scaling + GMRES-IR.
    pub fn solve_rhs<'py>(
        &mut self,
        py: Python<'py>,
        b_re: PyReadonlyArray2<'py, f64>,
        b_im: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let br_arr = b_re.as_array();
        let bi_arr = b_im.as_array();
        let dim = self.dim;
        if br_arr.nrows() != dim || bi_arr.shape() != br_arr.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "b_re/b_im must have shape (dim, nrhs)",
            ));
        }
        let nrhs = br_arr.ncols();
        let mut b_col = Vec::with_capacity(dim * nrhs);
        for c in 0..nrhs {
            for r in 0..dim {
                b_col.push(Complex64::new(br_arr[[r, c]], bi_arr[[r, c]]));
            }
        }

        let a_bal = self.active_a_bal.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("factorize_anchor() must be called first")
        })?;
        let ruiz = self.active_ruiz.as_ref().unwrap();
        let backend = self.active_backend.as_ref().unwrap();
        let a_inf = self.active_a_orig_inf_norm.max(1e-30);
        let tol_bw = self.tol_backward;
        let max_gmres = self.max_gmres_iters;

        let (x_col, report, unscaled_err) = py
            .allow_threads(|| {
                crate::with_thread_budget(|| -> Result<(Vec<Complex64>, SolveReport, f64), String> {
                    let mut b_bal = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    for c in 0..nrhs {
                        for i in 0..dim {
                            b_bal[c * dim + i] = b_col[c * dim + i] * ruiz.diag[i];
                        }
                    }
                    let mut y_bal = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    let report = backend.solve_multi_rhs(
                        a_bal,
                        &b_bal,
                        &mut y_bal,
                        nrhs,
                        tol_bw,
                        max_gmres,
                    )?;
                    let mut x_col = vec![Complex64::new(0.0, 0.0); dim * nrhs];
                    let mut ax = vec![Complex64::new(0.0, 0.0); dim];
                    let mut worst_unscaled = 0.0_f64;
                    for c in 0..nrhs {
                        let yc = &y_bal[c * dim..(c + 1) * dim];
                        for i in 0..dim {
                            x_col[c * dim + i] = yc[i] * ruiz.diag[i];
                        }
                        let xc = &x_col[c * dim..(c + 1) * dim];
                        let bc = &b_col[c * dim..(c + 1) * dim];
                        // Exact identity: A_orig * x = D^{-1} * (A_bal * (D^{-1} * x)) = D^{-1} * (A_bal * y_bal)
                        // Zero redundant CSC matrix in RAM!
                        a_bal.sym_matvec(yc, &mut ax);
                        let mut r_inf = 0.0_f64;
                        for i in 0..dim {
                            let ax_i = ax[i] / ruiz.diag[i].max(1e-300);
                            r_inf = r_inf.max((bc[i] - ax_i).norm());
                        }
                        let denom = a_inf * vec_inf_norm(xc) + vec_inf_norm(bc);
                        if denom > 0.0 {
                            worst_unscaled = worst_unscaled.max(r_inf / denom);
                        }
                    }
                    Ok((x_col, report, worst_unscaled))
                })
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        self.n_solves += 1;

        let mut xr_row = vec![0.0_f64; dim * nrhs];
        let mut xi_row = vec![0.0_f64; dim * nrhs];
        for c in 0..nrhs {
            for r in 0..dim {
                let z = x_col[c * dim + r];
                xr_row[r * nrhs + c] = z.re;
                xi_row[r * nrhs + c] = z.im;
            }
        }
        let out = PyDict::new(py);
        out.set_item("x_re", PyArray1::from_vec(py, xr_row).reshape([dim, nrhs])?)?;
        out.set_item("x_im", PyArray1::from_vec(py, xi_row).reshape([dim, nrhs])?)?;
        out.set_item("gmres_ir_steps", report.gmres_ir_steps)?;
        out.set_item("rel_backward_error_bal_inf", report.rel_backward_error_inf)?;
        out.set_item("rel_backward_error_inf", unscaled_err)?;
        out.set_item("backend", report.backend.as_str())?;
        out.set_item("precision", report.precision.as_str())?;
        Ok(out)
    }

    pub fn clear(&mut self) {
        self.active_backend = None;
        self.active_a_orig_inf_norm = 0.0;
        self.active_a_bal = None;
        self.active_ruiz = None;
    }

    pub fn release_factor(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_t05_ruiz_equilibration_and_c32_gmres_ir_ill_conditioned() {
        // Construct a multiscale complex-symmetric tridiagonal matrix with diagonal entries
        // spanning 1e-6 .. 1e+6 (condition number > 1e12!) mimicking thin-gap PCB FEM.
        let n = 64usize;
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        let mut scales = Vec::with_capacity(n);
        for i in 0..n {
            let exp = -6.0 + 12.0 * (i as f64) / ((n - 1) as f64);
            scales.push(10.0_f64.powf(exp));
        }
        for j in 0..n {
            if j > 0 {
                let s = (scales[j - 1] * scales[j]).sqrt();
                row_idx.push(j - 1);
                values.push(Complex64::new(-0.35 * s, 0.04 * s));
            }
            row_idx.push(j);
            let diag_sign = if j % 3 == 0 { -1.0 } else { 1.0 }; // Indefinite Helmholtz-like!
            values.push(Complex64::new(2.4 * diag_sign * scales[j], 0.12 * scales[j]));
            col_ptr[j + 1] = row_idx.len();
        }

        let a_orig = CscSymComplex::new(n, col_ptr, row_idx, values).unwrap();
        let mut a_bal = a_orig.clone();
        let ruiz = a_bal.apply_ruiz_equilibration_in_place(8);
        assert!(
            (ruiz.max_row_norm_after - 1.0).abs() < 1e-2,
            "max_row_norm_after={}",
            ruiz.max_row_norm_after
        );
        assert!(
            (ruiz.min_row_norm_after - 1.0).abs() < 1e-2,
            "min_row_norm_after={}",
            ruiz.min_row_norm_after
        );

        // Known RHS b = A * x_true
        let x_true: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.37).cos(), ((i as f64) * 0.53).sin()))
            .collect();
        let mut b = vec![Complex64::new(0.0, 0.0); n];
        a_orig.sym_matvec(&x_true, &mut b);
        let b_bal: Vec<Complex64> = b
            .iter()
            .zip(ruiz.diag.iter())
            .map(|(&bi, &di)| bi * di)
            .collect();

        let mut solver = FaerRuizDirectBackend::new();
        solver
            .factorize(&a_bal, FactorPrecision::Complex32WithFp64GmresIr)
            .unwrap();
        let mut y_bal = vec![Complex64::new(0.0, 0.0); n];
        let rep = solver
            .solve_multi_rhs(&a_bal, &b_bal, &mut y_bal, 1, 1.0e-10, 5)
            .unwrap();
        assert!(
            rep.gmres_ir_steps <= 5,
            "gmres_ir_steps={}",
            rep.gmres_ir_steps
        );
        assert!(
            rep.rel_backward_error_inf < 1.0e-10,
            "rel_backward_error_inf={}",
            rep.rel_backward_error_inf
        );
        let max_sol_err = y_bal
            .iter()
            .zip(ruiz.diag.iter())
            .zip(x_true.iter())
            .map(|((&yi, &di), &xt)| (yi * di - xt).norm())
            .fold(0.0_f64, f64::max);
        assert!(max_sol_err < 1.0e-9, "max_sol_err={max_sol_err}");
    }
}
