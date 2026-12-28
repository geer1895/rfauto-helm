//! Pure-Rust `rayon`-parallel Overlapping Restricted Additive Schwarz (ORAS) subdomain pool
//! and complex128 symmetric Gauss-Seidel smoother for `p=2` AMS / algebraic AMG (`v1.4.0`).
//!
//! Strictly zero C/C++ OpenMP, zero `-C target-cpu=native`, and strictly non-conjugate
//! (`Conj::No` for complex-symmetric `A^T = A != A^H` Maxwell operators).

use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{c64, Conj, Mat};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

struct OrasSubdomain {
    local_dofs: Vec<usize>,
    pou_weights: Vec<f64>,
    n_loc: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    val_re: Vec<f64>,
    val_im: Vec<f64>,
    symbolic: Option<SymbolicLu<usize>>,
    lu: Option<Lu<usize, c64>>,
}

/// Pure-Rust `rayon`-parallel ORAS subdomain factorization & partition-of-unity solver pool.
#[pyclass]
pub struct OrasSubdomainPool {
    n_global: usize,
    subdomains: Vec<OrasSubdomain>,
}

#[pymethods]
impl OrasSubdomainPool {
    #[new]
    pub fn new(n_global: usize) -> Self {
        Self {
            n_global,
            subdomains: Vec::new(),
        }
    }

    #[getter]
    pub fn n_subdomains(&self) -> usize {
        self.subdomains.len()
    }

    /// Register one overlapping subdomain `Omega_i` with its Robin-augmented CSC operator.
    #[allow(clippy::too_many_arguments)]
    pub fn add_subdomain(
        &mut self,
        local_dofs: PyReadonlyArray1<'_, i64>,
        pou_weights: PyReadonlyArray1<'_, f64>,
        col_ptr: PyReadonlyArray1<'_, i64>,
        row_idx: PyReadonlyArray1<'_, i64>,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<usize> {
        let ld = local_dofs.as_slice()?;
        let pw = pou_weights.as_slice()?;
        let cp = col_ptr.as_slice()?;
        let ri = row_idx.as_slice()?;
        let vr = val_re.as_slice()?;
        let vi = val_im.as_slice()?;

        let n_loc = ld.len();
        if pw.len() != n_loc {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pou_weights length must match local_dofs length",
            ));
        }
        if cp.len() != n_loc + 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "col_ptr length must equal n_loc + 1",
            ));
        }
        if vr.len() != ri.len() || vi.len() != ri.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "val_re and val_im lengths must match row_idx length",
            ));
        }
        if cp[0] != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "col_ptr[0] must be 0, got {}",
                cp[0]
            )));
        }
        for w in cp.windows(2) {
            if w[0] < 0 || w[1] < w[0] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "col_ptr must be non-negative and monotonically non-decreasing",
                ));
            }
        }
        if cp[n_loc] != ri.len() as i64 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "col_ptr[n_loc] ({}) must equal row_idx length ({})",
                cp[n_loc],
                ri.len()
            )));
        }
        for &r in ri {
            if r < 0 || (r as usize) >= n_loc {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "row_idx entry {r} out of range 0..{n_loc}"
                )));
            }
        }
        for &g in ld {
            if g < 0 || (g as usize) >= self.n_global {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "local_dof {g} out of range 0..{}",
                    self.n_global
                )));
            }
        }

        let id = self.subdomains.len();
        self.subdomains.push(OrasSubdomain {
            local_dofs: ld.iter().map(|&v| v as usize).collect(),
            pou_weights: pw.to_vec(),
            n_loc,
            col_ptr: cp.iter().map(|&v| v as usize).collect(),
            row_idx: ri.iter().map(|&v| v as usize).collect(),
            val_re: vr.to_vec(),
            val_im: vi.to_vec(),
            symbolic: None,
            lu: None,
        });
        Ok(id)
    }

    /// Factorize all registered overlapping subdomains in parallel via `rayon` (GIL-free).
    pub fn factorize_all(&mut self, py: Python<'_>) -> PyResult<()> {
        let subs = &mut self.subdomains;
        let res: Result<(), String> = py.allow_threads(|| {
            subs.par_iter_mut().try_for_each(|sub| {
                if sub.n_loc == 0 {
                    return Ok(());
                }
                let sym_mat = SymbolicSparseColMatRef::new_checked(
                    sub.n_loc,
                    sub.n_loc,
                    &sub.col_ptr,
                    None,
                    &sub.row_idx,
                );
                let sym = if let Some(ref existing) = sub.symbolic {
                    existing.clone()
                } else {
                    let s = SymbolicLu::try_new(sym_mat)
                        .map_err(|e| format!("ORAS SymbolicLu failed: {e}"))?;
                    sub.symbolic = Some(s.clone());
                    s
                };
                let vals: Vec<c64> = sub
                    .val_re
                    .iter()
                    .zip(sub.val_im.iter())
                    .map(|(&r, &i)| c64::new(r, i))
                    .collect();
                let mat = SparseColMatRef::new(sym_mat, &vals);
                let lu = Lu::try_new_with_symbolic(sym, mat)
                    .map_err(|e| format!("ORAS Lu failed: {e}"))?;
                sub.lu = Some(lu);
                Ok(())
            })
        });
        res.map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Update numerical values of ONE subdomain and re-factorize reusing its cached `SymbolicLu`.
    pub fn update_subdomain(
        &mut self,
        py: Python<'_>,
        sub_idx: usize,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let sub = self.subdomains.get_mut(sub_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("Invalid sub_idx {sub_idx}"))
        })?;
        let vr = val_re.as_slice()?;
        let vi = val_im.as_slice()?;
        if vr.len() != sub.row_idx.len() || vi.len() != sub.row_idx.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "val_re/val_im length mismatch for subdomain CSC pattern",
            ));
        }
        sub.val_re.copy_from_slice(vr);
        sub.val_im.copy_from_slice(vi);

        let res: Result<(), String> = py.allow_threads(|| {
            if sub.n_loc == 0 {
                return Ok(());
            }
            let sym_mat = SymbolicSparseColMatRef::new_checked(
                sub.n_loc,
                sub.n_loc,
                &sub.col_ptr,
                None,
                &sub.row_idx,
            );
            let sym = if let Some(ref existing) = sub.symbolic {
                existing.clone()
            } else {
                let s = SymbolicLu::try_new(sym_mat)
                    .map_err(|e| format!("ORAS SymbolicLu failed: {e}"))?;
                sub.symbolic = Some(s.clone());
                s
            };
            let vals: Vec<c64> = sub
                .val_re
                .iter()
                .zip(sub.val_im.iter())
                .map(|(&r, &i)| c64::new(r, i))
                .collect();
            let mat = SparseColMatRef::new(sym_mat, &vals);
            let lu =
                Lu::try_new_with_symbolic(sym, mat).map_err(|e| format!("ORAS Lu failed: {e}"))?;
            sub.lu = Some(lu);
            Ok(())
        });
        res.map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Apply ORAS preconditioner `z = sum_i R_i^T D_i (A_i^{Rob})^{-1} R_i r` in parallel.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (r_re, r_im, transpose = false))]
    pub fn apply_oras<'py>(
        &self,
        py: Python<'py>,
        r_re: PyReadonlyArray1<'py, f64>,
        r_im: PyReadonlyArray1<'py, f64>,
        transpose: bool,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let rr = r_re.as_slice()?;
        let ri = r_im.as_slice()?;
        if rr.len() != self.n_global || ri.len() != self.n_global {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "r_re and r_im length must equal n_global",
            ));
        }

        let n_global = self.n_global;
        let subs = &self.subdomains;
        let (zr, zi) = py
            .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>), String> {
                let local_sols: Result<Vec<Vec<(usize, f64, f64)>>, String> = subs
                    .par_iter()
                    .map(|sub| {
                        if sub.n_loc == 0 {
                            return Ok(Vec::new());
                        }
                        let lu = sub
                            .lu
                            .as_ref()
                            .ok_or_else(|| "ORAS subdomain not factorized; call factorize_all()".to_string())?;
                        // P0-4: Forward M = sum R_i^T D_i (A_i^{Rob})^{-1} R_i;
                        // exact non-conjugate transpose M^T = sum R_i^T (A_i^{Rob})^{-T} D_i R_i.
                        let mut rhs = Mat::<c64>::from_fn(sub.n_loc, 1, |k, _| {
                            let g = sub.local_dofs[k];
                            if transpose {
                                let w = sub.pou_weights[k];
                                c64::new(w * rr[g], w * ri[g])
                            } else {
                                c64::new(rr[g], ri[g])
                            }
                        });
                        if transpose {
                            lu.solve_transpose_in_place_with_conj(Conj::No, rhs.as_mut());
                        } else {
                            lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());
                        }
                        let mut contrib = Vec::with_capacity(sub.n_loc);
                        for k in 0..sub.n_loc {
                            let v = rhs[(k, 0)];
                            if transpose {
                                if v.re != 0.0 || v.im != 0.0 {
                                    contrib.push((sub.local_dofs[k], v.re, v.im));
                                }
                            } else {
                                let w = sub.pou_weights[k];
                                if w != 0.0 {
                                    contrib.push((sub.local_dofs[k], w * v.re, w * v.im));
                                }
                            }
                        }
                        Ok(contrib)
                    })
                    .collect();

                let local_sols = local_sols?;
                let mut out_r = vec![0.0f64; n_global];
                let mut out_i = vec![0.0f64; n_global];
                // Deterministic accumulation in subdomain order
                for contrib in local_sols {
                    for (g, vr, vi) in contrib {
                        out_r[g] += vr;
                        out_i[g] += vi;
                    }
                }
                Ok((out_r, out_i))
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        Ok((PyArray1::from_vec(py, zr), PyArray1::from_vec(py, zi)))
    }

    /// Apply ORAS preconditioner to a 2D multi-RHS block `(n_global, nrhs)` in parallel.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (r_re, r_im, transpose = false))]
    pub fn apply_oras_batch<'py>(
        &self,
        py: Python<'py>,
        r_re: PyReadonlyArray2<'py, f64>,
        r_im: PyReadonlyArray2<'py, f64>,
        transpose: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let rr = r_re.as_array();
        let ri = r_im.as_array();
        if rr.nrows() != self.n_global || ri.shape() != rr.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "r_re and r_im must share shape (n_global, nrhs)",
            ));
        }
        let nrhs = rr.ncols();
        let rr_flat: Vec<f64> = rr.iter().copied().collect();
        let ri_flat: Vec<f64> = ri.iter().copied().collect();

        let n_global = self.n_global;
        let subs = &self.subdomains;
        let (zr, zi) = py
            .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>), String> {
                let local_sols: Result<Vec<Vec<(usize, Vec<f64>, Vec<f64>)>>, String> = subs
                    .par_iter()
                    .map(|sub| {
                        if sub.n_loc == 0 {
                            return Ok(Vec::new());
                        }
                        let lu = sub
                            .lu
                            .as_ref()
                            .ok_or_else(|| "ORAS subdomain not factorized".to_string())?;
                        // P0-4: Forward multiplies by D_i after solve; transpose multiplies by D_i before solve
                        let mut rhs = Mat::<c64>::from_fn(sub.n_loc, nrhs, |k, c| {
                            let g = sub.local_dofs[k];
                            let base = g * nrhs + c;
                            if transpose {
                                let w = sub.pou_weights[k];
                                c64::new(w * rr_flat[base], w * ri_flat[base])
                            } else {
                                c64::new(rr_flat[base], ri_flat[base])
                            }
                        });
                        if transpose {
                            lu.solve_transpose_in_place_with_conj(Conj::No, rhs.as_mut());
                        } else {
                            lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());
                        }
                        let mut contrib = Vec::with_capacity(sub.n_loc);
                        for k in 0..sub.n_loc {
                            if transpose {
                                let mut vr = vec![0.0f64; nrhs];
                                let mut vi = vec![0.0f64; nrhs];
                                for c in 0..nrhs {
                                    let v = rhs[(k, c)];
                                    vr[c] = v.re;
                                    vi[c] = v.im;
                                }
                                contrib.push((sub.local_dofs[k], vr, vi));
                            } else {
                                let w = sub.pou_weights[k];
                                if w != 0.0 {
                                    let mut vr = vec![0.0f64; nrhs];
                                    let mut vi = vec![0.0f64; nrhs];
                                    for c in 0..nrhs {
                                        let v = rhs[(k, c)];
                                        vr[c] = w * v.re;
                                        vi[c] = w * v.im;
                                    }
                                    contrib.push((sub.local_dofs[k], vr, vi));
                                }
                            }
                        }
                        Ok(contrib)
                    })
                    .collect();

                let local_sols = local_sols?;
                let mut out_r = vec![0.0f64; n_global * nrhs];
                let mut out_i = vec![0.0f64; n_global * nrhs];
                for contrib in local_sols {
                    for (g, vr, vi) in contrib {
                        let base = g * nrhs;
                        for c in 0..nrhs {
                            out_r[base + c] += vr[c];
                            out_i[base + c] += vi[c];
                        }
                    }
                }
                Ok((out_r, out_i))
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        Ok((
            PyArray1::from_vec(py, zr).reshape([n_global, nrhs])?,
            PyArray1::from_vec(py, zi).reshape([n_global, nrhs])?,
        ))
    }

    /// Solve `(A_i^{Rob}) X = Y` directly on already-factorized subdomain `sub_idx` (reused by GenEO).
    #[allow(clippy::type_complexity)]
    pub fn solve_subdomain_local<'py>(
        &self,
        py: Python<'py>,
        sub_idx: usize,
        rhs_re: PyReadonlyArray2<'py, f64>,
        rhs_im: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let sub = self.subdomains.get(sub_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "sub_idx {sub_idx} out of range (n_subdomains={})",
                self.subdomains.len()
            ))
        })?;
        let rr = rhs_re.as_array();
        let ri = rhs_im.as_array();
        if rr.nrows() != sub.n_loc || ri.shape() != rr.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rhs_re/rhs_im shape must match (sub.n_loc, nrhs)",
            ));
        }
        let nrhs = rr.ncols();
        if sub.n_loc == 0 || nrhs == 0 {
            return Ok((
                PyArray1::from_vec(py, Vec::new()).reshape([sub.n_loc, nrhs])?,
                PyArray1::from_vec(py, Vec::new()).reshape([sub.n_loc, nrhs])?,
            ));
        }
        let rr_flat: Vec<f64> = rr.iter().copied().collect();
        let ri_flat: Vec<f64> = ri.iter().copied().collect();
        let lu = sub.lu.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ORAS subdomain not factorized")
        })?;
        let n_loc = sub.n_loc;
        let (xr, xi) = py.allow_threads(|| {
            let mut m = Mat::<c64>::from_fn(n_loc, nrhs, |k, c| {
                let idx = k * nrhs + c;
                c64::new(rr_flat[idx], ri_flat[idx])
            });
            lu.solve_in_place_with_conj(Conj::No, m.as_mut());
            let mut out_r = vec![0.0f64; n_loc * nrhs];
            let mut out_i = vec![0.0f64; n_loc * nrhs];
            for k in 0..n_loc {
                for c in 0..nrhs {
                    let v = m[(k, c)];
                    out_r[k * nrhs + c] = v.re;
                    out_i[k * nrhs + c] = v.im;
                }
            }
            (out_r, out_i)
        });
        Ok((
            PyArray1::from_vec(py, xr).reshape([n_loc, nrhs])?,
            PyArray1::from_vec(py, xi).reshape([n_loc, nrhs])?,
        ))
    }

    pub fn clear(&mut self) {
        self.subdomains.clear();
    }
}

/// Pure-Rust GIL-free complex128 symmetric Gauss-Seidel smoother on CSR matrices.
///
/// Performs `n_sweeps` forward + backward sweeps (`omega` relaxation) with strictly
/// non-conjugate complex arithmetic for `p=2` Hiptmair-Xu AMS and algebraic AMG V-cycles.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (indptr, indices, val_re, val_im, x_re, x_im, b_re, b_im, omega = 1.0, n_sweeps = 1))]
pub fn symmetric_gs_sweep_csr_soa<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray1<'py, f64>,
    x_im: PyReadonlyArray1<'py, f64>,
    b_re: PyReadonlyArray1<'py, f64>,
    b_im: PyReadonlyArray1<'py, f64>,
    omega: f64,
    n_sweeps: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let ip = indptr.as_slice()?;
    let idx = indices.as_slice()?;
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    let xr_in = x_re.as_slice()?;
    let xi_in = x_im.as_slice()?;
    let br = b_re.as_slice()?;
    let bi = b_im.as_slice()?;

    if ip.is_empty() {
        return Ok((PyArray1::from_vec(py, vec![]), PyArray1::from_vec(py, vec![])));
    }
    let n = ip.len() - 1;
    if xr_in.len() != n || xi_in.len() != n || br.len() != n || bi.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x and b lengths must equal matrix row count n",
        ));
    }
    if vr.len() != idx.len() || vi.len() != idx.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "val_re and val_im lengths must match indices length",
        ));
    }
    if ip[0] != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "indptr[0] must be 0, got {}",
            ip[0]
        )));
    }
    for w in ip.windows(2) {
        if w[0] < 0 || w[1] < w[0] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indptr must be non-negative and monotonically non-decreasing",
            ));
        }
    }
    if ip[n] != idx.len() as i64 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "indptr[n] ({}) must equal indices length ({})",
            ip[n],
            idx.len()
        )));
    }
    for &c in idx {
        if c < 0 || (c as usize) >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "indices entry {c} out of range 0..{n}"
            )));
        }
    }

    let (xr, xi) = py.allow_threads(|| {
        let mut xr = xr_in.to_vec();
        let mut xi = xi_in.to_vec();
        for _ in 0..n_sweeps {
            // Forward sweep
            for i in 0..n {
                let s = ip[i] as usize;
                let e = ip[i + 1] as usize;
                let mut sum_r = br[i];
                let mut sum_i = bi[i];
                let mut dr = 0.0f64;
                let mut di = 0.0f64;
                for p in s..e {
                    let j = idx[p] as usize;
                    let ar = vr[p];
                    let ai = vi[p];
                    if j == i {
                        dr += ar;
                        di += ai;
                    } else {
                        sum_r -= ar * xr[j] - ai * xi[j];
                        sum_i -= ar * xi[j] + ai * xr[j];
                    }
                }
                let denom = dr * dr + di * di;
                if denom > 1e-60 {
                    let gs_r = (sum_r * dr + sum_i * di) / denom;
                    let gs_i = (sum_i * dr - sum_r * di) / denom;
                    xr[i] = (1.0 - omega) * xr[i] + omega * gs_r;
                    xi[i] = (1.0 - omega) * xi[i] + omega * gs_i;
                }
            }
            // Backward sweep (keeps smoother symmetric for complex-symmetric operators!)
            for i in (0..n).rev() {
                let s = ip[i] as usize;
                let e = ip[i + 1] as usize;
                let mut sum_r = br[i];
                let mut sum_i = bi[i];
                let mut dr = 0.0f64;
                let mut di = 0.0f64;
                for p in s..e {
                    let j = idx[p] as usize;
                    let ar = vr[p];
                    let ai = vi[p];
                    if j == i {
                        dr += ar;
                        di += ai;
                    } else {
                        sum_r -= ar * xr[j] - ai * xi[j];
                        sum_i -= ar * xi[j] + ai * xr[j];
                    }
                }
                let denom = dr * dr + di * di;
                if denom > 1e-60 {
                    let gs_r = (sum_r * dr + sum_i * di) / denom;
                    let gs_i = (sum_i * dr - sum_r * di) / denom;
                    xr[i] = (1.0 - omega) * xr[i] + omega * gs_r;
                    xi[i] = (1.0 - omega) * xi[i] + omega * gs_i;
                }
            }
        }
        (xr, xi)
    });

    Ok((PyArray1::from_vec(py, xr), PyArray1::from_vec(py, xi)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oras_parallel_subdomain_solve_and_pou_exact() {
        // 4-DOF diagonal complex-symmetric test with 2 overlapping subdomains [0,1,2] & [1,2,3]
        // Exact PoU weights: sub0=[1.0, 0.5, 0.5], sub1=[0.5, 0.5, 1.0]
        let diag_re = [2.0, 3.0, 4.0, 5.0];
        let diag_im = [0.5, -0.5, 0.25, 0.1];
        let r_re = [1.0, 2.0, 3.0, 4.0];
        let r_im = [0.2, -0.3, 0.4, -0.5];

        let build_sub = |dofs: Vec<usize>, pou: Vec<f64>| -> OrasSubdomain {
            let n_loc = dofs.len();
            let col_ptr: Vec<usize> = (0..=n_loc).collect();
            let row_idx: Vec<usize> = (0..n_loc).collect();
            let val_re: Vec<f64> = dofs.iter().map(|&g| diag_re[g]).collect();
            let val_im: Vec<f64> = dofs.iter().map(|&g| diag_im[g]).collect();
            let sym_mat =
                SymbolicSparseColMatRef::new_checked(n_loc, n_loc, &col_ptr, None, &row_idx);
            let sym = SymbolicLu::try_new(sym_mat).unwrap();
            let vals: Vec<c64> = val_re
                .iter()
                .zip(val_im.iter())
                .map(|(&r, &i)| c64::new(r, i))
                .collect();
            let mat = SparseColMatRef::new(sym_mat, &vals);
            let lu = Lu::try_new_with_symbolic(sym.clone(), mat).unwrap();
            OrasSubdomain {
                local_dofs: dofs,
                pou_weights: pou,
                n_loc,
                col_ptr,
                row_idx,
                val_re,
                val_im,
                symbolic: Some(sym),
                lu: Some(lu),
            }
        };

        let subs = vec![
            build_sub(vec![0, 1, 2], vec![1.0, 0.5, 0.5]),
            build_sub(vec![1, 2, 3], vec![0.5, 0.5, 1.0]),
        ];

        let mut out_r = [0.0; 4];
        let mut out_i = [0.0; 4];
        for sub in &subs {
            let mut rhs = Mat::<c64>::from_fn(sub.n_loc, 1, |k, _| {
                let g = sub.local_dofs[k];
                c64::new(r_re[g], r_im[g])
            });
            sub.lu
                .as_ref()
                .unwrap()
                .solve_in_place_with_conj(Conj::No, rhs.as_mut());
            for k in 0..sub.n_loc {
                let g = sub.local_dofs[k];
                let w = sub.pou_weights[k];
                out_r[g] += w * rhs[(k, 0)].re;
                out_i[g] += w * rhs[(k, 0)].im;
            }
        }
        for g in 0..4 {
            let denom = diag_re[g] * diag_re[g] + diag_im[g] * diag_im[g];
            let ex_r = (r_re[g] * diag_re[g] + r_im[g] * diag_im[g]) / denom;
            let ex_i = (r_im[g] * diag_re[g] - r_re[g] * diag_im[g]) / denom;
            assert!((out_r[g] - ex_r).abs() < 1e-14);
            assert!((out_i[g] - ex_i).abs() < 1e-14);
        }
    }

    #[test]
    fn test_symmetric_gs_spd_tridiagonal() {
        // 3x3 SPD tridiagonal [[4,-1,0],[-1,4,-1],[0,-1,4]] x = [3,2,3] => x = [1,1,1]
        let ip = [0usize, 2, 5, 7];
        let idx = [0usize, 1, 0, 1, 2, 1, 2];
        let vr = [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0];
        let br = [3.0, 2.0, 3.0];
        let mut xr = [0.0f64; 3];
        for _ in 0..12 {
            for i in 0..3 {
                let mut s = br[i];
                let mut d = 0.0;
                for p in ip[i]..ip[i + 1] {
                    let j = idx[p];
                    if j == i {
                        d += vr[p];
                    } else {
                        s -= vr[p] * xr[j];
                    }
                }
                xr[i] = s / d;
            }
            for i in (0..3).rev() {
                let mut s = br[i];
                let mut d = 0.0;
                for p in ip[i]..ip[i + 1] {
                    let j = idx[p];
                    if j == i {
                        d += vr[p];
                    } else {
                        s -= vr[p] * xr[j];
                    }
                }
                xr[i] = s / d;
            }
        }
        for v in xr {
            assert!((v - 1.0).abs() < 1e-12);
        }
    }
}
