//! Clean-room format-agnostic sparse tensor/matrix IR (TACO-inspired, Apache-2.0).
//!
//! Supports three lossless complex128 split-SoA sparse matrix formats:
//! - `CSR`: standard Compressed Sparse Row
//! - `BCSR(block_r, block_c)`: Block Compressed Sparse Row for coupled vector/multi-port blocks
//! - `SELL-C-sigma`: Sliced ELLPACK with local window-`sigma` row-length sorting and slice height `C`
//!   (Kreutzer et al. 2014), keeping fill-in padding minimal on irregular `p=2`/`p=3` FEM matrices.
//!
//! All parallel kernels use pure-Rust `rayon` (zero C/C++ OpenMP) and strictly honor Iron Rule 1:
//! bilinear contractions compute non-conjugate `u^T A v` / `U^T A V` (ZERO complex conjugation!).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Supported sparse storage formats inside the clean-room Sparse Tensor IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SparseFormat {
    Csr,
    Bcsr { block_r: usize, block_c: usize },
    SellCSigma { slice_c: usize, sigma: usize },
}

impl SparseFormat {
    pub fn name(&self) -> &'static str {
        match self {
            SparseFormat::Csr => "csr",
            SparseFormat::Bcsr { .. } => "bcsr",
            SparseFormat::SellCSigma { .. } => "sell_c_sigma",
        }
    }
}

/// Canonical split-SoA complex128 CSR representation.
#[derive(Clone, Debug)]
pub struct CsrSoA {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<i64>,
    pub indices: Vec<i64>,
    pub val_re: Vec<f64>,
    pub val_im: Vec<f64>,
}

/// Block Compressed Sparse Row (BCSR) split-SoA representation.
#[derive(Clone, Debug)]
pub struct BcsrSoA {
    pub nrows: usize,
    pub ncols: usize,
    pub block_r: usize,
    pub block_c: usize,
    pub nb_rows: usize,
    pub nb_cols: usize,
    pub block_indptr: Vec<usize>,
    pub block_indices: Vec<usize>,
    /// Row-major `block_r * block_c` values per non-zero block.
    pub val_re: Vec<f64>,
    pub val_im: Vec<f64>,
}

/// Sliced ELLPACK `SELL-C-sigma` split-SoA representation.
#[derive(Clone, Debug)]
pub struct SellCSigmaSoA {
    pub nrows: usize,
    pub ncols: usize,
    pub slice_c: usize,
    pub sigma: usize,
    /// `row_perm[sorted_pos] = original_row`
    pub row_perm: Vec<usize>,
    /// `inv_perm[original_row] = sorted_pos`
    pub inv_perm: Vec<usize>,
    pub slice_widths: Vec<usize>,
    pub slice_ptr: Vec<usize>,
    /// Column-major within each slice: `offset = slice_ptr[s] + k * slice_c + lane`.
    pub col_idx: Vec<i64>,
    pub val_re: Vec<f64>,
    pub val_im: Vec<f64>,
    pub orig_nnz: usize,
}

/// Deterministic format-selection metrics & recommendation.
#[derive(Clone, Debug)]
pub struct FormatSelectionStats {
    pub chosen_format: SparseFormat,
    pub nrows: usize,
    pub ncols: usize,
    pub nnz: usize,
    pub mean_nnz_per_row: f64,
    pub row_nnz_cv: f64,
    pub max_nnz_per_row: usize,
    pub bcsr_block_r: usize,
    pub bcsr_block_c: usize,
    pub bcsr_fill_density: f64,
    pub sell_slice_c: usize,
    pub sell_sigma: usize,
    pub sell_padding_ratio: f64,
    pub reason: String,
}

/// Validate CSR arrays and construct a normalized `CsrSoA`.
pub fn validate_csr(
    nrows: usize,
    ncols: usize,
    indptr: Vec<i64>,
    indices: Vec<i64>,
    val_re: Vec<f64>,
    val_im: Vec<f64>,
) -> Result<CsrSoA, String> {
    if indptr.len() != nrows + 1 {
        return Err(format!(
            "CSR indptr length {} != nrows + 1 ({})",
            indptr.len(),
            nrows + 1
        ));
    }
    let nnz = indices.len();
    if val_re.len() != nnz || val_im.len() != nnz {
        return Err(format!(
            "CSR value lengths ({}, {}) != indices length {}",
            val_re.len(),
            val_im.len(),
            nnz
        ));
    }
    if indptr[0] != 0 || indptr[nrows] as usize != nnz {
        return Err(format!(
            "CSR indptr endpoints [{}, {}] invalid for nnz={}",
            indptr[0], indptr[nrows], nnz
        ));
    }
    for r in 0..nrows {
        if indptr[r] > indptr[r + 1] {
            return Err(format!("CSR indptr non-monotonic at row {r}"));
        }
    }
    for &c in &indices {
        if c < 0 || (c as usize) >= ncols {
            return Err(format!("CSR column index {c} out of range 0..{ncols}"));
        }
    }
    Ok(CsrSoA {
        nrows,
        ncols,
        indptr,
        indices,
        val_re,
        val_im,
    })
}

/// Compute `SELL-C-sigma` row permutation and slice widths without copying matrix values.
fn build_sell_layout(
    nrows: usize,
    indptr: &[i64],
    slice_c: usize,
    sigma: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let c = slice_c.max(1);
    let sig = if sigma == 0 {
        c
    } else {
        sigma.div_ceil(c) * c
    };
    let mut row_perm: Vec<usize> = (0..nrows).collect();
    if sig > 1 && nrows > 1 {
        for chunk in row_perm.chunks_mut(sig) {
            chunk.sort_by(|&a, &b| {
                let na = (indptr[a + 1] - indptr[a]) as usize;
                let nb = (indptr[b + 1] - indptr[b]) as usize;
                nb.cmp(&na).then_with(|| a.cmp(&b))
            });
        }
    }
    let mut inv_perm = vec![0usize; nrows];
    for (sorted_pos, &orig_row) in row_perm.iter().enumerate() {
        inv_perm[orig_row] = sorted_pos;
    }
    let n_slices = nrows.div_ceil(c);
    let mut slice_widths = Vec::with_capacity(n_slices);
    let mut slice_ptr = Vec::with_capacity(n_slices + 1);
    slice_ptr.push(0usize);
    let mut total = 0usize;
    for s in 0..n_slices {
        let start = s * c;
        let end = ((s + 1) * c).min(nrows);
        let mut w = 0usize;
        for &orig_r in &row_perm[start..end] {
            let nr = (indptr[orig_r + 1] - indptr[orig_r]) as usize;
            if nr > w {
                w = nr;
            }
        }
        slice_widths.push(w);
        total += w * c;
        slice_ptr.push(total);
    }
    (row_perm, inv_perm, slice_widths, slice_ptr)
}

/// Estimate BCSR fill density `nnz / (n_blocks * br * bc)` for a CSR pattern.
fn estimate_bcsr_density(
    nrows: usize,
    indptr: &[i64],
    indices: &[i64],
    block_r: usize,
    block_c: usize,
) -> f64 {
    let nnz = indices.len();
    if nnz == 0 || nrows == 0 || block_r == 0 || block_c == 0 {
        return 0.0;
    }
    let nb_rows = nrows.div_ceil(block_r);
    let mut n_blocks = 0usize;
    let mut seen_cols: Vec<usize> = Vec::new();
    for br in 0..nb_rows {
        seen_cols.clear();
        let r0 = br * block_r;
        let r1 = (r0 + block_r).min(nrows);
        for r in r0..r1 {
            let s = indptr[r] as usize;
            let e = indptr[r + 1] as usize;
            for &col in &indices[s..e] {
                seen_cols.push((col as usize) / block_c);
            }
        }
        seen_cols.sort_unstable();
        seen_cols.dedup();
        n_blocks += seen_cols.len();
    }
    if n_blocks == 0 {
        return 0.0;
    }
    (nnz as f64) / ((n_blocks * block_r * block_c) as f64)
}

/// Deterministic TACO-style format auto-selector analyzing sparsity structure and RHS count.
#[allow(clippy::too_many_arguments)]
pub fn choose_optimal_format(
    nrows: usize,
    ncols: usize,
    indptr: &[i64],
    indices: &[i64],
    n_rhs: usize,
    block_r: usize,
    block_c: usize,
    slice_c: usize,
    sigma: usize,
) -> FormatSelectionStats {
    let nnz = indices.len();
    let br = block_r.max(1);
    let bc = block_c.max(1);
    let sc = slice_c.max(1);
    let sig = if sigma == 0 {
        (sc * 8).max(sc)
    } else {
        sigma.div_ceil(sc) * sc
    };

    if nrows == 0 || nnz == 0 {
        return FormatSelectionStats {
            chosen_format: SparseFormat::Csr,
            nrows,
            ncols,
            nnz,
            mean_nnz_per_row: 0.0,
            row_nnz_cv: 0.0,
            max_nnz_per_row: 0,
            bcsr_block_r: br,
            bcsr_block_c: bc,
            bcsr_fill_density: 0.0,
            sell_slice_c: sc,
            sell_sigma: sig,
            sell_padding_ratio: 0.0,
            reason: "empty_matrix_csr".to_string(),
        };
    }

    let mut max_row = 0usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for r in 0..nrows {
        let len = (indptr[r + 1] - indptr[r]) as usize;
        if len > max_row {
            max_row = len;
        }
        let lf = len as f64;
        sum += lf;
        sum_sq += lf * lf;
    }
    let mean = sum / (nrows as f64);
    let var = (sum_sq / (nrows as f64) - mean * mean).max(0.0);
    let cv = if mean > 1e-12 { var.sqrt() / mean } else { 0.0 };

    let bcsr_density = if br >= 2 && bc >= 2 {
        estimate_bcsr_density(nrows, indptr, indices, br, bc)
    } else {
        0.0
    };

    let (_, _, _, slice_ptr) = build_sell_layout(nrows, indptr, sc, sig);
    let stored_sell = *slice_ptr.last().unwrap_or(&0);
    let sell_padding_ratio = if stored_sell > nnz {
        ((stored_sell - nnz) as f64) / (nnz as f64)
    } else {
        0.0
    };

    let (chosen, reason) = if nrows < 16 {
        (SparseFormat::Csr, "small_matrix_csr".to_string())
    } else if br >= 2 && bc >= 2 && bcsr_density >= 0.75 && cv <= 0.15 {
        (
            SparseFormat::Bcsr {
                block_r: br,
                block_c: bc,
            },
            format!("high_block_density({bcsr_density:.3}>=0.75,cv={cv:.2})_bcsr_{br}x{bc}"),
        )
    } else if mean >= 6.0 && (n_rhs >= 2 || cv >= 0.15 || nrows >= 64) && sell_padding_ratio <= 0.35
    {
        (
            SparseFormat::SellCSigma {
                slice_c: sc,
                sigma: sig,
            },
            format!(
                "simd_sliced_ellpack(mean={mean:.1},cv={cv:.2},pad={sell_padding_ratio:.3})_sell_{sc}_{sig}"
            ),
        )
    } else {
        (
            SparseFormat::Csr,
            format!("general_sparse_csr(mean={mean:.1},cv={cv:.2},pad={sell_padding_ratio:.3})"),
        )
    };

    FormatSelectionStats {
        chosen_format: chosen,
        nrows,
        ncols,
        nnz,
        mean_nnz_per_row: mean,
        row_nnz_cv: cv,
        max_nnz_per_row: max_row,
        bcsr_block_r: br,
        bcsr_block_c: bc,
        bcsr_fill_density: bcsr_density,
        sell_slice_c: sc,
        sell_sigma: sig,
        sell_padding_ratio,
        reason,
    }
}

impl CsrSoA {
    /// Convert CSR to BCSR(`block_r`, `block_c`) losslessly (summing duplicate entries if any).
    pub fn to_bcsr(&self, block_r: usize, block_c: usize) -> Result<BcsrSoA, String> {
        if block_r == 0 || block_c == 0 {
            return Err("BCSR block dimensions must be >= 1".to_string());
        }
        let nb_rows = self.nrows.div_ceil(block_r);
        let nb_cols = self.ncols.div_ceil(block_c);
        let bsize = block_r * block_c;

        let mut block_indptr = Vec::with_capacity(nb_rows + 1);
        block_indptr.push(0usize);
        let mut block_indices: Vec<usize> = Vec::new();
        let mut val_re: Vec<f64> = Vec::new();
        let mut val_im: Vec<f64> = Vec::new();

        for br in 0..nb_rows {
            let mut row_blocks: BTreeMap<usize, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
            let r0 = br * block_r;
            let r1 = (r0 + block_r).min(self.nrows);
            for r in r0..r1 {
                let lr = r - r0;
                let s = self.indptr[r] as usize;
                let e = self.indptr[r + 1] as usize;
                for idx in s..e {
                    let c = self.indices[idx] as usize;
                    let bc = c / block_c;
                    let lc = c % block_c;
                    let entry = row_blocks
                        .entry(bc)
                        .or_insert_with(|| (vec![0.0; bsize], vec![0.0; bsize]));
                    let off = lr * block_c + lc;
                    entry.0[off] += self.val_re[idx];
                    entry.1[off] += self.val_im[idx];
                }
            }
            for (bc, (bre, bim)) in row_blocks {
                block_indices.push(bc);
                val_re.extend_from_slice(&bre);
                val_im.extend_from_slice(&bim);
            }
            block_indptr.push(block_indices.len());
        }

        Ok(BcsrSoA {
            nrows: self.nrows,
            ncols: self.ncols,
            block_r,
            block_c,
            nb_rows,
            nb_cols,
            block_indptr,
            block_indices,
            val_re,
            val_im,
        })
    }

    /// Convert CSR to `SELL-C-sigma` losslessly.
    pub fn to_sell_c_sigma(&self, slice_c: usize, sigma: usize) -> Result<SellCSigmaSoA, String> {
        if slice_c == 0 {
            return Err("SELL-C-sigma slice_c must be >= 1".to_string());
        }
        let eff_sigma = if sigma == 0 {
            slice_c * 8
        } else {
            sigma.div_ceil(slice_c) * slice_c
        };
        let (row_perm, inv_perm, slice_widths, slice_ptr) =
            build_sell_layout(self.nrows, &self.indptr, slice_c, eff_sigma);
        let total = *slice_ptr.last().unwrap_or(&0);
        let mut col_idx = vec![0i64; total];
        let mut val_re = vec![0.0f64; total];
        let mut val_im = vec![0.0f64; total];

        let n_slices = slice_widths.len();
        for (s, &base) in slice_ptr.iter().enumerate().take(n_slices) {
            let r_start = s * slice_c;
            let r_end = ((s + 1) * slice_c).min(self.nrows);
            for (lane, &orig_row) in row_perm[r_start..r_end].iter().enumerate() {
                let p0 = self.indptr[orig_row] as usize;
                let p1 = self.indptr[orig_row + 1] as usize;
                for (k, p) in (p0..p1).enumerate() {
                    let off = base + k * slice_c + lane;
                    col_idx[off] = self.indices[p];
                    val_re[off] = self.val_re[p];
                    val_im[off] = self.val_im[p];
                }
            }
        }

        Ok(SellCSigmaSoA {
            nrows: self.nrows,
            ncols: self.ncols,
            slice_c,
            sigma: eff_sigma,
            row_perm,
            inv_perm,
            slice_widths,
            slice_ptr,
            col_idx,
            val_re,
            val_im,
            orig_nnz: self.indices.len(),
        })
    }

    /// Parallel split-SoA SpMV `y = A x` via `rayon`.
    pub fn spmv(&self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols || x_im.len() != self.ncols {
            return Err(format!(
                "SpMV vector length ({}, {}) != ncols {}",
                x_re.len(),
                x_im.len(),
                self.ncols
            ));
        }
        let mut y_re = vec![0.0f64; self.nrows];
        let mut y_im = vec![0.0f64; self.nrows];
        y_re.par_iter_mut()
            .zip(y_im.par_iter_mut())
            .enumerate()
            .for_each(|(r, (yr, yi))| {
                let s = self.indptr[r] as usize;
                let e = self.indptr[r + 1] as usize;
                let mut acc_r = 0.0f64;
                let mut acc_i = 0.0f64;
                for idx in s..e {
                    let c = self.indices[idx] as usize;
                    let ar = self.val_re[idx];
                    let ai = self.val_im[idx];
                    let xr = x_re[c];
                    let xi = x_im[c];
                    acc_r += ar * xr - ai * xi;
                    acc_i += ar * xi + ai * xr;
                }
                *yr = acc_r;
                *yi = acc_i;
            });
        Ok((y_re, y_im))
    }

    /// Parallel split-SoA SpMM `Y = A X` (`X` row-major `(ncols, nrhs)`).
    pub fn spmm(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        nrhs: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols * nrhs || x_im.len() != self.ncols * nrhs {
            return Err("SpMM input shape mismatch".to_string());
        }
        let mut y_re = vec![0.0f64; self.nrows * nrhs];
        let mut y_im = vec![0.0f64; self.nrows * nrhs];
        if nrhs == 0 {
            return Ok((y_re, y_im));
        }
        y_re.par_chunks_mut(nrhs)
            .zip(y_im.par_chunks_mut(nrhs))
            .enumerate()
            .for_each(|(r, (yr_row, yi_row))| {
                let s = self.indptr[r] as usize;
                let e = self.indptr[r + 1] as usize;
                for idx in s..e {
                    let c = self.indices[idx] as usize;
                    let ar = self.val_re[idx];
                    let ai = self.val_im[idx];
                    let x_base = c * nrhs;
                    for k in 0..nrhs {
                        let xr = x_re[x_base + k];
                        let xi = x_im[x_base + k];
                        yr_row[k] += ar * xr - ai * xi;
                        yi_row[k] += ar * xi + ai * xr;
                    }
                }
            });
        Ok((y_re, y_im))
    }
}

impl BcsrSoA {
    /// Losslessly convert BCSR back to sorted canonical CSR (omitting exact 0+0j padding entries).
    pub fn to_csr(&self) -> CsrSoA {
        let bsize = self.block_r * self.block_c;
        let mut indptr = Vec::with_capacity(self.nrows + 1);
        indptr.push(0i64);
        let mut indices: Vec<i64> = Vec::new();
        let mut val_re: Vec<f64> = Vec::new();
        let mut val_im: Vec<f64> = Vec::new();

        for br in 0..self.nb_rows {
            let b_start = self.block_indptr[br];
            let b_end = self.block_indptr[br + 1];
            let r0 = br * self.block_r;
            let r1 = (r0 + self.block_r).min(self.nrows);
            for r in r0..r1 {
                let lr = r - r0;
                for b_idx in b_start..b_end {
                    let bc = self.block_indices[b_idx];
                    let c0 = bc * self.block_c;
                    let c1 = (c0 + self.block_c).min(self.ncols);
                    let base = b_idx * bsize + lr * self.block_c;
                    for c in c0..c1 {
                        let lc = c - c0;
                        let vr = self.val_re[base + lc];
                        let vi = self.val_im[base + lc];
                        if vr != 0.0 || vi != 0.0 {
                            indices.push(c as i64);
                            val_re.push(vr);
                            val_im.push(vi);
                        }
                    }
                }
                indptr.push(indices.len() as i64);
            }
        }
        CsrSoA {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            val_re,
            val_im,
        }
    }

    /// Parallel split-SoA BCSR SpMV `y = A x`.
    pub fn spmv(&self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols || x_im.len() != self.ncols {
            return Err("BCSR SpMV vector length mismatch".to_string());
        }
        let br_sz = self.block_r;
        let bc_sz = self.block_c;
        let bsize = br_sz * bc_sz;
        let mut y_re = vec![0.0f64; self.nrows];
        let mut y_im = vec![0.0f64; self.nrows];

        y_re.par_chunks_mut(br_sz)
            .zip(y_im.par_chunks_mut(br_sz))
            .enumerate()
            .for_each(|(br, (yr_blk, yi_blk))| {
                let rows_here = yr_blk.len();
                let b_start = self.block_indptr[br];
                let b_end = self.block_indptr[br + 1];
                for b_idx in b_start..b_end {
                    let bc = self.block_indices[b_idx];
                    let c0 = bc * bc_sz;
                    let cols_here = (self.ncols - c0).min(bc_sz);
                    let base = b_idx * bsize;
                    for lr in 0..rows_here {
                        let row_off = base + lr * bc_sz;
                        let mut ar_acc = 0.0f64;
                        let mut ai_acc = 0.0f64;
                        for lc in 0..cols_here {
                            let ar = self.val_re[row_off + lc];
                            let ai = self.val_im[row_off + lc];
                            let xr = x_re[c0 + lc];
                            let xi = x_im[c0 + lc];
                            ar_acc += ar * xr - ai * xi;
                            ai_acc += ar * xi + ai * xr;
                        }
                        yr_blk[lr] += ar_acc;
                        yi_blk[lr] += ai_acc;
                    }
                }
            });
        Ok((y_re, y_im))
    }

    /// Parallel split-SoA BCSR SpMM `Y = A X` (`X` row-major `(ncols, nrhs)`).
    pub fn spmm(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        nrhs: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols * nrhs || x_im.len() != self.ncols * nrhs {
            return Err("BCSR SpMM input shape mismatch".to_string());
        }
        let br_sz = self.block_r;
        let bc_sz = self.block_c;
        let bsize = br_sz * bc_sz;
        let mut y_re = vec![0.0f64; self.nrows * nrhs];
        let mut y_im = vec![0.0f64; self.nrows * nrhs];
        if nrhs == 0 {
            return Ok((y_re, y_im));
        }

        y_re.par_chunks_mut(br_sz * nrhs)
            .zip(y_im.par_chunks_mut(br_sz * nrhs))
            .enumerate()
            .for_each(|(br, (yr_blk, yi_blk))| {
                let rows_here = yr_blk.len() / nrhs;
                let b_start = self.block_indptr[br];
                let b_end = self.block_indptr[br + 1];
                for b_idx in b_start..b_end {
                    let bc = self.block_indices[b_idx];
                    let c0 = bc * bc_sz;
                    let cols_here = (self.ncols - c0).min(bc_sz);
                    let base = b_idx * bsize;
                    for lr in 0..rows_here {
                        let row_off = base + lr * bc_sz;
                        let y_row_off = lr * nrhs;
                        for lc in 0..cols_here {
                            let ar = self.val_re[row_off + lc];
                            let ai = self.val_im[row_off + lc];
                            let x_row_off = (c0 + lc) * nrhs;
                            for k in 0..nrhs {
                                let xr = x_re[x_row_off + k];
                                let xi = x_im[x_row_off + k];
                                yr_blk[y_row_off + k] += ar * xr - ai * xi;
                                yi_blk[y_row_off + k] += ar * xi + ai * xr;
                            }
                        }
                    }
                }
            });
        Ok((y_re, y_im))
    }
}

impl SellCSigmaSoA {
    /// Losslessly convert `SELL-C-sigma` back to original-row-ordered CSR (dropping zero padding).
    pub fn to_csr(&self) -> CsrSoA {
        let mut indptr = Vec::with_capacity(self.nrows + 1);
        indptr.push(0i64);
        let mut indices: Vec<i64> = Vec::with_capacity(self.orig_nnz);
        let mut val_re: Vec<f64> = Vec::with_capacity(self.orig_nnz);
        let mut val_im: Vec<f64> = Vec::with_capacity(self.orig_nnz);

        let c = self.slice_c;
        for orig_row in 0..self.nrows {
            let sorted_pos = self.inv_perm[orig_row];
            let s = sorted_pos / c;
            let lane = sorted_pos % c;
            let w = self.slice_widths[s];
            let base = self.slice_ptr[s];
            for k in 0..w {
                let off = base + k * c + lane;
                let vr = self.val_re[off];
                let vi = self.val_im[off];
                if vr != 0.0 || vi != 0.0 {
                    indices.push(self.col_idx[off]);
                    val_re.push(vr);
                    val_im.push(vi);
                }
            }
            indptr.push(indices.len() as i64);
        }

        CsrSoA {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            val_re,
            val_im,
        }
    }

    /// Parallel split-SoA `SELL-C-sigma` SpMV `y = A x` (contiguous stride-1 SIMD lanes per slice).
    pub fn spmv(&self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols || x_im.len() != self.ncols {
            return Err("SELL-C-sigma SpMV vector length mismatch".to_string());
        }
        let c = self.slice_c;
        let n_slices = self.slice_widths.len();
        // Compute in sorted-slice order in parallel, then scatter back via row_perm
        let mut ys_re = vec![0.0f64; self.nrows];
        let mut ys_im = vec![0.0f64; self.nrows];

        ys_re
            .par_chunks_mut(c)
            .zip(ys_im.par_chunks_mut(c))
            .enumerate()
            .for_each(|(s, (yr_slice, yi_slice))| {
                let lanes = yr_slice.len();
                let w = self.slice_widths[s];
                let base = self.slice_ptr[s];
                for k in 0..w {
                    let row_base = base + k * c;
                    for lane in 0..lanes {
                        let off = row_base + lane;
                        let col = self.col_idx[off] as usize;
                        let ar = self.val_re[off];
                        let ai = self.val_im[off];
                        let xr = x_re[col];
                        let xi = x_im[col];
                        yr_slice[lane] += ar * xr - ai * xi;
                        yi_slice[lane] += ar * xi + ai * xr;
                    }
                }
            });

        let mut y_re = vec![0.0f64; self.nrows];
        let mut y_im = vec![0.0f64; self.nrows];
        if n_slices > 0 {
            for (sorted_pos, &orig_row) in self.row_perm.iter().enumerate() {
                y_re[orig_row] = ys_re[sorted_pos];
                y_im[orig_row] = ys_im[sorted_pos];
            }
        }
        Ok((y_re, y_im))
    }

    /// Parallel split-SoA `SELL-C-sigma` SpMM `Y = A X` (`X` row-major `(ncols, nrhs)`).
    pub fn spmm(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        nrhs: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.ncols * nrhs || x_im.len() != self.ncols * nrhs {
            return Err("SELL-C-sigma SpMM input shape mismatch".to_string());
        }
        let mut y_re = vec![0.0f64; self.nrows * nrhs];
        let mut y_im = vec![0.0f64; self.nrows * nrhs];
        if nrhs == 0 {
            return Ok((y_re, y_im));
        }

        let c = self.slice_c;
        let mut ys_re = vec![0.0f64; self.nrows * nrhs];
        let mut ys_im = vec![0.0f64; self.nrows * nrhs];

        ys_re
            .par_chunks_mut(c * nrhs)
            .zip(ys_im.par_chunks_mut(c * nrhs))
            .enumerate()
            .for_each(|(s, (yr_slice, yi_slice))| {
                let lanes = yr_slice.len() / nrhs;
                let w = self.slice_widths[s];
                let base = self.slice_ptr[s];
                for k in 0..w {
                    let row_base = base + k * c;
                    for lane in 0..lanes {
                        let off = row_base + lane;
                        let col = self.col_idx[off] as usize;
                        let ar = self.val_re[off];
                        let ai = self.val_im[off];
                        let x_off = col * nrhs;
                        let y_off = lane * nrhs;
                        for j in 0..nrhs {
                            let xr = x_re[x_off + j];
                            let xi = x_im[x_off + j];
                            yr_slice[y_off + j] += ar * xr - ai * xi;
                            yi_slice[y_off + j] += ar * xi + ai * xr;
                        }
                    }
                }
            });

        for (sorted_pos, &orig_row) in self.row_perm.iter().enumerate() {
            let src = sorted_pos * nrhs;
            let dst = orig_row * nrhs;
            y_re[dst..dst + nrhs].copy_from_slice(&ys_re[src..src + nrhs]);
            y_im[dst..dst + nrhs].copy_from_slice(&ys_im[src..src + nrhs]);
        }
        Ok((y_re, y_im))
    }

    pub fn padding_ratio(&self) -> f64 {
        let stored = self.val_re.len();
        if self.orig_nnz == 0 || stored <= self.orig_nnz {
            0.0
        } else {
            ((stored - self.orig_nnz) as f64) / (self.orig_nnz as f64)
        }
    }
}

/// Strictly non-conjugate bilinear vector dot product `sum_i u_i * w_i` (Iron Rule 1!).
fn bilin_vec_dot(u_re: &[f64], u_im: &[f64], w_re: &[f64], w_im: &[f64]) -> (f64, f64) {
    u_re.par_iter()
        .zip(u_im.par_iter())
        .zip(w_re.par_iter().zip(w_im.par_iter()))
        .map(|((&ur, &ui), (&wr, &wi))| (ur * wr - ui * wi, ur * wi + ui * wr))
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// Strictly non-conjugate matrix bilinear contraction `U^T W` where `U: (n, m)`, `W: (n, k)` row-major.
fn bilin_mat_dot(
    u_re: &[f64],
    u_im: &[f64],
    w_re: &[f64],
    w_im: &[f64],
    n: usize,
    m: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut out_re = vec![0.0f64; m * k];
    let mut out_im = vec![0.0f64; m * k];
    for a in 0..m {
        for b in 0..k {
            let (re, im) = (0..n)
                .into_par_iter()
                .map(|i| {
                    let ur = u_re[i * m + a];
                    let ui = u_im[i * m + a];
                    let wr = w_re[i * k + b];
                    let wi = w_im[i * k + b];
                    (ur * wr - ui * wi, ur * wi + ui * wr)
                })
                .reduce(|| (0.0, 0.0), |p, q| (p.0 + q.0, p.1 + q.1));
            out_re[a * k + b] = re;
            out_im[a * k + b] = im;
        }
    }
    (out_re, out_im)
}

#[derive(Clone, Debug)]
enum SparseStorage {
    Csr(CsrSoA),
    Bcsr(BcsrSoA),
    SellCSigma(SellCSigmaSoA),
}

/// Format-agnostic Sparse Tensor IR operator exposed to Python via PyO3.
#[pyclass]
pub struct SparseTensorIrRs {
    storage: SparseStorage,
    selection_reason: String,
    orig_nnz: usize,
}

impl SparseTensorIrRs {
    fn nrows_internal(&self) -> usize {
        match &self.storage {
            SparseStorage::Csr(m) => m.nrows,
            SparseStorage::Bcsr(m) => m.nrows,
            SparseStorage::SellCSigma(m) => m.nrows,
        }
    }

    fn ncols_internal(&self) -> usize {
        match &self.storage {
            SparseStorage::Csr(m) => m.ncols,
            SparseStorage::Bcsr(m) => m.ncols,
            SparseStorage::SellCSigma(m) => m.ncols,
        }
    }

    fn spmv_internal(&self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        match &self.storage {
            SparseStorage::Csr(m) => m.spmv(x_re, x_im),
            SparseStorage::Bcsr(m) => m.spmv(x_re, x_im),
            SparseStorage::SellCSigma(m) => m.spmv(x_re, x_im),
        }
    }

    fn spmm_internal(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        nrhs: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        match &self.storage {
            SparseStorage::Csr(m) => m.spmm(x_re, x_im, nrhs),
            SparseStorage::Bcsr(m) => m.spmm(x_re, x_im, nrhs),
            SparseStorage::SellCSigma(m) => m.spmm(x_re, x_im, nrhs),
        }
    }
}

#[pymethods]
impl SparseTensorIrRs {
    /// Construct from 0-based split-SoA CSR arrays with `format = "auto"|"csr"|"bcsr"|"sell_c_sigma"`.
    #[new]
    #[pyo3(signature = (nrows, ncols, indptr, indices, val_re, val_im, format = "auto", n_rhs_hint = 1, block_r = 2, block_c = 2, slice_c = 8, sigma = 64))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
        format: &str,
        n_rhs_hint: usize,
        block_r: usize,
        block_c: usize,
        slice_c: usize,
        sigma: usize,
    ) -> PyResult<Self> {
        let csr = validate_csr(
            nrows,
            ncols,
            indptr.as_slice()?.to_vec(),
            indices.as_slice()?.to_vec(),
            val_re.as_slice()?.to_vec(),
            val_im.as_slice()?.to_vec(),
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let orig_nnz = csr.indices.len();

        let fmt_low = format.trim().to_ascii_lowercase();
        let (target_fmt, reason) = match fmt_low.as_str() {
            "auto" => {
                let st = choose_optimal_format(
                    nrows,
                    ncols,
                    &csr.indptr,
                    &csr.indices,
                    n_rhs_hint,
                    block_r,
                    block_c,
                    slice_c,
                    sigma,
                );
                (st.chosen_format, st.reason)
            }
            "csr" => (SparseFormat::Csr, "explicit_csr".to_string()),
            "bcsr" => (
                SparseFormat::Bcsr { block_r, block_c },
                format!("explicit_bcsr_{block_r}x{block_c}"),
            ),
            "sell_c_sigma" | "sell-c-sigma" | "sell" => (
                SparseFormat::SellCSigma { slice_c, sigma },
                format!("explicit_sell_{slice_c}_{sigma}"),
            ),
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported sparse format {other:?}; expected 'auto', 'csr', 'bcsr', or 'sell_c_sigma'."
                )));
            }
        };

        let storage = match target_fmt {
            SparseFormat::Csr => SparseStorage::Csr(csr),
            SparseFormat::Bcsr {
                block_r: br,
                block_c: bc,
            } => SparseStorage::Bcsr(
                csr.to_bcsr(br, bc)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?,
            ),
            SparseFormat::SellCSigma {
                slice_c: sc,
                sigma: sig,
            } => SparseStorage::SellCSigma(
                csr.to_sell_c_sigma(sc, sig)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?,
            ),
        };

        Ok(Self {
            storage,
            selection_reason: reason,
            orig_nnz,
        })
    }

    pub fn format_name(&self) -> &'static str {
        match &self.storage {
            SparseStorage::Csr(_) => "csr",
            SparseStorage::Bcsr(_) => "bcsr",
            SparseStorage::SellCSigma(_) => "sell_c_sigma",
        }
    }

    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("format", self.format_name())?;
        d.set_item("nrows", self.nrows_internal())?;
        d.set_item("ncols", self.ncols_internal())?;
        d.set_item("orig_nnz", self.orig_nnz)?;
        d.set_item("selection_reason", &self.selection_reason)?;
        match &self.storage {
            SparseStorage::Csr(m) => {
                d.set_item("stored_entries", m.val_re.len())?;
                d.set_item("padding_ratio", 0.0f64)?;
            }
            SparseStorage::Bcsr(m) => {
                let stored = m.val_re.len();
                let pad = if self.orig_nnz == 0 || stored <= self.orig_nnz {
                    0.0
                } else {
                    ((stored - self.orig_nnz) as f64) / (self.orig_nnz as f64)
                };
                d.set_item("block_r", m.block_r)?;
                d.set_item("block_c", m.block_c)?;
                d.set_item("n_blocks", m.block_indices.len())?;
                d.set_item("stored_entries", stored)?;
                d.set_item("padding_ratio", pad)?;
            }
            SparseStorage::SellCSigma(m) => {
                d.set_item("slice_c", m.slice_c)?;
                d.set_item("sigma", m.sigma)?;
                d.set_item("n_slices", m.slice_widths.len())?;
                d.set_item("stored_entries", m.val_re.len())?;
                d.set_item("padding_ratio", m.padding_ratio())?;
            }
        }
        Ok(d)
    }

    /// Losslessly convert current storage back to canonical split-SoA CSR dict.
    pub fn to_csr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let csr = match &self.storage {
            SparseStorage::Csr(m) => m.clone(),
            SparseStorage::Bcsr(m) => m.to_csr(),
            SparseStorage::SellCSigma(m) => m.to_csr(),
        };
        let d = PyDict::new(py);
        d.set_item("nrows", csr.nrows)?;
        d.set_item("ncols", csr.ncols)?;
        d.set_item("indptr", PyArray1::from_vec(py, csr.indptr))?;
        d.set_item("indices", PyArray1::from_vec(py, csr.indices))?;
        d.set_item("val_re", PyArray1::from_vec(py, csr.val_re))?;
        d.set_item("val_im", PyArray1::from_vec(py, csr.val_im))?;
        Ok(d)
    }

    /// Parallel split-SoA SpMV `y = A x`.
    #[allow(clippy::type_complexity)]
    pub fn spmv<'py>(
        &self,
        py: Python<'py>,
        x_re: PyReadonlyArray1<'py, f64>,
        x_im: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let xr = x_re.as_slice()?;
        let xi = x_im.as_slice()?;
        let (yr, yi) = py
            .allow_threads(|| self.spmv_internal(xr, xi))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((PyArray1::from_vec(py, yr), PyArray1::from_vec(py, yi)))
    }

    /// Parallel split-SoA SpMM `Y = A X` (`X` of shape `(ncols, nrhs)`).
    #[allow(clippy::type_complexity)]
    pub fn spmm<'py>(
        &self,
        py: Python<'py>,
        x_re: PyReadonlyArray2<'py, f64>,
        x_im: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let xr_arr = x_re.as_array();
        let xi_arr = x_im.as_array();
        if xr_arr.shape() != xi_arr.shape() || xr_arr.nrows() != self.ncols_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "SpMM input shape mismatch",
            ));
        }
        let nrows = self.nrows_internal();
        let ncols = self.ncols_internal();
        let nrhs = xr_arr.ncols();
        let mut xr_flat = Vec::with_capacity(ncols * nrhs);
        let mut xi_flat = Vec::with_capacity(ncols * nrhs);
        for r in 0..ncols {
            for c in 0..nrhs {
                xr_flat.push(xr_arr[[r, c]]);
                xi_flat.push(xi_arr[[r, c]]);
            }
        }
        let (yr, yi) = py
            .allow_threads(|| self.spmm_internal(&xr_flat, &xi_flat, nrhs))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((
            PyArray1::from_vec(py, yr).reshape([nrows, nrhs])?,
            PyArray1::from_vec(py, yi).reshape([nrows, nrhs])?,
        ))
    }

    /// Strictly non-conjugate bilinear scalar contraction `u^T A v` (Iron Rule 1: ZERO conjugation!).
    pub fn bilin_contract_vec(
        &self,
        py: Python<'_>,
        u_re: PyReadonlyArray1<'_, f64>,
        u_im: PyReadonlyArray1<'_, f64>,
        v_re: PyReadonlyArray1<'_, f64>,
        v_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<(f64, f64)> {
        let ur = u_re.as_slice()?;
        let ui = u_im.as_slice()?;
        let vr = v_re.as_slice()?;
        let vi = v_im.as_slice()?;
        if ur.len() != self.nrows_internal() || ui.len() != self.nrows_internal() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "u vector length != nrows",
            ));
        }
        py.allow_threads(|| {
            let (wr, wi) = self.spmv_internal(vr, vi)?;
            Ok::<_, String>(bilin_vec_dot(ur, ui, &wr, &wi))
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Strictly non-conjugate bilinear matrix contraction `U^T A V` (`(m, k)`, Iron Rule 1!).
    #[allow(clippy::type_complexity)]
    pub fn bilin_contract_mat<'py>(
        &self,
        py: Python<'py>,
        u_re: PyReadonlyArray2<'py, f64>,
        u_im: PyReadonlyArray2<'py, f64>,
        v_re: PyReadonlyArray2<'py, f64>,
        v_im: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let ur_a = u_re.as_array();
        let ui_a = u_im.as_array();
        let vr_a = v_re.as_array();
        let vi_a = v_im.as_array();
        let nrows = self.nrows_internal();
        let ncols = self.ncols_internal();
        if ur_a.shape() != ui_a.shape()
            || vr_a.shape() != vi_a.shape()
            || ur_a.nrows() != nrows
            || vr_a.nrows() != ncols
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "bilin_contract_mat shape mismatch",
            ));
        }
        let m = ur_a.ncols();
        let k = vr_a.ncols();
        let mut ur_flat = Vec::with_capacity(nrows * m);
        let mut ui_flat = Vec::with_capacity(nrows * m);
        for r in 0..nrows {
            for c in 0..m {
                ur_flat.push(ur_a[[r, c]]);
                ui_flat.push(ui_a[[r, c]]);
            }
        }
        let mut vr_flat = Vec::with_capacity(ncols * k);
        let mut vi_flat = Vec::with_capacity(ncols * k);
        for r in 0..ncols {
            for c in 0..k {
                vr_flat.push(vr_a[[r, c]]);
                vi_flat.push(vi_a[[r, c]]);
            }
        }
        let (or, oi) = py
            .allow_threads(|| {
                let (wr, wi) = self.spmm_internal(&vr_flat, &vi_flat, k)?;
                Ok::<_, String>(bilin_mat_dot(&ur_flat, &ui_flat, &wr, &wi, nrows, m, k))
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((
            PyArray1::from_vec(py, or).reshape([m, k])?,
            PyArray1::from_vec(py, oi).reshape([m, k])?,
        ))
    }
}

/// Expose deterministic format auto-selection diagnostics directly to Python.
#[pyfunction]
#[pyo3(signature = (nrows, ncols, indptr, indices, n_rhs_hint = 1, block_r = 2, block_c = 2, slice_c = 8, sigma = 64))]
#[allow(clippy::too_many_arguments)]
pub fn choose_optimal_sparse_format_rs<'py>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    n_rhs_hint: usize,
    block_r: usize,
    block_c: usize,
    slice_c: usize,
    sigma: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let ip = indptr.as_slice()?;
    let idx = indices.as_slice()?;
    if ip.len() != nrows + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "indptr length must equal nrows + 1",
        ));
    }
    let st = choose_optimal_format(
        nrows, ncols, ip, idx, n_rhs_hint, block_r, block_c, slice_c, sigma,
    );
    let d = PyDict::new(py);
    d.set_item("format", st.chosen_format.name())?;
    d.set_item("nrows", st.nrows)?;
    d.set_item("ncols", st.ncols)?;
    d.set_item("nnz", st.nnz)?;
    d.set_item("mean_nnz_per_row", st.mean_nnz_per_row)?;
    d.set_item("row_nnz_cv", st.row_nnz_cv)?;
    d.set_item("max_nnz_per_row", st.max_nnz_per_row)?;
    d.set_item("bcsr_block_r", st.bcsr_block_r)?;
    d.set_item("bcsr_block_c", st.bcsr_block_c)?;
    d.set_item("bcsr_fill_density", st.bcsr_fill_density)?;
    d.set_item("sell_slice_c", st.sell_slice_c)?;
    d.set_item("sell_sigma", st.sell_sigma)?;
    d.set_item("sell_padding_ratio", st.sell_padding_ratio)?;
    d.set_item("reason", st.reason)?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_irregular_complex_sym_csr(n: usize) -> CsrSoA {
        // Irregular complex-symmetric matrix (A^T == A != A^H) mimicking p=2 FEM row lengths
        let mut rows: Vec<BTreeMap<usize, (f64, f64)>> = vec![BTreeMap::new(); n];
        for i in 0..n {
            rows[i].insert(i, (4.5 + 0.1 * (i as f64), -0.35 - 0.02 * ((i % 7) as f64)));
            let span = 2 + (i % 6);
            for d in 1..=span {
                let stride = d * 3 + (i % 3);
                if i + stride < n {
                    let vr = -0.4 / (d as f64) + 0.05 * (((i + d) % 5) as f64);
                    let vi = 0.17 / (d as f64);
                    rows[i].insert(i + stride, (vr, vi));
                    rows[i + stride].insert(i, (vr, vi));
                }
            }
        }
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0i64);
        let mut indices = Vec::new();
        let mut val_re = Vec::new();
        let mut val_im = Vec::new();
        for row in rows {
            for (c, (vr, vi)) in row {
                indices.push(c as i64);
                val_re.push(vr);
                val_im.push(vi);
            }
            indptr.push(indices.len() as i64);
        }
        CsrSoA {
            nrows: n,
            ncols: n,
            indptr,
            indices,
            val_re,
            val_im,
        }
    }

    #[test]
    fn test_csr_bcsr_sell_roundtrip_and_spmv_spmm_bilin_exact() {
        let n = 73;
        let csr = make_irregular_complex_sym_csr(n);
        let bcsr = csr.to_bcsr(3, 3).expect("to_bcsr");
        let sell = csr.to_sell_c_sigma(8, 32).expect("to_sell");

        // Lossless round-trip check
        let csr_from_bcsr = bcsr.to_csr();
        let csr_from_sell = sell.to_csr();
        assert_eq!(csr_from_bcsr.indptr, csr.indptr);
        assert_eq!(csr_from_bcsr.indices, csr.indices);
        assert_eq!(csr_from_sell.indptr, csr.indptr);
        assert_eq!(csr_from_sell.indices, csr.indices);
        for i in 0..csr.val_re.len() {
            assert!((csr_from_bcsr.val_re[i] - csr.val_re[i]).abs() <= 1e-15);
            assert!((csr_from_bcsr.val_im[i] - csr.val_im[i]).abs() <= 1e-15);
            assert!((csr_from_sell.val_re[i] - csr.val_re[i]).abs() <= 1e-15);
            assert!((csr_from_sell.val_im[i] - csr.val_im[i]).abs() <= 1e-15);
        }

        // SpMV parity <= 1e-14
        let x_re: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let x_im: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.53).cos()).collect();
        let (y_csr_r, y_csr_i) = csr.spmv(&x_re, &x_im).unwrap();
        let (y_bcsr_r, y_bcsr_i) = bcsr.spmv(&x_re, &x_im).unwrap();
        let (y_sell_r, y_sell_i) = sell.spmv(&x_re, &x_im).unwrap();
        for i in 0..n {
            assert!((y_bcsr_r[i] - y_csr_r[i]).abs() <= 1e-13);
            assert!((y_bcsr_i[i] - y_csr_i[i]).abs() <= 1e-13);
            assert!((y_sell_r[i] - y_csr_r[i]).abs() <= 1e-13);
            assert!((y_sell_i[i] - y_csr_i[i]).abs() <= 1e-13);
        }

        // SpMM parity (nrhs=4) <= 1e-13
        let nrhs = 4;
        let xm_re: Vec<f64> = (0..n * nrhs).map(|i| ((i as f64) * 0.21).cos()).collect();
        let xm_im: Vec<f64> = (0..n * nrhs).map(|i| ((i as f64) * 0.19).sin()).collect();
        let (ym_csr_r, ym_csr_i) = csr.spmm(&xm_re, &xm_im, nrhs).unwrap();
        let (ym_bcsr_r, ym_bcsr_i) = bcsr.spmm(&xm_re, &xm_im, nrhs).unwrap();
        let (ym_sell_r, ym_sell_i) = sell.spmm(&xm_re, &xm_im, nrhs).unwrap();
        for i in 0..n * nrhs {
            assert!((ym_bcsr_r[i] - ym_csr_r[i]).abs() <= 1e-13);
            assert!((ym_bcsr_i[i] - ym_csr_i[i]).abs() <= 1e-13);
            assert!((ym_sell_r[i] - ym_csr_r[i]).abs() <= 1e-13);
            assert!((ym_sell_i[i] - ym_csr_i[i]).abs() <= 1e-13);
        }

        // Non-conjugate bilinear contraction check (pure imaginary u=i, v=i => i^2 * sum(A) = -sum(A))
        let u_re = vec![0.0f64; n];
        let u_im = vec![1.0f64; n];
        let (w_r, w_i) = sell.spmv(&u_re, &u_im).unwrap();
        let (br, bi) = bilin_vec_dot(&u_re, &u_im, &w_r, &w_i);
        let sum_a_re: f64 = csr.val_re.iter().sum();
        let sum_a_im: f64 = csr.val_im.iter().sum();
        assert!((br - (-sum_a_re)).abs() <= 1e-12);
        assert!((bi - (-sum_a_im)).abs() <= 1e-12);
    }

    #[test]
    fn test_auto_format_selector_picks_bcsr_and_sell() {
        // Dense 4x4 block-diagonal 64x64 => BCSR
        let n = 64;
        let mut indptr = vec![0i64];
        let mut indices = Vec::new();
        for b in 0..16 {
            for _lr in 0..4 {
                for lc in 0..4 {
                    indices.push((b * 4 + lc) as i64);
                }
                indptr.push(indices.len() as i64);
            }
        }
        let st_b = choose_optimal_format(n, n, &indptr, &indices, 2, 4, 4, 8, 64);
        assert_eq!(st_b.chosen_format.name(), "bcsr");

        // Irregular FEM matrix => SELL-C-sigma
        let fem = make_irregular_complex_sym_csr(96);
        let st_s = choose_optimal_format(96, 96, &fem.indptr, &fem.indices, 4, 2, 2, 8, 64);
        assert_eq!(st_s.chosen_format.name(), "sell_c_sigma");
        assert!(st_s.sell_padding_ratio <= 0.35);
    }
}
