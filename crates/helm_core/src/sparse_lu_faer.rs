//! Pure-Rust MIT-licensed supernodal/simplicial sparse LU symbolic pool via `faer`.
//!
//! Provides portable multi-threaded sparse LU factorization with symbolic reuse across
//! Intel, AMD, Apple Silicon, and ARM64 CPUs with zero external MKL or OpenMP dependency.
//! Strictly obeys Iron Rule 1: `transpose=true` calls `solve_transpose_in_place_with_conj(Conj::No)`
//! (exact non-conjugate transpose `A^T x = b`, NEVER `A^H x = b`).

use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{c32, c64, Conj, Mat};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

enum LuSlot {
    C64(Lu<usize, c64>),
    C32(Lu<usize, c32>),
}

/// Detect runtime CPU ISA capabilities without requiring `-C target-cpu=native`.
#[pyfunction]
pub fn cpu_isa_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let arch = std::env::consts::ARCH;
    d.set_item("arch", arch)?;
    d.set_item("rayon_threads", rayon::current_num_threads())?;

    #[cfg(target_arch = "x86_64")]
    {
        let avx512f = std::is_x86_feature_detected!("avx512f");
        let avx512dq = std::is_x86_feature_detected!("avx512dq");
        let avx2 = std::is_x86_feature_detected!("avx2");
        let fma = std::is_x86_feature_detected!("fma");
        let sse2 = std::is_x86_feature_detected!("sse2");
        let tier = if avx512f && fma {
            "avx512_fma"
        } else if avx2 && fma {
            "avx2_fma"
        } else {
            "sse2"
        };
        d.set_item("avx512f", avx512f)?;
        d.set_item("avx512dq", avx512dq)?;
        d.set_item("avx2", avx2)?;
        d.set_item("fma", fma)?;
        d.set_item("sse2", sse2)?;
        d.set_item("neon", false)?;
        d.set_item("active_tier", tier)?;
    }
    #[cfg(target_arch = "aarch64")]
    {
        d.set_item("avx512f", false)?;
        d.set_item("avx512dq", false)?;
        d.set_item("avx2", false)?;
        d.set_item("fma", false)?;
        d.set_item("sse2", false)?;
        d.set_item("neon", true)?;
        d.set_item("active_tier", "neon")?;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        d.set_item("avx512f", false)?;
        d.set_item("avx512dq", false)?;
        d.set_item("avx2", false)?;
        d.set_item("fma", false)?;
        d.set_item("sse2", false)?;
        d.set_item("neon", false)?;
        d.set_item("active_tier", "scalar")?;
    }
    Ok(d)
}

/// Reusable pure-Rust `faer` sparse LU symbolic factorization pool (CSC 0-based).
#[pyclass]
pub struct FaerSparseSymbolicPool {
    nrows: usize,
    ncols: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: SymbolicLu<usize>,
    is_c32: bool,
    slots: Vec<LuSlot>,
}

#[pymethods]
impl FaerSparseSymbolicPool {
    #[new]
    #[pyo3(signature = (nrows, ncols, col_ptr, row_idx, precision = "complex128"))]
    pub fn new(
        py: Python<'_>,
        nrows: usize,
        ncols: usize,
        col_ptr: PyReadonlyArray1<'_, i64>,
        row_idx: PyReadonlyArray1<'_, i64>,
        precision: &str,
    ) -> PyResult<Self> {
        let cp_i = col_ptr.as_slice()?;
        let ri_i = row_idx.as_slice()?;
        if cp_i.len() != ncols + 1 || cp_i.first().copied().unwrap_or(-1) != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected col_ptr length {} starting at 0, got len={}",
                ncols + 1,
                cp_i.len()
            )));
        }
        let mut cp = Vec::with_capacity(cp_i.len());
        for w in 0..ncols {
            if cp_i[w] < 0 || cp_i[w + 1] < cp_i[w] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "CSC col_ptr must be non-negative and non-decreasing",
                ));
            }
            cp.push(cp_i[w] as usize);
        }
        if cp_i[ncols] < 0 || (cp_i[ncols] as usize) != ri_i.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "CSC col_ptr[ncols]={} does not match row_idx.len()={}",
                cp_i[ncols],
                ri_i.len()
            )));
        }
        cp.push(cp_i[ncols] as usize);
        let mut ri = Vec::with_capacity(ri_i.len());
        for &r in ri_i {
            if r < 0 || (r as usize) >= nrows {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "CSC row index {r} out of range 0..{nrows}"
                )));
            }
            ri.push(r as usize);
        }
        let is_c32 = match precision {
            "complex64" => true,
            "complex128" => false,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported precision {other:?}; expected 'complex64' or 'complex128'"
                )));
            }
        };

        let symbolic = py
            .allow_threads(|| {
                let sym_mat = SymbolicSparseColMatRef::new_checked(nrows, ncols, &cp, None, &ri);
                SymbolicLu::try_new(sym_mat).map_err(|e| format!("faer SymbolicLu failed: {e}"))
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        Ok(Self {
            nrows,
            ncols,
            col_ptr: cp,
            row_idx: ri,
            symbolic,
            is_c32,
            slots: Vec::new(),
        })
    }

    #[getter]
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    #[getter]
    pub fn precision(&self) -> &'static str {
        if self.is_c32 {
            "complex64"
        } else {
            "complex128"
        }
    }

    /// Numerically factorize one matrix sharing the cached CSC symbolic structure.
    pub fn factorize_slot(
        &mut self,
        py: Python<'_>,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<usize> {
        let vr = val_re.as_slice()?;
        let vi = val_im.as_slice()?;
        if vr.len() != self.row_idx.len() || vi.len() != self.row_idx.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "val_re and val_im length must match row_idx length",
            ));
        }

        let nrows = self.nrows;
        let ncols = self.ncols;
        let cp = &self.col_ptr;
        let ri = &self.row_idx;
        let sym = self.symbolic.clone();
        let is_c32 = self.is_c32;

        let slot = py
            .allow_threads(|| -> Result<LuSlot, String> {
                let sym_mat = SymbolicSparseColMatRef::new_checked(nrows, ncols, cp, None, ri);
                if is_c32 {
                    let vals: Vec<c32> = vr
                        .iter()
                        .zip(vi.iter())
                        .map(|(&r, &i)| c32::new(r as f32, i as f32))
                        .collect();
                    let mat = SparseColMatRef::new(sym_mat, &vals);
                    let lu = Lu::try_new_with_symbolic(sym, mat)
                        .map_err(|e| format!("faer Lu(c32) failed: {e}"))?;
                    Ok(LuSlot::C32(lu))
                } else {
                    let vals: Vec<c64> = vr
                        .iter()
                        .zip(vi.iter())
                        .map(|(&r, &i)| c64::new(r, i))
                        .collect();
                    let mat = SparseColMatRef::new(sym_mat, &vals);
                    let lu = Lu::try_new_with_symbolic(sym, mat)
                        .map_err(|e| format!("faer Lu(c64) failed: {e}"))?;
                    Ok(LuSlot::C64(lu))
                }
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        let id = self.slots.len();
        self.slots.push(slot);
        Ok(id)
    }

    /// Solve `A X = B` (or strict non-conjugate `A^T X = B` when `transpose=True`).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (slot_id, b_re, b_im, transpose = false))]
    pub fn solve_slot<'py>(
        &self,
        py: Python<'py>,
        slot_id: usize,
        b_re: PyReadonlyArray2<'py, f64>,
        b_im: PyReadonlyArray2<'py, f64>,
        transpose: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let slot = self.slots.get(slot_id).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("Invalid slot_id {slot_id}"))
        })?;
        let br = b_re.as_array();
        let bi = b_im.as_array();
        let nrhs = br.ncols();
        if br.nrows() != self.nrows || bi.shape() != br.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "b_re and b_im must share shape (nrows, nrhs)",
            ));
        }

        let nrows = self.nrows;
        let br_flat: Vec<f64> = br.iter().copied().collect();
        let bi_flat: Vec<f64> = bi.iter().copied().collect();

        let (xr, xi) = py.allow_threads(|| match slot {
            LuSlot::C64(lu) => {
                let mut rhs = Mat::<c64>::from_fn(nrows, nrhs, |r, c| {
                    c64::new(br_flat[r * nrhs + c], bi_flat[r * nrhs + c])
                });
                if transpose {
                    lu.solve_transpose_in_place_with_conj(Conj::No, rhs.as_mut());
                } else {
                    lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());
                }
                let mut out_r = vec![0.0f64; nrows * nrhs];
                let mut out_i = vec![0.0f64; nrows * nrhs];
                for r in 0..nrows {
                    for c in 0..nrhs {
                        let v = rhs[(r, c)];
                        out_r[r * nrhs + c] = v.re;
                        out_i[r * nrhs + c] = v.im;
                    }
                }
                (out_r, out_i)
            }
            LuSlot::C32(lu) => {
                let mut rhs = Mat::<c32>::from_fn(nrows, nrhs, |r, c| {
                    c32::new(br_flat[r * nrhs + c] as f32, bi_flat[r * nrhs + c] as f32)
                });
                if transpose {
                    lu.solve_transpose_in_place_with_conj(Conj::No, rhs.as_mut());
                } else {
                    lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());
                }
                let mut out_r = vec![0.0f64; nrows * nrhs];
                let mut out_i = vec![0.0f64; nrows * nrhs];
                for r in 0..nrows {
                    for c in 0..nrhs {
                        let v = rhs[(r, c)];
                        out_r[r * nrhs + c] = v.re as f64;
                        out_i[r * nrhs + c] = v.im as f64;
                    }
                }
                (out_r, out_i)
            }
        });

        Ok((
            PyArray1::from_vec(py, xr).reshape([nrows, nrhs])?,
            PyArray1::from_vec(py, xi).reshape([nrows, nrhs])?,
        ))
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }
}
