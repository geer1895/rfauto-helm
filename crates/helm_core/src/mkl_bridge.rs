//! Zero-FFI dynamic Rust bridge to Intel oneMKL PARDISO via `libloading` (ISC license).
//!
//! Strictly runtime-loaded (zero static OpenMP linkage, zero DLL collision on Windows).
//! Fuses `semi-affine combine + symmetric diagonal equilibration + phase=22 + FP64 IR +
//! Hermite order-p derivative backsolves` into a single GIL-free Rust call!
//!
//! Iron Rule 1: `mtype=13` with `transpose=true` sets `iparm[11]=2` (strict non-conjugate `A^T`).

use libloading::Library;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use std::ffi::c_void;

type PardisoInitFn = unsafe extern "C" fn(*mut *mut c_void, *const i32, *mut i32);
type MklSetThreadsLocalFn = unsafe extern "C" fn(i32) -> i32;
type MklSetDynamicFn = unsafe extern "C" fn(i32);

/// Dynamically set thread-local MKL thread quota (zero crash if symbol unavailable).
/// Pass `n_threads = 0` to restore default global MKL threading on exit.
#[pyfunction]
pub fn set_mkl_threads_local(lib_path: &str, n_threads: i32) -> bool {
    let Ok(lib) = (unsafe { Library::new(lib_path) }) else {
        return false;
    };
    if let Ok(set_dyn) = unsafe { lib.get::<MklSetDynamicFn>(b"MKL_Set_Dynamic\0") } {
        unsafe { set_dyn(0) };
    }
    if let Ok(sym) = unsafe { lib.get::<MklSetThreadsLocalFn>(b"MKL_Set_Num_Threads_Local\0") } {
        unsafe { sym(n_threads) };
        return true;
    }
    if let Ok(sym) = unsafe { lib.get::<MklSetThreadsLocalFn>(b"mkl_set_num_threads_local\0") } {
        unsafe { sym(n_threads) };
        return true;
    }
    false
}
type PardisoFn = unsafe extern "C" fn(
    *mut *mut c_void, // pt
    *const i32,        // maxfct
    *const i32,        // mnum
    *const i32,        // mtype
    *const i32,        // phase
    *const i32,        // n
    *const c_void,     // a
    *const i32,        // ia
    *const i32,        // ja
    *mut i32,          // perm
    *const i32,        // nrhs
    *mut i32,          // iparm
    *const i32,        // msglvl
    *mut c_void,       // b
    *mut c_void,       // x
    *mut i32,          // error
);

#[pyclass(unsendable)]
pub struct RustMklSymbolicPool {
    _lib: Library,
    pardiso: PardisoFn,
    pt: [usize; 64],
    iparm: [i32; 64],
    mtype: i32,
    n: i32,
    maxfct: i32,
    is_sym: bool,
    is_c32: bool,
    ia: Vec<i32>,
    ja: Vec<i32>,
    perm: Vec<i32>,
    next_slot: i32,
    slot_vals_c64: Vec<Vec<[f64; 2]>>,
    slot_vals_c32: Vec<Vec<[f32; 2]>>,
    closed: bool,
}

impl Drop for RustMklSymbolicPool {
    fn drop(&mut self) {
        self.close_internal();
    }
}

impl RustMklSymbolicPool {
    fn close_internal(&mut self) {
        if self.closed {
            return;
        }
        let phase = -1i32;
        let mnum = 1i32;
        let nrhs = 0i32;
        let msglvl = 0i32;
        let mut err = 0i32;
        unsafe {
            (self.pardiso)(
                self.pt.as_mut_ptr() as *mut *mut c_void,
                &self.maxfct,
                &mnum,
                &self.mtype,
                &phase,
                &self.n,
                std::ptr::null(),
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                self.perm.as_mut_ptr(),
                &nrhs,
                self.iparm.as_mut_ptr(),
                &msglvl,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut err,
            );
        }
        self.slot_vals_c64.clear();
        self.slot_vals_c32.clear();
        self.closed = true;
    }

    fn solve_slot_colmajor(
        &mut self,
        mnum: i32,
        b_re: &[f64],
        b_im: &[f64],
        nrhs: usize,
        transpose: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = self.n as usize;
        let phase = 33i32;
        let nrhs_i = nrhs as i32;
        let msglvl = 0i32;
        let mut err = 0i32;
        self.iparm[11] = if self.is_sym {
            0
        } else if transpose {
            2
        } else {
            0
        };
        self.iparm[7] = 0;

        let idx = (mnum - 1) as usize;
        if self.is_c32 {
            let mut b_buf: Vec<[f32; 2]> = b_re
                .iter()
                .zip(b_im.iter())
                .map(|(&r, &i)| [r as f32, i as f32])
                .collect();
            let mut x_buf = vec![[0.0f32; 2]; n * nrhs];
            let a_ptr = self.slot_vals_c32[idx].as_ptr() as *const c_void;
            unsafe {
                (self.pardiso)(
                    self.pt.as_mut_ptr() as *mut *mut c_void,
                    &self.maxfct,
                    &mnum,
                    &self.mtype,
                    &phase,
                    &self.n,
                    a_ptr,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nrhs_i,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    b_buf.as_mut_ptr() as *mut c_void,
                    x_buf.as_mut_ptr() as *mut c_void,
                    &mut err,
                );
            }
            if err != 0 {
                return Err(format!("RustMkl phase=33 failed err={err}"));
            }
            Ok((
                x_buf.iter().map(|v| v[0] as f64).collect(),
                x_buf.iter().map(|v| v[1] as f64).collect(),
            ))
        } else {
            let mut b_buf: Vec<[f64; 2]> = b_re
                .iter()
                .zip(b_im.iter())
                .map(|(&r, &i)| [r, i])
                .collect();
            let mut x_buf = vec![[0.0f64; 2]; n * nrhs];
            let a_ptr = self.slot_vals_c64[idx].as_ptr() as *const c_void;
            unsafe {
                (self.pardiso)(
                    self.pt.as_mut_ptr() as *mut *mut c_void,
                    &self.maxfct,
                    &mnum,
                    &self.mtype,
                    &phase,
                    &self.n,
                    a_ptr,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nrhs_i,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    b_buf.as_mut_ptr() as *mut c_void,
                    x_buf.as_mut_ptr() as *mut c_void,
                    &mut err,
                );
            }
            if err != 0 {
                return Err(format!("RustMkl phase=33 failed err={err}"));
            }
            Ok((
                x_buf.iter().map(|v| v[0]).collect(),
                x_buf.iter().map(|v| v[1]).collect(),
            ))
        }
    }
}

#[pymethods]
impl RustMklSymbolicPool {
    #[new]
    #[pyo3(signature = (lib_path, n, ia_0based, ja_0based, is_complex_symmetric = true, precision = "complex128", maxfct = 32))]
    pub fn new(
        lib_path: &str,
        n: usize,
        ia_0based: PyReadonlyArray1<'_, i32>,
        ja_0based: PyReadonlyArray1<'_, i32>,
        is_complex_symmetric: bool,
        precision: &str,
        maxfct: i32,
    ) -> PyResult<Self> {
        let lib = unsafe { Library::new(lib_path) }
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Load MKL failed: {e}")))?;
        let pardiso_init: PardisoInitFn = unsafe {
            *lib.get::<PardisoInitFn>(b"pardisoinit\0")
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("pardisoinit missing: {e}")))?
        };
        let pardiso: PardisoFn = unsafe {
            *lib.get::<PardisoFn>(b"pardiso\0")
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("pardiso missing: {e}")))?
        };

        let is_c32 = match precision {
            "complex64" => true,
            "complex128" => false,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unsupported precision {other:?}"
                )));
            }
        };

        let ia = ia_0based.as_slice()?.to_vec();
        let ja = ja_0based.as_slice()?.to_vec();
        let mtype = if is_complex_symmetric { 6i32 } else { 13i32 };
        let mut pt = [0usize; 64];
        let mut iparm = [0i32; 64];
        unsafe {
            pardiso_init(pt.as_mut_ptr() as *mut *mut c_void, &mtype, iparm.as_mut_ptr());
        }
        iparm[0] = 1;
        iparm[1] = 3; // Parallel nested dissection
        iparm[7] = 0;
        iparm[9] = if is_c32 { 8 } else { 13 };
        iparm[11] = 0;
        iparm[27] = if is_c32 { 1 } else { 0 };
        iparm[34] = 1; // 0-based indexing
        if !is_complex_symmetric {
            iparm[10] = 0;
            iparm[12] = 0;
        }

        let mut perm = vec![0i32; n.max(1)];
        let n_i = n as i32;
        let mnum = 1i32;
        let phase = 11i32;
        let nrhs = 0i32;
        let msglvl = 0i32;
        let mut err = 0i32;

        if is_c32 {
            let a_dummy = vec![[1.0f32, 0.0f32]; ja.len()];
            unsafe {
                pardiso(
                    pt.as_mut_ptr() as *mut *mut c_void,
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &n_i,
                    a_dummy.as_ptr() as *const c_void,
                    ia.as_ptr(),
                    ja.as_ptr(),
                    perm.as_mut_ptr(),
                    &nrhs,
                    iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            }
        } else {
            let a_dummy = vec![[1.0f64, 0.0f64]; ja.len()];
            unsafe {
                pardiso(
                    pt.as_mut_ptr() as *mut *mut c_void,
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase,
                    &n_i,
                    a_dummy.as_ptr() as *const c_void,
                    ia.as_ptr(),
                    ja.as_ptr(),
                    perm.as_mut_ptr(),
                    &nrhs,
                    iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            }
        }
        if err != 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "RustMkl phase=11 failed err={err}"
            )));
        }

        Ok(Self {
            _lib: lib,
            pardiso,
            pt,
            iparm,
            mtype,
            n: n_i,
            maxfct,
            is_sym: is_complex_symmetric,
            is_c32,
            ia,
            ja,
            perm,
            next_slot: 1,
            slot_vals_c64: Vec::new(),
            slot_vals_c32: Vec::new(),
            closed: false,
        })
    }

    pub fn has_capacity(&self) -> bool {
        !self.closed && self.next_slot <= self.maxfct
    }

    /// Factorize pre-equilibrated CSR values into the next slot (`phase=22` ONLY, GIL-free).
    pub fn factorize_values(
        &mut self,
        py: Python<'_>,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<i32> {
        if self.closed || self.next_slot > self.maxfct {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("Pool closed or full"));
        }
        let vr = val_re.as_slice()?.to_vec();
        let vi = val_im.as_slice()?.to_vec();
        let mnum = self.next_slot;
        let phase = 22i32;
        let nrhs = 0i32;
        let msglvl = 0i32;
        let mut err = 0i32;

        if self.is_c32 {
            let buf: Vec<[f32; 2]> = vr
                .iter()
                .zip(vi.iter())
                .map(|(&r, &i)| [r as f32, i as f32])
                .collect();
            py.allow_threads(|| unsafe {
                (self.pardiso)(
                    self.pt.as_mut_ptr() as *mut *mut c_void,
                    &self.maxfct,
                    &mnum,
                    &self.mtype,
                    &phase,
                    &self.n,
                    buf.as_ptr() as *const c_void,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nrhs,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            });
            if err != 0 {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "RustMkl phase=22 failed err={err}"
                )));
            }
            self.slot_vals_c32.push(buf);
        } else {
            let buf: Vec<[f64; 2]> = vr.iter().zip(vi.iter()).map(|(&r, &i)| [r, i]).collect();
            py.allow_threads(|| unsafe {
                (self.pardiso)(
                    self.pt.as_mut_ptr() as *mut *mut c_void,
                    &self.maxfct,
                    &mnum,
                    &self.mtype,
                    &phase,
                    &self.n,
                    buf.as_ptr() as *const c_void,
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    self.perm.as_mut_ptr(),
                    &nrhs,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                );
            });
            if err != 0 {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "RustMkl phase=22 failed err={err}"
                )));
            }
            self.slot_vals_c64.push(buf);
        }
        self.next_slot += 1;
        Ok(mnum)
    }

    /// Solve one slot on column-major flat `b_re/b_im` of shape `(n, nrhs)` (strict `A^T` for transpose).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (mnum, b_re, b_im, transpose = false))]
    pub fn solve_slot_f<'py>(
        &mut self,
        py: Python<'py>,
        mnum: i32,
        b_re: PyReadonlyArray2<'py, f64>,
        b_im: PyReadonlyArray2<'py, f64>,
        transpose: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let br = b_re.as_array();
        let bi = b_im.as_array();
        let n = self.n as usize;
        let nrhs = br.ncols();
        if br.nrows() != n || bi.shape() != br.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err("Shape mismatch"));
        }
        let mut br_col = Vec::with_capacity(n * nrhs);
        let mut bi_col = Vec::with_capacity(n * nrhs);
        for c in 0..nrhs {
            for r in 0..n {
                br_col.push(br[[r, c]]);
                bi_col.push(bi[[r, c]]);
            }
        }
        let (xr_col, xi_col) = py
            .allow_threads(|| self.solve_slot_colmajor(mnum, &br_col, &bi_col, nrhs, transpose))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        // Return row-major (n, nrhs) numpy arrays
        let mut xr_row = vec![0.0f64; n * nrhs];
        let mut xi_row = vec![0.0f64; n * nrhs];
        for c in 0..nrhs {
            for r in 0..n {
                xr_row[r * nrhs + c] = xr_col[c * n + r];
                xi_row[r * nrhs + c] = xi_col[c * n + r];
            }
        }
        Ok((
            PyArray1::from_vec(py, xr_row).reshape([n, nrhs])?,
            PyArray1::from_vec(py, xi_row).reshape([n, nrhs])?,
        ))
    }

    pub fn close(&mut self) {
        self.close_internal();
    }
}
