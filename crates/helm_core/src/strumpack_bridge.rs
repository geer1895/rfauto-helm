//! Clean-room Apache-2.0 Dynamic `libloading` Bridge for BSD-3 `STRUMPACK` (ROCm-HIP / CPU) (`V2-09`).
//!
//! Zero compile-time C/C++/ROCm/HIP/MPI dependency and ZERO CPU-as-GPU fakes:
//! - Dynamically probes `libstrumpack` (`RFAUTO_HELM_STRUMPACK_LIB` or OS shared library search path);
//! - Binds STRUMPACK's non-MPI C API (`STRUMPACK_init_mt`, `STRUMPACK_set_compression`,
//!   `STRUMPACK_set_csr_matrix`, `STRUMPACK_factor`, `STRUMPACK_solve`, `STRUMPACK_destroy`,
//!   optional `STRUMPACK_enable_gpu` / `STRUMPACK_disable_gpu`) targeting AMD RDNA 4 (`gfx1201`,
//!   RX 9070 XT 16 GB VRAM) with safe defaults `STRUMPACK_NONE` + `STRUMPACK_DOUBLECOMPLEX`
//!   (opt-in `blr`/`hss` compression and `complex64` + outer `complex128` Ruiz-IR);
//! - Strictly reports `available: false, interface_only: true` when `libstrumpack` is absent.

use crate::csc_ruiz::CscSymComplex;
use libloading::Library;
use num_complex::{Complex32, Complex64};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::ffi::{c_char, c_double, c_int, c_void, CString};

// STRUMPACK C API enum constants (public C interface specification: StrumpackSparseSolver.h)
const STRUMPACK_FLOATCOMPLEX: c_int = 2;
const STRUMPACK_DOUBLECOMPLEX: c_int = 3;
const STRUMPACK_MT: c_int = 0;
const STRUMPACK_NONE: c_int = 0;
const STRUMPACK_HSS: c_int = 1;
const STRUMPACK_BLR: c_int = 2;
const STRUMPACK_DIRECT: c_int = 1;
const STRUMPACK_NO_CONVERGENCE: c_int = 4;

const DEFAULT_COMPRESSION: &str = "none";
const DEFAULT_PRECISION: &str = "complex128";
const GPU_SOLVE_NOTE: &str =
    "STRUMPACK GPU triangular solve requires TPL_ENABLE_MAGMA=ON; without MAGMA, factor runs on GPU while solve runs on CPU.";

#[repr(C)]
struct StrumpackSparseSolver {
    solver: *mut c_void,
    precision: c_int,
    interface: c_int,
}

type InitMtFn = unsafe extern "C" fn(
    *mut StrumpackSparseSolver,
    c_int, // precision
    c_int, // interface
    c_int, // argc
    *const *const c_char,
    c_int, // verbose
);
type DestroyFn = unsafe extern "C" fn(*mut StrumpackSparseSolver);
type SetCompressionFn = unsafe extern "C" fn(StrumpackSparseSolver, c_int);
type SetKrylovSolverFn = unsafe extern "C" fn(StrumpackSparseSolver, c_int);
type SetCompressionRelTolFn = unsafe extern "C" fn(StrumpackSparseSolver, c_double);
type SetCsrMatrixFn = unsafe extern "C" fn(
    StrumpackSparseSolver,
    *const c_void, // N (const int*)
    *const c_void, // row_ptr (const int*)
    *const c_void, // col_ind (const int*)
    *const c_void, // values (const float/double complex*)
    c_int,         // symmetric_pattern
);
type FactorFn = unsafe extern "C" fn(StrumpackSparseSolver) -> c_int;
type ReorderFn = unsafe extern "C" fn(StrumpackSparseSolver) -> c_int;
type SolveFn = unsafe extern "C" fn(
    StrumpackSparseSolver,
    *const c_void, // b
    *mut c_void,   // x
    c_int,         // use_initial_guess
) -> c_int;
type EnableGpuFn = unsafe extern "C" fn(StrumpackSparseSolver);
type DisableGpuFn = unsafe extern "C" fn(StrumpackSparseSolver);

/// Probe status returned by `probe_strumpack_rocm_core`.
#[derive(Debug, Clone)]
pub struct StrumpackProbeInfo {
    pub available: bool,
    pub interface_only: bool,
    pub library_path: Option<String>,
    pub has_gpu_symbol: bool,
    pub has_disable_gpu_symbol: bool,
    pub reason: String,
}

fn parse_compression_mode(raw: &str) -> Result<(&'static str, c_int), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(("none", STRUMPACK_NONE)),
        "blr" => Ok(("blr", STRUMPACK_BLR)),
        "hss" => Ok(("hss", STRUMPACK_HSS)),
        other => Err(format!(
            "Unsupported STRUMPACK compression {other:?}; expected one of 'none', 'blr', 'hss'."
        )),
    }
}

fn parse_precision_mode(raw: &str) -> Result<(&'static str, c_int), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "complex128" => Ok(("complex128", STRUMPACK_DOUBLECOMPLEX)),
        "complex64" => Ok(("complex64", STRUMPACK_FLOATCOMPLEX)),
        other => Err(format!(
            "Unsupported STRUMPACK precision {other:?}; expected 'complex128' or 'complex64'."
        )),
    }
}

fn candidate_library_names_for_os(explicit_path: Option<&str>, os: &str) -> Vec<String> {
    let mut cands = Vec::new();
    if let Some(p) = explicit_path {
        if !p.trim().is_empty() {
            cands.push(p.trim().to_string());
        }
    }
    if let Ok(env_p) = std::env::var("RFAUTO_HELM_STRUMPACK_LIB") {
        if !env_p.trim().is_empty() {
            cands.push(env_p.trim().to_string());
        }
    }
    if os == "windows" {
        cands.push("strumpack.dll".to_string());
        cands.push("libstrumpack.dll".to_string());
    } else if os == "macos" {
        cands.push("libstrumpack.dylib".to_string());
    } else {
        cands.push("libstrumpack.so".to_string());
        cands.push("libstrumpack.so.8.1".to_string());
        cands.push("libstrumpack.so.8.2".to_string());
        cands.push("libstrumpack.so.8.0".to_string());
        cands.push("libstrumpack.so.8".to_string());
        cands.push("libstrumpack.so.9".to_string());
        cands.push("libstrumpack.so.7".to_string());
    }
    cands
}

fn candidate_library_names(explicit_path: Option<&str>) -> Vec<String> {
    candidate_library_names_for_os(explicit_path, std::env::consts::OS)
}

/// Apply GPU enable/disable policy honestly without silently running on GPU when disabled.
fn apply_gpu_policy(
    solver: &StrumpackSparseSolver,
    enable_gpu: bool,
    enable_gpu_fn: Option<EnableGpuFn>,
    disable_gpu_fn: Option<DisableGpuFn>,
) -> Result<bool, String> {
    let copy = StrumpackSparseSolver {
        solver: solver.solver,
        precision: solver.precision,
        interface: solver.interface,
    };
    if enable_gpu {
        if let Some(f_gpu) = enable_gpu_fn {
            unsafe { f_gpu(copy) };
            Ok(true)
        } else {
            Ok(false)
        }
    } else if let Some(f_no_gpu) = disable_gpu_fn {
        unsafe { f_no_gpu(copy) };
        Ok(false)
    } else if enable_gpu_fn.is_some() {
        Err(
            "enable_gpu=False requested, but loaded libstrumpack exports STRUMPACK_enable_gpu \
             without STRUMPACK_disable_gpu; refusing to silently run on GPU."
                .to_string(),
        )
    } else {
        Ok(false)
    }
}

/// Apply compression enum and optional relative tolerance (only for BLR/HSS).
fn apply_compression_policy(
    solver: &StrumpackSparseSolver,
    comp_code: c_int,
    blr_rel_tol: f64,
    set_comp: SetCompressionFn,
    set_rel_tol: Option<SetCompressionRelTolFn>,
) {
    unsafe {
        set_comp(
            StrumpackSparseSolver {
                solver: solver.solver,
                precision: solver.precision,
                interface: solver.interface,
            },
            comp_code,
        );
        if comp_code != STRUMPACK_NONE {
            if let Some(f_tol) = set_rel_tol {
                f_tol(
                    StrumpackSparseSolver {
                        solver: solver.solver,
                        precision: solver.precision,
                        interface: solver.interface,
                    },
                    blr_rel_tol,
                );
            }
        }
    }
}

/// Shared outer FP64 Ruiz-equilibrated IR loop (1-based `ir_iters`, fresh post-update residual).
#[allow(clippy::too_many_arguments)]
fn run_outer_ir_loop(
    solver_ptr_addr: usize,
    solver_prec: c_int,
    solver_iface: c_int,
    solve_fn: SolveFn,
    orig_mat: &CscSymComplex,
    scaling: &[f64],
    b_re_buf: &[f64],
    b_im_buf: &[f64],
    n_rhs: usize,
    tol_backward: f64,
    max_ir_iters: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64, usize), String> {
    let dim = orig_mat.dim;
    let use_c128 = solver_prec == STRUMPACK_DOUBLECOMPLEX;
    let mut x_all = vec![vec![Complex64::new(0.0, 0.0); dim]; n_rhs];
    let mut worst_err = 0.0_f64;
    let mut max_steps = 0usize;
    let mut r_c32 = if use_c128 {
        Vec::new()
    } else {
        vec![Complex32::new(0.0, 0.0); dim]
    };
    let mut dx_c32 = if use_c128 {
        Vec::new()
    } else {
        vec![Complex32::new(0.0, 0.0); dim]
    };
    let mut r_c64 = if use_c128 {
        vec![Complex64::new(0.0, 0.0); dim]
    } else {
        Vec::new()
    };
    let mut dx_c64 = if use_c128 {
        vec![Complex64::new(0.0, 0.0); dim]
    } else {
        Vec::new()
    };
    let mut ax = vec![Complex64::new(0.0, 0.0); dim];

    for (rhs_idx, x_slot) in x_all.iter_mut().enumerate().take(n_rhs) {
        let col_off = rhs_idx * dim;
        let mut b = vec![Complex64::new(0.0, 0.0); dim];
        let mut b_norm = 0.0_f64;
        for r in 0..dim {
            let z = Complex64::new(b_re_buf[col_off + r], b_im_buf[col_off + r]);
            b[r] = z;
            b_norm = b_norm.max(z.norm());
        }
        if b_norm == 0.0 {
            *x_slot = vec![Complex64::new(0.0, 0.0); dim];
            continue;
        }
        let mut x = vec![Complex64::new(0.0, 0.0); dim];
        let mut steps_done = 0usize;

        // Initial residual before first solve
        orig_mat.sym_matvec(&x, &mut ax);
        let mut r_max = 0.0_f64;
        for i in 0..dim {
            let ri = b[i] - ax[i];
            r_max = r_max.max(ri.norm());
            let scaled = ri * scaling[i];
            if use_c128 {
                r_c64[i] = scaled;
            } else {
                r_c32[i] = Complex32::new(scaled.re as f32, scaled.im as f32);
            }
        }
        let mut err_col = r_max / b_norm;

        while err_col.is_finite() && err_col > tol_backward && steps_done < max_ir_iters {
            let (src, all_finite) = if use_c128 {
                let rc = unsafe {
                    (solve_fn)(
                        StrumpackSparseSolver {
                            solver: solver_ptr_addr as *mut c_void,
                            precision: solver_prec,
                            interface: solver_iface,
                        },
                        r_c64.as_ptr() as *const c_void,
                        dx_c64.as_mut_ptr() as *mut c_void,
                        0,
                    )
                };
                let ok_fin = dx_c64.iter().all(|v| v.re.is_finite() && v.im.is_finite());
                (rc, ok_fin)
            } else {
                let rc = unsafe {
                    (solve_fn)(
                        StrumpackSparseSolver {
                            solver: solver_ptr_addr as *mut c_void,
                            precision: solver_prec,
                            interface: solver_iface,
                        },
                        r_c32.as_ptr() as *const c_void,
                        dx_c32.as_mut_ptr() as *mut c_void,
                        0,
                    )
                };
                let ok_fin = dx_c32.iter().all(|v| v.re.is_finite() && v.im.is_finite());
                (rc, ok_fin)
            };
            if src != 0 && !(src == STRUMPACK_NO_CONVERGENCE && all_finite) {
                return Err(format!("STRUMPACK_solve returned error code {src}"));
            }
            if !all_finite {
                err_col = f64::NAN;
                steps_done += 1;
                break;
            }
            if use_c128 {
                for i in 0..dim {
                    x[i] += dx_c64[i] * scaling[i];
                }
            } else {
                for i in 0..dim {
                    x[i] += Complex64::new(dx_c32[i].re as f64, dx_c32[i].im as f64) * scaling[i];
                }
            }
            steps_done += 1;

            // Always recompute residual immediately after updating x (no stale final err_col).
            orig_mat.sym_matvec(&x, &mut ax);
            let mut r_max_new = 0.0_f64;
            for i in 0..dim {
                let ri = b[i] - ax[i];
                r_max_new = r_max_new.max(ri.norm());
                let scaled = ri * scaling[i];
                if use_c128 {
                    r_c64[i] = scaled;
                } else {
                    r_c32[i] = Complex32::new(scaled.re as f32, scaled.im as f32);
                }
            }
            err_col = r_max_new / b_norm;
        }
        max_steps = max_steps.max(steps_done);
        worst_err = if !err_col.is_finite() || !worst_err.is_finite() {
            f64::NAN
        } else {
            worst_err.max(err_col)
        };
        *x_slot = x;
    }

    let mut x_re_flat = Vec::with_capacity(dim * n_rhs);
    let mut x_im_flat = Vec::with_capacity(dim * n_rhs);
    for r in 0..dim {
        for col in x_all.iter().take(n_rhs) {
            x_re_flat.push(col[r].re);
            x_im_flat.push(col[r].im);
        }
    }
    Ok((x_re_flat, x_im_flat, worst_err, max_steps))
}

/// Dynamically probe whether BSD-3 `libstrumpack` (non-MPI C API) is loadable on this host.
pub fn probe_strumpack_rocm_core(explicit_path: Option<&str>) -> StrumpackProbeInfo {
    let cands = candidate_library_names(explicit_path);
    for path in &cands {
        let Ok(lib) = (unsafe { Library::new(path) }) else {
            continue;
        };
        let ok_core = unsafe {
            lib.get::<InitMtFn>(b"STRUMPACK_init_mt\0").is_ok()
                && lib.get::<DestroyFn>(b"STRUMPACK_destroy\0").is_ok()
                && lib
                    .get::<SetCompressionFn>(b"STRUMPACK_set_compression\0")
                    .is_ok()
                && lib
                    .get::<SetCsrMatrixFn>(b"STRUMPACK_set_csr_matrix\0")
                    .is_ok()
                && lib.get::<FactorFn>(b"STRUMPACK_factor\0").is_ok()
                && lib.get::<SolveFn>(b"STRUMPACK_solve\0").is_ok()
        };
        if ok_core {
            let has_gpu = unsafe { lib.get::<EnableGpuFn>(b"STRUMPACK_enable_gpu\0").is_ok() };
            let has_disable_gpu =
                unsafe { lib.get::<DisableGpuFn>(b"STRUMPACK_disable_gpu\0").is_ok() };
            return StrumpackProbeInfo {
                available: true,
                interface_only: false,
                library_path: Some(path.clone()),
                has_gpu_symbol: has_gpu,
                has_disable_gpu_symbol: has_disable_gpu,
                reason: "Loaded libstrumpack non-MPI C API dynamically".to_string(),
            };
        }
    }
    StrumpackProbeInfo {
        available: false,
        interface_only: true,
        library_path: None,
        has_gpu_symbol: false,
        has_disable_gpu_symbol: false,
        reason: "libstrumpack not found on this host (honest interface_only=true; set RFAUTO_HELM_STRUMPACK_LIB on AMD ROCm gfx1201 host)".to_string(),
    }
}

/// Probe BSD-3 STRUMPACK ROCm/HIP dynamic library availability (never panics, zero CPU fakes).
#[pyfunction]
#[pyo3(signature = (lib_path = None))]
pub fn probe_strumpack_rocm_rs<'py>(
    py: Python<'py>,
    lib_path: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let info = probe_strumpack_rocm_core(lib_path);
    let d = PyDict::new(py);
    d.set_item("available", info.available)?;
    d.set_item("interface_only", info.interface_only)?;
    d.set_item("library_path", info.library_path)?;
    d.set_item("has_gpu_symbol", info.has_gpu_symbol)?;
    d.set_item("has_disable_gpu_symbol", info.has_disable_gpu_symbol)?;
    d.set_item("target_arch", "gfx1201")?;
    d.set_item(
        "compression_mode",
        "STRUMPACK_NONE_c128_default (opt-in: blr, hss, c64_ir)",
    )?;
    d.set_item("default_compression", DEFAULT_COMPRESSION)?;
    d.set_item("default_precision", DEFAULT_PRECISION)?;
    d.set_item(
        "supported_compressions",
        PyList::new(py, ["none", "blr", "hss"])?,
    )?;
    d.set_item(
        "supported_precisions",
        PyList::new(py, ["complex128", "complex64"])?,
    )?;
    d.set_item("gpu_solve_note", GPU_SOLVE_NOTE)?;
    d.set_item("reason", info.reason)?;
    Ok(d)
}

/// Persistent factorized handle for dynamically loaded BSD-3 STRUMPACK (ROCm-HIP / CPU).
///
/// Reuses the single `STRUMPACK_reorder` + `STRUMPACK_factor` factorization across any number
/// of `solve()` calls (multi-RHS / iterative refinement / adjoint sweeps) with zero re-factoring.
#[pyclass(unsendable)]
pub struct StrumpackRocmFactorHandle {
    _lib: Library,
    solver: StrumpackSparseSolver,
    destroy_fn: DestroyFn,
    solve_fn: SolveFn,
    dim: usize,
    orig_mat: CscSymComplex,
    scaling: Vec<f64>,
    tol_backward: f64,
    max_ir_iters: usize,
    compression_name: String,
    precision_name: String,
    enable_gpu_requested: bool,
    gpu_enabled_effective: bool,
    closed: bool,
}

#[pymethods]
impl StrumpackRocmFactorHandle {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        dim,
        col_ptr,
        row_idx,
        val_re,
        val_im,
        lib_path = None,
        blr_rel_tol = 1.0e-4,
        enable_gpu = true,
        ruiz_sweeps = 8,
        tol_backward = 1.0e-10,
        max_ir_iters = 12,
        compression = "none",
        precision = "complex128",
    ))]
    pub fn new<'py>(
        dim: usize,
        col_ptr: PyReadonlyArray1<'py, i64>,
        row_idx: PyReadonlyArray1<'py, i64>,
        val_re: PyReadonlyArray1<'py, f64>,
        val_im: PyReadonlyArray1<'py, f64>,
        lib_path: Option<&str>,
        blr_rel_tol: f64,
        enable_gpu: bool,
        ruiz_sweeps: usize,
        tol_backward: f64,
        max_ir_iters: usize,
        compression: &str,
        precision: &str,
    ) -> PyResult<Self> {
        let (comp_name, comp_code) =
            parse_compression_mode(compression).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (prec_name, prec_code) =
            parse_precision_mode(precision).map_err(pyo3::exceptions::PyValueError::new_err)?;
        if !tol_backward.is_finite() || tol_backward <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "tol_backward must be finite and > 0, got {tol_backward}"
            )));
        }
        if !blr_rel_tol.is_finite() || blr_rel_tol <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "blr_rel_tol must be finite and > 0, got {blr_rel_tol}"
            )));
        }
        if max_ir_iters < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "max_ir_iters must be >= 1, got {max_ir_iters}"
            )));
        }

        let info = probe_strumpack_rocm_core(lib_path);
        if !info.available {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "STRUMPACK ROCm backend unavailable ({}); refusing CPU-as-GPU fake.",
                info.reason
            )));
        }
        let resolved_path = info.library_path.ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("STRUMPACK library path missing")
        })?;
        if dim == 0 || dim > i32::MAX as usize {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dim must satisfy 1 <= dim <= {}, got {dim}",
                i32::MAX
            )));
        }
        let cp_slice = col_ptr.as_slice()?;
        let ri_slice = row_idx.as_slice()?;
        if cp_slice.len() != dim + 1 || cp_slice[0] != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "col_ptr must have length dim + 1 with col_ptr[0] == 0",
            ));
        }
        for w in cp_slice.windows(2) {
            if w[0] < 0 || w[1] < w[0] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "col_ptr must be non-negative and monotonically non-decreasing",
                ));
            }
        }
        if cp_slice[dim] != ri_slice.len() as i64 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "col_ptr[dim] must equal row_idx length",
            ));
        }
        for &r in ri_slice {
            if r < 0 || (r as usize) >= dim {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "row_idx entry {r} out of range 0..{dim}"
                )));
            }
        }
        let vr = val_re.as_slice()?;
        let vi = val_im.as_slice()?;
        if vr.len() != vi.len() || vr.len() != ri_slice.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "val_re, val_im, and row_idx lengths must match",
            ));
        }
        let cp_v: Vec<usize> = cp_slice.iter().map(|&v| v as usize).collect();
        let ri_v: Vec<usize> = ri_slice.iter().map(|&v| v as usize).collect();
        let vals: Vec<Complex64> = vr
            .iter()
            .zip(vi.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect();

        let orig_mat = CscSymComplex::new(dim, cp_v.clone(), ri_v.clone(), vals.clone())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let mut eq_mat = CscSymComplex::new(dim, cp_v, ri_v, vals)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let scaling_res = eq_mat.apply_ruiz_equilibration_in_place(ruiz_sweeps);

        let mut row_counts = vec![0usize; dim];
        for j in 0..dim {
            for &i in &eq_mat.row_idx[eq_mat.col_ptr[j]..eq_mat.col_ptr[j + 1]] {
                row_counts[i] += 1;
                if i != j {
                    row_counts[j] += 1;
                }
            }
        }
        let mut csr_ptr = vec![0i32; dim + 1];
        let mut nnz_checked: usize = 0;
        for i in 0..dim {
            nnz_checked = nnz_checked.checked_add(row_counts[i]).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Expanded CSR nnz overflow")
            })?;
            if nnz_checked > i32::MAX as usize {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Expanded CSR nnz ({nnz_checked}) exceeds i32::MAX ({})",
                    i32::MAX
                )));
            }
            csr_ptr[i + 1] = nnz_checked as i32;
        }
        let use_c128 = prec_code == STRUMPACK_DOUBLECOMPLEX;
        let mut csr_col = vec![0i32; nnz_checked];
        let mut csr_val_c32 = if use_c128 {
            Vec::new()
        } else {
            vec![Complex32::new(0.0, 0.0); nnz_checked]
        };
        let mut csr_val_c64 = if use_c128 {
            vec![Complex64::new(0.0, 0.0); nnz_checked]
        } else {
            Vec::new()
        };
        let mut cursor: Vec<usize> = csr_ptr[..dim].iter().map(|&v| v as usize).collect();
        for j in 0..dim {
            for idx in eq_mat.col_ptr[j]..eq_mat.col_ptr[j + 1] {
                let i = eq_mat.row_idx[idx];
                let v = eq_mat.values[idx];
                let pi = cursor[i];
                csr_col[pi] = j as i32;
                if use_c128 {
                    csr_val_c64[pi] = v;
                } else {
                    csr_val_c32[pi] = Complex32::new(v.re as f32, v.im as f32);
                }
                cursor[i] += 1;
                if i != j {
                    let pj = cursor[j];
                    csr_col[pj] = i as i32;
                    if use_c128 {
                        csr_val_c64[pj] = v;
                    } else {
                        csr_val_c32[pj] = Complex32::new(v.re as f32, v.im as f32);
                    }
                    cursor[j] += 1;
                }
            }
        }

        let lib = unsafe { Library::new(&resolved_path) }.map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to load STRUMPACK library: {e}"
            ))
        })?;
        let init_mt: InitMtFn = *unsafe { lib.get::<InitMtFn>(b"STRUMPACK_init_mt\0") }
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_init_mt: {e}")))?;
        let destroy_fn: DestroyFn = *unsafe { lib.get::<DestroyFn>(b"STRUMPACK_destroy\0") }
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_destroy: {e}")))?;
        let set_comp: SetCompressionFn =
            *unsafe { lib.get::<SetCompressionFn>(b"STRUMPACK_set_compression\0") }
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_set_compression: {e}")))?;
        let set_krylov: Option<SetKrylovSolverFn> = unsafe {
            lib.get::<SetKrylovSolverFn>(b"STRUMPACK_set_Krylov_solver\0")
                .ok()
                .map(|s| *s)
        };
        let set_rel_tol: Option<SetCompressionRelTolFn> = unsafe {
            lib.get::<SetCompressionRelTolFn>(b"STRUMPACK_set_compression_rel_tol\0")
                .ok()
                .map(|s| *s)
        };
        let set_csr: SetCsrMatrixFn =
            *unsafe { lib.get::<SetCsrMatrixFn>(b"STRUMPACK_set_csr_matrix\0") }
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_set_csr_matrix: {e}")))?;
        let reorder_fn: Option<ReorderFn> = unsafe {
            lib.get::<ReorderFn>(b"STRUMPACK_reorder\0")
                .ok()
                .map(|s| *s)
        };
        let factor_fn: FactorFn = *unsafe { lib.get::<FactorFn>(b"STRUMPACK_factor\0") }
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_factor: {e}")))?;
        let solve_fn: SolveFn = *unsafe { lib.get::<SolveFn>(b"STRUMPACK_solve\0") }
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Missing STRUMPACK_solve: {e}")))?;
        let enable_gpu_fn: Option<EnableGpuFn> = unsafe {
            lib.get::<EnableGpuFn>(b"STRUMPACK_enable_gpu\0")
                .ok()
                .map(|s| *s)
        };
        let disable_gpu_fn: Option<DisableGpuFn> = unsafe {
            lib.get::<DisableGpuFn>(b"STRUMPACK_disable_gpu\0")
                .ok()
                .map(|s| *s)
        };

        let mut s = StrumpackSparseSolver {
            solver: std::ptr::null_mut(),
            precision: prec_code,
            interface: STRUMPACK_MT,
        };
        let prog = CString::new("rfauto-helm").map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Invalid CString: {e}"))
        })?;
        let argv = [prog.as_ptr()];
        let n_i32 = dim as i32;

        let gpu_enabled_effective = unsafe {
            init_mt(&mut s, prec_code, STRUMPACK_MT, 1, argv.as_ptr(), 0);
            if s.solver.is_null() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "STRUMPACK_init_mt returned null solver handle",
                ));
            }
            apply_compression_policy(&s, comp_code, blr_rel_tol, set_comp, set_rel_tol);
            // Disable inner Krylov-IR so outer complex128 Ruiz-IR owns convergence.
            if let Some(f_krylov) = set_krylov {
                f_krylov(
                    StrumpackSparseSolver {
                        solver: s.solver,
                        precision: s.precision,
                        interface: s.interface,
                    },
                    STRUMPACK_DIRECT,
                );
            }
            let gpu_eff = match apply_gpu_policy(&s, enable_gpu, enable_gpu_fn, disable_gpu_fn) {
                Ok(v) => v,
                Err(msg) => {
                    destroy_fn(&mut s);
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(msg));
                }
            };
            let vals_ptr = if use_c128 {
                csr_val_c64.as_ptr() as *const c_void
            } else {
                csr_val_c32.as_ptr() as *const c_void
            };
            set_csr(
                StrumpackSparseSolver {
                    solver: s.solver,
                    precision: s.precision,
                    interface: s.interface,
                },
                &n_i32 as *const i32 as *const c_void,
                csr_ptr.as_ptr() as *const c_void,
                csr_col.as_ptr() as *const c_void,
                vals_ptr,
                1,
            );
            if let Some(f_reo) = reorder_fn {
                let rrc = f_reo(StrumpackSparseSolver {
                    solver: s.solver,
                    precision: s.precision,
                    interface: s.interface,
                });
                if rrc != 0 {
                    destroy_fn(&mut s);
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "STRUMPACK_reorder returned error code {rrc}"
                    )));
                }
            }
            let frc = factor_fn(StrumpackSparseSolver {
                solver: s.solver,
                precision: s.precision,
                interface: s.interface,
            });
            if frc != 0 {
                destroy_fn(&mut s);
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "STRUMPACK_factor returned error code {frc}"
                )));
            }
            gpu_eff
        };

        Ok(Self {
            _lib: lib,
            solver: s,
            destroy_fn,
            solve_fn,
            dim,
            orig_mat,
            scaling: scaling_res.diag,
            tol_backward,
            max_ir_iters,
            compression_name: comp_name.to_string(),
            precision_name: prec_name.to_string(),
            enable_gpu_requested: enable_gpu,
            gpu_enabled_effective,
            closed: false,
        })
    }

    /// Solve one or more RHS columns using the persistent factorized handle and outer FP64 IR.
    pub fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs_re: PyReadonlyArray2<'py, f64>,
        rhs_im: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.closed || self.solver.solver.is_null() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "StrumpackRocmFactorHandle is closed",
            ));
        }
        let dim = self.dim;
        let b_re_a = rhs_re.as_array();
        let b_im_a = rhs_im.as_array();
        let n_rhs = b_re_a.ncols();
        if b_re_a.nrows() != dim || b_im_a.nrows() != dim || b_im_a.ncols() != n_rhs {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rhs_re/rhs_im shape must be (dim, n_rhs)",
            ));
        }
        let b_re_buf: Vec<f64> = (0..n_rhs)
            .flat_map(|c| (0..dim).map(move |r| (r, c)))
            .map(|(r, c)| b_re_a[[r, c]])
            .collect();
        let b_im_buf: Vec<f64> = (0..n_rhs)
            .flat_map(|c| (0..dim).map(move |r| (r, c)))
            .map(|(r, c)| b_im_a[[r, c]])
            .collect();

        let solver_ptr_addr = self.solver.solver as usize;
        let solver_prec = self.solver.precision;
        let solver_iface = self.solver.interface;
        let solve_fn = self.solve_fn;
        let orig_mat = &self.orig_mat;
        let scaling = &self.scaling;
        let tol_backward = self.tol_backward;
        let max_ir_iters = self.max_ir_iters.max(1);

        let (x_re_flat, x_im_flat, worst_err, max_steps) = py.allow_threads(|| {
            run_outer_ir_loop(
                solver_ptr_addr,
                solver_prec,
                solver_iface,
                solve_fn,
                orig_mat,
                scaling,
                &b_re_buf,
                &b_im_buf,
                n_rhs,
                tol_backward,
                max_ir_iters,
            )
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
        })?;
        let converged = worst_err.is_finite() && worst_err <= tol_backward;
        let out = PyDict::new(py);
        out.set_item("x_re", PyArray1::from_vec(py, x_re_flat).reshape([dim, n_rhs])?)?;
        out.set_item("x_im", PyArray1::from_vec(py, x_im_flat).reshape([dim, n_rhs])?)?;
        out.set_item("rel_backward_error_inf", worst_err)?;
        out.set_item("converged", converged)?;
        out.set_item("ir_iters", max_steps)?;
        out.set_item("ir_steps", max_steps)?;
        out.set_item("compression", self.compression_name.as_str())?;
        out.set_item("precision", self.precision_name.as_str())?;
        out.set_item("enable_gpu_requested", self.enable_gpu_requested)?;
        out.set_item("gpu_enabled_effective", self.gpu_enabled_effective)?;
        out.set_item("backend", "strumpack_rocm")?;
        Ok(out)
    }

    pub fn close(&mut self) {
        if !self.closed && !self.solver.solver.is_null() {
            unsafe { (self.destroy_fn)(&mut self.solver) };
            self.solver.solver = std::ptr::null_mut();
        }
        self.closed = true;
    }
}

impl Drop for StrumpackRocmFactorHandle {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct MockState {
        enable_calls: usize,
        disable_calls: usize,
        use_gpu: bool,
        compression: c_int,
        rel_tol_calls: Vec<f64>,
        solve_scale: f64,
        solve_calls: usize,
    }

    thread_local! {
        static MOCK: RefCell<MockState> = RefCell::new(MockState::default());
    }

    unsafe extern "C" fn mock_enable_gpu(_s: StrumpackSparseSolver) {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.enable_calls += 1;
            st.use_gpu = true;
        });
    }

    unsafe extern "C" fn mock_disable_gpu(_s: StrumpackSparseSolver) {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.disable_calls += 1;
            st.use_gpu = false;
        });
    }

    unsafe extern "C" fn mock_set_comp(_s: StrumpackSparseSolver, c: c_int) {
        MOCK.with(|m| m.borrow_mut().compression = c);
    }

    unsafe extern "C" fn mock_set_rel_tol(_s: StrumpackSparseSolver, tol: c_double) {
        MOCK.with(|m| m.borrow_mut().rel_tol_calls.push(tol));
    }

    // Diagonal solve mock for A = diag(2+0j, 4+0j): exact inverse scaled by `solve_scale`.
    unsafe extern "C" fn mock_solve_diag(
        s: StrumpackSparseSolver,
        b: *const c_void,
        x: *mut c_void,
        _use_init: c_int,
    ) -> c_int {
        let scale = MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.solve_calls += 1;
            st.solve_scale
        });
        let diag = [2.0_f64, 4.0_f64];
        if s.precision == STRUMPACK_DOUBLECOMPLEX {
            let bp = b as *const Complex64;
            let xp = x as *mut Complex64;
            for (i, &d) in diag.iter().enumerate() {
                *xp.add(i) = (*bp.add(i)) * (scale / d);
            }
        } else {
            let bp = b as *const Complex32;
            let xp = x as *mut Complex32;
            for (i, &d) in diag.iter().enumerate() {
                *xp.add(i) = (*bp.add(i)) * ((scale / d) as f32);
            }
        }
        0
    }

    #[test]
    fn test_strumpack_probe_missing_lib_honest_interface_only() {
        let info = probe_strumpack_rocm_core(Some("__nonexistent_strumpack_9070xt__.so"));
        assert!(!info.available);
        assert!(info.interface_only);
        assert!(!info.has_disable_gpu_symbol);
        assert!(info.library_path.is_none());
    }

    #[test]
    fn test_linux_soname_8_1_present() {
        let cands = candidate_library_names_for_os(None, "linux");
        assert!(cands.contains(&"libstrumpack.so.8.1".to_string()));
        assert!(cands.contains(&"libstrumpack.so".to_string()));
    }

    #[test]
    fn test_parse_compression_and_precision() {
        assert_eq!(parse_compression_mode("none").unwrap(), ("none", STRUMPACK_NONE));
        assert_eq!(parse_compression_mode("BLR").unwrap(), ("blr", STRUMPACK_BLR));
        assert_eq!(parse_compression_mode("hss").unwrap(), ("hss", STRUMPACK_HSS));
        assert!(parse_compression_mode("hodlr").is_err());

        assert_eq!(
            parse_precision_mode("complex128").unwrap(),
            ("complex128", STRUMPACK_DOUBLECOMPLEX)
        );
        assert_eq!(
            parse_precision_mode("COMPLEX64").unwrap(),
            ("complex64", STRUMPACK_FLOATCOMPLEX)
        );
        assert!(parse_precision_mode("fp16").is_err());
    }

    #[test]
    fn test_gpu_policy_calls_disable_and_rejects_missing_disable() {
        let mut dummy = 0u8;
        let s = StrumpackSparseSolver {
            solver: &mut dummy as *mut u8 as *mut c_void,
            precision: STRUMPACK_DOUBLECOMPLEX,
            interface: STRUMPACK_MT,
        };
        MOCK.with(|m| {
            *m.borrow_mut() = MockState {
                use_gpu: true,
                ..MockState::default()
            }
        });
        let eff_off =
            apply_gpu_policy(&s, false, Some(mock_enable_gpu), Some(mock_disable_gpu)).unwrap();
        assert!(!eff_off);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.disable_calls, 1);
            assert!(!st.use_gpu);
        });

        let eff_on =
            apply_gpu_policy(&s, true, Some(mock_enable_gpu), Some(mock_disable_gpu)).unwrap();
        assert!(eff_on);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.enable_calls, 1);
            assert!(st.use_gpu);
        });

        // Missing disable_gpu when enable_gpu is present must fail loudly.
        let err = apply_gpu_policy(&s, false, Some(mock_enable_gpu), None).unwrap_err();
        assert!(err.contains("STRUMPACK_disable_gpu"));

        // Pure-CPU library (neither symbol) allows enable_gpu=false honestly.
        let eff_cpu = apply_gpu_policy(&s, false, None, None).unwrap();
        assert!(!eff_cpu);
    }

    #[test]
    fn test_compression_policy_defaults_none_skips_rel_tol() {
        let mut dummy = 0u8;
        let s = StrumpackSparseSolver {
            solver: &mut dummy as *mut u8 as *mut c_void,
            precision: STRUMPACK_DOUBLECOMPLEX,
            interface: STRUMPACK_MT,
        };
        MOCK.with(|m| *m.borrow_mut() = MockState::default());
        apply_compression_policy(&s, STRUMPACK_NONE, 1e-4, mock_set_comp, Some(mock_set_rel_tol));
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.compression, STRUMPACK_NONE);
            assert!(st.rel_tol_calls.is_empty());
        });

        apply_compression_policy(&s, STRUMPACK_BLR, 2e-4, mock_set_comp, Some(mock_set_rel_tol));
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.compression, STRUMPACK_BLR);
            assert_eq!(st.rel_tol_calls, vec![2e-4]);
        });
    }

    #[test]
    fn test_ir_loop_refreshes_final_residual_and_uses_1based_iters() {
        let mat = CscSymComplex::new(
            2,
            vec![0, 1, 2],
            vec![0, 1],
            vec![Complex64::new(2.0, 0.0), Complex64::new(4.0, 0.0)],
        )
        .unwrap();
        let scaling = vec![1.0, 1.0];
        let b_re = vec![2.0, 8.0];
        let b_im = vec![0.0, 0.0];

        // Case 1: exact c128 solve with max_ir_iters=1 -> fresh residual <= 1e-13, ir_iters=1.
        MOCK.with(|m| {
            *m.borrow_mut() = MockState {
                solve_scale: 1.0,
                ..MockState::default()
            }
        });
        let (x_re, x_im, err1, steps1) = run_outer_ir_loop(
            1,
            STRUMPACK_DOUBLECOMPLEX,
            STRUMPACK_MT,
            mock_solve_diag,
            &mat,
            &scaling,
            &b_re,
            &b_im,
            1,
            1e-10,
            1,
        )
        .unwrap();
        assert_eq!(steps1, 1);
        assert!(err1 <= 1e-13, "expected <= 1e-13, got {err1}");
        assert!((x_re[0] - 1.0).abs() < 1e-13 && (x_re[1] - 2.0).abs() < 1e-13);
        assert!(x_im[0].abs() < 1e-13 && x_im[1].abs() < 1e-13);

        // Case 2: halving residual each step, max_ir_iters=3 -> ir_iters=3, residual=0.125.
        MOCK.with(|m| {
            *m.borrow_mut() = MockState {
                solve_scale: 0.5,
                ..MockState::default()
            }
        });
        let (_, _, err3, steps3) = run_outer_ir_loop(
            1,
            STRUMPACK_FLOATCOMPLEX,
            STRUMPACK_MT,
            mock_solve_diag,
            &mat,
            &scaling,
            &b_re,
            &b_im,
            1,
            1e-10,
            3,
        )
        .unwrap();
        assert_eq!(steps3, 3);
        assert!((err3 - 0.125).abs() < 1e-6, "expected ~0.125, got {err3}");
        MOCK.with(|m| assert_eq!(m.borrow().solve_calls, 3));

        // Case 3: zero RHS converges in 0 solves.
        let (zx_re, _, zerr, zsteps) = run_outer_ir_loop(
            1,
            STRUMPACK_DOUBLECOMPLEX,
            STRUMPACK_MT,
            mock_solve_diag,
            &mat,
            &scaling,
            &[0.0, 0.0],
            &[0.0, 0.0],
            1,
            1e-10,
            3,
        )
        .unwrap();
        assert_eq!(zsteps, 0);
        assert_eq!(zerr, 0.0);
        assert_eq!(zx_re, vec![0.0, 0.0]);
    }
}
