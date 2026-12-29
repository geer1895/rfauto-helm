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
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

struct OocGlobalEnv {
    active_pools: usize,
    orig_cfg_path: Option<String>,
    orig_cfg_file_name: Option<String>,
}

static OOC_ENV_STATE: Mutex<OocGlobalEnv> = Mutex::new(OocGlobalEnv {
    active_pools: 0,
    orig_cfg_path: None,
    orig_cfg_file_name: None,
});
static OOC_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

type PardisoInitFn = unsafe extern "C" fn(*mut *mut c_void, *const i32, *mut i32);

type Pardiso64Fn = unsafe extern "C" fn(
    *mut *mut c_void, // pt
    *const i64,        // maxfct
    *const i64,        // mnum
    *const i64,        // mtype
    *const i64,        // phase
    *const i64,        // n
    *const c_void,     // a
    *const i64,        // ia
    *const i64,        // ja
    *mut i64,          // perm
    *const i64,        // nrhs
    *mut i64,          // iparm
    *const i64,        // msglvl
    *mut c_void,       // b
    *mut c_void,       // x
    *mut i64,          // error
);

/// Dynamically probe whether an Intel oneMKL shared library exports 64-bit `pardiso_64`.
/// Strictly non-panicking: returns `false` when the library or symbol is absent.
#[pyfunction]
pub fn has_pardiso_64(lib_path: &str) -> bool {
    let Ok(lib) = (unsafe { Library::new(lib_path) }) else {
        return false;
    };
    let ok_64 = unsafe { lib.get::<Pardiso64Fn>(b"pardiso_64\0") }.is_ok();
    let ok_init = unsafe { lib.get::<PardisoInitFn>(b"pardisoinit\0") }.is_ok();
    ok_64 && ok_init
}

type OocEnvState = Option<PathBuf>;

/// Convert a Windows path to its 8.3 ASCII short form via Win32 `GetShortPathNameW`, if available.
#[cfg(windows)]
fn to_windows_ascii_short_path(path: &std::path::Path) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    extern "system" {
        fn GetShortPathNameW(lpszLongPath: *const u16, lpszShortPath: *mut u16, cchBuffer: u32) -> u32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let needed = unsafe { GetShortPathNameW(wide.as_ptr(), std::ptr::null_mut(), 0) };
    if needed == 0 {
        return None;
    }
    let mut buf = vec![0u16; needed as usize];
    let written = unsafe { GetShortPathNameW(wide.as_ptr(), buf.as_mut_ptr(), needed) };
    if written == 0 || written >= needed {
        return None;
    }
    buf.truncate(written as usize);
    let candidate = PathBuf::from(OsString::from_wide(&buf));
    if candidate.to_string_lossy().is_ascii() {
        Some(candidate)
    } else {
        None
    }
}

/// Write an isolated temporary `pardiso_ooc.cfg` inside a unique per-pool subdir of `ooc_dir`.
///
/// Hardened for Windows non-ASCII / Chinese user or project paths: attempts Win32
/// `GetShortPathNameW` 8.3 ASCII conversion first, then falls back to an ASCII-safe temp
/// directory, failing loudly if no ASCII writable directory is available.
fn configure_ooc_env(
    ooc_mode: i64,
    ooc_dir: Option<&str>,
    ooc_max_core_mb: i64,
) -> Result<OocEnvState, String> {
    if ooc_mode == 0 {
        return Ok(None);
    }
    let mut state = OOC_ENV_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let base_dir = match ooc_dir {
        Some(s) if !s.trim().is_empty() => PathBuf::from(s.trim()),
        _ => std::env::temp_dir().join("rfauto_helm_pardiso_ooc"),
    };
    let seq = OOC_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let raw_dir_path = base_dir.join(format!("pool_{}_{}", std::process::id(), seq));
    std::fs::create_dir_all(&raw_dir_path)
        .map_err(|e| format!("Failed to create OOC scratch dir {raw_dir_path:?}: {e}"))?;

    let dir_path = if raw_dir_path.to_string_lossy().is_ascii() {
        raw_dir_path
    } else {
        #[cfg(windows)]
        let resolved: Option<PathBuf> = to_windows_ascii_short_path(&raw_dir_path);
        #[cfg(not(windows))]
        let resolved: Option<PathBuf> = None;
        if let Some(short_p) = resolved {
            short_p
        } else {
            // Remove the unusable non-ASCII empty subdir and try ASCII-safe temp candidates
            let _ = std::fs::remove_dir(&raw_dir_path);
            let mut candidates: Vec<PathBuf> = vec![std::env::temp_dir()];
            #[cfg(windows)]
            {
                if let Ok(pub_dir) = std::env::var("PUBLIC") {
                    candidates.push(PathBuf::from(pub_dir));
                }
                if let Ok(sys_root) = std::env::var("SystemRoot").or_else(|_| std::env::var("WINDIR")) {
                    candidates.push(PathBuf::from(sys_root).join("Temp"));
                }
            }
            #[cfg(not(windows))]
            {
                candidates.push(PathBuf::from("/tmp"));
            }
            let mut picked: Option<PathBuf> = None;
            for cand_root in candidates {
                let cand = cand_root
                    .join("rfauto_helm_pardiso_ooc")
                    .join(format!("pool_{}_{}", std::process::id(), seq));
                if !cand.to_string_lossy().is_ascii() {
                    continue;
                }
                if std::fs::create_dir_all(&cand).is_ok() {
                    picked = Some(cand);
                    break;
                }
            }
            picked.ok_or_else(|| {
                format!(
                    "MKL PARDISO OOC path {raw_dir_path:?} contains non-ASCII characters and no writable ASCII fallback temp directory was found"
                )
            })?
        }
    };

    let cfg_file_name = "pardiso_ooc.cfg";
    let cfg_path = dir_path.join(cfg_file_name);
    let data_prefix = dir_path
        .join("ooc_factor")
        .to_string_lossy()
        .replace('\\', "/");
    let cfg_dir_str = dir_path.to_string_lossy().replace('\\', "/");
    let cfg_content = format!(
        "MKL_PARDISO_OOC_PATH = {data_prefix}\nMKL_PARDISO_OOC_MAX_CORE_SIZE = {}\nMKL_PARDISO_OOC_KEEP_FILE = 0\n",
        ooc_max_core_mb.max(16),
    );
    std::fs::write(&cfg_path, cfg_content)
        .map_err(|e| format!("Failed to write OOC cfg {cfg_path:?}: {e}"))?;

    if state.active_pools == 0 {
        state.orig_cfg_path = std::env::var("MKL_PARDISO_OOC_CFG_PATH").ok();
        state.orig_cfg_file_name = std::env::var("MKL_PARDISO_OOC_CFG_FILE_NAME").ok();
    }
    state.active_pools += 1;
    // Intel oneMKL reads <MKL_PARDISO_OOC_CFG_PATH>/<MKL_PARDISO_OOC_CFG_FILE_NAME>.
    std::env::set_var("MKL_PARDISO_OOC_CFG_PATH", &cfg_dir_str);
    std::env::set_var("MKL_PARDISO_OOC_CFG_FILE_NAME", cfg_file_name);
    Ok(Some(cfg_path))
}

/// Restore environment variables modified for MKL PARDISO OOC (refcounted) and remove scratch dir.
fn restore_ooc_env(cfg_path: &mut Option<PathBuf>) {
    if let Some(p) = cfg_path.take() {
        let mut state = OOC_ENV_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = std::fs::remove_file(&p);
        if let Some(parent) = p.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
        if state.active_pools > 0 {
            state.active_pools -= 1;
            if state.active_pools == 0 {
                match state.orig_cfg_path.take() {
                    Some(v) => std::env::set_var("MKL_PARDISO_OOC_CFG_PATH", v),
                    None => std::env::remove_var("MKL_PARDISO_OOC_CFG_PATH"),
                }
                match state.orig_cfg_file_name.take() {
                    Some(v) => std::env::set_var("MKL_PARDISO_OOC_CFG_FILE_NAME", v),
                    None => std::env::remove_var("MKL_PARDISO_OOC_CFG_FILE_NAME"),
                }
            }
        }
    }
}

/// 64-bit (`i64` index) Intel oneMKL `pardiso_64` symbolic pool with Out-of-Core (OOC) support.
///
/// Lifts the 32-bit `2.14e9 nnz` indexing ceiling and supports `ooc_mode` (`iparm[59] = 0/1/2`)
/// with an isolated scratch directory. Strictly honors Iron Rule 1 (`iparm[11] = 2` for non-conjugate
/// `A^T` on unsymmetric `mtype = 13`).
#[pyclass(unsendable)]
pub struct RustMklSymbolicPool64 {
    _lib: Library,
    pardiso_64: Pardiso64Fn,
    pt: [usize; 64],
    iparm: [i64; 64],
    mtype: i64,
    n: i64,
    maxfct: i64,
    is_sym: bool,
    is_c32: bool,
    ooc_mode: i64,
    ia: Vec<i64>,
    ja: Vec<i64>,
    perm: Vec<i64>,
    next_slot: i64,
    free_slots: Vec<i64>,
    slot_vals_c64: Vec<Vec<[f64; 2]>>,
    slot_vals_c32: Vec<Vec<[f32; 2]>>,
    ooc_cfg_path: Option<PathBuf>,
    closed: bool,
}

impl Drop for RustMklSymbolicPool64 {
    fn drop(&mut self) {
        self.close_internal();
    }
}

impl RustMklSymbolicPool64 {
    fn close_internal(&mut self) {
        if self.closed {
            return;
        }
        let phase = -1i64;
        let mnum = 1i64;
        let nrhs = 0i64;
        let msglvl = 0i64;
        let mut err = 0i64;
        unsafe {
            (self.pardiso_64)(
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
        self.free_slots.clear();
        restore_ooc_env(&mut self.ooc_cfg_path);
        self.closed = true;
    }

    fn solve_slot_colmajor(
        &mut self,
        mnum: i64,
        b_re: &[f64],
        b_im: &[f64],
        nrhs: usize,
        transpose: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if self.closed {
            return Err("RustMkl64 pool is already closed".to_string());
        }
        if mnum < 1 || mnum >= self.next_slot {
            return Err(format!(
                "Invalid mnum={mnum}: must satisfy 1 <= mnum < {}",
                self.next_slot
            ));
        }
        let idx = (mnum - 1) as usize;
        if self.free_slots.contains(&mnum) {
            return Err(format!("Slot mnum={mnum} has been released"));
        }
        let is_empty_slot = if self.is_c32 {
            idx >= self.slot_vals_c32.len() || self.slot_vals_c32[idx].is_empty()
        } else {
            idx >= self.slot_vals_c64.len() || self.slot_vals_c64[idx].is_empty()
        };
        if is_empty_slot {
            return Err(format!("Slot mnum={mnum} has been released or is empty"));
        }
        let n = self.n as usize;
        if b_re.len() != n * nrhs || b_im.len() != n * nrhs {
            return Err("RHS length mismatch in solve_slot_colmajor".to_string());
        }
        let phase = 33i64;
        let nrhs_i = nrhs as i64;
        let msglvl = 0i64;
        let mut err = 0i64;
        // Iron Rule 1: iparm[11] = 2 => strict non-conjugate transpose A^T (NEVER 1 = A^H!)
        self.iparm[11] = if self.is_sym {
            0
        } else if transpose {
            2
        } else {
            0
        };
        self.iparm[7] = 0;

        if self.is_c32 {
            if idx >= self.slot_vals_c32.len() {
                return Err(format!("Slot index {idx} out of bounds for c32 pool"));
            }
            let mut b_buf: Vec<[f32; 2]> = b_re
                .iter()
                .zip(b_im.iter())
                .map(|(&r, &i)| [r as f32, i as f32])
                .collect();
            let mut x_buf = vec![[0.0f32; 2]; n * nrhs];
            let a_ptr = self.slot_vals_c32[idx].as_ptr() as *const c_void;
            unsafe {
                (self.pardiso_64)(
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
                return Err(format!("RustMkl64 phase=33 failed err={err}"));
            }
            Ok((
                x_buf.iter().map(|v| v[0] as f64).collect(),
                x_buf.iter().map(|v| v[1] as f64).collect(),
            ))
        } else {
            if idx >= self.slot_vals_c64.len() {
                return Err(format!("Slot index {idx} out of bounds for c64 pool"));
            }
            let mut b_buf: Vec<[f64; 2]> = b_re
                .iter()
                .zip(b_im.iter())
                .map(|(&r, &i)| [r, i])
                .collect();
            let mut x_buf = vec![[0.0f64; 2]; n * nrhs];
            let a_ptr = self.slot_vals_c64[idx].as_ptr() as *const c_void;
            unsafe {
                (self.pardiso_64)(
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
                return Err(format!("RustMkl64 phase=33 failed err={err}"));
            }
            Ok((
                x_buf.iter().map(|v| v[0]).collect(),
                x_buf.iter().map(|v| v[1]).collect(),
            ))
        }
    }
}

#[pymethods]
impl RustMklSymbolicPool64 {
    #[new]
    #[pyo3(signature = (lib_path, n, ia_0based, ja_0based, is_complex_symmetric = true, precision = "complex128", maxfct = 32, ooc_mode = 0, ooc_dir = None, ooc_max_core_mb = 2000))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lib_path: &str,
        n: usize,
        ia_0based: PyReadonlyArray1<'_, i64>,
        ja_0based: PyReadonlyArray1<'_, i64>,
        is_complex_symmetric: bool,
        precision: &str,
        maxfct: i64,
        ooc_mode: i64,
        ooc_dir: Option<&str>,
        ooc_max_core_mb: i64,
    ) -> PyResult<Self> {
        if n == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("n must be >= 1"));
        }
        if !(0..=2).contains(&ooc_mode) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ooc_mode must be 0 (IC), 1 (auto IC/OOC), or 2 (forced OOC); got {ooc_mode}"
            )));
        }
        if maxfct < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err("maxfct must be >= 1"));
        }
        let ia = ia_0based.as_slice()?.to_vec();
        let ja = ja_0based.as_slice()?.to_vec();
        if ia.len() != n + 1 || ia[0] != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid CSR ia: expected length {} starting at 0, got len={} ia[0]={}",
                n + 1,
                ia.len(),
                ia.first().copied().unwrap_or(-1)
            )));
        }
        for i in 0..n {
            if ia[i] < 0 || ia[i + 1] < ia[i] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "CSR ia must be non-negative and non-decreasing",
                ));
            }
        }
        if (ia[n] as usize) != ja.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "CSR ia[n]={} does not match ja.len()={}",
                ia[n],
                ja.len()
            )));
        }
        for &col in &ja {
            if col < 0 || (col as usize) >= n {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "CSR column index {col} out of range 0..{n}"
                )));
            }
        }
        let lib = unsafe { Library::new(lib_path) }.map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Load MKL failed: {e}"))
        })?;
        let pardiso_init: PardisoInitFn = unsafe {
            *lib.get::<PardisoInitFn>(b"pardisoinit\0").map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("pardisoinit missing: {e}"))
            })?
        };
        let pardiso_64: Pardiso64Fn = unsafe {
            *lib.get::<Pardiso64Fn>(b"pardiso_64\0").map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("pardiso_64 missing: {e}"))
            })?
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

        let mut ooc_cfg_path =
            configure_ooc_env(ooc_mode, ooc_dir, ooc_max_core_mb)
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        let mtype32 = if is_complex_symmetric { 6i32 } else { 13i32 };
        let mtype = mtype32 as i64;
        let mut pt = [0usize; 64];
        let mut iparm32 = [0i32; 64];
        unsafe {
            pardiso_init(
                pt.as_mut_ptr() as *mut *mut c_void,
                &mtype32,
                iparm32.as_mut_ptr(),
            );
        }
        let mut iparm = [0i64; 64];
        for i in 0..64 {
            iparm[i] = iparm32[i] as i64;
        }
        iparm[0] = 1;
        iparm[1] = 3; // Parallel nested dissection
        iparm[7] = 0;
        iparm[9] = if is_c32 { 8 } else { 13 };
        iparm[11] = 0;
        iparm[27] = if is_c32 { 1 } else { 0 };
        iparm[34] = 1; // 0-based indexing
        iparm[59] = ooc_mode; // 0 = IC, 1 = auto IC/OOC, 2 = forced OOC
        if !is_complex_symmetric {
            iparm[10] = 0;
            iparm[12] = 0;
        }

        let mut perm = vec![0i64; n.max(1)];
        let n_i = n as i64;
        let mnum = 1i64;
        let phase = 11i64;
        let nrhs = 0i64;
        let msglvl = 0i64;
        let mut err = 0i64;

        if is_c32 {
            let a_dummy = vec![[1.0f32, 0.0f32]; ja.len()];
            unsafe {
                pardiso_64(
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
                pardiso_64(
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
            let phase_rel = -1i64;
            let mut err_rel = 0i64;
            unsafe {
                (pardiso_64)(
                    pt.as_mut_ptr() as *mut *mut c_void,
                    &maxfct,
                    &mnum,
                    &mtype,
                    &phase_rel,
                    &n_i,
                    std::ptr::null(),
                    ia.as_ptr(),
                    ja.as_ptr(),
                    perm.as_mut_ptr(),
                    &nrhs,
                    iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err_rel,
                );
            }
            restore_ooc_env(&mut ooc_cfg_path);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "RustMkl64 phase=11 failed err={err}"
            )));
        }

        Ok(Self {
            _lib: lib,
            pardiso_64,
            pt,
            iparm,
            mtype,
            n: n_i,
            maxfct,
            is_sym: is_complex_symmetric,
            is_c32,
            ooc_mode,
            ia,
            ja,
            perm,
            next_slot: 1,
            free_slots: Vec::new(),
            slot_vals_c64: Vec::new(),
            slot_vals_c32: Vec::new(),
            ooc_cfg_path,
            closed: false,
        })
    }

    pub fn has_capacity(&self) -> bool {
        !self.closed && (!self.free_slots.is_empty() || self.next_slot <= self.maxfct)
    }

    pub fn uses_i64(&self) -> bool {
        true
    }

    pub fn ooc_mode(&self) -> i64 {
        self.ooc_mode
    }

    pub fn active_slot_count(&self) -> usize {
        let total = if self.is_c32 {
            self.slot_vals_c32.iter().filter(|v| !v.is_empty()).count()
        } else {
            self.slot_vals_c64.iter().filter(|v| !v.is_empty()).count()
        };
        total
    }

    /// Release numerical factor memory for slot `mnum` via `pardiso_64(phase=0)` while
    /// preserving the `phase=11` symbolic analysis, clearing stored matrix values and
    /// returning `mnum` to the free-slot pool for zero-leak reuse.
    pub fn release_slot(&mut self, mnum: i64) -> PyResult<()> {
        if self.closed {
            return Ok(());
        }
        if mnum < 1 || mnum >= self.next_slot {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid mnum={mnum}: must satisfy 1 <= mnum < {}",
                self.next_slot
            )));
        }
        let idx = (mnum - 1) as usize;
        let already_free = if self.is_c32 {
            idx >= self.slot_vals_c32.len() || self.slot_vals_c32[idx].is_empty()
        } else {
            idx >= self.slot_vals_c64.len() || self.slot_vals_c64[idx].is_empty()
        };
        if already_free {
            return Ok(());
        }
        let phase = 0i64;
        let nrhs = 0i64;
        let msglvl = 0i64;
        let mut err = 0i64;
        unsafe {
            (self.pardiso_64)(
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
        if self.is_c32 {
            self.slot_vals_c32[idx].clear();
            self.slot_vals_c32[idx].shrink_to_fit();
        } else {
            self.slot_vals_c64[idx].clear();
            self.slot_vals_c64[idx].shrink_to_fit();
        }
        if !self.free_slots.contains(&mnum) {
            self.free_slots.push(mnum);
        }
        if err != 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "RustMkl64 phase=0 release_slot({mnum}) failed err={err}"
            )));
        }
        Ok(())
    }

    pub fn peak_mem_kb(&self) -> i64 {
        // iparm[14] = peak analysis memory (KB), iparm[16] = factor memory (KB)
        self.iparm[14].max(self.iparm[15] + self.iparm[16])
    }

    /// Factorize CSR values into a free or new 64-bit slot (`phase=22` ONLY, GIL-free).
    pub fn factorize_values(
        &mut self,
        py: Python<'_>,
        val_re: PyReadonlyArray1<'_, f64>,
        val_im: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<i64> {
        if self.closed || (self.free_slots.is_empty() && self.next_slot > self.maxfct) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Pool64 closed or full",
            ));
        }
        let vr = val_re.as_slice()?.to_vec();
        let vi = val_im.as_slice()?.to_vec();
        if vr.len() != self.ja.len() || vi.len() != self.ja.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "val_re/val_im lengths ({}, {}) must match nnz={}",
                vr.len(),
                vi.len(),
                self.ja.len()
            )));
        }
        let reused = self.free_slots.pop();
        let mnum = reused.unwrap_or(self.next_slot);
        let phase = 22i64;
        let nrhs = 0i64;
        let msglvl = 0i64;
        let mut err = 0i64;

        if self.is_c32 {
            let buf: Vec<[f32; 2]> = vr
                .iter()
                .zip(vi.iter())
                .map(|(&r, &i)| [r as f32, i as f32])
                .collect();
            py.allow_threads(|| unsafe {
                (self.pardiso_64)(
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
                if reused.is_some() {
                    self.free_slots.push(mnum);
                }
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "RustMkl64 phase=22 failed err={err}"
                )));
            }
            if reused.is_some() {
                self.slot_vals_c32[(mnum - 1) as usize] = buf;
            } else {
                self.slot_vals_c32.push(buf);
                self.next_slot += 1;
            }
        } else {
            let buf: Vec<[f64; 2]> = vr.iter().zip(vi.iter()).map(|(&r, &i)| [r, i]).collect();
            py.allow_threads(|| unsafe {
                (self.pardiso_64)(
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
                if reused.is_some() {
                    self.free_slots.push(mnum);
                }
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "RustMkl64 phase=22 failed err={err}"
                )));
            }
            if reused.is_some() {
                self.slot_vals_c64[(mnum - 1) as usize] = buf;
            } else {
                self.slot_vals_c64.push(buf);
                self.next_slot += 1;
            }
        }
        Ok(mnum)
    }

    /// Solve one 64-bit slot on `(n, nrhs)` RHS (strict non-conjugate `A^T` for transpose).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (mnum, b_re, b_im, transpose = false))]
    pub fn solve_slot_f<'py>(
        &mut self,
        py: Python<'py>,
        mnum: i64,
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

/// Extract dense complex-symmetric `m x m` Schur complement via dynamic Intel oneMKL
/// `pardiso_64` (`mtype = 6`, upper-triangular CSR/CSC, `iparm[35] = 2` native Schur export).
///
/// Strictly runtime-loaded via `libloading`; returns `Err(...)` without panicking if MKL is
/// unavailable so callers automatically fall back to pure-Rust `faer::sparse`.
pub fn extract_schur_mkl64_sym(
    lib_path: &str,
    a_sym: &crate::csc_ruiz::CscSymComplex,
    n_schur: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n_schur == 0 || n_schur > a_sym.dim {
        return Err(format!("Invalid n_schur={n_schur} for dim={}", a_sym.dim));
    }
    let lib = unsafe { Library::new(lib_path) }
        .map_err(|e| format!("Failed to load MKL library {lib_path:?}: {e}"))?;
    let pardiso_64: Pardiso64Fn = unsafe {
        *lib.get::<Pardiso64Fn>(b"pardiso_64\0")
            .map_err(|e| format!("Missing pardiso_64 symbol: {e}"))?
    };
    let pardisoinit: PardisoInitFn = unsafe {
        *lib.get::<PardisoInitFn>(b"pardisoinit\0")
            .map_err(|e| format!("Missing pardisoinit symbol: {e}"))?
    };

    // Convert upper-triangular CSC (col j, row i <= j) into upper-triangular CSR (row i, col j >= i)
    // Guarantee an explicit diagonal (i, i) in every row (inserting 0+0j if absent) for MKL mtype=6.
    let n = a_sym.dim;
    let mut row_counts = vec![0usize; n];
    let mut has_diag = vec![false; n];
    for j in 0..n {
        for &i in &a_sym.row_idx[a_sym.col_ptr[j]..a_sym.col_ptr[j + 1]] {
            row_counts[i] += 1;
            if i == j {
                has_diag[i] = true;
            }
        }
    }
    for i in 0..n {
        if !has_diag[i] {
            row_counts[i] += 1;
        }
    }
    let mut ia = vec![0i64; n + 1];
    for i in 0..n {
        ia[i + 1] = ia[i] + (row_counts[i] as i64);
    }
    let nnz = ia[n] as usize;
    let mut ja = vec![0i64; nnz];
    let mut a_vals = vec![[0.0_f64; 2]; nnz];
    let mut cursor: Vec<usize> = ia[..n].iter().map(|&v| v as usize).collect();
    for i in 0..n {
        if !has_diag[i] {
            let pos = cursor[i];
            ja[pos] = i as i64;
            a_vals[pos] = [0.0, 0.0];
            cursor[i] += 1;
        }
    }
    for j in 0..n {
        for idx in a_sym.col_ptr[j]..a_sym.col_ptr[j + 1] {
            let i = a_sym.row_idx[idx];
            let pos = cursor[i];
            ja[pos] = j as i64;
            let z = a_sym.values[idx];
            a_vals[pos] = [z.re, z.im];
            cursor[i] += 1;
        }
    }

    let mut pt = [0usize; 64];
    let mut iparm32 = [0i32; 64];
    let mtype32 = 6i32; // Complex-symmetric (A^T = A)
    unsafe {
        pardisoinit(
            pt.as_mut_ptr() as *mut *mut c_void,
            &mtype32,
            iparm32.as_mut_ptr(),
        );
    }
    let mut iparm = [0i64; 64];
    for k in 0..64 {
        iparm[k] = i64::from(iparm32[k]);
    }
    iparm[0] = 1; // Use non-default iparm
    iparm[1] = 3; // Parallel nested dissection
    iparm[9] = 8; // Pivot perturbation 1e-8 for complex-symmetric indefinite
    iparm[34] = 1; // 0-based C indexing
    iparm[35] = 2; // Return dense Schur complement for trailing perm[i] == 1 DOFs

    let n_int = n - n_schur;
    let mut perm = vec![0i64; n];
    for p in perm.iter_mut().skip(n_int) {
        *p = 1;
    }

    let maxfct = 1i64;
    let mnum = 1i64;
    let mtype = 6i64;
    let n_i64 = n as i64;
    let nrhs = 0i64;
    let msglvl = 0i64;
    let mut err = 0i64;
    let mut schur_buf = vec![[0.0_f64; 2]; n_schur * n_schur];

    // Phase 12: symbolic + numerical factorization producing dense Schur complement in x (= schur_buf)
    let phase12 = 12i64;
    unsafe {
        pardiso_64(
            pt.as_mut_ptr() as *mut *mut c_void,
            &maxfct,
            &mnum,
            &mtype,
            &phase12,
            &n_i64,
            a_vals.as_ptr() as *const c_void,
            ia.as_ptr(),
            ja.as_ptr(),
            perm.as_mut_ptr(),
            &nrhs,
            iparm.as_mut_ptr(),
            &msglvl,
            std::ptr::null_mut(),
            schur_buf.as_mut_ptr() as *mut c_void,
            &mut err,
        );
    }

    // Always release PARDISO internal memory (phase = -1)
    let phase_rel = -1i64;
    let mut err_rel = 0i64;
    unsafe {
        pardiso_64(
            pt.as_mut_ptr() as *mut *mut c_void,
            &maxfct,
            &mnum,
            &mtype,
            &phase_rel,
            &n_i64,
            std::ptr::null(),
            ia.as_ptr(),
            ja.as_ptr(),
            perm.as_mut_ptr(),
            &nrhs,
            iparm.as_mut_ptr(),
            &msglvl,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut err_rel,
        );
    }

    if err != 0 {
        return Err(format!("MKL pardiso_64 Schur phase=12 failed err={err}"));
    }

    let mut sr = Vec::with_capacity(n_schur * n_schur);
    let mut si = Vec::with_capacity(n_schur * n_schur);
    for z in &schur_buf {
        sr.push(z[0]);
        si.push(z[1]);
    }
    Ok((sr, si))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_has_pardiso_64_missing_lib_returns_false_without_panic() {
        assert!(!has_pardiso_64("nonexistent_mkl_library_for_test_12345.dll"));
    }
}
