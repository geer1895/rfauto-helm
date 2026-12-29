//! Clean-room Apache-2.0 OSDI v0.3 / v0.4 dynamic compact-model loader via `libloading`.
//!
//! Zero SemiMod `osdi.h` (MPL-2.0) or OpenVAF (GPLv3) source code is copied or linked.
//! All `#[repr(C)]` descriptors and callback signatures are written from scratch against the
//! public OSDI binary ABI specification and verified empirically against compiled `v0.3` (`240 B`),
//! `v0.4` (`312 B`), and `v0.4` (`328 B`) libraries.
//!
//! Safety & adjoint invariants:
//! - Dynamically reads `OSDI_VERSION_MAJOR`, `OSDI_VERSION_MINOR`, `OSDI_NUM_DESCRIPTORS`,
//!   and `OSDI_DESCRIPTOR_SIZE` (defaulting to `240` when absent on `v0.3` libraries).
//! - Binds a thread-safe silent `osdi_log` / `OSDI_LOG` sink callback so model diagnostic
//!   messages never dereference NULL or corrupt CLI `--json` stdout.
//! - Handles collapsible internal nodes (`desc.collapsible`), optional floating thermal/self-heating
//!   terminals (e.g., 5-terminal HEMT `dt`), and pure-noise residual-less internal nodes.
//! - Evaluates with junction-voltage limiting disabled (`ENABLE_LIM = 0`) and audits
//!   `load_limit_rhs_{resist,react}` so `lim_rhs == 0` at Newton convergence and `J_HB == dF/dX`
//!   identically for exact single-factorization transpose adjoints.

use libloading::Library;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};

// Public OSDI ABI bitmask constants
pub const OSDI_ACCESS_FLAG_READ: u32 = 0;
pub const OSDI_ACCESS_FLAG_SET: u32 = 1;
pub const OSDI_ACCESS_FLAG_INSTANCE: u32 = 4;

pub const OSDI_PARA_TY_MASK: u32 = 3;
pub const OSDI_PARA_TY_REAL: u32 = 0;
pub const OSDI_PARA_TY_INT: u32 = 1;
pub const OSDI_PARA_TY_STR: u32 = 2;

pub const OSDI_PARA_KIND_MASK: u32 = 3 << 30;
pub const OSDI_PARA_KIND_MODEL: u32 = 0 << 30;
pub const OSDI_PARA_KIND_INST: u32 = 1 << 30;
pub const OSDI_PARA_KIND_OPVAR: u32 = 2 << 30;

pub const OSDI_CALC_RESIST_RESIDUAL: u32 = 1 << 0;
pub const OSDI_CALC_REACT_RESIDUAL: u32 = 1 << 1;
pub const OSDI_CALC_RESIST_JACOBIAN: u32 = 1 << 2;
pub const OSDI_CALC_REACT_JACOBIAN: u32 = 1 << 3;
pub const OSDI_ANALYSIS_TRAN: u32 = 1 << 13;

pub const OSDI_V03_DESCRIPTOR_SIZE: usize = 240;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OsdiNodePair {
    pub node_1: u32,
    pub node_2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OsdiNode {
    pub name: *const c_char,
    pub units: *const c_char,
    pub residual_units: *const c_char,
    pub resist_residual_off: u32,
    pub react_residual_off: u32,
    pub resist_limit_rhs_off: u32,
    pub react_limit_rhs_off: u32,
    pub is_flow: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OsdiJacobianEntry {
    pub nodes: OsdiNodePair,
    pub react_ptr_off: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct OsdiParamOpvar {
    pub name: *const *const c_char,
    pub num_alias: u32,
    pub description: *const c_char,
    pub units: *const c_char,
    pub flags: u32,
    pub len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiSimParas {
    pub names: *mut *const c_char,
    pub vals: *mut f64,
    pub names_str: *mut *const c_char,
    pub vals_str: *mut *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiSimInfo {
    pub paras: OsdiSimParas,
    pub abstime: f64,
    pub prev_solve: *mut f64,
    pub prev_state: *mut f64,
    pub next_state: *mut f64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union OsdiInitErrorPayload {
    pub parameter_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiInitError {
    pub code: u32,
    pub payload: OsdiInitErrorPayload,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiInitInfo {
    pub flags: u32,
    pub num_errors: u32,
    pub errors: *mut OsdiInitError,
}

pub type OsdiLogFn = unsafe extern "C" fn(*mut c_void, *const c_char, u32);
pub type OsdiAccessFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32) -> *mut c_void;
pub type OsdiSetupModelFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut OsdiSimParas, *mut OsdiInitInfo);
pub type OsdiSetupInstanceFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    f64,
    u32,
    *mut OsdiSimParas,
    *mut OsdiInitInfo,
);
pub type OsdiEvalFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut OsdiSimInfo) -> u32;
pub type OsdiLoadResidualFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64);
pub type OsdiLoadJacResistFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
pub type OsdiLoadJacReactFn = unsafe extern "C" fn(*mut c_void, *mut c_void, f64);

/// Exact 240-byte common prefix shared by OSDI `v0.3` (`240 B`), `v0.4` (`312 B`), and `v0.4` (`328 B`).
#[repr(C)]
pub struct OsdiDescriptorV03Prefix {
    pub name: *const c_char,
    pub num_nodes: u32,
    pub num_terminals: u32,
    pub nodes: *const OsdiNode,
    pub num_jacobian_entries: u32,
    pub jacobian_entries: *const OsdiJacobianEntry,
    pub num_collapsible: u32,
    pub collapsible: *const OsdiNodePair,
    pub collapsed_offset: u32,
    pub noise_sources: *const c_void,
    pub num_noise_src: u32,
    pub num_params: u32,
    pub num_instance_params: u32,
    pub num_opvars: u32,
    pub param_opvar: *const OsdiParamOpvar,
    pub node_mapping_offset: u32,
    pub jacobian_ptr_resist_offset: u32,
    pub num_states: u32,
    pub state_idx_off: u32,
    pub bound_step_offset: u32,
    pub instance_size: u32,
    pub model_size: u32,
    // 14 core function pointers at offsets +128..+232
    pub access: Option<OsdiAccessFn>,
    pub setup_model: Option<OsdiSetupModelFn>,
    pub setup_instance: Option<OsdiSetupInstanceFn>,
    pub eval: Option<OsdiEvalFn>,
    pub load_noise: *const c_void,
    pub load_residual_resist: Option<OsdiLoadResidualFn>,
    pub load_residual_react: Option<OsdiLoadResidualFn>,
    pub load_limit_rhs_resist: Option<OsdiLoadResidualFn>,
    pub load_limit_rhs_react: Option<OsdiLoadResidualFn>,
    pub load_spice_rhs_dc: *const c_void,
    pub load_spice_rhs_tran: *const c_void,
    pub load_jacobian_resist: Option<OsdiLoadJacResistFn>,
    pub load_jacobian_react: Option<OsdiLoadJacReactFn>,
    pub load_jacobian_tran: *const c_void,
}

static OSDI_LOG_BIND_LOCK: Mutex<()> = Mutex::new(());

/// Safe silent log sink bound to `osdi_log` / `OSDI_LOG` so model diagnostics never crash or pollute stdout.
unsafe extern "C" fn osdi_log_sink(_handle: *mut c_void, _msg: *const c_char, _lvl: u32) {}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Caller passes a valid NUL-terminated static C string from the loaded OSDI descriptor table.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Pure metadata extracted from one OSDI model descriptor.
#[derive(Clone, Debug)]
pub struct OsdiModelMeta {
    pub name: String,
    pub num_nodes: usize,
    pub num_terminals: usize,
    pub node_names: Vec<String>,
    pub node_units: Vec<String>,
    pub terminal_names: Vec<String>,
    pub thermal_terminal_index: Option<usize>,
    pub num_jacobian_entries: usize,
    pub num_collapsible: usize,
    pub num_params: usize,
    pub num_instance_params: usize,
    pub param_names: Vec<String>,
}

/// Loaded dynamic OSDI library with verified ABI version and descriptor stride.
pub struct OsdiLibrary {
    pub lib: Arc<Library>,
    pub version_major: u32,
    pub version_minor: u32,
    pub num_descriptors: usize,
    pub descriptor_size: usize,
    pub descriptors_base: *const u8,
}

// SAFETY: The library symbols and descriptor table are immutable once `osdi_log` is installed at load time.
unsafe impl Send for OsdiLibrary {}
unsafe impl Sync for OsdiLibrary {}

impl OsdiLibrary {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("OSDI library not found: {}", path.display()));
        }
        // SAFETY: Loading user-specified shared library with standard C symbols.
        let lib = unsafe { Library::new(path) }
            .map_err(|e| format!("Failed to load OSDI library {}: {e}", path.display()))?;

        // Bind safe log callback if exported (`osdi_log` lowercase in standard OSDI, fallback `OSDI_LOG`)
        {
            let _log_guard = OSDI_LOG_BIND_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                for sym_name in [b"osdi_log\0".as_slice(), b"OSDI_LOG\0".as_slice()] {
                    if let Ok(sym) = lib.get::<*mut Option<OsdiLogFn>>(sym_name) {
                        let slot: *mut Option<OsdiLogFn> = *sym;
                        if !slot.is_null() {
                            *slot = Some(osdi_log_sink);
                        }
                    }
                }
            }
        }

        let version_major = unsafe {
            let sym = lib
                .get::<*const u32>(b"OSDI_VERSION_MAJOR\0")
                .map_err(|e| format!("Missing OSDI_VERSION_MAJOR: {e}"))?;
            **sym
        };
        let version_minor = unsafe {
            let sym = lib
                .get::<*const u32>(b"OSDI_VERSION_MINOR\0")
                .map_err(|e| format!("Missing OSDI_VERSION_MINOR: {e}"))?;
            **sym
        };
        if version_major != 0 || (version_minor != 3 && version_minor != 4) {
            return Err(format!(
                "Unsupported OSDI ABI version {version_major}.{version_minor}; expected 0.3 or 0.4"
            ));
        }

        let num_descriptors = unsafe {
            let sym = lib
                .get::<*const u32>(b"OSDI_NUM_DESCRIPTORS\0")
                .map_err(|e| format!("Missing OSDI_NUM_DESCRIPTORS: {e}"))?;
            **sym as usize
        };
        if num_descriptors == 0 {
            return Err("OSDI library exports 0 model descriptors".to_string());
        }

        let descriptor_size = unsafe {
            match lib.get::<*const u32>(b"OSDI_DESCRIPTOR_SIZE\0") {
                Ok(sym) => **sym as usize,
                Err(_) => OSDI_V03_DESCRIPTOR_SIZE,
            }
        };
        if descriptor_size < OSDI_V03_DESCRIPTOR_SIZE {
            return Err(format!(
                "Invalid OSDI_DESCRIPTOR_SIZE {descriptor_size} < {OSDI_V03_DESCRIPTOR_SIZE}"
            ));
        }

        let descriptors_base = unsafe {
            let sym = lib
                .get::<*const u8>(b"OSDI_DESCRIPTORS\0")
                .map_err(|e| format!("Missing OSDI_DESCRIPTORS: {e}"))?;
            *sym
        };
        if descriptors_base.is_null() {
            return Err("OSDI_DESCRIPTORS symbol is NULL".to_string());
        }

        Ok(Self {
            lib: Arc::new(lib),
            version_major,
            version_minor,
            num_descriptors,
            descriptor_size,
            descriptors_base,
        })
    }

    pub fn descriptor(&self, idx: usize) -> Option<&OsdiDescriptorV03Prefix> {
        if idx >= self.num_descriptors {
            return None;
        }
        // SAFETY: `idx < num_descriptors` and `descriptor_size >= 240` validated on load.
        unsafe {
            let ptr = self.descriptors_base.add(idx * self.descriptor_size)
                as *const OsdiDescriptorV03Prefix;
            Some(&*ptr)
        }
    }

    pub fn list_models(&self) -> Vec<OsdiModelMeta> {
        let mut out = Vec::with_capacity(self.num_descriptors);
        for i in 0..self.num_descriptors {
            if let Some(d) = self.descriptor(i) {
                let n_nodes = d.num_nodes as usize;
                let n_terms = (d.num_terminals as usize).min(n_nodes);
                let mut node_names = Vec::with_capacity(n_nodes);
                let mut node_units = Vec::with_capacity(n_nodes);
                if !d.nodes.is_null() {
                    let nodes_sl = unsafe { std::slice::from_raw_parts(d.nodes, n_nodes) };
                    for nd in nodes_sl {
                        node_names.push(cstr_to_string(nd.name));
                        node_units.push(cstr_to_string(nd.units));
                    }
                }
                let terminal_names: Vec<String> = node_names.iter().take(n_terms).cloned().collect();
                let mut thermal_terminal_index: Option<usize> = None;
                for (t_idx, raw_tname) in terminal_names.iter().enumerate().take(n_terms) {
                    let uname = node_units.get(t_idx).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                    let tname = raw_tname.to_ascii_lowercase();
                    if uname == "k"
                        || uname.contains("kelvin")
                        || uname.contains("temp")
                        || matches!(tname.as_str(), "dt" | "t" | "temp" | "tj" | "t_j")
                    {
                        thermal_terminal_index = Some(t_idx);
                        break;
                    }
                }
                let n_params = d.num_params as usize;
                let mut param_names = Vec::with_capacity(n_params);
                if !d.param_opvar.is_null() {
                    let po_sl = unsafe { std::slice::from_raw_parts(d.param_opvar, n_params) };
                    for po in po_sl {
                        if !po.name.is_null() {
                            let first = unsafe { *po.name };
                            param_names.push(cstr_to_string(first));
                        }
                    }
                }
                out.push(OsdiModelMeta {
                    name: cstr_to_string(d.name),
                    num_nodes: n_nodes,
                    num_terminals: n_terms,
                    node_names,
                    node_units,
                    terminal_names,
                    thermal_terminal_index,
                    num_jacobian_entries: d.num_jacobian_entries as usize,
                    num_collapsible: d.num_collapsible as usize,
                    num_params: n_params,
                    num_instance_params: d.num_instance_params as usize,
                    param_names,
                });
            }
        }
        out
    }

    pub fn find_descriptor_index(&self, model_name: Option<&str>) -> Result<usize, String> {
        match model_name {
            None | Some("") => Ok(0),
            Some(target) => {
                let target_low = target.to_ascii_lowercase();
                for i in 0..self.num_descriptors {
                    if let Some(d) = self.descriptor(i) {
                        let nm = cstr_to_string(d.name);
                        if nm.to_ascii_lowercase() == target_low {
                            return Ok(i);
                        }
                    }
                }
                let avail: Vec<String> = self.list_models().into_iter().map(|m| m.name).collect();
                Err(format!(
                    "OSDI model {target:?} not found; available models: {avail:?}"
                ))
            }
        }
    }
}

/// Union-find node-collapse builder mapping raw OSDI nodes `0..num_nodes` onto HB slots
/// (`0` = GND, `1..=n_ext_ports` = external EM ports, `n_ext_ports+1..=n_total_nodes` = internal nodes).
pub fn build_osdi_node_mapping(
    num_nodes: usize,
    node_has_residual: &[bool],
    collapsible_pairs: &[(u32, u32)],
    collapsed_flags: &[u8],
    jacobian_rows: &[u32],
    port_terminals: &[usize],
    grounded_terminals: &[usize],
) -> Result<(Vec<u32>, usize), String> {
    if port_terminals.is_empty() {
        return Err("OSDI port_terminals must be non-empty".to_string());
    }
    let mut parent: Vec<usize> = (0..=num_nodes).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            return;
        }
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }

    // 1. Explicitly grounded terminals collapse to slot 0 (GND)
    for &t in grounded_terminals {
        if t >= num_nodes {
            return Err(format!(
                "grounded_terminal {t} out of range for model with {num_nodes} nodes"
            ));
        }
        union(&mut parent, t + 1, 0);
    }

    // 2. Apply model-reported collapsible pairs
    for (idx, &(n1, n2)) in collapsible_pairs.iter().enumerate() {
        if idx < collapsed_flags.len() && collapsed_flags[idx] != 0 {
            let a = (n1 as usize) + 1;
            if a > num_nodes {
                continue;
            }
            let b = if n2 == u32::MAX {
                0
            } else {
                let nb = (n2 as usize) + 1;
                if nb > num_nodes {
                    continue;
                }
                nb
            };
            union(&mut parent, a, b);
        }
    }

    let mut reps = vec![0usize; num_nodes];
    for (k, r) in reps.iter_mut().enumerate() {
        *r = find(&mut parent, k + 1);
    }

    // 3. Assign external port slots 1..=n_ext_ports
    let n_ext_ports = port_terminals.len();
    let mut rep_to_slot: HashMap<usize, u32> = HashMap::new();
    rep_to_slot.insert(0, 0);
    for (p, &t) in port_terminals.iter().enumerate() {
        if t >= num_nodes {
            return Err(format!(
                "port_terminal[{p}] = {t} out of range for model with {num_nodes} nodes"
            ));
        }
        let r = reps[t];
        if r == 0 {
            return Err(format!(
                "OSDI external port {p} (terminal {t}) collapsed to ground"
            ));
        }
        if let Some(&existing) = rep_to_slot.get(&r) {
            return Err(format!(
                "OSDI external port {p} (terminal {t}) collapsed into port {}",
                existing - 1
            ));
        }
        rep_to_slot.insert(r, (p + 1) as u32);
    }

    // 4. Identify which remaining non-GND representatives have an active KCL residual & Jacobian row
    let mut rep_has_res = vec![false; num_nodes + 1];
    for (k, &r) in reps.iter().enumerate() {
        if r != 0 && node_has_residual.get(k).copied().unwrap_or(false) {
            rep_has_res[r] = true;
        }
    }
    let mut rep_has_jac_row = vec![false; num_nodes + 1];
    for &row_node in jacobian_rows {
        let k = row_node as usize;
        if k < num_nodes {
            let r = reps[k];
            if r != 0 {
                rep_has_jac_row[r] = true;
            }
        }
    }

    // 5. Assign deterministic internal HB node slots n_ext_ports+1..=n_total_nodes
    let mut next_slot = (n_ext_ports + 1) as u32;
    let mut seen_reps: Vec<usize> = reps.iter().copied().filter(|&r| r != 0).collect();
    seen_reps.sort_unstable();
    seen_reps.dedup();
    for r in seen_reps {
        if rep_to_slot.contains_key(&r) {
            continue;
        }
        if rep_has_res[r] && rep_has_jac_row[r] {
            rep_to_slot.insert(r, next_slot);
            next_slot += 1;
        } else {
            // Pure noise-correlation or disconnected node -> ground cleanly (e.g. ekv3_rf `noi`)
            rep_to_slot.insert(r, 0);
        }
    }

    let n_total_nodes = (next_slot as usize) - 1;
    let node_mapping: Vec<u32> = reps
        .iter()
        .map(|&r| *rep_to_slot.get(&r).unwrap_or(&0))
        .collect();
    Ok((node_mapping, n_total_nodes))
}

struct JacScatterEntry {
    slot_row: usize, // 0-based HB node index
    slot_col: usize, // 0-based HB node index
    jac_idx: usize,
    has_react: bool,
}

struct OsdiEvalState {
    // Drop order safety: buffers drop in declaration order; keep `_lib` last!
    inst_buf: Box<[u64]>,
    model_buf: Box<[u64]>,
    jac_r_buf: Box<[f64]>,
    jac_q_buf: Box<[f64]>,
    prev_solve: Vec<f64>,
    dst_r: Vec<f64>,
    dst_q: Vec<f64>,
    dst_lim_r: Vec<f64>,
    dst_lim_q: Vec<f64>,
    states: Vec<f64>,
    _sim_param_cstrings: Vec<CString>,
    sim_param_names: Vec<*const c_char>,
    sim_param_vals: Vec<f64>,
    sim_str_null: Vec<*const c_char>,
    eval_fn: OsdiEvalFn,
    load_res_r: OsdiLoadResidualFn,
    load_res_q: OsdiLoadResidualFn,
    load_lim_r: Option<OsdiLoadResidualFn>,
    load_lim_q: Option<OsdiLoadResidualFn>,
    load_jac_r: OsdiLoadJacResistFn,
    load_jac_q: OsdiLoadJacReactFn,
    scatter: Vec<JacScatterEntry>,
    n_total_nodes: usize,
    _lib: Arc<Library>,
}

// SAFETY: `OsdiEvalState` owns all heap buffers and keeps `_lib` alive until after drop;
// exclusive mutable access is mediated by `Mutex<OsdiEvalState>`.
unsafe impl Send for OsdiEvalState {}

/// Live, `Send + Sync` OSDI compact-model evaluator implementing `HbDeviceEvaluator`.
pub struct OsdiDeviceEvaluator {
    pub model_name: String,
    pub version_major: u32,
    pub version_minor: u32,
    pub descriptor_size: usize,
    pub n_ext_ports: usize,
    pub n_total_nodes: usize,
    state: Mutex<OsdiEvalState>,
}

impl OsdiDeviceEvaluator {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        lib_path: &Path,
        model_name: Option<&str>,
        params: &HashMap<String, f64>,
        port_terminals: &[usize],
        grounded_terminals: &[usize],
        temperature_k: f64,
        gmin: f64,
    ) -> Result<Self, String> {
        let osdi_lib = OsdiLibrary::load(lib_path)?;
        let desc_idx = osdi_lib.find_descriptor_index(model_name)?;
        let desc = osdi_lib
            .descriptor(desc_idx)
            .ok_or_else(|| "Descriptor index out of bounds".to_string())?;
        let resolved_name = cstr_to_string(desc.name);

        let fn_access = desc
            .access
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing access()"))?;
        let fn_setup_model = desc
            .setup_model
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing setup_model()"))?;
        let fn_setup_inst = desc
            .setup_instance
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing setup_instance()"))?;
        let fn_eval = desc
            .eval
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing eval()"))?;
        let fn_load_res_r = desc
            .load_residual_resist
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing load_residual_resist()"))?;
        let fn_load_res_q = desc
            .load_residual_react
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing load_residual_react()"))?;
        let fn_load_jac_r = desc
            .load_jacobian_resist
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing load_jacobian_resist()"))?;
        let fn_load_jac_q = desc
            .load_jacobian_react
            .ok_or_else(|| format!("OSDI model {resolved_name}: missing load_jacobian_react()"))?;

        let mod_words = (desc.model_size as usize).div_ceil(8).max(2);
        let inst_words = (desc.instance_size as usize).div_ceil(8).max(2);
        let mut model_buf: Box<[u64]> = vec![0u64; mod_words].into_boxed_slice();
        let mut inst_buf: Box<[u64]> = vec![0u64; inst_words].into_boxed_slice();

        // Build sim_params with gmin (matching SPICE/ngspice convention)
        let gmin_cstr = CString::new("gmin").unwrap();
        let mut sim_param_names: Vec<*const c_char> = vec![gmin_cstr.as_ptr(), std::ptr::null()];
        let mut sim_param_vals: Vec<f64> = vec![gmin.max(0.0), 0.0];
        let mut sim_str_null: Vec<*const c_char> = vec![std::ptr::null()];
        let mut sim_paras = OsdiSimParas {
            names: sim_param_names.as_mut_ptr(),
            vals: sim_param_vals.as_mut_ptr(),
            names_str: sim_str_null.as_mut_ptr(),
            vals_str: sim_str_null.as_mut_ptr(),
        };

        // Apply model & instance parameter overrides via case-insensitive alias lookup
        if !params.is_empty() && !desc.param_opvar.is_null() {
            let n_params = desc.num_params as usize;
            let po_slice = unsafe { std::slice::from_raw_parts(desc.param_opvar, n_params) };
            let mut matched_keys: HashMap<String, bool> = HashMap::new();
            for (pid, po) in po_slice.iter().enumerate() {
                if po.name.is_null() {
                    continue;
                }
                let kind = po.flags & OSDI_PARA_KIND_MASK;
                if kind == OSDI_PARA_KIND_OPVAR {
                    continue;
                }
                let is_inst = kind == OSDI_PARA_KIND_INST;
                let ty = po.flags & OSDI_PARA_TY_MASK;
                let n_names = 1 + (po.num_alias as usize);
                let alias_ptrs = unsafe { std::slice::from_raw_parts(po.name, n_names) };
                for &ap in alias_ptrs {
                    let alias_low = cstr_to_string(ap).to_ascii_lowercase();
                    for (k, &v) in params {
                        if k.to_ascii_lowercase() == alias_low {
                            let aflag = OSDI_ACCESS_FLAG_SET
                                | if is_inst {
                                    OSDI_ACCESS_FLAG_INSTANCE
                                } else {
                                    0
                                };
                            let inst_ptr = if is_inst {
                                inst_buf.as_mut_ptr() as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            };
                            let ptr = unsafe {
                                fn_access(
                                    inst_ptr,
                                    model_buf.as_mut_ptr() as *mut c_void,
                                    pid as u32,
                                    aflag,
                                )
                            };
                            if ty == OSDI_PARA_TY_STR {
                                return Err(format!(
                                    "OSDI string parameter {k:?} is not supported via numeric params dict"
                                ));
                            }
                            if !ptr.is_null() {
                                unsafe {
                                    if ty == OSDI_PARA_TY_REAL {
                                        *(ptr as *mut f64) = v;
                                    } else if ty == OSDI_PARA_TY_INT {
                                        *(ptr as *mut i32) = v.round() as i32;
                                    } else {
                                        return Err(format!(
                                            "Unsupported OSDI parameter type {ty} for {k:?}"
                                        ));
                                    }
                                }
                                matched_keys.insert(k.clone(), true);
                            }
                        }
                    }
                }
            }
            for k in params.keys() {
                if !matched_keys.contains_key(k) {
                    return Err(format!(
                        "Unknown OSDI parameter {k:?} for model {resolved_name:?}"
                    ));
                }
            }
        }

        // Run setup_model and setup_instance
        let mut init_m = OsdiInitInfo {
            flags: 0,
            num_errors: 0,
            errors: std::ptr::null_mut(),
        };
        unsafe {
            fn_setup_model(
                std::ptr::null_mut(),
                model_buf.as_mut_ptr() as *mut c_void,
                &mut sim_paras,
                &mut init_m,
            );
        }
        if init_m.num_errors > 0 {
            return Err(format!(
                "OSDI model {resolved_name}: setup_model reported {} errors",
                init_m.num_errors
            ));
        }

        let num_connected = (port_terminals.len() + grounded_terminals.len())
            .clamp(1, desc.num_terminals as usize) as u32;
        let mut init_i = OsdiInitInfo {
            flags: 0,
            num_errors: 0,
            errors: std::ptr::null_mut(),
        };
        unsafe {
            fn_setup_inst(
                std::ptr::null_mut(),
                inst_buf.as_mut_ptr() as *mut c_void,
                model_buf.as_mut_ptr() as *mut c_void,
                temperature_k,
                num_connected,
                &mut sim_paras,
                &mut init_i,
            );
        }
        if init_i.num_errors > 0 {
            return Err(format!(
                "OSDI model {resolved_name}: setup_instance reported {} errors",
                init_i.num_errors
            ));
        }

        // Read node residual presence, collapsible flags, and Jacobian entries
        let num_nodes = desc.num_nodes as usize;
        let mut node_has_res = vec![false; num_nodes];
        if !desc.nodes.is_null() {
            let nodes_sl = unsafe { std::slice::from_raw_parts(desc.nodes, num_nodes) };
            for (k, nd) in nodes_sl.iter().enumerate() {
                node_has_res[k] =
                    nd.resist_residual_off != u32::MAX || nd.react_residual_off != u32::MAX;
            }
        }

        let num_col = desc.num_collapsible as usize;
        let mut col_pairs = Vec::with_capacity(num_col);
        let mut col_flags = Vec::with_capacity(num_col);
        if num_col > 0 && !desc.collapsible.is_null() {
            let pairs_sl = unsafe { std::slice::from_raw_parts(desc.collapsible, num_col) };
            for p in pairs_sl {
                col_pairs.push((p.node_1, p.node_2));
            }
            let inst_bytes = unsafe {
                std::slice::from_raw_parts(
                    inst_buf.as_ptr() as *const u8,
                    desc.instance_size as usize,
                )
            };
            let off = desc.collapsed_offset as usize;
            if off + num_col <= inst_bytes.len() {
                col_flags.extend_from_slice(&inst_bytes[off..off + num_col]);
            }
        }

        let num_jac = desc.num_jacobian_entries as usize;
        let jac_slice = if num_jac > 0 && !desc.jacobian_entries.is_null() {
            unsafe { std::slice::from_raw_parts(desc.jacobian_entries, num_jac) }
        } else {
            &[]
        };
        let jac_rows: Vec<u32> = jac_slice.iter().map(|e| e.nodes.node_1).collect();

        let (node_mapping, n_total_nodes) = build_osdi_node_mapping(
            num_nodes,
            &node_has_res,
            &col_pairs,
            &col_flags,
            &jac_rows,
            port_terminals,
            grounded_terminals,
        )?;

        // Write node_mapping into inst_buf at node_mapping_offset
        let nm_off = desc.node_mapping_offset as usize;
        if nm_off + num_nodes * 4 > (desc.instance_size as usize) {
            return Err(format!(
                "OSDI model {resolved_name}: node_mapping_offset out of bounds"
            ));
        }
        unsafe {
            let dst_nm = (inst_buf.as_mut_ptr() as *mut u8).add(nm_off) as *mut u32;
            for (k, &slot) in node_mapping.iter().enumerate() {
                std::ptr::write_unaligned(dst_nm.add(k), slot);
            }
        }

        // Allocate stable heap buffers for per-entry resistive & reactive Jacobian values
        let mut jac_r_buf: Box<[f64]> = vec![0.0_f64; num_jac.max(1)].into_boxed_slice();
        let mut jac_q_buf: Box<[f64]> = vec![0.0_f64; num_jac.max(1)].into_boxed_slice();
        let jr_off = desc.jacobian_ptr_resist_offset as usize;
        if jr_off + num_jac * 8 > (desc.instance_size as usize) {
            return Err(format!(
                "OSDI model {resolved_name}: jacobian_ptr_resist_offset out of bounds"
            ));
        }

        let mut scatter = Vec::with_capacity(num_jac);
        unsafe {
            let inst_base = inst_buf.as_mut_ptr() as *mut u8;
            let jr_ptr_arr = inst_base.add(jr_off) as *mut *mut f64;
            for (j, entry) in jac_slice.iter().enumerate() {
                std::ptr::write_unaligned(jr_ptr_arr.add(j), jac_r_buf.as_mut_ptr().add(j));
                let has_react = entry.react_ptr_off != u32::MAX;
                if has_react {
                    let ro = entry.react_ptr_off as usize;
                    if ro + 8 <= (desc.instance_size as usize) {
                        let q_slot = inst_base.add(ro) as *mut *mut f64;
                        std::ptr::write_unaligned(q_slot, jac_q_buf.as_mut_ptr().add(j));
                    }
                }
                let n1 = entry.nodes.node_1 as usize;
                let n2 = entry.nodes.node_2 as usize;
                if n1 < num_nodes && n2 < num_nodes {
                    let s1 = node_mapping[n1] as usize;
                    let s2 = node_mapping[n2] as usize;
                    if s1 > 0 && s2 > 0 {
                        scatter.push(JacScatterEntry {
                            slot_row: s1 - 1,
                            slot_col: s2 - 1,
                            jac_idx: j,
                            has_react,
                        });
                    }
                }
            }
        }

        let n_slots = n_total_nodes + 1; // slot 0 = GND
        let n_states = (desc.num_states as usize).max(1);
        let eval_state = OsdiEvalState {
            inst_buf,
            model_buf,
            jac_r_buf,
            jac_q_buf,
            prev_solve: vec![0.0_f64; n_slots],
            dst_r: vec![0.0_f64; n_slots],
            dst_q: vec![0.0_f64; n_slots],
            dst_lim_r: vec![0.0_f64; n_slots],
            dst_lim_q: vec![0.0_f64; n_slots],
            states: vec![0.0_f64; n_states],
            _sim_param_cstrings: vec![gmin_cstr],
            sim_param_names,
            sim_param_vals,
            sim_str_null,
            eval_fn: fn_eval,
            load_res_r: fn_load_res_r,
            load_res_q: fn_load_res_q,
            load_lim_r: desc.load_limit_rhs_resist,
            load_lim_q: desc.load_limit_rhs_react,
            load_jac_r: fn_load_jac_r,
            load_jac_q: fn_load_jac_q,
            scatter,
            n_total_nodes,
            _lib: osdi_lib.lib,
        };

        Ok(Self {
            model_name: resolved_name,
            version_major: osdi_lib.version_major,
            version_minor: osdi_lib.version_minor,
            descriptor_size: osdi_lib.descriptor_size,
            n_ext_ports: port_terminals.len(),
            n_total_nodes,
            state: Mutex::new(eval_state),
        })
    }

    /// Evaluate batch of `n_t` time samples, populating resistive current `i_time`,
    /// reactive charge `q_time`, optional analytical `g_time`/`c_time`, and returning `max_abs_lim_rhs`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        mut g_time: Option<&mut [f64]>,
        mut c_time: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| "OsdiDeviceEvaluator mutex poisoned".to_string())?;
        let nn = st.n_total_nodes;
        let eval_flags = OSDI_CALC_RESIST_RESIDUAL
            | OSDI_CALC_REACT_RESIDUAL
            | OSDI_ANALYSIS_TRAN
            | if need_jacobian {
                OSDI_CALC_RESIST_JACOBIAN | OSDI_CALC_REACT_JACOBIAN
            } else {
                0
            };

        let mut max_lim_rhs = 0.0_f64;

        for n in 0..n_t {
            st.prev_solve[0] = 0.0;
            for p in 0..nn {
                st.prev_solve[p + 1] = v_time[p * n_t + n];
            }
            st.dst_r.fill(0.0);
            st.dst_q.fill(0.0);

            let sim_paras = OsdiSimParas {
                names: st.sim_param_names.as_mut_ptr(),
                vals: st.sim_param_vals.as_mut_ptr(),
                names_str: st.sim_str_null.as_mut_ptr(),
                vals_str: st.sim_str_null.as_mut_ptr(),
            };
            let mut sim_info = OsdiSimInfo {
                paras: sim_paras,
                abstime: 0.0,
                prev_solve: st.prev_solve.as_mut_ptr(),
                prev_state: st.states.as_mut_ptr(),
                next_state: st.states.as_mut_ptr(),
                flags: eval_flags,
            };

            let inst_ptr = st.inst_buf.as_mut_ptr() as *mut c_void;
            let mod_ptr = st.model_buf.as_mut_ptr() as *mut c_void;

            unsafe {
                let _ret = (st.eval_fn)(std::ptr::null_mut(), inst_ptr, mod_ptr, &mut sim_info);
                (st.load_res_r)(inst_ptr, mod_ptr, st.dst_r.as_mut_ptr());
                (st.load_res_q)(inst_ptr, mod_ptr, st.dst_q.as_mut_ptr());
                if let Some(f_lr) = st.load_lim_r {
                    st.dst_lim_r.fill(0.0);
                    f_lr(inst_ptr, mod_ptr, st.dst_lim_r.as_mut_ptr());
                    for &v in &st.dst_lim_r[1..] {
                        max_lim_rhs = max_lim_rhs.max(v.abs());
                    }
                }
                if let Some(f_lq) = st.load_lim_q {
                    st.dst_lim_q.fill(0.0);
                    f_lq(inst_ptr, mod_ptr, st.dst_lim_q.as_mut_ptr());
                    for &v in &st.dst_lim_q[1..] {
                        max_lim_rhs = max_lim_rhs.max(v.abs());
                    }
                }
            }

            for p in 0..nn {
                i_time[p * n_t + n] = st.dst_r[p + 1];
                q_time[p * n_t + n] = st.dst_q[p + 1];
            }

            if need_jacobian {
                st.jac_r_buf.fill(0.0);
                st.jac_q_buf.fill(0.0);
                unsafe {
                    (st.load_jac_r)(inst_ptr, mod_ptr);
                    (st.load_jac_q)(inst_ptr, mod_ptr, 1.0);
                }
                if let (Some(gt), Some(ct)) = (g_time.as_deref_mut(), c_time.as_deref_mut()) {
                    for ent in &st.scatter {
                        let base = (ent.slot_row * nn + ent.slot_col) * n_t + n;
                        gt[base] += st.jac_r_buf[ent.jac_idx];
                        if ent.has_react {
                            ct[base] += st.jac_q_buf[ent.jac_idx];
                        }
                    }
                }
            }
        }

        Ok(max_lim_rhs)
    }
}

/// PyO3 binding: inspect an OSDI v0.3/v0.4 shared library's ABI version, stride, and model metadata.
#[pyfunction]
pub fn inspect_osdi_library_rs<'py>(
    py: Python<'py>,
    lib_path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let lib = OsdiLibrary::load(Path::new(lib_path))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let models = lib.list_models();
    let out = PyDict::new(py);
    out.set_item("version_major", lib.version_major)?;
    out.set_item("version_minor", lib.version_minor)?;
    out.set_item("descriptor_size", lib.descriptor_size)?;
    out.set_item("num_descriptors", lib.num_descriptors)?;

    let m_list = PyList::empty(py);
    for m in models {
        let md = PyDict::new(py);
        md.set_item("name", m.name)?;
        md.set_item("num_nodes", m.num_nodes)?;
        md.set_item("num_terminals", m.num_terminals)?;
        md.set_item("node_names", m.node_names)?;
        md.set_item("node_units", m.node_units)?;
        md.set_item("terminal_names", m.terminal_names)?;
        md.set_item("thermal_terminal_index", m.thermal_terminal_index)?;
        md.set_item("num_jacobian_entries", m.num_jacobian_entries)?;
        md.set_item("num_collapsible", m.num_collapsible)?;
        md.set_item("num_params", m.num_params)?;
        md.set_item("num_instance_params", m.num_instance_params)?;
        md.set_item("param_names", m.param_names)?;
        m_list.append(md)?;
    }
    out.set_item("models", m_list)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn test_osdi_abi_struct_sizes_and_offsets() {
        assert_eq!(size_of::<OsdiNodePair>(), 8);
        assert_eq!(size_of::<OsdiNode>(), 48);
        assert_eq!(size_of::<OsdiJacobianEntry>(), 16);
        assert_eq!(size_of::<OsdiParamOpvar>(), 40);
        assert_eq!(size_of::<OsdiDescriptorV03Prefix>(), 240);

        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, name), 0);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, num_nodes), 8);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, num_terminals), 12);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, nodes), 16);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, num_jacobian_entries), 24);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, jacobian_entries), 32);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, num_collapsible), 40);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, collapsible), 48);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, collapsed_offset), 56);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, param_opvar), 88);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, node_mapping_offset), 96);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, jacobian_ptr_resist_offset), 100);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, instance_size), 116);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, model_size), 120);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, access), 128);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, eval), 152);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, load_residual_resist), 168);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, load_jacobian_resist), 216);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, load_jacobian_react), 224);
        assert_eq!(offset_of!(OsdiDescriptorV03Prefix, load_jacobian_tran), 232);
    }

    #[test]
    fn test_osdi_collapse_union_find_and_noise_node_grounding() {
        // 6 nodes: 0=d, 1=g, 2=s(GND), 3=di(collapsed to d), 4=noi(no residual), 5=flow(internal)
        let has_res = [true, true, true, true, false, true];
        let col_pairs = [(0u32, 3u32)];
        let col_flags = [1u8];
        let jac_rows = [0u32, 1, 2, 3, 4, 5];
        let (mapping, n_tot) = build_osdi_node_mapping(
            6,
            &has_res,
            &col_pairs,
            &col_flags,
            &jac_rows,
            &[1, 0], // port 0 = g, port 1 = d
            &[2],    // s = GND
        )
        .unwrap();
        assert_eq!(n_tot, 3); // 2 external ports + 1 internal node (flow)
        assert_eq!(mapping[1], 1); // g -> port 0 (slot 1)
        assert_eq!(mapping[0], 2); // d -> port 1 (slot 2)
        assert_eq!(mapping[3], 2); // di collapsed to d (slot 2)
        assert_eq!(mapping[2], 0); // s -> GND
        assert_eq!(mapping[4], 0); // noi -> GND (residual-less)
        assert_eq!(mapping[5], 3); // flow -> internal slot 3
    }
}
