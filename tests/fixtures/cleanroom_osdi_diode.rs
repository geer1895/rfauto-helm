//! Clean-room Apache-2.0 OSDI test fixture (`cdylib`) for cross-platform CI verification.
//!
//! NOT bundled in the production wheel; compiled on demand by `pytest` via `rustc --crate-type cdylib`.
//! Zero SemiMod `osdi.h` (MPL-2.0) or OpenVAF (GPLv3) code.
//!
//! Exports two models:
//! - Descriptor 0 (`cleanroom_diode_rs`): Shockley diode + SPICE depletion `C_j(V)` +
//!   collapsible internal series-resistance node `a_int` (`r_s <= 0` collapses `a_int -> a`;
//!   `r_s > 0` keeps `a_int` as an active internal MNA node).
//! - Descriptor 1 (`cleanroom_resistor`): Linear resistor `I = (V1 - V2) / r` proving
//!   multi-descriptor dynamic stepping across both `v0.3 (240 B)` and `v0.4 (328 B)` layouts.

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

const U32_MAX: u32 = u32::MAX;
const PARA_TY_REAL: u32 = 0;
const PARA_KIND_INST: u32 = 1 << 30;
const JAC_RESIST: u32 = 4;
const JAC_REACT: u32 = 8;
const JAC_REACT_CONST: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiNodePair {
    pub node_1: u32,
    pub node_2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
unsafe impl Sync for OsdiNode {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiJacobianEntry {
    pub nodes: OsdiNodePair,
    pub react_ptr_off: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsdiParamOpvar {
    pub name: *const *const c_char,
    pub num_alias: u32,
    pub description: *const c_char,
    pub units: *const c_char,
    pub flags: u32,
    pub len: u32,
}
unsafe impl Sync for OsdiParamOpvar {}

#[repr(C)]
pub struct OsdiSimParas {
    pub names: *mut *const c_char,
    pub vals: *mut f64,
    pub names_str: *mut *const c_char,
    pub vals_str: *mut *const c_char,
}

#[repr(C)]
pub struct OsdiSimInfo {
    pub paras: OsdiSimParas,
    pub abstime: f64,
    pub prev_solve: *mut f64,
    pub prev_state: *mut f64,
    pub next_state: *mut f64,
    pub flags: u32,
}

#[repr(C)]
pub struct OsdiInitInfo {
    pub flags: u32,
    pub num_errors: u32,
    pub errors: *mut c_void,
}

type LogFn = unsafe extern "C" fn(*mut c_void, *const c_char, u32);
type AccessFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32) -> *mut c_void;
type SetupModelFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut OsdiSimParas, *mut OsdiInitInfo);
type SetupInstFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, f64, u32, *mut OsdiSimParas, *mut OsdiInitInfo);
type EvalFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut OsdiSimInfo) -> u32;
type LoadResFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64);
type LoadJacRFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type LoadJacQFn = unsafe extern "C" fn(*mut c_void, *mut c_void, f64);

#[repr(C)]
pub struct OsdiDescriptorPrefix {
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
    pub access: Option<AccessFn>,
    pub setup_model: Option<SetupModelFn>,
    pub setup_instance: Option<SetupInstFn>,
    pub eval: Option<EvalFn>,
    pub load_noise: *const c_void,
    pub load_residual_resist: Option<LoadResFn>,
    pub load_residual_react: Option<LoadResFn>,
    pub load_limit_rhs_resist: Option<LoadResFn>,
    pub load_limit_rhs_react: Option<LoadResFn>,
    pub load_spice_rhs_dc: *const c_void,
    pub load_spice_rhs_tran: *const c_void,
    pub load_jacobian_resist: Option<LoadJacRFn>,
    pub load_jacobian_react: Option<LoadJacQFn>,
    pub load_jacobian_tran: *const c_void,
}
unsafe impl Sync for OsdiDescriptorPrefix {}

#[cfg(osdi_v03)]
#[repr(C)]
pub struct ExportedDescriptor {
    pub prefix: OsdiDescriptorPrefix,
}

#[cfg(not(osdi_v03))]
#[repr(C)]
pub struct ExportedDescriptor {
    pub prefix: OsdiDescriptorPrefix,
    pub v04_tail: [u8; 88], // 240 + 88 = 328 bytes (matching v0.4/328B)
}
unsafe impl Sync for ExportedDescriptor {}

#[no_mangle]
pub static mut osdi_log: Option<LogFn> = None;

static LOG_CALL_COUNT: AtomicU32 = AtomicU32::new(0);

#[no_mangle]
pub static OSDI_VERSION_MAJOR: u32 = 0;

#[cfg(osdi_v03)]
#[no_mangle]
pub static OSDI_VERSION_MINOR: u32 = 3;

#[cfg(not(osdi_v03))]
#[no_mangle]
pub static OSDI_VERSION_MINOR: u32 = 4;

#[cfg(not(osdi_v03))]
#[no_mangle]
pub static OSDI_DESCRIPTOR_SIZE: u32 = 328;

#[no_mangle]
pub static OSDI_NUM_DESCRIPTORS: u32 = 2;

// ---------------- Model 0: cleanroom_diode_rs (3 nodes: a=0, k=1, a_int=2) ----------------

#[repr(C)]
struct DiodeModelData {
    i_s: f64,
    n_ideality: f64,
    v_t: f64,
    v_crit: f64,
    c_j0: f64,
    v_bi: f64,
    m_grad: f64,
    fc: f64,
    r_s: f64,
    has_i_s: u8,
    has_n: u8,
    has_vt: u8,
    has_vcrit: u8,
    has_cj0: u8,
    has_vbi: u8,
    has_m: u8,
    has_fc: u8,
    has_rs: u8,
}

#[repr(C)]
struct DiodeInstData {
    jac_r_ptrs: [*mut f64; 9],
    jac_q_ptrs: [*mut f64; 4],
    node_map: [u32; 3],
    collapsed: [u8; 1],
    _pad: [u8; 3],
    res_r: [f64; 3],
    res_q: [f64; 3],
    g_s: f64,
    g_j: f64,
    c_j: f64,
    use_rs: u8,
}

const D_NODE_MAP_OFF: u32 = (9 * 8 + 4 * 8) as u32;
const D_COLLAPSED_OFF: u32 = D_NODE_MAP_OFF + 12;
const D_JAC_Q_BASE: u32 = (9 * 8) as u32;

static D_NAME: &[u8] = b"cleanroom_diode_rs\0";
static D_N_A: &[u8] = b"A\0";
static D_N_K: &[u8] = b"K\0";
static D_N_AI: &[u8] = b"A_INT\0";
static U_V: &[u8] = b"V\0";
static U_A: &[u8] = b"A\0";
static U_EMPTY: &[u8] = b"\0";
static LOG_MSG: &[u8] = b"cleanroom_diode_rs setup_instance ok\0";

static D_NODES: [OsdiNode; 3] = [
    OsdiNode { name: D_N_A.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, residual_units: U_A.as_ptr() as *const c_char, resist_residual_off: 0, react_residual_off: 0, resist_limit_rhs_off: U32_MAX, react_limit_rhs_off: U32_MAX, is_flow: false },
    OsdiNode { name: D_N_K.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, residual_units: U_A.as_ptr() as *const c_char, resist_residual_off: 8, react_residual_off: 8, resist_limit_rhs_off: U32_MAX, react_limit_rhs_off: U32_MAX, is_flow: false },
    OsdiNode { name: D_N_AI.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, residual_units: U_A.as_ptr() as *const c_char, resist_residual_off: 16, react_residual_off: 16, resist_limit_rhs_off: U32_MAX, react_limit_rhs_off: U32_MAX, is_flow: false },
];

// 9 Jacobian entries: 4 for R_s between (0, 2) + 4 for junction between (2, 1) + 1 redundant-free
static D_JAC: [OsdiJacobianEntry; 9] = [
    // R_s entries (0..4)
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 0, node_2: 0 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 0, node_2: 2 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 2, node_2: 0 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 2, node_2: 2 }, react_ptr_off: D_JAC_Q_BASE, flags: JAC_RESIST | JAC_REACT },
    // Junction entries (4..8): (2,1), (1,2), (1,1) + extra slot unused
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 2, node_2: 1 }, react_ptr_off: D_JAC_Q_BASE + 8, flags: JAC_RESIST | JAC_REACT },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 1, node_2: 2 }, react_ptr_off: D_JAC_Q_BASE + 16, flags: JAC_RESIST | JAC_REACT },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 1, node_2: 1 }, react_ptr_off: D_JAC_Q_BASE + 24, flags: JAC_RESIST | JAC_REACT },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 0, node_2: 1 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 1, node_2: 0 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
];

static D_COL: [OsdiNodePair; 1] = [OsdiNodePair { node_1: 0, node_2: 2 }];

#[repr(transparent)]
struct SyncPtr(*const c_char);
unsafe impl Sync for SyncPtr {}

static P_IS: [SyncPtr; 1] = [SyncPtr(b"i_s\0".as_ptr() as *const c_char)];
static P_N: [SyncPtr; 1] = [SyncPtr(b"n_ideality\0".as_ptr() as *const c_char)];
static P_VT: [SyncPtr; 1] = [SyncPtr(b"v_t\0".as_ptr() as *const c_char)];
static P_VCRIT: [SyncPtr; 1] = [SyncPtr(b"v_crit\0".as_ptr() as *const c_char)];
static P_CJ0: [SyncPtr; 1] = [SyncPtr(b"c_j0\0".as_ptr() as *const c_char)];
static P_VBI: [SyncPtr; 1] = [SyncPtr(b"v_bi\0".as_ptr() as *const c_char)];
static P_M: [SyncPtr; 1] = [SyncPtr(b"m_grad\0".as_ptr() as *const c_char)];
static P_FC: [SyncPtr; 1] = [SyncPtr(b"fc\0".as_ptr() as *const c_char)];
static P_RS: [SyncPtr; 1] = [SyncPtr(b"r_s\0".as_ptr() as *const c_char)];

static D_PARAMS: [OsdiParamOpvar; 9] = [
    OsdiParamOpvar { name: P_IS.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_A.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_N.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_EMPTY.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_VT.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_VCRIT.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_CJ0.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_EMPTY.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_VBI.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_M.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_EMPTY.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_FC.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_EMPTY.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
    OsdiParamOpvar { name: P_RS.as_ptr() as *const *const c_char, num_alias: 0, description: U_EMPTY.as_ptr() as *const c_char, units: U_EMPTY.as_ptr() as *const c_char, flags: PARA_TY_REAL, len: 0 },
];

unsafe extern "C" fn diode_access(_inst: *mut c_void, model: *mut c_void, id: u32, flags: u32) -> *mut c_void {
    let m = &mut *(model as *mut DiodeModelData);
    let set = (flags & 1) != 0;
    match id {
        0 => { if set { m.has_i_s = 1; } &mut m.i_s as *mut f64 as *mut c_void }
        1 => { if set { m.has_n = 1; } &mut m.n_ideality as *mut f64 as *mut c_void }
        2 => { if set { m.has_vt = 1; } &mut m.v_t as *mut f64 as *mut c_void }
        3 => { if set { m.has_vcrit = 1; } &mut m.v_crit as *mut f64 as *mut c_void }
        4 => { if set { m.has_cj0 = 1; } &mut m.c_j0 as *mut f64 as *mut c_void }
        5 => { if set { m.has_vbi = 1; } &mut m.v_bi as *mut f64 as *mut c_void }
        6 => { if set { m.has_m = 1; } &mut m.m_grad as *mut f64 as *mut c_void }
        7 => { if set { m.has_fc = 1; } &mut m.fc as *mut f64 as *mut c_void }
        8 => { if set { m.has_rs = 1; } &mut m.r_s as *mut f64 as *mut c_void }
        _ => std::ptr::null_mut(),
    }
}

unsafe extern "C" fn diode_setup_model(_h: *mut c_void, model: *mut c_void, _sp: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    let m = &mut *(model as *mut DiodeModelData);
    if m.has_i_s == 0 { m.i_s = 5.0e-6; }
    if m.has_n == 0 { m.n_ideality = 1.05; }
    if m.has_vt == 0 { m.v_t = 0.02585199; }
    if m.has_vcrit == 0 { m.v_crit = 0.85; }
    if m.has_cj0 == 0 { m.c_j0 = 0.15e-12; }
    if m.has_vbi == 0 { m.v_bi = 0.70; }
    if m.has_m == 0 { m.m_grad = 0.50; }
    if m.has_fc == 0 { m.fc = 0.85; }
    if m.has_rs == 0 { m.r_s = 4.0; }
    (*res).flags = 0;
    (*res).num_errors = 0;
    (*res).errors = std::ptr::null_mut();
}

unsafe extern "C" fn diode_setup_inst(h: *mut c_void, inst: *mut c_void, model: *mut c_void, _temp: f64, _nt: u32, _sp: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    let m = &*(model as *const DiodeModelData);
    let ins = &mut *(inst as *mut DiodeInstData);
    if m.r_s <= 0.0 {
        ins.collapsed[0] = 1; // collapse a_int -> a
        ins.use_rs = 0;
        ins.g_s = 0.0;
    } else {
        ins.collapsed[0] = 0;
        ins.use_rs = 1;
        ins.g_s = 1.0 / m.r_s;
    }
    if let Some(log_fn) = osdi_log {
        LOG_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
        log_fn(h, LOG_MSG.as_ptr() as *const c_char, 0);
    }
    (*res).flags = 0;
    (*res).num_errors = 0;
    (*res).errors = std::ptr::null_mut();
}

unsafe extern "C" fn diode_eval(_h: *mut c_void, inst: *mut c_void, model: *mut c_void, info: *mut OsdiSimInfo) -> u32 {
    let m = &*(model as *const DiodeModelData);
    let ins = &mut *(inst as *mut DiodeInstData);
    let pv = (*info).prev_solve;
    let va = *pv.add(ins.node_map[0] as usize);
    let vk = *pv.add(ins.node_map[1] as usize);
    let vai = *pv.add(ins.node_map[2] as usize);
    let vj = vai - vk;

    let a = 1.0 / (m.n_ideality * m.v_t);
    let (id, gd) = if m.i_s <= 0.0 {
        (0.0, 0.0)
    } else if vj <= m.v_crit {
        let e = (a * vj).max(-100.0).exp();
        (m.i_s * (e - 1.0), a * m.i_s * e)
    } else {
        let ec = (a * m.v_crit).exp();
        let ic = m.i_s * (ec - 1.0);
        let gc = a * m.i_s * ec;
        (ic + gc * (vj - m.v_crit), gc)
    };

    let (qj, cj) = if m.c_j0 <= 0.0 {
        (0.0, 0.0)
    } else {
        let v_cap = m.fc * m.v_bi;
        let u_cap = (1.0 - m.fc).max(1.0e-6);
        if vj <= v_cap {
            let u = (1.0 - vj / m.v_bi).max(u_cap);
            let c = m.c_j0 * u.powf(-m.m_grad);
            let q = (m.c_j0 * m.v_bi / (1.0 - m.m_grad)) * (1.0 - u.powf(1.0 - m.m_grad));
            (q, c)
        } else {
            let cc = m.c_j0 * u_cap.powf(-m.m_grad);
            let dcc = (m.m_grad * m.c_j0 / m.v_bi) * u_cap.powf(-m.m_grad - 1.0);
            let qc = (m.c_j0 * m.v_bi / (1.0 - m.m_grad)) * (1.0 - u_cap.powf(1.0 - m.m_grad));
            let dv = vj - v_cap;
            (qc + cc * dv + 0.5 * dcc * dv * dv, cc + dcc * dv)
        }
    };

    let i_rs = if ins.use_rs != 0 { ins.g_s * (va - vai) } else { 0.0 };
    ins.res_r[0] = i_rs;
    ins.res_r[1] = -id;
    ins.res_r[2] = id - i_rs;
    ins.res_q[0] = 0.0;
    ins.res_q[1] = -qj;
    ins.res_q[2] = qj;
    ins.g_j = gd;
    ins.c_j = cj;
    0
}

unsafe extern "C" fn diode_load_res_r(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
    let ins = &*(inst as *const DiodeInstData);
    for i in 0..3 {
        *dst.add(ins.node_map[i] as usize) += ins.res_r[i];
    }
}

unsafe extern "C" fn diode_load_res_q(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
    let ins = &*(inst as *const DiodeInstData);
    for i in 0..3 {
        *dst.add(ins.node_map[i] as usize) += ins.res_q[i];
    }
}

unsafe extern "C" fn noop_lim(_inst: *mut c_void, _m: *mut c_void, _dst: *mut f64) {}

unsafe extern "C" fn diode_load_jac_r(inst: *mut c_void, _m: *mut c_void) {
    let ins = &*(inst as *const DiodeInstData);
    let gs = if ins.use_rs != 0 { ins.g_s } else { 0.0 };
    let gj = ins.g_j;
    *ins.jac_r_ptrs[0] += gs;
    *ins.jac_r_ptrs[1] += -gs;
    *ins.jac_r_ptrs[2] += -gs;
    *ins.jac_r_ptrs[3] += gs + gj;
    *ins.jac_r_ptrs[4] += -gj;
    *ins.jac_r_ptrs[5] += -gj;
    *ins.jac_r_ptrs[6] += gj;
}

unsafe extern "C" fn diode_load_jac_q(inst: *mut c_void, _m: *mut c_void, alpha: f64) {
    let ins = &*(inst as *const DiodeInstData);
    let cj = alpha * ins.c_j;
    *ins.jac_q_ptrs[0] += cj;
    *ins.jac_q_ptrs[1] += -cj;
    *ins.jac_q_ptrs[2] += -cj;
    *ins.jac_q_ptrs[3] += cj;
}

// ---------------- Model 1: cleanroom_resistor (2 nodes: p=0, n=1) ----------------

#[repr(C)]
struct ResModelData {
    _unused: f64,
}

#[repr(C)]
struct ResInstData {
    jac_r_ptrs: [*mut f64; 4],
    node_map: [u32; 2],
    r_val: f64,
    has_r: u8,
    _pad: [u8; 7],
    res_r: [f64; 2],
}

const R_NODE_MAP_OFF: u32 = (4 * 8) as u32;
static R_NAME: &[u8] = b"cleanroom_resistor\0";
static R_N1: &[u8] = b"n1\0";
static R_N2: &[u8] = b"n2\0";
static P_R: [SyncPtr; 1] = [SyncPtr(b"r\0".as_ptr() as *const c_char)];

static R_NODES: [OsdiNode; 2] = [
    OsdiNode { name: R_N1.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, residual_units: U_A.as_ptr() as *const c_char, resist_residual_off: 0, react_residual_off: U32_MAX, resist_limit_rhs_off: U32_MAX, react_limit_rhs_off: U32_MAX, is_flow: false },
    OsdiNode { name: R_N2.as_ptr() as *const c_char, units: U_V.as_ptr() as *const c_char, residual_units: U_A.as_ptr() as *const c_char, resist_residual_off: 8, react_residual_off: U32_MAX, resist_limit_rhs_off: U32_MAX, react_limit_rhs_off: U32_MAX, is_flow: false },
];

static R_JAC: [OsdiJacobianEntry; 4] = [
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 0, node_2: 0 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 0, node_2: 1 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 1, node_2: 0 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
    OsdiJacobianEntry { nodes: OsdiNodePair { node_1: 1, node_2: 1 }, react_ptr_off: U32_MAX, flags: JAC_RESIST | JAC_REACT_CONST },
];

static R_PARAMS: [OsdiParamOpvar; 1] = [OsdiParamOpvar {
    name: P_R.as_ptr() as *const *const c_char,
    num_alias: 0,
    description: U_EMPTY.as_ptr() as *const c_char,
    units: U_EMPTY.as_ptr() as *const c_char,
    flags: PARA_KIND_INST | PARA_TY_REAL,
    len: 0,
}];

unsafe extern "C" fn res_access(inst: *mut c_void, _m: *mut c_void, id: u32, flags: u32) -> *mut c_void {
    if id == 0 && !inst.is_null() {
        let ins = &mut *(inst as *mut ResInstData);
        if (flags & 1) != 0 { ins.has_r = 1; }
        return &mut ins.r_val as *mut f64 as *mut c_void;
    }
    std::ptr::null_mut()
}
unsafe extern "C" fn res_setup_model(_h: *mut c_void, _m: *mut c_void, _sp: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    (*res).flags = 0; (*res).num_errors = 0; (*res).errors = std::ptr::null_mut();
}
unsafe extern "C" fn res_setup_inst(_h: *mut c_void, inst: *mut c_void, _m: *mut c_void, _t: f64, _nt: u32, _sp: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    let ins = &mut *(inst as *mut ResInstData);
    if ins.has_r == 0 || ins.r_val <= 0.0 { ins.r_val = 100.0; }
    (*res).flags = 0; (*res).num_errors = 0; (*res).errors = std::ptr::null_mut();
}
unsafe extern "C" fn res_eval(_h: *mut c_void, inst: *mut c_void, _m: *mut c_void, info: *mut OsdiSimInfo) -> u32 {
    let ins = &mut *(inst as *mut ResInstData);
    let pv = (*info).prev_solve;
    let v0 = *pv.add(ins.node_map[0] as usize);
    let v1 = *pv.add(ins.node_map[1] as usize);
    let i_val = (v0 - v1) / ins.r_val;
    ins.res_r[0] = i_val;
    ins.res_r[1] = -i_val;
    0
}
unsafe extern "C" fn res_load_res_r(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
    let ins = &*(inst as *const ResInstData);
    *dst.add(ins.node_map[0] as usize) += ins.res_r[0];
    *dst.add(ins.node_map[1] as usize) += ins.res_r[1];
}
unsafe extern "C" fn res_load_res_q(_inst: *mut c_void, _m: *mut c_void, _dst: *mut f64) {}
unsafe extern "C" fn res_load_jac_r(inst: *mut c_void, _m: *mut c_void) {
    let ins = &*(inst as *const ResInstData);
    let g = 1.0 / ins.r_val;
    *ins.jac_r_ptrs[0] += g;
    *ins.jac_r_ptrs[1] += -g;
    *ins.jac_r_ptrs[2] += -g;
    *ins.jac_r_ptrs[3] += g;
}
unsafe extern "C" fn res_load_jac_q(_inst: *mut c_void, _m: *mut c_void, _alpha: f64) {}

const DIODE_PREFIX: OsdiDescriptorPrefix = OsdiDescriptorPrefix {
    name: D_NAME.as_ptr() as *const c_char,
    num_nodes: 3,
    num_terminals: 2,
    nodes: D_NODES.as_ptr(),
    num_jacobian_entries: 9,
    jacobian_entries: D_JAC.as_ptr(),
    num_collapsible: 1,
    collapsible: D_COL.as_ptr(),
    collapsed_offset: D_COLLAPSED_OFF,
    noise_sources: std::ptr::null(),
    num_noise_src: 0,
    num_params: 9,
    num_instance_params: 0,
    num_opvars: 0,
    param_opvar: D_PARAMS.as_ptr(),
    node_mapping_offset: D_NODE_MAP_OFF,
    jacobian_ptr_resist_offset: 0,
    num_states: 0,
    state_idx_off: 0,
    bound_step_offset: U32_MAX,
    instance_size: std::mem::size_of::<DiodeInstData>() as u32,
    model_size: std::mem::size_of::<DiodeModelData>() as u32,
    access: Some(diode_access),
    setup_model: Some(diode_setup_model),
    setup_instance: Some(diode_setup_inst),
    eval: Some(diode_eval),
    load_noise: std::ptr::null(),
    load_residual_resist: Some(diode_load_res_r),
    load_residual_react: Some(diode_load_res_q),
    load_limit_rhs_resist: Some(noop_lim),
    load_limit_rhs_react: Some(noop_lim),
    load_spice_rhs_dc: std::ptr::null(),
    load_spice_rhs_tran: std::ptr::null(),
    load_jacobian_resist: Some(diode_load_jac_r),
    load_jacobian_react: Some(diode_load_jac_q),
    load_jacobian_tran: std::ptr::null(),
};

const RES_PREFIX: OsdiDescriptorPrefix = OsdiDescriptorPrefix {
    name: R_NAME.as_ptr() as *const c_char,
    num_nodes: 2,
    num_terminals: 2,
    nodes: R_NODES.as_ptr(),
    num_jacobian_entries: 4,
    jacobian_entries: R_JAC.as_ptr(),
    num_collapsible: 0,
    collapsible: std::ptr::null(),
    collapsed_offset: 0,
    noise_sources: std::ptr::null(),
    num_noise_src: 0,
    num_params: 1,
    num_instance_params: 1,
    num_opvars: 0,
    param_opvar: R_PARAMS.as_ptr(),
    node_mapping_offset: R_NODE_MAP_OFF,
    jacobian_ptr_resist_offset: 0,
    num_states: 0,
    state_idx_off: 0,
    bound_step_offset: U32_MAX,
    instance_size: std::mem::size_of::<ResInstData>() as u32,
    model_size: std::mem::size_of::<ResModelData>() as u32,
    access: Some(res_access),
    setup_model: Some(res_setup_model),
    setup_instance: Some(res_setup_inst),
    eval: Some(res_eval),
    load_noise: std::ptr::null(),
    load_residual_resist: Some(res_load_res_r),
    load_residual_react: Some(res_load_res_q),
    load_limit_rhs_resist: Some(noop_lim),
    load_limit_rhs_react: Some(noop_lim),
    load_spice_rhs_dc: std::ptr::null(),
    load_spice_rhs_tran: std::ptr::null(),
    load_jacobian_resist: Some(res_load_jac_r),
    load_jacobian_react: Some(res_load_jac_q),
    load_jacobian_tran: std::ptr::null(),
};

#[cfg(osdi_v03)]
#[no_mangle]
pub static OSDI_DESCRIPTORS: [ExportedDescriptor; 2] = [
    ExportedDescriptor { prefix: DIODE_PREFIX },
    ExportedDescriptor { prefix: RES_PREFIX },
];

#[cfg(not(osdi_v03))]
#[no_mangle]
pub static OSDI_DESCRIPTORS: [ExportedDescriptor; 2] = [
    ExportedDescriptor { prefix: DIODE_PREFIX, v04_tail: [0u8; 88] },
    ExportedDescriptor { prefix: RES_PREFIX, v04_tail: [0u8; 88] },
];
