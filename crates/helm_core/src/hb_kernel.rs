//! Clean-room Apache-2.0 multi-port Piecewise Harmonic Balance (HB) kernel.
//!
//! Solves the coupled multi-port Norton/MNA Harmonic Balance system:
//!   `F(X) = Y_EM * (X + R_s * I_nl(X)) + I_nl(X) - I_src = 0`
//! across frequencies `k = 0, 1, ..., K-1` (strictly requiring `freqs_hz[0] == 0.0` DC anchor!),
//! supporting both single-tone (`k * f0`) and two-tone quasi-periodic (`k1 * f1 + k2 * f2`)
//! harmonic grids via unified exact real DFT/IDFT synthesis and analysis operators.
//!
//! v2.0 (`V2-01` + `V2-02`):
//! - Extensible `pub trait HbDeviceEvaluator: Send + Sync` supporting arbitrary
//!   `n_ext_ports + n_internal_nodes` compact models (internal KCL rows `I_nl_int = 0`,
//!   `Y_EM` embedded in the top-left `(n_ext_ports * n_u)` block of `y_full`):
//!   (a) 1-port Shockley Schottky diode (`ShockleyDiodeDevice`);
//!   (b) 2-port Angelov-style tanh RF HEMT (`AngelovHemtDevice`);
//!   (c) Dynamic clean-room Apache-2.0 OSDI v0.3/v0.4 compact models (`OsdiDeviceEvaluator`).
//! - Adaptive two-phase Source Stepping (DC bias -> RF drive) + Damped Newton-Raphson
//!   with Armijo backtracking + Residual-Guarded Type-II Anderson Acceleration (`faer` LU/QR).
//! - Incremental O(1) termination updates (`update_termination_y`, `update_source_i`) and
//!   batched Smith-chart Load-Pull / Source-Pull (`solve_hb_load_pull_rs`) using outward
//!   radial-MST traversal from `Gamma = 0` with tangent continuation up to `|Gamma| = 0.90`.
//! - Single-factorization transpose adjoint solver `J_HB^T * Lambda = dG/dX` (strictly real
//!   transpose `^T`, zero OpenMP, zero GPL/LGPL, zero `HyperDual`).

use crate::osdi_ffi::OsdiDeviceEvaluator;
use faer::linalg::solvers::{SolveCore, SolveLstsqCore};
use faer::{Conj, Mat};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

/// Overflow-safe `ln(cosh(x)) = |x| + ln((1 + exp(-2*|x|)) / 2)` accurate to machine precision.
#[inline]
fn ln_cosh_safe(x: f64) -> f64 {
    let ax = x.abs();
    ax + (0.5 * (1.0 + (-2.0 * ax).exp())).ln()
}

/// Smooth C^1 Shockley exponential with linear continuation above `v_crit` for Newton overflow safety.
#[inline]
fn shockley_current_and_deriv(
    v: f64,
    i_s: f64,
    n_id: f64,
    v_t: f64,
    v_crit: f64,
    g_min: f64,
) -> (f64, f64) {
    if i_s <= 0.0 {
        return (g_min * v, g_min);
    }
    let a = 1.0 / (n_id * v_t);
    if v <= v_crit {
        let arg = (a * v).max(-100.0);
        let e = arg.exp();
        (i_s * (e - 1.0) + g_min * v, a * i_s * e + g_min)
    } else {
        let e_c = (a * v_crit).exp();
        let i_c = i_s * (e_c - 1.0);
        let g_c = a * i_s * e_c;
        (i_c + g_c * (v - v_crit) + g_min * v, g_c + g_min)
    }
}

/// SPICE-identical depletion junction charge `q_j(v)` and capacitance `C_j(v) = dq_j/dv`.
#[inline]
fn depletion_charge_and_cap(
    v: f64,
    c_j0: f64,
    v_bi: f64,
    m_grad: f64,
    fc: f64,
) -> (f64, f64) {
    if c_j0 <= 0.0 {
        return (0.0, 0.0);
    }
    let v_cap = fc * v_bi;
    let u_cap = (1.0 - fc).max(1.0e-6);
    if v <= v_cap {
        let u = (1.0 - v / v_bi).max(u_cap);
        let c = c_j0 * u.powf(-m_grad);
        let q = if (1.0 - m_grad).abs() > 1.0e-8 {
            (c_j0 * v_bi / (1.0 - m_grad)) * (1.0 - u.powf(1.0 - m_grad))
        } else {
            -c_j0 * v_bi * u.ln()
        };
        (q, c)
    } else {
        let c_c = c_j0 * u_cap.powf(-m_grad);
        let dc_c = (m_grad * c_j0 / v_bi) * u_cap.powf(-m_grad - 1.0);
        let q_c = if (1.0 - m_grad).abs() > 1.0e-8 {
            (c_j0 * v_bi / (1.0 - m_grad)) * (1.0 - u_cap.powf(1.0 - m_grad))
        } else {
            -c_j0 * v_bi * u_cap.ln()
        };
        let dv = v - v_cap;
        (q_c + c_c * dv + 0.5 * dc_c * dv * dv, c_c + dc_c * dv)
    }
}

/// Angelov tanh nonlinear capacitance `C(v) = c0 + c1*(1 + tanh(beta*(v - vp)))` and exact charge.
#[inline]
fn tanh_charge_and_cap(v: f64, c0: f64, c1: f64, beta: f64, vp: f64) -> (f64, f64) {
    if c1 == 0.0 || beta == 0.0 {
        return (c0 * v, c0);
    }
    let arg = beta * (v - vp);
    let th = arg.tanh();
    let c = c0 + c1 * (1.0 + th);
    let q = c0 * v + c1 * (v + ln_cosh_safe(arg) / beta);
    (q, c)
}

const K_BOLTZMANN_HB: f64 = 1.380_649e-23;
const Q_ELEM_HB: f64 = 1.602_176_634e-19;

/// Extensible nonlinear compact-model evaluator supporting `n_ext_ports + n_internal_nodes`.
pub trait HbDeviceEvaluator: Send + Sync {
    /// External EM-connected port count (`P_ext`).
    fn n_ext_ports(&self) -> usize;

    /// Total nonlinear MNA node count (`P_ext + P_int`).
    fn n_total_nodes(&self) -> usize;

    /// Evaluate time-domain currents `i_time`, charges `q_time`, and optional analytical
    /// conductance/capacitance tensors `g_time`/`c_time` across `n_t` time samples.
    /// Returns `max_abs_lim_rhs` (guaranteed `0.0` when voltage limiting is inactive).
    #[allow(clippy::too_many_arguments)]
    fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        g_time: Option<&mut [f64]>,
        c_time: Option<&mut [f64]>,
    ) -> Result<f64, String>;

    /// Accumulate per-node cyclostationary white-noise current PSD `S_ii(t)` (`A^2/Hz`)
    /// into `s_out` of shape `(n_total_nodes, n_t)`.
    fn eval_noise_psd_time(
        &self,
        _v_time: &[f64],
        _i_time: &[f64],
        g_time: &[f64],
        n_t: usize,
        temp_k: f64,
        s_out: &mut [f64],
    ) {
        let n_nodes = self.n_total_nodes();
        let t_k = temp_k.max(0.0);
        for p in 0..n_nodes {
            for n in 0..n_t {
                let g_val = g_time[(p * n_nodes + p) * n_t + n].max(0.0);
                s_out[p * n_t + n] += 4.0 * K_BOLTZMANN_HB * t_k * g_val;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShockleyDiodeDevice {
    pub i_s: f64,
    pub n_ideality: f64,
    pub v_t: f64,
    pub v_crit: f64,
    pub g_min: f64,
    pub c_j0: f64,
    pub v_bi: f64,
    pub m_grad: f64,
    pub fc: f64,
}

impl ShockleyDiodeDevice {
    pub fn from_params(params: &HashMap<String, f64>) -> Self {
        let get = |k: &str, d: f64| -> f64 { *params.get(k).unwrap_or(&d) };
        Self {
            i_s: get("i_s", 5.0e-6),
            n_ideality: get("n_ideality", 1.05).max(0.1),
            v_t: get("v_t", 0.02585199).max(1.0e-6),
            v_crit: get("v_crit", 0.85),
            g_min: get("g_min", 0.0).max(0.0),
            c_j0: get("c_j0", 0.15e-12).max(0.0),
            v_bi: get("v_bi", 0.7).max(0.05),
            m_grad: get("m_grad", 0.5).clamp(0.0, 0.99),
            fc: get("fc", 0.85).clamp(0.1, 0.95),
        }
    }
}

impl HbDeviceEvaluator for ShockleyDiodeDevice {
    fn n_ext_ports(&self) -> usize {
        1
    }

    fn n_total_nodes(&self) -> usize {
        1
    }

    fn eval_noise_psd_time(
        &self,
        _v_time: &[f64],
        i_time: &[f64],
        _g_time: &[f64],
        n_t: usize,
        _temp_k: f64,
        s_out: &mut [f64],
    ) {
        for n in 0..n_t {
            s_out[n] += 2.0 * Q_ELEM_HB * i_time[n].abs();
        }
    }

    fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        mut g_time: Option<&mut [f64]>,
        mut c_time: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        for n in 0..n_t {
            let vj = v_time[n];
            let (id, gd) = shockley_current_and_deriv(
                vj,
                self.i_s,
                self.n_ideality,
                self.v_t,
                self.v_crit,
                self.g_min,
            );
            let (qj, cj) = depletion_charge_and_cap(vj, self.c_j0, self.v_bi, self.m_grad, self.fc);
            i_time[n] = id;
            q_time[n] = qj;
            if need_jacobian {
                if let Some(gt) = g_time.as_deref_mut() {
                    gt[n] = gd;
                }
                if let Some(ct) = c_time.as_deref_mut() {
                    ct[n] = cj;
                }
            }
        }
        Ok(0.0)
    }
}

#[derive(Clone, Debug)]
pub struct AngelovHemtDevice {
    pub i_pk: f64,
    pub v_pk: f64,
    pub p1: f64,
    pub p2: f64,
    pub p3: f64,
    pub alpha: f64,
    pub lambda_ch: f64,
    pub g_ds0: f64,
    pub i_g_s: f64,
    pub n_g: f64,
    pub v_t: f64,
    pub v_g_crit: f64,
    pub g_gs_min: f64,
    pub c_gs0: f64,
    pub c_gs1: f64,
    pub beta_gs: f64,
    pub v_gsp: f64,
    pub c_gd0: f64,
    pub c_gd1: f64,
    pub beta_gd: f64,
    pub v_gdp: f64,
    pub c_ds0: f64,
    pub thermal_enabled: bool,
    pub alpha_t: f64,
    pub v_pk_t: f64,
}

impl AngelovHemtDevice {
    pub fn from_params(params: &HashMap<String, f64>) -> Self {
        let get = |k: &str, d: f64| -> f64 { *params.get(k).unwrap_or(&d) };
        Self {
            i_pk: get("i_pk", 0.25),
            v_pk: get("v_pk", -0.3),
            p1: get("p1", 2.2),
            p2: get("p2", 0.0),
            p3: get("p3", 0.0),
            alpha: get("alpha", 1.6),
            lambda_ch: get("lambda_ch", 0.02),
            g_ds0: get("g_ds0", 0.0).max(0.0),
            i_g_s: get("i_g_s", 1.0e-9).max(0.0),
            n_g: get("n_g", 1.2).max(0.1),
            v_t: get("v_t", 0.02585199).max(1.0e-6),
            v_g_crit: get("v_g_crit", 0.85),
            g_gs_min: get("g_gs_min", 0.0).max(0.0),
            c_gs0: get("c_gs0", 0.18e-12).max(0.0),
            c_gs1: get("c_gs1", 0.06e-12).max(0.0),
            beta_gs: get("beta_gs", 1.5),
            v_gsp: get("v_gsp", -0.3),
            c_gd0: get("c_gd0", 0.03e-12).max(0.0),
            c_gd1: get("c_gd1", 0.015e-12).max(0.0),
            beta_gd: get("beta_gd", 1.2),
            v_gdp: get("v_gdp", -2.0),
            c_ds0: get("c_ds0", 0.08e-12).max(0.0),
            thermal_enabled: get("thermal_enabled", 0.0) > 0.5,
            alpha_t: get("alpha_t", 0.0025).max(0.0),
            v_pk_t: get("v_pk_t", 0.0),
        }
    }
}

impl HbDeviceEvaluator for AngelovHemtDevice {
    fn n_ext_ports(&self) -> usize {
        if self.thermal_enabled { 3 } else { 2 }
    }

    fn n_total_nodes(&self) -> usize {
        if self.thermal_enabled { 3 } else { 2 }
    }

    fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        mut g_time: Option<&mut [f64]>,
        mut c_time: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        let np = self.n_ext_ports();
        for n in 0..n_t {
            let vgs = v_time[n];
            let vds = v_time[n_t + n];
            let dt_k = if self.thermal_enabled {
                v_time[2 * n_t + n]
            } else {
                0.0
            };
            let vgd = vgs - vds;

            let (igs, g_gs) = shockley_current_and_deriv(
                vgs,
                self.i_g_s,
                self.n_g,
                self.v_t,
                self.v_g_crit,
                self.g_gs_min,
            );

            let v_pk_eff = self.v_pk + self.v_pk_t * dt_k;
            let u = vgs - v_pk_eff;
            let psi = self.p1 * u + self.p2 * u * u + self.p3 * u * u * u;
            let dpsi = self.p1 + 2.0 * self.p2 * u + 3.0 * self.p3 * u * u;
            let sg = psi.tanh();
            let fg = 0.5 * (1.0 + sg);
            let dfg = 0.5 * (1.0 - sg * sg) * dpsi;

            let sd = (self.alpha * vds).tanh();
            let lin_d = 1.0 + self.lambda_ch * vds;
            let fd = lin_d * sd;
            let dfd = self.lambda_ch * sd + lin_d * self.alpha * (1.0 - sd * sd);

            // Smooth thermal mobility/current derating: scale_t(dt) = 1 / (1 + alpha_t * dt)
            // with smooth softplus-like lower floor at u_t = 0.1 for unphysical negative dt.
            let (scale_t, dscale_ddt) = if self.thermal_enabled && self.alpha_t > 0.0 {
                let u_t = 1.0 + self.alpha_t * dt_k;
                if u_t >= 0.1 {
                    let s = 1.0 / u_t;
                    (s, -self.alpha_t * s * s)
                } else {
                    let e = ((u_t - 0.1) * 10.0).exp();
                    let denom = 0.05 + 0.05 * e;
                    let s = 1.0 / denom;
                    let d_denom_ddt = 0.5 * self.alpha_t * e;
                    (s, -d_denom_ddt * s * s)
                }
            } else {
                (1.0, 0.0)
            };

            let ids_chan = self.i_pk * scale_t * fg * fd;
            let ids = ids_chan + self.g_ds0 * vds;
            let gm = self.i_pk * scale_t * dfg * fd;
            let gds = self.i_pk * scale_t * fg * dfd + self.g_ds0;
            let d_ids_ddt = if self.thermal_enabled {
                self.i_pk * (dscale_ddt * fg - scale_t * dfg * self.v_pk_t) * fd
            } else {
                0.0
            };

            let (qgs, cgs) = tanh_charge_and_cap(vgs, self.c_gs0, self.c_gs1, self.beta_gs, self.v_gsp);
            let (qgd, cgd) = tanh_charge_and_cap(vgd, self.c_gd0, self.c_gd1, self.beta_gd, self.v_gdp);

            i_time[n] = igs;
            i_time[n_t + n] = ids;
            q_time[n] = qgs + qgd;
            q_time[n_t + n] = -qgd + self.c_ds0 * vds;
            if self.thermal_enabled {
                // Self-heating power injection into thermal port `dt`:
                // KCL `Y_th * dt + i_th = 0` => `Delta T = Z_th * P_diss` (same sign as OSDI/Verilog-A).
                i_time[2 * n_t + n] = -(vds * ids + vgs * igs);
                q_time[2 * n_t + n] = 0.0;
            }

            if need_jacobian {
                if let Some(gt) = g_time.as_deref_mut() {
                    gt[n] = g_gs;
                    gt[n_t + n] = 0.0;
                    gt[np * n_t + n] = gm;
                    gt[(np + 1) * n_t + n] = gds;
                    if self.thermal_enabled {
                        gt[2 * n_t + n] = 0.0;
                        gt[(np + 2) * n_t + n] = d_ids_ddt;
                        gt[(2 * np) * n_t + n] = -(igs + vgs * g_gs + vds * gm);
                        gt[(2 * np + 1) * n_t + n] = -(ids + vds * gds);
                        gt[(2 * np + 2) * n_t + n] = -vds * d_ids_ddt;
                    }
                }
                if let Some(ct) = c_time.as_deref_mut() {
                    ct[n] = cgs + cgd;
                    ct[n_t + n] = -cgd;
                    ct[np * n_t + n] = -cgd;
                    ct[(np + 1) * n_t + n] = cgd + self.c_ds0;
                    if self.thermal_enabled {
                        ct[2 * n_t + n] = 0.0;
                        ct[(np + 2) * n_t + n] = 0.0;
                        ct[(2 * np) * n_t + n] = 0.0;
                        ct[(2 * np + 1) * n_t + n] = 0.0;
                        ct[(2 * np + 2) * n_t + n] = 0.0;
                    }
                }
            }
        }
        Ok(0.0)
    }
}

impl HbDeviceEvaluator for OsdiDeviceEvaluator {
    fn n_ext_ports(&self) -> usize {
        self.n_ext_ports
    }

    fn n_total_nodes(&self) -> usize {
        self.n_total_nodes
    }

    fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        g_time: Option<&mut [f64]>,
        c_time: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        OsdiDeviceEvaluator::eval_batch_time_domain(
            self,
            v_time,
            n_t,
            need_jacobian,
            i_time,
            q_time,
            g_time,
            c_time,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn build_device_evaluator(
    device_kind: &str,
    params: &HashMap<String, f64>,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<&[usize]>,
    osdi_grounded_terminals: Option<&[usize]>,
    osdi_temp_k: f64,
    n_ext_ports_hint: usize,
) -> Result<Box<dyn HbDeviceEvaluator>, String> {
    if let Some(lib_str) = osdi_lib {
        if !lib_str.is_empty() {
            let ports: Vec<usize> = match osdi_port_terminals {
                Some(p) if !p.is_empty() => p.to_vec(),
                _ => (0..n_ext_ports_hint).collect(),
            };
            let gnds: Vec<usize> = osdi_grounded_terminals.map(|g| g.to_vec()).unwrap_or_default();
            let dev = OsdiDeviceEvaluator::load(
                Path::new(lib_str),
                osdi_model,
                params,
                &ports,
                &gnds,
                osdi_temp_k,
                1.0e-12,
            )?;
            return Ok(Box::new(dev));
        }
    }
    match device_kind {
        "shockley_diode" => Ok(Box::new(ShockleyDiodeDevice::from_params(params))),
        "angelov_hemt" => Ok(Box::new(AngelovHemtDevice::from_params(params))),
        "osdi" => Err("device_kind='osdi' requires a non-empty osdi_lib path".to_string()),
        _ => Err(format!(
            "Unsupported HB device_kind {device_kind:?}; expected 'shockley_diode', 'angelov_hemt', or 'osdi'"
        )),
    }
}

/// Precomputed real Fourier synthesis/analysis operators and linear EM MNA operator
/// supporting `n_ext_ports` external EM ports + `n_nodes - n_ext_ports` internal KCL nodes.
pub struct HbProblem {
    pub k_freqs: usize,
    pub n_ext_ports: usize,
    pub n_nodes: usize,
    pub n_u: usize,
    pub n_tot: usize,
    pub n_t: usize,
    pub omegas: Vec<f64>,
    pub syn: Vec<f64>,        // (n_t, n_u) row-major
    pub ana: Vec<f64>,        // (n_u, n_t) row-major
    pub y_full: Vec<f64>,     // (n_tot, n_tot) row-major; top-left (n_ext_ports*n_u) is Y_EM
    pub m_nl: Vec<f64>,       // (n_tot, n_tot) row-major = I + y_full * diag(r_series_full)
    pub r_series: Vec<f64>,   // length n_ext_ports
    pub i_src_full: Vec<f64>, // length n_tot (zeros for internal nodes)
    pub device: Box<dyn HbDeviceEvaluator>,
}

impl HbProblem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        freqs_hz: &[f64],
        phase_angles: &[f64], // row-major (k_freqs, n_t)
        n_t: usize,
        y_em_re: &[f64], // row-major (k_freqs, n_ext_ports, n_ext_ports)
        y_em_im: &[f64],
        i_src_re: &[f64], // row-major (k_freqs, n_ext_ports)
        i_src_im: &[f64],
        r_series: &[f64],
        device: Box<dyn HbDeviceEvaluator>,
    ) -> Result<Self, String> {
        let k_freqs = freqs_hz.len();
        let n_ext_ports = device.n_ext_ports();
        let n_nodes = device.n_total_nodes();
        if n_nodes < n_ext_ports {
            return Err("device n_total_nodes < n_ext_ports".to_string());
        }
        if k_freqs < 2 {
            return Err(format!("Require >= 2 frequencies (DC + >=1 RF), got {k_freqs}"));
        }
        if freqs_hz[0].abs() > 0.0 {
            return Err(format!(
                "Mandatory k=0 DC anchor violated: freqs_hz[0] must be 0.0, got {}",
                freqs_hz[0]
            ));
        }
        if n_t < 4 {
            return Err(format!("Time sample count n_t must be >= 4, got {n_t}"));
        }
        if r_series.len() != n_ext_ports {
            return Err(format!(
                "r_series length {} must match device n_ext_ports {}",
                r_series.len(),
                n_ext_ports
            ));
        }
        if phase_angles.len() != k_freqs * n_t {
            return Err("phase_angles size mismatch".to_string());
        }
        if y_em_re.len() != k_freqs * n_ext_ports * n_ext_ports || y_em_im.len() != y_em_re.len() {
            return Err("y_em size mismatch".to_string());
        }
        if i_src_re.len() != k_freqs * n_ext_ports || i_src_im.len() != i_src_re.len() {
            return Err("i_src size mismatch".to_string());
        }

        let n_u = 1 + 2 * (k_freqs - 1);
        let n_tot = n_nodes * n_u;
        let omegas: Vec<f64> = freqs_hz.iter().map(|&f| 2.0 * PI * f).collect();

        // Build real synthesis (n_t x n_u) and analysis (n_u x n_t) matrices
        let inv_nt = 1.0 / (n_t as f64);
        let two_inv_nt = 2.0 * inv_nt;
        let mut syn = vec![0.0_f64; n_t * n_u];
        let mut ana = vec![0.0_f64; n_u * n_t];
        for n in 0..n_t {
            syn[n * n_u] = 1.0;
            ana[n] = inv_nt;
            for k in 1..k_freqs {
                let th = phase_angles[k * n_t + n];
                let c = th.cos();
                let s = th.sin();
                let u_re = 2 * k - 1;
                let u_im = 2 * k;
                syn[n * n_u + u_re] = c;
                syn[n * n_u + u_im] = -s;
                ana[u_re * n_t + n] = two_inv_nt * c;
                ana[u_im * n_t + n] = -two_inv_nt * s;
            }
        }

        // Embed Y_EM into top-left (n_ext_ports * n_u) block of y_full; internal node rows/cols = 0
        let mut y_full = vec![0.0_f64; n_tot * n_tot];
        for p in 0..n_ext_ports {
            for q in 0..n_ext_ports {
                let g0 = y_em_re[p * n_ext_ports + q];
                y_full[(p * n_u) * n_tot + (q * n_u)] = g0;
                for k in 1..k_freqs {
                    let y_idx = (k * n_ext_ports + p) * n_ext_ports + q;
                    let g = y_em_re[y_idx];
                    let b = y_em_im[y_idx];
                    let r_re = p * n_u + 2 * k - 1;
                    let r_im = p * n_u + 2 * k;
                    let c_re = q * n_u + 2 * k - 1;
                    let c_im = q * n_u + 2 * k;
                    y_full[r_re * n_tot + c_re] = g;
                    y_full[r_re * n_tot + c_im] = -b;
                    y_full[r_im * n_tot + c_re] = b;
                    y_full[r_im * n_tot + c_im] = g;
                }
            }
        }

        // Build m_nl = I + y_full * diag(r_series_full)
        let mut m_nl = vec![0.0_f64; n_tot * n_tot];
        for row in 0..n_tot {
            m_nl[row * n_tot + row] = 1.0;
        }
        for row in 0..(n_ext_ports * n_u) {
            for (q, &rq) in r_series.iter().enumerate().take(n_ext_ports) {
                if rq == 0.0 {
                    continue;
                }
                let col_base = q * n_u;
                for u in 0..n_u {
                    let col = col_base + u;
                    m_nl[row * n_tot + col] += y_full[row * n_tot + col] * rq;
                }
            }
        }

        // Pack Norton excitation vector i_src_full (zeros for internal KCL nodes)
        let mut i_src_full = vec![0.0_f64; n_tot];
        for p in 0..n_ext_ports {
            i_src_full[p * n_u] = i_src_re[p];
            for k in 1..k_freqs {
                i_src_full[p * n_u + 2 * k - 1] = i_src_re[k * n_ext_ports + p];
                i_src_full[p * n_u + 2 * k] = i_src_im[k * n_ext_ports + p];
            }
        }

        Ok(Self {
            k_freqs,
            n_ext_ports,
            n_nodes,
            n_u,
            n_tot,
            n_t,
            omegas,
            syn,
            ana,
            y_full,
            m_nl,
            r_series: r_series.to_vec(),
            i_src_full,
            device,
        })
    }

    /// O(1) incremental diagonal termination update at harmonic `k`, external port `port`.
    pub fn update_termination_y(&mut self, k: usize, port: usize, y_re: f64, y_im: f64) {
        debug_assert!(k < self.k_freqs && port < self.n_ext_ports);
        let n_u = self.n_u;
        let n_tot = self.n_tot;
        let rp = self.r_series[port];
        if k == 0 {
            let r0 = port * n_u;
            self.y_full[r0 * n_tot + r0] = y_re;
            self.m_nl[r0 * n_tot + r0] = 1.0 + y_re * rp;
        } else {
            let r_re = port * n_u + 2 * k - 1;
            let r_im = port * n_u + 2 * k;
            self.y_full[r_re * n_tot + r_re] = y_re;
            self.y_full[r_re * n_tot + r_im] = -y_im;
            self.y_full[r_im * n_tot + r_re] = y_im;
            self.y_full[r_im * n_tot + r_im] = y_re;
            self.m_nl[r_re * n_tot + r_re] = 1.0 + y_re * rp;
            self.m_nl[r_re * n_tot + r_im] = -y_im * rp;
            self.m_nl[r_im * n_tot + r_re] = y_im * rp;
            self.m_nl[r_im * n_tot + r_im] = 1.0 + y_re * rp;
        }
    }

    /// O(1) incremental Norton source update at harmonic `k`, external port `port`.
    pub fn update_source_i(&mut self, k: usize, port: usize, i_re: f64, i_im: f64) {
        debug_assert!(k < self.k_freqs && port < self.n_ext_ports);
        let n_u = self.n_u;
        if k == 0 {
            self.i_src_full[port * n_u] = i_re;
        } else {
            self.i_src_full[port * n_u + 2 * k - 1] = i_re;
            self.i_src_full[port * n_u + 2 * k] = i_im;
        }
    }

    /// Evaluate scaled Norton source: DC scaled by `eta_dc`, all RF harmonics (`k >= 1`) by `eta_rf`.
    pub fn scaled_source(&self, eta_dc: f64, eta_rf: f64) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.n_tot];
        for p in 0..self.n_ext_ports {
            out[p * self.n_u] = eta_dc * self.i_src_full[p * self.n_u];
            for u in 1..self.n_u {
                out[p * self.n_u + u] = eta_rf * self.i_src_full[p * self.n_u + u];
            }
        }
        out
    }

    /// Evaluate nonlinear current spectrum `I_nl(x)`, optional exact conversion-matrix
    /// Jacobian `J_nl(x)`, and `max_abs_lim_rhs`.
    #[allow(clippy::type_complexity)]
    pub fn eval_nonlinear(
        &self,
        x: &[f64],
        need_jacobian: bool,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>, f64), String> {
        let nn = self.n_nodes;
        let nu = self.n_u;
        let nt = self.n_t;
        let ntot = self.n_tot;

        // 1. Synthesize time-domain voltages v_time[node * nt + n]
        let mut v_time = vec![0.0_f64; nn * nt];
        for p in 0..nn {
            let x_p = &x[p * nu..(p + 1) * nu];
            for n in 0..nt {
                let syn_row = &self.syn[n * nu..(n + 1) * nu];
                let mut acc = 0.0_f64;
                for u in 0..nu {
                    acc += syn_row[u] * x_p[u];
                }
                v_time[p * nt + n] = acc;
            }
        }

        // 2. Evaluate time-domain currents, charges, and analytical partial derivatives
        let mut i_time = vec![0.0_f64; nn * nt];
        let mut q_time = vec![0.0_f64; nn * nt];
        let mut g_time = if need_jacobian {
            vec![0.0_f64; nn * nn * nt]
        } else {
            Vec::new()
        };
        let mut c_time = if need_jacobian {
            vec![0.0_f64; nn * nn * nt]
        } else {
            Vec::new()
        };

        let max_lim_rhs = self.device.eval_batch_time_domain(
            &v_time,
            nt,
            need_jacobian,
            &mut i_time,
            &mut q_time,
            if need_jacobian {
                Some(&mut g_time)
            } else {
                None
            },
            if need_jacobian {
                Some(&mut c_time)
            } else {
                None
            },
        )?;

        // 3. Transform I_time & Q_time to spectral domain: I_nl = Ana * I_time + Omega * Ana * Q_time
        let mut i_nl = vec![0.0_f64; ntot];
        let mut q_spec = vec![0.0_f64; nu];
        for p in 0..nn {
            let ip_t = &i_time[p * nt..(p + 1) * nt];
            let qp_t = &q_time[p * nt..(p + 1) * nt];
            for u in 0..nu {
                let ana_row = &self.ana[u * nt..(u + 1) * nt];
                let mut si = 0.0_f64;
                let mut sq = 0.0_f64;
                for n in 0..nt {
                    let a_un = ana_row[n];
                    si += a_un * ip_t[n];
                    sq += a_un * qp_t[n];
                }
                i_nl[p * nu + u] = si;
                q_spec[u] = sq;
            }
            for (k, &w) in self.omegas.iter().enumerate().take(self.k_freqs).skip(1) {
                let u_re = 2 * k - 1;
                let u_im = 2 * k;
                i_nl[p * nu + u_re] -= w * q_spec[u_im];
                i_nl[p * nu + u_im] += w * q_spec[u_re];
            }
        }

        if !need_jacobian {
            return Ok((i_nl, None, max_lim_rhs));
        }

        // 4. Exact analytical conversion-matrix Jacobian (skipping identically zero blocks)
        let mut j_nl = vec![0.0_f64; ntot * ntot];
        let mut tmp_g = vec![0.0_f64; nt * nu];
        let mut tmp_c = vec![0.0_f64; nt * nu];
        let mut blk_c = vec![0.0_f64; nu * nu];

        for p in 0..nn {
            for q in 0..nn {
                let g_pq = &g_time[(p * nn + q) * nt..(p * nn + q + 1) * nt];
                let c_pq = &c_time[(p * nn + q) * nt..(p * nn + q + 1) * nt];
                let has_g = g_pq.iter().any(|&v| v != 0.0);
                let has_c = c_pq.iter().any(|&v| v != 0.0);
                if !has_g && !has_c {
                    continue;
                }

                for n in 0..nt {
                    let gn = g_pq[n];
                    let cn = c_pq[n];
                    let syn_row = &self.syn[n * nu..(n + 1) * nu];
                    if has_g {
                        let tg_row = &mut tmp_g[n * nu..(n + 1) * nu];
                        for v in 0..nu {
                            tg_row[v] = gn * syn_row[v];
                        }
                    }
                    if has_c {
                        let tc_row = &mut tmp_c[n * nu..(n + 1) * nu];
                        for v in 0..nu {
                            tc_row[v] = cn * syn_row[v];
                        }
                    }
                }

                let row_off = p * nu;
                let col_off = q * nu;
                for u in 0..nu {
                    let ana_row = &self.ana[u * nt..(u + 1) * nt];
                    if has_g {
                        let j_row = &mut j_nl[(row_off + u) * ntot + col_off
                            ..(row_off + u) * ntot + col_off + nu];
                        j_row.fill(0.0);
                        for n in 0..nt {
                            let a_un = ana_row[n];
                            if a_un == 0.0 {
                                continue;
                            }
                            let tg_row = &tmp_g[n * nu..(n + 1) * nu];
                            for v in 0..nu {
                                j_row[v] += a_un * tg_row[v];
                            }
                        }
                    }
                    if has_c {
                        let bc_row = &mut blk_c[u * nu..(u + 1) * nu];
                        bc_row.fill(0.0);
                        for n in 0..nt {
                            let a_un = ana_row[n];
                            if a_un == 0.0 {
                                continue;
                            }
                            let tc_row = &tmp_c[n * nu..(n + 1) * nu];
                            for v in 0..nu {
                                bc_row[v] += a_un * tc_row[v];
                            }
                        }
                    }
                }

                if has_c {
                    for (k, &w) in self.omegas.iter().enumerate().take(self.k_freqs).skip(1) {
                        let u_re = 2 * k - 1;
                        let u_im = 2 * k;
                        for v in 0..nu {
                            j_nl[(row_off + u_re) * ntot + col_off + v] -= w * blk_c[u_im * nu + v];
                            j_nl[(row_off + u_im) * ntot + col_off + v] += w * blk_c[u_re * nu + v];
                        }
                    }
                }
            }
        }

        Ok((i_nl, Some(j_nl), max_lim_rhs))
    }

    /// Evaluate full HB residual `F(x)` and optionally exact analytical Jacobian `J_HB(x)`.
    #[allow(clippy::type_complexity)]
    pub fn eval_residual_and_jacobian(
        &self,
        x: &[f64],
        i_src: &[f64],
        need_jacobian: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>, f64), String> {
        let ntot = self.n_tot;
        let n_ext_dofs = self.n_ext_ports * self.n_u;
        let (i_nl, j_nl_opt, max_lim_rhs) = self.eval_nonlinear(x, need_jacobian)?;

        // F_ext(x) = Y_EM * x_ext + M_nl * I_nl(x) - i_src;  F_int(x) = I_nl_int(x)
        let mut res = vec![0.0_f64; ntot];
        let has_rs = self.r_series.iter().any(|&r| r > 0.0);
        for r in 0..n_ext_dofs {
            let y_row = &self.y_full[r * ntot..(r + 1) * ntot];
            let mut acc = i_nl[r] - i_src[r];
            for c in 0..n_ext_dofs {
                acc += y_row[c] * x[c];
            }
            if has_rs {
                let m_row = &self.m_nl[r * ntot..(r + 1) * ntot];
                for c in 0..n_ext_dofs {
                    let delta_m = if r == c { m_row[c] - 1.0 } else { m_row[c] };
                    if delta_m != 0.0 {
                        acc += delta_m * i_nl[c];
                    }
                }
            }
            res[r] = acc;
        }
        res[n_ext_dofs..ntot].copy_from_slice(&i_nl[n_ext_dofs..ntot]);

        let j_hb_opt = j_nl_opt.as_ref().map(|j_nl| {
            let mut j_hb = j_nl.clone();
            // Add top-left Y_EM block
            for r in 0..n_ext_dofs {
                let y_row = &self.y_full[r * ntot..(r + 1) * ntot];
                let j_row = &mut j_hb[r * ntot..(r + 1) * ntot];
                for c in 0..n_ext_dofs {
                    j_row[c] += y_row[c];
                }
            }
            if has_rs {
                // Add (Y_EM * diag(R_s)) * J_nl onto external rows
                for r in 0..n_ext_dofs {
                    let m_row = &self.m_nl[r * ntot..(r + 1) * ntot];
                    let j_row = &mut j_hb[r * ntot..(r + 1) * ntot];
                    for k in 0..n_ext_dofs {
                        let dm = if r == k { m_row[k] - 1.0 } else { m_row[k] };
                        if dm == 0.0 {
                            continue;
                        }
                        let jnl_row = &j_nl[k * ntot..(k + 1) * ntot];
                        for c in 0..ntot {
                            j_row[c] += dm * jnl_row[c];
                        }
                    }
                }
            }
            j_hb
        });

        Ok((res, i_nl, j_hb_opt, j_nl_opt, max_lim_rhs))
    }

    /// Compute full voltage vector `V_ext_full = X + diag(R_s_full) * I_nl`.
    pub fn compute_v_ext(&self, x: &[f64], i_nl: &[f64]) -> Vec<f64> {
        let mut v_ext = x.to_vec();
        for p in 0..self.n_ext_ports {
            let rp = self.r_series[p];
            if rp != 0.0 {
                for u in 0..self.n_u {
                    let idx = p * self.n_u + u;
                    v_ext[idx] += rp * i_nl[idx];
                }
            }
        }
        v_ext
    }
}

#[inline]
fn vec_l2_norm(v: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &x in v {
        s += x * x;
    }
    s.sqrt()
}

/// Solve real dense linear system `A X = B` (multiple columns) via `faer` partial-pivoting LU.
fn solve_dense_real_lu_multi(
    a_row_major: &[f64],
    b_cols: &[Vec<f64>],
    n: usize,
) -> Option<Vec<Vec<f64>>> {
    let nrhs = b_cols.len();
    let a = Mat::<f64>::from_fn(n, n, |i, j| a_row_major[i * n + j]);
    let mut rhs = Mat::<f64>::from_fn(n, nrhs, |i, c| b_cols[c][i]);
    a.partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, rhs.as_mut());

    let mut out = vec![vec![0.0_f64; n]; nrhs];
    let mut all_ok = true;
    for c in 0..nrhs {
        for i in 0..n {
            let v = rhs[(i, c)];
            if !v.is_finite() {
                all_ok = false;
                break;
            }
            out[c][i] = v;
        }
    }
    if all_ok {
        return Some(out);
    }

    let mut max_diag = 1.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(a_row_major[i * n + i].abs());
    }
    let reg = 1.0e-11 * max_diag;
    let a_reg = Mat::<f64>::from_fn(n, n, |i, j| {
        a_row_major[i * n + j] + if i == j { reg } else { 0.0 }
    });
    let mut rhs2 = Mat::<f64>::from_fn(n, nrhs, |i, c| b_cols[c][i]);
    a_reg
        .partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, rhs2.as_mut());
    for c in 0..nrhs {
        for i in 0..n {
            let v = rhs2[(i, c)];
            if !v.is_finite() {
                return None;
            }
            out[c][i] = v;
        }
    }
    Some(out)
}

fn solve_dense_real_lu(a_row_major: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    solve_dense_real_lu_multi(a_row_major, &[b.to_vec()], n).map(|mut v| v.remove(0))
}

/// Solve real least-squares `min ||dR * gamma - r_last||_2` via `faer` QR for Anderson acceleration.
fn anderson_candidate(g_hist: &[Vec<f64>], r_hist: &[Vec<f64>], n: usize) -> Option<Vec<f64>> {
    let h = g_hist.len();
    if h < 2 {
        return None;
    }
    let cols = h - 1;
    if cols == 0 || cols > n {
        return None;
    }
    let r_last = &r_hist[h - 1];
    let g_last = &g_hist[h - 1];

    let dr = Mat::<f64>::from_fn(n, cols, |i, j| r_hist[j + 1][i] - r_hist[j][i]);
    let mut rhs = Mat::<f64>::from_fn(n, 1, |i, _| r_last[i]);
    dr.qr()
        .solve_lstsq_in_place_with_conj(Conj::No, rhs.as_mut());

    let mut gamma = vec![0.0_f64; cols];
    let mut g_norm2 = 0.0_f64;
    for j in 0..cols {
        let v = rhs[(j, 0)];
        if !v.is_finite() {
            return None;
        }
        gamma[j] = v;
        g_norm2 += v * v;
    }
    if g_norm2.sqrt() > 50.0 {
        return None;
    }

    let mut x_aa = g_last.clone();
    for j in 0..cols {
        let gj = gamma[j];
        let g_next = &g_hist[j + 1];
        let g_prev = &g_hist[j];
        for i in 0..n {
            x_aa[i] -= gj * (g_next[i] - g_prev[i]);
        }
    }
    if x_aa.iter().all(|v| v.is_finite()) {
        Some(x_aa)
    } else {
        None
    }
}

pub struct HbSolveOutput {
    pub x: Vec<f64>,
    pub v_ext: Vec<f64>,
    pub i_nl: Vec<f64>,
    pub residual: Vec<f64>,
    pub j_hb: Vec<f64>,
    pub j_nl: Vec<f64>,
    pub converged: bool,
    pub residual_norm: f64,
    pub rel_residual: f64,
    pub max_abs_lim_rhs: f64,
    pub newton_iters: usize,
    pub anderson_accepts: usize,
    pub source_steps_taken: usize,
    pub wall_time_ms: f64,
    pub continuation_strategy: String,
}

/// Run inner Damped Newton + Residual-Guarded Anderson Acceleration for a fixed `i_src`.
fn solve_stage_damped_newton(
    prob: &HbProblem,
    x_start: &[f64],
    i_src: &[f64],
    tol_rel: f64,
    max_iters: usize,
    use_anderson: bool,
    anderson_m: usize,
) -> (Vec<f64>, bool, f64, usize, usize) {
    let n = prob.n_tot;
    let src_scale = vec_l2_norm(i_src).max(1.0);
    let mut x = x_start.to_vec();
    let mut g_hist: Vec<Vec<f64>> = Vec::new();
    let mut r_hist: Vec<Vec<f64>> = Vec::new();
    let mut iters = 0usize;
    let mut aa_accepts = 0usize;

    let (mut f_cur, _, _, _, _) = match prob.eval_residual_and_jacobian(&x, i_src, false) {
        Ok(v) => v,
        Err(_) => return (x, false, f64::INFINITY, 0, 0),
    };
    let mut f_norm = vec_l2_norm(&f_cur);
    if !f_norm.is_finite() {
        return (x, false, f64::INFINITY, 0, 0);
    }
    if f_norm / src_scale <= tol_rel {
        return (x, true, f_norm / src_scale, 0, 0);
    }

    let alphas = [
        1.0_f64,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.0009765625,
    ];

    for _ in 0..max_iters {
        let (f_val, _, j_hb_opt, _, _) = match prob.eval_residual_and_jacobian(&x, i_src, true) {
            Ok(v) => v,
            Err(_) => return (x, false, f_norm / src_scale, iters, aa_accepts),
        };
        f_cur = f_val;
        f_norm = vec_l2_norm(&f_cur);
        let rel = f_norm / src_scale;
        if !rel.is_finite() {
            return (x, false, f64::INFINITY, iters, aa_accepts);
        }
        if rel <= tol_rel {
            return (x, true, rel, iters, aa_accepts);
        }
        let j_hb = match j_hb_opt {
            Some(j) => j,
            None => return (x, false, rel, iters, aa_accepts),
        };
        let neg_f: Vec<f64> = f_cur.iter().map(|&v| -v).collect();
        let mut dx = match solve_dense_real_lu(&j_hb, &neg_f, n) {
            Some(d) => d,
            None => return (x, false, rel, iters, aa_accepts),
        };
        iters += 1;

        let max_dx = dx.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if max_dx > 5.0 {
            let s = 5.0 / max_dx;
            for v in &mut dx {
                *v *= s;
            }
        }

        let mut best_x = x.clone();
        let mut best_norm = f64::INFINITY;
        let mut accepted = false;
        for &alpha in &alphas {
            let mut cand = vec![0.0_f64; n];
            for i in 0..n {
                cand[i] = x[i] + alpha * dx[i];
            }
            let (f_cand, _, _, _, _) = match prob.eval_residual_and_jacobian(&cand, i_src, false) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let c_norm = vec_l2_norm(&f_cand);
            if c_norm.is_finite() && c_norm < best_norm {
                best_norm = c_norm;
                best_x = cand;
            }
            if c_norm.is_finite() && c_norm < (1.0 - 1.0e-4 * alpha) * f_norm {
                accepted = true;
                break;
            }
        }
        if !best_norm.is_finite() {
            return (x, false, rel, iters, aa_accepts);
        }

        let mut x_next = best_x;
        let mut next_norm = best_norm;

        let eff_anderson_m = anderson_m.min(n.saturating_sub(1));
        if use_anderson && anderson_m >= 2 && eff_anderson_m >= 1 && next_norm / src_scale > tol_rel
        {
            if let Ok((f_next, _, _, _, _)) = prob.eval_residual_and_jacobian(&x_next, i_src, false)
            {
                g_hist.push(x_next.clone());
                r_hist.push(f_next);
                if g_hist.len() > eff_anderson_m + 1 {
                    g_hist.remove(0);
                    r_hist.remove(0);
                }
                if g_hist.len() >= 2 {
                    if let Some(x_aa) = anderson_candidate(&g_hist, &r_hist, n) {
                        if let Ok((f_aa, _, _, _, _)) =
                            prob.eval_residual_and_jacobian(&x_aa, i_src, false)
                        {
                            let aa_norm = vec_l2_norm(&f_aa);
                            if aa_norm.is_finite() && aa_norm < 0.99 * next_norm {
                                x_next = x_aa;
                                next_norm = aa_norm;
                                aa_accepts += 1;
                            }
                        }
                    }
                }
            }
        }

        if !accepted && next_norm >= f_norm * (1.0 - 1.0e-12) {
            if !g_hist.is_empty() {
                g_hist.clear();
                r_hist.clear();
            } else {
                x = x_next;
                f_norm = next_norm;
                break;
            }
        }

        x = x_next;
        f_norm = next_norm;
        if f_norm / src_scale <= tol_rel {
            return (x, true, f_norm / src_scale, iters, aa_accepts);
        }
    }

    (x, f_norm / src_scale <= tol_rel, f_norm / src_scale, iters, aa_accepts)
}

#[allow(clippy::too_many_arguments)]
fn run_homotopy_ramp(
    prob: &HbProblem,
    x_start: &[f64],
    ramp_dc: bool,
    fixed_dc: f64,
    ramp_rf: bool,
    init_step: f64,
    tol_final: f64,
    max_newton_iters: usize,
    use_anderson: bool,
    anderson_m: usize,
    total_iters: &mut usize,
    total_aa: &mut usize,
    source_steps_taken: &mut usize,
    budget: usize,
) -> (Vec<f64>, bool) {
    let mut x_cur = x_start.to_vec();
    let mut x_prev = x_cur.clone();
    let mut eta = 0.0_f64;
    let mut prev_step = 0.0_f64;
    let mut step = init_step.clamp(1.0e-3, 1.0);
    let mut ok_final = false;

    while eta < 1.0 - 1.0e-12 && *total_iters < budget {
        let eta_try = (eta + step).min(1.0);
        let actual_step = eta_try - eta;
        let is_final = eta_try >= 1.0 - 1.0e-12;
        let eta_dc = if ramp_dc { eta_try } else { fixed_dc };
        let eta_rf = if ramp_rf { eta_try } else { 0.0 };
        let src_stage = prob.scaled_source(eta_dc, eta_rf);

        let x_pred: Vec<f64> = if prev_step > 0.0 {
            let ratio = (actual_step / prev_step).min(2.0);
            (0..prob.n_tot)
                .map(|i| x_cur[i] + ratio * (x_cur[i] - x_prev[i]))
                .collect()
        } else {
            x_cur.clone()
        };
        let stage_tol = if is_final { tol_final } else { 1.0e-7 };
        let stage_max = if is_final {
            max_newton_iters.max(40)
        } else {
            30
        };
        let (x_try, ok, _rel, it, aa) = solve_stage_damped_newton(
            prob,
            &x_pred,
            &src_stage,
            stage_tol,
            stage_max,
            use_anderson,
            anderson_m,
        );
        *total_iters += it;
        *total_aa += aa;
        *source_steps_taken += 1;
        if ok {
            x_prev = x_cur;
            x_cur = x_try;
            eta = eta_try;
            prev_step = actual_step;
            if is_final {
                ok_final = true;
            }
            if it <= 6 {
                step = (step * 1.5).min(0.5);
            }
        } else if step > 1.0e-4 {
            step *= 0.5;
        } else {
            x_cur = x_try;
            break;
        }
    }
    (x_cur, ok_final)
}

/// Heterogeneous multi-device nonlinear evaluator aggregating `M >= 1` compact-model instances
/// onto a shared external MNA node space `0..n_ext_ports` with disjoint internal nodes.
pub struct MultiDeviceEvaluator {
    n_ext_ports: usize,
    n_total_nodes: usize,
    instances: Vec<(Box<dyn HbDeviceEvaluator>, Vec<usize>, usize)>,
}

impl MultiDeviceEvaluator {
    pub fn new(
        n_ext_ports: usize,
        raw_instances: Vec<(Box<dyn HbDeviceEvaluator>, Vec<usize>)>,
    ) -> Result<Self, String> {
        if raw_instances.is_empty() {
            return Err("MultiDeviceEvaluator requires at least one device instance".to_string());
        }
        let mut int_cursor = n_ext_ports;
        let mut instances = Vec::with_capacity(raw_instances.len());
        for (dev, node_map) in raw_instances {
            let p_ext = dev.n_ext_ports();
            let p_tot = dev.n_total_nodes();
            if node_map.len() != p_ext {
                return Err(format!(
                    "Device instance expects {p_ext} external nodes, got node_map len {}",
                    node_map.len()
                ));
            }
            for &gn in &node_map {
                if gn >= n_ext_ports {
                    return Err(format!(
                        "Device instance node index {gn} out of range 0..{n_ext_ports}"
                    ));
                }
            }
            let n_int = p_tot.saturating_sub(p_ext);
            instances.push((dev, node_map, int_cursor));
            int_cursor += n_int;
        }
        Ok(Self {
            n_ext_ports,
            n_total_nodes: int_cursor,
            instances,
        })
    }
}

impl HbDeviceEvaluator for MultiDeviceEvaluator {
    fn n_ext_ports(&self) -> usize {
        self.n_ext_ports
    }

    fn n_total_nodes(&self) -> usize {
        self.n_total_nodes
    }

    fn eval_batch_time_domain(
        &self,
        v_time: &[f64],
        n_t: usize,
        need_jacobian: bool,
        i_time: &mut [f64],
        q_time: &mut [f64],
        mut g_time: Option<&mut [f64]>,
        mut c_time: Option<&mut [f64]>,
    ) -> Result<f64, String> {
        let g_tot = self.n_total_nodes;
        i_time.fill(0.0);
        q_time.fill(0.0);
        if need_jacobian {
            if let Some(gt) = g_time.as_deref_mut() {
                gt.fill(0.0);
            }
            if let Some(ct) = c_time.as_deref_mut() {
                ct.fill(0.0);
            }
        }
        let mut max_lim = 0.0_f64;
        for (dev, ext_map, int_off) in &self.instances {
            let p_ext = dev.n_ext_ports();
            let p_tot = dev.n_total_nodes();
            let n_int = p_tot.saturating_sub(p_ext);
            let mut l2g = Vec::with_capacity(p_tot);
            l2g.extend_from_slice(ext_map);
            for k in 0..n_int {
                l2g.push(int_off + k);
            }
            let mut v_loc = vec![0.0_f64; p_tot * n_t];
            for (li, &gi) in l2g.iter().enumerate() {
                v_loc[li * n_t..(li + 1) * n_t]
                    .copy_from_slice(&v_time[gi * n_t..(gi + 1) * n_t]);
            }
            let mut i_loc = vec![0.0_f64; p_tot * n_t];
            let mut q_loc = vec![0.0_f64; p_tot * n_t];
            let mut g_loc = if need_jacobian {
                Some(vec![0.0_f64; p_tot * p_tot * n_t])
            } else {
                None
            };
            let mut c_loc = if need_jacobian {
                Some(vec![0.0_f64; p_tot * p_tot * n_t])
            } else {
                None
            };
            let lim = dev.eval_batch_time_domain(
                &v_loc,
                n_t,
                need_jacobian,
                &mut i_loc,
                &mut q_loc,
                g_loc.as_deref_mut(),
                c_loc.as_deref_mut(),
            )?;
            if lim > max_lim {
                max_lim = lim;
            }
            for (li, &gi) in l2g.iter().enumerate() {
                for n in 0..n_t {
                    i_time[gi * n_t + n] += i_loc[li * n_t + n];
                    q_time[gi * n_t + n] += q_loc[li * n_t + n];
                }
            }
            if need_jacobian {
                if let (Some(gl), Some(gt)) = (g_loc.as_deref(), g_time.as_deref_mut()) {
                    for (ri, &gr) in l2g.iter().enumerate() {
                        for (ci, &gc) in l2g.iter().enumerate() {
                            let src = &gl[(ri * p_tot + ci) * n_t..(ri * p_tot + ci + 1) * n_t];
                            let dst = &mut gt[(gr * g_tot + gc) * n_t..(gr * g_tot + gc + 1) * n_t];
                            for n in 0..n_t {
                                dst[n] += src[n];
                            }
                        }
                    }
                }
                if let (Some(cl), Some(ct)) = (c_loc.as_deref(), c_time.as_deref_mut()) {
                    for (ri, &gr) in l2g.iter().enumerate() {
                        for (ci, &gc) in l2g.iter().enumerate() {
                            let src = &cl[(ri * p_tot + ci) * n_t..(ri * p_tot + ci + 1) * n_t];
                            let dst = &mut ct[(gr * g_tot + gc) * n_t..(gr * g_tot + gc + 1) * n_t];
                            for n in 0..n_t {
                                dst[n] += src[n];
                            }
                        }
                    }
                }
            }
        }
        Ok(max_lim)
    }

    fn eval_noise_psd_time(
        &self,
        v_time: &[f64],
        _i_time: &[f64],
        _g_time: &[f64],
        n_t: usize,
        temp_k: f64,
        s_out: &mut [f64],
    ) {
        for (dev, node_map, int_base) in &self.instances {
            let p_ext = dev.n_ext_ports();
            let p_tot = dev.n_total_nodes();
            let mut l2g = Vec::with_capacity(p_tot);
            l2g.extend_from_slice(node_map);
            for li in 0..(p_tot - p_ext) {
                l2g.push(*int_base + li);
            }
            let mut v_loc = vec![0.0_f64; p_tot * n_t];
            for (li, &gi) in l2g.iter().enumerate() {
                let src = &v_time[gi * n_t..(gi + 1) * n_t];
                let dst = &mut v_loc[li * n_t..(li + 1) * n_t];
                dst.copy_from_slice(src);
            }
            let mut i_loc = vec![0.0_f64; p_tot * n_t];
            let mut q_loc = vec![0.0_f64; p_tot * n_t];
            let mut g_loc = vec![0.0_f64; p_tot * p_tot * n_t];
            let mut c_loc = vec![0.0_f64; p_tot * p_tot * n_t];
            if dev
                .eval_batch_time_domain(
                    &v_loc,
                    n_t,
                    true,
                    &mut i_loc,
                    &mut q_loc,
                    Some(&mut g_loc),
                    Some(&mut c_loc),
                )
                .is_ok()
            {
                let mut s_loc = vec![0.0_f64; p_tot * n_t];
                dev.eval_noise_psd_time(&v_loc, &i_loc, &g_loc, n_t, temp_k, &mut s_loc);
                for (li, &gi) in l2g.iter().enumerate() {
                    for n in 0..n_t {
                        s_out[gi * n_t + n] += s_loc[li * n_t + n];
                    }
                }
            }
        }
    }
}

/// Add diagonal `gmin_s` shunt conductance in-place onto `(res, j_hb)` for safe DC continuation.
fn add_gmin_shunt(
    prob: &HbProblem,
    gmin_s: f64,
    x: &[f64],
    res: &mut [f64],
    j_hb: Option<&mut [f64]>,
) {
    if gmin_s <= 0.0 {
        return;
    }
    let n = prob.n_tot;
    for i in 0..n {
        res[i] += gmin_s * x[i];
    }
    if let Some(j) = j_hb {
        for i in 0..n {
            j[i * n + i] += gmin_s;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_stage_damped_newton_gmin(
    prob: &HbProblem,
    gmin_s: f64,
    x_start: &[f64],
    i_src: &[f64],
    tol_rel: f64,
    max_iters: usize,
    use_anderson: bool,
    anderson_m: usize,
) -> (Vec<f64>, bool, f64, usize, usize) {
    if gmin_s <= 0.0 {
        return solve_stage_damped_newton(
            prob,
            x_start,
            i_src,
            tol_rel,
            max_iters,
            use_anderson,
            anderson_m,
        );
    }
    let n = prob.n_tot;
    let src_scale = vec_l2_norm(i_src).max(1.0);
    let mut x = x_start.to_vec();
    let mut iters = 0usize;
    let alphas = [1.0_f64, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625];
    let mut rel = f64::INFINITY;
    for _ in 0..max_iters {
        let (mut f_val, _, mut j_opt, _, _) = match prob.eval_residual_and_jacobian(&x, i_src, true)
        {
            Ok(v) => v,
            Err(_) => return (x, false, rel, iters, 0),
        };
        add_gmin_shunt(prob, gmin_s, &x, &mut f_val, j_opt.as_deref_mut());
        let f_norm = vec_l2_norm(&f_val);
        rel = f_norm / src_scale;
        if !rel.is_finite() {
            return (x, false, f64::INFINITY, iters, 0);
        }
        if rel <= tol_rel {
            return (x, true, rel, iters, 0);
        }
        let Some(j_hb) = j_opt else {
            return (x, false, rel, iters, 0);
        };
        let neg_f: Vec<f64> = f_val.iter().map(|&v| -v).collect();
        let Some(mut dx) = solve_dense_real_lu(&j_hb, &neg_f, n) else {
            return (x, false, rel, iters, 0);
        };
        iters += 1;
        let max_dx = dx.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if max_dx > 5.0 {
            let s = 5.0 / max_dx;
            for v in &mut dx {
                *v *= s;
            }
        }
        let mut best_x = x.clone();
        let mut best_norm = f64::INFINITY;
        for &alpha in &alphas {
            let cand: Vec<f64> = (0..n).map(|i| x[i] + alpha * dx[i]).collect();
            if let Ok((mut fc, _, _, _, _)) = prob.eval_residual_and_jacobian(&cand, i_src, false) {
                add_gmin_shunt(prob, gmin_s, &cand, &mut fc, None);
                let cn = vec_l2_norm(&fc);
                if cn.is_finite() && cn < best_norm {
                    best_norm = cn;
                    best_x = cand;
                    if cn < (1.0 - 1.0e-4 * alpha) * f_norm {
                        break;
                    }
                }
            }
        }
        if !best_norm.is_finite() || best_norm >= f_norm * (1.0 - 1.0e-12) {
            break;
        }
        x = best_x;
    }
    (x, rel <= tol_rel, rel, iters, 0)
}

/// Complete multi-port Piecewise HB solver with 4-stage strong-overdrive continuation
/// (DC bias -> Gmin ramp annealed to 0 -> adaptive RF source stepping -> full-drive polish).
#[allow(clippy::too_many_arguments)]
pub fn solve_piecewise_hb_core(
    prob: &HbProblem,
    x_init: Option<&[f64]>,
    tol_rel: f64,
    max_newton_iters: usize,
    use_source_stepping: bool,
    use_anderson: bool,
    anderson_m: usize,
    n_source_steps: usize,
) -> Result<HbSolveOutput, String> {
    let t0 = Instant::now();
    let strategy = match (use_source_stepping, use_anderson) {
        (true, true) => "source_stepping_damped_newton_anderson",
        (true, false) => "source_stepping_damped_newton",
        (false, true) => "damped_newton_anderson",
        (false, false) => "damped_newton",
    }
    .to_string();

    let mut x = match x_init {
        Some(v) if v.len() == prob.n_tot => v.to_vec(),
        _ => vec![0.0_f64; prob.n_tot],
    };
    let mut total_iters = 0usize;
    let mut total_aa = 0usize;
    let mut source_steps_taken = 0usize;

    if !use_source_stepping {
        source_steps_taken = 1;
        let (x_fin, _ok, _rel, it, aa) = solve_stage_damped_newton(
            prob,
            &x,
            &prob.i_src_full,
            tol_rel,
            max_newton_iters,
            use_anderson,
            anderson_m,
        );
        x = x_fin;
        total_iters += it;
        total_aa += aa;
    } else if n_source_steps == 0 {
        // Fast direct trial first (zero continuation tax on well-conditioned problems)
        let trial_iters = max_newton_iters.min(25);
        source_steps_taken += 1;
        let (x_direct, ok_direct, _rel_d, it_d, aa_d) = solve_stage_damped_newton(
            prob,
            &x,
            &prob.i_src_full,
            tol_rel,
            trial_iters,
            use_anderson,
            anderson_m,
        );
        total_iters += it_d;
        total_aa += aa_d;
        if ok_direct {
            x = x_direct;
        } else {
            // Two-phase homotopy from exact trivial root (x=0):
            // Phase 1: DC bias ramp (if DC source present), Phase 2: RF drive ramp.
            let budget = max_newton_iters.max(60) * 10;
            let dc_norm: f64 = (0..prob.n_ext_ports)
                .map(|p| prob.i_src_full[p * prob.n_u].powi(2))
                .sum::<f64>()
                .sqrt();
            let zero_x = vec![0.0_f64; prob.n_tot];
            if dc_norm > 1.0e-15 {
                let (x_dc, _ok_dc) = run_homotopy_ramp(
                    prob,
                    &zero_x,
                    true,
                    1.0,
                    false,
                    0.25,
                    1.0e-9,
                    max_newton_iters,
                    use_anderson,
                    anderson_m,
                    &mut total_iters,
                    &mut total_aa,
                    &mut source_steps_taken,
                    budget,
                );
                let (x_rf, _ok_rf) = run_homotopy_ramp(
                    prob,
                    &x_dc,
                    false,
                    1.0,
                    true,
                    0.2,
                    tol_rel,
                    max_newton_iters,
                    use_anderson,
                    anderson_m,
                    &mut total_iters,
                    &mut total_aa,
                    &mut source_steps_taken,
                    budget,
                );
                x = x_rf;
            } else {
                let (x_rf, _ok_rf) = run_homotopy_ramp(
                    prob,
                    &zero_x,
                    true,
                    0.0,
                    true,
                    0.2,
                    tol_rel,
                    max_newton_iters,
                    use_anderson,
                    anderson_m,
                    &mut total_iters,
                    &mut total_aa,
                    &mut source_steps_taken,
                    budget,
                );
                x = x_rf;
            }
        }
    } else {
        let budget = max_newton_iters.max(60) * 10;
        let step0 = 1.0 / (n_source_steps as f64);
        let (x_fin, _ok) = run_homotopy_ramp(
            prob,
            &x,
            true,
            1.0,
            true,
            step0,
            tol_rel,
            max_newton_iters,
            use_anderson,
            anderson_m,
            &mut total_iters,
            &mut total_aa,
            &mut source_steps_taken,
            budget,
        );
        x = x_fin;
    }

    // 4-stage strong-overdrive continuation fallback when source stepping stalls:
    // Stage 1: DC bias -> Stage 2: Gmin ramp (1e-3 -> 1e-6 -> 0.0) -> Stage 3: RF ramp -> Stage 4: Gmin=0 polish
    let (res_chk, _, _, _, _) = prob.eval_residual_and_jacobian(&x, &prob.i_src_full, false)?;
    let src_scale0 = vec_l2_norm(&prob.i_src_full).max(1.0);
    if use_source_stepping
        && (!vec_l2_norm(&res_chk).is_finite() || vec_l2_norm(&res_chk) / src_scale0 > tol_rel)
    {
        let gmin_stages = [1.0e-3_f64, 1.0e-6_f64, 0.0_f64];
        let mut x_g = vec![0.0_f64; prob.n_tot];
        let dc_src = prob.scaled_source(1.0, 0.0);
        for &gm in &gmin_stages {
            let stage_tol = if gm == 0.0 { 1.0e-9 } else { 1.0e-6 };
            let (x_dc_g, ok_dc_g, _, it_dc_g, aa_dc_g) = solve_stage_damped_newton_gmin(
                prob,
                gm,
                &x_g,
                &dc_src,
                stage_tol,
                max_newton_iters.max(40),
                use_anderson,
                anderson_m,
            );
            total_iters += it_dc_g;
            total_aa += aa_dc_g;
            source_steps_taken += 1;
            if ok_dc_g {
                x_g = x_dc_g;
            }
        }
        let budget_g = max_newton_iters.max(60) * 12;
        let (x_rf_g, ok_rf_g) = run_homotopy_ramp(
            prob,
            &x_g,
            false,
            1.0,
            true,
            0.1,
            tol_rel,
            max_newton_iters.max(60),
            use_anderson,
            anderson_m,
            &mut total_iters,
            &mut total_aa,
            &mut source_steps_taken,
            budget_g,
        );
        if ok_rf_g {
            x = x_rf_g;
        } else {
            let (x_pol, _, _, it_p, aa_p) = solve_stage_damped_newton(
                prob,
                &x_rf_g,
                &prob.i_src_full,
                tol_rel,
                max_newton_iters.max(60),
                use_anderson,
                anderson_m,
            );
            total_iters += it_p;
            total_aa += aa_p;
            x = x_pol;
        }
    }

    // Final exact evaluation of residual, I_nl, J_HB, J_nl, and lim_rhs at full source (Gmin = 0!)
    let (res, i_nl, j_hb_opt, j_nl_opt, max_lim_rhs) =
        prob.eval_residual_and_jacobian(&x, &prob.i_src_full, true)?;
    let res_norm = vec_l2_norm(&res);
    let src_scale = vec_l2_norm(&prob.i_src_full).max(1.0);
    let rel_res = res_norm / src_scale;
    let v_ext = prob.compute_v_ext(&x, &i_nl);

    Ok(HbSolveOutput {
        x,
        v_ext,
        i_nl,
        residual: res,
        j_hb: j_hb_opt.unwrap_or_else(|| vec![0.0; prob.n_tot * prob.n_tot]),
        j_nl: j_nl_opt.unwrap_or_else(|| vec![0.0; prob.n_tot * prob.n_tot]),
        converged: rel_res.is_finite() && rel_res <= tol_rel,
        residual_norm: res_norm,
        rel_residual: rel_res,
        max_abs_lim_rhs: max_lim_rhs,
        newton_iters: total_iters,
        anderson_accepts: total_aa,
        source_steps_taken,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1.0e3,
        continuation_strategy: strategy,
    })
}

fn unpack_complex_kp(vec_x: &[f64], k_freqs: usize, n_ext_ports: usize) -> (Vec<f64>, Vec<f64>) {
    let n_u = 1 + 2 * (k_freqs - 1);
    let mut re = vec![0.0_f64; k_freqs * n_ext_ports];
    let mut im = vec![0.0_f64; k_freqs * n_ext_ports];
    for p in 0..n_ext_ports {
        re[p] = vec_x[p * n_u];
        im[p] = 0.0;
        for k in 1..k_freqs {
            re[k * n_ext_ports + p] = vec_x[p * n_u + 2 * k - 1];
            im[k * n_ext_ports + p] = vec_x[p * n_u + 2 * k];
        }
    }
    (re, im)
}

fn pack_complex_kp_into_nodes(
    re: &[f64],
    im: &[f64],
    k_freqs: usize,
    n_ext_ports: usize,
    n_nodes: usize,
) -> Vec<f64> {
    let n_u = 1 + 2 * (k_freqs - 1);
    let mut out = vec![0.0_f64; n_nodes * n_u];
    for p in 0..n_ext_ports {
        out[p * n_u] = re[p];
        for k in 1..k_freqs {
            out[p * n_u + 2 * k - 1] = re[k * n_ext_ports + p];
            out[p * n_u + 2 * k] = im[k * n_ext_ports + p];
        }
    }
    out
}

fn extract_params_map(dict: &Bound<'_, PyDict>) -> PyResult<HashMap<String, f64>> {
    let mut map = HashMap::new();
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        let val: f64 = v.extract()?;
        map.insert(key, val);
    }
    Ok(map)
}

/// Build outward radial-MST traversal order & parent indices starting from smallest `|Gamma|`.
fn build_outward_smith_mst(gamma_re: &[f64], gamma_im: &[f64]) -> (Vec<usize>, Vec<isize>) {
    let m = gamma_re.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let ra = gamma_re[a] * gamma_re[a] + gamma_im[a] * gamma_im[a];
        let rb = gamma_re[b] * gamma_re[b] + gamma_im[b] * gamma_im[b];
        ra.total_cmp(&rb).then_with(|| a.cmp(&b))
    });
    let mut parents = vec![-1isize; m];
    for pos in 1..m {
        let u = order[pos];
        let gru = gamma_re[u];
        let giu = gamma_im[u];
        let mut best_p = order[0];
        let mut best_d2 = f64::INFINITY;
        for &cand in &order[..pos] {
            let dr = gru - gamma_re[cand];
            let di = giu - gamma_im[cand];
            let d2 = dr * dr + di * di;
            if d2 < best_d2 {
                best_d2 = d2;
                best_p = cand;
            }
        }
        parents[u] = best_p as isize;
    }
    (order, parents)
}

/// Compute `dF/d(Re Gamma)` and `dF/d(Im Gamma)` vectors for a tuned port over `harmonic_bins`.
#[allow(clippy::too_many_arguments)]
fn build_gamma_df_rhs(
    n_tot: usize,
    n_u: usize,
    target_port: usize,
    harmonic_bins: &[usize],
    v_ext: &[f64],
    dy_dre_re: &[f64],
    dy_dre_im: &[f64],
    dy_dim_re: &[f64],
    dy_dim_im: &[f64],
    di_dre_re: &[f64],
    di_dre_im: &[f64],
    di_dim_re: &[f64],
    di_dim_im: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut neg_df_dre = vec![0.0_f64; n_tot];
    let mut neg_df_dim = vec![0.0_f64; n_tot];
    let base = target_port * n_u;
    for (bi, &k) in harmonic_bins.iter().enumerate() {
        if k == 0 {
            let v0 = v_ext[base];
            neg_df_dre[base] = -(dy_dre_re[bi] * v0 - di_dre_re[bi]);
            neg_df_dim[base] = -(dy_dim_re[bi] * v0 - di_dim_re[bi]);
        } else {
            let u_re = base + 2 * k - 1;
            let u_im = base + 2 * k;
            let vr = v_ext[u_re];
            let vi = v_ext[u_im];
            // (dY_re + j dY_im) * (vr + j vi) - (dI_re + j dI_im)
            let fr_re = dy_dre_re[bi] * vr - dy_dre_im[bi] * vi - di_dre_re[bi];
            let fr_im = dy_dre_re[bi] * vi + dy_dre_im[bi] * vr - di_dre_im[bi];
            let fi_re = dy_dim_re[bi] * vr - dy_dim_im[bi] * vi - di_dim_re[bi];
            let fi_im = dy_dim_re[bi] * vi + dy_dim_im[bi] * vr - di_dim_im[bi];
            neg_df_dre[u_re] = -fr_re;
            neg_df_dre[u_im] = -fr_im;
            neg_df_dim[u_re] = -fi_re;
            neg_df_dim[u_im] = -fi_im;
        }
    }
    (neg_df_dre, neg_df_dim)
}

/// Push forward `dx/dp` to `dV_ext/dp = dx/dp + diag(R_s_full) * (J_nl * dx/dp)`.
fn map_dx_to_dv_ext(
    dx: &[f64],
    j_nl: &[f64],
    r_series: &[f64],
    n_u: usize,
    n_tot: usize,
) -> Vec<f64> {
    let mut dv = dx.to_vec();
    for (p, &rp) in r_series.iter().enumerate() {
        if rp == 0.0 {
            continue;
        }
        for u in 0..n_u {
            let row = p * n_u + u;
            let j_row = &j_nl[row * n_tot..(row + 1) * n_tot];
            let mut dot = 0.0_f64;
            for c in 0..n_tot {
                dot += j_row[c] * dx[c];
            }
            dv[row] += rp * dot;
        }
    }
    dv
}

/// PyO3 binding: solve multi-port Piecewise Harmonic Balance (1-tone or 2-tone quasi-periodic,
/// built-in analytical or dynamic OSDI v0.3/v0.4 compact model).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    phase_angles,
    y_em_re,
    y_em_im,
    i_src_re,
    i_src_im,
    device_kind,
    device_params,
    r_series,
    v_init_re=None,
    v_init_im=None,
    tol_rel=1e-11,
    max_newton_iters=80,
    use_source_stepping=true,
    use_anderson=true,
    anderson_m=5,
    n_source_steps=0,
    osdi_lib=None,
    osdi_model=None,
    osdi_port_terminals=None,
    osdi_grounded_terminals=None,
    osdi_temp_k=300.15
))]
pub fn solve_piecewise_hb_rs<'py>(
    py: Python<'py>,
    freqs_hz: PyReadonlyArray1<'py, f64>,
    phase_angles: PyReadonlyArray2<'py, f64>,
    y_em_re: PyReadonlyArray3<'py, f64>,
    y_em_im: PyReadonlyArray3<'py, f64>,
    i_src_re: PyReadonlyArray2<'py, f64>,
    i_src_im: PyReadonlyArray2<'py, f64>,
    device_kind: &str,
    device_params: &Bound<'py, PyDict>,
    r_series: Vec<f64>,
    v_init_re: Option<PyReadonlyArray2<'py, f64>>,
    v_init_im: Option<PyReadonlyArray2<'py, f64>>,
    tol_rel: f64,
    max_newton_iters: usize,
    use_source_stepping: bool,
    use_anderson: bool,
    anderson_m: usize,
    n_source_steps: usize,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<Vec<usize>>,
    osdi_grounded_terminals: Option<Vec<usize>>,
    osdi_temp_k: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let freqs_v: Vec<f64> = freqs_hz.as_slice()?.to_vec();
    let ph_arr = phase_angles.as_array();
    let k_freqs = freqs_v.len();
    let n_t = ph_arr.ncols();
    if ph_arr.nrows() != k_freqs {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "phase_angles nrows must match freqs_hz length",
        ));
    }
    let y_shape = y_em_re.as_array().shape().to_vec();
    let n_ext_hint = if y_shape.len() == 3 { y_shape[1] } else { 1 };
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();

    let device = build_evaluator_or_multi(
        device_kind,
        device_params,
        n_ext_hint,
        osdi_lib,
        osdi_model,
        osdi_port_terminals.as_deref(),
        osdi_grounded_terminals.as_deref(),
        osdi_temp_k,
        None,
    )?;
    let n_ext_ports = device.n_ext_ports();
    let n_nodes = device.n_total_nodes();

    let x_init_opt: Option<Vec<f64>> = match (v_init_re, v_init_im) {
        (Some(vr), Some(vi)) => {
            let vr_a = vr.as_array();
            let vi_a = vi.as_array();
            if vr_a.shape() != [k_freqs, n_ext_ports] || vi_a.shape() != [k_freqs, n_ext_ports] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "v_init_re/v_init_im shape must be (k_freqs, n_ext_ports)",
                ));
            }
            let vr_v: Vec<f64> = vr_a.iter().copied().collect();
            let vi_v: Vec<f64> = vi_a.iter().copied().collect();
            Some(pack_complex_kp_into_nodes(
                &vr_v,
                &vi_v,
                k_freqs,
                n_ext_ports,
                n_nodes,
            ))
        }
        _ => None,
    };

    let prob = HbProblem::new(
        &freqs_v, &ph_v, n_t, &yr_v, &yi_v, &sr_v, &si_v, &r_series, device,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_tot = prob.n_tot;

    let res = py
        .allow_threads(|| {
            solve_piecewise_hb_core(
                &prob,
                x_init_opt.as_deref(),
                tol_rel,
                max_newton_iters,
                use_source_stepping,
                use_anderson,
                anderson_m,
                n_source_steps,
            )
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let (ve_re, ve_im) = unpack_complex_kp(&res.v_ext, k_freqs, n_ext_ports);
    let (vi_re, vi_im) = unpack_complex_kp(&res.x, k_freqs, n_ext_ports);
    let (in_re, in_im) = unpack_complex_kp(&res.i_nl, k_freqs, n_ext_ports);

    let out = PyDict::new(py);
    out.set_item("v_ext_re", PyArray1::from_vec(py, ve_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_ext_im", PyArray1::from_vec(py, ve_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_int_re", PyArray1::from_vec(py, vi_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_int_im", PyArray1::from_vec(py, vi_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_re", PyArray1::from_vec(py, in_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_im", PyArray1::from_vec(py, in_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("x_vec", PyArray1::from_vec(py, res.x))?;
    out.set_item("residual_vec", PyArray1::from_vec(py, res.residual))?;
    out.set_item("j_hb", PyArray1::from_vec(py, res.j_hb).reshape([n_tot, n_tot])?)?;
    out.set_item("j_nl", PyArray1::from_vec(py, res.j_nl).reshape([n_tot, n_tot])?)?;
    out.set_item("converged", res.converged)?;
    out.set_item("residual_norm", res.residual_norm)?;
    out.set_item("rel_residual", res.rel_residual)?;
    out.set_item("max_abs_lim_rhs", res.max_abs_lim_rhs)?;
    out.set_item("n_internal_nodes", n_nodes - n_ext_ports)?;
    out.set_item("newton_iters", res.newton_iters)?;
    out.set_item("anderson_accepts", res.anderson_accepts)?;
    out.set_item("source_steps_taken", res.source_steps_taken)?;
    out.set_item("wall_time_ms", res.wall_time_ms)?;
    out.set_item("continuation_strategy", res.continuation_strategy)?;
    Ok(out)
}

/// PyO3 binding: solve heterogeneous multi-device Piecewise Harmonic Balance (e.g., balanced
/// dual-OSDI PA, push-pull stage, differential pair, diode ring mixer).
/// Each entry in `devices` is a Python dict with keys:
/// `{"device_kind": str, "params": dict, "node_map": list[int], "osdi_lib": str?, "osdi_model": str?,
///   "osdi_port_terminals": list[int]?, "osdi_grounded_terminals": list[int]?, "osdi_temp_k": float?}`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    phase_angles,
    y_em_re,
    y_em_im,
    i_src_re,
    i_src_im,
    devices,
    r_series,
    v_init_re=None,
    v_init_im=None,
    tol_rel=1e-11,
    max_newton_iters=80,
    use_source_stepping=true,
    use_anderson=true,
    anderson_m=5,
    n_source_steps=0
))]
pub fn solve_multi_device_hb_rs<'py>(
    py: Python<'py>,
    freqs_hz: PyReadonlyArray1<'py, f64>,
    phase_angles: PyReadonlyArray2<'py, f64>,
    y_em_re: PyReadonlyArray3<'py, f64>,
    y_em_im: PyReadonlyArray3<'py, f64>,
    i_src_re: PyReadonlyArray2<'py, f64>,
    i_src_im: PyReadonlyArray2<'py, f64>,
    devices: Vec<Bound<'py, PyDict>>,
    r_series: Vec<f64>,
    v_init_re: Option<PyReadonlyArray2<'py, f64>>,
    v_init_im: Option<PyReadonlyArray2<'py, f64>>,
    tol_rel: f64,
    max_newton_iters: usize,
    use_source_stepping: bool,
    use_anderson: bool,
    anderson_m: usize,
    n_source_steps: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let freqs_v: Vec<f64> = freqs_hz.as_slice()?.to_vec();
    let ph_arr = phase_angles.as_array();
    let k_freqs = freqs_v.len();
    let n_t = ph_arr.ncols();
    let y_shape = y_em_re.as_array().shape().to_vec();
    if y_shape.len() != 3 || y_shape[0] != k_freqs || y_shape[1] != y_shape[2] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "y_em_re shape must be (k_freqs, n_ext_ports, n_ext_ports)",
        ));
    }
    let n_ext_ports = y_shape[1];
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();

    let mut raw_instances: Vec<(Box<dyn HbDeviceEvaluator>, Vec<usize>)> =
        Vec::with_capacity(devices.len());
    for d in &devices {
        let kind: String = d
            .get_item("device_kind")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_else(|| "angelov_hemt".to_string());
        let params_map = match d.get_item("params")? {
            Some(pobj) => extract_params_map(pobj.downcast::<PyDict>()?)?,
            None => HashMap::new(),
        };
        let node_map: Vec<usize> = d
            .get_item("node_map")?
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("each device dict requires 'node_map'")
            })?
            .extract()?;
        let osdi_lib: Option<String> = d
            .get_item("osdi_lib")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
        let osdi_model: Option<String> = d
            .get_item("osdi_model")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
        let osdi_ports: Option<Vec<usize>> = d
            .get_item("osdi_port_terminals")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
        let osdi_gnds: Option<Vec<usize>> = d
            .get_item("osdi_grounded_terminals")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
        let osdi_temp: f64 = d
            .get_item("osdi_temp_k")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(300.15);
        let dev = build_device_evaluator(
            &kind,
            &params_map,
            osdi_lib.as_deref(),
            osdi_model.as_deref(),
            osdi_ports.as_deref(),
            osdi_gnds.as_deref(),
            osdi_temp,
            node_map.len(),
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        raw_instances.push((dev, node_map));
    }

    let multi_dev = MultiDeviceEvaluator::new(n_ext_ports, raw_instances)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_nodes = multi_dev.n_total_nodes();

    let x_init_opt: Option<Vec<f64>> = match (v_init_re, v_init_im) {
        (Some(vr), Some(vi)) => {
            let vr_a = vr.as_array();
            let vi_a = vi.as_array();
            if vr_a.shape() != [k_freqs, n_ext_ports] || vi_a.shape() != [k_freqs, n_ext_ports] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "v_init_re/v_init_im shape must be (k_freqs, n_ext_ports)",
                ));
            }
            let vr_v: Vec<f64> = vr_a.iter().copied().collect();
            let vi_v: Vec<f64> = vi_a.iter().copied().collect();
            Some(pack_complex_kp_into_nodes(
                &vr_v,
                &vi_v,
                k_freqs,
                n_ext_ports,
                n_nodes,
            ))
        }
        _ => None,
    };

    let prob = HbProblem::new(
        &freqs_v,
        &ph_v,
        n_t,
        &yr_v,
        &yi_v,
        &sr_v,
        &si_v,
        &r_series,
        Box::new(multi_dev),
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_tot = prob.n_tot;

    let res = py
        .allow_threads(|| {
            solve_piecewise_hb_core(
                &prob,
                x_init_opt.as_deref(),
                tol_rel,
                max_newton_iters,
                use_source_stepping,
                use_anderson,
                anderson_m,
                n_source_steps,
            )
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let (ve_re, ve_im) = unpack_complex_kp(&res.v_ext, k_freqs, n_ext_ports);
    let (vi_re, vi_im) = unpack_complex_kp(&res.x, k_freqs, n_ext_ports);
    let (in_re, in_im) = unpack_complex_kp(&res.i_nl, k_freqs, n_ext_ports);

    let out = PyDict::new(py);
    out.set_item("v_ext_re", PyArray1::from_vec(py, ve_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_ext_im", PyArray1::from_vec(py, ve_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_int_re", PyArray1::from_vec(py, vi_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_int_im", PyArray1::from_vec(py, vi_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_re", PyArray1::from_vec(py, in_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_im", PyArray1::from_vec(py, in_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("x_vec", PyArray1::from_vec(py, res.x))?;
    out.set_item("residual_vec", PyArray1::from_vec(py, res.residual))?;
    out.set_item("j_hb", PyArray1::from_vec(py, res.j_hb).reshape([n_tot, n_tot])?)?;
    out.set_item("j_nl", PyArray1::from_vec(py, res.j_nl).reshape([n_tot, n_tot])?)?;
    out.set_item("converged", res.converged)?;
    out.set_item("residual_norm", res.residual_norm)?;
    out.set_item("rel_residual", res.rel_residual)?;
    out.set_item("max_abs_lim_rhs", res.max_abs_lim_rhs)?;
    out.set_item("n_internal_nodes", n_nodes - n_ext_ports)?;
    out.set_item("n_devices", devices.len())?;
    out.set_item("newton_iters", res.newton_iters)?;
    out.set_item("anderson_accepts", res.anderson_accepts)?;
    out.set_item("source_steps_taken", res.source_steps_taken)?;
    out.set_item("wall_time_ms", res.wall_time_ms)?;
    out.set_item("continuation_strategy", res.continuation_strategy)?;
    Ok(out)
}

/// Helper: build either a single-device or heterogeneous multi-device evaluator from PyO3 inputs.
#[allow(clippy::too_many_arguments)]
fn build_evaluator_or_multi<'py>(
    device_kind: &str,
    device_params: &Bound<'py, PyDict>,
    n_ext_ports: usize,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<&[usize]>,
    osdi_grounded_terminals: Option<&[usize]>,
    osdi_temp_k: f64,
    devices: Option<Vec<Bound<'py, PyDict>>>,
) -> PyResult<Box<dyn HbDeviceEvaluator>> {
    if let Some(dev_list) = devices {
        let mut raw_instances: Vec<(Box<dyn HbDeviceEvaluator>, Vec<usize>)> =
            Vec::with_capacity(dev_list.len());
        for d in &dev_list {
            let kind: String = d
                .get_item("device_kind")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| "angelov_hemt".to_string());
            let pmap = match d.get_item("params")? {
                Some(pobj) => extract_params_map(pobj.downcast::<PyDict>()?)?,
                None => HashMap::new(),
            };
            let nmap: Vec<usize> = d
                .get_item("node_map")?
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("each device dict requires 'node_map'")
                })?
                .extract()?;
            let o_lib: Option<String> = d
                .get_item("osdi_lib")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            let o_mod: Option<String> = d
                .get_item("osdi_model")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            let o_ports: Option<Vec<usize>> = d
                .get_item("osdi_port_terminals")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            let o_gnds: Option<Vec<usize>> = d
                .get_item("osdi_grounded_terminals")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            let o_temp: f64 = d
                .get_item("osdi_temp_k")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(300.15);
            let inst = build_device_evaluator(
                &kind,
                &pmap,
                o_lib.as_deref(),
                o_mod.as_deref(),
                o_ports.as_deref(),
                o_gnds.as_deref(),
                o_temp,
                nmap.len(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
            raw_instances.push((inst, nmap));
        }
        Ok(Box::new(
            MultiDeviceEvaluator::new(n_ext_ports, raw_instances)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ))
    } else {
        let params_map = extract_params_map(device_params)?;
        build_device_evaluator(
            device_kind,
            &params_map,
            osdi_lib,
            osdi_model,
            osdi_port_terminals,
            osdi_grounded_terminals,
            osdi_temp_k,
            n_ext_ports,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

/// Compute exact complex two-sided HB small-signal conversion matrix `J_conv(f_ss)`,
/// Platzker Normalized Determinant Function `NDF(f_ss)`, and optional cyclostationary
/// PTV HB noise metrics (`nf_ssb_db`, `nf_dsb_db`, `conversion_gain_db`, `phase_noise_dbc_hz`,
/// `am_noise_dbc_hz`) reusing the same `faer` partial-pivoting LU factorization via `Conj::Yes`.
#[allow(clippy::too_many_arguments)]
fn complex_from_log_polar(log_abs: f64, arg: f64, sign: f64) -> num_complex::Complex64 {
    if log_abs < -745.0 {
        return num_complex::Complex64::new(0.0, 0.0);
    }
    let c = arg.cos();
    let s = arg.sin();
    let mag = if log_abs > 709.0 {
        f64::INFINITY
    } else {
        log_abs.exp()
    };
    let re = if mag.is_infinite() && c.abs() <= 1.0e-15 {
        0.0
    } else {
        sign * mag * c
    };
    let im = if mag.is_infinite() && s.abs() <= 1.0e-15 {
        0.0
    } else {
        sign * mag * s
    };
    num_complex::Complex64::new(re, im)
}

fn logdet_from_lu(
    lu: &faer::linalg::solvers::PartialPivLu<faer::c64>,
    dim: usize,
) -> (f64, f64, f64, bool) {
    let u = lu.U();
    let mut log_abs = 0.0_f64;
    let mut log_comp = 0.0_f64;
    let mut arg_sum = 0.0_f64;
    let mut arg_comp = 0.0_f64;
    let mut is_zero = false;
    for i in 0..dim {
        let ui = u[(i, i)];
        let mag = ui.re.hypot(ui.im);
        if mag == 0.0 || !mag.is_finite() {
            is_zero = true;
            break;
        }
        let y_l = mag.ln() - log_comp;
        let t_l = log_abs + y_l;
        log_comp = (t_l - log_abs) - y_l;
        log_abs = t_l;

        let y_a = ui.im.atan2(ui.re) - arg_comp;
        let t_a = arg_sum + y_a;
        arg_comp = (t_a - arg_sum) - y_a;
        arg_sum = t_a;
    }
    let fwd = lu.P().arrays().0;
    let mut visited = vec![false; dim];
    let mut sign = 1.0_f64;
    for i in 0..dim {
        if visited[i] {
            continue;
        }
        let mut cur = i;
        let mut cycle = 0usize;
        while !visited[cur] {
            visited[cur] = true;
            cur = fwd[cur];
            cycle += 1;
        }
        if cycle > 1 && (cycle - 1) % 2 == 1 {
            sign = -sign;
        }
    }
    (log_abs, arg_sum, sign, is_zero)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    f0_hz,
    n_harmonics,
    x_vec,
    f_ss_hz,
    y_em_ss_re,
    y_em_ss_im,
    device_kind,
    device_params,
    n_ext_ports=1,
    osdi_lib=None,
    osdi_model=None,
    osdi_port_terminals=None,
    osdi_grounded_terminals=None,
    osdi_temp_k=300.15,
    devices=None,
    compute_noise=false,
    temp_k=290.0,
    target_port=1,
    target_sideband=0,
    input_port=0,
    input_sideband=1,
    flicker_kf=0.0,
    flicker_af=1.0
))]
pub fn solve_hb_conversion_matrix_rs<'py>(
    py: Python<'py>,
    f0_hz: f64,
    n_harmonics: usize,
    x_vec: PyReadonlyArray1<'py, f64>,
    f_ss_hz: PyReadonlyArray1<'py, f64>,
    y_em_ss_re: PyReadonlyArray3<'py, f64>,
    y_em_ss_im: PyReadonlyArray3<'py, f64>,
    device_kind: &str,
    device_params: &Bound<'py, PyDict>,
    n_ext_ports: usize,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<Vec<usize>>,
    osdi_grounded_terminals: Option<Vec<usize>>,
    osdi_temp_k: f64,
    devices: Option<Vec<Bound<'py, PyDict>>>,
    compute_noise: bool,
    temp_k: f64,
    target_port: usize,
    target_sideband: i32,
    input_port: usize,
    input_sideband: i32,
    flicker_kf: f64,
    flicker_af: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use num_complex::Complex64;

    const K_BOLTZMANN: f64 = 1.380_649e-23;

    let h = n_harmonics as i32;
    let n_sb = 2 * n_harmonics + 1;
    let k_freqs = n_harmonics + 1;
    let n_t = ((4 * n_harmonics + 2).max(16)).next_power_of_two();
    let x_sl = x_vec.as_slice()?;
    let fss_sl = f_ss_hz.as_slice()?;
    let n_fs = fss_sl.len();
    let dev = build_evaluator_or_multi(
        device_kind,
        device_params,
        n_ext_ports,
        osdi_lib,
        osdi_model,
        osdi_port_terminals.as_deref(),
        osdi_grounded_terminals.as_deref(),
        osdi_temp_k,
        devices,
    )?;
    let n_nodes = dev.n_total_nodes();
    let n_u = 1 + 2 * n_harmonics;
    if x_sl.len() != n_nodes * n_u {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "x_vec length {} != n_nodes ({n_nodes}) * n_u ({n_u})",
            x_sl.len()
        )));
    }
    let yr_a = y_em_ss_re.as_array();
    let yi_a = y_em_ss_im.as_array();
    let n_sb_y = yr_a.shape()[0];
    if yr_a.shape() != [n_fs * n_sb, n_ext_ports, n_ext_ports] {
        // Accept shape (n_fs * n_sb, P, P)
        if n_sb_y != n_fs * n_sb {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "y_em_ss_re first dim {} must equal n_fs*n_sb ({})",
                n_sb_y,
                n_fs * n_sb
            )));
        }
    }
    let yr_v: Vec<f64> = yr_a.iter().copied().collect();
    let yi_v: Vec<f64> = yi_a.iter().copied().collect();

    // Synthesize large-signal time-domain waveforms v(t_n)
    let mut v_time = vec![0.0_f64; n_nodes * n_t];
    for p in 0..n_nodes {
        let base_x = p * n_u;
        for n in 0..n_t {
            let mut v = x_sl[base_x];
            for k in 1..k_freqs {
                let th = 2.0 * PI * (k as f64) * (n as f64) / (n_t as f64);
                v += x_sl[base_x + 2 * k - 1] * th.cos() - x_sl[base_x + 2 * k] * th.sin();
            }
            v_time[p * n_t + n] = v;
        }
    }
    let mut i_time = vec![0.0_f64; n_nodes * n_t];
    let mut q_time = vec![0.0_f64; n_nodes * n_t];
    let mut g_time = vec![0.0_f64; n_nodes * n_nodes * n_t];
    let mut c_time = vec![0.0_f64; n_nodes * n_nodes * n_t];
    dev.eval_batch_time_domain(
        &v_time,
        n_t,
        true,
        &mut i_time,
        &mut q_time,
        Some(&mut g_time),
        Some(&mut c_time),
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    // Build Fourier coefficients G_m, C_m for m in -(2H)..(2H)
    let max_m = 2 * h;
    let m_len = (2 * max_m + 1) as usize;
    let inv_nt = 1.0 / (n_t as f64);
    let mut g_fourier = vec![Complex64::new(0.0, 0.0); n_nodes * n_nodes * m_len];
    let mut c_fourier = vec![Complex64::new(0.0, 0.0); n_nodes * n_nodes * m_len];
    for r in 0..n_nodes {
        for c in 0..n_nodes {
            let gt = &g_time[(r * n_nodes + c) * n_t..(r * n_nodes + c + 1) * n_t];
            let ct = &c_time[(r * n_nodes + c) * n_t..(r * n_nodes + c + 1) * n_t];
            for m in -max_m..=max_m {
                let mut sg = Complex64::new(0.0, 0.0);
                let mut sc = Complex64::new(0.0, 0.0);
                for n in 0..n_t {
                    let th = -2.0 * PI * (m as f64) * (n as f64) / (n_t as f64);
                    let e = Complex64::new(th.cos(), th.sin());
                    sg += gt[n] * e;
                    sc += ct[n] * e;
                }
                let mi = (m + max_m) as usize;
                g_fourier[(r * n_nodes + c) * m_len + mi] = sg * inv_nt;
                c_fourier[(r * n_nodes + c) * m_len + mi] = sc * inv_nt;
            }
        }
    }

    // Complex log-determinant uses module-level `logdet_from_lu` + `complex_from_log_polar`
    // (prevents f64 underflow at high harmonic counts and inf * 0.0 = NaN on overflow).

    let dim = n_nodes * n_sb;

    // Precompute cyclostationary device noise Fourier coefficients S_m(p) if compute_noise=true
    let mut s_dev_fourier = vec![Complex64::new(0.0, 0.0); n_nodes * m_len];
    let mut i_flicker_rms = vec![0.0_f64; n_nodes];
    if compute_noise {
        let mut s_dev_all = vec![0.0_f64; n_nodes * n_t];
        dev.eval_noise_psd_time(&v_time, &i_time, &g_time, n_t, temp_k, &mut s_dev_all);
        for p in 0..n_nodes {
            let mut i_abs_mean = 0.0_f64;
            let s_t = &s_dev_all[p * n_t..(p + 1) * n_t];
            for n in 0..n_t {
                i_abs_mean += i_time[p * n_t + n].abs() * inv_nt;
            }
            i_flicker_rms[p] = i_abs_mean;
            for m in -max_m..=max_m {
                let mut acc_s = Complex64::new(0.0, 0.0);
                for (n, &st_val) in s_t.iter().enumerate().take(n_t) {
                    let th = -2.0 * PI * (m as f64) * (n as f64) / (n_t as f64);
                    acc_s += st_val * Complex64::new(th.cos(), th.sin());
                }
                let mi = (m + max_m) as usize;
                s_dev_fourier[p * m_len + mi] = acc_s * inv_nt;
            }
        }
    }

    let tgt_p_safe = target_port.min(n_ext_ports.saturating_sub(1));
    let in_p_safe = input_port.min(n_ext_ports.saturating_sub(1));
    let tgt_sb_idx = (target_sideband.clamp(-h, h) + h) as usize;
    let in_sb_idx = (input_sideband.clamp(-h, h) + h) as usize;
    let img_sb_idx = ((-input_sideband).clamp(-h, h) + h) as usize;
    let k0_sb = n_harmonics;
    let (v_carrier_sq, e_2jphi_conj) = if n_harmonics >= 1 && tgt_p_safe * n_u + 2 < x_sl.len() {
        let vr = x_sl[tgt_p_safe * n_u + 1];
        let vi = x_sl[tgt_p_safe * n_u + 2];
        let v_sq = vr * vr + vi * vi;
        if v_sq > 1.0e-24 {
            let v1 = Complex64::new(vr, vi) / v_sq.sqrt();
            (v_sq, (v1 * v1).conj())
        } else {
            (0.0, Complex64::new(1.0, 0.0))
        }
    } else {
        (0.0, Complex64::new(1.0, 0.0))
    };

    let solve_one_fi = |fi: usize| {
        let f_s = fss_sl[fi];
        let mut j_act = vec![Complex64::new(0.0, 0.0); dim * dim];
        let mut j_ref = vec![Complex64::new(0.0, 0.0); dim * dim];
        for r in 0..n_nodes {
            for c in 0..n_nodes {
                for kr in 0..n_sb {
                    let k_r = kr as i32 - h;
                    let w_row = 2.0 * PI * (f_s + (k_r as f64) * f0_hz);
                    for kc in 0..n_sb {
                        let k_c = kc as i32 - h;
                        let m = k_r - k_c;
                        let mi = (m + max_m) as usize;
                        let gm = g_fourier[(r * n_nodes + c) * m_len + mi];
                        let cm = c_fourier[(r * n_nodes + c) * m_len + mi];
                        let entry = gm + Complex64::new(0.0, w_row) * cm;
                        let row_i = kr * n_nodes + r;
                        let col_i = kc * n_nodes + c;
                        j_act[row_i * dim + col_i] = entry;
                        let cm_tr = c_fourier[(c * n_nodes + r) * m_len + mi];
                        let c_sym = 0.5 * (cm + cm_tr);
                        let g_pass = if r == c {
                            Complex64::new(gm.re.max(0.0), gm.im)
                        } else {
                            Complex64::new(0.0, 0.0)
                        };
                        j_ref[row_i * dim + col_i] = g_pass + Complex64::new(0.0, w_row) * c_sym;
                    }
                }
            }
        }
        // Add external EM admittance Y_EM(f_s + k*f0)
        for k_idx in 0..n_sb {
            let y_base = (fi * n_sb + k_idx) * n_ext_ports * n_ext_ports;
            for r in 0..n_ext_ports {
                for c in 0..n_ext_ports {
                    let z = Complex64::new(
                        yr_v[y_base + r * n_ext_ports + c],
                        yi_v[y_base + r * n_ext_ports + c],
                    );
                    let row_i = k_idx * n_nodes + r;
                    let col_i = k_idx * n_nodes + c;
                    j_act[row_i * dim + col_i] += z;
                    j_ref[row_i * dim + col_i] += z;
                }
            }
        }

        // Factor J_act EXACTLY ONCE; reuse LU for det(J_act), Z_conv, target noise & 2-col AM/PM!
        let a_act = Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
            let z = j_act[i * dim + j];
            faer::c64::new(z.re, z.im)
        });
        let lu = a_act.partial_piv_lu();
        let (log_act, arg_act, sign_act, zero_act) = logdet_from_lu(&lu, dim);
        let d_act = if zero_act {
            Complex64::new(0.0, 0.0)
        } else {
            complex_from_log_polar(log_act, arg_act, sign_act)
        };

        let a_ref = Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
            let z = j_ref[i * dim + j];
            faer::c64::new(z.re, z.im)
        });
        let lu_ref = a_ref.partial_piv_lu();
        let (log_ref, arg_ref, sign_ref, zero_ref) = logdet_from_lu(&lu_ref, dim);

        let ndf = if zero_ref {
            Complex64::new(1.0, 0.0)
        } else if zero_act {
            Complex64::new(0.0, 0.0)
        } else {
            complex_from_log_polar(log_act - log_ref, arg_act - arg_ref, sign_act * sign_ref)
        };

        let mut rhs = Mat::<faer::c64>::zeros(dim, n_ext_ports);
        for p in 0..n_ext_ports {
            rhs[(k0_sb * n_nodes + p, p)] = faer::c64::new(1.0, 0.0);
        }
        lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());
        let mut z_loc_re = vec![0.0_f64; n_sb * n_ext_ports * n_ext_ports];
        let mut z_loc_im = vec![0.0_f64; n_sb * n_ext_ports * n_ext_ports];
        for ks in 0..n_sb {
            let base = ks * n_ext_ports * n_ext_ports;
            for r in 0..n_ext_ports {
                for c in 0..n_ext_ports {
                    let v = rhs[(ks * n_nodes + r, c)];
                    z_loc_re[base + r * n_ext_ports + c] = v.re;
                    z_loc_im[base + r * n_ext_ports + c] = v.im;
                }
            }
        }

        let mut nf_ssb_i = 0.0_f64;
        let mut nf_dsb_i = 0.0_f64;
        let mut gain_i = 0.0_f64;
        let mut pm_dbc_i = -300.0_f64;
        let mut am_dbc_i = -300.0_f64;
        let mut s_vv_i = 0.0_f64;
        let mut s_pm_i = 0.0_f64;
        let mut s_am_i = 0.0_f64;

        if compute_noise {
            let f_flick = f_s.abs().max(1.0);
            // Helper: evaluate Hermitian noise covariance entry w_a^H * C_I * w_b
            // including passive EM thermal noise, device cyclostationary Toeplitz noise,
            // and baseband (k=0) 1/f flicker noise upconverted via H_{sb, 0}.
            let eval_noise_cov = |wa: &[Complex64], wb: &[Complex64]| -> Complex64 {
                let mut acc = Complex64::new(0.0, 0.0);
                // 1) EM passive thermal noise per sideband: 4 k_B T * 0.5 * (Y_em + Y_em^H)
                for k_idx in 0..n_sb {
                    let y_base = (fi * n_sb + k_idx) * n_ext_ports * n_ext_ports;
                    for r in 0..n_ext_ports {
                        let wr = wa[k_idx * n_nodes + r];
                        for c in 0..n_ext_ports {
                            let wc = wb[k_idx * n_nodes + c];
                            let y_rc = Complex64::new(
                                yr_v[y_base + r * n_ext_ports + c],
                                yi_v[y_base + r * n_ext_ports + c],
                            );
                            let y_cr = Complex64::new(
                                yr_v[y_base + c * n_ext_ports + r],
                                yi_v[y_base + c * n_ext_ports + r],
                            );
                            let g_h = 0.5 * (y_rc + y_cr.conj());
                            let s_rc = 4.0 * K_BOLTZMANN * temp_k.max(0.0) * g_h;
                            acc += wr.conj() * s_rc * wc;
                        }
                    }
                }
                // 2) Device cyclostationary Toeplitz noise + baseband k=0 1/f upconversion
                for p in 0..n_nodes {
                    for kr in 0..n_sb {
                        let k_r = kr as i32 - h;
                        let wr = wa[kr * n_nodes + p];
                        for kc in 0..n_sb {
                            let k_c = kc as i32 - h;
                            let m = k_r - k_c;
                            let mi = (m + max_m) as usize;
                            let s_m = s_dev_fourier[p * m_len + mi];
                            let wc = wb[kc * n_nodes + p];
                            acc += wr.conj() * s_m * wc;
                        }
                    }
                    if flicker_kf > 0.0 {
                        // Baseband k=0 flicker noise upconverted to target/carrier sideband via H_{sb,0}
                        let idx_k0 = k0_sb * n_nodes + p;
                        let s_fl = flicker_kf * i_flicker_rms[p].powf(flicker_af) / f_flick;
                        acc += wa[idx_k0].conj() * s_fl * wb[idx_k0];
                    }
                }
                acc
            };

            // Solve J_act^H * w = e_target reusing the exact same partial_piv_lu!
            let idx_tgt = tgt_sb_idx * n_nodes + tgt_p_safe;
            let mut w_rhs = Mat::<faer::c64>::zeros(dim, 1);
            w_rhs[(idx_tgt, 0)] = faer::c64::new(1.0, 0.0);
            lu.solve_transpose_in_place_with_conj(Conj::Yes, w_rhs.as_mut());
            let w: Vec<Complex64> = (0..dim)
                .map(|i| Complex64::new(w_rhs[(i, 0)].re, w_rhs[(i, 0)].im))
                .collect();

            let s_vv_total = eval_noise_cov(&w, &w).re.max(1.0e-30);
            s_vv_i = s_vv_total;

            let idx_in = in_sb_idx * n_nodes + in_p_safe;
            let idx_img = img_sb_idx * n_nodes + in_p_safe;
            let t_sig = w[idx_in].norm_sqr();
            let t_img = if img_sb_idx != in_sb_idx {
                w[idx_img].norm_sqr()
            } else {
                0.0
            };
            let y_in_base = (fi * n_sb + in_sb_idx) * n_ext_ports * n_ext_ports;
            let g_s = yr_v[y_in_base + in_p_safe * n_ext_ports + in_p_safe].max(1.0e-12);
            let y_tgt_base = (fi * n_sb + tgt_sb_idx) * n_ext_ports * n_ext_ports;
            let g_l = yr_v[y_tgt_base + tgt_p_safe * n_ext_ports + tgt_p_safe].max(1.0e-12);
            let g_c = (4.0 * g_s * g_l * t_sig).max(1.0e-30);
            gain_i = 10.0 * g_c.log10();

            let s_src_sig = (4.0 * K_BOLTZMANN * temp_k.max(1.0e-6) * g_s * t_sig).max(1.0e-60);
            let s_src_img = 4.0 * K_BOLTZMANN * temp_k.max(1.0e-6) * g_s * t_img;
            let f_ssb = (s_vv_total / s_src_sig).max(1.0);
            let f_dsb = (s_vv_total / (s_src_sig + s_src_img).max(1.0e-60)).max(1.0);
            nf_ssb_i = 10.0 * f_ssb.log10();
            nf_dsb_i = 10.0 * f_dsb.log10();

            // Separate PM (quadrature) vs AM (in-phase) noise via 2-column adjoint solve [e_usb, e_lsb]
            if v_carrier_sq > 1.0e-24 && n_harmonics >= 1 {
                let idx_usb = (n_harmonics + 1) * n_nodes + tgt_p_safe;
                let idx_lsb = (n_harmonics - 1) * n_nodes + tgt_p_safe;
                let mut w2_rhs = Mat::<faer::c64>::zeros(dim, 2);
                w2_rhs[(idx_usb, 0)] = faer::c64::new(1.0, 0.0);
                w2_rhs[(idx_lsb, 1)] = faer::c64::new(1.0, 0.0);
                lu.solve_transpose_in_place_with_conj(Conj::Yes, w2_rhs.as_mut());
                let w_usb: Vec<Complex64> = (0..dim)
                    .map(|i| Complex64::new(w2_rhs[(i, 0)].re, w2_rhs[(i, 0)].im))
                    .collect();
                let w_lsb: Vec<Complex64> = (0..dim)
                    .map(|i| Complex64::new(w2_rhs[(i, 1)].re, w2_rhs[(i, 1)].im))
                    .collect();
                // 2x2 correlated sideband noise covariance Sigma = [[s_pp, s_pm], [s_mp, s_mm]]
                let s_pp = eval_noise_cov(&w_usb, &w_usb).re.max(0.0);
                let s_mm = eval_noise_cov(&w_lsb, &w_lsb).re.max(0.0);
                let s_pm_cov = eval_noise_cov(&w_usb, &w_lsb);
                let cross = 2.0 * (e_2jphi_conj * s_pm_cov).re;
                let s_am = (0.5 * (s_pp + s_mm + cross)).max(1.0e-30);
                let s_pm = (0.5 * (s_pp + s_mm - cross)).max(1.0e-30);
                s_am_i = s_am;
                s_pm_i = s_pm;
                am_dbc_i = 10.0 * ((0.5 * s_am) / v_carrier_sq).max(1.0e-30).log10();
                pm_dbc_i = 10.0 * ((0.5 * s_pm) / v_carrier_sq).max(1.0e-30).log10();
            }
        }

        (
            ndf, d_act, z_loc_re, z_loc_im, nf_ssb_i, nf_dsb_i, gain_i, pm_dbc_i, am_dbc_i,
            s_vv_i, s_pm_i, s_am_i,
        )
    };

    // Release GIL and parallelize offset-frequency sweep via rayon (deterministic ordered collect)
    let results: Vec<_> = py.allow_threads(|| {
        if crate::is_deterministic_mode() || n_fs <= 1 {
            (0..n_fs).map(solve_one_fi).collect()
        } else {
            (0..n_fs).into_par_iter().map(solve_one_fi).collect()
        }
    });

    let mut ndf_re = vec![0.0_f64; n_fs];
    let mut ndf_im = vec![0.0_f64; n_fs];
    let mut det_full_re = vec![0.0_f64; n_fs];
    let mut det_full_im = vec![0.0_f64; n_fs];
    let mut y_conv_re = vec![0.0_f64; n_fs * n_sb * n_ext_ports * n_ext_ports];
    let mut y_conv_im = vec![0.0_f64; n_fs * n_sb * n_ext_ports * n_ext_ports];
    let mut nf_ssb_db = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut nf_dsb_db = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut conversion_gain_db = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut phase_noise_dbc_hz = vec![-300.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut am_noise_dbc_hz = vec![-300.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut s_vv_out_vec = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut s_pm_out_vec = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];
    let mut s_am_out_vec = vec![0.0_f64; if compute_noise { n_fs } else { 0 }];

    let stride_z = n_sb * n_ext_ports * n_ext_ports;
    for (fi, r) in results.into_iter().enumerate() {
        ndf_re[fi] = r.0.re;
        ndf_im[fi] = r.0.im;
        det_full_re[fi] = r.1.re;
        det_full_im[fi] = r.1.im;
        let off = fi * stride_z;
        y_conv_re[off..off + stride_z].copy_from_slice(&r.2);
        y_conv_im[off..off + stride_z].copy_from_slice(&r.3);
        if compute_noise {
            nf_ssb_db[fi] = r.4;
            nf_dsb_db[fi] = r.5;
            conversion_gain_db[fi] = r.6;
            phase_noise_dbc_hz[fi] = r.7;
            am_noise_dbc_hz[fi] = r.8;
            s_vv_out_vec[fi] = r.9;
            s_pm_out_vec[fi] = r.10;
            s_am_out_vec[fi] = r.11;
        }
    }

    let out = PyDict::new(py);
    out.set_item("ndf_re", PyArray1::from_vec(py, ndf_re))?;
    out.set_item("ndf_im", PyArray1::from_vec(py, ndf_im))?;
    out.set_item("det_full_re", PyArray1::from_vec(py, det_full_re))?;
    out.set_item("det_full_im", PyArray1::from_vec(py, det_full_im))?;
    out.set_item(
        "z_conv_re",
        PyArray1::from_vec(py, y_conv_re).reshape([n_fs, n_sb, n_ext_ports, n_ext_ports])?,
    )?;
    out.set_item(
        "z_conv_im",
        PyArray1::from_vec(py, y_conv_im).reshape([n_fs, n_sb, n_ext_ports, n_ext_ports])?,
    )?;
    out.set_item("n_sidebands", n_sb)?;
    if compute_noise {
        out.set_item("nf_ssb_db", PyArray1::from_vec(py, nf_ssb_db))?;
        out.set_item("nf_dsb_db", PyArray1::from_vec(py, nf_dsb_db))?;
        out.set_item("conversion_gain_db", PyArray1::from_vec(py, conversion_gain_db))?;
        out.set_item("phase_noise_dbc_hz", PyArray1::from_vec(py, phase_noise_dbc_hz))?;
        out.set_item("am_noise_dbc_hz", PyArray1::from_vec(py, am_noise_dbc_hz))?;
        out.set_item("s_vv_out", PyArray1::from_vec(py, s_vv_out_vec))?;
        out.set_item("s_pm_out", PyArray1::from_vec(py, s_pm_out_vec))?;
        out.set_item("s_am_out", PyArray1::from_vec(py, s_am_out_vec))?;
    }
    Ok(out)
}

/// PyO3 binding: evaluate HB residual and exact analytical conversion-matrix Jacobian at `x_vec`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    phase_angles,
    y_em_re,
    y_em_im,
    i_src_re,
    i_src_im,
    device_kind,
    device_params,
    r_series,
    x_vec,
    osdi_lib=None,
    osdi_model=None,
    osdi_port_terminals=None,
    osdi_grounded_terminals=None,
    osdi_temp_k=300.15
))]
pub fn eval_hb_residual_and_jacobian_rs<'py>(
    py: Python<'py>,
    freqs_hz: PyReadonlyArray1<'py, f64>,
    phase_angles: PyReadonlyArray2<'py, f64>,
    y_em_re: PyReadonlyArray3<'py, f64>,
    y_em_im: PyReadonlyArray3<'py, f64>,
    i_src_re: PyReadonlyArray2<'py, f64>,
    i_src_im: PyReadonlyArray2<'py, f64>,
    device_kind: &str,
    device_params: &Bound<'py, PyDict>,
    r_series: Vec<f64>,
    x_vec: PyReadonlyArray1<'py, f64>,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<Vec<usize>>,
    osdi_grounded_terminals: Option<Vec<usize>>,
    osdi_temp_k: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let freqs_v: Vec<f64> = freqs_hz.as_slice()?.to_vec();
    let ph_arr = phase_angles.as_array();
    let k_freqs = freqs_v.len();
    let n_t = ph_arr.ncols();
    let y_shape = y_em_re.as_array().shape().to_vec();
    let n_ext_hint = if y_shape.len() == 3 { y_shape[1] } else { 1 };
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();
    let xv: Vec<f64> = x_vec.as_slice()?.to_vec();

    let device = build_evaluator_or_multi(
        device_kind,
        device_params,
        n_ext_hint,
        osdi_lib,
        osdi_model,
        osdi_port_terminals.as_deref(),
        osdi_grounded_terminals.as_deref(),
        osdi_temp_k,
        None,
    )?;
    let n_ext_ports = device.n_ext_ports();
    let prob = HbProblem::new(
        &freqs_v, &ph_v, n_t, &yr_v, &yi_v, &sr_v, &si_v, &r_series, device,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_tot = prob.n_tot;
    if xv.len() != n_tot {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "x_vec length {} must equal n_tot {}",
            xv.len(),
            n_tot
        )));
    }

    let (res, i_nl, j_hb_opt, j_nl_opt, v_ext, max_lim_rhs) = py
        .allow_threads(|| -> Result<_, String> {
            let (r, inl, jh, jn, lim) =
                prob.eval_residual_and_jacobian(&xv, &prob.i_src_full, true)?;
            let ve = prob.compute_v_ext(&xv, &inl);
            Ok((r, inl, jh, jn, ve, lim))
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let (ve_re, ve_im) = unpack_complex_kp(&v_ext, k_freqs, n_ext_ports);
    let (in_re, in_im) = unpack_complex_kp(&i_nl, k_freqs, n_ext_ports);

    let out = PyDict::new(py);
    out.set_item("residual_vec", PyArray1::from_vec(py, res))?;
    out.set_item(
        "j_hb",
        PyArray1::from_vec(py, j_hb_opt.unwrap_or_default()).reshape([n_tot, n_tot])?,
    )?;
    out.set_item(
        "j_nl",
        PyArray1::from_vec(py, j_nl_opt.unwrap_or_default()).reshape([n_tot, n_tot])?,
    )?;
    out.set_item("v_ext_re", PyArray1::from_vec(py, ve_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("v_ext_im", PyArray1::from_vec(py, ve_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_re", PyArray1::from_vec(py, in_re).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("i_nl_im", PyArray1::from_vec(py, in_im).reshape([k_freqs, n_ext_ports])?)?;
    out.set_item("max_abs_lim_rhs", max_lim_rhs)?;
    Ok(out)
}

/// PyO3 binding: single-factorization real-transpose HB adjoint solve `J_HB^T * Lambda = dG/dX`.
#[pyfunction]
pub fn solve_hb_adjoint_rs<'py>(
    py: Python<'py>,
    j_hb: PyReadonlyArray2<'py, f64>,
    dg_dx_cols: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ja = j_hb.as_array();
    let ba = dg_dx_cols.as_array();
    let n = ja.nrows();
    if ja.ncols() != n || ba.nrows() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "solve_hb_adjoint_rs requires square j_hb (n, n) and dg_dx_cols (n, nrhs)",
        ));
    }
    let nrhs = ba.ncols();
    let j_v: Vec<f64> = ja.iter().copied().collect();
    let b_v: Vec<f64> = ba.iter().copied().collect();

    let lam_v = py
        .allow_threads(|| -> Result<Vec<f64>, String> {
            let jt = Mat::<f64>::from_fn(n, n, |i, j| j_v[j * n + i]);
            let mut rhs = Mat::<f64>::from_fn(n, nrhs, |i, c| b_v[i * nrhs + c]);
            jt.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, rhs.as_mut());
            let mut out = vec![0.0_f64; n * nrhs];
            for i in 0..n {
                for c in 0..nrhs {
                    let v = rhs[(i, c)];
                    if !v.is_finite() {
                        return Err(format!(
                            "solve_hb_adjoint_rs produced non-finite adjoint multiplier at ({i}, {c}) (singular Jacobian)"
                        ));
                    }
                    out[i * nrhs + c] = v;
                }
            }
            Ok(out)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    PyArray1::from_vec(py, lam_v).reshape([n, nrhs])
}

/// PyO3 binding (`V2-02`): Batched Smith-chart Load-Pull / Source-Pull with outward radial-MST
/// traversal from `Gamma = 0`, tangent continuation `J_HB [dx/dRe, dx/dIm] = -[dF/dRe, dF/dIm]`,
/// and exact `dV_ext/d(Re/Im Gamma)` sensitivity propagation.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    phase_angles,
    y_em_re,
    y_em_im,
    i_src_re,
    i_src_im,
    device_kind,
    device_params,
    r_series,
    target_port,
    harmonic_bins,
    gamma_re,
    gamma_im,
    y_diag_re,
    y_diag_im,
    dy_dre_re,
    dy_dre_im,
    dy_dim_re,
    dy_dim_im,
    i_port_re,
    i_port_im,
    di_dre_re,
    di_dre_im,
    di_dim_re,
    di_dim_im,
    tol_rel=1e-11,
    max_newton_iters=60,
    use_anderson=true,
    anderson_m=5,
    osdi_lib=None,
    osdi_model=None,
    osdi_port_terminals=None,
    osdi_grounded_terminals=None,
    osdi_temp_k=300.15,
    devices=None
))]
pub fn solve_hb_load_pull_rs<'py>(
    py: Python<'py>,
    freqs_hz: PyReadonlyArray1<'py, f64>,
    phase_angles: PyReadonlyArray2<'py, f64>,
    y_em_re: PyReadonlyArray3<'py, f64>,
    y_em_im: PyReadonlyArray3<'py, f64>,
    i_src_re: PyReadonlyArray2<'py, f64>,
    i_src_im: PyReadonlyArray2<'py, f64>,
    device_kind: &str,
    device_params: &Bound<'py, PyDict>,
    r_series: Vec<f64>,
    target_port: usize,
    harmonic_bins: Vec<usize>,
    gamma_re: PyReadonlyArray1<'py, f64>,
    gamma_im: PyReadonlyArray1<'py, f64>,
    y_diag_re: PyReadonlyArray2<'py, f64>,
    y_diag_im: PyReadonlyArray2<'py, f64>,
    dy_dre_re: PyReadonlyArray2<'py, f64>,
    dy_dre_im: PyReadonlyArray2<'py, f64>,
    dy_dim_re: PyReadonlyArray2<'py, f64>,
    dy_dim_im: PyReadonlyArray2<'py, f64>,
    i_port_re: PyReadonlyArray2<'py, f64>,
    i_port_im: PyReadonlyArray2<'py, f64>,
    di_dre_re: PyReadonlyArray2<'py, f64>,
    di_dre_im: PyReadonlyArray2<'py, f64>,
    di_dim_re: PyReadonlyArray2<'py, f64>,
    di_dim_im: PyReadonlyArray2<'py, f64>,
    tol_rel: f64,
    max_newton_iters: usize,
    use_anderson: bool,
    anderson_m: usize,
    osdi_lib: Option<&str>,
    osdi_model: Option<&str>,
    osdi_port_terminals: Option<Vec<usize>>,
    osdi_grounded_terminals: Option<Vec<usize>>,
    osdi_temp_k: f64,
    devices: Option<Vec<Bound<'py, PyDict>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let freqs_v: Vec<f64> = freqs_hz.as_slice()?.to_vec();
    let ph_arr = phase_angles.as_array();
    let k_freqs = freqs_v.len();
    let n_t = ph_arr.ncols();
    let y_shape = y_em_re.as_array().shape().to_vec();
    let n_ext_hint = if y_shape.len() == 3 { y_shape[1] } else { 1 };
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();

    let gr_v: Vec<f64> = gamma_re.as_slice()?.to_vec();
    let gi_v: Vec<f64> = gamma_im.as_slice()?.to_vec();
    let n_pts = gr_v.len();
    let n_bins = harmonic_bins.len();
    if n_pts == 0 || gi_v.len() != n_pts || n_bins == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "gamma_re/gamma_im and harmonic_bins must be non-empty and match",
        ));
    }
    let yd_re: Vec<f64> = y_diag_re.as_array().iter().copied().collect();
    let yd_im: Vec<f64> = y_diag_im.as_array().iter().copied().collect();
    let dydr_re: Vec<f64> = dy_dre_re.as_array().iter().copied().collect();
    let dydr_im: Vec<f64> = dy_dre_im.as_array().iter().copied().collect();
    let dydi_re: Vec<f64> = dy_dim_re.as_array().iter().copied().collect();
    let dydi_im: Vec<f64> = dy_dim_im.as_array().iter().copied().collect();
    let ip_re: Vec<f64> = i_port_re.as_array().iter().copied().collect();
    let ip_im: Vec<f64> = i_port_im.as_array().iter().copied().collect();
    let didr_re: Vec<f64> = di_dre_re.as_array().iter().copied().collect();
    let didr_im: Vec<f64> = di_dre_im.as_array().iter().copied().collect();
    let didi_re: Vec<f64> = di_dim_re.as_array().iter().copied().collect();
    let didi_im: Vec<f64> = di_dim_im.as_array().iter().copied().collect();

    let expected = n_pts * n_bins;
    if yd_re.len() != expected
        || yd_im.len() != expected
        || dydr_re.len() != expected
        || dydr_im.len() != expected
        || dydi_re.len() != expected
        || dydi_im.len() != expected
        || ip_re.len() != expected
        || ip_im.len() != expected
        || didr_re.len() != expected
        || didr_im.len() != expected
        || didi_re.len() != expected
        || didi_im.len() != expected
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Load-pull per-point termination arrays must all have shape (M, len(harmonic_bins))",
        ));
    }

    let device = build_evaluator_or_multi(
        device_kind,
        device_params,
        n_ext_hint,
        osdi_lib,
        osdi_model,
        osdi_port_terminals.as_deref(),
        osdi_grounded_terminals.as_deref(),
        osdi_temp_k,
        devices,
    )?;
    let n_ext_ports = device.n_ext_ports();
    let n_nodes = device.n_total_nodes();
    if target_port >= n_ext_ports {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "target_port {target_port} >= n_ext_ports {n_ext_ports}"
        )));
    }
    for &b in &harmonic_bins {
        if b >= k_freqs {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "harmonic_bin {b} >= k_freqs {k_freqs}"
            )));
        }
    }

    let mut prob = HbProblem::new(
        &freqs_v, &ph_v, n_t, &yr_v, &yi_v, &sr_v, &si_v, &r_series, device,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let lp_res = py
        .allow_threads(|| -> Result<_, String> {
            let t0 = Instant::now();
            let (order, parents) = build_outward_smith_mst(&gr_v, &gi_v);
            let n_tot = prob.n_tot;
            let n_u = prob.n_u;
            let kp = k_freqs * n_ext_ports;

            let mut x_cache: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
            let mut dx_dre_cache: Vec<Vec<f64>> = vec![Vec::new(); n_pts];
            let mut dx_dim_cache: Vec<Vec<f64>> = vec![Vec::new(); n_pts];

            let mut v_ext_re_all = vec![0.0_f64; n_pts * kp];
            let mut v_ext_im_all = vec![0.0_f64; n_pts * kp];
            let mut i_nl_re_all = vec![0.0_f64; n_pts * kp];
            let mut i_nl_im_all = vec![0.0_f64; n_pts * kp];
            let mut dv_dre_re_all = vec![0.0_f64; n_pts * kp];
            let mut dv_dre_im_all = vec![0.0_f64; n_pts * kp];
            let mut dv_dim_re_all = vec![0.0_f64; n_pts * kp];
            let mut dv_dim_im_all = vec![0.0_f64; n_pts * kp];
            let mut converged_all = vec![false; n_pts];
            let mut rel_res_all = vec![0.0_f64; n_pts];
            let mut iters_all = vec![0i64; n_pts];
            let mut max_lim_all = 0.0_f64;

            for &u in &order {
                let row = u * n_bins;
                for (bi, &k) in harmonic_bins.iter().enumerate() {
                    prob.update_termination_y(k, target_port, yd_re[row + bi], yd_im[row + bi]);
                    prob.update_source_i(k, target_port, ip_re[row + bi], ip_im[row + bi]);
                }

                let parent_idx = parents[u];
                let sol: HbSolveOutput = if parent_idx < 0 {
                    solve_piecewise_hb_core(
                        &prob,
                        None,
                        tol_rel,
                        max_newton_iters.max(60),
                        true,
                        use_anderson,
                        anderson_m,
                        0,
                    )?
                } else {
                    let p = parent_idx as usize;
                    let d_re = gr_v[u] - gr_v[p];
                    let d_im = gi_v[u] - gi_v[p];
                    let xp = &x_cache[p];
                    let dxr = &dx_dre_cache[p];
                    let dxi = &dx_dim_cache[p];

                    // Tangent predictor: x_pred = x_p + dRe*(dx/dRe) + dIm*(dx/dIm)
                    let mut x_pred = xp.clone();
                    if dxr.len() == n_tot && dxi.len() == n_tot {
                        let mut delta = vec![0.0_f64; n_tot];
                        let mut max_d = 0.0_f64;
                        for i in 0..n_tot {
                            let d = d_re * dxr[i] + d_im * dxi[i];
                            delta[i] = d;
                            max_d = max_d.max(d.abs());
                        }
                        let scale = if max_d > 5.0 { 5.0 / max_d } else { 1.0 };
                        for i in 0..n_tot {
                            x_pred[i] = xp[i] + scale * delta[i];
                        }
                    }

                    let (x_try, ok_try, _rel_try, it_try, aa_try) = solve_stage_damped_newton(
                        &prob,
                        &x_pred,
                        &prob.i_src_full,
                        tol_rel,
                        max_newton_iters.min(35),
                        use_anderson,
                        anderson_m,
                    );

                    if ok_try {
                        let (res, i_nl, j_hb_opt, j_nl_opt, lim) =
                            prob.eval_residual_and_jacobian(&x_try, &prob.i_src_full, true)?;
                        let rn = vec_l2_norm(&res);
                        let sc = vec_l2_norm(&prob.i_src_full).max(1.0);
                        let ve = prob.compute_v_ext(&x_try, &i_nl);
                        HbSolveOutput {
                            x: x_try,
                            v_ext: ve,
                            i_nl,
                            residual: res,
                            j_hb: j_hb_opt.unwrap_or_else(|| vec![0.0; n_tot * n_tot]),
                            j_nl: j_nl_opt.unwrap_or_else(|| vec![0.0; n_tot * n_tot]),
                            converged: (rn / sc).is_finite() && (rn / sc) <= tol_rel,
                            residual_norm: rn,
                            rel_residual: rn / sc,
                            max_abs_lim_rhs: lim,
                            newton_iters: it_try,
                            anderson_accepts: aa_try,
                            source_steps_taken: 1,
                            wall_time_ms: 0.0,
                            continuation_strategy: "tangent_continuation".to_string(),
                        }
                    } else {
                        // Adaptive chord continuation from parent termination to child termination
                        let p_row = p * n_bins;
                        let mut x_cur = xp.clone();
                        let mut chord_iters = it_try;
                        let mut chord_ok = false;
                        for sub in 1..=4 {
                            let t = (sub as f64) / 4.0;
                            for (bi, &k) in harmonic_bins.iter().enumerate() {
                                let yr_t = (1.0 - t) * yd_re[p_row + bi] + t * yd_re[row + bi];
                                let yi_t = (1.0 - t) * yd_im[p_row + bi] + t * yd_im[row + bi];
                                let ir_t = (1.0 - t) * ip_re[p_row + bi] + t * ip_re[row + bi];
                                let ii_t = (1.0 - t) * ip_im[p_row + bi] + t * ip_im[row + bi];
                                prob.update_termination_y(k, target_port, yr_t, yi_t);
                                prob.update_source_i(k, target_port, ir_t, ii_t);
                            }
                            let st_tol = if sub == 4 { tol_rel } else { 1.0e-7 };
                            let (xc, okc, _, itc, _) = solve_stage_damped_newton(
                                &prob,
                                &x_cur,
                                &prob.i_src_full,
                                st_tol,
                                30,
                                use_anderson,
                                anderson_m,
                            );
                            chord_iters += itc;
                            if okc {
                                x_cur = xc;
                                if sub == 4 {
                                    chord_ok = true;
                                }
                            } else {
                                break;
                            }
                        }
                        // Ensure exact target termination is set
                        for (bi, &k) in harmonic_bins.iter().enumerate() {
                            prob.update_termination_y(
                                k,
                                target_port,
                                yd_re[row + bi],
                                yd_im[row + bi],
                            );
                            prob.update_source_i(
                                k,
                                target_port,
                                ip_re[row + bi],
                                ip_im[row + bi],
                            );
                        }
                        if chord_ok {
                            let (res, i_nl, j_hb_opt, j_nl_opt, lim) =
                                prob.eval_residual_and_jacobian(&x_cur, &prob.i_src_full, true)?;
                            let rn = vec_l2_norm(&res);
                            let sc = vec_l2_norm(&prob.i_src_full).max(1.0);
                            let ve = prob.compute_v_ext(&x_cur, &i_nl);
                            HbSolveOutput {
                                x: x_cur,
                                v_ext: ve,
                                i_nl,
                                residual: res,
                                j_hb: j_hb_opt.unwrap_or_else(|| vec![0.0; n_tot * n_tot]),
                                j_nl: j_nl_opt.unwrap_or_else(|| vec![0.0; n_tot * n_tot]),
                                converged: (rn / sc).is_finite() && (rn / sc) <= tol_rel,
                                residual_norm: rn,
                                rel_residual: rn / sc,
                                max_abs_lim_rhs: lim,
                                newton_iters: chord_iters,
                                anderson_accepts: aa_try,
                                source_steps_taken: 4,
                                wall_time_ms: 0.0,
                                continuation_strategy: "chord_continuation".to_string(),
                            }
                        } else {
                            solve_piecewise_hb_core(
                                &prob,
                                Some(xp),
                                tol_rel,
                                max_newton_iters.max(60),
                                true,
                                use_anderson,
                                anderson_m,
                                0,
                            )?
                        }
                    }
                };

                // Compute exact tangent [dx/dRe, dx/dIm] in ONE faer LU of J_HB(x_u)
                let (neg_df_dre, neg_df_dim) = build_gamma_df_rhs(
                    n_tot,
                    n_u,
                    target_port,
                    &harmonic_bins,
                    &sol.v_ext,
                    &dydr_re[row..row + n_bins],
                    &dydr_im[row..row + n_bins],
                    &dydi_re[row..row + n_bins],
                    &dydi_im[row..row + n_bins],
                    &didr_re[row..row + n_bins],
                    &didr_im[row..row + n_bins],
                    &didi_re[row..row + n_bins],
                    &didi_im[row..row + n_bins],
                );
                let (dx_dre, dx_dim) =
                    match solve_dense_real_lu_multi(&sol.j_hb, &[neg_df_dre, neg_df_dim], n_tot) {
                        Some(mut cols) => {
                            let c1 = cols.pop().unwrap();
                            let c0 = cols.pop().unwrap();
                            (c0, c1)
                        }
                        None => (vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]),
                    };

                let dv_dre = map_dx_to_dv_ext(&dx_dre, &sol.j_nl, &prob.r_series, n_u, n_tot);
                let dv_dim = map_dx_to_dv_ext(&dx_dim, &sol.j_nl, &prob.r_series, n_u, n_tot);

                let (ve_r, ve_i) = unpack_complex_kp(&sol.v_ext, k_freqs, n_ext_ports);
                let (in_r, in_i) = unpack_complex_kp(&sol.i_nl, k_freqs, n_ext_ports);
                let (dvr_r, dvr_i) = unpack_complex_kp(&dv_dre, k_freqs, n_ext_ports);
                let (dvi_r, dvi_i) = unpack_complex_kp(&dv_dim, k_freqs, n_ext_ports);

                let dst = u * kp;
                v_ext_re_all[dst..dst + kp].copy_from_slice(&ve_r);
                v_ext_im_all[dst..dst + kp].copy_from_slice(&ve_i);
                i_nl_re_all[dst..dst + kp].copy_from_slice(&in_r);
                i_nl_im_all[dst..dst + kp].copy_from_slice(&in_i);
                dv_dre_re_all[dst..dst + kp].copy_from_slice(&dvr_r);
                dv_dre_im_all[dst..dst + kp].copy_from_slice(&dvr_i);
                dv_dim_re_all[dst..dst + kp].copy_from_slice(&dvi_r);
                dv_dim_im_all[dst..dst + kp].copy_from_slice(&dvi_i);

                converged_all[u] = sol.converged;
                rel_res_all[u] = sol.rel_residual;
                iters_all[u] = sol.newton_iters as i64;
                max_lim_all = max_lim_all.max(sol.max_abs_lim_rhs);

                x_cache[u] = sol.x;
                dx_dre_cache[u] = dx_dre;
                dx_dim_cache[u] = dx_dim;
            }

            let order_i64: Vec<i64> = order.into_iter().map(|i| i as i64).collect();
            let parents_i64: Vec<i64> = parents.into_iter().map(|i| i as i64).collect();
            Ok((
                v_ext_re_all,
                v_ext_im_all,
                i_nl_re_all,
                i_nl_im_all,
                dv_dre_re_all,
                dv_dre_im_all,
                dv_dim_re_all,
                dv_dim_im_all,
                converged_all,
                rel_res_all,
                iters_all,
                parents_i64,
                order_i64,
                max_lim_all,
                t0.elapsed().as_secs_f64() * 1.0e3,
            ))
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let (
        ve_r,
        ve_i,
        in_r,
        in_i,
        dvr_r,
        dvr_i,
        dvi_r,
        dvi_i,
        conv,
        rres,
        its,
        parents,
        order,
        max_lim,
        wall_ms,
    ) = lp_res;

    let out = PyDict::new(py);
    out.set_item(
        "v_ext_re",
        PyArray1::from_vec(py, ve_r).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "v_ext_im",
        PyArray1::from_vec(py, ve_i).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "i_nl_re",
        PyArray1::from_vec(py, in_r).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "i_nl_im",
        PyArray1::from_vec(py, in_i).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "dv_ext_dre_re",
        PyArray1::from_vec(py, dvr_r).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "dv_ext_dre_im",
        PyArray1::from_vec(py, dvr_i).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "dv_ext_dim_re",
        PyArray1::from_vec(py, dvi_r).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item(
        "dv_ext_dim_im",
        PyArray1::from_vec(py, dvi_i).reshape([n_pts, k_freqs, n_ext_ports])?,
    )?;
    out.set_item("converged", conv)?;
    out.set_item("rel_residual", PyArray1::from_vec(py, rres))?;
    out.set_item("newton_iters", PyArray1::from_vec(py, its))?;
    out.set_item("parent_indices", PyArray1::from_vec(py, parents))?;
    out.set_item("traversal_order", PyArray1::from_vec(py, order))?;
    out.set_item("max_abs_lim_rhs", max_lim)?;
    out.set_item("n_internal_nodes", n_nodes - n_ext_ports)?;
    out.set_item("wall_time_ms", wall_ms)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_1tone_grid(f0_hz: f64, h: usize) -> (Vec<f64>, Vec<f64>, usize) {
        let k_freqs = h + 1;
        let n_t = ((4 * h + 2).max(16)).next_power_of_two();
        let freqs: Vec<f64> = (0..k_freqs).map(|k| (k as f64) * f0_hz).collect();
        let mut phase = vec![0.0_f64; k_freqs * n_t];
        for k in 0..k_freqs {
            for n in 0..n_t {
                phase[k * n_t + n] = 2.0 * PI * (k as f64) * (n as f64) / (n_t as f64);
            }
        }
        (freqs, phase, n_t)
    }

    fn make_2tone_grid(f1_hz: f64, f2_hz: f64, max_order: i32) -> (Vec<f64>, Vec<f64>, usize) {
        let mut pairs: Vec<(i32, i32, f64)> = vec![(0, 0, 0.0)];
        for k1 in -max_order..=max_order {
            for k2 in -max_order..=max_order {
                if (k1 == 0 && k2 == 0) || k1.abs() + k2.abs() > max_order {
                    continue;
                }
                let fk = (k1 as f64) * f1_hz + (k2 as f64) * f2_hz;
                if fk > 0.0 {
                    pairs.push((k1, k2, fk));
                }
            }
        }
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
        let m_grid = (2 * max_order + 4) as usize;
        let n_t = m_grid * m_grid;
        let k_freqs = pairs.len();
        let freqs: Vec<f64> = pairs.iter().map(|p| p.2).collect();
        let mut phase = vec![0.0_f64; k_freqs * n_t];
        for (idx, &(k1, k2, _)) in pairs.iter().enumerate() {
            for n1 in 0..m_grid {
                for n2 in 0..m_grid {
                    let t_idx = n1 * m_grid + n2;
                    phase[idx * n_t + t_idx] = 2.0
                        * PI
                        * ((k1 as f64) * (n1 as f64) + (k2 as f64) * (n2 as f64))
                        / (m_grid as f64);
                }
            }
        }
        (freqs, phase, n_t)
    }

    #[test]
    fn test_hb_dft_idft_exact_1tone_and_2tone() {
        for (freqs, phase, n_t) in [
            make_1tone_grid(3.5e9, 5),
            make_2tone_grid(3.495e9, 3.505e9, 3),
        ] {
            let k = freqs.len();
            let y_re = vec![0.02_f64; k];
            let y_im = vec![0.0_f64; k];
            let s_re = vec![0.0_f64; k];
            let s_im = vec![0.0_f64; k];
            let dev: Box<dyn HbDeviceEvaluator> =
                Box::new(ShockleyDiodeDevice::from_params(&HashMap::new()));
            let prob = HbProblem::new(&freqs, &phase, n_t, &y_re, &y_im, &s_re, &s_im, &[0.0], dev)
                .unwrap();
            let nu = prob.n_u;
            let mut max_err = 0.0_f64;
            for i in 0..nu {
                for j in 0..nu {
                    let mut dot = 0.0_f64;
                    for n in 0..n_t {
                        dot += prob.ana[i * n_t + n] * prob.syn[n * nu + j];
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    max_err = max_err.max((dot - target).abs());
                }
            }
            assert!(max_err < 1.0e-13, "DFT/IDFT orthogonality err={max_err:.3e}");
        }
    }

    #[test]
    fn test_hb_shockley_diode_jacobian_and_convergence() {
        let (freqs, phase, n_t) = make_1tone_grid(3.5e9, 5);
        let k = freqs.len();
        let mut y_re = vec![0.02_f64; k];
        let mut y_im = vec![0.0_f64; k];
        for idx in 1..k {
            y_re[idx] = 0.02;
            y_im[idx] = 0.005 * (idx as f64);
        }
        let mut s_re = vec![0.0_f64; k];
        let s_im = vec![0.0_f64; k];
        s_re[0] = 0.004;
        s_re[1] = 0.030;
        let dev: Box<dyn HbDeviceEvaluator> =
            Box::new(ShockleyDiodeDevice::from_params(&HashMap::new()));
        let prob = HbProblem::new(&freqs, &phase, n_t, &y_re, &y_im, &s_re, &s_im, &[4.0], dev)
            .unwrap();

        let x_test: Vec<f64> = (0..prob.n_tot)
            .map(|i| 0.15 * ((i as f64) * 0.7 + 0.3).sin())
            .collect();
        let (_, _, j_opt, _, _) = prob
            .eval_residual_and_jacobian(&x_test, &prob.i_src_full, true)
            .unwrap();
        let j_ana = j_opt.unwrap();
        let eps = 1.0e-7;
        let mut max_j_err = 0.0_f64;
        let mut max_j_norm = 0.0_f64;
        for c in 0..prob.n_tot {
            let mut xp = x_test.clone();
            let mut xm = x_test.clone();
            xp[c] += eps;
            xm[c] -= eps;
            let (fp, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xp, &prob.i_src_full, false)
                .unwrap();
            let (fm, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xm, &prob.i_src_full, false)
                .unwrap();
            for r in 0..prob.n_tot {
                let fd = (fp[r] - fm[r]) / (2.0 * eps);
                let an = j_ana[r * prob.n_tot + c];
                max_j_err = max_j_err.max((an - fd).abs());
                max_j_norm = max_j_norm.max(fd.abs());
            }
        }
        let rel_j_err = max_j_err / max_j_norm.max(1.0);
        assert!(rel_j_err < 1.0e-9, "Diode Jacobian FD rel err={rel_j_err:.3e}");

        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0).unwrap();
        assert!(sol.converged, "Diode HB failed: rel={:.3e}", sol.rel_residual);
        assert!(sol.rel_residual <= 1.0e-11);
        let h2_mag = (sol.v_ext[3].powi(2) + sol.v_ext[4].powi(2)).sqrt();
        let h3_mag = (sol.v_ext[5].powi(2) + sol.v_ext[6].powi(2)).sqrt();
        assert!(h2_mag > 1.0e-3 && h3_mag > 1.0e-4);
    }

    #[test]
    fn test_hb_angelov_hemt_jacobian_and_2tone_imd3() {
        let (freqs, phase, n_t) = make_2tone_grid(3.495e9, 3.505e9, 3);
        let k = freqs.len();
        let mut y_re = vec![0.0_f64; k * 4];
        let mut y_im = vec![0.0_f64; k * 4];
        y_re[0] = 0.02;
        y_re[3] = 0.5;
        for idx in 1..k {
            y_re[idx * 4] = 0.02;
            y_re[idx * 4 + 3] = 0.02;
            y_im[idx * 4 + 3] = 0.002;
        }
        let mut s_re = vec![0.0_f64; k * 2];
        let s_im = vec![0.0_f64; k * 2];
        s_re[0] = -0.3 * 0.02;
        s_re[1] = 5.0 * 0.5;
        for (idx, &f) in freqs.iter().enumerate() {
            if (f - 3.495e9).abs() < 1.0 || (f - 3.505e9).abs() < 1.0 {
                s_re[idx * 2] = 0.015;
            }
        }
        let dev: Box<dyn HbDeviceEvaluator> =
            Box::new(AngelovHemtDevice::from_params(&HashMap::new()));
        let prob = HbProblem::new(
            &freqs,
            &phase,
            n_t,
            &y_re,
            &y_im,
            &s_re,
            &s_im,
            &[1.0, 0.5],
            dev,
        )
        .unwrap();

        let mut x_test = vec![0.0_f64; prob.n_tot];
        x_test[0] = -0.2;
        x_test[prob.n_u] = 4.6;
        for (i, slot) in x_test.iter_mut().enumerate().take(prob.n_tot).skip(1) {
            if i != prob.n_u {
                *slot = 0.08 * ((i as f64) * 1.1).cos();
            }
        }
        let (_, _, j_opt, _, _) = prob
            .eval_residual_and_jacobian(&x_test, &prob.i_src_full, true)
            .unwrap();
        let j_ana = j_opt.unwrap();
        let eps = 1.0e-5;
        let mut max_err = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for c in 0..prob.n_tot {
            let mut xp2 = x_test.clone();
            let mut xp1 = x_test.clone();
            let mut xm1 = x_test.clone();
            let mut xm2 = x_test.clone();
            xp2[c] += 2.0 * eps;
            xp1[c] += eps;
            xm1[c] -= eps;
            xm2[c] -= 2.0 * eps;
            let (fp2, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xp2, &prob.i_src_full, false)
                .unwrap();
            let (fp1, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xp1, &prob.i_src_full, false)
                .unwrap();
            let (fm1, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xm1, &prob.i_src_full, false)
                .unwrap();
            let (fm2, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xm2, &prob.i_src_full, false)
                .unwrap();
            for r in 0..prob.n_tot {
                let fd = (-fp2[r] + 8.0 * fp1[r] - 8.0 * fm1[r] + fm2[r]) / (12.0 * eps);
                let an = j_ana[r * prob.n_tot + c];
                max_err = max_err.max((an - fd).abs());
                max_norm = max_norm.max(fd.abs());
            }
        }
        let rel = max_err / max_norm.max(1.0);
        assert!(rel < 1.0e-9, "2-tone HEMT Jacobian FD rel err={rel:.3e}");

        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0).unwrap();
        assert!(sol.converged && sol.rel_residual <= 1.0e-11);
    }

    #[test]
    fn test_hb_incremental_termination_and_outward_mst() {
        let g_re = [0.85, 0.0, 0.45, -0.45, -0.85];
        let g_im = [0.0, 0.0, 0.0, 0.0, 0.0];
        let (order, parents) = build_outward_smith_mst(&g_re, &g_im);
        assert_eq!(order[0], 1); // Gamma = 0 is root
        assert_eq!(parents[1], -1);
        assert_eq!(parents[0], 2); // 0.85 connects to 0.45
        assert_eq!(parents[4], 3); // -0.85 connects to -0.45
    }

    #[test]
    fn test_hb_electro_thermal_hemt_jacobian_and_convergence() {
        let (freqs, phase, n_t) = make_1tone_grid(3.5e9, 3);
        let k = freqs.len();
        let mut y_re = vec![0.0_f64; k * 9];
        let mut y_im = vec![0.0_f64; k * 9];
        let r_th = 35.0_f64;
        let c_th = 1.0e-7_f64;
        y_re[0] = 0.02;
        y_re[4] = 0.5;
        y_re[8] = 1.0 / r_th;
        for idx in 1..k {
            y_re[idx * 9] = 0.02;
            y_re[idx * 9 + 4] = 0.02;
            y_re[idx * 9 + 8] = 1.0 / r_th;
            y_im[idx * 9 + 8] = 2.0 * PI * freqs[idx] * c_th;
        }
        let mut s_re = vec![0.0_f64; k * 3];
        let s_im = vec![0.0_f64; k * 3];
        s_re[0] = -0.3 * 0.02;
        s_re[1] = 5.0 * 0.5;
        s_re[3] = 0.025; // fundamental RF gate drive
        let mut params = HashMap::new();
        params.insert("thermal_enabled".to_string(), 1.0);
        params.insert("alpha_t".to_string(), 0.003);
        params.insert("v_pk_t".to_string(), -0.001);
        let dev: Box<dyn HbDeviceEvaluator> = Box::new(AngelovHemtDevice::from_params(&params));
        let prob = HbProblem::new(
            &freqs,
            &phase,
            n_t,
            &y_re,
            &y_im,
            &s_re,
            &s_im,
            &[1.0, 0.5, 0.0],
            dev,
        )
        .unwrap();

        let mut x_test = vec![0.0_f64; prob.n_tot];
        x_test[0] = -0.25;
        x_test[prob.n_u] = 4.6;
        x_test[2 * prob.n_u] = 20.0; // Delta T = 20 K
        for (i, slot) in x_test.iter_mut().enumerate().take(prob.n_tot) {
            if i % prob.n_u != 0 {
                *slot = 0.05 * ((i as f64) * 0.9 + 0.2).sin();
            }
        }
        let (_, _, j_opt, _, _) = prob
            .eval_residual_and_jacobian(&x_test, &prob.i_src_full, true)
            .unwrap();
        let j_ana = j_opt.unwrap();
        let eps = 1.0e-6;
        let mut max_err = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for c in 0..prob.n_tot {
            let mut xp = x_test.clone();
            let mut xm = x_test.clone();
            xp[c] += eps;
            xm[c] -= eps;
            let (fp, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xp, &prob.i_src_full, false)
                .unwrap();
            let (fm, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xm, &prob.i_src_full, false)
                .unwrap();
            for r in 0..prob.n_tot {
                let fd = (fp[r] - fm[r]) / (2.0 * eps);
                let an = j_ana[r * prob.n_tot + c];
                max_err = max_err.max((an - fd).abs());
                max_norm = max_norm.max(fd.abs());
            }
        }
        let rel = max_err / max_norm.max(1.0);
        assert!(rel < 1.0e-8, "Electro-thermal HEMT Jacobian FD rel err={rel:.3e}");

        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0).unwrap();
        assert!(sol.converged && sol.rel_residual <= 1.0e-11);
        let dt_dc = sol.v_ext[2 * prob.n_u];
        assert!(dt_dc > 5.0 && dt_dc < 100.0, "unexpected self-heating dt_dc={dt_dc}");
    }

    #[test]
    fn test_multi_device_evaluator_jacobian_and_overdrive_convergence() {
        // Two Angelov HEMTs on a 4-port differential/balanced network:
        //   inst 0 -> (G1=0, D1=1), inst 1 -> (G2=2, D2=3)
        let (freqs, phase, n_t) = make_1tone_grid(3.5e9, 3);
        let k = freqs.len();
        let n_p = 4usize;
        let mut y_re = vec![0.0_f64; k * n_p * n_p];
        let mut y_im = vec![0.0_f64; k * n_p * n_p];
        for p in 0..n_p {
            y_re[p * n_p + p] = if p == 1 || p == 3 { 0.5 } else { 0.02 };
        }
        for idx in 1..k {
            for p in 0..n_p {
                y_re[(idx * n_p + p) * n_p + p] = 0.02;
                y_im[(idx * n_p + p) * n_p + p] = 0.002;
            }
        }
        let mut s_re = vec![0.0_f64; k * n_p];
        let s_im = vec![0.0_f64; k * n_p];
        s_re[0] = -0.3 * 0.02;
        s_re[1] = 5.0 * 0.5;
        s_re[2] = -0.3 * 0.02;
        s_re[3] = 5.0 * 0.5;
        // Strong differential overdrive at f0 (~10 dBm per gate)
        s_re[4] = 0.035;
        s_re[6] = -0.035;

        let d0: Box<dyn HbDeviceEvaluator> =
            Box::new(AngelovHemtDevice::from_params(&HashMap::new()));
        let d1: Box<dyn HbDeviceEvaluator> =
            Box::new(AngelovHemtDevice::from_params(&HashMap::new()));
        let multi = MultiDeviceEvaluator::new(n_p, vec![(d0, vec![0, 1]), (d1, vec![2, 3])])
            .unwrap();
        let prob = HbProblem::new(
            &freqs,
            &phase,
            n_t,
            &y_re,
            &y_im,
            &s_re,
            &s_im,
            &[0.5, 0.5, 0.5, 0.5],
            Box::new(multi),
        )
        .unwrap();

        // Central FD check on full 4-port coupled Jacobian
        let mut x_test = vec![0.0_f64; prob.n_tot];
        x_test[0] = -0.25;
        x_test[prob.n_u] = 4.6;
        x_test[2 * prob.n_u] = -0.25;
        x_test[3 * prob.n_u] = 4.6;
        for (i, slot) in x_test.iter_mut().enumerate().take(prob.n_tot) {
            if i % prob.n_u != 0 {
                *slot = 0.04 * ((i as f64) * 0.8 + 0.1).sin();
            }
        }
        let (_, _, j_opt, _, _) = prob
            .eval_residual_and_jacobian(&x_test, &prob.i_src_full, true)
            .unwrap();
        let j_ana = j_opt.unwrap();
        let eps = 1.0e-6;
        let mut max_err = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for c in 0..prob.n_tot {
            let mut xp = x_test.clone();
            let mut xm = x_test.clone();
            xp[c] += eps;
            xm[c] -= eps;
            let (fp, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xp, &prob.i_src_full, false)
                .unwrap();
            let (fm, _, _, _, _) = prob
                .eval_residual_and_jacobian(&xm, &prob.i_src_full, false)
                .unwrap();
            for r in 0..prob.n_tot {
                let fd = (fp[r] - fm[r]) / (2.0 * eps);
                max_err = max_err.max((j_ana[r * prob.n_tot + c] - fd).abs());
                max_norm = max_norm.max(fd.abs());
            }
        }
        assert!(max_err / max_norm.max(1.0) < 1.0e-8);

        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0).unwrap();
        assert!(sol.converged && sol.rel_residual <= 1.0e-11);
        assert_eq!(sol.max_abs_lim_rhs, 0.0);
        // Push-pull odd-symmetry check: fundamental drain voltages must be anti-phase
        let vd1_re = sol.v_ext[prob.n_u + 1];
        let vd2_re = sol.v_ext[3 * prob.n_u + 1];
        assert!((vd1_re + vd2_re).abs() < 1.0e-9, "push-pull asymmetry vd1={vd1_re} vd2={vd2_re}");
    }

    #[test]
    fn test_h5_high_dim_ndf_logdet_ratio_no_underflow() {
        let dim = 178usize;
        let a_ref = Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
            if i == j {
                faer::c64::new(0.02, 0.0)
            } else {
                faer::c64::new(0.0, 0.0)
            }
        });
        let a_act = Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
            if i == j {
                if i == 7 {
                    faer::c64::new(0.01, 0.0)
                } else {
                    faer::c64::new(0.02, 0.0)
                }
            } else {
                faer::c64::new(0.0, 0.0)
            }
        });
        let lu_ref = a_ref.partial_piv_lu();
        let lu_act = a_act.partial_piv_lu();
        let (la, aa, sa, za) = logdet_from_lu(&lu_act, dim);
        let (lr, ar, sr, zr) = logdet_from_lu(&lu_ref, dim);
        assert!(!za && !zr);
        let ratio = complex_from_log_polar(la - lr, aa - ar, sa * sr);
        assert!(
            (ratio - num_complex::Complex64::new(0.5, 0.0)).norm() < 1.0e-12,
            "178-dim NDF log-det ratio mismatch: {ratio:?}"
        );

        // Negative permutation parity (swap matrix [[0, 1], [1, 0]] has det = -1)
        let a_swap = Mat::<faer::c64>::from_fn(2, 2, |i, j| {
            if i != j {
                faer::c64::new(1.0, 0.0)
            } else {
                faer::c64::new(0.0, 0.0)
            }
        });
        let lu_swap = a_swap.partial_piv_lu();
        let (ls, a_s, ss, zs) = logdet_from_lu(&lu_swap, 2);
        assert!(!zs);
        let d_swap = complex_from_log_polar(ls, a_s, ss);
        assert!((d_swap - num_complex::Complex64::new(-1.0, 0.0)).norm() < 1.0e-14);

        // Overflow (log_abs > 709) on purely real diagonal must yield (+inf, 0.0), NEVER NaN!
        let a_huge = Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
            if i == j {
                faer::c64::new(1.0e5, 0.0)
            } else {
                faer::c64::new(0.0, 0.0)
            }
        });
        let lu_huge = a_huge.partial_piv_lu();
        let (lh, ah, sh, zh) = logdet_from_lu(&lu_huge, dim);
        assert!(!zh && lh > 709.0);
        let d_huge = complex_from_log_polar(lh, ah, sh);
        assert!(d_huge.re.is_infinite() && d_huge.re > 0.0);
        assert!(d_huge.im == 0.0 && !d_huge.im.is_nan());

        // Exact zero diagonal must flag zero=true
        let a_zero = Mat::<faer::c64>::from_fn(2, 2, |_, _| faer::c64::new(0.0, 0.0));
        let lu_zero = a_zero.partial_piv_lu();
        let (_, _, _, zz) = logdet_from_lu(&lu_zero, 2);
        assert!(zz);
    }
}
