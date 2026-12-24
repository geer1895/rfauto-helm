//! Clean-room Apache-2.0 multi-port Piecewise Harmonic Balance (HB) kernel.
//!
//! Solves the coupled multi-port Norton/MNA Harmonic Balance system:
//!   `F(X) = Y_EM * (X + R_s * I_nl(X)) + I_nl(X) - I_src = 0`
//! across frequencies `k = 0, 1, ..., K-1` (strictly requiring `freqs_hz[0] == 0.0` DC anchor!),
//! supporting both single-tone (`k * f0`) and two-tone quasi-periodic (`k1 * f1 + k2 * f2`)
//! harmonic grids via unified exact real DFT/IDFT synthesis and analysis operators.
//!
//! Includes:
//! - Exact analytical conversion-matrix Jacobians for:
//!   (a) 1-port Shockley Schottky diode (`I_d(V_j)` + SPICE-identical depletion `C_j(V_j)` + `R_s`);
//!   (b) 2-port Angelov-style tanh RF HEMT (`I_ds(V_gs, V_ds)` + gate Schottky clamp +
//!   exact-charge nonlinear `C_gs(V_gs)`, `C_gd(V_gd)`, `C_ds0` + optional port `R_s`).
//! - Adaptive two-phase Source Stepping (DC bias -> RF drive) + Damped Newton-Raphson
//!   with Armijo backtracking + Residual-Guarded Type-II Anderson Acceleration (`faer` LU/QR).
//! - Single-factorization transpose adjoint solver `J_HB^T * Lambda = dG/dX` (strictly real
//!   transpose `^T`, zero OpenMP, zero GPL/LGPL, zero `HyperDual`).

use faer::linalg::solvers::{SolveCore, SolveLstsqCore};
use faer::{Conj, Mat};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::f64::consts::PI;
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

#[derive(Clone, Debug)]
pub enum DeviceModel {
    ShockleyDiode {
        i_s: f64,
        n_ideality: f64,
        v_t: f64,
        v_crit: f64,
        g_min: f64,
        c_j0: f64,
        v_bi: f64,
        m_grad: f64,
        fc: f64,
    },
    AngelovHemt {
        i_pk: f64,
        v_pk: f64,
        p1: f64,
        p2: f64,
        p3: f64,
        alpha: f64,
        lambda_ch: f64,
        g_ds0: f64,
        i_g_s: f64,
        n_g: f64,
        v_t: f64,
        v_g_crit: f64,
        g_gs_min: f64,
        c_gs0: f64,
        c_gs1: f64,
        beta_gs: f64,
        v_gsp: f64,
        c_gd0: f64,
        c_gd1: f64,
        beta_gd: f64,
        v_gdp: f64,
        c_ds0: f64,
    },
}

impl DeviceModel {
    pub fn from_kind_and_params(
        kind: &str,
        params: &HashMap<String, f64>,
    ) -> Result<Self, String> {
        let get = |k: &str, d: f64| -> f64 { *params.get(k).unwrap_or(&d) };
        match kind {
            "shockley_diode" => Ok(Self::ShockleyDiode {
                i_s: get("i_s", 5.0e-6),
                n_ideality: get("n_ideality", 1.05).max(0.1),
                v_t: get("v_t", 0.02585199).max(1.0e-6),
                v_crit: get("v_crit", 0.85),
                g_min: get("g_min", 0.0).max(0.0),
                c_j0: get("c_j0", 0.15e-12).max(0.0),
                v_bi: get("v_bi", 0.7).max(0.05),
                m_grad: get("m_grad", 0.5).clamp(0.0, 0.99),
                fc: get("fc", 0.85).clamp(0.1, 0.95),
            }),
            "angelov_hemt" => Ok(Self::AngelovHemt {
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
            }),
            _ => Err(format!(
                "Unsupported HB device_kind {kind:?}; expected 'shockley_diode' or 'angelov_hemt'"
            )),
        }
    }

    pub fn n_ports(&self) -> usize {
        match self {
            Self::ShockleyDiode { .. } => 1,
            Self::AngelovHemt { .. } => 2,
        }
    }
}

/// Precomputed real Fourier synthesis/analysis operators and linear EM MNA operator.
pub struct HbProblem {
    pub k_freqs: usize,
    pub n_ports: usize,
    pub n_u: usize,
    pub n_tot: usize,
    pub n_t: usize,
    pub omegas: Vec<f64>,
    pub syn: Vec<f64>,        // (n_t, n_u) row-major
    pub ana: Vec<f64>,        // (n_u, n_t) row-major
    pub y_full: Vec<f64>,     // (n_tot, n_tot) row-major real block Y_EM
    pub m_nl: Vec<f64>,       // (n_tot, n_tot) row-major = I + Y_EM * diag(r_series)
    pub r_series: Vec<f64>,   // length n_ports
    pub i_src_full: Vec<f64>, // length n_tot
    pub device: DeviceModel,
}

impl HbProblem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        freqs_hz: &[f64],
        phase_angles: &[f64], // row-major (k_freqs, n_t)
        n_t: usize,
        y_em_re: &[f64], // row-major (k_freqs, n_ports, n_ports)
        y_em_im: &[f64],
        i_src_re: &[f64], // row-major (k_freqs, n_ports)
        i_src_im: &[f64],
        r_series: &[f64],
        device: DeviceModel,
    ) -> Result<Self, String> {
        let k_freqs = freqs_hz.len();
        let n_ports = device.n_ports();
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
        if r_series.len() != n_ports {
            return Err(format!(
                "r_series length {} must match device n_ports {}",
                r_series.len(),
                n_ports
            ));
        }
        if phase_angles.len() != k_freqs * n_t {
            return Err("phase_angles size mismatch".to_string());
        }
        if y_em_re.len() != k_freqs * n_ports * n_ports || y_em_im.len() != y_em_re.len() {
            return Err("y_em size mismatch".to_string());
        }
        if i_src_re.len() != k_freqs * n_ports || i_src_im.len() != i_src_re.len() {
            return Err("i_src size mismatch".to_string());
        }

        let n_u = 1 + 2 * (k_freqs - 1);
        let n_tot = n_ports * n_u;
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

        // Build real block linear admittance matrix y_full (n_tot x n_tot)
        let mut y_full = vec![0.0_f64; n_tot * n_tot];
        for p in 0..n_ports {
            for q in 0..n_ports {
                // k = 0 DC (strictly real)
                let g0 = y_em_re[p * n_ports + q];
                y_full[(p * n_u) * n_tot + (q * n_u)] = g0;
                // k >= 1 harmonics
                for k in 1..k_freqs {
                    let y_idx = (k * n_ports + p) * n_ports + q;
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

        // Build m_nl = I + y_full * diag(r_series)
        let mut m_nl = vec![0.0_f64; n_tot * n_tot];
        for row in 0..n_tot {
            for (q, &rq) in r_series.iter().enumerate().take(n_ports) {
                let col_base = q * n_u;
                for u in 0..n_u {
                    let col = col_base + u;
                    let diag = if row == col { 1.0 } else { 0.0 };
                    m_nl[row * n_tot + col] = diag + y_full[row * n_tot + col] * rq;
                }
            }
        }

        // Pack Norton excitation vector i_src_full (length n_tot)
        let mut i_src_full = vec![0.0_f64; n_tot];
        for p in 0..n_ports {
            i_src_full[p * n_u] = i_src_re[p];
            for k in 1..k_freqs {
                i_src_full[p * n_u + 2 * k - 1] = i_src_re[k * n_ports + p];
                i_src_full[p * n_u + 2 * k] = i_src_im[k * n_ports + p];
            }
        }

        Ok(Self {
            k_freqs,
            n_ports,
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

    /// Evaluate scaled Norton source: DC scaled by `eta_dc`, all RF harmonics (`k >= 1`) by `eta_rf`.
    pub fn scaled_source(&self, eta_dc: f64, eta_rf: f64) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.n_tot];
        for p in 0..self.n_ports {
            out[p * self.n_u] = eta_dc * self.i_src_full[p * self.n_u];
            for u in 1..self.n_u {
                out[p * self.n_u + u] = eta_rf * self.i_src_full[p * self.n_u + u];
            }
        }
        out
    }

    /// Evaluate nonlinear port current spectrum `I_nl(x)` and optionally exact Jacobian `J_nl(x)`.
    pub fn eval_nonlinear(
        &self,
        x: &[f64],
        need_jacobian: bool,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let np = self.n_ports;
        let nu = self.n_u;
        let nt = self.n_t;
        let ntot = self.n_tot;

        // 1. Synthesize time-domain port voltages v_time[p * nt + n]
        let mut v_time = vec![0.0_f64; np * nt];
        for p in 0..np {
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
        let mut i_time = vec![0.0_f64; np * nt];
        let mut q_time = vec![0.0_f64; np * nt];
        let mut g_time = if need_jacobian {
            vec![0.0_f64; np * np * nt]
        } else {
            Vec::new()
        };
        let mut c_time = if need_jacobian {
            vec![0.0_f64; np * np * nt]
        } else {
            Vec::new()
        };

        match self.device {
            DeviceModel::ShockleyDiode {
                i_s,
                n_ideality,
                v_t,
                v_crit,
                g_min,
                c_j0,
                v_bi,
                m_grad,
                fc,
            } => {
                for n in 0..nt {
                    let vj = v_time[n];
                    let (id, gd) =
                        shockley_current_and_deriv(vj, i_s, n_ideality, v_t, v_crit, g_min);
                    let (qj, cj) = depletion_charge_and_cap(vj, c_j0, v_bi, m_grad, fc);
                    i_time[n] = id;
                    q_time[n] = qj;
                    if need_jacobian {
                        g_time[n] = gd;
                        c_time[n] = cj;
                    }
                }
            }
            DeviceModel::AngelovHemt {
                i_pk,
                v_pk,
                p1,
                p2,
                p3,
                alpha,
                lambda_ch,
                g_ds0,
                i_g_s,
                n_g,
                v_t,
                v_g_crit,
                g_gs_min,
                c_gs0,
                c_gs1,
                beta_gs,
                v_gsp,
                c_gd0,
                c_gd1,
                beta_gd,
                v_gdp,
                c_ds0,
            } => {
                for n in 0..nt {
                    let vgs = v_time[n];
                    let vds = v_time[nt + n];
                    let vgd = vgs - vds;

                    // Gate Schottky clamp diode
                    let (igs, g_gs) =
                        shockley_current_and_deriv(vgs, i_g_s, n_g, v_t, v_g_crit, g_gs_min);

                    // Drain-source Angelov tanh channel current
                    let u = vgs - v_pk;
                    let psi = p1 * u + p2 * u * u + p3 * u * u * u;
                    let dpsi = p1 + 2.0 * p2 * u + 3.0 * p3 * u * u;
                    let sg = psi.tanh();
                    let fg = 0.5 * (1.0 + sg);
                    let dfg = 0.5 * (1.0 - sg * sg) * dpsi;

                    let sd = (alpha * vds).tanh();
                    let lin_d = 1.0 + lambda_ch * vds;
                    let fd = lin_d * sd;
                    let dfd = lambda_ch * sd + lin_d * alpha * (1.0 - sd * sd);

                    let ids = i_pk * fg * fd + g_ds0 * vds;
                    let gm = i_pk * dfg * fd;
                    let gds = i_pk * fg * dfd + g_ds0;

                    // Exact nonlinear charges & capacitances
                    let (qgs, cgs) = tanh_charge_and_cap(vgs, c_gs0, c_gs1, beta_gs, v_gsp);
                    let (qgd, cgd) = tanh_charge_and_cap(vgd, c_gd0, c_gd1, beta_gd, v_gdp);

                    i_time[n] = igs;
                    i_time[nt + n] = ids;
                    q_time[n] = qgs + qgd;
                    q_time[nt + n] = -qgd + c_ds0 * vds;

                    if need_jacobian {
                        // g_time[(p * np + q) * nt + n]
                        g_time[n] = g_gs;
                        g_time[nt + n] = 0.0;
                        g_time[2 * nt + n] = gm;
                        g_time[3 * nt + n] = gds;

                        c_time[n] = cgs + cgd;
                        c_time[nt + n] = -cgd;
                        c_time[2 * nt + n] = -cgd;
                        c_time[3 * nt + n] = cgd + c_ds0;
                    }
                }
            }
        }

        // 3. Transform I_time & Q_time to spectral domain: I_nl = Ana * I_time + Omega * Ana * Q_time
        let mut i_nl = vec![0.0_f64; ntot];
        let mut q_spec = vec![0.0_f64; nu];
        for p in 0..np {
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
            return (i_nl, None);
        }

        // 4. Exact analytical conversion-matrix Jacobian:
        //    J_nl[p, q] = Ana * diag(g_{pq}) * Syn + Omega * Ana * diag(c_{pq}) * Syn
        let mut j_nl = vec![0.0_f64; ntot * ntot];
        let mut tmp_g = vec![0.0_f64; nt * nu];
        let mut tmp_c = vec![0.0_f64; nt * nu];
        let mut blk_c = vec![0.0_f64; nu * nu];

        for p in 0..np {
            for q in 0..np {
                let g_pq = &g_time[(p * np + q) * nt..(p * np + q + 1) * nt];
                let c_pq = &c_time[(p * np + q) * nt..(p * np + q + 1) * nt];
                for n in 0..nt {
                    let gn = g_pq[n];
                    let cn = c_pq[n];
                    let syn_row = &self.syn[n * nu..(n + 1) * nu];
                    let tg_row = &mut tmp_g[n * nu..(n + 1) * nu];
                    let tc_row = &mut tmp_c[n * nu..(n + 1) * nu];
                    for v in 0..nu {
                        let sv = syn_row[v];
                        tg_row[v] = gn * sv;
                        tc_row[v] = cn * sv;
                    }
                }

                // Compute blk_g = Ana * tmp_g and blk_c = Ana * tmp_c
                let row_off = p * nu;
                let col_off = q * nu;
                for u in 0..nu {
                    let ana_row = &self.ana[u * nt..(u + 1) * nt];
                    let j_row = &mut j_nl[(row_off + u) * ntot + col_off..(row_off + u) * ntot + col_off + nu];
                    let bc_row = &mut blk_c[u * nu..(u + 1) * nu];
                    j_row.fill(0.0);
                    bc_row.fill(0.0);
                    for n in 0..nt {
                        let a_un = ana_row[n];
                        if a_un == 0.0 {
                            continue;
                        }
                        let tg_row = &tmp_g[n * nu..(n + 1) * nu];
                        let tc_row = &tmp_c[n * nu..(n + 1) * nu];
                        for v in 0..nu {
                            j_row[v] += a_un * tg_row[v];
                            bc_row[v] += a_un * tc_row[v];
                        }
                    }
                }

                // Add Omega * blk_c onto J_nl[p, q]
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

        (i_nl, Some(j_nl))
    }

    /// Evaluate full HB residual `F(x)` and optionally exact analytical Jacobian `J_HB(x)`.
    #[allow(clippy::type_complexity)]
    pub fn eval_residual_and_jacobian(
        &self,
        x: &[f64],
        i_src: &[f64],
        need_jacobian: bool,
    ) -> (Vec<f64>, Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>) {
        let ntot = self.n_tot;
        let (i_nl, j_nl_opt) = self.eval_nonlinear(x, need_jacobian);

        // F(x) = Y_full * x + M_nl * I_nl(x) - i_src
        let mut res = vec![0.0_f64; ntot];
        for r in 0..ntot {
            let y_row = &self.y_full[r * ntot..(r + 1) * ntot];
            let m_row = &self.m_nl[r * ntot..(r + 1) * ntot];
            let mut acc = -i_src[r];
            for c in 0..ntot {
                acc += y_row[c] * x[c] + m_row[c] * i_nl[c];
            }
            res[r] = acc;
        }

        let j_hb_opt = j_nl_opt.as_ref().map(|j_nl| {
            // J_HB = Y_full + M_nl * J_nl
            let mut j_hb = self.y_full.clone();
            let has_rs = self.r_series.iter().any(|&r| r > 0.0);
            if !has_rs {
                for idx in 0..(ntot * ntot) {
                    j_hb[idx] += j_nl[idx];
                }
            } else {
                for r in 0..ntot {
                    let m_row = &self.m_nl[r * ntot..(r + 1) * ntot];
                    let j_row = &mut j_hb[r * ntot..(r + 1) * ntot];
                    for k in 0..ntot {
                        let m_rk = m_row[k];
                        if m_rk == 0.0 {
                            continue;
                        }
                        let jnl_row = &j_nl[k * ntot..(k + 1) * ntot];
                        for c in 0..ntot {
                            j_row[c] += m_rk * jnl_row[c];
                        }
                    }
                }
            }
            j_hb
        });

        (res, i_nl, j_hb_opt, j_nl_opt)
    }

    /// Compute external terminal voltages `V_ext = X + diag(R_s) * I_nl`.
    pub fn compute_v_ext(&self, x: &[f64], i_nl: &[f64]) -> Vec<f64> {
        let mut v_ext = x.to_vec();
        for p in 0..self.n_ports {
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

/// Solve real dense linear system `A x = b` via `faer` partial-pivoting LU with tiny ridge fallback.
fn solve_dense_real_lu(a_row_major: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let a = Mat::<f64>::from_fn(n, n, |i, j| a_row_major[i * n + j]);
    let mut rhs = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
    a.partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, rhs.as_mut());
    let mut out = vec![0.0_f64; n];
    let mut all_ok = true;
    for i in 0..n {
        let v = rhs[(i, 0)];
        if !v.is_finite() {
            all_ok = false;
            break;
        }
        out[i] = v;
    }
    if all_ok {
        return Some(out);
    }

    // Regularized fallback if Jacobian is transiently ill-conditioned
    let mut max_diag = 1.0_f64;
    for i in 0..n {
        let d = a_row_major[i * n + i].abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    let reg = 1.0e-11 * max_diag;
    let a_reg = Mat::<f64>::from_fn(n, n, |i, j| {
        a_row_major[i * n + j] + if i == j { reg } else { 0.0 }
    });
    let mut rhs2 = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
    a_reg
        .partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, rhs2.as_mut());
    for i in 0..n {
        let v = rhs2[(i, 0)];
        if !v.is_finite() {
            return None;
        }
        out[i] = v;
    }
    Some(out)
}

/// Solve real least-squares `min ||dR * gamma - r_last||_2` via `faer` QR for Anderson acceleration.
fn anderson_candidate(
    g_hist: &[Vec<f64>],
    r_hist: &[Vec<f64>],
    n: usize,
) -> Option<Vec<f64>> {
    let h = g_hist.len();
    if h < 2 {
        return None;
    }
    let cols = h - 1;
    // P0-28: faer QR solve_lstsq requires n >= cols (tall/square matrix); guard cols > n!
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

    let (mut f_cur, _, _, _) = prob.eval_residual_and_jacobian(&x, i_src, false);
    let mut f_norm = vec_l2_norm(&f_cur);
    if f_norm / src_scale <= tol_rel {
        return (x, true, f_norm / src_scale, 0, 0);
    }

    let alphas = [1.0_f64, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];

    for _ in 0..max_iters {
        let (f_val, _, j_hb_opt, _) = prob.eval_residual_and_jacobian(&x, i_src, true);
        f_cur = f_val;
        f_norm = vec_l2_norm(&f_cur);
        let rel = f_norm / src_scale;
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

        // Guard extreme step sizes before backtracking
        let max_dx = dx.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if max_dx > 5.0 {
            let s = 5.0 / max_dx;
            for v in &mut dx {
                *v *= s;
            }
        }

        // Armijo backtracking line search
        let mut best_x = x.clone();
        let mut best_norm = f64::INFINITY;
        let mut accepted = false;
        for &alpha in &alphas {
            let mut cand = vec![0.0_f64; n];
            for i in 0..n {
                cand[i] = x[i] + alpha * dx[i];
            }
            let (f_cand, _, _, _) = prob.eval_residual_and_jacobian(&cand, i_src, false);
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

        // Residual-guarded Type-II Anderson / Pulay acceleration on true residual F(x_next)
        // P0-28: Cap effective history depth to n - 1 so dr (n x cols) never exceeds cols > n.
        let eff_anderson_m = anderson_m.min(n.saturating_sub(1));
        if use_anderson && anderson_m >= 2 && eff_anderson_m >= 1 && next_norm / src_scale > tol_rel
        {
            let (f_next, _, _, _) = prob.eval_residual_and_jacobian(&x_next, i_src, false);
            g_hist.push(x_next.clone());
            r_hist.push(f_next);
            if g_hist.len() > eff_anderson_m + 1 {
                g_hist.remove(0);
                r_hist.remove(0);
            }
            if g_hist.len() >= 2 {
                if let Some(x_aa) = anderson_candidate(&g_hist, &r_hist, n) {
                    let (f_aa, _, _, _) = prob.eval_residual_and_jacobian(&x_aa, i_src, false);
                    let aa_norm = vec_l2_norm(&f_aa);
                    if aa_norm.is_finite() && aa_norm < 0.99 * next_norm {
                        x_next = x_aa;
                        next_norm = aa_norm;
                        aa_accepts += 1;
                    }
                }
            }
        }

        if !accepted && next_norm >= f_norm * (1.0 - 1.0e-12) {
            // Reset Anderson history once before declaring stall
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

/// Complete multi-port Piecewise HB solver with Source Stepping + Damped Newton + Guarded Anderson.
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
) -> HbSolveOutput {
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
            // Engage joint DC+RF source-stepping homotopy from exact trivial root (eta=0, x=0)
            // with secant predictor for stiff/strongly nonlinear regimes where direct Newton stalls.
            let mut x_cur = vec![0.0_f64; prob.n_tot];
            let mut x_prev = x_cur.clone();
            let mut eta = 0.0_f64;
            let mut prev_step = 0.0_f64;
            let mut step = 0.2_f64;
            let budget = max_newton_iters.max(60) * 8;
            while eta < 1.0 - 1.0e-12 && total_iters < budget {
                let eta_try = (eta + step).min(1.0);
                let actual_step = eta_try - eta;
                let is_final = eta_try >= 1.0 - 1.0e-12;
                let src_stage = prob.scaled_source(eta_try, eta_try);
                // Secant predictor along homotopy curve
                let x_pred: Vec<f64> = if prev_step > 0.0 {
                    let ratio = (actual_step / prev_step).min(2.0);
                    (0..prob.n_tot)
                        .map(|i| x_cur[i] + ratio * (x_cur[i] - x_prev[i]))
                        .collect()
                } else {
                    x_cur.clone()
                };
                let stage_tol = if is_final { tol_rel } else { 1.0e-7 };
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
                total_iters += it;
                total_aa += aa;
                source_steps_taken += 1;
                if ok {
                    x_prev = x_cur;
                    x_cur = x_try;
                    eta = eta_try;
                    prev_step = actual_step;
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
            x = x_cur;
        }
    } else {
        // Explicit deterministic joint source-stepping ladder with secant predictor
        let mut x_cur = x.clone();
        let mut x_prev = x_cur.clone();
        let mut eta = 0.0_f64;
        let mut prev_step = 0.0_f64;
        let mut step = 1.0 / (n_source_steps as f64);
        let budget = max_newton_iters.max(60) * 8;
        while eta < 1.0 - 1.0e-12 && total_iters < budget {
            let eta_try = (eta + step).min(1.0);
            let actual_step = eta_try - eta;
            let is_final = eta_try >= 1.0 - 1.0e-12;
            let src_stage = prob.scaled_source(eta_try, eta_try);
            let x_pred: Vec<f64> = if prev_step > 0.0 {
                let ratio = (actual_step / prev_step).min(2.0);
                (0..prob.n_tot)
                    .map(|i| x_cur[i] + ratio * (x_cur[i] - x_prev[i]))
                    .collect()
            } else {
                x_cur.clone()
            };
            let stage_tol = if is_final { tol_rel } else { 1.0e-7 };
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
            total_iters += it;
            total_aa += aa;
            source_steps_taken += 1;
            if ok {
                x_prev = x_cur;
                x_cur = x_try;
                eta = eta_try;
                prev_step = actual_step;
            } else if step > 1.0e-4 {
                step *= 0.5;
            } else {
                x_cur = x_try;
                break;
            }
        }
        x = x_cur;
    }

    // Final exact evaluation of residual, I_nl, J_HB, J_nl at full source
    let (res, i_nl, j_hb_opt, j_nl_opt) =
        prob.eval_residual_and_jacobian(&x, &prob.i_src_full, true);
    let res_norm = vec_l2_norm(&res);
    let src_scale = vec_l2_norm(&prob.i_src_full).max(1.0);
    let rel_res = res_norm / src_scale;
    let v_ext = prob.compute_v_ext(&x, &i_nl);

    HbSolveOutput {
        x,
        v_ext,
        i_nl,
        residual: res,
        j_hb: j_hb_opt.unwrap_or_else(|| vec![0.0; prob.n_tot * prob.n_tot]),
        j_nl: j_nl_opt.unwrap_or_else(|| vec![0.0; prob.n_tot * prob.n_tot]),
        converged: rel_res.is_finite() && rel_res <= tol_rel,
        residual_norm: res_norm,
        rel_residual: rel_res,
        newton_iters: total_iters,
        anderson_accepts: total_aa,
        source_steps_taken,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1.0e3,
        continuation_strategy: strategy,
    }
}

fn unpack_complex_kp(vec_x: &[f64], k_freqs: usize, n_ports: usize) -> (Vec<f64>, Vec<f64>) {
    let n_u = 1 + 2 * (k_freqs - 1);
    let mut re = vec![0.0_f64; k_freqs * n_ports];
    let mut im = vec![0.0_f64; k_freqs * n_ports];
    for p in 0..n_ports {
        re[p] = vec_x[p * n_u];
        im[p] = 0.0;
        for k in 1..k_freqs {
            re[k * n_ports + p] = vec_x[p * n_u + 2 * k - 1];
            im[k * n_ports + p] = vec_x[p * n_u + 2 * k];
        }
    }
    (re, im)
}

fn pack_complex_kp(re: &[f64], im: &[f64], k_freqs: usize, n_ports: usize) -> Vec<f64> {
    let n_u = 1 + 2 * (k_freqs - 1);
    let mut out = vec![0.0_f64; n_ports * n_u];
    for p in 0..n_ports {
        out[p * n_u] = re[p];
        for k in 1..k_freqs {
            out[p * n_u + 2 * k - 1] = re[k * n_ports + p];
            out[p * n_u + 2 * k] = im[k * n_ports + p];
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

/// PyO3 binding: solve multi-port Piecewise Harmonic Balance (1-tone or 2-tone quasi-periodic).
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
    n_source_steps=0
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
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();

    let params_map = extract_params_map(device_params)?;
    let device = DeviceModel::from_kind_and_params(device_kind, &params_map)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_ports = device.n_ports();

    let x_init_opt: Option<Vec<f64>> = match (v_init_re, v_init_im) {
        (Some(vr), Some(vi)) => {
            let vr_a = vr.as_array();
            let vi_a = vi.as_array();
            if vr_a.shape() != [k_freqs, n_ports] || vi_a.shape() != [k_freqs, n_ports] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "v_init_re/v_init_im shape must be (k_freqs, n_ports)",
                ));
            }
            let vr_v: Vec<f64> = vr_a.iter().copied().collect();
            let vi_v: Vec<f64> = vi_a.iter().copied().collect();
            Some(pack_complex_kp(&vr_v, &vi_v, k_freqs, n_ports))
        }
        _ => None,
    };

    let prob = HbProblem::new(
        &freqs_v, &ph_v, n_t, &yr_v, &yi_v, &sr_v, &si_v, &r_series, device,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_tot = prob.n_tot;

    let res = py.allow_threads(|| {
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
    });

    let (ve_re, ve_im) = unpack_complex_kp(&res.v_ext, k_freqs, n_ports);
    let (vi_re, vi_im) = unpack_complex_kp(&res.x, k_freqs, n_ports);
    let (in_re, in_im) = unpack_complex_kp(&res.i_nl, k_freqs, n_ports);

    let out = PyDict::new(py);
    out.set_item("v_ext_re", PyArray1::from_vec(py, ve_re).reshape([k_freqs, n_ports])?)?;
    out.set_item("v_ext_im", PyArray1::from_vec(py, ve_im).reshape([k_freqs, n_ports])?)?;
    out.set_item("v_int_re", PyArray1::from_vec(py, vi_re).reshape([k_freqs, n_ports])?)?;
    out.set_item("v_int_im", PyArray1::from_vec(py, vi_im).reshape([k_freqs, n_ports])?)?;
    out.set_item("i_nl_re", PyArray1::from_vec(py, in_re).reshape([k_freqs, n_ports])?)?;
    out.set_item("i_nl_im", PyArray1::from_vec(py, in_im).reshape([k_freqs, n_ports])?)?;
    out.set_item("x_vec", PyArray1::from_vec(py, res.x))?;
    out.set_item("residual_vec", PyArray1::from_vec(py, res.residual))?;
    out.set_item("j_hb", PyArray1::from_vec(py, res.j_hb).reshape([n_tot, n_tot])?)?;
    out.set_item("j_nl", PyArray1::from_vec(py, res.j_nl).reshape([n_tot, n_tot])?)?;
    out.set_item("converged", res.converged)?;
    out.set_item("residual_norm", res.residual_norm)?;
    out.set_item("rel_residual", res.rel_residual)?;
    out.set_item("newton_iters", res.newton_iters)?;
    out.set_item("anderson_accepts", res.anderson_accepts)?;
    out.set_item("source_steps_taken", res.source_steps_taken)?;
    out.set_item("wall_time_ms", res.wall_time_ms)?;
    out.set_item("continuation_strategy", res.continuation_strategy)?;
    Ok(out)
}

/// PyO3 binding: evaluate HB residual and exact analytical conversion-matrix Jacobian at `x_vec`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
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
) -> PyResult<Bound<'py, PyDict>> {
    let freqs_v: Vec<f64> = freqs_hz.as_slice()?.to_vec();
    let ph_arr = phase_angles.as_array();
    let k_freqs = freqs_v.len();
    let n_t = ph_arr.ncols();
    let ph_v: Vec<f64> = ph_arr.iter().copied().collect();
    let yr_v: Vec<f64> = y_em_re.as_array().iter().copied().collect();
    let yi_v: Vec<f64> = y_em_im.as_array().iter().copied().collect();
    let sr_v: Vec<f64> = i_src_re.as_array().iter().copied().collect();
    let si_v: Vec<f64> = i_src_im.as_array().iter().copied().collect();
    let xv: Vec<f64> = x_vec.as_slice()?.to_vec();

    let params_map = extract_params_map(device_params)?;
    let device = DeviceModel::from_kind_and_params(device_kind, &params_map)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_ports = device.n_ports();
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

    let (res, i_nl, j_hb_opt, j_nl_opt, v_ext) = py.allow_threads(|| {
        let (r, inl, jh, jn) = prob.eval_residual_and_jacobian(&xv, &prob.i_src_full, true);
        let ve = prob.compute_v_ext(&xv, &inl);
        (r, inl, jh, jn, ve)
    });

    let (ve_re, ve_im) = unpack_complex_kp(&v_ext, k_freqs, n_ports);
    let (in_re, in_im) = unpack_complex_kp(&i_nl, k_freqs, n_ports);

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
    out.set_item("v_ext_re", PyArray1::from_vec(py, ve_re).reshape([k_freqs, n_ports])?)?;
    out.set_item("v_ext_im", PyArray1::from_vec(py, ve_im).reshape([k_freqs, n_ports])?)?;
    out.set_item("i_nl_re", PyArray1::from_vec(py, in_re).reshape([k_freqs, n_ports])?)?;
    out.set_item("i_nl_im", PyArray1::from_vec(py, in_im).reshape([k_freqs, n_ports])?)?;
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

    let lam_v = py.allow_threads(|| -> Result<Vec<f64>, String> {
        // Strictly real transpose J_HB^T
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
    }).map_err(pyo3::exceptions::PyValueError::new_err)?;

    PyArray1::from_vec(py, lam_v).reshape([n, nrhs])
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
            let dev = DeviceModel::from_kind_and_params("shockley_diode", &HashMap::new()).unwrap();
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
        s_re[0] = 0.004; // 0.2 V DC forward bias through 50 Ohm
        s_re[1] = 0.030; // strong RF drive (~ +10 dBm available)
        let dev = DeviceModel::from_kind_and_params("shockley_diode", &HashMap::new()).unwrap();
        let prob = HbProblem::new(&freqs, &phase, n_t, &y_re, &y_im, &s_re, &s_im, &[4.0], dev)
            .unwrap();

        // 1. Check exact analytical Jacobian vs central FD
        let x_test: Vec<f64> = (0..prob.n_tot)
            .map(|i| 0.15 * ((i as f64) * 0.7 + 0.3).sin())
            .collect();
        let (_, _, j_opt, _) = prob.eval_residual_and_jacobian(&x_test, &prob.i_src_full, true);
        let j_ana = j_opt.unwrap();
        let eps = 1.0e-7;
        let mut max_j_err = 0.0_f64;
        let mut max_j_norm = 0.0_f64;
        for c in 0..prob.n_tot {
            let mut xp = x_test.clone();
            let mut xm = x_test.clone();
            xp[c] += eps;
            xm[c] -= eps;
            let (fp, _, _, _) = prob.eval_residual_and_jacobian(&xp, &prob.i_src_full, false);
            let (fm, _, _, _) = prob.eval_residual_and_jacobian(&xm, &prob.i_src_full, false);
            for r in 0..prob.n_tot {
                let fd = (fp[r] - fm[r]) / (2.0 * eps);
                let an = j_ana[r * prob.n_tot + c];
                max_j_err = max_j_err.max((an - fd).abs());
                max_j_norm = max_j_norm.max(fd.abs());
            }
        }
        let rel_j_err = max_j_err / max_j_norm.max(1.0);
        assert!(rel_j_err < 1.0e-9, "Diode Jacobian FD rel err={rel_j_err:.3e}");

        // 2. Solve HB to <= 1e-11
        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0);
        assert!(sol.converged, "Diode HB failed: rel={:.3e}", sol.rel_residual);
        assert!(sol.rel_residual <= 1.0e-11);
        // Must generate real H2 & H3 harmonics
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
        // DC bias: gate 50 Ohm, drain 2 Ohm bias feed
        y_re[0] = 0.02;
        y_re[3] = 0.5;
        for idx in 1..k {
            y_re[idx * 4] = 0.02;
            y_re[idx * 4 + 3] = 0.02;
            y_im[idx * 4 + 3] = 0.002;
        }
        let mut s_re = vec![0.0_f64; k * 2];
        let s_im = vec![0.0_f64; k * 2];
        s_re[0] = -0.3 * 0.02; // Vgg = -0.3 V
        s_re[1] = 5.0 * 0.5; // Vdd = 5.0 V
        // Inject two equal tones at f1 & f2 on gate port 0
        for (idx, &f) in freqs.iter().enumerate() {
            if (f - 3.495e9).abs() < 1.0 || (f - 3.505e9).abs() < 1.0 {
                s_re[idx * 2] = 0.015;
            }
        }
        let dev = DeviceModel::from_kind_and_params("angelov_hemt", &HashMap::new()).unwrap();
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

        // 1. Verify exact 2-port analytical Jacobian vs central FD
        let mut x_test = vec![0.0_f64; prob.n_tot];
        x_test[0] = -0.2;
        x_test[prob.n_u] = 4.6;
        for (i, slot) in x_test.iter_mut().enumerate().take(prob.n_tot).skip(1) {
            if i != prob.n_u {
                *slot = 0.08 * ((i as f64) * 1.1).cos();
            }
        }
        let (_, _, j_opt, _) = prob.eval_residual_and_jacobian(&x_test, &prob.i_src_full, true);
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
            let (fp2, _, _, _) = prob.eval_residual_and_jacobian(&xp2, &prob.i_src_full, false);
            let (fp1, _, _, _) = prob.eval_residual_and_jacobian(&xp1, &prob.i_src_full, false);
            let (fm1, _, _, _) = prob.eval_residual_and_jacobian(&xm1, &prob.i_src_full, false);
            let (fm2, _, _, _) = prob.eval_residual_and_jacobian(&xm2, &prob.i_src_full, false);
            for r in 0..prob.n_tot {
                let fd = (-fp2[r] + 8.0 * fp1[r] - 8.0 * fm1[r] + fm2[r]) / (12.0 * eps);
                let an = j_ana[r * prob.n_tot + c];
                max_err = max_err.max((an - fd).abs());
                max_norm = max_norm.max(fd.abs());
            }
        }
        assert!(
            max_err / max_norm.max(1.0) < 1.0e-10,
            "HEMT Jacobian FD rel err={:.3e}",
            max_err / max_norm.max(1.0)
        );

        // 2. Solve 2-tone HB to <= 1e-11
        let sol = solve_piecewise_hb_core(&prob, None, 1.0e-11, 80, true, true, 5, 0);
        assert!(sol.converged, "2-tone HEMT HB failed: rel={:.3e}", sol.rel_residual);
        assert!(sol.rel_residual <= 1.0e-11);
        // Verify genuine 2f1-f2 = 3.485 GHz IMD3 tone is excited at drain port
        let im3_idx = freqs
            .iter()
            .position(|&f| (f - 3.485e9).abs() < 1.0)
            .expect("missing 2f1-f2 bin");
        let v_im3_re = sol.v_ext[prob.n_u + 2 * im3_idx - 1];
        let v_im3_im = sol.v_ext[prob.n_u + 2 * im3_idx];
        assert!((v_im3_re * v_im3_re + v_im3_im * v_im3_im).sqrt() > 1.0e-5);
    }
}
