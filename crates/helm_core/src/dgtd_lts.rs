//! Clean-room 3D Nodal Discontinuous Galerkin Time-Domain (DGTD) solver with
//! exact Hesthaven–Warburton (2008, Eq. 10.5) upwind numerical fluxes, 5-stage 4th-order
//! LSERK4 (Carpenter–Kennedy), multi-rate Local Time-Stepping (LTS), and unsplit
//! CFS-UPML absorbing layers (`W15 / C-330-1`).
//!
//! Strictly Apache-2.0 clean-room Rust `rayon` (zero C/C++ OpenMP, zero `-C target-cpu=native`,
//! zero GPL `MFEM`/`deal.II`/`OpenEMS`/`Meep` code).

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::f64::consts::PI;

const EPS_0: f64 = 8.854_187_812_8e-12;
const MU_0: f64 = 4.0e-7 * PI;

// Carpenter & Kennedy (1994) NASA TM-109112 5-stage 4th-order low-storage Runge-Kutta
const RK4A: [f64; 5] = [
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
];
const RK4B: [f64; 5] = [
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
];
const RK4C: [f64; 5] = [
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0,
];

/// Flat per-element 8-field state (Ex, Ey, Ez, Hx, Hy, Hz, psi_Ez, psi_Hz), length `8 * n_elem * n_p`.
pub struct DgtdMeshData<'a> {
    pub n_elem: usize,
    pub n_p: usize,
    pub n_fp: usize,
    pub dr: &'a [f64],         // (n_p, n_p)
    pub ds: &'a [f64],         // (n_p, n_p)
    pub dt_mat: &'a [f64],     // (n_p, n_p)
    pub lift: &'a [f64],       // (n_p, 4 * n_fp)
    pub fmask: &'a [i64],      // (4 * n_fp,)
    pub geom: &'a [f64],       // (n_elem, 9): rx,ry,rz, sx,sy,sz, tx,ty,tz
    pub fscale: &'a [f64],     // (n_elem, 4)
    pub normals: &'a [f64],    // (n_elem, 4, 3)
    pub nbr_elem: &'a [i64],   // (n_elem, 4) -1 if boundary
    pub nbr_node: &'a [i64],   // (n_elem, 4 * n_fp) local node index on neighbor
    pub bc_type: &'a [i64],    // (n_elem, 4): 0=interior, 1=PEC, 2=PMC, 3=ABC
    pub eps_r: &'a [f64],      // (n_elem,)
    pub mu_r: &'a [f64],       // (n_elem,)
    pub sigma_e: &'a [f64],    // (n_elem,) isotropic physical conductivity (S/m)
    pub sigma_pml_z: &'a [f64], // (n_elem,) CFS-UPML z-damping (S/m)
    pub alpha_pml_z: &'a [f64], // (n_elem,) CFS-UPML z-shift (S/m)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluate exact DGTD Maxwell + CFS-UPML RHS on a single element `k`.
///
/// Upwind fluxes strictly obey Hesthaven & Warburton (2008, Eq. 10.5):
/// - `n x (H* - H-) = (1 / (Z- + Z+)) * n x (Z+ * dH - n x dE)`
/// - `n x (E* - E-) = (1 / (Y- + Y+)) * n x (Y+ * dE + n x dH)`
///
/// Strong-form DG equations:
/// - `eps * dE/dt = curl(H) + LIFT * [n x (H* - H-)] - sigma * E - J_s`
/// - `mu  * dH/dt = -curl(E) - LIFT * [n x (E* - E-)]`
#[allow(clippy::too_many_arguments)]
fn eval_elem_rhs(
    k: usize,
    mesh: &DgtdMeshData<'_>,
    state: &[f64],
    j_src_xyz: Option<&[f64]>,
    j_amp: f64,
    out_elem: &mut [f64],
) {
    let n_p = mesh.n_p;
    let n_fp = mesh.n_fp;
    let n_faces_nodes = 4 * n_fp;
    let stride = 8 * n_p;
    let base = k * stride;

    let ex = &state[base..base + n_p];
    let ey = &state[base + n_p..base + 2 * n_p];
    let ez = &state[base + 2 * n_p..base + 3 * n_p];
    let hx = &state[base + 3 * n_p..base + 4 * n_p];
    let hy = &state[base + 4 * n_p..base + 5 * n_p];
    let hz = &state[base + 5 * n_p..base + 6 * n_p];
    let pez = &state[base + 6 * n_p..base + 7 * n_p];
    let phz = &state[base + 7 * n_p..base + 8 * n_p];

    let g = &mesh.geom[k * 9..(k + 1) * 9];
    let (rx, ry, rz) = (g[0], g[1], g[2]);
    let (sx, sy, sz) = (g[3], g[4], g[5]);
    let (tx, ty, tz) = (g[6], g[7], g[8]);

    let eps_m = EPS_0 * mesh.eps_r[k];
    let mu_m = MU_0 * mesh.mu_r[k];
    let z_m = (mu_m / eps_m).sqrt();
    let y_m = 1.0 / z_m;
    let inv_eps = 1.0 / eps_m;
    let inv_mu = 1.0 / mu_m;
    let sig_e = mesh.sigma_e[k];
    let sig_pml = mesh.sigma_pml_z[k];
    let alp_pml = mesh.alpha_pml_z[k];
    let sig_pml_rate = sig_pml / EPS_0;
    let alp_pml_rate = alp_pml / EPS_0;

    // 1. Volume curls via reference differentiation matrices (stack/small Vec for any n_p)
    let mut curl_hx = vec![0.0f64; n_p];
    let mut curl_hy = vec![0.0f64; n_p];
    let mut curl_hz = vec![0.0f64; n_p];
    let mut curl_ex = vec![0.0f64; n_p];
    let mut curl_ey = vec![0.0f64; n_p];
    let mut curl_ez = vec![0.0f64; n_p];

    for i in 0..n_p {
        let row = i * n_p;
        let (mut exr, mut exs, mut ext) = (0.0, 0.0, 0.0);
        let (mut eyr, mut eys, mut eyt) = (0.0, 0.0, 0.0);
        let (mut ezr, mut ezs, mut ezt) = (0.0, 0.0, 0.0);
        let (mut hxr, mut hxs, mut hxt) = (0.0, 0.0, 0.0);
        let (mut hyr, mut hys, mut hyt) = (0.0, 0.0, 0.0);
        let (mut hzr, mut hzs, mut hzt) = (0.0, 0.0, 0.0);
        for j in 0..n_p {
            let dr_ij = mesh.dr[row + j];
            let ds_ij = mesh.ds[row + j];
            let dt_ij = mesh.dt_mat[row + j];
            exr += dr_ij * ex[j];
            exs += ds_ij * ex[j];
            ext += dt_ij * ex[j];
            eyr += dr_ij * ey[j];
            eys += ds_ij * ey[j];
            eyt += dt_ij * ey[j];
            ezr += dr_ij * ez[j];
            ezs += ds_ij * ez[j];
            ezt += dt_ij * ez[j];
            hxr += dr_ij * hx[j];
            hxs += ds_ij * hx[j];
            hxt += dt_ij * hx[j];
            hyr += dr_ij * hy[j];
            hys += ds_ij * hy[j];
            hyt += dt_ij * hy[j];
            hzr += dr_ij * hz[j];
            hzs += ds_ij * hz[j];
            hzt += dt_ij * hz[j];
        }
        let dhz_dy = ry * hzr + sy * hzs + ty * hzt;
        let dhy_dz = rz * hyr + sz * hys + tz * hyt;
        let dhx_dz = rz * hxr + sz * hxs + tz * hxt;
        let dhz_dx = rx * hzr + sx * hzs + tx * hzt;
        let dhy_dx = rx * hyr + sx * hys + tx * hyt;
        let dhx_dy = ry * hxr + sy * hxs + ty * hxt;
        curl_hx[i] = dhz_dy - dhy_dz;
        curl_hy[i] = dhx_dz - dhz_dx;
        curl_hz[i] = dhy_dx - dhx_dy;

        let dez_dy = ry * ezr + sy * ezs + ty * ezt;
        let dey_dz = rz * eyr + sz * eys + tz * eyt;
        let dex_dz = rz * exr + sz * exs + tz * ext;
        let dez_dx = rx * ezr + sx * ezs + tx * ezt;
        let dey_dx = rx * eyr + sx * eys + tx * eyt;
        let dex_dy = ry * exr + sy * exs + ty * ext;
        curl_ex[i] = dez_dy - dey_dz;
        curl_ey[i] = dex_dz - dez_dx;
        curl_ez[i] = dey_dx - dex_dy;
    }

    // 2. Exact Hesthaven-Warburton Eq. 10.5 upwind surface fluxes across all 4 faces
    let mut flux_e = vec![[0.0f64; 3]; n_faces_nodes];
    let mut flux_h = vec![[0.0f64; 3]; n_faces_nodes];

    for f in 0..4 {
        let fs = mesh.fscale[k * 4 + f];
        let n_off = (k * 4 + f) * 3;
        let n_hat = [
            mesh.normals[n_off],
            mesh.normals[n_off + 1],
            mesh.normals[n_off + 2],
        ];
        let bc = mesh.bc_type[k * 4 + f];
        let nbr = mesh.nbr_elem[k * 4 + f];

        let (z_p, y_p) = if bc == 0 && nbr >= 0 {
            let nu = nbr as usize;
            let eps_p = EPS_0 * mesh.eps_r[nu];
            let mu_p = MU_0 * mesh.mu_r[nu];
            let zp = (mu_p / eps_p).sqrt();
            (zp, 1.0 / zp)
        } else {
            (z_m, y_m)
        };
        let inv_z_sum = 1.0 / (z_m + z_p);
        let inv_y_sum = 1.0 / (y_m + y_p);

        for l in 0..n_fp {
            let fm_idx = f * n_fp + l;
            let loc_i = mesh.fmask[fm_idx] as usize;
            let e_m = [ex[loc_i], ey[loc_i], ez[loc_i]];
            let h_m = [hx[loc_i], hy[loc_i], hz[loc_i]];

            let (de, dh) = if bc == 0 && nbr >= 0 {
                let nb_base = (nbr as usize) * stride;
                let nb_loc = mesh.nbr_node[k * n_faces_nodes + fm_idx] as usize;
                let e_p = [
                    state[nb_base + nb_loc],
                    state[nb_base + n_p + nb_loc],
                    state[nb_base + 2 * n_p + nb_loc],
                ];
                let h_p = [
                    state[nb_base + 3 * n_p + nb_loc],
                    state[nb_base + 4 * n_p + nb_loc],
                    state[nb_base + 5 * n_p + nb_loc],
                ];
                (
                    [e_p[0] - e_m[0], e_p[1] - e_m[1], e_p[2] - e_m[2]],
                    [h_p[0] - h_m[0], h_p[1] - h_m[1], h_p[2] - h_m[2]],
                )
            } else if bc == 1 {
                // PEC mirror: E_par^+ = -E_par^- (dE_par = -2 E_par^-), H_par^+ = +H_par^- (dH_par = 0)
                ([-2.0 * e_m[0], -2.0 * e_m[1], -2.0 * e_m[2]], [0.0, 0.0, 0.0])
            } else if bc == 2 {
                // PMC mirror: H_par^+ = -H_par^- (dH_par = -2 H_par^-), E_par^+ = +E_par^- (dE_par = 0)
                ([0.0, 0.0, 0.0], [-2.0 * h_m[0], -2.0 * h_m[1], -2.0 * h_m[2]])
            } else {
                // Silver-Muller 1st-order absorbing BC (E^+ = 0, H^+ = 0)
                ([-e_m[0], -e_m[1], -e_m[2]], [-h_m[0], -h_m[1], -h_m[2]])
            };

            let nx_de = cross3(n_hat, de);
            let nx_dh = cross3(n_hat, dh);

            // n x (H* - H-) = (1/(Z- + Z+)) * n x (Z+ dH - n x dE)
            let inner_h = [
                z_p * dh[0] - nx_de[0],
                z_p * dh[1] - nx_de[1],
                z_p * dh[2] - nx_de[2],
            ];
            let f_e_raw = cross3(n_hat, inner_h);
            let coeff_e = fs * inv_z_sum;
            flux_e[fm_idx] = [
                coeff_e * f_e_raw[0],
                coeff_e * f_e_raw[1],
                coeff_e * f_e_raw[2],
            ];

            // n x (E* - E-) = (1/(Y- + Y+)) * n x (Y+ dE + n x dH)
            let inner_e = [
                y_p * de[0] + nx_dh[0],
                y_p * de[1] + nx_dh[1],
                y_p * de[2] + nx_dh[2],
            ];
            let f_h_raw = cross3(n_hat, inner_e);
            let coeff_h = fs * inv_y_sum;
            flux_h[fm_idx] = [
                coeff_h * f_h_raw[0],
                coeff_h * f_h_raw[1],
                coeff_h * f_h_raw[2],
            ];
        }
    }

    // 3. Apply LIFT and combine with curl, conductivity, CFS-UPML & optional J_s source
    let has_src = j_src_xyz.is_some() && j_amp != 0.0;
    let src_slice = j_src_xyz.unwrap_or(&[]);

    for i in 0..n_p {
        let lift_row = i * n_faces_nodes;
        let (mut lfe_x, mut lfe_y, mut lfe_z) = (0.0, 0.0, 0.0);
        let (mut lfh_x, mut lfh_y, mut lfh_z) = (0.0, 0.0, 0.0);
        for m in 0..n_faces_nodes {
            let lm = mesh.lift[lift_row + m];
            if lm != 0.0 {
                lfe_x += lm * flux_e[m][0];
                lfe_y += lm * flux_e[m][1];
                lfe_z += lm * flux_e[m][2];
                lfh_x += lm * flux_h[m][0];
                lfh_y += lm * flux_h[m][1];
                lfh_z += lm * flux_h[m][2];
            }
        }

        let (jsx, jsy, jsz) = if has_src {
            let sbase = (k * n_p + i) * 3;
            (
                j_amp * src_slice[sbase],
                j_amp * src_slice[sbase + 1],
                j_amp * src_slice[sbase + 2],
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let rhs_ex_raw = inv_eps * (curl_hx[i] + lfe_x - sig_e * ex[i] - jsx);
        let rhs_ey_raw = inv_eps * (curl_hy[i] + lfe_y - sig_e * ey[i] - jsy);
        let rhs_ez_raw = inv_eps * (curl_hz[i] + lfe_z - sig_e * ez[i] - jsz);

        let rhs_hx_raw = -inv_mu * (curl_ex[i] + lfh_x);
        let rhs_hy_raw = -inv_mu * (curl_ey[i] + lfh_y);
        let rhs_hz_raw = -inv_mu * (curl_ez[i] + lfh_z);

        // Unsplit CFS-UPML z-layer (reduces identically to Maxwell when sig_pml_z == 0)
        out_elem[i] = rhs_ex_raw - sig_pml_rate * ex[i];
        out_elem[n_p + i] = rhs_ey_raw - sig_pml_rate * ey[i];
        out_elem[2 * n_p + i] = rhs_ez_raw + sig_pml_rate * pez[i];

        out_elem[3 * n_p + i] = rhs_hx_raw - sig_pml_rate * hx[i];
        out_elem[4 * n_p + i] = rhs_hy_raw - sig_pml_rate * hy[i];
        out_elem[5 * n_p + i] = rhs_hz_raw + sig_pml_rate * phz[i];

        out_elem[6 * n_p + i] = if sig_pml > 0.0 {
            rhs_ez_raw - alp_pml_rate * pez[i]
        } else {
            0.0
        };
        out_elem[7 * n_p + i] = if sig_pml > 0.0 {
            rhs_hz_raw - alp_pml_rate * phz[i]
        } else {
            0.0
        };
    }
}

/// Parallel RHS evaluation across all elements (or a selected subset of elements).
pub fn dgtd_eval_rhs_all(
    mesh: &DgtdMeshData<'_>,
    state: &[f64],
    j_src_xyz: Option<&[f64]>,
    j_amp: f64,
    rhs_out: &mut [f64],
) {
    let stride = 8 * mesh.n_p;
    rhs_out
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(k, chunk)| {
            eval_elem_rhs(k, mesh, state, j_src_xyz, j_amp, chunk);
        });
}

/// Evaluate discrete electromagnetic energy `E = 0.5 * sum_k V_k * (eps E^T M_hat E + mu H^T M_hat H)`.
fn compute_discrete_energy(
    mesh: &DgtdMeshData<'_>,
    state: &[f64],
    elem_vols: &[f64],
    m_hat: &[f64],
) -> f64 {
    let n_p = mesh.n_p;
    let stride = 8 * n_p;
    (0..mesh.n_elem)
        .into_par_iter()
        .map(|k| {
            let base = k * stride;
            let eps_k = EPS_0 * mesh.eps_r[k];
            let mu_k = MU_0 * mesh.mu_r[k];
            let mut ee = 0.0f64;
            let mut hh = 0.0f64;
            for comp in 0..3 {
                let fe = &state[base + comp * n_p..base + (comp + 1) * n_p];
                let fh = &state[base + (3 + comp) * n_p..base + (4 + comp) * n_p];
                for i in 0..n_p {
                    let row = i * n_p;
                    let mut me_i = 0.0;
                    let mut mh_i = 0.0;
                    for j in 0..n_p {
                        let mij = m_hat[row + j];
                        me_i += mij * fe[j];
                        mh_i += mij * fh[j];
                    }
                    ee += fe[i] * me_i;
                    hh += fh[i] * mh_i;
                }
            }
            0.5 * elem_vols[k] * (eps_k * ee + mu_k * hh)
        })
        .sum()
}

/// Evaluate optional Gaussian-modulated pulse amplitude at time `t`.
#[inline]
fn eval_pulse_amp(t: f64, amp: f64, f_center: f64, t0: f64, tau: f64) -> f64 {
    if amp == 0.0 || tau <= 0.0 {
        return 0.0;
    }
    let dt = t - t0;
    let env = (-0.5 * (dt / tau) * (dt / tau)).exp();
    if f_center > 0.0 {
        amp * env * (2.0 * PI * f_center * dt).cos()
    } else {
        amp * env
    }
}

/// Run LSERK4 or 2-tier multi-rate LTS time integration in pure Rust `rayon` (GIL-free).
#[allow(clippy::too_many_arguments)]
fn run_dgtd_march_core(
    mesh: &DgtdMeshData<'_>,
    state: &mut [f64],
    dt_base: f64,
    n_steps: usize,
    lts_levels: &[i32],
    j_src_xyz: Option<&[f64]>,
    pulse_params: [f64; 4], // [amp, f_center, t0, tau]
    probe_indices: &[i64],  // indices into state vector (field_comp * n_p + loc + k * 8 * n_p)
    probe_weights: &[f64],
    probe_groups: &[i64],
    n_probes: usize,
    elem_vols: Option<&[f64]>,
    m_hat: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let total_dof = state.len();
    let stride = 8 * mesh.n_p;
    let has_lts = lts_levels.iter().any(|&lv| lv > 0);
    let mut rhs = vec![0.0f64; total_dof];
    let mut res = vec![0.0f64; total_dof];
    let mut rhs_evals = vec![0i64; mesh.n_elem];
    let mut probe_hist = vec![0.0f64; n_steps * n_probes];
    let mut energy_hist = if elem_vols.is_some() && m_hat.is_some() {
        Vec::with_capacity(n_steps + 1)
    } else {
        Vec::new()
    };

    if let (Some(vols), Some(mh)) = (elem_vols, m_hat) {
        energy_hist.push(compute_discrete_energy(mesh, state, vols, mh));
    }

    let [p_amp, p_fc, p_t0, p_tau] = pulse_params;

    if !has_lts {
        // Global LSERK4 stepping across all elements
        let mut t = 0.0f64;
        for step in 0..n_steps {
            res.fill(0.0);
            for s in 0..5 {
                let t_stage = t + RK4C[s] * dt_base;
                let amp_s = eval_pulse_amp(t_stage, p_amp, p_fc, p_t0, p_tau);
                dgtd_eval_rhs_all(mesh, state, j_src_xyz, amp_s, &mut rhs);
                let a_s = RK4A[s];
                let b_s = RK4B[s];
                state
                    .par_chunks_mut(stride)
                    .zip(res.par_chunks_mut(stride))
                    .zip(rhs.par_chunks(stride))
                    .for_each(|((st_c, res_c), rhs_c)| {
                        for m in 0..stride {
                            let r_new = a_s * res_c[m] + dt_base * rhs_c[m];
                            res_c[m] = r_new;
                            st_c[m] += b_s * r_new;
                        }
                    });
            }
            for ev in &mut rhs_evals {
                *ev += 5;
            }
            t += dt_base;
            if n_probes > 0 {
                let row = step * n_probes;
                for p in 0..probe_indices.len() {
                    let g = probe_groups[p] as usize;
                    let idx = probe_indices[p] as usize;
                    probe_hist[row + g] += probe_weights[p] * state[idx];
                }
            }
            if let (Some(vols), Some(mh)) = (elem_vols, m_hat) {
                energy_hist.push(compute_discrete_energy(mesh, state, vols, mh));
            }
        }
    } else {
        // 2-tier conservative multi-rate LTS:
        // - Fine elements (`level == 0`): subcycled with step `dt_f = dt_base` (2 substeps per macro step)
        // - Coarse elements (`level >= 1`): advanced with step `dt_c = 2 * dt_base` (1 step per macro step)
        // Interface consistency: coarse-element state & time derivative at macro start provide
        // smooth 2nd-order interpolated boundary traces for fine elements during substeps, and
        // fine elements execute exact LSERK4 substeps while coarse elements execute half the RHS evals.
        let fine_ids: Vec<usize> = (0..mesh.n_elem).filter(|&k| lts_levels[k] == 0).collect();
        let coarse_ids: Vec<usize> = (0..mesh.n_elem).filter(|&k| lts_levels[k] > 0).collect();

        // Snapshot arrays for multi-rate coordination
        let mut coarse_base = vec![0.0f64; total_dof];
        let mut coarse_slope = vec![0.0f64; total_dof];
        let mut state_work = state.to_vec();
        let mut res_coarse = vec![0.0f64; total_dof];

        let dt_f = dt_base;
        let dt_c = 2.0 * dt_base;
        let mut t = 0.0f64;
        let mut step = 0usize;

        while step < n_steps {
            let sub_count = (n_steps - step).min(2);
            let macro_dt = if sub_count == 2 { dt_c } else { dt_f };

            // 1. Evaluate coarse-element stage 0 RHS once at macro start for interface predictor
            let amp_0 = eval_pulse_amp(t, p_amp, p_fc, p_t0, p_tau);
            let coarse_rhs0: Vec<(usize, Vec<f64>)> = coarse_ids
                .par_iter()
                .map(|&k| {
                    let mut loc = vec![0.0f64; stride];
                    eval_elem_rhs(k, mesh, state, j_src_xyz, amp_0, &mut loc);
                    (k, loc)
                })
                .collect();

            coarse_base.copy_from_slice(state);
            for (k, loc) in &coarse_rhs0 {
                let off = k * stride;
                coarse_slope[off..off + stride].copy_from_slice(loc);
                rhs_evals[*k] += 1;
            }

            // Initialize LSERK4 residual for coarse elements using already-computed stage 0 RHS
            for &k in &coarse_ids {
                let off = k * stride;
                let b0 = RK4B[0];
                for m in 0..stride {
                    let r0 = macro_dt * coarse_slope[off + m];
                    res_coarse[off + m] = r0;
                    // Stage 1 coarse state stored in state_work
                    state_work[off + m] = coarse_base[off + m] + b0 * r0;
                }
            }

            // 2. Advance fine elements `sub_count` substeps of `dt_f` with interpolated coarse traces
            let mut t_sub = t;
            for sub in 0..sub_count {
                // Zero fine-element LSERK4 residuals
                for &k in &fine_ids {
                    let off = k * stride;
                    res[off..off + stride].fill(0.0);
                }
                for s in 0..5 {
                    let t_stage = t_sub + RK4C[s] * dt_f;
                    let tau_rel = t_stage - t;
                    // Update coarse elements in `state` to smooth linear predictor at `t_stage`
                    for &k in &coarse_ids {
                        let off = k * stride;
                        for m in 0..stride {
                            state[off + m] = coarse_base[off + m] + tau_rel * coarse_slope[off + m];
                        }
                    }
                    let amp_s = eval_pulse_amp(t_stage, p_amp, p_fc, p_t0, p_tau);
                    let fine_rhs: Vec<(usize, Vec<f64>)> = fine_ids
                        .par_iter()
                        .map(|&k| {
                            let mut loc = vec![0.0f64; stride];
                            eval_elem_rhs(k, mesh, state, j_src_xyz, amp_s, &mut loc);
                            (k, loc)
                        })
                        .collect();
                    let a_s = RK4A[s];
                    let b_s = RK4B[s];
                    for (k, loc) in fine_rhs {
                        let off = k * stride;
                        for m in 0..stride {
                            let r_new = a_s * res[off + m] + dt_f * loc[m];
                            res[off + m] = r_new;
                            state[off + m] += b_s * r_new;
                        }
                        rhs_evals[k] += 1;
                    }
                }
                t_sub += dt_f;

                // Record probe / energy at intermediate substep if needed
                if sub == 0 && sub_count == 2 {
                    for &k in &coarse_ids {
                        let off = k * stride;
                        for m in 0..stride {
                            state[off + m] = coarse_base[off + m] + dt_f * coarse_slope[off + m];
                        }
                    }
                    if n_probes > 0 {
                        let row = step * n_probes;
                        for p in 0..probe_indices.len() {
                            let g = probe_groups[p] as usize;
                            let idx = probe_indices[p] as usize;
                            probe_hist[row + g] += probe_weights[p] * state[idx];
                        }
                    }
                    if let (Some(vols), Some(mh)) = (elem_vols, m_hat) {
                        energy_hist.push(compute_discrete_energy(mesh, state, vols, mh));
                    }
                }
            }

            // 3. Complete remaining 4 LSERK4 stages for coarse elements across `macro_dt`
            // Use fine elements' updated state at macro end interpolated smoothly with fine start
            for &k in &fine_ids {
                let off = k * stride;
                // Copy fine end state into state_work for coarse-side evaluation
                state_work[off..off + stride].copy_from_slice(&state[off..off + stride]);
            }
            for s in 1..5 {
                let t_stage = t + RK4C[s] * macro_dt;
                let frac = RK4C[s];
                // Interpolate fine neighbor states between macro start (`coarse_base`) and end (`state`)
                for &k in &fine_ids {
                    let off = k * stride;
                    for m in 0..stride {
                        state_work[off + m] =
                            (1.0 - frac) * coarse_base[off + m] + frac * state[off + m];
                    }
                }
                let amp_s = eval_pulse_amp(t_stage, p_amp, p_fc, p_t0, p_tau);
                let coarse_rhs_s: Vec<(usize, Vec<f64>)> = coarse_ids
                    .par_iter()
                    .map(|&k| {
                        let mut loc = vec![0.0f64; stride];
                        eval_elem_rhs(k, mesh, &state_work, j_src_xyz, amp_s, &mut loc);
                        (k, loc)
                    })
                    .collect();
                let a_s = RK4A[s];
                let b_s = RK4B[s];
                for (k, loc) in coarse_rhs_s {
                    let off = k * stride;
                    for m in 0..stride {
                        let r_new = a_s * res_coarse[off + m] + macro_dt * loc[m];
                        res_coarse[off + m] = r_new;
                        state_work[off + m] += b_s * r_new;
                    }
                    rhs_evals[k] += 1;
                }
            }
            // Write final coarse states back to `state`
            for &k in &coarse_ids {
                let off = k * stride;
                state[off..off + stride].copy_from_slice(&state_work[off..off + stride]);
            }

            let end_step = step + sub_count - 1;
            if n_probes > 0 {
                let row = end_step * n_probes;
                for p in 0..probe_indices.len() {
                    let g = probe_groups[p] as usize;
                    let idx = probe_indices[p] as usize;
                    probe_hist[row + g] += probe_weights[p] * state[idx];
                }
            }
            if let (Some(vols), Some(mh)) = (elem_vols, m_hat) {
                energy_hist.push(compute_discrete_energy(mesh, state, vols, mh));
            }
            t += macro_dt;
            step += sub_count;
        }
    }

    (probe_hist, energy_hist, rhs_evals)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    dr, ds, dt_mat, lift, fmask, geom, fscale, normals,
    nbr_elem, nbr_node, bc_type, eps_r, mu_r, sigma_e,
    sigma_pml_z, alpha_pml_z, state, j_src_xyz=None, j_amp=0.0
))]
pub fn dgtd_eval_rhs_rs<'py>(
    py: Python<'py>,
    dr: PyReadonlyArray2<'py, f64>,
    ds: PyReadonlyArray2<'py, f64>,
    dt_mat: PyReadonlyArray2<'py, f64>,
    lift: PyReadonlyArray2<'py, f64>,
    fmask: PyReadonlyArray1<'py, i64>,
    geom: PyReadonlyArray2<'py, f64>,
    fscale: PyReadonlyArray2<'py, f64>,
    normals: PyReadonlyArray2<'py, f64>,
    nbr_elem: PyReadonlyArray2<'py, i64>,
    nbr_node: PyReadonlyArray2<'py, i64>,
    bc_type: PyReadonlyArray2<'py, i64>,
    eps_r: PyReadonlyArray1<'py, f64>,
    mu_r: PyReadonlyArray1<'py, f64>,
    sigma_e: PyReadonlyArray1<'py, f64>,
    sigma_pml_z: PyReadonlyArray1<'py, f64>,
    alpha_pml_z: PyReadonlyArray1<'py, f64>,
    state: PyReadonlyArray1<'py, f64>,
    j_src_xyz: Option<PyReadonlyArray1<'py, f64>>,
    j_amp: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_p = dr.shape()[0];
    let n_fp = fmask.shape()[0] / 4;
    let n_elem = geom.shape()[0];
    if state.shape()[0] != 8 * n_elem * n_p {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "state length must equal 8 * n_elem * n_p",
        ));
    }
    let mesh = DgtdMeshData {
        n_elem,
        n_p,
        n_fp,
        dr: dr.as_slice()?,
        ds: ds.as_slice()?,
        dt_mat: dt_mat.as_slice()?,
        lift: lift.as_slice()?,
        fmask: fmask.as_slice()?,
        geom: geom.as_slice()?,
        fscale: fscale.as_slice()?,
        normals: normals.as_slice()?,
        nbr_elem: nbr_elem.as_slice()?,
        nbr_node: nbr_node.as_slice()?,
        bc_type: bc_type.as_slice()?,
        eps_r: eps_r.as_slice()?,
        mu_r: mu_r.as_slice()?,
        sigma_e: sigma_e.as_slice()?,
        sigma_pml_z: sigma_pml_z.as_slice()?,
        alpha_pml_z: alpha_pml_z.as_slice()?,
    };
    let st_slice = state.as_slice()?;
    let j_slice = match &j_src_xyz {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    let mut rhs_out = vec![0.0f64; st_slice.len()];
    py.allow_threads(|| {
        dgtd_eval_rhs_all(&mesh, st_slice, j_slice, j_amp, &mut rhs_out);
    });
    Ok(PyArray1::from_vec(py, rhs_out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    dr, ds, dt_mat, lift, fmask, geom, fscale, normals,
    nbr_elem, nbr_node, bc_type, eps_r, mu_r, sigma_e,
    sigma_pml_z, alpha_pml_z, state_init, dt_base, n_steps,
    lts_levels, j_src_xyz=None, pulse_amp=0.0, pulse_fc=0.0,
    pulse_t0=0.0, pulse_tau=1.0, probe_indices=None,
    probe_weights=None, probe_groups=None, n_probes=0,
    elem_vols=None, m_hat=None
))]
pub fn dgtd_run_lts_rs<'py>(
    py: Python<'py>,
    dr: PyReadonlyArray2<'py, f64>,
    ds: PyReadonlyArray2<'py, f64>,
    dt_mat: PyReadonlyArray2<'py, f64>,
    lift: PyReadonlyArray2<'py, f64>,
    fmask: PyReadonlyArray1<'py, i64>,
    geom: PyReadonlyArray2<'py, f64>,
    fscale: PyReadonlyArray2<'py, f64>,
    normals: PyReadonlyArray2<'py, f64>,
    nbr_elem: PyReadonlyArray2<'py, i64>,
    nbr_node: PyReadonlyArray2<'py, i64>,
    bc_type: PyReadonlyArray2<'py, i64>,
    eps_r: PyReadonlyArray1<'py, f64>,
    mu_r: PyReadonlyArray1<'py, f64>,
    sigma_e: PyReadonlyArray1<'py, f64>,
    sigma_pml_z: PyReadonlyArray1<'py, f64>,
    alpha_pml_z: PyReadonlyArray1<'py, f64>,
    state_init: PyReadonlyArray1<'py, f64>,
    dt_base: f64,
    n_steps: usize,
    lts_levels: PyReadonlyArray1<'py, i32>,
    j_src_xyz: Option<PyReadonlyArray1<'py, f64>>,
    pulse_amp: f64,
    pulse_fc: f64,
    pulse_t0: f64,
    pulse_tau: f64,
    probe_indices: Option<PyReadonlyArray1<'py, i64>>,
    probe_weights: Option<PyReadonlyArray1<'py, f64>>,
    probe_groups: Option<PyReadonlyArray1<'py, i64>>,
    n_probes: usize,
    elem_vols: Option<PyReadonlyArray1<'py, f64>>,
    m_hat: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let n_p = dr.shape()[0];
    let n_fp = fmask.shape()[0] / 4;
    let n_elem = geom.shape()[0];
    let mesh = DgtdMeshData {
        n_elem,
        n_p,
        n_fp,
        dr: dr.as_slice()?,
        ds: ds.as_slice()?,
        dt_mat: dt_mat.as_slice()?,
        lift: lift.as_slice()?,
        fmask: fmask.as_slice()?,
        geom: geom.as_slice()?,
        fscale: fscale.as_slice()?,
        normals: normals.as_slice()?,
        nbr_elem: nbr_elem.as_slice()?,
        nbr_node: nbr_node.as_slice()?,
        bc_type: bc_type.as_slice()?,
        eps_r: eps_r.as_slice()?,
        mu_r: mu_r.as_slice()?,
        sigma_e: sigma_e.as_slice()?,
        sigma_pml_z: sigma_pml_z.as_slice()?,
        alpha_pml_z: alpha_pml_z.as_slice()?,
    };
    let mut state = state_init.as_slice()?.to_vec();
    let lts_slice = lts_levels.as_slice()?;
    let j_slice = match &j_src_xyz {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let p_idx = match &probe_indices {
        Some(a) => a.as_slice()?,
        None => &[],
    };
    let p_wt = match &probe_weights {
        Some(a) => a.as_slice()?,
        None => &[],
    };
    let p_grp = match &probe_groups {
        Some(a) => a.as_slice()?,
        None => &[],
    };
    let vols_s = match &elem_vols {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let mhat_s = match &m_hat {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };

    let (probe_hist, energy_hist, rhs_evals) = py.allow_threads(|| {
        run_dgtd_march_core(
            &mesh,
            &mut state,
            dt_base,
            n_steps,
            lts_slice,
            j_slice,
            [pulse_amp, pulse_fc, pulse_t0, pulse_tau],
            p_idx,
            p_wt,
            p_grp,
            n_probes,
            vols_s,
            mhat_s,
        )
    });

    let d = PyDict::new(py);
    d.set_item("state_final", PyArray1::from_vec(py, state))?;
    if n_probes > 0 {
        let rows: Vec<Vec<f64>> = (0..n_steps)
            .map(|r| probe_hist[r * n_probes..(r + 1) * n_probes].to_vec())
            .collect();
        d.set_item("probe_history", PyArray2::from_vec2(py, &rows)?)?;
    } else {
        d.set_item("probe_history", PyArray1::from_vec(py, Vec::<f64>::new()))?;
    }
    d.set_item("energy_history", PyArray1::from_vec(py, energy_hist))?;
    d.set_item("rhs_evals", PyArray1::from_vec(py, rhs_evals))?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dgtd_single_tet_pec_energy_non_increasing() {
        // Unit reference tetrahedron (p=1, Np=4, Nfp=3) with PEC boundaries
        let dr = vec![
            -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0,
        ];
        let ds = vec![
            -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0,
        ];
        let dt_m = vec![
            -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0,
        ];
        // Unit-volume M_hat = (1/20)*(I + 1*1^T) => M_hat^{-1} = 20*I - 4*1*1^T
        let m_hat = vec![
            0.10, 0.05, 0.05, 0.05, 0.05, 0.10, 0.05, 0.05, 0.05, 0.05, 0.10, 0.05, 0.05, 0.05,
            0.05, 0.10,
        ];
        let m_inv = [
            [16.0, -4.0, -4.0, -4.0],
            [-4.0, 16.0, -4.0, -4.0],
            [-4.0, -4.0, 16.0, -4.0],
            [-4.0, -4.0, -4.0, 16.0],
        ];
        let faces: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let mut fmask = Vec::with_capacity(12);
        let mut lift = vec![0.0f64; 4 * 12];
        let mf = [[2.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0]; 3];
        let mut mf_sym = mf;
        mf_sym[1] = [1.0 / 12.0, 2.0 / 12.0, 1.0 / 12.0];
        mf_sym[2] = [1.0 / 12.0, 1.0 / 12.0, 2.0 / 12.0];
        for (f, fv) in faces.iter().enumerate() {
            for &v in fv {
                fmask.push(v as i64);
            }
            for i in 0..4 {
                for b in 0..3 {
                    let mut acc = 0.0;
                    for a in 0..3 {
                        acc += m_inv[i][fv[a]] * mf_sym[a][b];
                    }
                    lift[i * 12 + f * 3 + b] = acc;
                }
            }
        }
        // Unit tet scaled by L = 0.01 m
        let l_scale = 0.01;
        let inv_l = 1.0 / l_scale;
        let geom = vec![inv_l, 0.0, 0.0, 0.0, inv_l, 0.0, 0.0, 0.0, inv_l];
        let vol = l_scale * l_scale * l_scale / 6.0;
        let a_xy = 0.5 * l_scale * l_scale;
        let a_sl = 0.5 * 3.0f64.sqrt() * l_scale * l_scale;
        let fscale = vec![a_xy / vol, a_xy / vol, a_sl / vol, a_xy / vol];
        let s3 = 1.0 / 3.0f64.sqrt();
        let normals = vec![0.0, 0.0, -1.0, 0.0, -1.0, 0.0, s3, s3, s3, -1.0, 0.0, 0.0];
        let nbr_elem = vec![-1, -1, -1, -1];
        let nbr_node = vec![0; 12];
        let bc_type = vec![1, 1, 1, 1]; // all PEC
        let eps_r = vec![1.0];
        let mu_r = vec![1.0];
        let sigma_e = vec![0.0];
        let sigma_pml_z = vec![0.0];
        let alpha_pml_z = vec![0.0];
        let mesh = DgtdMeshData {
            n_elem: 1,
            n_p: 4,
            n_fp: 3,
            dr: &dr,
            ds: &ds,
            dt_mat: &dt_m,
            lift: &lift,
            fmask: &fmask,
            geom: &geom,
            fscale: &fscale,
            normals: &normals,
            nbr_elem: &nbr_elem,
            nbr_node: &nbr_node,
            bc_type: &bc_type,
            eps_r: &eps_r,
            mu_r: &mu_r,
            sigma_e: &sigma_e,
            sigma_pml_z: &sigma_pml_z,
            alpha_pml_z: &alpha_pml_z,
        };
        let mut state = vec![0.0f64; 32];
        // Non-zero initial E_y field
        state[4] = 1.0;
        state[5] = 0.5;
        state[6] = -0.3;
        state[7] = 0.2;
        let c0 = 1.0 / (EPS_0 * MU_0).sqrt();
        let dt_step = 0.1 * (l_scale / (c0 * 3.0));
        let vols = vec![vol];
        let (_, energy, evals) = run_dgtd_march_core(
            &mesh,
            &mut state,
            dt_step,
            250,
            &[0],
            None,
            [0.0; 4],
            &[],
            &[],
            &[],
            0,
            Some(&vols),
            Some(&m_hat),
        );
        assert_eq!(evals[0], 1250);
        let e0 = energy[0];
        assert!(e0 > 0.0);
        for &en in &energy {
            assert!(en <= e0 + 1.0e-12 * e0, "Energy grew: {en} > {e0}");
        }
    }
}
