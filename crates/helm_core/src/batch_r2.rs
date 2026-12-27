//! GIL-free batched `O(r^2)` Roussopoulos Dual-Absolute evaluator via Rust `faer` + `rayon`.
//!
//! Computes ALL `M` frequencies in parallel across CPU cores using cancellation-free orthonormal
//! Householder/CGS2 QR coordinates (`b_hat - sum_q c_q R_q y`). Strictly obeys Iron Rule 1:
//! all reaction products and adjoint solves are non-conjugate (`A_r^T`, never `A_r^H`).

use faer::linalg::solvers::SolveCore;
use faer::{c64, Conj, Mat};
use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
#[pyo3(signature = (coeffs_re, coeffs_im, aq_red_re, aq_red_im, r_fwd_re, r_fwd_im, wtb_re, wtb_im, b_hat_re, b_hat_im, b_perp_sq, b_norms, is_sym_full_ports, vtc_re=None, vtc_im=None, r_adj_re=None, r_adj_im=None, c_hat_re=None, c_hat_im=None, c_perp_sq=None, c_norms=None))]
pub fn batch_roussopoulos_r2_qr_complex128<'py>(
    py: Python<'py>,
    coeffs_re: PyReadonlyArray2<'py, f64>,
    coeffs_im: PyReadonlyArray2<'py, f64>,
    aq_red_re: PyReadonlyArray3<'py, f64>,
    aq_red_im: PyReadonlyArray3<'py, f64>,
    r_fwd_re: PyReadonlyArray3<'py, f64>,
    r_fwd_im: PyReadonlyArray3<'py, f64>,
    wtb_re: PyReadonlyArray2<'py, f64>,
    wtb_im: PyReadonlyArray2<'py, f64>,
    b_hat_re: PyReadonlyArray2<'py, f64>,
    b_hat_im: PyReadonlyArray2<'py, f64>,
    b_perp_sq: PyReadonlyArray1<'py, f64>,
    b_norms: PyReadonlyArray1<'py, f64>,
    is_sym_full_ports: bool,
    vtc_re: Option<PyReadonlyArray2<'py, f64>>,
    vtc_im: Option<PyReadonlyArray2<'py, f64>>,
    r_adj_re: Option<PyReadonlyArray3<'py, f64>>,
    r_adj_im: Option<PyReadonlyArray3<'py, f64>>,
    c_hat_re: Option<PyReadonlyArray2<'py, f64>>,
    c_hat_im: Option<PyReadonlyArray2<'py, f64>>,
    c_perp_sq: Option<PyReadonlyArray1<'py, f64>>,
    c_norms: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let cr_v = coeffs_re.as_array();
    let ci_v = coeffs_im.as_array();
    let m_freqs = cr_v.nrows();
    let n_q = cr_v.ncols();

    let aqr = aq_red_re.as_array();
    let aqi = aq_red_im.as_array();
    let r_dim = aqr.shape()[1];

    let rfr = r_fwd_re.as_array();
    let rfi = r_fwd_im.as_array();
    let s_fwd = rfr.shape()[1];

    let wtbr = wtb_re.as_array();
    let wtbi = wtb_im.as_array();
    let n_exc = wtbr.ncols();

    let bhr = b_hat_re.as_array();
    let bhi = b_hat_im.as_array();
    let bpsq = b_perp_sq.as_slice()?;
    let bnrm = b_norms.as_slice()?;

    // Blind-spot P0: Validate ALL input array shapes before flat indexing!
    if ci_v.shape() != [m_freqs, n_q]
        || aqr.shape() != [n_q, r_dim, r_dim]
        || aqi.shape() != [n_q, r_dim, r_dim]
        || rfr.shape() != [n_q, s_fwd, r_dim]
        || rfi.shape() != [n_q, s_fwd, r_dim]
        || wtbr.shape() != [r_dim, n_exc]
        || wtbi.shape() != [r_dim, n_exc]
        || bhr.shape() != [s_fwd, n_exc]
        || bhi.shape() != [s_fwd, n_exc]
        || bpsq.len() != n_exc
        || bnrm.len() != n_exc
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input shape mismatch in batch_roussopoulos_r2_qr_complex128",
        ));
    }

    let cr_flat: Vec<f64> = cr_v.iter().copied().collect();
    let ci_flat: Vec<f64> = ci_v.iter().copied().collect();
    let aqr_flat: Vec<f64> = aqr.iter().copied().collect();
    let aqi_flat: Vec<f64> = aqi.iter().copied().collect();
    let rfr_flat: Vec<f64> = rfr.iter().copied().collect();
    let rfi_flat: Vec<f64> = rfi.iter().copied().collect();
    let wtbr_flat: Vec<f64> = wtbr.iter().copied().collect();
    let wtbi_flat: Vec<f64> = wtbi.iter().copied().collect();
    let bhr_flat: Vec<f64> = bhr.iter().copied().collect();
    let bhi_flat: Vec<f64> = bhi.iter().copied().collect();

    let (n_obs, s_adj, vtcr_f, vtci_f, rar_f, rai_f, chr_f, chi_f, cpsq_f, cnrm_f) =
        if is_sym_full_ports {
            (
                n_exc,
                s_fwd,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let v_r = vtc_re.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing vtc_re"))?;
            let v_i = vtc_im.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing vtc_im"))?;
            let ra_r = r_adj_re.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing r_adj_re"))?;
            let ra_i = r_adj_im.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing r_adj_im"))?;
            let ch_r = c_hat_re.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing c_hat_re"))?;
            let ch_i = c_hat_im.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing c_hat_im"))?;
            let cp = c_perp_sq.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing c_perp_sq"))?;
            let cn = c_norms.ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing c_norms"))?;
            let vr_a = v_r.as_array();
            let vi_a = v_i.as_array();
            let rar_a = ra_r.as_array();
            let rai_a = ra_i.as_array();
            let chr_a = ch_r.as_array();
            let chi_a = ch_i.as_array();
            let cp_s = cp.as_slice()?;
            let cn_s = cn.as_slice()?;
            let n_o = vr_a.ncols();
            let s_a = rar_a.shape()[1];
            if vr_a.shape() != [r_dim, n_o]
                || vi_a.shape() != [r_dim, n_o]
                || rar_a.shape() != [n_q, s_a, r_dim]
                || rai_a.shape() != [n_q, s_a, r_dim]
                || chr_a.shape() != [s_a, n_o]
                || chi_a.shape() != [s_a, n_o]
                || cp_s.len() != n_o
                || cn_s.len() != n_o
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Adjoint input shape mismatch in batch_roussopoulos_r2_qr_complex128",
                ));
            }
            (
                n_o,
                s_a,
                vr_a.iter().copied().collect::<Vec<_>>(),
                vi_a.iter().copied().collect::<Vec<_>>(),
                rar_a.iter().copied().collect::<Vec<_>>(),
                rai_a.iter().copied().collect::<Vec<_>>(),
                chr_a.iter().copied().collect::<Vec<_>>(),
                chi_a.iter().copied().collect::<Vec<_>>(),
                cp_s.to_vec(),
                cn_s.to_vec(),
            )
        };

    let s_stride = n_obs * n_exc;
    let out: Vec<(Vec<f64>, Vec<f64>, f64, f64, bool, f64)> = py.allow_threads(|| {
        (0..m_freqs)
            .into_par_iter()
            .map_init(
                || {
                    (
                        Mat::<c64>::zeros(r_dim, r_dim),
                        Mat::<c64>::zeros(r_dim, n_exc),
                        Mat::<c64>::zeros(r_dim, n_exc),
                        Mat::<c64>::zeros(r_dim, n_obs.max(1)),
                    )
                },
                |(a_mat, y_mat, res_r, z_mat), m| {
                    // Reuse worker-local scratch Mat buffers across all frequencies
                    for i in 0..r_dim {
                        for j in 0..r_dim {
                            a_mat[(i, j)] = c64::new(0.0, 0.0);
                        }
                    }
                    for q in 0..n_q {
                        let c_re = cr_flat[m * n_q + q];
                        let c_im = ci_flat[m * n_q + q];
                        let q_off = q * r_dim * r_dim;
                        for i in 0..r_dim {
                            for j in 0..r_dim {
                                let idx = q_off + i * r_dim + j;
                                let ar = aqr_flat[idx];
                                let ai = aqi_flat[idx];
                                let cur = a_mat[(i, j)];
                                a_mat[(i, j)] = c64::new(
                                    cur.re + c_re * ar - c_im * ai,
                                    cur.im + c_re * ai + c_im * ar,
                                );
                            }
                        }
                    }

                    let lu = a_mat.as_ref().partial_piv_lu();
                    for i in 0..r_dim {
                        for p in 0..n_exc {
                            let idx = i * n_exc + p;
                            y_mat[(i, p)] = c64::new(wtbr_flat[idx], wtbi_flat[idx]);
                        }
                    }
                    lu.solve_in_place_with_conj(Conj::No, y_mat.as_mut());

                    let mut valid = true;
                    for i in 0..r_dim {
                        for p in 0..n_exc {
                            let v = y_mat[(i, p)];
                            if !v.re.is_finite() || !v.im.is_finite() {
                                valid = false;
                            }
                        }
                    }
                    if !valid {
                        return (
                            vec![0.0; s_stride],
                            vec![0.0; s_stride],
                            f64::INFINITY,
                            f64::INFINITY,
                            false,
                            f64::INFINITY,
                        );
                    }

                    // Reduced residual res_r = WTB - A_r y
                    for i in 0..r_dim {
                        for p in 0..n_exc {
                            let mut ar_y_re = 0.0f64;
                            let mut ar_y_im = 0.0f64;
                            for j in 0..r_dim {
                                let a = a_mat[(i, j)];
                                let y = y_mat[(j, p)];
                                ar_y_re += a.re * y.re - a.im * y.im;
                                ar_y_im += a.re * y.im + a.im * y.re;
                            }
                            let idx = i * n_exc + p;
                            res_r[(i, p)] =
                                c64::new(wtbr_flat[idx] - ar_y_re, wtbi_flat[idx] - ar_y_im);
                        }
                    }

                    // Cancellation-free forward residual norm in orthonormal QR coordinates
                    // Blind-spot P0: Fail-closed on NaN/Inf (NEVER let NaN.max(0.0) become 0.0!)
                    let mut r_fwd_norms = vec![0.0f64; n_exc];
                    let mut rel_fwd = 0.0f64;
                    for p in 0..n_exc {
                        if !bpsq[p].is_finite() || !bnrm[p].is_finite() {
                            return (
                                vec![0.0; s_stride],
                                vec![0.0; s_stride],
                                f64::INFINITY,
                                f64::INFINITY,
                                false,
                                f64::INFINITY,
                            );
                        }
                        let mut sum_sq = bpsq[p].max(0.0);
                        for s in 0..s_fwd {
                            let b_idx = s * n_exc + p;
                            let mut uy_re = 0.0f64;
                            let mut uy_im = 0.0f64;
                            for q in 0..n_q {
                                let c_re = cr_flat[m * n_q + q];
                                let c_im = ci_flat[m * n_q + q];
                                let r_off = (q * s_fwd + s) * r_dim;
                                let mut ry_re = 0.0f64;
                                let mut ry_im = 0.0f64;
                                for k in 0..r_dim {
                                    let rr = rfr_flat[r_off + k];
                                    let ri = rfi_flat[r_off + k];
                                    let y = y_mat[(k, p)];
                                    ry_re += rr * y.re - ri * y.im;
                                    ry_im += rr * y.im + ri * y.re;
                                }
                                uy_re += c_re * ry_re - c_im * ry_im;
                                uy_im += c_re * ry_im + c_im * ry_re;
                            }
                            let dr = bhr_flat[b_idx] - uy_re;
                            let di = bhi_flat[b_idx] - uy_im;
                            sum_sq += dr * dr + di * di;
                        }
                        let rn = sum_sq.sqrt();
                        let rel = rn / bnrm[p].max(1e-30);
                        if !rn.is_finite() || !rel.is_finite() {
                            return (
                                vec![0.0; s_stride],
                                vec![0.0; s_stride],
                                f64::INFINITY,
                                f64::INFINITY,
                                false,
                                f64::INFINITY,
                            );
                        }
                        r_fwd_norms[p] = rn;
                        if rel > rel_fwd {
                            rel_fwd = rel;
                        }
                    }

                    // Estimate ||A_r^{-1}||_2 via 3-step power iteration on (A_r^{-1})^H A_r^{-1}
                    // using the existing LU factor (Hermitian 2-norm bound, zero extra sparse ops).
                    let mut p_vec = Mat::<c64>::zeros(r_dim, 1);
                    let inv_sqrt_r = 1.0 / (r_dim.max(1) as f64).sqrt();
                    for i in 0..r_dim {
                        p_vec[(i, 0)] = c64::new(inv_sqrt_r, 0.0);
                    }
                    let mut inv_norm_est = 0.0f64;
                    for _ in 0..3 {
                        lu.solve_in_place_with_conj(Conj::No, p_vec.as_mut());
                        let mut n2_sq = 0.0f64;
                        for i in 0..r_dim {
                            let v = p_vec[(i, 0)];
                            n2_sq += v.re * v.re + v.im * v.im;
                        }
                        let n2 = n2_sq.sqrt();
                        if !n2.is_finite() || n2 <= 1e-30 {
                            break;
                        }
                        inv_norm_est = n2;
                        let inv_n2 = 1.0 / n2;
                        for i in 0..r_dim {
                            let v = p_vec[(i, 0)];
                            p_vec[(i, 0)] = c64::new(v.re * inv_n2, v.im * inv_n2);
                        }
                        lu.solve_transpose_in_place_with_conj(Conj::Yes, p_vec.as_mut());
                        let mut m2_sq = 0.0f64;
                        for i in 0..r_dim {
                            let v = p_vec[(i, 0)];
                            m2_sq += v.re * v.re + v.im * v.im;
                        }
                        let m2 = m2_sq.sqrt();
                        if !m2.is_finite() || m2 <= 1e-30 {
                            break;
                        }
                        let inv_m2 = 1.0 / m2;
                        for i in 0..r_dim {
                            let v = p_vec[(i, 0)];
                            p_vec[(i, 0)] = c64::new(v.re * inv_m2, v.im * inv_m2);
                        }
                    }
                    // Also include secant lower bound max_p ||y_p||_2 / max(||W^T b_p||_2, 1e-30)
                    for p in 0..n_exc {
                        let mut yn_sq = 0.0f64;
                        let mut bn_sq = 0.0f64;
                        for i in 0..r_dim {
                            let yv = y_mat[(i, p)];
                            yn_sq += yv.re * yv.re + yv.im * yv.im;
                            let idx = i * n_exc + p;
                            let wr = wtbr_flat[idx];
                            let wi = wtbi_flat[idx];
                            bn_sq += wr * wr + wi * wi;
                        }
                        let ratio = yn_sq.sqrt() / bn_sq.sqrt().max(1e-30);
                        if ratio.is_finite() && ratio > inv_norm_est {
                            inv_norm_est = ratio;
                        }
                    }

                    // Guard reduced ||A_r^{-1}||_2 estimator: fail closed if degenerate while residual > 0
                    if !inv_norm_est.is_finite() || (inv_norm_est <= 0.0 && rel_fwd > 0.0) {
                        return (
                            vec![0.0; s_stride],
                            vec![0.0; s_stride],
                            f64::INFINITY,
                            f64::INFINITY,
                            false,
                            f64::INFINITY,
                        );
                    }

                    let mut sr_out = vec![0.0f64; s_stride];
                    let mut si_out = vec![0.0f64; s_stride];
                    let mut var_abs = 0.0f64;

                    if is_sym_full_ports {
                        for j in 0..n_exc {
                            for p in 0..n_exc {
                                let mut sd_re = 0.0f64;
                                let mut sd_im = 0.0f64;
                                let mut vc_re = 0.0f64;
                                let mut vc_im = 0.0f64;
                                for k in 0..r_dim {
                                    let y_p = y_mat[(k, p)];
                                    let y_j = y_mat[(k, j)];
                                    let rr = res_r[(k, p)];
                                    let wi = k * n_exc + j;
                                    let wr = wtbr_flat[wi];
                                    let wim = wtbi_flat[wi];
                                    sd_re += wr * y_p.re - wim * y_p.im;
                                    sd_im += wr * y_p.im + wim * y_p.re;
                                    vc_re += y_j.re * rr.re - y_j.im * rr.im;
                                    vc_im += y_j.re * rr.im + y_j.im * rr.re;
                                }
                                let idx = j * n_exc + p;
                                sr_out[idx] = sd_re + vc_re;
                                si_out[idx] = sd_im + vc_im;
                                let vm = (vc_re * vc_re + vc_im * vc_im).sqrt();
                                // Non-vanishing Petrov-Galerkin dual-residual bound:
                                // |e_S(j,p)| <= ||r_adj_j||_2 * ||r_fwd_p||_2 * ||A_r^{-1}||_2
                                let dual_b = r_fwd_norms[j] * r_fwd_norms[p] * inv_norm_est;
                                if !vm.is_finite() || !dual_b.is_finite() {
                                    return (
                                        vec![0.0; s_stride],
                                        vec![0.0; s_stride],
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        false,
                                        f64::INFINITY,
                                    );
                                }
                                let eff_v = vm.max(dual_b);
                                if eff_v > var_abs {
                                    var_abs = eff_v;
                                }
                            }
                        }
                        (sr_out, si_out, rel_fwd, var_abs, true, inv_norm_est)
                    } else {
                        for i in 0..r_dim {
                            for j in 0..n_obs {
                                let idx = i * n_obs + j;
                                z_mat[(i, j)] = c64::new(vtcr_f[idx], vtci_f[idx]);
                            }
                        }
                        lu.solve_transpose_in_place_with_conj(Conj::No, z_mat.as_mut());
                        for i in 0..r_dim {
                            for j in 0..n_obs {
                                let v = z_mat[(i, j)];
                                if !v.re.is_finite() || !v.im.is_finite() {
                                    return (
                                        vec![0.0; s_stride],
                                        vec![0.0; s_stride],
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        false,
                                        f64::INFINITY,
                                    );
                                }
                            }
                        }
                        let mut r_adj_norms = vec![0.0f64; n_obs];
                        let mut rel_adj = 0.0f64;
                        for j in 0..n_obs {
                            if !cpsq_f[j].is_finite() || !cnrm_f[j].is_finite() {
                                return (
                                    vec![0.0; s_stride],
                                    vec![0.0; s_stride],
                                    f64::INFINITY,
                                    f64::INFINITY,
                                    false,
                                    f64::INFINITY,
                                );
                            }
                            let mut sum_sq = cpsq_f[j].max(0.0);
                            for s in 0..s_adj {
                                let c_idx = s * n_obs + j;
                                let mut uy_re = 0.0f64;
                                let mut uy_im = 0.0f64;
                                for q in 0..n_q {
                                    let c_re = cr_flat[m * n_q + q];
                                    let c_im = ci_flat[m * n_q + q];
                                    let r_off = (q * s_adj + s) * r_dim;
                                    let mut rz_re = 0.0f64;
                                    let mut rz_im = 0.0f64;
                                    for k in 0..r_dim {
                                        let rr = rar_f[r_off + k];
                                        let ri = rai_f[r_off + k];
                                        let z = z_mat[(k, j)];
                                        rz_re += rr * z.re - ri * z.im;
                                        rz_im += rr * z.im + ri * z.re;
                                    }
                                    uy_re += c_re * rz_re - c_im * rz_im;
                                    uy_im += c_re * rz_im + c_im * rz_re;
                                }
                                let dr = chr_f[c_idx] - uy_re;
                                let di = chi_f[c_idx] - uy_im;
                                sum_sq += dr * dr + di * di;
                            }
                            let rn = sum_sq.sqrt();
                            let rel = rn / cnrm_f[j].max(1e-30);
                            if !rn.is_finite() || !rel.is_finite() {
                                return (
                                    vec![0.0; s_stride],
                                    vec![0.0; s_stride],
                                    f64::INFINITY,
                                    f64::INFINITY,
                                    false,
                                    f64::INFINITY,
                                );
                            }
                            r_adj_norms[j] = rn;
                            if rel > rel_adj {
                                rel_adj = rel;
                            }
                        }
                        for j in 0..n_obs {
                            for p in 0..n_exc {
                                let mut sd_re = 0.0f64;
                                let mut sd_im = 0.0f64;
                                let mut vc_re = 0.0f64;
                                let mut vc_im = 0.0f64;
                                for k in 0..r_dim {
                                    let y_p = y_mat[(k, p)];
                                    let z_j = z_mat[(k, j)];
                                    let rr = res_r[(k, p)];
                                    let vi = k * n_obs + j;
                                    let vr = vtcr_f[vi];
                                    let vim = vtci_f[vi];
                                    sd_re += vr * y_p.re - vim * y_p.im;
                                    sd_im += vr * y_p.im + vim * y_p.re;
                                    vc_re += z_j.re * rr.re - z_j.im * rr.im;
                                    vc_im += z_j.re * rr.im + z_j.im * rr.re;
                                }
                                let idx = j * n_exc + p;
                                sr_out[idx] = sd_re + vc_re;
                                si_out[idx] = sd_im + vc_im;
                                let vm = (vc_re * vc_re + vc_im * vc_im).sqrt();
                                let dual_b = r_adj_norms[j] * r_fwd_norms[p] * inv_norm_est;
                                if !vm.is_finite() || !dual_b.is_finite() {
                                    return (
                                        vec![0.0; s_stride],
                                        vec![0.0; s_stride],
                                        f64::INFINITY,
                                        f64::INFINITY,
                                        false,
                                        f64::INFINITY,
                                    );
                                }
                                let eff_v = vm.max(dual_b);
                                if eff_v > var_abs {
                                    var_abs = eff_v;
                                }
                            }
                        }
                        (sr_out, si_out, rel_fwd.max(rel_adj), var_abs, true, inv_norm_est)
                    }
                },
            )
            .collect()
    });

    let mut s_re_all = Vec::with_capacity(m_freqs * s_stride);
    let mut s_im_all = Vec::with_capacity(m_freqs * s_stride);
    let mut rel_all = Vec::with_capacity(m_freqs);
    let mut var_all = Vec::with_capacity(m_freqs);
    let mut val_all = Vec::with_capacity(m_freqs);
    let mut inv_all = Vec::with_capacity(m_freqs);
    for (sr, si, rl, va, ok, iv) in out {
        s_re_all.extend(sr);
        s_im_all.extend(si);
        rel_all.push(rl);
        var_all.push(va);
        val_all.push(ok);
        inv_all.push(iv);
    }

    Ok((
        PyArray1::from_vec(py, s_re_all).reshape([m_freqs, n_obs, n_exc])?,
        PyArray1::from_vec(py, s_im_all).reshape([m_freqs, n_obs, n_exc])?,
        PyArray1::from_vec(py, rel_all),
        PyArray1::from_vec(py, var_all),
        PyArray1::from_vec(py, val_all),
        PyArray1::from_vec(py, inv_all),
    ))
}
