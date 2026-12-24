//! Clean-room `rayon`-parallel 3D `H(curl)` a posteriori error estimator & wavelength guardrail.
//!
//! Computes per-tetrahedron:
//! - `h_max`: maximum edge length [m];
//! - `h_over_lambda`: local mesh-size-to-wavelength ratio `h_max * k0 * sqrt(max(|eps|, 1)) / (2*pi)`;
//! - `eta_tet`: inter-element interior-face jump indicator combining tangential magnetic-field
//!   jump `[n x (inv_mu * curl E)]` and normal electric-flux jump `[n . (eps * E)]` weighted by
//!   face diameter;
//! - `centroids`: `(n_tets, 3)` element centroids for neutral Gmsh `.pos` background size export.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn det3(r0: [f64; 3], r1: [f64; 3], r2: [f64; 3]) -> f64 {
    r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline]
fn c_mul(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

#[inline]
fn eval_field_p2(
    verts: [[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    coeff_re: &[f64; 20],
    coeff_im: &[f64; 20],
    bary: [f64; 4],
) -> ([[f64; 2]; 3], [[f64; 2]; 3]) {
    let e1 = [
        verts[1][0] - verts[0][0],
        verts[1][1] - verts[0][1],
        verts[1][2] - verts[0][2],
    ];
    let e2 = [
        verts[2][0] - verts[0][0],
        verts[2][1] - verts[0][1],
        verts[2][2] - verts[0][2],
    ];
    let e3 = [
        verts[3][0] - verts[0][0],
        verts[3][1] - verts[0][1],
        verts[3][2] - verts[0][2],
    ];
    let inv_det = 1.0 / det3(e1, e2, e3);
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    let grad_l = [g0, g1, g2, g3];

    let mut e_val = [[0.0f64; 2]; 3];
    let mut ce_val = [[0.0f64; 2]; 3];

    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let s = signs_edge[loc];
        let p = [
            s * (bary[a] * grad_l[b][0] - bary[b] * grad_l[a][0]),
            s * (bary[a] * grad_l[b][1] - bary[b] * grad_l[a][1]),
            s * (bary[a] * grad_l[b][2] - bary[b] * grad_l[a][2]),
        ];
        let cr = cross3(grad_l[a], grad_l[b]);
        let cp = [2.0 * s * cr[0], 2.0 * s * cr[1], 2.0 * s * cr[2]];
        let cr_w = coeff_re[loc];
        let ci_w = coeff_im[loc];
        for c in 0..3 {
            e_val[c][0] += cr_w * p[c];
            e_val[c][1] += ci_w * p[c];
            ce_val[c][0] += cr_w * cp[c];
            ce_val[c][1] += ci_w * cp[c];
        }

        let (i0, i1) = if nodes[a] < nodes[b] { (a, b) } else { (b, a) };
        let pg = [
            bary[i0] * grad_l[i1][0] + bary[i1] * grad_l[i0][0],
            bary[i0] * grad_l[i1][1] + bary[i1] * grad_l[i0][1],
            bary[i0] * grad_l[i1][2] + bary[i1] * grad_l[i0][2],
        ];
        let gr_r = coeff_re[6 + loc];
        let gr_i = coeff_im[6 + loc];
        for c in 0..3 {
            e_val[c][0] += gr_r * pg[c];
            e_val[c][1] += gr_i * pg[c];
        }
    }

    for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        let mut arr = [a, b, c];
        arr.sort_by_key(|&l| nodes[l]);
        let (i0, i1, i2) = (arr[0], arr[1], arr[2]);
        let (l0, l1, l2) = (bary[i0], bary[i1], bary[i2]);
        let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);
        let g12 = cross3(gr1, gr2);
        let g20 = cross3(gr2, gr0);

        let idx1 = 12 + 2 * fl;
        let t1 = [
            l1 * gr2[0] - l2 * gr1[0],
            l1 * gr2[1] - l2 * gr1[1],
            l1 * gr2[2] - l2 * gr1[2],
        ];
        let p1 = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
        let cr1 = cross3(gr0, t1);
        let cp1 = [
            cr1[0] + 2.0 * l0 * g12[0],
            cr1[1] + 2.0 * l0 * g12[1],
            cr1[2] + 2.0 * l0 * g12[2],
        ];
        let (wr1, wi1) = (coeff_re[idx1], coeff_im[idx1]);
        for ax in 0..3 {
            e_val[ax][0] += wr1 * p1[ax];
            e_val[ax][1] += wi1 * p1[ax];
            ce_val[ax][0] += wr1 * cp1[ax];
            ce_val[ax][1] += wi1 * cp1[ax];
        }

        let idx2 = idx1 + 1;
        let t2 = [
            l2 * gr0[0] - l0 * gr2[0],
            l2 * gr0[1] - l0 * gr2[1],
            l2 * gr0[2] - l0 * gr2[2],
        ];
        let p2 = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
        let cr2 = cross3(gr1, t2);
        let cp2 = [
            cr2[0] + 2.0 * l1 * g20[0],
            cr2[1] + 2.0 * l1 * g20[1],
            cr2[2] + 2.0 * l1 * g20[2],
        ];
        let (wr2, wi2) = (coeff_re[idx2], coeff_im[idx2]);
        for ax in 0..3 {
            e_val[ax][0] += wr2 * p2[ax];
            e_val[ax][1] += wi2 * p2[ax];
            ce_val[ax][0] += wr2 * cp2[ax];
            ce_val[ax][1] += wi2 * cp2[ax];
        }
    }

    (e_val, ce_val)
}

#[derive(Clone)]
struct FaceSample {
    elem: usize,
    area: f64,
    normal: [f64; 3],
    // Scaled tangential magnetic flux `inv_mu * curl E` and electric flux `eps * E`
    // at 3 symmetric face quadrature points (exact for degree 2)
    h_re: [[f64; 3]; 3],
    h_im: [[f64; 3]; 3],
    d_re: [[f64; 3]; 3],
    d_im: [[f64; 3]; 3],
}

pub type HcurlErrorOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<[f64; 3]>, f64);

/// Core pure-Rust estimator returning `(eta_tet, h_max, h_over_lambda, centroids, rel_global_eta)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_hcurl_error_indicators_rs_ex(
    vertices: &[[f64; 3]],
    tets: &[[i64; 4]],
    elem_dofs: &[[i64; 20]],
    elem_signs: &[[f64; 6]],
    eps_re: &[[f64; 3]],
    eps_im: &[[f64; 3]],
    inv_mu_re: &[[f64; 3]],
    inv_mu_im: &[[f64; 3]],
    sol_re: &[f64],
    sol_im: &[f64],
    k0: f64,
    pec_faces: &std::collections::HashSet<[i64; 3]>,
    high_order_quad: bool,
) -> HcurlErrorOutput {
    let n_tets = tets.len();
    let mut centroids = vec![[0.0f64; 3]; n_tets];
    let mut h_max = vec![0.0f64; n_tets];
    let mut h_over_lambda = vec![0.0f64; n_tets];

    // 3-point symmetric triangle quadrature (degree 2) or 1-point centroid for legacy parity
    let face_q: [([f64; 3], f64); 3] = [
        ([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], 1.0 / 3.0),
        ([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], 1.0 / 3.0),
        ([1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0], 1.0 / 3.0),
    ];
    let n_fq = if high_order_quad { 3 } else { 1 };

    let face_records: Vec<Vec<([i64; 3], FaceSample)>> = (0..n_tets)
        .into_par_iter()
        .map(|e| {
            let n = tets[e];
            let v = [
                vertices[n[0] as usize],
                vertices[n[1] as usize],
                vertices[n[2] as usize],
                vertices[n[3] as usize],
            ];
            let mut cr = [0.0f64; 20];
            let mut ci = [0.0f64; 20];
            for loc in 0..20 {
                let gd = elem_dofs[e][loc];
                if gd >= 0 && (gd as usize) < sol_re.len() {
                    cr[loc] = sol_re[gd as usize];
                    ci[loc] = sol_im[gd as usize];
                }
            }
            let mut out = Vec::with_capacity(4);
            for &(a, b, c) in &LOCAL_FACES {
                let mut key = [n[a], n[b], n[c]];
                key.sort_unstable();
                // Skip interior zero-thickness PEC sheets (physical J_s jump is NOT error, G2 fix!)
                if pec_faces.contains(&key) {
                    continue;
                }
                // P0-11: Sort local face vertex indices by global vertex ID so both adjacent tets
                // map 3-pt Dunavant face quadrature points to the IDENTICAL physical points!
                let mut f_loc = [a, b, c];
                f_loc.sort_unstable_by_key(|&loc| n[loc]);
                let [sa, sb, sc] = f_loc;
                let p0 = v[sa];
                let p1 = v[sb];
                let p2 = v[sc];
                let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let nvec = cross3(e01, e02);
                let nlen = norm3(nvec);
                let area = 0.5 * nlen;
                let normal = if nlen > 1e-30 {
                    [nvec[0] / nlen, nvec[1] / nlen, nvec[2] / nlen]
                } else {
                    [0.0, 0.0, 1.0]
                };
                let mut h_re = [[0.0f64; 3]; 3];
                let mut h_im = [[0.0f64; 3]; 3];
                let mut d_re = [[0.0f64; 3]; 3];
                let mut d_im = [[0.0f64; 3]; 3];
                for q in 0..n_fq {
                    let mut bary = [0.0f64; 4];
                    if high_order_quad {
                        let (qb, _) = face_q[q];
                        bary[sa] = qb[0];
                        bary[sb] = qb[1];
                        bary[sc] = qb[2];
                    } else {
                        bary[sa] = 1.0 / 3.0;
                        bary[sb] = 1.0 / 3.0;
                        bary[sc] = 1.0 / 3.0;
                    }
                    let (ev, cev) = eval_field_p2(v, n, elem_signs[e], &cr, &ci, bary);
                    for ax in 0..3 {
                        let (hr, hi) =
                            c_mul(inv_mu_re[e][ax], inv_mu_im[e][ax], cev[ax][0], cev[ax][1]);
                        let (dr, di) = c_mul(eps_re[e][ax], eps_im[e][ax], ev[ax][0], ev[ax][1]);
                        h_re[q][ax] = hr;
                        h_im[q][ax] = hi;
                        d_re[q][ax] = dr;
                        d_im[q][ax] = di;
                    }
                }
                out.push((
                    key,
                    FaceSample {
                        elem: e,
                        area,
                        normal,
                        h_re,
                        h_im,
                        d_re,
                        d_im,
                    },
                ));
            }
            out
        })
        .collect();

    // 4-point symmetric Keast tet quadrature (degree 2 exact) for volume energy
    let a_k = (5.0 + 3.0 * 5.0f64.sqrt()) / 20.0;
    let b_k = (5.0 - 5.0f64.sqrt()) / 20.0;
    let tet_q: [[f64; 4]; 4] = [
        [a_k, b_k, b_k, b_k],
        [b_k, a_k, b_k, b_k],
        [b_k, b_k, a_k, b_k],
        [b_k, b_k, b_k, a_k],
    ];
    let n_tq = if high_order_quad { 4 } else { 1 };
    let wt_q = 1.0 / (n_tq as f64);

    let mut total_energy = 0.0f64;
    let energy_per_tet: Vec<f64> = (0..n_tets)
        .into_par_iter()
        .map(|e| {
            let n = tets[e];
            let v = [
                vertices[n[0] as usize],
                vertices[n[1] as usize],
                vertices[n[2] as usize],
                vertices[n[3] as usize],
            ];
            let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
            let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
            let e3 = [v[3][0] - v[0][0], v[3][1] - v[0][1], v[3][2] - v[0][2]];
            let vol = det3(e1, e2, e3).abs() / 6.0;
            let mut cr = [0.0f64; 20];
            let mut ci = [0.0f64; 20];
            for loc in 0..20 {
                let gd = elem_dofs[e][loc];
                if gd >= 0 && (gd as usize) < sol_re.len() {
                    cr[loc] = sol_re[gd as usize];
                    ci[loc] = sol_im[gd as usize];
                }
            }
            let mut en = 0.0f64;
            for &qb in tet_q.iter().take(n_tq) {
                let bary = if high_order_quad {
                    qb
                } else {
                    [0.25, 0.25, 0.25, 0.25]
                };
                let (ev, cev) = eval_field_p2(v, n, elem_signs[e], &cr, &ci, bary);
                for ax in 0..3 {
                    let e2_ax = ev[ax][0] * ev[ax][0] + ev[ax][1] * ev[ax][1];
                    let c2_ax = cev[ax][0] * cev[ax][0] + cev[ax][1] * cev[ax][1];
                    en += wt_q * (c2_ax + (k0 * k0) * e2_ax);
                }
            }
            en * vol
        })
        .collect();

    for e in 0..n_tets {
        let n = tets[e];
        let v = [
            vertices[n[0] as usize],
            vertices[n[1] as usize],
            vertices[n[2] as usize],
            vertices[n[3] as usize],
        ];
        centroids[e] = [
            0.25 * (v[0][0] + v[1][0] + v[2][0] + v[3][0]),
            0.25 * (v[0][1] + v[1][1] + v[2][1] + v[3][1]),
            0.25 * (v[0][2] + v[1][2] + v[2][2] + v[3][2]),
        ];
        let mut hm = 0.0f64;
        for &(a, b) in &LOCAL_EDGES {
            let d = [v[b][0] - v[a][0], v[b][1] - v[a][1], v[b][2] - v[a][2]];
            let l = norm3(d);
            if l > hm {
                hm = l;
            }
        }
        h_max[e] = hm;
        let eps_abs_max = (0..3)
            .map(|ax| (eps_re[e][ax] * eps_re[e][ax] + eps_im[e][ax] * eps_im[e][ax]).sqrt())
            .fold(1.0f64, f64::max);
        h_over_lambda[e] = hm * k0 * eps_abs_max.sqrt() / (2.0 * PI);
        total_energy += energy_per_tet[e];
    }

    let mut face_map: HashMap<[i64; 3], Vec<FaceSample>> = HashMap::with_capacity(n_tets * 2);
    for recs in face_records {
        for (key, samp) in recs {
            face_map.entry(key).or_default().push(samp);
        }
    }

    let mut eta_sq = vec![0.0f64; n_tets];
    for samples in face_map.values() {
        if samples.len() != 2 {
            continue;
        }
        let s0 = &samples[0];
        let s1 = &samples[1];
        let n = s0.normal;
        let mut jump_avg = 0.0f64;
        for q in 0..n_fq {
            let dh_re = [
                s0.h_re[q][0] - s1.h_re[q][0],
                s0.h_re[q][1] - s1.h_re[q][1],
                s0.h_re[q][2] - s1.h_re[q][2],
            ];
            let dh_im = [
                s0.h_im[q][0] - s1.h_im[q][0],
                s0.h_im[q][1] - s1.h_im[q][1],
                s0.h_im[q][2] - s1.h_im[q][2],
            ];
            let jh_re = cross3(n, dh_re);
            let jh_im = cross3(n, dh_im);
            let jh_sq = norm3(jh_re).powi(2) + norm3(jh_im).powi(2);

            let dd_re = n[0] * (s0.d_re[q][0] - s1.d_re[q][0])
                + n[1] * (s0.d_re[q][1] - s1.d_re[q][1])
                + n[2] * (s0.d_re[q][2] - s1.d_re[q][2]);
            let dd_im = n[0] * (s0.d_im[q][0] - s1.d_im[q][0])
                + n[1] * (s0.d_im[q][1] - s1.d_im[q][1])
                + n[2] * (s0.d_im[q][2] - s1.d_im[q][2]);
            let jd_sq = (k0 * k0) * (dd_re * dd_re + dd_im * dd_im);
            jump_avg += (jh_sq + jd_sq) / (n_fq as f64);
        }

        let hf = s0.area.sqrt();
        let jump_contrib = 0.5 * hf * s0.area * jump_avg;
        eta_sq[s0.elem] += jump_contrib;
        eta_sq[s1.elem] += jump_contrib;
    }

    let eta_tet: Vec<f64> = eta_sq.iter().map(|&v| v.sqrt()).collect();
    let tot_eta_sq: f64 = eta_sq.iter().sum();
    let rel_global_eta = if total_energy > 1e-30 {
        (tot_eta_sq / total_energy).sqrt()
    } else {
        0.0
    };
    (eta_tet, h_max, h_over_lambda, centroids, rel_global_eta)
}

/// Legacy signature preserved for golden-reference parity tests.
#[allow(clippy::too_many_arguments)]
pub fn compute_hcurl_error_indicators_rs(
    vertices: &[[f64; 3]],
    tets: &[[i64; 4]],
    elem_dofs: &[[i64; 20]],
    elem_signs: &[[f64; 6]],
    eps_re: &[[f64; 3]],
    eps_im: &[[f64; 3]],
    inv_mu_re: &[[f64; 3]],
    inv_mu_im: &[[f64; 3]],
    sol_re: &[f64],
    sol_im: &[f64],
    k0: f64,
) -> HcurlErrorOutput {
    let empty = std::collections::HashSet::new();
    compute_hcurl_error_indicators_rs_ex(
        vertices, tets, elem_dofs, elem_signs, eps_re, eps_im, inv_mu_re, inv_mu_im, sol_re,
        sol_im, k0, &empty, false,
    )
}

/// PyO3 binding for `compute_hcurl_error_indicators_rs_ex` (backwards compatible).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (vertices, tets, elem_dofs, elem_signs, eps_re, eps_im, inv_mu_re, inv_mu_im, sol_re, sol_im, k0, pec_tris=None, high_order_quad=false))]
pub fn compute_hcurl_error_indicators_p2<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_re: PyReadonlyArray2<'py, f64>,
    eps_im: PyReadonlyArray2<'py, f64>,
    inv_mu_re: PyReadonlyArray2<'py, f64>,
    inv_mu_im: PyReadonlyArray2<'py, f64>,
    sol_re: PyReadonlyArray1<'py, f64>,
    sol_im: PyReadonlyArray1<'py, f64>,
    k0: f64,
    pec_tris: Option<PyReadonlyArray2<'py, i64>>,
    high_order_quad: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let er_a = eps_re.as_array();
    let ei_a = eps_im.as_array();
    let mr_a = inv_mu_re.as_array();
    let mi_a = inv_mu_im.as_array();
    let sr = sol_re.as_slice()?.to_vec();
    let si = sol_im.as_slice()?.to_vec();

    let n_v = v_a.nrows();
    let n_t = t_a.nrows();
    if d_a.nrows() != n_t || d_a.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }

    let verts: Vec<[f64; 3]> = (0..n_v).map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]]).collect();
    let mut tets_v: Vec<[i64; 4]> = Vec::with_capacity(n_t);
    for i in 0..n_t {
        let row = [t_a[[i, 0]], t_a[[i, 1]], t_a[[i, 2]], t_a[[i, 3]]];
        if row.iter().any(|&v| v < 0 || (v as usize) >= n_v) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains out-of-range vertex index",
            ));
        }
        tets_v.push(row);
    }
    let dofs_v: Vec<[i64; 20]> = (0..n_t)
        .map(|i| {
            let mut row = [0i64; 20];
            for j in 0..20 {
                row[j] = d_a[[i, j]];
            }
            row
        })
        .collect();
    let signs_v: Vec<[f64; 6]> = (0..n_t)
        .map(|i| {
            let mut row = [1.0f64; 6];
            for j in 0..6 {
                row[j] = s_a[[i, j]];
            }
            row
        })
        .collect();
    let er_v: Vec<[f64; 3]> = (0..n_t)
        .map(|i| [er_a[[i, 0]], er_a[[i, 1]], er_a[[i, 2]]])
        .collect();
    let ei_v: Vec<[f64; 3]> = (0..n_t)
        .map(|i| [ei_a[[i, 0]], ei_a[[i, 1]], ei_a[[i, 2]]])
        .collect();
    let mr_v: Vec<[f64; 3]> = (0..n_t)
        .map(|i| [mr_a[[i, 0]], mr_a[[i, 1]], mr_a[[i, 2]]])
        .collect();
    let mi_v: Vec<[f64; 3]> = (0..n_t)
        .map(|i| [mi_a[[i, 0]], mi_a[[i, 1]], mi_a[[i, 2]]])
        .collect();

    let mut pec_set = std::collections::HashSet::new();
    if let Some(pt_arr) = pec_tris {
        let pa = pt_arr.as_array();
        for i in 0..pa.nrows() {
            let mut key = [pa[[i, 0]], pa[[i, 1]], pa[[i, 2]]];
            key.sort_unstable();
            pec_set.insert(key);
        }
    }

    let (eta_tet, h_max, h_over_lambda, centroids, rel_global_eta) = py.allow_threads(|| {
        compute_hcurl_error_indicators_rs_ex(
            &verts,
            &tets_v,
            &dofs_v,
            &signs_v,
            &er_v,
            &ei_v,
            &mr_v,
            &mi_v,
            &sr,
            &si,
            k0,
            &pec_set,
            high_order_quad,
        )
    });

    let c_flat: Vec<f64> = centroids.into_iter().flatten().collect();
    let out = PyDict::new(py);
    out.set_item("eta_tet", PyArray1::from_vec(py, eta_tet))?;
    out.set_item("h_max", PyArray1::from_vec(py, h_max))?;
    out.set_item("h_over_lambda", PyArray1::from_vec(py, h_over_lambda))?;
    out.set_item("centroids", PyArray1::from_vec(py, c_flat).reshape([n_t, 3])?)?;
    out.set_item("rel_global_eta", rel_global_eta)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_field_has_zero_eta() {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let tets = vec![[0, 1, 2, 3], [1, 3, 2, 4]];
        let dofs = vec![[0i64; 20], [0i64; 20]];
        let signs = vec![[1.0f64; 6], [1.0f64; 6]];
        let er = vec![[1.0, 1.0, 1.0]; 2];
        let ei = vec![[0.0, 0.0, 0.0]; 2];
        let mr = vec![[1.0, 1.0, 1.0]; 2];
        let mi = vec![[0.0, 0.0, 0.0]; 2];
        let sr = vec![0.0; 20];
        let si = vec![0.0; 20];
        let (eta, h_max, h_lam, _, rel) =
            compute_hcurl_error_indicators_rs(&verts, &tets, &dofs, &signs, &er, &ei, &mr, &mi, &sr, &si, 1.0);
        assert_eq!(eta, vec![0.0, 0.0]);
        assert_eq!(rel, 0.0);
        assert!(h_max[0] > 1.0);
        assert!(h_lam[0] > 0.1);
    }
}
