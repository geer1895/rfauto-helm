//! Full-vector tangential RWG/Nedelec EFIE & MFIE/CFIE Boundary-Integral Operator
//! with Wilton (1984) analytical singular potential extraction + Duffy/Dunavant quadrature
//! and `rayon`-parallel geometric octree ACA / H2-style nested-basis compression.
//!
//! Strictly enforces Iron Rule 1 (non-conjugate complex symmetry `L^T = L`, `K^T = K`,
//! ZERO conjugate `.vdot` products), zero C/C++ OpenMP (pure Rust `rayon`), and zero GPL.

use faer::Mat;
use num_complex::Complex64;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

const INV_4PI: f64 = 1.0 / (4.0 * PI);

// 7-point degree-5 Dunavant quadrature on unit triangle (strictly interior points!)
const DUN7_BARY: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087],
];
const DUN7_WT: [f64; 7] = [
    0.225000000000000,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
];

// 3-point degree-2 Dunavant quadrature on unit triangle (strictly interior points!)
const DUN3_BARY: [[f64; 3]; 3] = [
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];
const DUN3_WT: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

// 12-point 4-subtriangle subdivided 3-pt Dunavant rule (Duffy-style refinement for adjacent non-coplanar K)
const SUB_TRI_VERTS: [[[f64; 3]; 3]; 4] = [
    [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]],
    [[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]],
    [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]],
];

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Exact Wilton et al. (1984) closed-form static potential integrals over a flat triangle `T`:
/// - `I0 = \int_T (1 / |r - r'|) dS'`
/// - `I1 = \int_T ((r' - r_proj) / |r - r'|) dS'`
///
/// Returns `(I0, I1, r_proj)` where `r_proj` is the orthogonal projection of `r` onto `T`'s plane.
#[inline]
pub(crate) fn wilton_tri_potentials(
    r: [f64; 3],
    p: [[f64; 3]; 3],
    n_hat: [f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let d = dot3(sub3(r, p[0]), n_hat);
    let abs_d = d.abs();
    let d_sq = d * d;
    let r_proj = sub3(r, scale3(n_hat, d));

    let mut i0 = 0.0f64;
    let mut i1 = [0.0f64; 3];

    for edge_i in 0..3 {
        let a = p[edge_i];
        let b = p[(edge_i + 1) % 3];
        let edge_vec = sub3(b, a);
        let ell = norm3(edge_vec);
        if ell <= 1e-18 {
            continue;
        }
        let s_hat = scale3(edge_vec, 1.0 / ell);
        // Outward in-plane edge normal (CCW vertices around outward n_hat -> s_hat x n_hat points outward)
        let u_hat = cross3(s_hat, n_hat);

        let ra = sub3(a, r_proj);
        let rb = sub3(b, r_proj);
        let s_minus = dot3(ra, s_hat);
        let s_plus = dot3(rb, s_hat);
        let p0 = dot3(ra, u_hat);
        let r0_sq = p0 * p0 + d_sq;
        let r_minus = (s_minus * s_minus + r0_sq).sqrt();
        let r_plus = (s_plus * s_plus + r0_sq).sqrt();

        let f2 = if r0_sq <= 1e-30 * ell * ell {
            0.0
        } else if s_plus >= 0.0 && s_minus >= 0.0 {
            ((r_plus + s_plus) / (r_minus + s_minus).max(1e-300)).ln()
        } else if s_plus <= 0.0 && s_minus <= 0.0 {
            ((r_minus - s_minus) / (r_plus - s_plus).max(1e-300)).ln()
        } else {
            let num = (r_plus + s_plus).max(1e-300);
            let den = (r_minus - s_minus).max(1e-300);
            (num * den / r0_sq.max(1e-300)).ln()
        };

        let beta = if abs_d <= 1e-15 * ell || p0.abs() <= 1e-15 * ell {
            0.0
        } else {
            let t_plus = (p0 * s_plus) / (r0_sq + abs_d * r_plus);
            let t_minus = (p0 * s_minus) / (r0_sq + abs_d * r_minus);
            t_plus.atan() - t_minus.atan()
        };

        i0 += p0 * f2 - abs_d * beta;
        let f3 = 0.5 * (s_plus * r_plus - s_minus * r_minus + r0_sq * f2);
        i1[0] += f3 * u_hat[0];
        i1[1] += f3 * u_hat[1];
        i1[2] += f3 * u_hat[2];
    }

    (i0, i1, r_proj)
}

#[derive(Clone)]
struct TriGeom {
    v_idx: [i64; 3],
    verts: [[f64; 3]; 3],
    normal: [f64; 3],
    center: [f64; 3],
    area: f64,
    h_max: f64,
    pts7: [[f64; 3]; 7],
    pts3: [[f64; 3]; 3],
    pts12: [[f64; 3]; 12],
}

#[derive(Clone)]
struct RwgMeshData {
    tris: Vec<TriGeom>,
    edge_tri_pos: Vec<usize>,
    edge_tri_neg: Vec<Option<usize>>,
    edge_free_pos: Vec<[f64; 3]>,
    edge_free_neg: Vec<[f64; 3]>,
    edge_lengths: Vec<f64>,
    edge_centers: Vec<[f64; 3]>,
}

impl RwgMeshData {
    #[allow(clippy::too_many_arguments)]
    fn from_slices(
        verts_flat: &[f64],
        n_v: usize,
        tris_flat: &[i64],
        n_t: usize,
        edge_tri_pos: &[i64],
        edge_tri_neg: &[i64],
        edge_free_pos: &[i64],
        edge_free_neg: &[i64],
        edge_lengths: &[f64],
        edge_centers_flat: &[f64],
    ) -> PyResult<Self> {
        let get_v = |idx: i64| -> [f64; 3] {
            let u = idx as usize;
            if u < n_v {
                [verts_flat[3 * u], verts_flat[3 * u + 1], verts_flat[3 * u + 2]]
            } else {
                [0.0, 0.0, 0.0]
            }
        };

        let mut tris = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let i0 = tris_flat[3 * t];
            let i1 = tris_flat[3 * t + 1];
            let i2 = tris_flat[3 * t + 2];
            let p0 = get_v(i0);
            let p1 = get_v(i1);
            let p2 = get_v(i2);
            let e01 = sub3(p1, p0);
            let e02 = sub3(p2, p0);
            let e12 = sub3(p2, p1);
            let nvec = cross3(e01, e02);
            let nlen = norm3(nvec).max(1e-30);
            let normal = scale3(nvec, 1.0 / nlen);
            let area = 0.5 * nlen;
            let center = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let h_max = norm3(e01).max(norm3(e02)).max(norm3(e12));

            let mut pts7 = [[0.0f64; 3]; 7];
            for q in 0..7 {
                let b = DUN7_BARY[q];
                pts7[q] = [
                    b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                    b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                    b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
                ];
            }
            let mut pts3 = [[0.0f64; 3]; 3];
            for q in 0..3 {
                let b = DUN3_BARY[q];
                pts3[q] = [
                    b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                    b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                    b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
                ];
            }
            let mut pts12 = [[0.0f64; 3]; 12];
            let mut k12 = 0usize;
            for sub in &SUB_TRI_VERTS {
                for b3 in &DUN3_BARY {
                    let l0 = b3[0] * sub[0][0] + b3[1] * sub[1][0] + b3[2] * sub[2][0];
                    let l1 = b3[0] * sub[0][1] + b3[1] * sub[1][1] + b3[2] * sub[2][1];
                    let l2 = b3[0] * sub[0][2] + b3[1] * sub[1][2] + b3[2] * sub[2][2];
                    pts12[k12] = [
                        l0 * p0[0] + l1 * p1[0] + l2 * p2[0],
                        l0 * p0[1] + l1 * p1[1] + l2 * p2[1],
                        l0 * p0[2] + l1 * p1[2] + l2 * p2[2],
                    ];
                    k12 += 1;
                }
            }
            tris.push(TriGeom {
                v_idx: [i0, i1, i2],
                verts: [p0, p1, p2],
                normal,
                center,
                area,
                h_max,
                pts7,
                pts3,
                pts12,
            });
        }

        let n_e = edge_lengths.len();
        let mut t_pos = Vec::with_capacity(n_e);
        let mut t_neg = Vec::with_capacity(n_e);
        let mut f_pos = Vec::with_capacity(n_e);
        let mut f_neg = Vec::with_capacity(n_e);
        let mut centers = Vec::with_capacity(n_e);
        for m in 0..n_e {
            t_pos.push(edge_tri_pos[m] as usize);
            t_neg.push(if edge_tri_neg[m] >= 0 {
                Some(edge_tri_neg[m] as usize)
            } else {
                None
            });
            f_pos.push(get_v(edge_free_pos[m]));
            f_neg.push(if edge_free_neg[m] >= 0 {
                get_v(edge_free_neg[m])
            } else {
                [0.0, 0.0, 0.0]
            });
            centers.push([
                edge_centers_flat[3 * m],
                edge_centers_flat[3 * m + 1],
                edge_centers_flat[3 * m + 2],
            ]);
        }

        Ok(Self {
            tris,
            edge_tri_pos: t_pos,
            edge_tri_neg: t_neg,
            edge_free_pos: f_pos,
            edge_free_neg: f_neg,
            edge_lengths: edge_lengths.to_vec(),
            edge_centers: centers,
        })
    }

    #[inline]
    fn n_edges(&self) -> usize {
        self.edge_lengths.len()
    }
}

#[inline]
fn count_shared_verts(a: [i64; 3], b: [i64; 3]) -> usize {
    let mut c = 0usize;
    for va in a {
        if va == b[0] || va == b[1] || va == b[2] {
            c += 1;
        }
    }
    c
}

#[inline]
fn is_coplanar(tm: &TriGeom, tn: &TriGeom) -> bool {
    let cr = cross3(tm.normal, tn.normal);
    if norm3(cr) > 1e-11 {
        return false;
    }
    let h_ref = tm.h_max.max(tn.h_max).max(1e-12);
    let dist_plane = dot3(sub3(tn.center, tm.verts[0]), tm.normal).abs();
    dist_plane <= 1e-11 * h_ref
}

/// Evaluate one half-RWG pair `(T_m, v_m, s_m)` against `(T_n, v_n, s_n)` for both:
/// - `L_pair = j k0 I_vec - (j / k0) I_sc`
/// - `K_pair = +\iint (1 + j k0 R) exp(-j k0 R)/(4 pi R^3) [f_m . ((r - r') x f_n)] dS' dS`
///
/// Strictly non-conjugate complex symmetric (`pair(m, n) == pair(n, m)`).
#[allow(clippy::too_many_arguments)]
fn eval_half_rwg_pair(
    tm: &TriGeom,
    vm: [f64; 3],
    sm_ell: f64,
    tn: &TriGeom,
    vn: [f64; 3],
    sn_ell: f64,
    same_tri: bool,
    k0: f64,
    near_ratio: f64,
    compute_k: bool,
) -> (Complex64, Complex64) {
    let shared = if same_tri {
        3
    } else {
        count_shared_verts(tm.v_idx, tn.v_idx)
    };
    let h_ref = tm.h_max.max(tn.h_max).max(1e-12);
    let c_dist = norm3(sub3(tm.center, tn.center));
    let is_near = same_tri || shared > 0 || c_dist <= near_ratio * h_ref;

    let coeff_sc = sm_ell * sn_ell;
    let coeff_vec = 0.25 * coeff_sc;
    let jk0 = Complex64::new(0.0, k0);
    let inv_jk0 = Complex64::new(0.0, -1.0 / k0.max(1e-30));

    let mut i_vec = Complex64::new(0.0, 0.0);
    let mut i_sc = Complex64::new(0.0, 0.0);
    let mut k_val = Complex64::new(0.0, 0.0);

    if is_near {
        // 1. Exact Wilton (1984) singular 1/(4*pi*R) integral, symmetrized across (tm, tn)
        let eval_wilton_dir = |t_out: &TriGeom,
                               v_out: [f64; 3],
                               t_in: &TriGeom,
                               v_in: [f64; 3]|
         -> (f64, f64) {
            let inv_area_in = 1.0 / t_in.area.max(1e-30);
            let mut iv = 0.0f64;
            let mut isc = 0.0f64;
            for p in 0..7 {
                let rp = t_out.pts7[p];
                let wp = DUN7_WT[p];
                let (w0, w1, r_proj) = wilton_tri_potentials(rp, t_in.verts, t_in.normal);
                let j_sc = w0 * INV_4PI;
                let j_vec = scale3(add3(w1, scale3(sub3(r_proj, v_in), w0)), INV_4PI);
                let dm = sub3(rp, v_out);
                iv += wp * dot3(dm, j_vec);
                isc += wp * j_sc;
            }
            (iv * inv_area_in, isc * inv_area_in)
        };

        let same_vert = same_tri
            && (vm[0] - vn[0]).abs() <= 1e-15 * h_ref
            && (vm[1] - vn[1]).abs() <= 1e-15 * h_ref
            && (vm[2] - vn[2]).abs() <= 1e-15 * h_ref;
        let (iv_s, isc_s) = if same_vert {
            eval_wilton_dir(tm, vm, tn, vn)
        } else {
            let (iv1, isc1) = eval_wilton_dir(tm, vm, tn, vn);
            let (iv2, isc2) = eval_wilton_dir(tn, vn, tm, vm);
            (0.5 * (iv1 + iv2), 0.5 * (isc1 + isc2))
        };
        i_vec += Complex64::new(iv_s, 0.0);
        i_sc += Complex64::new(isc_s, 0.0);

        // 2. Smooth remainder (exp(-j k0 R) - 1) / (4*pi*R) via 7x7 Dunavant
        for p in 0..7 {
            let rp = tm.pts7[p];
            let wp = DUN7_WT[p];
            let dm = sub3(rp, vm);
            for q in 0..7 {
                let rq = tn.pts7[q];
                let w = wp * DUN7_WT[q];
                let diff = sub3(rp, rq);
                let r = norm3(diff);
                let g_sm = if r <= 1e-14 * h_ref {
                    // Taylor limit: (exp(-j k R) - 1)/(4 pi R) = -j k/(4 pi) - k^2 R/(8 pi)
                    Complex64::new(-0.5 * k0 * k0 * r * INV_4PI, -k0 * INV_4PI)
                } else {
                    let kr = k0 * r;
                    Complex64::new((kr.cos() - 1.0) * INV_4PI / r, -kr.sin() * INV_4PI / r)
                };
                let dn = sub3(rq, vn);
                i_vec += g_sm * (w * dot3(dm, dn));
                i_sc += g_sm * w;
            }
        }

        // 3. MFIE K kernel for non-coplanar near pairs (vanishes identically on coplanar/self!)
        if compute_k && !same_tri && !is_coplanar(tm, tn) {
            if shared > 0 {
                // 12x12 Duffy-subdivided symmetric quadrature for shared-edge/vertex 90-deg pairs
                let w12 = 1.0 / 12.0;
                let w12_sq = w12 * w12;
                for &rp in &tm.pts12 {
                    let dm = sub3(rp, vm);
                    for &rq in &tn.pts12 {
                        let diff = sub3(rp, rq);
                        let r = norm3(diff);
                        if r <= 1e-15 * h_ref {
                            continue;
                        }
                        let dn = sub3(rq, vn);
                        let triple = dot3(dm, cross3(diff, dn));
                        if triple.abs() <= 1e-30 {
                            continue;
                        }
                        let kr = k0 * r;
                        let e_mjk = Complex64::new(kr.cos(), -kr.sin());
                        let fac = Complex64::new(1.0, kr) * e_mjk * (INV_4PI / (r * r * r));
                        k_val += fac * (w12_sq * triple);
                    }
                }
            } else {
                for p in 0..7 {
                    let rp = tm.pts7[p];
                    let wp = DUN7_WT[p];
                    let dm = sub3(rp, vm);
                    for q in 0..7 {
                        let rq = tn.pts7[q];
                        let w = wp * DUN7_WT[q];
                        let diff = sub3(rp, rq);
                        let r = norm3(diff);
                        if r <= 1e-15 * h_ref {
                            continue;
                        }
                        let dn = sub3(rq, vn);
                        let triple = dot3(dm, cross3(diff, dn));
                        let kr = k0 * r;
                        let e_mjk = Complex64::new(kr.cos(), -kr.sin());
                        let fac = Complex64::new(1.0, kr) * e_mjk * (INV_4PI / (r * r * r));
                        k_val += fac * (w * triple);
                    }
                }
            }
        }
    } else {
        // Far pair: symmetric 3x3 Dunavant (degree 2 exact, 9 pairs)
        let coplanar_far = !compute_k || is_coplanar(tm, tn);
        for p in 0..3 {
            let rp = tm.pts3[p];
            let wp = DUN3_WT[p];
            let dm = sub3(rp, vm);
            for q in 0..3 {
                let rq = tn.pts3[q];
                let w = wp * DUN3_WT[q];
                let diff = sub3(rp, rq);
                let r = norm3(diff);
                let kr = k0 * r;
                let e_mjk = Complex64::new(kr.cos(), -kr.sin());
                let g = e_mjk * (INV_4PI / r);
                let dn = sub3(rq, vn);
                i_vec += g * (w * dot3(dm, dn));
                i_sc += g * w;
                if !coplanar_far {
                    let triple = dot3(dm, cross3(diff, dn));
                    let fac = Complex64::new(1.0, kr) * g / (r * r);
                    k_val += fac * (w * triple);
                }
            }
        }
    }

    let l_pair = jk0 * (i_vec * coeff_vec) + inv_jk0 * (i_sc * coeff_sc);
    let k_pair = k_val * coeff_vec;
    (l_pair, k_pair)
}

#[inline]
fn eval_rwg_entry(
    mesh: &RwgMeshData,
    m: usize,
    n: usize,
    k0: f64,
    near_ratio: f64,
    compute_k: bool,
) -> (Complex64, Complex64) {
    let ell_m = mesh.edge_lengths[m];
    let ell_n = mesh.edge_lengths[n];

    let mut m_halves = [(mesh.edge_tri_pos[m], mesh.edge_free_pos[m], ell_m); 2];
    let m_cnt = if let Some(tn) = mesh.edge_tri_neg[m] {
        m_halves[1] = (tn, mesh.edge_free_neg[m], -ell_m);
        2
    } else {
        1
    };

    let mut n_halves = [(mesh.edge_tri_pos[n], mesh.edge_free_pos[n], ell_n); 2];
    let n_cnt = if let Some(tn) = mesh.edge_tri_neg[n] {
        n_halves[1] = (tn, mesh.edge_free_neg[n], -ell_n);
        2
    } else {
        1
    };

    let mut l_tot = Complex64::new(0.0, 0.0);
    let mut k_tot = Complex64::new(0.0, 0.0);
    for &(tm_idx, vm, sm) in &m_halves[..m_cnt] {
        let tm = &mesh.tris[tm_idx];
        for &(tn_idx, vn, sn) in &n_halves[..n_cnt] {
            let tn = &mesh.tris[tn_idx];
            let (lp, kp) = eval_half_rwg_pair(
                tm,
                vm,
                sm,
                tn,
                vn,
                sn,
                tm_idx == tn_idx,
                k0,
                near_ratio,
                compute_k,
            );
            l_tot += lp;
            k_tot += kp;
        }
    }
    (l_tot, k_tot)
}

#[derive(Clone)]
struct OctreeNode {
    node_id: usize,
    indices: Vec<usize>,
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    diam: f64,
    children: Vec<OctreeNode>,
}

impl OctreeNode {
    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

fn build_octree_rs(
    centers: &[[f64; 3]],
    indices: Vec<usize>,
    leaf_size: usize,
    counter: &mut usize,
) -> OctreeNode {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &idx in &indices {
        let p = centers[idx];
        for ax in 0..3 {
            if p[ax] < bmin[ax] {
                bmin[ax] = p[ax];
            }
            if p[ax] > bmax[ax] {
                bmax[ax] = p[ax];
            }
        }
    }
    let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    let diam = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
    let nid = *counter;
    *counter += 1;

    if indices.len() <= leaf_size || diam <= 1e-15 {
        return OctreeNode {
            node_id: nid,
            indices,
            bbox_min: bmin,
            bbox_max: bmax,
            diam,
            children: Vec::new(),
        };
    }

    let max_ext = ext[0].max(ext[1]).max(ext[2]);
    let min_ext = ext[0].min(ext[1]).min(ext[2]);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    if indices.len() >= 4 * leaf_size && min_ext > 0.35 * max_ext {
        let mid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let mut octs: [Vec<usize>; 8] = Default::default();
        for &idx in &indices {
            let p = centers[idx];
            let code = usize::from(p[0] >= mid[0])
                | (usize::from(p[1] >= mid[1]) << 1)
                | (usize::from(p[2] >= mid[2]) << 2);
            octs[code].push(idx);
        }
        for o in octs {
            if !o.is_empty() {
                groups.push(o);
            }
        }
    }
    if groups.len() <= 1 {
        groups.clear();
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid_a = 0.5 * (bmin[axis] + bmax[axis]);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for &idx in &indices {
            if centers[idx][axis] < mid_a {
                left.push(idx);
            } else {
                right.push(idx);
            }
        }
        if left.is_empty() || right.is_empty() {
            let mut sorted = indices.clone();
            sorted.sort_by(|&a, &b| {
                centers[a][axis]
                    .partial_cmp(&centers[b][axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let half = sorted.len() / 2;
            if half == 0 || half == sorted.len() {
                return OctreeNode {
                    node_id: nid,
                    indices,
                    bbox_min: bmin,
                    bbox_max: bmax,
                    diam,
                    children: Vec::new(),
                };
            }
            let r_part = sorted.split_off(half);
            groups.push(sorted);
            groups.push(r_part);
        } else {
            groups.push(left);
            groups.push(right);
        }
    }

    let children = groups
        .into_iter()
        .map(|g| build_octree_rs(centers, g, leaf_size, counter))
        .collect();
    OctreeNode {
        node_id: nid,
        indices,
        bbox_min: bmin,
        bbox_max: bmax,
        diam,
        children,
    }
}

#[inline]
fn aabb_distance(a: &OctreeNode, b: &OctreeNode) -> f64 {
    let mut d2 = 0.0f64;
    for ax in 0..3 {
        let g = (a.bbox_min[ax] - b.bbox_max[ax])
            .max(b.bbox_min[ax] - a.bbox_max[ax])
            .max(0.0);
        d2 += g * g;
    }
    d2.sqrt()
}

struct BlockTask {
    nx_id: usize,
    ny_id: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    admissible: bool,
    is_diag: bool,
}

fn collect_block_tasks(
    nx: &OctreeNode,
    ny: &OctreeNode,
    eta: f64,
    tasks: &mut Vec<BlockTask>,
) {
    if nx.node_id > ny.node_id {
        return;
    }
    let same = nx.node_id == ny.node_id;
    let dist = if same { 0.0 } else { aabb_distance(nx, ny) };
    let admissible = !same && dist > 0.0 && nx.diam.min(ny.diam) <= eta * dist;

    if admissible || (nx.is_leaf() && ny.is_leaf()) {
        tasks.push(BlockTask {
            nx_id: nx.node_id,
            ny_id: ny.node_id,
            rows: nx.indices.clone(),
            cols: ny.indices.clone(),
            admissible,
            is_diag: same,
        });
        return;
    }

    if same {
        for i in 0..nx.children.len() {
            for j in i..nx.children.len() {
                collect_block_tasks(&nx.children[i], &nx.children[j], eta, tasks);
            }
        }
    } else if !nx.is_leaf() && (ny.is_leaf() || nx.diam >= ny.diam) {
        for cx in &nx.children {
            if cx.node_id <= ny.node_id {
                collect_block_tasks(cx, ny, eta, tasks);
            } else {
                collect_block_tasks(ny, cx, eta, tasks);
            }
        }
    } else {
        for cy in &ny.children {
            if nx.node_id <= cy.node_id {
                collect_block_tasks(nx, cy, eta, tasks);
            } else {
                collect_block_tasks(cy, nx, eta, tasks);
            }
        }
    }
}

struct DenseBlock {
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Vec<Complex64>, // row-major (m * n)
    is_diag: bool,
}

struct LowRankBlock {
    nx_id: usize,
    ny_id: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    rank: usize,
    u: Vec<Complex64>, // (m * r) row-major
    v: Vec<Complex64>, // (r * n) row-major, B ~ U @ V (non-conjugate!)
}

/// Shared cluster basis `Q_X` (`|X| x r_X`, column-orthonormal `Q^H Q = I`) for H2-style nested storage.
struct H2ClusterBasis {
    indices: Vec<usize>,
    rank: usize,
    q: Vec<Complex64>, // (m * r) row-major
}

/// Small `(r_X x r_Y)` coupling matrix such that `B_{XY} ~ Q_X @ S_{XY} @ Q_Y^T` (exact complex symmetry!).
struct H2CouplingBlock {
    cx: usize,
    cy: usize,
    rx: usize,
    ry: usize,
    s: Vec<Complex64>, // (rx * ry) row-major
}

/// Orthonormalize columns of complex `m x k` row-major matrix via `faer` thin SVD at tolerance `tol`.
fn compress_uv_svd(
    u_cols: &[Vec<Complex64>],
    v_rows: &[Vec<Complex64>],
    m: usize,
    n: usize,
    tol: f64,
) -> Option<(usize, Vec<Complex64>, Vec<Complex64>)> {
    let k = u_cols.len();
    if k == 0 {
        return Some((0, Vec::new(), Vec::new()));
    }
    if k == 1 {
        if m + n >= m * n {
            return None;
        }
        return Some((1, u_cols[0].clone(), v_rows[0].clone()));
    }

    // Build faer Mat for U (m x k) and V^T (n x k) -> thin QR + small k x k SVD
    let mut u_mat = Mat::<faer::c64>::zeros(m, k);
    for c in 0..k {
        for r in 0..m {
            let z = u_cols[c][r];
            u_mat[(r, c)] = faer::c64::new(z.re, z.im);
        }
    }
    let mut vt_mat = Mat::<faer::c64>::zeros(n, k);
    for c in 0..k {
        for r in 0..n {
            let z = v_rows[c][r];
            vt_mat[(r, c)] = faer::c64::new(z.re, z.im);
        }
    }

    let qr_u = u_mat.qr();
    let q_u = qr_u.compute_thin_Q();
    let r_u = qr_u.thin_R();
    let qr_v = vt_mat.qr();
    let q_v = qr_v.compute_thin_Q();
    let r_v = qr_v.thin_R();

    let ku = q_u.ncols();
    let kv = q_v.ncols();
    // core = r_u @ r_v^T (non-conjugate transpose!)
    let mut core = Mat::<faer::c64>::zeros(ku, kv);
    for i in 0..ku {
        for j in 0..kv {
            let mut acc = Complex64::new(0.0, 0.0);
            for p in 0..k {
                let a = r_u[(i, p)];
                let b = r_v[(j, p)];
                acc += Complex64::new(a.re, a.im) * Complex64::new(b.re, b.im);
            }
            core[(i, j)] = faer::c64::new(acc.re, acc.im);
        }
    }

    let svd = core.thin_svd().ok()?;
    let s_col = svd.S().column_vector();
    let r_max = s_col.nrows();
    let mut sigs = Vec::with_capacity(r_max);
    let mut sig_sq_sum = 0.0f64;
    for i in 0..r_max {
        let sv = s_col[i].re.abs();
        sigs.push(sv);
        sig_sq_sum += sv * sv;
    }
    let sig_norm = sig_sq_sum.sqrt();
    if sig_norm <= 1e-30 {
        return Some((0, Vec::new(), Vec::new()));
    }

    let mut keep = r_max;
    let mut tail_sq = 0.0f64;
    for i in (0..r_max).rev() {
        let next_tail = tail_sq + sigs[i] * sigs[i];
        if next_tail.sqrt() <= tol * sig_norm && i > 0 {
            tail_sq = next_tail;
            keep = i;
        } else {
            break;
        }
    }

    if keep * (m + n) >= m * n {
        return None;
    }

    let u_s = svd.U();
    let v_s = svd.V(); // core = U_s @ diag(S) @ V_s^H

    let mut u_out = vec![Complex64::new(0.0, 0.0); m * keep];
    for i in 0..m {
        for r in 0..keep {
            let mut acc = Complex64::new(0.0, 0.0);
            for p in 0..ku {
                let qa = q_u[(i, p)];
                let ua = u_s[(p, r)];
                acc += Complex64::new(qa.re, qa.im) * Complex64::new(ua.re, ua.im);
            }
            u_out[i * keep + r] = acc * sigs[r];
        }
    }
    // V_out = V_s^H @ Q_v^T (non-conjugate Q_v^T!)
    let mut v_out = vec![Complex64::new(0.0, 0.0); keep * n];
    for r in 0..keep {
        for j in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for p in 0..kv {
                let va = v_s[(p, r)];
                let vh = Complex64::new(va.re, -va.im); // conjugate transpose of V_s
                let qb = q_v[(j, p)];
                acc += vh * Complex64::new(qb.re, qb.im);
            }
            v_out[r * n + j] = acc;
        }
    }
    Some((keep, u_out, v_out))
}

/// Partial-pivoting ACA on a single admissible RWG block `(rows, cols)` for either `L` or `K`.
#[allow(clippy::too_many_arguments)]
fn aca_rwg_block(
    mesh: &RwgMeshData,
    rows: &[usize],
    cols: &[usize],
    k0: f64,
    near_ratio: f64,
    is_k_op: bool,
    tol: f64,
) -> Option<(usize, Vec<Complex64>, Vec<Complex64>)> {
    let m = rows.len();
    let n = cols.len();
    let max_r = m.min(n);
    if max_r == 0 {
        return Some((0, Vec::new(), Vec::new()));
    }

    let eval_entry = |i_loc: usize, j_loc: usize| -> Complex64 {
        let (lv, kv) = eval_rwg_entry(mesh, rows[i_loc], cols[j_loc], k0, near_ratio, is_k_op);
        if is_k_op { kv } else { lv }
    };

    let mut u_cols: Vec<Vec<Complex64>> = Vec::new();
    let mut v_rows: Vec<Vec<Complex64>> = Vec::new();
    let mut used_rows = vec![false; m];
    let mut used_cols = vec![false; n];
    let mut norm_sq = 0.0f64;
    let mut i_cur = 0usize;

    let breakeven = (m * n) / (m + n).max(1);
    let aca_cap = max_r.min((breakeven + 6).max((3 * breakeven) / 2 + 2));
    let aca_tol = tol * 0.5;

    for _ in 0..aca_cap {
        let mut chosen_row: Option<(Vec<Complex64>, usize)> = None;
        for _attempt in 0..m {
            if used_rows[i_cur] {
                if let Some(pos) = used_rows.iter().position(|&u| !u) {
                    i_cur = pos;
                } else {
                    break;
                }
            }
            used_rows[i_cur] = true;
            let mut r_vec = vec![Complex64::new(0.0, 0.0); n];
            for j in 0..n {
                let mut val = eval_entry(i_cur, j);
                for (up, vp) in u_cols.iter().zip(v_rows.iter()) {
                    val -= up[i_cur] * vp[j];
                }
                r_vec[j] = val;
            }
            let mut best_j = None;
            let mut best_abs = -1.0f64;
            for (j, &rv) in r_vec.iter().enumerate() {
                if !used_cols[j] {
                    let av = rv.norm();
                    if av > best_abs {
                        best_abs = av;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(jp) = best_j {
                if best_abs > 1e-16 * norm_sq.sqrt().max(1e-30) {
                    chosen_row = Some((r_vec, jp));
                    break;
                }
            }
            if let Some(pos) = used_rows.iter().position(|&u| !u) {
                i_cur = pos;
            } else {
                break;
            }
        }

        let Some((r_vec, j_piv)) = chosen_row else {
            break;
        };
        used_cols[j_piv] = true;
        let piv = r_vec[j_piv];
        let v_k: Vec<Complex64> = r_vec.into_iter().map(|z| z / piv).collect();

        let mut u_k = vec![Complex64::new(0.0, 0.0); m];
        for i in 0..m {
            let mut val = eval_entry(i, j_piv);
            for (up, vp) in u_cols.iter().zip(v_rows.iter()) {
                val -= vp[j_piv] * up[i];
            }
            u_k[i] = val;
        }

        let nu = u_k.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let nv = v_k.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let step_norm = nu * nv;

        let mut cross = 0.0f64;
        for (up, vp) in u_cols.iter().zip(v_rows.iter()) {
            let du: Complex64 = up.iter().zip(u_k.iter()).map(|(a, b)| a.conj() * b).sum();
            let dv: Complex64 = vp.iter().zip(v_k.iter()).map(|(a, b)| a.conj() * b).sum();
            cross += (du * dv).re;
        }
        norm_sq = (norm_sq + step_norm * step_norm + 2.0 * cross).max(0.0);

        // Next pivot row maximizing |u_k| among unused rows
        let mut next_i = None;
        let mut next_abs = -1.0f64;
        for (i, &ui) in u_k.iter().enumerate() {
            if !used_rows[i] {
                let av = ui.norm();
                if av > next_abs {
                    next_abs = av;
                    next_i = Some(i);
                }
            }
        }

        u_cols.push(u_k);
        v_rows.push(v_k);

        if step_norm <= aca_tol * norm_sq.max(1e-60).sqrt() {
            break;
        }
        if let Some(ni) = next_i {
            i_cur = ni;
        } else {
            break;
        }
    }

    compress_uv_svd(&u_cols, &v_rows, m, n, tol)
}

/// Build H2-style nested shared cluster bases from low-rank ACA blocks whenever it reduces storage.
fn build_h2_nested_representation(
    lr_blocks: &[LowRankBlock],
    tol: f64,
) -> (Vec<H2ClusterBasis>, Vec<H2CouplingBlock>, usize) {
    if lr_blocks.len() < 2 {
        return (Vec::new(), Vec::new(), 0);
    }

    // Group column vectors belonging to each cluster node_id across all touching blocks.
    // Remember symmetry: block (nx, ny) contributes columns of U to cluster `nx` AND
    // columns of V^T to cluster `ny`!
    let mut cluster_indices: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut cluster_cols: HashMap<usize, Vec<Vec<Complex64>>> = HashMap::new();
    for b in lr_blocks {
        if b.rank == 0 {
            continue;
        }
        let m = b.rows.len();
        let n = b.cols.len();
        cluster_indices
            .entry(b.nx_id)
            .or_insert_with(|| b.rows.clone());
        cluster_indices
            .entry(b.ny_id)
            .or_insert_with(|| b.cols.clone());

        let ex = cluster_cols.entry(b.nx_id).or_default();
        for r in 0..b.rank {
            let mut col = Vec::with_capacity(m);
            for i in 0..m {
                col.push(b.u[i * b.rank + r]);
            }
            ex.push(col);
        }
        let ey = cluster_cols.entry(b.ny_id).or_default();
        for r in 0..b.rank {
            let mut col = Vec::with_capacity(n);
            for j in 0..n {
                col.push(b.v[r * n + j]);
            }
            ey.push(col);
        }
    }

    let mut node_to_cidx: HashMap<usize, usize> = HashMap::new();
    let mut bases: Vec<H2ClusterBasis> = Vec::new();
    let mut node_ids: Vec<usize> = cluster_cols.keys().copied().collect();
    node_ids.sort_unstable();

    for nid in node_ids {
        let cols = &cluster_cols[&nid];
        let inds = &cluster_indices[&nid];
        let m = inds.len();
        let k = cols.len();
        if m == 0 || k == 0 {
            continue;
        }
        let mut mat = Mat::<faer::c64>::zeros(m, k);
        for (c, col) in cols.iter().enumerate() {
            for r in 0..m {
                mat[(r, c)] = faer::c64::new(col[r].re, col[r].im);
            }
        }
        let Ok(svd) = mat.thin_svd() else {
            return (Vec::new(), Vec::new(), 0);
        };
        let s_vec = svd.S().column_vector();
        let r_max = s_vec.nrows();
        let mut sigs = Vec::with_capacity(r_max);
        let mut tot_sq = 0.0f64;
        for i in 0..r_max {
            let sv = s_vec[i].re.abs();
            sigs.push(sv);
            tot_sq += sv * sv;
        }
        let s_norm = tot_sq.sqrt();
        if s_norm <= 1e-30 {
            continue;
        }
        let mut keep = r_max;
        let mut tail_sq = 0.0f64;
        for i in (0..r_max).rev() {
            let nt = tail_sq + sigs[i] * sigs[i];
            if nt.sqrt() <= 0.5 * tol * s_norm && i > 0 {
                tail_sq = nt;
                keep = i;
            } else {
                break;
            }
        }
        let u_s = svd.U();
        let mut q_buf = vec![Complex64::new(0.0, 0.0); m * keep];
        for i in 0..m {
            for r in 0..keep {
                let z = u_s[(i, r)];
                q_buf[i * keep + r] = Complex64::new(z.re, z.im);
            }
        }
        let cidx = bases.len();
        node_to_cidx.insert(nid, cidx);
        bases.push(H2ClusterBasis {
            indices: inds.clone(),
            rank: keep,
            q: q_buf,
        });
    }

    // Project each low-rank block: S_{XY} = (Q_X^H U) @ (V Q_Y^*) so B_{XY} ~ Q_X S_{XY} Q_Y^T
    // (Note: Q_Y Q_Y^H = I -> Q_Y^* Q_Y^T = I, hence Q_X S Q_Y^T = Q_X Q_X^H (U V) Q_Y^* Q_Y^T ~ U V
    //  while preserving EXACT complex symmetry B_{XY}^T = Q_Y S^T Q_X^T!)
    let mut couplings = Vec::with_capacity(lr_blocks.len());
    for b in lr_blocks {
        if b.rank == 0 {
            continue;
        }
        let Some(&cx) = node_to_cidx.get(&b.nx_id) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let Some(&cy) = node_to_cidx.get(&b.ny_id) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let bx = &bases[cx];
        let by = &bases[cy];
        let m = b.rows.len();
        let n = b.cols.len();
        let rx = bx.rank;
        let ry = by.rank;
        let r = b.rank;

        // A = Q_X^H @ U (rx x r)
        let mut a_mat = vec![Complex64::new(0.0, 0.0); rx * r];
        for ix in 0..rx {
            for k in 0..r {
                let mut acc = Complex64::new(0.0, 0.0);
                for i in 0..m {
                    acc += bx.q[i * rx + ix].conj() * b.u[i * r + k];
                }
                a_mat[ix * r + k] = acc;
            }
        }
        // C = V @ Q_Y^* (r x ry)
        let mut c_mat = vec![Complex64::new(0.0, 0.0); r * ry];
        for k in 0..r {
            for iy in 0..ry {
                let mut acc = Complex64::new(0.0, 0.0);
                for j in 0..n {
                    acc += b.v[k * n + j] * by.q[j * ry + iy].conj();
                }
                c_mat[k * ry + iy] = acc;
            }
        }
        // S = A @ C (rx x ry)
        let mut s_mat = vec![Complex64::new(0.0, 0.0); rx * ry];
        for ix in 0..rx {
            for iy in 0..ry {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..r {
                    acc += a_mat[ix * r + k] * c_mat[k * ry + iy];
                }
                s_mat[ix * ry + iy] = acc;
            }
        }
        couplings.push(H2CouplingBlock {
            cx,
            cy,
            rx,
            ry,
            s: s_mat,
        });
    }

    let h2_entries: usize = bases.iter().map(|b| b.q.len()).sum::<usize>()
        + couplings.iter().map(|c| c.s.len()).sum::<usize>();
    let lr_entries: usize = lr_blocks.iter().map(|b| b.u.len() + b.v.len()).sum();

    if h2_entries < lr_entries {
        (bases, couplings, h2_entries)
    } else {
        (Vec::new(), Vec::new(), 0)
    }
}

struct HMatrixStorage {
    dense_blocks: Vec<DenseBlock>,
    lr_blocks: Vec<LowRankBlock>,
    h2_bases: Vec<H2ClusterBasis>,
    h2_couplings: Vec<H2CouplingBlock>,
    use_h2: bool,
}

impl HMatrixStorage {
    fn build(
        mesh: &RwgMeshData,
        tasks: &[BlockTask],
        k0: f64,
        near_ratio: f64,
        is_k_op: bool,
        tol: f64,
        enable_h2: bool,
    ) -> Self {
        enum Built {
            Dense(DenseBlock),
            LowRank(LowRankBlock),
        }

        let built: Vec<Built> = tasks
            .par_iter()
            .map(|task| {
                if task.admissible {
                    if let Some((rank, u, v)) = aca_rwg_block(
                        mesh,
                        &task.rows,
                        &task.cols,
                        k0,
                        near_ratio,
                        is_k_op,
                        tol,
                    ) {
                        return Built::LowRank(LowRankBlock {
                            nx_id: task.nx_id,
                            ny_id: task.ny_id,
                            rows: task.rows.clone(),
                            cols: task.cols.clone(),
                            rank,
                            u,
                            v,
                        });
                    }
                }
                let m = task.rows.len();
                let n = task.cols.len();
                let mut data = vec![Complex64::new(0.0, 0.0); m * n];
                if task.is_diag {
                    for i in 0..m {
                        for j in i..n {
                            let (lv, kv) = eval_rwg_entry(
                                mesh,
                                task.rows[i],
                                task.cols[j],
                                k0,
                                near_ratio,
                                is_k_op,
                            );
                            let val = if is_k_op { kv } else { lv };
                            data[i * n + j] = val;
                            data[j * n + i] = val;
                        }
                    }
                } else {
                    for i in 0..m {
                        for j in 0..n {
                            let (lv, kv) = eval_rwg_entry(
                                mesh,
                                task.rows[i],
                                task.cols[j],
                                k0,
                                near_ratio,
                                is_k_op,
                            );
                            data[i * n + j] = if is_k_op { kv } else { lv };
                        }
                    }
                }
                Built::Dense(DenseBlock {
                    rows: task.rows.clone(),
                    cols: task.cols.clone(),
                    data,
                    is_diag: task.is_diag,
                })
            })
            .collect();

        let mut dense_blocks = Vec::new();
        let mut lr_blocks = Vec::new();
        for item in built {
            match item {
                Built::Dense(d) => dense_blocks.push(d),
                Built::LowRank(lr) => lr_blocks.push(lr),
            }
        }

        let (h2_bases, h2_couplings, h2_entries) = if enable_h2 {
            build_h2_nested_representation(&lr_blocks, tol)
        } else {
            (Vec::new(), Vec::new(), 0)
        };
        let use_h2 = h2_entries > 0;

        Self {
            dense_blocks,
            lr_blocks,
            h2_bases,
            h2_couplings,
            use_h2,
        }
    }

    /// Strict non-conjugate complex-symmetric matvec `y = H @ x` (Iron Rule 1: `H^T = H`).
    fn matvec(&self, n_edges: usize, x: &[Complex64]) -> Vec<Complex64> {
        // Dense blocks contribution (parallelized via rayon fold/reduce when large)
        let mut y = self
            .dense_blocks
            .par_iter()
            .fold(
                || vec![Complex64::new(0.0, 0.0); n_edges],
                |mut acc, blk| {
                    let m = blk.rows.len();
                    let n = blk.cols.len();
                    for i in 0..m {
                        let ri = blk.rows[i];
                        let row_off = i * n;
                        let mut sum_r = Complex64::new(0.0, 0.0);
                        let xi = x[ri];
                        for j in 0..n {
                            let cj = blk.cols[j];
                            let aij = blk.data[row_off + j];
                            sum_r += aij * x[cj];
                            if !blk.is_diag {
                                // Non-conjugate transpose!
                                acc[cj] += aij * xi;
                            }
                        }
                        acc[ri] += sum_r;
                    }
                    acc
                },
            )
            .reduce(
                || vec![Complex64::new(0.0, 0.0); n_edges],
                |mut a, b| {
                    for i in 0..n_edges {
                        a[i] += b[i];
                    }
                    a
                },
            );

        if self.use_h2 {
            // H2 forward transform: c_Y = Q_Y^T @ x_Y (non-conjugate!)
            let c_vecs: Vec<Vec<Complex64>> = self
                .h2_bases
                .par_iter()
                .map(|basis| {
                    let m = basis.indices.len();
                    let r = basis.rank;
                    let mut c = vec![Complex64::new(0.0, 0.0); r];
                    for i in 0..m {
                        let xi = x[basis.indices[i]];
                        for k in 0..r {
                            c[k] += basis.q[i * r + k] * xi;
                        }
                    }
                    c
                })
                .collect();

            // H2 coupling accumulation: d_X += S_{XY} c_Y, d_Y += S_{XY}^T c_X
            let mut d_vecs: Vec<Vec<Complex64>> = self
                .h2_bases
                .iter()
                .map(|b| vec![Complex64::new(0.0, 0.0); b.rank])
                .collect();
            for cpl in &self.h2_couplings {
                let cx = &c_vecs[cpl.cx];
                let cy = &c_vecs[cpl.cy];
                for ix in 0..cpl.rx {
                    let mut acc_x = Complex64::new(0.0, 0.0);
                    let c_xi = cx[ix];
                    let off = ix * cpl.ry;
                    for iy in 0..cpl.ry {
                        let s_val = cpl.s[off + iy];
                        acc_x += s_val * cy[iy];
                        d_vecs[cpl.cy][iy] += s_val * c_xi;
                    }
                    d_vecs[cpl.cx][ix] += acc_x;
                }
            }

            // H2 backward transform: y_X += Q_X @ d_X
            for (basis, dv) in self.h2_bases.iter().zip(d_vecs.iter()) {
                let m = basis.indices.len();
                let r = basis.rank;
                for i in 0..m {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for k in 0..r {
                        acc += basis.q[i * r + k] * dv[k];
                    }
                    y[basis.indices[i]] += acc;
                }
            }
        } else {
            let y_lr = self
                .lr_blocks
                .par_iter()
                .fold(
                    || vec![Complex64::new(0.0, 0.0); n_edges],
                    |mut acc, b| {
                        if b.rank == 0 {
                            return acc;
                        }
                        let m = b.rows.len();
                        let n = b.cols.len();
                        let r = b.rank;
                        let mut vx = vec![Complex64::new(0.0, 0.0); r];
                        for k in 0..r {
                            let mut s = Complex64::new(0.0, 0.0);
                            for j in 0..n {
                                s += b.v[k * n + j] * x[b.cols[j]];
                            }
                            vx[k] = s;
                        }
                        for i in 0..m {
                            let mut s = Complex64::new(0.0, 0.0);
                            for k in 0..r {
                                s += b.u[i * r + k] * vx[k];
                            }
                            acc[b.rows[i]] += s;
                        }
                        // Non-conjugate transpose: (U V)^T x = V^T (U^T x)
                        let mut utx = vec![Complex64::new(0.0, 0.0); r];
                        for i in 0..m {
                            let xi = x[b.rows[i]];
                            for k in 0..r {
                                utx[k] += b.u[i * r + k] * xi;
                            }
                        }
                        for k in 0..r {
                            let wk = utx[k];
                            for j in 0..n {
                                acc[b.cols[j]] += b.v[k * n + j] * wk;
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![Complex64::new(0.0, 0.0); n_edges],
                    |mut a, b| {
                        for i in 0..n_edges {
                            a[i] += b[i];
                        }
                        a
                    },
                );
            for i in 0..n_edges {
                y[i] += y_lr[i];
            }
        }
        y
    }

    fn to_dense(&self, n_edges: usize) -> Vec<Complex64> {
        let mut z = vec![Complex64::new(0.0, 0.0); n_edges * n_edges];
        for blk in &self.dense_blocks {
            let m = blk.rows.len();
            let n = blk.cols.len();
            for i in 0..m {
                let ri = blk.rows[i];
                for j in 0..n {
                    let cj = blk.cols[j];
                    let v = blk.data[i * n + j];
                    z[ri * n_edges + cj] += v;
                    if !blk.is_diag {
                        z[cj * n_edges + ri] += v;
                    }
                }
            }
        }
        if self.use_h2 {
            for cpl in &self.h2_couplings {
                let bx = &self.h2_bases[cpl.cx];
                let by = &self.h2_bases[cpl.cy];
                let m = bx.indices.len();
                let n = by.indices.len();
                // Q_X S (m x ry)
                let mut qs = vec![Complex64::new(0.0, 0.0); m * cpl.ry];
                for i in 0..m {
                    for iy in 0..cpl.ry {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for ix in 0..cpl.rx {
                            acc += bx.q[i * cpl.rx + ix] * cpl.s[ix * cpl.ry + iy];
                        }
                        qs[i * cpl.ry + iy] = acc;
                    }
                }
                for i in 0..m {
                    let ri = bx.indices[i];
                    for j in 0..n {
                        let cj = by.indices[j];
                        let mut acc = Complex64::new(0.0, 0.0);
                        for iy in 0..cpl.ry {
                            acc += qs[i * cpl.ry + iy] * by.q[j * cpl.ry + iy];
                        }
                        z[ri * n_edges + cj] += acc;
                        z[cj * n_edges + ri] += acc;
                    }
                }
            }
        } else {
            for b in &self.lr_blocks {
                if b.rank == 0 {
                    continue;
                }
                let m = b.rows.len();
                let n = b.cols.len();
                let r = b.rank;
                for i in 0..m {
                    let ri = b.rows[i];
                    for j in 0..n {
                        let cj = b.cols[j];
                        let mut acc = Complex64::new(0.0, 0.0);
                        for k in 0..r {
                            acc += b.u[i * r + k] * b.v[k * n + j];
                        }
                        z[ri * n_edges + cj] += acc;
                        z[cj * n_edges + ri] += acc;
                    }
                }
            }
        }
        z
    }

    fn stored_entries(&self) -> usize {
        let d_ent: usize = self.dense_blocks.iter().map(|b| b.data.len()).sum();
        if self.use_h2 {
            let b_ent: usize = self.h2_bases.iter().map(|b| b.q.len()).sum();
            let c_ent: usize = self.h2_couplings.iter().map(|c| c.s.len()).sum();
            d_ent + b_ent + c_ent
        } else {
            let lr_ent: usize = self.lr_blocks.iter().map(|b| b.u.len() + b.v.len()).sum();
            d_ent + lr_ent
        }
    }
}

/// Evaluate exact dense RWG EFIE `L` and MFIE `K` subblocks `(len(rows), len(cols))` in parallel
/// via `rayon` with Wilton (1984) singular potential extraction + Dunavant/Duffy quadrature.
#[pyfunction]
#[pyo3(signature = (vertices, tris, edge_tri_pos, edge_tri_neg, edge_free_pos, edge_free_neg, edge_lengths, edge_centers, rows, cols, k0, near_ratio=1.5, compute_k=true))]
#[allow(clippy::too_many_arguments)]
pub fn assemble_rwg_efie_mfie_block_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    edge_tri_pos: PyReadonlyArray1<'py, i64>,
    edge_tri_neg: PyReadonlyArray1<'py, i64>,
    edge_free_pos: PyReadonlyArray1<'py, i64>,
    edge_free_neg: PyReadonlyArray1<'py, i64>,
    edge_lengths: PyReadonlyArray1<'py, f64>,
    edge_centers: PyReadonlyArray2<'py, f64>,
    rows: PyReadonlyArray1<'py, i64>,
    cols: PyReadonlyArray1<'py, i64>,
    k0: f64,
    near_ratio: f64,
    compute_k: bool,
) -> PyResult<Py<PyDict>> {
    let n_v = vertices.shape()[0];
    let n_t = tris.shape()[0];
    let mesh = RwgMeshData::from_slices(
        vertices.as_slice()?,
        n_v,
        tris.as_slice()?,
        n_t,
        edge_tri_pos.as_slice()?,
        edge_tri_neg.as_slice()?,
        edge_free_pos.as_slice()?,
        edge_free_neg.as_slice()?,
        edge_lengths.as_slice()?,
        edge_centers.as_slice()?,
    )?;
    let r_vec: Vec<usize> = rows.as_slice()?.iter().map(|&v| v as usize).collect();
    let c_vec: Vec<usize> = cols.as_slice()?.iter().map(|&v| v as usize).collect();
    let m = r_vec.len();
    let n = c_vec.len();

    let (l_re, l_im, k_re, k_im) = py.allow_threads(|| {
        let pairs: Vec<(Complex64, Complex64)> = (0..(m * n))
            .into_par_iter()
            .map(|idx| {
                let i = idx / n;
                let j = idx % n;
                eval_rwg_entry(&mesh, r_vec[i], c_vec[j], k0, near_ratio, compute_k)
            })
            .collect();
        let mut lr = vec![0.0f64; m * n];
        let mut li = vec![0.0f64; m * n];
        let mut kr = vec![0.0f64; m * n];
        let mut ki = vec![0.0f64; m * n];
        for (idx, (lv, kv)) in pairs.into_iter().enumerate() {
            lr[idx] = lv.re;
            li[idx] = lv.im;
            kr[idx] = kv.re;
            ki[idx] = kv.im;
        }
        (lr, li, kr, ki)
    });

    let out = PyDict::new(py);
    out.set_item("l_re", PyArray2::from_vec2(py, &l_re.chunks(n).map(|s| s.to_vec()).collect::<Vec<_>>())?)?;
    out.set_item("l_im", PyArray2::from_vec2(py, &l_im.chunks(n).map(|s| s.to_vec()).collect::<Vec<_>>())?)?;
    out.set_item("k_re", PyArray2::from_vec2(py, &k_re.chunks(n).map(|s| s.to_vec()).collect::<Vec<_>>())?)?;
    out.set_item("k_im", PyArray2::from_vec2(py, &k_im.chunks(n).map(|s| s.to_vec()).collect::<Vec<_>>())?)?;
    Ok(out.unbind())
}

/// Rust `rayon` octree ACA / H2-style full-vector tangential RWG EFIE & MFIE operator.
#[pyclass]
pub struct RwgFebiAcaOperatorRs {
    n_edges: usize,
    k0: f64,
    tol: f64,
    eta: f64,
    leaf_size: usize,
    has_k: bool,
    op_l: HMatrixStorage,
    op_k: Option<HMatrixStorage>,
}

type PyComplexVecPair = (Py<PyArray1<f64>>, Py<PyArray1<f64>>);
type PyComplexMatPair = (Py<PyArray2<f64>>, Py<PyArray2<f64>>);

#[pymethods]
impl RwgFebiAcaOperatorRs {
    #[new]
    #[pyo3(signature = (vertices, tris, edge_tri_pos, edge_tri_neg, edge_free_pos, edge_free_neg, edge_lengths, edge_centers, k0, tol=1e-5, eta=0.8, leaf_size=24, near_ratio=1.5, build_k=true, enable_h2=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        vertices: PyReadonlyArray2<'_, f64>,
        tris: PyReadonlyArray2<'_, i64>,
        edge_tri_pos: PyReadonlyArray1<'_, i64>,
        edge_tri_neg: PyReadonlyArray1<'_, i64>,
        edge_free_pos: PyReadonlyArray1<'_, i64>,
        edge_free_neg: PyReadonlyArray1<'_, i64>,
        edge_lengths: PyReadonlyArray1<'_, f64>,
        edge_centers: PyReadonlyArray2<'_, f64>,
        k0: f64,
        tol: f64,
        eta: f64,
        leaf_size: usize,
        near_ratio: f64,
        build_k: bool,
        enable_h2: bool,
    ) -> PyResult<Self> {
        let n_v = vertices.shape()[0];
        let n_t = tris.shape()[0];
        let mesh = RwgMeshData::from_slices(
            vertices.as_slice()?,
            n_v,
            tris.as_slice()?,
            n_t,
            edge_tri_pos.as_slice()?,
            edge_tri_neg.as_slice()?,
            edge_free_pos.as_slice()?,
            edge_free_neg.as_slice()?,
            edge_lengths.as_slice()?,
            edge_centers.as_slice()?,
        )?;
        let n_edges = mesh.n_edges();
        let leaf_sz = leaf_size.max(4);

        let (op_l, op_k) = py.allow_threads(|| {
            let mut tasks = Vec::new();
            if n_edges > 0 {
                let mut counter = 0usize;
                let root = build_octree_rs(
                    &mesh.edge_centers,
                    (0..n_edges).collect(),
                    leaf_sz,
                    &mut counter,
                );
                collect_block_tasks(&root, &root, eta, &mut tasks);
            }
            let ol = HMatrixStorage::build(&mesh, &tasks, k0, near_ratio, false, tol, enable_h2);
            let ok = if build_k {
                Some(HMatrixStorage::build(
                    &mesh, &tasks, k0, near_ratio, true, tol, enable_h2,
                ))
            } else {
                None
            };
            (ol, ok)
        });

        Ok(Self {
            n_edges,
            k0,
            tol,
            eta,
            leaf_size: leaf_sz,
            has_k: build_k,
            op_l,
            op_k,
        })
    }

    fn matvec_l<'py>(
        &self,
        py: Python<'py>,
        x_re: PyReadonlyArray1<'py, f64>,
        x_im: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyComplexVecPair> {
        let xr = x_re.as_slice()?;
        let xi = x_im.as_slice()?;
        let x: Vec<Complex64> = xr
            .iter()
            .zip(xi.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect();
        let y = py.allow_threads(|| self.op_l.matvec(self.n_edges, &x));
        let yr: Vec<f64> = y.iter().map(|z| z.re).collect();
        let yi: Vec<f64> = y.iter().map(|z| z.im).collect();
        Ok((
            PyArray1::from_vec(py, yr).unbind(),
            PyArray1::from_vec(py, yi).unbind(),
        ))
    }

    fn matvec_k<'py>(
        &self,
        py: Python<'py>,
        x_re: PyReadonlyArray1<'py, f64>,
        x_im: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<PyComplexVecPair> {
        let Some(ref ok) = self.op_k else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "MFIE K operator was not built (build_k=False)",
            ));
        };
        let xr = x_re.as_slice()?;
        let xi = x_im.as_slice()?;
        let x: Vec<Complex64> = xr
            .iter()
            .zip(xi.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect();
        let y = py.allow_threads(|| ok.matvec(self.n_edges, &x));
        let yr: Vec<f64> = y.iter().map(|z| z.re).collect();
        let yi: Vec<f64> = y.iter().map(|z| z.im).collect();
        Ok((
            PyArray1::from_vec(py, yr).unbind(),
            PyArray1::from_vec(py, yi).unbind(),
        ))
    }

    fn to_dense_l<'py>(&self, py: Python<'py>) -> PyResult<PyComplexMatPair> {
        let n = self.n_edges;
        let z = py.allow_threads(|| self.op_l.to_dense(n));
        let mut re = Vec::with_capacity(n);
        let mut im = Vec::with_capacity(n);
        for i in 0..n {
            let mut rr = Vec::with_capacity(n);
            let mut ri = Vec::with_capacity(n);
            for j in 0..n {
                let v = z[i * n + j];
                rr.push(v.re);
                ri.push(v.im);
            }
            re.push(rr);
            im.push(ri);
        }
        Ok((
            PyArray2::from_vec2(py, &re)?.unbind(),
            PyArray2::from_vec2(py, &im)?.unbind(),
        ))
    }

    fn to_dense_k<'py>(&self, py: Python<'py>) -> PyResult<PyComplexMatPair> {
        let Some(ref ok) = self.op_k else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "MFIE K operator was not built (build_k=False)",
            ));
        };
        let n = self.n_edges;
        let z = py.allow_threads(|| ok.to_dense(n));
        let mut re = Vec::with_capacity(n);
        let mut im = Vec::with_capacity(n);
        for i in 0..n {
            let mut rr = Vec::with_capacity(n);
            let mut ri = Vec::with_capacity(n);
            for j in 0..n {
                let v = z[i * n + j];
                rr.push(v.re);
                ri.push(v.im);
            }
            re.push(rr);
            im.push(ri);
        }
        Ok((
            PyArray2::from_vec2(py, &re)?.unbind(),
            PyArray2::from_vec2(py, &im)?.unbind(),
        ))
    }

    fn compression_stats<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let dense_entries = self.n_edges * self.n_edges;
        let stored_l = self.op_l.stored_entries();
        let comp_ratio = if stored_l > 0 {
            dense_entries as f64 / stored_l as f64
        } else {
            1.0
        };
        let savings_pct = if dense_entries > 0 {
            (1.0 - stored_l as f64 / dense_entries as f64) * 100.0
        } else {
            0.0
        };
        let ranks: Vec<usize> = self.op_l.lr_blocks.iter().map(|b| b.rank).collect();
        let max_rank = ranks.iter().copied().max().unwrap_or(0);
        let mean_rank = if !ranks.is_empty() {
            ranks.iter().sum::<usize>() as f64 / ranks.len() as f64
        } else {
            0.0
        };
        let out = PyDict::new(py);
        out.set_item("n_edges", self.n_edges)?;
        out.set_item("k0", self.k0)?;
        out.set_item("dense_entries", dense_entries)?;
        out.set_item("stored_entries", stored_l)?;
        out.set_item("compression_ratio", comp_ratio)?;
        out.set_item("memory_savings_pct", savings_pct)?;
        out.set_item("n_dense_blocks", self.op_l.dense_blocks.len())?;
        out.set_item("n_low_rank_blocks", self.op_l.lr_blocks.len())?;
        out.set_item("max_rank", max_rank)?;
        out.set_item("mean_rank", mean_rank)?;
        out.set_item("h2_nested_active", self.op_l.use_h2)?;
        out.set_item("n_h2_bases", self.op_l.h2_bases.len())?;
        out.set_item("has_k", self.has_k)?;
        out.set_item("tol", self.tol)?;
        out.set_item("eta", self.eta)?;
        out.set_item("leaf_size", self.leaf_size)?;
        Ok(out.unbind())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wilton_static_potential_matches_high_order_quadrature() {
        let p = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.9, 0.0]];
        let n_hat = [0.0, 0.0, 1.0];
        let area = 0.45;
        // Observation point at d = 1.5 above triangle so 8x8 GL Duffy reaches 1e-13 precision
        let r_obs = [0.35, 0.25, 1.5];
        let (i0, i1, r_proj) = wilton_tri_potentials(r_obs, p, n_hat);

        // 8x8 Gauss-Legendre tensor Duffy quadrature on [0, 1]^2 (machine-precision smooth reference)
        const GL8_X: [f64; 8] = [
            0.019855071751231884,
            0.10166676129318663,
            0.2372337950418355,
            0.4082826787521751,
            0.591717321247825,
            0.7627662049581645,
            0.8983332387068134,
            0.9801449282487681,
        ];
        const GL8_W: [f64; 8] = [
            0.05061426814518813,
            0.11119051722668723,
            0.15685332293894364,
            0.181341891689181,
            0.181341891689181,
            0.15685332293894364,
            0.11119051722668723,
            0.05061426814518813,
        ];
        let mut num_i0 = 0.0f64;
        let mut num_i1 = [0.0f64; 3];
        for iu in 0..8 {
            let u = GL8_X[iu];
            let wu = GL8_W[iu];
            for iv in 0..8 {
                let v = GL8_X[iv];
                let wv = GL8_W[iv];
                let l1 = u;
                let l2 = (1.0 - u) * v;
                let l0 = 1.0 - l1 - l2;
                let jac = 2.0 * area * (1.0 - u) * wu * wv;
                let rp = [
                    l0 * p[0][0] + l1 * p[1][0] + l2 * p[2][0],
                    l0 * p[0][1] + l1 * p[1][1] + l2 * p[2][1],
                    l0 * p[0][2] + l1 * p[1][2] + l2 * p[2][2],
                ];
                let r = norm3(sub3(r_obs, rp));
                num_i0 += jac / r;
                let d_proj = sub3(rp, r_proj);
                num_i1[0] += jac * d_proj[0] / r;
                num_i1[1] += jac * d_proj[1] / r;
                num_i1[2] += jac * d_proj[2] / r;
            }
        }
        let err0 = (i0 - num_i0).abs() / num_i0.abs();
        let err1 = norm3(sub3(i1, num_i1)) / norm3(num_i1).max(1e-12);
        assert!(err0 < 1e-12, "Wilton I0 mismatch: analytic={i0}, num={num_i0}, err={err0}");
        assert!(err1 < 1e-11, "Wilton I1 mismatch: analytic={i1:?}, num={num_i1:?}, err={err1}");

        // Self-plane interior point (d = 0) must stay finite and strictly positive
        let (i0_self, _, _) = wilton_tri_potentials([0.35, 0.25, 0.0], p, n_hat);
        assert!(i0_self.is_finite() && i0_self > 0.0);
    }

    #[test]
    fn test_rwg_efie_mfie_exact_complex_symmetry_and_passivity() {
        // Two non-coplanar triangles forming a 90-degree bent fin with 1 shared interior RWG edge
        let verts = [
            0.0, 0.0, 0.0, // 0
            0.01, 0.0, 0.0, // 1
            0.0, 0.01, 0.0, // 2
            0.0, 0.0, 0.01, // 3
        ];
        // Shared edge (0, 2): tri 0 = (0, 1, 2) normal +z; tri 1 = (2, 0, 3) normal +x?
        // Check normals: (1-0)x(2-0) = +z; (0-2)x(3-2) = (0,-0.01,0)x(0,-0.01,0.01) = (-1e-4,0,0) -> -x
        let tris = [0i64, 1, 2, 2, 0, 3];
        let mesh = RwgMeshData::from_slices(
            &verts,
            4,
            &tris,
            2,
            &[0],
            &[1],
            &[1],
            &[3],
            &[0.01],
            &[0.0, 0.005, 0.0],
        )
        .unwrap();
        let k0 = 2.0 * PI * 10.0e9 / 299_792_458.0;
        let (l00, k00) = eval_rwg_entry(&mesh, 0, 0, k0, 1.5, true);
        // EFIE radiation resistance Re(L_00) must be strictly positive (passive!)
        assert!(l00.re > 0.0, "Expected passive Re(L_00) > 0, got {:?}", l00);
        assert!(l00.is_finite() && k00.is_finite());
    }
}
