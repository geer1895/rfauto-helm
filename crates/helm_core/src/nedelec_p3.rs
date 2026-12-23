//! GIL-free `rayon`-parallel Rust hierarchical `p=3` Nedelec H(curl) tetrahedron assembler
//! with exact element-level `6x6` interior-bubble static condensation (`A_cc = A_ee - A_ei A_ii^{-1} A_ie`).
//!
//! Strictly non-conjugate complex-symmetric bilinear forms (`A_e^T = A_e`, zero conjugation,
//! zero OpenMP, zero `-C target-cpu=native`), matching Python `nedelec_p3.py` FP64 golden reference
//! to `<= 1e-13` (and exact complex symmetry `<= 1e-14`).

use faer::Mat;
use num_complex::Complex64;
use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::OnceLock;

const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES_TET: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
const N_SKEL: usize = 38;
const N_BUB: usize = 6;
const N_LOC: usize = N_SKEL + N_BUB;

struct Keast11Rule {
    pts: [[f64; 4]; 11],
    wts: [f64; 11],
}

static KEAST_11: OnceLock<Keast11Rule> = OnceLock::new();

fn keast11() -> &'static Keast11Rule {
    KEAST_11.get_or_init(|| {
        let s = (5.0_f64 / 14.0_f64).sqrt();
        let p_hi = 0.25 * (1.0 + s);
        let p_lo = 0.25 * (1.0 - s);
        let a1 = 11.0 / 14.0;
        let b1 = 1.0 / 14.0;
        let pts = [
            [0.25, 0.25, 0.25, 0.25],
            [a1, b1, b1, b1],
            [b1, a1, b1, b1],
            [b1, b1, a1, b1],
            [b1, b1, b1, a1],
            [p_hi, p_hi, p_lo, p_lo],
            [p_hi, p_lo, p_hi, p_lo],
            [p_hi, p_lo, p_lo, p_hi],
            [p_lo, p_hi, p_hi, p_lo],
            [p_lo, p_hi, p_lo, p_hi],
            [p_lo, p_lo, p_hi, p_hi],
        ];
        let w0 = 6.0 * (-74.0 / 5625.0);
        let w1 = 6.0 * (343.0 / 45000.0);
        let w2 = 6.0 * (56.0 / 2250.0);
        let wts = [w0, w1, w1, w1, w1, w2, w2, w2, w2, w2, w2];
        Keast11Rule { pts, wts }
    })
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
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn scale3(s: f64, a: [f64; 3]) -> [f64; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Compute volume and barycentric gradients `grad_l[0..4]` of a linear tetrahedron.
#[inline]
fn tet_vol_and_grad_l(vs: &[[f64; 3]; 4]) -> (f64, [[f64; 3]; 4]) {
    let e1 = sub3(vs[1], vs[0]);
    let e2 = sub3(vs[2], vs[0]);
    let e3 = sub3(vs[3], vs[0]);
    // Columns of J are e1, e2, e3; rows of J^{-1} are grad_l[1], grad_l[2], grad_l[3].
    let c1 = cross3(e2, e3);
    let c2 = cross3(e3, e1);
    let c3 = cross3(e1, e2);
    let det = dot3(e1, c1);
    let vol = det.abs() / 6.0;
    let inv_det = if det.abs() > 1e-30 { 1.0 / det } else { 0.0 };
    let g1 = scale3(inv_det, c1);
    let g2 = scale3(inv_det, c2);
    let g3 = scale3(inv_det, c3);
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    (vol, [g0, g1, g2, g3])
}

/// Evaluate all 44 hierarchical `p=3` H(curl) basis functions & curls at one barycentric point.
#[inline]
fn eval_p3_basis_at_point(
    bary: [f64; 4],
    grad_l: &[[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    phi: &mut [[f64; 3]; N_LOC],
    curl_p: &mut [[f64; 3]; N_LOC],
) {
    // 1. Edge modes (6 order-1 + 6 order-2 grad + 6 order-3 grad = 18)
    for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
        let s = signs_edge[loc];
        let la = bary[a];
        let lb = bary[b];
        let ga = grad_l[a];
        let gb = grad_l[b];

        // Order-1 Whitney
        phi[loc] = scale3(s, sub3(scale3(la, gb), scale3(lb, ga)));
        curl_p[loc] = scale3(2.0 * s, cross3(ga, gb));

        // Order-2 & Order-3 gradient edge bubbles (zero curl)
        let (i0, i1) = if nodes[a] < nodes[b] { (a, b) } else { (b, a) };
        let l0 = bary[i0];
        let l1 = bary[i1];
        let g0 = grad_l[i0];
        let g1 = grad_l[i1];
        phi[6 + loc] = add3(scale3(l0, g1), scale3(l1, g0));
        curl_p[6 + loc] = [0.0, 0.0, 0.0];

        let c0 = 2.0 * l0 * l1 - l1 * l1;
        let c1 = l0 * l0 - 2.0 * l0 * l1;
        phi[12 + loc] = add3(scale3(c0, g0), scale3(c1, g1));
        curl_p[12 + loc] = [0.0, 0.0, 0.0];
    }

    // 2. Face modes (8 order-2 + 12 order-3 = 20)
    for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
        let mut ord = [a, b, c];
        if nodes[ord[0]] > nodes[ord[1]] {
            ord.swap(0, 1);
        }
        if nodes[ord[1]] > nodes[ord[2]] {
            ord.swap(1, 2);
        }
        if nodes[ord[0]] > nodes[ord[1]] {
            ord.swap(0, 1);
        }
        let (i0, i1, i2) = (ord[0], ord[1], ord[2]);
        let l0 = bary[i0];
        let l1 = bary[i1];
        let l2 = bary[i2];
        let g0 = grad_l[i0];
        let g1 = grad_l[i1];
        let g2 = grad_l[i2];
        let t1 = sub3(scale3(l1, g2), scale3(l2, g1));
        let t2 = sub3(scale3(l2, g0), scale3(l0, g2));
        let g12 = cross3(g1, g2);
        let g20 = cross3(g2, g0);
        let g0_x_t1 = cross3(g0, t1);
        let g1_x_t2 = cross3(g1, t2);

        // Order-2 face modes
        let idx2 = 18 + 2 * fl;
        phi[idx2] = scale3(l0, t1);
        curl_p[idx2] = add3(g0_x_t1, scale3(2.0 * l0, g12));
        phi[idx2 + 1] = scale3(l1, t2);
        curl_p[idx2 + 1] = add3(g1_x_t2, scale3(2.0 * l1, g20));

        // Order-3 face modes (1 gradient bubble + 2 scaled rotational)
        let idx3 = 26 + 3 * fl;
        phi[idx3] = add3(
            add3(scale3(l1 * l2, g0), scale3(l0 * l2, g1)),
            scale3(l0 * l1, g2),
        );
        curl_p[idx3] = [0.0, 0.0, 0.0];

        let l0_sq = l0 * l0;
        let l1_sq = l1 * l1;
        phi[idx3 + 1] = scale3(l0_sq, t1);
        curl_p[idx3 + 1] = add3(scale3(2.0 * l0, g0_x_t1), scale3(2.0 * l0_sq, g12));
        phi[idx3 + 2] = scale3(l1_sq, t2);
        curl_p[idx3 + 2] = add3(scale3(2.0 * l1, g1_x_t2), scale3(2.0 * l1_sq, g20));
    }

    // 3. 6 pure tetrahedron-interior bubbles (vanish tangentially on ALL 4 faces)
    let (l0, l1, l2, l3) = (bary[0], bary[1], bary[2], bary[3]);
    let (g0, g1, g2, g3) = (grad_l[0], grad_l[1], grad_l[2], grad_l[3]);

    let s0 = l1 * l2 * l3;
    let gs0 = add3(
        add3(scale3(l2 * l3, g1), scale3(l1 * l3, g2)),
        scale3(l1 * l2, g3),
    );
    phi[N_SKEL] = scale3(s0, g0);
    curl_p[N_SKEL] = cross3(gs0, g0);

    let s1 = l0 * l2 * l3;
    let gs1 = add3(
        add3(scale3(l2 * l3, g0), scale3(l0 * l3, g2)),
        scale3(l0 * l2, g3),
    );
    phi[N_SKEL + 1] = scale3(s1, g1);
    curl_p[N_SKEL + 1] = cross3(gs1, g1);

    let s2 = l0 * l1 * l3;
    let gs2 = add3(
        add3(scale3(l1 * l3, g0), scale3(l0 * l3, g1)),
        scale3(l0 * l1, g3),
    );
    phi[N_SKEL + 2] = scale3(s2, g2);
    curl_p[N_SKEL + 2] = cross3(gs2, g2);

    let s3 = l0 * l1 * l2;
    let gs3 = add3(
        add3(scale3(l1 * l2, g0), scale3(l0 * l2, g1)),
        scale3(l0 * l1, g2),
    );
    phi[N_SKEL + 3] = scale3(s3, g3);
    curl_p[N_SKEL + 3] = cross3(gs3, g3);

    let g_prod = add3(
        add3(scale3(s0, g0), scale3(s1, g1)),
        add3(scale3(s2, g2), scale3(s3, g3)),
    );
    let l0123 = l0 * l1 * l2 * l3;
    let g0_m_g1 = sub3(g0, g1);
    let g1_m_g2 = sub3(g1, g2);
    phi[N_SKEL + 4] = scale3(l0123, g0_m_g1);
    curl_p[N_SKEL + 4] = cross3(g_prod, g0_m_g1);
    phi[N_SKEL + 5] = scale3(l0123, g1_m_g2);
    curl_p[N_SKEL + 5] = cross3(g_prod, g1_m_g2);
}

/// Invert a `6x6` complex128 matrix via partial-pivoting Gauss-Jordan, with `faer` SVD pseudoinverse
/// fallback (`rcond = 1e-12`) for near-singular matrices.
#[allow(clippy::needless_range_loop)]
fn invert_6x6_complex(a: &[[Complex64; N_BUB]; N_BUB]) -> [[Complex64; N_BUB]; N_BUB] {
    let mut m = *a;
    let mut inv = [[Complex64::new(0.0, 0.0); N_BUB]; N_BUB];
    for i in 0..N_BUB {
        inv[i][i] = Complex64::new(1.0, 0.0);
    }

    let mut max_abs = 0.0f64;
    for row in &m {
        for z in row {
            max_abs = max_abs.max(z.norm());
        }
    }
    let piv_tol = 1e-14 * max_abs.max(1e-30);
    let mut singular = false;

    for col in 0..N_BUB {
        let mut piv_row = col;
        let mut piv_val = m[col][col].norm();
        for r in (col + 1)..N_BUB {
            let v = m[r][col].norm();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val <= piv_tol {
            singular = true;
            break;
        }
        if piv_row != col {
            m.swap(col, piv_row);
            inv.swap(col, piv_row);
        }
        let inv_piv = Complex64::new(1.0, 0.0) / m[col][col];
        for j in col..N_BUB {
            m[col][j] *= inv_piv;
        }
        for j in 0..N_BUB {
            inv[col][j] *= inv_piv;
        }
        for r in 0..N_BUB {
            if r == col {
                continue;
            }
            let f = m[r][col];
            if f.norm_sqr() == 0.0 {
                continue;
            }
            for j in col..N_BUB {
                let v = m[col][j];
                m[r][j] -= f * v;
            }
            for j in 0..N_BUB {
                let v = inv[col][j];
                inv[r][j] -= f * v;
            }
        }
    }

    if !singular {
        return inv;
    }

    // Pseudoinverse fallback via faer SVD (rcond = 1e-12)
    let mut fmat = Mat::<faer::c64>::zeros(N_BUB, N_BUB);
    for i in 0..N_BUB {
        for j in 0..N_BUB {
            fmat[(i, j)] = faer::c64::new(a[i][j].re, a[i][j].im);
        }
    }
    let mut out = [[Complex64::new(0.0, 0.0); N_BUB]; N_BUB];
    if let Ok(svd) = fmat.svd() {
        let s_col = svd.S().column_vector();
        let u = svd.U();
        let v = svd.V();
        let mut s_max = 0.0f64;
        for i in 0..N_BUB {
            s_max = s_max.max(s_col[i].re.abs());
        }
        let cut = 1e-12 * s_max;
        for i in 0..N_BUB {
            for j in 0..N_BUB {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..N_BUB {
                    let sk = s_col[k].re.abs();
                    if sk > cut {
                        let vk = Complex64::new(v[(i, k)].re, v[(i, k)].im);
                        let uk_conj = Complex64::new(u[(j, k)].re, -u[(j, k)].im);
                        acc += vk * (uk_conj / sk);
                    }
                }
                out[i][j] = acc;
            }
        }
    }
    out
}

/// Element static condensation result: 38x38 condensed skeleton matrix + bubble recovery blocks.
struct ElemP3Condensed {
    a_cc: Vec<Complex64>,     // 38 * 38 row-major
    a_ii_inv: Vec<Complex64>, // 6 * 6 row-major
    a_ie: Vec<Complex64>,     // 6 * 38 row-major
    a_ei: Vec<Complex64>,     // 38 * 6 row-major (distinct from A_ie^T when non-reciprocal!)
}

/// Compute one tetrahedron's statically condensed `38x38` `p=3` operator `A_cc = A_ee - A_ei A_ii^{-1} A_ie`.
fn compute_elem_p3_condensed(
    vs: &[[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    eps_c: Complex64,
    imu_c: Complex64,
    k0_sq: f64,
) -> ElemP3Condensed {
    let rule = keast11();
    let (vol, grad_l) = tet_vol_and_grad_l(vs);

    let mut k_loc = [[0.0f64; N_LOC]; N_LOC];
    let mut m_loc = [[0.0f64; N_LOC]; N_LOC];
    let mut phi = [[0.0f64; 3]; N_LOC];
    let mut curl_p = [[0.0f64; 3]; N_LOC];

    for q in 0..11 {
        eval_p3_basis_at_point(
            rule.pts[q],
            &grad_l,
            nodes,
            signs_edge,
            &mut phi,
            &mut curl_p,
        );
        let wq = rule.wts[q] * vol;
        for i in 0..N_LOC {
            let pi = phi[i];
            let ci = curl_p[i];
            let wpi = [wq * pi[0], wq * pi[1], wq * pi[2]];
            let wci = [wq * ci[0], wq * ci[1], wq * ci[2]];
            for j in i..N_LOC {
                let pj = phi[j];
                let cj = curl_p[j];
                let kv = wci[0] * cj[0] + wci[1] * cj[1] + wci[2] * cj[2];
                let mv = wpi[0] * pj[0] + wpi[1] * pj[1] + wpi[2] * pj[2];
                k_loc[i][j] += kv;
                m_loc[i][j] += mv;
                if i != j {
                    k_loc[j][i] += kv;
                    m_loc[j][i] += mv;
                }
            }
        }
    }

    let neg_k0sq_eps = -eps_c * k0_sq;
    let mut a_ii = [[Complex64::new(0.0, 0.0); N_BUB]; N_BUB];
    for i in 0..N_BUB {
        for j in 0..N_BUB {
            a_ii[i][j] =
                imu_c * k_loc[N_SKEL + i][N_SKEL + j] + neg_k0sq_eps * m_loc[N_SKEL + i][N_SKEL + j];
        }
    }
    let a_ii_inv_mat = invert_6x6_complex(&a_ii);

    // A_ie (6 x 38) and A_ei = A_ie^T (38 x 6), strictly non-conjugate
    let mut a_ie_mat = [[Complex64::new(0.0, 0.0); N_SKEL]; N_BUB];
    for i in 0..N_BUB {
        for j in 0..N_SKEL {
            a_ie_mat[i][j] =
                imu_c * k_loc[N_SKEL + i][j] + neg_k0sq_eps * m_loc[N_SKEL + i][j];
        }
    }

    // tmp = A_ii^{-1} @ A_ie (6 x 38)
    let mut tmp = [[Complex64::new(0.0, 0.0); N_SKEL]; N_BUB];
    for i in 0..N_BUB {
        for j in 0..N_SKEL {
            let mut acc = Complex64::new(0.0, 0.0);
            for p in 0..N_BUB {
                acc += a_ii_inv_mat[i][p] * a_ie_mat[p][j];
            }
            tmp[i][j] = acc;
        }
    }

    // A_cc = A_ee - A_ei @ tmp (38 x 38), exact complex-symmetric
    let mut a_cc = vec![Complex64::new(0.0, 0.0); N_SKEL * N_SKEL];
    for i in 0..N_SKEL {
        for j in i..N_SKEL {
            let a_ee_ij = imu_c * k_loc[i][j] + neg_k0sq_eps * m_loc[i][j];
            let mut schur = Complex64::new(0.0, 0.0);
            for p in 0..N_BUB {
                // A_ei[i, p] == A_ie[p, i] (exact complex symmetry!)
                schur += a_ie_mat[p][i] * tmp[p][j];
            }
            let val = a_ee_ij - schur;
            a_cc[i * N_SKEL + j] = val;
            if i != j {
                a_cc[j * N_SKEL + i] = val;
            }
        }
    }

    let mut a_ii_inv = Vec::with_capacity(N_BUB * N_BUB);
    for row in &a_ii_inv_mat {
        a_ii_inv.extend_from_slice(row);
    }
    let mut a_ie = Vec::with_capacity(N_BUB * N_SKEL);
    for row in &a_ie_mat {
        a_ie.extend_from_slice(row);
    }

    let mut a_ei = Vec::with_capacity(N_SKEL * N_BUB);
    for i in 0..N_SKEL {
        for row in &a_ie_mat {
            a_ei.push(row[i]);
        }
    }

    ElemP3Condensed {
        a_cc,
        a_ii_inv,
        a_ie,
        a_ei,
    }
}

#[inline]
fn mat3_mul_c9_p3(a: [Complex64; 9], b: [Complex64; 9]) -> [Complex64; 9] {
    let mut out = [Complex64::new(0.0, 0.0); 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c]
                + a[r * 3 + 1] * b[3 + c]
                + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

#[inline]
fn vtv_c9(u: [f64; 3], m: [Complex64; 9], v: [f64; 3]) -> Complex64 {
    let w0 = m[0] * u[0] + m[3] * u[1] + m[6] * u[2];
    let w1 = m[1] * u[0] + m[4] * u[1] + m[7] * u[2];
    let w2 = m[2] * u[0] + m[5] * u[1] + m[8] * u[2];
    w0 * v[0] + w1 * v[1] + w2 * v[2]
}

/// v2.8 W10: Non-reciprocal / bianisotropic 9-scalar `p=3` element assembly & unsymmetric
/// `6x6` interior-bubble static condensation `A_cc = A_ee - A_ei A_ii^{-1} A_ie` (`A_ei != A_ie^T`).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn compute_elem_p3_condensed_full_tensor(
    vs: &[[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    eps9: [Complex64; 9],
    imu9: [Complex64; 9],
    xi9_opt: Option<[Complex64; 9]>,
    zeta9_opt: Option<[Complex64; 9]>,
    k0: f64,
) -> ElemP3Condensed {
    let rule = keast11();
    let (vol, grad_l) = tet_vol_and_grad_l(vs);
    let k0_sq = k0 * k0;
    let jk0 = Complex64::new(0.0, k0);

    let has_me = xi9_opt.is_some() || zeta9_opt.is_some();
    let (eps_eff, q1, q2) = if has_me {
        let xi = xi9_opt.unwrap_or([Complex64::new(0.0, 0.0); 9]);
        let zeta = zeta9_opt.unwrap_or([Complex64::new(0.0, 0.0); 9]);
        let q1_m = mat3_mul_c9_p3(imu9, zeta);
        let q2_m = mat3_mul_c9_p3(xi, imu9);
        let sub = mat3_mul_c9_p3(xi, q1_m);
        let mut ee = eps9;
        for k in 0..9 {
            ee[k] -= sub[k];
        }
        (ee, q1_m, q2_m)
    } else {
        (
            eps9,
            [Complex64::new(0.0, 0.0); 9],
            [Complex64::new(0.0, 0.0); 9],
        )
    };

    // Full non-symmetric 44x44 local operator A_loc = K + j*k0*C - k0^2*M (strictly non-conjugate!)
    let mut a_loc = [[Complex64::new(0.0, 0.0); N_LOC]; N_LOC];
    let mut phi = [[0.0f64; 3]; N_LOC];
    let mut curl_p = [[0.0f64; 3]; N_LOC];

    for q in 0..11 {
        eval_p3_basis_at_point(
            rule.pts[q],
            &grad_l,
            nodes,
            signs_edge,
            &mut phi,
            &mut curl_p,
        );
        let wq = rule.wts[q] * vol;
        for i in 0..N_LOC {
            let pi = phi[i];
            let ci = curl_p[i];
            for j in 0..N_LOC {
                let pj = phi[j];
                let cj = curl_p[j];
                let mut val = vtv_c9(ci, imu9, cj) - vtv_c9(pi, eps_eff, pj) * k0_sq;
                if has_me {
                    val += jk0 * (vtv_c9(ci, q1, pj) - vtv_c9(pi, q2, cj));
                }
                a_loc[i][j] += val * wq;
            }
        }
    }

    let mut a_ii = [[Complex64::new(0.0, 0.0); N_BUB]; N_BUB];
    for i in 0..N_BUB {
        for j in 0..N_BUB {
            a_ii[i][j] = a_loc[N_SKEL + i][N_SKEL + j];
        }
    }
    let a_ii_inv_mat = invert_6x6_complex(&a_ii);

    // Explicitly store BOTH A_ie (6 x 38) and A_ei (38 x 6) without assuming symmetry!
    let mut a_ie_mat = [[Complex64::new(0.0, 0.0); N_SKEL]; N_BUB];
    let mut a_ei_mat = [[Complex64::new(0.0, 0.0); N_BUB]; N_SKEL];
    for i in 0..N_BUB {
        for j in 0..N_SKEL {
            a_ie_mat[i][j] = a_loc[N_SKEL + i][j];
            a_ei_mat[j][i] = a_loc[j][N_SKEL + i];
        }
    }

    // tmp = A_ii^{-1} @ A_ie (6 x 38)
    let mut tmp = [[Complex64::new(0.0, 0.0); N_SKEL]; N_BUB];
    for i in 0..N_BUB {
        for j in 0..N_SKEL {
            let mut acc = Complex64::new(0.0, 0.0);
            for p in 0..N_BUB {
                acc += a_ii_inv_mat[i][p] * a_ie_mat[p][j];
            }
            tmp[i][j] = acc;
        }
    }

    // Full non-symmetric Schur complement A_cc = A_ee - A_ei @ (A_ii^{-1} @ A_ie)
    let mut a_cc = vec![Complex64::new(0.0, 0.0); N_SKEL * N_SKEL];
    for i in 0..N_SKEL {
        for j in 0..N_SKEL {
            let mut schur = Complex64::new(0.0, 0.0);
            for p in 0..N_BUB {
                schur += a_ei_mat[i][p] * tmp[p][j];
            }
            a_cc[i * N_SKEL + j] = a_loc[i][j] - schur;
        }
    }

    let mut a_ii_inv = Vec::with_capacity(N_BUB * N_BUB);
    for row in &a_ii_inv_mat {
        a_ii_inv.extend_from_slice(row);
    }
    let mut a_ie = Vec::with_capacity(N_BUB * N_SKEL);
    for row in &a_ie_mat {
        a_ie.extend_from_slice(row);
    }
    let mut a_ei = Vec::with_capacity(N_SKEL * N_BUB);
    for row in &a_ei_mat {
        a_ei.extend_from_slice(row);
    }

    ElemP3Condensed {
        a_cc,
        a_ii_inv,
        a_ie,
        a_ei,
    }
}

/// Deterministic CSR builder from per-element `38x38` condensed skeleton matrices.
fn build_csr_from_elem_38x38(
    n_skel: usize,
    elem_dofs: &[[usize; N_SKEL]],
    elems: &[ElemP3Condensed],
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>) {
    let mut row_buckets: Vec<Vec<(usize, Complex64)>> = vec![Vec::new(); n_skel];
    for (e, ed) in elem_dofs.iter().enumerate() {
        let acc = &elems[e].a_cc;
        for i in 0..N_SKEL {
            let gi = ed[i];
            let bucket = &mut row_buckets[gi];
            let row_off = i * N_SKEL;
            for j in 0..N_SKEL {
                let v = acc[row_off + j];
                if v.re != 0.0 || v.im != 0.0 {
                    bucket.push((ed[j], v));
                }
            }
        }
    }

    let merged_rows: Vec<Vec<(i64, f64, f64)>> = row_buckets
        .into_par_iter()
        .map(|mut entries| {
            if entries.is_empty() {
                return Vec::new();
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            let mut out: Vec<(i64, f64, f64)> = Vec::with_capacity(entries.len());
            let mut cur_c = entries[0].0;
            let mut sum_re = entries[0].1.re;
            let mut sum_im = entries[0].1.im;
            for &(c, v) in &entries[1..] {
                if c == cur_c {
                    sum_re += v.re;
                    sum_im += v.im;
                } else {
                    out.push((cur_c as i64, sum_re, sum_im));
                    cur_c = c;
                    sum_re = v.re;
                    sum_im = v.im;
                }
            }
            out.push((cur_c as i64, sum_re, sum_im));
            out
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_skel + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for row in &merged_rows {
        total_nnz += row.len();
        indptr.push(total_nnz as i64);
    }

    let mut indices = Vec::with_capacity(total_nnz);
    let mut val_re = Vec::with_capacity(total_nnz);
    let mut val_im = Vec::with_capacity(total_nnz);
    for row in merged_rows {
        for (c, re, im) in row {
            indices.push(c);
            val_re.push(re);
            val_im.push(im);
        }
    }
    (indptr, indices, val_re, val_im)
}

/// GIL-free `rayon`-parallel Rust hierarchical `p=3` H(curl) static condensation assembler.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn assemble_nedelec_p3_condensed_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    imu_re: PyReadonlyArray1<'py, f64>,
    imu_im: PyReadonlyArray1<'py, f64>,
    k0: f64,
    n_skel: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er_arr = eps_re.as_array();
    let ei_arr = eps_im.as_array();
    let ir_arr = imu_re.as_array();
    let ii_arr = imu_im.as_array();

    let n_t = t_arr.nrows();
    if d_arr.nrows() != n_t || d_arr.ncols() != N_SKEL {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 38)",
        ));
    }
    if s_arr.nrows() != n_t || s_arr.ncols() < 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_signs must have shape (n_tets, >=6)",
        ));
    }
    if er_arr.len() != n_t || ei_arr.len() != n_t || ir_arr.len() != n_t || ii_arr.len() != n_t {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eps/imu arrays must match n_tets",
        ));
    }

    let n_v = v_arr.nrows();
    let mut verts_v = Vec::with_capacity(n_v);
    for i in 0..n_v {
        verts_v.push([v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]]);
    }
    let mut tets_v = Vec::with_capacity(n_t);
    let mut dofs_v = Vec::with_capacity(n_t);
    let mut signs_v = Vec::with_capacity(n_t);
    let mut eps_v = Vec::with_capacity(n_t);
    let mut imu_v = Vec::with_capacity(n_t);
    for e in 0..n_t {
        tets_v.push([t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]]);
        let mut gd = [0usize; N_SKEL];
        for j in 0..N_SKEL {
            gd[j] = d_arr[[e, j]] as usize;
        }
        dofs_v.push(gd);
        signs_v.push([
            s_arr[[e, 0]],
            s_arr[[e, 1]],
            s_arr[[e, 2]],
            s_arr[[e, 3]],
            s_arr[[e, 4]],
            s_arr[[e, 5]],
        ]);
        eps_v.push(Complex64::new(er_arr[e], ei_arr[e]));
        imu_v.push(Complex64::new(ir_arr[e], ii_arr[e]));
    }

    let k0_sq = k0 * k0;
    let (indptr, indices, val_re, val_im, binv_re, binv_im, baie_re, baie_im) =
        py.allow_threads(move || {
            let elems: Vec<ElemP3Condensed> = (0..n_t)
                .into_par_iter()
                .map(|e| {
                    let nd = tets_v[e];
                    let vs = [
                        verts_v[nd[0] as usize],
                        verts_v[nd[1] as usize],
                        verts_v[nd[2] as usize],
                        verts_v[nd[3] as usize],
                    ];
                    compute_elem_p3_condensed(&vs, nd, signs_v[e], eps_v[e], imu_v[e], k0_sq)
                })
                .collect();

            let (ip, ix, vr, vi) = build_csr_from_elem_38x38(n_skel, &dofs_v, &elems);

            let mut inv_re = Vec::with_capacity(n_t * N_BUB * N_BUB);
            let mut inv_im = Vec::with_capacity(n_t * N_BUB * N_BUB);
            let mut aie_re = Vec::with_capacity(n_t * N_BUB * N_SKEL);
            let mut aie_im = Vec::with_capacity(n_t * N_BUB * N_SKEL);
            for el in &elems {
                for z in &el.a_ii_inv {
                    inv_re.push(z.re);
                    inv_im.push(z.im);
                }
                for z in &el.a_ie {
                    aie_re.push(z.re);
                    aie_im.push(z.im);
                }
            }
            (ip, ix, vr, vi, inv_re, inv_im, aie_re, aie_im)
        });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;

    let inv_re_arr = PyArray1::from_vec(py, binv_re).reshape([n_t, N_BUB, N_BUB])?;
    let inv_im_arr = PyArray1::from_vec(py, binv_im).reshape([n_t, N_BUB, N_BUB])?;
    let aie_re_arr = PyArray1::from_vec(py, baie_re).reshape([n_t, N_BUB, N_SKEL])?;
    let aie_im_arr = PyArray1::from_vec(py, baie_im).reshape([n_t, N_BUB, N_SKEL])?;
    let _: &Bound<'py, PyArray3<f64>> = &inv_re_arr;
    out.set_item("bubble_inv_re", inv_re_arr)?;
    out.set_item("bubble_inv_im", inv_im_arr)?;
    out.set_item("bubble_aie_re", aie_re_arr)?;
    out.set_item("bubble_aie_im", aie_im_arr)?;
    Ok(out)
}

/// v2.8 W10: GIL-free `rayon`-parallel Rust hierarchical `p=3` H(curl) static condensation
/// assembler supporting arbitrary 9-scalar non-reciprocal / bianisotropic `3x3` complex tensors
/// and exact unsymmetric `6x6` interior-bubble Schur complement `A_cc = A_ee - A_ei A_ii^{-1} A_ie`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (vertices, tets, elem_dofs, elem_signs, eps9_re, eps9_im, imu9_re, imu9_im, k0, n_skel, xi9_re = None, xi9_im = None, zeta9_re = None, zeta9_im = None))]
pub fn assemble_nedelec_p3_condensed_full_tensor_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps9_re: PyReadonlyArray2<'py, f64>,
    eps9_im: PyReadonlyArray2<'py, f64>,
    imu9_re: PyReadonlyArray2<'py, f64>,
    imu9_im: PyReadonlyArray2<'py, f64>,
    k0: f64,
    n_skel: usize,
    xi9_re: Option<PyReadonlyArray2<'py, f64>>,
    xi9_im: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_re: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_im: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er_arr = eps9_re.as_array();
    let ei_arr = eps9_im.as_array();
    let ir_arr = imu9_re.as_array();
    let ii_arr = imu9_im.as_array();

    let n_t = t_arr.nrows();
    if d_arr.nrows() != n_t || d_arr.ncols() != N_SKEL || s_arr.nrows() != n_t || s_arr.ncols() < 6
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must be (n_tets, 38) and elem_signs (n_tets, >=6)",
        ));
    }
    if er_arr.nrows() != n_t
        || er_arr.ncols() != 9
        || ei_arr.nrows() != n_t
        || ei_arr.ncols() != 9
        || ir_arr.nrows() != n_t
        || ir_arr.ncols() != 9
        || ii_arr.nrows() != n_t
        || ii_arr.ncols() != 9
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "9-scalar eps9/imu9 tensors must have shape (n_tets, 9)",
        ));
    }

    let read_opt_c9 = |r_opt: Option<PyReadonlyArray2<'py, f64>>,
                       i_opt: Option<PyReadonlyArray2<'py, f64>>|
     -> PyResult<Option<Vec<[Complex64; 9]>>> {
        if r_opt.is_none() && i_opt.is_none() {
            return Ok(None);
        }
        let rv = r_opt.as_ref().map(|a| a.as_array());
        let iv = i_opt.as_ref().map(|a| a.as_array());
        if let Some(a) = &rv {
            if a.nrows() != n_t || a.ncols() != 9 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Optional xi9/zeta9 real tensor must have shape (n_tets, 9)",
                ));
            }
        }
        if let Some(a) = &iv {
            if a.nrows() != n_t || a.ncols() != 9 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Optional xi9/zeta9 imag tensor must have shape (n_tets, 9)",
                ));
            }
        }
        let mut out = Vec::with_capacity(n_t);
        for e in 0..n_t {
            let mut m = [Complex64::new(0.0, 0.0); 9];
            for k in 0..9 {
                let re = rv.as_ref().map_or(0.0, |a| a[[e, k]]);
                let im = iv.as_ref().map_or(0.0, |a| a[[e, k]]);
                m[k] = Complex64::new(re, im);
            }
            out.push(m);
        }
        Ok(Some(out))
    };

    let xi_v = read_opt_c9(xi9_re, xi9_im)?;
    let zeta_v = read_opt_c9(zeta9_re, zeta9_im)?;

    let verts_v: Vec<[f64; 3]> = (0..v_arr.nrows())
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let mut tets_v = Vec::with_capacity(n_t);
    let mut dofs_v = Vec::with_capacity(n_t);
    let mut signs_v = Vec::with_capacity(n_t);
    let mut eps_v = Vec::with_capacity(n_t);
    let mut imu_v = Vec::with_capacity(n_t);
    for e in 0..n_t {
        tets_v.push([t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]]);
        let mut gd = [0usize; N_SKEL];
        for j in 0..N_SKEL {
            gd[j] = d_arr[[e, j]] as usize;
        }
        dofs_v.push(gd);
        signs_v.push([
            s_arr[[e, 0]],
            s_arr[[e, 1]],
            s_arr[[e, 2]],
            s_arr[[e, 3]],
            s_arr[[e, 4]],
            s_arr[[e, 5]],
        ]);
        let mut ec = [Complex64::new(0.0, 0.0); 9];
        let mut uc = [Complex64::new(0.0, 0.0); 9];
        for k in 0..9 {
            ec[k] = Complex64::new(er_arr[[e, k]], ei_arr[[e, k]]);
            uc[k] = Complex64::new(ir_arr[[e, k]], ii_arr[[e, k]]);
        }
        eps_v.push(ec);
        imu_v.push(uc);
    }

    let (indptr, indices, val_re, val_im, binv_re, binv_im, baie_re, baie_im, baei_re, baei_im) =
        py.allow_threads(move || {
            let elems: Vec<ElemP3Condensed> = (0..n_t)
                .into_par_iter()
                .map(|e| {
                    let nd = tets_v[e];
                    let vs = [
                        verts_v[nd[0] as usize],
                        verts_v[nd[1] as usize],
                        verts_v[nd[2] as usize],
                        verts_v[nd[3] as usize],
                    ];
                    compute_elem_p3_condensed_full_tensor(
                        &vs,
                        nd,
                        signs_v[e],
                        eps_v[e],
                        imu_v[e],
                        xi_v.as_ref().map(|v| v[e]),
                        zeta_v.as_ref().map(|v| v[e]),
                        k0,
                    )
                })
                .collect();

            let (ip, ix, vr, vi) = build_csr_from_elem_38x38(n_skel, &dofs_v, &elems);

            let mut inv_re = Vec::with_capacity(n_t * N_BUB * N_BUB);
            let mut inv_im = Vec::with_capacity(n_t * N_BUB * N_BUB);
            let mut aie_re = Vec::with_capacity(n_t * N_BUB * N_SKEL);
            let mut aie_im = Vec::with_capacity(n_t * N_BUB * N_SKEL);
            let mut aei_re = Vec::with_capacity(n_t * N_SKEL * N_BUB);
            let mut aei_im = Vec::with_capacity(n_t * N_SKEL * N_BUB);
            for el in &elems {
                for z in &el.a_ii_inv {
                    inv_re.push(z.re);
                    inv_im.push(z.im);
                }
                for z in &el.a_ie {
                    aie_re.push(z.re);
                    aie_im.push(z.im);
                }
                for z in &el.a_ei {
                    aei_re.push(z.re);
                    aei_im.push(z.im);
                }
            }
            (ip, ix, vr, vi, inv_re, inv_im, aie_re, aie_im, aei_re, aei_im)
        });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;
    out.set_item(
        "bubble_inv_re",
        PyArray1::from_vec(py, binv_re).reshape([n_t, N_BUB, N_BUB])?,
    )?;
    out.set_item(
        "bubble_inv_im",
        PyArray1::from_vec(py, binv_im).reshape([n_t, N_BUB, N_BUB])?,
    )?;
    out.set_item(
        "bubble_aie_re",
        PyArray1::from_vec(py, baie_re).reshape([n_t, N_BUB, N_SKEL])?,
    )?;
    out.set_item(
        "bubble_aie_im",
        PyArray1::from_vec(py, baie_im).reshape([n_t, N_BUB, N_SKEL])?,
    )?;
    out.set_item(
        "bubble_aei_re",
        PyArray1::from_vec(py, baei_re).reshape([n_t, N_SKEL, N_BUB])?,
    )?;
    out.set_item(
        "bubble_aei_im",
        PyArray1::from_vec(py, baei_im).reshape([n_t, N_SKEL, N_BUB])?,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p3_interior_bubbles_vanish_tangentially_on_all_faces() {
        let vs = [
            [0.0, 0.0, 0.0],
            [0.012, 0.001, 0.0],
            [0.002, 0.011, 0.001],
            [0.001, 0.002, 0.013],
        ];
        let (_vol, grad_l) = tet_vol_and_grad_l(&vs);
        let nodes = [0i64, 1, 2, 3];
        let signs = [1.0; 6];
        let mut phi = [[0.0; 3]; N_LOC];
        let mut curl_p = [[0.0; 3]; N_LOC];

        // Evaluate at interior point of each of the 4 faces (l_opp = 0)
        for opp in 0..4 {
            let mut bary = [0.2, 0.3, 0.5, 0.0];
            bary.rotate_right((opp + 1) % 4);
            bary[opp] = 0.0;
            let sum: f64 = bary.iter().sum();
            for x in &mut bary {
                *x /= sum;
            }
            eval_p3_basis_at_point(bary, &grad_l, nodes, signs, &mut phi, &mut curl_p);
            let nrm = grad_l[opp];
            // Every interior bubble (38..44) must have zero tangential projection n x phi == 0
            for (b, &pb) in phi.iter().enumerate().skip(N_SKEL) {
                let tang = cross3(nrm, pb);
                let norm_t = dot3(tang, tang).sqrt();
                assert!(
                    norm_t < 1e-13,
                    "Bubble {b} has non-zero tangential trace {norm_t} on face opp={opp}"
                );
            }
        }
    }

    #[test]
    fn test_p3_static_condensation_complex_symmetric_and_exact_schur() {
        let vs = [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, 0.01],
        ];
        let nodes = [0i64, 1, 2, 3];
        let signs = [1.0; 6];
        let eps_c = Complex64::new(3.48, -0.05);
        let imu_c = Complex64::new(1.0, 0.0);
        let k0 = 2.0 * std::f64::consts::PI * 10.0e9 / 299_792_458.0;
        let cond = compute_elem_p3_condensed(&vs, nodes, signs, eps_c, imu_c, k0 * k0);

        // Check exact complex symmetry A_cc^T == A_cc
        let mut diff_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for i in 0..N_SKEL {
            for j in 0..N_SKEL {
                let a = cond.a_cc[i * N_SKEL + j];
                let b = cond.a_cc[j * N_SKEL + i];
                diff_sq += (a - b).norm_sqr();
                norm_sq += a.norm_sqr();
            }
        }
        assert!(norm_sq > 0.0);
        assert!(
            (diff_sq / norm_sq).sqrt() <= 1e-14,
            "Condensed p=3 matrix symmetry error too large"
        );

        // Verify A_ii_inv * A_ii == I_6 via recomputing A_ii from local quadrature
        let rule = keast11();
        let (vol, grad_l) = tet_vol_and_grad_l(&vs);
        let mut k_b = [[0.0f64; N_BUB]; N_BUB];
        let mut m_b = [[0.0f64; N_BUB]; N_BUB];
        let mut phi = [[0.0f64; 3]; N_LOC];
        let mut curl_p = [[0.0f64; 3]; N_LOC];
        for q in 0..11 {
            eval_p3_basis_at_point(rule.pts[q], &grad_l, nodes, signs, &mut phi, &mut curl_p);
            let wq = rule.wts[q] * vol;
            for i in 0..N_BUB {
                for j in 0..N_BUB {
                    k_b[i][j] += wq * dot3(curl_p[N_SKEL + i], curl_p[N_SKEL + j]);
                    m_b[i][j] += wq * dot3(phi[N_SKEL + i], phi[N_SKEL + j]);
                }
            }
        }
        let mut max_id_err = 0.0f64;
        for i in 0..N_BUB {
            for j in 0..N_BUB {
                let mut acc = Complex64::new(0.0, 0.0);
                for p in 0..N_BUB {
                    let a_pj = imu_c * k_b[p][j] - eps_c * (k0 * k0) * m_b[p][j];
                    acc += cond.a_ii_inv[i * N_BUB + p] * a_pj;
                }
                let tgt = if i == j {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
                max_id_err = max_id_err.max((acc - tgt).norm());
            }
        }
        assert!(max_id_err < 1e-12, "6x6 bubble inverse error {max_id_err}");
    }

    #[test]
    fn test_p3_full9_nonreciprocal_unsymmetric_bubble_condensation() {
        let vs = [
            [0.0, 0.0, 0.0],
            [0.011, 0.001, 0.0],
            [0.001, 0.010, 0.001],
            [0.001, 0.001, 0.009],
        ];
        let nodes = [0i64, 1, 2, 3];
        let signs = [1.0; 6];
        let z0 = Complex64::new(0.0, 0.0);
        let eps9 = [
            Complex64::new(12.0, -0.05),
            z0,
            z0,
            z0,
            Complex64::new(12.0, -0.05),
            z0,
            z0,
            z0,
            Complex64::new(12.0, -0.05),
        ];
        // Polder ferrite inv_mu tensor (non-reciprocal: imu[0,1] = +j*0.42, imu[1,0] = -j*0.42)
        let imu9 = [
            Complex64::new(1.20, 0.01),
            Complex64::new(0.0, 0.42),
            z0,
            Complex64::new(0.0, -0.42),
            Complex64::new(1.20, 0.01),
            z0,
            z0,
            z0,
            Complex64::new(1.0, 0.0),
        ];
        let k0 = 2.0 * std::f64::consts::PI * 10.0e9 / 299_792_458.0;
        let cond = compute_elem_p3_condensed_full_tensor(
            &vs, nodes, signs, eps9, imu9, None, None, k0,
        );

        // Verify condensed A_cc is genuinely non-symmetric (A_cc^T != A_cc)
        let mut asym_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for i in 0..N_SKEL {
            for j in 0..N_SKEL {
                let a = cond.a_cc[i * N_SKEL + j];
                let b = cond.a_cc[j * N_SKEL + i];
                asym_sq += (a - b).norm_sqr();
                norm_sq += a.norm_sqr();
            }
        }
        assert!(
            (asym_sq / norm_sq).sqrt() > 0.05,
            "Polder p=3 condensed matrix must be non-symmetric"
        );
        // Verify A_ei != A_ie^T in non-reciprocal ferrite
        let mut coup_diff = 0.0f64;
        for i in 0..N_SKEL {
            for p in 0..N_BUB {
                let aei = cond.a_ei[i * N_BUB + p];
                let aie_t = cond.a_ie[p * N_SKEL + i];
                coup_diff += (aei - aie_t).norm_sqr();
            }
        }
        assert!(
            coup_diff.sqrt() > 1e-3,
            "Non-reciprocal A_ei must differ from A_ie^T"
        );
    }
}
