//! Kirby-Logg reference-tensor contraction & deterministic `rayon` Gather-by-DOF
//! 3D hierarchical `p=2` Nedelec (20-DOF tet) volume and analytic shape-derivative assembly.
//!
//! Precomputes L1-resident constant reference tensors on the unit reference tetrahedron:
//! - `T_mass`: `6 x 210` (symmetric 20x20 upper triangle, ~9.8 KB)
//! - `T_curl`: `6 x 105` (symmetric 14x14 upper triangle exploiting zero curl on the 6
//!   order-2 gradient-edge basis functions, ~4.9 KB)
//!
//! Per tetrahedron `K`, computes ONLY 6 symmetric metric scalars:
//! - `G_mass_K = |det J_K| * J_K^{-1} * eps_K * J_K^{-T}`
//! - `G_curl_K = (1 / |det J_K|) * J_K^T * inv_mu_K * J_K`
//!
//! Contracts packed batches of 8 (AVX-512) / 4 (AVX2+FMA) / 2 (NEON) / 1 (scalar) elements
//! via runtime ISA dispatch (zero `-C target-cpu=native`, zero per-element heap allocations,
//! zero FP64 atomics).
//!
//! Exact 3x3 matrix-calculus shape derivative (`assemble_nedelec_p2_shape_deriv_csr`) reuses
//! the identical L1 tensors with `B = J_K^{-1} dJ_K`, `tau = tr(B)`:
//! - `dG_mass = tau * G_mass - B * G_mass - G_mass * B^T`
//! - `dG_curl = -tau * G_curl + B^T * G_curl + G_curl * B`

use crate::coloring::build_gather_by_dof_map_rs;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::OnceLock;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

/// The 14 DOFs with non-zero curl (6 order-1 edges `0..6` + 8 face bubbles `12..20`).
const CURL_DOFS: [usize; 14] = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19];

// Exact 4-point (for u) and 3-point (for v, w) Gauss-Legendre nodes & weights on [0, 1].
const GL4_X: [f64; 4] = [
    0.06943184420297371,
    0.33000947820757187,
    0.6699905217924281,
    0.9305681557970262,
];
const GL4_W: [f64; 4] = [
    0.17392742256872692,
    0.3260725774312731,
    0.3260725774312731,
    0.17392742256872692,
];
const GL3_X: [f64; 3] = [0.11270166537925831, 0.5, 0.8872983346207417];
const GL3_W: [f64; 3] = [0.2777777777777778, 0.4444444444444444, 0.2777777777777778];

#[repr(align(64))]
struct RefTensorsP2 {
    /// `t_mass[c][p]` for `c in 0..6` (sym 3x3 entries `00,01,02,11,12,22`), `p in 0..210`.
    t_mass: [[f64; 210]; 6],
    /// `t_curl[c][p]` for `c in 0..6`, `p in 0..105` (over `CURL_DOFS`).
    t_curl: [[f64; 105]; 6],
}

static REF_TENSORS_P2: OnceLock<RefTensorsP2> = OnceLock::new();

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
fn duffy_quad36() -> ([[f64; 4]; 36], [f64; 36]) {
    let mut bary = [[0.0f64; 4]; 36];
    let mut wts = [0.0f64; 36];
    let mut idx = 0usize;
    for iu in 0..4 {
        let u = GL4_X[iu];
        let wu = GL4_W[iu];
        let omu = 1.0 - u;
        for iv in 0..3 {
            let v = GL3_X[iv];
            let wv = GL3_W[iv];
            let omv = 1.0 - v;
            for iw in 0..3 {
                let w = GL3_X[iw];
                let ww = GL3_W[iw];
                let l1 = u;
                let l2 = omu * v;
                let l3 = omu * omv * w;
                let l0 = 1.0 - l1 - l2 - l3;
                bary[idx] = [l0, l1, l2, l3];
                wts[idx] = 6.0 * wu * wv * ww * (omu * omu) * omv;
                idx += 1;
            }
        }
    }
    (bary, wts)
}

fn build_ref_tensors_p2() -> RefTensorsP2 {
    let (bary, w_ref) = duffy_quad36();
    // Reference tetrahedron gradients: grad(l0) = [-1,-1,-1], grad(l1)=e1, grad(l2)=e2, grad(l3)=e3
    let grad_l: [[f64; 3]; 4] = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    let mut edge_curl = [[0.0f64; 3]; 6];
    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let cr = cross3(grad_l[a], grad_l[b]);
        edge_curl[loc] = [2.0 * cr[0], 2.0 * cr[1], 2.0 * cr[2]];
    }
    let mut face_cross = [([0.0f64; 3], [0.0f64; 3]); 4];
    for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        face_cross[fl] = (cross3(grad_l[b], grad_l[c]), cross3(grad_l[c], grad_l[a]));
    }

    let mut t_mass = [[0.0f64; 210]; 6];
    let mut t_curl = [[0.0f64; 105]; 6];
    let mut phi = [[0.0f64; 3]; 20];
    let mut cphi = [[0.0f64; 3]; 20];

    for q in 0..36 {
        let l = bary[q];
        // Reference tet volume = 1/6; w_ref sums to 1.0
        let wq = w_ref[q] / 6.0;

        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            phi[loc] = [
                l[a] * grad_l[b][0] - l[b] * grad_l[a][0],
                l[a] * grad_l[b][1] - l[b] * grad_l[a][1],
                l[a] * grad_l[b][2] - l[b] * grad_l[a][2],
            ];
            cphi[loc] = edge_curl[loc];

            phi[6 + loc] = [
                l[a] * grad_l[b][0] + l[b] * grad_l[a][0],
                l[a] * grad_l[b][1] + l[b] * grad_l[a][1],
                l[a] * grad_l[b][2] + l[b] * grad_l[a][2],
            ];
            cphi[6 + loc] = [0.0, 0.0, 0.0];
        }

        for (fl, &(i0, i1, i2)) in LOCAL_FACES.iter().enumerate() {
            let (g12, g20) = face_cross[fl];
            let (l0, l1, l2) = (l[i0], l[i1], l[i2]);
            let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);

            let idx1 = 12 + 2 * fl;
            let t1 = [
                l1 * gr2[0] - l2 * gr1[0],
                l1 * gr2[1] - l2 * gr1[1],
                l1 * gr2[2] - l2 * gr1[2],
            ];
            phi[idx1] = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
            let cr1 = cross3(gr0, t1);
            cphi[idx1] = [
                cr1[0] + 2.0 * l0 * g12[0],
                cr1[1] + 2.0 * l0 * g12[1],
                cr1[2] + 2.0 * l0 * g12[2],
            ];

            let idx2 = idx1 + 1;
            let t2 = [
                l2 * gr0[0] - l0 * gr2[0],
                l2 * gr0[1] - l0 * gr2[1],
                l2 * gr0[2] - l0 * gr2[2],
            ];
            phi[idx2] = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
            let cr2 = cross3(gr1, t2);
            cphi[idx2] = [
                cr2[0] + 2.0 * l1 * g20[0],
                cr2[1] + 2.0 * l1 * g20[1],
                cr2[2] + 2.0 * l1 * g20[2],
            ];
        }

        let mut p = 0usize;
        for i in 0..20 {
            let u = phi[i];
            for v in phi.iter().skip(i) {
                t_mass[0][p] += wq * (u[0] * v[0]);
                t_mass[1][p] += wq * (u[0] * v[1] + u[1] * v[0]);
                t_mass[2][p] += wq * (u[0] * v[2] + u[2] * v[0]);
                t_mass[3][p] += wq * (u[1] * v[1]);
                t_mass[4][p] += wq * (u[1] * v[2] + u[2] * v[1]);
                t_mass[5][p] += wq * (u[2] * v[2]);
                p += 1;
            }
        }

        let mut pc = 0usize;
        for ci in 0..14 {
            let u = cphi[CURL_DOFS[ci]];
            for &dj in &CURL_DOFS[ci..14] {
                let v = cphi[dj];
                t_curl[0][pc] += wq * (u[0] * v[0]);
                t_curl[1][pc] += wq * (u[0] * v[1] + u[1] * v[0]);
                t_curl[2][pc] += wq * (u[0] * v[2] + u[2] * v[0]);
                t_curl[3][pc] += wq * (u[1] * v[1]);
                t_curl[4][pc] += wq * (u[1] * v[2] + u[2] * v[1]);
                t_curl[5][pc] += wq * (u[2] * v[2]);
                pc += 1;
            }
        }
    }

    RefTensorsP2 { t_mass, t_curl }
}

#[inline]
fn ref_tensors_p2() -> &'static RefTensorsP2 {
    REF_TENSORS_P2.get_or_init(build_ref_tensors_p2)
}

/// Exact 2x2 integer face-basis transform mapping canonical face `(a,b,c)` modes to
/// globally sorted vertex order `(i0, i1, i2)`.
#[inline]
fn face_perm_matrix(n_a: i64, n_b: i64, n_c: i64) -> Option<[[f64; 2]; 2]> {
    // Identify permutation (p0, p1, p2) sorting [n_a, n_b, n_c]
    let p = if n_a < n_b {
        if n_b < n_c {
            return None; // Identity (0, 1, 2)
        } else if n_a < n_c {
            (0, 2, 1)
        } else {
            (2, 0, 1)
        }
    } else if n_a < n_c {
        (1, 0, 2)
    } else if n_b < n_c {
        (1, 2, 0)
    } else {
        (2, 1, 0)
    };
    let mat = match p {
        (0, 2, 1) => [[-1.0, 0.0], [1.0, 1.0]],
        (1, 0, 2) => [[0.0, -1.0], [-1.0, 0.0]],
        (1, 2, 0) => [[0.0, 1.0], [-1.0, -1.0]],
        (2, 0, 1) => [[-1.0, -1.0], [1.0, 0.0]],
        (2, 1, 0) => [[1.0, 1.0], [0.0, -1.0]],
        _ => [[1.0, 0.0], [0.0, 1.0]],
    };
    Some(mat)
}

/// Element orientation transform `P_K` (6 edge signs + 4 optional 2x2 face transforms).
#[derive(Clone, Copy)]
struct ElemOrient {
    signs_edge: [f64; 6],
    face_t: [Option<[[f64; 2]; 2]>; 4],
}

impl ElemOrient {
    #[inline]
    fn from_elem(nodes: [i64; 4], signs_edge: [f64; 6]) -> Self {
        let mut face_t = [None; 4];
        for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
            face_t[fl] = face_perm_matrix(nodes[a], nodes[b], nodes[c]);
        }
        Self { signs_edge, face_t }
    }

    /// Apply `mat <- P_K * mat * P_K^T` in-place on a symmetric 20x20 matrix.
    #[inline]
    fn apply_in_place(&self, mat: &mut [f64; 400]) {
        // 1. Edge signs on DOFs 0..6 (left & right)
        for (i, &si) in self.signs_edge.iter().enumerate() {
            if si < 0.0 {
                let row = i * 20;
                for j in 0..20 {
                    mat[row + j] = -mat[row + j];
                }
            }
        }
        for (j, &sj) in self.signs_edge.iter().enumerate() {
            if sj < 0.0 {
                for i in 0..20 {
                    mat[i * 20 + j] = -mat[i * 20 + j];
                }
            }
        }
        // 2. 2x2 integer face transforms on DOFs 12..20 (left: rows, then right: cols)
        for (fl, ft) in self.face_t.iter().enumerate() {
            if let Some(t) = *ft {
                let r0 = 12 + 2 * fl;
                let r1 = r0 + 1;
                let (t00, t01, t10, t11) = (t[0][0], t[0][1], t[1][0], t[1][1]);
                let off0 = r0 * 20;
                let off1 = r1 * 20;
                for j in 0..20 {
                    let a = mat[off0 + j];
                    let b = mat[off1 + j];
                    mat[off0 + j] = t00 * a + t01 * b;
                    mat[off1 + j] = t10 * a + t11 * b;
                }
                for i in 0..20 {
                    let row = i * 20;
                    let a = mat[row + r0];
                    let b = mat[row + r1];
                    mat[row + r0] = t00 * a + t01 * b;
                    mat[row + r1] = t10 * a + t11 * b;
                }
            }
        }
    }
}

/// Unpack 210 upper-triangle entries into full symmetric 20x20 matrix and apply `P_K`.
#[inline]
fn unpack_mass_and_orient(upper: &[f64; 210], orient: &ElemOrient, out: &mut [f64; 400]) {
    let mut p = 0usize;
    for i in 0..20 {
        let row = i * 20;
        out[row + i] = upper[p];
        p += 1;
        for j in (i + 1)..20 {
            let v = upper[p];
            out[row + j] = v;
            out[j * 20 + i] = v;
            p += 1;
        }
    }
    orient.apply_in_place(out);
}

/// Unpack 105 upper-triangle curl entries (zero on DOFs 6..12) into 20x20 and apply `P_K`.
#[inline]
fn unpack_curl_and_orient(upper: &[f64; 105], orient: &ElemOrient, out: &mut [f64; 400]) {
    *out = [0.0f64; 400];
    let mut p = 0usize;
    for ci in 0..14 {
        let i = CURL_DOFS[ci];
        let row = i * 20;
        out[row + i] = upper[p];
        p += 1;
        for &j in &CURL_DOFS[(ci + 1)..14] {
            let v = upper[p];
            out[row + j] = v;
            out[j * 20 + i] = v;
            p += 1;
        }
    }
    orient.apply_in_place(out);
}

/// Compute 6 symmetric metric scalars `(g00, g01, g02, g11, g12, g22)` for `G_mass` and `G_curl`.
#[inline]
fn sym6_metric_from_diag(v: [[f64; 3]; 3], diag: [f64; 3], scale: f64) -> [f64; 6] {
    #[inline]
    fn wdot(a: [f64; 3], b: [f64; 3], w: [f64; 3]) -> f64 {
        w[0] * a[0] * b[0] + w[1] * a[1] * b[1] + w[2] * a[2] * b[2]
    }
    [
        scale * wdot(v[0], v[0], diag),
        scale * wdot(v[0], v[1], diag),
        scale * wdot(v[0], v[2], diag),
        scale * wdot(v[1], v[1], diag),
        scale * wdot(v[1], v[2], diag),
        scale * wdot(v[2], v[2], diag),
    ]
}

/// Compute exact 6-scalar shape derivatives `dG_mass = tau G - B G - G B^T`
/// and `dG_curl = -tau G + B^T G + G B` where `B[a][b] = g_{a+1} . de_{b+1}`.
#[inline]
fn shape_deriv_sym6_mass(g6: [f64; 6], b: [[f64; 3]; 3], tau: f64) -> [f64; 6] {
    let g = [
        [g6[0], g6[1], g6[2]],
        [g6[1], g6[3], g6[4]],
        [g6[2], g6[4], g6[5]],
    ];
    // (B * G)_{a, c} = sum_k b[a][k] * g[k][c]
    let mut bg = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for c in 0..3 {
            bg[a][c] = b[a][0] * g[0][c] + b[a][1] * g[1][c] + b[a][2] * g[2][c];
        }
    }
    // dG_{a,c} = tau * g[a][c] - bg[a][c] - bg[c][a]
    [
        tau * g[0][0] - 2.0 * bg[0][0],
        tau * g[0][1] - bg[0][1] - bg[1][0],
        tau * g[0][2] - bg[0][2] - bg[2][0],
        tau * g[1][1] - 2.0 * bg[1][1],
        tau * g[1][2] - bg[1][2] - bg[2][1],
        tau * g[2][2] - 2.0 * bg[2][2],
    ]
}

#[inline]
fn shape_deriv_sym6_curl(g6: [f64; 6], b: [[f64; 3]; 3], tau: f64) -> [f64; 6] {
    let g = [
        [g6[0], g6[1], g6[2]],
        [g6[1], g6[3], g6[4]],
        [g6[2], g6[4], g6[5]],
    ];
    // (B^T * G)_{a, c} = sum_k b[k][a] * g[k][c]
    let mut btg = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for c in 0..3 {
            btg[a][c] = b[0][a] * g[0][c] + b[1][a] * g[1][c] + b[2][a] * g[2][c];
        }
    }
    // dG_{a,c} = -tau * g[a][c] + btg[a][c] + btg[c][a]
    [
        -tau * g[0][0] + 2.0 * btg[0][0],
        -tau * g[0][1] + btg[0][1] + btg[1][0],
        -tau * g[0][2] + btg[0][2] + btg[2][0],
        -tau * g[1][1] + 2.0 * btg[1][1],
        -tau * g[1][2] + btg[1][2] + btg[2][1],
        -tau * g[2][2] + 2.0 * btg[2][2],
    ]
}

// =========================================================================
// Inter-element SIMD packed contraction kernels (runtime ISA dispatch)
// =========================================================================

#[inline]
fn contract_scalar<const N: usize>(t: &[[f64; N]; 6], g: &[f64; 6], out: &mut [f64; N]) {
    let (g0, g1, g2, g3, g4, g5) = (g[0], g[1], g[2], g[3], g[4], g[5]);
    let (t0, t1, t2, t3, t4, t5) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    for p in 0..N {
        out[p] = g0 * t0[p] + g1 * t1[p] + g2 * t2[p] + g3 * t3[p] + g4 * t4[p] + g5 * t5[p];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn contract_pack4_avx2<const N: usize>(
    t: &[[f64; N]; 6],
    g_pack: &[[f64; 4]; 6],
    out_lanes: &mut [[f64; N]; 4],
) {
    use std::arch::x86_64::*;
    let vg0 = _mm256_loadu_pd(g_pack[0].as_ptr());
    let vg1 = _mm256_loadu_pd(g_pack[1].as_ptr());
    let vg2 = _mm256_loadu_pd(g_pack[2].as_ptr());
    let vg3 = _mm256_loadu_pd(g_pack[3].as_ptr());
    let vg4 = _mm256_loadu_pd(g_pack[4].as_ptr());
    let vg5 = _mm256_loadu_pd(g_pack[5].as_ptr());
    let (t0, t1, t2, t3, t4, t5) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    let mut tmp = [0.0f64; 4];
    for p in 0..N {
        let mut acc = _mm256_mul_pd(vg0, _mm256_set1_pd(t0[p]));
        acc = _mm256_fmadd_pd(vg1, _mm256_set1_pd(t1[p]), acc);
        acc = _mm256_fmadd_pd(vg2, _mm256_set1_pd(t2[p]), acc);
        acc = _mm256_fmadd_pd(vg3, _mm256_set1_pd(t3[p]), acc);
        acc = _mm256_fmadd_pd(vg4, _mm256_set1_pd(t4[p]), acc);
        acc = _mm256_fmadd_pd(vg5, _mm256_set1_pd(t5[p]), acc);
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
        out_lanes[0][p] = tmp[0];
        out_lanes[1][p] = tmp[1];
        out_lanes[2][p] = tmp[2];
        out_lanes[3][p] = tmp[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn contract_pack8_avx512<const N: usize>(
    t: &[[f64; N]; 6],
    g_pack: &[[f64; 8]; 6],
    out_lanes: &mut [[f64; N]; 8],
) {
    use std::arch::x86_64::*;
    let vg0 = _mm512_loadu_pd(g_pack[0].as_ptr());
    let vg1 = _mm512_loadu_pd(g_pack[1].as_ptr());
    let vg2 = _mm512_loadu_pd(g_pack[2].as_ptr());
    let vg3 = _mm512_loadu_pd(g_pack[3].as_ptr());
    let vg4 = _mm512_loadu_pd(g_pack[4].as_ptr());
    let vg5 = _mm512_loadu_pd(g_pack[5].as_ptr());
    let (t0, t1, t2, t3, t4, t5) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    let mut tmp = [0.0f64; 8];
    for p in 0..N {
        let mut acc = _mm512_mul_pd(vg0, _mm512_set1_pd(t0[p]));
        acc = _mm512_fmadd_pd(vg1, _mm512_set1_pd(t1[p]), acc);
        acc = _mm512_fmadd_pd(vg2, _mm512_set1_pd(t2[p]), acc);
        acc = _mm512_fmadd_pd(vg3, _mm512_set1_pd(t3[p]), acc);
        acc = _mm512_fmadd_pd(vg4, _mm512_set1_pd(t4[p]), acc);
        acc = _mm512_fmadd_pd(vg5, _mm512_set1_pd(t5[p]), acc);
        _mm512_storeu_pd(tmp.as_mut_ptr(), acc);
        for lane in 0..8 {
            out_lanes[lane][p] = tmp[lane];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn contract_pack2_neon<const N: usize>(
    t: &[[f64; N]; 6],
    g_pack: &[[f64; 2]; 6],
    out_lanes: &mut [[f64; N]; 2],
) {
    use std::arch::aarch64::*;
    let vg0 = vld1q_f64(g_pack[0].as_ptr());
    let vg1 = vld1q_f64(g_pack[1].as_ptr());
    let vg2 = vld1q_f64(g_pack[2].as_ptr());
    let vg3 = vld1q_f64(g_pack[3].as_ptr());
    let vg4 = vld1q_f64(g_pack[4].as_ptr());
    let vg5 = vld1q_f64(g_pack[5].as_ptr());
    let (t0, t1, t2, t3, t4, t5) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    let mut tmp = [0.0f64; 2];
    for p in 0..N {
        let mut acc = vmulq_f64(vg0, vdupq_n_f64(t0[p]));
        acc = vfmaq_f64(acc, vg1, vdupq_n_f64(t1[p]));
        acc = vfmaq_f64(acc, vg2, vdupq_n_f64(t2[p]));
        acc = vfmaq_f64(acc, vg3, vdupq_n_f64(t3[p]));
        acc = vfmaq_f64(acc, vg4, vdupq_n_f64(t4[p]));
        acc = vfmaq_f64(acc, vg5, vdupq_n_f64(t5[p]));
        vst1q_f64(tmp.as_mut_ptr(), acc);
        out_lanes[0][p] = tmp[0];
        out_lanes[1][p] = tmp[1];
    }
}

/// Runtime-dispatched batch contraction for up to 8 elements (`count in 1..=8`).
#[inline]
fn contract_batch<const N: usize>(
    t: &[[f64; N]; 6],
    g_elems: &[[f64; 6]; 8],
    count: usize,
    out: &mut [[f64; N]; 8],
) {
    // Quick skip if all active metrics are identically zero (e.g. imaginary part of lossless media)
    let any_nz = g_elems
        .iter()
        .take(count)
        .any(|g| g.iter().any(|&v| v != 0.0));
    if !any_nz {
        for item in out.iter_mut().take(count) {
            *item = [0.0f64; N];
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if count == 8
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("fma")
        {
            let mut g_pack = [[0.0f64; 8]; 6];
            for c in 0..6 {
                for l in 0..8 {
                    g_pack[c][l] = g_elems[l][c];
                }
            }
            unsafe { contract_pack8_avx512(t, &g_pack, out) };
            return;
        }
        if count >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            let mut done = 0usize;
            while done + 4 <= count {
                let mut g_pack = [[0.0f64; 4]; 6];
                for c in 0..6 {
                    for l in 0..4 {
                        g_pack[c][l] = g_elems[done + l][c];
                    }
                }
                let mut block = [[0.0f64; N]; 4];
                unsafe { contract_pack4_avx2(t, &g_pack, &mut block) };
                out[done..done + 4].copy_from_slice(&block);
                done += 4;
            }
            for l in done..count {
                contract_scalar(t, &g_elems[l], &mut out[l]);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if count >= 2 {
            let mut done = 0usize;
            while done + 2 <= count {
                let mut g_pack = [[0.0f64; 2]; 6];
                for c in 0..6 {
                    g_pack[c][0] = g_elems[done][c];
                    g_pack[c][1] = g_elems[done + 1][c];
                }
                let mut block = [[0.0f64; N]; 2];
                unsafe { contract_pack2_neon(t, &g_pack, &mut block) };
                out[done] = block[0];
                out[done + 1] = block[1];
                done += 2;
            }
            for l in done..count {
                contract_scalar(t, &g_elems[l], &mut out[l]);
            }
            return;
        }
    }

    for l in 0..count {
        contract_scalar(t, &g_elems[l], &mut out[l]);
    }
}

type TetJacobianFrame = ([[f64; 3]; 3], [[f64; 3]; 3], f64);

/// Extract Jacobian edges `e1, e2, e3`, inverse rows `g1, g2, g3`, and `|det J|` on one tet.
#[inline]
fn tet_jacobian_frames(verts: [[f64; 3]; 4]) -> Result<TetJacobianFrame, String> {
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
    let det = det3(e1, e2, e3);
    let abs_det = det.abs();
    if abs_det <= 0.0 || !abs_det.is_finite() {
        return Err(format!(
            "Degenerate tetrahedron encountered (volume={})",
            abs_det / 6.0
        ));
    }
    let inv_det = 1.0 / det;
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    Ok(([e1, e2, e3], [g1, g2, g3], abs_det))
}

/// Direct Kirby-Logg single-element isotropic `(K_loc, M_loc)` (stack arrays, zero heap allocs).
#[inline]
pub fn compute_elem_p2_km_kirby(
    verts: [[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
) -> Result<([f64; 400], [f64; 400]), String> {
    let rt = ref_tensors_p2();
    let (e_cols, g_rows, abs_det) = tet_jacobian_frames(verts)?;
    let gm = sym6_metric_from_diag(g_rows, [1.0, 1.0, 1.0], abs_det);
    let gc = sym6_metric_from_diag(e_cols, [1.0, 1.0, 1.0], 1.0 / abs_det);
    let mut um = [0.0f64; 210];
    let mut uc = [0.0f64; 105];
    contract_scalar(&rt.t_mass, &gm, &mut um);
    contract_scalar(&rt.t_curl, &gc, &mut uc);
    let orient = ElemOrient::from_elem(nodes, signs_edge);
    let mut k_loc = [0.0f64; 400];
    let mut m_loc = [0.0f64; 400];
    unpack_curl_and_orient(&uc, &orient, &mut k_loc);
    unpack_mass_and_orient(&um, &orient, &mut m_loc);
    Ok((k_loc, m_loc))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_nedelec_p2_tet_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    inv_mu_re: PyReadonlyArray1<'py, f64>,
    inv_mu_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps_re.as_slice()?;
    let ei = eps_im.as_slice()?;
    let mr = inv_mu_re.as_slice()?;
    let mi = inv_mu_im.as_slice()?;

    let n_elems = t_arr.nrows();
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    if s_arr.nrows() != n_elems || s_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_signs must have shape (n_tets, 20)",
        ));
    }

    let verts_vec: Vec<[f64; 3]> = (0..v_arr.nrows())
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..n_elems)
        .map(|e| [t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]])
        .collect();
    let signs6_vec: Vec<[f64; 6]> = (0..n_elems)
        .map(|e| {
            [
                s_arr[[e, 0]],
                s_arr[[e, 1]],
                s_arr[[e, 2]],
                s_arr[[e, 3]],
                s_arr[[e, 4]],
                s_arr[[e, 5]],
            ]
        })
        .collect();
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let er_v = er.to_vec();
    let ei_v = ei.to_vec();
    let mr_v = mr.to_vec();
    let mi_v = mi.to_vec();

    let (indptr, indices, k_re_all, k_im_all, m_re_all, m_im_all) = py
        .allow_threads(|| {
            crate::with_thread_budget(|| -> Result<_, String> {
                let rt = ref_tensors_p2();
                let gather = build_gather_by_dof_map_rs(&flat_dofs, n_elems, 20, n_dofs);

                // Single contiguous allocation for all element K and M matrices (zero per-tet Vec!)
                let mut k_all = vec![0.0f64; n_elems * 400];
                let mut m_all = vec![0.0f64; n_elems * 400];

                // Phase 1: Inter-element SIMD packed (8-wide chunks) parallel Kirby-Logg contraction
                let err_opt: Option<String> = k_all
                    .par_chunks_mut(8 * 400)
                    .zip(m_all.par_chunks_mut(8 * 400))
                    .enumerate()
                    .find_map_any(|(blk_idx, (k_blk, m_blk))| {
                        let e0 = blk_idx * 8;
                        let cnt = k_blk.len() / 400;
                        let mut gm_batch = [[0.0f64; 6]; 8];
                        let mut gc_batch = [[0.0f64; 6]; 8];
                        let mut orients = [ElemOrient {
                            signs_edge: [1.0; 6],
                            face_t: [None; 4],
                        }; 8];

                        for l in 0..cnt {
                            let e = e0 + l;
                            let nd = tets_vec[e];
                            let vs = [
                                verts_vec[nd[0] as usize],
                                verts_vec[nd[1] as usize],
                                verts_vec[nd[2] as usize],
                                verts_vec[nd[3] as usize],
                            ];
                            let (e_cols, g_rows, abs_det) = match tet_jacobian_frames(vs) {
                                Ok(v) => v,
                                Err(msg) => return Some(msg),
                            };
                            gm_batch[l] = sym6_metric_from_diag(g_rows, [1.0, 1.0, 1.0], abs_det);
                            gc_batch[l] = sym6_metric_from_diag(e_cols, [1.0, 1.0, 1.0], 1.0 / abs_det);
                            orients[l] = ElemOrient::from_elem(nd, signs6_vec[e]);
                        }

                        let mut um_batch = [[0.0f64; 210]; 8];
                        let mut uc_batch = [[0.0f64; 105]; 8];
                        contract_batch(&rt.t_mass, &gm_batch, cnt, &mut um_batch);
                        contract_batch(&rt.t_curl, &gc_batch, cnt, &mut uc_batch);

                        let mut tmp_k = [0.0f64; 400];
                        let mut tmp_m = [0.0f64; 400];
                        for l in 0..cnt {
                            unpack_curl_and_orient(&uc_batch[l], &orients[l], &mut tmp_k);
                            unpack_mass_and_orient(&um_batch[l], &orients[l], &mut tmp_m);
                            k_blk[l * 400..(l + 1) * 400].copy_from_slice(&tmp_k);
                            m_blk[l * 400..(l + 1) * 400].copy_from_slice(&tmp_m);
                        }
                        None
                    });

                if let Some(msg) = err_opt {
                    return Err(msg);
                }

                // Phase 2: Deterministic Gather-by-DOF reduction (zero FP64 atomics, sorted column keys)
                type RowTuple = (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
                let rows_data: Vec<RowTuple> = (0..n_dofs)
                    .into_par_iter()
                    .map(|row| {
                        let start = gather.dof_ptr[row];
                        let end = gather.dof_ptr[row + 1];
                        let mut entries: Vec<(i64, f64, f64, f64, f64)> =
                            Vec::with_capacity((end - start) * 20);
                        for p in start..end {
                            let e = gather.elem_ids[p];
                            let li = gather.local_pos[p];
                            let row_off = e * 400 + li * 20;
                            let er_e = er_v[e];
                            let ei_e = ei_v[e];
                            let mr_e = mr_v[e];
                            let mi_e = mi_v[e];
                            let dof_base = e * 20;
                            for lj in 0..20 {
                                let col = flat_dofs[dof_base + lj] as i64;
                                let kv = k_all[row_off + lj];
                                let mv = m_all[row_off + lj];
                                entries.push((col, kv * mr_e, kv * mi_e, mv * er_e, mv * ei_e));
                            }
                        }
                        entries.sort_unstable_by_key(|t| t.0);
                        let mut cols = Vec::with_capacity(entries.len());
                        let mut kre = Vec::with_capacity(entries.len());
                        let mut kim = Vec::with_capacity(entries.len());
                        let mut mre = Vec::with_capacity(entries.len());
                        let mut mim = Vec::with_capacity(entries.len());
                        for (c, kr, ki, mrv, miv) in entries {
                            if let Some(&last_c) = cols.last() {
                                if last_c == c {
                                    let idx = cols.len() - 1;
                                    kre[idx] += kr;
                                    kim[idx] += ki;
                                    mre[idx] += mrv;
                                    mim[idx] += miv;
                                    continue;
                                }
                            }
                            cols.push(c);
                            kre.push(kr);
                            kim.push(ki);
                            mre.push(mrv);
                            mim.push(miv);
                        }
                        (cols, kre, kim, mre, mim)
                    })
                    .collect();

                let mut indptr = Vec::with_capacity(n_dofs + 1);
                indptr.push(0i64);
                let mut total_nnz = 0usize;
                for r in &rows_data {
                    total_nnz += r.0.len();
                    indptr.push(total_nnz as i64);
                }
                let mut indices = Vec::with_capacity(total_nnz);
                let mut k_re_all = Vec::with_capacity(total_nnz);
                let mut k_im_all = Vec::with_capacity(total_nnz);
                let mut m_re_all = Vec::with_capacity(total_nnz);
                let mut m_im_all = Vec::with_capacity(total_nnz);
                for (c, kr, ki, mrv, miv) in rows_data {
                    indices.extend(c);
                    k_re_all.extend(kr);
                    k_im_all.extend(ki);
                    m_re_all.extend(mrv);
                    m_im_all.extend(miv);
                }
                Ok((indptr, indices, k_re_all, k_im_all, m_re_all, m_im_all))
            })
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re_all))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im_all))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re_all))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im_all))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn assemble_aniso_or_deriv_core(
    verts_vec: &[[f64; 3]],
    dverts_opt: Option<&[[f64; 3]]>,
    tets_vec: &[[i64; 4]],
    signs6_vec: &[[f64; 6]],
    flat_dofs: &[usize],
    n_dofs: usize,
    er_v: &[[f64; 3]],
    ei_v: &[[f64; 3]],
    mr_v: &[[f64; 3]],
    mi_v: &[[f64; 3]],
) -> Result<(Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let n_elems = tets_vec.len();
    let rt = ref_tensors_p2();
    let gather = build_gather_by_dof_map_rs(flat_dofs, n_elems, 20, n_dofs);

    let mut kr_all = vec![0.0f64; n_elems * 400];
    let mut ki_all = vec![0.0f64; n_elems * 400];
    let mut mr_all = vec![0.0f64; n_elems * 400];
    let mut mi_all = vec![0.0f64; n_elems * 400];

    let err_opt: Option<String> = kr_all
        .par_chunks_mut(8 * 400)
        .zip(ki_all.par_chunks_mut(8 * 400))
        .zip(mr_all.par_chunks_mut(8 * 400))
        .zip(mi_all.par_chunks_mut(8 * 400))
        .enumerate()
        .find_map_any(|(blk_idx, (((kr_blk, ki_blk), mr_blk), mi_blk))| {
            let e0 = blk_idx * 8;
            let cnt = kr_blk.len() / 400;
            let mut gmr_b = [[0.0f64; 6]; 8];
            let mut gmi_b = [[0.0f64; 6]; 8];
            let mut gcr_b = [[0.0f64; 6]; 8];
            let mut gci_b = [[0.0f64; 6]; 8];
            let mut orients = [ElemOrient {
                signs_edge: [1.0; 6],
                face_t: [None; 4],
            }; 8];

            for l in 0..cnt {
                let e = e0 + l;
                let nd = tets_vec[e];
                let vs = [
                    verts_vec[nd[0] as usize],
                    verts_vec[nd[1] as usize],
                    verts_vec[nd[2] as usize],
                    verts_vec[nd[3] as usize],
                ];
                let (e_cols, g_rows, abs_det) = match tet_jacobian_frames(vs) {
                    Ok(v) => v,
                    Err(msg) => return Some(msg),
                };
                let inv_abs = 1.0 / abs_det;
                let gmr = sym6_metric_from_diag(g_rows, er_v[e], abs_det);
                let gmi = sym6_metric_from_diag(g_rows, ei_v[e], abs_det);
                let gcr = sym6_metric_from_diag(e_cols, mr_v[e], inv_abs);
                let gci = sym6_metric_from_diag(e_cols, mi_v[e], inv_abs);

                if let Some(dv) = dverts_opt {
                    let dv0 = dv[nd[0] as usize];
                    let dv1 = dv[nd[1] as usize];
                    let dv2 = dv[nd[2] as usize];
                    let dv3 = dv[nd[3] as usize];
                    let de = [
                        [dv1[0] - dv0[0], dv1[1] - dv0[1], dv1[2] - dv0[2]],
                        [dv2[0] - dv0[0], dv2[1] - dv0[1], dv2[2] - dv0[2]],
                        [dv3[0] - dv0[0], dv3[1] - dv0[1], dv3[2] - dv0[2]],
                    ];
                    let mut b_mat = [[0.0f64; 3]; 3];
                    for a in 0..3 {
                        let ga = g_rows[a];
                        for c in 0..3 {
                            b_mat[a][c] = ga[0] * de[c][0] + ga[1] * de[c][1] + ga[2] * de[c][2];
                        }
                    }
                    let tau = b_mat[0][0] + b_mat[1][1] + b_mat[2][2];
                    gmr_b[l] = shape_deriv_sym6_mass(gmr, b_mat, tau);
                    gmi_b[l] = shape_deriv_sym6_mass(gmi, b_mat, tau);
                    gcr_b[l] = shape_deriv_sym6_curl(gcr, b_mat, tau);
                    gci_b[l] = shape_deriv_sym6_curl(gci, b_mat, tau);
                } else {
                    gmr_b[l] = gmr;
                    gmi_b[l] = gmi;
                    gcr_b[l] = gcr;
                    gci_b[l] = gci;
                }
                orients[l] = ElemOrient::from_elem(nd, signs6_vec[e]);
            }

            let mut umr = [[0.0f64; 210]; 8];
            let mut umi = [[0.0f64; 210]; 8];
            let mut ucr = [[0.0f64; 105]; 8];
            let mut uci = [[0.0f64; 105]; 8];
            contract_batch(&rt.t_mass, &gmr_b, cnt, &mut umr);
            contract_batch(&rt.t_mass, &gmi_b, cnt, &mut umi);
            contract_batch(&rt.t_curl, &gcr_b, cnt, &mut ucr);
            contract_batch(&rt.t_curl, &gci_b, cnt, &mut uci);

            let mut tmp = [0.0f64; 400];
            for l in 0..cnt {
                let dst = l * 400..(l + 1) * 400;
                unpack_curl_and_orient(&ucr[l], &orients[l], &mut tmp);
                kr_blk[dst.clone()].copy_from_slice(&tmp);
                unpack_curl_and_orient(&uci[l], &orients[l], &mut tmp);
                ki_blk[dst.clone()].copy_from_slice(&tmp);
                unpack_mass_and_orient(&umr[l], &orients[l], &mut tmp);
                mr_blk[dst.clone()].copy_from_slice(&tmp);
                unpack_mass_and_orient(&umi[l], &orients[l], &mut tmp);
                mi_blk[dst].copy_from_slice(&tmp);
            }
            None
        });

    if let Some(msg) = err_opt {
        return Err(msg);
    }

    type RowTuple = (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let rows_data: Vec<RowTuple> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let start = gather.dof_ptr[row];
            let end = gather.dof_ptr[row + 1];
            let mut entries: Vec<(i64, f64, f64, f64, f64)> =
                Vec::with_capacity((end - start) * 20);
            for p in start..end {
                let e = gather.elem_ids[p];
                let li = gather.local_pos[p];
                let row_off = e * 400 + li * 20;
                let dof_base = e * 20;
                for lj in 0..20 {
                    let col = flat_dofs[dof_base + lj] as i64;
                    let idx = row_off + lj;
                    entries.push((col, kr_all[idx], ki_all[idx], mr_all[idx], mi_all[idx]));
                }
            }
            entries.sort_unstable_by_key(|t| t.0);
            let mut cols = Vec::with_capacity(entries.len());
            let mut kre = Vec::with_capacity(entries.len());
            let mut kim = Vec::with_capacity(entries.len());
            let mut mre = Vec::with_capacity(entries.len());
            let mut mim = Vec::with_capacity(entries.len());
            for (c, kr, ki, mrv, miv) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c {
                        let idx = cols.len() - 1;
                        kre[idx] += kr;
                        kim[idx] += ki;
                        mre[idx] += mrv;
                        mim[idx] += miv;
                        continue;
                    }
                }
                cols.push(c);
                kre.push(kr);
                kim.push(ki);
                mre.push(mrv);
                mim.push(miv);
            }
            (cols, kre, kim, mre, mim)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &rows_data {
        total_nnz += r.0.len();
        indptr.push(total_nnz as i64);
    }
    let mut indices = Vec::with_capacity(total_nnz);
    let mut k_re_all = Vec::with_capacity(total_nnz);
    let mut k_im_all = Vec::with_capacity(total_nnz);
    let mut m_re_all = Vec::with_capacity(total_nnz);
    let mut m_im_all = Vec::with_capacity(total_nnz);
    for (c, kr, ki, mrv, miv) in rows_data {
        indices.extend(c);
        k_re_all.extend(kr);
        k_im_all.extend(ki);
        m_re_all.extend(mrv);
        m_im_all.extend(miv);
    }
    Ok((indptr, indices, k_re_all, k_im_all, m_re_all, m_im_all))
}

// =========================================================================
// v2.8 W10: 9-scalar full non-reciprocal / bianisotropic tensor assembly
// (Polder ferrite, chiral Pasteur, Tellegen; strictly non-conjugate bilinear)
// =========================================================================

struct RefTensorsP2Full9 {
    /// `t_mass_9[3*a + b][i*20 + j] = int_{K_hat} phi_i[a] * phi_j[b] dV_hat`
    t_mass_9: [[f64; 400]; 9],
    /// `t_curl_9[3*a + b][ci*14 + cj] = int_{K_hat} curl_i[a] * curl_j[b] dV_hat`
    t_curl_9: [[f64; 196]; 9],
    /// `t_cross_ce_9[3*a + b][ci*20 + j] = int_{K_hat} curl_{ci}[a] * phi_j[b] dV_hat`
    t_cross_ce_9: [[f64; 280]; 9],
}

static REF_TENSORS_P2_FULL9: OnceLock<RefTensorsP2Full9> = OnceLock::new();

fn build_ref_tensors_p2_full9() -> RefTensorsP2Full9 {
    let (bary, w_ref) = duffy_quad36();
    let grad_l: [[f64; 3]; 4] = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut edge_curl = [[0.0f64; 3]; 6];
    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let cr = cross3(grad_l[a], grad_l[b]);
        edge_curl[loc] = [2.0 * cr[0], 2.0 * cr[1], 2.0 * cr[2]];
    }
    let mut face_cross = [([0.0f64; 3], [0.0f64; 3]); 4];
    for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        face_cross[fl] = (cross3(grad_l[b], grad_l[c]), cross3(grad_l[c], grad_l[a]));
    }

    let mut t_mass_9 = [[0.0f64; 400]; 9];
    let mut t_curl_9 = [[0.0f64; 196]; 9];
    let mut t_cross_ce_9 = [[0.0f64; 280]; 9];
    let mut phi = [[0.0f64; 3]; 20];
    let mut cphi = [[0.0f64; 3]; 20];

    for q in 0..36 {
        let l = bary[q];
        let wq = w_ref[q] / 6.0;
        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            phi[loc] = [
                l[a] * grad_l[b][0] - l[b] * grad_l[a][0],
                l[a] * grad_l[b][1] - l[b] * grad_l[a][1],
                l[a] * grad_l[b][2] - l[b] * grad_l[a][2],
            ];
            cphi[loc] = edge_curl[loc];
            phi[6 + loc] = [
                l[a] * grad_l[b][0] + l[b] * grad_l[a][0],
                l[a] * grad_l[b][1] + l[b] * grad_l[a][1],
                l[a] * grad_l[b][2] + l[b] * grad_l[a][2],
            ];
            cphi[6 + loc] = [0.0, 0.0, 0.0];
        }
        for (fl, &(i0, i1, i2)) in LOCAL_FACES.iter().enumerate() {
            let (g12, g20) = face_cross[fl];
            let (l0, l1, l2) = (l[i0], l[i1], l[i2]);
            let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);
            let idx1 = 12 + 2 * fl;
            let t1 = [
                l1 * gr2[0] - l2 * gr1[0],
                l1 * gr2[1] - l2 * gr1[1],
                l1 * gr2[2] - l2 * gr1[2],
            ];
            phi[idx1] = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
            let cr1 = cross3(gr0, t1);
            cphi[idx1] = [
                cr1[0] + 2.0 * l0 * g12[0],
                cr1[1] + 2.0 * l0 * g12[1],
                cr1[2] + 2.0 * l0 * g12[2],
            ];
            let idx2 = idx1 + 1;
            let t2 = [
                l2 * gr0[0] - l0 * gr2[0],
                l2 * gr0[1] - l0 * gr2[1],
                l2 * gr0[2] - l0 * gr2[2],
            ];
            phi[idx2] = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
            let cr2 = cross3(gr1, t2);
            cphi[idx2] = [
                cr2[0] + 2.0 * l1 * g20[0],
                cr2[1] + 2.0 * l1 * g20[1],
                cr2[2] + 2.0 * l1 * g20[2],
            ];
        }

        for (i, &u) in phi.iter().enumerate() {
            for (j, &v) in phi.iter().enumerate() {
                let idx = i * 20 + j;
                for a in 0..3 {
                    let wua = wq * u[a];
                    t_mass_9[a * 3][idx] += wua * v[0];
                    t_mass_9[a * 3 + 1][idx] += wua * v[1];
                    t_mass_9[a * 3 + 2][idx] += wua * v[2];
                }
            }
        }
        for (ci, &d_ci) in CURL_DOFS.iter().enumerate() {
            let u = cphi[d_ci];
            for (cj, &d_cj) in CURL_DOFS.iter().enumerate() {
                let v = cphi[d_cj];
                let idx = ci * 14 + cj;
                for a in 0..3 {
                    let wua = wq * u[a];
                    t_curl_9[a * 3][idx] += wua * v[0];
                    t_curl_9[a * 3 + 1][idx] += wua * v[1];
                    t_curl_9[a * 3 + 2][idx] += wua * v[2];
                }
            }
            for (j, &v) in phi.iter().enumerate() {
                let idx = ci * 20 + j;
                for a in 0..3 {
                    let wua = wq * u[a];
                    t_cross_ce_9[a * 3][idx] += wua * v[0];
                    t_cross_ce_9[a * 3 + 1][idx] += wua * v[1];
                    t_cross_ce_9[a * 3 + 2][idx] += wua * v[2];
                }
            }
        }
    }
    RefTensorsP2Full9 {
        t_mass_9,
        t_curl_9,
        t_cross_ce_9,
    }
}

#[inline]
fn ref_tensors_p2_full9() -> &'static RefTensorsP2Full9 {
    REF_TENSORS_P2_FULL9.get_or_init(build_ref_tensors_p2_full9)
}

#[inline]
fn mat3_mul_complex9(
    ar: [f64; 9],
    ai: [f64; 9],
    br: [f64; 9],
    bi: [f64; 9],
) -> ([f64; 9], [f64; 9]) {
    let mut cr = [0.0f64; 9];
    let mut ci = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            let mut sr = 0.0;
            let mut si = 0.0;
            for k in 0..3 {
                let x_r = ar[r * 3 + k];
                let x_i = ai[r * 3 + k];
                let y_r = br[k * 3 + c];
                let y_i = bi[k * 3 + c];
                sr += x_r * y_r - x_i * y_i;
                si += x_r * y_i + x_i * y_r;
            }
            cr[r * 3 + c] = sr;
            ci[r * 3 + c] = si;
        }
    }
    (cr, ci)
}

/// Pull back 3x3 real tensor `t9` via `G[a, b] = scale * u[a]^T * T * v[b]`.
#[inline]
fn pullback9_real(u: [[f64; 3]; 3], v: [[f64; 3]; 3], t9: [f64; 9], scale: f64) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for a in 0..3 {
        let ua = u[a];
        // w[c] = sum_r ua[r] * T[r, c]
        let w0 = ua[0] * t9[0] + ua[1] * t9[3] + ua[2] * t9[6];
        let w1 = ua[0] * t9[1] + ua[1] * t9[4] + ua[2] * t9[7];
        let w2 = ua[0] * t9[2] + ua[1] * t9[5] + ua[2] * t9[8];
        for b in 0..3 {
            let vb = v[b];
            out[a * 3 + b] = scale * (w0 * vb[0] + w1 * vb[1] + w2 * vb[2]);
        }
    }
    out
}

#[inline]
fn contract9_full<const N: usize>(t: &[[f64; N]; 9], g: &[f64; 9], out: &mut [f64; N]) {
    let (g0, g1, g2) = (g[0], g[1], g[2]);
    let (g3, g4, g5) = (g[3], g[4], g[5]);
    let (g6, g7, g8) = (g[6], g[7], g[8]);
    let (t0, t1, t2) = (&t[0], &t[1], &t[2]);
    let (t3, t4, t5) = (&t[3], &t[4], &t[5]);
    let (t6, t7, t8) = (&t[6], &t[7], &t[8]);
    for p in 0..N {
        out[p] = g0 * t0[p]
            + g1 * t1[p]
            + g2 * t2[p]
            + g3 * t3[p]
            + g4 * t4[p]
            + g5 * t5[p]
            + g6 * t6[p]
            + g7 * t7[p]
            + g8 * t8[p];
    }
}

/// Compute one tetrahedron's full non-symmetric `(K_re, K_im, M_re, M_im, C_re, C_im)` for 9-scalar tensors.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn compute_elem_p2_full_tensor(
    verts: [[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    eps_re: [f64; 9],
    eps_im: [f64; 9],
    imu_re: [f64; 9],
    imu_im: [f64; 9],
    xi_re_opt: Option<[f64; 9]>,
    xi_im_opt: Option<[f64; 9]>,
    zeta_re_opt: Option<[f64; 9]>,
    zeta_im_opt: Option<[f64; 9]>,
) -> Result<([f64; 400], [f64; 400], [f64; 400], [f64; 400], [f64; 400], [f64; 400]), String> {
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
    let det = det3(e1, e2, e3);
    let abs_det = det.abs();
    if abs_det <= 0.0 || !abs_det.is_finite() {
        return Err(format!(
            "Degenerate tetrahedron encountered (volume={})",
            abs_det / 6.0
        ));
    }
    let inv_det = 1.0 / det;
    let sgn_det = if det >= 0.0 { 1.0 } else { -1.0 };
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g_rows = [
        [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det],
        [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det],
        [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det],
    ];
    let e_cols = [e1, e2, e3];

    let has_me = xi_re_opt.is_some()
        || xi_im_opt.is_some()
        || zeta_re_opt.is_some()
        || zeta_im_opt.is_some();

    let (eff_er, eff_ei, q1_r, q1_i, q2_r, q2_i) = if has_me {
        let xr = xi_re_opt.unwrap_or([0.0; 9]);
        let xi = xi_im_opt.unwrap_or([0.0; 9]);
        let zr = zeta_re_opt.unwrap_or([0.0; 9]);
        let zi = zeta_im_opt.unwrap_or([0.0; 9]);
        // Q1 = inv_mu * zeta, Q2 = xi * inv_mu, eps_eff = eps - xi * (inv_mu * zeta)
        let (q1r, q1i) = mat3_mul_complex9(imu_re, imu_im, zr, zi);
        let (q2r, q2i) = mat3_mul_complex9(xr, xi, imu_re, imu_im);
        let (sub_r, sub_i) = mat3_mul_complex9(xr, xi, q1r, q1i);
        let mut er = eps_re;
        let mut ei = eps_im;
        for k in 0..9 {
            er[k] -= sub_r[k];
            ei[k] -= sub_i[k];
        }
        (er, ei, q1r, q1i, q2r, q2i)
    } else {
        (eps_re, eps_im, [0.0; 9], [0.0; 9], [0.0; 9], [0.0; 9])
    };

    let rt = ref_tensors_p2_full9();
    let orient = ElemOrient::from_elem(nodes, signs_edge);

    // 1. Mass matrix M = int phi^T eps_eff phi dV
    let gmr = pullback9_real(g_rows, g_rows, eff_er, abs_det);
    let gmi = pullback9_real(g_rows, g_rows, eff_ei, abs_det);
    let mut mr = [0.0f64; 400];
    let mut mi = [0.0f64; 400];
    contract9_full(&rt.t_mass_9, &gmr, &mut mr);
    contract9_full(&rt.t_mass_9, &gmi, &mut mi);
    orient.apply_in_place(&mut mr);
    orient.apply_in_place(&mut mi);

    // 2. Stiffness matrix K = int (curl phi)^T inv_mu (curl phi) dV
    let inv_abs = 1.0 / abs_det;
    let gcr = pullback9_real(e_cols, e_cols, imu_re, inv_abs);
    let gci = pullback9_real(e_cols, e_cols, imu_im, inv_abs);
    let mut k14_r = [0.0f64; 196];
    let mut k14_i = [0.0f64; 196];
    contract9_full(&rt.t_curl_9, &gcr, &mut k14_r);
    contract9_full(&rt.t_curl_9, &gci, &mut k14_i);
    let mut kr = [0.0f64; 400];
    let mut ki = [0.0f64; 400];
    for (ci, &dof_i) in CURL_DOFS.iter().enumerate() {
        let row = dof_i * 20;
        let src = ci * 14;
        for (cj, &col) in CURL_DOFS.iter().enumerate() {
            kr[row + col] = k14_r[src + cj];
            ki[row + col] = k14_i[src + cj];
        }
    }
    orient.apply_in_place(&mut kr);
    orient.apply_in_place(&mut ki);

    // 3. Optional magnetoelectric coupling C = int [(curl phi)^T Q1 phi - phi^T Q2 (curl phi)] dV
    let mut cr = [0.0f64; 400];
    let mut ci_mat = [0.0f64; 400];
    if has_me {
        let g_cer = pullback9_real(e_cols, g_rows, q1_r, sgn_det);
        let g_cei = pullback9_real(e_cols, g_rows, q1_i, sgn_det);
        let g_ecr = pullback9_real(g_rows, e_cols, q2_r, sgn_det);
        let g_eci = pullback9_real(g_rows, e_cols, q2_i, sgn_det);
        let mut ce_r = [0.0f64; 280];
        let mut ce_i = [0.0f64; 280];
        contract9_full(&rt.t_cross_ce_9, &g_cer, &mut ce_r);
        contract9_full(&rt.t_cross_ce_9, &g_cei, &mut ce_i);

        // Transpose G_ec into G_ec^T so we reuse t_cross_ce_9 directly:
        // (phi_i)^T G_ec (curl_{cj}) = sum_{a,b} G_ec[a,b] * (curl_{cj}[b] * phi_i[a])
        let g_ecr_t = [
            g_ecr[0], g_ecr[3], g_ecr[6], g_ecr[1], g_ecr[4], g_ecr[7], g_ecr[2], g_ecr[5],
            g_ecr[8],
        ];
        let g_eci_t = [
            g_eci[0], g_eci[3], g_eci[6], g_eci[1], g_eci[4], g_eci[7], g_eci[2], g_eci[5],
            g_eci[8],
        ];
        let mut ec_tr = [0.0f64; 280];
        let mut ec_ti = [0.0f64; 280];
        contract9_full(&rt.t_cross_ce_9, &g_ecr_t, &mut ec_tr);
        contract9_full(&rt.t_cross_ce_9, &g_eci_t, &mut ec_ti);

        for (c_idx, &row_dof) in CURL_DOFS.iter().enumerate() {
            let base = c_idx * 20;
            for j in 0..20 {
                cr[row_dof * 20 + j] += ce_r[base + j];
                ci_mat[row_dof * 20 + j] += ce_i[base + j];
                // Term -phi_j^T Q2 (curl_{c_idx}) sits at matrix entry (j, row_dof)
                cr[j * 20 + row_dof] -= ec_tr[base + j];
                ci_mat[j * 20 + row_dof] -= ec_ti[base + j];
            }
        }
        orient.apply_in_place(&mut cr);
        orient.apply_in_place(&mut ci_mat);
    }

    Ok((kr, ki, mr, mi, cr, ci_mat))
}

/// Assemble full non-symmetric 3D hierarchical `p=2` Nedelec CSR matrices `(K, M, C)` with
/// arbitrary 9-scalar `3x3` complex tensors (Polder ferrite, chiral Pasteur, Tellegen, bianisotropic).
///
/// Strictly non-conjugate bilinear weak form: `A(omega) = K + j k0 C - k0^2 M` where
/// `M` uses `eps_eff = eps - xi * inv_mu * zeta` and `C = int (curl u)^T (inv_mu zeta) v - u^T (xi inv_mu) (curl v)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (vertices, tets, elem_dofs, elem_signs, n_dofs, eps9_re, eps9_im, inv_mu9_re, inv_mu9_im, xi9_re = None, xi9_im = None, zeta9_re = None, zeta9_im = None))]
pub fn assemble_nedelec_p2_tet_full_tensor_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps9_re: PyReadonlyArray2<'py, f64>,
    eps9_im: PyReadonlyArray2<'py, f64>,
    inv_mu9_re: PyReadonlyArray2<'py, f64>,
    inv_mu9_im: PyReadonlyArray2<'py, f64>,
    xi9_re: Option<PyReadonlyArray2<'py, f64>>,
    xi9_im: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_re: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_im: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps9_re.as_array();
    let ei = eps9_im.as_array();
    let mr = inv_mu9_re.as_array();
    let mi = inv_mu9_im.as_array();

    let n_elems = t_arr.nrows();
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 || s_arr.nrows() != n_elems || s_arr.ncols() < 6
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must be (n_tets, 20) and elem_signs (n_tets, >=6)",
        ));
    }
    if er.nrows() != n_elems
        || er.ncols() != 9
        || ei.nrows() != n_elems
        || ei.ncols() != 9
        || mr.nrows() != n_elems
        || mr.ncols() != 9
        || mi.nrows() != n_elems
        || mi.ncols() != 9
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "9-scalar full tensors eps9/inv_mu9 must have shape (n_tets, 9)",
        ));
    }

    let read_opt9 = |opt: Option<PyReadonlyArray2<'py, f64>>| -> PyResult<Option<Vec<[f64; 9]>>> {
        if let Some(a) = opt {
            let av = a.as_array();
            if av.nrows() != n_elems || av.ncols() != 9 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Optional xi9/zeta9 tensors must have shape (n_tets, 9)",
                ));
            }
            let mut out = Vec::with_capacity(n_elems);
            for e in 0..n_elems {
                let mut r = [0.0f64; 9];
                for k in 0..9 {
                    r[k] = av[[e, k]];
                }
                out.push(r);
            }
            Ok(Some(out))
        } else {
            Ok(None)
        }
    };

    let xr_opt = read_opt9(xi9_re)?;
    let xi_opt = read_opt9(xi9_im)?;
    let zr_opt = read_opt9(zeta9_re)?;
    let zi_opt = read_opt9(zeta9_im)?;

    let verts_vec: Vec<[f64; 3]> = (0..v_arr.nrows())
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..n_elems)
        .map(|e| [t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]])
        .collect();
    let signs6_vec: Vec<[f64; 6]> = (0..n_elems)
        .map(|e| {
            [
                s_arr[[e, 0]],
                s_arr[[e, 1]],
                s_arr[[e, 2]],
                s_arr[[e, 3]],
                s_arr[[e, 4]],
                s_arr[[e, 5]],
            ]
        })
        .collect();
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let to_vec9 = |av: numpy::ndarray::ArrayView2<'_, f64>| -> Vec<[f64; 9]> {
        (0..n_elems)
            .map(|e| {
                let mut r = [0.0f64; 9];
                for k in 0..9 {
                    r[k] = av[[e, k]];
                }
                r
            })
            .collect()
    };
    let er_v = to_vec9(er);
    let ei_v = to_vec9(ei);
    let mr_v = to_vec9(mr);
    let mi_v = to_vec9(mi);

    let (indptr, indices, k_re, k_im, m_re, m_im, c_re, c_im) = py
        .allow_threads(|| {
            crate::with_thread_budget(|| -> Result<_, String> {
                let gather = build_gather_by_dof_map_rs(&flat_dofs, n_elems, 20, n_dofs);
                type ElemFullRes = (
                    [f64; 400],
                    [f64; 400],
                    [f64; 400],
                    [f64; 400],
                    [f64; 400],
                    [f64; 400],
                );
                let elem_res: Result<Vec<ElemFullRes>, String> = (0..n_elems)
                    .into_par_iter()
                    .map(|e| {
                        let nd = tets_vec[e];
                        let vs = [
                            verts_vec[nd[0] as usize],
                            verts_vec[nd[1] as usize],
                            verts_vec[nd[2] as usize],
                            verts_vec[nd[3] as usize],
                        ];
                        compute_elem_p2_full_tensor(
                            vs,
                            nd,
                            signs6_vec[e],
                            er_v[e],
                            ei_v[e],
                            mr_v[e],
                            mi_v[e],
                            xr_opt.as_ref().map(|v| v[e]),
                            xi_opt.as_ref().map(|v| v[e]),
                            zr_opt.as_ref().map(|v| v[e]),
                            zi_opt.as_ref().map(|v| v[e]),
                        )
                    })
                    .collect();
                let elems = elem_res?;

                type Row6 = (
                    Vec<i64>,
                    Vec<f64>,
                    Vec<f64>,
                    Vec<f64>,
                    Vec<f64>,
                    Vec<f64>,
                    Vec<f64>,
                );
                let rows_data: Vec<Row6> = (0..n_dofs)
                    .into_par_iter()
                    .map(|row| {
                        let start = gather.dof_ptr[row];
                        let end = gather.dof_ptr[row + 1];
                        let mut entries: Vec<(i64, f64, f64, f64, f64, f64, f64)> =
                            Vec::with_capacity((end - start) * 20);
                        for p in start..end {
                            let e = gather.elem_ids[p];
                            let li = gather.local_pos[p];
                            let row_off = li * 20;
                            let dof_base = e * 20;
                            let (kr, ki, mr_l, mi_l, cr, ci_l) = &elems[e];
                            for lj in 0..20 {
                                let col = flat_dofs[dof_base + lj] as i64;
                                let idx = row_off + lj;
                                entries.push((
                                    col,
                                    kr[idx],
                                    ki[idx],
                                    mr_l[idx],
                                    mi_l[idx],
                                    cr[idx],
                                    ci_l[idx],
                                ));
                            }
                        }
                        entries.sort_unstable_by_key(|t| t.0);
                        let mut cols = Vec::with_capacity(entries.len());
                        let mut kre = Vec::with_capacity(entries.len());
                        let mut kim = Vec::with_capacity(entries.len());
                        let mut mre = Vec::with_capacity(entries.len());
                        let mut mim = Vec::with_capacity(entries.len());
                        let mut cre = Vec::with_capacity(entries.len());
                        let mut cim = Vec::with_capacity(entries.len());
                        for (c, vkr, vki, vmr, vmi, vcr, vci) in entries {
                            if let Some(&last_c) = cols.last() {
                                if last_c == c {
                                    let idx = cols.len() - 1;
                                    kre[idx] += vkr;
                                    kim[idx] += vki;
                                    mre[idx] += vmr;
                                    mim[idx] += vmi;
                                    cre[idx] += vcr;
                                    cim[idx] += vci;
                                    continue;
                                }
                            }
                            cols.push(c);
                            kre.push(vkr);
                            kim.push(vki);
                            mre.push(vmr);
                            mim.push(vmi);
                            cre.push(vcr);
                            cim.push(vci);
                        }
                        (cols, kre, kim, mre, mim, cre, cim)
                    })
                    .collect();

                let mut indptr = Vec::with_capacity(n_dofs + 1);
                indptr.push(0i64);
                let mut total_nnz = 0usize;
                for r in &rows_data {
                    total_nnz += r.0.len();
                    indptr.push(total_nnz as i64);
                }
                let mut indices = Vec::with_capacity(total_nnz);
                let mut kr_all = Vec::with_capacity(total_nnz);
                let mut ki_all = Vec::with_capacity(total_nnz);
                let mut mr_all = Vec::with_capacity(total_nnz);
                let mut mi_all = Vec::with_capacity(total_nnz);
                let mut cr_all = Vec::with_capacity(total_nnz);
                let mut ci_all = Vec::with_capacity(total_nnz);
                for (c, kr, ki, mrv, miv, crv, civ) in rows_data {
                    indices.extend(c);
                    kr_all.extend(kr);
                    ki_all.extend(ki);
                    mr_all.extend(mrv);
                    mi_all.extend(miv);
                    cr_all.extend(crv);
                    ci_all.extend(civ);
                }
                Ok((indptr, indices, kr_all, ki_all, mr_all, mi_all, cr_all, ci_all))
            })
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im))?;
    out.set_item("c_re", PyArray1::from_vec(py, c_re))?;
    out.set_item("c_im", PyArray1::from_vec(py, c_im))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

/// Assemble 3D hierarchical `p=2` Nedelec CSR matrices with diagonal complex anisotropic tensors
/// `(eps_x, eps_y, eps_z)` and `(inv_mu_x, inv_mu_y, inv_mu_z)` via Kirby-Logg tensor contraction.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_nedelec_p2_tet_aniso_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray2<'py, f64>,
    eps_im: PyReadonlyArray2<'py, f64>,
    inv_mu_re: PyReadonlyArray2<'py, f64>,
    inv_mu_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps_re.as_array();
    let ei = eps_im.as_array();
    let mr = inv_mu_re.as_array();
    let mi = inv_mu_im.as_array();

    let n_elems = t_arr.nrows();
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    if er.nrows() != n_elems
        || er.ncols() != 3
        || ei.nrows() != n_elems
        || ei.ncols() != 3
        || mr.nrows() != n_elems
        || mr.ncols() != 3
        || mi.nrows() != n_elems
        || mi.ncols() != 3
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Anisotropic tensors must have shape (n_tets, 3)",
        ));
    }

    let verts_vec: Vec<[f64; 3]> = (0..v_arr.nrows())
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..n_elems)
        .map(|e| [t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]])
        .collect();
    let signs6_vec: Vec<[f64; 6]> = (0..n_elems)
        .map(|e| {
            [
                s_arr[[e, 0]],
                s_arr[[e, 1]],
                s_arr[[e, 2]],
                s_arr[[e, 3]],
                s_arr[[e, 4]],
                s_arr[[e, 5]],
            ]
        })
        .collect();
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let er_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [er[[e, 0]], er[[e, 1]], er[[e, 2]]])
        .collect();
    let ei_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [ei[[e, 0]], ei[[e, 1]], ei[[e, 2]]])
        .collect();
    let mr_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [mr[[e, 0]], mr[[e, 1]], mr[[e, 2]]])
        .collect();
    let mi_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [mi[[e, 0]], mi[[e, 1]], mi[[e, 2]]])
        .collect();

    let (indptr, indices, k_re_all, k_im_all, m_re_all, m_im_all) = py
        .allow_threads(|| {
            crate::with_thread_budget(|| {
                assemble_aniso_or_deriv_core(
                    &verts_vec,
                    None,
                    &tets_vec,
                    &signs6_vec,
                    &flat_dofs,
                    n_dofs,
                    &er_v,
                    &ei_v,
                    &mr_v,
                    &mi_v,
                )
            })
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re_all))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im_all))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re_all))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im_all))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

/// Assemble exact analytic shape derivatives `(dK/dtheta, dM/dtheta)` in CSR format for a
/// fixed-topology vertex velocity field `dvertices = dv/dtheta` (shape `(n_verts, 3)`).
///
/// Reuses the exact Kirby-Logg reference tensors `T_mass`/`T_curl` via 3x3 matrix calculus.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_nedelec_p2_shape_deriv_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    dvertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray2<'py, f64>,
    eps_im: PyReadonlyArray2<'py, f64>,
    inv_mu_re: PyReadonlyArray2<'py, f64>,
    inv_mu_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let dv_arr = dvertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps_re.as_array();
    let ei = eps_im.as_array();
    let mr = inv_mu_re.as_array();
    let mi = inv_mu_im.as_array();

    let n_verts = v_arr.nrows();
    let n_elems = t_arr.nrows();
    if v_arr.ncols() != 3 || dv_arr.nrows() != n_verts || dv_arr.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices and dvertices must have matching shape (n_verts, 3)",
        ));
    }
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    if er.nrows() != n_elems
        || er.ncols() != 3
        || ei.nrows() != n_elems
        || ei.ncols() != 3
        || mr.nrows() != n_elems
        || mr.ncols() != 3
        || mi.nrows() != n_elems
        || mi.ncols() != 3
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Anisotropic tensors must have shape (n_tets, 3)",
        ));
    }

    let verts_vec: Vec<[f64; 3]> = (0..n_verts)
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let dverts_vec: Vec<[f64; 3]> = (0..n_verts)
        .map(|i| [dv_arr[[i, 0]], dv_arr[[i, 1]], dv_arr[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..n_elems)
        .map(|e| [t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]])
        .collect();
    let signs6_vec: Vec<[f64; 6]> = (0..n_elems)
        .map(|e| {
            [
                s_arr[[e, 0]],
                s_arr[[e, 1]],
                s_arr[[e, 2]],
                s_arr[[e, 3]],
                s_arr[[e, 4]],
                s_arr[[e, 5]],
            ]
        })
        .collect();
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let er_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [er[[e, 0]], er[[e, 1]], er[[e, 2]]])
        .collect();
    let ei_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [ei[[e, 0]], ei[[e, 1]], ei[[e, 2]]])
        .collect();
    let mr_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [mr[[e, 0]], mr[[e, 1]], mr[[e, 2]]])
        .collect();
    let mi_v: Vec<[f64; 3]> = (0..n_elems)
        .map(|e| [mi[[e, 0]], mi[[e, 1]], mi[[e, 2]]])
        .collect();

    let (indptr, indices, dk_re, dk_im, dm_re, dm_im) = py
        .allow_threads(|| {
            crate::with_thread_budget(|| {
                assemble_aniso_or_deriv_core(
                    &verts_vec,
                    Some(&dverts_vec),
                    &tets_vec,
                    &signs6_vec,
                    &flat_dofs,
                    n_dofs,
                    &er_v,
                    &ei_v,
                    &mr_v,
                    &mi_v,
                )
            })
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("dk_re", PyArray1::from_vec(py, dk_re))?;
    out.set_item("dk_im", PyArray1::from_vec(py, dk_im))?;
    out.set_item("dm_re", PyArray1::from_vec(py, dm_re))?;
    out.set_item("dm_im", PyArray1::from_vec(py, dm_im))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_duffy_aniso(
        verts: [[f64; 3]; 4],
        nodes: [i64; 4],
        signs_edge: [f64; 6],
        eps_d: [f64; 3],
        imu_d: [f64; 3],
    ) -> ([f64; 400], [f64; 400]) {
        let (bary, w_ref) = duffy_quad36();
        let (_, g_rows, abs_det) = tet_jacobian_frames(verts).unwrap();
        let vol = abs_det / 6.0;
        let g1 = g_rows[0];
        let g2 = g_rows[1];
        let g3 = g_rows[2];
        let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
        let grad_l = [g0, g1, g2, g3];

        let mut k_loc = [0.0f64; 400];
        let mut m_loc = [0.0f64; 400];
        let mut phi = [[0.0f64; 3]; 20];
        let mut cphi = [[0.0f64; 3]; 20];
        for q in 0..36 {
            let l = bary[q];
            let wq = w_ref[q] * vol;
            for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
                let s = signs_edge[loc];
                phi[loc] = [
                    s * (l[a] * grad_l[b][0] - l[b] * grad_l[a][0]),
                    s * (l[a] * grad_l[b][1] - l[b] * grad_l[a][1]),
                    s * (l[a] * grad_l[b][2] - l[b] * grad_l[a][2]),
                ];
                let cr = cross3(grad_l[a], grad_l[b]);
                cphi[loc] = [2.0 * s * cr[0], 2.0 * s * cr[1], 2.0 * s * cr[2]];
                let (i0, i1) = if nodes[a] < nodes[b] { (a, b) } else { (b, a) };
                phi[6 + loc] = [
                    l[i0] * grad_l[i1][0] + l[i1] * grad_l[i0][0],
                    l[i0] * grad_l[i1][1] + l[i1] * grad_l[i0][1],
                    l[i0] * grad_l[i1][2] + l[i1] * grad_l[i0][2],
                ];
                cphi[6 + loc] = [0.0, 0.0, 0.0];
            }
            for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
                let mut arr = [a, b, c];
                arr.sort_by_key(|&k| nodes[k]);
                let (i0, i1, i2) = (arr[0], arr[1], arr[2]);
                let (l0, l1, l2) = (l[i0], l[i1], l[i2]);
                let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);
                let idx1 = 12 + 2 * fl;
                let t1 = [
                    l1 * gr2[0] - l2 * gr1[0],
                    l1 * gr2[1] - l2 * gr1[1],
                    l1 * gr2[2] - l2 * gr1[2],
                ];
                phi[idx1] = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
                let cr1 = cross3(gr0, t1);
                let g12 = cross3(gr1, gr2);
                cphi[idx1] = [
                    cr1[0] + 2.0 * l0 * g12[0],
                    cr1[1] + 2.0 * l0 * g12[1],
                    cr1[2] + 2.0 * l0 * g12[2],
                ];
                let idx2 = idx1 + 1;
                let t2 = [
                    l2 * gr0[0] - l0 * gr2[0],
                    l2 * gr0[1] - l0 * gr2[1],
                    l2 * gr0[2] - l0 * gr2[2],
                ];
                phi[idx2] = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
                let cr2 = cross3(gr1, t2);
                let g20 = cross3(gr2, gr0);
                cphi[idx2] = [
                    cr2[0] + 2.0 * l1 * g20[0],
                    cr2[1] + 2.0 * l1 * g20[1],
                    cr2[2] + 2.0 * l1 * g20[2],
                ];
            }
            for i in 0..20 {
                for j in 0..20 {
                    let mut dm = 0.0;
                    let mut dk = 0.0;
                    for d in 0..3 {
                        dm += eps_d[d] * phi[i][d] * phi[j][d];
                        dk += imu_d[d] * cphi[i][d] * cphi[j][d];
                    }
                    m_loc[i * 20 + j] += dm * wq;
                    k_loc[i * 20 + j] += dk * wq;
                }
            }
        }
        (k_loc, m_loc)
    }

    #[test]
    fn test_kirby_logg_matches_36pt_duffy_all_orientations() {
        let verts = [
            [0.1, -0.2, 0.05],
            [1.3, 0.15, -0.1],
            [0.25, 0.95, 0.3],
            [0.4, 0.2, 1.15],
        ];
        let eps_d = [3.48, 2.20, 4.15];
        let imu_d = [0.85, 1.12, 0.93];
        let rt = ref_tensors_p2();
        let (e_cols, g_rows, abs_det) = tet_jacobian_frames(verts).unwrap();
        let gm = sym6_metric_from_diag(g_rows, eps_d, abs_det);
        let gc = sym6_metric_from_diag(e_cols, imu_d, 1.0 / abs_det);
        let mut um = [0.0f64; 210];
        let mut uc = [0.0f64; 105];
        contract_scalar(&rt.t_mass, &gm, &mut um);
        contract_scalar(&rt.t_curl, &gc, &mut uc);

        // Test all 24 global vertex permutations (exercises all 6 face permutations + all edge signs)
        let perms = [
            [10, 20, 30, 40],
            [40, 10, 30, 20],
            [30, 40, 20, 10],
            [20, 30, 10, 40],
            [40, 30, 20, 10],
            [20, 10, 40, 30],
        ];
        for nodes in perms {
            let mut signs = [1.0f64; 6];
            for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
                signs[loc] = if nodes[a] < nodes[b] { 1.0 } else { -1.0 };
            }
            let (k_ref, m_ref) = direct_duffy_aniso(verts, nodes, signs, eps_d, imu_d);
            let orient = ElemOrient::from_elem(nodes, signs);
            let mut k_kl = [0.0f64; 400];
            let mut m_kl = [0.0f64; 400];
            unpack_curl_and_orient(&uc, &orient, &mut k_kl);
            unpack_mass_and_orient(&um, &orient, &mut m_kl);

            let k_norm = k_ref.iter().map(|v| v * v).sum::<f64>().sqrt();
            let m_norm = m_ref.iter().map(|v| v * v).sum::<f64>().sqrt();
            let k_err = k_ref
                .iter()
                .zip(k_kl.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                / k_norm;
            let m_err = m_ref
                .iter()
                .zip(m_kl.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                / m_norm;
            assert!(k_err <= 1e-13, "Kirby-Logg K rel err {k_err:.3e} > 1e-13");
            assert!(m_err <= 1e-13, "Kirby-Logg M rel err {m_err:.3e} > 1e-13");
        }
    }

    #[test]
    fn test_packed_simd_matches_scalar_exact() {
        let rt = ref_tensors_p2();
        let mut g_elems = [[0.0f64; 6]; 8];
        for (l, row) in g_elems.iter_mut().enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = ((l * 7 + c * 3 + 1) as f64) * 0.17 - 0.5;
            }
        }
        let mut out_simd = [[0.0f64; 210]; 8];
        contract_batch(&rt.t_mass, &g_elems, 8, &mut out_simd);
        for l in 0..8 {
            let mut out_sc = [0.0f64; 210];
            contract_scalar(&rt.t_mass, &g_elems[l], &mut out_sc);
            for p in 0..210 {
                assert!(
                    (out_simd[l][p] - out_sc[p]).abs() <= 1e-13,
                    "SIMD pack mismatch at lane {l}, p {p}"
                );
            }
        }
    }

    #[test]
    fn test_analytic_shape_deriv_matches_central_fd() {
        let v0 = [
            [0.05, 0.1, -0.02],
            [1.1, 0.2, 0.15],
            [0.2, 1.05, 0.25],
            [0.35, 0.18, 0.95],
        ];
        let dv = [
            [0.12, -0.05, 0.08],
            [-0.2, 0.31, -0.11],
            [0.07, -0.19, 0.22],
            [-0.09, 0.14, 0.27],
        ];
        let nodes = [40, 10, 30, 20];
        let mut signs = [1.0f64; 6];
        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            signs[loc] = if nodes[a] < nodes[b] { 1.0 } else { -1.0 };
        }
        let eps_d = [3.66, 2.1, 4.4];
        let imu_d = [0.9, 1.05, 1.15];

        let rt = ref_tensors_p2();
        let (e_cols, g_rows, abs_det) = tet_jacobian_frames(v0).unwrap();
        let gm = sym6_metric_from_diag(g_rows, eps_d, abs_det);
        let gc = sym6_metric_from_diag(e_cols, imu_d, 1.0 / abs_det);
        let de = [
            [dv[1][0] - dv[0][0], dv[1][1] - dv[0][1], dv[1][2] - dv[0][2]],
            [dv[2][0] - dv[0][0], dv[2][1] - dv[0][1], dv[2][2] - dv[0][2]],
            [dv[3][0] - dv[0][0], dv[3][1] - dv[0][1], dv[3][2] - dv[0][2]],
        ];
        let mut b_mat = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for c in 0..3 {
                b_mat[a][c] =
                    g_rows[a][0] * de[c][0] + g_rows[a][1] * de[c][1] + g_rows[a][2] * de[c][2];
            }
        }
        let tau = b_mat[0][0] + b_mat[1][1] + b_mat[2][2];
        let dgm = shape_deriv_sym6_mass(gm, b_mat, tau);
        let dgc = shape_deriv_sym6_curl(gc, b_mat, tau);
        let mut dum = [0.0f64; 210];
        let mut duc = [0.0f64; 105];
        contract_scalar(&rt.t_mass, &dgm, &mut dum);
        contract_scalar(&rt.t_curl, &dgc, &mut duc);
        let orient = ElemOrient::from_elem(nodes, signs);
        let mut dk_an = [0.0f64; 400];
        let mut dm_an = [0.0f64; 400];
        unpack_curl_and_orient(&duc, &orient, &mut dk_an);
        unpack_mass_and_orient(&dum, &orient, &mut dm_an);

        let h = 1e-6;
        let mut vp = v0;
        let mut vm = v0;
        for i in 0..4 {
            for d in 0..3 {
                vp[i][d] += h * dv[i][d];
                vm[i][d] -= h * dv[i][d];
            }
        }
        let (kp, mp) = direct_duffy_aniso(vp, nodes, signs, eps_d, imu_d);
        let (km, mm) = direct_duffy_aniso(vm, nodes, signs, eps_d, imu_d);
        let mut dk_err_sq = 0.0;
        let mut dk_ref_sq = 0.0;
        let mut dm_err_sq = 0.0;
        let mut dm_ref_sq = 0.0;
        for i in 0..400 {
            let dk_fd = (kp[i] - km[i]) / (2.0 * h);
            let dm_fd = (mp[i] - mm[i]) / (2.0 * h);
            dk_err_sq += (dk_an[i] - dk_fd).powi(2);
            dk_ref_sq += dk_fd.powi(2);
            dm_err_sq += (dm_an[i] - dm_fd).powi(2);
            dm_ref_sq += dm_fd.powi(2);
        }
        assert!((dk_err_sq.sqrt() / dk_ref_sq.sqrt()) <= 1e-8);
        assert!((dm_err_sq.sqrt() / dm_ref_sq.sqrt()) <= 1e-8);
    }

    #[test]
    fn test_full9_polder_ferrite_and_chiral_tellegen_symmetries() {
        let vs = [
            [0.0, 0.0, 0.0],
            [0.011, 0.001, 0.0],
            [0.002, 0.010, 0.001],
            [0.001, 0.002, 0.009],
        ];
        let nodes = [40i64, 10, 30, 20];
        let mut signs = [1.0f64; 6];
        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            signs[loc] = if nodes[a] < nodes[b] { 1.0 } else { -1.0 };
        }
        // Lossless Polder inv_mu: Hermitian (K^H = K) yet non-reciprocal (K^T != K)!
        let eps_r = [14.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.0, 0.0, 14.0];
        let eps_i = [0.0; 9];
        let imu_r = [1.25, 0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.0, 1.0];
        let imu_i = [0.0, 0.45, 0.0, -0.45, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (kr, ki, _, _, _, _) = compute_elem_p2_full_tensor(
            vs, nodes, signs, eps_r, eps_i, imu_r, imu_i, None, None, None, None,
        )
        .unwrap();

        let mut asym_sq = 0.0f64;
        let mut herm_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for i in 0..20 {
            for j in 0..20 {
                let ij = i * 20 + j;
                let ji = j * 20 + i;
                asym_sq += (kr[ij] - kr[ji]).powi(2) + (ki[ij] - ki[ji]).powi(2);
                herm_sq += (kr[ij] - kr[ji]).powi(2) + (ki[ij] + ki[ji]).powi(2);
                norm_sq += kr[ij].powi(2) + ki[ij].powi(2);
            }
        }
        assert!((asym_sq / norm_sq).sqrt() > 0.05, "Polder K must be non-reciprocal");
        assert!((herm_sq / norm_sq).sqrt() < 1e-14, "Lossless Polder K must be Hermitian");

        // Chiral Pasteur: xi = -j*kc*I, zeta = +j*kc*I => C^T == C (Lorentz reciprocal!)
        let kc = 0.25;
        let xi_i = [-kc, 0.0, 0.0, 0.0, -kc, 0.0, 0.0, 0.0, -kc];
        let zeta_i = [kc, 0.0, 0.0, 0.0, kc, 0.0, 0.0, 0.0, kc];
        let id9 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (_, _, _, _, cr_p, ci_p) = compute_elem_p2_full_tensor(
            vs,
            nodes,
            signs,
            eps_r,
            eps_i,
            id9,
            [0.0; 9],
            Some([0.0; 9]),
            Some(xi_i),
            Some([0.0; 9]),
            Some(zeta_i),
        )
        .unwrap();
        let mut c_asym_sq = 0.0f64;
        let mut c_norm_sq = 0.0f64;
        for i in 0..20 {
            for j in 0..20 {
                let ij = i * 20 + j;
                let ji = j * 20 + i;
                c_asym_sq += (cr_p[ij] - cr_p[ji]).powi(2) + (ci_p[ij] - ci_p[ji]).powi(2);
                c_norm_sq += cr_p[ij].powi(2) + ci_p[ij].powi(2);
            }
        }
        assert!(c_norm_sq > 0.0);
        assert!(
            (c_asym_sq / c_norm_sq).sqrt() < 1e-14,
            "Chiral Pasteur C must be symmetric"
        );

        // Non-reciprocal Tellegen: xi = chi*I, zeta = chi*I => C^T == -C (skew-symmetric!)
        let chi = 0.30;
        let chi9 = [chi, 0.0, 0.0, 0.0, chi, 0.0, 0.0, 0.0, chi];
        let (_, _, _, _, cr_t, ci_t) = compute_elem_p2_full_tensor(
            vs,
            nodes,
            signs,
            eps_r,
            eps_i,
            id9,
            [0.0; 9],
            Some(chi9),
            Some([0.0; 9]),
            Some(chi9),
            Some([0.0; 9]),
        )
        .unwrap();
        let mut c_skew_sq = 0.0f64;
        let mut c_t_norm_sq = 0.0f64;
        for i in 0..20 {
            for j in 0..20 {
                let ij = i * 20 + j;
                let ji = j * 20 + i;
                c_skew_sq += (cr_t[ij] + cr_t[ji]).powi(2) + (ci_t[ij] + ci_t[ji]).powi(2);
                c_t_norm_sq += cr_t[ij].powi(2) + ci_t[ij].powi(2);
            }
        }
        assert!(c_t_norm_sq > 0.0);
        assert!(
            (c_skew_sq / c_t_norm_sq).sqrt() < 1e-14,
            "Tellegen C must be skew-symmetric"
        );
    }
}
