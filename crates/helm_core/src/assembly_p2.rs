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
        .allow_threads(|| -> Result<_, String> {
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
}
