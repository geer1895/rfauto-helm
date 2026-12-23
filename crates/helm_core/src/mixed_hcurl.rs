//! Clean-room Apache-2.0 Conformal Mixed H(curl) Finite Element Family in pure Rust (`rayon`).
//!
//! Zero GPL/LGPL/MFEM code copy, zero OpenMP, strictly non-conjugate complex-symmetric bilinear
//! assembly (`A^T = A`, zero conjugation / zero `.vdot`). Supports all 4 conformal 1st-order
//! H(curl) edge elements sharing global oriented edges `(min(u, v), max(u, v))`:
//! 1. **Tetrahedron** (4 nodes, 6 edges): Whitney 1-forms, 8-pt positive Duffy quadrature;
//! 2. **Hexahedron** (8 nodes, 12 edges): tensor-product Nedelec on `[0,1]^3`, 8-pt GL quadrature;
//! 3. **Triangular Prism / Wedge** (6 nodes, 9 edges): Whitney-tri x linear-z, 14-pt Dunavant x GL;
//! 4. **Pyramid** (5 nodes, 8 edges): Gradinaru-Hiptmair / Zaglmayr rational conformal H(curl)
//!    basis on `{0 <= xi, eta <= 1 - zeta}` matching Hex/Prism quad bases and Tet/Prism tri sides
//!    with exact discrete gradient containment (`grad H^1 subset H(curl)`), 27-pt Duffy GL.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

pub const TET_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
pub const HEX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (3, 2),
    (4, 5),
    (7, 6),
    (0, 3),
    (1, 2),
    (4, 7),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];
pub const PRISM_EDGES: [(usize, usize); 9] = [
    (0, 1),
    (0, 2),
    (1, 2),
    (3, 4),
    (3, 5),
    (4, 5),
    (0, 3),
    (1, 4),
    (2, 5),
];
pub const PYR_EDGES: [(usize, usize); 8] = [
    (0, 1),
    (3, 2),
    (0, 3),
    (1, 2),
    (0, 4),
    (1, 4),
    (2, 4),
    (3, 4),
];

// 2-point Gauss-Legendre on [0, 1]
const GL2_X: [f64; 2] = [0.21132486540518713, 0.7886751345948129];
const GL2_W: [f64; 2] = [0.5, 0.5];

// 3-point Gauss-Legendre on [0, 1]
const GL3_X: [f64; 3] = [0.11270166537925831, 0.5, 0.8872983346207417];
const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

// 7-point positive-weight Dunavant degree-5 rule on reference triangle (area = 1/2)
const DUN7_PTS: [[f64; 2]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0],
    [0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.059715871789770],
    [0.470142064105115, 0.470142064105115],
    [0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.797426985353087],
    [0.101286507323456, 0.101286507323456],
];
const DUN7_WTS: [f64; 7] = [
    0.1125,
    0.066197076394253,
    0.066197076394253,
    0.066197076394253,
    0.0629695902724135,
    0.0629695902724135,
    0.0629695902724135,
];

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
fn det_and_inv_3x3(j: [[f64; 3]; 3]) -> Result<(f64, [[f64; 3]; 3]), String> {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];
    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    if det.abs() <= 1e-36 || !det.is_finite() {
        return Err(format!("Degenerate element Jacobian det={det:.3e}"));
    }
    let inv_d = 1.0 / det;
    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);
    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    Ok((
        det,
        [
            [c00 * inv_d, c10 * inv_d, c20 * inv_d],
            [c01 * inv_d, c11 * inv_d, c21 * inv_d],
            [c02 * inv_d, c12 * inv_d, c22 * inv_d],
        ],
    ))
}

#[inline]
fn mat_t_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Accumulate real symmetric local `(K_e, M_e)` (unweighted by scalar `inv_mu`/`eps`) at one quad pt.
#[inline]
fn accum_piola_quad_pt(
    n_e: usize,
    j: [[f64; 3]; 3],
    wq: f64,
    n_ref: &[[f64; 3]],
    curl_ref: &[[f64; 3]],
    ke: &mut [f64],
    me: &mut [f64],
) -> Result<(), String> {
    let (det, j_inv) = det_and_inv_3x3(j)?;
    let abs_det = det.abs();
    let inv_det = 1.0 / det;
    let mut n_phys = [[0.0f64; 3]; 12];
    let mut c_phys = [[0.0f64; 3]; 12];
    for a in 0..n_e {
        // Covariant Piola: N = J^{-T} N_hat; Contravariant Piola: curl N = (1/det J) J curl_hat
        n_phys[a] = mat_t_vec(j_inv, n_ref[a]);
        let jc = mat_vec(j, curl_ref[a]);
        c_phys[a] = [jc[0] * inv_det, jc[1] * inv_det, jc[2] * inv_det];
    }
    let w_abs = wq * abs_det;
    for a in 0..n_e {
        for b in a..n_e {
            let kv = w_abs * dot3(c_phys[a], c_phys[b]);
            let mv = w_abs * dot3(n_phys[a], n_phys[b]);
            ke[a * n_e + b] += kv;
            me[a * n_e + b] += mv;
            if a != b {
                ke[b * n_e + a] += kv;
                me[b * n_e + a] += mv;
            }
        }
    }
    Ok(())
}

/// Local 6x6 `(K_e, M_e)` for a 4-node Tetrahedron (Whitney 1-forms, 8-pt positive Duffy GL).
pub fn local_tet_hcurl(coords: &[[f64; 3]; 4]) -> Result<([f64; 36], [f64; 36]), String> {
    let g_ref: [[f64; 3]; 4] = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let j = [
        [
            coords[1][0] - coords[0][0],
            coords[2][0] - coords[0][0],
            coords[3][0] - coords[0][0],
        ],
        [
            coords[1][1] - coords[0][1],
            coords[2][1] - coords[0][1],
            coords[3][1] - coords[0][1],
        ],
        [
            coords[1][2] - coords[0][2],
            coords[2][2] - coords[0][2],
            coords[3][2] - coords[0][2],
        ],
    ];
    let mut ke = [0.0f64; 36];
    let mut me = [0.0f64; 36];
    let mut n_ref = [[0.0f64; 3]; 6];
    let mut c_ref = [[0.0f64; 3]; 6];
    for (loc, &(a, b)) in TET_EDGES.iter().enumerate() {
        let cr = cross3(g_ref[a], g_ref[b]);
        c_ref[loc] = [2.0 * cr[0], 2.0 * cr[1], 2.0 * cr[2]];
    }
    // Duffy map from [0,1]^3 -> ref tet: xi = s, eta = (1-s)*t, zeta = (1-s)*(1-t)*u
    // Jacobian = (1-s)^2 * (1-t)
    for is in 0..2 {
        let s = GL2_X[is];
        let ws = GL2_W[is];
        for it in 0..2 {
            let t = GL2_X[it];
            let wt = GL2_W[it];
            for iu in 0..2 {
                let u = GL2_X[iu];
                let wu = GL2_W[iu];
                let xi = s;
                let eta = (1.0 - s) * t;
                let zeta = (1.0 - s) * (1.0 - t) * u;
                let wq = ws * wt * wu * (1.0 - s) * (1.0 - s) * (1.0 - t);
                let l = [1.0 - xi - eta - zeta, xi, eta, zeta];
                for (loc, &(a, b)) in TET_EDGES.iter().enumerate() {
                    n_ref[loc] = [
                        l[a] * g_ref[b][0] - l[b] * g_ref[a][0],
                        l[a] * g_ref[b][1] - l[b] * g_ref[a][1],
                        l[a] * g_ref[b][2] - l[b] * g_ref[a][2],
                    ];
                }
                accum_piola_quad_pt(6, j, wq, &n_ref, &c_ref, &mut ke, &mut me)?;
            }
        }
    }
    Ok((ke, me))
}

/// Local 12x12 `(K_e, M_e)` for an 8-node Hexahedron on `[0,1]^3` (8-pt Gauss-Legendre).
pub fn local_hex_hcurl(coords: &[[f64; 3]; 8]) -> Result<([f64; 144], [f64; 144]), String> {
    let mut ke = [0.0f64; 144];
    let mut me = [0.0f64; 144];
    // Vertex reference coords on [0,1]^3 matching HEX_EDGES
    const HX_V: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    for ix in 0..2 {
        let xi = GL2_X[ix];
        let wx = GL2_W[ix];
        for iy in 0..2 {
            let eta = GL2_X[iy];
            let wy = GL2_W[iy];
            for iz in 0..2 {
                let zeta = GL2_X[iz];
                let wz = GL2_W[iz];
                let wq = wx * wy * wz;

                // Trilinear Jacobian J = sum_v x_v (x) grad_hat(N_v)
                let mut j = [[0.0f64; 3]; 3];
                for v in 0..8 {
                    let sx = if HX_V[v][0] > 0.5 { 1.0 } else { -1.0 };
                    let sy = if HX_V[v][1] > 0.5 { 1.0 } else { -1.0 };
                    let sz = if HX_V[v][2] > 0.5 { 1.0 } else { -1.0 };
                    let fx = if HX_V[v][0] > 0.5 { xi } else { 1.0 - xi };
                    let fy = if HX_V[v][1] > 0.5 { eta } else { 1.0 - eta };
                    let fz = if HX_V[v][2] > 0.5 { zeta } else { 1.0 - zeta };
                    let g = [sx * fy * fz, fx * sy * fz, fx * fy * sz];
                    for r in 0..3 {
                        j[r][0] += coords[v][r] * g[0];
                        j[r][1] += coords[v][r] * g[1];
                        j[r][2] += coords[v][r] * g[2];
                    }
                }

                let omx = 1.0 - xi;
                let omy = 1.0 - eta;
                let omz = 1.0 - zeta;
                let n_ref: [[f64; 3]; 12] = [
                    // xi edges: (0,1), (3,2), (4,5), (7,6)
                    [omy * omz, 0.0, 0.0],
                    [eta * omz, 0.0, 0.0],
                    [omy * zeta, 0.0, 0.0],
                    [eta * zeta, 0.0, 0.0],
                    // eta edges: (0,3), (1,2), (4,7), (5,6)
                    [0.0, omx * omz, 0.0],
                    [0.0, xi * omz, 0.0],
                    [0.0, omx * zeta, 0.0],
                    [0.0, xi * zeta, 0.0],
                    // zeta edges: (0,4), (1,5), (2,6), (3,7)
                    [0.0, 0.0, omx * omy],
                    [0.0, 0.0, xi * omy],
                    [0.0, 0.0, xi * eta],
                    [0.0, 0.0, omx * eta],
                ];
                let c_ref: [[f64; 3]; 12] = [
                    // curl(f(eta,zeta), 0, 0) = (0, df/dzeta, -df/deta)
                    [0.0, -omy, omz],
                    [0.0, -eta, -omz],
                    [0.0, omy, zeta],
                    [0.0, eta, -zeta],
                    // curl(0, g(xi,zeta), 0) = (-dg/dzeta, 0, dg/dxi)
                    [omx, 0.0, -omz],
                    [xi, 0.0, omz],
                    [-omx, 0.0, -zeta],
                    [-xi, 0.0, zeta],
                    // curl(0, 0, h(xi,eta)) = (dh/deta, -dh/dxi, 0)
                    [-omx, omy, 0.0],
                    [-xi, -omy, 0.0],
                    [xi, -eta, 0.0],
                    [omx, eta, 0.0],
                ];
                accum_piola_quad_pt(12, j, wq, &n_ref, &c_ref, &mut ke, &mut me)?;
            }
        }
    }
    Ok((ke, me))
}

/// Local 9x9 `(K_e, M_e)` for a 6-node Triangular Prism (7-pt Dunavant x 2-pt GL = 14 pts).
pub fn local_prism_hcurl(coords: &[[f64; 3]; 6]) -> Result<([f64; 81], [f64; 81]), String> {
    const G_TRI: [[f64; 3]; 3] = [[-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    const TRI_E: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    let mut ke = [0.0f64; 81];
    let mut me = [0.0f64; 81];

    for it in 0..7 {
        let xi = DUN7_PTS[it][0];
        let eta = DUN7_PTS[it][1];
        let wt = DUN7_WTS[it];
        let l = [1.0 - xi - eta, xi, eta];
        for iz in 0..2 {
            let zeta = GL2_X[iz];
            let wz = GL2_W[iz];
            let wq = wt * wz;
            let omz = 1.0 - zeta;

            // Geometric Jacobian from N_{k} = l_k*(1-zeta), N_{3+k} = l_k*zeta
            let mut j = [[0.0f64; 3]; 3];
            for k in 0..3 {
                let g_bot = [G_TRI[k][0] * omz, G_TRI[k][1] * omz, -l[k]];
                let g_top = [G_TRI[k][0] * zeta, G_TRI[k][1] * zeta, l[k]];
                for r in 0..3 {
                    j[r][0] += coords[k][r] * g_bot[0] + coords[3 + k][r] * g_top[0];
                    j[r][1] += coords[k][r] * g_bot[1] + coords[3 + k][r] * g_top[1];
                    j[r][2] += coords[k][r] * g_bot[2] + coords[3 + k][r] * g_top[2];
                }
            }

            let mut n_ref = [[0.0f64; 3]; 9];
            let mut c_ref = [[0.0f64; 3]; 9];
            let ez = [0.0, 0.0, 1.0];
            let neg_ez = [0.0, 0.0, -1.0];
            for (loc, &(a, b)) in TRI_E.iter().enumerate() {
                let w_ab = [
                    l[a] * G_TRI[b][0] - l[b] * G_TRI[a][0],
                    l[a] * G_TRI[b][1] - l[b] * G_TRI[a][1],
                    0.0,
                ];
                let c_ab = cross3(G_TRI[a], G_TRI[b]);
                let cr_bot = cross3(neg_ez, w_ab);
                let cr_top = cross3(ez, w_ab);
                // Bottom tri edge (0..3)
                n_ref[loc] = [omz * w_ab[0], omz * w_ab[1], 0.0];
                c_ref[loc] = [
                    cr_bot[0] + 2.0 * omz * c_ab[0],
                    cr_bot[1] + 2.0 * omz * c_ab[1],
                    cr_bot[2] + 2.0 * omz * c_ab[2],
                ];
                // Top tri edge (3..6)
                n_ref[3 + loc] = [zeta * w_ab[0], zeta * w_ab[1], 0.0];
                c_ref[3 + loc] = [
                    cr_top[0] + 2.0 * zeta * c_ab[0],
                    cr_top[1] + 2.0 * zeta * c_ab[1],
                    cr_top[2] + 2.0 * zeta * c_ab[2],
                ];
            }
            for k in 0..3 {
                n_ref[6 + k] = [0.0, 0.0, l[k]];
                c_ref[6 + k] = cross3(G_TRI[k], ez);
            }
            accum_piola_quad_pt(9, j, wq, &n_ref, &c_ref, &mut ke, &mut me)?;
        }
    }
    Ok((ke, me))
}

/// Local 8x8 `(K_e, M_e)` for a 5-node conformal Pyramid (Gradinaru-Hiptmair / Zaglmayr, 27-pt Duffy GL).
pub fn local_pyramid_hcurl(coords: &[[f64; 3]; 5]) -> Result<([f64; 64], [f64; 64]), String> {
    let mut ke = [0.0f64; 64];
    let mut me = [0.0f64; 64];

    // Duffy cube (u, v, zeta) in [0,1]^3 -> ref pyramid xi = u*(1-zeta), eta = v*(1-zeta)
    // Duffy Jacobian = (1 - zeta)^2
    for iu in 0..3 {
        let u = GL3_X[iu];
        let wu = GL3_W[iu];
        for iv in 0..3 {
            let v = GL3_X[iv];
            let wv = GL3_W[iv];
            for iz in 0..3 {
                let zeta = GL3_X[iz];
                let wz = GL3_W[iz];
                let omz = 1.0 - zeta;
                let wq = wu * wv * wz * omz * omz;

                let omu = 1.0 - u;
                let omv = 1.0 - v;
                let phi = [
                    omu * omv * omz,
                    u * omv * omz,
                    u * v * omz,
                    omu * v * omz,
                    zeta,
                ];
                let uv = u * v;
                let g_phi: [[f64; 3]; 5] = [
                    [v - 1.0, u - 1.0, uv - 1.0],
                    [1.0 - v, -u, -uv],
                    [v, u, uv],
                    [-v, 1.0 - u, -uv],
                    [0.0, 0.0, 1.0],
                ];

                // Geometric Jacobian dx/d(xi,eta,zeta) = sum_{a=0..5} coords[a] (x) g_phi[a]
                let mut j = [[0.0f64; 3]; 3];
                for a in 0..5 {
                    for r in 0..3 {
                        j[r][0] += coords[a][r] * g_phi[a][0];
                        j[r][1] += coords[a][r] * g_phi[a][1];
                        j[r][2] += coords[a][r] * g_phi[a][2];
                    }
                }

                // 8 exact conformal H(curl) basis functions & exact curls (zero singularities!)
                let n_ref: [[f64; 3]; 8] = [
                    [omv * omz, 0.0, phi[1]], // edge 0: (0,1)
                    [v * omz, 0.0, phi[2]],   // edge 1: (3,2)
                    [0.0, omu * omz, phi[3]], // edge 2: (0,3)
                    [0.0, u * omz, phi[2]],   // edge 3: (1,2)
                    [
                        -zeta * g_phi[0][0],
                        -zeta * g_phi[0][1],
                        phi[0] - zeta * g_phi[0][2],
                    ], // edge 4: (0,4)
                    [
                        -zeta * g_phi[1][0],
                        -zeta * g_phi[1][1],
                        phi[1] - zeta * g_phi[1][2],
                    ], // edge 5: (1,4)
                    [
                        -zeta * g_phi[2][0],
                        -zeta * g_phi[2][1],
                        phi[2] - zeta * g_phi[2][2],
                    ], // edge 6: (2,4)
                    [
                        -zeta * g_phi[3][0],
                        -zeta * g_phi[3][1],
                        phi[3] - zeta * g_phi[3][2],
                    ], // edge 7: (3,4)
                ];
                let ez = [0.0, 0.0, 1.0];
                let c4 = cross3(g_phi[0], ez);
                let c5 = cross3(g_phi[1], ez);
                let c6 = cross3(g_phi[2], ez);
                let c7 = cross3(g_phi[3], ez);
                let c_ref: [[f64; 3]; 8] = [
                    [-u, v - 2.0, 1.0],
                    [u, -v, -1.0],
                    [2.0 - u, v, -1.0],
                    [u, -v, 1.0],
                    [2.0 * c4[0], 2.0 * c4[1], 2.0 * c4[2]],
                    [2.0 * c5[0], 2.0 * c5[1], 2.0 * c5[2]],
                    [2.0 * c6[0], 2.0 * c6[1], 2.0 * c6[2]],
                    [2.0 * c7[0], 2.0 * c7[1], 2.0 * c7[2]],
                ];
                accum_piola_quad_pt(8, j, wq, &n_ref, &c_ref, &mut ke, &mut me)?;
            }
        }
    }
    Ok((ke, me))
}

#[inline]
fn edge_key(a: i64, b: i64) -> (i64, i64) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Assemble local `(K_e, M_e)` for a single element of type `"tet"`, `"hex"`, `"prism"`, or `"pyramid"`.
#[pyfunction]
pub fn assemble_mixed_hcurl_local_rs<'py>(
    py: Python<'py>,
    elem_kind: &str,
    coords: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let c_a = coords.as_array();
    if c_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coords must have shape (N_nodes, 3)",
        ));
    }
    let (n_e, ke_v, me_v): (usize, Vec<f64>, Vec<f64>) = match elem_kind {
        "tet" => {
            if c_a.nrows() != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err("tet requires 4 nodes"));
            }
            let c: [[f64; 3]; 4] = std::array::from_fn(|i| [c_a[[i, 0]], c_a[[i, 1]], c_a[[i, 2]]]);
            let (k, m) = local_tet_hcurl(&c).map_err(pyo3::exceptions::PyValueError::new_err)?;
            (6, k.to_vec(), m.to_vec())
        }
        "hex" => {
            if c_a.nrows() != 8 {
                return Err(pyo3::exceptions::PyValueError::new_err("hex requires 8 nodes"));
            }
            let c: [[f64; 3]; 8] = std::array::from_fn(|i| [c_a[[i, 0]], c_a[[i, 1]], c_a[[i, 2]]]);
            let (k, m) = local_hex_hcurl(&c).map_err(pyo3::exceptions::PyValueError::new_err)?;
            (12, k.to_vec(), m.to_vec())
        }
        "prism" => {
            if c_a.nrows() != 6 {
                return Err(pyo3::exceptions::PyValueError::new_err("prism requires 6 nodes"));
            }
            let c: [[f64; 3]; 6] = std::array::from_fn(|i| [c_a[[i, 0]], c_a[[i, 1]], c_a[[i, 2]]]);
            let (k, m) = local_prism_hcurl(&c).map_err(pyo3::exceptions::PyValueError::new_err)?;
            (9, k.to_vec(), m.to_vec())
        }
        "pyramid" => {
            if c_a.nrows() != 5 {
                return Err(pyo3::exceptions::PyValueError::new_err("pyramid requires 5 nodes"));
            }
            let c: [[f64; 3]; 5] = std::array::from_fn(|i| [c_a[[i, 0]], c_a[[i, 1]], c_a[[i, 2]]]);
            let (k, m) = local_pyramid_hcurl(&c).map_err(pyo3::exceptions::PyValueError::new_err)?;
            (8, k.to_vec(), m.to_vec())
        }
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported elem_kind {elem_kind:?}; expected 'tet', 'hex', 'prism', or 'pyramid'"
            )));
        }
    };

    let out = PyDict::new(py);
    out.set_item("K_e", PyArray1::from_vec(py, ke_v).reshape([n_e, n_e])?)?;
    out.set_item("M_e", PyArray1::from_vec(py, me_v).reshape([n_e, n_e])?)?;
    Ok(out)
}

struct MixedElemTask {
    kind: u8, // 0=tet, 1=hex, 2=prism, 3=pyramid
    nodes: [i64; 8],
    eps_re: f64,
    eps_im: f64,
    imu_re: f64,
    imu_im: f64,
}

/// Assemble global complex-symmetric `(K, M)` CSR matrices for a conformal mixed-element mesh
/// containing any combination of Tets, Hexes, Prisms, and Pyramids (`rayon`-parallel).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    vertices,
    tets = None,
    hexes = None,
    prisms = None,
    pyramids = None,
    tet_eps_re = None,
    tet_eps_im = None,
    tet_imu_re = None,
    tet_imu_im = None,
    hex_eps_re = None,
    hex_eps_im = None,
    hex_imu_re = None,
    hex_imu_im = None,
    prism_eps_re = None,
    prism_eps_im = None,
    prism_imu_re = None,
    prism_imu_im = None,
    pyr_eps_re = None,
    pyr_eps_im = None,
    pyr_imu_re = None,
    pyr_imu_im = None,
))]
pub fn assemble_mixed_hcurl_csr_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: Option<PyReadonlyArray2<'py, i64>>,
    hexes: Option<PyReadonlyArray2<'py, i64>>,
    prisms: Option<PyReadonlyArray2<'py, i64>>,
    pyramids: Option<PyReadonlyArray2<'py, i64>>,
    tet_eps_re: Option<PyReadonlyArray1<'py, f64>>,
    tet_eps_im: Option<PyReadonlyArray1<'py, f64>>,
    tet_imu_re: Option<PyReadonlyArray1<'py, f64>>,
    tet_imu_im: Option<PyReadonlyArray1<'py, f64>>,
    hex_eps_re: Option<PyReadonlyArray1<'py, f64>>,
    hex_eps_im: Option<PyReadonlyArray1<'py, f64>>,
    hex_imu_re: Option<PyReadonlyArray1<'py, f64>>,
    hex_imu_im: Option<PyReadonlyArray1<'py, f64>>,
    prism_eps_re: Option<PyReadonlyArray1<'py, f64>>,
    prism_eps_im: Option<PyReadonlyArray1<'py, f64>>,
    prism_imu_re: Option<PyReadonlyArray1<'py, f64>>,
    prism_imu_im: Option<PyReadonlyArray1<'py, f64>>,
    pyr_eps_re: Option<PyReadonlyArray1<'py, f64>>,
    pyr_eps_im: Option<PyReadonlyArray1<'py, f64>>,
    pyr_imu_re: Option<PyReadonlyArray1<'py, f64>>,
    pyr_imu_im: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    if v_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices must have shape (Nv, 3)",
        ));
    }
    let verts: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();

    let mut tasks: Vec<MixedElemTask> = Vec::new();

    if let Some(arr) = tets {
        let a = arr.as_array();
        if a.ncols() != 4 {
            return Err(pyo3::exceptions::PyValueError::new_err("tets must be (N, 4)"));
        }
        let er = tet_eps_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ei = tet_eps_im.as_ref().map(|x| x.as_slice()).transpose()?;
        let ur = tet_imu_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ui = tet_imu_im.as_ref().map(|x| x.as_slice()).transpose()?;
        for e in 0..a.nrows() {
            tasks.push(MixedElemTask {
                kind: 0,
                nodes: [a[[e, 0]], a[[e, 1]], a[[e, 2]], a[[e, 3]], 0, 0, 0, 0],
                eps_re: er.map_or(1.0, |s| s[e]),
                eps_im: ei.map_or(0.0, |s| s[e]),
                imu_re: ur.map_or(1.0, |s| s[e]),
                imu_im: ui.map_or(0.0, |s| s[e]),
            });
        }
    }
    if let Some(arr) = hexes {
        let a = arr.as_array();
        if a.ncols() != 8 {
            return Err(pyo3::exceptions::PyValueError::new_err("hexes must be (N, 8)"));
        }
        let er = hex_eps_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ei = hex_eps_im.as_ref().map(|x| x.as_slice()).transpose()?;
        let ur = hex_imu_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ui = hex_imu_im.as_ref().map(|x| x.as_slice()).transpose()?;
        for e in 0..a.nrows() {
            tasks.push(MixedElemTask {
                kind: 1,
                nodes: [
                    a[[e, 0]],
                    a[[e, 1]],
                    a[[e, 2]],
                    a[[e, 3]],
                    a[[e, 4]],
                    a[[e, 5]],
                    a[[e, 6]],
                    a[[e, 7]],
                ],
                eps_re: er.map_or(1.0, |s| s[e]),
                eps_im: ei.map_or(0.0, |s| s[e]),
                imu_re: ur.map_or(1.0, |s| s[e]),
                imu_im: ui.map_or(0.0, |s| s[e]),
            });
        }
    }
    if let Some(arr) = prisms {
        let a = arr.as_array();
        if a.ncols() != 6 {
            return Err(pyo3::exceptions::PyValueError::new_err("prisms must be (N, 6)"));
        }
        let er = prism_eps_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ei = prism_eps_im.as_ref().map(|x| x.as_slice()).transpose()?;
        let ur = prism_imu_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ui = prism_imu_im.as_ref().map(|x| x.as_slice()).transpose()?;
        for e in 0..a.nrows() {
            tasks.push(MixedElemTask {
                kind: 2,
                nodes: [
                    a[[e, 0]],
                    a[[e, 1]],
                    a[[e, 2]],
                    a[[e, 3]],
                    a[[e, 4]],
                    a[[e, 5]],
                    0,
                    0,
                ],
                eps_re: er.map_or(1.0, |s| s[e]),
                eps_im: ei.map_or(0.0, |s| s[e]),
                imu_re: ur.map_or(1.0, |s| s[e]),
                imu_im: ui.map_or(0.0, |s| s[e]),
            });
        }
    }
    if let Some(arr) = pyramids {
        let a = arr.as_array();
        if a.ncols() != 5 {
            return Err(pyo3::exceptions::PyValueError::new_err("pyramids must be (N, 5)"));
        }
        let er = pyr_eps_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ei = pyr_eps_im.as_ref().map(|x| x.as_slice()).transpose()?;
        let ur = pyr_imu_re.as_ref().map(|x| x.as_slice()).transpose()?;
        let ui = pyr_imu_im.as_ref().map(|x| x.as_slice()).transpose()?;
        for e in 0..a.nrows() {
            tasks.push(MixedElemTask {
                kind: 3,
                nodes: [
                    a[[e, 0]],
                    a[[e, 1]],
                    a[[e, 2]],
                    a[[e, 3]],
                    a[[e, 4]],
                    0,
                    0,
                    0,
                ],
                eps_re: er.map_or(1.0, |s| s[e]),
                eps_im: ei.map_or(0.0, |s| s[e]),
                imu_re: ur.map_or(1.0, |s| s[e]),
                imu_im: ui.map_or(0.0, |s| s[e]),
            });
        }
    }

    let (edges_out, indptr, indices, k_re, k_im, m_re, m_im) = py
        .allow_threads(|| -> Result<_, String> {
            // 1. Collect deterministic globally sorted unique undirected edges
            let mut edge_map: HashMap<(i64, i64), usize> = HashMap::new();
            let mut edges_sorted: Vec<(i64, i64)> = Vec::new();
            for t in &tasks {
                let slice: &[(usize, usize)] = match t.kind {
                    0 => &TET_EDGES,
                    1 => &HEX_EDGES,
                    2 => &PRISM_EDGES,
                    _ => &PYR_EDGES,
                };
                for &(a, b) in slice {
                    let ek = edge_key(t.nodes[a], t.nodes[b]);
                    if let std::collections::hash_map::Entry::Vacant(ent) = edge_map.entry(ek) {
                        ent.insert(0);
                        edges_sorted.push(ek);
                    }
                }
            }
            edges_sorted.sort_unstable();
            for (idx, &ek) in edges_sorted.iter().enumerate() {
                edge_map.insert(ek, idx);
            }
            let n_dofs = edges_sorted.len();

            // 2. Compute per-element local (K_e, M_e) and oriented global DOFs in parallel (rayon)
            type LocalMatTuple = (usize, Vec<f64>, Vec<f64>, &'static [(usize, usize)]);
            type ElemContrib = (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64, f64);
            let contribs: Result<Vec<ElemContrib>, String> = tasks
                .par_iter()
                .map(|t| {
                    let (n_e, ke, me, slice): LocalMatTuple =
                        match t.kind {
                            0 => {
                                let c = std::array::from_fn(|i| verts[t.nodes[i] as usize]);
                                let (k, m) = local_tet_hcurl(&c)?;
                                (6, k.to_vec(), m.to_vec(), &TET_EDGES)
                            }
                            1 => {
                                let c = std::array::from_fn(|i| verts[t.nodes[i] as usize]);
                                let (k, m) = local_hex_hcurl(&c)?;
                                (12, k.to_vec(), m.to_vec(), &HEX_EDGES)
                            }
                            2 => {
                                let c = std::array::from_fn(|i| verts[t.nodes[i] as usize]);
                                let (k, m) = local_prism_hcurl(&c)?;
                                (9, k.to_vec(), m.to_vec(), &PRISM_EDGES)
                            }
                            _ => {
                                let c = std::array::from_fn(|i| verts[t.nodes[i] as usize]);
                                let (k, m) = local_pyramid_hcurl(&c)?;
                                (8, k.to_vec(), m.to_vec(), &PYR_EDGES)
                            }
                        };
                    let mut dofs = Vec::with_capacity(n_e);
                    let mut signs = Vec::with_capacity(n_e);
                    for &(a, b) in slice {
                        let u = t.nodes[a];
                        let v = t.nodes[b];
                        dofs.push(edge_map[&edge_key(u, v)]);
                        signs.push(if u < v { 1.0 } else { -1.0 });
                    }
                    Ok((
                        dofs, signs, ke, me, t.eps_re, t.eps_im, t.imu_re, t.imu_im,
                    ))
                })
                .collect();
            let contribs = contribs?;

            // 3. Deterministic atomic-free row assembly into split-SoA CSR (strictly complex-symmetric)
            let mut rows: Vec<BTreeMap<usize, (f64, f64, f64, f64)>> = vec![BTreeMap::new(); n_dofs];
            for (dofs, signs, ke, me, er, ei, ur, ui) in &contribs {
                let n_e = dofs.len();
                for a in 0..n_e {
                    let ra = dofs[a];
                    let sa = signs[a];
                    let row_map = &mut rows[ra];
                    for b in 0..n_e {
                        let cb = dofs[b];
                        let s_ab = sa * signs[b];
                        let kv = s_ab * ke[a * n_e + b];
                        let mv = s_ab * me[a * n_e + b];
                        let entry = row_map.entry(cb).or_insert((0.0, 0.0, 0.0, 0.0));
                        entry.0 += kv * ur;
                        entry.1 += kv * ui;
                        entry.2 += mv * er;
                        entry.3 += mv * ei;
                    }
                }
            }

            let mut indptr: Vec<i64> = Vec::with_capacity(n_dofs + 1);
            indptr.push(0);
            let mut nnz_tot = 0usize;
            for r in &rows {
                nnz_tot += r.len();
                indptr.push(nnz_tot as i64);
            }
            let mut indices: Vec<i64> = Vec::with_capacity(nnz_tot);
            let mut k_re: Vec<f64> = Vec::with_capacity(nnz_tot);
            let mut k_im: Vec<f64> = Vec::with_capacity(nnz_tot);
            let mut m_re: Vec<f64> = Vec::with_capacity(nnz_tot);
            let mut m_im: Vec<f64> = Vec::with_capacity(nnz_tot);
            for r in rows {
                for (col, (kr, ki, mr, mi)) in r {
                    indices.push(col as i64);
                    k_re.push(kr);
                    k_im.push(ki);
                    m_re.push(mr);
                    m_im.push(mi);
                }
            }
            Ok((edges_sorted, indptr, indices, k_re, k_im, m_re, m_im))
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_edges = edges_out.len();
    let e_flat: Vec<i64> = edges_out.into_iter().flat_map(|(u, v)| [u, v]).collect();

    let out = PyDict::new(py);
    out.set_item("n_dofs", n_edges)?;
    out.set_item("edges", PyArray1::from_vec(py, e_flat).reshape([n_edges, 2])?)?;
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("K_re", PyArray1::from_vec(py, k_re))?;
    out.set_item("K_im", PyArray1::from_vec(py, k_im))?;
    out.set_item("M_re", PyArray1::from_vec(py, m_re))?;
    out.set_item("M_im", PyArray1::from_vec(py, m_im))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_four_hcurl_elements_exact_symmetry_and_zero_curl_gradients() {
        // 1. Unit Tet
        let tet_c = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let (kt, mt) = local_tet_hcurl(&tet_c).unwrap();
        // Constant gradient grad(phi_3) -> sum of edges (0,3),(1,3),(2,3) has zero K-energy
        let g_t = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
        let mut kt_g = 0.0;
        let mut mt_g = 0.0;
        for a in 0..6 {
            for b in 0..6 {
                assert!((kt[a * 6 + b] - kt[b * 6 + a]).abs() < 1e-15);
                assert!((mt[a * 6 + b] - mt[b * 6 + a]).abs() < 1e-15);
                kt_g += g_t[a] * kt[a * 6 + b] * g_t[b];
                mt_g += g_t[a] * mt[a * 6 + b] * g_t[b];
            }
        }
        assert!(kt_g.abs() < 1e-14, "tet grad curl energy={kt_g}");
        assert!((mt_g - 1.0 / 6.0).abs() < 1e-14, "tet ||grad z||^2={mt_g}");

        // 2. Unit Hex
        let hex_c = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let (kh, mh) = local_hex_hcurl(&hex_c).unwrap();
        // grad(z) = sum of 4 vertical edges (8,9,10,11) -> K*g = 0, g^T M g = Vol = 1.0
        let g_h = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut kh_g = 0.0;
        let mut mh_g = 0.0;
        for a in 0..12 {
            for b in 0..12 {
                assert!((kh[a * 12 + b] - kh[b * 12 + a]).abs() < 1e-15);
                kh_g += g_h[a] * kh[a * 12 + b] * g_h[b];
                mh_g += g_h[a] * mh[a * 12 + b] * g_h[b];
            }
        }
        assert!(kh_g.abs() < 1e-14, "hex grad curl energy={kh_g}");
        assert!((mh_g - 1.0).abs() < 1e-14, "hex ||grad z||^2={mh_g}");

        // 3. Unit Prism
        let pri_c = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let (kp, mp) = local_prism_hcurl(&pri_c).unwrap();
        let g_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut kp_g = 0.0;
        let mut mp_g = 0.0;
        for a in 0..9 {
            for b in 0..9 {
                kp_g += g_p[a] * kp[a * 9 + b] * g_p[b];
                mp_g += g_p[a] * mp[a * 9 + b] * g_p[b];
            }
        }
        assert!(kp_g.abs() < 1e-14, "prism grad curl energy={kp_g}");
        assert!((mp_g - 0.5).abs() < 1e-14, "prism ||grad z||^2={mp_g}");

        // 4. Unit Pyramid (verify BOTH grad(z) AND non-trivial rational grad(Phi_2)!)
        let pyr_c = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ];
        let (ky, my) = local_pyramid_hcurl(&pyr_c).unwrap();
        // grad(Phi_4) = N_(0,4) + N_(1,4) + N_(2,4) + N_(3,4) -> ||grad z||^2 = Vol(pyr) = 1/3
        let g_y4 = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        // grad(Phi_2) = N_(3,2) + N_(1,2) - N_(2,4) -> exact zero curl!
        let g_y2 = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0];
        let mut ky_g4 = 0.0;
        let mut my_g4 = 0.0;
        let mut ky_g2 = 0.0;
        for a in 0..8 {
            for b in 0..8 {
                assert!((ky[a * 8 + b] - ky[b * 8 + a]).abs() < 1e-15);
                ky_g4 += g_y4[a] * ky[a * 8 + b] * g_y4[b];
                my_g4 += g_y4[a] * my[a * 8 + b] * g_y4[b];
                ky_g2 += g_y2[a] * ky[a * 8 + b] * g_y2[b];
            }
        }
        assert!(ky_g4.abs() < 1e-14, "pyramid grad(Phi_4) curl energy={ky_g4}");
        assert!((my_g4 - 1.0 / 3.0).abs() < 1e-14, "pyramid ||grad z||^2={my_g4}");
        assert!(ky_g2.abs() < 1e-14, "pyramid grad(Phi_2) curl energy={ky_g2}");
    }
}
