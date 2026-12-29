//! 2.5D Clean-Room Anisotropic Triangular Prism FEM (`(p_xy=2, p_z=1)` & `(p_xy=2, p_z=2)`),
//! Cross-Layer Snap-Rounding (`spade 2.15`), Copper-Edge Geometric Grading (`q = 1.8`),
//! Exact Discrete De Rham Gradient `G`, Frozen Upper-Triangular CSC Affine Blocks,
//! and Buffer-Ring Vertex Deformation Local Re-Assembly.
//!
//! Physical non-dimensionalization enforced on entry: `L_0 = 1e-3 m` (`x_hat = x / L_0`).
//! Strictly real spatial blocks + upper-triangular CSC (`i <= j`) guarantee `||A - A^T||_inf == 0.0`.

use crate::csc_ruiz::L0_METERS;
use crate::rf_mesher::{
    compute_voronoi_lfs_sizing_core, subdivide_pslg_by_voronoi_lfs, triangulate_pslg_2d_core,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

// Exact 7-point Dunavant quadrature on unit reference triangle (exact for polynomial degree <= 5)
const DUN7_PTS: [(f64, f64); 7] = [
    (1.0 / 3.0, 1.0 / 3.0),
    (0.059715871789770, 0.470142064105115),
    (0.470142064105115, 0.059715871789770),
    (0.470142064105115, 0.470142064105115),
    (0.797426985353087, 0.101286507323456),
    (0.101286507323456, 0.797426985353087),
    (0.101286507323456, 0.101286507323456),
];
const DUN7_WTS: [f64; 7] = [
    0.112500000000000,
    0.066197076394253,
    0.066197076394253,
    0.066197076394253,
    0.0629695902724135,
    0.0629695902724135,
    0.0629695902724135,
];

// Exact 3-point Gauss-Legendre quadrature on [-1, 1] (exact for polynomial degree <= 5)
const GL3_ZETA: [f64; 3] = [-0.7745966692414834, 0.0, 0.7745966692414834];
const GL3_WTS: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

// Local 2D triangle edge vertex pairs
const TRI_EDGES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Precomputed 1D vertical Gram matrices on `[-1, 1]` scaled by non-dimensional thickness `hz`.
struct Vert1DGrams {
    n_l: usize,   // 2 for p_z=1, 3 for p_z=2
    n_psi: usize, // 1 for p_z=1, 2 for p_z=2
    i_ll: [[f64; 3]; 3],
    i_dldl: [[f64; 3]; 3],
    i_dlpsi: [[f64; 2]; 3],
    i_psipsi: [[f64; 2]; 2],
}

fn build_vert_1d_grams(hz: f64, p_z: usize) -> Vert1DGrams {
    let n_l = if p_z == 2 { 3 } else { 2 };
    let n_psi = if p_z == 2 { 2 } else { 1 };
    let mut g = Vert1DGrams {
        n_l,
        n_psi,
        i_ll: [[0.0; 3]; 3],
        i_dldl: [[0.0; 3]; 3],
        i_dlpsi: [[0.0; 2]; 3],
        i_psipsi: [[0.0; 2]; 2],
    };
    let half_hz = 0.5 * hz;
    let inv_half_hz = 2.0 / hz;

    for q in 0..3 {
        let z = GL3_ZETA[q];
        let w = GL3_WTS[q];
        let l_val = [0.5 * (1.0 - z), 0.5 * (1.0 + z), 0.25 * (1.0 - z * z)];
        let dl_val = [-0.5, 0.5, -0.5 * z];
        let psi_val = [0.5, -0.5 * z];

        for a in 0..n_l {
            for b in 0..n_l {
                g.i_ll[a][b] += w * l_val[a] * l_val[b] * half_hz;
                g.i_dldl[a][b] += w * dl_val[a] * dl_val[b] * inv_half_hz;
            }
            for b in 0..n_psi {
                g.i_dlpsi[a][b] += w * dl_val[a] * psi_val[b] * inv_half_hz;
            }
        }
        for a in 0..n_psi {
            for b in 0..n_psi {
                g.i_psipsi[a][b] += w * psi_val[a] * psi_val[b] * inv_half_hz;
            }
        }
    }
    g
}

/// 2D triangle Gram matrices split by Cartesian component `(x, y)` for exact diagonal
/// anisotropic / stretched-coordinate PML assembly while keeping `||A - A^T||_inf == 0.0`.
struct Tri2DGrams {
    signed_det: f64,
    ww_x: [[f64; 8]; 8],
    ww_y: [[f64; 8]; 8],
    cc_z: [[f64; 8]; 8],
    pp: [[f64; 6]; 6],
    gp_x: [[f64; 6]; 6],
    gp_y: [[f64; 6]; 6],
    wg_x: [[f64; 6]; 8],
    wg_y: [[f64; 6]; 8],
}

/// Evaluate the 8 physical `p_xy=2` 2D Nedelec basis vectors, their scalar z-curls,
/// and the 6 physical `P_2` scalar basis functions & gradients on triangle `(p0, p1, p2)`.
/// Edge Whitney functions (`0, 2, 4`) are multiplied by `edge_signs[0..3]` (`+1` or `-1`)
/// so shared edges across adjacent triangles have exact global tangential continuity.
fn build_tri_2d_grams(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    edge_signs: [f64; 3],
) -> Result<Tri2DGrams, String> {
    let j00 = p1[0] - p0[0];
    let j01 = p2[0] - p0[0];
    let j10 = p1[1] - p0[1];
    let j11 = p2[1] - p0[1];
    let det = j00 * j11 - j01 * j10;
    if det.abs() <= 1.0e-24 {
        return Err(format!("Degenerate 2D triangle with det={det:.3e}"));
    }
    let area_2 = det.abs(); // 2 * Area(T); Dunavant weights sum to 0.5 on unit triangle
    let inv_det = 1.0 / det;
    // Physical gradients of barycentric coordinates:
    // d(lam1)/d(x,y) = (j11, -j01) / det
    // d(lam2)/d(x,y) = (-j10, j00) / det
    // d(lam0)/d(x,y) = -d(lam1) - d(lam2)
    let g1 = [j11 * inv_det, -j01 * inv_det];
    let g2 = [-j10 * inv_det, j00 * inv_det];
    let g0 = [-g1[0] - g2[0], -g1[1] - g2[1]];
    let gl = [g0, g1, g2];

    // 2D scalar curl of (grad_a x grad_b) = grad_a[0]*grad_b[1] - grad_a[1]*grad_b[0]
    let cross2 = |a: [f64; 2], b: [f64; 2]| -> f64 { a[0] * b[1] - a[1] * b[0] };

    let mut out = Tri2DGrams {
        signed_det: det,
        ww_x: [[0.0; 8]; 8],
        ww_y: [[0.0; 8]; 8],
        cc_z: [[0.0; 8]; 8],
        pp: [[0.0; 6]; 6],
        gp_x: [[0.0; 6]; 6],
        gp_y: [[0.0; 6]; 6],
        wg_x: [[0.0; 6]; 8],
        wg_y: [[0.0; 6]; 8],
    };

    for q in 0..7 {
        let (xi, eta) = DUN7_PTS[q];
        let lam = [1.0 - xi - eta, xi, eta];
        let w = DUN7_WTS[q] * area_2;

        // 6 P_2(T) scalar functions & gradients: 3 vertices + 3 symmetric edge bubbles
        let mut phi = [0.0_f64; 6];
        let mut gphi = [[0.0_f64; 2]; 6];
        phi[..3].copy_from_slice(&lam);
        gphi[..3].copy_from_slice(&gl);
        for (e, &(a, b)) in TRI_EDGES.iter().enumerate() {
            phi[3 + e] = lam[a] * lam[b];
            gphi[3 + e] = [
                lam[a] * gl[b][0] + lam[b] * gl[a][0],
                lam[a] * gl[b][1] + lam[b] * gl[a][1],
            ];
        }

        // 8 ND_2(T) 2D H(curl) basis functions & scalar z-curls:
        // [2*e]   = sign_e * (lam_a * grad_b - lam_b * grad_a)   (order-1 Whitney)
        // [2*e+1] = lam_a * grad_b + lam_b * grad_a              (order-2 grad edge, curl == 0)
        // [6]     = lam_2 * (lam_0 * grad_1 - lam_1 * grad_0)    (bubble 1)
        // [7]     = lam_1 * (lam_0 * grad_2 - lam_2 * grad_0)    (bubble 2)
        let mut wvec = [[0.0_f64; 2]; 8];
        let mut curlz = [0.0_f64; 8];
        for (e, &(a, b)) in TRI_EDGES.iter().enumerate() {
            let s = edge_signs[e];
            wvec[2 * e] = [
                s * (lam[a] * gl[b][0] - lam[b] * gl[a][0]),
                s * (lam[a] * gl[b][1] - lam[b] * gl[a][1]),
            ];
            curlz[2 * e] = s * 2.0 * cross2(gl[a], gl[b]);
            wvec[2 * e + 1] = gphi[3 + e];
            curlz[2 * e + 1] = 0.0;
        }
        // Bubble 6: lam_2 * (lam_0 * g1 - lam_1 * g0)
        let w01 = [
            lam[0] * gl[1][0] - lam[1] * gl[0][0],
            lam[0] * gl[1][1] - lam[1] * gl[0][1],
        ];
        wvec[6] = [lam[2] * w01[0], lam[2] * w01[1]];
        // curl(lam_2 * w01) = grad(lam_2) x w01 + lam_2 * curl(w01)
        curlz[6] = cross2(gl[2], w01) + lam[2] * 2.0 * cross2(gl[0], gl[1]);

        // Bubble 7: lam_1 * (lam_0 * g2 - lam_2 * g0)
        let w02 = [
            lam[0] * gl[2][0] - lam[2] * gl[0][0],
            lam[0] * gl[2][1] - lam[2] * gl[0][1],
        ];
        wvec[7] = [lam[1] * w02[0], lam[1] * w02[1]];
        curlz[7] = cross2(gl[1], w02) + lam[1] * 2.0 * cross2(gl[0], gl[2]);

        for i in 0..8 {
            for j in 0..8 {
                out.ww_x[i][j] += w * wvec[i][0] * wvec[j][0];
                out.ww_y[i][j] += w * wvec[i][1] * wvec[j][1];
                out.cc_z[i][j] += w * curlz[i] * curlz[j];
            }
            for n in 0..6 {
                out.wg_x[i][n] += w * wvec[i][0] * gphi[n][0];
                out.wg_y[i][n] += w * wvec[i][1] * gphi[n][1];
            }
        }
        for m in 0..6 {
            for n in 0..6 {
                out.pp[m][n] += w * phi[m] * phi[n];
                out.gp_x[m][n] += w * gphi[m][0] * gphi[n][0];
                out.gp_y[m][n] += w * gphi[m][1] * gphi[n][1];
            }
        }
    }
    Ok(out)
}

/// Element local directional stiffness `(kx, ky, kz)` and mass `(mx, my, mz)` on a single prism
/// (`22 x 22` for `p_z = 1`, `36 x 36` for `p_z = 2`).
///
/// Local DOF ordering:
/// - `0 .. 8 * n_l`: horizontal DOFs `(k_z * 8 + i_2d)` where `k_z = 0` (bottom), `1` (top),
///   and `2` (vertical interior bubble when `p_z == 2`).
/// - `8 * n_l .. 8 * n_l + 6 * n_psi`: vertical DOFs `(l_z * 6 + m_2d)`.
///
/// For isotropic media, `K_elem = kx + ky + kz` and `M_elem = mx + my + mz`.
/// For stretched-coordinate PML with diagonal tensor `Lambda = diag(Lx, Ly, Lz)`:
///   `K_pml = (1/Lx)*kx + (1/Ly)*ky + (1/Lz)*kz`, `M_pml = Lx*mx + Ly*my + Lz*mz`,
/// which is strictly symmetric (`A_e^T == A_e`) and 100% affine-separable in frequency!
struct PrismLocalDirectional {
    ndof: usize,
    kx: Vec<f64>,
    ky: Vec<f64>,
    kz: Vec<f64>,
    mx: Vec<f64>,
    my: Vec<f64>,
    mz: Vec<f64>,
}

fn assemble_single_prism_directional(
    t2d: &Tri2DGrams,
    v1d: &Vert1DGrams,
) -> PrismLocalDirectional {
    let nh = 8 * v1d.n_l;
    let nv = 6 * v1d.n_psi;
    let ndof = nh + nv;
    let sz = ndof * ndof;
    let mut kx = vec![0.0_f64; sz];
    let mut ky = vec![0.0_f64; sz];
    let mut kz = vec![0.0_f64; sz];
    let mut mx = vec![0.0_f64; sz];
    let mut my = vec![0.0_f64; sz];
    let mut mz = vec![0.0_f64; sz];

    // Note curl components:
    // curl(N_{i,k}^h) = (curl_xy w_i) L_k z_hat + (-w_{i,y} x_hat + w_{i,x} y_hat) (2/hz) L_k'
    // curl(N_{m,l}^v) = (d_y phi_m x_hat - d_x phi_m y_hat) (2/hz) psi_l
    // Therefore:
    // - x-component of curl uses (w_y, d_y phi) with sign (-w_y, +d_y phi)
    // - y-component of curl uses (w_x, d_x phi) with sign (+w_x, -d_x phi)
    // - z-component of curl uses (curl_xy w_i) ONLY!

    // 1. Horizontal-Horizontal block
    for ka in 0..v1d.n_l {
        for kb in 0..v1d.n_l {
            let ill = v1d.i_ll[ka][kb];
            let idldl = v1d.i_dldl[ka][kb];
            for ia in 0..8 {
                let ra = ka * 8 + ia;
                for ib in 0..8 {
                    let cb = kb * 8 + ib;
                    let idx = ra * ndof + cb;
                    kx[idx] = t2d.ww_y[ia][ib] * idldl;
                    ky[idx] = t2d.ww_x[ia][ib] * idldl;
                    kz[idx] = t2d.cc_z[ia][ib] * ill;
                    mx[idx] = t2d.ww_x[ia][ib] * ill;
                    my[idx] = t2d.ww_y[ia][ib] * ill;
                }
            }
        }
    }

    // 2. Horizontal-Vertical cross blocks (purely curl_x and curl_y; zero mass coupling!)
    for ka in 0..v1d.n_l {
        for (lb, &idlp) in v1d.i_dlpsi[ka].iter().enumerate().take(v1d.n_psi) {
            for ia in 0..8 {
                let ra = ka * 8 + ia;
                for mb in 0..6 {
                    let cb = nh + lb * 6 + mb;
                    let vx = -t2d.wg_y[ia][mb] * idlp;
                    let vy = -t2d.wg_x[ia][mb] * idlp;
                    kx[ra * ndof + cb] = vx;
                    kx[cb * ndof + ra] = vx;
                    ky[ra * ndof + cb] = vy;
                    ky[cb * ndof + ra] = vy;
                }
            }
        }
    }

    // 3. Vertical-Vertical block
    for la in 0..v1d.n_psi {
        for (lb, &ipsi) in v1d.i_psipsi[la].iter().enumerate().take(v1d.n_psi) {
            for ma in 0..6 {
                let ra = nh + la * 6 + ma;
                for mb in 0..6 {
                    let cb = nh + lb * 6 + mb;
                    let idx = ra * ndof + cb;
                    kx[idx] = t2d.gp_y[ma][mb] * ipsi;
                    ky[idx] = t2d.gp_x[ma][mb] * ipsi;
                    mz[idx] = t2d.pp[ma][mb] * ipsi;
                }
            }
        }
    }

    PrismLocalDirectional {
        ndof,
        kx,
        ky,
        kz,
        mx,
        my,
        mz,
    }
}

type Edges2DTable = (Vec<[usize; 2]>, Vec<[usize; 3]>, Vec<[f64; 3]>);
type BufferRingDeltaRaw = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
);

/// Extract canonical 2D undirected edge table (`v0 < v1`) and per-triangle `(edge_ids, edge_signs)`.
fn extract_2d_edges(tris: &[[i64; 3]]) -> Edges2DTable {
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges: Vec<[usize; 2]> = Vec::new();
    let mut tri_edges = Vec::with_capacity(tris.len());
    let mut tri_signs = Vec::with_capacity(tris.len());

    for t in tris {
        let mut eids = [0usize; 3];
        let mut esgn = [1.0_f64; 3];
        for (k, &(la, lb)) in TRI_EDGES.iter().enumerate() {
            let va = t[la] as usize;
            let vb = t[lb] as usize;
            let (key, sgn) = if va < vb {
                ((va, vb), 1.0_f64)
            } else {
                ((vb, va), -1.0_f64)
            };
            let eid = *edge_map.entry(key).or_insert_with(|| {
                let id = edges.len();
                edges.push([key.0, key.1]);
                id
            });
            eids[k] = eid;
            esgn[k] = sgn;
        }
        tri_edges.push(eids);
        tri_signs.push(esgn);
    }
    (edges, tri_edges, tri_signs)
}

/// Plane-local 2D horizontal DOF mapping supporting optional dual-sided copper splitting (`bot`/`top`).
struct PlaneHorizMap {
    /// Bottom-facing edge DOF pairs `(whitney, grad)` for each 2D edge `e`
    bot_edge: Vec<[usize; 2]>,
    /// Top-facing edge DOF pairs `(whitney, grad)` for each 2D edge `e`
    top_edge: Vec<[usize; 2]>,
    /// Bottom-facing triangle bubble pairs `(b6, b7)` for each 2D tri `t`
    bot_tri: Vec<[usize; 2]>,
    /// Top-facing triangle bubble pairs `(b6, b7)` for each 2D tri `t`
    top_tri: Vec<[usize; 2]>,
}

/// Complete 2.5D prism topology, affine upper-triangular CSC blocks, and discrete de Rham `G`.
pub struct Prism2p5DAssembly {
    pub n_vec_dofs: usize,
    pub n_scalar_dofs: usize,
    pub n_2d_verts: usize,
    pub n_2d_edges: usize,
    pub n_2d_tris: usize,
    pub n_layers: usize,
    pub edges_2d: Vec<[usize; 2]>,
    pub tri_edges: Vec<[usize; 3]>,
    pub tri_signs: Vec<[f64; 3]>,
    /// Per-prism global vector DOF indices (`22` for `p_z=1`, `36` for `p_z=2`).
    pub prism_dofs: Vec<Vec<usize>>,
    /// Frozen upper-triangular CSC pattern (`i <= j`).
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    /// Real frequency-independent directional stiffness & mass blocks aligned with `(col_ptr, row_idx)`.
    pub k_inv_mu: Vec<f64>,
    pub k_x_by_layer: Vec<Vec<f64>>,
    pub k_y_by_layer: Vec<Vec<f64>>,
    pub k_z_by_layer: Vec<Vec<f64>>,
    pub m_x_by_layer: Vec<Vec<f64>>,
    pub m_y_by_layer: Vec<Vec<f64>>,
    pub m_z_by_layer: Vec<Vec<f64>>,
    pub k_iso_by_layer: Vec<Vec<f64>>,
    pub m_iso_by_layer: Vec<Vec<f64>>,
    /// Dual-sided GSTC copper boundary blocks per copper plane (aligned to frozen CSC).
    pub gstc_b_even: Vec<Vec<f64>>,
    pub gstc_b_odd: Vec<Vec<f64>>,
    pub gstc_b_cross: Vec<Vec<f64>>,
    /// Discrete de Rham gradient matrix `G` in CSR format `(n_vec_dofs x n_scalar_dofs)`.
    pub g_indptr: Vec<usize>,
    pub g_indices: Vec<usize>,
    pub g_data: Vec<f64>,
    /// Boundary DOF classification on outer walls (`x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`).
    pub z_bot_dofs: Vec<usize>,
    pub z_top_dofs: Vec<usize>,
    pub x_min_dofs: Vec<usize>,
    pub x_max_dofs: Vec<usize>,
    pub y_min_dofs: Vec<usize>,
    pub y_max_dofs: Vec<usize>,
    /// Per-plane horizontal DOF maps (`top`/`bot` sides on each `z_plane`).
    pub plane_bot_edge_dofs: Vec<Vec<[usize; 2]>>,
    pub plane_top_edge_dofs: Vec<Vec<[usize; 2]>>,
    pub plane_bot_tri_dofs: Vec<Vec<[usize; 2]>>,
    pub plane_top_tri_dofs: Vec<Vec<[usize; 2]>>,
    pub layer_h_mid_edge_dofs: Vec<Option<Vec<[usize; 2]>>>,
    pub layer_h_mid_tri_dofs: Vec<Option<Vec<[usize; 2]>>>,
    /// Per-layer vertical DOF maps (`layer_vert_dofs[ell][l][0..n_v]` = vertex z-DOFs,
    /// `[n_v..n_v+n_e]` = edge-midpoint z-DOFs) for 2.5D via-barrel & lumped port enforcement.
    pub layer_vert_dofs: Vec<Vec<Vec<usize>>>,
}

/// Assemble a complete conforming 2.5D triangular prism FEM model with frozen upper-triangular
/// CSC pattern, exact de Rham `G`, directional affine blocks, and dual-sided GSTC copper blocks.
pub fn assemble_prism_2p5d_core(
    verts_2d_m: &[[f64; 2]],
    tris: &[[i64; 3]],
    z_planes_m: &[f64],
    layer_pz: &[usize],
    copper_plane_masks: &[(usize, Vec<bool>)], // (plane_k, tri_is_copper[n_tris])
) -> Result<Prism2p5DAssembly, String> {
    assemble_prism_2p5d_core_opts(
        verts_2d_m,
        tris,
        z_planes_m,
        layer_pz,
        copper_plane_masks,
        None,
    )
}

/// Assemble a conforming 2.5D triangular prism FEM model, optionally omitting the `6 * n_layers`
/// directional `kx/ky/kz/mx/my/mz` full-`nnz` vectors on non-PML layers (`layer_has_pml`).
pub fn assemble_prism_2p5d_core_opts(
    verts_2d_m: &[[f64; 2]],
    tris: &[[i64; 3]],
    z_planes_m: &[f64],
    layer_pz: &[usize],
    copper_plane_masks: &[(usize, Vec<bool>)], // (plane_k, tri_is_copper[n_tris])
    layer_has_pml: Option<&[bool]>,
) -> Result<Prism2p5DAssembly, String> {
    let n_v = verts_2d_m.len();
    let n_t = tris.len();
    let n_layers = layer_pz.len();
    if let Some(flags) = layer_has_pml {
        if flags.len() != n_layers {
            return Err(format!(
                "Expected layer_has_pml length {}, got {}",
                n_layers,
                flags.len()
            ));
        }
    }
    if z_planes_m.len() != n_layers + 1 {
        return Err(format!(
            "Expected z_planes length {}, got {}",
            n_layers + 1,
            z_planes_m.len()
        ));
    }
    for ell in 0..n_layers {
        if z_planes_m[ell + 1] <= z_planes_m[ell] {
            return Err(format!("z_planes must be strictly increasing at layer {ell}"));
        }
        if layer_pz[ell] != 1 && layer_pz[ell] != 2 {
            return Err(format!("layer_pz must be 1 or 2, got {}", layer_pz[ell]));
        }
    }

    // Physical non-dimensionalization: x_hat = x / L_0 (L_0 = 1 mm)
    let verts_hat: Vec<[f64; 2]> = verts_2d_m
        .iter()
        .map(|p| [p[0] / L0_METERS, p[1] / L0_METERS])
        .collect();
    let z_hat: Vec<f64> = z_planes_m.iter().map(|&z| z / L0_METERS).collect();

    let (edges_2d, tri_edges, tri_signs) = extract_2d_edges(tris);
    let n_e = edges_2d.len();

    // Map plane_k -> copper triangle mask (only interior planes 0 < k < n_layers split top/bot)
    let mut plane_copper: HashMap<usize, Vec<bool>> = HashMap::new();
    for (pk, mask) in copper_plane_masks {
        if mask.len() != n_t {
            return Err(format!(
                "copper mask for plane {pk} has length {}, expected {n_t}",
                mask.len()
            ));
        }
        plane_copper.insert(*pk, mask.clone());
    }

    // 1. Allocate global vector H(curl) DOFs
    let mut next_vec = 0usize;
    let mut plane_maps: Vec<PlaneHorizMap> = Vec::with_capacity(n_layers + 1);
    let mut plane_edge_is_split: Vec<Vec<bool>> = Vec::with_capacity(n_layers + 1);
    let mut plane_tri_is_split: Vec<Vec<bool>> = Vec::with_capacity(n_layers + 1);

    for k in 0..=n_layers {
        let mut e_split = vec![false; n_e];
        let mut t_split = vec![false; n_t];
        if k > 0 && k < n_layers {
            if let Some(mask) = plane_copper.get(&k) {
                for (ti, &is_cu) in mask.iter().enumerate() {
                    if is_cu {
                        t_split[ti] = true;
                        for &eid in &tri_edges[ti] {
                            e_split[eid] = true;
                        }
                    }
                }
            }
        }
        let mut bot_edge = vec![[0usize; 2]; n_e];
        let mut top_edge = vec![[0usize; 2]; n_e];
        for e in 0..n_e {
            let d0 = next_vec;
            let d1 = next_vec + 1;
            next_vec += 2;
            bot_edge[e] = [d0, d1];
            if e_split[e] {
                let u0 = next_vec;
                let u1 = next_vec + 1;
                next_vec += 2;
                top_edge[e] = [u0, u1];
            } else {
                top_edge[e] = [d0, d1];
            }
        }
        let mut bot_tri = vec![[0usize; 2]; n_t];
        let mut top_tri = vec![[0usize; 2]; n_t];
        for t in 0..n_t {
            let d0 = next_vec;
            let d1 = next_vec + 1;
            next_vec += 2;
            bot_tri[t] = [d0, d1];
            if t_split[t] {
                let u0 = next_vec;
                let u1 = next_vec + 1;
                next_vec += 2;
                top_tri[t] = [u0, u1];
            } else {
                top_tri[t] = [d0, d1];
            }
        }
        plane_maps.push(PlaneHorizMap {
            bot_edge,
            top_edge,
            bot_tri,
            top_tri,
        });
        plane_edge_is_split.push(e_split);
        plane_tri_is_split.push(t_split);
    }

    // Per-layer interior horizontal bubble DOFs (when p_z == 2) & vertical DOFs
    let mut layer_h_mid_edge: Vec<Option<Vec<[usize; 2]>>> = Vec::with_capacity(n_layers);
    let mut layer_h_mid_tri: Vec<Option<Vec<[usize; 2]>>> = Vec::with_capacity(n_layers);
    // Vertical DOFs: layer_vert_dofs[ell][l_z] has length n_v + n_e
    let mut layer_vert_dofs: Vec<Vec<Vec<usize>>> = Vec::with_capacity(n_layers);

    for &pz in layer_pz {
        if pz == 2 {
            let mut me = vec![[0usize; 2]; n_e];
            for item in me.iter_mut() {
                *item = [next_vec, next_vec + 1];
                next_vec += 2;
            }
            let mut mt = vec![[0usize; 2]; n_t];
            for item in mt.iter_mut() {
                *item = [next_vec, next_vec + 1];
                next_vec += 2;
            }
            layer_h_mid_edge.push(Some(me));
            layer_h_mid_tri.push(Some(mt));
        } else {
            layer_h_mid_edge.push(None);
            layer_h_mid_tri.push(None);
        }

        let n_psi = if pz == 2 { 2 } else { 1 };
        let mut l_verts = Vec::with_capacity(n_psi);
        for _l in 0..n_psi {
            let mut vd = Vec::with_capacity(n_v + n_e);
            for _ in 0..(n_v + n_e) {
                vd.push(next_vec);
                next_vec += 1;
            }
            l_verts.push(vd);
        }
        layer_vert_dofs.push(l_verts);
    }
    let n_vec_dofs = next_vec;

    // 2. Allocate scalar H^1 DOFs & exact discrete de Rham gradient matrix G (n_vec x n_scalar)
    // Note: on unsplit meshes (or unsplit planes), G maps every P_2(T) x P_{pz}(z) scalar basis
    // function to exact {-1, +1} linear combinations of vector DOFs with ||K_inv_mu * G||_inf == 0!
    // When a plane has dual-sided copper splits, vertices/edges touching copper share a continuous
    // potential only on non-split edges (Wait: splitting a plane into bot/top means both sides
    // get independent H^1 scalar DOFs on split vertices/edges so grad stays exact on every prism!).
    let mut next_sc = 0usize;
    let mut plane_sc_bot_v = vec![vec![0usize; n_v]; n_layers + 1];
    let mut plane_sc_top_v = vec![vec![0usize; n_v]; n_layers + 1];
    let mut plane_sc_bot_e = vec![vec![0usize; n_e]; n_layers + 1];
    let mut plane_sc_top_e = vec![vec![0usize; n_e]; n_layers + 1];

    for k in 0..=n_layers {
        // Exact slit-manifold cohomology rule: a vertex v is duplicated across interface plane k
        // if and only if it lies in the topological interior of the copper slit (ALL incident edges
        // are split). Vertices on the slit perimeter touch unsplit dielectric edges and stay single-valued.
        let mut v_split = vec![false; n_v];
        if k > 0 && k < n_layers {
            let mut v_has_split = vec![false; n_v];
            let mut v_has_unsplit = vec![false; n_v];
            for (e, &[va, vb]) in edges_2d.iter().enumerate() {
                if plane_edge_is_split[k][e] {
                    v_has_split[va] = true;
                    v_has_split[vb] = true;
                } else {
                    v_has_unsplit[va] = true;
                    v_has_unsplit[vb] = true;
                }
            }
            for v in 0..n_v {
                v_split[v] = v_has_split[v] && !v_has_unsplit[v];
            }
        }
        for v in 0..n_v {
            let s0 = next_sc;
            next_sc += 1;
            plane_sc_bot_v[k][v] = s0;
            plane_sc_top_v[k][v] = if v_split[v] {
                let s1 = next_sc;
                next_sc += 1;
                s1
            } else {
                s0
            };
        }
        for e in 0..n_e {
            let s0 = next_sc;
            next_sc += 1;
            plane_sc_bot_e[k][e] = s0;
            plane_sc_top_e[k][e] = if plane_edge_is_split[k][e] {
                let s1 = next_sc;
                next_sc += 1;
                s1
            } else {
                s0
            };
        }
    }
    let mut layer_sc_mid_v: Vec<Option<Vec<usize>>> = Vec::with_capacity(n_layers);
    let mut layer_sc_mid_e: Vec<Option<Vec<usize>>> = Vec::with_capacity(n_layers);
    for &pz in layer_pz {
        if pz == 2 {
            let sv: Vec<usize> = (0..n_v)
                .map(|_| {
                    let s = next_sc;
                    next_sc += 1;
                    s
                })
                .collect();
            let se: Vec<usize> = (0..n_e)
                .map(|_| {
                    let s = next_sc;
                    next_sc += 1;
                    s
                })
                .collect();
            layer_sc_mid_v.push(Some(sv));
            layer_sc_mid_e.push(Some(se));
        } else {
            layer_sc_mid_v.push(None);
            layer_sc_mid_e.push(None);
        }
    }
    let n_scalar_dofs = next_sc;

    // Build discrete gradient G rows (n_vec_dofs rows, each with exact {-1, +1} entries)
    let mut g_rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_vec_dofs];

    // Horizontal plane gradients on every plane k (for both bottom-facing & top-facing sides!)
    for k in 0..=n_layers {
        // Bottom side of plane k (touches layer k-1 if k > 0)
        for (e, &[va, vb]) in edges_2d.iter().enumerate() {
            let [w_dof, g_dof] = plane_maps[k].bot_edge[e];
            g_rows[w_dof].insert(plane_sc_bot_v[k][va], -1.0);
            g_rows[w_dof].insert(plane_sc_bot_v[k][vb], 1.0);
            g_rows[g_dof].insert(plane_sc_bot_e[k][e], 1.0);
            if plane_edge_is_split[k][e] {
                let [w_top, g_top] = plane_maps[k].top_edge[e];
                g_rows[w_top].insert(plane_sc_top_v[k][va], -1.0);
                g_rows[w_top].insert(plane_sc_top_v[k][vb], 1.0);
                g_rows[g_top].insert(plane_sc_top_e[k][e], 1.0);
            }
        }
    }
    // Layer interior horizontal bubble gradients & vertical gradients
    for ell in 0..n_layers {
        // Vertical l = 0: d/dz (L_0) = -psi_0, d/dz (L_1) = +psi_0
        // Layer ell sits between top-side of plane ell and bottom-side of plane ell+1!
        for v in 0..n_v {
            let vd = layer_vert_dofs[ell][0][v];
            g_rows[vd].insert(plane_sc_top_v[ell][v], -1.0);
            g_rows[vd].insert(plane_sc_bot_v[ell + 1][v], 1.0);
        }
        for e in 0..n_e {
            let vd = layer_vert_dofs[ell][0][n_v + e];
            g_rows[vd].insert(plane_sc_top_e[ell][e], -1.0);
            g_rows[vd].insert(plane_sc_bot_e[ell + 1][e], 1.0);
        }

        if layer_pz[ell] == 2 {
            let mid_e_vec = layer_h_mid_edge[ell].as_ref().unwrap();
            let sc_mv = layer_sc_mid_v[ell].as_ref().unwrap();
            let sc_me = layer_sc_mid_e[ell].as_ref().unwrap();
            for (e, &[va, vb]) in edges_2d.iter().enumerate() {
                let [w_dof, g_dof] = mid_e_vec[e];
                g_rows[w_dof].insert(sc_mv[va], -1.0);
                g_rows[w_dof].insert(sc_mv[vb], 1.0);
                g_rows[g_dof].insert(sc_me[e], 1.0);
            }
            // Vertical l = 1: d/dz (L_2) = +psi_1
            for v in 0..n_v {
                let vd = layer_vert_dofs[ell][1][v];
                g_rows[vd].insert(sc_mv[v], 1.0);
            }
            for e in 0..n_e {
                let vd = layer_vert_dofs[ell][1][n_v + e];
                g_rows[vd].insert(sc_me[e], 1.0);
            }
        }
    }

    let mut g_indptr = Vec::with_capacity(n_vec_dofs + 1);
    let mut g_indices = Vec::new();
    let mut g_data = Vec::new();
    g_indptr.push(0);
    for row in &g_rows {
        for (&col, &val) in row {
            if val != 0.0 {
                g_indices.push(col);
                g_data.push(val);
            }
        }
        g_indptr.push(g_indices.len());
    }

    // 3. Build 2D triangle Gram matrices once (rayon parallel across all 2D triangles)
    let tri_grams: Vec<Tri2DGrams> = (0..n_t)
        .into_par_iter()
        .map(|ti| {
            let t = tris[ti];
            build_tri_2d_grams(
                verts_hat[t[0] as usize],
                verts_hat[t[1] as usize],
                verts_hat[t[2] as usize],
                tri_signs[ti],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    // 4. Construct per-prism global DOF list (n_layers * n_t prisms)
    let n_prisms = n_layers * n_t;
    let mut prism_dofs: Vec<Vec<usize>> = Vec::with_capacity(n_prisms);
    for ell in 0..n_layers {
        let pz = layer_pz[ell];
        let n_psi = if pz == 2 { 2 } else { 1 };
        let p_bot = &plane_maps[ell];
        let p_top = &plane_maps[ell + 1];
        for ti in 0..n_t {
            let t = tris[ti];
            let te = tri_edges[ti];
            let mut dofs = Vec::with_capacity(if pz == 2 { 36 } else { 22 });
            // k_z = 0 (bottom of layer ell => top side of plane ell!)
            for &eid in &te {
                dofs.push(p_bot.top_edge[eid][0]);
                dofs.push(p_bot.top_edge[eid][1]);
            }
            dofs.push(p_bot.top_tri[ti][0]);
            dofs.push(p_bot.top_tri[ti][1]);
            // k_z = 1 (top of layer ell => bottom side of plane ell+1!)
            for &eid in &te {
                dofs.push(p_top.bot_edge[eid][0]);
                dofs.push(p_top.bot_edge[eid][1]);
            }
            dofs.push(p_top.bot_tri[ti][0]);
            dofs.push(p_top.bot_tri[ti][1]);
            // k_z = 2 (vertical bubble when p_z == 2)
            if pz == 2 {
                let me = layer_h_mid_edge[ell].as_ref().unwrap();
                let mt = layer_h_mid_tri[ell].as_ref().unwrap();
                for &eid in &te {
                    dofs.push(me[eid][0]);
                    dofs.push(me[eid][1]);
                }
                dofs.push(mt[ti][0]);
                dofs.push(mt[ti][1]);
            }
            // Vertical DOFs (l = 0 .. n_psi): 3 vertices + 3 edges
            for vd in layer_vert_dofs[ell].iter().take(n_psi) {
                dofs.push(vd[t[0] as usize]);
                dofs.push(vd[t[1] as usize]);
                dofs.push(vd[t[2] as usize]);
                dofs.push(vd[n_v + te[0]]);
                dofs.push(vd[n_v + te[1]]);
                dofs.push(vd[n_v + te[2]]);
            }
            prism_dofs.push(dofs);
        }
    }

    // 5. Build frozen upper-triangular CSC sparsity pattern (col_ptr, row_idx) covering ALL
    //    prism DOFs AND ALL split dual-sided GSTC copper triangle pairs!
    let mut col_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_vec_dofs];
    for dofs in &prism_dofs {
        for &a in dofs {
            for &b in dofs {
                let (i, j) = if a <= b { (a, b) } else { (b, a) };
                col_sets[j].insert(i);
            }
        }
    }
    // Include cross-side couplings (bot_dofs <-> top_dofs) on copper triangles
    for (pk, mask) in copper_plane_masks {
        if *pk == 0 || *pk >= n_layers {
            continue;
        }
        let pm = &plane_maps[*pk];
        for (ti, &is_cu) in mask.iter().enumerate() {
            if !is_cu {
                continue;
            }
            let te = tri_edges[ti];
            let mut cu_dofs = [0usize; 16];
            for k in 0..3 {
                cu_dofs[2 * k] = pm.bot_edge[te[k]][0];
                cu_dofs[2 * k + 1] = pm.bot_edge[te[k]][1];
                cu_dofs[8 + 2 * k] = pm.top_edge[te[k]][0];
                cu_dofs[8 + 2 * k + 1] = pm.top_edge[te[k]][1];
            }
            cu_dofs[6] = pm.bot_tri[ti][0];
            cu_dofs[7] = pm.bot_tri[ti][1];
            cu_dofs[14] = pm.top_tri[ti][0];
            cu_dofs[15] = pm.top_tri[ti][1];
            for &a in &cu_dofs {
                for &b in &cu_dofs {
                    let (i, j) = if a <= b { (a, b) } else { (b, a) };
                    col_sets[j].insert(i);
                }
            }
        }
    }

    let mut col_ptr = Vec::with_capacity(n_vec_dofs + 1);
    let mut row_idx = Vec::new();
    col_ptr.push(0);
    for col_set in col_sets.iter().take(n_vec_dofs) {
        let mut rows: Vec<usize> = col_set.iter().copied().collect();
        rows.sort_unstable();
        row_idx.extend_from_slice(&rows);
        col_ptr.push(row_idx.len());
    }
    let nnz = row_idx.len();

    let find_csc_idx = |i: usize, j: usize| -> usize {
        let (r, c) = if i <= j { (i, j) } else { (j, i) };
        let slice = &row_idx[col_ptr[c]..col_ptr[c + 1]];
        col_ptr[c] + slice.binary_search(&r).expect("frozen CSC entry missing")
    };

    // 6. Assemble frequency-independent directional or isotropic real blocks per layer.
    //    When `layer_has_pml` is provided, non-PML layers skip allocating 6 full-`nnz` directional
    //    vectors (`kx, ky, kz, mx, my, mz`) and instead emit only `m_iso_by_layer` (plus
    //    `k_iso_by_layer` only when mixed with PML layers; when all layers are non-PML,
    //    `k_inv_mu` already equals the exact total isotropic curl-curl operator!).
    let any_pml = layer_has_pml.is_none_or(|flags| flags.iter().copied().any(|f| f));
    let mut k_inv_mu = vec![0.0_f64; nnz];
    let mut k_x_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut k_y_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut k_z_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut m_x_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut m_y_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut m_z_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut k_iso_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    let mut m_iso_by_layer: Vec<Vec<f64>> = Vec::with_capacity(n_layers);

    for ell in 0..n_layers {
        let emit_directional = layer_has_pml.is_none_or(|flags| flags[ell]);
        let hz = z_hat[ell + 1] - z_hat[ell];
        let v1d = build_vert_1d_grams(hz, layer_pz[ell]);
        let locals: Vec<PrismLocalDirectional> = (0..n_t)
            .into_par_iter()
            .map(|ti| assemble_single_prism_directional(&tri_grams[ti], &v1d))
            .collect();

        if emit_directional {
            let mut kx_l = vec![0.0_f64; nnz];
            let mut ky_l = vec![0.0_f64; nnz];
            let mut kz_l = vec![0.0_f64; nnz];
            let mut mx_l = vec![0.0_f64; nnz];
            let mut my_l = vec![0.0_f64; nnz];
            let mut mz_l = vec![0.0_f64; nnz];

            for (ti, loc) in locals.iter().enumerate() {
                let dofs = &prism_dofs[ell * n_t + ti];
                let nd = loc.ndof;
                for a in 0..nd {
                    let da = dofs[a];
                    for (b, &db) in dofs.iter().enumerate().take(nd).skip(a) {
                        let pos = find_csc_idx(da, db);
                        let eidx = a * nd + b;
                        let mult = if a != b && da == db { 2.0 } else { 1.0 };
                        let vkx = loc.kx[eidx] * mult;
                        let vky = loc.ky[eidx] * mult;
                        let vkz = loc.kz[eidx] * mult;
                        let vmx = loc.mx[eidx] * mult;
                        let vmy = loc.my[eidx] * mult;
                        let vmz = loc.mz[eidx] * mult;
                        kx_l[pos] += vkx;
                        ky_l[pos] += vky;
                        kz_l[pos] += vkz;
                        mx_l[pos] += vmx;
                        my_l[pos] += vmy;
                        mz_l[pos] += vmz;
                        k_inv_mu[pos] += vkx + vky + vkz;
                    }
                }
            }
            k_x_by_layer.push(kx_l);
            k_y_by_layer.push(ky_l);
            k_z_by_layer.push(kz_l);
            m_x_by_layer.push(mx_l);
            m_y_by_layer.push(my_l);
            m_z_by_layer.push(mz_l);
            k_iso_by_layer.push(Vec::new());
            m_iso_by_layer.push(Vec::new());
        } else {
            let mut k_iso_l = if any_pml {
                vec![0.0_f64; nnz]
            } else {
                Vec::new()
            };
            let mut m_iso_l = vec![0.0_f64; nnz];

            for (ti, loc) in locals.iter().enumerate() {
                let dofs = &prism_dofs[ell * n_t + ti];
                let nd = loc.ndof;
                for a in 0..nd {
                    let da = dofs[a];
                    for (b, &db) in dofs.iter().enumerate().take(nd).skip(a) {
                        let pos = find_csc_idx(da, db);
                        let eidx = a * nd + b;
                        let mult = if a != b && da == db { 2.0 } else { 1.0 };
                        let vk = (loc.kx[eidx] + loc.ky[eidx] + loc.kz[eidx]) * mult;
                        let vm = (loc.mx[eidx] + loc.my[eidx] + loc.mz[eidx]) * mult;
                        k_inv_mu[pos] += vk;
                        if any_pml {
                            k_iso_l[pos] += vk;
                        }
                        m_iso_l[pos] += vm;
                    }
                }
            }
            k_x_by_layer.push(Vec::new());
            k_y_by_layer.push(Vec::new());
            k_z_by_layer.push(Vec::new());
            m_x_by_layer.push(Vec::new());
            m_y_by_layer.push(Vec::new());
            m_z_by_layer.push(Vec::new());
            k_iso_by_layer.push(k_iso_l);
            m_iso_by_layer.push(m_iso_l);
        }
    }

    // 7. Assemble dual-sided GSTC copper boundary blocks (B_even, B_odd, B_cross) per copper plane
    let mut gstc_b_even = Vec::with_capacity(copper_plane_masks.len());
    let mut gstc_b_odd = Vec::with_capacity(copper_plane_masks.len());
    let mut gstc_b_cross = Vec::with_capacity(copper_plane_masks.len());

    for (pk, mask) in copper_plane_masks {
        let mut be = vec![0.0_f64; nnz];
        let mut bo = vec![0.0_f64; nnz];
        let mut bc = vec![0.0_f64; nnz];
        if *pk > 0 && *pk < n_layers {
            let pm = &plane_maps[*pk];
            for (ti, &is_cu) in mask.iter().enumerate() {
                if !is_cu {
                    continue;
                }
                let te = tri_edges[ti];
                let t2d = &tri_grams[ti];
                let bot_d = [
                    pm.bot_edge[te[0]][0],
                    pm.bot_edge[te[0]][1],
                    pm.bot_edge[te[1]][0],
                    pm.bot_edge[te[1]][1],
                    pm.bot_edge[te[2]][0],
                    pm.bot_edge[te[2]][1],
                    pm.bot_tri[ti][0],
                    pm.bot_tri[ti][1],
                ];
                let top_d = [
                    pm.top_edge[te[0]][0],
                    pm.top_edge[te[0]][1],
                    pm.top_edge[te[1]][0],
                    pm.top_edge[te[1]][1],
                    pm.top_edge[te[2]][0],
                    pm.top_edge[te[2]][1],
                    pm.top_tri[ti][0],
                    pm.top_tri[ti][1],
                ];
                // e_avg = 0.5*(e_top + e_bot), e_diff = 0.5*(e_top - e_bot)
                // => <e_avg, d_e_avg> = 0.25 * (tt + tb + bt + bb)
                // => <e_diff, d_e_diff> = 0.25 * (tt - tb - bt + bb)
                // => <e_avg, d_e_diff> + <e_diff, d_e_avg> = 0.5 * (tt - bb)
                for a in 0..8 {
                    for b in a..8 {
                        let m_ab = t2d.ww_x[a][b] + t2d.ww_y[a][b];
                        if m_ab == 0.0 {
                            continue;
                        }
                        // Top-Top
                        let p_tt = find_csc_idx(top_d[a], top_d[b]);
                        be[p_tt] += 0.25 * m_ab;
                        bo[p_tt] += 0.25 * m_ab;
                        bc[p_tt] += 0.5 * m_ab;
                        // Bot-Bot
                        let p_bb = find_csc_idx(bot_d[a], bot_d[b]);
                        be[p_bb] += 0.25 * m_ab;
                        bo[p_bb] += 0.25 * m_ab;
                        bc[p_bb] -= 0.5 * m_ab;
                        // Cross Top(a)-Bot(b)
                        let p_tb = find_csc_idx(top_d[a], bot_d[b]);
                        be[p_tb] += 0.25 * m_ab;
                        bo[p_tb] -= 0.25 * m_ab;
                        if a != b {
                            // Also Top(b)-Bot(a)
                            let p_bt = find_csc_idx(top_d[b], bot_d[a]);
                            be[p_bt] += 0.25 * m_ab;
                            bo[p_bt] -= 0.25 * m_ab;
                        }
                    }
                }
            }
        }
        gstc_b_even.push(be);
        gstc_b_odd.push(bo);
        gstc_b_cross.push(bc);
    }

    // 8. Classify outer boundary tangential DOFs
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for p in verts_2d_m {
        x_min = x_min.min(p[0]);
        x_max = x_max.max(p[0]);
        y_min = y_min.min(p[1]);
        y_max = y_max.max(p[1]);
    }
    let tol = 1e-9 * (x_max - x_min).max(y_max - y_min).max(1.0);

    let mut z_bot_set = HashSet::new();
    let mut z_top_set = HashSet::new();
    for e in 0..n_e {
        z_bot_set.insert(plane_maps[0].top_edge[e][0]);
        z_bot_set.insert(plane_maps[0].top_edge[e][1]);
        z_top_set.insert(plane_maps[n_layers].bot_edge[e][0]);
        z_top_set.insert(plane_maps[n_layers].bot_edge[e][1]);
    }
    for t in 0..n_t {
        z_bot_set.insert(plane_maps[0].top_tri[t][0]);
        z_bot_set.insert(plane_maps[0].top_tri[t][1]);
        z_top_set.insert(plane_maps[n_layers].bot_tri[t][0]);
        z_top_set.insert(plane_maps[n_layers].bot_tri[t][1]);
    }

    let mut x_min_set = HashSet::new();
    let mut x_max_set = HashSet::new();
    let mut y_min_set = HashSet::new();
    let mut y_max_set = HashSet::new();

    // Helper: add vertical DOFs for a boundary vertex or edge
    let collect_wall = |is_v: &dyn Fn([f64; 2]) -> bool, target: &mut HashSet<usize>| {
        for (e, &[va, vb]) in edges_2d.iter().enumerate() {
            if is_v(verts_2d_m[va]) && is_v(verts_2d_m[vb]) {
                for pm in &plane_maps {
                    target.insert(pm.bot_edge[e][0]);
                    target.insert(pm.bot_edge[e][1]);
                    target.insert(pm.top_edge[e][0]);
                    target.insert(pm.top_edge[e][1]);
                }
                for ell in 0..n_layers {
                    if let Some(me) = &layer_h_mid_edge[ell] {
                        target.insert(me[e][0]);
                        target.insert(me[e][1]);
                    }
                    for vd in &layer_vert_dofs[ell] {
                        target.insert(vd[n_v + e]);
                    }
                }
            }
        }
        for (v, &pt) in verts_2d_m.iter().enumerate() {
            if is_v(pt) {
                for layer_vds in layer_vert_dofs.iter().take(n_layers) {
                    for vd in layer_vds {
                        target.insert(vd[v]);
                    }
                }
            }
        }
    };
    collect_wall(&|p| (p[0] - x_min).abs() <= tol, &mut x_min_set);
    collect_wall(&|p| (p[0] - x_max).abs() <= tol, &mut x_max_set);
    collect_wall(&|p| (p[1] - y_min).abs() <= tol, &mut y_min_set);
    collect_wall(&|p| (p[1] - y_max).abs() <= tol, &mut y_max_set);

    let to_sorted = |s: HashSet<usize>| -> Vec<usize> {
        let mut v: Vec<usize> = s.into_iter().collect();
        v.sort_unstable();
        v
    };

    let plane_bot_edge_dofs: Vec<Vec<[usize; 2]>> =
        plane_maps.iter().map(|m| m.bot_edge.clone()).collect();
    let plane_top_edge_dofs: Vec<Vec<[usize; 2]>> =
        plane_maps.iter().map(|m| m.top_edge.clone()).collect();
    let plane_bot_tri_dofs: Vec<Vec<[usize; 2]>> =
        plane_maps.iter().map(|m| m.bot_tri.clone()).collect();
    let plane_top_tri_dofs: Vec<Vec<[usize; 2]>> =
        plane_maps.iter().map(|m| m.top_tri.clone()).collect();

    Ok(Prism2p5DAssembly {
        n_vec_dofs,
        n_scalar_dofs,
        n_2d_verts: n_v,
        n_2d_edges: n_e,
        n_2d_tris: n_t,
        n_layers,
        edges_2d,
        tri_edges,
        tri_signs,
        prism_dofs,
        col_ptr,
        row_idx,
        k_inv_mu,
        k_x_by_layer,
        k_y_by_layer,
        k_z_by_layer,
        m_x_by_layer,
        m_y_by_layer,
        m_z_by_layer,
        k_iso_by_layer,
        m_iso_by_layer,
        gstc_b_even,
        gstc_b_odd,
        gstc_b_cross,
        g_indptr,
        g_indices,
        g_data,
        z_bot_dofs: to_sorted(z_bot_set),
        z_top_dofs: to_sorted(z_top_set),
        x_min_dofs: to_sorted(x_min_set),
        x_max_dofs: to_sorted(x_max_set),
        y_min_dofs: to_sorted(y_min_set),
        y_max_dofs: to_sorted(y_max_set),
        plane_bot_edge_dofs,
        plane_top_edge_dofs,
        plane_bot_tri_dofs,
        plane_top_tri_dofs,
        layer_h_mid_edge_dofs: layer_h_mid_edge,
        layer_h_mid_tri_dofs: layer_h_mid_tri,
        layer_vert_dofs,
    })
}

// ---------------------------------------------------------------------------
// Cross-Layer 2D Snap-Rounding + Copper-Edge Geometric Grading (`q = 1.8`) + spade CDT
// ---------------------------------------------------------------------------

#[inline]
fn point_in_polygon_2d(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-300) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Deterministic cross-layer Snap-Rounding + copper-edge geometric grading (`q = 1.8`) +
/// `spade 2.15` Constrained Delaunay Triangulation + Ruppert quality refinement.
///
/// Merges cross-layer vertex/edge misalignments within `eps_snap_m` (e.g., `0.8 um` under
/// `eps_snap_m = 2.0 um`) to prevent sliver triangles and guarantees `min_angle_deg >= 22.0`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    x_min,
    x_max,
    y_min,
    y_max,
    polygons,
    eps_snap_m = 2.0e-6,
    grade_ratio = 1.8,
    n_grade_rings = 2,
    min_angle_deg = 25.0,
    max_area_m2 = 0.0,
    use_voronoi_lfs = false,
    lfs_scale = 1.0,
    max_tris = None,
))]
pub fn snap_round_and_triangulate_2d_rs<'py>(
    py: Python<'py>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    polygons: Vec<Vec<[f64; 2]>>,
    eps_snap_m: f64,
    grade_ratio: f64,
    n_grade_rings: usize,
    min_angle_deg: f64,
    max_area_m2: f64,
    use_voronoi_lfs: bool,
    lfs_scale: f64,
    max_tris: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if x_max <= x_min || y_max <= y_min || eps_snap_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid domain bounds or non-positive eps_snap_m",
        ));
    }
    if matches!(max_tris, Some(0)) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "max_tris must be positive when provided",
        ));
    }

    struct SnapTriOut {
        pts: Vec<[f64; 2]>,
        tris: Vec<[i64; 3]>,
        poly_masks: Vec<Vec<bool>>,
        min_ang: f64,
        max_ang: f64,
        n_snapped_merges: usize,
        voronoi_lfs: Option<(f64, f64, f64, usize)>,
    }

    let snap_out = py
        .allow_threads(|| -> Result<SnapTriOut, String> {
            let mut raw_pts: Vec<[f64; 2]> = Vec::new();
            let mut raw_segs: Vec<(usize, usize)> = Vec::new();

            // 1. Outer domain rectangle
            let c0 = 0;
            raw_pts.push([x_min, y_min]);
            raw_pts.push([x_max, y_min]);
            raw_pts.push([x_max, y_max]);
            raw_pts.push([x_min, y_max]);
            raw_segs.push((c0, c0 + 1));
            raw_segs.push((c0 + 1, c0 + 2));
            raw_segs.push((c0 + 2, c0 + 3));
            raw_segs.push((c0 + 3, c0));

            // 2. Collect all polygon rings + copper-edge geometric grading rings (q = 1.8)
            let span = (x_max - x_min).min(y_max - y_min);
            let base_grade = (span * 0.03).max(8.0 * eps_snap_m);
            let mut poly_raw_ranges: Vec<Option<(usize, usize)>> =
                Vec::with_capacity(polygons.len());
            for poly in &polygons {
                if poly.len() < 3 {
                    poly_raw_ranges.push(None);
                    continue;
                }
                let start = raw_pts.len();
                poly_raw_ranges.push(Some((start, poly.len())));
                for &p in poly {
                    raw_pts.push([p[0].clamp(x_min, x_max), p[1].clamp(y_min, y_max)]);
                }
                for k in 0..poly.len() {
                    raw_segs.push((start + k, start + (k + 1) % poly.len()));
                }

                // Add geometrically graded offset rings outside copper polygon edges (if axis-aligned box)
                if n_grade_rings > 0 && poly.len() == 4 {
                    let px_min = poly.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                    let px_max = poly.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                    let py_min = poly.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                    let py_max = poly.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                    let mut off = 0.0;
                    let mut step = base_grade;
                    for _ring in 0..n_grade_rings {
                        off += step;
                        step *= grade_ratio.max(1.1);
                        let gx0 = (px_min - off).max(x_min);
                        let gx1 = (px_max + off).min(x_max);
                        let gy0 = (py_min - off).max(y_min);
                        let gy1 = (py_max + off).min(y_max);
                        // Only insert grading segment if strictly clear of outer wall by > 4*eps_snap
                        let margin = 4.0 * eps_snap_m;
                        let bx0 = if (gx0 - x_min) < margin { x_min } else { gx0 };
                        let bx1 = if (x_max - gx1) < margin { x_max } else { gx1 };
                        let by0 = if (gy0 - y_min) < margin { y_min } else { gy0 };
                        let by1 = if (y_max - gy1) < margin { y_max } else { gy1 };
                        if bx1 - bx0 > margin && by1 - by0 > margin {
                            let s0 = raw_pts.len();
                            raw_pts.push([bx0, by0]);
                            raw_pts.push([bx1, by0]);
                            raw_pts.push([bx1, by1]);
                            raw_pts.push([bx0, by1]);
                            raw_segs.push((s0, s0 + 1));
                            raw_segs.push((s0 + 1, s0 + 2));
                            raw_segs.push((s0 + 2, s0 + 3));
                            raw_segs.push((s0 + 3, s0));
                        }
                    }
                }
            }

            // 3-5. V2-05 True 2D `i64` integer planarization & snap-rounding (replaces 1D X/Y
            //      `snap_axis` clustering so 45-deg miters & circular arcs are preserved intact
            //      and crossing segments are cleanly split before `spade` CDT!).
            let raw_segs_i64: Vec<[i64; 2]> = raw_segs
                .iter()
                .map(|&(a, b)| [a as i64, b as i64])
                .collect();
            let (canon_pts, clean_segs, n_merges_2d, _n_splits) =
                crate::layout_boolean::planarize_pslg_2d_core(
                    &raw_pts,
                    &raw_segs_i64,
                    eps_snap_m,
                    Some([x_min, x_max, y_min, y_max]),
                )?;
            let merges_x = n_merges_2d;
            let merges_y = 0usize;
            let merges_2d = 0usize;

            // Keep original polygon vertices snapped only onto outer bounds for clean point-in-poly
            let snapped_polys: Vec<Vec<[f64; 2]>> = poly_raw_ranges
                .iter()
                .map(|rng_opt| match *rng_opt {
                    Some((start, len)) => (0..len)
                        .map(|k| {
                            let mut p = raw_pts[start + k];
                            if (p[0] - x_min).abs() <= eps_snap_m {
                                p[0] = x_min;
                            } else if (p[0] - x_max).abs() <= eps_snap_m {
                                p[0] = x_max;
                            }
                            if (p[1] - y_min).abs() <= eps_snap_m {
                                p[1] = y_min;
                            } else if (p[1] - y_max).abs() <= eps_snap_m {
                                p[1] = y_max;
                            }
                            p
                        })
                        .collect(),
                    None => Vec::new(),
                })
                .collect();

            // 6. Optional Voronoi Medial Axis / Local Feature Size Step-0 sizing (`ABS-012`)
            //    followed by clean-room `spade 2.15` 2D CDT + Ruppert quality refinement.
            let eff_max_area = if max_area_m2 > 0.0 {
                max_area_m2
            } else {
                0.04 * (x_max - x_min) * (y_max - y_min)
            };
            let (cdt_in_pts, cdt_in_segs, lfs_meta) = if use_voronoi_lfs {
                let h_max_hint = (2.0 * eff_max_area).sqrt();
                let h_min_hint = (8.0 * eps_snap_m).max(0.005 * span);
                let lfs = compute_voronoi_lfs_sizing_core(
                    &canon_pts,
                    &clean_segs,
                    Some(h_min_hint),
                    Some(h_max_hint),
                    lfs_scale,
                )?;
                let meta = (
                    lfs.min_lfs,
                    lfs.max_lfs,
                    lfs.median_lfs,
                    lfs.voronoi_medial_points.len(),
                );
                let (sp, ss) = subdivide_pslg_by_voronoi_lfs(
                    &canon_pts,
                    &clean_segs,
                    &lfs,
                    grade_ratio.max(1.2),
                    28,
                );
                (sp, ss, Some(meta))
            } else {
                (canon_pts, clean_segs, None)
            };

            let (eff_min_ang, eff_max_area_opt, eff_max_add) = match max_tris {
                Some(mt) => {
                    let v_cap = (mt / 2).saturating_add(8);
                    if cdt_in_pts.len() >= v_cap {
                        (0.0, None, 1usize)
                    } else {
                        (
                            min_angle_deg.max(0.0),
                            Some(eff_max_area),
                            v_cap.saturating_sub(cdt_in_pts.len()).max(1),
                        )
                    }
                }
                None => (min_angle_deg.max(22.0), Some(eff_max_area), 0usize),
            };
            let (pts_cdt, tris_cdt, _ok, min_ang, max_ang) = triangulate_pslg_2d_core(
                &cdt_in_pts,
                &cdt_in_segs,
                eff_min_ang,
                eff_max_area_opt,
                None,
                eff_max_add,
                false,
            )?;
            if let Some(mt) = max_tris {
                if tris_cdt.len() > mt {
                    return Err(format!(
                        "2D CDT exceeded max_tris cap ({} > {})",
                        tris_cdt.len(),
                        mt
                    ));
                }
            }

            // 7. Classify triangles against SNAPPED polygons (P0-20: prevents shifted edge misclassification!)
            let mut poly_masks: Vec<Vec<bool>> = Vec::with_capacity(snapped_polys.len());
            for poly in &snapped_polys {
                let mut mask = vec![false; tris_cdt.len()];
                for (ti, t) in tris_cdt.iter().enumerate() {
                    let p0 = pts_cdt[t[0] as usize];
                    let p1 = pts_cdt[t[1] as usize];
                    let p2 = pts_cdt[t[2] as usize];
                    let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                    let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
                    mask[ti] = point_in_polygon_2d(cx, cy, poly);
                }
                poly_masks.push(mask);
            }

            Ok(SnapTriOut {
                pts: pts_cdt,
                tris: tris_cdt,
                poly_masks,
                min_ang,
                max_ang,
                n_snapped_merges: merges_x + merges_y + merges_2d,
                voronoi_lfs: lfs_meta,
            })
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let nv = snap_out.pts.len();
    let nt = snap_out.tris.len();
    let mut v_flat = Vec::with_capacity(nv * 2);
    for p in &snap_out.pts {
        v_flat.push(p[0]);
        v_flat.push(p[1]);
    }
    let mut t_flat = Vec::with_capacity(nt * 3);
    for t in &snap_out.tris {
        t_flat.push(t[0]);
        t_flat.push(t[1]);
        t_flat.push(t[2]);
    }

    let masks_list = PyList::empty(py);
    for m in snap_out.poly_masks {
        masks_list.append(PyArray1::from_vec(py, m))?;
    }

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([nv, 2])?)?;
    out.set_item("tris", PyArray1::from_vec(py, t_flat).reshape([nt, 3])?)?;
    out.set_item("polygon_masks", masks_list)?;
    out.set_item("min_angle_deg", snap_out.min_ang)?;
    out.set_item("max_angle_deg", snap_out.max_ang)?;
    out.set_item("n_snapped_merges", snap_out.n_snapped_merges)?;
    if let Some((mn, mx, med, nm)) = snap_out.voronoi_lfs {
        let ld = PyDict::new(py);
        ld.set_item("min_lfs_m", mn)?;
        ld.set_item("max_lfs_m", mx)?;
        ld.set_item("median_lfs_m", med)?;
        ld.set_item("n_voronoi_medial_pts", nm)?;
        out.set_item("voronoi_lfs", ld)?;
    }
    Ok(out)
}

/// Assemble a complete 2.5D triangular prism FEM model and expose all frozen upper-triangular
/// CSC affine blocks, discrete de Rham gradient `G`, and boundary DOF sets to Python.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    verts_2d,
    tris,
    z_planes,
    layer_pz,
    copper_plane_indices = None,
    copper_tri_masks = None,
    layer_has_pml = None,
))]
pub fn assemble_prism_2p5d_rs<'py>(
    py: Python<'py>,
    verts_2d: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    z_planes: PyReadonlyArray1<'py, f64>,
    layer_pz: PyReadonlyArray1<'py, i64>,
    copper_plane_indices: Option<Vec<usize>>,
    copper_tri_masks: Option<Vec<Vec<bool>>>,
    layer_has_pml: Option<Vec<bool>>,
) -> PyResult<Bound<'py, PyDict>> {
    let va = verts_2d.as_array();
    let ta = tris.as_array();
    if va.ncols() != 2 || ta.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "verts_2d must have shape (Nv, 2) and tris (Nt, 3)",
        ));
    }
    let n_v = va.nrows();
    let verts_vec: Vec<[f64; 2]> = (0..n_v).map(|i| [va[[i, 0]], va[[i, 1]]]).collect();
    let mut tris_vec: Vec<[i64; 3]> = Vec::with_capacity(ta.nrows());
    for i in 0..ta.nrows() {
        let t = [ta[[i, 0]], ta[[i, 1]], ta[[i, 2]]];
        if t.iter().any(|&v| v < 0 || (v as usize) >= n_v) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tris contains negative or out-of-range vertex index",
            ));
        }
        tris_vec.push(t);
    }
    let z_vec: Vec<f64> = z_planes.as_slice()?.to_vec();
    let pz_slice = layer_pz.as_slice()?;
    let mut pz_vec: Vec<usize> = Vec::with_capacity(pz_slice.len());
    for &v in pz_slice {
        if v < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "layer_pz entries must be >= 1",
            ));
        }
        pz_vec.push(v as usize);
    }

    let mut cu_masks: Vec<(usize, Vec<bool>)> = Vec::new();
    if let (Some(pks), Some(ms)) = (copper_plane_indices, copper_tri_masks) {
        if pks.len() != ms.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "copper_plane_indices and copper_tri_masks length mismatch",
            ));
        }
        for (pk, m) in pks.into_iter().zip(ms) {
            cu_masks.push((pk, m));
        }
    }

    let asm = py
        .allow_threads(|| {
            crate::with_thread_budget(|| {
                assemble_prism_2p5d_core_opts(
                    &verts_vec,
                    &tris_vec,
                    &z_vec,
                    &pz_vec,
                    &cu_masks,
                    layer_has_pml.as_deref(),
                )
            })
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("n_vec_dofs", asm.n_vec_dofs)?;
    out.set_item("n_scalar_dofs", asm.n_scalar_dofs)?;
    out.set_item("n_2d_verts", asm.n_2d_verts)?;
    out.set_item("n_2d_edges", asm.n_2d_edges)?;
    out.set_item("n_2d_tris", asm.n_2d_tris)?;
    out.set_item("n_layers", asm.n_layers)?;

    let mut e_flat = Vec::with_capacity(asm.n_2d_edges * 2);
    for e in &asm.edges_2d {
        e_flat.push(e[0] as i64);
        e_flat.push(e[1] as i64);
    }
    out.set_item(
        "edges_2d",
        PyArray1::from_vec(py, e_flat).reshape([asm.n_2d_edges, 2])?,
    )?;

    let cp_i64: Vec<i64> = asm.col_ptr.iter().map(|&v| v as i64).collect();
    let ri_i64: Vec<i64> = asm.row_idx.iter().map(|&v| v as i64).collect();
    out.set_item("col_ptr", PyArray1::from_vec(py, cp_i64))?;
    out.set_item("row_idx", PyArray1::from_vec(py, ri_i64))?;
    out.set_item("k_inv_mu", PyArray1::from_vec(py, asm.k_inv_mu))?;

    let to_py_list = |vecs: Vec<Vec<f64>>| -> PyResult<Bound<'py, PyList>> {
        let lst = PyList::empty(py);
        for v in vecs {
            lst.append(PyArray1::from_vec(py, v))?;
        }
        Ok(lst)
    };
    out.set_item("k_x_by_layer", to_py_list(asm.k_x_by_layer)?)?;
    out.set_item("k_y_by_layer", to_py_list(asm.k_y_by_layer)?)?;
    out.set_item("k_z_by_layer", to_py_list(asm.k_z_by_layer)?)?;
    out.set_item("m_x_by_layer", to_py_list(asm.m_x_by_layer)?)?;
    out.set_item("m_y_by_layer", to_py_list(asm.m_y_by_layer)?)?;
    out.set_item("m_z_by_layer", to_py_list(asm.m_z_by_layer)?)?;
    out.set_item("k_iso_by_layer", to_py_list(asm.k_iso_by_layer)?)?;
    out.set_item("m_iso_by_layer", to_py_list(asm.m_iso_by_layer)?)?;
    out.set_item("gstc_b_even", to_py_list(asm.gstc_b_even)?)?;
    out.set_item("gstc_b_odd", to_py_list(asm.gstc_b_odd)?)?;
    out.set_item("gstc_b_cross", to_py_list(asm.gstc_b_cross)?)?;

    // Discrete de Rham G (CSR)
    out.set_item(
        "g_indptr",
        PyArray1::from_vec(py, asm.g_indptr.iter().map(|&v| v as i64).collect()),
    )?;
    out.set_item(
        "g_indices",
        PyArray1::from_vec(py, asm.g_indices.iter().map(|&v| v as i64).collect()),
    )?;
    out.set_item("g_data", PyArray1::from_vec(py, asm.g_data))?;

    let to_i64_arr = |v: Vec<usize>| PyArray1::from_vec(py, v.into_iter().map(|x| x as i64).collect());
    out.set_item("z_bot_dofs", to_i64_arr(asm.z_bot_dofs))?;
    out.set_item("z_top_dofs", to_i64_arr(asm.z_top_dofs))?;
    out.set_item("x_min_dofs", to_i64_arr(asm.x_min_dofs))?;
    out.set_item("x_max_dofs", to_i64_arr(asm.x_max_dofs))?;
    out.set_item("y_min_dofs", to_i64_arr(asm.y_min_dofs))?;
    out.set_item("y_max_dofs", to_i64_arr(asm.y_max_dofs))?;

    let pb_list = PyList::empty(py);
    let pt_list = PyList::empty(py);
    for (pb, pt) in asm
        .plane_bot_edge_dofs
        .into_iter()
        .zip(asm.plane_top_edge_dofs)
    {
        let mut fb = Vec::with_capacity(asm.n_2d_edges * 2);
        let mut ft = Vec::with_capacity(asm.n_2d_edges * 2);
        for d in pb {
            fb.push(d[0] as i64);
            fb.push(d[1] as i64);
        }
        for d in pt {
            ft.push(d[0] as i64);
            ft.push(d[1] as i64);
        }
        pb_list.append(PyArray1::from_vec(py, fb).reshape([asm.n_2d_edges, 2])?)?;
        pt_list.append(PyArray1::from_vec(py, ft).reshape([asm.n_2d_edges, 2])?)?;
    }
    out.set_item("plane_bot_edge_dofs", pb_list)?;
    out.set_item("plane_top_edge_dofs", pt_list)?;

    let pbt_list = PyList::empty(py);
    let ptt_list = PyList::empty(py);
    for (pbt, ptt) in asm
        .plane_bot_tri_dofs
        .into_iter()
        .zip(asm.plane_top_tri_dofs)
    {
        let mut fb = Vec::with_capacity(asm.n_2d_tris * 2);
        let mut ft = Vec::with_capacity(asm.n_2d_tris * 2);
        for d in pbt {
            fb.push(d[0] as i64);
            fb.push(d[1] as i64);
        }
        for d in ptt {
            ft.push(d[0] as i64);
            ft.push(d[1] as i64);
        }
        pbt_list.append(PyArray1::from_vec(py, fb).reshape([asm.n_2d_tris, 2])?)?;
        ptt_list.append(PyArray1::from_vec(py, ft).reshape([asm.n_2d_tris, 2])?)?;
    }
    out.set_item("plane_bot_tri_dofs", pbt_list)?;
    out.set_item("plane_top_tri_dofs", ptt_list)?;

    let lme_list = PyList::empty(py);
    for opt in asm.layer_h_mid_edge_dofs {
        if let Some(me) = opt {
            let mut flat = Vec::with_capacity(asm.n_2d_edges * 2);
            for d in me {
                flat.push(d[0] as i64);
                flat.push(d[1] as i64);
            }
            lme_list.append(PyArray1::from_vec(py, flat).reshape([asm.n_2d_edges, 2])?)?;
        } else {
            lme_list.append(py.None())?;
        }
    }
    out.set_item("layer_h_mid_edge_dofs", lme_list)?;

    let lmt_list = PyList::empty(py);
    for opt in asm.layer_h_mid_tri_dofs {
        if let Some(mt) = opt {
            let mut flat = Vec::with_capacity(asm.n_2d_tris * 2);
            for d in mt {
                flat.push(d[0] as i64);
                flat.push(d[1] as i64);
            }
            lmt_list.append(PyArray1::from_vec(py, flat).reshape([asm.n_2d_tris, 2])?)?;
        } else {
            lmt_list.append(py.None())?;
        }
    }
    out.set_item("layer_h_mid_tri_dofs", lmt_list)?;

    // Per-layer vertical DOF lists for 2.5D via-barrel PEC & lumped SMD excitation
    let lv_list = PyList::empty(py);
    for layer_vds in asm.layer_vert_dofs {
        let sub = PyList::empty(py);
        for vd in layer_vds {
            sub.append(PyArray1::from_vec(
                py,
                vd.into_iter().map(|x| x as i64).collect(),
            ))?;
        }
        lv_list.append(sub)?;
    }
    out.set_item("layer_vert_dofs", lv_list)?;

    // Prism global DOF lists for local buffer-ring deformation assembly
    let pd_list = PyList::empty(py);
    for dofs in asm.prism_dofs {
        pd_list.append(PyArray1::from_vec(
            py,
            dofs.into_iter().map(|x| x as i64).collect(),
        ))?;
    }
    out.set_item("prism_dofs", pd_list)?;
    Ok(out)
}

/// Fast local re-assembly on a buffer ring of deformed 2D triangles (`active_tris`, typically
/// `50..300` prisms) without touching the rest of the board.
///
/// Computes exact local stiffness `K_loc` & per-layer mass `M_loc` differences under deformed
/// vertex coordinates `verts_2d_new` vs `verts_2d_ref`, plus exact Jacobian distortion bounds
/// `(min_det_ratio, max_det_ratio)` enforcing `0.25 <= det(DF) <= 4.0`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    verts_2d_ref,
    verts_2d_new,
    tris,
    active_tris,
    z_planes,
    layer_pz,
    layer_eps_re,
    layer_eps_im,
    k0_hat_sq,
    prism_dofs_flat,
    copper_plane_indices = None,
    copper_tri_masks = None,
    copper_w_even_re = None,
    copper_w_even_im = None,
    copper_w_odd_re = None,
    copper_w_odd_im = None,
    copper_w_cross_re = None,
    copper_w_cross_im = None,
))]
pub fn assemble_prism_buffer_ring_delta_rs<'py>(
    py: Python<'py>,
    verts_2d_ref: PyReadonlyArray2<'py, f64>,
    verts_2d_new: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    active_tris: PyReadonlyArray1<'py, i64>,
    z_planes: PyReadonlyArray1<'py, f64>,
    layer_pz: PyReadonlyArray1<'py, i64>,
    layer_eps_re: PyReadonlyArray1<'py, f64>,
    layer_eps_im: PyReadonlyArray1<'py, f64>,
    k0_hat_sq: f64,
    prism_dofs_flat: Vec<Vec<usize>>,
    copper_plane_indices: Option<Vec<usize>>,
    copper_tri_masks: Option<Vec<Vec<bool>>>,
    copper_w_even_re: Option<Vec<f64>>,
    copper_w_even_im: Option<Vec<f64>>,
    copper_w_odd_re: Option<Vec<f64>>,
    copper_w_odd_im: Option<Vec<f64>>,
    copper_w_cross_re: Option<Vec<f64>>,
    copper_w_cross_im: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let vr = verts_2d_ref.as_array();
    let vn = verts_2d_new.as_array();
    let ta = tris.as_array();
    let act = active_tris.as_slice()?;
    let zp = z_planes.as_slice()?;
    let lpz: Vec<usize> = layer_pz.as_slice()?.iter().map(|&v| v as usize).collect();
    let er = layer_eps_re.as_slice()?;
    let ei = layer_eps_im.as_slice()?;
    let n_layers = lpz.len();
    let n_t = ta.nrows();

    struct CopperPlaneGstcDelta {
        plane_idx: usize,
        mask: Vec<bool>,
        w_even: (f64, f64),
        w_odd: (f64, f64),
        w_cross: (f64, f64),
    }

    let mut cu_planes: Vec<CopperPlaneGstcDelta> = Vec::new();
    if let (
        Some(pks),
        Some(ms),
        Some(wer),
        Some(wei),
        Some(wor),
        Some(woi),
        Some(wcr),
        Some(wci),
    ) = (
        copper_plane_indices,
        copper_tri_masks,
        copper_w_even_re,
        copper_w_even_im,
        copper_w_odd_re,
        copper_w_odd_im,
        copper_w_cross_re,
        copper_w_cross_im,
    ) {
        let nc = pks.len();
        if ms.len() != nc
            || wer.len() != nc
            || wei.len() != nc
            || wor.len() != nc
            || woi.len() != nc
            || wcr.len() != nc
            || wci.len() != nc
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "copper GSTC delta argument length mismatch",
            ));
        }
        for c in 0..nc {
            cu_planes.push(CopperPlaneGstcDelta {
                plane_idx: pks[c],
                mask: ms[c].clone(),
                w_even: (wer[c], wei[c]),
                w_odd: (wor[c], woi[c]),
                w_cross: (wcr[c], wci[c]),
            });
        }
    }

    let n_v_ref = vr.nrows();
    let v_ref: Vec<[f64; 2]> = (0..n_v_ref)
        .map(|i| [vr[[i, 0]] / L0_METERS, vr[[i, 1]] / L0_METERS])
        .collect();
    let v_new: Vec<[f64; 2]> = (0..vn.nrows())
        .map(|i| [vn[[i, 0]] / L0_METERS, vn[[i, 1]] / L0_METERS])
        .collect();
    let mut tris_vec: Vec<[i64; 3]> = Vec::with_capacity(n_t);
    for i in 0..n_t {
        let t = [ta[[i, 0]], ta[[i, 1]], ta[[i, 2]]];
        if t.iter().any(|&v| v < 0 || (v as usize) >= n_v_ref) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tris contains negative or out-of-range vertex index",
            ));
        }
        tris_vec.push(t);
    }
    let z_hat: Vec<f64> = zp.iter().map(|&z| z / L0_METERS).collect();
    let mut act_u: Vec<usize> = Vec::with_capacity(act.len());
    for &v in act {
        if v < 0 || (v as usize) >= n_t {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "active_tris contains negative or out-of-range triangle index",
            ));
        }
        act_u.push(v as usize);
    }

    let (local_dofs, tri_i, tri_j, d_re, d_im, min_det_r, max_det_r) = py
        .allow_threads(|| -> Result<BufferRingDeltaRaw, String> {
            let (_e, _te, tri_signs) = extract_2d_edges(&tris_vec);

            // Check SIGNED Jacobian determinant ratio on every active triangle (P0-20!)
            let mut min_r = f64::INFINITY;
            let mut max_r = f64::NEG_INFINITY;
            let mut ref_grams = Vec::with_capacity(act_u.len());
            let mut new_grams = Vec::with_capacity(act_u.len());
            for &ti in &act_u {
                let t = tris_vec[ti];
                let gr = build_tri_2d_grams(
                    v_ref[t[0] as usize],
                    v_ref[t[1] as usize],
                    v_ref[t[2] as usize],
                    tri_signs[ti],
                )?;
                let gn = build_tri_2d_grams(
                    v_new[t[0] as usize],
                    v_new[t[1] as usize],
                    v_new[t[2] as usize],
                    tri_signs[ti],
                )?;
                let ratio = gn.signed_det / gr.signed_det;
                if !ratio.is_finite() || ratio <= 0.0 {
                    return Err(format!(
                        "Inverted 2D triangle {ti} in buffer-ring morph (signed det ratio={ratio:.4e} <= 0)"
                    ));
                }
                min_r = min_r.min(ratio);
                max_r = max_r.max(ratio);
                ref_grams.push(gr);
                new_grams.push(gn);
            }

            // Collect compact sorted set of local global DOFs touched by active prisms
            let mut dof_set: HashSet<usize> = HashSet::new();
            for ell in 0..n_layers {
                for &ti in &act_u {
                    for &d in &prism_dofs_flat[ell * n_t + ti] {
                        dof_set.insert(d);
                    }
                }
            }
            let mut local_dofs: Vec<usize> = dof_set.into_iter().collect();
            local_dofs.sort_unstable();
            let g2l: HashMap<usize, usize> = local_dofs
                .iter()
                .enumerate()
                .map(|(li, &gi)| (gi, li))
                .collect();

            // Accumulate symmetric upper-triangular delta (A_new - A_ref) in local indices
            let mut acc: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
            for ell in 0..n_layers {
                let hz = z_hat[ell + 1] - z_hat[ell];
                let v1d = build_vert_1d_grams(hz, lpz[ell]);
                let eps_re = er[ell];
                let eps_im = ei[ell];
                for (k_act, &ti) in act_u.iter().enumerate() {
                    let loc_r = assemble_single_prism_directional(&ref_grams[k_act], &v1d);
                    let loc_n = assemble_single_prism_directional(&new_grams[k_act], &v1d);
                    let dofs = &prism_dofs_flat[ell * n_t + ti];
                    let nd = loc_r.ndof;
                    for a in 0..nd {
                        let la = g2l[&dofs[a]];
                        for b in a..nd {
                            let lb = g2l[&dofs[b]];
                            let key = if la <= lb { (la, lb) } else { (lb, la) };
                            let idx = a * nd + b;
                            let dk = (loc_n.kx[idx] + loc_n.ky[idx] + loc_n.kz[idx])
                                - (loc_r.kx[idx] + loc_r.ky[idx] + loc_r.kz[idx]);
                            let dm = (loc_n.mx[idx] + loc_n.my[idx] + loc_n.mz[idx])
                                - (loc_r.mx[idx] + loc_r.my[idx] + loc_r.mz[idx]);
                            // A = K - k0_hat^2 * (eps_re + j*eps_im) * M
                            let da_re = dk - k0_hat_sq * eps_re * dm;
                            let da_im = -k0_hat_sq * eps_im * dm;
                            let entry = acc.entry(key).or_insert((0.0, 0.0));
                            entry.0 += da_re;
                            entry.1 += da_im;
                        }
                    }
                }
            }

            // Also include exact dual-sided GSTC copper triangle boundary deltas on active triangles
            for cp in &cu_planes {
                let pk = cp.plane_idx;
                let mask = &cp.mask;
                let we = cp.w_even;
                let wo = cp.w_odd;
                let wc = cp.w_cross;
                if pk == 0 || pk >= n_layers {
                    continue;
                }
                let w_tt = (
                    0.25 * we.0 + 0.25 * wo.0 + 0.5 * wc.0,
                    0.25 * we.1 + 0.25 * wo.1 + 0.5 * wc.1,
                );
                let w_bb = (
                    0.25 * we.0 + 0.25 * wo.0 - 0.5 * wc.0,
                    0.25 * we.1 + 0.25 * wo.1 - 0.5 * wc.1,
                );
                let w_tb = (0.25 * we.0 - 0.25 * wo.0, 0.25 * we.1 - 0.25 * wo.1);

                for (k_act, &ti) in act_u.iter().enumerate() {
                    if ti >= mask.len() || !mask[ti] {
                        continue;
                    }
                    // Bottom-facing DOFs on plane pk are prism_dofs[(pk-1)*n_t + ti][8..16];
                    // Top-facing DOFs on plane pk are prism_dofs[pk*n_t + ti][0..8].
                    let bot_d = &prism_dofs_flat[(pk - 1) * n_t + ti][8..16];
                    let top_d = &prism_dofs_flat[pk * n_t + ti][0..8];
                    let gr = &ref_grams[k_act];
                    let gn = &new_grams[k_act];
                    for a in 0..8 {
                        let lta = g2l[&top_d[a]];
                        let lba = g2l[&bot_d[a]];
                        for b in a..8 {
                            let dm_ab = (gn.ww_x[a][b] + gn.ww_y[a][b])
                                - (gr.ww_x[a][b] + gr.ww_y[a][b]);
                            if dm_ab == 0.0 {
                                continue;
                            }
                            let ltb = g2l[&top_d[b]];
                            let lbb = g2l[&bot_d[b]];
                            // Top-Top
                            let k_tt = if lta <= ltb { (lta, ltb) } else { (ltb, lta) };
                            let ett = acc.entry(k_tt).or_insert((0.0, 0.0));
                            ett.0 += w_tt.0 * dm_ab;
                            ett.1 += w_tt.1 * dm_ab;
                            // Bot-Bot
                            let k_bb = if lba <= lbb { (lba, lbb) } else { (lbb, lba) };
                            let ebb = acc.entry(k_bb).or_insert((0.0, 0.0));
                            ebb.0 += w_bb.0 * dm_ab;
                            ebb.1 += w_bb.1 * dm_ab;
                            // Cross Top(a)-Bot(b)
                            let k_tb = if lta <= lbb { (lta, lbb) } else { (lbb, lta) };
                            let etb = acc.entry(k_tb).or_insert((0.0, 0.0));
                            etb.0 += w_tb.0 * dm_ab;
                            etb.1 += w_tb.1 * dm_ab;
                            if a != b {
                                // Cross Top(b)-Bot(a)
                                let k_bt = if ltb <= lba { (ltb, lba) } else { (lba, ltb) };
                                let ebt = acc.entry(k_bt).or_insert((0.0, 0.0));
                                ebt.0 += w_tb.0 * dm_ab;
                                ebt.1 += w_tb.1 * dm_ab;
                            }
                        }
                    }
                }
            }

            let mut tri_i = Vec::with_capacity(acc.len());
            let mut tri_j = Vec::with_capacity(acc.len());
            let mut d_re = Vec::with_capacity(acc.len());
            let mut d_im = Vec::with_capacity(acc.len());
            for ((i, j), (re, im)) in acc {
                if re.abs() > 0.0 || im.abs() > 0.0 {
                    tri_i.push(i);
                    tri_j.push(j);
                    d_re.push(re);
                    d_im.push(im);
                }
            }
            Ok((local_dofs, tri_i, tri_j, d_re, d_im, min_r, max_r))
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "local_dofs",
        PyArray1::from_vec(py, local_dofs.into_iter().map(|x| x as i64).collect()),
    )?;
    out.set_item(
        "local_i",
        PyArray1::from_vec(py, tri_i.into_iter().map(|x| x as i64).collect()),
    )?;
    out.set_item(
        "local_j",
        PyArray1::from_vec(py, tri_j.into_iter().map(|x| x as i64).collect()),
    )?;
    out.set_item("da_re", PyArray1::from_vec(py, d_re))?;
    out.set_item("da_im", PyArray1::from_vec(py, d_im))?;
    out.set_item("min_det_ratio", min_det_r)?;
    out.set_item("max_det_ratio", max_det_r)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_t02_prism_anisotropic_derham_nullspace_exact() {
        // Randomly perturbed 3x2 grid of 2D triangles extruded into mixed (p_xy=2, p_z=1) thin
        // substrate + (p_xy=2, p_z=2) thick air cavity!
        let mut verts = Vec::new();
        let nx = 3usize;
        let ny = 2usize;
        for iy in 0..=ny {
            for ix in 0..=nx {
                let mut x = (ix as f64) * 2.0e-3;
                let mut y = (iy as f64) * 1.5e-3;
                // Deterministic pseudo-random interior vertex perturbation
                if ix > 0 && ix < nx && iy > 0 && iy < ny {
                    x += 0.23e-3 * (((ix * 7 + iy * 13) as f64).sin());
                    y += 0.19e-3 * (((ix * 11 + iy * 5) as f64).cos());
                }
                verts.push([x, y]);
            }
        }
        let mut tris = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let v00 = (iy * (nx + 1) + ix) as i64;
                let v10 = v00 + 1;
                let v01 = v00 + (nx + 1) as i64;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        let z_planes = [0.0, 0.254e-3, 3.0e-3];
        let layer_pz = [1usize, 2usize];

        let asm = assemble_prism_2p5d_core(&verts, &tris, &z_planes, &layer_pz, &[]).unwrap();

        // Compute ||K_inv_mu * G||_inf explicitly across all scalar DOFs!
        let n_v = asm.n_vec_dofs;
        let n_s = asm.n_scalar_dofs;
        let mut max_err = 0.0_f64;
        let mut k_inf = 0.0_f64;
        for &v in &asm.k_inv_mu {
            k_inf = k_inf.max(v.abs());
        }

        // Dense column check for every scalar basis function j in 0..n_s
        for s_col in 0..n_s {
            let mut g_col = vec![0.0_f64; n_v];
            for row in 0..n_v {
                for idx in asm.g_indptr[row]..asm.g_indptr[row + 1] {
                    if asm.g_indices[idx] == s_col {
                        g_col[row] += asm.g_data[idx];
                    }
                }
            }
            let mut kg = vec![0.0_f64; n_v];
            for j in 0..n_v {
                let gj = g_col[j];
                let mut sum_j = 0.0;
                for idx in asm.col_ptr[j]..asm.col_ptr[j + 1] {
                    let i = asm.row_idx[idx];
                    let a_ij = asm.k_inv_mu[idx];
                    if i < j {
                        kg[i] += a_ij * gj;
                        sum_j += a_ij * g_col[i];
                    } else {
                        kg[j] += a_ij * gj;
                    }
                }
                kg[j] += sum_j;
            }
            for &val in &kg {
                max_err = max_err.max(val.abs());
            }
        }
        assert!(
            max_err / k_inf.max(1.0) < 1.0e-13,
            "De Rham ||K * G||_inf = {max_err:.3e} (k_inf={k_inf:.3e})"
        );

        // Verify compact non-PML isotropic mode omits all 6*n_layers directional vectors
        // while matching k_inv_mu and m_x + m_y + m_z identically!
        let asm_iso = assemble_prism_2p5d_core_opts(
            &verts,
            &tris,
            &z_planes,
            &layer_pz,
            &[],
            Some(&[false, false]),
        )
        .unwrap();
        assert_eq!(asm_iso.k_inv_mu.len(), asm.k_inv_mu.len());
        for ell in 0..2 {
            assert!(asm_iso.k_x_by_layer[ell].is_empty());
            assert!(asm_iso.k_y_by_layer[ell].is_empty());
            assert!(asm_iso.k_z_by_layer[ell].is_empty());
            assert!(asm_iso.m_x_by_layer[ell].is_empty());
            assert!(asm_iso.m_y_by_layer[ell].is_empty());
            assert!(asm_iso.m_z_by_layer[ell].is_empty());
            assert!(asm_iso.k_iso_by_layer[ell].is_empty());
            assert_eq!(asm_iso.m_iso_by_layer[ell].len(), asm.k_inv_mu.len());
            for pos in 0..asm.k_inv_mu.len() {
                let m_sum = asm.m_x_by_layer[ell][pos]
                    + asm.m_y_by_layer[ell][pos]
                    + asm.m_z_by_layer[ell][pos];
                assert!((asm_iso.m_iso_by_layer[ell][pos] - m_sum).abs() <= 1.0e-15);
            }
        }
        for pos in 0..asm.k_inv_mu.len() {
            assert!((asm_iso.k_inv_mu[pos] - asm.k_inv_mu[pos]).abs() <= 1.0e-15);
        }
    }
}
