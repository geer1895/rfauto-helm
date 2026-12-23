//! Clean-room Apache-2.0 Barrier/Winslow high-order curved P2 tetrahedral snapping & untangling.
//!
//! Zero GPL/LGPL/MPL code or OpenMP:
//! 1. Exact `rayon`-parallel evaluation of 10-node isoparametric P2 tetrahedral Jacobians
//!    `det(J_K(xi_q))` across all 11 Keast degree-4 quadrature points (matching `curved_p2.rs`
//!    and pure-NumPy FP64 golden reference to `<= 1e-13`).
//! 2. Analytic RF surface projection for boundary P2 edge midpoints (circular cylinders along
//!    x/y/z, spheres, tori, plus custom pre-projected target overrides).
//! 3. Three-stage curved untangling pipeline:
//!    (a) Winslow harmonic diffusion of curved boundary displacements into adjacent interior
//!    mid-edge nodes;
//!    (b) Smooth Log-Barrier / Winslow distortion energy minimization via analytical Jacobian
//!    cofactor gradients and Armijo backtracking line search;
//!    (c) Hard per-element safe curvature backoff guarantee ensuring strictly
//!    `min_{K, q in 0..11} det(J_K(xi_q)) > 0` across every tetrahedron and all 11 Keast
//!    quadrature points.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const G_REF: [[f64; 3]; 4] = [
    [-1.0, -1.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

struct Keast11SnapRef {
    dn: [[[f64; 3]; 10]; 11],
}

static KEAST_11_SNAP: OnceLock<Keast11SnapRef> = OnceLock::new();

fn build_keast11_snap_ref() -> Keast11SnapRef {
    let s = (5.0_f64 / 14.0_f64).sqrt();
    let p_hi = 0.25 * (1.0 + s);
    let p_lo = 0.25 * (1.0 - s);
    let a1 = 11.0 / 14.0;
    let b1 = 1.0 / 14.0;
    let pts: [[f64; 4]; 11] = [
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
    let mut dn = [[[0.0f64; 3]; 10]; 11];
    for q in 0..11 {
        let l = pts[q];
        for k in 0..4 {
            let fac = 4.0 * l[k] - 1.0;
            for d in 0..3 {
                dn[q][k][d] = fac * G_REF[k][d];
            }
        }
        for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
            for d in 0..3 {
                dn[q][4 + loc][d] = 4.0 * (l[b] * G_REF[a][d] + l[a] * G_REF[b][d]);
            }
        }
    }
    Keast11SnapRef { dn }
}

#[inline]
fn keast11_snap() -> &'static Keast11SnapRef {
    KEAST_11_SNAP.get_or_init(build_keast11_snap_ref)
}

#[inline]
fn det_and_cofactor_3x3(j: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];
    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);
    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    (det, [[c00, c01, c02], [c10, c11, c12], [c20, c21, c22]])
}

#[inline]
fn eval_tet_jacobian_at_q(
    verts10: &[[f64; 3]],
    nd10: [i64; 10],
    dn_q: &[[f64; 3]; 10],
) -> [[f64; 3]; 3] {
    let mut j = [[0.0f64; 3]; 3];
    for a in 0..10 {
        let p = verts10[nd10[a] as usize];
        let g = dn_q[a];
        j[0][0] += p[0] * g[0];
        j[0][1] += p[0] * g[1];
        j[0][2] += p[0] * g[2];
        j[1][0] += p[1] * g[0];
        j[1][1] += p[1] * g[1];
        j[1][2] += p[1] * g[2];
        j[2][0] += p[2] * g[0];
        j[2][1] += p[2] * g[1];
        j[2][2] += p[2] * g[2];
    }
    j
}

#[inline]
fn eval_tet_linear_det(verts10: &[[f64; 3]], nd10: [i64; 10]) -> f64 {
    let p0 = verts10[nd10[0] as usize];
    let p1 = verts10[nd10[1] as usize];
    let p2 = verts10[nd10[2] as usize];
    let p3 = verts10[nd10[3] as usize];
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let e3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
        - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
        + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
}

/// Evaluate exact `det(J_K(xi_q))` across all 11 Keast quadrature points for every P2 tet.
pub fn eval_curved_p2_jacobians_core(
    verts10: &[[f64; 3]],
    tets10: &[[i64; 10]],
) -> Result<(Vec<[f64; 11]>, f64, usize), String> {
    let n_v = verts10.len();
    for nd in tets10 {
        for &vid in nd {
            if vid < 0 || (vid as usize) >= n_v {
                return Err(format!("P2 tet node index {vid} out of bounds (n_v={n_v})"));
            }
        }
    }
    let kref = keast11_snap();
    let dets: Vec<[f64; 11]> = tets10
        .par_iter()
        .map(|&nd| {
            let mut row = [0.0f64; 11];
            for (q, slot) in row.iter_mut().enumerate() {
                let j = eval_tet_jacobian_at_q(verts10, nd, &kref.dn[q]);
                *slot = det_and_cofactor_3x3(j).0;
            }
            row
        })
        .collect();
    let mut min_det = f64::INFINITY;
    let mut n_invalid = 0usize;
    for row in &dets {
        let mut row_min = f64::INFINITY;
        for &d in row {
            row_min = row_min.min(d);
            min_det = min_det.min(d);
        }
        if row_min <= 0.0 || !row_min.is_finite() {
            n_invalid += 1;
        }
    }
    if dets.is_empty() {
        min_det = 0.0;
    }
    Ok((dets, min_det, n_invalid))
}

/// Analytic curved surface descriptor for P2 boundary mid-edge snapping.
#[derive(Clone, Debug)]
pub enum CurvedSurfaceSpec {
    CylinderZ { cx: f64, cy: f64, r: f64, tol: f64 },
    CylinderY { cx: f64, cz: f64, r: f64, tol: f64 },
    CylinderX { cy: f64, cz: f64, r: f64, tol: f64 },
    Sphere { cx: f64, cy: f64, cz: f64, r: f64, tol: f64 },
    TorusZ { cx: f64, cy: f64, cz: f64, major_r: f64, minor_r: f64, tol: f64 },
}

impl CurvedSurfaceSpec {
    fn is_on_surface(&self, p: [f64; 3]) -> bool {
        match *self {
            Self::CylinderZ { cx, cy, r, tol } => {
                let rho = (p[0] - cx).hypot(p[1] - cy);
                (rho - r).abs() <= tol
            }
            Self::CylinderY { cx, cz, r, tol } => {
                let rho = (p[0] - cx).hypot(p[2] - cz);
                (rho - r).abs() <= tol
            }
            Self::CylinderX { cy, cz, r, tol } => {
                let rho = (p[1] - cy).hypot(p[2] - cz);
                (rho - r).abs() <= tol
            }
            Self::Sphere { cx, cy, cz, r, tol } => {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                let dz = p[2] - cz;
                let rho = (dx * dx + dy * dy + dz * dz).sqrt();
                (rho - r).abs() <= tol
            }
            Self::TorusZ {
                cx,
                cy,
                cz,
                major_r,
                minor_r,
                tol,
            } => {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                let dz = p[2] - cz;
                let rho = dx.hypot(dy);
                if rho <= 1e-18 {
                    return false;
                }
                let qx = cx + dx * (major_r / rho);
                let qy = cy + dy * (major_r / rho);
                let dist = ((p[0] - qx).powi(2) + (p[1] - qy).powi(2) + dz * dz).sqrt();
                (dist - minor_r).abs() <= tol
            }
        }
    }

    fn project_unconditional(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        match *self {
            Self::CylinderZ { cx, cy, r, .. } => {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                let rho = dx.hypot(dy);
                if rho > 1e-18 {
                    let s = r / rho;
                    Some([cx + dx * s, cy + dy * s, p[2]])
                } else {
                    None
                }
            }
            Self::CylinderY { cx, cz, r, .. } => {
                let dx = p[0] - cx;
                let dz = p[2] - cz;
                let rho = dx.hypot(dz);
                if rho > 1e-18 {
                    let s = r / rho;
                    Some([cx + dx * s, p[1], cz + dz * s])
                } else {
                    None
                }
            }
            Self::CylinderX { cy, cz, r, .. } => {
                let dy = p[1] - cy;
                let dz = p[2] - cz;
                let rho = dy.hypot(dz);
                if rho > 1e-18 {
                    let s = r / rho;
                    Some([p[0], cy + dy * s, cz + dz * s])
                } else {
                    None
                }
            }
            Self::Sphere { cx, cy, cz, r, .. } => {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                let dz = p[2] - cz;
                let rho = (dx * dx + dy * dy + dz * dz).sqrt();
                if rho > 1e-18 {
                    let s = r / rho;
                    Some([cx + dx * s, cy + dy * s, cz + dz * s])
                } else {
                    None
                }
            }
            Self::TorusZ {
                cx,
                cy,
                cz,
                major_r,
                minor_r,
                ..
            } => {
                let dx = p[0] - cx;
                let dy = p[1] - cy;
                let dz = p[2] - cz;
                let rho = dx.hypot(dy);
                if rho <= 1e-18 {
                    return None;
                }
                let qx = cx + dx * (major_r / rho);
                let qy = cy + dy * (major_r / rho);
                let rx = p[0] - qx;
                let ry = p[1] - qy;
                let dist = (rx * rx + ry * ry + dz * dz).sqrt();
                if dist > 1e-18 {
                    let s = minor_r / dist;
                    Some([qx + rx * s, qy + ry * s, cz + dz * s])
                } else {
                    None
                }
            }
        }
    }

    fn project_edge_mid(&self, pu: [f64; 3], pv: [f64; 3], pm: [f64; 3]) -> Option<[f64; 3]> {
        if self.is_on_surface(pu) && self.is_on_surface(pv) {
            self.project_unconditional(pm)
        } else {
            None
        }
    }
}

/// Evaluate regularized Log-Barrier + Winslow distortion energy and gradient on one curved tet.
fn tet_barrier_energy_and_grad(
    verts10: &[[f64; 3]],
    nd10: [i64; 10],
    j_lin_det: f64,
    delta: f64,
    beta: f64,
    target_node: usize,
) -> (f64, [f64; 3]) {
    let kref = keast11_snap();
    let j_ref = j_lin_det.abs().max(1e-36);
    let mut energy = 0.0f64;
    let mut grad = [0.0f64; 3];
    let local_idx = nd10.iter().position(|&id| id as usize == target_node);

    for dn_q in &kref.dn {
        let j = eval_tet_jacobian_at_q(verts10, nd10, dn_q);
        let (det, cof) = det_and_cofactor_3x3(j);
        let frob2 = j[0][0] * j[0][0]
            + j[0][1] * j[0][1]
            + j[0][2] * j[0][2]
            + j[1][0] * j[1][0]
            + j[1][1] * j[1][1]
            + j[1][2] * j[1][2]
            + j[2][0] * j[2][0]
            + j[2][1] * j[2][1]
            + j[2][2] * j[2][2];

        // Smooth Garanzha-Kaporin positive barrier sigma(det) = 0.5 * (det + sqrt(det^2 + 4*delta^2))
        let root = (det * det + 4.0 * delta * delta).sqrt();
        let sig = (0.5 * (det + root)).max(1e-36);
        let dsig_ddet = 0.5 * (1.0 + det / root);
        let sig_23 = sig.powf(2.0 / 3.0);

        let shape_term = frob2 / (3.0 * sig_23);
        let barrier_term = -beta * (sig / j_ref).ln();
        energy += shape_term + barrier_term;

        if let Some(a) = local_idx {
            let dphi_dfrob2 = 1.0 / (3.0 * sig_23);
            let dphi_dsig = -(2.0 / 9.0) * frob2 / (sig * sig_23) - beta / sig;
            let dphi_ddet = dphi_dsig * dsig_ddet;
            let g_a = dn_q[a];
            for row in 0..3 {
                let mut gr = 0.0;
                for col in 0..3 {
                    let dphi_dj = 2.0 * dphi_dfrob2 * j[row][col] + dphi_ddet * cof[row][col];
                    gr += dphi_dj * g_a[col];
                }
                grad[row] += gr;
            }
        }
    }
    (energy, grad)
}

/// Output of `snap_and_untangle_curved_p2_core`.
pub struct CurvedSnapResult {
    pub verts10: Vec<[f64; 3]>,
    pub n_snapped_nodes: usize,
    pub n_invalid_before_untangle: usize,
    pub n_invalid_after_untangle: usize,
    pub min_det_before: f64,
    pub min_det_after: f64,
    pub n_winslow_iters: usize,
    pub n_barrier_iters: usize,
    pub n_backoff_tets: usize,
    pub min_backoff_alpha: f64,
}

/// Snap P2 boundary edge midpoints onto curved surfaces & untangle via Winslow + Log-Barrier.
#[allow(clippy::too_many_arguments)]
pub fn snap_and_untangle_curved_p2_core(
    verts10_in: &[[f64; 3]],
    tets10: &[[i64; 10]],
    surfaces: &[CurvedSurfaceSpec],
    custom_targets: Option<&[(usize, [f64; 3])]>,
    winslow_iters: usize,
    barrier_iters: usize,
    min_det_ratio: f64,
) -> Result<CurvedSnapResult, String> {
    if verts10_in.is_empty() || tets10.is_empty() {
        return Err("Empty P2 mesh passed to curved_snap".into());
    }
    let n_v = verts10_in.len();

    // Identify corner vertices (indices appearing in tets10[:, 0..4]) vs mid-edge nodes (4..10)
    let mut is_corner = vec![false; n_v];
    let mut node_to_tets: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    let mut tet_lin_dets = Vec::with_capacity(tets10.len());
    let mut mid_endpoints: HashMap<usize, (usize, usize)> = HashMap::new();

    for (e, &nd) in tets10.iter().enumerate() {
        tet_lin_dets.push(eval_tet_linear_det(verts10_in, nd));
        for k in 0..4 {
            is_corner[nd[k] as usize] = true;
        }
        for &vid in &nd {
            node_to_tets[vid as usize].push(e);
        }
        for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
            mid_endpoints
                .entry(nd[4 + loc] as usize)
                .or_insert((nd[a] as usize, nd[b] as usize));
        }
    }

    // Build straight-edge baseline position for every mid-edge node
    let mut lin_verts = verts10_in.to_vec();
    for (&mid_id, &(u, v)) in &mid_endpoints {
        let pu = verts10_in[u];
        let pv = verts10_in[v];
        lin_verts[mid_id] = [
            0.5 * (pu[0] + pv[0]),
            0.5 * (pu[1] + pv[1]),
            0.5 * (pu[2] + pv[2]),
        ];
    }

    // Identify boundary faces -> boundary nodes (only boundary mid-edge nodes are snapped)
    let mut face_cnt: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(tets10.len() * 2);
    for &nd in tets10 {
        for &(a, b, c) in &[(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)] {
            let mut f = [nd[a], nd[b], nd[c]];
            f.sort_unstable();
            *face_cnt.entry((f[0], f[1], f[2])).or_insert(0) += 1;
        }
    }
    let mut is_boundary_node = vec![false; n_v];
    const FACE_MID_LOCAL: [[usize; 3]; 4] = [[4, 5, 7], [4, 6, 8], [5, 6, 9], [7, 8, 9]];
    const LOCAL_F: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    for &nd in tets10 {
        for (fi, &(a, b, c)) in LOCAL_F.iter().enumerate() {
            let mut f = [nd[a], nd[b], nd[c]];
            f.sort_unstable();
            if face_cnt.get(&(f[0], f[1], f[2])).copied().unwrap_or(0) == 1 {
                is_boundary_node[nd[a] as usize] = true;
                is_boundary_node[nd[b] as usize] = true;
                is_boundary_node[nd[c] as usize] = true;
                for &ml in &FACE_MID_LOCAL[fi] {
                    is_boundary_node[nd[ml] as usize] = true;
                }
            }
        }
    }

    // Step 1: Project boundary mid-edge nodes onto analytic curved surfaces / custom targets
    let mut verts = verts10_in.to_vec();
    let mut snapped_set: HashSet<usize> = HashSet::new();
    for i in 0..n_v {
        if is_corner[i] || !is_boundary_node[i] {
            continue;
        }
        if let Some(&(u, v)) = mid_endpoints.get(&i) {
            let pu = verts10_in[u];
            let pv = verts10_in[v];
            for surf in surfaces {
                if let Some(proj) = surf.project_edge_mid(pu, pv, verts[i]) {
                    verts[i] = proj;
                    snapped_set.insert(i);
                    break;
                }
            }
        }
    }
    if let Some(targets) = custom_targets {
        for &(nid, pos) in targets {
            if nid < n_v {
                verts[nid] = pos;
                snapped_set.insert(nid);
            }
        }
    }

    // Measure curved Jacobian validity immediately after raw boundary projection (before untangling)
    let (_, min_det_before, n_invalid_before) = eval_curved_p2_jacobians_core(&verts, tets10)?;

    // Build 10-node adjacency graph for Winslow harmonic diffusion of boundary curvature
    let mut neighbors: Vec<HashSet<usize>> = vec![HashSet::new(); n_v];
    for &nd in tets10 {
        for i in 0..10 {
            let ui = nd[i] as usize;
            for &vj in nd.iter().skip(i + 1) {
                let uj = vj as usize;
                neighbors[ui].insert(uj);
                neighbors[uj].insert(ui);
            }
        }
    }

    // Step 2: Winslow harmonic relaxation of displacements on strictly interior mid-edge nodes
    let mut disp: Vec<[f64; 3]> = (0..n_v)
        .map(|i| {
            [
                verts[i][0] - lin_verts[i][0],
                verts[i][1] - lin_verts[i][1],
                verts[i][2] - lin_verts[i][2],
            ]
        })
        .collect();

    let mut actual_winslow = 0usize;
    if n_invalid_before > 0 || !snapped_set.is_empty() {
        for _ in 0..winslow_iters {
            let prev = disp.clone();
            let mut max_chg = 0.0f64;
            for i in 0..n_v {
                // Only diffuse into free interior mid-edge nodes (corners & boundary nodes stay exact!)
                if is_corner[i] || is_boundary_node[i] || snapped_set.contains(&i) {
                    continue;
                }
                let nbs = &neighbors[i];
                if nbs.is_empty() {
                    continue;
                }
                let inv_deg = 1.0 / (nbs.len() as f64);
                let mut avg = [0.0f64; 3];
                for &nb in nbs {
                    avg[0] += prev[nb][0] * inv_deg;
                    avg[1] += prev[nb][1] * inv_deg;
                    avg[2] += prev[nb][2] * inv_deg;
                }
                let upd = [
                    0.5 * prev[i][0] + 0.5 * avg[0],
                    0.5 * prev[i][1] + 0.5 * avg[1],
                    0.5 * prev[i][2] + 0.5 * avg[2],
                ];
                let chg = ((upd[0] - prev[i][0]).powi(2)
                    + (upd[1] - prev[i][1]).powi(2)
                    + (upd[2] - prev[i][2]).powi(2))
                .sqrt();
                max_chg = max_chg.max(chg);
                disp[i] = upd;
            }
            actual_winslow += 1;
            if max_chg <= 1e-14 {
                break;
            }
        }
        for i in 0..n_v {
            if !is_corner[i] && !is_boundary_node[i] && !snapped_set.contains(&i) {
                verts[i] = [
                    lin_verts[i][0] + disp[i][0],
                    lin_verts[i][1] + disp[i][1],
                    lin_verts[i][2] + disp[i][2],
                ];
            }
        }
    }

    // Step 3: Smooth Log-Barrier + Winslow energy untangling on free interior nodes incident to bad tets
    let mut actual_barrier = 0usize;
    let ratio_req = min_det_ratio.clamp(1e-4, 0.25);
    let beta = 1.0_f64;

    for _it in 0..barrier_iters {
        let (dets_now, _, n_bad_now) = eval_curved_p2_jacobians_core(&verts, tets10)?;
        if n_bad_now == 0 {
            break;
        }
        // Collect all free interior nodes (interior mid-edge + interior vertices) touching invalid tets
        let mut active_nodes: HashSet<usize> = HashSet::new();
        for (e, row) in dets_now.iter().enumerate() {
            let min_q = row.iter().copied().fold(f64::INFINITY, f64::min);
            if min_q <= ratio_req * tet_lin_dets[e].abs() {
                for &vid in &tets10[e] {
                    let u = vid as usize;
                    if !is_boundary_node[u] && !snapped_set.contains(&u) {
                        active_nodes.insert(u);
                    }
                }
            }
        }
        if active_nodes.is_empty() {
            break;
        }
        let mut sorted_nodes: Vec<usize> = active_nodes.into_iter().collect();
        sorted_nodes.sort_unstable();
        actual_barrier += 1;

        for u in sorted_nodes {
            let inc = &node_to_tets[u];
            let mut min_d_local = f64::INFINITY;
            let mut scale_j = 0.0f64;
            for &e in inc {
                scale_j = scale_j.max(tet_lin_dets[e].abs());
                for &d in &dets_now[e] {
                    min_d_local = min_d_local.min(d);
                }
            }
            let delta = if min_d_local <= 0.0 {
                ((-min_d_local) + 0.05 * scale_j).max(1e-18)
            } else {
                (0.02 * scale_j).max(1e-18)
            };

            let mut e_cur = 0.0;
            let mut g_tot = [0.0f64; 3];
            for &e in inc {
                let (ek, gk) =
                    tet_barrier_energy_and_grad(&verts, tets10[e], tet_lin_dets[e], delta, beta, u);
                e_cur += ek;
                g_tot[0] += gk[0];
                g_tot[1] += gk[1];
                g_tot[2] += gk[2];
            }
            let g_norm = (g_tot[0] * g_tot[0] + g_tot[1] * g_tot[1] + g_tot[2] * g_tot[2]).sqrt();
            if g_norm <= 1e-30 {
                continue;
            }
            let char_len = scale_j.cbrt().max(1e-9);
            let dir = [-g_tot[0] / g_norm, -g_tot[1] / g_norm, -g_tot[2] / g_norm];
            let orig_u = verts[u];

            // Backtracking line search
            let mut step = 0.15 * char_len;
            for _ls in 0..10 {
                verts[u] = [
                    orig_u[0] + step * dir[0],
                    orig_u[1] + step * dir[1],
                    orig_u[2] + step * dir[2],
                ];
                let mut e_try = 0.0;
                for &e in inc {
                    let (ek, _) = tet_barrier_energy_and_grad(
                        &verts,
                        tets10[e],
                        tet_lin_dets[e],
                        delta,
                        beta,
                        u,
                    );
                    e_try += ek;
                }
                if e_try < e_cur {
                    break;
                }
                step *= 0.5;
                verts[u] = orig_u;
            }
        }
    }

    // Step 4: Multi-pass per-element safe curvature backoff guarantee so EVERY tet has det > 0
    // at all 11 Keast pts even when neighboring tets share displaced mid-edge nodes.
    let mut n_backoff_tets = 0usize;
    let mut min_backoff_alpha = 1.0_f64;
    let kref = keast11_snap();
    for _pass in 0..8 {
        let mut pass_backoffs = 0usize;
        for (e, &nd) in tets10.iter().enumerate() {
            let req_det = (ratio_req * tet_lin_dets[e].abs()).max(1e-30);
            let min_q_now = (0..11)
                .map(|q| det_and_cofactor_3x3(eval_tet_jacobian_at_q(&verts, nd, &kref.dn[q])).0)
                .fold(f64::INFINITY, f64::min);
            if min_q_now > req_det {
                continue;
            }
            // Binary-search max safe alpha in [0, 1] scaling this tet's mid-edge displacements
            let orig_mids: [[f64; 3]; 6] = [
                verts[nd[4] as usize],
                verts[nd[5] as usize],
                verts[nd[6] as usize],
                verts[nd[7] as usize],
                verts[nd[8] as usize],
                verts[nd[9] as usize],
            ];
            let mut lo_a = 0.0_f64;
            let mut hi_a = 1.0_f64;
            for _ in 0..24 {
                let mid_a = 0.5 * (lo_a + hi_a);
                for loc in 0..6 {
                    let id = nd[4 + loc] as usize;
                    verts[id] = [
                        lin_verts[id][0] + mid_a * (orig_mids[loc][0] - lin_verts[id][0]),
                        lin_verts[id][1] + mid_a * (orig_mids[loc][1] - lin_verts[id][1]),
                        lin_verts[id][2] + mid_a * (orig_mids[loc][2] - lin_verts[id][2]),
                    ];
                }
                let min_q_try = (0..11)
                    .map(|q| {
                        det_and_cofactor_3x3(eval_tet_jacobian_at_q(&verts, nd, &kref.dn[q])).0
                    })
                    .fold(f64::INFINITY, f64::min);
                if min_q_try > req_det {
                    lo_a = mid_a;
                } else {
                    hi_a = mid_a;
                }
            }
            for loc in 0..6 {
                let id = nd[4 + loc] as usize;
                verts[id] = [
                    lin_verts[id][0] + lo_a * (orig_mids[loc][0] - lin_verts[id][0]),
                    lin_verts[id][1] + lo_a * (orig_mids[loc][1] - lin_verts[id][1]),
                    lin_verts[id][2] + lo_a * (orig_mids[loc][2] - lin_verts[id][2]),
                ];
            }
            pass_backoffs += 1;
            n_backoff_tets += 1;
            min_backoff_alpha = min_backoff_alpha.min(lo_a);
        }
        if pass_backoffs == 0 {
            break;
        }
    }

    let (_, min_det_after, n_invalid_after) = eval_curved_p2_jacobians_core(&verts, tets10)?;

    Ok(CurvedSnapResult {
        verts10: verts,
        n_snapped_nodes: snapped_set.len(),
        n_invalid_before_untangle: n_invalid_before,
        n_invalid_after_untangle: n_invalid_after,
        min_det_before,
        min_det_after,
        n_winslow_iters: actual_winslow,
        n_barrier_iters: actual_barrier,
        n_backoff_tets,
        min_backoff_alpha,
    })
}

/// Evaluate exact 10-node P2 Jacobian determinants at all 11 Keast points (`rayon`).
#[pyfunction]
pub fn eval_curved_p2_jacobians_rs<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = verts10.as_array();
    let t_a = tets10.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 10 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected verts10 (Nv, 3) and tets10 (Nt, 10)",
        ));
    }
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let t_vec: Vec<[i64; 10]> = (0..t_a.nrows())
        .map(|i| {
            [
                t_a[[i, 0]],
                t_a[[i, 1]],
                t_a[[i, 2]],
                t_a[[i, 3]],
                t_a[[i, 4]],
                t_a[[i, 5]],
                t_a[[i, 6]],
                t_a[[i, 7]],
                t_a[[i, 8]],
                t_a[[i, 9]],
            ]
        })
        .collect();

    let (dets, min_det, n_invalid) = py
        .allow_threads(|| eval_curved_p2_jacobians_core(&v_vec, &t_vec))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n_t = dets.len();
    let flat: Vec<f64> = dets.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("dets", PyArray1::from_vec(py, flat).reshape([n_t, 11])?)?;
    out.set_item("min_det", min_det)?;
    out.set_item("n_invalid_curved_tets", n_invalid)?;
    Ok(out)
}

/// Snap curved P2 boundary mid-edge nodes & untangle via Winslow + Log-Barrier.
///
/// `surface_specs` is a list of tuples `(kind, params)` where:
/// - `("cylinder_z", [cx, cy, r, tol])`
/// - `("cylinder_y", [cx, cz, r, tol])`
/// - `("cylinder_x", [cy, cz, r, tol])`
/// - `("sphere", [cx, cy, cz, r, tol])`
/// - `("torus_z", [cx, cy, cz, major_r, minor_r, tol])`
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    verts10,
    tets10,
    surface_specs,
    custom_target_ids = None,
    custom_target_coords = None,
    winslow_iters = 10,
    barrier_iters = 20,
    min_det_ratio = 0.01,
))]
pub fn snap_and_untangle_curved_p2_rs<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    surface_specs: Vec<(String, Vec<f64>)>,
    custom_target_ids: Option<PyReadonlyArray1<'py, i64>>,
    custom_target_coords: Option<PyReadonlyArray2<'py, f64>>,
    winslow_iters: usize,
    barrier_iters: usize,
    min_det_ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = verts10.as_array();
    let t_a = tets10.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 10 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected verts10 (Nv, 3) and tets10 (Nt, 10)",
        ));
    }
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let t_vec: Vec<[i64; 10]> = (0..t_a.nrows())
        .map(|i| {
            [
                t_a[[i, 0]],
                t_a[[i, 1]],
                t_a[[i, 2]],
                t_a[[i, 3]],
                t_a[[i, 4]],
                t_a[[i, 5]],
                t_a[[i, 6]],
                t_a[[i, 7]],
                t_a[[i, 8]],
                t_a[[i, 9]],
            ]
        })
        .collect();

    let mut specs = Vec::with_capacity(surface_specs.len());
    for (kind, params) in surface_specs {
        let sp = match kind.as_str() {
            "cylinder_z" if params.len() >= 4 => CurvedSurfaceSpec::CylinderZ {
                cx: params[0],
                cy: params[1],
                r: params[2],
                tol: params[3],
            },
            "cylinder_y" if params.len() >= 4 => CurvedSurfaceSpec::CylinderY {
                cx: params[0],
                cz: params[1],
                r: params[2],
                tol: params[3],
            },
            "cylinder_x" if params.len() >= 4 => CurvedSurfaceSpec::CylinderX {
                cy: params[0],
                cz: params[1],
                r: params[2],
                tol: params[3],
            },
            "sphere" if params.len() >= 5 => CurvedSurfaceSpec::Sphere {
                cx: params[0],
                cy: params[1],
                cz: params[2],
                r: params[3],
                tol: params[4],
            },
            "torus_z" if params.len() >= 6 => CurvedSurfaceSpec::TorusZ {
                cx: params[0],
                cy: params[1],
                cz: params[2],
                major_r: params[3],
                minor_r: params[4],
                tol: params[5],
            },
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid curved surface spec ({kind:?}, len={})",
                    params.len()
                )));
            }
        };
        specs.push(sp);
    }

    let custom_vec: Option<Vec<(usize, [f64; 3])>> = match (custom_target_ids, custom_target_coords) {
        (Some(ids), Some(coords)) => {
            let ids_s = ids.as_slice()?;
            let c_a = coords.as_array();
            if c_a.ncols() != 3 || c_a.nrows() != ids_s.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "custom_target_coords shape must match (len(custom_target_ids), 3)",
                ));
            }
            Some(
                ids_s
                    .iter()
                    .enumerate()
                    .map(|(i, &id)| (id as usize, [c_a[[i, 0]], c_a[[i, 1]], c_a[[i, 2]]]))
                    .collect(),
            )
        }
        _ => None,
    };

    let res = py
        .allow_threads(|| {
            snap_and_untangle_curved_p2_core(
                &v_vec,
                &t_vec,
                &specs,
                custom_vec.as_deref(),
                winslow_iters,
                barrier_iters,
                min_det_ratio,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = res.verts10.len();
    let v_flat: Vec<f64> = res.verts10.into_iter().flatten().collect();
    let out = PyDict::new(py);
    out.set_item("verts10", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("n_snapped_nodes", res.n_snapped_nodes)?;
    out.set_item("n_invalid_before_untangle", res.n_invalid_before_untangle)?;
    out.set_item("n_invalid_after_untangle", res.n_invalid_after_untangle)?;
    out.set_item("min_det_before", res.min_det_before)?;
    out.set_item("min_det_after", res.min_det_after)?;
    out.set_item("n_winslow_iters", res.n_winslow_iters)?;
    out.set_item("n_barrier_iters", res.n_barrier_iters)?;
    out.set_item("n_backoff_tets", res.n_backoff_tets)?;
    out.set_item("min_backoff_alpha", res.min_backoff_alpha)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_curved_snap_untangles_deliberately_tangled_p2_tet() {
        // Single linear unit tet upgraded to P2, then deliberately push an edge midpoint far inward
        // so Keast Jacobian goes negative, and verify Winslow/Barrier/Backoff restores det > 0.
        let v4 = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut verts10 = vec![
            v4[0],
            v4[1],
            v4[2],
            v4[3],
            [0.5, 0.0, 0.0], // m01
            [0.0, 0.5, 0.0], // m02
            [0.0, 0.0, 0.5], // m03
            [0.5, 0.5, 0.0], // m12
            [0.5, 0.0, 0.5], // m13
            [0.0, 0.5, 0.5], // m23
        ];
        let tets10 = vec![[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]];
        // Sanity: affine P2 tet has det == 1.0 at all 11 Keast points
        let (dets0, min0, inv0) = eval_curved_p2_jacobians_core(&verts10, &tets10).unwrap();
        assert_eq!(inv0, 0);
        assert!((min0 - 1.0).abs() < 1e-14);
        assert!(dets0[0].iter().all(|&d| (d - 1.0).abs() < 1e-14));

        // Now push m12 (node 7) drastically past origin to force inverted Keast points
        let bad_target = vec![(7usize, [-0.6, -0.6, 0.0])];
        let res = snap_and_untangle_curved_p2_core(
            &verts10,
            &tets10,
            &[],
            Some(&bad_target),
            6,
            12,
            0.05,
        )
        .unwrap();
        assert!(res.n_invalid_before_untangle > 0);
        assert_eq!(res.n_invalid_after_untangle, 0);
        assert!(res.min_det_after > 0.0);
        verts10 = res.verts10;
        let (_, min_check, inv_check) = eval_curved_p2_jacobians_core(&verts10, &tets10).unwrap();
        assert_eq!(inv_check, 0);
        assert!(min_check > 0.0);
    }
}
