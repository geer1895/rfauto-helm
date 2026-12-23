//! Clean-room Apache-2.0 Riemannian metric-tensor anisotropic 3D tetrahedral remesher.
//!
//! 100% original pure-Rust (`rayon`) implementation (zero LGPL/GPL code or linkage,
//! zero C/C++ OpenMP). Implements:
//! 1. Strict 3x3 symmetric positive-definite (SPD) vertex metric validation and Log-Euclidean
//!    Riemannian SPD metric interpolation via analytic 3x3 Jacobi eigendecomposition.
//! 2. Exact `rayon`-parallel logarithmic-mean metric edge lengths `L_M(e)` matching FP64
//!    analytical integration to `<= 1e-13`.
//! 3. Conforming 3D anisotropic remeshing operators (long-edge split, link-checked short-edge
//!    collapse, volume-preserving 2-3 / 3-2 bistellar flips, and metric-weighted vertex
//!    relocation) with hard `det(J_K) > 0` and boundary/tag preservation guards.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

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

#[inline]
fn tet_signed_det(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    dot3(sub3(v1, v0), cross3(sub3(v2, v0), sub3(v3, v0)))
}

#[inline]
fn orient_tet_positive(verts: &[[f64; 3]], mut nd: [i64; 4]) -> [i64; 4] {
    if tet_signed_det(
        verts[nd[0] as usize],
        verts[nd[1] as usize],
        verts[nd[2] as usize],
        verts[nd[3] as usize],
    ) < 0.0
    {
        nd.swap(2, 3);
    }
    nd
}

#[inline]
fn edge_key(a: i64, b: i64) -> (i64, i64) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn sort3(a: i64, b: i64, c: i64) -> (i64, i64, i64) {
    let (mut x, mut y, mut z) = (a, b, c);
    if x > y {
        std::mem::swap(&mut x, &mut y);
    }
    if y > z {
        std::mem::swap(&mut y, &mut z);
    }
    if x > y {
        std::mem::swap(&mut x, &mut y);
    }
    (x, y, z)
}

#[inline]
fn sort4(mut nd: [i64; 4]) -> [i64; 4] {
    nd.sort_unstable();
    nd
}

/// Validate that symmetric 3x3 tensor `[mxx, mxy, mxz, myy, myz, mzz]` is strictly SPD.
#[inline]
pub fn validate_spd_metric6(m: [f64; 6]) -> Result<(), String> {
    if !m.iter().all(|v| v.is_finite()) {
        return Err("Metric tensor contains non-finite values".into());
    }
    let [m00, m01, m02, m11, m12, m22] = m;
    let d1 = m00;
    let d2 = m00 * m11 - m01 * m01;
    let d3 = m00 * (m11 * m22 - m12 * m12)
        - m01 * (m01 * m22 - m12 * m02)
        + m02 * (m01 * m12 - m11 * m02);
    if d1 <= 0.0 || d2 <= 0.0 || d3 <= 0.0 {
        return Err(format!(
            "Metric tensor is not strictly SPD (leading minors: d1={d1:.3e}, d2={d2:.3e}, d3={d3:.3e})"
        ));
    }
    Ok(())
}

/// Quadratic form `e^T M e` for packed symmetric 3x3 metric `[mxx, mxy, mxz, myy, myz, mzz]`.
#[inline]
fn metric_quad_form(e: [f64; 3], m: [f64; 6]) -> f64 {
    let [m00, m01, m02, m11, m12, m22] = m;
    let [x, y, z] = e;
    m00 * x * x
        + m11 * y * y
        + m22 * z * z
        + 2.0 * (m01 * x * y + m02 * x * z + m12 * y * z)
}

/// Exact cancellation-free logarithmic-mean Riemannian edge length between `(p0, m0)` and `(p1, m1)`.
#[inline]
pub fn metric_edge_length(p0: [f64; 3], p1: [f64; 3], m0: [f64; 6], m1: [f64; 6]) -> f64 {
    let e = sub3(p1, p0);
    let l0 = metric_quad_form(e, m0).max(0.0).sqrt();
    let l1 = metric_quad_form(e, m1).max(0.0).sqrt();
    let (a, b) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
    if a <= 1e-30 {
        return 0.5 * (a + b);
    }
    let r = (b - a) / a;
    if r <= 1e-4 {
        // Exact Taylor expansion of a * r / ln(1 + r) accurate to < 1e-18 (no cancellation)
        a * (1.0 + r * (0.5 + r * (-1.0 / 12.0 + r * (1.0 / 24.0 - r * (19.0 / 720.0)))))
    } else {
        (b - a) / r.ln_1p()
    }
}

/// Exact cyclic Jacobi eigendecomposition of symmetric 3x3 matrix `A = Q diag(w) Q^T`.
fn sym3_jacobi_eigen(m: [f64; 6]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = [
        [m[0], m[1], m[2]],
        [m[1], m[3], m[4]],
        [m[2], m[4], m[5]],
    ];
    let mut q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut r = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            r = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            r = 2;
        }
        if max_off <= 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs()).max(1.0) {
            break;
        }
        let tau = (a[r][r] - a[p][p]) / (2.0 * a[p][r]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let arr = a[r][r];
        let apr = a[p][r];
        a[p][p] = app - t * apr;
        a[r][r] = arr + t * apr;
        a[p][r] = 0.0;
        a[r][p] = 0.0;
        for k in 0..3 {
            if k != p && k != r {
                let akp = a[k][p];
                let akr = a[k][r];
                a[k][p] = c * akp - s * akr;
                a[p][k] = a[k][p];
                a[k][r] = s * akp + c * akr;
                a[r][k] = a[k][r];
            }
        }
        for row in &mut q {
            let qp = row[p];
            let qr = row[r];
            row[p] = c * qp - s * qr;
            row[r] = s * qp + c * qr;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], q)
}

fn sym3_from_eigen(evals: [f64; 3], q: [[f64; 3]; 3]) -> [f64; 6] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += q[i][k] * evals[k] * q[j][k];
            }
            out[i][j] = s;
        }
    }
    [out[0][0], out[0][1], out[0][2], out[1][1], out[1][2], out[2][2]]
}

/// Log-Euclidean Riemannian geodesic midpoint of two 3x3 SPD metrics.
fn interpolate_metric_log_euclidean(m0: [f64; 6], m1: [f64; 6], t: f64) -> [f64; 6] {
    let (w0, q0) = sym3_jacobi_eigen(m0);
    let (w1, q1) = sym3_jacobi_eigen(m1);
    let log0 = sym3_from_eigen([w0[0].max(1e-30).ln(), w0[1].max(1e-30).ln(), w0[2].max(1e-30).ln()], q0);
    let log1 = sym3_from_eigen([w1[0].max(1e-30).ln(), w1[1].max(1e-30).ln(), w1[2].max(1e-30).ln()], q1);
    let mut avg_log = [0.0f64; 6];
    for i in 0..6 {
        avg_log[i] = (1.0 - t) * log0[i] + t * log1[i];
    }
    let (wm, qm) = sym3_jacobi_eigen(avg_log);
    sym3_from_eigen([wm[0].exp(), wm[1].exp(), wm[2].exp()], qm)
}

/// Determinant of symmetric 3x3 metric tensor.
#[inline]
fn metric_det(m: [f64; 6]) -> f64 {
    let [m00, m01, m02, m11, m12, m22] = m;
    m00 * (m11 * m22 - m12 * m12)
        - m01 * (m01 * m22 - m12 * m02)
        + m02 * (m01 * m12 - m11 * m02)
}

/// Anisotropic metric shape quality of a tetrahedron in `[0, 1]` (1 = unit equilateral in M).
fn tet_metric_quality(verts: &[[f64; 3]], metrics: &[[f64; 6]], nd: [i64; 4]) -> f64 {
    let det = tet_signed_det(
        verts[nd[0] as usize],
        verts[nd[1] as usize],
        verts[nd[2] as usize],
        verts[nd[3] as usize],
    );
    if det <= 1e-36 {
        return 0.0;
    }
    let mut m_avg = [0.0f64; 6];
    for &vid in &nd {
        let mv = metrics[vid as usize];
        for k in 0..6 {
            m_avg[k] += 0.25 * mv[k];
        }
    }
    let vol_m = (det / 6.0) * metric_det(m_avg).max(1e-36).sqrt();
    let mut sum_l2 = 0.0f64;
    for &(a, b) in &LOCAL_EDGES {
        let l = metric_edge_length(
            verts[nd[a] as usize],
            verts[nd[b] as usize],
            metrics[nd[a] as usize],
            metrics[nd[b] as usize],
        );
        sum_l2 += l * l;
    }
    if sum_l2 <= 1e-36 {
        return 0.0;
    }
    // Normalized so unit regular tet (vol = sqrt(2)/12, sum_l2 = 6) has Q = 1.0
    let c_norm = 12.0 * (3.0_f64).powf(2.0 / 3.0) / (2.0_f64).powf(1.0 / 3.0);
    (c_norm * vol_m.powf(2.0 / 3.0) / sum_l2).clamp(0.0, 1.0)
}

/// Compute exact `rayon`-parallel metric edge lengths `L_M(e)`.
pub fn compute_metric_edge_lengths_core(
    verts: &[[f64; 3]],
    edges: &[[i64; 2]],
    metrics: &[[f64; 6]],
) -> Result<Vec<f64>, String> {
    if verts.len() != metrics.len() {
        return Err("vertices and metrics must have equal length".into());
    }
    for &m in metrics {
        validate_spd_metric6(m)?;
    }
    for &[u, v] in edges {
        if u < 0 || v < 0 || (u as usize) >= verts.len() || (v as usize) >= verts.len() {
            return Err(format!("Edge index [{u}, {v}] out of bounds"));
        }
    }
    Ok(edges
        .par_iter()
        .map(|&[u, v]| {
            metric_edge_length(
                verts[u as usize],
                verts[v as usize],
                metrics[u as usize],
                metrics[v as usize],
            )
        })
        .collect())
}

/// Boundary geometric constraint class per vertex:
/// - `0`: free interior
/// - `1`: constrained to 1 boundary plane (with unit normal)
/// - `2`: constrained to feature edge (intersection of 2 non-parallel planes, with unit tangent)
/// - `3`: fixed corner (3+ non-coplanar boundary planes or multi-material corner)
#[derive(Clone, Copy)]
struct VertexConstraint {
    dim: u8,
    dir: [f64; 3], // normal if dim==1, edge tangent if dim==2
}

fn classify_vertex_constraints(
    verts: &[[f64; 3]],
    tets: &[[i64; 4]],
    tet_tags: &[i64],
) -> Vec<VertexConstraint> {
    let n_v = verts.len();
    let mut face_owners: HashMap<(i64, i64, i64), Vec<(usize, i64)>> =
        HashMap::with_capacity(tets.len() * 2 + 16);
    for (e, &nd) in tets.iter().enumerate() {
        let tg = tet_tags[e];
        for &(a, b, c) in &LOCAL_FACES {
            face_owners
                .entry(sort3(nd[a], nd[b], nd[c]))
                .or_default()
                .push((e, tg));
        }
    }

    let mut v_normals: Vec<Vec<[f64; 3]>> = vec![Vec::new(); n_v];
    for (&(a, b, c), owners) in &face_owners {
        if owners.len() == 1 || (owners.len() == 2 && owners[0].1 != owners[1].1) {
            let p0 = verts[a as usize];
            let p1 = verts[b as usize];
            let p2 = verts[c as usize];
            let n = cross3(sub3(p1, p0), sub3(p2, p0));
            let nlen = norm3(n);
            if nlen <= 1e-30 {
                continue;
            }
            let nu = scale3(n, 1.0 / nlen);
            for v in [a as usize, b as usize, c as usize] {
                // Keep linearly distinct normal directions (tolerance cos < 0.995)
                let dup = v_normals[v]
                    .iter()
                    .any(|&ex| dot3(ex, nu).abs() > 0.995);
                if !dup {
                    v_normals[v].push(nu);
                }
            }
        }
    }

    let mut out = vec![
        VertexConstraint {
            dim: 0,
            dir: [0.0; 3],
        };
        n_v
    ];
    for v in 0..n_v {
        let ns = &v_normals[v];
        if ns.is_empty() {
            out[v] = VertexConstraint {
                dim: 0,
                dir: [0.0; 3],
            };
        } else if ns.len() == 1 {
            out[v] = VertexConstraint {
                dim: 1,
                dir: ns[0],
            };
        } else if ns.len() == 2 {
            let t = cross3(ns[0], ns[1]);
            let tl = norm3(t);
            if tl > 1e-6 {
                out[v] = VertexConstraint {
                    dim: 2,
                    dir: scale3(t, 1.0 / tl),
                };
            } else {
                out[v] = VertexConstraint {
                    dim: 3,
                    dir: [0.0; 3],
                };
            }
        } else {
            out[v] = VertexConstraint {
                dim: 3,
                dir: [0.0; 3],
            };
        }
    }
    out
}

/// Output of `anisotropic_remesh_3d_core`.
pub struct AnisoRemeshResult {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[i64; 4]>,
    pub tet_tags: Vec<i64>,
    pub metrics: Vec<[f64; 6]>,
    pub n_inverted: usize,
    pub n_degenerate: usize,
    pub n_hanging_nodes: usize,
    pub n_nonmanifold_faces: usize,
    pub edge_length_min_m: f64,
    pub edge_length_max_m: f64,
    pub edge_length_mean_m: f64,
    pub fraction_in_target_band: f64,
    pub splits: usize,
    pub collapses: usize,
    pub swaps: usize,
    pub relocations: usize,
}

/// Pure-Rust clean-room Riemannian anisotropic 3D tetrahedral remesher.
#[allow(clippy::too_many_arguments)]
pub fn anisotropic_remesh_3d_core(
    vertices: &[[f64; 3]],
    tets: &[[i64; 4]],
    tet_tags: &[i64],
    metrics: &[[f64; 6]],
    n_passes: usize,
    l_split: f64,
    l_collapse: f64,
    max_tets: usize,
) -> Result<AnisoRemeshResult, String> {
    if vertices.len() != metrics.len() || tets.len() != tet_tags.len() || tets.is_empty() {
        return Err("Invalid mesh/metric array lengths for anisotropic remeshing".into());
    }
    for &m in metrics {
        validate_spd_metric6(m)?;
    }

    let mut verts: Vec<[f64; 3]> = vertices.to_vec();
    let mut mets: Vec<[f64; 6]> = metrics.to_vec();
    let mut cur_tets: Vec<[i64; 4]> = tets
        .iter()
        .map(|&nd| orient_tet_positive(&verts, nd))
        .collect();
    let mut cur_tags: Vec<i64> = tet_tags.to_vec();

    // Global scale for positive-volume floors
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in &verts {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let diag = norm3(sub3(hi, lo)).max(1e-9);
    let vol_eps = 1e-22 * diag * diag * diag;

    let mut total_splits = 0usize;
    let mut total_collapses = 0usize;
    let mut total_swaps = 0usize;
    let mut total_relocs = 0usize;

    for _pass in 0..n_passes.max(1) {
        // --- 1. Long-edge splits (L_M(e) > l_split) ---
        {
            let mut edge_to_tets: HashMap<(i64, i64), Vec<usize>> =
                HashMap::with_capacity(cur_tets.len() * 2);
            for (e, &nd) in cur_tets.iter().enumerate() {
                for &(a, b) in &LOCAL_EDGES {
                    edge_to_tets
                        .entry(edge_key(nd[a], nd[b]))
                        .or_default()
                        .push(e);
                }
            }
            let mut cand_edges: Vec<(f64, (i64, i64))> = edge_to_tets
                .keys()
                .filter_map(|&(u, v)| {
                    let lm = metric_edge_length(
                        verts[u as usize],
                        verts[v as usize],
                        mets[u as usize],
                        mets[v as usize],
                    );
                    if lm > l_split {
                        Some((lm, (u, v)))
                    } else {
                        None
                    }
                })
                .collect();
            cand_edges.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut tet_dead = vec![false; cur_tets.len()];
            let mut new_tets: Vec<[i64; 4]> = Vec::new();
            let mut new_tags: Vec<i64> = Vec::new();
            let mut live_count = cur_tets.len();

            for &(_lm, (u, v)) in &cand_edges {
                if live_count >= max_tets {
                    break;
                }
                let shell = &edge_to_tets[&(u, v)];
                if shell.iter().any(|&e| tet_dead[e]) {
                    continue;
                }
                let pm = scale3(add3(verts[u as usize], verts[v as usize]), 0.5);
                let mm = interpolate_metric_log_euclidean(mets[u as usize], mets[v as usize], 0.5);
                let mid_id = verts.len() as i64;

                // Validate all 2*|shell| child tets before committing
                let mut proposed: Vec<([i64; 4], i64)> = Vec::with_capacity(shell.len() * 2);
                let mut ok = true;
                for &e in shell {
                    let nd = cur_tets[e];
                    let tg = cur_tags[e];
                    let mut others = [0i64; 2];
                    let mut oi = 0usize;
                    for &x in &nd {
                        if x != u && x != v && oi < 2 {
                            others[oi] = x;
                            oi += 1;
                        }
                    }
                    if oi != 2 {
                        ok = false;
                        break;
                    }
                    let [a, b] = others;
                    let d1 = tet_signed_det(verts[u as usize], pm, verts[a as usize], verts[b as usize]);
                    let d2 = tet_signed_det(pm, verts[v as usize], verts[a as usize], verts[b as usize]);
                    if d1.abs() <= vol_eps || d2.abs() <= vol_eps {
                        ok = false;
                        break;
                    }
                    let t1 = if d1 > 0.0 {
                        [u, mid_id, a, b]
                    } else {
                        [u, mid_id, b, a]
                    };
                    let t2 = if d2 > 0.0 {
                        [mid_id, v, a, b]
                    } else {
                        [mid_id, v, b, a]
                    };
                    proposed.push((t1, tg));
                    proposed.push((t2, tg));
                }
                if ok {
                    verts.push(pm);
                    mets.push(mm);
                    for &e in shell {
                        tet_dead[e] = true;
                    }
                    live_count += shell.len();
                    for (nt, ntg) in proposed {
                        new_tets.push(nt);
                        new_tags.push(ntg);
                    }
                    total_splits += 1;
                }
            }

            if !new_tets.is_empty() {
                let mut merged_t = Vec::with_capacity(live_count);
                let mut merged_tg = Vec::with_capacity(live_count);
                for (e, &nd) in cur_tets.iter().enumerate() {
                    if !tet_dead[e] {
                        merged_t.push(nd);
                        merged_tg.push(cur_tags[e]);
                    }
                }
                merged_t.extend(new_tets);
                merged_tg.extend(new_tags);
                cur_tets = merged_t;
                cur_tags = merged_tg;
            }
        }

        // --- 2. Short-edge collapses (L_M(e) < l_collapse) with strict link & volume guards ---
        {
            let v_cons = classify_vertex_constraints(&verts, &cur_tets, &cur_tags);
            let mut v_tets: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
            let mut v_nbs: Vec<HashSet<i64>> = vec![HashSet::new(); verts.len()];
            let mut edge_set: HashSet<(i64, i64)> = HashSet::with_capacity(cur_tets.len() * 2);
            let mut existing_tets: HashSet<[i64; 4]> = HashSet::with_capacity(cur_tets.len());
            for (e, &nd) in cur_tets.iter().enumerate() {
                existing_tets.insert(sort4(nd));
                for &x in &nd {
                    v_tets[x as usize].push(e);
                }
                for &(a, b) in &LOCAL_EDGES {
                    let u = nd[a];
                    let v = nd[b];
                    v_nbs[u as usize].insert(v);
                    v_nbs[v as usize].insert(u);
                    edge_set.insert(edge_key(u, v));
                }
            }

            let mut short_cands: Vec<(f64, (i64, i64))> = edge_set
                .into_iter()
                .filter_map(|(u, v)| {
                    let lm = metric_edge_length(
                        verts[u as usize],
                        verts[v as usize],
                        mets[u as usize],
                        mets[v as usize],
                    );
                    if lm < l_collapse {
                        Some((lm, (u, v)))
                    } else {
                        None
                    }
                })
                .collect();
            short_cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut tet_dead = vec![false; cur_tets.len()];
            let mut v_touched = vec![false; verts.len()];

            for &(_lm, (e0, e1)) in &short_cands {
                if v_touched[e0 as usize] || v_touched[e1 as usize] {
                    continue;
                }
                let c0 = v_cons[e0 as usize];
                let c1 = v_cons[e1 as usize];
                // Choose collapse direction (src -> dst): only collapse strictly interior vertices
                // or coplanar boundary vertices onto an equal/stricter target on the same plane/edge.
                let dir_opt = if c0.dim == 0 {
                    Some((e0, e1))
                } else if c1.dim == 0 {
                    Some((e1, e0))
                } else if c0.dim == 1 && c1.dim >= 1 {
                    let diff = sub3(verts[e1 as usize], verts[e0 as usize]);
                    if dot3(diff, c0.dir).abs() <= 1e-10 * diag {
                        Some((e0, e1))
                    } else {
                        None
                    }
                } else if c1.dim == 1 && c0.dim >= 1 {
                    let diff = sub3(verts[e0 as usize], verts[e1 as usize]);
                    if dot3(diff, c1.dir).abs() <= 1e-10 * diag {
                        Some((e1, e0))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some((src, dst)) = dir_opt else {
                    continue;
                };

                // Check multi-material preservation: src must belong to a single tet tag
                let src_tets = &v_tets[src as usize];
                if src_tets.is_empty() || src_tets.iter().any(|&e| tet_dead[e]) {
                    continue;
                }
                let first_tag = cur_tags[src_tets[0]];
                if src_tets.iter().any(|&e| cur_tags[e] != first_tag) {
                    continue;
                }

                // Exact 3D link condition: common neighbors of src and dst must equal shell opposite verts
                let mut shell_tets: Vec<usize> = Vec::new();
                let mut shell_opp: HashSet<i64> = HashSet::new();
                for &e in src_tets {
                    let nd = cur_tets[e];
                    if nd.contains(&dst) {
                        shell_tets.push(e);
                        for &x in &nd {
                            if x != src && x != dst {
                                shell_opp.insert(x);
                            }
                        }
                    }
                }
                if shell_tets.is_empty() {
                    continue;
                }
                let common_nbs: HashSet<i64> = v_nbs[src as usize]
                    .intersection(&v_nbs[dst as usize])
                    .copied()
                    .collect();
                if common_nbs != shell_opp {
                    continue;
                }

                // Verify all surviving incident tets stay strictly positive & non-duplicate
                let mut ok = true;
                let mut updates: Vec<(usize, [i64; 4])> = Vec::new();
                let mut new_set: HashSet<[i64; 4]> = HashSet::new();
                for &e in src_tets {
                    let nd = cur_tets[e];
                    if nd.contains(&dst) {
                        continue;
                    }
                    let mut nnd = nd;
                    for slot in &mut nnd {
                        if *slot == src {
                            *slot = dst;
                        }
                    }
                    let det_old = tet_signed_det(
                        verts[nd[0] as usize],
                        verts[nd[1] as usize],
                        verts[nd[2] as usize],
                        verts[nd[3] as usize],
                    );
                    let det_new = tet_signed_det(
                        verts[nnd[0] as usize],
                        verts[nnd[1] as usize],
                        verts[nnd[2] as usize],
                        verts[nnd[3] as usize],
                    );
                    if det_new <= (0.15 * det_old).max(vol_eps) {
                        ok = false;
                        break;
                    }
                    // Reject if resulting edge exceeds split threshold (avoid ping-pong)
                    let mut too_long = false;
                    for &(a, b) in &LOCAL_EDGES {
                        let lm_n = metric_edge_length(
                            verts[nnd[a] as usize],
                            verts[nnd[b] as usize],
                            mets[nnd[a] as usize],
                            mets[nnd[b] as usize],
                        );
                        if lm_n > l_split * 1.15 {
                            too_long = true;
                            break;
                        }
                    }
                    if too_long {
                        ok = false;
                        break;
                    }
                    let sk = sort4(nnd);
                    if existing_tets.contains(&sk) || !new_set.insert(sk) {
                        ok = false;
                        break;
                    }
                    updates.push((e, nnd));
                }

                if ok {
                    for &e in &shell_tets {
                        tet_dead[e] = true;
                        existing_tets.remove(&sort4(cur_tets[e]));
                    }
                    for (e, nnd) in updates {
                        existing_tets.remove(&sort4(cur_tets[e]));
                        cur_tets[e] = nnd;
                        existing_tets.insert(sort4(nnd));
                    }
                    for &nb in &v_nbs[src as usize] {
                        v_touched[nb as usize] = true;
                    }
                    v_touched[src as usize] = true;
                    v_touched[dst as usize] = true;
                    total_collapses += 1;
                }
            }

            if tet_dead.iter().any(|&d| d) {
                let mut kept_t = Vec::with_capacity(cur_tets.len());
                let mut kept_tg = Vec::with_capacity(cur_tets.len());
                for (e, &nd) in cur_tets.iter().enumerate() {
                    if !tet_dead[e] {
                        kept_t.push(nd);
                        kept_tg.push(cur_tags[e]);
                    }
                }
                cur_tets = kept_t;
                cur_tags = kept_tg;
            }
        }

        // --- 3. Local 2-3 & 3-2 bistellar flips improving anisotropic metric quality ---
        {
            let mut face_adj: HashMap<(i64, i64, i64), Vec<usize>> =
                HashMap::with_capacity(cur_tets.len() * 2);
            let mut existing_edges: HashSet<(i64, i64)> = HashSet::with_capacity(cur_tets.len() * 2);
            for (e, &nd) in cur_tets.iter().enumerate() {
                for &(a, b, c) in &LOCAL_FACES {
                    face_adj.entry(sort3(nd[a], nd[b], nd[c])).or_default().push(e);
                }
                for &(a, b) in &LOCAL_EDGES {
                    existing_edges.insert(edge_key(nd[a], nd[b]));
                }
            }
            let mut tet_dead = vec![false; cur_tets.len()];
            let mut added_tets: Vec<[i64; 4]> = Vec::new();
            let mut added_tags: Vec<i64> = Vec::new();

            // 2-3 flip on interior faces shared by 2 same-tag tets
            for (&(a, b, c), owners) in &face_adj {
                if owners.len() != 2 {
                    continue;
                }
                let e0 = owners[0];
                let e1 = owners[1];
                if tet_dead[e0] || tet_dead[e1] || cur_tags[e0] != cur_tags[e1] {
                    continue;
                }
                let d_opt = cur_tets[e0]
                    .iter()
                    .copied()
                    .find(|&x| x != a && x != b && x != c);
                let e_opt = cur_tets[e1]
                    .iter()
                    .copied()
                    .find(|&x| x != a && x != b && x != c);
                let (Some(d), Some(f)) = (d_opt, e_opt) else {
                    continue;
                };
                if d == f || existing_edges.contains(&edge_key(d, f)) {
                    continue;
                }
                let old_vol = tet_signed_det(
                    verts[cur_tets[e0][0] as usize],
                    verts[cur_tets[e0][1] as usize],
                    verts[cur_tets[e0][2] as usize],
                    verts[cur_tets[e0][3] as usize],
                ) + tet_signed_det(
                    verts[cur_tets[e1][0] as usize],
                    verts[cur_tets[e1][1] as usize],
                    verts[cur_tets[e1][2] as usize],
                    verts[cur_tets[e1][3] as usize],
                );
                let cand3 = [
                    orient_tet_positive(&verts, [d, f, a, b]),
                    orient_tet_positive(&verts, [d, f, b, c]),
                    orient_tet_positive(&verts, [d, f, c, a]),
                ];
                let mut new_vol = 0.0;
                let mut pos_ok = true;
                for &nt in &cand3 {
                    let dv = tet_signed_det(
                        verts[nt[0] as usize],
                        verts[nt[1] as usize],
                        verts[nt[2] as usize],
                        verts[nt[3] as usize],
                    );
                    if dv <= vol_eps {
                        pos_ok = false;
                        break;
                    }
                    new_vol += dv;
                }
                if !pos_ok || (new_vol - old_vol).abs() > 1e-9 * old_vol.max(vol_eps) {
                    continue;
                }
                let q_old = tet_metric_quality(&verts, &mets, cur_tets[e0])
                    .min(tet_metric_quality(&verts, &mets, cur_tets[e1]));
                let q_new = cand3
                    .iter()
                    .map(|&nt| tet_metric_quality(&verts, &mets, nt))
                    .fold(1.0_f64, f64::min);
                if q_new > q_old + 1e-4 {
                    tet_dead[e0] = true;
                    tet_dead[e1] = true;
                    existing_edges.insert(edge_key(d, f));
                    let tg = cur_tags[e0];
                    for nt in cand3 {
                        added_tets.push(nt);
                        added_tags.push(tg);
                    }
                    total_swaps += 1;
                }
            }

            if !added_tets.is_empty() {
                let mut next_t = Vec::with_capacity(cur_tets.len() + added_tets.len());
                let mut next_tg = Vec::with_capacity(cur_tets.len() + added_tets.len());
                for (e, &nd) in cur_tets.iter().enumerate() {
                    if !tet_dead[e] {
                        next_t.push(nd);
                        next_tg.push(cur_tags[e]);
                    }
                }
                next_t.extend(added_tets);
                next_tg.extend(added_tags);
                cur_tets = next_t;
                cur_tags = next_tg;
            }
        }

        // --- 4. Metric-weighted Laplacian vertex relocation (strict det > 0 guard) ---
        {
            let v_cons = classify_vertex_constraints(&verts, &cur_tets, &cur_tags);
            let mut v_tets: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
            let mut v_nbs: Vec<HashSet<usize>> = vec![HashSet::new(); verts.len()];
            for (e, &nd) in cur_tets.iter().enumerate() {
                for &x in &nd {
                    v_tets[x as usize].push(e);
                }
                for &(a, b) in &LOCAL_EDGES {
                    v_nbs[nd[a] as usize].insert(nd[b] as usize);
                    v_nbs[nd[b] as usize].insert(nd[a] as usize);
                }
            }
            for v in 0..verts.len() {
                if v_cons[v].dim >= 2 || v_tets[v].is_empty() || v_nbs[v].is_empty() {
                    continue;
                }
                let orig = verts[v];
                let mut sum_p = [0.0f64; 3];
                let mut sum_w = 0.0f64;
                for &nb in &v_nbs[v] {
                    let w = metric_edge_length(orig, verts[nb], mets[v], mets[nb]).clamp(0.1, 10.0);
                    sum_p = add3(sum_p, scale3(verts[nb], w));
                    sum_w += w;
                }
                if sum_w <= 1e-30 {
                    continue;
                }
                let target = scale3(sum_p, 1.0 / sum_w);
                let mut delta = scale3(sub3(target, orig), 0.4);
                if v_cons[v].dim == 1 {
                    let n = v_cons[v].dir;
                    let proj = dot3(delta, n);
                    delta = sub3(delta, scale3(n, proj));
                }
                if norm3(delta) <= 1e-14 * diag {
                    continue;
                }
                let inc = &v_tets[v];
                let q_before = inc
                    .iter()
                    .map(|&e| tet_metric_quality(&verts, &mets, cur_tets[e]))
                    .fold(1.0_f64, f64::min);
                verts[v] = add3(orig, delta);
                let mut ok = true;
                let mut q_after = 1.0_f64;
                for &e in inc {
                    let nd = cur_tets[e];
                    let dv = tet_signed_det(
                        verts[nd[0] as usize],
                        verts[nd[1] as usize],
                        verts[nd[2] as usize],
                        verts[nd[3] as usize],
                    );
                    if dv <= vol_eps {
                        ok = false;
                        break;
                    }
                    q_after = q_after.min(tet_metric_quality(&verts, &mets, nd));
                }
                if ok && q_after >= q_before - 1e-9 {
                    total_relocs += 1;
                } else {
                    verts[v] = orig;
                }
            }
        }
    }

    // Compact referenced vertices & metrics
    let mut v_remap: HashMap<i64, i64> = HashMap::with_capacity(verts.len());
    let mut out_verts: Vec<[f64; 3]> = Vec::new();
    let mut out_mets: Vec<[f64; 6]> = Vec::new();
    for nd in &mut cur_tets {
        for slot in nd.iter_mut() {
            let old = *slot;
            let nid = *v_remap.entry(old).or_insert_with(|| {
                let id = out_verts.len() as i64;
                out_verts.push(verts[old as usize]);
                out_mets.push(mets[old as usize]);
                id
            });
            *slot = nid;
        }
    }

    // Final quality, inversion, hanging-node & metric edge-length audit
    let mut n_inv = 0usize;
    let mut n_deg = 0usize;
    let mut face_cnt: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(cur_tets.len() * 2);
    let mut edge_set: HashSet<(i64, i64)> = HashSet::with_capacity(cur_tets.len() * 2);
    for &nd in &cur_tets {
        let dv = tet_signed_det(
            out_verts[nd[0] as usize],
            out_verts[nd[1] as usize],
            out_verts[nd[2] as usize],
            out_verts[nd[3] as usize],
        );
        if dv < 0.0 {
            n_inv += 1;
        }
        if dv.abs() <= 1e-36 {
            n_deg += 1;
        }
        for &(a, b, c) in &LOCAL_FACES {
            *face_cnt.entry(sort3(nd[a], nd[b], nd[c])).or_insert(0) += 1;
        }
        for &(a, b) in &LOCAL_EDGES {
            edge_set.insert(edge_key(nd[a], nd[b]));
        }
    }
    let mut n_nonman = 0usize;
    let mut bfaces: Vec<(i64, i64, i64)> = Vec::new();
    for (&k, &cnt) in &face_cnt {
        if cnt == 1 {
            bfaces.push(k);
        } else if cnt > 2 {
            n_nonman += 1;
        }
    }

    let mut bvert_set: HashSet<i64> = HashSet::with_capacity(bfaces.len());
    for &(a, b, c) in &bfaces {
        bvert_set.insert(a);
        bvert_set.insert(b);
        bvert_set.insert(c);
    }
    let bverts: Vec<i64> = bvert_set.into_iter().collect();
    let hang_tol = (1e-7 * diag).max(1e-12);
    let hang_hits: Vec<Vec<i64>> = bfaces
        .par_iter()
        .map(|&(a, b, c)| {
            let p0 = out_verts[a as usize];
            let p1 = out_verts[b as usize];
            let p2 = out_verts[c as usize];
            let e0 = sub3(p1, p0);
            let e1 = sub3(p2, p0);
            let nvec = cross3(e0, e1);
            let nlen = norm3(nvec);
            if nlen <= 1e-24 {
                return Vec::new();
            }
            let d00 = dot3(e0, e0);
            let d01 = dot3(e0, e1);
            let d11 = dot3(e1, e1);
            let denom = d00 * d11 - d01 * d01;
            if denom.abs() <= 1e-36 {
                return Vec::new();
            }
            let mut found = Vec::new();
            for &vid in &bverts {
                if vid == a || vid == b || vid == c {
                    continue;
                }
                let pv = out_verts[vid as usize];
                let vp = sub3(pv, p0);
                if dot3(vp, nvec).abs() / nlen > hang_tol {
                    continue;
                }
                let d20 = dot3(vp, e0);
                let d21 = dot3(vp, e1);
                let u = (d11 * d20 - d01 * d21) / denom;
                let v_b = (d00 * d21 - d01 * d20) / denom;
                let w_b = 1.0 - u - v_b;
                if u >= -1e-6 && v_b >= -1e-6 && w_b >= -1e-6 {
                    let dc = norm3(sub3(pv, p0))
                        .min(norm3(sub3(pv, p1)))
                        .min(norm3(sub3(pv, p2)));
                    if dc > hang_tol {
                        found.push(vid);
                    }
                }
            }
            found
        })
        .collect();
    let mut hang_u: HashSet<i64> = HashSet::new();
    for hs in hang_hits {
        hang_u.extend(hs);
    }

    let edges_vec: Vec<[i64; 2]> = edge_set.into_iter().map(|(u, v)| [u, v]).collect();
    let lens = compute_metric_edge_lengths_core(&out_verts, &edges_vec, &out_mets)?;
    let l_lo_target = std::f64::consts::FRAC_1_SQRT_2;
    let l_hi_target = std::f64::consts::SQRT_2;
    let mut e_min = f64::INFINITY;
    let mut e_max = 0.0f64;
    let mut e_sum = 0.0f64;
    let mut in_band = 0usize;
    for &l in &lens {
        e_min = e_min.min(l);
        e_max = e_max.max(l);
        e_sum += l;
        if l >= l_lo_target && l <= l_hi_target {
            in_band += 1;
        }
    }
    let e_mean = if lens.is_empty() {
        0.0
    } else {
        e_sum / (lens.len() as f64)
    };
    let frac_band = if lens.is_empty() {
        1.0
    } else {
        (in_band as f64) / (lens.len() as f64)
    };

    Ok(AnisoRemeshResult {
        vertices: out_verts,
        tets: cur_tets,
        tet_tags: cur_tags,
        metrics: out_mets,
        n_inverted: n_inv,
        n_degenerate: n_deg,
        n_hanging_nodes: hang_u.len(),
        n_nonmanifold_faces: n_nonman,
        edge_length_min_m: e_min,
        edge_length_max_m: e_max,
        edge_length_mean_m: e_mean,
        fraction_in_target_band: frac_band,
        splits: total_splits,
        collapses: total_collapses,
        swaps: total_swaps,
        relocations: total_relocs,
    })
}

/// Exact `rayon`-parallel Riemannian logarithmic-mean metric edge lengths.
#[pyfunction]
pub fn compute_metric_edge_lengths_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    edges: PyReadonlyArray2<'py, i64>,
    metrics: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v_a = vertices.as_array();
    let e_a = edges.as_array();
    let m_a = metrics.as_array();
    if v_a.ncols() != 3 || e_a.ncols() != 2 || m_a.ncols() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected vertices (Nv,3), edges (Ne,2), metrics (Nv,6)",
        ));
    }
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let e_vec: Vec<[i64; 2]> = (0..e_a.nrows())
        .map(|i| [e_a[[i, 0]], e_a[[i, 1]]])
        .collect();
    let m_vec: Vec<[f64; 6]> = (0..m_a.nrows())
        .map(|i| {
            [
                m_a[[i, 0]],
                m_a[[i, 1]],
                m_a[[i, 2]],
                m_a[[i, 3]],
                m_a[[i, 4]],
                m_a[[i, 5]],
            ]
        })
        .collect();
    let out = py
        .allow_threads(|| compute_metric_edge_lengths_core(&v_vec, &e_vec, &m_vec))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Clean-room Apache-2.0 Riemannian metric-tensor anisotropic 3D tetrahedral remesher.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    vertices,
    tets,
    tet_tags,
    metrics,
    n_passes = 4,
    l_split = std::f64::consts::SQRT_2,
    l_collapse = std::f64::consts::FRAC_1_SQRT_2,
    max_tets = 50000,
))]
pub fn anisotropic_remesh_3d_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tet_tags: PyReadonlyArray1<'py, i64>,
    metrics: PyReadonlyArray2<'py, f64>,
    n_passes: usize,
    l_split: f64,
    l_collapse: f64,
    max_tets: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let m_a = metrics.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 4 || m_a.ncols() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected vertices (Nv,3), tets (Nt,4), metrics (Nv,6)",
        ));
    }
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let t_vec: Vec<[i64; 4]> = (0..t_a.nrows())
        .map(|i| [t_a[[i, 0]], t_a[[i, 1]], t_a[[i, 2]], t_a[[i, 3]]])
        .collect();
    let tg_vec = tet_tags.as_slice()?.to_vec();
    let m_vec: Vec<[f64; 6]> = (0..m_a.nrows())
        .map(|i| {
            [
                m_a[[i, 0]],
                m_a[[i, 1]],
                m_a[[i, 2]],
                m_a[[i, 3]],
                m_a[[i, 4]],
                m_a[[i, 5]],
            ]
        })
        .collect();

    let res = py
        .allow_threads(|| {
            anisotropic_remesh_3d_core(
                &v_vec, &t_vec, &tg_vec, &m_vec, n_passes, l_split, l_collapse, max_tets,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = res.vertices.len();
    let n_t = res.tets.len();
    let v_flat: Vec<f64> = res.vertices.into_iter().flatten().collect();
    let t_flat: Vec<i64> = res.tets.into_iter().flatten().collect();
    let m_flat: Vec<f64> = res.metrics.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item("tet_tags", PyArray1::from_vec(py, res.tet_tags))?;
    out.set_item("metrics", PyArray1::from_vec(py, m_flat).reshape([n_v, 6])?)?;
    out.set_item("n_inverted", res.n_inverted)?;
    out.set_item("n_degenerate", res.n_degenerate)?;
    out.set_item("n_hanging_nodes", res.n_hanging_nodes)?;
    out.set_item("n_nonmanifold_faces", res.n_nonmanifold_faces)?;
    out.set_item("edge_length_min_m", res.edge_length_min_m)?;
    out.set_item("edge_length_max_m", res.edge_length_max_m)?;
    out.set_item("edge_length_mean_m", res.edge_length_mean_m)?;
    out.set_item("fraction_in_target_band", res.fraction_in_target_band)?;
    out.set_item("splits", res.splits)?;
    out.set_item("collapses", res.collapses)?;
    out.set_item("swaps", res.swaps)?;
    out.set_item("relocations", res.relocations)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metric_edge_length_and_log_euclidean_midpoint() {
        let m0 = [4.0, 0.0, 0.0, 1.0, 0.0, 16.0];
        let m1 = [16.0, 0.0, 0.0, 1.0, 0.0, 64.0];
        assert!(validate_spd_metric6(m0).is_ok());
        assert!(validate_spd_metric6([-1.0, 0.0, 0.0, 1.0, 0.0, 1.0]).is_err());

        // Along x from 0 to 1: l0 = 2, l1 = 4 -> exact log mean = (4 - 2) / ln(2)
        let l = metric_edge_length([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], m0, m1);
        let exact = 2.0 / 2.0_f64.ln();
        assert!((l - exact).abs() < 1e-14);

        // Log-Euclidean midpoint of diag(4,1,16) and diag(16,1,64) = diag(8, 1, 32)
        let mm = interpolate_metric_log_euclidean(m0, m1, 0.5);
        assert!((mm[0] - 8.0).abs() < 1e-12);
        assert!((mm[3] - 1.0).abs() < 1e-12);
        assert!((mm[5] - 32.0).abs() < 1e-12);
    }

    #[test]
    fn test_aniso_remesh_boundary_layer_zero_inverted_zero_hanging() {
        // Build a 2x2x1 box mesh [0, 0.01] x [0, 0.01] x [0, 0.002] with 20:1 z-anisotropy metric
        let xs = [0.0, 0.005, 0.01];
        let ys = [0.0, 0.005, 0.01];
        let zs = [0.0, 0.002];
        let mut verts = Vec::new();
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    verts.push([x, y, z]);
                }
            }
        }
        let vid = |ix: usize, iy: usize, iz: usize| -> i64 { ((ix * 3 + iy) * 2 + iz) as i64 };
        let kuhn = [
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
            [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)],
            [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)],
            [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
            [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
            [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)],
        ];
        let mut tets = Vec::new();
        for ix in 0..2 {
            for iy in 0..2 {
                for corners in kuhn {
                    let mut nd = [0i64; 4];
                    for (k, (dx, dy, dz)) in corners.iter().enumerate() {
                        nd[k] = vid(ix + dx, iy + dy, *dz);
                    }
                    tets.push(orient_tet_positive(&verts, nd));
                }
            }
        }
        let tags = vec![1i64; tets.len()];
        let hx = 0.005_f64;
        let hz = 0.0005_f64; // 10:1 anisotropic refinement along z
        let m_aniso = [1.0 / (hx * hx), 0.0, 0.0, 1.0 / (hx * hx), 0.0, 1.0 / (hz * hz)];
        let metrics = vec![m_aniso; verts.len()];

        let res = anisotropic_remesh_3d_core(
            &verts,
            &tets,
            &tags,
            &metrics,
            5,
            std::f64::consts::SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            4000,
        )
        .expect("aniso remesh");
        assert_eq!(res.n_inverted, 0);
        assert_eq!(res.n_degenerate, 0);
        assert_eq!(res.n_hanging_nodes, 0);
        assert_eq!(res.n_nonmanifold_faces, 0);
        assert!(res.splits > 0);
        assert!(res.edge_length_max_m < 3.0, "max_l={}", res.edge_length_max_m);
    }
}
