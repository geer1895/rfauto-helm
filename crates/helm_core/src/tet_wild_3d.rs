//! Clean-room Apache-2.0 robust 3D tetrahedral mesh generator (`tet_wild_3d`).
//!
//! 100% original pure-Rust (`rayon`) implementation with zero MPL/LGPL/GPL code or linkage
//! and zero C/C++ OpenMP runtimes:
//! 1. Exact Van Oosterom-Strackee (1983) analytic solid-angle Generalized Winding Number (GWN),
//!    parallelized across query points with `rayon`, robust on open gaps and self-intersections.
//! 2. Pure-Rust AABB BVH with exact Voronoi closest-point-on-triangle queries.
//! 3. Conforming Kuhn/Freudenthal background tetrahedral grid + adaptive Bey (1995) Red-Green
//!    conforming refinement (`amr_nvb::refine_tet_mesh_nvb_core`) near input surfaces.
//! 4. Multi-material GWN boolean classification (`union_priority`, `difference`, `intersection`)
//!    and floating-point envelope-constrained surface projection + quality-guarded smoothing
//!    with hard `det(J) > 0` and minimum dihedral angle rollback guards.
//! 5. Built-in conforming topology, inversion, and hanging-node quality audit.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

use crate::amr_nvb::refine_tet_mesh_nvb_core;

const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const DIHEDRAL_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

const KUHN_TETS: [[(usize, usize, usize); 4]; 6] = [
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
    [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)],
    [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)],
    [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
    [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)],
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
fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

#[inline]
fn tet_signed_det(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    dot3(sub3(v1, v0), cross3(sub3(v2, v0), sub3(v3, v0)))
}

#[inline]
fn orient_tet_positive(verts: &[[f64; 3]], mut nd: [i64; 4]) -> [i64; 4] {
    let d = tet_signed_det(
        verts[nd[0] as usize],
        verts[nd[1] as usize],
        verts[nd[2] as usize],
        verts[nd[3] as usize],
    );
    if d < 0.0 {
        nd.swap(2, 3);
    }
    nd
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

/// Exact Van Oosterom-Strackee (1983) signed solid angle of triangle `(v0, v1, v2)` as seen from `p`.
///
/// Outward CCW triangle ordering yields `+4*pi` summed over a closed surface for interior points
/// (hence winding number `w(p) = +1.0`) and `0.0` for exterior points.
#[inline]
pub fn triangle_solid_angle(p: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> f64 {
    let a = sub3(v0, p);
    let b = sub3(v1, p);
    let c = sub3(v2, p);
    let la = norm3(a);
    let lb = norm3(b);
    let lc = norm3(c);
    if la <= 1e-30 || lb <= 1e-30 || lc <= 1e-30 {
        return 0.0;
    }
    let num = dot3(a, cross3(b, c));
    let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
    if num == 0.0 && den == 0.0 {
        return 0.0;
    }
    2.0 * num.atan2(den)
}

/// Exact `rayon`-parallel Generalized Winding Number `w(p) = (1 / 4pi) * sum_t Omega_t(p)`.
pub fn compute_gwn_core(
    query_pts: &[[f64; 3]],
    surf_verts: &[[f64; 3]],
    surf_tris: &[[i64; 3]],
) -> Vec<f64> {
    let inv_4pi = 1.0 / (4.0 * std::f64::consts::PI);
    let tri_coords: Vec<([f64; 3], [f64; 3], [f64; 3])> = surf_tris
        .iter()
        .filter_map(|&[i0, i1, i2]| {
            if i0 < 0 || i1 < 0 || i2 < 0 {
                return None;
            }
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= surf_verts.len() || u1 >= surf_verts.len() || u2 >= surf_verts.len() {
                return None;
            }
            Some((surf_verts[u0], surf_verts[u1], surf_verts[u2]))
        })
        .collect();

    query_pts
        .par_iter()
        .map(|&p| {
            let mut sum = 0.0f64;
            for &(v0, v1, v2) in &tri_coords {
                sum += triangle_solid_angle(p, v0, v1, v2);
            }
            sum * inv_4pi
        })
        .collect()
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` to point `p`.
#[inline]
fn closest_point_on_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-30 { d1 / denom } else { 0.0 };
        return add3(a, scale3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-30 { d2 / denom } else { 0.0 };
        return add3(a, scale3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-30 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return add3(b, scale3(sub3(c, b), w));
    }

    let denom_sum = va + vb + vc;
    if denom_sum.abs() <= 1e-30 {
        return a;
    }
    let denom = 1.0 / denom_sum;
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

#[derive(Clone, Copy)]
struct Aabb {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self {
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
        }
    }

    fn expand_point(&mut self, p: [f64; 3]) {
        for d in 0..3 {
            self.lo[d] = self.lo[d].min(p[d]);
            self.hi[d] = self.hi[d].max(p[d]);
        }
    }

    fn expand_box(&mut self, other: &Self) {
        for d in 0..3 {
            self.lo[d] = self.lo[d].min(other.lo[d]);
            self.hi[d] = self.hi[d].max(other.hi[d]);
        }
    }

    #[inline]
    fn dist_sq_to_point(&self, p: [f64; 3]) -> f64 {
        let mut s = 0.0f64;
        for d in 0..3 {
            if p[d] < self.lo[d] {
                let diff = self.lo[d] - p[d];
                s += diff * diff;
            } else if p[d] > self.hi[d] {
                let diff = p[d] - self.hi[d];
                s += diff * diff;
            }
        }
        s
    }
}

struct BvhNode {
    bbox: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

/// Pure-Rust flat binary AABB BVH for exact closest-point queries on surface triangles.
struct TriBvh {
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
    tris_xyz: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    tri_normals: Vec<[f64; 3]>,
    orig_indices: Vec<usize>,
}

impl TriBvh {
    fn build(
        surf_verts: &[[f64; 3]],
        surf_tris: &[[i64; 3]],
        selected_indices: &[usize],
    ) -> Self {
        let n = selected_indices.len();
        let mut tris_xyz = Vec::with_capacity(n);
        let mut tri_normals = Vec::with_capacity(n);
        let mut orig_indices = Vec::with_capacity(n);
        let mut boxes = Vec::with_capacity(n);
        let mut centroids = Vec::with_capacity(n);

        for &idx in selected_indices {
            let [i0, i1, i2] = surf_tris[idx];
            let p0 = surf_verts[i0 as usize];
            let p1 = surf_verts[i1 as usize];
            let p2 = surf_verts[i2 as usize];
            let mut bb = Aabb::empty();
            bb.expand_point(p0);
            bb.expand_point(p1);
            bb.expand_point(p2);
            let nvec = cross3(sub3(p1, p0), sub3(p2, p0));
            let nlen = norm3(nvec);
            let unit_n = if nlen > 1e-30 {
                scale3(nvec, 1.0 / nlen)
            } else {
                [0.0, 0.0, 0.0]
            };
            tris_xyz.push((p0, p1, p2));
            tri_normals.push(unit_n);
            orig_indices.push(idx);
            boxes.push(bb);
            centroids.push([
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ]);
        }

        let mut tri_order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n.saturating_mul(2).max(1));
        if n > 0 {
            Self::build_node(&mut nodes, &mut tri_order, &boxes, &centroids, 0, n);
        }
        Self {
            nodes,
            tri_order,
            tris_xyz,
            tri_normals,
            orig_indices,
        }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tri_order: &mut [usize],
        boxes: &[Aabb],
        centroids: &[[f64; 3]],
        start: usize,
        end: usize,
    ) -> usize {
        let mut bbox = Aabb::empty();
        let mut cbox = Aabb::empty();
        for &id in &tri_order[start..end] {
            bbox.expand_box(&boxes[id]);
            cbox.expand_point(centroids[id]);
        }
        let count = end - start;
        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bbox,
            left: 0,
            right: 0,
            start,
            count,
        });
        if count <= 4 {
            return node_idx;
        }
        let ext = [
            cbox.hi[0] - cbox.lo[0],
            cbox.hi[1] - cbox.lo[1],
            cbox.hi[2] - cbox.lo[2],
        ];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        tri_order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            centroids[a][axis]
                .partial_cmp(&centroids[b][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let left = Self::build_node(nodes, tri_order, boxes, centroids, start, mid);
        let right = Self::build_node(nodes, tri_order, boxes, centroids, mid, end);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    /// Return `(best_dist_sq, closest_point, orig_tri_index, unit_normal)`.
    fn query_closest(&self, p: [f64; 3]) -> (f64, [f64; 3], usize, [f64; 3]) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, p, 0, [0.0, 0.0, 0.0]);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = p;
        let mut best_local = 0usize;
        let mut stack = [0usize; 96];
        let mut top = 1usize;
        stack[0] = 0;

        while top > 0 {
            top -= 1;
            let ni = stack[top];
            let node = &self.nodes[ni];
            if node.bbox.dist_sq_to_point(p) > best_d2 {
                continue;
            }
            if node.count > 0 {
                for &tid in &self.tri_order[node.start..node.start + node.count] {
                    let (a, b, c) = self.tris_xyz[tid];
                    let q = closest_point_on_triangle(p, a, b, c);
                    let d2 = norm_sq3(sub3(p, q));
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        best_local = tid;
                    }
                }
            } else {
                let dl = self.nodes[node.left].bbox.dist_sq_to_point(p);
                let dr = self.nodes[node.right].bbox.dist_sq_to_point(p);
                if dl < dr {
                    if dr <= best_d2 && top < stack.len() {
                        stack[top] = node.right;
                        top += 1;
                    }
                    if dl <= best_d2 && top < stack.len() {
                        stack[top] = node.left;
                        top += 1;
                    }
                } else {
                    if dl <= best_d2 && top < stack.len() {
                        stack[top] = node.left;
                        top += 1;
                    }
                    if dr <= best_d2 && top < stack.len() {
                        stack[top] = node.right;
                        top += 1;
                    }
                }
            }
        }
        (
            best_d2,
            best_pt,
            self.orig_indices[best_local],
            self.tri_normals[best_local],
        )
    }

    /// Return best-matching original triangle index preferring normal alignment when near-tied.
    fn query_closest_normal_aware(
        &self,
        p: [f64; 3],
        face_normal: [f64; 3],
        tie_tol_sq: f64,
    ) -> (f64, usize) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, 0);
        }
        let (base_d2, _, base_orig, base_n) = self.query_closest(p);
        let base_align = dot3(face_normal, base_n).abs();
        if base_align >= 0.85 {
            return (base_d2, base_orig);
        }
        let search_rad_sq = (base_d2.sqrt() + tie_tol_sq.sqrt()).powi(2).max(tie_tol_sq);
        let mut best_score = base_d2 - 0.25 * tie_tol_sq * base_align;
        let mut best_orig = base_orig;
        let mut best_d2 = base_d2;
        let mut stack = [0usize; 96];
        let mut top = 1usize;
        stack[0] = 0;

        while top > 0 {
            top -= 1;
            let ni = stack[top];
            let node = &self.nodes[ni];
            if node.bbox.dist_sq_to_point(p) > search_rad_sq {
                continue;
            }
            if node.count > 0 {
                for &tid in &self.tri_order[node.start..node.start + node.count] {
                    let (a, b, c) = self.tris_xyz[tid];
                    let q = closest_point_on_triangle(p, a, b, c);
                    let d2 = norm_sq3(sub3(p, q));
                    if d2 <= search_rad_sq {
                        let align = dot3(face_normal, self.tri_normals[tid]).abs();
                        let score = d2 - 0.25 * tie_tol_sq * align;
                        if score < best_score {
                            best_score = score;
                            best_orig = self.orig_indices[tid];
                            best_d2 = d2;
                        }
                    }
                }
            } else {
                if self.nodes[node.left].bbox.dist_sq_to_point(p) <= search_rad_sq
                    && top < stack.len()
                {
                    stack[top] = node.left;
                    top += 1;
                }
                if self.nodes[node.right].bbox.dist_sq_to_point(p) <= search_rad_sq
                    && top < stack.len()
                {
                    stack[top] = node.right;
                    top += 1;
                }
            }
        }
        (best_d2, best_orig)
    }
}

/// Compute single tetrahedron quality metrics: `(det, min_dih_deg, max_dih_deg, aspect_ratio, min_e, max_e)`.
#[inline]
fn tet_quality_metrics(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
) -> (f64, f64, f64, f64, f64, f64) {
    let vs = [v0, v1, v2, v3];
    let det = tet_signed_det(v0, v1, v2, v3);
    let vol = det.abs() / 6.0;

    let mut min_e = f64::INFINITY;
    let mut max_e = 0.0f64;
    for &(a, b) in &LOCAL_EDGES {
        let len = norm3(sub3(vs[b], vs[a]));
        min_e = min_e.min(len);
        max_e = max_e.max(len);
    }

    let mut normals = [[0.0f64; 3]; 4];
    let mut sum_area = 0.0f64;
    let opp = [3usize, 2, 1, 0];
    for (fi, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        let mut n = cross3(sub3(vs[b], vs[a]), sub3(vs[c], vs[a]));
        let nlen = norm3(n);
        sum_area += 0.5 * nlen;
        if dot3(n, sub3(vs[opp[fi]], vs[a])) > 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        if nlen > 1e-30 {
            normals[fi] = scale3(n, 1.0 / nlen);
        }
    }

    let mut min_dih = 180.0f64;
    let mut max_dih = 0.0f64;
    for &(fa, fb) in &DIHEDRAL_PAIRS {
        let cos_a = (-dot3(normals[fa], normals[fb])).clamp(-1.0, 1.0);
        let deg = cos_a.acos().to_degrees();
        min_dih = min_dih.min(deg);
        max_dih = max_dih.max(deg);
    }

    let r_in = if sum_area > 1e-30 {
        3.0 * vol / sum_area
    } else {
        0.0
    };
    let aspect = if r_in > 1e-30 {
        max_e / (2.0 * 6.0_f64.sqrt() * r_in)
    } else {
        f64::INFINITY
    };
    (det, min_dih, max_dih, aspect, min_e, max_e)
}

fn dedupe_sorted(vals: &[f64], tol: f64) -> Vec<f64> {
    let mut s: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::with_capacity(s.len());
    for v in s {
        if let Some(&last) = out.last() {
            if v - last > tol {
                out.push(v);
            }
        } else {
            out.push(v);
        }
    }
    out
}

fn build_axis_coords(
    lo: f64,
    hi: f64,
    n_cells: usize,
    pad_frac: f64,
    extra: Option<&[f64]>,
) -> Vec<f64> {
    let span = (hi - lo).max(1e-9);
    let n = n_cells.max(1);
    let mut pts = Vec::with_capacity(n + 8);
    for i in 0..=n {
        pts.push(lo + span * (i as f64) / (n as f64));
    }
    if pad_frac > 0.0 {
        let pad = (pad_frac * span).max(span / (n as f64) * 0.5);
        pts.push(lo - pad);
        pts.push(hi + pad);
    }
    if let Some(ex) = extra {
        for &v in ex {
            if v.is_finite() {
                pts.push(v);
            }
        }
    }
    dedupe_sorted(&pts, 1e-11 * span)
}

/// Generate a conforming parity-alternating 6-tet Kuhn/Freudenthal background grid.
fn build_kuhn_background(xs: &[f64], ys: &[f64], zs: &[f64]) -> (Vec<[f64; 3]>, Vec<[i64; 4]>) {
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let nz = zs.len() - 1;
    let ny1 = ny + 1;
    let nz1 = nz + 1;

    let mut verts = Vec::with_capacity((nx + 1) * ny1 * nz1);
    for &x in xs {
        for &y in ys {
            for &z in zs {
                verts.push([x, y, z]);
            }
        }
    }
    let vid = |ix: usize, iy: usize, iz: usize| -> i64 { ((ix * ny1 + iy) * nz1 + iz) as i64 };

    let mut tets = Vec::with_capacity(nx * ny * nz * 6);
    for ix in 0..nx {
        let flip_x = (ix & 1) == 1;
        for iy in 0..ny {
            let flip_y = (iy & 1) == 1;
            for iz in 0..nz {
                let flip_z = (iz & 1) == 1;
                for corners in KUHN_TETS {
                    let mut nd = [0i64; 4];
                    for (k, (dx, dy, dz)) in corners.iter().enumerate() {
                        let gx = ix + if flip_x { 1 - dx } else { *dx };
                        let gy = iy + if flip_y { 1 - dy } else { *dy };
                        let gz = iz + if flip_z { 1 - dz } else { *dz };
                        nd[k] = vid(gx, gy, gz);
                    }
                    tets.push(orient_tet_positive(&verts, nd));
                }
            }
        }
    }
    (verts, tets)
}

/// Output structure of the clean-room `tet_wild_3d` tetrahedralization pipeline.
pub struct WildTetMeshResult {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[i64; 4]>,
    pub tet_tags: Vec<i64>,
    pub tris: Vec<[i64; 3]>,
    pub tri_tags: Vec<i64>,
    pub n_inverted: usize,
    pub n_degenerate: usize,
    pub n_hanging_nodes: usize,
    pub n_nonmanifold_faces: usize,
    pub min_det: f64,
    pub min_dihedral_deg: f64,
    pub max_aspect_ratio: f64,
    pub total_volume_m3: f64,
    pub envelope_eps: f64,
    pub max_envelope_error_m: f64,
    pub within_envelope_fraction: f64,
    pub envelope_satisfied: bool,
    pub n_vertices_snapped: usize,
}

/// Core pure-Rust clean-room GWN + floating-point envelope-constrained 3D tetrahedralizer.
#[allow(clippy::too_many_arguments)]
pub fn tetrahedralize_surface_wild_core(
    surf_verts: &[[f64; 3]],
    surf_tris: &[[i64; 3]],
    surf_region_ids: Option<&[i64]>,
    surf_tri_tags: Option<&[i64]>,
    grid_res: [usize; 3],
    envelope_eps: Option<f64>,
    n_refine_levels: usize,
    gwn_threshold: f64,
    pad_fraction: f64,
    boolean_mode: &str,
    region_priority: Option<&[i64]>,
    smooth_iters: usize,
    min_dihedral_guard_deg: f64,
    extra_x: Option<&[f64]>,
    extra_y: Option<&[f64]>,
    extra_z: Option<&[f64]>,
) -> Result<WildTetMeshResult, String> {
    if surf_verts.len() < 3 || surf_tris.is_empty() {
        return Err("Input surface must contain at least 3 vertices and 1 triangle".into());
    }
    for &[i0, i1, i2] in surf_tris {
        if i0 < 0
            || i1 < 0
            || i2 < 0
            || (i0 as usize) >= surf_verts.len()
            || (i1 as usize) >= surf_verts.len()
            || (i2 as usize) >= surf_verts.len()
        {
            return Err("Surface triangle index out of bounds".into());
        }
    }
    if let Some(rids) = surf_region_ids {
        if rids.len() != surf_tris.len() {
            return Err("surf_region_ids length must match surf_tris length".into());
        }
    }
    if let Some(ttags) = surf_tri_tags {
        if ttags.len() != surf_tris.len() {
            return Err("surf_tri_tags length must match surf_tris length".into());
        }
    }
    if !matches!(boolean_mode, "union_priority" | "difference" | "intersection") {
        return Err(format!(
            "Unsupported boolean_mode {boolean_mode:?}; expected 'union_priority', 'difference', or 'intersection'"
        ));
    }

    // 1. Compute global & per-region bounding boxes and triangle groups
    let mut gbox = Aabb::empty();
    for &p in surf_verts {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err("Input surface vertices contain non-finite coordinates".into());
        }
        gbox.expand_point(p);
    }
    let diag = norm3(sub3(gbox.hi, gbox.lo)).max(1e-9);
    let eps = match envelope_eps {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => 0.02 * diag,
    };

    let mut region_tri_indices: HashMap<i64, Vec<usize>> = HashMap::new();
    for ti in 0..surf_tris.len() {
        let rid = surf_region_ids.map_or(1, |r| r[ti]);
        region_tri_indices.entry(rid).or_default().push(ti);
    }
    let mut priority: Vec<i64> = if let Some(rp) = region_priority {
        rp.iter()
            .copied()
            .filter(|r| region_tri_indices.contains_key(r))
            .collect()
    } else {
        let mut ks: Vec<i64> = region_tri_indices.keys().copied().collect();
        ks.sort_unstable();
        ks
    };
    if priority.is_empty() {
        let mut ks: Vec<i64> = region_tri_indices.keys().copied().collect();
        ks.sort_unstable();
        priority = ks;
    }

    // Build per-region triangle lists and AABB BVHs
    let all_indices: Vec<usize> = (0..surf_tris.len()).collect();
    let global_bvh = TriBvh::build(surf_verts, surf_tris, &all_indices);
    let mut region_tris: HashMap<i64, Vec<[i64; 3]>> = HashMap::new();
    let mut region_bvhs: HashMap<i64, TriBvh> = HashMap::new();
    let mut region_boxes: HashMap<i64, Aabb> = HashMap::new();
    for (&rid, idxs) in &region_tri_indices {
        let tris_r: Vec<[i64; 3]> = idxs.iter().map(|&i| surf_tris[i]).collect();
        let mut rb = Aabb::empty();
        for &[a, b, c] in &tris_r {
            rb.expand_point(surf_verts[a as usize]);
            rb.expand_point(surf_verts[b as usize]);
            rb.expand_point(surf_verts[c as usize]);
        }
        region_bvhs.insert(rid, TriBvh::build(surf_verts, surf_tris, idxs));
        region_tris.insert(rid, tris_r);
        region_boxes.insert(rid, rb);
    }

    // Include exact global bbox planes (and optional user coordinate hints) in background grid
    let xs = build_axis_coords(gbox.lo[0], gbox.hi[0], grid_res[0], pad_fraction, extra_x);
    let ys = build_axis_coords(gbox.lo[1], gbox.hi[1], grid_res[1], pad_fraction, extra_y);
    let zs = build_axis_coords(gbox.lo[2], gbox.hi[2], grid_res[2], pad_fraction, extra_z);

    let (mut bg_verts, mut bg_tets) = build_kuhn_background(&xs, &ys, &zs);
    let mut bg_tags = vec![1i64; bg_tets.len()];
    let empty_tris: Vec<[i64; 3]> = Vec::new();
    let empty_tri_tags: Vec<i64> = Vec::new();

    // Auto-detect region winding sign once on initial coarse centroids
    let mut region_sign: HashMap<i64, f64> = HashMap::new();
    {
        let init_cens: Vec<[f64; 3]> = bg_tets
            .par_iter()
            .map(|&nd| {
                let p0 = bg_verts[nd[0] as usize];
                let p1 = bg_verts[nd[1] as usize];
                let p2 = bg_verts[nd[2] as usize];
                let p3 = bg_verts[nd[3] as usize];
                [
                    0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                    0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                    0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                ]
            })
            .collect();
        for &rid in &priority {
            let w = compute_gwn_core(&init_cens, surf_verts, &region_tris[&rid]);
            let mut w_min = f64::INFINITY;
            let mut w_max = f64::NEG_INFINITY;
            for &val in &w {
                w_min = w_min.min(val);
                w_max = w_max.max(val);
            }
            let sgn = if w_max < 0.25 && w_min < -0.5 {
                -1.0
            } else {
                1.0
            };
            region_sign.insert(rid, sgn);
        }
    }

    // 2. Adaptive conforming Red-Green refinement (`amr_nvb`) along non-grid-aligned surfaces
    let plane_tol = 1e-10 * diag;
    for _lvl in 0..n_refine_levels {
        // Compute per-region GWN on all current vertices in parallel
        let mut vert_inside_by_region: Vec<Vec<bool>> = Vec::with_capacity(priority.len());
        for &rid in &priority {
            let sgn = region_sign[&rid];
            let wv = compute_gwn_core(&bg_verts, surf_verts, &region_tris[&rid]);
            vert_inside_by_region.push(wv.into_iter().map(|val| sgn * val > gwn_threshold).collect());
        }

        // Compute per-vertex distance to nearest input triangle
        let vert_dist: Vec<f64> = bg_verts
            .par_iter()
            .map(|&p| global_bvh.query_closest(p).0.sqrt())
            .collect();

        let marked: Vec<bool> = bg_tets
            .par_iter()
            .map(|&nd| {
                let mut straddles_any = false;
                for reg_in in &vert_inside_by_region {
                    let b0 = reg_in[nd[0] as usize];
                    if reg_in[nd[1] as usize] != b0
                        || reg_in[nd[2] as usize] != b0
                        || reg_in[nd[3] as usize] != b0
                    {
                        straddles_any = true;
                        break;
                    }
                }
                if !straddles_any {
                    return false;
                }
                // Check if tet sits cleanly on a grid-aligned plane (all boundary verts exact on surf)
                let p0 = bg_verts[nd[0] as usize];
                let p1 = bg_verts[nd[1] as usize];
                let p2 = bg_verts[nd[2] as usize];
                let p3 = bg_verts[nd[3] as usize];
                let cen = [
                    0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                    0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                    0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                ];
                let mut max_edge = 0.0f64;
                let pts = [p0, p1, p2, p3];
                for &(a, b) in &LOCAL_EDGES {
                    max_edge = max_edge.max(norm3(sub3(pts[b], pts[a])));
                }
                // Count vertices already exact on a surface triangle
                let n_exact = nd
                    .iter()
                    .filter(|&&vid| vert_dist[vid as usize] <= plane_tol)
                    .count();
                let d_cen = global_bvh.query_closest(cen).0.sqrt();
                // Refine if straddling and either non-planar (n_exact < 3) or centroid outside envelope
                n_exact < 3 || (d_cen > eps && max_edge > 2.0 * eps)
            })
            .collect();

        if !marked.iter().any(|&m| m) {
            break;
        }
        let (nv, nt, ntg, _, _) = refine_tet_mesh_nvb_core(
            &bg_verts,
            &bg_tets,
            &bg_tags,
            &empty_tris,
            &empty_tri_tags,
            &marked,
        );
        bg_verts = nv;
        bg_tets = nt;
        bg_tags = ntg;
    }

    // 3. Multi-material GWN classification & boolean filtering on refined tet centroids
    let centroids: Vec<[f64; 3]> = bg_tets
        .par_iter()
        .map(|&nd| {
            let p0 = bg_verts[nd[0] as usize];
            let p1 = bg_verts[nd[1] as usize];
            let p2 = bg_verts[nd[2] as usize];
            let p3 = bg_verts[nd[3] as usize];
            [
                0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
            ]
        })
        .collect();

    let mut gwn_by_region: HashMap<i64, Vec<f64>> = HashMap::with_capacity(priority.len());
    for &rid in &priority {
        let sgn = region_sign[&rid];
        let mut w = compute_gwn_core(&centroids, surf_verts, &region_tris[&rid]);
        if sgn < 0.0 {
            for val in &mut w {
                *val = -*val;
            }
        }
        gwn_by_region.insert(rid, w);
    }

    let mut kept_tets: Vec<[i64; 4]> = Vec::with_capacity(bg_tets.len());
    let mut kept_tags: Vec<i64> = Vec::with_capacity(bg_tets.len());

    for (e, &nd) in bg_tets.iter().enumerate() {
        let assigned_tag: i64 = match boolean_mode {
            "union_priority" => {
                let mut tg = 0i64;
                for &rid in &priority {
                    if gwn_by_region[&rid][e] > gwn_threshold {
                        tg = rid;
                    }
                }
                tg
            }
            "difference"
                if gwn_by_region[&priority[0]][e] > gwn_threshold
                    && priority[1..]
                        .iter()
                        .all(|&rid| gwn_by_region[&rid][e] <= gwn_threshold) =>
            {
                priority[0]
            }
            "intersection"
                if priority
                    .iter()
                    .all(|&rid| gwn_by_region[&rid][e] > gwn_threshold) =>
            {
                *priority.last().unwrap_or(&1)
            }
            _ => 0,
        };
        if assigned_tag != 0 {
            kept_tets.push(orient_tet_positive(&bg_verts, nd));
            kept_tags.push(assigned_tag);
        }
    }

    if kept_tets.is_empty() {
        return Err(
            "Generalized Winding Number filtering produced 0 interior tetrahedra; check input surface orientation or grid resolution"
                .into(),
        );
    }

    // Compact referenced vertices
    let mut v_remap: HashMap<i64, i64> = HashMap::with_capacity(bg_verts.len());
    let mut verts: Vec<[f64; 3]> = Vec::new();
    for nd in &mut kept_tets {
        for slot in nd.iter_mut() {
            let old = *slot;
            let nid = *v_remap.entry(old).or_insert_with(|| {
                let id = verts.len() as i64;
                verts.push(bg_verts[old as usize]);
                id
            });
            *slot = nid;
        }
    }

    // 4. Floating-point envelope vertex snapping + quality-guarded interior smoothing
    let n_v = verts.len();
    let mut v_to_tets: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    let mut v_neighbors: Vec<HashSet<usize>> = vec![HashSet::new(); n_v];
    for (e, &nd) in kept_tets.iter().enumerate() {
        for &vid in &nd {
            v_to_tets[vid as usize].push(e);
        }
        for &(a, b) in &LOCAL_EDGES {
            let ua = nd[a] as usize;
            let ub = nd[b] as usize;
            v_neighbors[ua].insert(ub);
            v_neighbors[ub].insert(ua);
        }
    }

    // Face incidence -> identify exterior boundary vertices & multi-material interface vertices
    let mut face_owners: HashMap<(i64, i64, i64), Vec<(usize, i64)>> =
        HashMap::with_capacity(kept_tets.len() * 2 + 16);
    for (e, &nd) in kept_tets.iter().enumerate() {
        let tg = kept_tags[e];
        for &(a, b, c) in &LOCAL_FACES {
            face_owners
                .entry(sort3(nd[a], nd[b], nd[c]))
                .or_default()
                .push((e, tg));
        }
    }

    // Track per-vertex: is_boundary, target snap region (interface overrides outer boundary),
    // and planar locks on exact global bbox faces so waveport planes stay 100% flat.
    let mut is_surface_v = vec![false; n_v];
    let mut is_ext_boundary_v = vec![false; n_v];
    let mut snap_region: Vec<Option<i64>> = vec![None; n_v];
    let mut is_interface_v = vec![false; n_v];
    let mut bfaces_guard: Vec<[usize; 3]> = Vec::new();
    let mut v_to_bfaces: Vec<Vec<usize>> = vec![Vec::new(); n_v];

    // Priority rank lookup (higher index = higher priority)
    let prio_rank: HashMap<i64, usize> = priority
        .iter()
        .enumerate()
        .map(|(i, &r)| (r, i))
        .collect();

    for (&(a, b, c), owners) in &face_owners {
        if owners.len() == 1 {
            let reg = owners[0].1;
            let fi = bfaces_guard.len();
            let f_idx = [a as usize, b as usize, c as usize];
            bfaces_guard.push(f_idx);
            for v in f_idx {
                is_surface_v[v] = true;
                is_ext_boundary_v[v] = true;
                v_to_bfaces[v].push(fi);
                if !is_interface_v[v] {
                    snap_region[v] = Some(reg);
                }
            }
        } else if owners.len() == 2 && owners[0].1 != owners[1].1 {
            let r0 = owners[0].1;
            let r1 = owners[1].1;
            let hi_r = if prio_rank.get(&r1).copied().unwrap_or(0)
                >= prio_rank.get(&r0).copied().unwrap_or(0)
            {
                r1
            } else {
                r0
            };
            for v in [a as usize, b as usize, c as usize] {
                is_surface_v[v] = true;
                is_interface_v[v] = true;
                snap_region[v] = Some(hi_r);
            }
        }
    }
    let bverts_guard: Vec<usize> = (0..n_v).filter(|&v| is_ext_boundary_v[v]).collect();
    let clear_tol = (20.0 * (1e-7 * diag).max(1e-12)).max(1e-6 * diag);
    let clear_sq = clear_tol * clear_tol;

    // Detect flat bbox boundary locks for vertices already sitting exactly on gbox boundary planes
    let mut lock_axis = vec![[false; 3]; n_v];
    for v in 0..n_v {
        if !is_surface_v[v] {
            continue;
        }
        let p = verts[v];
        for d in 0..3 {
            if (p[d] - gbox.lo[d]).abs() <= plane_tol || (p[d] - gbox.hi[d]).abs() <= plane_tol {
                lock_axis[v][d] = true;
            }
        }
    }

    let det_floor = 1e-24 * diag * diag * diag;
    let try_move_vertex = |verts_cur: &mut [[f64; 3]],
                           v: usize,
                           target: [f64; 3],
                           min_dih_guard: f64|
     -> bool {
        let orig = verts_cur[v];
        let mut delta = sub3(target, orig);
        for d in 0..3 {
            if lock_axis[v][d] {
                delta[d] = 0.0;
            }
        }
        if norm_sq3(delta) <= 1e-30 {
            return false;
        }

        // Capture incident tet baseline det and min dihedral
        let inc = &v_to_tets[v];
        let mut base_dets = Vec::with_capacity(inc.len());
        let mut base_dihs = Vec::with_capacity(inc.len());
        for &e in inc {
            let nd = kept_tets[e];
            let (det, mdih, _, _, _, _) = tet_quality_metrics(
                verts_cur[nd[0] as usize],
                verts_cur[nd[1] as usize],
                verts_cur[nd[2] as usize],
                verts_cur[nd[3] as usize],
            );
            base_dets.push(det);
            base_dihs.push(mdih);
        }

        for &alpha in &[1.0_f64, 0.75, 0.5, 0.25, 0.1] {
            let cand = add3(orig, scale3(delta, alpha));
            verts_cur[v] = cand;
            let mut ok = true;
            for (k, &e) in inc.iter().enumerate() {
                let nd = kept_tets[e];
                let (det_n, mdih_n, _, _, _, _) = tet_quality_metrics(
                    verts_cur[nd[0] as usize],
                    verts_cur[nd[1] as usize],
                    verts_cur[nd[2] as usize],
                    verts_cur[nd[3] as usize],
                );
                let det_req = (0.15 * base_dets[k]).max(det_floor);
                let dih_req = base_dihs[k].min(min_dih_guard);
                if det_n <= det_req || mdih_n < dih_req {
                    ok = false;
                    break;
                }
            }
            // Boundary self-contact / T-junction guard: prevent snapping a boundary vertex onto
            // any non-incident boundary face (preserves n_hanging_nodes == 0 invariant).
            if ok && is_ext_boundary_v[v] {
                for &[fa, fb, fc] in &bfaces_guard {
                    if fa == v || fb == v || fc == v {
                        continue;
                    }
                    let p0 = verts_cur[fa];
                    let p1 = verts_cur[fb];
                    let p2 = verts_cur[fc];
                    if cand[0] < p0[0].min(p1[0]).min(p2[0]) - clear_tol
                        || cand[0] > p0[0].max(p1[0]).max(p2[0]) + clear_tol
                        || cand[1] < p0[1].min(p1[1]).min(p2[1]) - clear_tol
                        || cand[1] > p0[1].max(p1[1]).max(p2[1]) + clear_tol
                        || cand[2] < p0[2].min(p1[2]).min(p2[2]) - clear_tol
                        || cand[2] > p0[2].max(p1[2]).max(p2[2]) + clear_tol
                    {
                        continue;
                    }
                    let qf = closest_point_on_triangle(cand, p0, p1, p2);
                    if norm_sq3(sub3(cand, qf)) <= clear_sq {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && is_ext_boundary_v[v] {
                'inc_face_chk: for &fi in &v_to_bfaces[v] {
                    let [fa, fb, fc] = bfaces_guard[fi];
                    let p0 = verts_cur[fa];
                    let p1 = verts_cur[fb];
                    let p2 = verts_cur[fc];
                    let flo = [
                        p0[0].min(p1[0]).min(p2[0]) - clear_tol,
                        p0[1].min(p1[1]).min(p2[1]) - clear_tol,
                        p0[2].min(p1[2]).min(p2[2]) - clear_tol,
                    ];
                    let fhi = [
                        p0[0].max(p1[0]).max(p2[0]) + clear_tol,
                        p0[1].max(p1[1]).max(p2[1]) + clear_tol,
                        p0[2].max(p1[2]).max(p2[2]) + clear_tol,
                    ];
                    for &u in &bverts_guard {
                        if u == fa || u == fb || u == fc {
                            continue;
                        }
                        let pu = verts_cur[u];
                        if pu[0] < flo[0]
                            || pu[0] > fhi[0]
                            || pu[1] < flo[1]
                            || pu[1] > fhi[1]
                            || pu[2] < flo[2]
                            || pu[2] > fhi[2]
                        {
                            continue;
                        }
                        let qf = closest_point_on_triangle(pu, p0, p1, p2);
                        if norm_sq3(sub3(pu, qf)) <= clear_sq {
                            ok = false;
                            break 'inc_face_chk;
                        }
                    }
                }
            }
            if ok {
                return true;
            }
        }
        verts_cur[v] = orig;
        false
    };

    // Envelope snap pass 1 (pull near-surface vertices smoothly onto exact input surface)
    let mut n_snapped = 0usize;
    let run_snap_pass = |verts_cur: &mut [[f64; 3]]| -> usize {
        let mut moved_cnt = 0usize;
        for v in 0..n_v {
            let Some(rid) = snap_region[v] else {
                continue;
            };
            let p = verts_cur[v];
            let bvh = region_bvhs.get(&rid).unwrap_or(&global_bvh);
            let (d2, q, _, _) = bvh.query_closest(p);
            let dist = d2.sqrt();
            if dist <= plane_tol {
                continue;
            }
            // Compute local min incident edge length to prevent pulling across missing-face holes
            let mut min_inc_edge = f64::INFINITY;
            for &nb in &v_neighbors[v] {
                min_inc_edge = min_inc_edge.min(norm3(sub3(verts_cur[nb], p)));
            }
            let max_snap = (1.25 * eps).max(0.65 * min_inc_edge).min(0.45 * diag);
            if dist <= max_snap && try_move_vertex(verts_cur, v, q, min_dihedral_guard_deg) {
                moved_cnt += 1;
            }
        }
        moved_cnt
    };

    n_snapped += run_snap_pass(&mut verts);

    // Quality-guarded Laplacian smoothing on strictly interior vertices
    for _ in 0..smooth_iters {
        let snapshot = verts.clone();
        for v in 0..n_v {
            if is_surface_v[v] || v_neighbors[v].is_empty() {
                continue;
            }
            let mut avg = [0.0f64; 3];
            let inv_deg = 1.0 / (v_neighbors[v].len() as f64);
            for &nb in &v_neighbors[v] {
                avg[0] += snapshot[nb][0] * inv_deg;
                avg[1] += snapshot[nb][1] * inv_deg;
                avg[2] += snapshot[nb][2] * inv_deg;
            }
            let damped = add3(scale3(snapshot[v], 0.65), scale3(avg, 0.35));
            let _ = try_move_vertex(&mut verts, v, damped, min_dihedral_guard_deg.max(6.0));
        }
    }

    if smooth_iters > 0 {
        n_snapped += run_snap_pass(&mut verts);
    }

    // 5. Extract conforming exterior boundary + multi-material interface triangles & inherit tags
    let mut out_tris: Vec<[i64; 3]> = Vec::new();
    let mut out_tri_tags: Vec<i64> = Vec::new();
    let tie_tol_sq = (1e-4 * diag).powi(2);

    // Deterministic order over faces
    let mut face_keys: Vec<(i64, i64, i64)> = face_owners.keys().copied().collect();
    face_keys.sort_unstable();

    for key in face_keys {
        let owners = &face_owners[&key];
        if owners.len() == 1 {
            let (e0, reg0) = owners[0];
            let nd = kept_tets[e0];
            let (a, b, c) = key;
            // Find opposite 4th vertex in tet to orient face outward
            let opp_v = nd
                .iter()
                .copied()
                .find(|&x| x != a && x != b && x != c)
                .unwrap_or(nd[0]);
            let pa = verts[a as usize];
            let pb = verts[b as usize];
            let pc = verts[c as usize];
            let popp = verts[opp_v as usize];
            let nvec = cross3(sub3(pb, pa), sub3(pc, pa));
            let tri_out = if dot3(nvec, sub3(popp, pa)) > 0.0 {
                [a, c, b]
            } else {
                [a, b, c]
            };
            let p0 = verts[tri_out[0] as usize];
            let p1 = verts[tri_out[1] as usize];
            let p2 = verts[tri_out[2] as usize];
            let fcen = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let fn_raw = cross3(sub3(p1, p0), sub3(p2, p0));
            let fn_len = norm3(fn_raw);
            let fn_unit = if fn_len > 1e-30 {
                scale3(fn_raw, 1.0 / fn_len)
            } else {
                [0.0, 0.0, 0.0]
            };

            let tag_val = if let Some(ttags) = surf_tri_tags {
                let bvh = region_bvhs.get(&reg0).unwrap_or(&global_bvh);
                let (_, nearest_idx) = bvh.query_closest_normal_aware(fcen, fn_unit, tie_tol_sq);
                ttags[nearest_idx]
            } else {
                10
            };
            out_tris.push(tri_out);
            out_tri_tags.push(tag_val);
        } else if owners.len() == 2 && owners[0].1 != owners[1].1 {
            let (r0, r1) = (owners[0].1, owners[1].1);
            let hi_r = if prio_rank.get(&r1).copied().unwrap_or(0)
                >= prio_rank.get(&r0).copied().unwrap_or(0)
            {
                r1
            } else {
                r0
            };
            let (a, b, c) = key;
            let pa = verts[a as usize];
            let pb = verts[b as usize];
            let pc = verts[c as usize];
            let fcen = [
                (pa[0] + pb[0] + pc[0]) / 3.0,
                (pa[1] + pb[1] + pc[1]) / 3.0,
                (pa[2] + pb[2] + pc[2]) / 3.0,
            ];
            let fn_raw = cross3(sub3(pb, pa), sub3(pc, pa));
            let fn_len = norm3(fn_raw);
            let fn_unit = if fn_len > 1e-30 {
                scale3(fn_raw, 1.0 / fn_len)
            } else {
                [0.0, 0.0, 0.0]
            };
            let tag_val = if let Some(ttags) = surf_tri_tags {
                let bvh = region_bvhs.get(&hi_r).unwrap_or(&global_bvh);
                let (_, nearest_idx) = bvh.query_closest_normal_aware(fcen, fn_unit, tie_tol_sq);
                ttags[nearest_idx]
            } else {
                100 + hi_r
            };
            out_tris.push([a, b, c]);
            out_tri_tags.push(tag_val);
        }
    }

    // 6. Built-in quality, inversion, hanging-node & envelope audit
    let per_tet: Vec<(f64, f64, f64, f64, f64, f64)> = kept_tets
        .par_iter()
        .map(|&nd| {
            tet_quality_metrics(
                verts[nd[0] as usize],
                verts[nd[1] as usize],
                verts[nd[2] as usize],
                verts[nd[3] as usize],
            )
        })
        .collect();

    let mut n_inv = 0usize;
    let mut n_deg = 0usize;
    let mut min_det = f64::INFINITY;
    let mut min_dih = 180.0f64;
    let mut max_ar = 0.0f64;
    let mut total_vol = 0.0f64;
    for (det, dlo, _, ar, _, _) in per_tet {
        if det < 0.0 {
            n_inv += 1;
        }
        if det.abs() <= 1e-36 {
            n_deg += 1;
        }
        min_det = min_det.min(det);
        min_dih = min_dih.min(dlo);
        max_ar = max_ar.max(ar);
        total_vol += det.abs() / 6.0;
    }

    let mut bfaces: Vec<(i64, i64, i64)> = Vec::new();
    let mut n_nonman = 0usize;
    for (&k, owners) in &face_owners {
        if owners.len() == 1 {
            bfaces.push(k);
        } else if owners.len() > 2 {
            n_nonman += 1;
        }
    }

    // Exact boundary hanging-node check (matching rf_mesher::audit_tet_mesh_quality_rs)
    let mut bvert_set: HashSet<i64> = HashSet::with_capacity(bfaces.len());
    for &(a, b, c) in &bfaces {
        bvert_set.insert(a);
        bvert_set.insert(b);
        bvert_set.insert(c);
    }
    let bverts: Vec<i64> = bvert_set.into_iter().collect();
    let hang_tol = (1e-7 * diag).max(1e-12);
    let hanging_sets: Vec<Vec<i64>> = bfaces
        .par_iter()
        .map(|&(a, b, c)| {
            let p0 = verts[a as usize];
            let p1 = verts[b as usize];
            let p2 = verts[c as usize];
            let flo = [
                p0[0].min(p1[0]).min(p2[0]) - hang_tol,
                p0[1].min(p1[1]).min(p2[1]) - hang_tol,
                p0[2].min(p1[2]).min(p2[2]) - hang_tol,
            ];
            let fhi = [
                p0[0].max(p1[0]).max(p2[0]) + hang_tol,
                p0[1].max(p1[1]).max(p2[1]) + hang_tol,
                p0[2].max(p1[2]).max(p2[2]) + hang_tol,
            ];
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
                let pv = verts[vid as usize];
                if pv[0] < flo[0]
                    || pv[0] > fhi[0]
                    || pv[1] < flo[1]
                    || pv[1] > fhi[1]
                    || pv[2] < flo[2]
                    || pv[2] > fhi[2]
                {
                    continue;
                }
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
                    let d_c = norm3(sub3(pv, p0))
                        .min(norm3(sub3(pv, p1)))
                        .min(norm3(sub3(pv, p2)));
                    if d_c > hang_tol {
                        found.push(vid);
                    }
                }
            }
            found
        })
        .collect();
    let mut hang_unique: HashSet<i64> = HashSet::new();
    for hs in hanging_sets {
        hang_unique.extend(hs);
    }

    // Measure floating-point envelope fidelity on surface vertices
    let mut max_env_err = 0.0f64;
    let mut n_surf_total = 0usize;
    let mut n_surf_within = 0usize;
    for v in 0..n_v {
        let Some(rid) = snap_region[v] else {
            continue;
        };
        n_surf_total += 1;
        let bvh = region_bvhs.get(&rid).unwrap_or(&global_bvh);
        let dist = bvh.query_closest(verts[v]).0.sqrt();
        max_env_err = max_env_err.max(dist);
        if dist <= eps + 1e-12 * diag {
            n_surf_within += 1;
        }
    }
    let within_frac = if n_surf_total > 0 {
        (n_surf_within as f64) / (n_surf_total as f64)
    } else {
        1.0
    };
    let env_sat = max_env_err <= eps + 1e-12 * diag;

    let _ = region_boxes;
    Ok(WildTetMeshResult {
        vertices: verts,
        tets: kept_tets,
        tet_tags: kept_tags,
        tris: out_tris,
        tri_tags: out_tri_tags,
        n_inverted: n_inv,
        n_degenerate: n_deg,
        n_hanging_nodes: hang_unique.len(),
        n_nonmanifold_faces: n_nonman,
        min_det,
        min_dihedral_deg: min_dih,
        max_aspect_ratio: max_ar,
        total_volume_m3: total_vol,
        envelope_eps: eps,
        max_envelope_error_m: max_env_err,
        within_envelope_fraction: within_frac,
        envelope_satisfied: env_sat,
        n_vertices_snapped: n_snapped,
    })
}

/// Exact `rayon`-parallel Generalized Winding Number (Van Oosterom-Strackee solid angle).
#[pyfunction]
pub fn compute_gwn_rs<'py>(
    py: Python<'py>,
    query_pts: PyReadonlyArray2<'py, f64>,
    surf_verts: PyReadonlyArray2<'py, f64>,
    surf_tris: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let q_a = query_pts.as_array();
    let v_a = surf_verts.as_array();
    let t_a = surf_tris.as_array();
    if q_a.ncols() != 3 || v_a.ncols() != 3 || t_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "query_pts, surf_verts must be (N, 3) and surf_tris must be (M, 3)",
        ));
    }
    let q_vec: Vec<[f64; 3]> = (0..q_a.nrows())
        .map(|i| [q_a[[i, 0]], q_a[[i, 1]], q_a[[i, 2]]])
        .collect();
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let t_vec: Vec<[i64; 3]> = (0..t_a.nrows())
        .map(|i| [t_a[[i, 0]], t_a[[i, 1]], t_a[[i, 2]]])
        .collect();

    let out = py.allow_threads(|| compute_gwn_core(&q_vec, &v_vec, &t_vec));
    Ok(PyArray1::from_vec(py, out))
}

/// Clean-room Apache-2.0 GWN + floating-point envelope-constrained 3D tetrahedralizer.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    surf_verts,
    surf_tris,
    surf_region_ids = None,
    surf_tri_tags = None,
    grid_res = (6, 6, 6),
    envelope_eps = None,
    n_refine_levels = 1,
    gwn_threshold = 0.5,
    pad_fraction = 0.05,
    boolean_mode = "union_priority",
    region_priority = None,
    smooth_iters = 2,
    min_dihedral_guard_deg = 5.0,
    extra_x = None,
    extra_y = None,
    extra_z = None,
))]
pub fn tetrahedralize_surface_wild_rs<'py>(
    py: Python<'py>,
    surf_verts: PyReadonlyArray2<'py, f64>,
    surf_tris: PyReadonlyArray2<'py, i64>,
    surf_region_ids: Option<PyReadonlyArray1<'py, i64>>,
    surf_tri_tags: Option<PyReadonlyArray1<'py, i64>>,
    grid_res: (usize, usize, usize),
    envelope_eps: Option<f64>,
    n_refine_levels: usize,
    gwn_threshold: f64,
    pad_fraction: f64,
    boolean_mode: &str,
    region_priority: Option<Vec<i64>>,
    smooth_iters: usize,
    min_dihedral_guard_deg: f64,
    extra_x: Option<PyReadonlyArray1<'py, f64>>,
    extra_y: Option<PyReadonlyArray1<'py, f64>>,
    extra_z: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = surf_verts.as_array();
    let t_a = surf_tris.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "surf_verts must be (N, 3) and surf_tris must be (M, 3)",
        ));
    }
    let v_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let t_vec: Vec<[i64; 3]> = (0..t_a.nrows())
        .map(|i| [t_a[[i, 0]], t_a[[i, 1]], t_a[[i, 2]]])
        .collect();
    let rid_vec = match surf_region_ids {
        Some(a) => Some(a.as_slice()?.to_vec()),
        None => None,
    };
    let ttag_vec = match surf_tri_tags {
        Some(a) => Some(a.as_slice()?.to_vec()),
        None => None,
    };
    let ex_vec = match extra_x {
        Some(a) => Some(a.as_slice()?.to_vec()),
        None => None,
    };
    let ey_vec = match extra_y {
        Some(a) => Some(a.as_slice()?.to_vec()),
        None => None,
    };
    let ez_vec = match extra_z {
        Some(a) => Some(a.as_slice()?.to_vec()),
        None => None,
    };
    let mode_owned = boolean_mode.to_string();

    let res = py
        .allow_threads(|| {
            tetrahedralize_surface_wild_core(
                &v_vec,
                &t_vec,
                rid_vec.as_deref(),
                ttag_vec.as_deref(),
                [grid_res.0, grid_res.1, grid_res.2],
                envelope_eps,
                n_refine_levels,
                gwn_threshold,
                pad_fraction,
                &mode_owned,
                region_priority.as_deref(),
                smooth_iters,
                min_dihedral_guard_deg,
                ex_vec.as_deref(),
                ey_vec.as_deref(),
                ez_vec.as_deref(),
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = res.vertices.len();
    let n_t = res.tets.len();
    let n_f = res.tris.len();
    let v_flat: Vec<f64> = res.vertices.into_iter().flatten().collect();
    let t_flat: Vec<i64> = res.tets.into_iter().flatten().collect();
    let f_flat: Vec<i64> = res.tris.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item("tet_tags", PyArray1::from_vec(py, res.tet_tags))?;
    out.set_item("tris", PyArray1::from_vec(py, f_flat).reshape([n_f, 3])?)?;
    out.set_item("tri_tags", PyArray1::from_vec(py, res.tri_tags))?;
    out.set_item("n_inverted", res.n_inverted)?;
    out.set_item("n_degenerate", res.n_degenerate)?;
    out.set_item("n_hanging_nodes", res.n_hanging_nodes)?;
    out.set_item("n_nonmanifold_faces", res.n_nonmanifold_faces)?;
    out.set_item("min_det", res.min_det)?;
    out.set_item("min_dihedral_deg", res.min_dihedral_deg)?;
    out.set_item("max_aspect_ratio", res.max_aspect_ratio)?;
    out.set_item("total_volume_m3", res.total_volume_m3)?;
    out.set_item("envelope_eps", res.envelope_eps)?;
    out.set_item("max_envelope_error_m", res.max_envelope_error_m)?;
    out.set_item("within_envelope_fraction", res.within_envelope_fraction)?;
    out.set_item("envelope_satisfied", res.envelope_satisfied)?;
    out.set_item("n_vertices_snapped", res.n_vertices_snapped)?;
    out.set_item("mesher_backend", "tet_wild_3d_rs")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box_surface(lo: [f64; 3], hi: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[i64; 3]>, Vec<i64>) {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        let v = vec![
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward-oriented CCW faces
        let tris = vec![
            [0, 3, 2],
            [0, 2, 1], // z = z0 (port 1 -> tag 11)
            [4, 5, 6],
            [4, 6, 7], // z = z1 (port 2 -> tag 12)
            [0, 1, 5],
            [0, 5, 4], // y = y0 (pec -> tag 10)
            [3, 7, 6],
            [3, 6, 2], // y = y1 (pec -> tag 10)
            [0, 4, 7],
            [0, 7, 3], // x = x0 (pec -> tag 10)
            [1, 2, 6],
            [1, 6, 5], // x = x1 (pec -> tag 10)
        ];
        let tags = vec![11, 11, 12, 12, 10, 10, 10, 10, 10, 10, 10, 10];
        (v, tris, tags)
    }

    fn make_cylinder_surface(
        cx: f64,
        cz: f64,
        y0: f64,
        y1: f64,
        radius: f64,
        n_seg: usize,
        v_offset: i64,
    ) -> (Vec<[f64; 3]>, Vec<[i64; 3]>) {
        let mut verts = Vec::with_capacity(2 * n_seg + 2);
        let c_bot = v_offset;
        let c_top = v_offset + 1;
        verts.push([cx, y0, cz]);
        verts.push([cx, y1, cz]);
        for i in 0..n_seg {
            let ang = 2.0 * std::f64::consts::PI * (i as f64) / (n_seg as f64);
            let x = cx + radius * ang.cos();
            let z = cz + radius * ang.sin();
            verts.push([x, y0, z]);
        }
        for i in 0..n_seg {
            let ang = 2.0 * std::f64::consts::PI * (i as f64) / (n_seg as f64);
            let x = cx + radius * ang.cos();
            let z = cz + radius * ang.sin();
            verts.push([x, y1, z]);
        }
        let mut tris = Vec::with_capacity(4 * n_seg);
        let b0 = v_offset + 2;
        let t0 = v_offset + 2 + (n_seg as i64);
        for i in 0..n_seg {
            let j = (i + 1) % n_seg;
            let bi = b0 + (i as i64);
            let bj = b0 + (j as i64);
            let ti = t0 + (i as i64);
            let tj = t0 + (j as i64);
            // Outward normals: bottom cap -y, top cap +y, barrel radially outward
            tris.push([c_bot, bi, bj]);
            tris.push([c_top, tj, ti]);
            tris.push([bi, ti, tj]);
            tris.push([bi, tj, bj]);
        }
        (verts, tris)
    }

    #[test]
    fn test_gwn_unit_cube_exact() {
        let (v, tris, _) = make_box_surface([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let q = vec![
            [0.5, 0.5, 0.5],
            [0.12, 0.87, 0.34],
            [1.5, 0.5, 0.5],
            [-0.2, 0.3, 0.9],
        ];
        let w = compute_gwn_core(&q, &v, &tris);
        assert!((w[0] - 1.0).abs() < 1e-14, "w[0]={}", w[0]);
        assert!((w[1] - 1.0).abs() < 1e-14, "w[1]={}", w[1]);
        assert!(w[2].abs() < 1e-14, "w[2]={}", w[2]);
        assert!(w[3].abs() < 1e-14, "w[3]={}", w[3]);
    }

    #[test]
    fn test_tet_wild_watertight_box_exact_volume_and_tags() {
        let (v, tris, tags) = make_box_surface([0.0, 0.0, 0.0], [0.02, 0.01, 0.015]);
        let res = tetrahedralize_surface_wild_core(
            &v,
            &tris,
            None,
            Some(&tags),
            [4, 2, 3],
            None,
            0,
            0.5,
            0.1,
            "union_priority",
            None,
            1,
            5.0,
            None,
            None,
            None,
        )
        .expect("watertight box mesh");
        assert_eq!(res.n_inverted, 0);
        assert_eq!(res.n_degenerate, 0);
        assert_eq!(res.n_hanging_nodes, 0);
        assert_eq!(res.n_nonmanifold_faces, 0);
        let expected_vol = 0.02 * 0.01 * 0.015;
        assert!(
            (res.total_volume_m3 - expected_vol).abs() / expected_vol < 1e-12,
            "vol={} expected={}",
            res.total_volume_m3,
            expected_vol
        );
        assert!(res.tri_tags.contains(&11));
        assert!(res.tri_tags.contains(&12));
        assert!(res.tri_tags.contains(&10));
    }

    #[test]
    fn test_tet_wild_nonwatertight_gap_and_self_intersection() {
        let (mut v, mut tris, mut tags) = make_box_surface([0.0, 0.0, 0.0], [0.02, 0.01, 0.016]);
        // Delete 1 triangle on the y=y1 top face (creates open non-watertight gap)
        tris.remove(6);
        tags.remove(6);
        // Inject 2 self-intersecting triangles cutting diagonally across box & protruding slightly
        let base = v.len() as i64;
        v.push([-0.002, 0.005, 0.004]);
        v.push([0.022, 0.005, 0.008]);
        v.push([0.010, 0.009, 0.012]);
        v.push([0.010, 0.001, 0.012]);
        tris.push([base, base + 1, base + 2]);
        tris.push([base, base + 2, base + 3]);
        tags.push(10);
        tags.push(10);

        let res = tetrahedralize_surface_wild_core(
            &v,
            &tris,
            None,
            Some(&tags),
            [4, 2, 4],
            None,
            1,
            0.5,
            0.1,
            "union_priority",
            None,
            2,
            5.0,
            None,
            None,
            None,
        )
        .expect("non-watertight + self-intersecting mesh");
        assert_eq!(res.n_inverted, 0);
        assert_eq!(res.n_degenerate, 0);
        assert_eq!(res.n_hanging_nodes, 0);
        assert_eq!(res.n_nonmanifold_faces, 0);
        let expected_vol = 0.02 * 0.01 * 0.016;
        assert!(
            (res.total_volume_m3 - expected_vol).abs() / expected_vol < 0.10,
            "vol={} expected={}",
            res.total_volume_m3,
            expected_vol
        );
    }

    #[test]
    fn test_tet_wild_multimaterial_box_plus_embedded_cylinder() {
        let (mut v, mut tris, mut tags) = make_box_surface([0.0, 0.0, 0.0], [0.020, 0.010, 0.020]);
        let mut rids = vec![1i64; tris.len()];
        let (cv, ctris) = make_cylinder_surface(
            0.010,
            0.010,
            0.0,
            0.010,
            0.0035,
            24,
            v.len() as i64,
        );
        let n_c = ctris.len();
        v.extend(cv);
        tris.extend(ctris);
        tags.extend(vec![20i64; n_c]);
        rids.extend(vec![2i64; n_c]);

        let res = tetrahedralize_surface_wild_core(
            &v,
            &tris,
            Some(&rids),
            Some(&tags),
            [5, 2, 5],
            None,
            1,
            0.5,
            0.0,
            "union_priority",
            Some(&[1, 2]),
            2,
            5.0,
            None,
            None,
            None,
        )
        .expect("multi-material box+cylinder mesh");
        assert_eq!(res.n_inverted, 0);
        assert_eq!(res.n_degenerate, 0);
        assert_eq!(res.n_hanging_nodes, 0);
        assert_eq!(res.n_nonmanifold_faces, 0);
        let n_tag1 = res.tet_tags.iter().filter(|&&t| t == 1).count();
        let n_tag2 = res.tet_tags.iter().filter(|&&t| t == 2).count();
        assert!(n_tag1 > 0 && n_tag2 > 0, "n_tag1={n_tag1}, n_tag2={n_tag2}");
        assert!(res.min_dihedral_deg > 4.0, "min_dih={}", res.min_dihedral_deg);
    }
}
