//! Autonomous clean-room RF tetrahedral mesher (`rf_mesher`) in pure Rust (`rayon`).
//!
//! Zero GPL/AGPL dependencies (no Gmsh/Netgen/TetGen linkage) and zero OpenMP.
//! Implements four specialized RF meshing primitives:
//! 1. `generate_graded_box_tet_mesh_rs`: parity-alternating mirror-symmetric 6-tet Kuhn/Freudenthal
//!    rectilinear box mesher (enables exact 1/2/3-plane PEC/PMC symmetry folding).
//! 2. `extrude_tri_mesh_dompierre_rs`: Dompierre (1999) global-vertex-ID conforming prism-to-3-tet
//!    extruder handling `17-35 um` thin copper layers, substrates, and airboxes with zero hanging
//!    nodes, zero slivers, and strictly positive `det(J) > 0`.
//! 3. `generate_coax_ogrid_tet_mesh_rs`: CFD butterfly O-Grid coaxial line / package via mesher
//!    with geometric radial grading, optional solid center post, exact annular port face tags,
//!    and guaranteed 2-plane (`x=0`, `y=0`) mirror symmetry.
//! 4. `audit_tet_mesh_quality_rs`: fast `rayon`-parallel mesh quality audit & pre-flight RF
//!    resolution guard (`h / lambda_g`, inverted tets, hanging nodes, dihedral/aspect stats).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use spade::handles::{FixedFaceHandle, FixedVertexHandle, InnerTag};
use spade::{AngleLimit, ConstrainedDelaunayTriangulation, Point2, RefinementParameters, Triangulation};
use std::collections::{HashMap, HashSet};

const C0_M_PER_S: f64 = 299_792_458.0;
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const DIHEDRAL_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

// 6-tet Freudenthal/Kuhn decomposition of [0, 1]^3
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
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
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

type BoxMeshRaw = (Vec<[f64; 3]>, Vec<[i64; 4]>);
type ExtrudedMeshRaw = (Vec<[f64; 3]>, Vec<[i64; 4]>, Vec<i64>);
type Cdt2dRaw = (Vec<[f64; 2]>, Vec<[i64; 3]>, bool, f64, f64);

/// `O(N^2)` half-gap + incident-circumradius sizing output for a 2D PSLG (`ABS-012`).
/// Note: combines non-incident segment half-distances with interior CDT triangle circumcenters
/// (NOT an Amenta-Bern medial axis / pole distance computation).
pub struct VoronoiLfsOutput {
    pub lfs_per_vertex: Vec<f64>,
    pub h_target_per_vertex: Vec<f64>,
    pub voronoi_medial_points: Vec<[f64; 2]>,
    pub min_lfs: f64,
    pub max_lfs: f64,
    pub median_lfs: f64,
    pub min_h_target: f64,
    pub max_h_target: f64,
}

#[inline]
fn point_to_segment_dist_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-30 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let qx = a[0] + t * dx;
    let qy = a[1] + t * dy;
    (p[0] - qx).hypot(p[1] - qy)
}

/// Compute per-vertex `O(N^2)` half-gap + incident-circumradius sizing (`lfs`) directly from a
/// `spade 2.15` Constrained Delaunay Triangulation of a 2D PSLG (`ABS-012`).
///
/// Combines half-distances to nearest non-incident constrained segments (`0.5 * d_seg`, `O(N*M)`)
/// with circumradii of incident non-degenerate interior CDT triangles (NOT Amenta-Bern medial
/// axis / pole distance), producing a smooth Step-0 target edge size
/// `h_target(v) = clamp(lfs_scale * lfs(v), h_min, h_max)` that concentrates triangles near
/// narrow slits/gaps/corners while keeping far-field regions coarse.
pub fn compute_voronoi_lfs_sizing_core(
    points: &[[f64; 2]],
    segments: &[[i64; 2]],
    h_min: Option<f64>,
    h_max: Option<f64>,
    lfs_scale: f64,
) -> Result<VoronoiLfsOutput, String> {
    let n_pts = points.len();
    if n_pts < 3 {
        return Err("Voronoi LFS requires at least 3 input 2D points".into());
    }
    if segments.is_empty() {
        return Err("Voronoi LFS requires at least 1 constraint segment".into());
    }
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &[u, v] in points {
        if !u.is_finite() || !v.is_finite() {
            return Err("Voronoi LFS input contains non-finite coordinates".into());
        }
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let span = (u_max - u_min).max(v_max - v_min).max(1e-12);
    let inv_scale = 1.0 / span;

    // Build initial unrefined spade CDT in normalized [0, 1]^2 coordinates
    let mut cdt: ConstrainedDelaunayTriangulation<Point2<f64>> =
        ConstrainedDelaunayTriangulation::new();
    let mut pt_map: HashMap<(i64, i64), FixedVertexHandle> = HashMap::with_capacity(n_pts);
    let mut pt_handles: Vec<FixedVertexHandle> = Vec::with_capacity(n_pts);
    let q_scale = 1e10_f64;
    for &[u, v] in points {
        let nu = (u - u_min) * inv_scale;
        let nv = (v - v_min) * inv_scale;
        let key = ((nu * q_scale).round() as i64, (nv * q_scale).round() as i64);
        let h = if let Some(&existing) = pt_map.get(&key) {
            existing
        } else {
            let inserted = cdt
                .insert(Point2::new(nu, nv))
                .map_err(|e| format!("spade CDT vertex insertion failed: {e:?}"))?;
            pt_map.insert(key, inserted);
            inserted
        };
        pt_handles.push(h);
    }

    let mut seen_segs: HashSet<(usize, usize)> = HashSet::with_capacity(segments.len());
    let mut phys_segs: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(segments.len());
    for &[a, b] in segments {
        if a < 0 || b < 0 || (a as usize) >= n_pts || (b as usize) >= n_pts {
            return Err(format!("PSLG segment index [{a}, {b}] out of range 0..{n_pts}"));
        }
        let ha = pt_handles[a as usize];
        let hb = pt_handles[b as usize];
        if ha == hb {
            continue;
        }
        let (k0, k1) = if ha.index() < hb.index() {
            (ha.index(), hb.index())
        } else {
            (hb.index(), ha.index())
        };
        if seen_segs.insert((k0, k1)) {
            let _ = cdt.add_constraint_and_split(ha, hb, |p| p);
            phys_segs.push((points[a as usize], points[b as usize]));
        }
    }

    // Extract dual Voronoi medial vertices (interior circumcenters of non-degenerate CDT faces)
    let mut voronoi_medial_points: Vec<[f64; 2]> = Vec::new();
    let mut medial_face_verts: Vec<([f64; 2], [usize; 3])> = Vec::new();
    for face in cdt.inner_faces() {
        let vs = face.vertices();
        let p0 = vs[0].position();
        let p1 = vs[1].position();
        let p2 = vs[2].position();
        let area2 = ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)).abs();
        if area2 <= 1e-16 {
            continue;
        }
        let cc = face.circumcenter();
        if !cc.x.is_finite() || !cc.y.is_finite() {
            continue;
        }
        // Keep interior Voronoi circumcenters inside the slightly padded domain box
        if cc.x >= -0.02 && cc.x <= 1.02 && cc.y >= -0.02 && cc.y <= 1.02 {
            let phys_cc = [u_min + cc.x * span, v_min + cc.y * span];
            voronoi_medial_points.push(phys_cc);
            medial_face_verts.push((
                phys_cc,
                [
                    vs[0].fix().index(),
                    vs[1].fix().index(),
                    vs[2].fix().index(),
                ],
            ));
        }
    }

    let eps_coinc = 1e-11 * span;
    let mut lfs_per_vertex = vec![0.5 * span; n_pts];
    for i in 0..n_pts {
        let p = points[i];
        let mut best_lfs = 0.5 * span;
        // 1. Half-distance to nearest non-incident constrained segment (exact slit/gap medial distance)
        for &(pa, pb) in &phys_segs {
            let da = (p[0] - pa[0]).hypot(p[1] - pa[1]);
            let db = (p[0] - pb[0]).hypot(p[1] - pb[1]);
            if da <= eps_coinc || db <= eps_coinc {
                // Incident segment: track its length as an upper scale cap for small features
                let seg_len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
                if seg_len > eps_coinc {
                    best_lfs = best_lfs.min(seg_len);
                }
                continue;
            }
            let d_seg = point_to_segment_dist_2d(p, pa, pb);
            if d_seg > eps_coinc {
                best_lfs = best_lfs.min(0.5 * d_seg);
            }
        }
        // 2. Dual Voronoi circumcenter medial-axis distance (captures curved/via/diagonal features)
        let hi = pt_handles[i].index();
        for &(cc, fv) in &medial_face_verts {
            if fv[0] == hi || fv[1] == hi || fv[2] == hi {
                let d_cc = (p[0] - cc[0]).hypot(p[1] - cc[1]);
                if d_cc > eps_coinc {
                    best_lfs = best_lfs.min(d_cc);
                }
            }
        }
        lfs_per_vertex[i] = best_lfs.max(1e-9 * span);
    }

    let eff_h_min = h_min
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.005 * span);
    let eff_h_max = h_max
        .filter(|v| v.is_finite() && *v > eff_h_min)
        .unwrap_or(0.22 * span);
    let scale_fac = if lfs_scale.is_finite() && lfs_scale > 0.0 {
        lfs_scale
    } else {
        1.0
    };

    let h_target_per_vertex: Vec<f64> = lfs_per_vertex
        .iter()
        .map(|&l| (scale_fac * l).clamp(eff_h_min, eff_h_max))
        .collect();

    let mut sorted_lfs = lfs_per_vertex.clone();
    sorted_lfs.sort_by(|a, b| a.total_cmp(b));
    let min_lfs = sorted_lfs[0];
    let max_lfs = sorted_lfs[sorted_lfs.len() - 1];
    let median_lfs = sorted_lfs[sorted_lfs.len() / 2];
    let min_h_target = h_target_per_vertex
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_h_target = h_target_per_vertex
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    Ok(VoronoiLfsOutput {
        lfs_per_vertex,
        h_target_per_vertex,
        voronoi_medial_points,
        min_lfs,
        max_lfs,
        median_lfs,
        min_h_target,
        max_h_target,
    })
}

/// Subdivide PSLG constraint segments smoothly according to per-vertex Voronoi LFS target sizes
/// with geometric grading (`grade_ratio <= 1.8`) before Ruppert CDT refinement.
pub fn subdivide_pslg_by_voronoi_lfs(
    points: &[[f64; 2]],
    segments: &[[i64; 2]],
    lfs_out: &VoronoiLfsOutput,
    grade_ratio: f64,
    max_subdivs_per_seg: usize,
) -> (Vec<[f64; 2]>, Vec<[i64; 2]>) {
    let mut out_pts: Vec<[f64; 2]> = points.to_vec();
    let mut out_segs: Vec<[i64; 2]> = Vec::with_capacity(segments.len() * 4);
    let q = grade_ratio.clamp(1.15, 2.0);
    let cap = max_subdivs_per_seg.clamp(2, 64);

    for &[a, b] in segments {
        let ia = a as usize;
        let ib = b as usize;
        if ia >= points.len() || ib >= points.len() || ia == ib {
            continue;
        }
        let pa = points[ia];
        let pb = points[ib];
        let seg_len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        if seg_len <= 1e-15 {
            continue;
        }
        let ha = lfs_out.h_target_per_vertex[ia].max(seg_len / (cap as f64));
        let hb = lfs_out.h_target_per_vertex[ib].max(seg_len / (cap as f64));
        let h_max = lfs_out.max_h_target.max(ha.max(hb));

        if seg_len <= 1.35 * ha.min(hb) {
            out_segs.push([a, b]);
            continue;
        }

        // March geometrically from both endpoints toward the segment midpoint
        let mut t_left: Vec<f64> = Vec::new();
        let mut s_l = 0.0_f64;
        let mut step_l = ha;
        while s_l + step_l < 0.5 * seg_len && t_left.len() < cap / 2 {
            s_l += step_l;
            t_left.push(s_l / seg_len);
            step_l = (step_l * q).min(h_max);
        }

        let mut t_right: Vec<f64> = Vec::new();
        let mut s_r = 0.0_f64;
        let mut step_r = hb;
        while s_r + step_r < 0.5 * seg_len && t_right.len() < cap / 2 {
            s_r += step_r;
            t_right.push(1.0 - s_r / seg_len);
            step_r = (step_r * q).min(h_max);
        }
        t_right.reverse();

        let mut ts: Vec<f64> = Vec::with_capacity(t_left.len() + t_right.len() + 1);
        ts.extend(t_left);
        if let (Some(&tl), Some(&tr)) = (ts.last(), t_right.first()) {
            let mid_gap = (tr - tl) * seg_len;
            if mid_gap > 1.6 * h_max {
                let n_mid = ((mid_gap / h_max).ceil() as usize).min(cap / 2);
                for k in 1..n_mid {
                    ts.push(tl + (tr - tl) * (k as f64) / (n_mid as f64));
                }
            } else if mid_gap < 0.35 * ha.min(hb) {
                // Merge two close meeting points near midpoint into one clean point
                let avg = 0.5 * (tl + tr);
                *ts.last_mut().unwrap() = avg;
                t_right.remove(0);
            }
        } else if ts.is_empty() && t_right.is_empty() {
            ts.push(0.5);
        }
        ts.extend(t_right);

        let mut prev_id = a;
        for t in ts {
            if t <= 1e-6 || t >= 1.0 - 1e-6 {
                continue;
            }
            let new_id = out_pts.len() as i64;
            out_pts.push([pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])]);
            out_segs.push([prev_id, new_id]);
            prev_id = new_id;
        }
        out_segs.push([prev_id, b]);
    }
    (out_pts, out_segs)
}

/// Compute `O(N^2)` half-gap + incident-circumradius sizing for a 2D PSLG (`ABS-012`).
#[pyfunction]
#[pyo3(signature = (points, segments, h_min = None, h_max = None, lfs_scale = 1.0))]
pub fn compute_voronoi_lfs_sizing_rs<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    segments: PyReadonlyArray2<'py, i64>,
    h_min: Option<f64>,
    h_max: Option<f64>,
    lfs_scale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p_a = points.as_array();
    let s_a = segments.as_array();
    if p_a.ncols() != 2 || s_a.ncols() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points must be (N, 2) and segments must be (M, 2)",
        ));
    }
    let pts_v: Vec<[f64; 2]> = (0..p_a.nrows()).map(|i| [p_a[[i, 0]], p_a[[i, 1]]]).collect();
    let segs_v: Vec<[i64; 2]> = (0..s_a.nrows()).map(|i| [s_a[[i, 0]], s_a[[i, 1]]]).collect();

    let res = py
        .allow_threads(|| compute_voronoi_lfs_sizing_core(&pts_v, &segs_v, h_min, h_max, lfs_scale))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_m = res.voronoi_medial_points.len();
    let m_flat: Vec<f64> = res.voronoi_medial_points.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("lfs_per_vertex", PyArray1::from_vec(py, res.lfs_per_vertex))?;
    out.set_item(
        "h_target_per_vertex",
        PyArray1::from_vec(py, res.h_target_per_vertex),
    )?;
    out.set_item(
        "voronoi_medial_points",
        PyArray1::from_vec(py, m_flat).reshape([n_m, 2])?,
    )?;
    out.set_item("n_voronoi_medial_pts", n_m)?;
    out.set_item("min_lfs", res.min_lfs)?;
    out.set_item("max_lfs", res.max_lfs)?;
    out.set_item("median_lfs", res.median_lfs)?;
    out.set_item("min_h_target", res.min_h_target)?;
    out.set_item("max_h_target", res.max_h_target)?;
    Ok(out)
}

/// Pure-Rust 2D Constrained Delaunay Triangulation + Ruppert quality refinement (`spade`).
///
/// Uses Shewchuk adaptive exact predicates (`robust`) via `spade` (MIT OR Apache-2.0) on
/// scale-normalized coordinates `[0, 1]^2` so mm/um PCB & package geometries are invariant.
/// Automatically splits intersecting constraint segments (`add_constraint_and_split`) and snaps
/// outer boundary vertices back to exact input bounds.
#[allow(clippy::too_many_arguments)]
pub fn triangulate_pslg_2d_core(
    points: &[[f64; 2]],
    segments: &[[i64; 2]],
    min_angle_deg: f64,
    max_area: Option<f64>,
    min_area: Option<f64>,
    max_additional_vertices: usize,
    exclude_outer_faces: bool,
) -> Result<Cdt2dRaw, String> {
    let n_pts = points.len();
    if n_pts < 3 {
        return Err("PSLG requires at least 3 input 2D points".into());
    }
    if segments.len() < 3 {
        return Err("PSLG requires at least 3 constraint segments".into());
    }
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &[u, v] in points {
        if !u.is_finite() || !v.is_finite() {
            return Err("PSLG input contains non-finite coordinates".into());
        }
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let u_span = (u_max - u_min).max(1e-12);
    let v_span = (v_max - v_min).max(1e-12);
    let scale = u_span.max(v_span);
    let inv_scale = 1.0 / scale;
    let inv_area_scale = inv_scale * inv_scale;

    // Pre-planarize PSLG on exact i64/i128 integer grid so crossing/self-intersecting dirty
    // KiCad/GDS polygons are split BEFORE entering spade (prevents spade cdt.rs:978 panics!).
    let eps_pre = (1e-8 * scale).max(1e-9);
    let (clean_pts, clean_segs, _, _) = crate::layout_boolean::planarize_pslg_2d_core(
        points,
        segments,
        eps_pre,
        Some([u_min, u_max, v_min, v_max]),
    )?;
    let n_clean = clean_pts.len();

    // Deduplicate near-coincident points in normalized coordinates before inserting into spade
    let mut cdt: ConstrainedDelaunayTriangulation<Point2<f64>> =
        ConstrainedDelaunayTriangulation::new();
    let mut pt_map: HashMap<(i64, i64), FixedVertexHandle> = HashMap::with_capacity(n_clean);
    let mut pt_handles: Vec<FixedVertexHandle> = Vec::with_capacity(n_clean);
    let q_scale = 1e9_f64;
    for &[u, v] in &clean_pts {
        let nu = (u - u_min) * inv_scale;
        let nv = (v - v_min) * inv_scale;
        let key = ((nu * q_scale).round() as i64, (nv * q_scale).round() as i64);
        let h = if let Some(&existing) = pt_map.get(&key) {
            existing
        } else {
            let inserted = cdt
                .insert(Point2::new(nu, nv))
                .map_err(|e| format!("spade CDT vertex insertion failed: {e:?}"))?;
            pt_map.insert(key, inserted);
            inserted
        };
        pt_handles.push(h);
    }

    // Add all unique non-degenerate constraint segments; guard against any residual floating-point
    // degeneracy in spade's constraint splitter with non-panicking `catch_unwind`.
    let mut seen_segs: HashSet<(usize, usize)> = HashSet::with_capacity(clean_segs.len());
    for &[a, b] in &clean_segs {
        if a < 0 || b < 0 || (a as usize) >= n_clean || (b as usize) >= n_clean {
            continue;
        }
        let ha = pt_handles[a as usize];
        let hb = pt_handles[b as usize];
        if ha == hb {
            continue;
        }
        let (k0, k1) = if ha.index() < hb.index() {
            (ha.index(), hb.index())
        } else {
            (hb.index(), ha.index())
        };
        if seen_segs.insert((k0, k1)) {
            if cdt.can_add_constraint(ha, hb) {
                let _ = cdt.add_constraint(ha, hb);
            } else {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cdt.add_constraint_and_split(ha, hb, |p| p);
                }));
            }
        }
    }

    // Ruppert Delaunay quality refinement in normalized coordinates (dynamic budget when 0)
    let eff_max_add = if max_additional_vertices == 0 {
        (n_clean * 4).max(32_000)
    } else {
        max_additional_vertices
    };
    let clamped_angle = min_angle_deg.clamp(0.0, 30.0);
    let mut params = RefinementParameters::<f64>::new()
        .with_angle_limit(AngleLimit::from_deg(clamped_angle))
        .with_max_additional_vertices(eff_max_add)
        .exclude_outer_faces(exclude_outer_faces);
    if let Some(ma) = max_area {
        if ma.is_finite() && ma > 0.0 {
            params = params.with_max_allowed_area(ma * inv_area_scale);
        }
    }
    let norm_min_area = match min_area {
        Some(mina) if mina.is_finite() && mina > 0.0 => mina * inv_area_scale,
        _ => 1e-10,
    };
    params = params.with_min_required_area(norm_min_area);

    let refine_res = cdt.refine(params);
    let excluded: HashSet<FixedFaceHandle<InnerTag>> =
        refine_res.excluded_faces.into_iter().collect();

    // Collect kept triangles & compact referenced vertices
    let mut v_remap: HashMap<usize, i64> = HashMap::with_capacity(cdt.num_vertices());
    let mut out_verts: Vec<[f64; 2]> = Vec::with_capacity(cdt.num_vertices());
    let mut out_tris: Vec<[i64; 3]> = Vec::with_capacity(cdt.num_inner_faces());

    let snap_tol_u = 1e-11 * scale;
    let snap_tol_v = 1e-11 * scale;
    let unscale_snap = |p: Point2<f64>| -> [f64; 2] {
        let mut u = u_min + p.x * scale;
        let mut v = v_min + p.y * scale;
        if (u - u_min).abs() <= snap_tol_u {
            u = u_min;
        } else if (u - u_max).abs() <= snap_tol_u {
            u = u_max;
        }
        if (v - v_min).abs() <= snap_tol_v {
            v = v_min;
        } else if (v - v_max).abs() <= snap_tol_v {
            v = v_max;
        }
        [u, v]
    };

    let mut min_tri_angle_deg = 180.0f64;
    let mut max_tri_area = 0.0f64;
    let min_area_eps = 1e-20 * scale * scale;

    for face in cdt.inner_faces() {
        if exclude_outer_faces && excluded.contains(&face.fix()) {
            continue;
        }
        let vs = face.vertices();
        let mut ids = [0i64; 3];
        for (k, vh) in vs.iter().enumerate() {
            let raw_idx = vh.fix().index();
            let new_id = *v_remap.entry(raw_idx).or_insert_with(|| {
                let id = out_verts.len() as i64;
                out_verts.push(unscale_snap(vh.position()));
                id
            });
            ids[k] = new_id;
        }
        let p0 = out_verts[ids[0] as usize];
        let p1 = out_verts[ids[1] as usize];
        let p2 = out_verts[ids[2] as usize];
        let area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area2.abs() <= min_area_eps {
            continue;
        }
        if area2 < 0.0 {
            ids.swap(1, 2);
        }
        let area = 0.5 * area2.abs();
        if area > max_tri_area {
            max_tri_area = area;
        }
        let d01 = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        let d12 = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2)).sqrt();
        let d20 = ((p0[0] - p2[0]).powi(2) + (p0[1] - p2[1]).powi(2)).sqrt();
        if d01 > 1e-30 && d12 > 1e-30 && d20 > 1e-30 {
            let c0 = ((d01 * d01 + d20 * d20 - d12 * d12) / (2.0 * d01 * d20)).clamp(-1.0, 1.0);
            let c1 = ((d01 * d01 + d12 * d12 - d20 * d20) / (2.0 * d01 * d12)).clamp(-1.0, 1.0);
            let c2 = ((d12 * d12 + d20 * d20 - d01 * d01) / (2.0 * d12 * d20)).clamp(-1.0, 1.0);
            let a_min = c0.acos().min(c1.acos()).min(c2.acos()).to_degrees();
            if a_min < min_tri_angle_deg {
                min_tri_angle_deg = a_min;
            }
        }
        out_tris.push(ids);
    }

    if out_tris.is_empty() {
        return Err(
            "spade CDT produced zero triangles; ensure outer boundary segments form a closed loop"
                .into(),
        );
    }
    Ok((
        out_verts,
        out_tris,
        refine_res.refinement_complete,
        min_tri_angle_deg,
        max_tri_area,
    ))
}

/// Generate a quality-refined 2D Constrained Delaunay Triangulation (CDT) of a planar straight-line
/// graph (PSLG) using pure-Rust `spade` + Ruppert refinement.
///
/// Note: `exclude_outer_faces` defaults to `false` so internal closed feature loops (traces,
/// vias, antipads) inside a convex rectangular enclosure are meshed and refined on both sides
/// rather than excluded by even-odd parity.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (points, segments, min_angle_deg = 22.0, max_area = None, min_area = None, max_additional_vertices = 0, exclude_outer_faces = false, use_voronoi_lfs = false, lfs_scale = 1.0))]
pub fn triangulate_pslg_2d_rs<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    segments: PyReadonlyArray2<'py, i64>,
    min_angle_deg: f64,
    max_area: Option<f64>,
    min_area: Option<f64>,
    max_additional_vertices: usize,
    exclude_outer_faces: bool,
    use_voronoi_lfs: bool,
    lfs_scale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p_a = points.as_array();
    let s_a = segments.as_array();
    if p_a.ncols() != 2 || s_a.ncols() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points must be (N, 2) and segments must be (M, 2)",
        ));
    }
    let pts_v: Vec<[f64; 2]> = (0..p_a.nrows()).map(|i| [p_a[[i, 0]], p_a[[i, 1]]]).collect();
    let segs_v: Vec<[i64; 2]> = (0..s_a.nrows()).map(|i| [s_a[[i, 0]], s_a[[i, 1]]]).collect();

    struct PslgTriOut {
        uv_verts: Vec<[f64; 2]>,
        tris: Vec<[i64; 3]>,
        complete: bool,
        min_ang: f64,
        max_ar: f64,
        lfs_summary: Option<(f64, f64, f64, usize)>,
    }

    let pslg_out = py
        .allow_threads(|| -> Result<PslgTriOut, String> {
            let (eff_pts, eff_segs, lfs_info) = if use_voronoi_lfs {
                let h_max_hint = max_area.filter(|a| a.is_finite() && *a > 0.0).map(|a| (2.0 * a).sqrt());
                let lfs = compute_voronoi_lfs_sizing_core(&pts_v, &segs_v, None, h_max_hint, lfs_scale)?;
                let info = (lfs.min_lfs, lfs.max_lfs, lfs.median_lfs, lfs.voronoi_medial_points.len());
                let (sp, ss) = subdivide_pslg_by_voronoi_lfs(&pts_v, &segs_v, &lfs, 1.7, 32);
                (sp, ss, Some(info))
            } else {
                (pts_v, segs_v, None)
            };
            let (uv_verts, tris, complete, min_ang, max_ar) = triangulate_pslg_2d_core(
                &eff_pts,
                &eff_segs,
                min_angle_deg,
                max_area,
                min_area,
                max_additional_vertices,
                exclude_outer_faces,
            )?;
            Ok(PslgTriOut {
                uv_verts,
                tris,
                complete,
                min_ang,
                max_ar,
                lfs_summary: lfs_info,
            })
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = pslg_out.uv_verts.len();
    let n_t = pslg_out.tris.len();
    let uv_flat: Vec<f64> = pslg_out.uv_verts.into_iter().flatten().collect();
    let t_flat: Vec<i64> = pslg_out.tris.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("uv_verts", PyArray1::from_vec(py, uv_flat).reshape([n_v, 2])?)?;
    out.set_item("tris", PyArray1::from_vec(py, t_flat).reshape([n_t, 3])?)?;
    out.set_item("refinement_complete", pslg_out.complete)?;
    out.set_item("min_tri_angle_deg", pslg_out.min_ang)?;
    out.set_item("max_tri_area", pslg_out.max_ar)?;
    if let Some((mn, mx, med, nm)) = pslg_out.lfs_summary {
        let ld = PyDict::new(py);
        ld.set_item("min_lfs", mn)?;
        ld.set_item("max_lfs", mx)?;
        ld.set_item("median_lfs", med)?;
        ld.set_item("n_voronoi_medial_pts", nm)?;
        out.set_item("voronoi_lfs", ld)?;
    }
    Ok(out)
}

/// Core pure-Rust graded rectilinear box mesher (parity-alternating 6-tet Kuhn).
pub fn generate_graded_box_core(
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    mirror_symmetric: bool,
) -> Result<BoxMeshRaw, String> {
    if xs.len() < 2 || ys.len() < 2 || zs.len() < 2 {
        return Err("Coordinate arrays xs, ys, zs must each have length >= 2".to_string());
    }
    if !xs.windows(2).all(|w| w[1] > w[0])
        || !ys.windows(2).all(|w| w[1] > w[0])
        || !zs.windows(2).all(|w| w[1] > w[0])
    {
        return Err("Coordinate arrays xs, ys, zs must be strictly increasing".to_string());
    }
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

    let n_cells = nx * ny * nz;
    let tets_nested: Vec<[[i64; 4]; 6]> = (0..n_cells)
        .into_par_iter()
        .map(|cell_id| {
            let ix = cell_id / (ny * nz);
            let rem = cell_id % (ny * nz);
            let iy = rem / nz;
            let iz = rem % nz;
            let fx = mirror_symmetric && (ix % 2 == 1);
            let fy = mirror_symmetric && (iy % 2 == 1);
            let fz = mirror_symmetric && (iz % 2 == 1);
            let mut cell_tets = [[0i64; 4]; 6];
            for (k, corners) in KUHN_TETS.iter().enumerate() {
                let mut nd = [0i64; 4];
                for (ci, &(cx, cy, cz)) in corners.iter().enumerate() {
                    let px = ix + if fx { 1 - cx } else { cx };
                    let py = iy + if fy { 1 - cy } else { cy };
                    let pz = iz + if fz { 1 - cz } else { cz };
                    nd[ci] = vid(px, py, pz);
                }
                cell_tets[k] = orient_tet_positive(&verts, nd);
            }
            cell_tets
        })
        .collect();

    let mut tets = Vec::with_capacity(n_cells * 6);
    for blk in tets_nested {
        tets.extend_from_slice(&blk);
    }
    Ok((verts, tets))
}

/// Generate a conforming graded tetrahedral box mesh (parity-alternating mirror-symmetric Kuhn).
#[pyfunction]
#[pyo3(signature = (xs, ys, zs, mirror_symmetric = true))]
pub fn generate_graded_box_tet_mesh_rs<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, f64>,
    ys: PyReadonlyArray1<'py, f64>,
    zs: PyReadonlyArray1<'py, f64>,
    mirror_symmetric: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xs_s = xs.as_slice()?.to_vec();
    let ys_s = ys.as_slice()?.to_vec();
    let zs_s = zs.as_slice()?.to_vec();
    let (verts, tets) = py
        .allow_threads(|| generate_graded_box_core(&xs_s, &ys_s, &zs_s, mirror_symmetric))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = verts.len();
    let n_t = tets.len();
    let v_flat: Vec<f64> = verts.into_iter().flatten().collect();
    let t_flat: Vec<i64> = tets.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    Ok(out)
}

/// Dompierre (1999) global-vertex-ID conforming prism-to-3-tet extrusion core.
///
/// `extrude_axis = 2` maps 2D `(u, v)` + `level` -> `(u, v, level)` (Z-extrusion, default).
/// `extrude_axis = 1` maps 2D `(u, v)` + `level` -> `(u, level, v)` (Y-extrusion for PCB stackups).
pub fn extrude_tri_mesh_dompierre_core(
    uv_verts: &[[f64; 2]],
    base_tris: &[[i64; 3]],
    levels: &[f64],
    layer_tags: Option<&[i64]>,
    extrude_axis: usize,
) -> Result<ExtrudedMeshRaw, String> {
    let n_uv = uv_verts.len();
    let n_tri = base_tris.len();
    let n_lvl = levels.len();
    if n_uv < 3 || n_tri == 0 || n_lvl < 2 {
        return Err("Require >= 3 2D vertices, >= 1 base triangle, and >= 2 extrusion levels".into());
    }
    if !levels.windows(2).all(|w| w[1] > w[0]) {
        return Err("Extrusion levels must be strictly increasing".into());
    }
    if extrude_axis != 1 && extrude_axis != 2 {
        return Err("extrude_axis must be 1 (Y) or 2 (Z)".into());
    }
    let n_slabs = n_lvl - 1;
    if let Some(lt) = layer_tags {
        if lt.len() != n_slabs {
            return Err(format!(
                "layer_tags length {} must match n_slabs {}",
                lt.len(),
                n_slabs
            ));
        }
    }

    // Build 3D vertices: layer-major `id(k, i) = k * n_uv + i`
    let mut verts = Vec::with_capacity(n_lvl * n_uv);
    for &lv in levels {
        for &[u, v] in uv_verts {
            if extrude_axis == 2 {
                verts.push([u, v, lv]);
            } else {
                verts.push([u, lv, v]);
            }
        }
    }

    // Compute 2D domain span for scale-invariant positive-area check (fixes sub-mm PCB crash!)
    let mut u_lo = f64::INFINITY;
    let mut u_hi = f64::NEG_INFINITY;
    let mut v_lo = f64::INFINITY;
    let mut v_hi = f64::NEG_INFINITY;
    for &[u, v] in uv_verts {
        u_lo = u_lo.min(u);
        u_hi = u_hi.max(u);
        v_lo = v_lo.min(v);
        v_hi = v_hi.max(v);
    }
    let uv_scale = (u_hi - u_lo).max(v_hi - v_lo).max(1e-9);
    let min_area2_eps = 1e-24 * uv_scale * uv_scale;

    // Pre-orient every base triangle positively in 2D and cyclically rotate so smallest ID is first
    let mut canon_tris: Vec<([i64; 3], bool)> = Vec::with_capacity(n_tri);
    for &[a, mut b, mut c] in base_tris {
        if a < 0 || b < 0 || c < 0 || (a as usize) >= n_uv || (b as usize) >= n_uv || (c as usize) >= n_uv {
            return Err("Base triangle vertex index out of range".into());
        }
        let p0 = uv_verts[a as usize];
        let p1 = uv_verts[b as usize];
        let p2 = uv_verts[c as usize];
        let area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area2.abs() <= min_area2_eps {
            return Err("Degenerate zero-area base triangle in Dompierre extrusion".into());
        }
        if area2 < 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        // Cyclically rotate so min(a, b, c) is at slot 0 (preserves positive 2D orientation)
        let rot = if a < b && a < c {
            [a, b, c]
        } else if b < a && b < c {
            [b, c, a]
        } else {
            [c, a, b]
        };
        let b_lt_c = rot[1] < rot[2];
        canon_tris.push((rot, b_lt_c));
    }

    let n_uv_i = n_uv as i64;
    let slab_blocks: Vec<(Vec<[i64; 4]>, Vec<i64>)> = (0..n_slabs)
        .into_par_iter()
        .map(|k| {
            let off_bot = (k as i64) * n_uv_i;
            let off_top = ((k + 1) as i64) * n_uv_i;
            let tag_k = layer_tags.map_or((k + 1) as i64, |lt| lt[k]);
            let mut local_tets = Vec::with_capacity(n_tri * 3);
            let mut local_tags = Vec::with_capacity(n_tri * 3);
            for &([a, b, c], b_lt_c) in &canon_tris {
                let i0 = off_bot + a;
                let i1 = off_bot + b;
                let i2 = off_bot + c;
                let i3 = off_top + a;
                let i4 = off_top + b;
                let i5 = off_top + c;
                // Dompierre (1999) Table 1: strictly conforming lateral diagonals
                let raw3 = if b_lt_c {
                    [[i0, i1, i2, i5], [i0, i1, i5, i4], [i0, i4, i5, i3]]
                } else {
                    [[i0, i1, i2, i4], [i0, i2, i5, i4], [i0, i4, i5, i3]]
                };
                for t in raw3 {
                    local_tets.push(orient_tet_positive(&verts, t));
                    local_tags.push(tag_k);
                }
            }
            (local_tets, local_tags)
        })
        .collect();

    let mut tets = Vec::with_capacity(n_slabs * n_tri * 3);
    let mut tet_tags = Vec::with_capacity(n_slabs * n_tri * 3);
    for (lt, ltg) in slab_blocks {
        tets.extend(lt);
        tet_tags.extend(ltg);
    }
    Ok((verts, tets, tet_tags))
}

/// Conforming Dompierre (1999) prism-to-3-tet multilayer extruder (zero slivers, zero hanging nodes).
#[pyfunction]
#[pyo3(signature = (uv_verts, base_tris, z_levels, layer_tags = None, extrude_axis = 2))]
pub fn extrude_tri_mesh_dompierre_rs<'py>(
    py: Python<'py>,
    uv_verts: PyReadonlyArray2<'py, f64>,
    base_tris: PyReadonlyArray2<'py, i64>,
    z_levels: PyReadonlyArray1<'py, f64>,
    layer_tags: Option<PyReadonlyArray1<'py, i64>>,
    extrude_axis: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let uv_a = uv_verts.as_array();
    let bt_a = base_tris.as_array();
    if uv_a.ncols() != 2 || bt_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "uv_verts must be (N, 2) and base_tris must be (M, 3)",
        ));
    }
    let uv_vec: Vec<[f64; 2]> = (0..uv_a.nrows()).map(|i| [uv_a[[i, 0]], uv_a[[i, 1]]]).collect();
    let bt_vec: Vec<[i64; 3]> = (0..bt_a.nrows())
        .map(|i| [bt_a[[i, 0]], bt_a[[i, 1]], bt_a[[i, 2]]])
        .collect();
    let zl_vec = z_levels.as_slice()?.to_vec();
    let lt_vec = match layer_tags {
        Some(arr) => Some(arr.as_slice()?.to_vec()),
        None => None,
    };

    let (verts, tets, tet_tags) = py
        .allow_threads(|| {
            extrude_tri_mesh_dompierre_core(
                &uv_vec,
                &bt_vec,
                &zl_vec,
                lt_vec.as_deref(),
                extrude_axis,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = verts.len();
    let n_t = tets.len();
    let v_flat: Vec<f64> = verts.into_iter().flatten().collect();
    let t_flat: Vec<i64> = tets.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item("tet_tags", PyArray1::from_vec(py, tet_tags))?;
    Ok(out)
}

/// Generate geometrically graded radii in `[r0, r1]` with `n` intervals and growth `ratio >= 1`.
fn graded_radii(r0: f64, r1: f64, n: usize, ratio: f64) -> Vec<f64> {
    let mut rs = Vec::with_capacity(n + 1);
    rs.push(r0);
    if n == 1 || (ratio - 1.0).abs() <= 1e-12 {
        for i in 1..n {
            rs.push(r0 + (r1 - r0) * (i as f64) / (n as f64));
        }
    } else {
        let denom = ratio.powi(n as i32) - 1.0;
        for i in 1..n {
            let t = (ratio.powi(i as i32) - 1.0) / denom;
            rs.push(r0 + (r1 - r0) * t);
        }
    }
    rs.push(r1);
    rs
}

/// Pure-Rust CFD butterfly O-Grid coaxial line / package via mesher with exact 2-plane mirror
/// symmetry (`x = 0`, `y = 0`) and exact annular port face tags.
///
/// Surface physical tags:
/// - `10`: outer cylindrical shield wall (`r = r_outer`)
/// - `11`: Port 1 annular face (`z = 0`, dielectric annulus `r_inner <= r <= r_outer`)
/// - `12`: Port 2 annular face (`z = length`, dielectric annulus)
/// - `13`: inner cylindrical conductor wall (`r = r_inner`)
/// - `14` / `15`: optional center-post end caps at `z = 0` / `z = length` (when `include_center_post=true`)
///
/// Volume physical tags:
/// - `1`: dielectric annulus (`r_inner < r < r_outer`)
/// - `2`: optional solid center post (`r < r_inner`)
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn generate_coax_ogrid_core(
    r_inner: f64,
    r_outer: f64,
    length: f64,
    n_radial: usize,
    n_theta_per_quad: usize,
    n_z: usize,
    radial_grading: f64,
    include_center_post: bool,
    r_core_frac: f64,
) -> Result<(Vec<[f64; 3]>, Vec<[i64; 4]>, Vec<i64>, Vec<[i64; 3]>, Vec<i64>), String> {
    if r_inner <= 0.0 || r_outer <= r_inner || length <= 0.0 {
        return Err("Require 0 < r_inner < r_outer and length > 0".into());
    }
    if n_radial < 1 || n_theta_per_quad < 2 || n_z < 1 {
        return Err("Require n_radial >= 1, n_theta_per_quad >= 2, n_z >= 1".into());
    }
    if radial_grading <= 0.0 || !radial_grading.is_finite() {
        return Err("radial_grading must be finite and positive".into());
    }

    // Build fundamental first quadrant Q0 (x >= 0, y >= 0, theta in [0, pi/2]) in 2D first,
    // extrude along z via Dompierre, then reflect across x = 0 and y = 0 for guaranteed
    // 100% conforming seams and exact 2-plane mirror symmetry!
    let n_half = (n_theta_per_quad / 2).max(1);
    let n_tq = 2 * n_half; // Guaranteed even so butterfly square matches arc 1-to-1!
    let r_ann = graded_radii(r_inner, r_outer, n_radial, radial_grading);

    // Deduplicated 2D vertex pool in Q0
    let mut uv_q0: Vec<[f64; 2]> = Vec::new();
    let mut vmap_q0: HashMap<(i64, i64), i64> = HashMap::new();
    let scale_q = 1e11 / r_outer.max(1e-6);
    let add_uv = |uv_pool: &mut Vec<[f64; 2]>,
                  vmap: &mut HashMap<(i64, i64), i64>,
                  x: f64,
                  y: f64|
     -> i64 {
        let kx = (x * scale_q).round() as i64;
        let ky = (y * scale_q).round() as i64;
        if let Some(&id) = vmap.get(&(kx, ky)) {
            return id;
        }
        let id = uv_pool.len() as i64;
        // Snap exact mirror-plane zeros cleanly
        let xs = if x.abs() <= 1e-13 * r_outer { 0.0 } else { x };
        let ys = if y.abs() <= 1e-13 * r_outer { 0.0 } else { y };
        uv_pool.push([xs, ys]);
        vmap.insert((kx, ky), id);
        id
    };

    let mut tris_q0: Vec<([i64; 3], i64)> = Vec::new(); // (tri, vol_tag: 1=annulus, 2=post)

    // 1. Annular dielectric block in Q0: r_ann[0..=n_radial] x theta[0..=n_tq]
    let mut ann_grid = vec![vec![0i64; n_tq + 1]; n_radial + 1];
    for (ir, row) in ann_grid.iter_mut().enumerate() {
        let r = r_ann[ir];
        for (it, slot) in row.iter_mut().enumerate() {
            let th = (0.5 * std::f64::consts::PI) * (it as f64) / (n_tq as f64);
            *slot = add_uv(&mut uv_q0, &mut vmap_q0, r * th.cos(), r * th.sin());
        }
    }
    for ir in 0..n_radial {
        for it in 0..n_tq {
            let a = ann_grid[ir][it];
            let b = ann_grid[ir + 1][it];
            let c = ann_grid[ir + 1][it + 1];
            let d = ann_grid[ir][it + 1];
            if (ir + it) % 2 == 0 {
                tris_q0.push(([a, b, c], 1));
                tris_q0.push(([a, c, d], 1));
            } else {
                tris_q0.push(([a, b, d], 1));
                tris_q0.push(([b, c, d], 1));
            }
        }
    }

    // 2. Optional CFD Butterfly O-Grid solid center post (r <= r_inner) in Q0
    if include_center_post {
        let a_core = r_core_frac.clamp(0.25, 0.62) * r_inner;
        let n_in_r = (n_radial / 2).max(1);
        // Core square [0, a_core] x [0, a_core]
        let mut sq = vec![vec![0i64; n_half + 1]; n_half + 1];
        for (ix, row) in sq.iter_mut().enumerate() {
            let x = a_core * (ix as f64) / (n_half as f64);
            for (iy, slot) in row.iter_mut().enumerate() {
                let y = a_core * (iy as f64) / (n_half as f64);
                *slot = add_uv(&mut uv_q0, &mut vmap_q0, x, y);
            }
        }
        for ix in 0..n_half {
            for iy in 0..n_half {
                let p00 = sq[ix][iy];
                let p10 = sq[ix + 1][iy];
                let p11 = sq[ix + 1][iy + 1];
                let p01 = sq[ix][iy + 1];
                if (ix + iy) % 2 == 0 {
                    tris_q0.push(([p00, p10, p11], 2));
                    tris_q0.push(([p00, p11, p01], 2));
                } else {
                    tris_q0.push(([p00, p10, p01], 2));
                    tris_q0.push(([p10, p11, p01], 2));
                }
            }
        }
        // Right butterfly wing: connects (a_core, y) to arc theta in [0, pi/4]
        let mut wing_r = vec![vec![0i64; n_half + 1]; n_in_r + 1];
        for (ir, row) in wing_r.iter_mut().enumerate() {
            let s = (ir as f64) / (n_in_r as f64);
            for (j, slot) in row.iter_mut().enumerate() {
                let p_in = uv_q0[sq[n_half][j] as usize];
                let p_out = uv_q0[ann_grid[0][j] as usize];
                *slot = add_uv(
                    &mut uv_q0,
                    &mut vmap_q0,
                    (1.0 - s) * p_in[0] + s * p_out[0],
                    (1.0 - s) * p_in[1] + s * p_out[1],
                );
            }
        }
        for ir in 0..n_in_r {
            for j in 0..n_half {
                let a = wing_r[ir][j];
                let b = wing_r[ir + 1][j];
                let c = wing_r[ir + 1][j + 1];
                let d = wing_r[ir][j + 1];
                tris_q0.push(([a, b, c], 2));
                tris_q0.push(([a, c, d], 2));
            }
        }
        // Top butterfly wing: connects (x, a_core) to arc theta in [pi/2, pi/4]
        let mut wing_t = vec![vec![0i64; n_half + 1]; n_in_r + 1];
        for (ir, row) in wing_t.iter_mut().enumerate() {
            let s = (ir as f64) / (n_in_r as f64);
            for (j, slot) in row.iter_mut().enumerate() {
                let p_in = uv_q0[sq[n_half - j][n_half] as usize];
                let p_out = uv_q0[ann_grid[0][n_half + j] as usize];
                *slot = add_uv(
                    &mut uv_q0,
                    &mut vmap_q0,
                    (1.0 - s) * p_in[0] + s * p_out[0],
                    (1.0 - s) * p_in[1] + s * p_out[1],
                );
            }
        }
        for ir in 0..n_in_r {
            for j in 0..n_half {
                let a = wing_t[ir][j];
                let b = wing_t[ir + 1][j];
                let c = wing_t[ir + 1][j + 1];
                let d = wing_t[ir][j + 1];
                tris_q0.push(([a, b, c], 2));
                tris_q0.push(([a, c, d], 2));
            }
        }
    }

    let z_levels: Vec<f64> = (0..=n_z)
        .map(|k| length * (k as f64) / (n_z as f64))
        .collect();
    let base_tris_only: Vec<[i64; 3]> = tris_q0.iter().map(|&(t, _)| t).collect();
    let base_tri_vtags: Vec<i64> = tris_q0.iter().map(|&(_, tg)| tg).collect();

    let (verts_q0, tets_q0, _) =
        extrude_tri_mesh_dompierre_core(&uv_q0, &base_tris_only, &z_levels, None, 2)?;
    let n_tri_q0 = base_tri_vtags.len();
    let mut tet_vtags_q0 = Vec::with_capacity(tets_q0.len());
    for _k in 0..n_z {
        for &vt in &base_tri_vtags {
            tet_vtags_q0.push(vt);
            tet_vtags_q0.push(vt);
            tet_vtags_q0.push(vt);
        }
    }
    debug_assert_eq!(tet_vtags_q0.len(), tets_q0.len());
    let _ = n_tri_q0;

    // Reflect Q0 across x = 0 and y = 0 into all 4 quadrants, deduplicating vertices cleanly!
    let mut verts: Vec<[f64; 3]> = Vec::with_capacity(verts_q0.len() * 4);
    let mut vmap_3d: HashMap<(i64, i64, i64), i64> = HashMap::with_capacity(verts_q0.len() * 4);
    let sc3 = 1e11 / r_outer.max(length).max(1e-6);
    let get_or_add_3d = |v_pool: &mut Vec<[f64; 3]>,
                         vmap: &mut HashMap<(i64, i64, i64), i64>,
                         p: [f64; 3]|
     -> i64 {
        let px = if p[0].abs() <= 1e-13 * r_outer { 0.0 } else { p[0] };
        let py = if p[1].abs() <= 1e-13 * r_outer { 0.0 } else { p[1] };
        let pz = if p[2].abs() <= 1e-13 * length { 0.0 } else { p[2] };
        let key = ((px * sc3).round() as i64, (py * sc3).round() as i64, (pz * sc3).round() as i64);
        if let Some(&id) = vmap.get(&key) {
            return id;
        }
        let id = v_pool.len() as i64;
        v_pool.push([px, py, pz]);
        vmap.insert(key, id);
        id
    };

    let mut tets: Vec<[i64; 4]> = Vec::with_capacity(tets_q0.len() * 4);
    let mut tet_tags: Vec<i64> = Vec::with_capacity(tets_q0.len() * 4);
    let signs_quad: [(f64, f64); 4] = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
    for &(sx, sy) in &signs_quad {
        let q_map: Vec<i64> = verts_q0
            .iter()
            .map(|&p| get_or_add_3d(&mut verts, &mut vmap_3d, [sx * p[0], sy * p[1], p[2]]))
            .collect();
        for (e, &nd) in tets_q0.iter().enumerate() {
            let mapped = [
                q_map[nd[0] as usize],
                q_map[nd[1] as usize],
                q_map[nd[2] as usize],
                q_map[nd[3] as usize],
            ];
            tets.push(orient_tet_positive(&verts, mapped));
            tet_tags.push(tet_vtags_q0[e]);
        }
    }

    // Extract tagged boundary & conductor interface triangles deterministically
    let tol_z = 1e-9 * length.max(1e-3);
    let tol_r = 1e-6 * r_outer.max(1e-4);
    let mut tris: Vec<[i64; 3]> = Vec::new();
    let mut tri_tags: Vec<i64> = Vec::new();
    let mut seen_inner: HashSet<(i64, i64, i64)> = HashSet::new();

    for (e, &nd) in tets.iter().enumerate() {
        let vtag = tet_tags[e];
        for &(a, b, c) in &LOCAL_FACES {
            let tri = [nd[a], nd[b], nd[c]];
            let p0 = verts[tri[0] as usize];
            let p1 = verts[tri[1] as usize];
            let p2 = verts[tri[2] as usize];
            let r0 = (p0[0] * p0[0] + p0[1] * p0[1]).sqrt();
            let r1 = (p1[0] * p1[0] + p1[1] * p1[1]).sqrt();
            let r2 = (p2[0] * p2[0] + p2[1] * p2[1]).sqrt();

            if p0[2].abs() <= tol_z && p1[2].abs() <= tol_z && p2[2].abs() <= tol_z {
                tris.push(tri);
                tri_tags.push(if vtag == 1 { 11 } else { 14 });
            } else if (p0[2] - length).abs() <= tol_z
                && (p1[2] - length).abs() <= tol_z
                && (p2[2] - length).abs() <= tol_z
            {
                tris.push(tri);
                tri_tags.push(if vtag == 1 { 12 } else { 15 });
            } else if (r0 - r_outer).abs() <= tol_r
                && (r1 - r_outer).abs() <= tol_r
                && (r2 - r_outer).abs() <= tol_r
            {
                tris.push(tri);
                tri_tags.push(10);
            } else if (r0 - r_inner).abs() <= tol_r
                && (r1 - r_inner).abs() <= tol_r
                && (r2 - r_inner).abs() <= tol_r
            {
                let key = sort3(tri[0], tri[1], tri[2]);
                if seen_inner.insert(key) {
                    tris.push(tri);
                    tri_tags.push(13);
                }
            }
        }
    }

    Ok((verts, tets, tet_tags, tris, tri_tags))
}

/// Generate a mirror-symmetric CFD butterfly O-Grid coaxial line / package via tetrahedral mesh.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (r_inner, r_outer, length, n_radial = 4, n_theta_per_quad = 6, n_z = 8, radial_grading = 1.18, include_center_post = false, r_core_frac = 0.45))]
pub fn generate_coax_ogrid_tet_mesh_rs<'py>(
    py: Python<'py>,
    r_inner: f64,
    r_outer: f64,
    length: f64,
    n_radial: usize,
    n_theta_per_quad: usize,
    n_z: usize,
    radial_grading: f64,
    include_center_post: bool,
    r_core_frac: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (verts, tets, tet_tags, tris, tri_tags) = py
        .allow_threads(|| {
            generate_coax_ogrid_core(
                r_inner,
                r_outer,
                length,
                n_radial,
                n_theta_per_quad,
                n_z,
                radial_grading,
                include_center_post,
                r_core_frac,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = verts.len();
    let n_t = tets.len();
    let n_f = tris.len();
    let v_flat: Vec<f64> = verts.into_iter().flatten().collect();
    let t_flat: Vec<i64> = tets.into_iter().flatten().collect();
    let f_flat: Vec<i64> = tris.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item("tet_tags", PyArray1::from_vec(py, tet_tags))?;
    out.set_item("tris", PyArray1::from_vec(py, f_flat).reshape([n_f, 3])?)?;
    out.set_item("tri_tags", PyArray1::from_vec(py, tri_tags))?;
    Ok(out)
}

#[inline]
fn tet_quality_metrics(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> (f64, f64, f64, f64, f64, f64) {
    let det = tet_signed_det(p0, p1, p2, p3);
    let vol = det.abs() / 6.0;
    let pts = [p0, p1, p2, p3];
    let mut e_min = f64::INFINITY;
    let mut e_max = 0.0f64;
    for &(a, b) in &LOCAL_EDGES {
        let len = norm3(sub3(pts[b], pts[a]));
        if len < e_min {
            e_min = len;
        }
        if len > e_max {
            e_max = len;
        }
    }
    if vol <= 1e-36 {
        return (det, 0.0, 180.0, f64::INFINITY, e_min, e_max);
    }

    let mut n0 = cross3(sub3(p2, p0), sub3(p1, p0));
    let mut n1 = cross3(sub3(p1, p0), sub3(p3, p0));
    let mut n2 = cross3(sub3(p3, p0), sub3(p2, p0));
    let mut n3 = cross3(sub3(p2, p1), sub3(p3, p1));
    if det < 0.0 {
        for n in [&mut n0, &mut n1, &mut n2, &mut n3] {
            n[0] = -n[0];
            n[1] = -n[1];
            n[2] = -n[2];
        }
    }
    let ns = [n0, n1, n2, n3];
    let nn = [norm3(n0), norm3(n1), norm3(n2), norm3(n3)];
    if nn.iter().any(|&v| v <= 1e-36) {
        return (det, 0.0, 180.0, f64::INFINITY, e_min, e_max);
    }
    let un = [
        [ns[0][0] / nn[0], ns[0][1] / nn[0], ns[0][2] / nn[0]],
        [ns[1][0] / nn[1], ns[1][1] / nn[1], ns[1][2] / nn[1]],
        [ns[2][0] / nn[2], ns[2][1] / nn[2], ns[2][2] / nn[2]],
        [ns[3][0] / nn[3], ns[3][1] / nn[3], ns[3][2] / nn[3]],
    ];
    let mut d_min = 180.0f64;
    let mut d_max = 0.0f64;
    for &(fi, fj) in &DIHEDRAL_PAIRS {
        let c = (-dot3(un[fi], un[fj])).clamp(-1.0, 1.0);
        let ang = c.acos().to_degrees();
        if ang < d_min {
            d_min = ang;
        }
        if ang > d_max {
            d_max = ang;
        }
    }
    let surf = 0.5 * (nn[0] + nn[1] + nn[2] + nn[3]);
    let r_in = 3.0 * vol / surf.max(1e-36);
    let a = norm3(sub3(p1, p0));
    let b = norm3(sub3(p2, p0));
    let c = norm3(sub3(p3, p0));
    let aa = norm3(sub3(p3, p2));
    let bb = norm3(sub3(p3, p1));
    let cc = norm3(sub3(p2, p1));
    let pa = a * aa;
    let pb = b * bb;
    let pc = c * cc;
    let semi = 0.5 * (pa + pb + pc);
    let heron = (semi * (semi - pa) * (semi - pb) * (semi - pc)).max(0.0).sqrt();
    let r_circ = heron / (6.0 * vol);
    let aspect = (r_circ / (3.0 * r_in).max(1e-36)).max(1.0);
    (det, d_min, d_max, aspect, e_min, e_max)
}

/// Fast `rayon`-parallel tetrahedral mesh quality audit and pre-flight RF mesh resolution guard.
#[pyfunction]
#[pyo3(signature = (vertices, tets, tris = None, tri_tags = None, f_max_hz = None, max_eps_r = 1.0))]
pub fn audit_tet_mesh_quality_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tris: Option<PyReadonlyArray2<'py, i64>>,
    tri_tags: Option<PyReadonlyArray1<'py, i64>>,
    f_max_hz: Option<f64>,
    max_eps_r: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices must be (N, 3) and tets must be (M, 4)",
        ));
    }
    let n_v = v_a.nrows();
    let n_t = t_a.nrows();
    let verts: Vec<[f64; 3]> = (0..n_v).map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]]).collect();
    let tets_v: Vec<[i64; 4]> = (0..n_t)
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let tris_opt: Option<Vec<[i64; 3]>> = tris.map(|arr| {
        let a = arr.as_array();
        (0..a.nrows()).map(|i| [a[[i, 0]], a[[i, 1]], a[[i, 2]]]).collect()
    });
    let tags_opt: Option<Vec<i64>> = match tri_tags {
        Some(arr) => Some(arr.as_slice()?.to_vec()),
        None => None,
    };
    let n_v_chk = verts.len();
    for nd in &tets_v {
        if nd.iter().any(|&v| v < 0 || (v as usize) >= n_v_chk) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative or out-of-range vertex index",
            ));
        }
    }
    if let Some(ref trs) = tris_opt {
        for tr in trs {
            if tr.iter().any(|&v| v < 0 || (v as usize) >= n_v_chk) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tris contains negative or out-of-range vertex index",
                ));
            }
        }
    }

    let (
        n_inv,
        n_deg,
        min_det,
        max_det,
        total_vol,
        min_dih,
        max_dih,
        min_ar,
        max_ar,
        mean_ar,
        min_edge,
        max_edge,
        n_nonman,
        n_bfaces,
        n_hanging,
        all_tris_owned,
        areas_by_tag,
    ) = py.allow_threads(|| {
        if n_t == 0 {
            return (
                0usize,
                0usize,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0usize,
                0usize,
                0usize,
                true,
                HashMap::<i64, f64>::new(),
            );
        }

        let per_tet: Vec<(f64, f64, f64, f64, f64, f64)> = tets_v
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
        let mut max_det = f64::NEG_INFINITY;
        let mut total_vol = 0.0f64;
        let mut min_dih = 180.0f64;
        let mut max_dih = 0.0f64;
        let mut min_ar = f64::INFINITY;
        let mut max_ar = 0.0f64;
        let mut sum_ar = 0.0f64;
        let mut min_edge = f64::INFINITY;
        let mut max_edge = 0.0f64;

        for (det, dlo, dhi, ar, elo, ehi) in per_tet {
            if det < 0.0 {
                n_inv += 1;
            }
            if det.abs() <= 1e-36 {
                n_deg += 1;
            }
            min_det = min_det.min(det);
            max_det = max_det.max(det);
            total_vol += det.abs() / 6.0;
            min_dih = min_dih.min(dlo);
            max_dih = max_dih.max(dhi);
            min_ar = min_ar.min(ar);
            max_ar = max_ar.max(ar);
            sum_ar += ar;
            min_edge = min_edge.min(elo);
            max_edge = max_edge.max(ehi);
        }
        let mean_ar = sum_ar / (n_t as f64);

        // Face-sharing counts
        let mut face_cnt: std::collections::BTreeMap<(i64, i64, i64), usize> =
            std::collections::BTreeMap::new();
        for &nd in &tets_v {
            for &(a, b, c) in &LOCAL_FACES {
                let key = sort3(nd[a], nd[b], nd[c]);
                *face_cnt.entry(key).or_insert(0) += 1;
            }
        }
        let mut bfaces: Vec<(i64, i64, i64)> = Vec::new();
        let mut n_nonman = 0usize;
        for (&k, &cnt) in &face_cnt {
            if cnt == 1 {
                bfaces.push(k);
            } else if cnt > 2 {
                n_nonman += 1;
            }
        }

        // Hanging-node check across boundary faces (parallel over boundary faces)
        let mut bvert_set: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
        for &(a, b, c) in &bfaces {
            bvert_set.insert(a);
            bvert_set.insert(b);
            bvert_set.insert(c);
        }
        let bverts: Vec<i64> = bvert_set.into_iter().collect();
        let mut lo_all = [f64::INFINITY; 3];
        let mut hi_all = [f64::NEG_INFINITY; 3];
        for p in &verts {
            for d in 0..3 {
                lo_all[d] = lo_all[d].min(p[d]);
                hi_all[d] = hi_all[d].max(p[d]);
            }
        }
        let span = (hi_all[0] - lo_all[0])
            .max(hi_all[1] - lo_all[1])
            .max(hi_all[2] - lo_all[2])
            .max(1e-9);
        let tol = (1e-7 * span).max(1e-12);

        // V2-06: O(N) 3D spatial voxel hash replacing quadratic O(N_bfaces * N_bverts) scan!
        // Choose cell size ~ mean boundary edge length (bounded to keep ~O(1) vertices per cell).
        let mut edge_sum = 0.0_f64;
        let sample_n = bfaces.len().min(4096);
        let step_s = (bfaces.len() / sample_n.max(1)).max(1);
        let mut n_samp = 0usize;
        for idx in (0..bfaces.len()).step_by(step_s) {
            let (a, b, c) = bfaces[idx];
            let p0 = verts[a as usize];
            let p1 = verts[b as usize];
            let p2 = verts[c as usize];
            edge_sum += norm3(sub3(p1, p0)) + norm3(sub3(p2, p1)) + norm3(sub3(p0, p2));
            n_samp += 3;
        }
        let mean_edge = if n_samp > 0 {
            edge_sum / (n_samp as f64)
        } else {
            span / ((bverts.len().max(1) as f64).cbrt().max(1.0))
        };
        let cell_h = mean_edge.clamp(span / 256.0, span).max(tol * 16.0);
        let inv_cell_h = 1.0 / cell_h;
        let mut voxel_grid: HashMap<(i64, i64, i64), Vec<i64>> =
            HashMap::with_capacity(bverts.len());
        for &vid in &bverts {
            let pv = verts[vid as usize];
            let key = (
                ((pv[0] - lo_all[0]) * inv_cell_h).floor() as i64,
                ((pv[1] - lo_all[1]) * inv_cell_h).floor() as i64,
                ((pv[2] - lo_all[2]) * inv_cell_h).floor() as i64,
            );
            voxel_grid.entry(key).or_default().push(vid);
        }

        let hanging_sets: Vec<Vec<i64>> = bfaces
            .par_iter()
            .map(|&(a, b, c)| {
                let p0 = verts[a as usize];
                let p1 = verts[b as usize];
                let p2 = verts[c as usize];
                let flo = [
                    p0[0].min(p1[0]).min(p2[0]) - tol,
                    p0[1].min(p1[1]).min(p2[1]) - tol,
                    p0[2].min(p1[2]).min(p2[2]) - tol,
                ];
                let fhi = [
                    p0[0].max(p1[0]).max(p2[0]) + tol,
                    p0[1].max(p1[1]).max(p2[1]) + tol,
                    p0[2].max(p1[2]).max(p2[2]) + tol,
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
                let ix0 = ((flo[0] - lo_all[0]) * inv_cell_h).floor() as i64;
                let ix1 = ((fhi[0] - lo_all[0]) * inv_cell_h).floor() as i64;
                let iy0 = ((flo[1] - lo_all[1]) * inv_cell_h).floor() as i64;
                let iy1 = ((fhi[1] - lo_all[1]) * inv_cell_h).floor() as i64;
                let iz0 = ((flo[2] - lo_all[2]) * inv_cell_h).floor() as i64;
                let iz1 = ((fhi[2] - lo_all[2]) * inv_cell_h).floor() as i64;
                let n_cells = ((ix1 - ix0 + 1).max(0) as u64)
                    .saturating_mul((iy1 - iy0 + 1).max(0) as u64)
                    .saturating_mul((iz1 - iz0 + 1).max(0) as u64);

                let mut found = Vec::new();
                let mut check_vid = |vid: i64| {
                    if vid == a || vid == b || vid == c {
                        return;
                    }
                    let pv = verts[vid as usize];
                    if pv[0] < flo[0]
                        || pv[0] > fhi[0]
                        || pv[1] < flo[1]
                        || pv[1] > fhi[1]
                        || pv[2] < flo[2]
                        || pv[2] > fhi[2]
                    {
                        return;
                    }
                    let vp = sub3(pv, p0);
                    if dot3(vp, nvec).abs() / nlen > tol {
                        return;
                    }
                    let d20 = dot3(vp, e0);
                    let d21 = dot3(vp, e1);
                    let u = (d11 * d20 - d01 * d21) / denom;
                    let v = (d00 * d21 - d01 * d20) / denom;
                    let w = 1.0 - u - v;
                    if u >= -1e-6 && v >= -1e-6 && w >= -1e-6 {
                        let d_c = norm3(sub3(pv, p0))
                            .min(norm3(sub3(pv, p1)))
                            .min(norm3(sub3(pv, p2)));
                        if d_c > tol {
                            found.push(vid);
                        }
                    }
                };

                // If a single unusually huge face spans > 4096 cells, scan `bverts`; else O(1) cells
                if n_cells > 4096 {
                    for &vid in &bverts {
                        check_vid(vid);
                    }
                } else {
                    for ix in ix0..=ix1 {
                        for iy in iy0..=iy1 {
                            for iz in iz0..=iz1 {
                                if let Some(bucket) = voxel_grid.get(&(ix, iy, iz)) {
                                    for &vid in bucket {
                                        check_vid(vid);
                                    }
                                }
                            }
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

        // Surface triangle tag areas & ownership check
        let mut all_owned = true;
        let mut areas_by_tag: HashMap<i64, f64> = HashMap::new();
        if let (Some(tr_v), Some(tg_v)) = (tris_opt, tags_opt) {
            for (i, &t) in tr_v.iter().enumerate() {
                let key = sort3(t[0], t[1], t[2]);
                if !face_cnt.contains_key(&key) {
                    all_owned = false;
                }
                let p0 = verts[t[0] as usize];
                let p1 = verts[t[1] as usize];
                let p2 = verts[t[2] as usize];
                let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
                let tg = tg_v.get(i).copied().unwrap_or(0);
                *areas_by_tag.entry(tg).or_insert(0.0) += area;
            }
        }

        (
            n_inv,
            n_deg,
            min_det,
            max_det,
            total_vol,
            min_dih,
            max_dih,
            min_ar,
            max_ar,
            mean_ar,
            min_edge,
            max_edge,
            n_nonman,
            bfaces.len(),
            hang_unique.len(),
            all_owned,
            areas_by_tag,
        )
    });

    let mut hints: Vec<String> = Vec::new();
    if n_inv > 0 {
        hints.push(format!("Mesh has {n_inv} inverted tetrahedra (det(J) < 0); fix orientation."));
    }
    if n_deg > 0 {
        hints.push(format!("Mesh has {n_deg} degenerate zero-volume tetrahedra."));
    }
    if n_nonman > 0 {
        hints.push(format!("Mesh has {n_nonman} non-manifold interior faces shared by >2 tets."));
    }
    if n_hanging > 0 {
        hints.push(format!("Mesh has {n_hanging} hanging nodes (non-conforming T-junctions)."));
    }
    if !all_tris_owned {
        hints.push("Some tagged surface triangles do not match any tetrahedral face.".into());
    }
    if min_dih > 0.0 && min_dih < 5.0 {
        hints.push(format!(
            "Minimum dihedral angle {min_dih:.2} deg < 5 deg; consider relaxing grading ratio."
        ));
    }

    let mut h_over_lambda_g: Option<f64> = None;
    let mut lambda_g_min: Option<f64> = None;
    if let Some(fmax) = f_max_hz {
        if fmax > 0.0 && fmax.is_finite() {
            let er = max_eps_r.max(1.0);
            let lam_g = C0_M_PER_S / (fmax * er.sqrt());
            let ratio = max_edge / lam_g;
            lambda_g_min = Some(lam_g);
            h_over_lambda_g = Some(ratio);
            if ratio > 0.25 {
                hints.push(format!(
                    "Coarse RF mesh: max edge h/lambda_g = {ratio:.3} > 0.25 at {:.3} GHz (eps_r={er:.2}); refine mesh.",
                    fmax * 1e-9
                ));
            }
        }
    }

    let is_conformal = n_nonman == 0 && n_hanging == 0 && all_tris_owned;
    let passed = n_t > 0 && n_inv == 0 && n_deg == 0 && is_conformal;

    let out = PyDict::new(py);
    out.set_item("n_vertices", n_v)?;
    out.set_item("n_tets", n_t)?;
    out.set_item("n_inverted", n_inv)?;
    out.set_item("n_degenerate", n_deg)?;
    out.set_item("min_det", min_det)?;
    out.set_item("max_det", max_det)?;
    out.set_item("total_volume_m3", total_vol)?;
    out.set_item("min_dihedral_deg", min_dih)?;
    out.set_item("max_dihedral_deg", max_dih)?;
    out.set_item("min_aspect_ratio", min_ar)?;
    out.set_item("max_aspect_ratio", max_ar)?;
    out.set_item("mean_aspect_ratio", mean_ar)?;
    out.set_item("min_edge_len_m", min_edge)?;
    out.set_item("max_edge_len_m", max_edge)?;
    out.set_item("n_nonmanifold_faces", n_nonman)?;
    out.set_item("n_boundary_faces", n_bfaces)?;
    out.set_item("n_hanging_nodes", n_hanging)?;
    out.set_item("is_conformal", is_conformal)?;
    out.set_item("passed", passed)?;
    if let Some(lg) = lambda_g_min {
        out.set_item("lambda_g_min_m", lg)?;
    }
    if let Some(hl) = h_over_lambda_g {
        out.set_item("h_over_lambda_g", hl)?;
    }
    let area_d = PyDict::new(py);
    for (k, v) in areas_by_tag {
        area_d.set_item(k, v)?;
    }
    out.set_item("surface_areas_by_tag", area_d)?;
    out.set_item("hints", hints)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graded_box_positive_det_and_volume() {
        let xs = [0.0, 0.2, 0.5, 0.8, 1.0];
        let ys = [0.0, 0.5, 1.0];
        let zs = [0.0, 0.3, 0.7, 1.0];
        let (v, t) = generate_graded_box_core(&xs, &ys, &zs, true).unwrap();
        assert_eq!(t.len(), 4 * 2 * 3 * 6);
        let mut vol = 0.0;
        for &nd in &t {
            let d = tet_signed_det(
                v[nd[0] as usize],
                v[nd[1] as usize],
                v[nd[2] as usize],
                v[nd[3] as usize],
            );
            assert!(d > 0.0);
            vol += d / 6.0;
        }
        assert!((vol - 1.0).abs() <= 1e-13);
    }

    #[test]
    fn test_dompierre_17um_thin_copper_conforming() {
        // 2x2 unit square subdivided into 8 triangles, extruded through substrate + 17 um Cu + air
        let uv = [
            [0.0, 0.0],
            [0.005, 0.0],
            [0.010, 0.0],
            [0.0, 0.005],
            [0.005, 0.005],
            [0.010, 0.005],
            [0.0, 0.010],
            [0.005, 0.010],
            [0.010, 0.010],
        ];
        let tris = [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [3, 4, 7],
            [3, 7, 6],
            [4, 5, 8],
            [4, 8, 7],
        ];
        let levels = [0.0, 0.000508, 0.000508 + 17e-6, 0.004];
        let (verts, tets, tags) =
            extrude_tri_mesh_dompierre_core(&uv, &tris, &levels, Some(&[2, 3, 1]), 1).unwrap();
        assert_eq!(tets.len(), 8 * 3 * 3);
        assert_eq!(tags.len(), tets.len());
        let mut vol = 0.0;
        let mut fcnt: HashMap<(i64, i64, i64), usize> = HashMap::new();
        for &nd in &tets {
            let d = tet_signed_det(
                verts[nd[0] as usize],
                verts[nd[1] as usize],
                verts[nd[2] as usize],
                verts[nd[3] as usize],
            );
            assert!(d > 0.0, "Negative det in Dompierre 17um extrusion!");
            vol += d / 6.0;
            for &(a, b, c) in &LOCAL_FACES {
                *fcnt.entry(sort3(nd[a], nd[b], nd[c])).or_insert(0) += 1;
            }
        }
        let exp_vol = 0.010 * 0.010 * 0.004;
        assert!((vol - exp_vol).abs() / exp_vol <= 1e-12);
        assert!(fcnt.values().all(|&c| c <= 2), "Non-manifold face detected");
    }

    #[test]
    fn test_coax_ogrid_hollow_and_center_post() {
        for include_post in [false, true] {
            let (v, t, _tt, tris, ttags) = generate_coax_ogrid_core(
                0.0005, 0.001675, 0.010, 3, 4, 4, 1.15, include_post, 0.45,
            )
            .unwrap();
            assert!(!t.is_empty());
            let mut fcnt: HashMap<(i64, i64, i64), usize> = HashMap::new();
            for &nd in &t {
                let d = tet_signed_det(
                    v[nd[0] as usize],
                    v[nd[1] as usize],
                    v[nd[2] as usize],
                    v[nd[3] as usize],
                );
                assert!(d > 0.0, "Inverted tet in coax O-grid!");
                for &(a, b, c) in &LOCAL_FACES {
                    *fcnt.entry(sort3(nd[a], nd[b], nd[c])).or_insert(0) += 1;
                }
            }
            assert!(fcnt.values().all(|&c| c <= 2));
            let n_p1 = ttags.iter().filter(|&&tg| tg == 11).count();
            let n_p2 = ttags.iter().filter(|&&tg| tg == 12).count();
            let n_in = ttags.iter().filter(|&&tg| tg == 13).count();
            let n_out = ttags.iter().filter(|&&tg| tg == 10).count();
            assert!(n_p1 > 0 && n_p1 == n_p2);
            assert!(n_in > 0 && n_out > 0);
            assert_eq!(tris.len(), ttags.len());
        }
    }

    #[test]
    fn test_spade_cdt_45deg_trace_and_cylindrical_via_dompierre() {
        // 10mm x 10mm domain containing a 45-deg diagonal trace polygon and a 16-sided circular via
        let mut pts: Vec<[f64; 2]> = vec![
            [-0.005, 0.0],
            [0.005, 0.0],
            [0.005, 0.010],
            [-0.005, 0.010],
            [-0.0025, 0.0025],
            [-0.0015, 0.0015],
            [0.0025, 0.0055],
            [0.0015, 0.0065],
        ];
        let mut segs: Vec<[i64; 2]> = vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
        ];
        // Add a 16-sided circular via centered at (0.0, 0.004) with radius 0.35mm inside the trace
        let n_sides = 16usize;
        let r_via = 0.00035;
        let base_via = pts.len() as i64;
        for k in 0..n_sides {
            let th = 2.0 * std::f64::consts::PI * (k as f64) / (n_sides as f64);
            pts.push([r_via * th.cos(), 0.004 + r_via * th.sin()]);
            let next_k = ((k + 1) % n_sides) as i64;
            segs.push([base_via + k as i64, base_via + next_k]);
        }

        let (uv, tris, _complete, min_ang, _max_ar) =
            triangulate_pslg_2d_core(&pts, &segs, 20.0, Some(1.5e-6), None, 4000, false).unwrap();
        assert!(tris.len() > 40);
        assert!(min_ang > 10.0, "Unexpected sliver triangle: min_ang={min_ang}");

        // Verify 2D area conservation & circular via interior area accuracy
        let mut tot_2d_area = 0.0;
        let mut via_2d_area = 0.0;
        for &[a, b, c] in &tris {
            let p0 = uv[a as usize];
            let p1 = uv[b as usize];
            let p2 = uv[c as usize];
            let area =
                0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]));
            assert!(area > 0.0);
            tot_2d_area += area;
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cz = (p0[1] + p1[1] + p2[1]) / 3.0 - 0.004;
            if cx * cx + cz * cz < r_via * r_via {
                via_2d_area += area;
            }
        }
        let exp_tot_2d = 0.010 * 0.010;
        assert!((tot_2d_area - exp_tot_2d).abs() / exp_tot_2d <= 1e-12);
        let exp_via_poly = 0.5
            * (n_sides as f64)
            * r_via
            * r_via
            * (2.0 * std::f64::consts::PI / (n_sides as f64)).sin();
        assert!(
            (via_2d_area - exp_via_poly).abs() / exp_via_poly <= 1e-11,
            "Cylindrical via 2D area mismatch: got {via_2d_area}, exp {exp_via_poly}"
        );

        // Extrude via Dompierre through substrate + 17um Cu + air (Y-axis)
        let y_levels = [0.0, 0.000508, 0.000508 + 17e-6, 0.003];
        let (verts, tets, _tags) =
            extrude_tri_mesh_dompierre_core(&uv, &tris, &y_levels, Some(&[2, 3, 1]), 1).unwrap();
        let mut vol = 0.0;
        let mut fcnt: HashMap<(i64, i64, i64), usize> = HashMap::new();
        for &nd in &tets {
            let d = tet_signed_det(
                verts[nd[0] as usize],
                verts[nd[1] as usize],
                verts[nd[2] as usize],
                verts[nd[3] as usize],
            );
            assert!(d > 0.0, "Inverted tet in spade CDT + Dompierre!");
            vol += d / 6.0;
            for &(a, b, c) in &LOCAL_FACES {
                *fcnt.entry(sort3(nd[a], nd[b], nd[c])).or_insert(0) += 1;
            }
        }
        let exp_vol = exp_tot_2d * 0.003;
        assert!((vol - exp_vol).abs() / exp_vol <= 1e-12);
        assert!(
            fcnt.values().all(|&c| c <= 2),
            "Non-manifold face in spade+Dompierre!"
        );
    }

    #[test]
    fn test_voronoi_lfs_narrow_slit_grading() {
        // 10mm x 10mm box containing two parallel traces separated by a narrow 0.10mm gap
        let pts = vec![
            [0.0, 0.0],
            [0.010, 0.0],
            [0.010, 0.010],
            [0.0, 0.010],
            // Left trace: x in [3.95mm, 4.95mm], y in [2.0mm, 8.0mm]
            [0.00395, 0.002],
            [0.00495, 0.002],
            [0.00495, 0.008],
            [0.00395, 0.008],
            // Right trace: x in [5.05mm, 6.05mm], y in [2.0mm, 8.0mm] (gap = 0.10mm!)
            [0.00505, 0.002],
            [0.00605, 0.002],
            [0.00605, 0.008],
            [0.00505, 0.008],
        ];
        let segs = vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [8, 9],
            [9, 10],
            [10, 11],
            [11, 8],
        ];
        let lfs = compute_voronoi_lfs_sizing_core(&pts, &segs, Some(4.0e-5), Some(2.5e-3), 1.0)
            .unwrap();
        assert!(!lfs.voronoi_medial_points.is_empty());
        // Slit vertices (5, 6, 8, 11) must detect 0.05mm half-gap LFS
        let slit_lfs = lfs.lfs_per_vertex[5].max(lfs.lfs_per_vertex[8]);
        let outer_lfs = lfs.lfs_per_vertex[0];
        assert!(
            slit_lfs <= 0.00012,
            "Expected narrow slit LFS <= 0.12mm, got {slit_lfs}"
        );
        assert!(
            outer_lfs > 8.0 * slit_lfs,
            "Expected far-field outer LFS >> slit LFS: outer={outer_lfs}, slit={slit_lfs}"
        );
        // Subdivide & triangulate: triangles near slit must be much smaller than far-field!
        let (sub_pts, sub_segs) = subdivide_pslg_by_voronoi_lfs(&pts, &segs, &lfs, 1.75, 24);
        let (uv, tris, _ok, min_ang, _max_a) =
            triangulate_pslg_2d_core(&sub_pts, &sub_segs, 22.0, Some(3.0e-6), None, 6000, false)
                .unwrap();
        assert!(min_ang >= 18.0, "Sliver triangle detected: min_ang={min_ang}");
        let mut slit_areas = Vec::new();
        let mut far_areas = Vec::new();
        for &[a, b, c] in &tris {
            let p0 = uv[a as usize];
            let p1 = uv[b as usize];
            let p2 = uv[c as usize];
            let area =
                0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            if (cx - 0.005).abs() < 0.0002 && (0.002..=0.008).contains(&cy) {
                slit_areas.push(area);
            } else if cx < 0.0015 || cx > 0.0085 {
                far_areas.push(area);
            }
        }
        assert!(!slit_areas.is_empty() && !far_areas.is_empty());
        let mean_slit = slit_areas.iter().sum::<f64>() / (slit_areas.len() as f64);
        let mean_far = far_areas.iter().sum::<f64>() / (far_areas.len() as f64);
        assert!(
            mean_far > 5.0 * mean_slit,
            "Voronoi LFS must grade far-field >> slit area: far={mean_far}, slit={mean_slit}"
        );
    }
}
