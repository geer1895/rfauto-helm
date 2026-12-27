//! Clean-room Apache-2.0 `i64` Integer Exact Polygon Boolean & Planarization Engine (`V2-05`).
//!
//! Uses `i_overlay` (`MIT OR Apache-2.0`, pure Rust) on a nanometer (`1e-9 m`) `i64` integer grid:
//! - Round-cap segment & arc polyline expansion (eliminates V-notches at arc-segment joints);
//! - Per-`(layer, net)` `OverlayRule::Union` (`FillRule::NonZero`) with exact nested hole
//!   decomposition (decomposes KiCad keyhole `filled_polygon` rings into clean `outer` + `holes`);
//! - `OverlayRule::Difference` for `(keepout ...)` subtraction & automatic non-same-net via
//!   clearance antipads (zero plane shorts);
//! - True 2D `i64` planar snap-rounding + exact `i128` segment-segment intersection splitting
//!   preserving 45-degree miters & circular arcs (replaces 1D X/Y `snap_axis` clustering and
//!   prevents `spade` CDT floating-point self-intersection panics on dirty industrial PCBs).

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay::{ContourDirection, IntOverlayOptions, Overlay, ShapeType};
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::core::solver::Solver;
use i_overlay::i_float::int::point::IntPoint;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Default nanometer snap grid (`1 nm = 1e-9 m`). Even a 10 m board fits within `1e10 << 4.6e18`.
pub const DEFAULT_GRID_M: f64 = 1.0e-9;
/// Safe coordinate clamp strictly inside `i_overlay`'s `i64` limit `[-2^62, 2^62 - 1]`.
const MAX_I64_COORD: f64 = 4.0e15;

/// Cleaned polygon shape with strictly CCW outer contour and CW hole contours.
#[derive(Debug, Clone)]
pub struct CleanPolyShape {
    pub outer: Vec<[f64; 2]>,
    pub holes: Vec<Vec<[f64; 2]>>,
}

#[inline]
fn to_i64_pt(p: [f64; 2], inv_grid: f64) -> IntPoint<i64> {
    let x = (p[0] * inv_grid).clamp(-MAX_I64_COORD, MAX_I64_COORD).round() as i64;
    let y = (p[1] * inv_grid).clamp(-MAX_I64_COORD, MAX_I64_COORD).round() as i64;
    IntPoint::new(x, y)
}

#[inline]
fn from_i64_pt(p: IntPoint<i64>, grid_m: f64) -> [f64; 2] {
    [p.x as f64 * grid_m, p.y as f64 * grid_m]
}

fn contour_to_i64(pts: &[[f64; 2]], inv_grid: f64) -> Vec<IntPoint<i64>> {
    let mut out: Vec<IntPoint<i64>> = Vec::with_capacity(pts.len());
    for &p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let q = to_i64_pt(p, inv_grid);
        if out.last().copied() != Some(q) {
            out.push(q);
        }
    }
    while out.len() >= 2 && out.first() == out.last() {
        out.pop();
    }
    out
}

fn signed_area_2x_i64(ring: &[IntPoint<i64>]) -> i128 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut sum: i128 = 0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += (a.x as i128) * (b.y as i128) - (b.x as i128) * (a.y as i128);
    }
    sum
}

/// Remove near-collinear / micro-edge vertices while strictly preserving closed contour topology.
fn simplify_closed_ring(pts: &[[f64; 2]], tol_m: f64) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n <= 3 || tol_m <= 0.0 {
        return pts.to_vec();
    }
    let tol2 = tol_m * tol_m;
    // Pass 1: collapse micro-edges shorter than tol_m
    let mut work: Vec<[f64; 2]> = Vec::with_capacity(n);
    for &p in pts {
        if let Some(&prev) = work.last() {
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            if dx * dx + dy * dy < tol2 {
                continue;
            }
        }
        work.push(p);
    }
    while work.len() > 3 {
        let a = work[0];
        let b = *work.last().unwrap();
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        if dx * dx + dy * dy < tol2 {
            work.pop();
        } else {
            break;
        }
    }
    if work.len() <= 3 {
        return work;
    }
    // Pass 2: drop interior vertices whose perpendicular deviation from chord (prev->next) < tol_m
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(work.len());
    let m = work.len();
    for i in 0..m {
        let prev = work[(i + m - 1) % m];
        let cur = work[i];
        let next = work[(i + 1) % m];
        let ux = next[0] - prev[0];
        let uy = next[1] - prev[1];
        let len = ux.hypot(uy);
        if len <= 1e-18 {
            continue;
        }
        let cross = ((cur[0] - prev[0]) * uy - (cur[1] - prev[1]) * ux).abs();
        let perp = cross / len;
        // Also check projection lies between prev and next (don't collapse sharp 180-deg tips)
        let dot = (cur[0] - prev[0]) * ux + (cur[1] - prev[1]) * uy;
        if perp < tol_m && dot > 0.0 && dot < len * len {
            continue;
        }
        out.push(cur);
    }
    if out.len() >= 3 {
        out
    } else {
        work
    }
}

/// Exact `i64` polygon union of `subjects` (FillRule::NonZero), then optional subtraction of `clips`.
///
/// Handles overlapping traces/pads, KiCad keyhole `filled_polygon` rings (decomposed into clean
/// `outer` + `holes`), keepout subtraction, and automatic non-same-net via antipads.
pub fn boolean_clean_polygons_core(
    subjects: &[Vec<[f64; 2]>],
    clips: &[Vec<[f64; 2]>],
    grid_m: f64,
    min_area_m2: f64,
    simplify_tol_m: f64,
) -> Result<Vec<CleanPolyShape>, String> {
    if !grid_m.is_finite() || grid_m <= 0.0 {
        return Err(format!("grid_m must be finite and positive, got {grid_m}"));
    }
    let inv_grid = 1.0 / grid_m;
    let min_area_i128: u128 = if min_area_m2 > 0.0 {
        ((min_area_m2 * inv_grid * inv_grid).ceil().max(1.0)) as u128
    } else {
        1
    };

    let options = IntOverlayOptions::<u128> {
        preserve_input_collinear: false,
        output_direction: ContourDirection::CounterClockwise,
        preserve_output_collinear: false,
        min_output_area: min_area_i128,
        ogc: true,
    };

    // Step 1: Union all subject contours with NonZero fill rule (ensures CCW orientation for each
    // raw ring so arbitrarily oriented KiCad/GDS polygons never cancel each other!).
    let mut subj_contours: Vec<Vec<IntPoint<i64>>> = Vec::with_capacity(subjects.len());
    for ring in subjects {
        let mut c = contour_to_i64(ring, inv_grid);
        if c.len() < 3 {
            continue;
        }
        let area2 = signed_area_2x_i64(&c);
        if area2 == 0 {
            continue;
        }
        // Normalize raw input rings to CCW positive winding before NonZero union
        if area2 < 0 {
            c.reverse();
        }
        subj_contours.push(c);
    }
    if subj_contours.is_empty() {
        return Ok(Vec::new());
    }

    let cap_s: usize = subj_contours.iter().map(|c| c.len()).sum();
    let mut ov_union = Overlay::<i64>::new_custom(cap_s, options, Solver::AUTO);
    for c in &subj_contours {
        ov_union.add_contour(c, ShapeType::Subject);
    }
    let union_shapes = ov_union.overlay(OverlayRule::Union, FillRule::NonZero);
    if union_shapes.is_empty() {
        return Ok(Vec::new());
    }

    // Step 2: Optional Difference against clip contours (keepouts + non-same-net via antipads)
    let mut clip_contours: Vec<Vec<IntPoint<i64>>> = Vec::with_capacity(clips.len());
    for ring in clips {
        let mut c = contour_to_i64(ring, inv_grid);
        if c.len() < 3 {
            continue;
        }
        let area2 = signed_area_2x_i64(&c);
        if area2 == 0 {
            continue;
        }
        if area2 < 0 {
            c.reverse();
        }
        clip_contours.push(c);
    }

    let final_shapes = if clip_contours.is_empty() {
        union_shapes
    } else {
        let cap_u: usize = union_shapes
            .iter()
            .flat_map(|s| s.iter())
            .map(|c| c.len())
            .sum();
        let cap_c: usize = clip_contours.iter().map(|c| c.len()).sum();
        let mut ov_diff = Overlay::<i64>::new_custom(cap_u + cap_c, options, Solver::AUTO);
        for shape in &union_shapes {
            for contour in shape {
                ov_diff.add_contour(contour, ShapeType::Subject);
            }
        }
        for c in &clip_contours {
            ov_diff.add_contour(c, ShapeType::Clip);
        }
        ov_diff.overlay(OverlayRule::Difference, FillRule::NonZero)
    };

    // Convert back to f64 meters, optionally simplifying micro-edges
    let mut out = Vec::with_capacity(final_shapes.len());
    for shape in final_shapes {
        if shape.is_empty() {
            continue;
        }
        let mut outer_f: Vec<[f64; 2]> = shape[0]
            .iter()
            .map(|&p| from_i64_pt(p, grid_m))
            .collect();
        if simplify_tol_m > 0.0 {
            outer_f = simplify_closed_ring(&outer_f, simplify_tol_m);
        }
        if outer_f.len() < 3 {
            continue;
        }
        let mut holes_f: Vec<Vec<[f64; 2]>> = Vec::with_capacity(shape.len().saturating_sub(1));
        for h in shape.iter().skip(1) {
            let mut hf: Vec<[f64; 2]> = h.iter().map(|&p| from_i64_pt(p, grid_m)).collect();
            if simplify_tol_m > 0.0 {
                hf = simplify_closed_ring(&hf, simplify_tol_m);
            }
            if hf.len() >= 3 {
                holes_f.push(hf);
            }
        }
        out.push(CleanPolyShape {
            outer: outer_f,
            holes: holes_f,
        });
    }
    Ok(out)
}

/// Build a round-cap capsule polygon for a single segment `(a, b)` of width `width_m`.
fn build_capsule_ring(a: [f64; 2], b: [f64; 2], radius: f64, n_half_cap: usize) -> Vec<[f64; 2]> {
    let n_arc = n_half_cap.max(4);
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= 1e-15 {
        // Degenerate zero-length segment -> circular disc at `a`
        let n_circ = 2 * n_arc;
        return (0..n_circ)
            .map(|k| {
                let th = 2.0 * PI * (k as f64) / (n_circ as f64);
                [a[0] + radius * th.cos(), a[1] + radius * th.sin()]
            })
            .collect();
    }
    let ang = dy.atan2(dx);
    let mut ring = Vec::with_capacity(2 * (n_arc + 1));
    // Semicircle around `b` from `ang - pi/2` to `ang + pi/2`
    for k in 0..=n_arc {
        let th = (ang - 0.5 * PI) + PI * (k as f64) / (n_arc as f64);
        ring.push([b[0] + radius * th.cos(), b[1] + radius * th.sin()]);
    }
    // Semicircle around `a` from `ang + pi/2` to `ang + 3*pi/2`
    for k in 0..=n_arc {
        let th = (ang + 0.5 * PI) + PI * (k as f64) / (n_arc as f64);
        ring.push([a[0] + radius * th.cos(), a[1] + radius * th.sin()]);
    }
    ring
}

/// Expand a 2D polyline (segments or discretized circular arc) with exact round caps & joins via
/// `i_overlay` `i64` union — completely eliminates V-notches at arc-segment joints and miter spikes!
pub fn expand_round_cap_path_core(
    points: &[[f64; 2]],
    width_m: f64,
    n_cap_segs: usize,
    grid_m: f64,
) -> Result<Vec<CleanPolyShape>, String> {
    if points.is_empty() || !width_m.is_finite() || width_m <= 0.0 {
        return Ok(Vec::new());
    }
    let radius = 0.5 * width_m;
    let n_half = n_cap_segs.max(4);
    let mut capsules: Vec<Vec<[f64; 2]>> = Vec::with_capacity(points.len().max(1));
    if points.len() == 1 {
        capsules.push(build_capsule_ring(points[0], points[0], radius, n_half));
    } else {
        for w in points.windows(2) {
            capsules.push(build_capsule_ring(w[0], w[1], radius, n_half));
        }
    }
    boolean_clean_polygons_core(&capsules, &[], grid_m, 0.0, 0.0)
}

/// 2D orientation sign using exact `i128` arithmetic (zero overflow on `i64` grid).
#[inline]
fn orient2d_i128(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i128 {
    let abx = (b[0] as i128) - (a[0] as i128);
    let aby = (b[1] as i128) - (a[1] as i128);
    let acx = (c[0] as i128) - (a[0] as i128);
    let acy = (c[1] as i128) - (a[1] as i128);
    abx * acy - aby * acx
}

#[inline]
fn on_segment_bbox(p: [i64; 2], a: [i64; 2], b: [i64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Output of `planarize_pslg_2d_core`: `(vertices, segments, n_merges, n_splits)`.
pub type PlanarizePslgOut = (Vec<[f64; 2]>, Vec<[i64; 2]>, usize, usize);

/// True 2D `i64` grid planarization & snap-rounding (replaces 1D X/Y `snap_axis` clustering!).
///
/// Preserves 45-degree miters & circular arcs (zero coordinate staircasing), splits all
/// segment-segment crossings and hot-pixel vertex-on-segment touches using spatial hashing +
/// exact `i128` intersection predicates, and returns a strictly non-crossing planar straight-line
/// graph `(points, segments, n_merges, n_splits)` that never triggers `spade` CDT panics.
pub fn planarize_pslg_2d_core(
    points: &[[f64; 2]],
    segments: &[[i64; 2]],
    eps_snap_m: f64,
    pin_bounds: Option<[f64; 4]>, // [x_min, x_max, y_min, y_max]
) -> Result<PlanarizePslgOut, String> {
    if points.is_empty() {
        return Ok((Vec::new(), Vec::new(), 0, 0));
    }
    let eps = eps_snap_m.max(DEFAULT_GRID_M);
    // Quantize onto a 2D integer grid of spacing `grid = 0.5 * eps` (preserving 45-deg & arcs!)
    let grid = (0.5 * eps).max(DEFAULT_GRID_M);
    let inv_grid = 1.0 / grid;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in points {
        if !x.is_finite() || !y.is_finite() {
            return Err("Non-finite coordinate in PSLG planarization".into());
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    if let Some([bx0, bx1, by0, by1]) = pin_bounds {
        min_x = bx0;
        max_x = bx1;
        min_y = by0;
        max_y = by1;
    }

    // 1. 2D spatial-hash vertex snapping (radius `eps`), pinning exact domain walls when provided
    let cell_sz = eps;
    let inv_cell = 1.0 / cell_sz;
    let mut grid_buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(points.len());
    let mut canon_f: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    let mut canon_i: Vec<[i64; 2]> = Vec::with_capacity(points.len());
    let mut remap: Vec<usize> = vec![0; points.len()];
    let mut n_merges = 0usize;
    let eps2 = eps * eps;

    for (idx, &p_raw) in points.iter().enumerate() {
        let mut px = p_raw[0];
        let mut py = p_raw[1];
        if let Some([bx0, bx1, by0, by1]) = pin_bounds {
            if (px - bx0).abs() <= eps {
                px = bx0;
            } else if (px - bx1).abs() <= eps {
                px = bx1;
            }
            if (py - by0).abs() <= eps {
                py = by0;
            } else if (py - by1).abs() <= eps {
                py = by1;
            }
        }
        let cx = (px * inv_cell).floor() as i64;
        let cy = (py * inv_cell).floor() as i64;
        let mut found: Option<usize> = None;
        let mut best_d2 = eps2;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid_buckets.get(&(cx + dx, cy + dy)) {
                    for &vid in bucket {
                        let q = canon_f[vid];
                        let d2 = (px - q[0]) * (px - q[0]) + (py - q[1]) * (py - q[1]);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            found = Some(vid);
                        }
                    }
                }
            }
        }
        if let Some(vid) = found {
            remap[idx] = vid;
            n_merges += 1;
        } else {
            let vid = canon_f.len();
            let ix = ((px - min_x) * inv_grid).round() as i64;
            let iy = ((py - min_y) * inv_grid).round() as i64;
            // Preserve exact input f64 coordinates for unmerged vertices (zero discretization drift)
            canon_f.push([px, py]);
            canon_i.push([ix, iy]);
            grid_buckets.entry((cx, cy)).or_default().push(vid);
            remap[idx] = vid;
        }
    }

    // Deduplicate integer-grid vertex keys (two distinct floats might round to same i64 point)
    let mut ip_map: HashMap<[i64; 2], usize> = HashMap::with_capacity(canon_i.len());
    let mut ip_remap: Vec<usize> = vec![0; canon_i.len()];
    let mut pts_i: Vec<[i64; 2]> = Vec::with_capacity(canon_i.len());
    let mut pts_f: Vec<[f64; 2]> = Vec::with_capacity(canon_f.len());
    for i in 0..canon_i.len() {
        if let Some(&existing) = ip_map.get(&canon_i[i]) {
            ip_remap[i] = existing;
            n_merges += 1;
        } else {
            let nid = pts_i.len();
            ip_map.insert(canon_i[i], nid);
            pts_i.push(canon_i[i]);
            pts_f.push(canon_f[i]);
            ip_remap[i] = nid;
        }
    }
    for r in &mut remap {
        *r = ip_remap[*r];
    }

    // 2. Collect unique non-degenerate segments
    let mut seg_set: HashSet<(usize, usize)> = HashSet::with_capacity(segments.len());
    let mut work_segs: Vec<(usize, usize)> = Vec::with_capacity(segments.len());
    for &[a0, b0] in segments {
        if a0 < 0 || b0 < 0 || (a0 as usize) >= points.len() || (b0 as usize) >= points.len() {
            continue;
        }
        let a = remap[a0 as usize];
        let b = remap[b0 as usize];
        if a == b {
            continue;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if seg_set.insert(key) {
            work_segs.push(key);
        }
    }
    if work_segs.is_empty() {
        return Ok((pts_f, Vec::new(), n_merges, 0));
    }

    // 3. Spatial-grid accelerated iterative intersection & hot-pixel splitting (up to 3 passes)
    let span_x = (max_x - min_x).max(eps * 4.0);
    let span_y = (max_y - min_y).max(eps * 4.0);
    let n_bins_1d = ((work_segs.len() as f64).sqrt().clamp(8.0, 128.0)) as i64;
    let bin_x = (span_x / (n_bins_1d as f64)).max(4.0 * eps);
    let bin_y = (span_y / (n_bins_1d as f64)).max(4.0 * eps);
    let mut total_splits = 0usize;

    for _pass in 0..3 {
        let n_seg = work_segs.len();
        // Bin segments and vertices into uniform 2D spatial cells
        let mut seg_bins: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut vert_bins: HashMap<(i64, i64), Vec<usize>> = HashMap::new();

        for (vi, &[vx, vy]) in pts_f.iter().enumerate() {
            let bx = ((vx - min_x) / bin_x).floor() as i64;
            let by = ((vy - min_y) / bin_y).floor() as i64;
            vert_bins.entry((bx, by)).or_default().push(vi);
        }

        let mut seg_bboxes: Vec<[f64; 4]> = Vec::with_capacity(n_seg);
        for (si, &(u, v)) in work_segs.iter().enumerate() {
            let pu = pts_f[u];
            let pv = pts_f[v];
            let x0 = pu[0].min(pv[0]) - eps;
            let x1 = pu[0].max(pv[0]) + eps;
            let y0 = pu[1].min(pv[1]) - eps;
            let y1 = pu[1].max(pv[1]) + eps;
            seg_bboxes.push([x0, x1, y0, y1]);
            let bx0 = ((x0 - min_x) / bin_x).floor() as i64;
            let bx1 = ((x1 - min_x) / bin_x).floor() as i64;
            let by0 = ((y0 - min_y) / bin_y).floor() as i64;
            let by1 = ((y1 - min_y) / bin_y).floor() as i64;
            // Guard against ultra-long segments flooding too many bins
            let n_bx = (bx1 - bx0 + 1).min(n_bins_1d + 2);
            let n_by = (by1 - by0 + 1).min(n_bins_1d + 2);
            for bx in bx0..(bx0 + n_bx) {
                for by in by0..(by0 + n_by) {
                    seg_bins.entry((bx, by)).or_default().push(si);
                }
            }
        }

        let mut split_params: Vec<Vec<(f64, usize)>> = vec![Vec::new(); n_seg];

        // 3a. Vertex-on-segment hot-pixel splits (within `eps`)
        for (si, &(u, v)) in work_segs.iter().enumerate() {
            let [x0, x1, y0, y1] = seg_bboxes[si];
            let pu = pts_f[u];
            let pv = pts_f[v];
            let dx = pv[0] - pu[0];
            let dy = pv[1] - pu[1];
            let len2 = dx * dx + dy * dy;
            if len2 <= 1e-24 {
                continue;
            }
            let bx0 = ((x0 - min_x) / bin_x).floor() as i64;
            let bx1 = ((x1 - min_x) / bin_x).floor() as i64;
            let by0 = ((y0 - min_y) / bin_y).floor() as i64;
            let by1 = ((y1 - min_y) / bin_y).floor() as i64;
            for bx in bx0..=bx1 {
                for by in by0..=by1 {
                    if let Some(vs) = vert_bins.get(&(bx, by)) {
                        for &vid in vs {
                            if vid == u || vid == v {
                                continue;
                            }
                            let p = pts_f[vid];
                            if p[0] < x0 || p[0] > x1 || p[1] < y0 || p[1] > y1 {
                                continue;
                            }
                            let t = ((p[0] - pu[0]) * dx + (p[1] - pu[1]) * dy) / len2;
                            if t <= 1e-6 || t >= 1.0 - 1e-6 {
                                continue;
                            }
                            let qx = pu[0] + t * dx;
                            let qy = pu[1] + t * dy;
                            let d2 = (p[0] - qx) * (p[0] - qx) + (p[1] - qy) * (p[1] - qy);
                            if d2 <= eps2 {
                                split_params[si].push((t, vid));
                            }
                        }
                    }
                }
            }
        }

        // 3b. Exact i128 segment-segment crossing splits
        let mut tested_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        let mut sorted_seg_bins: Vec<_> = seg_bins.iter().collect();
        sorted_seg_bins.sort_by_key(|(&k, _)| k);
        for (_, bucket) in sorted_seg_bins {
            if bucket.len() < 2 {
                continue;
            }
            for a_idx in 0..bucket.len() {
                let s1 = bucket[a_idx];
                let (u1, v1) = work_segs[s1];
                let bb1 = seg_bboxes[s1];
                for &s2 in bucket.iter().skip(a_idx + 1) {
                    let pair = if s1 < s2 { (s1, s2) } else { (s2, s1) };
                    if !tested_pairs.insert(pair) {
                        continue;
                    }
                    let (u2, v2) = work_segs[s2];
                    if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                        continue;
                    }
                    let bb2 = seg_bboxes[s2];
                    if bb1[1] < bb2[0] || bb2[1] < bb1[0] || bb1[3] < bb2[2] || bb2[3] < bb1[2] {
                        continue;
                    }
                    let a = pts_i[u1];
                    let b = pts_i[v1];
                    let c = pts_i[u2];
                    let d = pts_i[v2];
                    let o1 = orient2d_i128(a, b, c);
                    let o2 = orient2d_i128(a, b, d);
                    let o3 = orient2d_i128(c, d, a);
                    let o4 = orient2d_i128(c, d, b);

                    let proper = ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0))
                        && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0));
                    if proper {
                        // Compute exact intersection point rounded to the i64 grid
                        let abx = (b[0] - a[0]) as f64;
                        let aby = (b[1] - a[1]) as f64;
                        let cdx = (d[0] - c[0]) as f64;
                        let cdy = (d[1] - c[1]) as f64;
                        let denom = abx * cdy - aby * cdx;
                        if denom.abs() <= 1e-18 {
                            continue;
                        }
                        let acx = (c[0] - a[0]) as f64;
                        let acy = (c[1] - a[1]) as f64;
                        let t1 = ((acx * cdy - acy * cdx) / denom).clamp(0.0, 1.0);
                        let t2 = ((acx * aby - acy * abx) / denom).clamp(0.0, 1.0);
                        let ix = (a[0] as f64 + t1 * abx).round() as i64;
                        let iy = (a[1] as f64 + t1 * aby).round() as i64;
                        let vid = if let Some(&ex) = ip_map.get(&[ix, iy]) {
                            ex
                        } else {
                            let nid = pts_i.len();
                            ip_map.insert([ix, iy], nid);
                            pts_i.push([ix, iy]);
                            pts_f.push([min_x + (ix as f64) * grid, min_y + (iy as f64) * grid]);
                            nid
                        };
                        if vid != u1 && vid != v1 {
                            split_params[s1].push((t1, vid));
                        }
                        if vid != u2 && vid != v2 {
                            split_params[s2].push((t2, vid));
                        }
                    } else {
                        // Collinear / endpoint touch
                        if o1 == 0 && on_segment_bbox(c, a, b) && u2 != u1 && u2 != v1 {
                            let d2 = ((b[0] - a[0]) as f64).powi(2) + ((b[1] - a[1]) as f64).powi(2);
                            if d2 > 0.0 {
                                let t = (((c[0] - a[0]) as f64) * ((b[0] - a[0]) as f64)
                                    + ((c[1] - a[1]) as f64) * ((b[1] - a[1]) as f64))
                                    / d2;
                                split_params[s1].push((t, u2));
                            }
                        }
                        if o2 == 0 && on_segment_bbox(d, a, b) && v2 != u1 && v2 != v1 {
                            let d2 = ((b[0] - a[0]) as f64).powi(2) + ((b[1] - a[1]) as f64).powi(2);
                            if d2 > 0.0 {
                                let t = (((d[0] - a[0]) as f64) * ((b[0] - a[0]) as f64)
                                    + ((d[1] - a[1]) as f64) * ((b[1] - a[1]) as f64))
                                    / d2;
                                split_params[s1].push((t, v2));
                            }
                        }
                        if o3 == 0 && on_segment_bbox(a, c, d) && u1 != u2 && u1 != v2 {
                            let d2 = ((d[0] - c[0]) as f64).powi(2) + ((d[1] - c[1]) as f64).powi(2);
                            if d2 > 0.0 {
                                let t = (((a[0] - c[0]) as f64) * ((d[0] - c[0]) as f64)
                                    + ((a[1] - c[1]) as f64) * ((d[1] - c[1]) as f64))
                                    / d2;
                                split_params[s2].push((t, u1));
                            }
                        }
                        if o4 == 0 && on_segment_bbox(b, c, d) && v1 != u2 && v1 != v2 {
                            let d2 = ((d[0] - c[0]) as f64).powi(2) + ((d[1] - c[1]) as f64).powi(2);
                            if d2 > 0.0 {
                                let t = (((b[0] - c[0]) as f64) * ((d[0] - c[0]) as f64)
                                    + ((b[1] - c[1]) as f64) * ((d[1] - c[1]) as f64))
                                    / d2;
                                split_params[s2].push((t, v1));
                            }
                        }
                    }
                }
            }
        }

        let mut pass_splits = 0usize;
        let mut next_set: HashSet<(usize, usize)> = HashSet::with_capacity(n_seg * 2);
        let mut next_segs: Vec<(usize, usize)> = Vec::with_capacity(n_seg * 2);
        for (si, &(u, v)) in work_segs.iter().enumerate() {
            if split_params[si].is_empty() {
                let key = if u < v { (u, v) } else { (v, u) };
                if next_set.insert(key) {
                    next_segs.push(key);
                }
            } else {
                let mut chain = Vec::with_capacity(split_params[si].len() + 2);
                chain.push((0.0_f64, u));
                chain.extend_from_slice(&split_params[si]);
                chain.push((1.0_f64, v));
                chain.sort_by(|x, y| x.0.total_cmp(&y.0));
                let mut prev = u;
                for &(_, nxt) in chain.iter().skip(1) {
                    if nxt == prev {
                        continue;
                    }
                    let key = if prev < nxt { (prev, nxt) } else { (nxt, prev) };
                    if next_set.insert(key) {
                        next_segs.push(key);
                    }
                    prev = nxt;
                }
                pass_splits += 1;
            }
        }
        work_segs = next_segs;
        total_splits += pass_splits;
        if pass_splits == 0 {
            break;
        }
    }

    let out_segs: Vec<[i64; 2]> = work_segs
        .into_iter()
        .map(|(a, b)| [a as i64, b as i64])
        .collect();
    Ok((pts_f, out_segs, n_merges, total_splits))
}

fn shapes_to_py<'py>(py: Python<'py>, shapes: Vec<CleanPolyShape>) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for sh in shapes {
        let d = PyDict::new(py);
        let n_o = sh.outer.len();
        let o_flat: Vec<f64> = sh.outer.into_iter().flatten().collect();
        d.set_item("outer", PyArray1::from_vec(py, o_flat).reshape([n_o, 2])?)?;
        let holes_py = PyList::empty(py);
        for h in sh.holes {
            let n_h = h.len();
            let h_flat: Vec<f64> = h.into_iter().flatten().collect();
            holes_py.append(PyArray1::from_vec(py, h_flat).reshape([n_h, 2])?)?;
        }
        d.set_item("holes", holes_py)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Clean-room `i_overlay` `i64` integer exact polygon Union + Difference (keepouts/antipads).
#[pyfunction]
#[pyo3(signature = (subject_polys, clip_polys = None, grid_m = 1.0e-9, min_area_m2 = 1.0e-14, simplify_tol_m = 0.0))]
pub fn clean_layout_polygons_rs<'py>(
    py: Python<'py>,
    subject_polys: Vec<Vec<[f64; 2]>>,
    clip_polys: Option<Vec<Vec<[f64; 2]>>>,
    grid_m: f64,
    min_area_m2: f64,
    simplify_tol_m: f64,
) -> PyResult<Bound<'py, PyList>> {
    let clips = clip_polys.unwrap_or_default();
    let shapes = py
        .allow_threads(|| {
            boolean_clean_polygons_core(&subject_polys, &clips, grid_m, min_area_m2, simplify_tol_m)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    shapes_to_py(py, shapes)
}

/// Expand a 2D trace/arc polyline with exact round caps & joins via `i_overlay` `i64` union.
#[pyfunction]
#[pyo3(signature = (points, width_m, n_cap_segs = 6, grid_m = 1.0e-9))]
pub fn expand_round_cap_path_rs<'py>(
    py: Python<'py>,
    points: Vec<[f64; 2]>,
    width_m: f64,
    n_cap_segs: usize,
    grid_m: f64,
) -> PyResult<Bound<'py, PyList>> {
    let shapes = py
        .allow_threads(|| expand_round_cap_path_core(&points, width_m, n_cap_segs, grid_m))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    shapes_to_py(py, shapes)
}

// ---------------------------------------------------------------------------
// v2.3.0 (`C-230HELM-CAM-EQUIV`): Exact `i_overlay` XOR + Point-to-Segment Hausdorff + DC LVS
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct XorIslandInfo {
    pub area_m2: f64,
    pub centroid_m: [f64; 2],
    pub bbox_m: [f64; 4],
}

#[derive(Debug, Clone)]
pub struct XorHausdorffResult {
    pub ref_area_m2: f64,
    pub cand_area_m2: f64,
    pub xor_area_m2: f64,
    pub xor_ratio: f64,
    pub hausdorff_um: f64,
    pub directed_ref_to_cand_um: f64,
    pub directed_cand_to_ref_um: f64,
    pub worst_point_m: [f64; 2],
    pub n_xor_islands: usize,
    pub empty_layer_mismatch: bool,
    pub top_islands: Vec<XorIslandInfo>,
}

fn ring_signed_area_and_moment(ring: &[[f64; 2]]) -> (f64, f64, f64) {
    let n = ring.len();
    if n < 3 {
        return (0.0, 0.0, 0.0);
    }
    let mut a2 = 0.0_f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for i in 0..n {
        let p = ring[i];
        let q = ring[(i + 1) % n];
        let cr = p[0] * q[1] - q[0] * p[1];
        a2 += cr;
        mx += (p[0] + q[0]) * cr;
        my += (p[1] + q[1]) * cr;
    }
    (0.5 * a2, mx / 6.0, my / 6.0)
}

fn shape_area_centroid_bbox(sh: &CleanPolyShape) -> (f64, [f64; 2], [f64; 4]) {
    let (ao, mxo, myo) = ring_signed_area_and_moment(&sh.outer);
    let sign_o = if ao >= 0.0 { 1.0 } else { -1.0 };
    let mut net_a = ao.abs();
    let mut net_mx = sign_o * mxo;
    let mut net_my = sign_o * myo;
    for h in &sh.holes {
        let (ah, mxh, myh) = ring_signed_area_and_moment(h);
        let sign_h = if ah >= 0.0 { 1.0 } else { -1.0 };
        net_a -= ah.abs();
        net_mx -= sign_h * mxh;
        net_my -= sign_h * myh;
    }
    net_a = net_a.max(0.0);
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for &p in &sh.outer {
        x0 = x0.min(p[0]);
        x1 = x1.max(p[0]);
        y0 = y0.min(p[1]);
        y1 = y1.max(p[1]);
        sx += p[0];
        sy += p[1];
    }
    let centroid = if net_a > 1.0e-24 {
        [net_mx / net_a, net_my / net_a]
    } else if !sh.outer.is_empty() {
        let inv = 1.0 / (sh.outer.len() as f64);
        [sx * inv, sy * inv]
    } else {
        [0.0, 0.0]
    };
    (net_a, centroid, [x0, x1, y0, y1])
}

#[inline]
fn pt_to_seg_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1.0e-30 {
        let ux = p[0] - a[0];
        let uy = p[1] - a[1];
        return ux * ux + uy * uy;
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let qx = a[0] + t * dx;
    let qy = a[1] + t * dy;
    let ex = p[0] - qx;
    let ey = p[1] - qy;
    ex * ex + ey * ey
}

fn collect_shape_segments(shapes: &[CleanPolyShape]) -> Vec<([f64; 2], [f64; 2])> {
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut push_ring = |ring: &[[f64; 2]]| {
        let n = ring.len();
        if n >= 2 {
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                if (a[0] - b[0]).hypot(a[1] - b[1]) > 1.0e-15 {
                    segs.push((a, b));
                }
            }
        }
    };
    for sh in shapes {
        push_ring(&sh.outer);
        for h in &sh.holes {
            push_ring(h);
        }
    }
    segs
}

fn directed_hausdorff_m(
    src_segs: &[([f64; 2], [f64; 2])],
    dst_segs: &[([f64; 2], [f64; 2])],
    max_edge_sample_m: f64,
) -> (f64, [f64; 2]) {
    if src_segs.is_empty() || dst_segs.is_empty() {
        return (0.0, [0.0, 0.0]);
    }
    let step = max_edge_sample_m.max(1.0e-6);

    // Uniform spatial grid index over dst_segs with exact expanding-ring distance termination
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(a, b) in dst_segs {
        min_x = min_x.min(a[0]).min(b[0]);
        max_x = max_x.max(a[0]).max(b[0]);
        min_y = min_y.min(a[1]).min(b[1]);
        max_y = max_y.max(a[1]).max(b[1]);
    }
    let n_grid = ((dst_segs.len() as f64).sqrt().clamp(4.0, 64.0)) as i64;
    let span_x = (max_x - min_x).max(1.0e-6);
    let span_y = (max_y - min_y).max(1.0e-6);
    let cell = (span_x.max(span_y) / (n_grid as f64)).max(1.0e-6);
    let inv_cell = 1.0 / cell;
    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let max_cx = ((max_x - min_x) * inv_cell).floor() as i64;
    let max_cy = ((max_y - min_y) * inv_cell).floor() as i64;
    for (si, &(a, b)) in dst_segs.iter().enumerate() {
        let x0 = ((a[0].min(b[0]) - min_x) * inv_cell).floor() as i64;
        let x1 = ((a[0].max(b[0]) - min_x) * inv_cell).floor() as i64;
        let y0 = ((a[1].min(b[1]) - min_y) * inv_cell).floor() as i64;
        let y1 = ((a[1].max(b[1]) - min_y) * inv_cell).floor() as i64;
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                buckets.entry((cx, cy)).or_default().push(si);
            }
        }
    }

    let nearest_dist2 = |p: [f64; 2]| -> f64 {
        if dst_segs.len() <= 48 {
            let mut best = f64::INFINITY;
            for &(a, b) in dst_segs {
                let d2 = pt_to_seg_dist2(p, a, b);
                if d2 < best {
                    best = d2;
                }
            }
            return best;
        }
        let qx = ((p[0] - min_x) * inv_cell).floor() as i64;
        let qy = ((p[1] - min_y) * inv_cell).floor() as i64;
        let cx0 = qx.clamp(0, max_cx);
        let cy0 = qy.clamp(0, max_cy);
        let mut best = f64::INFINITY;
        let max_r = (max_cx.max(max_cy) + 2).max(2);
        for r in 0..=max_r {
            if r >= 2 && best.is_finite() {
                // Lower bound on Euclidean distance from p to any cell at Chebyshev ring r from (cx0, cy0)
                let min_ring_d = ((r - 1) as f64) * cell;
                if p[0] >= min_x
                    && p[0] <= max_x
                    && p[1] >= min_y
                    && p[1] <= max_y
                    && min_ring_d * min_ring_d > best
                {
                    break;
                }
            }
            let x_lo = (cx0 - r).max(0);
            let x_hi = (cx0 + r).min(max_cx);
            let y_lo = (cy0 - r).max(0);
            let y_hi = (cy0 + r).min(max_cy);
            for cx in x_lo..=x_hi {
                for cy in y_lo..=y_hi {
                    if r > 0 && (cx - cx0).abs() < r && (cy - cy0).abs() < r {
                        continue;
                    }
                    if let Some(list) = buckets.get(&(cx, cy)) {
                        for &si in list {
                            let (a, b) = dst_segs[si];
                            let d2 = pt_to_seg_dist2(p, a, b);
                            if d2 < best {
                                best = d2;
                            }
                        }
                    }
                }
            }
        }
        if !best.is_finite() {
            for &(a, b) in dst_segs {
                let d2 = pt_to_seg_dist2(p, a, b);
                if d2 < best {
                    best = d2;
                }
            }
        }
        best
    };

    let mut worst_d2 = 0.0_f64;
    let mut worst_pt = src_segs[0].0;
    for &(a, b) in src_segs {
        let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let n_sub = ((seg_len / step).ceil() as usize).clamp(1, 128);
        for k in 0..n_sub {
            let t = (k as f64) / (n_sub as f64);
            let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            let d2 = nearest_dist2(p);
            if d2 > worst_d2 {
                worst_d2 = d2;
                worst_pt = p;
            }
        }
    }
    (worst_d2.sqrt(), worst_pt)
}

/// Exact `i_overlay` `OverlayRule::Xor` area + top-K mismatch islands + boundary Hausdorff `d_H`.
pub fn polygon_xor_and_hausdorff_core(
    ref_polys: &[Vec<[f64; 2]>],
    cand_polys: &[Vec<[f64; 2]>],
    ref_holes: &[Vec<[f64; 2]>],
    cand_holes: &[Vec<[f64; 2]>],
    grid_m: f64,
    top_k: usize,
    max_edge_sample_m: f64,
) -> Result<XorHausdorffResult, String> {
    if !grid_m.is_finite() || grid_m <= 0.0 {
        return Err(format!("grid_m must be finite and positive, got {grid_m}"));
    }
    let clean_ref = boolean_clean_polygons_core(ref_polys, ref_holes, grid_m, 0.0, 0.0)?;
    let clean_cand = boolean_clean_polygons_core(cand_polys, cand_holes, grid_m, 0.0, 0.0)?;

    let ref_area: f64 = clean_ref.iter().map(|s| shape_area_centroid_bbox(s).0).sum();
    let cand_area: f64 = clean_cand.iter().map(|s| shape_area_centroid_bbox(s).0).sum();

    if clean_ref.is_empty() && clean_cand.is_empty() {
        return Ok(XorHausdorffResult {
            ref_area_m2: 0.0,
            cand_area_m2: 0.0,
            xor_area_m2: 0.0,
            xor_ratio: 0.0,
            hausdorff_um: 0.0,
            directed_ref_to_cand_um: 0.0,
            directed_cand_to_ref_um: 0.0,
            worst_point_m: [0.0, 0.0],
            n_xor_islands: 0,
            empty_layer_mismatch: false,
            top_islands: Vec::new(),
        });
    }

    if clean_ref.is_empty() != clean_cand.is_empty() {
        let non_empty = if clean_ref.is_empty() {
            &clean_cand
        } else {
            &clean_ref
        };
        let mut islands: Vec<XorIslandInfo> = non_empty
            .iter()
            .map(|s| {
                let (a, c, bb) = shape_area_centroid_bbox(s);
                XorIslandInfo {
                    area_m2: a,
                    centroid_m: c,
                    bbox_m: bb,
                }
            })
            .collect();
        islands.sort_by(|a, b| b.area_m2.total_cmp(&a.area_m2));
        let n_isl = islands.len();
        let worst_pt = islands.first().map(|i| i.centroid_m).unwrap_or([0.0, 0.0]);
        islands.truncate(top_k.max(1));
        let nz_area = ref_area.max(cand_area);
        return Ok(XorHausdorffResult {
            ref_area_m2: ref_area,
            cand_area_m2: cand_area,
            xor_area_m2: nz_area,
            xor_ratio: 1.0,
            hausdorff_um: 1.0e9,
            directed_ref_to_cand_um: if clean_cand.is_empty() { 1.0e9 } else { 0.0 },
            directed_cand_to_ref_um: if clean_ref.is_empty() { 1.0e9 } else { 0.0 },
            worst_point_m: worst_pt,
            n_xor_islands: n_isl,
            empty_layer_mismatch: true,
            top_islands: islands,
        });
    }

    let inv_grid = 1.0 / grid_m;
    let options = IntOverlayOptions::<u128> {
        preserve_input_collinear: false,
        output_direction: ContourDirection::CounterClockwise,
        preserve_output_collinear: false,
        min_output_area: 1,
        ogc: true,
    };
    let cap: usize = clean_ref
        .iter()
        .chain(clean_cand.iter())
        .map(|s| s.outer.len() + s.holes.iter().map(|h| h.len()).sum::<usize>())
        .sum();
    let mut ov_xor = Overlay::<i64>::new_custom(cap, options, Solver::AUTO);
    let add_shapes = |ov: &mut Overlay<i64>, shapes: &[CleanPolyShape], kind: ShapeType| {
        for sh in shapes {
            let mut oc = contour_to_i64(&sh.outer, inv_grid);
            if oc.len() >= 3 {
                let a2 = signed_area_2x_i64(&oc);
                if a2 < 0 {
                    oc.reverse();
                }
                if a2 != 0 {
                    ov.add_contour(&oc, kind);
                }
            }
            for h in &sh.holes {
                let mut hc = contour_to_i64(h, inv_grid);
                if hc.len() >= 3 {
                    let a2 = signed_area_2x_i64(&hc);
                    if a2 > 0 {
                        hc.reverse();
                    }
                    if a2 != 0 {
                        ov.add_contour(&hc, kind);
                    }
                }
            }
        }
    };
    add_shapes(&mut ov_xor, &clean_ref, ShapeType::Subject);
    add_shapes(&mut ov_xor, &clean_cand, ShapeType::Clip);
    let xor_raw = ov_xor.overlay(OverlayRule::Xor, FillRule::NonZero);

    let mut islands: Vec<XorIslandInfo> = Vec::with_capacity(xor_raw.len());
    let mut xor_area_m2 = 0.0_f64;
    for shape in xor_raw {
        if shape.is_empty() {
            continue;
        }
        let outer_f: Vec<[f64; 2]> = shape[0].iter().map(|&p| from_i64_pt(p, grid_m)).collect();
        if outer_f.len() < 3 {
            continue;
        }
        let holes_f: Vec<Vec<[f64; 2]>> = shape
            .iter()
            .skip(1)
            .map(|h| h.iter().map(|&p| from_i64_pt(p, grid_m)).collect::<Vec<_>>())
            .filter(|h| h.len() >= 3)
            .collect();
        let cs = CleanPolyShape {
            outer: outer_f,
            holes: holes_f,
        };
        let (a, cen, bb) = shape_area_centroid_bbox(&cs);
        if a > 0.0 {
            xor_area_m2 += a;
            islands.push(XorIslandInfo {
                area_m2: a,
                centroid_m: cen,
                bbox_m: bb,
            });
        }
    }
    islands.sort_by(|a, b| b.area_m2.total_cmp(&a.area_m2));
    let n_xor_islands = islands.len();
    if top_k > 0 {
        islands.truncate(top_k);
    } else {
        islands.clear();
    }

    let segs_ref = collect_shape_segments(&clean_ref);
    let segs_cand = collect_shape_segments(&clean_cand);
    let (d_rc_m, pt_rc) = directed_hausdorff_m(&segs_ref, &segs_cand, max_edge_sample_m);
    let (d_cr_m, pt_cr) = directed_hausdorff_m(&segs_cand, &segs_ref, max_edge_sample_m);
    let (h_m, worst_pt) = if d_rc_m >= d_cr_m {
        (d_rc_m, pt_rc)
    } else {
        (d_cr_m, pt_cr)
    };
    let denom = ref_area.max(cand_area).max(1.0e-30);
    let xor_ratio = xor_area_m2 / denom;

    Ok(XorHausdorffResult {
        ref_area_m2: ref_area,
        cand_area_m2: cand_area,
        xor_area_m2,
        xor_ratio,
        hausdorff_um: h_m * 1.0e6,
        directed_ref_to_cand_um: d_rc_m * 1.0e6,
        directed_cand_to_ref_um: d_cr_m * 1.0e6,
        worst_point_m: worst_pt,
        n_xor_islands,
        empty_layer_mismatch: false,
        top_islands: islands,
    })
}

/// PyO3 binding: exact `i_overlay` `OverlayRule::Xor` area + top-K islands + Hausdorff `d_H` (µm).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (ref_polys, cand_polys, ref_holes = None, cand_holes = None, grid_m = 1.0e-9, top_k = 8, max_edge_sample_m = 25.0e-6))]
pub fn polygon_xor_and_hausdorff_rs<'py>(
    py: Python<'py>,
    ref_polys: Vec<Vec<[f64; 2]>>,
    cand_polys: Vec<Vec<[f64; 2]>>,
    ref_holes: Option<Vec<Vec<[f64; 2]>>>,
    cand_holes: Option<Vec<Vec<[f64; 2]>>>,
    grid_m: f64,
    top_k: usize,
    max_edge_sample_m: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rh = ref_holes.unwrap_or_default();
    let ch = cand_holes.unwrap_or_default();
    let res = py
        .allow_threads(|| {
            polygon_xor_and_hausdorff_core(
                &ref_polys,
                &cand_polys,
                &rh,
                &ch,
                grid_m,
                top_k,
                max_edge_sample_m,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("ref_area_m2", res.ref_area_m2)?;
    out.set_item("cand_area_m2", res.cand_area_m2)?;
    out.set_item("xor_area_m2", res.xor_area_m2)?;
    out.set_item("xor_ratio", res.xor_ratio)?;
    out.set_item("hausdorff_um", res.hausdorff_um)?;
    out.set_item("directed_ref_to_cand_um", res.directed_ref_to_cand_um)?;
    out.set_item("directed_cand_to_ref_um", res.directed_cand_to_ref_um)?;
    out.set_item("worst_point_m", res.worst_point_m)?;
    out.set_item("n_xor_islands", res.n_xor_islands)?;
    out.set_item("empty_layer_mismatch", res.empty_layer_mismatch)?;
    let isl_list = PyList::empty(py);
    for isl in res.top_islands {
        let d = PyDict::new(py);
        d.set_item("area_m2", isl.area_m2)?;
        d.set_item("centroid_m", isl.centroid_m)?;
        d.set_item("bbox_m", isl.bbox_m)?;
        isl_list.append(d)?;
    }
    out.set_item("top_islands", isl_list)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Multi-layer Copper Polygon + Plated Via/Drill Barrel Union-Find DC LVS Graph
// ---------------------------------------------------------------------------

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}

fn point_in_ring_strict(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = ring[i];
        let pj = ring[j];
        if ((pi[1] > p[1]) != (pj[1] > p[1]))
            && (p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn min_dist2_to_ring(p: [f64; 2], ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n == 0 {
        return f64::INFINITY;
    }
    if n == 1 {
        return (p[0] - ring[0][0]).powi(2) + (p[1] - ring[0][1]).powi(2);
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let d2 = pt_to_seg_dist2(p, ring[i], ring[(i + 1) % n]);
        if d2 < best {
            best = d2;
        }
    }
    best
}

fn point_in_shape_with_holes(
    p: [f64; 2],
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    tol2: f64,
) -> bool {
    if min_dist2_to_ring(p, outer) <= tol2 {
        return true;
    }
    for h in holes {
        if min_dist2_to_ring(p, h) <= tol2 {
            return true;
        }
    }
    if !point_in_ring_strict(p, outer) {
        return false;
    }
    for h in holes {
        if point_in_ring_strict(p, h) {
            return false;
        }
    }
    true
}

fn segments_intersect_or_touch(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2], tol2: f64) -> bool {
    if pt_to_seg_dist2(a0, b0, b1) <= tol2
        || pt_to_seg_dist2(a1, b0, b1) <= tol2
        || pt_to_seg_dist2(b0, a0, a1) <= tol2
        || pt_to_seg_dist2(b1, a0, a1) <= tol2
    {
        return true;
    }
    let cross = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> f64 {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let d1 = cross(a0, a1, b0);
    let d2 = cross(a0, a1, b1);
    let d3 = cross(b0, b1, a0);
    let d4 = cross(b0, b1, a1);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

fn shapes_touch_or_overlap(
    o1: &[[f64; 2]],
    h1: &[Vec<[f64; 2]>],
    o2: &[[f64; 2]],
    h2: &[Vec<[f64; 2]>],
    tol2: f64,
) -> bool {
    if o1.is_empty() || o2.is_empty() {
        return false;
    }
    let rings1 = std::iter::once(o1).chain(h1.iter().map(|v| v.as_slice()));
    for r1 in rings1 {
        let n1 = r1.len();
        for i in 0..n1 {
            let a0 = r1[i];
            let a1 = r1[(i + 1) % n1];
            let rings2 = std::iter::once(o2).chain(h2.iter().map(|v| v.as_slice()));
            for r2 in rings2 {
                let n2 = r2.len();
                for j in 0..n2 {
                    if segments_intersect_or_touch(a0, a1, r2[j], r2[(j + 1) % n2], tol2) {
                        return true;
                    }
                }
            }
        }
    }
    point_in_shape_with_holes(o1[0], o2, h2, tol2) || point_in_shape_with_holes(o2[0], o1, h1, tol2)
}

#[derive(Debug, Clone)]
pub struct DcComponentSummary {
    pub component_id: usize,
    pub n_polygons: usize,
    pub n_vias: usize,
    pub layers: Vec<i64>,
    pub nets: Vec<String>,
    pub terminals: Vec<String>,
    pub area_m2: f64,
}

#[derive(Debug, Clone)]
pub struct DcConnectivityResult {
    pub n_components: usize,
    pub components: Vec<DcComponentSummary>,
    pub poly_component_ids: Vec<i64>,
    pub via_component_ids: Vec<i64>,
    pub terminal_to_component: Vec<(String, i64)>,
    pub shorts: Vec<(usize, Vec<String>)>,
    pub opens: Vec<(String, Vec<i64>)>,
    pub floating_island_ids: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
pub fn extract_dc_net_connectivity_core(
    poly_outers: &[Vec<[f64; 2]>],
    poly_holes: &[Vec<Vec<[f64; 2]>>],
    poly_layers: &[i64],
    poly_nets: &[String],
    vias: &[[f64; 5]], // [x_m, z_m, radius_m, start_layer, end_layer]
    via_nets: &[String],
    terminals: &[[f64; 3]], // [x_m, z_m, layer_idx]
    terminal_names: &[String],
    terminal_expected_nets: &[String],
    touch_tol_m: f64,
) -> Result<DcConnectivityResult, String> {
    let n_poly = poly_outers.len();
    if poly_layers.len() != n_poly {
        return Err(format!(
            "poly_layers length {} != poly_outers length {}",
            poly_layers.len(),
            n_poly
        ));
    }
    let n_via = vias.len();
    let tol = touch_tol_m.max(1.0e-8);
    let tol2 = tol * tol;

    let mut bboxes: Vec<[f64; 4]> = Vec::with_capacity(n_poly);
    let mut areas: Vec<f64> = Vec::with_capacity(n_poly);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (i, outer) in poly_outers.iter().enumerate() {
        let holes_i: &[Vec<[f64; 2]>] = poly_holes.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
        let cs = CleanPolyShape {
            outer: outer.clone(),
            holes: holes_i.to_vec(),
        };
        let (a, _c, bb) = shape_area_centroid_bbox(&cs);
        if bb[0].is_finite() {
            min_x = min_x.min(bb[0]);
            max_x = max_x.max(bb[1]);
            min_y = min_y.min(bb[2]);
            max_y = max_y.max(bb[3]);
        }
        bboxes.push(bb);
        areas.push(a);
    }
    if !min_x.is_finite() {
        min_x = 0.0;
        max_x = 1.0e-2;
        min_y = 0.0;
        max_y = 1.0e-2;
    }

    let mut uf = DisjointSet::new(n_poly + n_via);

    // 1. Spatial-hash same-layer polygon-with-holes intersection
    let n_grid = ((n_poly.max(1) as f64).sqrt().clamp(4.0, 64.0)) as i64;
    let cell_x = ((max_x - min_x).max(1.0e-5) / (n_grid as f64)).max(4.0 * tol);
    let cell_y = ((max_y - min_y).max(1.0e-5) / (n_grid as f64)).max(4.0 * tol);
    let mut layer_bins: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..n_poly {
        let bb = bboxes[i];
        if !bb[0].is_finite() || poly_outers[i].len() < 3 {
            continue;
        }
        let ly = poly_layers[i];
        let bx0 = ((bb[0] - tol - min_x) / cell_x).floor() as i64;
        let bx1 = ((bb[1] + tol - min_x) / cell_x).floor() as i64;
        let by0 = ((bb[2] - tol - min_y) / cell_y).floor() as i64;
        let by1 = ((bb[3] + tol - min_y) / cell_y).floor() as i64;
        let n_bx = (bx1 - bx0 + 1).min(n_grid + 4);
        let n_by = (by1 - by0 + 1).min(n_grid + 4);
        for bx in bx0..(bx0 + n_bx) {
            for by in by0..(by0 + n_by) {
                layer_bins.entry((ly, bx, by)).or_default().push(i);
            }
        }
    }

    let mut tested_pairs: std::collections::BTreeSet<(usize, usize)> =
        std::collections::BTreeSet::new();
    let mut sorted_layer_bins: Vec<_> = layer_bins.iter().collect();
    sorted_layer_bins.sort_by_key(|(&k, _)| k);
    for (_, bucket) in sorted_layer_bins {
        if bucket.len() < 2 {
            continue;
        }
        for a_i in 0..bucket.len() {
            let p1 = bucket[a_i];
            let bb1 = bboxes[p1];
            let h1: &[Vec<[f64; 2]>] = poly_holes.get(p1).map(|v| v.as_slice()).unwrap_or(&[]);
            for &p2 in bucket.iter().skip(a_i + 1) {
                let pair = if p1 < p2 { (p1, p2) } else { (p2, p1) };
                if !tested_pairs.insert(pair) || uf.find(p1) == uf.find(p2) {
                    continue;
                }
                let bb2 = bboxes[p2];
                if bb1[1] + tol < bb2[0]
                    || bb2[1] + tol < bb1[0]
                    || bb1[3] + tol < bb2[2]
                    || bb2[3] + tol < bb1[2]
                {
                    continue;
                }
                let h2: &[Vec<[f64; 2]>] = poly_holes.get(p2).map(|v| v.as_slice()).unwrap_or(&[]);
                if shapes_touch_or_overlap(&poly_outers[p1], h1, &poly_outers[p2], h2, tol2) {
                    uf.union(p1, p2);
                }
            }
        }
    }

    // 2. Plated via/drill barrels spanning [start_layer..=end_layer]
    for (vi, &[vx, vz, vr_raw, l_a, l_b]) in vias.iter().enumerate() {
        let vr = vr_raw.max(0.0);
        let r_eff = vr + tol;
        let r_eff2 = r_eff * r_eff;
        let l0 = l_a.min(l_b).round() as i64;
        let l1 = l_a.max(l_b).round() as i64;
        let bx0 = ((vx - r_eff - min_x) / cell_x).floor() as i64;
        let bx1 = ((vx + r_eff - min_x) / cell_x).floor() as i64;
        let by0 = ((vz - r_eff - min_y) / cell_y).floor() as i64;
        let by1 = ((vz + r_eff - min_y) / cell_y).floor() as i64;
        for ly in l0..=l1 {
            let mut seen_poly: HashSet<usize> = HashSet::new();
            for bx in bx0..=bx1 {
                for by in by0..=by1 {
                    if let Some(cands) = layer_bins.get(&(ly, bx, by)) {
                        for &pi in cands {
                            if !seen_poly.insert(pi) {
                                continue;
                            }
                            let bb = bboxes[pi];
                            if vx + r_eff < bb[0]
                                || vx - r_eff > bb[1]
                                || vz + r_eff < bb[2]
                                || vz - r_eff > bb[3]
                            {
                                continue;
                            }
                            let hi: &[Vec<[f64; 2]>] =
                                poly_holes.get(pi).map(|v| v.as_slice()).unwrap_or(&[]);
                            let mut hits =
                                point_in_shape_with_holes([vx, vz], &poly_outers[pi], hi, tol2);
                            if !hits && min_dist2_to_ring([vx, vz], &poly_outers[pi]) <= r_eff2 {
                                hits = true;
                            }
                            if !hits {
                                for h in hi {
                                    if min_dist2_to_ring([vx, vz], h) <= r_eff2 {
                                        hits = true;
                                        break;
                                    }
                                }
                            }
                            if hits {
                                uf.union(pi, n_poly + vi);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Canonicalize dense component IDs 0..K
    let mut root_to_cid: HashMap<usize, usize> = HashMap::new();
    let mut next_cid = 0usize;
    let mut poly_cids: Vec<i64> = vec![-1; n_poly];
    for i in 0..n_poly {
        if poly_outers[i].len() < 3 {
            continue;
        }
        let r = uf.find(i);
        let cid = *root_to_cid.entry(r).or_insert_with(|| {
            let id = next_cid;
            next_cid += 1;
            id
        });
        poly_cids[i] = cid as i64;
    }
    let mut via_cids: Vec<i64> = vec![-1; n_via];
    for (vi, vc) in via_cids.iter_mut().enumerate() {
        let r = uf.find(n_poly + vi);
        let cid = *root_to_cid.entry(r).or_insert_with(|| {
            let id = next_cid;
            next_cid += 1;
            id
        });
        *vc = cid as i64;
    }

    let mut comp_n_polys = vec![0usize; next_cid];
    let mut comp_n_vias = vec![0usize; next_cid];
    let mut comp_layers: Vec<HashSet<i64>> = vec![HashSet::new(); next_cid];
    let mut comp_nets: Vec<HashSet<String>> = vec![HashSet::new(); next_cid];
    let mut comp_terms: Vec<Vec<String>> = vec![Vec::new(); next_cid];
    let mut comp_area = vec![0.0_f64; next_cid];

    for i in 0..n_poly {
        if poly_cids[i] < 0 {
            continue;
        }
        let cid = poly_cids[i] as usize;
        comp_n_polys[cid] += 1;
        comp_layers[cid].insert(poly_layers[i]);
        comp_area[cid] += areas[i];
        if let Some(nt) = poly_nets.get(i) {
            let s = nt.trim();
            if !s.is_empty() {
                comp_nets[cid].insert(s.to_string());
            }
        }
    }
    for vi in 0..n_via {
        let cid = via_cids[vi] as usize;
        comp_n_vias[cid] += 1;
        let l0 = vias[vi][3].min(vias[vi][4]).round() as i64;
        let l1 = vias[vi][3].max(vias[vi][4]).round() as i64;
        for ly in l0..=l1 {
            comp_layers[cid].insert(ly);
        }
        if let Some(nt) = via_nets.get(vi) {
            let s = nt.trim();
            if !s.is_empty() {
                comp_nets[cid].insert(s.to_string());
            }
        }
    }

    // 4. Map terminals (RF ports / component pins) to landed component IDs
    let term_cap_tol = (50.0e-6_f64).max(tol * 2.0);
    let term_cap_tol2 = term_cap_tol * term_cap_tol;
    let mut term_map: Vec<(String, i64)> = Vec::with_capacity(terminals.len());
    for (ti, &[tx, tz, t_ly_f]) in terminals.iter().enumerate() {
        let t_ly = t_ly_f.round() as i64;
        let t_name = terminal_names
            .get(ti)
            .cloned()
            .unwrap_or_else(|| format!("T{ti}"));
        let mut landed_cid: i64 = -1;
        let mut best_d2 = term_cap_tol2;

        for i in 0..n_poly {
            if poly_layers[i] != t_ly || poly_cids[i] < 0 {
                continue;
            }
            let bb = bboxes[i];
            if tx + term_cap_tol < bb[0]
                || tx - term_cap_tol > bb[1]
                || tz + term_cap_tol < bb[2]
                || tz - term_cap_tol > bb[3]
            {
                continue;
            }
            let hi: &[Vec<[f64; 2]>] = poly_holes.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            if point_in_shape_with_holes([tx, tz], &poly_outers[i], hi, tol2) {
                landed_cid = poly_cids[i];
                break;
            }
            let d2 = min_dist2_to_ring([tx, tz], &poly_outers[i]);
            if d2 <= best_d2 {
                best_d2 = d2;
                landed_cid = poly_cids[i];
            }
        }
        if landed_cid < 0 {
            for (vi, &[vx, vz, vr, la, lb]) in vias.iter().enumerate() {
                let l0 = la.min(lb).round() as i64;
                let l1 = la.max(lb).round() as i64;
                if t_ly >= l0 && t_ly <= l1 {
                    let r_c = vr.max(0.0) + term_cap_tol;
                    if (tx - vx).powi(2) + (tz - vz).powi(2) <= r_c * r_c {
                        landed_cid = via_cids[vi];
                        break;
                    }
                }
            }
        }
        if landed_cid >= 0 {
            let cid = landed_cid as usize;
            comp_terms[cid].push(t_name.clone());
            if let Some(exp_nt) = terminal_expected_nets.get(ti) {
                let s = exp_nt.trim();
                if !s.is_empty() {
                    comp_nets[cid].insert(s.to_string());
                }
            }
        }
        term_map.push((t_name, landed_cid));
    }

    // 5. Identify shorts (>=2 distinct declared nets in one component), opens, and floating islands
    let mut shorts: Vec<(usize, Vec<String>)> = Vec::new();
    let mut net_to_cids: HashMap<String, HashSet<i64>> = HashMap::new();
    let mut floating_island_ids: Vec<usize> = Vec::new();
    let mut summaries: Vec<DcComponentSummary> = Vec::with_capacity(next_cid);

    for cid in 0..next_cid {
        let mut layers_v: Vec<i64> = comp_layers[cid].iter().copied().collect();
        layers_v.sort_unstable();
        let mut nets_v: Vec<String> = comp_nets[cid].iter().cloned().collect();
        nets_v.sort();
        if nets_v.len() >= 2 {
            shorts.push((cid, nets_v.clone()));
        }
        for nt in &nets_v {
            net_to_cids.entry(nt.clone()).or_default().insert(cid as i64);
        }
        if comp_terms[cid].is_empty() && nets_v.is_empty() {
            floating_island_ids.push(cid);
        }
        summaries.push(DcComponentSummary {
            component_id: cid,
            n_polygons: comp_n_polys[cid],
            n_vias: comp_n_vias[cid],
            layers: layers_v,
            nets: nets_v,
            terminals: comp_terms[cid].clone(),
            area_m2: comp_area[cid],
        });
    }
    for (ti, &(_, landed_cid)) in term_map.iter().enumerate() {
        if landed_cid < 0 {
            if let Some(exp_nt) = terminal_expected_nets.get(ti) {
                let s = exp_nt.trim();
                if !s.is_empty() {
                    net_to_cids.entry(s.to_string()).or_default().insert(-1);
                }
            }
        }
    }
    let mut opens: Vec<(String, Vec<i64>)> = Vec::new();
    let mut net_keys: Vec<String> = net_to_cids.keys().cloned().collect();
    net_keys.sort();
    for nt in net_keys {
        let cset = &net_to_cids[&nt];
        if cset.len() >= 2 || cset.contains(&-1) {
            let mut cv: Vec<i64> = cset.iter().copied().collect();
            cv.sort_unstable();
            opens.push((nt, cv));
        }
    }

    Ok(DcConnectivityResult {
        n_components: next_cid,
        components: summaries,
        poly_component_ids: poly_cids,
        via_component_ids: via_cids,
        terminal_to_component: term_map,
        shorts,
        opens,
        floating_island_ids,
    })
}

/// PyO3 binding: spatial-hash multi-layer copper polygon + plated-via DC connectivity LVS graph.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (poly_outers, poly_layers, poly_holes = None, poly_nets = None, vias = None, via_nets = None, terminals = None, terminal_names = None, terminal_expected_nets = None, touch_tol_m = 1.0e-7))]
pub fn extract_dc_net_connectivity_rs<'py>(
    py: Python<'py>,
    poly_outers: Vec<Vec<[f64; 2]>>,
    poly_layers: Vec<i64>,
    poly_holes: Option<Vec<Vec<Vec<[f64; 2]>>>>,
    poly_nets: Option<Vec<String>>,
    vias: Option<Vec<[f64; 5]>>,
    via_nets: Option<Vec<String>>,
    terminals: Option<Vec<[f64; 3]>>,
    terminal_names: Option<Vec<String>>,
    terminal_expected_nets: Option<Vec<String>>,
    touch_tol_m: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ph = poly_holes.unwrap_or_default();
    let pn = poly_nets.unwrap_or_default();
    let vs = vias.unwrap_or_default();
    let vn = via_nets.unwrap_or_default();
    let ts = terminals.unwrap_or_default();
    let tn = terminal_names.unwrap_or_default();
    let ten = terminal_expected_nets.unwrap_or_default();
    let res = py
        .allow_threads(|| {
            extract_dc_net_connectivity_core(
                &poly_outers,
                &ph,
                &poly_layers,
                &pn,
                &vs,
                &vn,
                &ts,
                &tn,
                &ten,
                touch_tol_m,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("n_components", res.n_components)?;
    out.set_item("poly_component_ids", res.poly_component_ids)?;
    out.set_item("via_component_ids", res.via_component_ids)?;
    let t_dict = PyDict::new(py);
    for (k, v) in res.terminal_to_component {
        t_dict.set_item(k, v)?;
    }
    out.set_item("terminal_to_component", t_dict)?;
    let comp_list = PyList::empty(py);
    for c in res.components {
        let d = PyDict::new(py);
        d.set_item("component_id", c.component_id)?;
        d.set_item("n_polygons", c.n_polygons)?;
        d.set_item("n_vias", c.n_vias)?;
        d.set_item("layers", c.layers)?;
        d.set_item("nets", c.nets)?;
        d.set_item("terminals", c.terminals)?;
        d.set_item("area_m2", c.area_m2)?;
        comp_list.append(d)?;
    }
    out.set_item("components", comp_list)?;
    let shorts_list = PyList::empty(py);
    for (cid, nets) in res.shorts {
        let d = PyDict::new(py);
        d.set_item("component_id", cid)?;
        d.set_item("nets", nets)?;
        shorts_list.append(d)?;
    }
    out.set_item("shorts", shorts_list)?;
    let opens_list = PyList::empty(py);
    for (nt, cids) in res.opens {
        let d = PyDict::new(py);
        d.set_item("net", nt)?;
        d.set_item("component_ids", cids)?;
        opens_list.append(d)?;
    }
    out.set_item("opens", opens_list)?;
    out.set_item("floating_island_ids", res.floating_island_ids)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polygon_xor_and_hausdorff_exact_offset() {
        let rect_a = vec![[0.0, 0.0], [0.010, 0.0], [0.010, 0.002], [0.0, 0.002]];
        // Shift right edge outward by +15 um -> XOR area = 15 um * 2 mm = 3e-8 m^2, d_H = 15.0 um
        let rect_b = vec![[0.0, 0.0], [0.010015, 0.0], [0.010015, 0.002], [0.0, 0.002]];
        let res = polygon_xor_and_hausdorff_core(
            &[rect_a],
            &[rect_b],
            &[],
            &[],
            DEFAULT_GRID_M,
            4,
            25.0e-6,
        )
        .unwrap();
        assert!((res.xor_area_m2 - 3.0e-8).abs() < 1.0e-12);
        assert!((res.hausdorff_um - 15.0).abs() < 0.05, "d_H={}", res.hausdorff_um);
        assert_eq!(res.n_xor_islands, 1);
    }

    #[test]
    fn test_extract_dc_net_connectivity_via_stitch_antipad_open_short() {
        // Layer 0 (top): trace left [0..4mm] + trace right [6..10mm] (gap on layer 0!)
        // Layer 1 (inner GND plane): [0..10mm] x [0..4mm] with antipad hole around via1 (4, 2)
        //   and antipad hole around via2 (6, 2)
        // Layer 2 (bottom): bridge [3.8..6.2mm] stitching via1 (4, 2) to via2 (6, 2)
        let t_left = vec![[0.0, 0.0015], [0.0042, 0.0015], [0.0042, 0.0025], [0.0, 0.0025]];
        let t_right = vec![[0.0058, 0.0015], [0.010, 0.0015], [0.010, 0.0025], [0.0058, 0.0025]];
        let gnd_outer = vec![[0.0, 0.0], [0.010, 0.0], [0.010, 0.004], [0.0, 0.004]];
        let hole1 = vec![[0.0035, 0.0015], [0.0045, 0.0015], [0.0045, 0.0025], [0.0035, 0.0025]];
        let hole2 = vec![[0.0055, 0.0015], [0.0065, 0.0015], [0.0065, 0.0025], [0.0055, 0.0025]];
        let bot_bridge = vec![[0.0038, 0.0015], [0.0062, 0.0015], [0.0062, 0.0025], [0.0038, 0.0025]];

        let outers = vec![t_left, t_right, gnd_outer, bot_bridge];
        let holes = vec![vec![], vec![], vec![hole1, hole2], vec![]];
        let layers = vec![0_i64, 0_i64, 1_i64, 2_i64];
        let nets = vec![
            "RF".to_string(),
            "RF".to_string(),
            "GND".to_string(),
            "RF".to_string(),
        ];
        // Vias at (4mm, 2mm) and (6mm, 2mm) radius 0.15 mm (< 0.5 mm hole half-width!) spanning 0..2
        let vias = vec![[0.004, 0.002, 0.00015, 0.0, 2.0], [0.006, 0.002, 0.00015, 0.0, 2.0]];
        let terms = vec![[0.0005, 0.002, 0.0], [0.0095, 0.002, 0.0], [0.001, 0.0005, 1.0]];
        let tnames = vec!["P1".to_string(), "P2".to_string(), "GND_REF".to_string()];
        let tnets = vec!["RF".to_string(), "RF".to_string(), "GND".to_string()];

        let conn = extract_dc_net_connectivity_core(
            &outers,
            &holes,
            &layers,
            &nets,
            &vias,
            &[],
            &terms,
            &tnames,
            &tnets,
            1.0e-7,
        )
        .unwrap();
        assert_eq!(conn.n_components, 2, "Must have 2 isolated nets (RF and GND)");
        assert!(conn.shorts.is_empty(), "Antipad holes must prevent RF-GND via short");
        assert!(conn.opens.is_empty(), "Bottom bridge + vias must close RF continuity");
    }

    #[test]
    fn test_kicad_keyhole_ring_decomposed_into_outer_and_hole() {
        // Classic KiCad keyhole polygon: outer 10x10 mm square with zero-width slit bridge to 4x4 hole
        let keyhole = vec![
            [0.0, 0.0],
            [0.010, 0.0],
            [0.010, 0.010],
            [0.0, 0.010],
            [0.0, 0.005],
            [0.003, 0.005],
            [0.003, 0.007],
            [0.007, 0.007],
            [0.007, 0.003],
            [0.003, 0.003],
            [0.003, 0.005],
            [0.0, 0.005],
        ];
        let cleaned =
            boolean_clean_polygons_core(&[keyhole], &[], DEFAULT_GRID_M, 1e-12, 0.0).unwrap();
        assert_eq!(cleaned.len(), 1);
        assert_eq!(cleaned[0].holes.len(), 1, "Keyhole slit must decompose into 1 clean hole");
        // Verify exact area = 100 mm^2 - 16 mm^2 = 84 mm^2
        let area_ring = |r: &[[f64; 2]]| -> f64 {
            let mut s = 0.0;
            for i in 0..r.len() {
                let a = r[i];
                let b = r[(i + 1) % r.len()];
                s += a[0] * b[1] - b[0] * a[1];
            }
            0.5 * s
        };
        let net_area = area_ring(&cleaned[0].outer) + area_ring(&cleaned[0].holes[0]);
        assert!((net_area - 84.0e-6).abs() < 1e-10, "net_area={net_area:.6e}");
    }

    #[test]
    fn test_via_antipad_subtraction_and_round_cap_joint() {
        // Expand an L-shaped trace with round cap & join -> single smooth polygon without V-notch
        let path = vec![[0.0, 0.0], [0.005, 0.0], [0.005, 0.005]];
        let exp = expand_round_cap_path_core(&path, 0.001, 6, DEFAULT_GRID_M).unwrap();
        assert_eq!(exp.len(), 1);
        assert!(exp[0].holes.is_empty());

        // Subtract a circular antipad centered inside a copper plane
        let plane = vec![[0.0, 0.0], [0.010, 0.0], [0.010, 0.010], [0.0, 0.010]];
        let antipad: Vec<[f64; 2]> = (0..16)
            .map(|k| {
                let th = 2.0 * PI * (k as f64) / 16.0;
                [0.005 + 0.001 * th.cos(), 0.005 + 0.001 * th.sin()]
            })
            .collect();
        let diff =
            boolean_clean_polygons_core(&[plane], &[antipad], DEFAULT_GRID_M, 1e-12, 0.0).unwrap();
        assert_eq!(diff.len(), 1);
        assert_eq!(diff[0].holes.len(), 1);
    }

    #[test]
    fn test_planarize_preserves_45deg_miter_and_splits_crossings() {
        // Two crossing diagonal segments + a 45-deg mitered corner
        let pts = vec![
            [0.0, 0.0],
            [0.004, 0.004],
            [0.0, 0.004],
            [0.004, 0.0],
            [0.006, 0.001],
            [0.008, 0.003],
        ];
        let segs = vec![[0, 1], [2, 3], [4, 5]];
        let (out_pts, out_segs, _merges, splits) =
            planarize_pslg_2d_core(&pts, &segs, 1.0e-6, None).unwrap();
        assert!(splits >= 2, "Crossing diagonals must be split");
        // Intersection at (0.002, 0.002) must be present
        let has_mid = out_pts
            .iter()
            .any(|p| (p[0] - 0.002).abs() < 2e-6 && (p[1] - 0.002).abs() < 2e-6);
        assert!(has_mid, "Missing exact diagonal crossing vertex");
        // 45-degree segment endpoints preserved to < 1 um (not staircased)
        let has_m0 = out_pts
            .iter()
            .any(|p| (p[0] - 0.006).abs() < 1e-6 && (p[1] - 0.001).abs() < 1e-6);
        let has_m1 = out_pts
            .iter()
            .any(|p| (p[0] - 0.008).abs() < 1e-6 && (p[1] - 0.003).abs() < 1e-6);
        assert!(has_m0 && has_m1 && out_segs.len() >= 5);
    }
}
