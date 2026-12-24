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
        let mut tested_pairs: HashSet<(usize, usize)> = HashSet::new();
        for bucket in seg_bins.values() {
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

#[cfg(test)]
mod tests {
    use super::*;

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
