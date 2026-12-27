//! Clean-room Apache-2.0 Parallel 3D Delaunay & CDT-3D Mesher (`V2-06` / `ABS-001`).
//!
//! 100% clean-room pure Rust (`rayon` + `robust 1.2` Shewchuk exact predicates):
//! - ZERO Gmsh/HXT code, ZERO TetGen/CGAL code, ZERO C/C++ OpenMP, ZERO `unsafe`;
//! - Flat contiguous `Vec<Tet>` with opposite-face adjacency (`opp: [u32; 4]`);
//! - 3D Hilbert space-filling curve (`crate::hilbert::hilbert_key_3d`) + BRIO multi-round
//!   lock-free `rayon` parallel insertion using disjoint Hilbert-owned thread-local cavities;
//! - Simulation-of-Simplicity (SoS) symbolic perturbation for exact cospherical grid points;
//! - Constrained Delaunay (CDT-3D) boundary edge/face recovery preserving physical surface tags;
//! - 2-3 / 3-2 bistellar flips + local edge-ring Small Polyhedron Reconnection (SPR) +
//!   quality-guarded interior smoothing for sliver removal (`n_inverted == 0`, `n_hanging_nodes == 0`).

use crate::hilbert::hilbert_key_3d;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use robust::{insphere, orient3d, Coord3D};
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

const NONE_OPP: u32 = u32::MAX;

/// Outward-oriented local faces of a positively oriented tet `(v0, v1, v2, v3)`:
/// `TET_FACES[f]` is opposite local vertex `f` with outward normal pointing away from `v[f]`.
/// Connecting an outward boundary face `(a, b, c)` to interior point `p` forms positive tet `(p, a, b, c)`.
const TET_FACES: [[usize; 3]; 4] = [
    [1, 2, 3], // opp v0
    [0, 3, 2], // opp v1
    [0, 1, 3], // opp v2
    [0, 2, 1], // opp v3
];

const TET_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

#[derive(Debug, Clone, Copy)]
struct Tet {
    v: [u32; 4],
    /// Packed `(neighbor_tet << 2) | neighbor_local_face`, or `NONE_OPP` if on outer hull.
    opp: [u32; 4],
    dead: bool,
}

#[inline]
fn pack_opp(tet_id: u32, face: usize) -> u32 {
    (tet_id << 2) | (face as u32 & 3)
}

#[inline]
fn unpack_opp(packed: u32) -> (u32, usize) {
    (packed >> 2, (packed & 3) as usize)
}

#[inline]
fn to_c3(p: [f64; 3]) -> Coord3D<f64> {
    Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    }
}

/// Exact positive volume orientation predicate (`> 0` iff `dot(b-a, (c-a)x(d-a)) > 0`).
/// Note: Shewchuk's `robust::orient3d(a, b, c, d)` returns `-dot(b-a, (c-a)x(d-a))`.
#[inline]
fn orient3d_pos(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    -orient3d(to_c3(a), to_c3(b), to_c3(c), to_c3(d))
}

/// Exact empty-circumsphere test with Simulation-of-Simplicity (SoS) symbolic tie-breaking.
/// Assumes `orient3d_pos(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]) > 0.0`.
/// Returns `true` iff point `pid` lies strictly inside the perturbed circumsphere of tet `t`.
#[inline]
fn in_sphere_sos(pts: &[[f64; 3]], t: [u32; 4], pid: u32) -> bool {
    let a = pts[t[0] as usize];
    let b = pts[t[1] as usize];
    let c = pts[t[2] as usize];
    let d = pts[t[3] as usize];
    let p = pts[pid as usize];
    // Because `orient3d_pos > 0` means `robust::orient3d < 0`, `robust::insphere < 0` is strictly INSIDE.
    let val = insphere(to_c3(a), to_c3(b), to_c3(c), to_c3(d), to_c3(p));
    if val < 0.0 {
        return true;
    }
    if val > 0.0 {
        return false;
    }
    // Exact cospherical degeneracy (`val == 0.0`): Edelsbrunner-Mucke SoS symbolic perturbation!
    // Sort the 5 vertex indices with permutation parity; first non-zero 4-point cofactor decides sign.
    let mut arr = [t[0], t[1], t[2], t[3], pid];
    let mut swaps = 0usize;
    for i in 0..5 {
        for j in (i + 1)..5 {
            if arr[i] > arr[j] {
                arr.swap(i, j);
                swaps += 1;
            }
        }
    }
    // Perturb highest-index vertices infinitesimally outward: cofactor sign for dropping arr[k]
    for k in (0..5).rev() {
        let mut sub = [0u32; 4];
        let mut idx = 0;
        for (m, &val_m) in arr.iter().enumerate() {
            if m != k {
                sub[idx] = val_m;
                idx += 1;
            }
        }
        let o = orient3d_pos(
            pts[sub[0] as usize],
            pts[sub[1] as usize],
            pts[sub[2] as usize],
            pts[sub[3] as usize],
        );
        if o != 0.0 {
            // Parity of permutation + cofactor column `k`
            let neg = ((swaps + k) & 1) == 1;
            let signed = if neg { -o } else { o };
            return signed < 0.0;
        }
    }
    false
}

#[inline]
fn sort3_u32(a: u32, b: u32, c: u32) -> (u32, u32, u32) {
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
fn sort2_u32(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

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

/// Compute `(min_dihedral_deg, max_dihedral_deg)` for a single tetrahedron.
fn tet_dihedral_bounds_deg(pts: &[[f64; 3]], v: [u32; 4]) -> (f64, f64) {
    let p = [
        pts[v[0] as usize],
        pts[v[1] as usize],
        pts[v[2] as usize],
        pts[v[3] as usize],
    ];
    let mut normals = [[0.0_f64; 3]; 4];
    for f in 0..4 {
        let [a, b, c] = TET_FACES[f];
        let n = cross3(sub3(p[b], p[a]), sub3(p[c], p[a]));
        let l = norm3(n);
        if l <= 1e-30 {
            return (0.0, 180.0);
        }
        normals[f] = [n[0] / l, n[1] / l, n[2] / l];
    }
    let mut min_d = 180.0_f64;
    let mut max_d = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            // Outward normals -> interior dihedral angle = acos(-n_i . n_j)
            let cos_ang = (-dot3(normals[i], normals[j])).clamp(-1.0, 1.0);
            let deg = cos_ang.acos().to_degrees();
            if deg < min_d {
                min_d = deg;
            }
            if deg > max_d {
                max_d = deg;
            }
        }
    }
    (min_d, max_d)
}

/// Compute 63-bit 3D Hilbert key for a point inside bounding box `(lo, span)`.
#[inline]
fn point_hilbert_key(p: [f64; 3], lo: [f64; 3], inv_span: [f64; 3]) -> u64 {
    let max_q = ((1u32 << 21) - 1) as f64;
    let qx = (((p[0] - lo[0]) * inv_span[0]).clamp(0.0, 1.0) * max_q).round() as u32;
    let qy = (((p[1] - lo[1]) * inv_span[1]).clamp(0.0, 1.0) * max_q).round() as u32;
    let qz = (((p[2] - lo[2]) * inv_span[2]).clamp(0.0, 1.0) * max_q).round() as u32;
    hilbert_key_3d(qx, qy, qz)
}

/// Directed walk from `start_tet` toward point `p` using exact `orient3d_pos`.
/// Returns a live tet containing `p` (or whose circumsphere contains `p`).
fn locate_tet_seq(pts: &[[f64; 3]], tets: &[Tet], start_hint: u32, pid: u32) -> Option<u32> {
    let p = pts[pid as usize];
    let mut cur = start_hint;
    if (cur as usize) >= tets.len() || tets[cur as usize].dead {
        cur = tets.iter().position(|t| !t.dead)? as u32;
    }
    let max_steps = tets.len().clamp(64, 16_384);
    for step in 0..max_steps {
        let t = tets[cur as usize];
        let mut moved = false;
        // Rotate starting face index per step to break any degenerate walk cycles
        let f_off = step & 3;
        for df in 0..4 {
            let f = (f_off + df) & 3;
            let [a, b, c] = TET_FACES[f];
            // Positive iff `p` lies on the interior side of face `f`
            let o = orient3d_pos(
                p,
                pts[t.v[a] as usize],
                pts[t.v[b] as usize],
                pts[t.v[c] as usize],
            );
            if o < 0.0 {
                let opp = t.opp[f];
                if opp != NONE_OPP {
                    let (nt, _) = unpack_opp(opp);
                    if !tets[nt as usize].dead {
                        cur = nt;
                        moved = true;
                        break;
                    }
                }
            }
        }
        if !moved {
            return Some(cur);
        }
    }
    // Guaranteed fallback scan if walk hit a degenerate loop
    for (tid, t) in tets.iter().enumerate() {
        if !t.dead && in_sphere_sos(pts, t.v, pid) {
            return Some(tid as u32);
        }
    }
    None
}

/// Ensure a Bowyer-Watson cavity is strictly star-shaped w.r.t. `pid` by removing any cavity tet
/// whose outward boundary face would form a zero- or negative-volume tet with `pid`.
fn prune_cavity_star_shaped<F>(
    pts: &[[f64; 3]],
    pid: u32,
    cavity: &mut Vec<u32>,
    in_cavity: &mut HashSet<u32>,
    get_tet: F,
) -> bool
where
    F: Fn(u32) -> Tet,
{
    let p = pts[pid as usize];
    loop {
        let mut removed_any = false;
        let mut i = 0;
        while i < cavity.len() {
            let tid = cavity[i];
            let t = get_tet(tid);
            let mut bad = false;
            for f in 0..4 {
                let opp = t.opp[f];
                let ext = if opp == NONE_OPP {
                    true
                } else {
                    !in_cavity.contains(&unpack_opp(opp).0)
                };
                if ext {
                    let [a, b, c] = TET_FACES[f];
                    if orient3d_pos(
                        p,
                        pts[t.v[a] as usize],
                        pts[t.v[b] as usize],
                        pts[t.v[c] as usize],
                    ) <= 0.0
                    {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                in_cavity.remove(&tid);
                cavity.swap_remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
        if !removed_any {
            break;
        }
        if cavity.is_empty() {
            return false;
        }
    }
    !cavity.is_empty()
}

/// Sequential Bowyer-Watson insertion of vertex `pid` into `tets` with walk hint `hint`.
/// Returns the new tet ID to use as the next walk hint.
fn insert_point_seq(
    pts: &[[f64; 3]],
    tets: &mut Vec<Tet>,
    hint: u32,
    pid: u32,
) -> Option<u32> {
    let seed = locate_tet_seq(pts, tets, hint, pid)?;
    let mut cavity: Vec<u32> = Vec::with_capacity(32);
    let mut in_cavity: HashSet<u32> = HashSet::with_capacity(32);
    let mut queue: VecDeque<u32> = VecDeque::with_capacity(32);

    cavity.push(seed);
    in_cavity.insert(seed);
    queue.push_back(seed);

    while let Some(tid) = queue.pop_front() {
        let t = tets[tid as usize];
        for &opp in &t.opp {
            if opp == NONE_OPP {
                continue;
            }
            let (nt, _) = unpack_opp(opp);
            if !in_cavity.contains(&nt) && !tets[nt as usize].dead && in_sphere_sos(pts, tets[nt as usize].v, pid) {
                in_cavity.insert(nt);
                cavity.push(nt);
                queue.push_back(nt);
            }
        }
    }

    if !prune_cavity_star_shaped(pts, pid, &mut cavity, &mut in_cavity, |id| tets[id as usize]) {
        return None;
    }

    // Collect cavity boundary faces `(a, b, c, ext_opp_packed)`
    let mut bfaces: Vec<([u32; 3], u32)> = Vec::with_capacity(cavity.len() * 2 + 4);
    for &tid in &cavity {
        let t = tets[tid as usize];
        for f in 0..4 {
            let opp = t.opp[f];
            let is_ext = if opp == NONE_OPP {
                true
            } else {
                !in_cavity.contains(&unpack_opp(opp).0)
            };
            if is_ext {
                let [a, b, c] = TET_FACES[f];
                bfaces.push(([t.v[a], t.v[b], t.v[c]], opp));
            }
        }
    }

    // Kill old cavity tets
    for &tid in &cavity {
        tets[tid as usize].dead = true;
    }

    // Create new tets `(pid, a, b, c)` reusing dead slots first? Appending keeps indices monotonic
    // and ultra-cache-friendly; compact at the end of all insertions!
    let base_id = tets.len() as u32;
    let mut edge_to_face: HashMap<(u32, u32), (u32, usize)> =
        HashMap::with_capacity(bfaces.len() * 3);

    for (k, &([a, b, c], ext_opp)) in bfaces.iter().enumerate() {
        let new_id = base_id + (k as u32);
        let mut nt = Tet {
            v: [pid, a, b, c],
            opp: [ext_opp, NONE_OPP, NONE_OPP, NONE_OPP],
            dead: false,
        };
        // Patch exterior neighbor back-pointer to point to `(new_id, face 0)`
        if ext_opp != NONE_OPP {
            let (et, ef) = unpack_opp(ext_opp);
            tets[et as usize].opp[ef] = pack_opp(new_id, 0);
        }
        // Connect internal faces (f=1 opp a -> edge (b,c); f=2 opp b -> edge (c,a); f=3 opp c -> edge (a,b))
        // Local faces of `(pid, a, b, c)`:
        //   f=1: [0, 3, 2] = (pid, c, b) -> boundary edge (b, c)
        //   f=2: [0, 1, 3] = (pid, a, c) -> boundary edge (a, c)
        //   f=3: [0, 2, 1] = (pid, b, a) -> boundary edge (a, b)
        let f_edges = [(1usize, sort2_u32(b, c)), (2usize, sort2_u32(a, c)), (3usize, sort2_u32(a, b))];
        for (lf, ekey) in f_edges {
            if let Some((other_tid, other_lf)) = edge_to_face.remove(&ekey) {
                nt.opp[lf] = pack_opp(other_tid, other_lf);
                tets[other_tid as usize].opp[other_lf] = pack_opp(new_id, lf);
            } else {
                edge_to_face.insert(ekey, (new_id, lf));
            }
        }
        tets.push(nt);
    }

    Some(base_id)
}

/// Thread-local conflict-free bucket delta for lock-free `rayon` parallel Bowyer-Watson insertion.
struct BucketDelta {
    /// Global tet IDs killed inside this bucket (strictly owned by this bucket).
    killed_global: Vec<u32>,
    /// Patches to live global tets owned by this bucket: `(global_tid, local_face, target_opp_with_local_flag)`.
    /// Local tet IDs are encoded with `LOCAL_BIT` (`0x8000_0000`) before rebase!
    global_opp_patches: Vec<(u32, usize, u32)>,
    /// Newly created local tets inside this bucket (some may later be killed within the same bucket).
    local_tets: Vec<Tet>,
    /// Points whose cavity touched a tet owned by another bucket (deferred to sequential cleanup).
    deferred: Vec<u32>,
    n_inserted: usize,
}

/// Execute lock-free thread-local Bowyer-Watson insertion for one Hilbert bucket `my_bucket`.
/// Reads immutable `&[Tet]` snapshot + `tet_owner`; touches ONLY tets with `tet_owner[tid] == my_bucket`.
fn run_parallel_bucket(
    my_bucket: u32,
    bucket_pts: &[u32],
    seed_tet: Option<u32>,
    pts: &[[f64; 3]],
    global_tets: &[Tet],
    tet_owner: &[u32],
) -> BucketDelta {
    let mut delta = BucketDelta {
        killed_global: Vec::new(),
        global_opp_patches: Vec::new(),
        local_tets: Vec::with_capacity(bucket_pts.len() * 6),
        deferred: Vec::new(),
        n_inserted: 0,
    };
    let Some(mut cur_hint) = seed_tet else {
        delta.deferred.extend_from_slice(bucket_pts);
        return delta;
    };

    let mut local_killed_global: HashSet<u32> = HashSet::new();
    let mut global_opp_override: HashMap<(u32, usize), u32> = HashMap::new();

    // Use bit 29 as local-ID marker (supports up to 2^29 = 536M global/local tets with << 2 pack)
    const SAFE_LOCAL_BIT: u32 = 1u32 << 29;
    let is_loc = |id: u32| -> bool { (id & SAFE_LOCAL_BIT) != 0 };
    let to_loc = |idx: usize| -> u32 { (idx as u32) | SAFE_LOCAL_BIT };
    let from_loc = |id: u32| -> usize { (id & !SAFE_LOCAL_BIT) as usize };

    let read_dead = |id: u32, lkg: &HashSet<u32>, ltets: &[Tet]| -> bool {
        if is_loc(id) {
            ltets[from_loc(id)].dead
        } else {
            global_tets[id as usize].dead || lkg.contains(&id)
        }
    };
    let read_tet = |id: u32, gov: &HashMap<(u32, usize), u32>, ltets: &[Tet]| -> Tet {
        if is_loc(id) {
            ltets[from_loc(id)]
        } else {
            let mut t = global_tets[id as usize];
            for (f, slot) in t.opp.iter_mut().enumerate() {
                if let Some(&ov) = gov.get(&(id, f)) {
                    *slot = ov;
                }
            }
            t
        }
    };
    let owned_id = |id: u32| -> bool { is_loc(id) || tet_owner[id as usize] == my_bucket };

    for &pid in bucket_pts {
        // 1. Walk within owned tets from `cur_hint` toward `pid`
        if read_dead(cur_hint, &local_killed_global, &delta.local_tets) || !owned_id(cur_hint) {
            // Find any live local tet as hint
            if let Some(idx) = delta.local_tets.iter().rposition(|t| !t.dead) {
                cur_hint = to_loc(idx);
            } else {
                delta.deferred.push(pid);
                continue;
            }
        }

        let p = pts[pid as usize];
        let mut cur = cur_hint;
        let mut walked_out = false;
        let mut located = false;
        for step in 0..512 {
            if !owned_id(cur) || read_dead(cur, &local_killed_global, &delta.local_tets) {
                walked_out = true;
                break;
            }
            let t = read_tet(cur, &global_opp_override, &delta.local_tets);
            let mut moved = false;
            let f_off = step & 3;
            for df in 0..4 {
                let f = (f_off + df) & 3;
                let [a, b, c] = TET_FACES[f];
                if orient3d_pos(
                    p,
                    pts[t.v[a] as usize],
                    pts[t.v[b] as usize],
                    pts[t.v[c] as usize],
                ) < 0.0
                {
                    let opp = t.opp[f];
                    if opp == NONE_OPP {
                        walked_out = true;
                        break;
                    }
                    let (nt, _) = unpack_opp(opp);
                    if !owned_id(nt) || read_dead(nt, &local_killed_global, &delta.local_tets) {
                        walked_out = true;
                        break;
                    }
                    cur = nt;
                    moved = true;
                    break;
                }
            }
            if walked_out {
                break;
            }
            if !moved {
                located = true;
                break;
            }
        }
        if !located || walked_out {
            delta.deferred.push(pid);
            continue;
        }

        // 2. Expand Bowyer-Watson cavity strictly inside `my_bucket`; abort cleanly if crossing boundary!
        let mut cavity: Vec<u32> = Vec::with_capacity(24);
        let mut in_cavity: HashSet<u32> = HashSet::with_capacity(24);
        let mut queue: VecDeque<u32> = VecDeque::with_capacity(24);
        cavity.push(cur);
        in_cavity.insert(cur);
        queue.push_back(cur);

        let mut conflict = false;
        while let Some(tid) = queue.pop_front() {
            let t = read_tet(tid, &global_opp_override, &delta.local_tets);
            for &opp in &t.opp {
                if opp == NONE_OPP {
                    continue;
                }
                let (nt, _) = unpack_opp(opp);
                if in_cavity.contains(&nt) {
                    continue;
                }
                // STRICT CONFLICT-FREE RULE: every cavity tet AND every exterior neighbor of the
                // cavity MUST belong to `my_bucket` so patching `opp` never touches another bucket!
                if !owned_id(nt) {
                    conflict = true;
                    break;
                }
                if read_dead(nt, &local_killed_global, &delta.local_tets) {
                    conflict = true;
                    break;
                }
                let nt_data = read_tet(nt, &global_opp_override, &delta.local_tets);
                if in_sphere_sos(pts, nt_data.v, pid) {
                    in_cavity.insert(nt);
                    cavity.push(nt);
                    queue.push_back(nt);
                }
            }
            if conflict {
                break;
            }
        }
        if conflict {
            delta.deferred.push(pid);
            continue;
        }

        if !prune_cavity_star_shaped(pts, pid, &mut cavity, &mut in_cavity, |id| {
            read_tet(id, &global_opp_override, &delta.local_tets)
        }) {
            delta.deferred.push(pid);
            continue;
        }

        // 3. Re-verify all cavity boundary exterior neighbors are still owned by `my_bucket`
        let mut bfaces: Vec<([u32; 3], u32)> = Vec::with_capacity(cavity.len() * 2 + 4);
        let mut ext_conflict = false;
        for &tid in &cavity {
            let t = read_tet(tid, &global_opp_override, &delta.local_tets);
            for f in 0..4 {
                let opp = t.opp[f];
                let is_ext = if opp == NONE_OPP {
                    true
                } else {
                    !in_cavity.contains(&unpack_opp(opp).0)
                };
                if is_ext {
                    if opp != NONE_OPP && !owned_id(unpack_opp(opp).0) {
                        ext_conflict = true;
                        break;
                    }
                    let [a, b, c] = TET_FACES[f];
                    bfaces.push(([t.v[a], t.v[b], t.v[c]], opp));
                }
            }
            if ext_conflict {
                break;
            }
        }
        if ext_conflict {
            delta.deferred.push(pid);
            continue;
        }

        // 4. Commit locally inside this bucket!
        for &tid in &cavity {
            if is_loc(tid) {
                delta.local_tets[from_loc(tid)].dead = true;
            } else {
                local_killed_global.insert(tid);
            }
        }

        let base_local_idx = delta.local_tets.len();
        let mut edge_to_face: HashMap<(u32, u32), (u32, usize)> =
            HashMap::with_capacity(bfaces.len() * 3);

        for (k, &([a, b, c], ext_opp)) in bfaces.iter().enumerate() {
            let new_id = to_loc(base_local_idx + k);
            let mut nt = Tet {
                v: [pid, a, b, c],
                opp: [ext_opp, NONE_OPP, NONE_OPP, NONE_OPP],
                dead: false,
            };
            if ext_opp != NONE_OPP {
                let (et, ef) = unpack_opp(ext_opp);
                let back = pack_opp(new_id, 0);
                if is_loc(et) {
                    delta.local_tets[from_loc(et)].opp[ef] = back;
                } else {
                    global_opp_override.insert((et, ef), back);
                }
            }
            let f_edges = [
                (1usize, sort2_u32(b, c)),
                (2usize, sort2_u32(a, c)),
                (3usize, sort2_u32(a, b)),
            ];
            for (lf, ekey) in f_edges {
                if let Some((other_tid, other_lf)) = edge_to_face.remove(&ekey) {
                    nt.opp[lf] = pack_opp(other_tid, other_lf);
                    delta.local_tets[from_loc(other_tid)].opp[other_lf] = pack_opp(new_id, lf);
                } else {
                    edge_to_face.insert(ekey, (new_id, lf));
                }
            }
            delta.local_tets.push(nt);
        }
        cur_hint = to_loc(base_local_idx);
        delta.n_inserted += 1;
    }

    delta.killed_global = local_killed_global.into_iter().collect();
    delta.killed_global.sort_unstable();
    let mut opp_patches: Vec<(u32, usize, u32)> = global_opp_override
        .into_iter()
        .map(|((gid, gf), val)| (gid, gf, val))
        .collect();
    opp_patches.sort_unstable_by_key(|&(gid, gf, _)| (gid, gf));
    delta.global_opp_patches = opp_patches;
    delta
}

/// Commit disjoint parallel `BucketDelta`s into the global `tets` array in linear time.
fn merge_bucket_deltas(tets: &mut Vec<Tet>, deltas: Vec<BucketDelta>) -> (Vec<u32>, usize) {
    const SAFE_LOCAL_BIT: u32 = 1u32 << 29;
    let rebase = |packed: u32, offset: u32| -> u32 {
        if packed == NONE_OPP {
            return NONE_OPP;
        }
        let (id, f) = unpack_opp(packed);
        if (id & SAFE_LOCAL_BIT) != 0 {
            let local_idx = id & !SAFE_LOCAL_BIT;
            pack_opp(offset + local_idx, f)
        } else {
            packed
        }
    };

    let mut all_deferred = Vec::new();
    let mut total_par = 0usize;

    for d in deltas {
        total_par += d.n_inserted;
        all_deferred.extend(d.deferred);
        let offset = tets.len() as u32;
        for gid in d.killed_global {
            tets[gid as usize].dead = true;
        }
        for (gid, gf, raw_opp) in d.global_opp_patches {
            tets[gid as usize].opp[gf] = rebase(raw_opp, offset);
        }
        for mut lt in d.local_tets {
            for slot in &mut lt.opp {
                *slot = rebase(*slot, offset);
            }
            tets.push(lt);
        }
    }
    (all_deferred, total_par)
}

/// Rebuild clean opposite-face adjacency across all live tets (compact dead slots).
fn compact_and_relink(tets: Vec<Tet>) -> Vec<Tet> {
    let mut live: Vec<Tet> = tets
        .into_iter()
        .filter(|t| !t.dead)
        .map(|mut t| {
            t.opp = [NONE_OPP; 4];
            t
        })
        .collect();
    let mut face_map: HashMap<(u32, u32, u32), (u32, usize)> =
        HashMap::with_capacity(live.len() * 2);
    for tid in 0..live.len() {
        let v = live[tid].v;
        for f in 0..4 {
            let [a, b, c] = TET_FACES[f];
            let key = sort3_u32(v[a], v[b], v[c]);
            if let Some((otid, oface)) = face_map.remove(&key) {
                live[tid].opp[f] = pack_opp(otid, oface);
                live[otid as usize].opp[oface] = pack_opp(tid as u32, f);
            } else {
                face_map.insert(key, (tid as u32, f));
            }
        }
    }
    live
}

/// Attempt a 2-3 bistellar flip across shared face `f` of `tid` if strictly convex and improving
/// `min_dihedral_deg` (and never flipping a constrained boundary face).
fn try_flip_23(
    pts: &[[f64; 3]],
    tets: &mut Vec<Tet>,
    tid: u32,
    f: usize,
    constrained_faces: &HashSet<(u32, u32, u32)>,
) -> bool {
    let t0 = tets[tid as usize];
    if t0.dead {
        return false;
    }
    let opp = t0.opp[f];
    if opp == NONE_OPP {
        return false;
    }
    let (tid1, f1) = unpack_opp(opp);
    let t1 = tets[tid1 as usize];
    if t1.dead || tid1 == tid {
        return false;
    }
    let [la, lb, lc] = TET_FACES[f];
    let a = t0.v[la];
    let b = t0.v[lb];
    let c = t0.v[lc];
    if constrained_faces.contains(&sort3_u32(a, b, c)) {
        return false;
    }
    let d = t0.v[f]; // apex inside t0 (below face a,b,c)
    let e = t1.v[f1]; // apex inside t1 (above face a,b,c)

    // 3 candidate tets around new edge (d, e):
    // Since (a,b,c) is outward from d (so orient3d_pos(d, a, b, c) > 0) and inward to e:
    //   nt0 = (d, a, b, e)
    //   nt1 = (d, b, c, e)
    //   nt2 = (d, c, a, e)
    let cand = [[d, a, b, e], [d, b, c, e], [d, c, a, e]];
    for &cv in &cand {
        if orient3d_pos(
            pts[cv[0] as usize],
            pts[cv[1] as usize],
            pts[cv[2] as usize],
            pts[cv[3] as usize],
        ) <= 0.0
        {
            return false;
        }
    }

    let old_min = tet_dihedral_bounds_deg(pts, t0.v)
        .0
        .min(tet_dihedral_bounds_deg(pts, t1.v).0);
    let new_min = cand
        .iter()
        .map(|&cv| tet_dihedral_bounds_deg(pts, cv).0)
        .fold(180.0_f64, f64::min);
    if new_min <= old_min + 0.05 {
        return false;
    }

    // Collect the 6 exterior neighbor faces of the 2-tet bipyramid
    let mut ext_map: HashMap<(u32, u32, u32), u32> = HashMap::with_capacity(6);
    for (ctid, ct, skip_f) in [(tid, t0, f), (tid1, t1, f1)] {
        let _ = ctid;
        for lf in 0..4 {
            if lf == skip_f {
                continue;
            }
            let [i0, i1, i2] = TET_FACES[lf];
            ext_map.insert(sort3_u32(ct.v[i0], ct.v[i1], ct.v[i2]), ct.opp[lf]);
        }
    }

    tets[tid as usize].dead = true;
    tets[tid1 as usize].dead = true;

    let base = tets.len() as u32;
    let mut internal_map: HashMap<(u32, u32, u32), (u32, usize)> = HashMap::with_capacity(6);
    for (k, &cv) in cand.iter().enumerate() {
        let nid = base + (k as u32);
        let mut nt = Tet {
            v: cv,
            opp: [NONE_OPP; 4],
            dead: false,
        };
        for lf in 0..4 {
            let [i0, i1, i2] = TET_FACES[lf];
            let fkey = sort3_u32(cv[i0], cv[i1], cv[i2]);
            if let Some(&eopp) = ext_map.get(&fkey) {
                nt.opp[lf] = eopp;
                if eopp != NONE_OPP {
                    let (et, ef) = unpack_opp(eopp);
                    tets[et as usize].opp[ef] = pack_opp(nid, lf);
                }
            } else if let Some((otid, oface)) = internal_map.remove(&fkey) {
                nt.opp[lf] = pack_opp(otid, oface);
                tets[otid as usize].opp[oface] = pack_opp(nid, lf);
            } else {
                internal_map.insert(fkey, (nid, lf));
            }
        }
        tets.push(nt);
    }
    true
}

/// Attempt edge-ring removal (3-2 flip or 4-4/5-6 Small Polyhedron Reconnection SPR) around edge `(u, v)`.
/// Returns `true` iff the edge ring was strictly improved and reconnected.
fn try_edge_ring_spr(
    pts: &[[f64; 3]],
    tets: &mut Vec<Tet>,
    start_tid: u32,
    u: u32,
    v: u32,
    constrained_edges: &HashSet<(u32, u32)>,
    constrained_faces: &HashSet<(u32, u32, u32)>,
) -> bool {
    if constrained_edges.contains(&sort2_u32(u, v)) {
        return false;
    }
    // Walk the closed ring of tets sharing directed edge (u -> v)
    let mut ring_tets: Vec<u32> = Vec::with_capacity(8);
    let mut ring_verts: Vec<u32> = Vec::with_capacity(8);

    // Find the two opposite vertices of (u, v) in `start_tid` ordered consistently around (u -> v)
    let find_wing = |t: Tet| -> Option<(u32, u32)> {
        let mut others = [0u32; 2];
        let mut cnt = 0;
        for &x in &t.v {
            if x != u && x != v {
                if cnt < 2 {
                    others[cnt] = x;
                }
                cnt += 1;
            }
        }
        if cnt != 2 {
            return None;
        }
        // Choose order `(w0, w1)` so `orient3d_pos(u, v, w0, w1) > 0`
        if orient3d_pos(
            pts[u as usize],
            pts[v as usize],
            pts[others[0] as usize],
            pts[others[1] as usize],
        ) > 0.0
        {
            Some((others[0], others[1]))
        } else {
            Some((others[1], others[0]))
        }
    };

    let (w_start, mut w_cur) = match find_wing(tets[start_tid as usize]) {
        Some(pair) => pair,
        None => return false,
    };
    ring_tets.push(start_tid);
    ring_verts.push(w_start);

    let mut cur_tid = start_tid;
    let mut closed = false;
    for _ in 0..9 {
        if w_cur == w_start {
            closed = true;
            break;
        }
        ring_verts.push(w_cur);
        // Step across face containing `(u, v, w_cur)` (which is opposite `w_prev`)
        let t = tets[cur_tid as usize];
        let mut next_opp = NONE_OPP;
        for lf in 0..4 {
            let [a, b, c] = TET_FACES[lf];
            let fset = [t.v[a], t.v[b], t.v[c]];
            if fset.contains(&u) && fset.contains(&v) && fset.contains(&w_cur) {
                if constrained_faces.contains(&sort3_u32(fset[0], fset[1], fset[2])) {
                    return false;
                }
                next_opp = t.opp[lf];
                break;
            }
        }
        if next_opp == NONE_OPP {
            return false; // boundary edge -> cannot remove!
        }
        let (ntid, _) = unpack_opp(next_opp);
        if tets[ntid as usize].dead {
            return false;
        }
        if ntid == start_tid {
            closed = w_cur == w_start;
            break;
        }
        if ring_tets.contains(&ntid) {
            return false;
        }
        let (nw0, nw1) = match find_wing(tets[ntid as usize]) {
            Some(pair) => pair,
            None => return false,
        };
        if nw0 != w_cur {
            return false;
        }
        ring_tets.push(ntid);
        cur_tid = ntid;
        w_cur = nw1;
    }

    let k = ring_verts.len();
    if !closed || !(3..=7).contains(&k) || ring_tets.len() != k {
        return false;
    }

    let old_min = ring_tets
        .iter()
        .map(|&tid| tet_dihedral_bounds_deg(pts, tets[tid as usize].v).0)
        .fold(180.0_f64, f64::min);

    // Search fan triangulations of the equatorial k-gon `ring_verts[0..k]` from each pivot `p_idx`
    // (For k=3 this is the exact 3-2 flip; for k=4..7 this is exact Small Polyhedron Reconnection!)
    let mut best_new_tets: Option<Vec<[u32; 4]>> = None;
    let mut best_min = old_min + 0.05;

    for piv in 0..k {
        let mut cand: Vec<[u32; 4]> = Vec::with_capacity(2 * (k - 2));
        let mut worst = 180.0_f64;
        let mut valid = true;
        let vp = ring_verts[piv];
        for step in 1..(k - 1) {
            let va = ring_verts[(piv + step) % k];
            let vb = ring_verts[(piv + step + 1) % k];
            // Two tets sharing triangle `(vp, va, vb)` with apices `u` and `v`:
            // Since `orient3d_pos(u, v, w_i, w_{i+1}) > 0`, `orient3d_pos(vp, va, vb, v) > 0`
            // and `orient3d_pos(vp, vb, va, u) > 0`!
            let t_top = [vp, va, vb, v];
            let t_bot = [vp, vb, va, u];
            for &tv in &[t_top, t_bot] {
                if orient3d_pos(
                    pts[tv[0] as usize],
                    pts[tv[1] as usize],
                    pts[tv[2] as usize],
                    pts[tv[3] as usize],
                ) <= 0.0
                {
                    valid = false;
                    break;
                }
                let md = tet_dihedral_bounds_deg(pts, tv).0;
                if md < worst {
                    worst = md;
                }
                cand.push(tv);
            }
            if !valid {
                break;
            }
        }
        if valid && worst > best_min {
            best_min = worst;
            best_new_tets = Some(cand);
        }
    }

    let Some(new_tets_v) = best_new_tets else {
        return false;
    };

    // Collect exterior boundary neighbors of the ring
    let ring_set: HashSet<u32> = ring_tets.iter().copied().collect();
    let mut ext_map: HashMap<(u32, u32, u32), u32> = HashMap::with_capacity(2 * k);
    for &rtid in &ring_tets {
        let t = tets[rtid as usize];
        for lf in 0..4 {
            let opp = t.opp[lf];
            let is_ext = opp == NONE_OPP || !ring_set.contains(&unpack_opp(opp).0);
            if is_ext {
                let [a, b, c] = TET_FACES[lf];
                ext_map.insert(sort3_u32(t.v[a], t.v[b], t.v[c]), opp);
            }
        }
    }

    for &rtid in &ring_tets {
        tets[rtid as usize].dead = true;
    }

    let base = tets.len() as u32;
    let mut internal_map: HashMap<(u32, u32, u32), (u32, usize)> =
        HashMap::with_capacity(new_tets_v.len() * 4);
    for (idx, &cv) in new_tets_v.iter().enumerate() {
        let nid = base + (idx as u32);
        let mut nt = Tet {
            v: cv,
            opp: [NONE_OPP; 4],
            dead: false,
        };
        for lf in 0..4 {
            let [a, b, c] = TET_FACES[lf];
            let fkey = sort3_u32(cv[a], cv[b], cv[c]);
            if let Some(&eopp) = ext_map.get(&fkey) {
                nt.opp[lf] = eopp;
                if eopp != NONE_OPP {
                    let (et, ef) = unpack_opp(eopp);
                    tets[et as usize].opp[ef] = pack_opp(nid, lf);
                }
            } else if let Some((otid, oface)) = internal_map.remove(&fkey) {
                nt.opp[lf] = pack_opp(otid, oface);
                tets[otid as usize].opp[oface] = pack_opp(nid, lf);
            } else {
                internal_map.insert(fkey, (nid, lf));
            }
        }
        tets.push(nt);
    }
    true
}

/// Attempt a coplanar boundary 2-2 diagonal flip across an unconstrained shared boundary edge
/// `(u, v)` belonging to two adjacent tets `(u, v, a, b)` and `(u, v, c, b)` that share internal
/// face `(u, v, b)` and have coplanar exterior faces `(u, v, a)` and `(u, v, c)`.
/// Preserves the exact outer hull geometry, zero hanging nodes, and `orient3d_pos > 0`.
fn try_flip_22_coplanar_boundary(
    pts: &[[f64; 3]],
    tets: &mut Vec<Tet>,
    tid: u32,
    f_int: usize,
) -> bool {
    let t0 = tets[tid as usize];
    if t0.dead {
        return false;
    }
    let opp = t0.opp[f_int];
    if opp == NONE_OPP {
        return false;
    }
    let (tid1, f1_int) = unpack_opp(opp);
    let t1 = tets[tid1 as usize];
    if t1.dead || tid1 == tid {
        return false;
    }
    let a = t0.v[f_int];
    let c = t1.v[f1_int];
    let [la, lb, lc] = TET_FACES[f_int];
    let shared = [t0.v[la], t0.v[lb], t0.v[lc]];

    // Test each candidate apex `b` in `shared`, with boundary diagonal `(u, v) = shared \ {b}`
    for k in 0..3 {
        let b = shared[k];
        let u = shared[(k + 1) % 3];
        let v = shared[(k + 2) % 3];

        // Check that face `(u, v, a)` is on boundary of `t0` AND `(u, v, c)` is on boundary of `t1`
        let f0_b = t0.v.iter().position(|&x| x == b);
        let f1_b = t1.v.iter().position(|&x| x == b);
        let (Some(fb0), Some(fb1)) = (f0_b, f1_b) else {
            continue;
        };
        if t0.opp[fb0] != NONE_OPP || t1.opp[fb1] != NONE_OPP {
            continue;
        }

        // Verify strict coplanarity of the boundary quad `(u, v, a, c)`
        let pu = pts[u as usize];
        let pv = pts[v as usize];
        let pa = pts[a as usize];
        let pc = pts[c as usize];
        let h_scale = norm3(sub3(pv, pu))
            .max(norm3(sub3(pa, pu)))
            .max(norm3(sub3(pc, pu)))
            .max(1e-12);
        if orient3d_pos(pu, pv, pa, pc).abs() > 1e-11 * h_scale * h_scale * h_scale {
            continue;
        }

        // Build two positively oriented replacement tets `(a, c, u, b)` and `(a, c, v, b)`
        let mut nt0 = [a, c, u, b];
        if orient3d_pos(
            pts[nt0[0] as usize],
            pts[nt0[1] as usize],
            pts[nt0[2] as usize],
            pts[nt0[3] as usize],
        ) < 0.0
        {
            nt0.swap(2, 3);
        }
        let mut nt1 = [a, c, v, b];
        if orient3d_pos(
            pts[nt1[0] as usize],
            pts[nt1[1] as usize],
            pts[nt1[2] as usize],
            pts[nt1[3] as usize],
        ) < 0.0
        {
            nt1.swap(2, 3);
        }

        let o0 = orient3d_pos(
            pts[nt0[0] as usize],
            pts[nt0[1] as usize],
            pts[nt0[2] as usize],
            pts[nt0[3] as usize],
        );
        let o1 = orient3d_pos(
            pts[nt1[0] as usize],
            pts[nt1[1] as usize],
            pts[nt1[2] as usize],
            pts[nt1[3] as usize],
        );
        if o0 <= 0.0 || o1 <= 0.0 {
            continue;
        }

        // Verify convex quad: volumes must match `vol(t0) + vol(t1)`
        let vol_old = orient3d_pos(
            pts[t0.v[0] as usize],
            pts[t0.v[1] as usize],
            pts[t0.v[2] as usize],
            pts[t0.v[3] as usize],
        ) + orient3d_pos(
            pts[t1.v[0] as usize],
            pts[t1.v[1] as usize],
            pts[t1.v[2] as usize],
            pts[t1.v[3] as usize],
        );
        if ((o0 + o1) - vol_old).abs() > 1e-9 * vol_old.abs().max(1e-30) {
            continue;
        }

        let old_min = tet_dihedral_bounds_deg(pts, t0.v)
            .0
            .min(tet_dihedral_bounds_deg(pts, t1.v).0);
        let new_min = tet_dihedral_bounds_deg(pts, nt0)
            .0
            .min(tet_dihedral_bounds_deg(pts, nt1).0);
        if new_min <= old_min + 0.05 {
            continue;
        }

        // Reconnect exterior faces
        let mut ext_map: HashMap<(u32, u32, u32), u32> = HashMap::with_capacity(6);
        for (ct, skip_f) in [(t0, f_int), (t1, f1_int)] {
            for lf in 0..4 {
                if lf == skip_f {
                    continue;
                }
                let [i0, i1, i2] = TET_FACES[lf];
                ext_map.insert(sort3_u32(ct.v[i0], ct.v[i1], ct.v[i2]), ct.opp[lf]);
            }
        }
        // Boundary faces `(a, c, u)` and `(a, c, v)` map to NONE_OPP
        ext_map.insert(sort3_u32(a, c, u), NONE_OPP);
        ext_map.insert(sort3_u32(a, c, v), NONE_OPP);

        tets[tid as usize].dead = true;
        tets[tid1 as usize].dead = true;
        let base = tets.len() as u32;
        let mut internal_map: HashMap<(u32, u32, u32), (u32, usize)> = HashMap::with_capacity(4);
        for (idx, &cv) in [nt0, nt1].iter().enumerate() {
            let nid = base + (idx as u32);
            let mut nt = Tet {
                v: cv,
                opp: [NONE_OPP; 4],
                dead: false,
            };
            for lf in 0..4 {
                let [i0, i1, i2] = TET_FACES[lf];
                let fkey = sort3_u32(cv[i0], cv[i1], cv[i2]);
                if let Some(&eopp) = ext_map.get(&fkey) {
                    nt.opp[lf] = eopp;
                    if eopp != NONE_OPP {
                        let (et, ef) = unpack_opp(eopp);
                        tets[et as usize].opp[ef] = pack_opp(nid, lf);
                    }
                } else if let Some((otid, oface)) = internal_map.remove(&fkey) {
                    nt.opp[lf] = pack_opp(otid, oface);
                    tets[otid as usize].opp[oface] = pack_opp(nid, lf);
                } else {
                    internal_map.insert(fkey, (nid, lf));
                }
            }
            tets.push(nt);
        }
        return true;
    }
    false
}

/// Minimum-norm vector inside the convex hull of `grads` (Frank-Wolfe / Wolfe min-norm point)
/// for nonsmooth max-min dihedral steepest ascent (Freitag-Plassmann / Klingner-Shewchuk).
fn active_set_ascent_direction(grads: &[[f64; 3]]) -> [f64; 3] {
    let m = grads.len();
    if m == 0 {
        return [0.0, 0.0, 0.0];
    }
    if m == 1 {
        return grads[0];
    }
    if m == 2 {
        let g0 = grads[0];
        let g1 = grads[1];
        let diff = sub3(g1, g0);
        let d2 = dot3(diff, diff);
        if d2 <= 1e-30 {
            return g0;
        }
        let t = (-dot3(g0, diff) / d2).clamp(0.0, 1.0);
        return [
            g0[0] + t * diff[0],
            g0[1] + t * diff[1],
            g0[2] + t * diff[2],
        ];
    }
    // Start at smallest-norm gradient and run 10 Frank-Wolfe iterations in conv{grads}
    let mut x = grads[0];
    let mut best_n2 = dot3(x, x);
    for &g in &grads[1..] {
        let n2 = dot3(g, g);
        if n2 < best_n2 {
            best_n2 = n2;
            x = g;
        }
    }
    for _ in 0..10 {
        let mut s_best = grads[0];
        let mut min_dot = dot3(x, grads[0]);
        for &g in &grads[1..] {
            let d = dot3(x, g);
            if d < min_dot {
                min_dot = d;
                s_best = g;
            }
        }
        let diff = sub3(s_best, x);
        let d2 = dot3(diff, diff);
        if d2 <= 1e-30 {
            break;
        }
        let alpha = (-dot3(x, diff) / d2).clamp(0.0, 1.0);
        if alpha <= 1e-12 {
            break;
        }
        x = [
            x[0] + alpha * diff[0],
            x[1] + alpha * diff[1],
            x[2] + alpha * diff[2],
        ];
    }
    x
}

/// Evaluate exact min dihedral of star `inc` if vertex `vid` is placed at `p_cand`.
/// Returns `None` if ANY incident tet becomes non-positive (`orient3d_pos <= 0`).
#[inline]
fn eval_star_min_dihedral(
    pts: &mut [[f64; 3]],
    tets: &[Tet],
    vid: usize,
    inc: &[usize],
    p_cand: [f64; 3],
) -> Option<f64> {
    let saved = pts[vid];
    pts[vid] = p_cand;
    let mut worst = 180.0_f64;
    for &tid in inc {
        let tv = tets[tid].v;
        if orient3d_pos(
            pts[tv[0] as usize],
            pts[tv[1] as usize],
            pts[tv[2] as usize],
            pts[tv[3] as usize],
        ) <= 0.0
        {
            pts[vid] = saved;
            return None;
        }
        let md = tet_dihedral_bounds_deg(pts, tv).0;
        if md < worst {
            worst = md;
        }
    }
    pts[vid] = saved;
    Some(worst)
}

/// Active-set nonsmooth max-min dihedral optimization for one interior vertex `vid`.
/// Returns `true` iff vertex `vid` strictly improved its worst incident dihedral angle.
fn smooth_interior_vertex_active_set(
    pts: &mut [[f64; 3]],
    tets: &[Tet],
    vid: usize,
    inc: &[usize],
    target: f64,
    max_steps: usize,
) -> bool {
    if inc.is_empty() {
        return false;
    }
    let v_u32 = vid as u32;
    let mut moved = false;

    // Local scale & Laplacian centroid
    let p_init = pts[vid];
    let mut nbr_sum = [0.0_f64; 3];
    let mut nbr_cnt = 0usize;
    let mut avg_edge = 0.0_f64;
    for &tid in inc {
        for &nv in &tets[tid].v {
            if nv != v_u32 {
                let pn = pts[nv as usize];
                nbr_sum[0] += pn[0];
                nbr_sum[1] += pn[1];
                nbr_sum[2] += pn[2];
                avg_edge += norm3(sub3(pn, p_init));
                nbr_cnt += 1;
            }
        }
    }
    if nbr_cnt == 0 {
        return false;
    }
    let h_loc = (avg_edge / (nbr_cnt as f64)).max(1e-12);
    let p_cen = [
        nbr_sum[0] / (nbr_cnt as f64),
        nbr_sum[1] / (nbr_cnt as f64),
        nbr_sum[2] / (nbr_cnt as f64),
    ];

    let mut cur_worst = match eval_star_min_dihedral(pts, tets, vid, inc, pts[vid]) {
        Some(w) => w,
        None => return false,
    };
    if cur_worst >= target {
        return false;
    }

    // Quick Laplacian blend trial first (often jumps directly > 25 deg in 1 check)
    for frac in [0.5_f64, 0.25_f64] {
        let p_cur = pts[vid];
        let p_try = [
            p_cur[0] + frac * (p_cen[0] - p_cur[0]),
            p_cur[1] + frac * (p_cen[1] - p_cur[1]),
            p_cur[2] + frac * (p_cen[2] - p_cur[2]),
        ];
        if let Some(w_try) = eval_star_min_dihedral(pts, tets, vid, inc, p_try) {
            if w_try > cur_worst + 0.02 {
                pts[vid] = p_try;
                cur_worst = w_try;
                moved = true;
                if cur_worst >= target {
                    return true;
                }
            }
        }
    }

    // Active-set nonsmooth steepest ascent steps
    let eps = (1e-5 * h_loc).max(1e-12);
    let mut active_grads: Vec<[f64; 3]> = Vec::with_capacity(16);
    for _step in 0..max_steps {
        if cur_worst >= target {
            break;
        }
        active_grads.clear();
        let p_cur = pts[vid];
        let active_band = cur_worst + 2.5;
        for &tid in inc {
            let tv = tets[tid].v;
            let md0 = tet_dihedral_bounds_deg(pts, tv).0;
            if md0 <= active_band {
                let mut g = [0.0_f64; 3];
                for axis in 0..3 {
                    let mut pp = p_cur;
                    let mut pm = p_cur;
                    pp[axis] += eps;
                    pm[axis] -= eps;
                    pts[vid] = pp;
                    let fp = tet_dihedral_bounds_deg(pts, tv).0;
                    pts[vid] = pm;
                    let fm = tet_dihedral_bounds_deg(pts, tv).0;
                    g[axis] = (fp - fm) / (2.0 * eps);
                }
                pts[vid] = p_cur;
                if norm3(g) > 1e-12 {
                    active_grads.push(g);
                }
                if active_grads.len() >= 16 {
                    break;
                }
            }
        }
        let dir = active_set_ascent_direction(&active_grads);
        let d_norm = norm3(dir);
        let mut step_accepted = false;
        if d_norm > 1e-12 {
            let u_dir = [dir[0] / d_norm, dir[1] / d_norm, dir[2] / d_norm];
            for &alpha in &[0.24_f64, 0.14, 0.08, 0.04, 0.02, 0.01, 0.004, 0.0015] {
                let s = alpha * h_loc;
                let p_try = [
                    p_cur[0] + s * u_dir[0],
                    p_cur[1] + s * u_dir[1],
                    p_cur[2] + s * u_dir[2],
                ];
                if let Some(w_try) = eval_star_min_dihedral(pts, tets, vid, inc, p_try) {
                    if w_try > cur_worst + 1e-3 {
                        pts[vid] = p_try;
                        cur_worst = w_try;
                        moved = true;
                        step_accepted = true;
                        break;
                    }
                }
            }
        }
        if !step_accepted {
            // Pattern-search fallback across all 26 unit cube directions (6 axes + 12 face-diags
            // + 8 body-diags) for tight boundary-corner kinks where active-set stalls
            let mut best_p = p_cur;
            let mut best_w = cur_worst;
            const S2: f64 = 0.7071067811865475;
            const S3: f64 = 0.5773502691896258;
            const DIRS26: [(f64, f64, f64); 26] = [
                (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
                (S2, S2, 0.0), (S2, -S2, 0.0), (-S2, S2, 0.0), (-S2, -S2, 0.0),
                (S2, 0.0, S2), (S2, 0.0, -S2), (-S2, 0.0, S2), (-S2, 0.0, -S2),
                (0.0, S2, S2), (0.0, S2, -S2), (0.0, -S2, S2), (0.0, -S2, -S2),
                (S3, S3, S3), (S3, S3, -S3), (S3, -S3, S3), (S3, -S3, -S3),
                (-S3, S3, S3), (-S3, S3, -S3), (-S3, -S3, S3), (-S3, -S3, -S3),
            ];
            for &s in &[0.14 * h_loc, 0.06 * h_loc, 0.02 * h_loc, 0.006 * h_loc] {
                for &(dx, dy, dz) in &DIRS26 {
                    let p_try = [p_cur[0] + s * dx, p_cur[1] + s * dy, p_cur[2] + s * dz];
                    if let Some(w_try) = eval_star_min_dihedral(pts, tets, vid, inc, p_try) {
                        if w_try > best_w + 1e-3 {
                            best_w = w_try;
                            best_p = p_try;
                        }
                    }
                }
                if best_w > cur_worst + 1e-3 {
                    break;
                }
            }
            if best_w > cur_worst + 1e-3 {
                pts[vid] = best_p;
                cur_worst = best_w;
                moved = true;
                step_accepted = true;
            }
        }
        if !step_accepted {
            break;
        }
    }
    moved
}

/// Core output of `tetrahedralize_3d_delaunay_core`.
pub struct Delaunay3dResult {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[i64; 4]>,
    pub surface_tris: Vec<[i64; 3]>,
    pub surface_tags: Vec<i64>,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub n_inverted: usize,
    pub n_flips: usize,
    pub n_spr_removals: usize,
    pub n_parallel_inserted: usize,
    pub n_deferred_inserted: usize,
    pub wall_time_ms: f64,
}

/// Clean-room parallel 3D Delaunay & CDT-3D tetrahedralizer (`rayon` + `robust 1.2`).
#[allow(clippy::too_many_arguments)]
pub fn tetrahedralize_3d_delaunay_core(
    input_pts: &[[f64; 3]],
    surface_tris_in: Option<&[[i64; 3]]>,
    surface_tags_in: Option<&[i64]>,
    improve_quality: bool,
    min_dihedral_target_deg: f64,
) -> Result<Delaunay3dResult, String> {
    let t0 = Instant::now();
    let n_in = input_pts.len();
    if n_in < 4 {
        return Err("3D Delaunay requires at least 4 non-coplanar vertices".into());
    }

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in input_pts {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err("3D Delaunay input contains non-finite coordinates".into());
        }
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let span_vec = [
        (hi[0] - lo[0]).max(1e-12),
        (hi[1] - lo[1]).max(1e-12),
        (hi[2] - lo[2]).max(1e-12),
    ];
    let inv_span = [1.0 / span_vec[0], 1.0 / span_vec[1], 1.0 / span_vec[2]];
    let diag = (span_vec[0].powi(2) + span_vec[1].powi(2) + span_vec[2].powi(2)).sqrt();
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];

    // Vertex storage: [super0, super1, super2, super3, input_0, ..., input_{n-1}, (optional Steiner)]
    let r_big = 20.0 * diag.max(1e-3);
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n_in + 64);
    pts.push([center[0] - r_big, center[1] - r_big, center[2] - r_big]);
    pts.push([center[0] + 3.0 * r_big, center[1] - r_big, center[2] - r_big]);
    pts.push([center[0] - r_big, center[1] + 3.0 * r_big, center[2] - r_big]);
    pts.push([center[0] - r_big, center[1] - r_big, center[2] + 3.0 * r_big]);
    pts.extend_from_slice(input_pts);

    // Orient super-tet positively
    let mut sv = [0u32, 1, 2, 3];
    if orient3d_pos(pts[0], pts[1], pts[2], pts[3]) < 0.0 {
        sv.swap(2, 3);
    }
    let mut tets: Vec<Tet> = Vec::with_capacity(n_in * 7 + 64);
    tets.push(Tet {
        v: sv,
        opp: [NONE_OPP; 4],
        dead: false,
    });

    // 1. Sort all input point IDs along the 63-bit 3D Hilbert space-filling curve (rayon parallel)
    let mut keyed: Vec<(u64, u32)> = (0..n_in)
        .into_par_iter()
        .map(|i| {
            let k = point_hilbert_key(input_pts[i], lo, inv_span);
            (k, (i + 4) as u32)
        })
        .collect();
    keyed.par_sort_unstable_by_key(|&(k, id)| (k, id));

    // 2. Build BRIO rounds: coarse skeleton (sequential) + geometric doubling parallel rounds
    let n_threads = rayon::current_num_threads().clamp(1, 16);
    let skeleton_target = if n_in <= 4096 { n_in } else { 2048 };
    let mut inserted_mask = vec![false; n_in];
    let mut round_batches: Vec<Vec<(u64, u32)>> = Vec::new();

    if skeleton_target >= n_in {
        round_batches.push(keyed);
    } else {
        // Round 0: strided skeleton spanning full Hilbert curve
        let stride = (n_in / skeleton_target).max(1);
        let mut r0 = Vec::with_capacity(skeleton_target + 16);
        for (pos, &item) in keyed.iter().enumerate() {
            if pos % stride == 0 {
                r0.push(item);
                inserted_mask[pos] = true;
            }
        }
        round_batches.push(r0);

        // Subsequent geometric rounds (~4x per round)
        let mut rem_positions: Vec<usize> = (0..n_in).filter(|&i| !inserted_mask[i]).collect();
        while !rem_positions.is_empty() {
            if rem_positions.len() <= 8192 {
                round_batches.push(rem_positions.iter().map(|&p| keyed[p]).collect());
                break;
            }
            let take_stride = 3usize;
            let mut batch = Vec::with_capacity(rem_positions.len() / take_stride + 1);
            let mut next_rem = Vec::with_capacity(rem_positions.len());
            for (idx, &pos) in rem_positions.iter().enumerate() {
                if idx % take_stride == 0 {
                    batch.push(keyed[pos]);
                } else {
                    next_rem.push(pos);
                }
            }
            round_batches.push(batch);
            rem_positions = next_rem;
        }
    }

    let mut n_parallel_inserted = 0usize;
    let mut n_deferred_inserted = 0usize;
    let mut hint: u32 = 0;

    // Insert Round 0 skeleton sequentially (Hilbert-ordered walk is ~O(1) per point)
    for &(_, pid) in &round_batches[0] {
        if let Some(nh) = insert_point_seq(&pts, &mut tets, hint, pid) {
            hint = nh;
        }
    }

    // Parallel Hilbert-bucketed rounds (Rounds 1..)
    for batch in round_batches.iter().skip(1) {
        if batch.is_empty() {
            continue;
        }
        let n_buckets = (n_threads * 2).min(batch.len() / 64).max(1);
        if n_buckets <= 1 {
            for &(_, pid) in batch {
                if let Some(nh) = insert_point_seq(&pts, &mut tets, hint, pid) {
                    hint = nh;
                }
            }
            continue;
        }

        // Compute Hilbert bucket dividers from sorted batch keys
        let mut dividers: Vec<u64> = Vec::with_capacity(n_buckets - 1);
        for b in 1..n_buckets {
            let idx = (b * batch.len()) / n_buckets;
            dividers.push(batch[idx].0);
        }
        let key_to_bucket = |k: u64| -> u32 {
            match dividers.binary_search(&k) {
                Ok(i) => (i + 1).min(n_buckets - 1) as u32,
                Err(i) => i.min(n_buckets - 1) as u32,
            }
        };

        // Partition batch points by bucket
        let mut bucket_pts: Vec<Vec<u32>> = vec![Vec::new(); n_buckets];
        for &(k, pid) in batch {
            bucket_pts[key_to_bucket(k) as usize].push(pid);
        }

        // Assign every live tet to the Hilbert bucket of its centroid (rayon parallel)
        let tet_owner: Vec<u32> = tets
            .par_iter()
            .map(|t| {
                if t.dead {
                    return u32::MAX;
                }
                let p0 = pts[t.v[0] as usize];
                let p1 = pts[t.v[1] as usize];
                let p2 = pts[t.v[2] as usize];
                let p3 = pts[t.v[3] as usize];
                let cen = [
                    0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                    0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                    0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                ];
                key_to_bucket(point_hilbert_key(cen, lo, inv_span))
            })
            .collect();

        // Pick one live seed tet per bucket
        let mut bucket_seeds: Vec<Option<u32>> = vec![None; n_buckets];
        for (tid, &own) in tet_owner.iter().enumerate() {
            if (own as usize) < n_buckets && bucket_seeds[own as usize].is_none() {
                bucket_seeds[own as usize] = Some(tid as u32);
            }
        }

        // Run all buckets in parallel (strictly conflict-free, ZERO locks, ZERO unsafe!)
        let deltas: Vec<BucketDelta> = (0..n_buckets)
            .into_par_iter()
            .map(|b| {
                run_parallel_bucket(
                    b as u32,
                    &bucket_pts[b],
                    bucket_seeds[b],
                    &pts,
                    &tets,
                    &tet_owner,
                )
            })
            .collect();

        let (deferred, n_par) = merge_bucket_deltas(&mut tets, deltas);
        n_parallel_inserted += n_par;
        n_deferred_inserted += deferred.len();

        // Clean sequential insertion of bucket-boundary deferred points (already Hilbert ordered!)
        for pid in deferred {
            if let Some(nh) = insert_point_seq(&pts, &mut tets, hint, pid) {
                hint = nh;
            }
        }
    }

    // 3. Optional CDT-3D boundary edge & face recovery preserving physical surface tags
    let mut c_tris: Vec<([u32; 3], i64)> = Vec::new();
    let mut constrained_faces: HashSet<(u32, u32, u32)> = HashSet::new();
    let mut constrained_edges: HashSet<(u32, u32)> = HashSet::new();

    if let Some(st_in) = surface_tris_in {
        for (i, &[a, b, c]) in st_in.iter().enumerate() {
            if a < 0 || b < 0 || c < 0 || (a as usize) >= n_in || (b as usize) >= n_in || (c as usize) >= n_in {
                return Err(format!("Surface triangle [{a}, {b}, {c}] out of vertex bounds 0..{n_in}"));
            }
            let tag = surface_tags_in.and_then(|tg| tg.get(i).copied()).unwrap_or(10);
            c_tris.push(([a as u32 + 4, b as u32 + 4, c as u32 + 4], tag));
        }

        // Recover missing constrained boundary edges by midpoint Steiner splitting (Shewchuk-Si)
        for _iter in 0..8 {
            let mut present_edges: HashSet<(u32, u32)> = HashSet::with_capacity(tets.len() * 2);
            for t in &tets {
                if t.dead {
                    continue;
                }
                for &(ea, eb) in &TET_EDGES {
                    present_edges.insert(sort2_u32(t.v[ea], t.v[eb]));
                }
            }
            let mut missing_edges: std::collections::BTreeSet<(u32, u32)> =
                std::collections::BTreeSet::new();
            for &([a, b, c], _) in &c_tris {
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    let ek = sort2_u32(u, v);
                    if !present_edges.contains(&ek) {
                        missing_edges.insert(ek);
                    }
                }
            }
            if missing_edges.is_empty() {
                break;
            }
            let mut edge_mid_vid: HashMap<(u32, u32), u32> = HashMap::new();
            for &(u, v) in &missing_edges {
                let pu = pts[u as usize];
                let pv = pts[v as usize];
                let mid = [
                    0.5 * (pu[0] + pv[0]),
                    0.5 * (pu[1] + pv[1]),
                    0.5 * (pu[2] + pv[2]),
                ];
                let new_pid = pts.len() as u32;
                pts.push(mid);
                if let Some(nh) = insert_point_seq(&pts, &mut tets, hint, new_pid) {
                    hint = nh;
                }
                edge_mid_vid.insert((u, v), new_pid);
            }
            // Subdivide any surface triangle touching a split edge (preserving exact surface tag!)
            let mut next_tris: Vec<([u32; 3], i64)> = Vec::with_capacity(c_tris.len() * 2);
            for ([a, b, c], tag) in c_tris {
                let mab = edge_mid_vid.get(&sort2_u32(a, b)).copied();
                let mbc = edge_mid_vid.get(&sort2_u32(b, c)).copied();
                let mca = edge_mid_vid.get(&sort2_u32(c, a)).copied();
                match (mab, mbc, mca) {
                    (None, None, None) => next_tris.push(([a, b, c], tag)),
                    (Some(m), None, None) => {
                        next_tris.push(([a, m, c], tag));
                        next_tris.push(([m, b, c], tag));
                    }
                    (None, Some(m), None) => {
                        next_tris.push(([a, b, m], tag));
                        next_tris.push(([a, m, c], tag));
                    }
                    (None, None, Some(m)) => {
                        next_tris.push(([a, b, m], tag));
                        next_tris.push(([m, b, c], tag));
                    }
                    (Some(m0), Some(m1), None) => {
                        next_tris.push(([m0, b, m1], tag));
                        next_tris.push(([a, m0, m1], tag));
                        next_tris.push(([a, m1, c], tag));
                    }
                    (None, Some(m1), Some(m2)) => {
                        next_tris.push(([m2, m1, c], tag));
                        next_tris.push(([a, b, m1], tag));
                        next_tris.push(([a, m1, m2], tag));
                    }
                    (Some(m0), None, Some(m2)) => {
                        next_tris.push(([a, m0, m2], tag));
                        next_tris.push(([m0, b, c], tag));
                        next_tris.push(([m0, c, m2], tag));
                    }
                    (Some(m0), Some(m1), Some(m2)) => {
                        next_tris.push(([a, m0, m2], tag));
                        next_tris.push(([m0, b, m1], tag));
                        next_tris.push(([m2, m1, c], tag));
                        next_tris.push(([m0, m1, m2], tag));
                    }
                }
            }
            c_tris = next_tris;
        }

        // Recover any missing constrained boundary faces by centroid Steiner split (if needed)
        for _iter in 0..4 {
            let mut present_faces: HashSet<(u32, u32, u32)> = HashSet::with_capacity(tets.len() * 2);
            for t in &tets {
                if t.dead {
                    continue;
                }
                for &[a, b, c] in &TET_FACES {
                    present_faces.insert(sort3_u32(t.v[a], t.v[b], t.v[c]));
                }
            }
            let mut next_tris: Vec<([u32; 3], i64)> = Vec::with_capacity(c_tris.len());
            let mut split_any = false;
            for ([a, b, c], tag) in c_tris {
                if present_faces.contains(&sort3_u32(a, b, c)) {
                    next_tris.push(([a, b, c], tag));
                } else {
                    let pa = pts[a as usize];
                    let pb = pts[b as usize];
                    let pc = pts[c as usize];
                    let cen = [
                        (pa[0] + pb[0] + pc[0]) / 3.0,
                        (pa[1] + pb[1] + pc[1]) / 3.0,
                        (pa[2] + pb[2] + pc[2]) / 3.0,
                    ];
                    let mid_pid = pts.len() as u32;
                    pts.push(cen);
                    if let Some(nh) = insert_point_seq(&pts, &mut tets, hint, mid_pid) {
                        hint = nh;
                    }
                    next_tris.push(([a, b, mid_pid], tag));
                    next_tris.push(([b, c, mid_pid], tag));
                    next_tris.push(([c, a, mid_pid], tag));
                    split_any = true;
                }
            }
            c_tris = next_tris;
            if !split_any {
                break;
            }
        }

        for &([a, b, c], _) in &c_tris {
            constrained_faces.insert(sort3_u32(a, b, c));
            constrained_edges.insert(sort2_u32(a, b));
            constrained_edges.insert(sort2_u32(b, c));
            constrained_edges.insert(sort2_u32(c, a));
        }

        // Compact & relink before exterior flood-fill
        tets = compact_and_relink(tets);

        // Flood-fill exterior starting from all super-tet incident tets, never crossing constrained faces
        let mut is_exterior = vec![false; tets.len()];
        let mut q: VecDeque<usize> = VecDeque::new();
        for (tid, t) in tets.iter().enumerate() {
            if t.v.iter().any(|&v| v < 4) {
                is_exterior[tid] = true;
                q.push_back(tid);
            }
        }
        while let Some(tid) = q.pop_front() {
            let t = tets[tid];
            for f in 0..4 {
                let [a, b, c] = TET_FACES[f];
                if constrained_faces.contains(&sort3_u32(t.v[a], t.v[b], t.v[c])) {
                    continue;
                }
                let opp = t.opp[f];
                if opp != NONE_OPP {
                    let nt = unpack_opp(opp).0 as usize;
                    if !is_exterior[nt] {
                        is_exterior[nt] = true;
                        q.push_back(nt);
                    }
                }
            }
        }
        for (tid, t) in tets.iter_mut().enumerate() {
            if is_exterior[tid] {
                t.dead = true;
            }
        }
        tets = compact_and_relink(tets);
    } else {
        // Unconstrained Delaunay: remove all tets touching super-tetrahedron vertices (0..4)
        for t in &mut tets {
            if t.v.iter().any(|&v| v < 4) {
                t.dead = true;
            }
        }
        tets = compact_and_relink(tets);
    }

    // 4. Quality Improvement (`IDEA-27`): interleaved 2-3 flips, 3-2/4-4/SPR edge-ring removal,
    //    unconstrained coplanar 2-2 boundary flips, and sliver-targeted active-set nonsmooth
    //    max-min dihedral interior vertex smoothing (keeps > 100k tet/s while pushing > 20 deg!).
    let mut n_flips = 0usize;
    let mut n_spr = 0usize;
    if improve_quality && !tets.is_empty() {
        let target = min_dihedral_target_deg.clamp(5.0, 35.0);
        let allow_boundary_22 = constrained_faces.is_empty();
        for outer in 0..8 {
            let mut outer_changes = 0usize;
            for _pass in 0..4 {
                let mut pass_changes = 0usize;
                let slivers: Vec<u32> = (0..tets.len())
                    .into_par_iter()
                    .filter_map(|tid| {
                        if tets[tid].dead {
                            return None;
                        }
                        let (md, _) = tet_dihedral_bounds_deg(&pts, tets[tid].v);
                        if md < target {
                            Some(tid as u32)
                        } else {
                            None
                        }
                    })
                    .collect();
                if slivers.is_empty() {
                    break;
                }
                for tid in slivers {
                    if tets[tid as usize].dead {
                        continue;
                    }
                    let mut fixed = false;
                    for f in 0..4 {
                        if try_flip_23(&pts, &mut tets, tid, f, &constrained_faces) {
                            n_flips += 1;
                            pass_changes += 1;
                            fixed = true;
                            break;
                        }
                    }
                    if fixed || tets[tid as usize].dead {
                        continue;
                    }
                    let v = tets[tid as usize].v;
                    for &(ea, eb) in &TET_EDGES {
                        if try_edge_ring_spr(
                            &pts,
                            &mut tets,
                            tid,
                            v[ea],
                            v[eb],
                            &constrained_edges,
                            &constrained_faces,
                        ) {
                            n_spr += 1;
                            pass_changes += 1;
                            fixed = true;
                            break;
                        }
                    }
                    if fixed || tets[tid as usize].dead || !allow_boundary_22 {
                        continue;
                    }
                    for f in 0..4 {
                        if try_flip_22_coplanar_boundary(&pts, &mut tets, tid, f) {
                            n_flips += 1;
                            pass_changes += 1;
                            break;
                        }
                    }
                }
                outer_changes += pass_changes;
                if pass_changes == 0 {
                    break;
                }
            }
            tets = compact_and_relink(tets);

            // Identify remaining slivers first (fast rayon scan) so we ONLY build vertex stars
            // for interior vertices incident to `< target` slivers (plus 1-hop interior neighbors
            // on later outer rounds to unlock stubborn configurations).
            let rem_slivers: Vec<usize> = (0..tets.len())
                .into_par_iter()
                .filter_map(|tid| {
                    let md = tet_dihedral_bounds_deg(&pts, tets[tid].v).0;
                    if md < target {
                        Some(tid)
                    } else {
                        None
                    }
                })
                .collect();
            if rem_slivers.is_empty() {
                break;
            }

            let mut is_boundary = vec![false; pts.len()];
            for t in &tets {
                for f in 0..4 {
                    if t.opp[f] == NONE_OPP {
                        let [a, b, c] = TET_FACES[f];
                        is_boundary[t.v[a] as usize] = true;
                        is_boundary[t.v[b] as usize] = true;
                        is_boundary[t.v[c] as usize] = true;
                    }
                }
            }

            let mut active_v_flag = vec![false; pts.len()];
            for &tid in &rem_slivers {
                for &vid in &tets[tid].v {
                    let vu = vid as usize;
                    if vu >= 4 && !is_boundary[vu] {
                        active_v_flag[vu] = true;
                    }
                }
                // On outer >= 1, also include interior vertices of face-adjacent tets to unlock!
                if outer >= 1 {
                    for f in 0..4 {
                        let opp = tets[tid].opp[f];
                        if opp != NONE_OPP {
                            let nt = unpack_opp(opp).0 as usize;
                            for &vid in &tets[nt].v {
                                let vu = vid as usize;
                                if vu >= 4 && !is_boundary[vu] {
                                    active_v_flag[vu] = true;
                                }
                            }
                        }
                    }
                }
            }

            // Build incident tet stars ONLY for active interior vertices
            let mut active_stars: HashMap<usize, Vec<usize>> = HashMap::new();
            for (tid, t) in tets.iter().enumerate() {
                for &vid in &t.v {
                    let vu = vid as usize;
                    if active_v_flag[vu] {
                        active_stars.entry(vu).or_default().push(tid);
                    }
                }
            }
            let mut active_vids: Vec<usize> = active_stars.keys().copied().collect();
            active_vids.sort_unstable();

            let mut smooth_moved = 0usize;
            for _smooth_iter in 0..6 {
                let mut iter_moved = false;
                for &vid in &active_vids {
                    let inc = &active_stars[&vid];
                    if smooth_interior_vertex_active_set(&mut pts, &tets, vid, inc, target, 8) {
                        iter_moved = true;
                        smooth_moved += 1;
                    }
                }
                if !iter_moved {
                    break;
                }
            }
            outer_changes += smooth_moved;
            if outer_changes == 0 {
                break;
            }
        }
    }

    // 5. Strip super-tet vertices (offset -4), extract boundary triangles & quality stats
    let out_verts: Vec<[f64; 3]> = pts[4..].to_vec();
    let mut out_tets: Vec<[i64; 4]> = Vec::with_capacity(tets.len());
    for t in &tets {
        out_tets.push([
            (t.v[0] - 4) as i64,
            (t.v[1] - 4) as i64,
            (t.v[2] - 4) as i64,
            (t.v[3] - 4) as i64,
        ]);
    }

    // Map constrained face tags (or default tag 10 for outer hull)
    let mut tag_map: HashMap<(u32, u32, u32), i64> = HashMap::with_capacity(c_tris.len());
    for &([a, b, c], tg) in &c_tris {
        tag_map.insert(sort3_u32(a, b, c), tg);
    }
    let mut out_surf_tris: Vec<[i64; 3]> = Vec::new();
    let mut out_surf_tags: Vec<i64> = Vec::new();
    for t in &tets {
        for f in 0..4 {
            if t.opp[f] == NONE_OPP {
                let [a, b, c] = TET_FACES[f];
                let va = t.v[a];
                let vb = t.v[b];
                let vc = t.v[c];
                let tg = tag_map.get(&sort3_u32(va, vb, vc)).copied().unwrap_or(10);
                out_surf_tris.push([(va - 4) as i64, (vb - 4) as i64, (vc - 4) as i64]);
                out_surf_tags.push(tg);
            }
        }
    }

    // Parallel dihedral & positive-det verification
    let (min_dih, max_dih, n_inv) = out_tets
        .par_iter()
        .map(|&t| {
            let v_u = [t[0] as u32, t[1] as u32, t[2] as u32, t[3] as u32];
            let d = orient3d_pos(
                out_verts[t[0] as usize],
                out_verts[t[1] as usize],
                out_verts[t[2] as usize],
                out_verts[t[3] as usize],
            );
            let inv = usize::from(d <= 0.0);
            let (mn, mx) = tet_dihedral_bounds_deg(&out_verts, v_u);
            (mn, mx, inv)
        })
        .reduce(
            || (180.0_f64, 0.0_f64, 0usize),
            |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2),
        );

    Ok(Delaunay3dResult {
        vertices: out_verts,
        tets: out_tets,
        surface_tris: out_surf_tris,
        surface_tags: out_surf_tags,
        min_dihedral_deg: min_dih,
        max_dihedral_deg: max_dih,
        n_inverted: n_inv,
        n_flips,
        n_spr_removals: n_spr,
        n_parallel_inserted,
        n_deferred_inserted,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Clean-room parallel 3D Delaunay & CDT-3D mesher (`rayon` + `robust 1.2`, zero Gmsh/OpenMP).
#[pyfunction]
#[pyo3(signature = (
    points,
    surface_tris = None,
    surface_tags = None,
    improve_quality = true,
    min_dihedral_target_deg = 22.0,
))]
pub fn tetrahedralize_3d_delaunay_rs<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    surface_tris: Option<PyReadonlyArray2<'py, i64>>,
    surface_tags: Option<PyReadonlyArray1<'py, i64>>,
    improve_quality: bool,
    min_dihedral_target_deg: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p_a = points.as_array();
    if p_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points must have shape (N, 3)",
        ));
    }
    let pts_v: Vec<[f64; 3]> = (0..p_a.nrows())
        .map(|i| [p_a[[i, 0]], p_a[[i, 1]], p_a[[i, 2]]])
        .collect();
    let st_v: Option<Vec<[i64; 3]>> = match surface_tris {
        Some(arr) => {
            let a = arr.as_array();
            if a.ncols() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "surface_tris must have shape (M, 3)",
                ));
            }
            Some((0..a.nrows()).map(|i| [a[[i, 0]], a[[i, 1]], a[[i, 2]]]).collect())
        }
        None => None,
    };
    let tg_v: Option<Vec<i64>> = match surface_tags {
        Some(arr) => Some(arr.as_slice()?.to_vec()),
        None => None,
    };

    let res = py
        .allow_threads(|| {
            tetrahedralize_3d_delaunay_core(
                &pts_v,
                st_v.as_deref(),
                tg_v.as_deref(),
                improve_quality,
                min_dihedral_target_deg,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = res.vertices.len();
    let n_t = res.tets.len();
    let n_s = res.surface_tris.len();
    let v_flat: Vec<f64> = res.vertices.into_iter().flatten().collect();
    let t_flat: Vec<i64> = res.tets.into_iter().flatten().collect();
    let s_flat: Vec<i64> = res.surface_tris.into_iter().flatten().collect();

    let out = PyDict::new(py);
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item(
        "surface_tris",
        PyArray1::from_vec(py, s_flat).reshape([n_s, 3])?,
    )?;
    out.set_item("surface_tags", PyArray1::from_vec(py, res.surface_tags))?;
    out.set_item("n_tets", n_t)?;
    out.set_item("n_vertices", n_v)?;
    out.set_item("min_dihedral_deg", res.min_dihedral_deg)?;
    out.set_item("max_dihedral_deg", res.max_dihedral_deg)?;
    out.set_item("n_inverted", res.n_inverted)?;
    out.set_item("n_flips", res.n_flips)?;
    out.set_item("n_spr_removals", res.n_spr_removals)?;
    out.set_item("n_parallel_inserted", res.n_parallel_inserted)?;
    out.set_item("n_deferred_inserted", res.n_deferred_inserted)?;
    out.set_item("wall_time_ms", res.wall_time_ms)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delaunay_3d_parallel_cube_exact_volume_and_zero_inverted() {
        // 15x15x15 = 3,375 jittered grid points (cospherical + general) -> ~18,000 tets!
        let n = 15usize;
        let mut pts = Vec::with_capacity(n * n * n);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let fx = (ix as f64) / ((n - 1) as f64);
                    let fy = (iy as f64) / ((n - 1) as f64);
                    let fz = (iz as f64) / ((n - 1) as f64);
                    // Interior deterministic slight jitter to avoid cube-grid 45-deg slivers
                    let inner = ix > 0 && ix + 1 < n && iy > 0 && iy + 1 < n && iz > 0 && iz + 1 < n;
                    let (jx, jy, jz) = if inner {
                        let h = ((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) & 0xFFFF;
                        let s = 0.12 / (n as f64);
                        (
                            s * (((h & 31) as f64) / 31.0 - 0.5),
                            s * ((((h >> 5) & 31) as f64) / 31.0 - 0.5),
                            s * ((((h >> 10) & 31) as f64) / 31.0 - 0.5),
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    pts.push([fx + jx, fy + jy, fz + jz]);
                }
            }
        }
        let res = tetrahedralize_3d_delaunay_core(&pts, None, None, true, 15.0).unwrap();
        assert_eq!(res.n_inverted, 0);
        assert!(res.tets.len() > 15_000, "got {} tets", res.tets.len());
        assert!(res.min_dihedral_deg > 15.0, "min_dihedral={:.2}", res.min_dihedral_deg);
        // Exact unit cube volume check
        let mut vol = 0.0_f64;
        for &t in &res.tets {
            let p0 = res.vertices[t[0] as usize];
            let p1 = res.vertices[t[1] as usize];
            let p2 = res.vertices[t[2] as usize];
            let p3 = res.vertices[t[3] as usize];
            vol += dot3(sub3(p1, p0), cross3(sub3(p2, p0), sub3(p3, p0))) / 6.0;
        }
        assert!((vol - 1.0).abs() < 1e-11, "unit cube volume={vol:.12}");
    }

    #[test]
    fn test_cdt_3d_tagged_box_preserves_all_surface_tags() {
        // Tagged WR-90 box boundary with 6 tagged faces (10=walls, 11=port1, 12=port2)
        let pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 0.5, 0.5], // interior Steiner vertex
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // z=0 -> tag 11
            [4, 5, 6], [4, 6, 7], // z=1 -> tag 12
            [0, 1, 5], [0, 5, 4], // y=0 -> tag 10
            [2, 3, 7], [2, 7, 6], // y=1 -> tag 10
            [0, 4, 7], [0, 7, 3], // x=0 -> tag 10
            [1, 2, 6], [1, 6, 5], // x=1 -> tag 10
        ];
        let tags = vec![11, 11, 12, 12, 10, 10, 10, 10, 10, 10, 10, 10];
        let res =
            tetrahedralize_3d_delaunay_core(&pts, Some(&tris), Some(&tags), true, 15.0).unwrap();
        assert_eq!(res.n_inverted, 0);
        assert!(res.surface_tags.contains(&10));
        assert!(res.surface_tags.contains(&11));
        assert!(res.surface_tags.contains(&12));
        let mut vol = 0.0_f64;
        for &t in &res.tets {
            let p0 = res.vertices[t[0] as usize];
            let p1 = res.vertices[t[1] as usize];
            let p2 = res.vertices[t[2] as usize];
            let p3 = res.vertices[t[3] as usize];
            vol += dot3(sub3(p1, p0), cross3(sub3(p2, p0), sub3(p3, p0))) / 6.0;
        }
        assert!((vol - 1.0).abs() < 1e-11, "CDT box volume={vol:.12}");
    }

    #[test]
    fn test_delaunay_3d_perturbed_point_cloud_sliver_elimination_above_20deg() {
        // 15x15x15 randomly perturbed interior cloud (0.22 * h jitter) verifying IDEA-27 > 20 deg
        let n = 15usize;
        let h = 1.0 / ((n - 1) as f64);
        let mut pts = Vec::with_capacity(n * n * n);
        let mut rng: u64 = 0x05EE_D210_CAFE_BABE;
        let mut next_u = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 33) as f64) / ((1u64 << 31) as f64)) * 2.0 - 1.0
        };
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let fx = (ix as f64) * h;
                    let fy = (iy as f64) * h;
                    let fz = (iz as f64) * h;
                    let inner = ix > 0 && ix + 1 < n && iy > 0 && iy + 1 < n && iz > 0 && iz + 1 < n;
                    if inner {
                        pts.push([
                            fx + 0.22 * h * next_u(),
                            fy + 0.22 * h * next_u(),
                            fz + 0.22 * h * next_u(),
                        ]);
                    } else {
                        pts.push([fx, fy, fz]);
                    }
                }
            }
        }
        let res = tetrahedralize_3d_delaunay_core(&pts, None, None, true, 22.0).unwrap();
        assert_eq!(res.n_inverted, 0);
        assert!(
            res.min_dihedral_deg > 20.0,
            "IDEA-27 failed: perturbed min_dihedral_deg={:.2} <= 20.0",
            res.min_dihedral_deg
        );
        let mut vol = 0.0_f64;
        for &t in &res.tets {
            let p0 = res.vertices[t[0] as usize];
            let p1 = res.vertices[t[1] as usize];
            let p2 = res.vertices[t[2] as usize];
            let p3 = res.vertices[t[3] as usize];
            vol += dot3(sub3(p1, p0), cross3(sub3(p2, p0), sub3(p3, p0))) / 6.0;
        }
        assert!((vol - 1.0).abs() < 1e-11, "unit cube volume={vol:.12}");
    }
}
