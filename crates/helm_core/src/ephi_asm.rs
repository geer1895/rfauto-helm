//! Clean-room Rust Tree-Cotree spanning forest & exact discrete cohomology `H^1` extraction.
//!
//! Strictly deterministic (uses `BTreeMap`/`BTreeSet` for Markowitz sparse elimination,
//! zero OpenMP, zero GPL/AGPL).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::time::Instant;

#[cfg(test)]
const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES_TET: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

// ============================================================================
// Pure-Rust Clean-Room Tree-Cotree Gauging & Exact Discrete Cohomology (ABS-001b)
// ============================================================================

const COHOM_PRIME: i64 = 1_000_000_007;

#[inline]
fn mod_add(a: i64, b: i64) -> i64 {
    let s = a + b;
    if s >= COHOM_PRIME {
        s - COHOM_PRIME
    } else {
        s
    }
}

#[inline]
fn mod_sub(a: i64, b: i64) -> i64 {
    let s = a - b;
    if s < 0 {
        s + COHOM_PRIME
    } else {
        s
    }
}

#[inline]
fn mod_mul(a: i64, b: i64) -> i64 {
    ((a as i128 * b as i128) % (COHOM_PRIME as i128)) as i64
}

fn mod_inv(a: i64) -> i64 {
    let mut t: i64 = 0;
    let mut new_t: i64 = 1;
    let mut r: i64 = COHOM_PRIME;
    let mut new_r: i64 = a.rem_euclid(COHOM_PRIME);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    t.rem_euclid(COHOM_PRIME)
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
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

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }
}

/// Output of clean-room Tree-Cotree & discrete cohomology `H^1(K, K_PEC)` decomposition.
pub struct TreeCotreeOutput {
    pub tree_edge_indices: Vec<i64>,
    pub cotree_edge_indices: Vec<i64>,
    pub gauge_kept_edges: Vec<i64>,
    pub beta_1: usize,
    pub n_components: usize,
    pub n_pec_components: usize,
    pub n_free_edges: usize,
    pub n_free_vertices: usize,
    pub n_faces: usize,
    pub rank_d0: usize,
    pub rank_d1: usize,
    pub cohomology_cut_edges: Vec<Vec<i64>>,
    pub cohomology_cocycle_vals: Vec<Vec<f64>>,
    pub wall_time_ms: f64,
}

/// Extract exact Tree-Cotree spanning forest and relative discrete cohomology `H^1(K, K_PEC)`
/// generators (exact signed 1-cocycles `h_k` with `d_1 h_k = 0` supported on cotree edges).
pub fn compute_tree_cotree_gauge_core(
    n_vertices: usize,
    edges: &[[usize; 2]],
    tets: &[[usize; 4]],
    faces_opt: Option<&[[usize; 3]]>,
    pec_vertices: &[usize],
    pec_edges: &[usize],
) -> Result<TreeCotreeOutput, String> {
    let t0 = Instant::now();
    if n_vertices == 0 {
        return Err("n_vertices must be > 0".to_string());
    }
    let n_edges = edges.len();

    // 1. Canonical edge lookup (sorted (u, v) -> edge_id)
    let mut edge_lookup: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_edges * 2);
    for (eid, &[u, v]) in edges.iter().enumerate() {
        if u >= n_vertices || v >= n_vertices {
            return Err(format!(
                "Edge {eid} endpoint ({u}, {v}) out of bounds for n_vertices={n_vertices}"
            ));
        }
        let key = if u < v { (u, v) } else { (v, u) };
        edge_lookup.insert(key, eid);
    }

    // 2. Mark PEC vertices & PEC edges cleanly
    let mut is_pec_v = vec![false; n_vertices];
    for &v in pec_vertices {
        if v < n_vertices {
            is_pec_v[v] = true;
        }
    }
    let mut is_pec_e = vec![false; n_edges];
    for &e in pec_edges {
        if e < n_edges {
            is_pec_e[e] = true;
            is_pec_v[edges[e][0]] = true;
            is_pec_v[edges[e][1]] = true;
        }
    }
    let n_free_vertices = is_pec_v.iter().filter(|&&p| !p).count();

    // 3. Connected components of full graph (n_components) and PEC subgraph (n_pec_components)
    let mut uf_all = UnionFind::new(n_vertices);
    for &[u, v] in edges {
        uf_all.union(u, v);
    }
    let mut comp_roots: HashSet<usize> = HashSet::new();
    for v in 0..n_vertices {
        comp_roots.insert(uf_all.find(v));
    }
    let n_components = comp_roots.len();

    let has_explicit_pec_edges = !pec_edges.is_empty();
    // P0-12: When pec_vertices are passed without explicit pec_edges, induce PEC edges
    // consistently so uf_pec, is_pec_e, tree, and cotree agree identically!
    if !has_explicit_pec_edges {
        for (eid, &[u, v]) in edges.iter().enumerate() {
            if is_pec_v[u] && is_pec_v[v] {
                is_pec_e[eid] = true;
            }
        }
    }
    let mut uf_pec = UnionFind::new(n_vertices);
    for (eid, &[u, v]) in edges.iter().enumerate() {
        if is_pec_e[eid] {
            uf_pec.union(u, v);
        }
    }
    let mut pec_roots: HashSet<usize> = HashSet::new();
    for (v, &pv) in is_pec_v.iter().enumerate() {
        if pv {
            pec_roots.insert(uf_pec.find(v));
        }
    }
    let n_pec_components = pec_roots.len();

    // 4. Build exact PEC-anchored spanning forest T on free edges:
    //    All PEC vertices are merged into one virtual ground super-node so T spans im(d_0^rel)
    //    with rank(d_0^rel) == |T|, leaving inter-conductor bridges in the cotree!
    let mut uf_tree = UnionFind::new(n_vertices);
    let mut first_pec: Option<usize> = None;
    for (v, &pv) in is_pec_v.iter().enumerate() {
        if pv {
            if let Some(root) = first_pec {
                uf_tree.union(root, v);
            } else {
                first_pec = Some(v);
            }
        }
    }

    let mut tree_edge_indices: Vec<i64> = Vec::new();
    let mut cotree_edge_indices: Vec<i64> = Vec::new();
    let mut edge_to_cotree: Vec<Option<usize>> = vec![None; n_edges];

    for (eid, &[u, v]) in edges.iter().enumerate() {
        if is_pec_e[eid] {
            continue;
        }
        if uf_tree.union(u, v) {
            tree_edge_indices.push(eid as i64);
        } else {
            let cid = cotree_edge_indices.len();
            cotree_edge_indices.push(eid as i64);
            edge_to_cotree[eid] = Some(cid);
        }
    }
    let n_free_edges = tree_edge_indices.len() + cotree_edge_indices.len();
    let rank_d0 = tree_edge_indices.len();
    let n_cotree = cotree_edge_indices.len();

    // 5. Extract unique sorted triangular faces from faces_opt or tets
    let unique_faces: Vec<[usize; 3]> = if let Some(flist) = faces_opt {
        let mut set: HashSet<[usize; 3]> = HashSet::with_capacity(flist.len() * 2);
        let mut out = Vec::with_capacity(flist.len());
        for &f in flist {
            let mut s = f;
            s.sort_unstable();
            if set.insert(s) {
                out.push(s);
            }
        }
        out.sort_unstable();
        out
    } else {
        let mut set: HashSet<[usize; 3]> = HashSet::with_capacity(tets.len() * 3);
        let mut out = Vec::with_capacity(tets.len() * 2);
        for &tet in tets {
            for &(a, b, c) in &LOCAL_FACES_TET {
                let mut s = [tet[a], tet[b], tet[c]];
                s.sort_unstable();
                if set.insert(s) {
                    out.push(s);
                }
            }
        }
        out.sort_unstable();
        out
    };
    let n_faces = unique_faces.len();

    // 6. Assemble sparse signed coboundary matrix d_1^rel|_C over F_p (rows = faces, cols = cotree)
    //    For sorted face (a < b < c), boundary is +(a,b) + (b,c) - (a,c).
    //    Respect edge orientation as stored in `edges`!
    let mut rows: Vec<BTreeMap<usize, i64>> = Vec::with_capacity(n_faces);
    let mut orig_d1_rows: Vec<Vec<(usize, i64)>> = Vec::with_capacity(n_faces);
    let mut col_to_rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_cotree];

    for &[a, b, c] in &unique_faces {
        let mut row: BTreeMap<usize, i64> = BTreeMap::new();
        let mut row_int: BTreeMap<usize, i64> = BTreeMap::new();
        for &(u, v, sign) in &[(a, b, 1_i64), (b, c, 1_i64), (a, c, -1_i64)] {
            if let Some(&eid) = edge_lookup.get(&(u, v)) {
                if let Some(cid) = edge_to_cotree[eid] {
                    // Edge stored in `edges[eid]` might be oriented (u,v) (+1) or (v,u) (-1)
                    let orient = if edges[eid][0] == u && edges[eid][1] == v {
                        sign
                    } else {
                        -sign
                    };
                    let coeff = if orient >= 0 { 1 } else { COHOM_PRIME - 1 };
                    let entry = row.entry(cid).or_insert(0);
                    *entry = mod_add(*entry, coeff);
                    if *entry == 0 {
                        row.remove(&cid);
                    }
                    let ie = row_int.entry(cid).or_insert(0);
                    *ie += orient;
                    if *ie == 0 {
                        row_int.remove(&cid);
                    }
                }
            }
        }
        if !row.is_empty() {
            let rid = rows.len();
            for &cid in row.keys() {
                col_to_rows[cid].insert(rid);
            }
            rows.push(row);
            orig_d1_rows.push(row_int.into_iter().collect());
        }
    }

    // 7. Exact Markowitz minimum-degree sparse elimination over F_p
    //    Store normalized pivot equations `x[piv_col] + sum_{c != piv_col} val * x[c] = 0`
    let n_active_rows = rows.len();
    let mut row_done = vec![false; n_active_rows];
    let mut is_pivot_col = vec![false; n_cotree];
    let mut pivot_order: Vec<(usize, Vec<(usize, i64)>)> = Vec::new();
    let mut deg1_queue: VecDeque<usize> = VecDeque::new();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();

    for (rid, r) in rows.iter().enumerate() {
        let sz = r.len();
        if sz == 1 {
            deg1_queue.push_back(rid);
        } else if sz > 1 {
            heap.push(Reverse((sz, rid)));
        }
    }

    loop {
        // Pick next shortest active row (preferring degree-1 forced zeros first)
        let rid_opt = loop {
            if let Some(r1) = deg1_queue.pop_front() {
                if !row_done[r1] && !rows[r1].is_empty() {
                    break Some(r1);
                }
            } else if let Some(Reverse((sz, r_cand))) = heap.pop() {
                if !row_done[r_cand] && !rows[r_cand].is_empty() {
                    if rows[r_cand].len() == sz {
                        break Some(r_cand);
                    }
                    // Stale heap entry; re-push current size
                    let cur = rows[r_cand].len();
                    if cur == 1 {
                        deg1_queue.push_back(r_cand);
                    } else if cur > 1 {
                        heap.push(Reverse((cur, r_cand)));
                    }
                }
            } else {
                break None;
            }
        };

        let rid = match rid_opt {
            Some(r) => r,
            None => break,
        };
        row_done[rid] = true;

        // Markowitz column selection: pick column in `rows[rid]` with minimum column degree
        let mut piv_col = usize::MAX;
        let mut min_cdeg = usize::MAX;
        for &cid in rows[rid].keys() {
            let deg = col_to_rows[cid].len();
            if deg < min_cdeg || (deg == min_cdeg && cid < piv_col) {
                min_cdeg = deg;
                piv_col = cid;
            }
        }
        if piv_col == usize::MAX {
            continue;
        }
        is_pivot_col[piv_col] = true;

        // Normalize pivot row so coeff(piv_col) == 1
        let piv_val = rows[rid][&piv_col];
        let inv_piv = mod_inv(piv_val);
        let mut rest: Vec<(usize, i64)> = Vec::with_capacity(rows[rid].len().saturating_sub(1));
        for (&cid, &val) in &rows[rid] {
            col_to_rows[cid].remove(&rid);
            if cid != piv_col {
                rest.push((cid, mod_mul(val, inv_piv)));
            }
        }
        rows[rid].clear();

        // Eliminate `piv_col` from all remaining rows containing it
        let affected: Vec<usize> = col_to_rows[piv_col].iter().copied().collect();
        col_to_rows[piv_col].clear();
        for other_r in affected {
            if row_done[other_r] {
                continue;
            }
            let factor = match rows[other_r].remove(&piv_col) {
                Some(v) => v,
                None => continue,
            };
            for &(cid, p_coeff) in &rest {
                let delta = mod_mul(factor, p_coeff);
                let cur = rows[other_r].get(&cid).copied().unwrap_or(0);
                let updated = mod_sub(cur, delta);
                if updated == 0 {
                    rows[other_r].remove(&cid);
                    col_to_rows[cid].remove(&other_r);
                } else {
                    rows[other_r].insert(cid, updated);
                    col_to_rows[cid].insert(other_r);
                }
            }
            let new_sz = rows[other_r].len();
            if new_sz == 1 {
                deg1_queue.push_back(other_r);
            } else if new_sz > 1 {
                heap.push(Reverse((new_sz, other_r)));
            }
        }

        pivot_order.push((piv_col, rest));
    }

    let rank_d1 = pivot_order.len();
    let beta_1 = n_cotree.saturating_sub(rank_d1);

    // 8. Back-substitute each of the `beta_1` free cotree columns to recover exact signed 1-cocycles
    let free_cols: Vec<usize> = (0..n_cotree).filter(|&c| !is_pivot_col[c]).collect();
    let mut cohomology_cut_edges: Vec<Vec<i64>> = Vec::with_capacity(free_cols.len());
    let mut cohomology_cocycle_vals: Vec<Vec<f64>> = Vec::with_capacity(free_cols.len());
    let half_p = COHOM_PRIME / 2;

    let verify_exact_d1_zero = |h_vec: &[i128]| -> bool {
        for r_int in &orig_d1_rows {
            let mut acc: i128 = 0;
            for &(cid, sgn) in r_int {
                acc += (sgn as i128) * h_vec[cid];
            }
            if acc != 0 {
                return false;
            }
        }
        true
    };

    let rational_reconstruct = |a_mod: i64| -> Option<(i128, i128)> {
        let bound: i128 = 22_360; // bound^2 < COHOM_PRIME / 2
        let mut r0: i128 = COHOM_PRIME as i128;
        let mut r1: i128 = a_mod.rem_euclid(COHOM_PRIME) as i128;
        let mut t0: i128 = 0;
        let mut t1: i128 = 1;
        while r1 > bound {
            let q = r0 / r1;
            let nr = r0 - q * r1;
            let nt = t0 - q * t1;
            r0 = r1;
            r1 = nr;
            t0 = t1;
            t1 = nt;
        }
        if t1 < 0 {
            r1 = -r1;
            t1 = -t1;
        }
        if t1 > 0 && t1 <= bound {
            Some((r1, t1))
        } else {
            None
        }
    };

    let gcd_i128 = |mut a: i128, mut b: i128| -> i128 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    };

    for &fcol in &free_cols {
        let mut x_mod = vec![0_i64; n_cotree];
        x_mod[fcol] = 1;
        for (piv_col, rest) in pivot_order.iter().rev() {
            let mut sum = 0_i64;
            for &(cid, coeff) in rest {
                let xc = x_mod[cid];
                if xc != 0 {
                    sum = mod_add(sum, mod_mul(coeff, xc));
                }
            }
            x_mod[*piv_col] = if sum == 0 { 0 } else { COHOM_PRIME - sum };
        }

        // First attempt centered integer lift from F_p, strictly guarded against non-unimodular
        // rational residues (~5e8) AND verified against exact integer `d_1 * h == 0`!
        let mut h_int = vec![0_i128; n_cotree];
        let mut max_abs: i128 = 0;
        for (cid, &v_mod) in x_mod.iter().enumerate() {
            if v_mod != 0 {
                let v_signed = if v_mod > half_p {
                    v_mod - COHOM_PRIME
                } else {
                    v_mod
                };
                h_int[cid] = v_signed as i128;
                max_abs = max_abs.max(h_int[cid].abs());
            }
        }

        let lift_ok = max_abs <= 1_000_000 && verify_exact_d1_zero(&h_int);
        if !lift_ok {
            // Non-unimodular fallback: exact F_p rational reconstruction + LCM denominator clearing
            let mut fracs: Vec<(usize, i128, i128)> = Vec::new();
            let mut lcm_den: i128 = 1;
            for (cid, &v_mod) in x_mod.iter().enumerate() {
                if v_mod != 0 {
                    let (num, den) = rational_reconstruct(v_mod).ok_or_else(|| {
                        format!(
                            "Cohomology integer lift failed rational reconstruction at col {cid}"
                        )
                    })?;
                    let g = gcd_i128(lcm_den, den);
                    lcm_den = (lcm_den / g.max(1)).checked_mul(den).ok_or_else(|| {
                        "Cohomology denominator LCM overflow during integer lift".to_string()
                    })?;
                    fracs.push((cid, num, den));
                }
            }
            h_int.fill(0);
            for (cid, num, den) in fracs {
                h_int[cid] = num
                    .checked_mul(lcm_den / den)
                    .ok_or_else(|| "Cohomology numerator overflow during integer lift".to_string())?;
            }
            if !verify_exact_d1_zero(&h_int) {
                return Err(
                    "Cohomology integer lift failed exact d_1 * h == 0 verification over Z".into(),
                );
            }
        }

        // Normalize lifted exact integer 1-cocycle by GCD
        let mut entries: Vec<(i64, i128)> = Vec::new();
        let mut g: i128 = 0;
        for (cid, &v) in h_int.iter().enumerate() {
            if v != 0 {
                g = gcd_i128(g, v);
                entries.push((cotree_edge_indices[cid], v));
            }
        }
        entries.sort_unstable_by_key(|&(eid, _)| eid);
        let div = g.max(1);
        let cut_e: Vec<i64> = entries.iter().map(|&(eid, _)| eid).collect();
        let cut_v: Vec<f64> = entries.iter().map(|&(_, v)| (v / div) as f64).collect();
        cohomology_cut_edges.push(cut_e);
        cohomology_cocycle_vals.push(cut_v);
    }

    let gauge_kept_edges = cotree_edge_indices.clone();

    Ok(TreeCotreeOutput {
        tree_edge_indices,
        cotree_edge_indices,
        gauge_kept_edges,
        beta_1,
        n_components,
        n_pec_components,
        n_free_edges,
        n_free_vertices,
        n_faces,
        rank_d0,
        rank_d1,
        cohomology_cut_edges,
        cohomology_cocycle_vals,
        wall_time_ms: t0.elapsed().as_secs_f64() * 1.0e3,
    })
}

/// PyO3 binding: Pure-Rust Tree-Cotree spanning forest & exact discrete cohomology `H^1(K, K_PEC)`
/// (`ABS-001b`, zero Gmsh/GPL, zero OpenMP).
#[pyfunction]
#[pyo3(signature = (
    n_vertices,
    edges,
    tets=None,
    faces=None,
    pec_vertices=None,
    pec_edges=None
))]
pub fn compute_tree_cotree_gauge_rs<'py>(
    py: Python<'py>,
    n_vertices: usize,
    edges: PyReadonlyArray2<'py, i64>,
    tets: Option<PyReadonlyArray2<'py, i64>>,
    faces: Option<PyReadonlyArray2<'py, i64>>,
    pec_vertices: Option<PyReadonlyArray1<'py, i64>>,
    pec_edges: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let e_a = edges.as_array();
    if e_a.ncols() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "edges must have shape (n_edges, 2)",
        ));
    }
    let to_nonneg_usize = |val: i64, label: &str| -> PyResult<usize> {
        if val < 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{label} contains negative index {val}"
            )));
        }
        Ok(val as usize)
    };
    let mut edges_v: Vec<[usize; 2]> = Vec::with_capacity(e_a.nrows());
    for i in 0..e_a.nrows() {
        edges_v.push([
            to_nonneg_usize(e_a[[i, 0]], "edges")?,
            to_nonneg_usize(e_a[[i, 1]], "edges")?,
        ]);
    }

    let tets_v: Vec<[usize; 4]> = match tets {
        Some(t_ro) => {
            let t_a = t_ro.as_array();
            if t_a.ncols() != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tets must have shape (n_tets, 4)",
                ));
            }
            let mut v = Vec::with_capacity(t_a.nrows());
            for i in 0..t_a.nrows() {
                v.push([
                    to_nonneg_usize(t_a[[i, 0]], "tets")?,
                    to_nonneg_usize(t_a[[i, 1]], "tets")?,
                    to_nonneg_usize(t_a[[i, 2]], "tets")?,
                    to_nonneg_usize(t_a[[i, 3]], "tets")?,
                ]);
            }
            v
        }
        None => Vec::new(),
    };

    let faces_v: Option<Vec<[usize; 3]>> = match faces {
        Some(f_ro) => {
            let f_a = f_ro.as_array();
            if f_a.ncols() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "faces must have shape (n_faces, 3)",
                ));
            }
            let mut v = Vec::with_capacity(f_a.nrows());
            for i in 0..f_a.nrows() {
                v.push([
                    to_nonneg_usize(f_a[[i, 0]], "faces")?,
                    to_nonneg_usize(f_a[[i, 1]], "faces")?,
                    to_nonneg_usize(f_a[[i, 2]], "faces")?,
                ]);
            }
            Some(v)
        }
        None => None,
    };

    let pv_v: Vec<usize> = match pec_vertices {
        Some(p_ro) => {
            let s = p_ro.as_slice()?;
            let mut v = Vec::with_capacity(s.len());
            for &x in s {
                v.push(to_nonneg_usize(x, "pec_vertices")?);
            }
            v
        }
        None => Vec::new(),
    };
    let pe_v: Vec<usize> = match pec_edges {
        Some(p_ro) => {
            let s = p_ro.as_slice()?;
            let mut v = Vec::with_capacity(s.len());
            for &x in s {
                v.push(to_nonneg_usize(x, "pec_edges")?);
            }
            v
        }
        None => Vec::new(),
    };

    let res = py
        .allow_threads(|| {
            compute_tree_cotree_gauge_core(
                n_vertices,
                &edges_v,
                &tets_v,
                faces_v.as_deref(),
                &pv_v,
                &pe_v,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("tree_edge_indices", PyArray1::from_vec(py, res.tree_edge_indices))?;
    out.set_item(
        "cotree_edge_indices",
        PyArray1::from_vec(py, res.cotree_edge_indices),
    )?;
    out.set_item("gauge_kept_edges", PyArray1::from_vec(py, res.gauge_kept_edges))?;
    out.set_item("beta_1", res.beta_1)?;
    out.set_item("n_components", res.n_components)?;
    out.set_item("n_pec_components", res.n_pec_components)?;
    out.set_item("n_free_edges", res.n_free_edges)?;
    out.set_item("n_free_vertices", res.n_free_vertices)?;
    out.set_item("n_faces", res.n_faces)?;
    out.set_item("rank_d0", res.rank_d0)?;
    out.set_item("rank_d1", res.rank_d1)?;
    out.set_item("cohomology_cut_edges", res.cohomology_cut_edges)?;
    out.set_item("cohomology_cocycle_vals", res.cohomology_cocycle_vals)?;
    out.set_item("wall_time_ms", res.wall_time_ms)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_edges_from_tets(tets: &[[usize; 4]]) -> Vec<[usize; 2]> {
        let mut set: HashSet<[usize; 2]> = HashSet::new();
        for &t in tets {
            for &(a, b) in &LOCAL_EDGES_TET {
                let mut e = [t[a], t[b]];
                e.sort_unstable();
                set.insert(e);
            }
        }
        let mut out: Vec<[usize; 2]> = set.into_iter().collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn test_tree_cotree_simply_connected_box_beta1_zero() {
        // Single cube split into 6 Kuhn tetrahedra (8 vertices, simply connected -> beta_1 == 0)
        let tets: Vec<[usize; 4]> = vec![
            [0, 1, 3, 7],
            [0, 1, 5, 7],
            [0, 4, 5, 7],
            [0, 4, 6, 7],
            [0, 2, 6, 7],
            [0, 2, 3, 7],
        ];
        let edges = extract_edges_from_tets(&tets);
        let res = compute_tree_cotree_gauge_core(8, &edges, &tets, None, &[], &[]).unwrap();
        assert_eq!(res.beta_1, 0);
        assert_eq!(res.n_components, 1);
        assert_eq!(res.tree_edge_indices.len(), 7);
        assert_eq!(res.cohomology_cut_edges.len(), 0);
    }

    #[test]
    fn test_tree_cotree_hollow_ring_and_relative_coax_beta1_one() {
        // 3D annular ring prism (4 azimuthal sectors x 1 radial x 1 axial), 16 vertices:
        // v(s, r, z) = (s % 4) * 4 + r * 2 + z, s in 0..4, r in 0..2, z in 0..2
        let vid = |s: usize, r: usize, z: usize| -> usize { (s % 4) * 4 + r * 2 + z };
        let mut tets: Vec<[usize; 4]> = Vec::new();
        for s in 0..4 {
            // Hex cell between s and s+1 split into 6 Kuhn tets along diagonal v000 -> v111
            let v000 = vid(s, 0, 0);
            let v100 = vid(s + 1, 0, 0);
            let v010 = vid(s, 1, 0);
            let v110 = vid(s + 1, 1, 0);
            let v001 = vid(s, 0, 1);
            let v101 = vid(s + 1, 0, 1);
            let v011 = vid(s, 1, 1);
            let v111 = vid(s + 1, 1, 1);
            // Dompierre-consistent prism/hex decomposition sharing diagonal on (r,z) face:
            // Split quad (s,r,z) consistently using min-vertex diagonal on each quad face
            tets.push([v000, v100, v110, v111]);
            tets.push([v000, v100, v101, v111]);
            tets.push([v000, v001, v101, v111]);
            tets.push([v000, v001, v011, v111]);
            tets.push([v000, v010, v011, v111]);
            tets.push([v000, v010, v110, v111]);
        }
        //Wait: check diagonal consistency on shared (s+1) faces: v000->v011 vs v100->v111 match!
        let edges = extract_edges_from_tets(&tets);

        // 1. Absolute cohomology of hollow ring: homotopy S^1 -> beta_1 == 1!
        let abs_res = compute_tree_cotree_gauge_core(16, &edges, &tets, None, &[], &[]).unwrap();
        assert_eq!(abs_res.beta_1, 1, "Hollow ring must have absolute beta_1 == 1");
        assert_eq!(abs_res.tree_edge_indices.len(), 15);
        assert_eq!(abs_res.cohomology_cut_edges.len(), 1);
        assert!(!abs_res.cohomology_cut_edges[0].is_empty());

        // Verify exact curl-free cocycle d_1 * h == 0 over R on every unique face!
        let mut h_map: HashMap<usize, f64> = HashMap::new();
        for (&eid, &val) in abs_res.cohomology_cut_edges[0]
            .iter()
            .zip(abs_res.cohomology_cocycle_vals[0].iter())
        {
            h_map.insert(eid as usize, val);
        }
        let edge_map: HashMap<(usize, usize), usize> = edges
            .iter()
            .enumerate()
            .map(|(i, &[u, v])| ((u, v), i))
            .collect();
        for &tet in &tets {
            for &(a, b, c) in &LOCAL_FACES_TET {
                let mut f = [tet[a], tet[b], tet[c]];
                f.sort_unstable();
                let curl_f = h_map.get(&edge_map[&(f[0], f[1])]).copied().unwrap_or(0.0)
                    + h_map.get(&edge_map[&(f[1], f[2])]).copied().unwrap_or(0.0)
                    - h_map.get(&edge_map[&(f[0], f[2])]).copied().unwrap_or(0.0);
                assert!(curl_f.abs() < 1e-12, "Non-zero cocycle curl={curl_f}");
            }
        }

        // 2. Relative cohomology with inner PEC (r=0) & outer PEC (r=1): 2 PEC conductors -> TEM beta_1 == 1!
        let mut pec_v: Vec<usize> = Vec::new();
        for s in 0..4 {
            for z in 0..2 {
                pec_v.push(vid(s, 0, z));
                pec_v.push(vid(s, 1, z));
            }
        }
        let mut pec_e: Vec<usize> = Vec::new();
        for (eid, &[u, v]) in edges.iter().enumerate() {
            let ru = (u % 4) / 2;
            let rv = (v % 4) / 2;
            if ru == rv {
                pec_e.push(eid);
            }
        }
        let rel_res =
            compute_tree_cotree_gauge_core(16, &edges, &tets, None, &pec_v, &pec_e).unwrap();
        assert_eq!(rel_res.n_pec_components, 2);
        assert_eq!(rel_res.beta_1, 1, "Coax relative H^1(K, K_PEC) must have 1 TEM mode");
    }
}
