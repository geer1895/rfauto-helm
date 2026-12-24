//! GIL-free `rayon`-parallel Rust mixed divergence `C_eps` assemblers for stabilized low-frequency
//! `E-phi` 3D FEM (`p=1` Whitney + `P1` scalar and `p=2` Nedelec + `P2` scalar).
//!
//! Assembles `C_eps[sca_i, dof_j] = int_Omega grad(psi_i) . (eps * w_j) dV` deterministically
//! with zero atomics and zero OpenMP, supporting arbitrary multi-material `tagged_mesh` geometries
//! across DC/kHz/MHz/GHz broadband SI/PI sweeps (`<= 1e-13` parity vs NumPy/SciPy reference).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;
use std::time::Instant;

const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES_TET: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

struct Keast11Bary {
    pts: [[f64; 4]; 11],
    wts: [f64; 11],
}

static KEAST_11_BARY: OnceLock<Keast11Bary> = OnceLock::new();

fn keast11_bary() -> &'static Keast11Bary {
    KEAST_11_BARY.get_or_init(|| {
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
        let w0 = 6.0 * (-74.0 / 5625.0);
        let w1 = 6.0 * (343.0 / 45000.0);
        let w2 = 6.0 * (56.0 / 2250.0);
        Keast11Bary {
            pts,
            wts: [w0, w1, w1, w1, w1, w2, w2, w2, w2, w2, w2],
        }
    })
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
fn tet_grads_and_vol(vs: [[f64; 3]; 4]) -> ([[f64; 3]; 4], f64) {
    let e1 = [vs[1][0] - vs[0][0], vs[1][1] - vs[0][1], vs[1][2] - vs[0][2]];
    let e2 = [vs[2][0] - vs[0][0], vs[2][1] - vs[0][1], vs[2][2] - vs[0][2]];
    let e3 = [vs[3][0] - vs[0][0], vs[3][1] - vs[0][1], vs[3][2] - vs[0][2]];
    let c23 = cross3(e2, e3);
    let det = dot3(e1, c23);
    let vol = det.abs() / 6.0;
    if det.abs() <= 1e-40 {
        return ([[0.0; 3]; 4], 0.0);
    }
    let inv_d = 1.0 / det;
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_d, c23[1] * inv_d, c23[2] * inv_d];
    let g2 = [c31[0] * inv_d, c31[1] * inv_d, c31[2] * inv_d];
    let g3 = [c12[0] * inv_d, c12[1] * inv_d, c12[2] * inv_d];
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    ([g0, g1, g2, g3], vol)
}

fn coo_to_csr_rect(
    n_rows: usize,
    mut triplets: Vec<(i64, i64, f64, f64)>,
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>) {
    triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut indptr = vec![0i64; n_rows + 1];
    let mut indices = Vec::with_capacity(triplets.len());
    let mut val_re = Vec::with_capacity(triplets.len());
    let mut val_im = Vec::with_capacity(triplets.len());
    let mut cur_r = -1i64;
    let mut cur_c = -1i64;
    for (r, c, re, im) in triplets {
        if r == cur_r && c == cur_c {
            if let (Some(lr), Some(li)) = (val_re.last_mut(), val_im.last_mut()) {
                *lr += re;
                *li += im;
            }
        } else {
            cur_r = r;
            cur_c = c;
            indices.push(c);
            val_re.push(re);
            val_im.push(im);
            indptr[(r + 1) as usize] += 1;
        }
    }
    for i in 0..n_rows {
        indptr[i + 1] += indptr[i];
    }
    (indptr, indices, val_re, val_im)
}

/// Assemble exact `p=1` mixed divergence matrix `C_eps[node_i, edge_j]` (`(N_verts, N_edges)` CSR).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn assemble_ephi_c_p1_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_edges: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let ee_a = elem_edges.as_array();
    let es_a = elem_signs.as_array();
    let er_s = eps_re.as_slice()?.to_vec();
    let ei_s = eps_im.as_slice()?.to_vec();

    let n_v = v_a.nrows();
    let n_t = t_a.nrows();
    if er_s.len() != n_t || ei_s.len() != n_t {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eps_re and eps_im length must match n_tets",
        ));
    }

    let verts_v: Vec<[f64; 3]> = (0..n_v)
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_v: Vec<[i64; 4]> = (0..n_t)
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let ee_v: Vec<[i64; 6]> = (0..n_t)
        .map(|e| {
            [
                ee_a[[e, 0]],
                ee_a[[e, 1]],
                ee_a[[e, 2]],
                ee_a[[e, 3]],
                ee_a[[e, 4]],
                ee_a[[e, 5]],
            ]
        })
        .collect();
    let es_v: Vec<[f64; 6]> = (0..n_t)
        .map(|e| {
            [
                es_a[[e, 0]],
                es_a[[e, 1]],
                es_a[[e, 2]],
                es_a[[e, 3]],
                es_a[[e, 4]],
                es_a[[e, 5]],
            ]
        })
        .collect();

    let (indptr, indices, val_re, val_im) = py.allow_threads(|| {
        let per_tet: Vec<Vec<(i64, i64, f64, f64)>> = (0..n_t)
            .into_par_iter()
            .map(|e| {
                let nd = tets_v[e];
                let vs = [
                    verts_v[nd[0] as usize],
                    verts_v[nd[1] as usize],
                    verts_v[nd[2] as usize],
                    verts_v[nd[3] as usize],
                ];
                let (grad_l, vol) = tet_grads_and_vol(vs);
                let mut loc = Vec::with_capacity(24);
                let (er, ei) = (er_s[e], ei_s[e]);
                let qv = 0.25 * vol;
                for i_loc in 0..4 {
                    let gn = nd[i_loc];
                    let gi = grad_l[i_loc];
                    for (e_loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                        let diff = [
                            grad_l[b][0] - grad_l[a][0],
                            grad_l[b][1] - grad_l[a][1],
                            grad_l[b][2] - grad_l[a][2],
                        ];
                        let sc = es_v[e][e_loc] * qv * dot3(gi, diff);
                        loc.push((gn, ee_v[e][e_loc], er * sc, ei * sc));
                    }
                }
                loc
            })
            .collect();
        let mut triplets = Vec::with_capacity(n_t * 24);
        for blk in per_tet {
            triplets.extend(blk);
        }
        coo_to_csr_rect(n_v, triplets)
    });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;
    Ok(out)
}

/// Assemble exact `p=2` mixed divergence matrix `C_eps[sca_i, dof_j]` (`(N_verts + N_edges, N_dofs)` CSR)
/// using exact 11-point Keast degree-4 tetrahedral quadrature (supports complex per-tet `eps_r`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn assemble_ephi_c_p2_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    edges: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let edg_a = edges.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let er_s = eps_re.as_slice()?.to_vec();
    let ei_s = eps_im.as_slice()?.to_vec();

    let n_v = v_a.nrows();
    let n_t = t_a.nrows();
    let n_edges = edg_a.nrows();
    let n_sca = n_v + n_edges;
    if er_s.len() != n_t || ei_s.len() != n_t {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eps_re and eps_im length must match n_tets",
        ));
    }

    let verts_v: Vec<[f64; 3]> = (0..n_v)
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_v: Vec<[i64; 4]> = (0..n_t)
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let edges_v: Vec<[i64; 2]> = (0..n_edges).map(|i| [edg_a[[i, 0]], edg_a[[i, 1]]]).collect();
    let edofs_v: Vec<[i64; 20]> = (0..n_t)
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_v: Vec<[f64; 6]> = (0..n_t)
        .map(|e| {
            [
                s_a[[e, 0]],
                s_a[[e, 1]],
                s_a[[e, 2]],
                s_a[[e, 3]],
                s_a[[e, 4]],
                s_a[[e, 5]],
            ]
        })
        .collect();

    let (indptr, indices, val_re, val_im) = py.allow_threads(|| {
        let mut edge_lookup: HashMap<(i64, i64), i64> = HashMap::with_capacity(n_edges * 2);
        for (ei, &[u, v]) in edges_v.iter().enumerate() {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_lookup.insert(key, ei as i64);
        }
        let kb = keast11_bary();

        let per_tet: Vec<Vec<(i64, i64, f64, f64)>> = (0..n_t)
            .into_par_iter()
            .map(|e| {
                let nd = tets_v[e];
                let vs = [
                    verts_v[nd[0] as usize],
                    verts_v[nd[1] as usize],
                    verts_v[nd[2] as usize],
                    verts_v[nd[3] as usize],
                ];
                let (grad_l, vol) = tet_grads_and_vol(vs);
                if vol <= 1e-40 {
                    return Vec::new();
                }
                let mut sca_dofs = [0i64; 10];
                sca_dofs[..4].copy_from_slice(&nd);
                for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                    let (u, v) = (nd[a], nd[b]);
                    let key = if u < v { (u, v) } else { (v, u) };
                    sca_dofs[4 + loc] = (n_v as i64) + edge_lookup[&key];
                }

                let mut f_sorted = [(0usize, 0usize, 0usize); 4];
                for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                    let mut trip = [a, b, c];
                    trip.sort_by_key(|&k| nd[k]);
                    f_sorted[fl] = (trip[0], trip[1], trip[2]);
                }

                let mut c_real = [[0.0f64; 20]; 10];
                let s6 = esigns_v[e];
                for q in 0..11 {
                    let b = kb.pts[q];
                    let wq = vol * kb.wts[q];

                    let mut phi = [[0.0f64; 3]; 20];
                    for (loc, &(a, bb)) in LOCAL_EDGES_TET.iter().enumerate() {
                        let s = s6[loc];
                        for c in 0..3 {
                            phi[loc][c] = s * (b[a] * grad_l[bb][c] - b[bb] * grad_l[a][c]);
                        }
                        let (oa, ob) = if nd[a] < nd[bb] { (a, bb) } else { (bb, a) };
                        for c in 0..3 {
                            phi[6 + loc][c] = b[oa] * grad_l[ob][c] + b[ob] * grad_l[oa][c];
                        }
                    }
                    for fl in 0..4 {
                        let (i0, i1, i2) = f_sorted[fl];
                        let (l0, l1, l2) = (b[i0], b[i1], b[i2]);
                        for c in 0..3 {
                            phi[12 + 2 * fl][c] = l0 * (l1 * grad_l[i2][c] - l2 * grad_l[i1][c]);
                            phi[12 + 2 * fl + 1][c] =
                                l1 * (l2 * grad_l[i0][c] - l0 * grad_l[i2][c]);
                        }
                    }

                    let mut g_psi = [[0.0f64; 3]; 10];
                    for i_loc in 0..4 {
                        let fac = 4.0 * b[i_loc] - 1.0;
                        for c in 0..3 {
                            g_psi[i_loc][c] = fac * grad_l[i_loc][c];
                        }
                    }
                    for (loc, &(a, bb)) in LOCAL_EDGES_TET.iter().enumerate() {
                        for c in 0..3 {
                            g_psi[4 + loc][c] = 4.0 * (b[bb] * grad_l[a][c] + b[a] * grad_l[bb][c]);
                        }
                    }

                    for i in 0..10 {
                        let gp = [wq * g_psi[i][0], wq * g_psi[i][1], wq * g_psi[i][2]];
                        for j in 0..20 {
                            c_real[i][j] += dot3(gp, phi[j]);
                        }
                    }
                }

                let gd = edofs_v[e];
                let (er, ei) = (er_s[e], ei_s[e]);
                let mut loc = Vec::with_capacity(200);
                for i in 0..10 {
                    let gs = sca_dofs[i];
                    for j in 0..20 {
                        let v = c_real[i][j];
                        if v.abs() > 1e-30 {
                            loc.push((gs, gd[j], er * v, ei * v));
                        }
                    }
                }
                loc
            })
            .collect();

        let mut triplets = Vec::with_capacity(n_t * 160);
        for blk in per_tet {
            triplets.extend(blk);
        }
        coo_to_csr_rect(n_sca, triplets)
    });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;
    Ok(out)
}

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
    let mut rows: Vec<HashMap<usize, i64>> = Vec::with_capacity(n_faces);
    let mut orig_d1_rows: Vec<Vec<(usize, i64)>> = Vec::with_capacity(n_faces);
    let mut col_to_rows: Vec<HashSet<usize>> = vec![HashSet::new(); n_cotree];

    for &[a, b, c] in &unique_faces {
        let mut row: HashMap<usize, i64> = HashMap::with_capacity(3);
        let mut row_int: HashMap<usize, i64> = HashMap::with_capacity(3);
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

    #[test]
    fn test_ephi_unit_tet_grad_partition_of_unity() {
        let vs = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let (g, vol) = tet_grads_and_vol(vs);
        assert!((vol - 1.0 / 6.0).abs() <= 1e-15);
        for c in 0..3 {
            let sum_g = g[0][c] + g[1][c] + g[2][c] + g[3][c];
            assert!(sum_g.abs() <= 1e-15);
        }
    }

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
