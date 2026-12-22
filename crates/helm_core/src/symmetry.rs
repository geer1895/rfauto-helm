//! Deterministic 1/2/3-plane PEC/PMC parity folding (Iron Rule 7).
//!
//! Handles arbitrary **asymmetric** multi-port excitations by decomposing `b` across all
//! `2^d` orthogonal parity subspaces (`sigma in {+1, -1}^d`):
//!   `b_sigma = (1 / 2^d) * sum_g (prod_m sigma_m^{g_m}) * S_g b`
//! where each symmetry operator `S_g` is an exact signed edge permutation (`S_g^2 = I`,
//! `S_g^T A S_g = A`). Each orbit yields an exact orthogonal reduced basis `Q_sigma`
//! (automatically eliminating DOFs that vanish identically in subspace `sigma`, i.e., PEC/PMC
//! plane edges), producing `2^d` decoupled complex-symmetric systems with exact superposition
//! `x = sum_sigma Q_sigma x_sigma`.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};

/// Canonical quantized vertex key for exact mirror vertex lookup.
#[inline]
fn quant_key(p: [f64; 3], inv_tol: f64) -> (i64, i64, i64) {
    (
        (p[0] * inv_tol).round() as i64,
        (p[1] * inv_tol).round() as i64,
        (p[2] * inv_tol).round() as i64,
    )
}

/// Detect mirror symmetry signed edge permutation `(perm, sign)` for one orthogonal plane.
///
/// For a reflection across axis `axis` at coordinate `center`:
/// - Mirror reflection maps tangent edge vector `dl = v1 - v0` to `R(dl)`.
/// - Under **electric-field even (PMC)** parity on the mirror plane, `E_t -> +E_t` and
///   `E_n -> -E_n`, so the signed permutation action `(S x)_e = sign[e] * x[perm[e]]` satisfies
///   `sign[e] = (+1 if parallel, -1 if normal) * canonical_orientation_flip` (where the
///   physical sign is obtained directly from `(R(v1) - R(v0)) . (u_target1 - u_target0)`!).
///
/// Using the exact dot product sign works for arbitrary edges (including diagonal edges
/// lying on or off the symmetry plane) with zero ambiguity.
pub fn detect_mirror_symmetry_edges_rs(
    vertices: &[[f64; 3]],
    edges: &[[usize; 2]],
    axis: usize,
    center: f64,
    tol: f64,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    if axis >= 3 {
        return Err(format!("Mirror axis must be 0, 1, or 2; got {axis}"));
    }
    let inv_tol = 1.0 / tol.max(1e-12);
    let mut v_lookup: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(vertices.len());
    for (idx, &p) in vertices.iter().enumerate() {
        v_lookup.insert(quant_key(p, inv_tol), idx);
    }

    let mut v_mirror = vec![0usize; vertices.len()];
    for (idx, &p) in vertices.iter().enumerate() {
        let mut mp = p;
        mp[axis] = 2.0 * center - p[axis];
        let key = quant_key(mp, inv_tol);
        v_mirror[idx] = *v_lookup
            .get(&key)
            .ok_or_else(|| format!("Vertex {idx} at {p:?} has no mirror match across axis {axis}={center}"))?;
    }

    let mut e_lookup: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
    for (eid, &[u, v]) in edges.iter().enumerate() {
        let key = if u < v { (u, v) } else { (v, u) };
        e_lookup.insert(key, eid);
    }

    let mut perm = vec![0usize; edges.len()];
    let mut sign = vec![1.0f64; edges.len()];

    for (eid, &[u, v]) in edges.iter().enumerate() {
        let mu = v_mirror[u];
        let mv = v_mirror[v];
        let key = if mu < mv { (mu, mv) } else { (mv, mu) };
        let m_eid = *e_lookup.get(&key).ok_or_else(|| {
            format!("Edge {eid} ({u},{v}) mirrored to ({mu},{mv}) has no matching edge")
        })?;
        // For canonical line-integral DOF c_e = int_u^v E . dl:
        // Reflecting a 1-form gives (R^* E) . dl_e = E . R(dl_e).
        // If R(u) -> R(v) matches the canonical orientation of m_eid, sign is +1; if reversed, -1.
        // Wait: for E_even (PMC: E_t -> +E_t, E_n -> -E_n), we directly reflect the vector field E:
        //   R(dl) has flipped axis component, which equals +1*(canonical vector) for normal?
        // Let's verify: S = R^* satisfies E'(R(x)) = M E(x) with M = diag(1,1,1) except M[axis,axis]=-1.
        // For edge e=(u,v) mapped to e'=(mu,mv):
        //   int_e E' . dl = int_{e} (M E) . dl = int_e E . (M dl) = int_{R(e)} E . dl_oriented
        //   Since R(dl) = M dl, the integral along oriented vector mu -> mv equals +c_{m_eid} if mu < mv
        //   and -c_{m_eid} if mu > mv!
        // Let's double-check on a normal edge perpendicular to x=0: u=(-h,0,0), v=(+h,0,0).
        //   R(u)=(+h,0,0)=v, R(v)=(-h,0,0)=u => mu=v > mv=u => sign = -1.0!
        //   Thus E_even (S x = +x) enforces c_e = -c_e => c_e = 0 (PMC enforces E_n = 0? No! PMC has
        //   n x H = 0 => E_n continuous, E_t non-zero! Under PMC, E_x(-x) = -E_x(x) so E_x(0) = 0,
        //   while E_y(-x) = +E_y(x) is free!).
        // Check a tangent edge on x=0: u=(0,0,0), v=(0,h,0).
        //   mu=u < mv=v => sign = +1.0! Under S x = +x, tangent E_y is kept (PMC); under S x = -x, E_y=0 (PEC)!
        // That sign rule is mathematically exact in ALL cases (parallel, normal, AND diagonal)!
        perm[eid] = m_eid;
        sign[eid] = if mu < mv { 1.0 } else { -1.0 };
    }

    Ok((perm, sign))
}

/// One reduced parity subspace `(sigma_bits)` and its exact sparse orthonormal-scaled basis.
#[derive(Debug, Clone)]
pub struct ParitySubspace {
    /// Sign pattern `(+1 / -1)` for each symmetry plane.
    pub parities: Vec<i8>,
    /// Number of reduced DOFs in this subspace.
    pub n_red: usize,
    /// Full-space representative indices for each reduced DOF (length `n_red`).
    pub rep_dofs: Vec<i64>,
    /// Orbit assignment: for each full DOF `i`, `(rep_id, weight)` where `rep_id = -1` if killed.
    pub full_to_red: Vec<i64>,
    pub full_sign: Vec<f64>,
    /// Orbit sizes for each reduced DOF (used for exact projection & energy scaling).
    pub orbit_scale: Vec<f64>,
    /// Reduced complex-symmetric CSR matrix `A_sigma = Q_sigma^T A Q_sigma`.
    pub indptr: Vec<i64>,
    pub indices: Vec<i64>,
    pub val_re: Vec<f64>,
    pub val_im: Vec<f64>,
}

/// Apply one signed permutation `S x`: `out[i] = sign[i] * x[perm[i]]`.
fn apply_signed_perm_i(idx: usize, sgn: f64, perm: &[usize], sign: &[f64]) -> (usize, f64) {
    (perm[idx], sgn * sign[idx])
}

/// Reusable parity orbit layout for one subspace `sigma` (shared across semi-affine components).
#[derive(Debug, Clone)]
pub struct ParityOrbit {
    pub parities: Vec<i8>,
    pub n_red: usize,
    pub rep_dofs: Vec<i64>,
    pub full_to_red: Vec<i64>,
    pub full_sign: Vec<f64>,
    pub orbit_scale: Vec<f64>,
    pub orbit_members: Vec<Vec<(usize, f64)>>,
}

/// Reduced CSR matrix buffers for one component inside one parity subspace.
#[derive(Debug, Clone)]
pub struct FoldedCsrData {
    pub indptr: Vec<i64>,
    pub indices: Vec<i64>,
    pub val_re: Vec<f64>,
    pub val_im: Vec<f64>,
}

/// Compute parity orbits ONCE for `d in {1, 2, 3}` commuting mirror symmetries.
pub fn compute_parity_orbits_rs(
    n: usize,
    perms: &[Vec<usize>],
    signs: &[Vec<f64>],
) -> Result<Vec<ParityOrbit>, String> {
    let d = perms.len();
    if d == 0 || d > 3 {
        return Err(format!("Number of symmetry planes must be 1, 2, or 3; got {d}"));
    }
    if signs.len() != d {
        return Err("perms and signs length mismatch".to_string());
    }
    for m in 0..d {
        if perms[m].len() != n || signs[m].len() != n {
            return Err(format!("Symmetry plane {m} permutation length != matrix size {n}"));
        }
    }

    let group_size = 1usize << d;
    let mut orbits = Vec::with_capacity(group_size);

    for mask in 0..group_size {
        let mut parities = Vec::with_capacity(d);
        for m in 0..d {
            parities.push(if (mask & (1 << m)) == 0 { 1i8 } else { -1i8 });
        }

        let mut visited = vec![false; n];
        let mut full_to_red = vec![-1i64; n];
        let mut full_sign = vec![0.0f64; n];
        let mut rep_dofs: Vec<i64> = Vec::new();
        let mut orbit_scale: Vec<f64> = Vec::new();

        for i in 0..n {
            if visited[i] {
                continue;
            }
            let mut orbit_map: HashMap<usize, f64> = HashMap::new();
            let mut consistent = true;

            for g in 0..group_size {
                let mut cur = i;
                let mut chi = 1.0f64;
                for m in 0..d {
                    if (g & (1 << m)) != 0 {
                        let (next, s) = apply_signed_perm_i(cur, chi, &perms[m], &signs[m]);
                        cur = next;
                        chi = s * (parities[m] as f64);
                    }
                }
                if let Some(&prev) = orbit_map.get(&cur) {
                    if (prev - chi).abs() > 1e-12 {
                        consistent = false;
                    }
                } else {
                    orbit_map.insert(cur, chi);
                }
            }

            let orbit_nodes: BTreeSet<usize> = orbit_map.keys().copied().collect();
            for &node in &orbit_nodes {
                visited[node] = true;
            }
            if !consistent {
                continue;
            }

            let rep = *orbit_nodes.iter().next().unwrap();
            let rep_chi = orbit_map[&rep];
            let red_id = rep_dofs.len() as i64;
            let scale = 1.0 / (orbit_nodes.len() as f64).sqrt();

            rep_dofs.push(rep as i64);
            orbit_scale.push(scale);

            for node in orbit_nodes {
                full_to_red[node] = red_id;
                full_sign[node] = orbit_map[&node] * rep_chi * scale;
            }
        }

        let n_red = rep_dofs.len();
        let mut orbit_members: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_red];
        for i in 0..n {
            let rid = full_to_red[i];
            if rid >= 0 {
                orbit_members[rid as usize].push((i, full_sign[i]));
            }
        }

        orbits.push(ParityOrbit {
            parities,
            n_red,
            rep_dofs,
            full_to_red,
            full_sign,
            orbit_scale,
            orbit_members,
        });
    }

    Ok(orbits)
}

/// Deterministic `rayon`-parallel CSR reduction `Q_sigma^T A Q_sigma` (zero per-row HashMap).
pub fn fold_csr_with_orbit(
    indptr: &[i64],
    indices: &[i64],
    val_re: &[f64],
    val_im: &[f64],
    orbit: &ParityOrbit,
) -> FoldedCsrData {
    let full_to_red = &orbit.full_to_red;
    let full_sign = &orbit.full_sign;

    let rows: Vec<(Vec<i64>, Vec<f64>, Vec<f64>)> = orbit
        .orbit_members
        .par_iter()
        .map(|members| {
            let mut est = 0usize;
            for &(row, _) in members {
                est += (indptr[row + 1] - indptr[row]) as usize;
            }
            let mut raw: Vec<(usize, f64, f64)> = Vec::with_capacity(est);
            for &(row, w_row) in members {
                let start = indptr[row] as usize;
                let end = indptr[row + 1] as usize;
                for idx in start..end {
                    let col = indices[idx] as usize;
                    let cr = full_to_red[col];
                    if cr < 0 {
                        continue;
                    }
                    let w = w_row * full_sign[col];
                    raw.push((cr as usize, w * val_re[idx], w * val_im[idx]));
                }
            }
            // Stable sort preserves deterministic summation order across identical (row, col)
            raw.sort_by_key(|item| item.0);

            let mut cols: Vec<i64> = Vec::with_capacity(raw.len());
            let mut res: Vec<f64> = Vec::with_capacity(raw.len());
            let mut ims: Vec<f64> = Vec::with_capacity(raw.len());

            let mut pos = 0usize;
            while pos < raw.len() {
                let c = raw[pos].0;
                let mut sre = raw[pos].1;
                let mut sim = raw[pos].2;
                pos += 1;
                while pos < raw.len() && raw[pos].0 == c {
                    sre += raw[pos].1;
                    sim += raw[pos].2;
                    pos += 1;
                }
                if sre != 0.0 || sim != 0.0 {
                    cols.push(c as i64);
                    res.push(sre);
                    ims.push(sim);
                }
            }
            (cols, res, ims)
        })
        .collect();

    let mut red_indptr = Vec::with_capacity(orbit.n_red + 1);
    red_indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &rows {
        total_nnz += r.0.len();
        red_indptr.push(total_nnz as i64);
    }
    let mut red_indices = Vec::with_capacity(total_nnz);
    let mut red_re = Vec::with_capacity(total_nnz);
    let mut red_im = Vec::with_capacity(total_nnz);
    for (c, re, im) in rows {
        red_indices.extend(c);
        red_re.extend(re);
        red_im.extend(im);
    }

    FoldedCsrData {
        indptr: red_indptr,
        indices: red_indices,
        val_re: red_re,
        val_im: red_im,
    }
}

/// Fold a full complex-symmetric CSR matrix across `d in {1, 2, 3}` commuting mirror symmetries.
///
/// The reduced basis columns `q_r` are normalized so `Q_sigma^T Q_sigma = I` (with each entry
/// `±1/sqrt(|orbit|)`). Therefore:
/// - `A_sigma = Q_sigma^T A Q_sigma` strictly preserves complex symmetry `A_sigma^T = A_sigma`!
/// - `b_sigma = Q_sigma^T b`
/// - `x = sum_sigma Q_sigma x_sigma` (exact reconstruction to machine precision, even for
///   completely asymmetric RHS vectors!).
pub fn fold_symmetric_csr_rs(
    indptr: &[i64],
    indices: &[i64],
    val_re: &[f64],
    val_im: &[f64],
    perms: &[Vec<usize>],
    signs: &[Vec<f64>],
) -> Result<Vec<ParitySubspace>, String> {
    let n = indptr.len().saturating_sub(1);
    let orbits = compute_parity_orbits_rs(n, perms, signs)?;
    let mut subspaces = Vec::with_capacity(orbits.len());

    for orbit in orbits {
        let folded = fold_csr_with_orbit(indptr, indices, val_re, val_im, &orbit);
        subspaces.push(ParitySubspace {
            parities: orbit.parities,
            n_red: orbit.n_red,
            rep_dofs: orbit.rep_dofs,
            full_to_red: orbit.full_to_red,
            full_sign: orbit.full_sign,
            orbit_scale: orbit.orbit_scale,
            indptr: folded.indptr,
            indices: folded.indices,
            val_re: folded.val_re,
            val_im: folded.val_im,
        });
    }

    Ok(subspaces)
}

/// Borrowed split-SoA CSR component tuple `(indptr, indices, val_re, val_im)`.
type CsrComponentRef<'a> = (&'a [i64], &'a [i64], &'a [f64], &'a [f64]);

/// Fold `Q` semi-affine CSR components in one pass, computing parity orbits exactly once.
pub fn fold_symmetric_csr_batch_rs(
    components: &[CsrComponentRef<'_>],
    perms: &[Vec<usize>],
    signs: &[Vec<f64>],
) -> Result<Vec<(ParityOrbit, Vec<FoldedCsrData>)>, String> {
    if components.is_empty() {
        return Err("components must be non-empty".to_string());
    }
    let n = components[0].0.len().saturating_sub(1);
    for (q, c) in components.iter().enumerate() {
        if c.0.len().saturating_sub(1) != n {
            return Err(format!("Component {q} row count mismatch (expected {n})"));
        }
    }
    let orbits = compute_parity_orbits_rs(n, perms, signs)?;
    let mut out = Vec::with_capacity(orbits.len());
    for orbit in orbits {
        let mut folded_list = Vec::with_capacity(components.len());
        for &(ip, ix, vr, vi) in components {
            folded_list.push(fold_csr_with_orbit(ip, ix, vr, vi, &orbit));
        }
        out.push((orbit, folded_list));
    }
    Ok(out)
}

/// PyO3 binding: detect mirror symmetry signed edge permutation `(perm, sign)` for one plane.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn detect_mirror_symmetry_edges<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    edges: PyReadonlyArray2<'py, i64>,
    axis: usize,
    center: f64,
    tol: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let vv = vertices.as_array();
    let ev = edges.as_array();
    if vv.ncols() != 3 || ev.ncols() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected vertices (V, 3) and edges (E, 2)",
        ));
    }
    let verts: Vec<[f64; 3]> = (0..vv.nrows())
        .map(|i| [vv[[i, 0]], vv[[i, 1]], vv[[i, 2]]])
        .collect();
    let edge_vec: Vec<[usize; 2]> = (0..ev.nrows())
        .map(|i| [ev[[i, 0]] as usize, ev[[i, 1]] as usize])
        .collect();

    let (perm, sign) = py
        .allow_threads(|| detect_mirror_symmetry_edges_rs(&verts, &edge_vec, axis, center, tol))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        PyArray1::from_vec(py, perm.into_iter().map(|x| x as i64).collect()),
        PyArray1::from_vec(py, sign),
    ))
}

/// PyO3 binding: fold a CSR matrix across 1, 2, or 3 orthogonal mirror planes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fold_symmetric_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    perms: Vec<PyReadonlyArray1<'py, i64>>,
    signs: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let ip = indptr.as_slice()?;
    let ix = indices.as_slice()?;
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    let perms_rs: Vec<Vec<usize>> = perms
        .iter()
        .map(|p| p.as_slice().map(|s| s.iter().map(|&v| v as usize).collect()))
        .collect::<Result<Vec<_>, _>>()?;
    let signs_rs: Vec<Vec<f64>> = signs
        .iter()
        .map(|s| s.as_slice().map(|sl| sl.to_vec()))
        .collect::<Result<Vec<_>, _>>()?;

    let subs = py
        .allow_threads(|| fold_symmetric_csr_rs(ip, ix, vr, vi, &perms_rs, &signs_rs))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let mut out = Vec::with_capacity(subs.len());
    for sub in subs {
        let d = PyDict::new(py);
        d.set_item("parities", sub.parities)?;
        d.set_item("n_red", sub.n_red)?;
        d.set_item("rep_dofs", PyArray1::from_vec(py, sub.rep_dofs))?;
        d.set_item("full_to_red", PyArray1::from_vec(py, sub.full_to_red))?;
        d.set_item("full_sign", PyArray1::from_vec(py, sub.full_sign))?;
        d.set_item("indptr", PyArray1::from_vec(py, sub.indptr))?;
        d.set_item("indices", PyArray1::from_vec(py, sub.indices))?;
        d.set_item("val_re", PyArray1::from_vec(py, sub.val_re))?;
        d.set_item("val_im", PyArray1::from_vec(py, sub.val_im))?;
        out.push(d);
    }
    Ok(out)
}

/// PyO3 binding: fold `Q` semi-affine CSR components in one pass (computes orbits once).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fold_symmetric_csr_batch<'py>(
    py: Python<'py>,
    indptrs: Vec<PyReadonlyArray1<'py, i64>>,
    indicess: Vec<PyReadonlyArray1<'py, i64>>,
    val_res: Vec<PyReadonlyArray1<'py, f64>>,
    val_ims: Vec<PyReadonlyArray1<'py, f64>>,
    perms: Vec<PyReadonlyArray1<'py, i64>>,
    signs: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let n_q = indptrs.len();
    if indicess.len() != n_q || val_res.len() != n_q || val_ims.len() != n_q {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "All component array lists must have the same length",
        ));
    }
    let ip_slices: Vec<&[i64]> = indptrs.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?;
    let ix_slices: Vec<&[i64]> = indicess.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?;
    let vr_slices: Vec<&[f64]> = val_res.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?;
    let vi_slices: Vec<&[f64]> = val_ims.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?;
    let comp_refs: Vec<CsrComponentRef<'_>> = (0..n_q)
        .map(|q| (ip_slices[q], ix_slices[q], vr_slices[q], vi_slices[q]))
        .collect();

    let perms_rs: Vec<Vec<usize>> = perms
        .iter()
        .map(|p| p.as_slice().map(|s| s.iter().map(|&v| v as usize).collect()))
        .collect::<Result<Vec<_>, _>>()?;
    let signs_rs: Vec<Vec<f64>> = signs
        .iter()
        .map(|s| s.as_slice().map(|sl| sl.to_vec()))
        .collect::<Result<Vec<_>, _>>()?;

    let folded = py
        .allow_threads(|| fold_symmetric_csr_batch_rs(&comp_refs, &perms_rs, &signs_rs))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let mut out = Vec::with_capacity(folded.len());
    for (orbit, comp_list) in folded {
        let d = PyDict::new(py);
        d.set_item("parities", orbit.parities)?;
        d.set_item("n_red", orbit.n_red)?;
        d.set_item("rep_dofs", PyArray1::from_vec(py, orbit.rep_dofs))?;
        d.set_item("full_to_red", PyArray1::from_vec(py, orbit.full_to_red))?;
        d.set_item("full_sign", PyArray1::from_vec(py, orbit.full_sign))?;
        let mut comp_dicts = Vec::with_capacity(comp_list.len());
        for c in comp_list {
            let cd = PyDict::new(py);
            cd.set_item("indptr", PyArray1::from_vec(py, c.indptr))?;
            cd.set_item("indices", PyArray1::from_vec(py, c.indices))?;
            cd.set_item("val_re", PyArray1::from_vec(py, c.val_re))?;
            cd.set_item("val_im", PyArray1::from_vec(py, c.val_im))?;
            comp_dicts.push(cd);
        }
        d.set_item("components", comp_dicts)?;
        out.push(d);
    }
    Ok(out)
}

/// PyO3 binding: project full `(n, nrhs)` RHS into reduced subspace `b_sigma = Q_sigma^T b`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn fold_rhs<'py>(
    py: Python<'py>,
    b_re: PyReadonlyArray2<'py, f64>,
    b_im: PyReadonlyArray2<'py, f64>,
    full_to_red: PyReadonlyArray1<'py, i64>,
    full_sign: PyReadonlyArray1<'py, f64>,
    n_red: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let br = b_re.as_array();
    let bi = b_im.as_array();
    let f2r = full_to_red.as_slice()?;
    let fs = full_sign.as_slice()?;
    let n = f2r.len();
    let nrhs = br.ncols();
    if br.nrows() != n || bi.shape() != br.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "b_re and b_im must share shape (n_full, nrhs)",
        ));
    }
    let mut out_re = vec![0.0f64; n_red * nrhs];
    let mut out_im = vec![0.0f64; n_red * nrhs];
    for i in 0..n {
        let rid = f2r[i];
        if rid < 0 {
            continue;
        }
        let s = fs[i];
        let base = (rid as usize) * nrhs;
        for c in 0..nrhs {
            out_re[base + c] += s * br[[i, c]];
            out_im[base + c] += s * bi[[i, c]];
        }
    }
    Ok((
        PyArray1::from_vec(py, out_re).reshape([n_red, nrhs])?,
        PyArray1::from_vec(py, out_im).reshape([n_red, nrhs])?,
    ))
}

/// PyO3 binding: lift reduced subspace solution back to full space `Q_sigma x_sigma`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn unfold_solution<'py>(
    py: Python<'py>,
    x_red_re: PyReadonlyArray2<'py, f64>,
    x_red_im: PyReadonlyArray2<'py, f64>,
    full_to_red: PyReadonlyArray1<'py, i64>,
    full_sign: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let xr = x_red_re.as_array();
    let xi = x_red_im.as_array();
    let f2r = full_to_red.as_slice()?;
    let fs = full_sign.as_slice()?;
    let n = f2r.len();
    let nrhs = xr.ncols();
    if xi.shape() != xr.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x_red_re and x_red_im must share shape (n_red, nrhs)",
        ));
    }
    let mut out_re = vec![0.0f64; n * nrhs];
    let mut out_im = vec![0.0f64; n * nrhs];
    for i in 0..n {
        let rid = f2r[i];
        if rid < 0 {
            continue;
        }
        let s = fs[i];
        let base = i * nrhs;
        let r = rid as usize;
        for c in 0..nrhs {
            out_re[base + c] = s * xr[[r, c]];
            out_im[base + c] = s * xi[[r, c]];
        }
    }
    Ok((
        PyArray1::from_vec(py, out_re).reshape([n, nrhs])?,
        PyArray1::from_vec(py, out_im).reshape([n, nrhs])?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_1plane_folding_exact_identity() {
        // 4-DOF symmetric complex matrix commuting with swapping (0<->2) and (1<->3)
        let indptr = vec![0i64, 3, 6, 9, 12];
        let indices = vec![0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3];
        let val_re = vec![4.0, -1.0, -0.5, -1.0, 5.0, -0.2, -0.5, 4.0, -1.0, -0.2, -1.0, 5.0];
        let val_im = vec![0.5, 0.1, 0.0, 0.1, 0.7, 0.0, 0.0, 0.5, 0.1, 0.0, 0.1, 0.7];
        let perms = vec![vec![2, 3, 0, 1]];
        let signs = vec![vec![1.0, 1.0, 1.0, 1.0]];
        let subs = fold_symmetric_csr_rs(&indptr, &indices, &val_re, &val_im, &perms, &signs).unwrap();
        assert_eq!(subs.len(), 2);
        assert_eq!(subs[0].n_red, 2);
        assert_eq!(subs[1].n_red, 2);

        let indptr2 = vec![0i64, 1, 2, 3, 4];
        let indices2 = vec![0, 1, 2, 3];
        let vr2 = vec![1.0, 2.0, 1.0, 2.0];
        let vi2 = vec![0.0, 0.0, 0.0, 0.0];
        let comps: Vec<CsrComponentRef<'_>> = vec![
            (&indptr, &indices, &val_re, &val_im),
            (&indptr2, &indices2, &vr2, &vi2),
        ];
        let batch = fold_symmetric_csr_batch_rs(&comps, &perms, &signs).unwrap();
        assert_eq!(batch.len(), 2);
        for (s, (orb, clist)) in subs.iter().zip(batch.iter()) {
            assert_eq!(orb.n_red, s.n_red);
            assert_eq!(clist[0].indptr, s.indptr);
            assert_eq!(clist[0].indices, s.indices);
            assert_eq!(clist[0].val_re, s.val_re);
            assert_eq!(clist[0].val_im, s.val_im);
        }
    }
}
