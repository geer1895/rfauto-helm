//! Fast pure-Rust (`rayon`) topology extraction, triangle-to-tet lookup,
//! CSR submatrix slicing, and fused SoA semi-affine linear combinations for 3D `p=2` FEM.
//!
//! Strictly deterministic, portable (zero `-C target-cpu=native`, zero OpenMP), and
//! parity-tested against the NumPy/SciPy FP64 golden reference (`<= 1e-12`).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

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

/// Extract canonically numbered 20-DOF `p=2` Nedelec topology matching the Python reference.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn extract_tet_p2_dofs_rs<'py>(
    py: Python<'py>,
    tets: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let tets_v = tets.as_array();
    let n_tets = tets_v.nrows();
    if tets_v.ncols() != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tets must have shape (n_tets, 4)",
        ));
    }

    let mut edge_map: HashMap<(i64, i64), i64> = HashMap::with_capacity(n_tets * 2 + 16);
    let mut face_map: HashMap<(i64, i64, i64), i64> = HashMap::with_capacity(n_tets * 2 + 16);
    let mut edges_vec: Vec<[i64; 2]> = Vec::with_capacity(n_tets * 2 + 16);
    let mut faces_vec: Vec<[i64; 3]> = Vec::with_capacity(n_tets * 2 + 16);
    let mut elem_dofs = vec![0i64; n_tets * 20];
    let mut elem_signs = vec![1.0f64; n_tets * 20];

    for e in 0..n_tets {
        let nd = [
            tets_v[[e, 0]],
            tets_v[[e, 1]],
            tets_v[[e, 2]],
            tets_v[[e, 3]],
        ];
        if nd.iter().any(|&v| v < 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative vertex index",
            ));
        }
        let base = e * 20;
        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            let u = nd[a];
            let v = nd[b];
            let (key, sgn) = if u < v {
                ((u, v), 1.0)
            } else {
                ((v, u), -1.0)
            };
            let eid = match edge_map.get(&key) {
                Some(&id) => id,
                None => {
                    let id = edges_vec.len() as i64;
                    edges_vec.push([key.0, key.1]);
                    edge_map.insert(key, id);
                    id
                }
            };
            elem_dofs[base + loc] = eid;
            elem_dofs[base + 6 + loc] = eid;
            elem_signs[base + loc] = sgn;
            elem_signs[base + 6 + loc] = 1.0;
        }
        for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
            let key = sort3(nd[a], nd[b], nd[c]);
            let fid = match face_map.get(&key) {
                Some(&id) => id,
                None => {
                    let id = faces_vec.len() as i64;
                    faces_vec.push([key.0, key.1, key.2]);
                    face_map.insert(key, id);
                    id
                }
            };
            elem_dofs[base + 12 + 2 * fl] = fid;
            elem_dofs[base + 12 + 2 * fl + 1] = fid;
        }
    }

    let n_edges = edges_vec.len() as i64;
    let n_faces = faces_vec.len() as i64;
    elem_dofs.par_chunks_mut(20).for_each(|row| {
        for loc in 0..6 {
            row[6 + loc] += n_edges;
        }
        for fl in 0..4 {
            let f0 = row[12 + 2 * fl];
            row[12 + 2 * fl] = 2 * n_edges + 2 * f0;
            row[12 + 2 * fl + 1] = 2 * n_edges + 2 * f0 + 1;
        }
    });

    let mut edges_flat = Vec::with_capacity(edges_vec.len() * 2);
    for e in &edges_vec {
        edges_flat.push(e[0]);
        edges_flat.push(e[1]);
    }
    let mut faces_flat = Vec::with_capacity(faces_vec.len() * 3);
    for f in &faces_vec {
        faces_flat.push(f[0]);
        faces_flat.push(f[1]);
        faces_flat.push(f[2]);
    }

    let edges_arr = PyArray1::from_vec(py, edges_flat).reshape((edges_vec.len(), 2))?;
    let faces_arr = PyArray1::from_vec(py, faces_flat).reshape((faces_vec.len(), 3))?;
    let d = PyDict::new(py);
    d.set_item("edges", edges_arr)?;
    d.set_item("faces", faces_arr)?;
    let ed_arr = PyArray1::from_vec(py, elem_dofs).reshape((n_tets, 20))?;
    let es_arr = PyArray1::from_vec(py, elem_signs).reshape((n_tets, 20))?;
    d.set_item("elem_dofs", ed_arr)?;
    d.set_item("elem_signs", es_arr)?;
    d.set_item("n_dofs", 2 * n_edges + 2 * n_faces)?;
    Ok(d)
}

/// Map every query triangle `(v0, v1, v2)` to its owning tetrahedron index (last-seen matching
/// Python dict semantics, or `-1` when not found).
#[pyfunction]
pub fn lookup_tri_owners_rs<'py>(
    py: Python<'py>,
    tets: PyReadonlyArray2<'py, i64>,
    query_tris: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let tets_v = tets.as_array();
    let q_v = query_tris.as_array();
    if tets_v.ncols() != 4 || q_v.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tets must be (n_tets, 4) and query_tris must be (n_q, 3)",
        ));
    }
    let n_tets = tets_v.nrows();
    let mut map: HashMap<(i64, i64, i64), i64> = HashMap::with_capacity(n_tets * 2 + 16);
    for e in 0..n_tets {
        let nd = [
            tets_v[[e, 0]],
            tets_v[[e, 1]],
            tets_v[[e, 2]],
            tets_v[[e, 3]],
        ];
        if nd.iter().any(|&v| v < 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative vertex index",
            ));
        }
        for &(a, b, c) in &LOCAL_FACES {
            map.insert(sort3(nd[a], nd[b], nd[c]), e as i64);
        }
    }
    let n_q = q_v.nrows();
    let mut owners = vec![-1i64; n_q];
    for i in 0..n_q {
        let key = sort3(q_v[[i, 0]], q_v[[i, 1]], q_v[[i, 2]]);
        if let Some(&e) = map.get(&key) {
            owners[i] = e;
        }
    }
    Ok(PyArray1::from_vec(py, owners))
}

/// Extract principal submatrix `A[keep_dofs, keep_dofs]` from a complex CSR matrix in parallel.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn slice_csr_submatrix_rs<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    val_re: PyReadonlyArray1<'py, f64>,
    val_im: PyReadonlyArray1<'py, f64>,
    n_total: usize,
    keep_dofs: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ip = indptr.as_slice()?;
    let ix = indices.as_slice()?;
    let vr = val_re.as_slice()?;
    let vi = val_im.as_slice()?;
    let keep = keep_dofs.as_slice()?;

    if ip.len() != n_total + 1 || ip.first().copied().unwrap_or(-1) != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "indptr must have length n_total + 1 starting at 0",
        ));
    }
    for r in 0..n_total {
        if ip[r] < 0 || ip[r + 1] < ip[r] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "indptr must be non-negative and non-decreasing",
            ));
        }
    }
    if (ip[n_total] as usize) != ix.len() || vr.len() != ix.len() || vi.len() != ix.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "CSR indptr/indices/values length mismatch",
        ));
    }
    for &c in ix {
        if c < 0 || (c as usize) >= n_total {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "CSR indices contains negative or out-of-range column index",
            ));
        }
    }

    let mut g2l = vec![-1i64; n_total];
    for (loc, &g) in keep.iter().enumerate() {
        if g < 0 || (g as usize) >= n_total {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "keep_dofs contains out-of-range index",
            ));
        }
        if g2l[g as usize] >= 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "keep_dofs contains duplicate index {g}"
            )));
        }
        g2l[g as usize] = loc as i64;
    }

    let n_k = keep.len();
    let row_counts: Vec<usize> = keep
        .par_iter()
        .map(|&g| {
            let start = ip[g as usize] as usize;
            let end = ip[g as usize + 1] as usize;
            let mut cnt = 0usize;
            for &col in &ix[start..end] {
                if g2l[col as usize] >= 0 {
                    cnt += 1;
                }
            }
            cnt
        })
        .collect();

    let mut new_ip = vec![0i64; n_k + 1];
    for i in 0..n_k {
        new_ip[i + 1] = new_ip[i] + row_counts[i] as i64;
    }
    let nnz = new_ip[n_k] as usize;
    let mut new_ix = vec![0i64; nnz];
    let mut new_vr = vec![0.0f64; nnz];
    let mut new_vi = vec![0.0f64; nnz];

    // Safe disjoint writes per row; sort per row when `keep` is not strictly ascending
    let sorted_keep = keep.windows(2).all(|w| w[0] < w[1]);
    let row_chunks: Vec<(Vec<i64>, Vec<f64>, Vec<f64>)> = keep
        .par_iter()
        .enumerate()
        .map(|(i, &g)| {
            let start = ip[g as usize] as usize;
            let end = ip[g as usize + 1] as usize;
            let cap = row_counts[i];
            if sorted_keep {
                let mut r_ix = Vec::with_capacity(cap);
                let mut r_vr = Vec::with_capacity(cap);
                let mut r_vi = Vec::with_capacity(cap);
                for p in start..end {
                    let lc = g2l[ix[p] as usize];
                    if lc >= 0 {
                        r_ix.push(lc);
                        r_vr.push(vr[p]);
                        r_vi.push(vi[p]);
                    }
                }
                (r_ix, r_vr, r_vi)
            } else {
                let mut entries: Vec<(i64, f64, f64)> = Vec::with_capacity(cap);
                for p in start..end {
                    let lc = g2l[ix[p] as usize];
                    if lc >= 0 {
                        entries.push((lc, vr[p], vi[p]));
                    }
                }
                entries.sort_unstable_by_key(|e| e.0);
                let mut r_ix = Vec::with_capacity(entries.len());
                let mut r_vr = Vec::with_capacity(entries.len());
                let mut r_vi = Vec::with_capacity(entries.len());
                for (c, re, im) in entries {
                    r_ix.push(c);
                    r_vr.push(re);
                    r_vi.push(im);
                }
                (r_ix, r_vr, r_vi)
            }
        })
        .collect();

    for (i, (r_ix, r_vr, r_vi)) in row_chunks.into_iter().enumerate() {
        let dst = new_ip[i] as usize;
        let len = r_ix.len();
        new_ix[dst..dst + len].copy_from_slice(&r_ix);
        new_vr[dst..dst + len].copy_from_slice(&r_vr);
        new_vi[dst..dst + len].copy_from_slice(&r_vi);
    }

    let d = PyDict::new(py);
    d.set_item("indptr", PyArray1::from_vec(py, new_ip))?;
    d.set_item("indices", PyArray1::from_vec(py, new_ix))?;
    d.set_item("val_re", PyArray1::from_vec(py, new_vr))?;
    d.set_item("val_im", PyArray1::from_vec(py, new_vi))?;
    d.set_item("shape", n_k)?;
    Ok(d)
}

/// Fused `rayon`-parallel split-SoA linear combination `out = sum_q c_q * comp_q`
/// on pre-aligned CSR data arrays of shape `(Q, nnz)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn axpby_csr_complex128_soa<'py>(
    py: Python<'py>,
    coeffs_re: PyReadonlyArray1<'py, f64>,
    coeffs_im: PyReadonlyArray1<'py, f64>,
    comp_re: PyReadonlyArray2<'py, f64>,
    comp_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let cr = coeffs_re.as_slice()?;
    let ci = coeffs_im.as_slice()?;
    let ar = comp_re.as_array();
    let ai = comp_im.as_array();
    let q = cr.len();
    if ci.len() != q || ar.nrows() != q || ai.nrows() != q || ar.ncols() != ai.ncols() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in axpby_csr_complex128_soa",
        ));
    }
    let nnz = ar.ncols();
    let mut out_re = vec![0.0f64; nnz];
    let mut out_im = vec![0.0f64; nnz];

    let ar_s = ar
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("comp_re must be C-contiguous"))?;
    let ai_s = ai
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("comp_im must be C-contiguous"))?;

    const CHUNK: usize = 4096;
    out_re
        .par_chunks_mut(CHUNK)
        .zip(out_im.par_chunks_mut(CHUNK))
        .enumerate()
        .for_each(|(ci_blk, (or_blk, oi_blk))| {
            let start = ci_blk * CHUNK;
            let len = or_blk.len();
            for row in 0..q {
                let c_re = cr[row];
                let c_im = ci[row];
                if c_re == 0.0 && c_im == 0.0 {
                    continue;
                }
                let r_off = row * nnz + start;
                let xr = &ar_s[r_off..r_off + len];
                let xi = &ai_s[r_off..r_off + len];
                for k in 0..len {
                    or_blk[k] += c_re * xr[k] - c_im * xi[k];
                    oi_blk[k] += c_re * xi[k] + c_im * xr[k];
                }
            }
        });

    Ok((PyArray1::from_vec(py, out_re), PyArray1::from_vec(py, out_im)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sort3_orders_all_permutations() {
        assert_eq!(sort3(3, 1, 2), (1, 2, 3));
        assert_eq!(sort3(2, 3, 1), (1, 2, 3));
        assert_eq!(sort3(3, 2, 1), (1, 2, 3));
        assert_eq!(sort3(1, 2, 3), (1, 2, 3));
    }
}
