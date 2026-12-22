//! Deterministic `rayon` Gather-by-DOF 3D hierarchical p=2 Nedelec (20-DOF tet) assembly.
//!
//! Matches `python/rfauto_helm/fem/nedelec_p2_ref.py` (Iron Rule 10 golden reference) using
//! the identical 27-point Duffy-Gauss-Legendre (3x3x3) positive-weight quadrature rule on the
//! reference tetrahedron (exact up to degree 5; zero FP64 atomics; bit-for-bit reproducible).

use crate::coloring::build_gather_by_dof_map_rs;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

// Exact 4-point (for u) and 3-point (for v, w) Gauss-Legendre nodes & weights on [0, 1].
const GL4_X: [f64; 4] = [
    0.06943184420297371,
    0.33000947820757187,
    0.6699905217924281,
    0.9305681557970262,
];
const GL4_W: [f64; 4] = [
    0.17392742256872692,
    0.3260725774312731,
    0.3260725774312731,
    0.17392742256872692,
];
const GL3_X: [f64; 3] = [
    0.11270166537925831,
    0.5,
    0.8872983346207417,
];
const GL3_W: [f64; 3] = [
    0.2777777777777778,
    0.4444444444444444,
    0.2777777777777778,
];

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
fn det3(r0: [f64; 3], r1: [f64; 3], r2: [f64; 3]) -> f64 {
    r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
}

#[inline]
fn duffy_quad36() -> ([[f64; 4]; 36], [f64; 36]) {
    let mut bary = [[0.0f64; 4]; 36];
    let mut wts = [0.0f64; 36];
    let mut idx = 0usize;
    for iu in 0..4 {
        let u = GL4_X[iu];
        let wu = GL4_W[iu];
        let omu = 1.0 - u;
        for iv in 0..3 {
            let v = GL3_X[iv];
            let wv = GL3_W[iv];
            let omv = 1.0 - v;
            for iw in 0..3 {
                let w = GL3_X[iw];
                let ww = GL3_W[iw];
                let l1 = u;
                let l2 = omu * v;
                let l3 = omu * omv * w;
                let l0 = 1.0 - l1 - l2 - l3;
                bary[idx] = [l0, l1, l2, l3];
                wts[idx] = 6.0 * wu * wv * ww * (omu * omu) * omv;
                idx += 1;
            }
        }
    }
    (bary, wts)
}

#[inline]
fn compute_elem_p2_km(
    verts: [[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    bary: &[[f64; 4]; 36],
    w_ref: &[f64; 36],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let e1 = [
        verts[1][0] - verts[0][0],
        verts[1][1] - verts[0][1],
        verts[1][2] - verts[0][2],
    ];
    let e2 = [
        verts[2][0] - verts[0][0],
        verts[2][1] - verts[0][1],
        verts[2][2] - verts[0][2],
    ];
    let e3 = [
        verts[3][0] - verts[0][0],
        verts[3][1] - verts[0][1],
        verts[3][2] - verts[0][2],
    ];
    let det = det3(e1, e2, e3);
    let vol = det.abs() / 6.0;
    if vol <= 0.0 || !vol.is_finite() {
        return Err(format!("Degenerate tetrahedron encountered (volume={vol})"));
    }
    let inv_det = 1.0 / det;
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
    let grad_l = [g0, g1, g2, g3];

    let mut k_loc = vec![0.0f64; 400];
    let mut m_loc = vec![0.0f64; 400];

    // Precompute sorted global vertex indices for gradient edges & faces
    let mut g_edge_pair = [(0usize, 0usize); 6];
    let mut edge_curl = [[0.0f64; 3]; 6];
    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let cr = cross3(grad_l[a], grad_l[b]);
        let s = 2.0 * signs_edge[loc];
        edge_curl[loc] = [s * cr[0], s * cr[1], s * cr[2]];
        g_edge_pair[loc] = if nodes[a] < nodes[b] { (a, b) } else { (b, a) };
    }

    let mut face_trips = [(0usize, 0usize, 0usize); 4];
    let mut face_cross = [([0.0f64; 3], [0.0f64; 3]); 4];
    for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        let mut arr = [a, b, c];
        arr.sort_by_key(|&l| nodes[l]);
        let (i0, i1, i2) = (arr[0], arr[1], arr[2]);
        face_trips[fl] = (i0, i1, i2);
        face_cross[fl] = (
            cross3(grad_l[i1], grad_l[i2]),
            cross3(grad_l[i2], grad_l[i0]),
        );
    }

    // Integrate over all 36 positive-weight quadrature points
    let mut phi = [[0.0f64; 3]; 20];
    let mut cphi = [[0.0f64; 3]; 20];
    for q in 0..36 {
        let l = bary[q];
        let wq = w_ref[q] * vol;

        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            let s = signs_edge[loc];
            phi[loc] = [
                s * (l[a] * grad_l[b][0] - l[b] * grad_l[a][0]),
                s * (l[a] * grad_l[b][1] - l[b] * grad_l[a][1]),
                s * (l[a] * grad_l[b][2] - l[b] * grad_l[a][2]),
            ];
            cphi[loc] = edge_curl[loc];

            let (i0, i1) = g_edge_pair[loc];
            phi[6 + loc] = [
                l[i0] * grad_l[i1][0] + l[i1] * grad_l[i0][0],
                l[i0] * grad_l[i1][1] + l[i1] * grad_l[i0][1],
                l[i0] * grad_l[i1][2] + l[i1] * grad_l[i0][2],
            ];
            cphi[6 + loc] = [0.0, 0.0, 0.0];
        }

        for fl in 0..4 {
            let (i0, i1, i2) = face_trips[fl];
            let (g12, g20) = face_cross[fl];
            let l0 = l[i0];
            let l1 = l[i1];
            let l2 = l[i2];
            let gr0 = grad_l[i0];
            let gr1 = grad_l[i1];
            let gr2 = grad_l[i2];

            let idx1 = 12 + 2 * fl;
            let t1 = [
                l1 * gr2[0] - l2 * gr1[0],
                l1 * gr2[1] - l2 * gr1[1],
                l1 * gr2[2] - l2 * gr1[2],
            ];
            phi[idx1] = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
            let cr1 = cross3(gr0, t1);
            cphi[idx1] = [
                cr1[0] + 2.0 * l0 * g12[0],
                cr1[1] + 2.0 * l0 * g12[1],
                cr1[2] + 2.0 * l0 * g12[2],
            ];

            let idx2 = idx1 + 1;
            let t2 = [
                l2 * gr0[0] - l0 * gr2[0],
                l2 * gr0[1] - l0 * gr2[1],
                l2 * gr0[2] - l0 * gr2[2],
            ];
            phi[idx2] = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
            let cr2 = cross3(gr1, t2);
            cphi[idx2] = [
                cr2[0] + 2.0 * l1 * g20[0],
                cr2[1] + 2.0 * l1 * g20[1],
                cr2[2] + 2.0 * l1 * g20[2],
            ];
        }

        // Accumulate upper triangle then mirror
        for i in 0..20 {
            let row = i * 20;
            let pi = phi[i];
            let ci = cphi[i];
            for j in i..20 {
                let dm = dot3(pi, phi[j]) * wq;
                let dk = dot3(ci, cphi[j]) * wq;
                m_loc[row + j] += dm;
                k_loc[row + j] += dk;
            }
        }
    }
    for i in 0..20 {
        for j in (i + 1)..20 {
            k_loc[j * 20 + i] = k_loc[i * 20 + j];
            m_loc[j * 20 + i] = m_loc[i * 20 + j];
        }
    }
    Ok((k_loc, m_loc))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_nedelec_p2_tet_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray1<'py, f64>,
    eps_im: PyReadonlyArray1<'py, f64>,
    inv_mu_re: PyReadonlyArray1<'py, f64>,
    inv_mu_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps_re.as_slice()?;
    let ei = eps_im.as_slice()?;
    let mr = inv_mu_re.as_slice()?;
    let mi = inv_mu_im.as_slice()?;

    let n_elems = t_arr.nrows();
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    if s_arr.nrows() != n_elems || s_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_signs must have shape (n_tets, 20)",
        ));
    }

    let (bary, w_ref) = duffy_quad36();

    // Flatten elem_dofs as usize for Gather-by-DOF map
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let gather = build_gather_by_dof_map_rs(&flat_dofs, n_elems, 20, n_dofs);

    // Phase 1: Parallel element stiffness/mass integration (zero shared writes)
    let elem_km: Vec<Result<(Vec<f64>, Vec<f64>), String>> = (0..n_elems)
        .into_par_iter()
        .map(|e| {
            let n0 = t_arr[[e, 0]];
            let n1 = t_arr[[e, 1]];
            let n2 = t_arr[[e, 2]];
            let n3 = t_arr[[e, 3]];
            let verts = [
                [v_arr[[n0 as usize, 0]], v_arr[[n0 as usize, 1]], v_arr[[n0 as usize, 2]]],
                [v_arr[[n1 as usize, 0]], v_arr[[n1 as usize, 1]], v_arr[[n1 as usize, 2]]],
                [v_arr[[n2 as usize, 0]], v_arr[[n2 as usize, 1]], v_arr[[n2 as usize, 2]]],
                [v_arr[[n3 as usize, 0]], v_arr[[n3 as usize, 1]], v_arr[[n3 as usize, 2]]],
            ];
            let mut sgn_e = [1.0f64; 6];
            for loc in 0..6 {
                sgn_e[loc] = s_arr[[e, loc]];
            }
            compute_elem_p2_km(verts, [n0, n1, n2, n3], sgn_e, &bary, &w_ref)
        })
        .collect();

    let mut km_ok = Vec::with_capacity(n_elems);
    for item in elem_km {
        match item {
            Ok(pair) => km_ok.push(pair),
            Err(msg) => return Err(pyo3::exceptions::PyValueError::new_err(msg)),
        }
    }

    // Phase 2: Deterministic Gather-by-DOF reduction (zero FP64 atomics, sorted column keys)
    type RowTuple = (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let rows_data: Vec<RowTuple> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let start = gather.dof_ptr[row];
            let end = gather.dof_ptr[row + 1];
            let mut entries: Vec<(i64, f64, f64, f64, f64)> = Vec::new();
            for p in start..end {
                let e = gather.elem_ids[p];
                let li = gather.local_pos[p];
                let (ref k_loc, ref m_loc) = km_ok[e];
                let row_off = li * 20;
                let er_e = er[e];
                let ei_e = ei[e];
                let mr_e = mr[e];
                let mi_e = mi[e];
                for lj in 0..20 {
                    let col = flat_dofs[e * 20 + lj] as i64;
                    let kv = k_loc[row_off + lj];
                    let mv = m_loc[row_off + lj];
                    entries.push((col, kv * mr_e, kv * mi_e, mv * er_e, mv * ei_e));
                }
            }
            entries.sort_by_key(|t| t.0);
            let mut cols = Vec::with_capacity(entries.len());
            let mut kre = Vec::with_capacity(entries.len());
            let mut kim = Vec::with_capacity(entries.len());
            let mut mre = Vec::with_capacity(entries.len());
            let mut mim = Vec::with_capacity(entries.len());
            for (c, kr, ki, mr_v, mi_v) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c {
                        let idx = cols.len() - 1;
                        kre[idx] += kr;
                        kim[idx] += ki;
                        mre[idx] += mr_v;
                        mim[idx] += mi_v;
                        continue;
                    }
                }
                cols.push(c);
                kre.push(kr);
                kim.push(ki);
                mre.push(mr_v);
                mim.push(mi_v);
            }
            (cols, kre, kim, mre, mim)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &rows_data {
        total_nnz += r.0.len();
        indptr.push(total_nnz as i64);
    }
    let mut indices = Vec::with_capacity(total_nnz);
    let mut k_re_all = Vec::with_capacity(total_nnz);
    let mut k_im_all = Vec::with_capacity(total_nnz);
    let mut m_re_all = Vec::with_capacity(total_nnz);
    let mut m_im_all = Vec::with_capacity(total_nnz);
    for (c, kr, ki, mv_r, mv_i) in rows_data {
        indices.extend(c);
        k_re_all.extend(kr);
        k_im_all.extend(ki);
        m_re_all.extend(mv_r);
        m_im_all.extend(mv_i);
    }

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re_all))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im_all))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re_all))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im_all))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

type ElemAniso = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_elem_p2_aniso_km(
    verts: [[f64; 3]; 4],
    nodes: [i64; 4],
    signs_edge: [f64; 6],
    eps_re: [f64; 3],
    eps_im: [f64; 3],
    inv_mu_re: [f64; 3],
    inv_mu_im: [f64; 3],
    bary: &[[f64; 4]; 36],
    w_ref: &[f64; 36],
) -> Result<ElemAniso, String> {
    let e1 = [
        verts[1][0] - verts[0][0],
        verts[1][1] - verts[0][1],
        verts[1][2] - verts[0][2],
    ];
    let e2 = [
        verts[2][0] - verts[0][0],
        verts[2][1] - verts[0][1],
        verts[2][2] - verts[0][2],
    ];
    let e3 = [
        verts[3][0] - verts[0][0],
        verts[3][1] - verts[0][1],
        verts[3][2] - verts[0][2],
    ];
    let det = det3(e1, e2, e3);
    let vol = det.abs() / 6.0;
    if vol <= 0.0 || !vol.is_finite() {
        return Err(format!("Degenerate tetrahedron encountered (volume={vol})"));
    }
    let inv_det = 1.0 / det;
    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);
    let g1 = [c23[0] * inv_det, c23[1] * inv_det, c23[2] * inv_det];
    let g2 = [c31[0] * inv_det, c31[1] * inv_det, c31[2] * inv_det];
    let g3 = [c12[0] * inv_det, c12[1] * inv_det, c12[2] * inv_det];
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    let grad_l = [g0, g1, g2, g3];

    let mut g_edge_pair = [(0usize, 0usize); 6];
    let mut edge_curl = [[0.0f64; 3]; 6];
    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let cr = cross3(grad_l[a], grad_l[b]);
        let s = 2.0 * signs_edge[loc];
        edge_curl[loc] = [s * cr[0], s * cr[1], s * cr[2]];
        g_edge_pair[loc] = if nodes[a] < nodes[b] { (a, b) } else { (b, a) };
    }

    let mut face_trips = [(0usize, 0usize, 0usize); 4];
    let mut face_cross = [([0.0f64; 3], [0.0f64; 3]); 4];
    for (fl, &(a, b, c)) in LOCAL_FACES.iter().enumerate() {
        let mut arr = [a, b, c];
        arr.sort_by_key(|&l| nodes[l]);
        let (i0, i1, i2) = (arr[0], arr[1], arr[2]);
        face_trips[fl] = (i0, i1, i2);
        face_cross[fl] = (cross3(grad_l[i1], grad_l[i2]), cross3(grad_l[i2], grad_l[i0]));
    }

    let mut k_re = vec![0.0f64; 400];
    let mut k_im = vec![0.0f64; 400];
    let mut m_re = vec![0.0f64; 400];
    let mut m_im = vec![0.0f64; 400];

    let mut phi = [[0.0f64; 3]; 20];
    let mut cphi = [[0.0f64; 3]; 20];
    for q in 0..36 {
        let l = bary[q];
        let wq = w_ref[q] * vol;

        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            let s = signs_edge[loc];
            phi[loc] = [
                s * (l[a] * grad_l[b][0] - l[b] * grad_l[a][0]),
                s * (l[a] * grad_l[b][1] - l[b] * grad_l[a][1]),
                s * (l[a] * grad_l[b][2] - l[b] * grad_l[a][2]),
            ];
            cphi[loc] = edge_curl[loc];

            let (i0, i1) = g_edge_pair[loc];
            phi[6 + loc] = [
                l[i0] * grad_l[i1][0] + l[i1] * grad_l[i0][0],
                l[i0] * grad_l[i1][1] + l[i1] * grad_l[i0][1],
                l[i0] * grad_l[i1][2] + l[i1] * grad_l[i0][2],
            ];
            cphi[6 + loc] = [0.0, 0.0, 0.0];
        }

        for fl in 0..4 {
            let (i0, i1, i2) = face_trips[fl];
            let (g12, g20) = face_cross[fl];
            let (l0, l1, l2) = (l[i0], l[i1], l[i2]);
            let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);

            let idx1 = 12 + 2 * fl;
            let t1 = [
                l1 * gr2[0] - l2 * gr1[0],
                l1 * gr2[1] - l2 * gr1[1],
                l1 * gr2[2] - l2 * gr1[2],
            ];
            phi[idx1] = [l0 * t1[0], l0 * t1[1], l0 * t1[2]];
            let cr1 = cross3(gr0, t1);
            cphi[idx1] = [
                cr1[0] + 2.0 * l0 * g12[0],
                cr1[1] + 2.0 * l0 * g12[1],
                cr1[2] + 2.0 * l0 * g12[2],
            ];

            let idx2 = idx1 + 1;
            let t2 = [
                l2 * gr0[0] - l0 * gr2[0],
                l2 * gr0[1] - l0 * gr2[1],
                l2 * gr0[2] - l0 * gr2[2],
            ];
            phi[idx2] = [l1 * t2[0], l1 * t2[1], l1 * t2[2]];
            let cr2 = cross3(gr1, t2);
            cphi[idx2] = [
                cr2[0] + 2.0 * l1 * g20[0],
                cr2[1] + 2.0 * l1 * g20[1],
                cr2[2] + 2.0 * l1 * g20[2],
            ];
        }

        for i in 0..20 {
            let row = i * 20;
            let pi = phi[i];
            let ci = cphi[i];
            for j in i..20 {
                let pj = phi[j];
                let cj = cphi[j];
                let p0 = pi[0] * pj[0];
                let p1 = pi[1] * pj[1];
                let p2 = pi[2] * pj[2];
                let c0 = ci[0] * cj[0];
                let c1 = ci[1] * cj[1];
                let c2 = ci[2] * cj[2];
                m_re[row + j] += (eps_re[0] * p0 + eps_re[1] * p1 + eps_re[2] * p2) * wq;
                m_im[row + j] += (eps_im[0] * p0 + eps_im[1] * p1 + eps_im[2] * p2) * wq;
                k_re[row + j] += (inv_mu_re[0] * c0 + inv_mu_re[1] * c1 + inv_mu_re[2] * c2) * wq;
                k_im[row + j] += (inv_mu_im[0] * c0 + inv_mu_im[1] * c1 + inv_mu_im[2] * c2) * wq;
            }
        }
    }
    for i in 0..20 {
        for j in (i + 1)..20 {
            let u = i * 20 + j;
            let lo = j * 20 + i;
            k_re[lo] = k_re[u];
            k_im[lo] = k_im[u];
            m_re[lo] = m_re[u];
            m_im[lo] = m_im[u];
        }
    }
    Ok((k_re, k_im, m_re, m_im))
}

/// Assemble 3D hierarchical `p=2` Nedelec CSR matrices with diagonal complex anisotropic tensors
/// `(eps_x, eps_y, eps_z)` and `(inv_mu_x, inv_mu_y, inv_mu_z)` (supports 3D UPML & biaxial media).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_nedelec_p2_tet_aniso_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray2<'py, f64>,
    eps_im: PyReadonlyArray2<'py, f64>,
    inv_mu_re: PyReadonlyArray2<'py, f64>,
    inv_mu_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let d_arr = elem_dofs.as_array();
    let s_arr = elem_signs.as_array();
    let er = eps_re.as_array();
    let ei = eps_im.as_array();
    let mr = inv_mu_re.as_array();
    let mi = inv_mu_im.as_array();

    let n_elems = t_arr.nrows();
    if d_arr.nrows() != n_elems || d_arr.ncols() != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    if er.nrows() != n_elems
        || er.ncols() != 3
        || ei.nrows() != n_elems
        || ei.ncols() != 3
        || mr.nrows() != n_elems
        || mr.ncols() != 3
        || mi.nrows() != n_elems
        || mi.ncols() != 3
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Anisotropic tensors must have shape (n_tets, 3)",
        ));
    }

    let (bary, w_ref) = duffy_quad36();
    let mut flat_dofs = Vec::with_capacity(n_elems * 20);
    for e in 0..n_elems {
        for loc in 0..20 {
            flat_dofs.push(d_arr[[e, loc]] as usize);
        }
    }
    let gather = build_gather_by_dof_map_rs(&flat_dofs, n_elems, 20, n_dofs);

    type ElemAniso = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let elem_km: Vec<Result<ElemAniso, String>> = (0..n_elems)
        .into_par_iter()
        .map(|e| {
            let n0 = t_arr[[e, 0]];
            let n1 = t_arr[[e, 1]];
            let n2 = t_arr[[e, 2]];
            let n3 = t_arr[[e, 3]];
            let verts = [
                [v_arr[[n0 as usize, 0]], v_arr[[n0 as usize, 1]], v_arr[[n0 as usize, 2]]],
                [v_arr[[n1 as usize, 0]], v_arr[[n1 as usize, 1]], v_arr[[n1 as usize, 2]]],
                [v_arr[[n2 as usize, 0]], v_arr[[n2 as usize, 1]], v_arr[[n2 as usize, 2]]],
                [v_arr[[n3 as usize, 0]], v_arr[[n3 as usize, 1]], v_arr[[n3 as usize, 2]]],
            ];
            let mut sgn_e = [1.0f64; 6];
            for loc in 0..6 {
                sgn_e[loc] = s_arr[[e, loc]];
            }
            compute_elem_p2_aniso_km(
                verts,
                [n0, n1, n2, n3],
                sgn_e,
                [er[[e, 0]], er[[e, 1]], er[[e, 2]]],
                [ei[[e, 0]], ei[[e, 1]], ei[[e, 2]]],
                [mr[[e, 0]], mr[[e, 1]], mr[[e, 2]]],
                [mi[[e, 0]], mi[[e, 1]], mi[[e, 2]]],
                &bary,
                &w_ref,
            )
        })
        .collect();

    let mut km_ok = Vec::with_capacity(n_elems);
    for item in elem_km {
        match item {
            Ok(tup) => km_ok.push(tup),
            Err(msg) => return Err(pyo3::exceptions::PyValueError::new_err(msg)),
        }
    }

    type RowTuple = (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let rows_data: Vec<RowTuple> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let start = gather.dof_ptr[row];
            let end = gather.dof_ptr[row + 1];
            let mut entries: Vec<(i64, f64, f64, f64, f64)> = Vec::new();
            for p in start..end {
                let e = gather.elem_ids[p];
                let li = gather.local_pos[p];
                let (ref kr_loc, ref ki_loc, ref mr_loc, ref mi_loc) = km_ok[e];
                let row_off = li * 20;
                for lj in 0..20 {
                    let col = flat_dofs[e * 20 + lj] as i64;
                    let idx = row_off + lj;
                    entries.push((col, kr_loc[idx], ki_loc[idx], mr_loc[idx], mi_loc[idx]));
                }
            }
            entries.sort_by_key(|t| t.0);
            let mut cols = Vec::with_capacity(entries.len());
            let mut kre = Vec::with_capacity(entries.len());
            let mut kim = Vec::with_capacity(entries.len());
            let mut mre = Vec::with_capacity(entries.len());
            let mut mim = Vec::with_capacity(entries.len());
            for (c, kr, ki, mr_v, mi_v) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c {
                        let idx = cols.len() - 1;
                        kre[idx] += kr;
                        kim[idx] += ki;
                        mre[idx] += mr_v;
                        mim[idx] += mi_v;
                        continue;
                    }
                }
                cols.push(c);
                kre.push(kr);
                kim.push(ki);
                mre.push(mr_v);
                mim.push(mi_v);
            }
            (cols, kre, kim, mre, mim)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &rows_data {
        total_nnz += r.0.len();
        indptr.push(total_nnz as i64);
    }
    let mut indices = Vec::with_capacity(total_nnz);
    let mut k_re_all = Vec::with_capacity(total_nnz);
    let mut k_im_all = Vec::with_capacity(total_nnz);
    let mut m_re_all = Vec::with_capacity(total_nnz);
    let mut m_im_all = Vec::with_capacity(total_nnz);
    for (c, kr, ki, mv_r, mv_i) in rows_data {
        indices.extend(c);
        k_re_all.extend(kr);
        k_im_all.extend(ki);
        m_re_all.extend(mv_r);
        m_im_all.extend(mv_i);
    }

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re_all))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im_all))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re_all))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im_all))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}
