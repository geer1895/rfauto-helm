//! Pure-Rust deterministic `rayon`-parallel 3D 10-node quadratic (`P2`) linear thermo-elastic FEA.
//!
//! Assembles the exact symmetric 30-DOF/tet structural stiffness matrix `K_el` and thermal load
//! vector `f_th` via 11-point Keast degree-4 quadrature (exact for both straight and isoparametric
//! curved `P2` tetrahedra) with zero C/C++ OpenMP and zero atomic contention, and evaluates exact
//! element Cauchy stress tensors and von Mises equivalent stress.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

type ElemLocalKf = ([f64; 900], [f64; 30]);
type CsrAssemblyOut = (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>);
type NodeRowTriad = [(Vec<i64>, Vec<f64>, f64); 3];

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

const G_REF: [[f64; 3]; 4] = [
    [-1.0, -1.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

/// 11-point Keast degree-4 symmetric quadrature rule on the reference tetrahedron.
fn keast11_rule() -> ([[f64; 4]; 11], [f64; 11]) {
    let a = 11.0 / 14.0;
    let b = 1.0 / 14.0;
    let s = (5.0_f64 / 14.0_f64).sqrt();
    let p = 0.25 * (1.0 + s);
    let m = 0.25 * (1.0 - s);
    let pts = [
        [0.25, 0.25, 0.25, 0.25],
        [a, b, b, b],
        [b, a, b, b],
        [b, b, a, b],
        [b, b, b, a],
        [p, p, m, m],
        [p, m, p, m],
        [p, m, m, p],
        [m, p, p, m],
        [m, p, m, p],
        [m, m, p, p],
    ];
    let w0 = 6.0 * (-74.0 / 5625.0);
    let w1 = 6.0 * (343.0 / 45000.0);
    let w2 = 6.0 * (56.0 / 2250.0);
    let wts = [w0, w1, w1, w1, w1, w2, w2, w2, w2, w2, w2];
    (pts, wts)
}

#[inline]
fn p2_shape_and_ref_grads(bary: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    let mut n = [0.0f64; 10];
    let mut dn = [[0.0f64; 3]; 10];
    for k in 0..4 {
        let lk = bary[k];
        n[k] = lk * (2.0 * lk - 1.0);
        let c = 4.0 * lk - 1.0;
        dn[k] = [c * G_REF[k][0], c * G_REF[k][1], c * G_REF[k][2]];
    }
    for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        let la = bary[a];
        let lb = bary[b];
        n[4 + loc] = 4.0 * la * lb;
        dn[4 + loc] = [
            4.0 * (lb * G_REF[a][0] + la * G_REF[b][0]),
            4.0 * (lb * G_REF[a][1] + la * G_REF[b][1]),
            4.0 * (lb * G_REF[a][2] + la * G_REF[b][2]),
        ];
    }
    (n, dn)
}

#[inline]
fn inv3_and_det(m: [[f64; 3]; 3]) -> Option<([[f64; 3]; 3], f64)> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() <= 1e-36 {
        return None;
    }
    let inv_d = 1.0 / det;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ];
    Some((inv, det))
}

#[inline]
fn jacobian_from_coords(coords: &[[f64; 3]; 10], dn: &[[f64; 3]; 10]) -> [[f64; 3]; 3] {
    let mut j = [[0.0f64; 3]; 3];
    for k in 0..10 {
        let ck = coords[k];
        let dnk = dn[k];
        for i in 0..3 {
            let ci = ck[i];
            j[i][0] += ci * dnk[0];
            j[i][1] += ci * dnk[1];
            j[i][2] += ci * dnk[2];
        }
    }
    j
}

#[inline]
fn lame_params(youngs_pa: f64, poisson: f64) -> (f64, f64, f64) {
    let mu = youngs_pa / (2.0 * (1.0 + poisson));
    let lam = (youngs_pa * poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let bulk3 = youngs_pa / (1.0 - 2.0 * poisson);
    (lam, mu, bulk3)
}

fn assemble_single_tet_p2(
    coords: &[[f64; 3]; 10],
    dt_loc: &[f64; 10],
    youngs_pa: f64,
    poisson: f64,
    alpha_cte: f64,
    pts: &[[f64; 4]; 11],
    wts: &[f64; 11],
) -> Result<([f64; 900], [f64; 30]), String> {
    let (lam, mu, bulk3) = lame_params(youngs_pa, poisson);
    let mut k_loc = [0.0f64; 900];
    let mut f_loc = [0.0f64; 30];

    for q in 0..11 {
        let (n_q, dn_q) = p2_shape_and_ref_grads(pts[q]);
        let j_mat = jacobian_from_coords(coords, &dn_q);
        let (j_inv, det_j) = inv3_and_det(j_mat)
            .ok_or_else(|| "Degenerate P2 tetrahedron (|det J| <= 1e-36)".to_string())?;
        let wq = wts[q] * (det_j.abs() / 6.0);

        // Physical shape gradients g[a] = J^{-T} dn_q[a]
        let mut g = [[0.0f64; 3]; 10];
        for a in 0..10 {
            let d = dn_q[a];
            g[a] = [
                j_inv[0][0] * d[0] + j_inv[1][0] * d[1] + j_inv[2][0] * d[2],
                j_inv[0][1] * d[0] + j_inv[1][1] * d[1] + j_inv[2][1] * d[2],
                j_inv[0][2] * d[0] + j_inv[1][2] * d[1] + j_inv[2][2] * d[2],
            ];
        }

        // Interpolated temperature rise Delta T(xi_q)
        let mut dt_q = 0.0f64;
        for a in 0..10 {
            dt_q += n_q[a] * dt_loc[a];
        }
        let th_coeff = wq * bulk3 * alpha_cte * dt_q;
        for a in 0..10 {
            f_loc[3 * a] += th_coeff * g[a][0];
            f_loc[3 * a + 1] += th_coeff * g[a][1];
            f_loc[3 * a + 2] += th_coeff * g[a][2];
        }

        // Exact isotropic Lame stiffness block K_ab[p, r] = wq*(lam*g_ap*g_br + mu*g_ar*g_bp + mu*d_pr*(g_a.g_b))
        for (a, &ga) in g.iter().enumerate() {
            for (b, &gb) in g.iter().enumerate().skip(a) {
                let dot_ab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                for p in 0..3 {
                    let row = 3 * a + p;
                    for r in 0..3 {
                        let col = 3 * b + r;
                        let diag_term = if p == r { mu * dot_ab } else { 0.0 };
                        let val = wq * (lam * ga[p] * gb[r] + mu * ga[r] * gb[p] + diag_term);
                        k_loc[row * 30 + col] += val;
                        if a != b {
                            k_loc[col * 30 + row] += val;
                        }
                    }
                }
            }
        }
    }
    Ok((k_loc, f_loc))
}

/// Assemble global symmetric 3D 10-node `P2` thermo-elastic stiffness CSR and thermal load vector.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn assemble_thermo_elastic_p2_csr_rs<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    youngs_pa: PyReadonlyArray1<'py, f64>,
    poisson: PyReadonlyArray1<'py, f64>,
    alpha_cte: PyReadonlyArray1<'py, f64>,
    delta_t_nodes: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = verts10.as_array();
    let t_arr = tets10.as_array();
    let e_sl = youngs_pa.as_slice()?;
    let nu_sl = poisson.as_slice()?;
    let a_sl = alpha_cte.as_slice()?;
    let dt_sl = delta_t_nodes.as_slice()?;

    let n_v = v_arr.nrows();
    let n_t = t_arr.nrows();
    if v_arr.ncols() != 3 || t_arr.ncols() != 10 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected verts10 shape (N, 3) and tets10 shape (M, 10)",
        ));
    }
    if e_sl.len() != n_t || nu_sl.len() != n_t || a_sl.len() != n_t || dt_sl.len() != n_v {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Material or temperature vector length mismatch in assemble_thermo_elastic_p2_csr_rs",
        ));
    }
    for e in 0..n_t {
        if e_sl[e] <= 0.0 || !e_sl[e].is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Young's modulus must be finite and strictly positive",
            ));
        }
        if nu_sl[e] <= -1.0 || nu_sl[e] >= 0.5 || !nu_sl[e].is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Poisson's ratio must satisfy -1.0 < nu < 0.5",
            ));
        }
    }

    let verts: Vec<[f64; 3]> = (0..n_v)
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let tets: Vec<[usize; 10]> = (0..n_t)
        .map(|e| {
            let mut nd = [0usize; 10];
            for k in 0..10 {
                nd[k] = t_arr[[e, k]] as usize;
            }
            nd
        })
        .collect();
    let e_vec = e_sl.to_vec();
    let nu_vec = nu_sl.to_vec();
    let a_vec = a_sl.to_vec();
    let dt_vec = dt_sl.to_vec();

    let n_dofs = 3 * n_v;
    let res = py.allow_threads(|| -> Result<CsrAssemblyOut, String> {
        let (pts, wts) = keast11_rule();
        let elem_res: Result<Vec<ElemLocalKf>, String> = (0..n_t)
            .into_par_iter()
            .map(|e| {
                let nd = tets[e];
                let mut coords = [[0.0f64; 3]; 10];
                let mut dt_loc = [0.0f64; 10];
                for k in 0..10 {
                    coords[k] = verts[nd[k]];
                    dt_loc[k] = dt_vec[nd[k]];
                }
                assemble_single_tet_p2(&coords, &dt_loc, e_vec[e], nu_vec[e], a_vec[e], &pts, &wts)
            })
            .collect();
        let elem_data = elem_res?;

        // Node-to-element adjacency for zero-atomic deterministic CSR assembly
        let mut node_tets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_v];
        for (e, nd) in tets.iter().enumerate() {
            for (lk, &gn) in nd.iter().enumerate() {
                node_tets[gn].push((e, lk));
            }
        }

        let per_node_rows: Vec<NodeRowTriad> = (0..n_v)
            .into_par_iter()
            .map(|gn| {
                let inc = &node_tets[gn];
                let cap = inc.len() * 30;
                let mut e0: Vec<(usize, f64)> = Vec::with_capacity(cap);
                let mut e1: Vec<(usize, f64)> = Vec::with_capacity(cap);
                let mut e2: Vec<(usize, f64)> = Vec::with_capacity(cap);
                let mut f_sum = [0.0f64; 3];
                for &(e, lk) in inc {
                    let nd = tets[e];
                    let (kloc, floc) = &elem_data[e];
                    f_sum[0] += floc[3 * lk];
                    f_sum[1] += floc[3 * lk + 1];
                    f_sum[2] += floc[3 * lk + 2];
                    let r0 = (3 * lk) * 30;
                    let r1 = (3 * lk + 1) * 30;
                    let r2 = (3 * lk + 2) * 30;
                    for (lj, &cn) in nd.iter().enumerate() {
                        let base_c = 3 * cn;
                        let base_l = 3 * lj;
                        for comp in 0..3 {
                            e0.push((base_c + comp, kloc[r0 + base_l + comp]));
                            e1.push((base_c + comp, kloc[r1 + base_l + comp]));
                            e2.push((base_c + comp, kloc[r2 + base_l + comp]));
                        }
                    }
                }
                let pack = |mut entries: Vec<(usize, f64)>| -> (Vec<i64>, Vec<f64>) {
                    entries.sort_unstable_by_key(|p| p.0);
                    let mut cols: Vec<i64> = Vec::with_capacity(entries.len());
                    let mut vals: Vec<f64> = Vec::with_capacity(entries.len());
                    for (c, v) in entries {
                        let ci = c as i64;
                        if let Some(&last_c) = cols.last() {
                            if last_c == ci {
                                if let Some(last_v) = vals.last_mut() {
                                    *last_v += v;
                                }
                                continue;
                            }
                        }
                        cols.push(ci);
                        vals.push(v);
                    }
                    (cols, vals)
                };
                let (c0, v0) = pack(e0);
                let (c1, v1) = pack(e1);
                let (c2, v2) = pack(e2);
                [(c0, v0, f_sum[0]), (c1, v1, f_sum[1]), (c2, v2, f_sum[2])]
            })
            .collect();

        let mut indptr: Vec<i64> = Vec::with_capacity(n_dofs + 1);
        let mut indices: Vec<i64> = Vec::new();
        let mut data: Vec<f64> = Vec::new();
        let mut rhs: Vec<f64> = Vec::with_capacity(n_dofs);
        indptr.push(0);
        for triad in per_node_rows {
            for (cols, vals, fv) in triad {
                indices.extend(cols);
                data.extend(vals);
                rhs.push(fv);
                indptr.push(indices.len() as i64);
            }
        }
        Ok((indptr, indices, data, rhs))
    });

    let (indptr, indices, data, rhs) = res.map_err(pyo3::exceptions::PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("data", PyArray1::from_vec(py, data))?;
    out.set_item("rhs", PyArray1::from_vec(py, rhs))?;
    out.set_item("n_dofs", n_dofs)?;
    Ok(out)
}

/// Evaluate exact per-element centroid Cauchy stress (Voigt Pa) and von Mises stress (MPa)
/// for a 3D 10-node `P2` thermo-elastic displacement field `u_dofs` (`3 * n_verts10`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn eval_thermo_elastic_p2_stress_rs<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    youngs_pa: PyReadonlyArray1<'py, f64>,
    poisson: PyReadonlyArray1<'py, f64>,
    alpha_cte: PyReadonlyArray1<'py, f64>,
    delta_t_nodes: PyReadonlyArray1<'py, f64>,
    u_dofs: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = verts10.as_array();
    let t_arr = tets10.as_array();
    let e_sl = youngs_pa.as_slice()?;
    let nu_sl = poisson.as_slice()?;
    let a_sl = alpha_cte.as_slice()?;
    let dt_sl = delta_t_nodes.as_slice()?;
    let u_sl = u_dofs.as_slice()?;

    let n_v = v_arr.nrows();
    let n_t = t_arr.nrows();
    if u_sl.len() != 3 * n_v || dt_sl.len() != n_v || e_sl.len() != n_t {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in eval_thermo_elastic_p2_stress_rs",
        ));
    }

    let verts: Vec<[f64; 3]> = (0..n_v)
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let tets: Vec<[usize; 10]> = (0..n_t)
        .map(|e| {
            let mut nd = [0usize; 10];
            for k in 0..10 {
                nd[k] = t_arr[[e, k]] as usize;
            }
            nd
        })
        .collect();
    let e_vec = e_sl.to_vec();
    let nu_vec = nu_sl.to_vec();
    let a_vec = a_sl.to_vec();
    let dt_vec = dt_sl.to_vec();
    let u_vec = u_sl.to_vec();

    // Evaluate Cauchy stress at the centroid + 4 corner-biased points and report max von Mises
    let eval_pts: [[f64; 4]; 5] = [
        [0.25, 0.25, 0.25, 0.25],
        [0.5854101966249685, 0.1381966011250105, 0.1381966011250105, 0.1381966011250105],
        [0.1381966011250105, 0.5854101966249685, 0.1381966011250105, 0.1381966011250105],
        [0.1381966011250105, 0.1381966011250105, 0.5854101966249685, 0.1381966011250105],
        [0.1381966011250105, 0.1381966011250105, 0.1381966011250105, 0.5854101966249685],
    ];

    let elem_stress = py.allow_threads(|| -> Result<Vec<([f64; 6], f64, f64)>, String> {
        (0..n_t)
            .into_par_iter()
            .map(|e| {
                let nd = tets[e];
                let mut coords = [[0.0f64; 3]; 10];
                let mut dt_loc = [0.0f64; 10];
                let mut u_loc = [[0.0f64; 3]; 10];
                for k in 0..10 {
                    let gn = nd[k];
                    coords[k] = verts[gn];
                    dt_loc[k] = dt_vec[gn];
                    u_loc[k] = [u_vec[3 * gn], u_vec[3 * gn + 1], u_vec[3 * gn + 2]];
                }
                let (lam, mu, bulk3) = lame_params(e_vec[e], nu_vec[e]);
                let alpha = a_vec[e];

                let mut cen_sig = [0.0f64; 6];
                let mut cen_vm_mpa = 0.0f64;
                let mut max_vm_mpa = 0.0f64;
                for (pi, &bary) in eval_pts.iter().enumerate() {
                    let (n_p, dn_p) = p2_shape_and_ref_grads(bary);
                    let j_mat = jacobian_from_coords(&coords, &dn_p);
                    let (j_inv, _) = inv3_and_det(j_mat)
                        .ok_or_else(|| "Degenerate P2 tetrahedron in stress eval".to_string())?;
                    let mut exx = 0.0f64;
                    let mut eyy = 0.0f64;
                    let mut ezz = 0.0f64;
                    let mut gxy = 0.0f64;
                    let mut gyz = 0.0f64;
                    let mut gzx = 0.0f64;
                    let mut dt_p = 0.0f64;
                    for a in 0..10 {
                        let d = dn_p[a];
                        let gx = j_inv[0][0] * d[0] + j_inv[1][0] * d[1] + j_inv[2][0] * d[2];
                        let gy = j_inv[0][1] * d[0] + j_inv[1][1] * d[1] + j_inv[2][1] * d[2];
                        let gz = j_inv[0][2] * d[0] + j_inv[1][2] * d[1] + j_inv[2][2] * d[2];
                        let ua = u_loc[a];
                        exx += gx * ua[0];
                        eyy += gy * ua[1];
                        ezz += gz * ua[2];
                        gxy += gy * ua[0] + gx * ua[1];
                        gyz += gz * ua[1] + gy * ua[2];
                        gzx += gz * ua[0] + gx * ua[2];
                        dt_p += n_p[a] * dt_loc[a];
                    }
                    let tr_e = exx + eyy + ezz;
                    let th_stress = bulk3 * alpha * dt_p;
                    let sxx = lam * tr_e + 2.0 * mu * exx - th_stress;
                    let syy = lam * tr_e + 2.0 * mu * eyy - th_stress;
                    let szz = lam * tr_e + 2.0 * mu * ezz - th_stress;
                    let sxy = mu * gxy;
                    let syz = mu * gyz;
                    let szx = mu * gzx;
                    let vm_pa = (0.5
                        * ((sxx - syy).powi(2)
                            + (syy - szz).powi(2)
                            + (szz - sxx).powi(2)
                            + 6.0 * (sxy * sxy + syz * syz + szx * szx)))
                    .sqrt();
                    let vm_mpa = vm_pa * 1e-6;
                    if pi == 0 {
                        cen_sig = [sxx, syy, szz, sxy, syz, szx];
                        cen_vm_mpa = vm_mpa;
                    }
                    if vm_mpa > max_vm_mpa {
                        max_vm_mpa = vm_mpa;
                    }
                }
                Ok((cen_sig, cen_vm_mpa, max_vm_mpa))
            })
            .collect()
    });

    let stress_vec = elem_stress.map_err(pyo3::exceptions::PyValueError::new_err)?;
    let mut sig_rows: Vec<Vec<f64>> = Vec::with_capacity(n_t);
    let mut cen_vm = Vec::with_capacity(n_t);
    let mut elem_max_vm = Vec::with_capacity(n_t);
    let mut global_max_vm = 0.0f64;
    for (sig, cvm, mvm) in stress_vec {
        sig_rows.push(sig.to_vec());
        cen_vm.push(cvm);
        elem_max_vm.push(mvm);
        if mvm > global_max_vm {
            global_max_vm = mvm;
        }
    }
    let sig_arr = PyArray2::from_vec2(py, &sig_rows)?;
    let out = PyDict::new(py);
    out.set_item("stress_voigt_pa", sig_arr)?;
    out.set_item("von_mises_centroid_mpa", PyArray1::from_vec(py, cen_vm))?;
    out.set_item("von_mises_elem_max_mpa", PyArray1::from_vec(py, elem_max_vm))?;
    out.set_item("von_mises_max_mpa", global_max_vm)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_p2_tet_coords() -> [[f64; 3]; 10] {
        let c = [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.012, 0.0],
            [0.0, 0.0, 0.008],
        ];
        let mut out = [[0.0f64; 3]; 10];
        out[0..4].copy_from_slice(&c);
        for (loc, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
            out[4 + loc] = [
                0.5 * (c[a][0] + c[b][0]),
                0.5 * (c[a][1] + c[b][1]),
                0.5 * (c[a][2] + c[b][2]),
            ];
        }
        out
    }

    #[test]
    fn test_p2_elastic_stiffness_symmetry_and_rigid_body_zero() {
        let coords = unit_p2_tet_coords();
        let dt = [50.0; 10];
        let (pts, wts) = keast11_rule();
        let (k_loc, _f_loc) =
            assemble_single_tet_p2(&coords, &dt, 117.0e9, 0.34, 1.7e-5, &pts, &wts).unwrap();

        let mut max_sym = 0.0f64;
        let mut k_norm = 0.0f64;
        for i in 0..30 {
            for j in 0..30 {
                let d = (k_loc[i * 30 + j] - k_loc[j * 30 + i]).abs();
                if d > max_sym {
                    max_sym = d;
                }
                k_norm += k_loc[i * 30 + j] * k_loc[i * 30 + j];
            }
        }
        k_norm = k_norm.sqrt();
        assert!(max_sym / k_norm < 1e-14);

        // 3 translations + 3 infinitesimal rotations must lie in the nullspace of K_loc
        for mode in 0..6 {
            let mut u = [0.0f64; 30];
            for a in 0..10 {
                let [x, y, z] = coords[a];
                match mode {
                    0 => u[3 * a] = 1.0,
                    1 => u[3 * a + 1] = 1.0,
                    2 => u[3 * a + 2] = 1.0,
                    3 => {
                        u[3 * a + 1] = -z;
                        u[3 * a + 2] = y;
                    }
                    4 => {
                        u[3 * a] = z;
                        u[3 * a + 2] = -x;
                    }
                    _ => {
                        u[3 * a] = -y;
                        u[3 * a + 1] = x;
                    }
                }
            }
            let u_norm: f64 = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut ku_sq = 0.0f64;
            for i in 0..30 {
                let mut s = 0.0f64;
                for j in 0..30 {
                    s += k_loc[i * 30 + j] * u[j];
                }
                ku_sq += s * s;
            }
            assert!(ku_sq.sqrt() / (k_norm * u_norm) < 1e-13);
        }
    }

    #[test]
    fn test_p2_thermal_load_free_expansion_equilibrium() {
        let coords = unit_p2_tet_coords();
        let alpha = 1.7e-5;
        let dt_val = 65.0;
        let dt = [dt_val; 10];
        let (pts, wts) = keast11_rule();
        let (k_loc, f_loc) =
            assemble_single_tet_p2(&coords, &dt, 117.0e9, 0.34, alpha, &pts, &wts).unwrap();

        let mut u_free = [0.0f64; 30];
        for a in 0..10 {
            u_free[3 * a] = alpha * dt_val * coords[a][0];
            u_free[3 * a + 1] = alpha * dt_val * coords[a][1];
            u_free[3 * a + 2] = alpha * dt_val * coords[a][2];
        }
        let mut err_sq = 0.0f64;
        let mut f_sq = 0.0f64;
        for i in 0..30 {
            let mut ku = 0.0f64;
            for j in 0..30 {
                ku += k_loc[i * 30 + j] * u_free[j];
            }
            err_sq += (ku - f_loc[i]).powi(2);
            f_sq += f_loc[i].powi(2);
        }
        assert!(err_sq.sqrt() / f_sq.sqrt() < 1e-13);
    }
}
