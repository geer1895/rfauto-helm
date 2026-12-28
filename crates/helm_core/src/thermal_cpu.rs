//! Pure-Rust deterministic `rayon`-parallel 3D `P1` steady-state thermal conduction assembler.
//!
//! Assembles the exact symmetric stiffness matrix `K_th[i,j] = int k_th * grad(psi_i) . grad(psi_j) dV`
//! and load vector `rhs[i] = int q_vol * psi_i dV` on the SAME tetrahedral mesh used by EM FEM.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

#[inline]
fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn tet_grads_and_vol(v: [[f64; 3]; 4]) -> ([[f64; 3]; 4], f64) {
    let e10 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
    let e20 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
    let e30 = [v[3][0] - v[0][0], v[3][1] - v[0][1], v[3][2] - v[0][2]];
    let signed_6v = det3(e10, e20, e30);
    if !signed_6v.is_finite() || signed_6v.abs() <= 1.0e-36 {
        return ([[0.0; 3]; 4], 0.0);
    }
    let vol = signed_6v.abs() / 6.0;
    let inv_6v = 1.0 / signed_6v;

    let c23 = cross3(e20, e30);
    let c31 = cross3(e30, e10);
    let c12 = cross3(e10, e20);
    let g1 = [c23[0] * inv_6v, c23[1] * inv_6v, c23[2] * inv_6v];
    let g2 = [c31[0] * inv_6v, c31[1] * inv_6v, c31[2] * inv_6v];
    let g3 = [c12[0] * inv_6v, c12[1] * inv_6v, c12[2] * inv_6v];
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    ([g0, g1, g2, g3], vol)
}

#[pyfunction]
pub fn assemble_thermal_tet_p1_csr<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    k_thermal: PyReadonlyArray1<'py, f64>,
    q_vol: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let t_arr = tets.as_array();
    let k_arr = k_thermal.as_slice()?;
    let q_arr = q_vol.as_slice()?;
    let n_verts = v_arr.nrows();
    let n_tets = t_arr.nrows();

    if t_arr.ncols() != 4 || v_arr.ncols() != 3 || k_arr.len() != n_tets || q_arr.len() != n_tets {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in assemble_thermal_tet_p1_csr",
        ));
    }

    let verts: Vec<[f64; 3]> = (0..n_verts)
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let mut tet_nodes: Vec<[usize; 4]> = Vec::with_capacity(n_tets);
    for e in 0..n_tets {
        let raw = [t_arr[[e, 0]], t_arr[[e, 1]], t_arr[[e, 2]], t_arr[[e, 3]]];
        if raw.iter().any(|&v| v < 0 || (v as usize) >= n_verts) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative or out-of-range vertex index",
            ));
        }
        tet_nodes.push([
            raw[0] as usize,
            raw[1] as usize,
            raw[2] as usize,
            raw[3] as usize,
        ]);
    }

    // Deterministic parallel element contributions
    let elem_data: Vec<([f64; 16], f64)> = (0..n_tets)
        .into_par_iter()
        .map(|e| {
            let nd = tet_nodes[e];
            let v = [verts[nd[0]], verts[nd[1]], verts[nd[2]], verts[nd[3]]];
            let (g, vol) = tet_grads_and_vol(v);
            let ke = k_arr[e] * vol;
            let mut kloc = [0.0f64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    kloc[4 * i + j] = ke * (g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2]);
                }
            }
            (kloc, 0.25 * q_arr[e] * vol)
        })
        .collect();

    // Build deterministic row adjacency (zero atomics!)
    let mut row_tets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_verts];
    for (e, nd) in tet_nodes.iter().enumerate() {
        for (li, &gn) in nd.iter().enumerate() {
            row_tets[gn].push((e, li));
        }
    }

    let row_results: Vec<(Vec<i64>, Vec<f64>, f64)> = (0..n_verts)
        .into_par_iter()
        .map(|row| {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            let mut r_val = 0.0f64;
            for &(e, li) in &row_tets[row] {
                let nd = tet_nodes[e];
                let (kloc, ql) = &elem_data[e];
                r_val += *ql;
                for (lj, &col) in nd.iter().enumerate() {
                    entries.push((col, kloc[4 * li + lj]));
                }
            }
            entries.sort_unstable_by_key(|p| p.0);
            let mut cols: Vec<i64> = Vec::with_capacity(entries.len());
            let mut vals: Vec<f64> = Vec::with_capacity(entries.len());
            for (c, v) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c as i64 {
                        if let Some(last_v) = vals.last_mut() {
                            *last_v += v;
                        }
                        continue;
                    }
                }
                cols.push(c as i64);
                vals.push(v);
            }
            (cols, vals, r_val)
        })
        .collect();

    let mut indptr: Vec<i64> = Vec::with_capacity(n_verts + 1);
    let mut indices: Vec<i64> = Vec::new();
    let mut data: Vec<f64> = Vec::new();
    let mut rhs: Vec<f64> = Vec::with_capacity(n_verts);
    indptr.push(0);
    for (cols, vals, rv) in row_results {
        indices.extend(cols);
        data.extend(vals);
        rhs.push(rv);
        indptr.push(indices.len() as i64);
    }

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("data", PyArray1::from_vec(py, data))?;
    out.set_item("rhs", PyArray1::from_vec(py, rhs))?;
    Ok(out)
}

/// Assemble `P1` Robin convection boundary mass `K_rob` and ambient load `b_rob` on surface tris:
/// `K_rob[a, b] = (h_conv * area / 12) * (1 + delta_ab)`, `b_rob[a] = h_conv * t_ambient_c * area / 3`.
#[pyfunction]
#[pyo3(signature = (vertices, conv_tris, h_conv, t_ambient_c = 25.0))]
pub fn assemble_thermal_robin_bc_p1_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    conv_tris: PyReadonlyArray2<'py, i64>,
    h_conv: PyReadonlyArray1<'py, f64>,
    t_ambient_c: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let v_arr = vertices.as_array();
    let c_arr = conv_tris.as_array();
    let h_slice = h_conv.as_slice()?;
    let n_verts = v_arr.nrows();
    let n_tris = c_arr.nrows();
    if v_arr.ncols() != 3 || c_arr.ncols() != 3 || h_slice.len() != n_tris {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in assemble_thermal_robin_bc_p1_rs",
        ));
    }
    let verts: Vec<[f64; 3]> = (0..n_verts)
        .map(|i| [v_arr[[i, 0]], v_arr[[i, 1]], v_arr[[i, 2]]])
        .collect();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(n_tris);
    for i in 0..n_tris {
        let raw = [c_arr[[i, 0]], c_arr[[i, 1]], c_arr[[i, 2]]];
        if raw.iter().any(|&v| v < 0 || (v as usize) >= n_verts) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "conv_tris contains negative or out-of-range vertex index",
            ));
        }
        tris.push([raw[0] as usize, raw[1] as usize, raw[2] as usize]);
    }
    let h_vec = h_slice.to_vec();

    let (indptr, indices, data, rhs, total_area) = py.allow_threads(|| {
        let per_tri: Vec<([usize; 3], f64, f64)> = (0..n_tris)
            .into_par_iter()
            .map(|ti| {
                let nd = tris[ti];
                let p0 = verts[nd[0]];
                let p1 = verts[nd[1]];
                let p2 = verts[nd[2]];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let nv = cross3(e1, e2);
                let area = 0.5 * (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
                (nd, h_vec[ti].max(0.0), area)
            })
            .collect();

        let mut triplets: Vec<(i64, i64, f64)> = Vec::with_capacity(n_tris * 9);
        let mut rhs_v = vec![0.0f64; n_verts];
        let mut area_sum = 0.0f64;
        for (nd, h, area) in per_tri {
            area_sum += area;
            if area <= 1e-30 || h <= 0.0 {
                continue;
            }
            let k_off = h * area / 12.0;
            let k_diag = 2.0 * k_off;
            let b_node = h * t_ambient_c * area / 3.0;
            for i in 0..3 {
                rhs_v[nd[i]] += b_node;
                for j in 0..3 {
                    triplets.push((
                        nd[i] as i64,
                        nd[j] as i64,
                        if i == j { k_diag } else { k_off },
                    ));
                }
            }
        }
        triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut indptr = vec![0i64; n_verts + 1];
        let mut indices = Vec::with_capacity(triplets.len());
        let mut data = Vec::with_capacity(triplets.len());
        let mut cur_r = -1i64;
        let mut cur_c = -1i64;
        for (r, c, v) in triplets {
            if r == cur_r && c == cur_c {
                if let Some(lv) = data.last_mut() {
                    *lv += v;
                }
            } else {
                cur_r = r;
                cur_c = c;
                indices.push(c);
                data.push(v);
                indptr[(r + 1) as usize] += 1;
            }
        }
        for i in 0..n_verts {
            indptr[i + 1] += indptr[i];
        }
        (indptr, indices, data, rhs_v, area_sum)
    });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("data", PyArray1::from_vec(py, data))?;
    out.set_item("rhs", PyArray1::from_vec(py, rhs))?;
    out.set_item("total_conv_area_m2", total_area)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thermal_unit_tet_row_sum_zero() {
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let (g, vol) = tet_grads_and_vol(v);
        assert!((vol - 1.0 / 6.0).abs() < 1e-15);
        for i in 0..4 {
            let mut s = 0.0;
            for j in 0..4 {
                s += g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2];
            }
            assert!(s.abs() < 1e-14);
        }
    }

    #[test]
    fn test_thermal_robin_triangle_mass_row_sum() {
        // Right triangle with area = 0.5, h = 10.0 => row sum = h * area / 3 = 5/3
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [1.0, 0.0, 0.0];
        let p2 = [0.0, 1.0, 0.0];
        let nv = cross3(
            [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
            [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
        );
        let area = 0.5 * (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
        let h = 10.0;
        let k_off = h * area / 12.0;
        let row_sum = 2.0 * k_off + k_off + k_off;
        assert!((row_sum - h * area / 3.0).abs() <= 1e-15);
    }
}
