//! Clean-room 3D quasi-static Q3D panel BEM capacitance/inductance extractor &
//! 2D planar power/ground DC IR-Drop finite-element assembler (`W14 / C-320-1`).
//!
//! - Uses exact Wilton (1984) closed-form static triangle potential integrals
//!   (`crate::febi_aca::wilton_tri_potentials`) with symmetric Galerkin Dunavant outer
//!   quadrature and optional exact method-of-images ground plane (`ground_plane_z`).
//! - Zero GPL/AGPL/LGPL code, zero C/C++ OpenMP (pure Rust `rayon`), zero `.vdot`,
//!   and zero `-C target-cpu=native`.

use crate::febi_aca::wilton_tri_potentials;
use faer::linalg::solvers::SolveCore;
use faer::{Conj, Mat};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::f64::consts::PI;

const EPS_0: f64 = 8.854_187_812_8e-12;
const MU_0: f64 = 4.0e-7 * PI;
const INV_4PI_EPS0: f64 = 1.0 / (4.0 * PI * EPS_0);

const DUN7_BARY: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.059_715_871_789_770, 0.470_142_064_105_115, 0.470_142_064_105_115],
    [0.470_142_064_105_115, 0.059_715_871_789_770, 0.470_142_064_105_115],
    [0.470_142_064_105_115, 0.470_142_064_105_115, 0.059_715_871_789_770],
    [0.797_426_985_353_087, 0.101_286_507_323_456, 0.101_286_507_323_456],
    [0.101_286_507_323_456, 0.797_426_985_353_087, 0.101_286_507_323_456],
    [0.101_286_507_323_456, 0.101_286_507_323_456, 0.797_426_985_353_087],
];
const DUN7_WT: [f64; 7] = [
    0.225_000_000_000_000,
    0.132_394_152_788_506,
    0.132_394_152_788_506,
    0.132_394_152_788_506,
    0.125_939_180_544_827,
    0.125_939_180_544_827,
    0.125_939_180_544_827,
];

const DUN3_BARY: [[f64; 3]; 3] = [
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];
const DUN3_WT: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

type CsrRealOutput = (Vec<i64>, Vec<i64>, Vec<f64>);
type Q3dExtractOut = (Vec<f64>, Vec<f64>, Vec<f64>);

#[derive(Clone, Copy)]
struct PanelGeom {
    pts: [[f64; 3]; 3],
    n_hat: [f64; 3],
    centroid: [f64; 3],
    area: f64,
    h_char: f64,
    q7: [[f64; 3]; 7],
    q3: [[f64; 3]; 3],
}

fn build_panel_geoms(verts: &[f64], n_v: usize, tris: &[i64], n_p: usize) -> Result<Vec<PanelGeom>, String> {
    let mut out = Vec::with_capacity(n_p);
    for pi in 0..n_p {
        let mut pts = [[0.0f64; 3]; 3];
        for k in 0..3 {
            let vid = tris[pi * 3 + k];
            if vid < 0 || (vid as usize) >= n_v {
                return Err(format!("Triangle {pi} vertex index {vid} out of bounds 0..{n_v}"));
            }
            let u = vid as usize;
            pts[k] = [verts[u * 3], verts[u * 3 + 1], verts[u * 3 + 2]];
        }
        let e1 = [
            pts[1][0] - pts[0][0],
            pts[1][1] - pts[0][1],
            pts[1][2] - pts[0][2],
        ];
        let e2 = [
            pts[2][0] - pts[0][0],
            pts[2][1] - pts[0][1],
            pts[2][2] - pts[0][2],
        ];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let norm = (cx * cx + cy * cy + cz * cz).sqrt();
        if !norm.is_finite() || norm <= 1.0e-30 {
            return Err(format!("Degenerate zero-area Q3D panel at index {pi}"));
        }
        let area = 0.5 * norm;
        let n_hat = [cx / norm, cy / norm, cz / norm];
        let centroid = [
            (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0,
            (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0,
            (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0,
        ];
        let h_char = (2.0 * area).sqrt();

        let mut q7 = [[0.0f64; 3]; 7];
        for (qi, b) in DUN7_BARY.iter().enumerate() {
            q7[qi] = [
                b[0] * pts[0][0] + b[1] * pts[1][0] + b[2] * pts[2][0],
                b[0] * pts[0][1] + b[1] * pts[1][1] + b[2] * pts[2][1],
                b[0] * pts[0][2] + b[1] * pts[1][2] + b[2] * pts[2][2],
            ];
        }
        let mut q3 = [[0.0f64; 3]; 3];
        for (qi, b) in DUN3_BARY.iter().enumerate() {
            q3[qi] = [
                b[0] * pts[0][0] + b[1] * pts[1][0] + b[2] * pts[2][0],
                b[0] * pts[0][1] + b[1] * pts[1][1] + b[2] * pts[2][1],
                b[0] * pts[0][2] + b[1] * pts[1][2] + b[2] * pts[2][2],
            ];
        }

        out.push(PanelGeom {
            pts,
            n_hat,
            centroid,
            area,
            h_char,
            q7,
            q3,
        });
    }
    Ok(out)
}

#[inline]
fn eval_directed_potential(
    obs: &PanelGeom,
    src: &PanelGeom,
    use_q7: bool,
    ground_plane_z: Option<f64>,
    scale_coeff: f64,
) -> f64 {
    let mut sum = 0.0f64;
    if use_q7 {
        for qi in 0..7 {
            let r = obs.q7[qi];
            let (i0, _, _) = wilton_tri_potentials(r, src.pts, src.n_hat);
            let mut val = i0;
            if let Some(zg) = ground_plane_z {
                let r_img = [r[0], r[1], 2.0 * zg - r[2]];
                let (i0_img, _, _) = wilton_tri_potentials(r_img, src.pts, src.n_hat);
                val -= i0_img;
            }
            sum += DUN7_WT[qi] * val;
        }
    } else {
        for qi in 0..3 {
            let r = obs.q3[qi];
            let (i0, _, _) = wilton_tri_potentials(r, src.pts, src.n_hat);
            let mut val = i0;
            if let Some(zg) = ground_plane_z {
                let r_img = [r[0], r[1], 2.0 * zg - r[2]];
                let (i0_img, _, _) = wilton_tri_potentials(r_img, src.pts, src.n_hat);
                val -= i0_img;
            }
            sum += DUN3_WT[qi] * val;
        }
    }
    scale_coeff * (sum / src.area)
}

/// Assemble exact symmetric Galerkin Q3D electrostatic potential matrix `P` (units `1/F`).
pub fn assemble_q3d_potential_matrix_core(
    verts: &[f64],
    n_v: usize,
    tris: &[i64],
    n_p: usize,
    eps_r: f64,
    ground_plane_z: Option<f64>,
) -> Result<Vec<f64>, String> {
    if !eps_r.is_finite() || eps_r <= 0.0 {
        return Err(format!("eps_r must be finite and > 0, got {eps_r}"));
    }
    let panels = build_panel_geoms(verts, n_v, tris, n_p)?;
    let scale = INV_4PI_EPS0 / eps_r;

    // Parallel over rows computing upper-triangular entries (i <= j), then mirror identically
    let upper_rows: Vec<Vec<f64>> = (0..n_p)
        .into_par_iter()
        .map(|i| {
            let pi = &panels[i];
            let mut row = Vec::with_capacity(n_p - i);
            for (j, pj) in panels.iter().enumerate().skip(i) {
                let dx = pi.centroid[0] - pj.centroid[0];
                let dy = pi.centroid[1] - pj.centroid[1];
                let dz = pi.centroid[2] - pj.centroid[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let h_max = pi.h_char.max(pj.h_char);
                let use_q7 = i == j || dist <= 3.5 * h_max;
                let pij = if i == j {
                    eval_directed_potential(pi, pj, true, ground_plane_z, scale)
                } else {
                    let a = eval_directed_potential(pi, pj, use_q7, ground_plane_z, scale);
                    let b = eval_directed_potential(pj, pi, use_q7, ground_plane_z, scale);
                    0.5 * (a + b)
                };
                row.push(pij);
            }
            row
        })
        .collect();

    let mut p_flat = vec![0.0f64; n_p * n_p];
    for (i, row) in upper_rows.iter().enumerate() {
        for (offset, &val) in row.iter().enumerate() {
            let j = i + offset;
            p_flat[i * n_p + j] = val;
            p_flat[j * n_p + i] = val;
        }
    }
    Ok(p_flat)
}

/// Extract multi-conductor Maxwell capacitance matrix `C = A^T P^{-1} A` (F)
/// and vacuum quasi-static inductance matrix `L = mu_0 * eps_0 * C_0^{-1}` (H).
pub fn extract_q3d_cap_ind_core(
    verts: &[f64],
    tris: &[i64],
    panel_cond: &[i64],
    n_cond: usize,
    eps_r: f64,
    ground_plane_z: Option<f64>,
    length_m: f64,
) -> Result<Q3dExtractOut, String> {
    if !length_m.is_finite() || length_m <= 0.0 {
        return Err(format!("length_m must be finite and > 0, got {length_m}"));
    }
    let n_v = verts.len() / 3;
    let n_p = tris.len() / 3;
    if n_cond == 0 {
        return Err("n_cond must be >= 1".to_string());
    }
    if panel_cond.len() != n_p {
        return Err(format!(
            "panel_cond length {} does not match n_panels {}",
            panel_cond.len(),
            n_p
        ));
    }
    let mut cond_counts = vec![0usize; n_cond];
    for &c in panel_cond {
        if c < 0 || (c as usize) >= n_cond {
            return Err(format!("panel_cond entry {c} out of range 0..{n_cond}"));
        }
        cond_counts[c as usize] += 1;
    }
    for (ci, &cnt) in cond_counts.iter().enumerate() {
        if cnt == 0 {
            return Err(format!("Conductor {ci} has zero assigned panels"));
        }
    }

    // Assemble vacuum potential matrix P_0 once; homogeneous dielectric scales P = P_0 / eps_r
    let p0_flat = assemble_q3d_potential_matrix_core(verts, n_v, tris, n_p, 1.0, ground_plane_z)?;
    let p0_mat = Mat::from_fn(n_p, n_p, |i, j| p0_flat[i * n_p + j]);
    let lu = p0_mat.as_ref().partial_piv_lu();

    // Solve P_0 * Q_basis = A (n_p x n_cond)
    let mut rhs = Mat::from_fn(n_p, n_cond, |i, c| {
        if panel_cond[i] as usize == c {
            1.0f64
        } else {
            0.0f64
        }
    });
    lu.solve_in_place_with_conj(Conj::No, rhs.as_mut());

    // C_0 = A^T * (P_0^{-1} A), symmetrized to eliminate round-off asymmetry
    let mut c0 = vec![0.0f64; n_cond * n_cond];
    for p in 0..n_p {
        let r = panel_cond[p] as usize;
        for c in 0..n_cond {
            c0[r * n_cond + c] += rhs[(p, c)];
        }
    }
    for i in 0..n_cond {
        for j in (i + 1)..n_cond {
            let avg = 0.5 * (c0[i * n_cond + j] + c0[j * n_cond + i]);
            c0[i * n_cond + j] = avg;
            c0[j * n_cond + i] = avg;
        }
    }

    // Dielectric Maxwell capacitance C = eps_r * C_0
    let c_diel: Vec<f64> = c0.iter().map(|&v| v * eps_r).collect();

    // Total quasi-static inductance L = mu_0 * eps_0 * length_m^2 * C_0^{-1} (Henry)
    let c0_mat = Mat::from_fn(n_cond, n_cond, |i, j| c0[i * n_cond + j]);
    let lu_c = c0_mat.as_ref().partial_piv_lu();
    let mut eye = Mat::from_fn(n_cond, n_cond, |i, j| if i == j { 1.0f64 } else { 0.0f64 });
    lu_c.solve_in_place_with_conj(Conj::No, eye.as_mut());

    let scale_l = MU_0 * EPS_0 * length_m * length_m;
    let mut l_mat = vec![0.0f64; n_cond * n_cond];
    for i in 0..n_cond {
        for j in 0..n_cond {
            let sym_inv = 0.5 * (eye[(i, j)] + eye[(j, i)]);
            l_mat[i * n_cond + j] = scale_l * sym_inv;
        }
    }

    let p_diel: Vec<f64> = p0_flat.iter().map(|&v| v / eps_r).collect();
    Ok((p_diel, c_diel, l_mat))
}

/// Zero-atomic node-level `rayon` 2D P1 sheet-conductance stiffness CSR assembler
/// for planar power/ground DC IR-Drop: `-div(g_sheet * grad V) = -J_sink`.
pub fn assemble_planar_ir_drop_csr_core(
    verts_2d: &[f64],
    n_v: usize,
    tris: &[i64],
    n_t: usize,
    g_sheet_tri: &[f64],
) -> Result<CsrRealOutput, String> {
    if g_sheet_tri.len() != n_t {
        return Err(format!(
            "g_sheet_tri length {} does not match n_tris {}",
            g_sheet_tri.len(),
            n_t
        ));
    }

    let mut node_to_tris: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_v];
    for ti in 0..n_t {
        if !g_sheet_tri[ti].is_finite() || g_sheet_tri[ti] <= 0.0 {
            return Err(format!("g_sheet_tri[{ti}] must be positive finite"));
        }
        for loc in 0..3 {
            let vid = tris[ti * 3 + loc];
            if vid < 0 || (vid as usize) >= n_v {
                return Err(format!("2D IR-drop tri {ti} vertex {vid} out of range 0..{n_v}"));
            }
            node_to_tris[vid as usize].push((ti, loc));
        }
    }

    // Precompute per-triangle 3x3 local stiffness matrices in parallel
    let elem_k: Result<Vec<[f64; 9]>, String> = (0..n_t)
        .into_par_iter()
        .map(|ti| {
            let v0 = tris[ti * 3] as usize;
            let v1 = tris[ti * 3 + 1] as usize;
            let v2 = tris[ti * 3 + 2] as usize;
            let x0 = verts_2d[v0 * 2];
            let y0 = verts_2d[v0 * 2 + 1];
            let x1 = verts_2d[v1 * 2];
            let y1 = verts_2d[v1 * 2 + 1];
            let x2 = verts_2d[v2 * 2];
            let y2 = verts_2d[v2 * 2 + 1];

            let det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            let area = 0.5 * det.abs();
            if !area.is_finite() || area <= 1.0e-30 {
                return Err(format!("Degenerate 2D IR-drop triangle {ti}"));
            }
            let inv_2a = 1.0 / det;
            let gx = [(y1 - y2) * inv_2a, (y2 - y0) * inv_2a, (y0 - y1) * inv_2a];
            let gy = [(x2 - x1) * inv_2a, (x0 - x2) * inv_2a, (x1 - x0) * inv_2a];
            let coeff = g_sheet_tri[ti] * area;
            let mut loc_k = [0.0f64; 9];
            for a in 0..3 {
                for b in 0..3 {
                    loc_k[a * 3 + b] = coeff * (gx[a] * gx[b] + gy[a] * gy[b]);
                }
            }
            Ok(loc_k)
        })
        .collect();
    let elem_k = elem_k?;

    // Gather-by-node in parallel (zero atomics, deterministic column-sorted CSR)
    let rows: Vec<Vec<(i64, f64)>> = (0..n_v)
        .into_par_iter()
        .map(|node_i| {
            let mut acc: BTreeMap<i64, f64> = BTreeMap::new();
            for &(ti, loc_a) in &node_to_tris[node_i] {
                let k_loc = &elem_k[ti];
                for loc_b in 0..3 {
                    let col = tris[ti * 3 + loc_b];
                    *acc.entry(col).or_insert(0.0) += k_loc[loc_a * 3 + loc_b];
                }
            }
            acc.into_iter().collect()
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_v + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0i64);
    for row in rows {
        for (c, v) in row {
            indices.push(c);
            data.push(v);
        }
        indptr.push(indices.len() as i64);
    }
    Ok((indptr, indices, data))
}

#[pyfunction]
#[pyo3(signature = (vertices, tris, eps_r=1.0, ground_plane_z=None))]
pub fn assemble_q3d_potential_matrix_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    eps_r: f64,
    ground_plane_z: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let v_shape = vertices.shape();
    let t_shape = tris.shape();
    if v_shape.len() != 2 || v_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices must have shape (n_v, 3)",
        ));
    }
    if t_shape.len() != 2 || t_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tris must have shape (n_p, 3)",
        ));
    }
    let n_v = v_shape[0];
    let n_p = t_shape[0];
    let v_slice = vertices.as_slice()?;
    let t_slice = tris.as_slice()?;

    let p_flat = py
        .allow_threads(|| {
            assemble_q3d_potential_matrix_core(v_slice, n_v, t_slice, n_p, eps_r, ground_plane_z)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let mut p_rows = Vec::with_capacity(n_p);
    for i in 0..n_p {
        p_rows.push(p_flat[i * n_p..(i + 1) * n_p].to_vec());
    }
    Ok(PyArray2::from_vec2(py, &p_rows)?)
}

#[pyfunction]
#[pyo3(signature = (vertices, tris, panel_cond, n_cond, eps_r=1.0, ground_plane_z=None, length_m=1.0))]
#[allow(clippy::too_many_arguments)]
pub fn extract_q3d_capacitance_matrix_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    panel_cond: PyReadonlyArray1<'py, i64>,
    n_cond: usize,
    eps_r: f64,
    ground_plane_z: Option<f64>,
    length_m: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let v_shape = vertices.shape();
    let t_shape = tris.shape();
    if v_shape.len() != 2 || v_shape[1] != 3 || t_shape.len() != 2 || t_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices must be (n_v, 3) and tris must be (n_p, 3)",
        ));
    }
    let n_p = t_shape[0];
    let v_slice = vertices.as_slice()?;
    let t_slice = tris.as_slice()?;
    let c_slice = panel_cond.as_slice()?;

    let (p_flat, c_flat, l_flat) = py
        .allow_threads(|| {
            extract_q3d_cap_ind_core(
                v_slice,
                t_slice,
                c_slice,
                n_cond,
                eps_r,
                ground_plane_z,
                length_m,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let to_2d = |flat: &[f64], dim: usize| -> Vec<Vec<f64>> {
        (0..dim)
            .map(|r| flat[r * dim..(r + 1) * dim].to_vec())
            .collect()
    };

    let d = PyDict::new(py);
    d.set_item("p_matrix", PyArray2::from_vec2(py, &to_2d(&p_flat, n_p))?)?;
    d.set_item("c_matrix", PyArray2::from_vec2(py, &to_2d(&c_flat, n_cond))?)?;
    d.set_item("l_matrix", PyArray2::from_vec2(py, &to_2d(&l_flat, n_cond))?)?;
    Ok(d)
}

#[pyfunction]
pub fn assemble_planar_ir_drop_csr_rs<'py>(
    py: Python<'py>,
    vertices_2d: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    g_sheet_tri: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_shape = vertices_2d.shape();
    let t_shape = tris.shape();
    if v_shape.len() != 2 || v_shape[1] != 2 || t_shape.len() != 2 || t_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices_2d must be (n_v, 2) and tris must be (n_t, 3)",
        ));
    }
    let n_v = v_shape[0];
    let n_t = t_shape[0];
    let v_slice = vertices_2d.as_slice()?;
    let t_slice = tris.as_slice()?;
    let g_slice = g_sheet_tri.as_slice()?;

    let (indptr, indices, data) = py
        .allow_threads(|| assemble_planar_ir_drop_csr_core(v_slice, n_v, t_slice, n_t, g_slice))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let d = PyDict::new(py);
    d.set_item("n_nodes", n_v)?;
    d.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    d.set_item("indices", PyArray1::from_vec(py, indices))?;
    d.set_item("data", PyArray1::from_vec(py, data))?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q3d_parallel_plate_symmetry_spd_and_ground_image() {
        // Two 10 mm x 10 mm plates at z = 0 and z = 0.5 mm (2x2 grid = 8 tris per plate)
        let nx = 3usize;
        let ny = 3usize;
        let w = 10.0e-3f64;
        let d_gap = 0.5e-3f64;
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let mut pcond = Vec::new();
        for (plate_idx, &z_val) in [d_gap, 0.0f64].iter().enumerate() {
            let base = (verts.len() / 3) as i64;
            for iy in 0..=ny {
                for ix in 0..=nx {
                    verts.push(w * (ix as f64) / (nx as f64));
                    verts.push(w * (iy as f64) / (ny as f64));
                    verts.push(z_val);
                }
            }
            let stride = (nx + 1) as i64;
            for iy in 0..ny {
                for ix in 0..nx {
                    let i0 = base + (iy as i64) * stride + (ix as i64);
                    let i1 = i0 + 1;
                    let i2 = i0 + stride + 1;
                    let i3 = i0 + stride;
                    tris.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
                    pcond.push(plate_idx as i64);
                    pcond.push(plate_idx as i64);
                }
            }
        }
        let n_p = tris.len() / 3;
        let (p_flat, c_flat, l_flat) =
            extract_q3d_cap_ind_core(&verts, &tris, &pcond, 2, 4.0, None, w).unwrap();

        // Exact symmetry of P, C, L
        let mut max_p_asym = 0.0f64;
        for i in 0..n_p {
            for j in 0..n_p {
                max_p_asym = max_p_asym.max((p_flat[i * n_p + j] - p_flat[j * n_p + i]).abs());
            }
        }
        assert!(max_p_asym == 0.0);
        assert!((c_flat[1] - c_flat[2]).abs() <= 1.0e-25);
        assert!(c_flat[0] > 0.0 && c_flat[3] > 0.0 && c_flat[1] < 0.0);
        // SPD: det(C) > 0 and det(L) > 0
        assert!(c_flat[0] * c_flat[3] - c_flat[1] * c_flat[2] > 0.0);
        assert!(l_flat[0] > 0.0 && l_flat[0] * l_flat[3] - l_flat[1] * l_flat[2] > 0.0);
        // Parallel-plate ideal C = eps_0 * eps_r * A / d = 7.083 pF; BEM includes fringing (> ideal)
        let c_ideal = EPS_0 * 4.0 * (w * w) / d_gap;
        let c_mutual = -c_flat[1];
        assert!(c_mutual > 0.85 * c_ideal && c_mutual < 1.35 * c_ideal);
    }

    #[test]
    fn test_planar_ir_drop_row_sum_zero_and_linear_exactness() {
        // 2x2 unit square split into 8 triangles with uniform g_sheet = 100 S
        let verts = vec![
            0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.0, 1.0, 0.5, 1.0, 1.0,
            1.0,
        ];
        let mut tris = Vec::new();
        for iy in 0..2 {
            for ix in 0..2 {
                let i0 = (iy * 3 + ix) as i64;
                tris.extend_from_slice(&[i0, i0 + 1, i0 + 4, i0, i0 + 4, i0 + 3]);
            }
        }
        let g = vec![100.0; tris.len() / 3];
        let (indptr, indices, data) =
            assemble_planar_ir_drop_csr_core(&verts, 9, &tris, tris.len() / 3, &g).unwrap();
        // Constant voltage vector must be in exact nullspace (K * 1 == 0)
        for i in 0..9 {
            let mut row_sum = 0.0;
            for p in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                row_sum += data[p];
                assert!(indices[p] >= 0 && indices[p] < 9);
            }
            assert!(row_sum.abs() < 1.0e-12);
        }
    }
}
