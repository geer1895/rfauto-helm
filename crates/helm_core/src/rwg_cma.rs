//! Clean-room Apache-2.0 3D RWG EFIE Impedance Assembler for Characteristic Mode Analysis (CMA).
//!
//! Assembles the strictly complex-symmetric RWG EFIE impedance matrix `Z = R + j X`
//! (`Z^T = Z`, zero conjugation, zero `.vdot`) over open or closed PEC triangle meshes using:
//! - Exact Wilton et al. (1984) closed-form singular `1 / (4 pi R)` potential extraction
//!   (`crate::febi_aca::wilton_tri_potentials`), symmetrized across `(T_m, T_n)`;
//! - Cancellation-free Taylor-guarded smooth remainder `(exp(-j k0 R) - 1) / (4 pi R)`
//!   with 7-point degree-5 Dunavant quadrature on near/self pairs and configurable
//!   3-point or 7-point Dunavant quadrature on far pairs;
//! - `rayon`-parallel upper-triangle evaluation mirrored identically to the lower triangle
//!   so `||Z - Z^T||_F / ||Z||_F == 0.0` bit-for-bit.
//!
//! Strictly zero C/C++ OpenMP (pure Rust `rayon`), zero GPL/AGPL/LGPL/MPL code.

use crate::febi_aca::wilton_tri_potentials;
use num_complex::Complex64;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::f64::consts::PI;

const INV_4PI: f64 = 1.0 / (4.0 * PI);
pub const ETA0_DEFAULT_OHM: f64 = 376.730313668;

// 7-point degree-5 Dunavant quadrature on unit triangle (strictly interior points)
const DUN7_BARY: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087],
];
const DUN7_WT: [f64; 7] = [
    0.225000000000000,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
];

// 3-point degree-2 Dunavant quadrature on unit triangle (strictly interior points)
const DUN3_BARY: [[f64; 3]; 3] = [
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];
const DUN3_WT: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Cancellation-free smooth kernel `(exp(-j k0 r) - 1) / (4 pi r)`.
#[inline]
fn green_smooth_remainder(k0: f64, r: f64) -> Complex64 {
    let kr = k0 * r;
    if kr <= 1e-4 {
        let kr2 = kr * kr;
        let kr4 = kr2 * kr2;
        // (cos(kr) - 1)/r = k0 * (-kr/2 + kr^3/24 - kr^5/720)
        let re = k0 * INV_4PI * (-0.5 * kr + (1.0 / 24.0) * kr * kr2 - (1.0 / 720.0) * kr * kr4);
        // -sin(kr)/r = -k0 * (1 - kr^2/6 + kr^4/120)
        let im = -k0 * INV_4PI * (1.0 - (1.0 / 6.0) * kr2 + (1.0 / 120.0) * kr4);
        Complex64::new(re, im)
    } else {
        let inv_4pir = INV_4PI / r;
        Complex64::new((kr.cos() - 1.0) * inv_4pir, -kr.sin() * inv_4pir)
    }
}

/// Exact full free-space Green's function `exp(-j k0 r) / (4 pi r)` for well-separated `r > 0`.
#[inline]
fn green_full(k0: f64, r: f64) -> Complex64 {
    let kr = k0 * r;
    let inv_4pir = INV_4PI / r;
    Complex64::new(kr.cos() * inv_4pir, -kr.sin() * inv_4pir)
}

#[derive(Clone)]
struct CmaTriGeom {
    v_idx: [i64; 3],
    verts: [[f64; 3]; 3],
    normal: [f64; 3],
    center: [f64; 3],
    area: f64,
    h_max: f64,
    pts7: [[f64; 3]; 7],
    pts3: [[f64; 3]; 3],
}

#[derive(Clone)]
struct CmaMesh {
    tris: Vec<CmaTriGeom>,
    edge_tri_pos: Vec<usize>,
    edge_tri_neg: Vec<usize>,
    edge_free_pos: Vec<[f64; 3]>,
    edge_free_neg: Vec<[f64; 3]>,
    edge_lengths: Vec<f64>,
}

impl CmaMesh {
    #[allow(clippy::too_many_arguments)]
    fn build(
        verts: &[[f64; 3]],
        tris_in: &[[i64; 3]],
        edge_tri_pos: &[i64],
        edge_tri_neg: &[i64],
        edge_free_pos: &[i64],
        edge_free_neg: &[i64],
        edge_lengths: &[f64],
    ) -> Result<Self, String> {
        let n_v = verts.len();
        let mut tris = Vec::with_capacity(tris_in.len());
        for t in tris_in {
            let i0 = t[0] as usize;
            let i1 = t[1] as usize;
            let i2 = t[2] as usize;
            if i0 >= n_v || i1 >= n_v || i2 >= n_v {
                return Err("Triangle vertex index out of bounds".to_string());
            }
            let p0 = verts[i0];
            let p1 = verts[i1];
            let p2 = verts[i2];
            let e01 = sub3(p1, p0);
            let e02 = sub3(p2, p0);
            let e12 = sub3(p2, p1);
            let nvec = cross3(e01, e02);
            let nlen = norm3(nvec).max(1e-30);
            let normal = scale3(nvec, 1.0 / nlen);
            let area = 0.5 * nlen;
            let center = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let h_max = norm3(e01).max(norm3(e02)).max(norm3(e12));

            let mut pts7 = [[0.0f64; 3]; 7];
            for (q, b) in DUN7_BARY.iter().enumerate() {
                pts7[q] = [
                    b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                    b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                    b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
                ];
            }
            let mut pts3 = [[0.0f64; 3]; 3];
            for (q, b) in DUN3_BARY.iter().enumerate() {
                pts3[q] = [
                    b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                    b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                    b[0] * p0[2] + b[1] * p1[2] + b[2] * p2[2],
                ];
            }
            tris.push(CmaTriGeom {
                v_idx: *t,
                verts: [p0, p1, p2],
                normal,
                center,
                area,
                h_max,
                pts7,
                pts3,
            });
        }

        let n_e = edge_lengths.len();
        let mut t_pos = Vec::with_capacity(n_e);
        let mut t_neg = Vec::with_capacity(n_e);
        let mut f_pos = Vec::with_capacity(n_e);
        let mut f_neg = Vec::with_capacity(n_e);
        for m in 0..n_e {
            let tp = edge_tri_pos[m];
            let tn = edge_tri_neg[m];
            let fp = edge_free_pos[m];
            let fn_ = edge_free_neg[m];
            if tp < 0 || tn < 0 || fp < 0 || fn_ < 0 {
                return Err(format!(
                    "CMA interior RWG edge {m} requires valid positive and negative triangles"
                ));
            }
            t_pos.push(tp as usize);
            t_neg.push(tn as usize);
            f_pos.push(verts[fp as usize]);
            f_neg.push(verts[fn_ as usize]);
        }

        Ok(Self {
            tris,
            edge_tri_pos: t_pos,
            edge_tri_neg: t_neg,
            edge_free_pos: f_pos,
            edge_free_neg: f_neg,
            edge_lengths: edge_lengths.to_vec(),
        })
    }
}

#[inline]
fn count_shared_verts(a: [i64; 3], b: [i64; 3]) -> usize {
    let mut c = 0usize;
    for va in a {
        if va == b[0] || va == b[1] || va == b[2] {
            c += 1;
        }
    }
    c
}

/// Evaluate one half-RWG EFIE pair `(T_m, v_m, s_m * ell_m)` vs `(T_n, v_n, s_n * ell_n)`
/// returning `Z_pair = eta0 * (j k0 I_vec - (j / k0) I_sc)`.
/// Strictly symmetric: `pair(m, n) == pair(n, m)` with zero conjugation.
#[allow(clippy::too_many_arguments)]
fn eval_efie_half_pair(
    tm: &CmaTriGeom,
    vm: [f64; 3],
    sm_ell: f64,
    tn: &CmaTriGeom,
    vn: [f64; 3],
    sn_ell: f64,
    same_tri: bool,
    k0: f64,
    eta0_ohm: f64,
    near_ratio: f64,
    far_quad_order: usize,
) -> Complex64 {
    let shared = if same_tri {
        3
    } else {
        count_shared_verts(tm.v_idx, tn.v_idx)
    };
    let h_ref = tm.h_max.max(tn.h_max).max(1e-12);
    let c_dist = norm3(sub3(tm.center, tn.center));
    let is_near = same_tri || shared > 0 || c_dist <= near_ratio * h_ref;

    let coeff_sc = sm_ell * sn_ell;
    let coeff_vec = 0.25 * coeff_sc;
    let jk0 = Complex64::new(0.0, k0);
    let inv_jk0 = Complex64::new(0.0, -1.0 / k0.max(1e-30));

    let mut i_vec = Complex64::new(0.0, 0.0);
    let mut i_sc = Complex64::new(0.0, 0.0);

    if is_near {
        // 1. Exact Wilton (1984) singular 1/(4*pi*R) integral, symmetrized across (tm, tn)
        let eval_wilton_dir =
            |t_out: &CmaTriGeom, v_out: [f64; 3], t_in: &CmaTriGeom, v_in: [f64; 3]| -> (f64, f64) {
                let inv_area_in = 1.0 / t_in.area.max(1e-30);
                let mut iv = 0.0f64;
                let mut isc = 0.0f64;
                for p in 0..7 {
                    let rp = t_out.pts7[p];
                    let wp = DUN7_WT[p];
                    let (w0, w1, r_proj) = wilton_tri_potentials(rp, t_in.verts, t_in.normal);
                    let j_sc = w0 * INV_4PI;
                    let j_vec = scale3(add3(w1, scale3(sub3(r_proj, v_in), w0)), INV_4PI);
                    let dm = sub3(rp, v_out);
                    iv += wp * dot3(dm, j_vec);
                    isc += wp * j_sc;
                }
                (iv * inv_area_in, isc * inv_area_in)
            };

        let same_vert = same_tri
            && (vm[0] - vn[0]).abs() <= 1e-15 * h_ref
            && (vm[1] - vn[1]).abs() <= 1e-15 * h_ref
            && (vm[2] - vn[2]).abs() <= 1e-15 * h_ref;
        let (iv_s, isc_s) = if same_vert {
            eval_wilton_dir(tm, vm, tn, vn)
        } else {
            let (iv1, isc1) = eval_wilton_dir(tm, vm, tn, vn);
            let (iv2, isc2) = eval_wilton_dir(tn, vn, tm, vm);
            (0.5 * (iv1 + iv2), 0.5 * (isc1 + isc2))
        };
        i_vec += Complex64::new(iv_s, 0.0);
        i_sc += Complex64::new(isc_s, 0.0);

        // 2. Smooth remainder (exp(-j k0 R) - 1) / (4*pi*R) via 7x7 Dunavant
        for p in 0..7 {
            let rp = tm.pts7[p];
            let wp = DUN7_WT[p];
            let dm = sub3(rp, vm);
            for q in 0..7 {
                let rq = tn.pts7[q];
                let w = wp * DUN7_WT[q];
                let r = norm3(sub3(rp, rq));
                let g_sm = green_smooth_remainder(k0, r);
                let dn = sub3(rq, vn);
                i_vec += g_sm * (w * dot3(dm, dn));
                i_sc += g_sm * w;
            }
        }
    } else if far_quad_order == 7 {
        for p in 0..7 {
            let rp = tm.pts7[p];
            let wp = DUN7_WT[p];
            let dm = sub3(rp, vm);
            for q in 0..7 {
                let rq = tn.pts7[q];
                let w = wp * DUN7_WT[q];
                let r = norm3(sub3(rp, rq)).max(1e-30);
                let g = green_full(k0, r);
                let dn = sub3(rq, vn);
                i_vec += g * (w * dot3(dm, dn));
                i_sc += g * w;
            }
        }
    } else {
        for p in 0..3 {
            let rp = tm.pts3[p];
            let wp = DUN3_WT[p];
            let dm = sub3(rp, vm);
            for q in 0..3 {
                let rq = tn.pts3[q];
                let w = wp * DUN3_WT[q];
                let r = norm3(sub3(rp, rq)).max(1e-30);
                let g = green_full(k0, r);
                let dn = sub3(rq, vn);
                i_vec += g * (w * dot3(dm, dn));
                i_sc += g * w;
            }
        }
    }

    (jk0 * (coeff_vec * i_vec) + inv_jk0 * (coeff_sc * i_sc)) * eta0_ohm
}

/// Core pure-Rust `rayon` dense complex-symmetric RWG EFIE impedance assembler `Z = R + j X`.
fn assemble_rwg_efie_core(
    mesh: &CmaMesh,
    k0: f64,
    eta0_ohm: f64,
    near_ratio: f64,
    far_quad_order: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = mesh.edge_lengths.len();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|m| (m..n).map(move |nn| (m, nn)))
        .collect();

    let vals: Vec<Complex64> = pairs
        .par_iter()
        .map(|&(m, nn)| {
            let lm = mesh.edge_lengths[m];
            let ln = mesh.edge_lengths[nn];
            let tm_p = mesh.edge_tri_pos[m];
            let tm_n = mesh.edge_tri_neg[m];
            let tn_p = mesh.edge_tri_pos[nn];
            let tn_n = mesh.edge_tri_neg[nn];
            let vm_p = mesh.edge_free_pos[m];
            let vm_n = mesh.edge_free_neg[m];
            let vn_p = mesh.edge_free_pos[nn];
            let vn_n = mesh.edge_free_neg[nn];

            let mut z = eval_efie_half_pair(
                &mesh.tris[tm_p],
                vm_p,
                lm,
                &mesh.tris[tn_p],
                vn_p,
                ln,
                tm_p == tn_p,
                k0,
                eta0_ohm,
                near_ratio,
                far_quad_order,
            );
            z += eval_efie_half_pair(
                &mesh.tris[tm_p],
                vm_p,
                lm,
                &mesh.tris[tn_n],
                vn_n,
                -ln,
                tm_p == tn_n,
                k0,
                eta0_ohm,
                near_ratio,
                far_quad_order,
            );
            z += eval_efie_half_pair(
                &mesh.tris[tm_n],
                vm_n,
                -lm,
                &mesh.tris[tn_p],
                vn_p,
                ln,
                tm_n == tn_p,
                k0,
                eta0_ohm,
                near_ratio,
                far_quad_order,
            );
            z += eval_efie_half_pair(
                &mesh.tris[tm_n],
                vm_n,
                -lm,
                &mesh.tris[tn_n],
                vn_n,
                -ln,
                tm_n == tn_n,
                k0,
                eta0_ohm,
                near_ratio,
                far_quad_order,
            );
            z
        })
        .collect();

    let mut z_re = vec![0.0f64; n * n];
    let mut z_im = vec![0.0f64; n * n];
    for (&(m, nn), &val) in pairs.iter().zip(vals.iter()) {
        z_re[m * n + nn] = val.re;
        z_im[m * n + nn] = val.im;
        if m != nn {
            z_re[nn * n + m] = val.re;
            z_im[nn * n + m] = val.im;
        }
    }
    (z_re, z_im)
}

/// Assemble full complex-symmetric RWG EFIE impedance matrix `Z = R + j X` (`Z^T = Z`)
/// for 3D Characteristic Mode Analysis (`X J_n = lambda_n R J_n`).
#[pyfunction]
#[pyo3(signature = (
    vertices,
    triangles,
    edge_tri_pos,
    edge_tri_neg,
    edge_free_pos,
    edge_free_neg,
    edge_lengths,
    k0,
    eta0_ohm = 376.730313668,
    near_ratio = 2.5,
    far_quad_order = 7
))]
#[allow(clippy::too_many_arguments)]
pub fn assemble_rwg_efie_impedance_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    triangles: PyReadonlyArray2<'py, i64>,
    edge_tri_pos: PyReadonlyArray1<'py, i64>,
    edge_tri_neg: PyReadonlyArray1<'py, i64>,
    edge_free_pos: PyReadonlyArray1<'py, i64>,
    edge_free_neg: PyReadonlyArray1<'py, i64>,
    edge_lengths: PyReadonlyArray1<'py, f64>,
    k0: f64,
    eta0_ohm: f64,
    near_ratio: f64,
    far_quad_order: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if k0 <= 0.0 || !k0.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "k0 must be finite and strictly positive",
        ));
    }
    if far_quad_order != 3 && far_quad_order != 7 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "far_quad_order must be 3 or 7",
        ));
    }
    let v_a = vertices.as_array();
    let t_a = triangles.as_array();
    if v_a.ncols() != 3 || t_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices and triangles must have shape (N, 3)",
        ));
    }
    let verts: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tris: Vec<[i64; 3]> = (0..t_a.nrows())
        .map(|i| [t_a[[i, 0]], t_a[[i, 1]], t_a[[i, 2]]])
        .collect();

    let ep = edge_tri_pos.as_slice()?;
    let en = edge_tri_neg.as_slice()?;
    let fp = edge_free_pos.as_slice()?;
    let fn_ = edge_free_neg.as_slice()?;
    let el = edge_lengths.as_slice()?;
    let n = el.len();
    if ep.len() != n || en.len() != n || fp.len() != n || fn_.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "RWG edge arrays must all have identical length",
        ));
    }

    let mesh = CmaMesh::build(&verts, &tris, ep, en, fp, fn_, el)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (z_re_flat, z_im_flat) =
        py.allow_threads(|| assemble_rwg_efie_core(&mesh, k0, eta0_ohm, near_ratio, far_quad_order));

    let r_2d = numpy::ndarray::Array2::from_shape_vec((n, n), z_re_flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let x_2d = numpy::ndarray::Array2::from_shape_vec((n, n), z_im_flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    let d = PyDict::new(py);
    d.set_item("r_mat", PyArray2::from_owned_array(py, r_2d))?;
    d.set_item("x_mat", PyArray2::from_owned_array(py, x_2d))?;
    d.set_item("n_rwg", n)?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rwg_cma_efie_exact_symmetry_and_positive_radiation_resistance() {
        // 3x1 rectangular PEC strip (6 triangles -> 5 interior RWG edges)
        let lx = 0.030_f64;
        let ly = 0.006_f64;
        let verts = vec![
            [0.0, 0.0, 0.0],
            [lx / 3.0, 0.0, 0.0],
            [2.0 * lx / 3.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [0.0, ly, 0.0],
            [lx / 3.0, ly, 0.0],
            [2.0 * lx / 3.0, ly, 0.0],
            [lx, ly, 0.0],
        ];
        let tris = vec![
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
        ];
        // 5 interior shared edges: (0,5), (1,5), (1,6), (2,6), (2,7)
        let ep = vec![0i64, 0, 2, 2, 4];
        let en = vec![1i64, 3, 3, 5, 5];
        let fp = vec![1i64, 0, 2, 1, 3];
        let fn_ = vec![4i64, 6, 5, 7, 6];
        let el: Vec<f64> = vec![
            norm3(sub3(verts[0], verts[5])),
            norm3(sub3(verts[1], verts[5])),
            norm3(sub3(verts[1], verts[6])),
            norm3(sub3(verts[2], verts[6])),
            norm3(sub3(verts[2], verts[7])),
        ];
        let mesh = CmaMesh::build(&verts, &tris, &ep, &en, &fp, &fn_, &el).unwrap();
        let k0 = 2.0 * PI * 5.0e9 / 299_792_458.0;
        let (r, x) = assemble_rwg_efie_core(&mesh, k0, ETA0_DEFAULT_OHM, 2.5, 7);
        let n = el.len();
        // Bit-exact complex symmetry
        for i in 0..n {
            assert!(r[i * n + i] > 0.0, "diagonal R[{i},{i}] must be positive");
            for j in 0..n {
                assert_eq!(r[i * n + j], r[j * n + i]);
                assert_eq!(x[i * n + j], x[j * n + i]);
            }
        }
        // Check J^T R J > 0 for an arbitrary nonzero real current vector
        let j_vec = [1.0, 0.7, 1.2, 0.8, 0.9];
        let mut p_rad = 0.0;
        for i in 0..n {
            for j in 0..n {
                p_rad += j_vec[i] * r[i * n + j] * j_vec[j];
            }
        }
        assert!(p_rad > 0.0, "radiated power J^T R J must be strictly positive");
    }
}
