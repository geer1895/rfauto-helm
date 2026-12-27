//! GIL-free `rayon`-parallel Rust 10-node isoparametric curved quadratic (`P2`) `p=2` Nedelec
//! volume & curved 6-node surface assemblers (24-pt order-6 positive Keast/Shunn-Ham volume / 12-pt Dunavant degree-6 surface).
//!
//! Strictly non-conjugate complex-symmetric bilinear forms (zero conjugation, zero OpenMP,
//! zero atomics) matching `curved_tet_p2.py` to `<= 1e-13`. Checks Jacobian non-degeneracy and
//! sign consistency (`det(J) * det(J_lin) > 0`, plus optional strict `det(J) > 0`) at all 24
//! Keast quadrature points.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::OnceLock;

const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES_TET: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
const FACE_EDGE_IDX: [[usize; 3]; 4] = [[0, 1, 3], [0, 2, 4], [1, 2, 5], [3, 4, 5]];
const G_REF: [[f64; 3]; 4] = [
    [-1.0, -1.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

// Exact 12-point Dunavant degree-6 rule on reference triangle (matches surface_asm.rs)
const DUNAVANT_12_PTS: [[f64; 3]; 12] = [
    [0.873821971016996, 0.063089014491502, 0.063089014491502],
    [0.063089014491502, 0.873821971016996, 0.063089014491502],
    [0.063089014491502, 0.063089014491502, 0.873821971016996],
    [0.501426509658179, 0.249286745170910, 0.249286745170910],
    [0.249286745170910, 0.501426509658179, 0.249286745170910],
    [0.249286745170910, 0.249286745170910, 0.501426509658179],
    [0.636502499121399, 0.310352451033785, 0.053145049844816],
    [0.636502499121399, 0.053145049844816, 0.310352451033785],
    [0.310352451033785, 0.636502499121399, 0.053145049844816],
    [0.310352451033785, 0.053145049844816, 0.636502499121399],
    [0.053145049844816, 0.636502499121399, 0.310352451033785],
    [0.053145049844816, 0.310352451033785, 0.636502499121399],
];

const DUNAVANT_12_WTS: [f64; 12] = [
    0.050844906370207, 0.050844906370207, 0.050844906370207,
    0.116786275726379, 0.116786275726379, 0.116786275726379,
    0.082851075618374, 0.082851075618374, 0.082851075618374,
    0.082851075618374, 0.082851075618374, 0.082851075618374,
];

// Exact positive-weight 24-point degree-6 symmetric quadrature rule on reference tet
// (3 x 4-pt orbits + 1 x 12-pt orbit; all weights > 0, sum == 1.0, monomial err <= 7e-16).
struct Keast24Ref {
    pts: [[f64; 4]; 24],
    wts: [f64; 24],
    dn: [[[f64; 3]; 10]; 24],
}

static KEAST_24_REF: OnceLock<Keast24Ref> = OnceLock::new();

#[allow(clippy::excessive_precision)]
fn build_keast24_ref() -> Keast24Ref {
    let pts: [[f64; 4]; 24] = [
        [0.04067395853462546, 0.04067395853462546, 0.04067395853462546, 0.87797812439612366],
        [0.04067395853462546, 0.04067395853462546, 0.87797812439612366, 0.04067395853462546],
        [0.04067395853462546, 0.87797812439612366, 0.04067395853462546, 0.04067395853462546],
        [0.87797812439612366, 0.04067395853462546, 0.04067395853462546, 0.04067395853462546],
        [0.21460287125912297, 0.21460287125912297, 0.21460287125912297, 0.35619138622263113],
        [0.21460287125912297, 0.21460287125912297, 0.35619138622263113, 0.21460287125912297],
        [0.21460287125912297, 0.35619138622263113, 0.21460287125912297, 0.21460287125912297],
        [0.35619138622263113, 0.21460287125912297, 0.21460287125912297, 0.21460287125912297],
        [0.32233789014228414, 0.32233789014228414, 0.32233789014228414, 0.03298632957314762],
        [0.32233789014228414, 0.32233789014228414, 0.03298632957314762, 0.32233789014228414],
        [0.32233789014228414, 0.03298632957314762, 0.32233789014228414, 0.32233789014228414],
        [0.03298632957314762, 0.32233789014228414, 0.32233789014228414, 0.32233789014228414],
        [0.06366100187501685, 0.06366100187501685, 0.26967233145832575, 0.60300566479164064],
        [0.06366100187501685, 0.06366100187501685, 0.60300566479164064, 0.26967233145832575],
        [0.06366100187501685, 0.26967233145832575, 0.06366100187501685, 0.60300566479164064],
        [0.06366100187501685, 0.26967233145832575, 0.60300566479164064, 0.06366100187501685],
        [0.06366100187501685, 0.60300566479164064, 0.06366100187501685, 0.26967233145832575],
        [0.06366100187501685, 0.60300566479164064, 0.26967233145832575, 0.06366100187501685],
        [0.26967233145832575, 0.06366100187501685, 0.06366100187501685, 0.60300566479164064],
        [0.26967233145832575, 0.06366100187501685, 0.60300566479164064, 0.06366100187501685],
        [0.26967233145832575, 0.60300566479164064, 0.06366100187501685, 0.06366100187501685],
        [0.60300566479164064, 0.06366100187501685, 0.06366100187501685, 0.26967233145832575],
        [0.60300566479164064, 0.06366100187501685, 0.26967233145832575, 0.06366100187501685],
        [0.60300566479164064, 0.26967233145832575, 0.06366100187501685, 0.06366100187501685],
    ];
    let wts: [f64; 24] = [
        0.01007721105532501,
        0.01007721105532501,
        0.01007721105532501,
        0.01007721105532501,
        0.03992275025819470,
        0.03992275025819470,
        0.03992275025819470,
        0.03992275025819470,
        0.05535718154363248,
        0.05535718154363248,
        0.05535718154363248,
        0.05535718154363248,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
        0.04821428571428253,
    ];

    let mut dn = [[[0.0f64; 3]; 10]; 24];
    for q in 0..24 {
        let l = pts[q];
        for k in 0..4 {
            let fac = 4.0 * l[k] - 1.0;
            for d in 0..3 {
                dn[q][k][d] = fac * G_REF[k][d];
            }
        }
        for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
            for d in 0..3 {
                dn[q][4 + loc][d] = 4.0 * (l[b] * G_REF[a][d] + l[a] * G_REF[b][d]);
            }
        }
    }
    Keast24Ref { pts, wts, dn }
}

#[inline]
fn keast24_ref() -> &'static Keast24Ref {
    KEAST_24_REF.get_or_init(build_keast24_ref)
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
fn det_and_inv_3x3(j: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];
    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    if det.abs() <= 1e-36 {
        return (det, [[0.0; 3]; 3]);
    }
    let inv_d = 1.0 / det;
    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);
    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    let inv = [
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ];
    (det, inv)
}

#[inline]
fn eval_ref_p2_at_bary(
    l: [f64; 4],
    nd4: [i64; 4],
    signs: [f64; 6],
) -> ([[f64; 3]; 20], [[f64; 3]; 20]) {
    let mut phi = [[0.0f64; 3]; 20];
    let mut curl_p = [[0.0f64; 3]; 20];
    for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
        let s = signs[loc];
        let c_ab = cross3(G_REF[a], G_REF[b]);
        for c in 0..3 {
            phi[loc][c] = s * (l[a] * G_REF[b][c] - l[b] * G_REF[a][c]);
            curl_p[loc][c] = 2.0 * s * c_ab[c];
        }
        let (oa, ob) = if nd4[a] < nd4[b] { (a, b) } else { (b, a) };
        for c in 0..3 {
            phi[6 + loc][c] = l[oa] * G_REF[ob][c] + l[ob] * G_REF[oa][c];
        }
    }
    for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
        let mut trip = [a, b, c];
        trip.sort_by_key(|&k| nd4[k]);
        let (i0, i1, i2) = (trip[0], trip[1], trip[2]);
        let (l0, l1, l2) = (l[i0], l[i1], l[i2]);
        let (g0, g1, g2) = (G_REF[i0], G_REF[i1], G_REF[i2]);
        let t1 = [
            l1 * g2[0] - l2 * g1[0],
            l1 * g2[1] - l2 * g1[1],
            l1 * g2[2] - l2 * g1[2],
        ];
        let t2 = [
            l2 * g0[0] - l0 * g2[0],
            l2 * g0[1] - l0 * g2[1],
            l2 * g0[2] - l0 * g2[2],
        ];
        let c0t1 = cross3(g0, t1);
        let c1t2 = cross3(g1, t2);
        let g12 = cross3(g1, g2);
        let g20 = cross3(g2, g0);
        for d in 0..3 {
            phi[12 + 2 * fl][d] = l0 * t1[d];
            curl_p[12 + 2 * fl][d] = c0t1[d] + 2.0 * l0 * g12[d];
            phi[12 + 2 * fl + 1][d] = l1 * t2[d];
            curl_p[12 + 2 * fl + 1][d] = c1t2[d] + 2.0 * l1 * g20[d];
        }
    }
    (phi, curl_p)
}

#[allow(clippy::type_complexity)]
fn build_csr_from_elem_20x20(
    n_dofs: usize,
    edofs: &[[i64; 20]],
    elem_km: &[([f64; 400], [f64; 400], [f64; 400], [f64; 400])],
) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    // Deterministic zero-atomic Gather-by-DOF assembly
    let mut row_elems: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_dofs];
    for (e, gd) in edofs.iter().enumerate() {
        for (li, &row) in gd.iter().enumerate() {
            row_elems[row as usize].push((e, li));
        }
    }

    let rows_out: Vec<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let elems = &row_elems[row];
            let mut entries: Vec<(i64, f64, f64, f64, f64)> =
                Vec::with_capacity(elems.len() * 20);
            for &(e, li) in elems {
                let gd = &edofs[e];
                let (kr, ki, mr, mi) = &elem_km[e];
                let base = li * 20;
                for lj in 0..20 {
                    entries.push((
                        gd[lj],
                        kr[base + lj],
                        ki[base + lj],
                        mr[base + lj],
                        mi[base + lj],
                    ));
                }
            }
            entries.sort_unstable_by_key(|p| p.0);
            let mut cols: Vec<i64> = Vec::with_capacity(entries.len());
            let mut k_re: Vec<f64> = Vec::with_capacity(entries.len());
            let mut k_im: Vec<f64> = Vec::with_capacity(entries.len());
            let mut m_re: Vec<f64> = Vec::with_capacity(entries.len());
            let mut m_im: Vec<f64> = Vec::with_capacity(entries.len());
            for (c, vkr, vki, vmr, vmi) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c {
                        *k_re.last_mut().unwrap() += vkr;
                        *k_im.last_mut().unwrap() += vki;
                        *m_re.last_mut().unwrap() += vmr;
                        *m_im.last_mut().unwrap() += vmi;
                        continue;
                    }
                }
                cols.push(c);
                k_re.push(vkr);
                k_im.push(vki);
                m_re.push(vmr);
                m_im.push(vmi);
            }
            (cols, k_re, k_im, m_re, m_im)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    let mut indices = Vec::new();
    let mut k_re = Vec::new();
    let mut k_im = Vec::new();
    let mut m_re = Vec::new();
    let mut m_im = Vec::new();
    indptr.push(0i64);
    for (c, kr, ki, mr, mi) in rows_out {
        indices.extend(c);
        k_re.extend(kr);
        k_im.extend(ki);
        m_re.extend(mr);
        m_im.extend(mi);
        indptr.push(indices.len() as i64);
    }
    (indptr, indices, k_re, k_im, m_re, m_im)
}

type CurvedElemRes = ([f64; 400], [f64; 400], [f64; 400], [f64; 400], f64, f64);
type CurvedFaceLocal = ([i64; 8], [[f64; 8]; 8], Option<[f64; 8]>);

/// Pure-Rust `rayon`-parallel 10-node isoparametric curved quadratic (`P2`) `p=2` Nedelec
/// volume assembler using exact 24-point order-6 positive Keast/Shunn-Ham quadrature and covariant Piola mapping.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (verts10, tets10, elem_dofs, elem_signs, n_dofs, eps_re, eps_im, imu_re, imu_im, strict_positive_det = false))]
pub fn assemble_curved_nedelec_p2_csr<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps_re: PyReadonlyArray2<'py, f64>,
    eps_im: PyReadonlyArray2<'py, f64>,
    imu_re: PyReadonlyArray2<'py, f64>,
    imu_im: PyReadonlyArray2<'py, f64>,
    strict_positive_det: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = verts10.as_array();
    let t_a = tets10.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let er_a = eps_re.as_array();
    let ei_a = eps_im.as_array();
    let ir_a = imu_re.as_array();
    let ii_a = imu_im.as_array();

    let n_t = t_a.nrows();
    if v_a.ncols() != 3 || t_a.ncols() != 10 || d_a.ncols() != 20 || s_a.ncols() < 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid array shapes in assemble_curved_nedelec_p2_csr",
        ));
    }
    if er_a.nrows() != n_t || er_a.ncols() != 3 || ir_a.nrows() != n_t || ir_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "eps and inv_mu arrays must have shape (N_tets, 3)",
        ));
    }

    let verts_v: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_v: Vec<[i64; 10]> = (0..n_t)
        .map(|e| {
            let mut r = [0i64; 10];
            for k in 0..10 {
                r[k] = t_a[[e, k]];
            }
            r
        })
        .collect();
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
    let er_v: Vec<[f64; 3]> = (0..n_t)
        .map(|e| [er_a[[e, 0]], er_a[[e, 1]], er_a[[e, 2]]])
        .collect();
    let ei_v: Vec<[f64; 3]> = (0..n_t)
        .map(|e| [ei_a[[e, 0]], ei_a[[e, 1]], ei_a[[e, 2]]])
        .collect();
    let ir_v: Vec<[f64; 3]> = (0..n_t)
        .map(|e| [ir_a[[e, 0]], ir_a[[e, 1]], ir_a[[e, 2]]])
        .collect();
    let ii_v: Vec<[f64; 3]> = (0..n_t)
        .map(|e| [ii_a[[e, 0]], ii_a[[e, 1]], ii_a[[e, 2]]])
        .collect();

    let res = py.allow_threads(|| -> Result<_, String> {
        let kref = keast24_ref();

        let elem_results: Result<Vec<CurvedElemRes>, String> =
            (0..n_t)
                .into_par_iter()
                .map(|e| {
                    let nd = tets_v[e];
                    let nd4 = [nd[0], nd[1], nd[2], nd[3]];
                    let mut coords = [[0.0f64; 3]; 10];
                    for k in 0..10 {
                        coords[k] = verts_v[nd[k] as usize];
                    }
                    // Linear tet reference determinant for sign-flip / fold detection
                    let e1 = [
                        coords[1][0] - coords[0][0],
                        coords[1][1] - coords[0][1],
                        coords[1][2] - coords[0][2],
                    ];
                    let e2 = [
                        coords[2][0] - coords[0][0],
                        coords[2][1] - coords[0][1],
                        coords[2][2] - coords[0][2],
                    ];
                    let e3 = [
                        coords[3][0] - coords[0][0],
                        coords[3][1] - coords[0][1],
                        coords[3][2] - coords[0][2],
                    ];
                    let det_lin = dot3(e1, cross3(e2, e3));
                    if det_lin.abs() <= 1e-36 {
                        return Err(format!("Degenerate linear base tet {e} (det_lin={det_lin})"));
                    }

                    let mut k_re_loc = [0.0f64; 400];
                    let mut k_im_loc = [0.0f64; 400];
                    let mut m_re_loc = [0.0f64; 400];
                    let mut m_im_loc = [0.0f64; 400];
                    let er_e = er_v[e];
                    let ei_e = ei_v[e];
                    let ir_e = ir_v[e];
                    let ii_e = ii_v[e];
                    let s6 = esigns_v[e];

                    let mut min_det_e = f64::INFINITY;
                    let mut min_ratio_e = f64::INFINITY;

                    for q in 0..24 {
                        // J[i][j] = sum_k coords[k][i] * dN[q][k][j]
                        let mut jmat = [[0.0f64; 3]; 3];
                        for k in 0..10 {
                            let ck = coords[k];
                            let dnk = kref.dn[q][k];
                            for i in 0..3 {
                                jmat[i][0] += ck[i] * dnk[0];
                                jmat[i][1] += ck[i] * dnk[1];
                                jmat[i][2] += ck[i] * dnk[2];
                            }
                        }
                        let (det_j, j_inv) = det_and_inv_3x3(jmat);
                        let abs_det = det_j.abs();
                        if abs_det <= 1e-30 {
                            return Err(format!(
                                "Degenerate curved tet {e} at Keast pt {q} (det J={det_j})"
                            ));
                        }
                        if det_j * det_lin <= 0.0 {
                            return Err(format!(
                                "Inverted/folded curved tet {e} at Keast pt {q} (det J={det_j}, det_lin={det_lin})"
                            ));
                        }
                        if strict_positive_det && det_j <= 0.0 {
                            return Err(format!(
                                "Negative det J={det_j} in curved tet {e} at Keast pt {q}"
                            ));
                        }
                        min_det_e = min_det_e.min(det_j);
                        min_ratio_e = min_ratio_e.min(det_j / det_lin);

                        let (phi_hat, curl_hat) = eval_ref_p2_at_bary(kref.pts[q], nd4, s6);
                        let wq = kref.wts[q] * (abs_det / 6.0);
                        let inv_det = 1.0 / det_j;

                        // Covariant Piola pullback: phi_p = J^{-T} phi_hat, curl_p = (J curl_hat)/det_j
                        let mut phi_p = [[0.0f64; 3]; 20];
                        let mut curl_p = [[0.0f64; 3]; 20];
                        for b in 0..20 {
                            let ph = phi_hat[b];
                            let ch = curl_hat[b];
                            for c in 0..3 {
                                phi_p[b][c] =
                                    j_inv[0][c] * ph[0] + j_inv[1][c] * ph[1] + j_inv[2][c] * ph[2];
                                curl_p[b][c] = (jmat[c][0] * ch[0]
                                    + jmat[c][1] * ch[1]
                                    + jmat[c][2] * ch[2])
                                    * inv_det;
                            }
                        }

                        // Strictly non-conjugate complex-symmetric accumulation
                        for i in 0..20 {
                            let pi = phi_p[i];
                            let ci = curl_p[i];
                            let w_pi_er = [wq * pi[0] * er_e[0], wq * pi[1] * er_e[1], wq * pi[2] * er_e[2]];
                            let w_pi_ei = [wq * pi[0] * ei_e[0], wq * pi[1] * ei_e[1], wq * pi[2] * ei_e[2]];
                            let w_ci_ir = [wq * ci[0] * ir_e[0], wq * ci[1] * ir_e[1], wq * ci[2] * ir_e[2]];
                            let w_ci_ii = [wq * ci[0] * ii_e[0], wq * ci[1] * ii_e[1], wq * ci[2] * ii_e[2]];
                            for j in i..20 {
                                let pj = phi_p[j];
                                let cj = curl_p[j];
                                let kr = w_ci_ir[0] * cj[0] + w_ci_ir[1] * cj[1] + w_ci_ir[2] * cj[2];
                                let ki = w_ci_ii[0] * cj[0] + w_ci_ii[1] * cj[1] + w_ci_ii[2] * cj[2];
                                let mr = w_pi_er[0] * pj[0] + w_pi_er[1] * pj[1] + w_pi_er[2] * pj[2];
                                let mi = w_pi_ei[0] * pj[0] + w_pi_ei[1] * pj[1] + w_pi_ei[2] * pj[2];
                                let idx_ij = i * 20 + j;
                                k_re_loc[idx_ij] += kr;
                                k_im_loc[idx_ij] += ki;
                                m_re_loc[idx_ij] += mr;
                                m_im_loc[idx_ij] += mi;
                                if i != j {
                                    let idx_ji = j * 20 + i;
                                    k_re_loc[idx_ji] += kr;
                                    k_im_loc[idx_ji] += ki;
                                    m_re_loc[idx_ji] += mr;
                                    m_im_loc[idx_ji] += mi;
                                }
                            }
                        }
                    }
                    Ok((k_re_loc, k_im_loc, m_re_loc, m_im_loc, min_det_e, min_ratio_e))
                })
                .collect();

        let elems = elem_results?;
        let mut min_det_all = f64::INFINITY;
        let mut min_ratio_all = f64::INFINITY;
        let mut elem_km = Vec::with_capacity(n_t);
        for (kr, ki, mr, mi, md, mr_det) in elems {
            min_det_all = min_det_all.min(md);
            min_ratio_all = min_ratio_all.min(mr_det);
            elem_km.push((kr, ki, mr, mi));
        }
        let (ip, ix, kr, ki, mr, mi) = build_csr_from_elem_20x20(n_dofs, &edofs_v, &elem_km);
        Ok((ip, ix, kr, ki, mr, mi, min_det_all, min_ratio_all))
    })
    .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let (indptr, indices, k_re, k_im, m_re, m_im, min_det_j, min_det_ratio) = res;
    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im))?;
    out.set_item("min_det_j", min_det_j)?;
    out.set_item("min_det_ratio", min_det_ratio)?;
    Ok(out)
}

#[inline]
fn mat3_mul_c9(ar: [f64; 9], ai: [f64; 9], br: [f64; 9], bi: [f64; 9]) -> ([f64; 9], [f64; 9]) {
    let mut cr = [0.0f64; 9];
    let mut ci = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            let mut sr = 0.0;
            let mut si = 0.0;
            for k in 0..3 {
                sr += ar[r * 3 + k] * br[k * 3 + c] - ai[r * 3 + k] * bi[k * 3 + c];
                si += ar[r * 3 + k] * bi[k * 3 + c] + ai[r * 3 + k] * br[k * 3 + c];
            }
            cr[r * 3 + c] = sr;
            ci[r * 3 + c] = si;
        }
    }
    (cr, ci)
}

#[inline]
fn vec_t_mat3_vec(u: [f64; 3], m: [f64; 9], v: [f64; 3]) -> f64 {
    let w0 = u[0] * m[0] + u[1] * m[3] + u[2] * m[6];
    let w1 = u[0] * m[1] + u[1] * m[4] + u[2] * m[7];
    let w2 = u[0] * m[2] + u[1] * m[5] + u[2] * m[8];
    w0 * v[0] + w1 * v[1] + w2 * v[2]
}

#[allow(clippy::type_complexity)]
fn build_csr_from_elem_20x20_kmc(
    n_dofs: usize,
    edofs: &[[i64; 20]],
    elem_kmc: &[([f64; 400], [f64; 400], [f64; 400], [f64; 400], [f64; 400], [f64; 400])],
) -> (
    Vec<i64>,
    Vec<i64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let mut row_elems: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_dofs];
    for (e, gd) in edofs.iter().enumerate() {
        for (li, &row) in gd.iter().enumerate() {
            row_elems[row as usize].push((e, li));
        }
    }
    type Row6 = (
        Vec<i64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    );
    let rows_out: Vec<Row6> = (0..n_dofs)
        .into_par_iter()
        .map(|row| {
            let elems = &row_elems[row];
            let mut entries: Vec<(i64, f64, f64, f64, f64, f64, f64)> =
                Vec::with_capacity(elems.len() * 20);
            for &(e, li) in elems {
                let gd = &edofs[e];
                let (kr, ki, mr, mi, cr, ci) = &elem_kmc[e];
                let base = li * 20;
                for (lj, &col) in gd.iter().enumerate() {
                    let idx = base + lj;
                    entries.push((col, kr[idx], ki[idx], mr[idx], mi[idx], cr[idx], ci[idx]));
                }
            }
            entries.sort_unstable_by_key(|p| p.0);
            let mut cols = Vec::with_capacity(entries.len());
            let mut k_re = Vec::with_capacity(entries.len());
            let mut k_im = Vec::with_capacity(entries.len());
            let mut m_re = Vec::with_capacity(entries.len());
            let mut m_im = Vec::with_capacity(entries.len());
            let mut c_re = Vec::with_capacity(entries.len());
            let mut c_im = Vec::with_capacity(entries.len());
            for (c, vkr, vki, vmr, vmi, vcr, vci) in entries {
                if let Some(&last_c) = cols.last() {
                    if last_c == c {
                        *k_re.last_mut().unwrap() += vkr;
                        *k_im.last_mut().unwrap() += vki;
                        *m_re.last_mut().unwrap() += vmr;
                        *m_im.last_mut().unwrap() += vmi;
                        *c_re.last_mut().unwrap() += vcr;
                        *c_im.last_mut().unwrap() += vci;
                        continue;
                    }
                }
                cols.push(c);
                k_re.push(vkr);
                k_im.push(vki);
                m_re.push(vmr);
                m_im.push(vmi);
                c_re.push(vcr);
                c_im.push(vci);
            }
            (cols, k_re, k_im, m_re, m_im, c_re, c_im)
        })
        .collect();

    let mut indptr = Vec::with_capacity(n_dofs + 1);
    let mut indices = Vec::new();
    let mut k_re = Vec::new();
    let mut k_im = Vec::new();
    let mut m_re = Vec::new();
    let mut m_im = Vec::new();
    let mut c_re = Vec::new();
    let mut c_im = Vec::new();
    indptr.push(0i64);
    for (c, kr, ki, mr, mi, cr, ci) in rows_out {
        indices.extend(c);
        k_re.extend(kr);
        k_im.extend(ki);
        m_re.extend(mr);
        m_im.extend(mi);
        c_re.extend(cr);
        c_im.extend(ci);
        indptr.push(indices.len() as i64);
    }
    (indptr, indices, k_re, k_im, m_re, m_im, c_re, c_im)
}

/// v2.8 W10: Curved 10-node isoparametric `P2` `p=2` Nedelec full 9-scalar non-reciprocal /
/// bianisotropic assembler (11-pt Keast, strictly non-conjugate bilinear, zero OpenMP).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (verts10, tets10, elem_dofs, elem_signs, n_dofs, eps9_re, eps9_im, imu9_re, imu9_im, xi9_re = None, xi9_im = None, zeta9_re = None, zeta9_im = None, strict_positive_det = false))]
pub fn assemble_curved_nedelec_p2_full_tensor_csr<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    eps9_re: PyReadonlyArray2<'py, f64>,
    eps9_im: PyReadonlyArray2<'py, f64>,
    imu9_re: PyReadonlyArray2<'py, f64>,
    imu9_im: PyReadonlyArray2<'py, f64>,
    xi9_re: Option<PyReadonlyArray2<'py, f64>>,
    xi9_im: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_re: Option<PyReadonlyArray2<'py, f64>>,
    zeta9_im: Option<PyReadonlyArray2<'py, f64>>,
    strict_positive_det: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = verts10.as_array();
    let t_a = tets10.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let er_a = eps9_re.as_array();
    let ei_a = eps9_im.as_array();
    let ir_a = imu9_re.as_array();
    let ii_a = imu9_im.as_array();

    let n_t = t_a.nrows();
    if v_a.ncols() != 3 || t_a.ncols() != 10 || d_a.ncols() != 20 || s_a.ncols() < 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid array shapes in assemble_curved_nedelec_p2_full_tensor_csr",
        ));
    }
    if er_a.nrows() != n_t || er_a.ncols() != 9 || ir_a.nrows() != n_t || ir_a.ncols() != 9 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "9-scalar eps9/imu9 tensors must have shape (N_tets, 9)",
        ));
    }
    let read_opt9 = |opt: Option<PyReadonlyArray2<'py, f64>>| -> PyResult<Option<Vec<[f64; 9]>>> {
        if let Some(a) = opt {
            let av = a.as_array();
            if av.nrows() != n_t || av.ncols() != 9 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Optional xi9/zeta9 tensors must have shape (N_tets, 9)",
                ));
            }
            Ok(Some(
                (0..n_t)
                    .map(|e| {
                        let mut r = [0.0f64; 9];
                        for k in 0..9 {
                            r[k] = av[[e, k]];
                        }
                        r
                    })
                    .collect(),
            ))
        } else {
            Ok(None)
        }
    };
    let xr_opt = read_opt9(xi9_re)?;
    let xi_opt = read_opt9(xi9_im)?;
    let zr_opt = read_opt9(zeta9_re)?;
    let zi_opt = read_opt9(zeta9_im)?;

    let verts_v: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_v: Vec<[i64; 10]> = (0..n_t)
        .map(|e| {
            let mut r = [0i64; 10];
            for k in 0..10 {
                r[k] = t_a[[e, k]];
            }
            r
        })
        .collect();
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
    let to_v9 = |av: numpy::ndarray::ArrayView2<'_, f64>| -> Vec<[f64; 9]> {
        (0..n_t)
            .map(|e| {
                let mut r = [0.0f64; 9];
                for k in 0..9 {
                    r[k] = av[[e, k]];
                }
                r
            })
            .collect()
    };
    let er_v = to_v9(er_a);
    let ei_v = to_v9(ei_a);
    let ir_v = to_v9(ir_a);
    let ii_v = to_v9(ii_a);

    let res = py
        .allow_threads(|| -> Result<_, String> {
            let kref = keast24_ref();
            type CurvedFullElem = (
                [f64; 400],
                [f64; 400],
                [f64; 400],
                [f64; 400],
                [f64; 400],
                [f64; 400],
                f64,
                f64,
            );
            let elem_results: Result<Vec<CurvedFullElem>, String> = (0..n_t)
                .into_par_iter()
                .map(|e| {
                    let nd = tets_v[e];
                    let nd4 = [nd[0], nd[1], nd[2], nd[3]];
                    let mut coords = [[0.0f64; 3]; 10];
                    for k in 0..10 {
                        coords[k] = verts_v[nd[k] as usize];
                    }
                    let e1 = [
                        coords[1][0] - coords[0][0],
                        coords[1][1] - coords[0][1],
                        coords[1][2] - coords[0][2],
                    ];
                    let e2 = [
                        coords[2][0] - coords[0][0],
                        coords[2][1] - coords[0][1],
                        coords[2][2] - coords[0][2],
                    ];
                    let e3 = [
                        coords[3][0] - coords[0][0],
                        coords[3][1] - coords[0][1],
                        coords[3][2] - coords[0][2],
                    ];
                    let det_lin = dot3(e1, cross3(e2, e3));
                    if det_lin.abs() <= 1e-36 {
                        return Err(format!("Degenerate linear base tet {e} (det_lin={det_lin})"));
                    }

                    let ir_e = ir_v[e];
                    let ii_e = ii_v[e];
                    let has_me = xr_opt.is_some()
                        || xi_opt.is_some()
                        || zr_opt.is_some()
                        || zi_opt.is_some();
                    let (er_eff, ei_eff, q1r, q1i, q2r, q2i) = if has_me {
                        let xr = xr_opt.as_ref().map_or([0.0; 9], |v| v[e]);
                        let xi = xi_opt.as_ref().map_or([0.0; 9], |v| v[e]);
                        let zr = zr_opt.as_ref().map_or([0.0; 9], |v| v[e]);
                        let zi = zi_opt.as_ref().map_or([0.0; 9], |v| v[e]);
                        let (q1_r, q1_i) = mat3_mul_c9(ir_e, ii_e, zr, zi);
                        let (q2_r, q2_i) = mat3_mul_c9(xr, xi, ir_e, ii_e);
                        let (sub_r, sub_i) = mat3_mul_c9(xr, xi, q1_r, q1_i);
                        let mut ee_r = er_v[e];
                        let mut ee_i = ei_v[e];
                        for k in 0..9 {
                            ee_r[k] -= sub_r[k];
                            ee_i[k] -= sub_i[k];
                        }
                        (ee_r, ee_i, q1_r, q1_i, q2_r, q2_i)
                    } else {
                        (er_v[e], ei_v[e], [0.0; 9], [0.0; 9], [0.0; 9], [0.0; 9])
                    };

                    let mut k_re_loc = [0.0f64; 400];
                    let mut k_im_loc = [0.0f64; 400];
                    let mut m_re_loc = [0.0f64; 400];
                    let mut m_im_loc = [0.0f64; 400];
                    let mut c_re_loc = [0.0f64; 400];
                    let mut c_im_loc = [0.0f64; 400];
                    let s6 = esigns_v[e];
                    let mut min_det_e = f64::INFINITY;
                    let mut min_ratio_e = f64::INFINITY;

                    for q in 0..24 {
                        let mut jmat = [[0.0f64; 3]; 3];
                        for k in 0..10 {
                            let ck = coords[k];
                            let dnk = kref.dn[q][k];
                            for i in 0..3 {
                                jmat[i][0] += ck[i] * dnk[0];
                                jmat[i][1] += ck[i] * dnk[1];
                                jmat[i][2] += ck[i] * dnk[2];
                            }
                        }
                        let (det_j, j_inv) = det_and_inv_3x3(jmat);
                        let abs_det = det_j.abs();
                        if abs_det <= 1e-30 {
                            return Err(format!(
                                "Degenerate curved tet {e} at Keast pt {q} (det J={det_j})"
                            ));
                        }
                        if det_j * det_lin <= 0.0 {
                            return Err(format!(
                                "Inverted/folded curved tet {e} at Keast pt {q} (det J={det_j}, det_lin={det_lin})"
                            ));
                        }
                        if strict_positive_det && det_j <= 0.0 {
                            return Err(format!(
                                "Negative det J={det_j} in curved tet {e} at Keast pt {q}"
                            ));
                        }
                        min_det_e = min_det_e.min(det_j);
                        min_ratio_e = min_ratio_e.min(det_j / det_lin);

                        let (phi_hat, curl_hat) = eval_ref_p2_at_bary(kref.pts[q], nd4, s6);
                        let wq = kref.wts[q] * (abs_det / 6.0);
                        let inv_det = 1.0 / det_j;

                        let mut phi_p = [[0.0f64; 3]; 20];
                        let mut curl_p = [[0.0f64; 3]; 20];
                        for b in 0..20 {
                            let ph = phi_hat[b];
                            let ch = curl_hat[b];
                            for c in 0..3 {
                                phi_p[b][c] = j_inv[0][c] * ph[0]
                                    + j_inv[1][c] * ph[1]
                                    + j_inv[2][c] * ph[2];
                                curl_p[b][c] = (jmat[c][0] * ch[0]
                                    + jmat[c][1] * ch[1]
                                    + jmat[c][2] * ch[2])
                                    * inv_det;
                            }
                        }

                        // Full non-symmetric 20x20 accumulation (zero conjugation!)
                        for i in 0..20 {
                            let pi = phi_p[i];
                            let ci = curl_p[i];
                            for j in 0..20 {
                                let pj = phi_p[j];
                                let cj = curl_p[j];
                                let idx = i * 20 + j;
                                k_re_loc[idx] += wq * vec_t_mat3_vec(ci, ir_e, cj);
                                k_im_loc[idx] += wq * vec_t_mat3_vec(ci, ii_e, cj);
                                m_re_loc[idx] += wq * vec_t_mat3_vec(pi, er_eff, pj);
                                m_im_loc[idx] += wq * vec_t_mat3_vec(pi, ei_eff, pj);
                                if has_me {
                                    c_re_loc[idx] += wq
                                        * (vec_t_mat3_vec(ci, q1r, pj)
                                            - vec_t_mat3_vec(pi, q2r, cj));
                                    c_im_loc[idx] += wq
                                        * (vec_t_mat3_vec(ci, q1i, pj)
                                            - vec_t_mat3_vec(pi, q2i, cj));
                                }
                            }
                        }
                    }
                    Ok((
                        k_re_loc,
                        k_im_loc,
                        m_re_loc,
                        m_im_loc,
                        c_re_loc,
                        c_im_loc,
                        min_det_e,
                        min_ratio_e,
                    ))
                })
                .collect();

            let elems = elem_results?;
            let mut min_det_all = f64::INFINITY;
            let mut min_ratio_all = f64::INFINITY;
            let mut elem_kmc = Vec::with_capacity(n_t);
            for (kr, ki, mr, mi, cr, ci, md, mr_det) in elems {
                min_det_all = min_det_all.min(md);
                min_ratio_all = min_ratio_all.min(mr_det);
                elem_kmc.push((kr, ki, mr, mi, cr, ci));
            }
            let (ip, ix, kr, ki, mr, mi, cr, ci) =
                build_csr_from_elem_20x20_kmc(n_dofs, &edofs_v, &elem_kmc);
            Ok((ip, ix, kr, ki, mr, mi, cr, ci, min_det_all, min_ratio_all))
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let (indptr, indices, k_re, k_im, m_re, m_im, c_re, c_im, min_det_j, min_det_ratio) = res;
    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("k_re", PyArray1::from_vec(py, k_re))?;
    out.set_item("k_im", PyArray1::from_vec(py, k_im))?;
    out.set_item("m_re", PyArray1::from_vec(py, m_re))?;
    out.set_item("m_im", PyArray1::from_vec(py, m_im))?;
    out.set_item("c_re", PyArray1::from_vec(py, c_re))?;
    out.set_item("c_im", PyArray1::from_vec(py, c_im))?;
    out.set_item("min_det_j", min_det_j)?;
    out.set_item("min_det_ratio", min_det_ratio)?;
    Ok(out)
}

/// Assemble tangential 3D `p=2` surface mass `M_s` (ABC / Huray SIBC / lumped ports / curved ports)
/// on curved 6-node quadratic boundary triangles extracted from 10-node `P2` tetrahedra.
///
/// Uses exact 12-pt Dunavant degree-6 quadrature with spatially varying quadratic surface Jacobian
/// `dS = 0.5 * ||dX/du x dX/dv||` and volume covariant Piola map `J^{-T}`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (verts10, tets10, elem_dofs, elem_signs, n_dofs, target_tris, tri_owners, weight_scalar = 1.0, tri_weights = None, pol_dir = None, emit_lumped_rhs = false))]
pub fn assemble_curved_surface_mass_p2_rs<'py>(
    py: Python<'py>,
    verts10: PyReadonlyArray2<'py, f64>,
    tets10: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    target_tris: PyReadonlyArray2<'py, i64>,
    tri_owners: PyReadonlyArray1<'py, i64>,
    weight_scalar: f64,
    tri_weights: Option<PyReadonlyArray1<'py, f64>>,
    pol_dir: Option<[f64; 3]>,
    emit_lumped_rhs: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = verts10.as_array();
    let t_a = tets10.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let tt_a = target_tris.as_array();
    let own_v = tri_owners.as_slice()?.to_vec();
    let n_tri = tt_a.nrows();
    if own_v.len() != n_tri {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tri_owners length must match target_tris nrows",
        ));
    }
    let tw_vec: Option<Vec<f64>> = match tri_weights {
        Some(arr) => Some(arr.as_slice()?.to_vec()),
        None => None,
    };
    let pol_u: Option<[f64; 3]> = pol_dir.and_then(|pv| {
        let pn = dot3(pv, pv).sqrt();
        if pn > 1e-18 {
            Some([pv[0] / pn, pv[1] / pn, pv[2] / pn])
        } else {
            None
        }
    });

    let verts_v: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_v: Vec<[i64; 10]> = (0..t_a.nrows())
        .map(|e| {
            let mut r = [0i64; 10];
            for k in 0..10 {
                r[k] = t_a[[e, k]];
            }
            r
        })
        .collect();
    let edofs_v: Vec<[i64; 20]> = (0..d_a.nrows())
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_v: Vec<[f64; 6]> = (0..s_a.nrows())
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
    let tris_v: Vec<[i64; 3]> = (0..n_tri)
        .map(|i| [tt_a[[i, 0]], tt_a[[i, 1]], tt_a[[i, 2]]])
        .collect();

    let (indptr, indices, val_re, val_im, b_re, total_curved_area) = py.allow_threads(|| {
        // Helper: 6-node quadratic triangle surface tangents at barycentric (l0, l1, l2)
        // Nodes: 0=fa, 1=fb, 2=fc, 3=mid(fa,fb), 4=mid(fa,fc), 5=mid(fb,fc)
        let eval_surf_jac = |p6: [[f64; 3]; 6], l: [f64; 3]| -> ([f64; 3], f64) {
            let (l0, l1, l2) = (l[0], l[1], l[2]);
            // d/d(l1) with l0 = 1 - l1 - l2
            let d_u = [
                -(4.0 * l0 - 1.0),
                4.0 * l1 - 1.0,
                0.0,
                4.0 * (l0 - l1),
                -4.0 * l2,
                4.0 * l2,
            ];
            // d/d(l2) with l0 = 1 - l1 - l2
            let d_v = [
                -(4.0 * l0 - 1.0),
                0.0,
                4.0 * l2 - 1.0,
                -4.0 * l1,
                4.0 * (l0 - l2),
                4.0 * l1,
            ];
            let mut tu = [0.0f64; 3];
            let mut tv = [0.0f64; 3];
            for k in 0..6 {
                for c in 0..3 {
                    tu[c] += d_u[k] * p6[k][c];
                    tv[c] += d_v[k] * p6[k][c];
                }
            }
            let nv = cross3(tu, tv);
            let nlen = dot3(nv, nv).sqrt();
            if nlen <= 1e-24 {
                return ([0.0, 0.0, 1.0], 0.0);
            }
            ([nv[0] / nlen, nv[1] / nlen, nv[2] / nlen], 0.5 * nlen)
        };

        // First compute total curved surface area cleanly
        let per_tri_area: Vec<f64> = (0..n_tri)
            .into_par_iter()
            .map(|ti| {
                let e_raw = own_v[ti];
                if e_raw < 0 {
                    return 0.0;
                }
                let e = e_raw as usize;
                let gt = tris_v[ti];
                let nd = tets_v[e];
                let mut fl_found: Option<usize> = None;
                for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                    let (na, nb, nc) = (nd[a], nd[b], nd[c]);
                    if (na == gt[0] || na == gt[1] || na == gt[2])
                        && (nb == gt[0] || nb == gt[1] || nb == gt[2])
                        && (nc == gt[0] || nc == gt[1] || nc == gt[2])
                    {
                        fl_found = Some(fl);
                        break;
                    }
                }
                let Some(fl) = fl_found else {
                    return 0.0;
                };
                let (fa, fb, fc) = LOCAL_FACES_TET[fl];
                let fe = FACE_EDGE_IDX[fl];
                let p6 = [
                    verts_v[nd[fa] as usize],
                    verts_v[nd[fb] as usize],
                    verts_v[nd[fc] as usize],
                    verts_v[nd[4 + fe[0]] as usize],
                    verts_v[nd[4 + fe[1]] as usize],
                    verts_v[nd[4 + fe[2]] as usize],
                ];
                let mut a_sum = 0.0;
                for q in 0..12 {
                    let (_, ds) = eval_surf_jac(p6, DUNAVANT_12_PTS[q]);
                    a_sum += DUNAVANT_12_WTS[q] * ds;
                }
                a_sum
            })
            .collect();
        let total_area: f64 = per_tri_area.iter().sum();
        let b_scale = if emit_lumped_rhs && total_area > 1e-24 {
            (weight_scalar.max(1e-30) / total_area).sqrt()
        } else {
            0.0
        };

        let locals: Vec<CurvedFaceLocal> = (0..n_tri)
            .into_par_iter()
            .filter_map(|ti| {
                let e_raw = own_v[ti];
                if e_raw < 0 {
                    return None;
                }
                let e = e_raw as usize;
                let gt = tris_v[ti];
                let nd = tets_v[e];
                let mut fl_found: Option<usize> = None;
                for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                    let (na, nb, nc) = (nd[a], nd[b], nd[c]);
                    if (na == gt[0] || na == gt[1] || na == gt[2])
                        && (nb == gt[0] || nb == gt[1] || nb == gt[2])
                        && (nc == gt[0] || nc == gt[1] || nc == gt[2])
                    {
                        fl_found = Some(fl);
                        break;
                    }
                }
                let fl = fl_found?;
                let (fa, fb, fc) = LOCAL_FACES_TET[fl];
                let fe = FACE_EDGE_IDX[fl];
                let mut coords = [[0.0f64; 3]; 10];
                for k in 0..10 {
                    coords[k] = verts_v[nd[k] as usize];
                }
                let p6 = [
                    coords[fa],
                    coords[fb],
                    coords[fc],
                    coords[4 + fe[0]],
                    coords[4 + fe[1]],
                    coords[4 + fe[2]],
                ];
                let nd4 = [nd[0], nd[1], nd[2], nd[3]];
                let s6 = esigns_v[e];
                let tw = tw_vec.as_ref().map_or(1.0, |v| v[ti]);
                let ed = edofs_v[e];
                let fdofs = [
                    ed[fe[0]],
                    ed[fe[1]],
                    ed[fe[2]],
                    ed[6 + fe[0]],
                    ed[6 + fe[1]],
                    ed[6 + fe[2]],
                    ed[12 + 2 * fl],
                    ed[12 + 2 * fl + 1],
                ];
                let loc_map = [
                    fe[0],
                    fe[1],
                    fe[2],
                    6 + fe[0],
                    6 + fe[1],
                    6 + fe[2],
                    12 + 2 * fl,
                    12 + 2 * fl + 1,
                ];

                let mut m8 = [[0.0f64; 8]; 8];
                let mut b8 = [0.0f64; 8];
                for q in 0..12 {
                    let qp = DUNAVANT_12_PTS[q];
                    let (nrm, ds_half) = eval_surf_jac(p6, qp);
                    if ds_half <= 1e-24 {
                        continue;
                    }
                    let mut bt = [0.0f64; 4];
                    bt[fa] = qp[0];
                    bt[fb] = qp[1];
                    bt[fc] = qp[2];

                    // Compute volume Jacobian J(bt) at this curved face quadrature point
                    let mut dn_q = [[0.0f64; 3]; 10];
                    for k in 0..4 {
                        let fac = 4.0 * bt[k] - 1.0;
                        for d in 0..3 {
                            dn_q[k][d] = fac * G_REF[k][d];
                        }
                    }
                    for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                        for d in 0..3 {
                            dn_q[4 + loc][d] = 4.0 * (bt[b] * G_REF[a][d] + bt[a] * G_REF[b][d]);
                        }
                    }
                    let mut jmat = [[0.0f64; 3]; 3];
                    for k in 0..10 {
                        for i in 0..3 {
                            jmat[i][0] += coords[k][i] * dn_q[k][0];
                            jmat[i][1] += coords[k][i] * dn_q[k][1];
                            jmat[i][2] += coords[k][i] * dn_q[k][2];
                        }
                    }
                    let (det_j, j_inv) = det_and_inv_3x3(jmat);
                    if det_j.abs() <= 1e-30 {
                        continue;
                    }
                    let (phi_hat_all, _) = eval_ref_p2_at_bary(bt, nd4, s6);
                    let mut phi_t = [[0.0f64; 3]; 8];
                    for i in 0..8 {
                        let ph = phi_hat_all[loc_map[i]];
                        let pp = [
                            j_inv[0][0] * ph[0] + j_inv[1][0] * ph[1] + j_inv[2][0] * ph[2],
                            j_inv[0][1] * ph[0] + j_inv[1][1] * ph[1] + j_inv[2][1] * ph[2],
                            j_inv[0][2] * ph[0] + j_inv[1][2] * ph[1] + j_inv[2][2] * ph[2],
                        ];
                        let dn = dot3(pp, nrm);
                        phi_t[i] = [
                            pp[0] - dn * nrm[0],
                            pp[1] - dn * nrm[1],
                            pp[2] - dn * nrm[2],
                        ];
                    }

                    let w_area = DUNAVANT_12_WTS[q] * ds_half;
                    let wq = w_area * weight_scalar * tw;
                    if let Some(pu) = pol_u {
                        let dp = dot3(pu, nrm);
                        let mut pt = [pu[0] - dp * nrm[0], pu[1] - dp * nrm[1], pu[2] - dp * nrm[2]];
                        let ptn = dot3(pt, pt).sqrt();
                        if ptn > 1e-12 {
                            pt = [pt[0] / ptn, pt[1] / ptn, pt[2] / ptn];
                        }
                        let mut pp_s = [0.0f64; 8];
                        for i in 0..8 {
                            pp_s[i] = dot3(phi_t[i], pt);
                        }
                        for i in 0..8 {
                            if b_scale > 0.0 {
                                b8[i] += w_area * b_scale * pp_s[i];
                            }
                            for j in i..8 {
                                let v = wq * pp_s[i] * pp_s[j];
                                m8[i][j] += v;
                                if i != j {
                                    m8[j][i] += v;
                                }
                            }
                        }
                    } else {
                        if b_scale > 0.0 {
                            let ref_d = if nrm[1].abs() < 0.9 {
                                [0.0, 1.0, 0.0]
                            } else {
                                [1.0, 0.0, 0.0]
                            };
                            let dp = dot3(ref_d, nrm);
                            let mut pt = [
                                ref_d[0] - dp * nrm[0],
                                ref_d[1] - dp * nrm[1],
                                ref_d[2] - dp * nrm[2],
                            ];
                            let ptn = dot3(pt, pt).sqrt().max(1e-30);
                            pt = [pt[0] / ptn, pt[1] / ptn, pt[2] / ptn];
                            for i in 0..8 {
                                b8[i] += w_area * b_scale * dot3(phi_t[i], pt);
                            }
                        }
                        for i in 0..8 {
                            for j in i..8 {
                                let v = wq * dot3(phi_t[i], phi_t[j]);
                                m8[i][j] += v;
                                if i != j {
                                    m8[j][i] += v;
                                }
                            }
                        }
                    }
                }
                Some((fdofs, m8, if emit_lumped_rhs { Some(b8) } else { None }))
            })
            .collect();

        // Deterministic COO -> CSR merge
        let mut triplets: Vec<(i64, i64, f64)> = Vec::with_capacity(locals.len() * 64);
        let mut b_re = if emit_lumped_rhs {
            vec![0.0f64; n_dofs]
        } else {
            Vec::new()
        };
        for (fdofs, m8, b_opt) in locals {
            for i in 0..8 {
                let ri = fdofs[i];
                for j in 0..8 {
                    let v = m8[i][j];
                    if v != 0.0 {
                        triplets.push((ri, fdofs[j], v));
                    }
                }
            }
            if let Some(b8) = b_opt {
                for i in 0..8 {
                    b_re[fdofs[i] as usize] += b8[i];
                }
            }
        }
        triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut indptr = vec![0i64; n_dofs + 1];
        let mut indices = Vec::with_capacity(triplets.len());
        let mut val_re = Vec::with_capacity(triplets.len());
        let mut cur_r = -1i64;
        let mut cur_c = -1i64;
        for (r, c, v) in triplets {
            if r == cur_r && c == cur_c {
                if let Some(lv) = val_re.last_mut() {
                    *lv += v;
                }
            } else {
                cur_r = r;
                cur_c = c;
                indices.push(c);
                val_re.push(v);
                indptr[(r + 1) as usize] += 1;
            }
        }
        for i in 0..n_dofs {
            indptr[i + 1] += indptr[i];
        }
        let val_im = vec![0.0f64; val_re.len()];
        (indptr, indices, val_re, val_im, b_re, total_area)
    });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;
    out.set_item("total_curved_area", total_curved_area)?;
    if emit_lumped_rhs {
        out.set_item("b_re", PyArray1::from_vec(py, b_re))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_keast24_weights_and_curved_volume_exactness() {
        let kref = keast24_ref();
        // Normalized Keast weights sum to 1.0 (integrated over unit tet of volume 1/6)
        let wsum: f64 = kref.wts.iter().sum();
        assert!((wsum - 1.0).abs() <= 1e-14, "Keast 24 weight sum {wsum}");
        // Verify exact Jacobian on reference unit tet with exact midpoints
        let mut coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
        ];
        for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
            for c in 0..3 {
                coords[4 + loc][c] = 0.5 * (coords[a][c] + coords[b][c]);
            }
        }
        for dn_q in &kref.dn {
            let mut jmat = [[0.0f64; 3]; 3];
            for k in 0..10 {
                for i in 0..3 {
                    for j in 0..3 {
                        jmat[i][j] += coords[k][i] * dn_q[k][j];
                    }
                }
            }
            let (det, _) = det_and_inv_3x3(jmat);
            assert!((det - 1.0).abs() <= 1e-14);
        }
    }
}
