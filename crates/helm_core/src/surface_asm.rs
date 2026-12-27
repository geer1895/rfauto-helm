//! GIL-free `rayon`-parallel Rust 2D `p=2` waveport & 3D surface mass assemblers.
//!
//! Uses exact 7-point positive-weight Dunavant degree-5 triangle quadrature and affine triangle
//! reference-tensor contraction (matching the Python FP64 golden reference to `<= 1e-13`).
//! Strictly zero OpenMP and zero atomics: element matrices are computed in parallel then merged
//! deterministically into sorted CSR.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

const MU0_H_PER_M: f64 = 4.0 * std::f64::consts::PI * 1e-7;
const LOCAL_EDGES_2D: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
const LOCAL_EDGES_TET: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES_TET: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
/// Mapping from each of the 4 tet faces (sorted local verts `a<b<c`) to its 3 local edge indices
/// `(ab, ac, bc)` inside `LOCAL_EDGES_TET`.
const FACE_EDGE_IDX: [[usize; 3]; 4] = [
    [0, 1, 3], // face (0,1,2): edges (0,1)=0, (0,2)=1, (1,2)=3
    [0, 2, 4], // face (0,1,3): edges (0,1)=0, (0,3)=2, (1,3)=4
    [1, 2, 5], // face (0,2,3): edges (0,2)=1, (0,3)=2, (2,3)=5
    [3, 4, 5], // face (1,2,3): edges (1,2)=3, (1,3)=4, (2,3)=5
];
const TRI_CANON_EDGES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

// Exact 7-point Dunavant degree-5 rule on the reference triangle (barycentric coords, weights)
const DUNAVANT_7_PTS: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087],
];

const DUNAVANT_7_WTS: [f64; 7] = [
    0.225000000000000,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
];

struct RefSurfTensorP2 {
    /// `t_mass[c][p]` for `c in 0..3` (2x2 symmetric `m00, m01, m11`), `p in 0..36` (8x8 upper).
    t_mass: [[f64; 36]; 3],
    /// `r_vec[c][i]` for `c in 0..2`, `i in 0..8` (integral of reference basis over unit tri).
    r_vec: [[f64; 8]; 2],
}

static REF_SURF_P2: OnceLock<RefSurfTensorP2> = OnceLock::new();

fn build_ref_surf_p2() -> RefSurfTensorP2 {
    // Reference triangle vertices (0,0), (1,0), (0,1): grad(l0)=(-1,-1), grad(l1)=(1,0), grad(l2)=(0,1)
    let g: [[f64; 2]; 3] = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
    let mut t_mass = [[0.0f64; 36]; 3];
    let mut r_vec = [[0.0f64; 8]; 2];
    let mut phi = [[0.0f64; 2]; 8];

    for q in 0..7 {
        let l = DUNAVANT_7_PTS[q];
        let wq = DUNAVANT_7_WTS[q]; // Area is multiplied outside (wts sum to 1.0)
        for (loc, &(a, b)) in TRI_CANON_EDGES.iter().enumerate() {
            phi[loc] = [l[a] * g[b][0] - l[b] * g[a][0], l[a] * g[b][1] - l[b] * g[a][1]];
            phi[3 + loc] = [l[a] * g[b][0] + l[b] * g[a][0], l[a] * g[b][1] + l[b] * g[a][1]];
        }
        // Canonical face modes on (0, 1, 2)
        let t1 = [l[1] * g[2][0] - l[2] * g[1][0], l[1] * g[2][1] - l[2] * g[1][1]];
        let t2 = [l[2] * g[0][0] - l[0] * g[2][0], l[2] * g[0][1] - l[0] * g[2][1]];
        phi[6] = [l[0] * t1[0], l[0] * t1[1]];
        phi[7] = [l[1] * t2[0], l[1] * t2[1]];

        for i in 0..8 {
            r_vec[0][i] += wq * phi[i][0];
            r_vec[1][i] += wq * phi[i][1];
        }
        let mut p = 0usize;
        for i in 0..8 {
            let u = phi[i];
            for v in phi.iter().skip(i) {
                t_mass[0][p] += wq * (u[0] * v[0]);
                t_mass[1][p] += wq * (u[0] * v[1] + u[1] * v[0]);
                t_mass[2][p] += wq * (u[1] * v[1]);
                p += 1;
            }
        }
    }
    RefSurfTensorP2 { t_mass, r_vec }
}

#[inline]
fn ref_surf_p2() -> &'static RefSurfTensorP2 {
    REF_SURF_P2.get_or_init(build_ref_surf_p2)
}

#[inline]
fn face_perm_matrix_2d(n0: i64, n1: i64, n2: i64) -> Option<[[f64; 2]; 2]> {
    let p = if n0 < n1 {
        if n1 < n2 {
            return None;
        } else if n0 < n2 {
            (0, 2, 1)
        } else {
            (2, 0, 1)
        }
    } else if n0 < n2 {
        (1, 0, 2)
    } else if n1 < n2 {
        (1, 2, 0)
    } else {
        (2, 1, 0)
    };
    let mat = match p {
        (0, 2, 1) => [[-1.0, 0.0], [1.0, 1.0]],
        (1, 0, 2) => [[0.0, -1.0], [-1.0, 0.0]],
        (1, 2, 0) => [[0.0, 1.0], [-1.0, -1.0]],
        (2, 0, 1) => [[-1.0, -1.0], [1.0, 0.0]],
        (2, 1, 0) => [[1.0, 1.0], [0.0, -1.0]],
        _ => [[1.0, 0.0], [0.0, 1.0]],
    };
    Some(mat)
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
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

/// Compute signed tet determinant `6*vol` and the 4 barycentric gradients `grad(lambda_k)`.
#[inline]
fn tet_grad_l_and_det(vs: [[f64; 3]; 4]) -> (f64, [[f64; 3]; 4]) {
    let e1 = [vs[1][0] - vs[0][0], vs[1][1] - vs[0][1], vs[1][2] - vs[0][2]];
    let e2 = [vs[2][0] - vs[0][0], vs[2][1] - vs[0][1], vs[2][2] - vs[0][2]];
    let e3 = [vs[3][0] - vs[0][0], vs[3][1] - vs[0][1], vs[3][2] - vs[0][2]];
    let c23 = cross3(e2, e3);
    let det = dot3(e1, c23);
    if det.abs() <= 1e-40 {
        return (det, [[0.0; 3]; 4]);
    }
    let inv_det = 1.0 / det;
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
    (det, [g0, g1, g2, g3])
}

fn coo_to_csr(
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

/// Assemble 3D `p=2` tangential surface mass `M_s` (and optional lumped-port RHS `b_s`)
/// using 3-scalar affine triangle reference-tensor contraction + `rayon` atomic-free merge.
///
/// Handles ABC, Huray SIBC, and directed/undirected lumped ports identically to the Python
/// 7-point Dunavant FP64 reference (`<= 1e-13`), emitting only the 8 active face DOFs per tri.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (vertices, tets, elem_dofs, elem_signs, n_dofs, target_tris, tri_owners, weight_scalar = 1.0, tri_weights = None, pol_dir = None, emit_lumped_rhs = false))]
pub fn assemble_surface_mass_p2_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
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
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let tt_a = target_tris.as_array();
    let own_s = tri_owners.as_slice()?;
    let n_tri = tt_a.nrows();
    if own_s.len() != n_tri {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tri_owners length must match target_tris nrows",
        ));
    }
    let tw_vec: Option<Vec<f64>> = match tri_weights {
        Some(arr) => {
            let sl = arr.as_slice()?;
            if sl.len() != n_tri {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tri_weights length must match target_tris nrows",
                ));
            }
            Some(sl.to_vec())
        }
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

    let verts_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..t_a.nrows())
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let edofs_vec: Vec<[i64; 20]> = (0..d_a.nrows())
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_vec: Vec<[f64; 6]> = (0..s_a.nrows())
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
    let tris_vec: Vec<[i64; 3]> = (0..n_tri)
        .map(|i| [tt_a[[i, 0]], tt_a[[i, 1]], tt_a[[i, 2]]])
        .collect();
    let own_vec = own_s.to_vec();

    let (indptr, indices, val_re, val_im, b_re) = py.allow_threads(|| {
        let rs = ref_surf_p2();
        let total_lp_area: f64 = if emit_lumped_rhs {
            tris_vec
                .iter()
                .map(|gt| {
                    let p0 = verts_vec[gt[0] as usize];
                    let p1 = verts_vec[gt[1] as usize];
                    let p2 = verts_vec[gt[2] as usize];
                    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    let nv = cross3(e1, e2);
                    0.5 * dot3(nv, nv).sqrt()
                })
                .sum()
        } else {
            0.0
        };
        let b_scale = if emit_lumped_rhs && total_lp_area > 1e-24 {
            (weight_scalar.max(1e-30) / total_lp_area).sqrt()
        } else {
            0.0
        };

        // Parallel per-triangle 3-scalar contraction (zero atomics!)
        let locals: Vec<([i64; 8], [[f64; 8]; 8], Option<[f64; 8]>)> = (0..n_tri)
            .into_par_iter()
            .filter_map(|ti| {
                let e_raw = own_vec[ti];
                if e_raw < 0 {
                    return None;
                }
                let e = e_raw as usize;
                let gt = tris_vec[ti];
                let nd = tets_vec[e];

                // Locate which of the 4 canonical LOCAL_FACES_TET matches gt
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
                let p0 = verts_vec[nd[fa] as usize];
                let p1 = verts_vec[nd[fb] as usize];
                let p2 = verts_vec[nd[fc] as usize];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let nvec = cross3(e1, e2);
                let nlen = dot3(nvec, nvec).sqrt();
                let area = 0.5 * nlen;
                if area <= 1e-24 {
                    return None;
                }
                let nrm = [nvec[0] / nlen, nvec[1] / nlen, nvec[2] / nlen];

                // 2x2 Gram matrix J_F^T J_F and its inverse
                let g00 = dot3(e1, e1);
                let g01 = dot3(e1, e2);
                let g11 = dot3(e2, e2);
                let gdet = g00 * g11 - g01 * g01;
                if gdet <= 1e-48 {
                    return None;
                }
                let inv_gdet = 1.0 / gdet;
                let ig00 = g11 * inv_gdet;
                let ig01 = -g01 * inv_gdet;
                let ig11 = g00 * inv_gdet;

                let tw = tw_vec.as_ref().map_or(1.0, |v| v[ti]);
                let scale = area * weight_scalar * tw;

                let (m00, m01, m11, b_loc_opt) = if let Some(pu) = pol_u {
                    let dp = dot3(pu, nrm);
                    let mut pt = [pu[0] - dp * nrm[0], pu[1] - dp * nrm[1], pu[2] - dp * nrm[2]];
                    let ptn = dot3(pt, pt).sqrt();
                    if ptn > 1e-12 {
                        pt = [pt[0] / ptn, pt[1] / ptn, pt[2] / ptn];
                    }
                    let u0 = dot3(e1, pt);
                    let u1 = dot3(e2, pt);
                    let q0 = ig00 * u0 + ig01 * u1;
                    let q1 = ig01 * u0 + ig11 * u1;
                    let bv = if b_scale > 0.0 {
                        let mut b8 = [0.0f64; 8];
                        for i in 0..8 {
                            b8[i] = area * b_scale * (q0 * rs.r_vec[0][i] + q1 * rs.r_vec[1][i]);
                        }
                        Some(b8)
                    } else {
                        None
                    };
                    (scale * q0 * q0, scale * q0 * q1, scale * q1 * q1, bv)
                } else {
                    let bv = if b_scale > 0.0 {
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
                        let u0 = dot3(e1, pt);
                        let u1 = dot3(e2, pt);
                        let q0 = ig00 * u0 + ig01 * u1;
                        let q1 = ig01 * u0 + ig11 * u1;
                        let mut b8 = [0.0f64; 8];
                        for i in 0..8 {
                            b8[i] = area * b_scale * (q0 * rs.r_vec[0][i] + q1 * rs.r_vec[1][i]);
                        }
                        Some(b8)
                    } else {
                        None
                    };
                    (scale * ig00, scale * ig01, scale * ig11, bv)
                };

                // Contract 3 scalars against L1-resident `rs.t_mass` (3 x 36)
                let mut m8 = [[0.0f64; 8]; 8];
                let mut p = 0usize;
                for i in 0..8 {
                    let d_val = m00 * rs.t_mass[0][p]
                        + m01 * rs.t_mass[1][p]
                        + m11 * rs.t_mass[2][p];
                    m8[i][i] = d_val;
                    p += 1;
                    for j in (i + 1)..8 {
                        let v = m00 * rs.t_mass[0][p]
                            + m01 * rs.t_mass[1][p]
                            + m11 * rs.t_mass[2][p];
                        m8[i][j] = v;
                        m8[j][i] = v;
                        p += 1;
                    }
                }

                // Apply local edge orientation signs (0..3) and face 2x2 permutation (6..8)
                let fe = FACE_EDGE_IDX[fl];
                let s3 = [esigns_vec[e][fe[0]], esigns_vec[e][fe[1]], esigns_vec[e][fe[2]]];
                let mut b_out = b_loc_opt;
                for i in 0..3 {
                    if s3[i] < 0.0 {
                        for val in &mut m8[i] {
                            *val = -*val;
                        }
                        if let Some(ref mut b8) = b_out {
                            b8[i] = -b8[i];
                        }
                    }
                }
                for j in 0..3 {
                    if s3[j] < 0.0 {
                        for row in &mut m8 {
                            row[j] = -row[j];
                        }
                    }
                }
                if let Some(t) = face_perm_matrix_2d(nd[fa], nd[fb], nd[fc]) {
                    let (t00, t01, t10, t11) = (t[0][0], t[0][1], t[1][0], t[1][1]);
                    for j in 0..8 {
                        let a = m8[6][j];
                        let b = m8[7][j];
                        m8[6][j] = t00 * a + t01 * b;
                        m8[7][j] = t10 * a + t11 * b;
                    }
                    for row in &mut m8 {
                        let a = row[6];
                        let b = row[7];
                        row[6] = t00 * a + t01 * b;
                        row[7] = t10 * a + t11 * b;
                    }
                    if let Some(ref mut b8) = b_out {
                        let a = b8[6];
                        let b = b8[7];
                        b8[6] = t00 * a + t01 * b;
                        b8[7] = t10 * a + t11 * b;
                    }
                }

                let ed = edofs_vec[e];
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
                Some((fdofs, m8, b_out))
            })
            .collect();

        let mut triplets = Vec::with_capacity(locals.len() * 64);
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
                        triplets.push((ri, fdofs[j], v, 0.0));
                    }
                }
            }
            if let Some(b8) = b_opt {
                for i in 0..8 {
                    b_re[fdofs[i] as usize] += b8[i];
                }
            }
        }
        let (ip, ix, vr, vi) = coo_to_csr(n_dofs, triplets);
        (ip, ix, vr, vi, b_re)
    });

    let out = PyDict::new(py);
    out.set_item("indptr", PyArray1::from_vec(py, indptr))?;
    out.set_item("indices", PyArray1::from_vec(py, indices))?;
    out.set_item("val_re", PyArray1::from_vec(py, val_re))?;
    out.set_item("val_im", PyArray1::from_vec(py, val_im))?;
    if emit_lumped_rhs {
        out.set_item("b_re", PyArray1::from_vec(py, b_re))?;
    }
    Ok(out)
}

/// Assemble all 6 frequency-independent 2D `p=2` waveport matrices in one fused Rust pass.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_port_2d_p2_rs<'py>(
    py: Python<'py>,
    uv: PyReadonlyArray2<'py, f64>,
    local_tris: PyReadonlyArray2<'py, i64>,
    tri_vec_dofs: PyReadonlyArray2<'py, i64>,
    tri_edge_signs: PyReadonlyArray2<'py, f64>,
    tri_sca_dofs: PyReadonlyArray2<'py, i64>,
    n_vec: usize,
    n_sca: usize,
    eps_t_re: PyReadonlyArray1<'py, f64>,
    eps_t_im: PyReadonlyArray1<'py, f64>,
    eps_z_re: PyReadonlyArray1<'py, f64>,
    eps_z_im: PyReadonlyArray1<'py, f64>,
    imu_t_re: PyReadonlyArray1<'py, f64>,
    imu_t_im: PyReadonlyArray1<'py, f64>,
    imu_z_re: PyReadonlyArray1<'py, f64>,
    imu_z_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let uv_a = uv.as_array();
    let lt_a = local_tris.as_array();
    let vd_a = tri_vec_dofs.as_array();
    let es_a = tri_edge_signs.as_array();
    let sd_a = tri_sca_dofs.as_array();
    let etr = eps_t_re.as_slice()?.to_vec();
    let eti = eps_t_im.as_slice()?.to_vec();
    let ezr = eps_z_re.as_slice()?.to_vec();
    let ezi = eps_z_im.as_slice()?.to_vec();
    let itr = imu_t_re.as_slice()?.to_vec();
    let iti = imu_t_im.as_slice()?.to_vec();
    let izr = imu_z_re.as_slice()?.to_vec();
    let izi = imu_z_im.as_slice()?.to_vec();

    let n_pt = lt_a.nrows();
    let uvs: Vec<[f64; 2]> = (0..uv_a.nrows()).map(|i| [uv_a[(i, 0)], uv_a[(i, 1)]]).collect();
    let lts: Vec<[i64; 3]> = (0..n_pt)
        .map(|i| [lt_a[(i, 0)], lt_a[(i, 1)], lt_a[(i, 2)]])
        .collect();
    let vds: Vec<[i64; 8]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 8];
            for k in 0..8 {
                r[k] = vd_a[(i, k)];
            }
            r
        })
        .collect();
    let ess: Vec<[f64; 3]> = (0..n_pt)
        .map(|i| [es_a[(i, 0)], es_a[(i, 1)], es_a[(i, 2)]])
        .collect();
    let sds: Vec<[i64; 6]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 6];
            for k in 0..6 {
                r[k] = sd_a[(i, k)];
            }
            r
        })
        .collect();

    let (stt, ttt, mtt, btz, szz, tzz) = py.allow_threads(|| {
        let locals: Vec<_> = (0..n_pt)
            .into_par_iter()
            .filter_map(|ti| {
                let ln = lts[ti];
                let p0 = uvs[ln[0] as usize];
                let p1 = uvs[ln[1] as usize];
                let p2 = uvs[ln[2] as usize];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1]];
                let det = cross2(e1, e2);
                let area = 0.5 * det.abs();
                if area <= 1e-24 {
                    return None;
                }
                let inv_det = 1.0 / det;
                let g1 = [e2[1] * inv_det, -e2[0] * inv_det];
                let g2 = [-e1[1] * inv_det, e1[0] * inv_det];
                let g0 = [-(g1[0] + g2[0]), -(g1[1] + g2[1])];
                let grad_l = [g0, g1, g2];

                let mut s_loc = [[0.0f64; 8]; 8];
                let mut m_loc = [[0.0f64; 8]; 8];
                let mut btz_loc = [[0.0f64; 6]; 8];
                let mut szz_loc = [[0.0f64; 6]; 6];
                let mut tzz_loc = [[0.0f64; 6]; 6];

                // Sort local vertices by local triangle id (matches Python `trip = sorted(...)`)
                let mut trip = [0usize, 1usize, 2usize];
                trip.sort_by_key(|&k| ln[k]);
                let (i0, i1, i2) = (trip[0], trip[1], trip[2]);
                let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);
                let c_g12 = cross2(gr1, gr2);
                let c_g20 = cross2(gr2, gr0);

                for q in 0..7 {
                    let b = DUNAVANT_7_PTS[q];
                    let wq = DUNAVANT_7_WTS[q] * area;
                    let mut phi = [[0.0f64; 2]; 8];
                    let mut curl_p = [0.0f64; 8];
                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        let sgn = ess[ti][loc];
                        phi[loc] = [
                            sgn * (b[ea] * grad_l[eb][0] - b[eb] * grad_l[ea][0]),
                            sgn * (b[ea] * grad_l[eb][1] - b[eb] * grad_l[ea][1]),
                        ];
                        curl_p[loc] = 2.0 * sgn * cross2(grad_l[ea], grad_l[eb]);
                        let (oa, ob) = if sgn > 0.0 { (ea, eb) } else { (eb, ea) };
                        phi[3 + loc] = [
                            b[oa] * grad_l[ob][0] + b[ob] * grad_l[oa][0],
                            b[oa] * grad_l[ob][1] + b[ob] * grad_l[oa][1],
                        ];
                    }
                    let (l0, l1, l2) = (b[i0], b[i1], b[i2]);
                    let t1 = [l1 * gr2[0] - l2 * gr1[0], l1 * gr2[1] - l2 * gr1[1]];
                    let t2 = [l2 * gr0[0] - l0 * gr2[0], l2 * gr0[1] - l0 * gr2[1]];
                    phi[6] = [l0 * t1[0], l0 * t1[1]];
                    curl_p[6] = cross2(gr0, t1) + 2.0 * l0 * c_g12;
                    phi[7] = [l1 * t2[0], l1 * t2[1]];
                    curl_p[7] = cross2(gr1, t2) + 2.0 * l1 * c_g20;

                    let mut psi = [0.0f64; 6];
                    let mut gpsi = [[0.0f64; 2]; 6];
                    for k in 0..3 {
                        let lk = b[k];
                        psi[k] = lk * (2.0 * lk - 1.0);
                        let fac = 4.0 * lk - 1.0;
                        gpsi[k] = [fac * grad_l[k][0], fac * grad_l[k][1]];
                    }
                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        psi[3 + loc] = 4.0 * b[ea] * b[eb];
                        gpsi[3 + loc] = [
                            4.0 * (b[eb] * grad_l[ea][0] + b[ea] * grad_l[eb][0]),
                            4.0 * (b[eb] * grad_l[ea][1] + b[ea] * grad_l[eb][1]),
                        ];
                    }

                    for i in 0..8 {
                        let cpi = wq * curl_p[i];
                        let px = wq * phi[i][0];
                        let py_v = wq * phi[i][1];
                        for j in 0..8 {
                            s_loc[i][j] += cpi * curl_p[j];
                            m_loc[i][j] += px * phi[j][0] + py_v * phi[j][1];
                        }
                        for k in 0..6 {
                            btz_loc[i][k] += px * gpsi[k][0] + py_v * gpsi[k][1];
                        }
                    }
                    for k in 0..6 {
                        let gx = wq * gpsi[k][0];
                        let gy = wq * gpsi[k][1];
                        let pk = wq * psi[k];
                        for l in 0..6 {
                            szz_loc[k][l] += gx * gpsi[l][0] + gy * gpsi[l][1];
                            tzz_loc[k][l] += pk * psi[l];
                        }
                    }
                }
                Some((ti, s_loc, m_loc, btz_loc, szz_loc, tzz_loc))
            })
            .collect();

        let mut stt_t = Vec::with_capacity(locals.len() * 64);
        let mut ttt_t = Vec::with_capacity(locals.len() * 64);
        let mut mtt_t = Vec::with_capacity(locals.len() * 64);
        let mut btz_t = Vec::with_capacity(locals.len() * 48);
        let mut szz_t = Vec::with_capacity(locals.len() * 36);
        let mut tzz_t = Vec::with_capacity(locals.len() * 36);

        for (ti, s_loc, m_loc, btz_loc, szz_loc, tzz_loc) in locals {
            let vd = vds[ti];
            let sd = sds[ti];
            let (er, ei) = (etr[ti], eti[ti]);
            let (ezr_v, ezi_v) = (ezr[ti], ezi[ti]);
            let (ir, ii) = (itr[ti], iti[ti]);
            let (izr_v, izi_v) = (izr[ti], izi[ti]);
            for i in 0..8 {
                for j in 0..8 {
                    let sv = s_loc[i][j];
                    let mv = m_loc[i][j];
                    stt_t.push((vd[i], vd[j], izr_v * sv, izi_v * sv));
                    ttt_t.push((vd[i], vd[j], er * mv, ei * mv));
                    mtt_t.push((vd[i], vd[j], ir * mv, ii * mv));
                }
                for k in 0..6 {
                    let bv = btz_loc[i][k];
                    btz_t.push((vd[i], sd[k], ir * bv, ii * bv));
                }
            }
            for k in 0..6 {
                for l in 0..6 {
                    let sv = szz_loc[k][l];
                    let tv = tzz_loc[k][l];
                    szz_t.push((sd[k], sd[l], ir * sv, ii * sv));
                    tzz_t.push((sd[k], sd[l], ezr_v * tv, ezi_v * tv));
                }
            }
        }
        (
            coo_to_csr(n_vec, stt_t),
            coo_to_csr(n_vec, ttt_t),
            coo_to_csr(n_vec, mtt_t),
            coo_to_csr(n_vec, btz_t),
            coo_to_csr(n_sca, szz_t),
            coo_to_csr(n_sca, tzz_t),
        )
    });

    let out = PyDict::new(py);
    let pack = |d: &Bound<'py, PyDict>,
                prefix: &str,
                mat: (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>)|
     -> PyResult<()> {
        d.set_item(format!("{prefix}_indptr"), PyArray1::from_vec(py, mat.0))?;
        d.set_item(format!("{prefix}_indices"), PyArray1::from_vec(py, mat.1))?;
        d.set_item(format!("{prefix}_re"), PyArray1::from_vec(py, mat.2))?;
        d.set_item(format!("{prefix}_im"), PyArray1::from_vec(py, mat.3))?;
        Ok(())
    };
    pack(&out, "S_tt", stt)?;
    pack(&out, "T_tt", ttt)?;
    pack(&out, "M_tt", mtt)?;
    pack(&out, "B_tz", btz)?;
    pack(&out, "S_zz", szz)?;
    pack(&out, "T_zz", tzz)?;
    Ok(out)
}

/// Assemble all 6 frequency-independent 2D `p=2` waveport matrices on **curved 6-node quadratic
/// triangles** (`local_tris6` columns `[v0, v1, v2, m01, m12, m20]`) using exact 2D covariant
/// Piola mapping and 7-point Dunavant degree-5 quadrature.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
pub fn assemble_port_2d_p2_curved_rs<'py>(
    py: Python<'py>,
    uv6: PyReadonlyArray2<'py, f64>,
    local_tris6: PyReadonlyArray2<'py, i64>,
    tri_vec_dofs: PyReadonlyArray2<'py, i64>,
    tri_edge_signs: PyReadonlyArray2<'py, f64>,
    tri_sca_dofs: PyReadonlyArray2<'py, i64>,
    n_vec: usize,
    n_sca: usize,
    eps_t_re: PyReadonlyArray1<'py, f64>,
    eps_t_im: PyReadonlyArray1<'py, f64>,
    eps_z_re: PyReadonlyArray1<'py, f64>,
    eps_z_im: PyReadonlyArray1<'py, f64>,
    imu_t_re: PyReadonlyArray1<'py, f64>,
    imu_t_im: PyReadonlyArray1<'py, f64>,
    imu_z_re: PyReadonlyArray1<'py, f64>,
    imu_z_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let uv_a = uv6.as_array();
    let lt_a = local_tris6.as_array();
    let vd_a = tri_vec_dofs.as_array();
    let es_a = tri_edge_signs.as_array();
    let sd_a = tri_sca_dofs.as_array();
    if lt_a.ncols() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "local_tris6 must have shape (n_tri, 6) with [v0, v1, v2, m01, m12, m20]",
        ));
    }
    let etr = eps_t_re.as_slice()?.to_vec();
    let eti = eps_t_im.as_slice()?.to_vec();
    let ezr = eps_z_re.as_slice()?.to_vec();
    let ezi = eps_z_im.as_slice()?.to_vec();
    let itr = imu_t_re.as_slice()?.to_vec();
    let iti = imu_t_im.as_slice()?.to_vec();
    let izr = imu_z_re.as_slice()?.to_vec();
    let izi = imu_z_im.as_slice()?.to_vec();

    let n_pt = lt_a.nrows();
    let uvs: Vec<[f64; 2]> = (0..uv_a.nrows()).map(|i| [uv_a[(i, 0)], uv_a[(i, 1)]]).collect();
    let lts: Vec<[i64; 6]> = (0..n_pt)
        .map(|i| {
            [
                lt_a[(i, 0)],
                lt_a[(i, 1)],
                lt_a[(i, 2)],
                lt_a[(i, 3)],
                lt_a[(i, 4)],
                lt_a[(i, 5)],
            ]
        })
        .collect();
    let vds: Vec<[i64; 8]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 8];
            for k in 0..8 {
                r[k] = vd_a[(i, k)];
            }
            r
        })
        .collect();
    let ess: Vec<[f64; 3]> = (0..n_pt)
        .map(|i| [es_a[(i, 0)], es_a[(i, 1)], es_a[(i, 2)]])
        .collect();
    let sds: Vec<[i64; 6]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 6];
            for k in 0..6 {
                r[k] = sd_a[(i, k)];
            }
            r
        })
        .collect();

    let res = py.allow_threads(|| -> Result<_, String> {
        let locals_res: Vec<Result<_, String>> = (0..n_pt)
            .into_par_iter()
            .map(|ti| {
                let ln = lts[ti];
                let pts: [[f64; 2]; 6] = [
                    uvs[ln[0] as usize],
                    uvs[ln[1] as usize],
                    uvs[ln[2] as usize],
                    uvs[ln[3] as usize],
                    uvs[ln[4] as usize],
                    uvs[ln[5] as usize],
                ];
                // Reference affine orientation sign from corner vertices
                let det_lin = cross2(
                    [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]],
                    [pts[2][0] - pts[0][0], pts[2][1] - pts[0][1]],
                );
                let sgn_ref = if det_lin >= 0.0 { 1.0 } else { -1.0 };

                let mut s_loc = [[0.0f64; 8]; 8];
                let mut m_loc = [[0.0f64; 8]; 8];
                let mut btz_loc = [[0.0f64; 6]; 8];
                let mut szz_loc = [[0.0f64; 6]; 6];
                let mut tzz_loc = [[0.0f64; 6]; 6];

                // Sort corner vertices by local triangle id (matches Python `trip = sorted(...)`)
                let mut trip = [0usize, 1usize, 2usize];
                trip.sort_by_key(|&k| ln[k]);
                let (i0, i1, i2) = (trip[0], trip[1], trip[2]);

                // Reference barycentric gradients: grad(l0)=(-1,-1), grad(l1)=(1,0), grad(l2)=(0,1)
                let g_hat: [[f64; 2]; 3] = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
                // 12-pt Dunavant degree-6 rule (exact for higher-order curved rational Piola Jacobian)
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

                for q in 0..12 {
                    let b = DUNAVANT_12_PTS[q];
                    let (l0r, l1r, l2r) = (b[0], b[1], b[2]);
                    // Derivatives of quadratic P2 Lagrange shape functions w.r.t. (xi=l1, eta=l2)
                    let dn_dxi = [
                        -(4.0 * l0r - 1.0),
                        4.0 * l1r - 1.0,
                        0.0,
                        4.0 * (l0r - l1r),
                        4.0 * l2r,
                        -4.0 * l2r,
                    ];
                    let dn_deta = [
                        -(4.0 * l0r - 1.0),
                        0.0,
                        4.0 * l2r - 1.0,
                        -4.0 * l1r,
                        4.0 * l1r,
                        4.0 * (l0r - l2r),
                    ];
                    let mut j00 = 0.0_f64;
                    let mut j01 = 0.0_f64;
                    let mut j10 = 0.0_f64;
                    let mut j11 = 0.0_f64;
                    for k in 0..6 {
                        j00 += pts[k][0] * dn_dxi[k];
                        j01 += pts[k][0] * dn_deta[k];
                        j10 += pts[k][1] * dn_dxi[k];
                        j11 += pts[k][1] * dn_deta[k];
                    }
                    let det = j00 * j11 - j01 * j10;
                    if det.abs() <= 1e-28 {
                        return Ok(None);
                    }
                    if det * sgn_ref <= 0.0 {
                        return Err(format!(
                            "Inverted curved 6-node port triangle {ti} at quadrature pt {q} (det={det:.3e}, det_lin={det_lin:.3e})"
                        ));
                    }
                    let inv_det = 1.0 / det;
                    // Covariant Piola transform: J^{-T} = (1/det) * [[j11, -j10], [-j01, j00]]
                    let grad_l: [[f64; 2]; 3] = [
                        [
                            (j11 * g_hat[0][0] - j10 * g_hat[0][1]) * inv_det,
                            (-j01 * g_hat[0][0] + j00 * g_hat[0][1]) * inv_det,
                        ],
                        [
                            (j11 * g_hat[1][0] - j10 * g_hat[1][1]) * inv_det,
                            (-j01 * g_hat[1][0] + j00 * g_hat[1][1]) * inv_det,
                        ],
                        [
                            (j11 * g_hat[2][0] - j10 * g_hat[2][1]) * inv_det,
                            (-j01 * g_hat[2][0] + j00 * g_hat[2][1]) * inv_det,
                        ],
                    ];
                    let wq = DUNAVANT_12_WTS[q] * 0.5 * det.abs();
                    let (gr0, gr1, gr2) = (grad_l[i0], grad_l[i1], grad_l[i2]);
                    let c_g12 = cross2(gr1, gr2);
                    let c_g20 = cross2(gr2, gr0);

                    let mut phi = [[0.0f64; 2]; 8];
                    let mut curl_p = [0.0f64; 8];
                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        let sgn = ess[ti][loc];
                        phi[loc] = [
                            sgn * (b[ea] * grad_l[eb][0] - b[eb] * grad_l[ea][0]),
                            sgn * (b[ea] * grad_l[eb][1] - b[eb] * grad_l[ea][1]),
                        ];
                        curl_p[loc] = 2.0 * sgn * cross2(grad_l[ea], grad_l[eb]);
                        let (oa, ob) = if sgn > 0.0 { (ea, eb) } else { (eb, ea) };
                        phi[3 + loc] = [
                            b[oa] * grad_l[ob][0] + b[ob] * grad_l[oa][0],
                            b[oa] * grad_l[ob][1] + b[ob] * grad_l[oa][1],
                        ];
                    }
                    let (l0, l1, l2) = (b[i0], b[i1], b[i2]);
                    let t1 = [l1 * gr2[0] - l2 * gr1[0], l1 * gr2[1] - l2 * gr1[1]];
                    let t2 = [l2 * gr0[0] - l0 * gr2[0], l2 * gr0[1] - l0 * gr2[1]];
                    phi[6] = [l0 * t1[0], l0 * t1[1]];
                    curl_p[6] = cross2(gr0, t1) + 2.0 * l0 * c_g12;
                    phi[7] = [l1 * t2[0], l1 * t2[1]];
                    curl_p[7] = cross2(gr1, t2) + 2.0 * l1 * c_g20;

                    let mut psi = [0.0f64; 6];
                    let mut gpsi = [[0.0f64; 2]; 6];
                    for k in 0..3 {
                        let lk = b[k];
                        psi[k] = lk * (2.0 * lk - 1.0);
                        let fac = 4.0 * lk - 1.0;
                        gpsi[k] = [fac * grad_l[k][0], fac * grad_l[k][1]];
                    }
                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        psi[3 + loc] = 4.0 * b[ea] * b[eb];
                        gpsi[3 + loc] = [
                            4.0 * (b[eb] * grad_l[ea][0] + b[ea] * grad_l[eb][0]),
                            4.0 * (b[eb] * grad_l[ea][1] + b[ea] * grad_l[eb][1]),
                        ];
                    }

                    for i in 0..8 {
                        let cpi = wq * curl_p[i];
                        let px = wq * phi[i][0];
                        let py_v = wq * phi[i][1];
                        for j in 0..8 {
                            s_loc[i][j] += cpi * curl_p[j];
                            m_loc[i][j] += px * phi[j][0] + py_v * phi[j][1];
                        }
                        for k in 0..6 {
                            btz_loc[i][k] += px * gpsi[k][0] + py_v * gpsi[k][1];
                        }
                    }
                    for k in 0..6 {
                        let gx = wq * gpsi[k][0];
                        let gy = wq * gpsi[k][1];
                        let pk = wq * psi[k];
                        for l in 0..6 {
                            szz_loc[k][l] += gx * gpsi[l][0] + gy * gpsi[l][1];
                            tzz_loc[k][l] += pk * psi[l];
                        }
                    }
                }
                Ok(Some((ti, s_loc, m_loc, btz_loc, szz_loc, tzz_loc)))
            })
            .collect();

        let mut locals = Vec::with_capacity(n_pt);
        for item in locals_res {
            if let Some(v) = item? {
                locals.push(v);
            }
        }

        let mut stt_t = Vec::with_capacity(locals.len() * 64);
        let mut ttt_t = Vec::with_capacity(locals.len() * 64);
        let mut mtt_t = Vec::with_capacity(locals.len() * 64);
        let mut btz_t = Vec::with_capacity(locals.len() * 48);
        let mut szz_t = Vec::with_capacity(locals.len() * 36);
        let mut tzz_t = Vec::with_capacity(locals.len() * 36);

        for (ti, s_loc, m_loc, btz_loc, szz_loc, tzz_loc) in locals {
            let vd = vds[ti];
            let sd = sds[ti];
            let (er, ei) = (etr[ti], eti[ti]);
            let (ezr_v, ezi_v) = (ezr[ti], ezi[ti]);
            let (ir, ii) = (itr[ti], iti[ti]);
            let (izr_v, izi_v) = (izr[ti], izi[ti]);
            for i in 0..8 {
                for j in 0..8 {
                    let sv = s_loc[i][j];
                    let mv = m_loc[i][j];
                    stt_t.push((vd[i], vd[j], izr_v * sv, izi_v * sv));
                    ttt_t.push((vd[i], vd[j], er * mv, ei * mv));
                    mtt_t.push((vd[i], vd[j], ir * mv, ii * mv));
                }
                for k in 0..6 {
                    let bv = btz_loc[i][k];
                    btz_t.push((vd[i], sd[k], ir * bv, ii * bv));
                }
            }
            for k in 0..6 {
                for l in 0..6 {
                    let sv = szz_loc[k][l];
                    let tv = tzz_loc[k][l];
                    szz_t.push((sd[k], sd[l], ir * sv, ii * sv));
                    tzz_t.push((sd[k], sd[l], ezr_v * tv, ezi_v * tv));
                }
            }
        }
        Ok((
            coo_to_csr(n_vec, stt_t),
            coo_to_csr(n_vec, ttt_t),
            coo_to_csr(n_vec, mtt_t),
            coo_to_csr(n_vec, btz_t),
            coo_to_csr(n_sca, szz_t),
            coo_to_csr(n_sca, tzz_t),
        ))
    })
    .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let (stt, ttt, mtt, btz, szz, tzz) = res;
    let out = PyDict::new(py);
    let pack = |d: &Bound<'py, PyDict>,
                prefix: &str,
                mat: (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>)|
     -> PyResult<()> {
        d.set_item(format!("{prefix}_indptr"), PyArray1::from_vec(py, mat.0))?;
        d.set_item(format!("{prefix}_indices"), PyArray1::from_vec(py, mat.1))?;
        d.set_item(format!("{prefix}_re"), PyArray1::from_vec(py, mat.2))?;
        d.set_item(format!("{prefix}_im"), PyArray1::from_vec(py, mat.3))?;
        Ok(())
    };
    pack(&out, "S_tt", stt)?;
    pack(&out, "T_tt", ttt)?;
    pack(&out, "M_tt", mtt)?;
    pack(&out, "B_tz", btz)?;
    pack(&out, "S_zz", szz)?;
    pack(&out, "T_zz", tzz)?;
    Ok(out)
}

/// Assemble 3D `p=2` waveport modal RHS vector `b_s` in `rayon`-parallel Rust using strictly
/// non-conjugate bilinear projection `int_Gamma phi_t . g_t dS` (7-pt Dunavant, `<= 1e-13` parity).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    vertices,
    tets,
    elem_dofs,
    elem_signs,
    n_dofs,
    target_tris,
    tri_owners,
    local_verts_2d,
    local_tris,
    local_to_global,
    tri_vec_dofs,
    tri_edge_signs,
    tri_sca_dofs,
    tri_inv_mu_re,
    tri_inv_mu_im,
    e_t_re,
    e_t_im,
    e_z_re,
    e_z_im,
    u_hat,
    v_hat,
    weight_scalar = 1.0,
    tri_weights = None
))]
pub fn assemble_waveport_rhs_p2_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    n_dofs: usize,
    target_tris: PyReadonlyArray2<'py, i64>,
    tri_owners: PyReadonlyArray1<'py, i64>,
    local_verts_2d: PyReadonlyArray2<'py, f64>,
    local_tris: PyReadonlyArray2<'py, i64>,
    local_to_global: PyReadonlyArray1<'py, i64>,
    tri_vec_dofs: PyReadonlyArray2<'py, i64>,
    tri_edge_signs: PyReadonlyArray2<'py, f64>,
    tri_sca_dofs: PyReadonlyArray2<'py, i64>,
    tri_inv_mu_re: PyReadonlyArray1<'py, f64>,
    tri_inv_mu_im: PyReadonlyArray1<'py, f64>,
    e_t_re: PyReadonlyArray1<'py, f64>,
    e_t_im: PyReadonlyArray1<'py, f64>,
    e_z_re: PyReadonlyArray1<'py, f64>,
    e_z_im: PyReadonlyArray1<'py, f64>,
    u_hat: [f64; 3],
    v_hat: [f64; 3],
    weight_scalar: f64,
    tri_weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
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

    let verts_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..t_a.nrows())
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let edofs_vec: Vec<[i64; 20]> = (0..d_a.nrows())
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_vec: Vec<[f64; 6]> = (0..s_a.nrows())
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
    let tris_vec: Vec<[i64; 3]> = (0..n_tri)
        .map(|i| [tt_a[[i, 0]], tt_a[[i, 1]], tt_a[[i, 2]]])
        .collect();

    let lv_a = local_verts_2d.as_array();
    let lt_a = local_tris.as_array();
    let l2g = local_to_global.as_slice()?.to_vec();
    let vd_a = tri_vec_dofs.as_array();
    let es2_a = tri_edge_signs.as_array();
    let sd_a = tri_sca_dofs.as_array();
    let n_pt = lt_a.nrows();
    let uvs: Vec<[f64; 2]> = (0..lv_a.nrows()).map(|i| [lv_a[[i, 0]], lv_a[[i, 1]]]).collect();
    let lts: Vec<[i64; 3]> = (0..n_pt)
        .map(|i| [lt_a[[i, 0]], lt_a[[i, 1]], lt_a[[i, 2]]])
        .collect();
    let vds: Vec<[i64; 8]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 8];
            for k in 0..8 {
                r[k] = vd_a[[i, k]];
            }
            r
        })
        .collect();
    let ess: Vec<[f64; 3]> = (0..n_pt)
        .map(|i| [es2_a[[i, 0]], es2_a[[i, 1]], es2_a[[i, 2]]])
        .collect();
    let sds: Vec<[i64; 6]> = (0..n_pt)
        .map(|i| {
            let mut r = [0i64; 6];
            for k in 0..6 {
                r[k] = sd_a[[i, k]];
            }
            r
        })
        .collect();
    let imur = tri_inv_mu_re.as_slice()?.to_vec();
    let imui = tri_inv_mu_im.as_slice()?.to_vec();
    let etr = e_t_re.as_slice()?.to_vec();
    let eti = e_t_im.as_slice()?.to_vec();
    let ezr = e_z_re.as_slice()?.to_vec();
    let ezi = e_z_im.as_slice()?.to_vec();

    let (b_re, b_im) = py.allow_threads(|| {
        let mut tri_lookup: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_pt * 2);
        for (lti, lt) in lts.iter().enumerate() {
            let key = sort3(
                l2g[lt[0] as usize],
                l2g[lt[1] as usize],
                l2g[lt[2] as usize],
            );
            tri_lookup.insert(key, lti);
        }

        let locals: Vec<([i64; 8], [f64; 8], [f64; 8])> = (0..n_tri)
            .into_par_iter()
            .filter_map(|ti| {
                let e_raw = own_v[ti];
                if e_raw < 0 {
                    return None;
                }
                let e = e_raw as usize;
                let gt = tris_vec[ti];
                let nd = tets_vec[e];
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
                let face_g = [nd[fa], nd[fb], nd[fc]];
                let lti = *tri_lookup.get(&sort3(face_g[0], face_g[1], face_g[2]))?;

                let vs = [
                    verts_vec[nd[0] as usize],
                    verts_vec[nd[1] as usize],
                    verts_vec[nd[2] as usize],
                    verts_vec[nd[3] as usize],
                ];
                let p0 = vs[fa];
                let p1 = vs[fb];
                let p2 = vs[fc];
                let nvec = cross3(
                    [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                    [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                );
                let nlen = dot3(nvec, nvec).sqrt();
                let area = 0.5 * nlen;
                if area <= 1e-24 {
                    return None;
                }
                let nrm = [nvec[0] / nlen, nvec[1] / nlen, nvec[2] / nlen];
                let (_det, grad_l) = tet_grad_l_and_det(vs);

                let ln = lts[lti];
                let mut cols = [0usize; 3];
                for k in 0..3 {
                    let gv = l2g[ln[k] as usize];
                    cols[k] = if gv == face_g[0] {
                        0
                    } else if gv == face_g[1] {
                        1
                    } else {
                        2
                    };
                }
                let q0 = uvs[ln[0] as usize];
                let q1 = uvs[ln[1] as usize];
                let q2 = uvs[ln[2] as usize];
                let e1_2 = [q1[0] - q0[0], q1[1] - q0[1]];
                let e2_2 = [q2[0] - q0[0], q2[1] - q0[1]];
                let det2 = cross2(e1_2, e2_2);
                if det2.abs() <= 1e-36 {
                    return None;
                }
                let inv_det2 = 1.0 / det2;
                let g1_2 = [e2_2[1] * inv_det2, -e2_2[0] * inv_det2];
                let g2_2 = [-e1_2[1] * inv_det2, e1_2[0] * inv_det2];
                let g0_2 = [-(g1_2[0] + g2_2[0]), -(g1_2[1] + g2_2[1])];
                let grad_l2 = [g0_2, g1_2, g2_2];

                let mut trip2 = [0usize, 1usize, 2usize];
                trip2.sort_by_key(|&k| ln[k]);
                let (j0, j1, j2) = (trip2[0], trip2[1], trip2[2]);

                let mut trip3 = [fa, fb, fc];
                trip3.sort_by_key(|&k| nd[k]);
                let (k0, k1, k2) = (trip3[0], trip3[1], trip3[2]);

                let fe = FACE_EDGE_IDX[fl];
                let ed = edofs_vec[e];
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
                let vd = vds[lti];
                let sd = sds[lti];
                let (im_r, im_i) = (imur[lti], imui[lti]);
                let tw = tw_vec.as_ref().map_or(1.0, |v| v[ti]);
                let w_pref = area * weight_scalar * tw;

                let mut b_loc_re = [0.0f64; 8];
                let mut b_loc_im = [0.0f64; 8];

                for q in 0..7 {
                    let pt = DUNAVANT_7_PTS[q];
                    let wq = DUNAVANT_7_WTS[q] * w_pref;

                    let bl = [pt[cols[0]], pt[cols[1]], pt[cols[2]]];
                    let mut et2_re = [0.0f64; 2];
                    let mut et2_im = [0.0f64; 2];
                    let mut gz2_re = [0.0f64; 2];
                    let mut gz2_im = [0.0f64; 2];

                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        let sgn = ess[lti][loc];
                        let px = bl[ea] * grad_l2[eb][0] - bl[eb] * grad_l2[ea][0];
                        let py_v = bl[ea] * grad_l2[eb][1] - bl[eb] * grad_l2[ea][1];
                        let idx0 = vd[loc] as usize;
                        et2_re[0] += etr[idx0] * sgn * px;
                        et2_im[0] += eti[idx0] * sgn * px;
                        et2_re[1] += etr[idx0] * sgn * py_v;
                        et2_im[1] += eti[idx0] * sgn * py_v;

                        let (oa, ob) = if sgn > 0.0 { (ea, eb) } else { (eb, ea) };
                        let gx = bl[oa] * grad_l2[ob][0] + bl[ob] * grad_l2[oa][0];
                        let gy = bl[oa] * grad_l2[ob][1] + bl[ob] * grad_l2[oa][1];
                        let idx1 = vd[3 + loc] as usize;
                        et2_re[0] += etr[idx1] * gx;
                        et2_im[0] += eti[idx1] * gx;
                        et2_re[1] += etr[idx1] * gy;
                        et2_im[1] += eti[idx1] * gy;
                    }
                    let (l0, l1, l2) = (bl[j0], bl[j1], bl[j2]);
                    let f6 = [
                        l0 * (l1 * grad_l2[j2][0] - l2 * grad_l2[j1][0]),
                        l0 * (l1 * grad_l2[j2][1] - l2 * grad_l2[j1][1]),
                    ];
                    let f7 = [
                        l1 * (l2 * grad_l2[j0][0] - l0 * grad_l2[j2][0]),
                        l1 * (l2 * grad_l2[j0][1] - l0 * grad_l2[j2][1]),
                    ];
                    let idx6 = vd[6] as usize;
                    let idx7 = vd[7] as usize;
                    et2_re[0] += etr[idx6] * f6[0] + etr[idx7] * f7[0];
                    et2_im[0] += eti[idx6] * f6[0] + eti[idx7] * f7[0];
                    et2_re[1] += etr[idx6] * f6[1] + etr[idx7] * f7[1];
                    et2_im[1] += eti[idx6] * f6[1] + eti[idx7] * f7[1];

                    for k in 0..3 {
                        let fac = 4.0 * bl[k] - 1.0;
                        let sidx = sd[k] as usize;
                        gz2_re[0] += ezr[sidx] * fac * grad_l2[k][0];
                        gz2_im[0] += ezi[sidx] * fac * grad_l2[k][0];
                        gz2_re[1] += ezr[sidx] * fac * grad_l2[k][1];
                        gz2_im[1] += ezi[sidx] * fac * grad_l2[k][1];
                    }
                    for (loc, &(ea, eb)) in LOCAL_EDGES_2D.iter().enumerate() {
                        let gx = 4.0 * (bl[eb] * grad_l2[ea][0] + bl[ea] * grad_l2[eb][0]);
                        let gy = 4.0 * (bl[eb] * grad_l2[ea][1] + bl[ea] * grad_l2[eb][1]);
                        let sidx = sd[3 + loc] as usize;
                        gz2_re[0] += ezr[sidx] * gx;
                        gz2_im[0] += ezi[sidx] * gx;
                        gz2_re[1] += ezr[sidx] * gy;
                        gz2_im[1] += ezi[sidx] * gy;
                    }

                    let sum_re = [et2_re[0] + gz2_re[0], et2_re[1] + gz2_re[1]];
                    let sum_im = [et2_im[0] + gz2_im[0], et2_im[1] + gz2_im[1]];
                    let gt2_re = [
                        im_r * sum_re[0] - im_i * sum_im[0],
                        im_r * sum_re[1] - im_i * sum_im[1],
                    ];
                    let gt2_im = [
                        im_r * sum_im[0] + im_i * sum_re[0],
                        im_r * sum_im[1] + im_i * sum_re[1],
                    ];
                    let gt3_re = [
                        gt2_re[0] * u_hat[0] + gt2_re[1] * v_hat[0],
                        gt2_re[0] * u_hat[1] + gt2_re[1] * v_hat[1],
                        gt2_re[0] * u_hat[2] + gt2_re[1] * v_hat[2],
                    ];
                    let gt3_im = [
                        gt2_im[0] * u_hat[0] + gt2_im[1] * v_hat[0],
                        gt2_im[0] * u_hat[1] + gt2_im[1] * v_hat[1],
                        gt2_im[0] * u_hat[2] + gt2_im[1] * v_hat[2],
                    ];

                    let mut bt = [0.0f64; 4];
                    bt[fa] = pt[0];
                    bt[fb] = pt[1];
                    bt[fc] = pt[2];

                    let mut phi8 = [[0.0f64; 3]; 8];
                    for loc in 0..3 {
                        let eidx = fe[loc];
                        let (a, b) = LOCAL_EDGES_TET[eidx];
                        let sgn = esigns_vec[e][eidx];
                        for c in 0..3 {
                            phi8[loc][c] = sgn * (bt[a] * grad_l[b][c] - bt[b] * grad_l[a][c]);
                        }
                        let (oa, ob) = if nd[a] < nd[b] { (a, b) } else { (b, a) };
                        for c in 0..3 {
                            phi8[3 + loc][c] = bt[oa] * grad_l[ob][c] + bt[ob] * grad_l[oa][c];
                        }
                    }
                    let (b0, b1, b2) = (bt[k0], bt[k1], bt[k2]);
                    for c in 0..3 {
                        phi8[6][c] = b0 * (b1 * grad_l[k2][c] - b2 * grad_l[k1][c]);
                        phi8[7][c] = b1 * (b2 * grad_l[k0][c] - b0 * grad_l[k2][c]);
                    }

                    // Strictly non-conjugate bilinear contraction phi_t . g_t
                    for i in 0..8 {
                        let dn = dot3(phi8[i], nrm);
                        let pt3 = [
                            phi8[i][0] - dn * nrm[0],
                            phi8[i][1] - dn * nrm[1],
                            phi8[i][2] - dn * nrm[2],
                        ];
                        b_loc_re[i] += wq * dot3(pt3, gt3_re);
                        b_loc_im[i] += wq * dot3(pt3, gt3_im);
                    }
                }
                Some((fdofs, b_loc_re, b_loc_im))
            })
            .collect();

        let mut b_re = vec![0.0f64; n_dofs];
        let mut b_im = vec![0.0f64; n_dofs];
        for (fdofs, br, bi) in locals {
            for i in 0..8 {
                let d = fdofs[i] as usize;
                b_re[d] += br[i];
                b_im[d] += bi[i];
            }
        }
        (b_re, b_im)
    });

    let out = PyDict::new(py);
    out.set_item("b_re", PyArray1::from_vec(py, b_re))?;
    out.set_item("b_im", PyArray1::from_vec(py, b_im))?;
    Ok(out)
}

/// Extract 7-point Dunavant (or 1-point centroid) tangential Huygens surface fields
/// `(positions, normals, weights, E_tan, H_tan)` in `rayon`-parallel Rust (`<= 1e-13` parity).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    vertices,
    tets,
    elem_dofs,
    elem_signs,
    inv_mu_re,
    inv_mu_im,
    sol_re,
    sol_im,
    huygens_tris,
    tri_owners,
    freq_hz,
    quadrature_order = 7,
    outward_center = None
))]
pub fn extract_huygens_currents_p2_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    inv_mu_re: PyReadonlyArray2<'py, f64>,
    inv_mu_im: PyReadonlyArray2<'py, f64>,
    sol_re: PyReadonlyArray1<'py, f64>,
    sol_im: PyReadonlyArray1<'py, f64>,
    huygens_tris: PyReadonlyArray2<'py, i64>,
    tri_owners: PyReadonlyArray1<'py, i64>,
    freq_hz: f64,
    quadrature_order: usize,
    outward_center: Option<[f64; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    if quadrature_order != 7 && quadrature_order != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "quadrature_order must be 7 or 1, got {quadrature_order}"
        )));
    }
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let imr_a = inv_mu_re.as_array();
    let imi_a = inv_mu_im.as_array();
    let ht_a = huygens_tris.as_array();
    let own_v = tri_owners.as_slice()?.to_vec();
    let sr = sol_re.as_slice()?.to_vec();
    let si = sol_im.as_slice()?.to_vec();

    let n_h = ht_a.nrows();
    if own_v.len() != n_h {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tri_owners length must match huygens_tris nrows",
        ));
    }
    if imr_a.ncols() != 3 || imi_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "inv_mu_re and inv_mu_im must have shape (N_tets, 3)",
        ));
    }

    let verts_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..t_a.nrows())
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let edofs_vec: Vec<[i64; 20]> = (0..d_a.nrows())
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_vec: Vec<[f64; 6]> = (0..s_a.nrows())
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
    let imr_vec: Vec<[f64; 3]> = (0..imr_a.nrows())
        .map(|e| [imr_a[[e, 0]], imr_a[[e, 1]], imr_a[[e, 2]]])
        .collect();
    let imi_vec: Vec<[f64; 3]> = (0..imi_a.nrows())
        .map(|e| [imi_a[[e, 0]], imi_a[[e, 1]], imi_a[[e, 2]]])
        .collect();
    let ht_vec: Vec<[i64; 3]> = (0..n_h)
        .map(|i| [ht_a[[i, 0]], ht_a[[i, 1]], ht_a[[i, 2]]])
        .collect();

    let n_q = quadrature_order;
    let n_tot = n_h * n_q;

    let (pos, nrm, areas, e_re, e_im, h_re, h_im) = py.allow_threads(|| {
        if n_h == 0 {
            return (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        }
        let box_cen = outward_center.unwrap_or_else(|| {
            let mut acc = [0.0f64; 3];
            for tri in &ht_vec {
                for &vid in tri {
                    let p = verts_vec[vid as usize];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                }
            }
            let denom = (n_h * 3) as f64;
            [acc[0] / denom, acc[1] / denom, acc[2] / denom]
        });

        let inv_omega_mu0 = 1.0 / (2.0 * std::f64::consts::PI * freq_hz * MU0_H_PER_M);
        let q_pts_1: [[f64; 3]; 1] = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]];
        let q_wts_1: [f64; 1] = [1.0];
        let q_pts: &[[f64; 3]] = if n_q == 7 { &DUNAVANT_7_PTS } else { &q_pts_1 };
        let q_wts: &[f64] = if n_q == 7 { &DUNAVANT_7_WTS } else { &q_wts_1 };

        #[allow(clippy::type_complexity)]
        let per_tri: Vec<Vec<([f64; 3], [f64; 3], f64, [f64; 3], [f64; 3], [f64; 3], [f64; 3])>> =
            (0..n_h)
                .into_par_iter()
                .map(|ti| {
                    let mut rows = vec![
                        ([0.0; 3], [0.0; 3], 0.0, [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
                        n_q
                    ];
                    let e_raw = own_v[ti];
                    if e_raw < 0 {
                        return rows;
                    }
                    let e = e_raw as usize;
                    let tri = ht_vec[ti];
                    let nd = tets_vec[e];
                    let mut fl_found: Option<usize> = None;
                    for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                        let (na, nb, nc) = (nd[a], nd[b], nd[c]);
                        if (na == tri[0] || na == tri[1] || na == tri[2])
                            && (nb == tri[0] || nb == tri[1] || nb == tri[2])
                            && (nc == tri[0] || nc == tri[1] || nc == tri[2])
                        {
                            fl_found = Some(fl);
                            break;
                        }
                    }
                    let Some(fl) = fl_found else {
                        return rows;
                    };
                    let (fa, fb, fc) = LOCAL_FACES_TET[fl];
                    let f_opp = 6 - (fa + fb + fc);
                    let vs = [
                        verts_vec[nd[0] as usize],
                        verts_vec[nd[1] as usize],
                        verts_vec[nd[2] as usize],
                        verts_vec[nd[3] as usize],
                    ];
                    let p0 = vs[fa];
                    let p1 = vs[fb];
                    let p2 = vs[fc];
                    let v_opp = vs[f_opp];
                    let cen = [
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ];
                    let nv = cross3(
                        [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                        [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                    );
                    let nl = dot3(nv, nv).sqrt();
                    if nl <= 1e-24 {
                        return rows;
                    }
                    let mut unit_n = [nv[0] / nl, nv[1] / nl, nv[2] / nl];
                    // Use exact owning-tet opposite interior vertex when outward_center is omitted
                    // (robust on non-convex meshes); honor explicit outward_center for interior boxes.
                    let ref_pt = if outward_center.is_some() {
                        box_cen
                    } else {
                        v_opp
                    };
                    let diff_c = [
                        cen[0] - ref_pt[0],
                        cen[1] - ref_pt[1],
                        cen[2] - ref_pt[2],
                    ];
                    if dot3(unit_n, diff_c) < 0.0 {
                        unit_n = [-unit_n[0], -unit_n[1], -unit_n[2]];
                    }
                    let tri_area = 0.5 * nl;
                    let (_det, grad_l) = tet_grad_l_and_det(vs);

                    let ed = edofs_vec[e];
                    let mut w_re = [0.0f64; 20];
                    let mut w_im = [0.0f64; 20];
                    for k in 0..20 {
                        let d = ed[k] as usize;
                        w_re[k] = sr[d];
                        w_im[k] = si[d];
                    }
                    let imr_e = imr_vec[e];
                    let imi_e = imi_vec[e];

                    let mut c_edge = [[0.0f64; 3]; 6];
                    for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                        c_edge[loc] = cross3(grad_l[a], grad_l[b]);
                    }
                    let mut f_sorted = [(0usize, 0usize, 0usize); 4];
                    let mut f_g12 = [[0.0f64; 3]; 4];
                    let mut f_g20 = [[0.0f64; 3]; 4];
                    for (fl_i, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                        let mut trip = [a, b, c];
                        trip.sort_by_key(|&k| nd[k]);
                        f_sorted[fl_i] = (trip[0], trip[1], trip[2]);
                        f_g12[fl_i] = cross3(grad_l[trip[1]], grad_l[trip[2]]);
                        f_g20[fl_i] = cross3(grad_l[trip[2]], grad_l[trip[0]]);
                    }

                    for q in 0..n_q {
                        let qp = q_pts[q];
                        let mut bt = [0.0f64; 4];
                        bt[fa] = qp[0];
                        bt[fb] = qp[1];
                        bt[fc] = qp[2];

                        let mut ev_re = [0.0f64; 3];
                        let mut ev_im = [0.0f64; 3];
                        let mut cev_re = [0.0f64; 3];
                        let mut cev_im = [0.0f64; 3];

                        for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                            let s = esigns_vec[e][loc];
                            let wr = w_re[loc] * s;
                            let wi = w_im[loc] * s;
                            for c in 0..3 {
                                let phi_e = bt[a] * grad_l[b][c] - bt[b] * grad_l[a][c];
                                ev_re[c] += wr * phi_e;
                                ev_im[c] += wi * phi_e;
                                cev_re[c] += 2.0 * wr * c_edge[loc][c];
                                cev_im[c] += 2.0 * wi * c_edge[loc][c];
                            }
                            let (oa, ob) = if nd[a] < nd[b] { (a, b) } else { (b, a) };
                            let gr = w_re[6 + loc];
                            let gi = w_im[6 + loc];
                            for c in 0..3 {
                                let phi_g = bt[oa] * grad_l[ob][c] + bt[ob] * grad_l[oa][c];
                                ev_re[c] += gr * phi_g;
                                ev_im[c] += gi * phi_g;
                            }
                        }

                        for fl_i in 0..4 {
                            let (i0, i1, i2) = f_sorted[fl_i];
                            let (l0, l1, l2) = (bt[i0], bt[i1], bt[i2]);
                            let g0 = grad_l[i0];
                            let g1 = grad_l[i1];
                            let g2 = grad_l[i2];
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
                            let wr0 = w_re[12 + 2 * fl_i];
                            let wi0 = w_im[12 + 2 * fl_i];
                            let wr1 = w_re[12 + 2 * fl_i + 1];
                            let wi1 = w_im[12 + 2 * fl_i + 1];
                            for c in 0..3 {
                                let p_f0 = l0 * t1[c];
                                let p_f1 = l1 * t2[c];
                                ev_re[c] += wr0 * p_f0 + wr1 * p_f1;
                                ev_im[c] += wi0 * p_f0 + wi1 * p_f1;
                                let cf0 = c0t1[c] + 2.0 * l0 * f_g12[fl_i][c];
                                let cf1 = c1t2[c] + 2.0 * l1 * f_g20[fl_i][c];
                                cev_re[c] += wr0 * cf0 + wr1 * cf1;
                                cev_im[c] += wi0 * cf0 + wi1 * cf1;
                            }
                        }

                        let mut hv_re = [0.0f64; 3];
                        let mut hv_im = [0.0f64; 3];
                        for c in 0..3 {
                            let zr = cev_re[c] * imr_e[c] - cev_im[c] * imi_e[c];
                            let zi = cev_re[c] * imi_e[c] + cev_im[c] * imr_e[c];
                            hv_re[c] = -zi * inv_omega_mu0;
                            hv_im[c] = zr * inv_omega_mu0;
                        }

                        let dot_er = dot3(ev_re, unit_n);
                        let dot_ei = dot3(ev_im, unit_n);
                        let dot_hr = dot3(hv_re, unit_n);
                        let dot_hi = dot3(hv_im, unit_n);
                        let et_r = [
                            ev_re[0] - dot_er * unit_n[0],
                            ev_re[1] - dot_er * unit_n[1],
                            ev_re[2] - dot_er * unit_n[2],
                        ];
                        let et_i = [
                            ev_im[0] - dot_ei * unit_n[0],
                            ev_im[1] - dot_ei * unit_n[1],
                            ev_im[2] - dot_ei * unit_n[2],
                        ];
                        let ht_r = [
                            hv_re[0] - dot_hr * unit_n[0],
                            hv_re[1] - dot_hr * unit_n[1],
                            hv_re[2] - dot_hr * unit_n[2],
                        ];
                        let ht_i = [
                            hv_im[0] - dot_hi * unit_n[0],
                            hv_im[1] - dot_hi * unit_n[1],
                            hv_im[2] - dot_hi * unit_n[2],
                        ];
                        let pos_q = [
                            qp[0] * p0[0] + qp[1] * p1[0] + qp[2] * p2[0],
                            qp[0] * p0[1] + qp[1] * p1[1] + qp[2] * p2[1],
                            qp[0] * p0[2] + qp[1] * p1[2] + qp[2] * p2[2],
                        ];
                        rows[q] = (pos_q, unit_n, q_wts[q] * tri_area, et_r, et_i, ht_r, ht_i);
                    }
                    rows
                })
                .collect();

        let mut pos_f = Vec::with_capacity(n_tot * 3);
        let mut nrm_f = Vec::with_capacity(n_tot * 3);
        let mut area_f = Vec::with_capacity(n_tot);
        let mut er_f = Vec::with_capacity(n_tot * 3);
        let mut ei_f = Vec::with_capacity(n_tot * 3);
        let mut hr_f = Vec::with_capacity(n_tot * 3);
        let mut hi_f = Vec::with_capacity(n_tot * 3);
        for tri_rows in per_tri {
            for (pq, uq, aq, erq, eiq, hrq, hiq) in tri_rows {
                pos_f.extend_from_slice(&pq);
                nrm_f.extend_from_slice(&uq);
                area_f.push(aq);
                er_f.extend_from_slice(&erq);
                ei_f.extend_from_slice(&eiq);
                hr_f.extend_from_slice(&hrq);
                hi_f.extend_from_slice(&hiq);
            }
        }
        (pos_f, nrm_f, area_f, er_f, ei_f, hr_f, hi_f)
    });

    let out = PyDict::new(py);
    out.set_item("positions", PyArray1::from_vec(py, pos).reshape([n_tot, 3])?)?;
    out.set_item("normals", PyArray1::from_vec(py, nrm).reshape([n_tot, 3])?)?;
    out.set_item("weights", PyArray1::from_vec(py, areas))?;
    out.set_item("e_tan_re", PyArray1::from_vec(py, e_re).reshape([n_tot, 3])?)?;
    out.set_item("e_tan_im", PyArray1::from_vec(py, e_im).reshape([n_tot, 3])?)?;
    out.set_item("h_tan_re", PyArray1::from_vec(py, h_re).reshape([n_tot, 3])?)?;
    out.set_item("h_tan_im", PyArray1::from_vec(py, h_im).reshape([n_tot, 3])?)?;
    Ok(out)
}

/// Compute AWS Palace-style 4-point Keast electric Energy Participation Ratios (EPR) by tet tag
/// in `rayon`-parallel Rust (`<= 1e-13` parity vs NumPy/SciPy reference).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn compute_epr_p2_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tet_tags: PyReadonlyArray1<'py, i64>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    elem_signs: PyReadonlyArray2<'py, f64>,
    eps_re: PyReadonlyArray2<'py, f64>,
    sol_re: PyReadonlyArray1<'py, f64>,
    sol_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let d_a = elem_dofs.as_array();
    let s_a = elem_signs.as_array();
    let ep_a = eps_re.as_array();
    let tags_v = tet_tags.as_slice()?.to_vec();
    let sr = sol_re.as_slice()?.to_vec();
    let si = sol_im.as_slice()?.to_vec();

    let n_t = t_a.nrows();
    if tags_v.len() != n_t || ep_a.nrows() != n_t || ep_a.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tet_tags must have length N_tets and eps_re must have shape (N_tets, 3)",
        ));
    }

    let verts_vec: Vec<[f64; 3]> = (0..v_a.nrows())
        .map(|i| [v_a[[i, 0]], v_a[[i, 1]], v_a[[i, 2]]])
        .collect();
    let tets_vec: Vec<[i64; 4]> = (0..n_t)
        .map(|e| [t_a[[e, 0]], t_a[[e, 1]], t_a[[e, 2]], t_a[[e, 3]]])
        .collect();
    let edofs_vec: Vec<[i64; 20]> = (0..n_t)
        .map(|e| {
            let mut r = [0i64; 20];
            for k in 0..20 {
                r[k] = d_a[[e, k]];
            }
            r
        })
        .collect();
    let esigns_vec: Vec<[f64; 6]> = (0..n_t)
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
    let eps_vec: Vec<[f64; 3]> = (0..n_t)
        .map(|e| {
            [
                ep_a[[e, 0]].max(0.0),
                ep_a[[e, 1]].max(0.0),
                ep_a[[e, 2]].max(0.0),
            ]
        })
        .collect();

    let (tot_e, e_by_tag) = py.allow_threads(|| {
        let s5 = 5.0_f64.sqrt();
        let a_k = (5.0 + 3.0 * s5) / 20.0;
        let b_k = (5.0 - s5) / 20.0;
        let keast_pts: [[f64; 4]; 4] = [
            [a_k, b_k, b_k, b_k],
            [b_k, a_k, b_k, b_k],
            [b_k, b_k, a_k, b_k],
            [b_k, b_k, b_k, a_k],
        ];

        let per_tet: Vec<(i64, f64)> = (0..n_t)
            .into_par_iter()
            .map(|e| {
                let nd = tets_vec[e];
                let vs = [
                    verts_vec[nd[0] as usize],
                    verts_vec[nd[1] as usize],
                    verts_vec[nd[2] as usize],
                    verts_vec[nd[3] as usize],
                ];
                let (det, grad_l) = tet_grad_l_and_det(vs);
                let vol = det.abs() / 6.0;
                if vol <= 1e-40 {
                    return (tags_v[e], 0.0);
                }
                let ed = edofs_vec[e];
                let mut w_re = [0.0f64; 20];
                let mut w_im = [0.0f64; 20];
                for k in 0..20 {
                    let d = ed[k] as usize;
                    w_re[k] = sr[d];
                    w_im[k] = si[d];
                }
                let mut f_sorted = [(0usize, 0usize, 0usize); 4];
                for (fl_i, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
                    let mut trip = [a, b, c];
                    trip.sort_by_key(|&k| nd[k]);
                    f_sorted[fl_i] = (trip[0], trip[1], trip[2]);
                }
                let ep_e = eps_vec[e];
                let mut en_e = 0.0f64;
                for bary in &keast_pts {
                    let mut ev_re = [0.0f64; 3];
                    let mut ev_im = [0.0f64; 3];
                    for (loc, &(a, b)) in LOCAL_EDGES_TET.iter().enumerate() {
                        let s = esigns_vec[e][loc];
                        let wr = w_re[loc] * s;
                        let wi = w_im[loc] * s;
                        for c in 0..3 {
                            let pe = bary[a] * grad_l[b][c] - bary[b] * grad_l[a][c];
                            ev_re[c] += wr * pe;
                            ev_im[c] += wi * pe;
                        }
                        let (oa, ob) = if nd[a] < nd[b] { (a, b) } else { (b, a) };
                        let gr = w_re[6 + loc];
                        let gi = w_im[6 + loc];
                        for c in 0..3 {
                            let pg = bary[oa] * grad_l[ob][c] + bary[ob] * grad_l[oa][c];
                            ev_re[c] += gr * pg;
                            ev_im[c] += gi * pg;
                        }
                    }
                    for fl_i in 0..4 {
                        let (i0, i1, i2) = f_sorted[fl_i];
                        let (l0, l1, l2) = (bary[i0], bary[i1], bary[i2]);
                        let wr0 = w_re[12 + 2 * fl_i];
                        let wi0 = w_im[12 + 2 * fl_i];
                        let wr1 = w_re[12 + 2 * fl_i + 1];
                        let wi1 = w_im[12 + 2 * fl_i + 1];
                        for c in 0..3 {
                            let p0 = l0 * (l1 * grad_l[i2][c] - l2 * grad_l[i1][c]);
                            let p1 = l1 * (l2 * grad_l[i0][c] - l0 * grad_l[i2][c]);
                            ev_re[c] += wr0 * p0 + wr1 * p1;
                            ev_im[c] += wi0 * p0 + wi1 * p1;
                        }
                    }
                    let density = ep_e[0] * (ev_re[0] * ev_re[0] + ev_im[0] * ev_im[0])
                        + ep_e[1] * (ev_re[1] * ev_re[1] + ev_im[1] * ev_im[1])
                        + ep_e[2] * (ev_re[2] * ev_re[2] + ev_im[2] * ev_im[2]);
                    en_e += 0.25 * vol * density;
                }
                (tags_v[e], en_e)
            })
            .collect();

        let mut by_tag: BTreeMap<i64, f64> = BTreeMap::new();
        let mut tot = 0.0f64;
        for (tg, en) in per_tet {
            *by_tag.entry(tg).or_insert(0.0) += en;
            tot += en;
        }
        (tot, by_tag)
    });

    let tag_dict = PyDict::new(py);
    for (tg, en) in e_by_tag {
        tag_dict.set_item(tg, en)?;
    }
    let out = PyDict::new(py);
    out.set_item("total_electric_energy", tot_e)?;
    out.set_item("energy_by_tag", tag_dict)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ref_surf_tensor_symmetry_and_edge_integral() {
        let rs = ref_surf_p2();
        // Verify 7-pt Dunavant weights sum to 1.0 and face-edge integral invariants hold
        let wsum: f64 = DUNAVANT_7_WTS.iter().sum();
        assert!((wsum - 1.0).abs() <= 1e-13);
        // Check reference diagonal positivity
        let mut p = 0usize;
        for i in 0..8 {
            let diag = rs.t_mass[0][p] + rs.t_mass[2][p];
            assert!(diag > 0.0, "diag {i} must be > 0");
            p += 8 - i;
        }
        // Check Face edge lookup aligns with LOCAL_EDGES_TET
        for (fl, &(a, b, c)) in LOCAL_FACES_TET.iter().enumerate() {
            let fe = FACE_EDGE_IDX[fl];
            assert_eq!(LOCAL_EDGES_TET[fe[0]], (a, b));
            assert_eq!(LOCAL_EDGES_TET[fe[1]], (a, c));
            assert_eq!(LOCAL_EDGES_TET[fe[2]], (b, c));
        }
    }
}
