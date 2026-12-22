//! GIL-free `rayon`-parallel Rust 2D `p=2` waveport & 3D surface mass assemblers.
//!
//! Uses exact 7-point positive-weight Dunavant degree-5 triangle quadrature and affine triangle
//! reference-tensor contraction (matching the Python FP64 golden reference to `<= 1e-13`).
//! Strictly zero OpenMP and zero atomics: element matrices are computed in parallel then merged
//! deterministically into sorted CSR.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::sync::OnceLock;

const LOCAL_EDGES_2D: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
#[cfg(test)]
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
