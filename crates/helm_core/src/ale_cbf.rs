//! `rayon`-parallel ALE-CBF Jacobian determinant guard for fixed-topology tet morphing.
//!
//! Ensures every tetrahedron preserves strictly positive Jacobian ratio
//! `det(J_K(alpha)) / det(J_{K,0}) >= min_det_ratio` via deterministic bisection projection.

use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
fn tet_det(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    let d1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let d2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let d3 = [v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]];
    let cx = d2[1] * d3[2] - d2[2] * d3[1];
    let cy = d2[2] * d3[0] - d2[0] * d3[2];
    let cz = d2[0] * d3[1] - d2[1] * d3[0];
    d1[0] * cx + d1[1] * cy + d1[2] * cz
}

#[pyfunction]
#[pyo3(signature = (vertices_ref, tets, disp, min_det_ratio=0.25, max_bisect=24))]
pub fn ale_cbf_morph_and_check<'py>(
    py: Python<'py>,
    vertices_ref: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    disp: PyReadonlyArray2<'py, f64>,
    min_det_ratio: f64,
    max_bisect: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64, f64)> {
    let v0 = vertices_ref.as_array();
    let t = tets.as_array();
    let dp = disp.as_array();
    let n_v = v0.nrows();
    let n_t = t.nrows();

    if v0.ncols() != 3 || dp.nrows() != n_v || dp.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices_ref and disp must have matching shape (n_v, 3)",
        ));
    }
    if t.ncols() != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tets must have shape (n_t, 4)",
        ));
    }
    if !min_det_ratio.is_finite() || min_det_ratio <= 0.0 || min_det_ratio > 1.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "min_det_ratio must lie in (0, 1], got {min_det_ratio}"
        )));
    }
    if v0.iter().any(|x| !x.is_finite()) || dp.iter().any(|x| !x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vertices_ref and disp must contain only finite coordinates",
        ));
    }
    for e in 0..n_t {
        for j in 0..4 {
            let vid = t[[e, j]];
            if vid < 0 || (vid as usize) >= n_v {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "tets[{e}, {j}]={vid} out of bounds for n_v={n_v}"
                )));
            }
        }
    }

    let det0: Vec<f64> = (0..n_t)
        .into_par_iter()
        .map(|e| {
            let a = t[[e, 0]] as usize;
            let b = t[[e, 1]] as usize;
            let c = t[[e, 2]] as usize;
            let d = t[[e, 3]] as usize;
            tet_det(
                [v0[[a, 0]], v0[[a, 1]], v0[[a, 2]]],
                [v0[[b, 0]], v0[[b, 1]], v0[[b, 2]]],
                [v0[[c, 0]], v0[[c, 1]], v0[[c, 2]]],
                [v0[[d, 0]], v0[[d, 1]], v0[[d, 2]]],
            )
        })
        .collect();

    if det0.iter().any(|&d| d <= 0.0 || !d.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Reference mesh contains zero or negative Jacobian tetrahedra",
        ));
    }

    let min_ratio_at = |alpha: f64| -> f64 {
        (0..n_t)
            .into_par_iter()
            .map(|e| {
                let a = t[[e, 0]] as usize;
                let b = t[[e, 1]] as usize;
                let c = t[[e, 2]] as usize;
                let d = t[[e, 3]] as usize;
                let da = tet_det(
                    [
                        v0[[a, 0]] + alpha * dp[[a, 0]],
                        v0[[a, 1]] + alpha * dp[[a, 1]],
                        v0[[a, 2]] + alpha * dp[[a, 2]],
                    ],
                    [
                        v0[[b, 0]] + alpha * dp[[b, 0]],
                        v0[[b, 1]] + alpha * dp[[b, 1]],
                        v0[[b, 2]] + alpha * dp[[b, 2]],
                    ],
                    [
                        v0[[c, 0]] + alpha * dp[[c, 0]],
                        v0[[c, 1]] + alpha * dp[[c, 1]],
                        v0[[c, 2]] + alpha * dp[[c, 2]],
                    ],
                    [
                        v0[[d, 0]] + alpha * dp[[d, 0]],
                        v0[[d, 1]] + alpha * dp[[d, 1]],
                        v0[[d, 2]] + alpha * dp[[d, 2]],
                    ],
                );
                da / det0[e]
            })
            .reduce(|| f64::INFINITY, f64::min)
    };

    let (alpha_best, ratio_best) = {
        let r1 = min_ratio_at(1.0);
        if r1 >= min_det_ratio {
            (1.0, r1)
        } else {
            let mut lo = 0.0f64;
            let mut hi = 1.0f64;
            let mut r_ok = 1.0f64;
            for _ in 0..max_bisect {
                let mid = 0.5 * (lo + hi);
                let rm = min_ratio_at(mid);
                if rm >= min_det_ratio {
                    lo = mid;
                    r_ok = rm;
                } else {
                    hi = mid;
                }
            }
            (lo, r_ok)
        }
    };

    let mut out = vec![vec![0.0f64; 3]; n_v];
    for i in 0..n_v {
        out[i][0] = v0[[i, 0]] + alpha_best * dp[[i, 0]];
        out[i][1] = v0[[i, 1]] + alpha_best * dp[[i, 1]];
        out[i][2] = v0[[i, 2]] + alpha_best * dp[[i, 2]];
    }
    Ok((PyArray2::from_vec2(py, &out)?, alpha_best, ratio_best))
}
