//! GIL-free `rayon`-parallel Rust 2D `p=2` waveport & 3D surface mass assemblers.
//!
//! Uses exact 7-point positive-weight Dunavant degree-5 triangle quadrature (matching the
//! Python FP64 golden reference to `<= 1e-12`). Strictly zero OpenMP and zero atomics:
//! element matrices are computed in parallel then merged deterministically into sorted CSR.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const LOCAL_EDGES_2D: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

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

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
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
