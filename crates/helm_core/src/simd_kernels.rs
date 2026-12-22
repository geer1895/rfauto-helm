//! Runtime-dispatched SIMD split-SoA kernels (AVX-512 / AVX2+FMA / NEON / scalar fallback).
//!
//! Strictly portable: compiled WITHOUT `-C target-cpu=native` so published wheels run cleanly
//! on any CPU while automatically engaging 512-bit ZMM / 256-bit YMM / NEON lanes at runtime.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Complex Hermitian inner product `sum_i conj(a[i]) * b[i]` on split real/imag slices.
#[inline]
fn hermitian_dot_scalar(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    let mut sre = 0.0f64;
    let mut sim = 0.0f64;
    for i in 0..ar.len() {
        let a_r = ar[i];
        let a_i = ai[i];
        let b_r = br[i];
        let b_i = bi[i];
        sre += a_r * b_r + a_i * b_i;
        sim += a_r * b_i - a_i * b_r;
    }
    (sre, sim)
}

#[inline]
fn axpy_subtract_scalar(
    xr: &mut [f64],
    xi: &mut [f64],
    qr: &[f64],
    qi: &[f64],
    hr: f64,
    hi: f64,
) {
    for i in 0..xr.len() {
        let q_r = qr[i];
        let q_i = qi[i];
        xr[i] -= q_r * hr - q_i * hi;
        xi[i] -= q_r * hi + q_i * hr;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hermitian_dot_avx2(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = ar.len();
    let mut v_re = _mm256_setzero_pd();
    let mut v_im = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        let a_r = _mm256_loadu_pd(ar.as_ptr().add(i));
        let a_i = _mm256_loadu_pd(ai.as_ptr().add(i));
        let b_r = _mm256_loadu_pd(br.as_ptr().add(i));
        let b_i = _mm256_loadu_pd(bi.as_ptr().add(i));
        v_re = _mm256_fmadd_pd(a_r, b_r, v_re);
        v_re = _mm256_fmadd_pd(a_i, b_i, v_re);
        v_im = _mm256_fmadd_pd(a_r, b_i, v_im);
        v_im = _mm256_fnmadd_pd(a_i, b_r, v_im);
        i += 4;
    }
    let mut tmp_r = [0.0f64; 4];
    let mut tmp_i = [0.0f64; 4];
    _mm256_storeu_pd(tmp_r.as_mut_ptr(), v_re);
    _mm256_storeu_pd(tmp_i.as_mut_ptr(), v_im);
    let mut sre = tmp_r[0] + tmp_r[1] + tmp_r[2] + tmp_r[3];
    let mut sim = tmp_i[0] + tmp_i[1] + tmp_i[2] + tmp_i[3];
    while i < n {
        sre += ar[i] * br[i] + ai[i] * bi[i];
        sim += ar[i] * bi[i] - ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_subtract_avx2(
    xr: &mut [f64],
    xi: &mut [f64],
    qr: &[f64],
    qi: &[f64],
    hr: f64,
    hi: f64,
) {
    use std::arch::x86_64::*;
    let n = xr.len();
    let vhr = _mm256_set1_pd(hr);
    let vhi = _mm256_set1_pd(hi);
    let mut i = 0usize;
    while i + 4 <= n {
        let q_r = _mm256_loadu_pd(qr.as_ptr().add(i));
        let q_i = _mm256_loadu_pd(qi.as_ptr().add(i));
        let x_r = _mm256_loadu_pd(xr.as_ptr().add(i));
        let x_i = _mm256_loadu_pd(xi.as_ptr().add(i));
        let nr = _mm256_fmadd_pd(q_i, vhi, _mm256_fnmadd_pd(q_r, vhr, x_r));
        let ni = _mm256_fnmadd_pd(q_i, vhr, _mm256_fnmadd_pd(q_r, vhi, x_i));
        _mm256_storeu_pd(xr.as_mut_ptr().add(i), nr);
        _mm256_storeu_pd(xi.as_mut_ptr().add(i), ni);
        i += 4;
    }
    while i < n {
        let q_r = qr[i];
        let q_i = qi[i];
        xr[i] -= q_r * hr - q_i * hi;
        xi[i] -= q_r * hi + q_i * hr;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn hermitian_dot_avx512(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = ar.len();
    let mut v_re = _mm512_setzero_pd();
    let mut v_im = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let a_r = _mm512_loadu_pd(ar.as_ptr().add(i));
        let a_i = _mm512_loadu_pd(ai.as_ptr().add(i));
        let b_r = _mm512_loadu_pd(br.as_ptr().add(i));
        let b_i = _mm512_loadu_pd(bi.as_ptr().add(i));
        v_re = _mm512_fmadd_pd(a_r, b_r, v_re);
        v_re = _mm512_fmadd_pd(a_i, b_i, v_re);
        v_im = _mm512_fmadd_pd(a_r, b_i, v_im);
        v_im = _mm512_fnmadd_pd(a_i, b_r, v_im);
        i += 8;
    }
    let mut sre = _mm512_reduce_add_pd(v_re);
    let mut sim = _mm512_reduce_add_pd(v_im);
    while i < n {
        sre += ar[i] * br[i] + ai[i] * bi[i];
        sim += ar[i] * bi[i] - ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_subtract_avx512(
    xr: &mut [f64],
    xi: &mut [f64],
    qr: &[f64],
    qi: &[f64],
    hr: f64,
    hi: f64,
) {
    use std::arch::x86_64::*;
    let n = xr.len();
    let vhr = _mm512_set1_pd(hr);
    let vhi = _mm512_set1_pd(hi);
    let mut i = 0usize;
    while i + 8 <= n {
        let q_r = _mm512_loadu_pd(qr.as_ptr().add(i));
        let q_i = _mm512_loadu_pd(qi.as_ptr().add(i));
        let x_r = _mm512_loadu_pd(xr.as_ptr().add(i));
        let x_i = _mm512_loadu_pd(xi.as_ptr().add(i));
        let nr = _mm512_fmadd_pd(q_i, vhi, _mm512_fnmadd_pd(q_r, vhr, x_r));
        let ni = _mm512_fnmadd_pd(q_i, vhr, _mm512_fnmadd_pd(q_r, vhi, x_i));
        _mm512_storeu_pd(xr.as_mut_ptr().add(i), nr);
        _mm512_storeu_pd(xi.as_mut_ptr().add(i), ni);
        i += 8;
    }
    while i < n {
        let q_r = qr[i];
        let q_i = qi[i];
        xr[i] -= q_r * hr - q_i * hi;
        xi[i] -= q_r * hi + q_i * hr;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hermitian_dot_neon(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::aarch64::*;
    let n = ar.len();
    let mut v_re = vdupq_n_f64(0.0);
    let mut v_im = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 2 <= n {
        let a_r = vld1q_f64(ar.as_ptr().add(i));
        let a_i = vld1q_f64(ai.as_ptr().add(i));
        let b_r = vld1q_f64(br.as_ptr().add(i));
        let b_i = vld1q_f64(bi.as_ptr().add(i));
        v_re = vfmaq_f64(v_re, a_r, b_r);
        v_re = vfmaq_f64(v_re, a_i, b_i);
        v_im = vfmaq_f64(v_im, a_r, b_i);
        v_im = vfmsq_f64(v_im, a_i, b_r);
        i += 2;
    }
    let mut sre = vaddvq_f64(v_re);
    let mut sim = vaddvq_f64(v_im);
    while i < n {
        sre += ar[i] * br[i] + ai[i] * bi[i];
        sim += ar[i] * bi[i] - ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_subtract_neon(
    xr: &mut [f64],
    xi: &mut [f64],
    qr: &[f64],
    qi: &[f64],
    hr: f64,
    hi: f64,
) {
    use std::arch::aarch64::*;
    let n = xr.len();
    let vhr = vdupq_n_f64(hr);
    let vhi = vdupq_n_f64(hi);
    let mut i = 0usize;
    while i + 2 <= n {
        let q_r = vld1q_f64(qr.as_ptr().add(i));
        let q_i = vld1q_f64(qi.as_ptr().add(i));
        let x_r = vld1q_f64(xr.as_ptr().add(i));
        let x_i = vld1q_f64(xi.as_ptr().add(i));
        let nr = vfmaq_f64(vfmsq_f64(x_r, q_r, vhr), q_i, vhi);
        let ni = vfmsq_f64(vfmsq_f64(x_i, q_r, vhi), q_i, vhr);
        vst1q_f64(xr.as_mut_ptr().add(i), nr);
        vst1q_f64(xi.as_mut_ptr().add(i), ni);
        i += 2;
    }
    while i < n {
        let q_r = qr[i];
        let q_i = qi[i];
        xr[i] -= q_r * hr - q_i * hi;
        xi[i] -= q_r * hi + q_i * hr;
        i += 1;
    }
}

/// Dispatch Hermitian dot product using detected runtime ISA (`force_scalar` for test parity).
#[inline]
pub fn hermitian_dot_dispatch(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    force_scalar: bool,
) -> (f64, f64) {
    if !force_scalar {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                return unsafe { hermitian_dot_avx512(ar, ai, br, bi) };
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { hermitian_dot_avx2(ar, ai, br, bi) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { hermitian_dot_neon(ar, ai, br, bi) };
        }
    }
    hermitian_dot_scalar(ar, ai, br, bi)
}

/// Dispatch `x -= q * h` using detected runtime ISA.
#[inline]
pub fn axpy_subtract_dispatch(
    xr: &mut [f64],
    xi: &mut [f64],
    qr: &[f64],
    qi: &[f64],
    hr: f64,
    hi: f64,
    force_scalar: bool,
) {
    if !force_scalar {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                unsafe { axpy_subtract_avx512(xr, xi, qr, qi, hr, hi) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe { axpy_subtract_avx2(xr, xi, qr, qi, hr, hi) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { axpy_subtract_neon(xr, xi, qr, qi, hr, hi) };
            return;
        }
    }
    axpy_subtract_scalar(xr, xi, qr, qi, hr, hi);
}

/// Fused 2-pass CGS2 orthogonalization of column-major `X (n, p)` against `Q (n, s)` (zero `.conj()`).
///
/// Expects flattened column-major buffers `q_re/q_im` (length `n * s`) and `x_re/x_im` (`n * p`).
/// Returns `(h_re, h_im, x_out_re, x_out_im)` in column-major layout (`H` shape `(s, p)`).
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
#[pyo3(signature = (n, s, p, q_re, q_im, x_re, x_im, force_scalar = false))]
pub fn fused_cgs2_project_subtract_soa<'py>(
    py: Python<'py>,
    n: usize,
    s: usize,
    p: usize,
    q_re: PyReadonlyArray1<'py, f64>,
    q_im: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray1<'py, f64>,
    x_im: PyReadonlyArray1<'py, f64>,
    force_scalar: bool,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let qr_all = q_re.as_slice()?;
    let qi_all = q_im.as_slice()?;
    let xr_in = x_re.as_slice()?;
    let xi_in = x_im.as_slice()?;
    if qr_all.len() != n * s
        || qi_all.len() != n * s
        || xr_in.len() != n * p
        || xi_in.len() != n * p
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Input flat column-major buffer sizes do not match (n, s, p)",
        ));
    }

    let mut h_re = vec![0.0f64; s * p];
    let mut h_im = vec![0.0f64; s * p];
    let mut x_out_re = xr_in.to_vec();
    let mut x_out_im = xi_in.to_vec();

    py.allow_threads(|| {
        // Parallelize strictly across independent target columns `0..p` (bit-deterministic!)
        h_re.par_chunks_mut(s)
            .zip(h_im.par_chunks_mut(s))
            .zip(x_out_re.par_chunks_mut(n))
            .zip(x_out_im.par_chunks_mut(n))
            .for_each(|(((hr_col, hi_col), xr_col), xi_col)| {
                for _pass in 0..2 {
                    let mut p_re = vec![0.0f64; s];
                    let mut p_im = vec![0.0f64; s];
                    for j in 0..s {
                        let base = j * n;
                        let (dr, di) = hermitian_dot_dispatch(
                            &qr_all[base..base + n],
                            &qi_all[base..base + n],
                            xr_col,
                            xi_col,
                            force_scalar,
                        );
                        p_re[j] = dr;
                        p_im[j] = di;
                        hr_col[j] += dr;
                        hi_col[j] += di;
                    }
                    for j in 0..s {
                        let base = j * n;
                        axpy_subtract_dispatch(
                            xr_col,
                            xi_col,
                            &qr_all[base..base + n],
                            &qi_all[base..base + n],
                            p_re[j],
                            p_im[j],
                            force_scalar,
                        );
                    }
                }
            });
    });

    Ok((
        PyArray1::from_vec(py, h_re),
        PyArray1::from_vec(py, h_im),
        PyArray1::from_vec(py, x_out_re),
        PyArray1::from_vec(py, x_out_im),
    ))
}

/// Complex-symmetric upper-triangular CSR SpMM (`A^T == A`), reading half the matrix bandwidth!
///
/// Uses deterministic row-split expansion into `(lower_cols)` via thread-local accumulation
/// (zero FP64 atomics, exact bit-for-bit reproducibility across runs).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn sym_csr_upper_spmm_soa_complex128<'py>(
    py: Python<'py>,
    indptr_u: PyReadonlyArray1<'py, i64>,
    indices_u: PyReadonlyArray1<'py, i64>,
    val_re_u: PyReadonlyArray1<'py, f64>,
    val_im_u: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray2<'py, f64>,
    x_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let ip = indptr_u.as_slice()?;
    let ix = indices_u.as_slice()?;
    let vr = val_re_u.as_slice()?;
    let vi = val_im_u.as_slice()?;
    let n = ip.len().saturating_sub(1);
    let xr_arr = x_re.as_array();
    let xi_arr = x_im.as_array();
    let nrhs = xr_arr.ncols();
    if xr_arr.nrows() != n || xi_arr.shape() != xr_arr.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x_re and x_im must share shape (n, nrhs)",
        ));
    }
    let xr_flat: Vec<f64> = xr_arr.iter().copied().collect();
    let xi_flat: Vec<f64> = xi_arr.iter().copied().collect();

    let (y_re, y_im) = py.allow_threads(|| {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_rows = n.div_ceil(n_threads).max(1);
        let partials: Vec<(Vec<f64>, Vec<f64>)> = (0..n_threads)
            .into_par_iter()
            .map(|tid| {
                let r0 = tid * chunk_rows;
                let r1 = ((tid + 1) * chunk_rows).min(n);
                let mut loc_r = vec![0.0f64; n * nrhs];
                let mut loc_i = vec![0.0f64; n * nrhs];
                for r in r0..r1 {
                    let start = ip[r] as usize;
                    let end = ip[r + 1] as usize;
                    let r_base = r * nrhs;
                    for idx in start..end {
                        let c = ix[idx] as usize;
                        let ar = vr[idx];
                        let ai = vi[idx];
                        let c_base = c * nrhs;
                        // Upper contribution: y[r] += A[r, c] * x[c]
                        for k in 0..nrhs {
                            let xr = xr_flat[c_base + k];
                            let xi = xi_flat[c_base + k];
                            loc_r[r_base + k] += ar * xr - ai * xi;
                            loc_i[r_base + k] += ar * xi + ai * xr;
                        }
                        // Mirrored lower contribution (A^T == A, NO conjugation!): y[c] += A[r,c] * x[r]
                        if c != r {
                            for k in 0..nrhs {
                                let xr = xr_flat[r_base + k];
                                let xi = xi_flat[r_base + k];
                                loc_r[c_base + k] += ar * xr - ai * xi;
                                loc_i[c_base + k] += ar * xi + ai * xr;
                            }
                        }
                    }
                }
                (loc_r, loc_i)
            })
            .collect();

        // Deterministic ordered reduction across threads
        let mut out_r = vec![0.0f64; n * nrhs];
        let mut out_i = vec![0.0f64; n * nrhs];
        for (lr, li) in partials {
            for idx in 0..out_r.len() {
                out_r[idx] += lr[idx];
                out_i[idx] += li[idx];
            }
        }
        (out_r, out_i)
    });

    Ok((
        PyArray1::from_vec(py, y_re).reshape([n, nrhs])?,
        PyArray1::from_vec(py, y_im).reshape([n, nrhs])?,
    ))
}

/// Non-conjugate bilinear complex inner product `sum_i a[i] * b[i]` (Iron Rule 1: NO conjugation!).
#[inline]
pub fn bilinear_dot_scalar(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    let mut sre = 0.0f64;
    let mut sim = 0.0f64;
    for i in 0..ar.len() {
        let a_r = ar[i];
        let a_i = ai[i];
        let b_r = br[i];
        let b_i = bi[i];
        sre += a_r * b_r - a_i * b_i;
        sim += a_r * b_i + a_i * b_r;
    }
    (sre, sim)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bilinear_dot_avx2(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = ar.len();
    let mut v_re = _mm256_setzero_pd();
    let mut v_im = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= n {
        let a_r = _mm256_loadu_pd(ar.as_ptr().add(i));
        let a_i = _mm256_loadu_pd(ai.as_ptr().add(i));
        let b_r = _mm256_loadu_pd(br.as_ptr().add(i));
        let b_i = _mm256_loadu_pd(bi.as_ptr().add(i));
        v_re = _mm256_fmadd_pd(a_r, b_r, v_re);
        v_re = _mm256_fnmadd_pd(a_i, b_i, v_re);
        v_im = _mm256_fmadd_pd(a_r, b_i, v_im);
        v_im = _mm256_fmadd_pd(a_i, b_r, v_im);
        i += 4;
    }
    let mut tmp_r = [0.0f64; 4];
    let mut tmp_i = [0.0f64; 4];
    _mm256_storeu_pd(tmp_r.as_mut_ptr(), v_re);
    _mm256_storeu_pd(tmp_i.as_mut_ptr(), v_im);
    let mut sre = tmp_r[0] + tmp_r[1] + tmp_r[2] + tmp_r[3];
    let mut sim = tmp_i[0] + tmp_i[1] + tmp_i[2] + tmp_i[3];
    while i < n {
        sre += ar[i] * br[i] - ai[i] * bi[i];
        sim += ar[i] * bi[i] + ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn bilinear_dot_avx512(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = ar.len();
    let mut v_re = _mm512_setzero_pd();
    let mut v_im = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let a_r = _mm512_loadu_pd(ar.as_ptr().add(i));
        let a_i = _mm512_loadu_pd(ai.as_ptr().add(i));
        let b_r = _mm512_loadu_pd(br.as_ptr().add(i));
        let b_i = _mm512_loadu_pd(bi.as_ptr().add(i));
        v_re = _mm512_fmadd_pd(a_r, b_r, v_re);
        v_re = _mm512_fnmadd_pd(a_i, b_i, v_re);
        v_im = _mm512_fmadd_pd(a_r, b_i, v_im);
        v_im = _mm512_fmadd_pd(a_i, b_r, v_im);
        i += 8;
    }
    let mut sre = _mm512_reduce_add_pd(v_re);
    let mut sim = _mm512_reduce_add_pd(v_im);
    while i < n {
        sre += ar[i] * br[i] - ai[i] * bi[i];
        sim += ar[i] * bi[i] + ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bilinear_dot_neon(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64]) -> (f64, f64) {
    use std::arch::aarch64::*;
    let n = ar.len();
    let mut v_re = vdupq_n_f64(0.0);
    let mut v_im = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 2 <= n {
        let a_r = vld1q_f64(ar.as_ptr().add(i));
        let a_i = vld1q_f64(ai.as_ptr().add(i));
        let b_r = vld1q_f64(br.as_ptr().add(i));
        let b_i = vld1q_f64(bi.as_ptr().add(i));
        v_re = vfmaq_f64(v_re, a_r, b_r);
        v_re = vfmsq_f64(v_re, a_i, b_i);
        v_im = vfmaq_f64(v_im, a_r, b_i);
        v_im = vfmaq_f64(v_im, a_i, b_r);
        i += 2;
    }
    let mut sre = vaddvq_f64(v_re);
    let mut sim = vaddvq_f64(v_im);
    while i < n {
        sre += ar[i] * br[i] - ai[i] * bi[i];
        sim += ar[i] * bi[i] + ai[i] * br[i];
        i += 1;
    }
    (sre, sim)
}

/// Runtime-dispatched non-conjugate bilinear inner product `a^T b` (Iron Rule 1).
#[inline]
pub fn bilinear_dot_dispatch(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    force_scalar: bool,
) -> (f64, f64) {
    if !force_scalar {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                return unsafe { bilinear_dot_avx512(ar, ai, br, bi) };
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { bilinear_dot_avx2(ar, ai, br, bi) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { bilinear_dot_neon(ar, ai, br, bi) };
        }
    }
    bilinear_dot_scalar(ar, ai, br, bi)
}

/// Single-pass fused upper-SymCSR SpMM + residual + Dual-Absolute Gate kernel (Iron Rules 1 & 2).
///
/// Computes in a single pass over upper-triangular `A` (`A^T == A`):
/// - `AX = A X`
/// - `R = B - A X`
/// - Hermitian field residual norms `||r_j||_2`, `||b_j||_2`, `||r_j||_2 / ||b_j||_2`
/// - STRICTLY NON-CONJUGATE bilinear Roussopoulos correction matrix `V_{m, j} = y_m^T r_j`
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fused_sym_csr_spmm_residual_dualgate_soa<'py>(
    py: Python<'py>,
    indptr_u: PyReadonlyArray1<'py, i64>,
    indices_u: PyReadonlyArray1<'py, i64>,
    val_re_u: PyReadonlyArray1<'py, f64>,
    val_im_u: PyReadonlyArray1<'py, f64>,
    x_re: PyReadonlyArray2<'py, f64>,
    x_im: PyReadonlyArray2<'py, f64>,
    b_re: PyReadonlyArray2<'py, f64>,
    b_im: PyReadonlyArray2<'py, f64>,
    y_re: PyReadonlyArray2<'py, f64>,
    y_im: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ip = indptr_u.as_slice()?;
    let ix = indices_u.as_slice()?;
    let vr = val_re_u.as_slice()?;
    let vi = val_im_u.as_slice()?;
    let n = ip.len().saturating_sub(1);

    let xr_arr = x_re.as_array();
    let xi_arr = x_im.as_array();
    let br_arr = b_re.as_array();
    let bi_arr = b_im.as_array();
    let yr_arr = y_re.as_array();
    let yi_arr = y_im.as_array();
    let nrhs = xr_arr.ncols();
    let nobs = yr_arr.ncols();

    if xr_arr.nrows() != n
        || xi_arr.shape() != xr_arr.shape()
        || br_arr.shape() != xr_arr.shape()
        || bi_arr.shape() != xr_arr.shape()
        || yr_arr.nrows() != n
        || yi_arr.shape() != yr_arr.shape()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in fused_sym_csr_spmm_residual_dualgate_soa",
        ));
    }

    let xr_flat: Vec<f64> = xr_arr.iter().copied().collect();
    let xi_flat: Vec<f64> = xi_arr.iter().copied().collect();
    let br_flat: Vec<f64> = br_arr.iter().copied().collect();
    let bi_flat: Vec<f64> = bi_arr.iter().copied().collect();
    let yr_flat: Vec<f64> = yr_arr.iter().copied().collect();
    let yi_flat: Vec<f64> = yi_arr.iter().copied().collect();

    let (ax_re, ax_im, r_re, r_im, res_norms, b_norms, rel_res_norms, var_re, var_im) =
        py.allow_threads(|| {
            // Single pass over upper-triangular SymCSR into thread-local buffers
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_rows = n.div_ceil(n_threads).max(1);
            let partials: Vec<(Vec<f64>, Vec<f64>)> = (0..n_threads)
                .into_par_iter()
                .map(|tid| {
                    let r0 = tid * chunk_rows;
                    let r1 = ((tid + 1) * chunk_rows).min(n);
                    let mut loc_r = vec![0.0f64; n * nrhs];
                    let mut loc_i = vec![0.0f64; n * nrhs];
                    for r in r0..r1 {
                        let start = ip[r] as usize;
                        let end = ip[r + 1] as usize;
                        let r_base = r * nrhs;
                        for idx in start..end {
                            let c = ix[idx] as usize;
                            let ar = vr[idx];
                            let ai = vi[idx];
                            let c_base = c * nrhs;
                            for k in 0..nrhs {
                                let xr = xr_flat[c_base + k];
                                let xi = xi_flat[c_base + k];
                                loc_r[r_base + k] += ar * xr - ai * xi;
                                loc_i[r_base + k] += ar * xi + ai * xr;
                            }
                            if c != r {
                                for k in 0..nrhs {
                                    let xr = xr_flat[r_base + k];
                                    let xi = xi_flat[r_base + k];
                                    loc_r[c_base + k] += ar * xr - ai * xi;
                                    loc_i[c_base + k] += ar * xi + ai * xr;
                                }
                            }
                        }
                    }
                    (loc_r, loc_i)
                })
                .collect();

            // Fused reduction: compute AX, R = B - AX, ||r_j||_2, ||b_j||_2, and y_m^T r_j in ONE pass!
            let mut ax_r = vec![0.0f64; n * nrhs];
            let mut ax_i = vec![0.0f64; n * nrhs];
            let mut res_r = vec![0.0f64; n * nrhs];
            let mut res_i = vec![0.0f64; n * nrhs];
            let mut r_sq = vec![0.0f64; nrhs];
            let mut b_sq = vec![0.0f64; nrhs];
            let mut v_re = vec![0.0f64; nobs * nrhs];
            let mut v_im = vec![0.0f64; nobs * nrhs];

            for i in 0..n {
                let row_x = i * nrhs;
                let row_y = i * nobs;
                for k in 0..nrhs {
                    let idx = row_x + k;
                    let mut sr = 0.0f64;
                    let mut si = 0.0f64;
                    for (lr, li) in &partials {
                        sr += lr[idx];
                        si += li[idx];
                    }
                    ax_r[idx] = sr;
                    ax_i[idx] = si;
                    let br = br_flat[idx];
                    let bi = bi_flat[idx];
                    let rr = br - sr;
                    let ri = bi - si;
                    res_r[idx] = rr;
                    res_i[idx] = ri;
                    r_sq[k] += rr * rr + ri * ri;
                    b_sq[k] += br * br + bi * bi;

                    // STRICT non-conjugate bilinear y_m^T r_k (Iron Rule 1!)
                    for m in 0..nobs {
                        let yr = yr_flat[row_y + m];
                        let yi = yi_flat[row_y + m];
                        let vm = m * nrhs + k;
                        v_re[vm] += yr * rr - yi * ri;
                        v_im[vm] += yr * ri + yi * rr;
                    }
                }
            }

            let res_norms: Vec<f64> = r_sq.iter().map(|&v| v.sqrt()).collect();
            let b_norms: Vec<f64> = b_sq.iter().map(|&v| v.sqrt()).collect();
            let rel_res: Vec<f64> = res_norms
                .iter()
                .zip(b_norms.iter())
                .map(|(&rn, &bn)| if bn > 0.0 { rn / bn } else { rn })
                .collect();

            (ax_r, ax_i, res_r, res_i, res_norms, b_norms, rel_res, v_re, v_im)
        });

    let out = PyDict::new(py);
    out.set_item("ax_re", PyArray1::from_vec(py, ax_re).reshape([n, nrhs])?)?;
    out.set_item("ax_im", PyArray1::from_vec(py, ax_im).reshape([n, nrhs])?)?;
    out.set_item("r_re", PyArray1::from_vec(py, r_re).reshape([n, nrhs])?)?;
    out.set_item("r_im", PyArray1::from_vec(py, r_im).reshape([n, nrhs])?)?;
    out.set_item("res_norms", PyArray1::from_vec(py, res_norms))?;
    out.set_item("b_norms", PyArray1::from_vec(py, b_norms))?;
    out.set_item("rel_res_norms", PyArray1::from_vec(py, rel_res_norms))?;
    out.set_item("var_re", PyArray1::from_vec(py, var_re).reshape([nobs, nrhs])?)?;
    out.set_item("var_im", PyArray1::from_vec(py, var_im).reshape([nobs, nrhs])?)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_matches_scalar_exact() {
        let n = 137;
        let ar: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13).sin()).collect();
        let ai: Vec<f64> = (0..n).map(|i| (i as f64 * 0.29).cos()).collect();
        let br: Vec<f64> = (0..n).map(|i| (i as f64 * 0.17).cos()).collect();
        let bi: Vec<f64> = (0..n).map(|i| (i as f64 * 0.31).sin()).collect();
        let (sr, si) = hermitian_dot_dispatch(&ar, &ai, &br, &bi, true);
        let (vr, vi) = hermitian_dot_dispatch(&ar, &ai, &br, &bi, false);
        assert!((sr - vr).abs() <= 1e-12);
        assert!((si - vi).abs() <= 1e-12);

        let mut xrs = br.clone();
        let mut xis = bi.clone();
        let mut xrv = br.clone();
        let mut xiv = bi.clone();
        axpy_subtract_dispatch(&mut xrs, &mut xis, &ar, &ai, 0.7, -0.4, true);
        axpy_subtract_dispatch(&mut xrv, &mut xiv, &ar, &ai, 0.7, -0.4, false);
        for i in 0..n {
            assert!((xrs[i] - xrv[i]).abs() <= 1e-14);
            assert!((xis[i] - xiv[i]).abs() <= 1e-14);
        }

        // Verify non-conjugate bilinear dot SIMD == scalar and != Hermitian dot
        let (bsr, bsi) = bilinear_dot_dispatch(&ar, &ai, &br, &bi, true);
        let (bvr, bvi) = bilinear_dot_dispatch(&ar, &ai, &br, &bi, false);
        assert!((bsr - bvr).abs() <= 1e-12);
        assert!((bsi - bvi).abs() <= 1e-12);
        assert!((bsr - sr).abs() > 1.0, "bilinear must NOT conjugate");
    }
}
