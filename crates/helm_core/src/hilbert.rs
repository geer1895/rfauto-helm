//! 3D Hilbert-curve cache-aware element and DOF reordering.
//!
//! Uses Skilling's bit-level 3D Hilbert transpose (21 bits per axis -> 63-bit key)
//! for deterministic, cache-friendly mesh/DOF permutations.

use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

const HILBERT_BITS: u32 = 21;

/// Compute a 63-bit 3D Hilbert curve index for quantized coordinates in `[0, 2^21 - 1]`.
pub fn hilbert_key_3d(x: u32, y: u32, z: u32) -> u64 {
    let mut coords = [x, y, z];
    let n: u32 = 1 << HILBERT_BITS;

    // Skilling's inverse Gray-code rotation transform (axes -> transposed Hilbert bits)
    let mut q: u32 = n >> 1;
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if (coords[i] & q) != 0 {
                coords[0] ^= p;
            } else {
                let t = (coords[0] ^ coords[i]) & p;
                coords[0] ^= t;
                coords[i] ^= t;
            }
        }
        q >>= 1;
    }

    // Gray encode
    for i in 1..3 {
        coords[i] ^= coords[i - 1];
    }
    let mut t: u32 = 0;
    let mut q2: u32 = n >> 1;
    while q2 > 1 {
        if (coords[2] & q2) != 0 {
            t ^= q2 - 1;
        }
        q2 >>= 1;
    }
    for c in &mut coords {
        *c ^= t;
    }

    // Interleave 21 bits per coordinate into a 63-bit Morton-ordered Hilbert key
    let mut key: u64 = 0;
    for bit in (0..HILBERT_BITS).rev() {
        key = (key << 3)
            | ((((coords[0] >> bit) & 1) as u64) << 2)
            | ((((coords[1] >> bit) & 1) as u64) << 1)
            | (((coords[2] >> bit) & 1) as u64);
    }
    key
}

/// Return permutation indices ordering 3D points along a Hilbert space-filling curve.
///
/// Ties are broken deterministically by original index.
pub fn hilbert_order_points_rs(coords: &[[f64; 3]]) -> Vec<usize> {
    let n = coords.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for p in coords {
        for d in 0..3 {
            if !p[d].is_finite() {
                continue;
            }
            if p[d] < min_c[d] {
                min_c[d] = p[d];
            }
            if p[d] > max_c[d] {
                max_c[d] = p[d];
            }
        }
    }
    for d in 0..3 {
        if !min_c[d].is_finite() || !max_c[d].is_finite() {
            min_c[d] = 0.0;
            max_c[d] = 1.0;
        }
    }

    let max_coord = ((1u64 << HILBERT_BITS) - 1) as f64;
    let extent = [
        (max_c[0] - min_c[0]).max(1e-30),
        (max_c[1] - min_c[1]).max(1e-30),
        (max_c[2] - min_c[2]).max(1e-30),
    ];

    let mut keys: Vec<(u64, usize)> = coords
        .par_iter()
        .enumerate()
        .map(|(idx, p)| {
            let norm_q = |val: f64, lo: f64, ext: f64| -> u32 {
                if !val.is_finite() {
                    return 0;
                }
                let t = ((val - lo) / ext).clamp(0.0, 1.0);
                (t * max_coord).round() as u32
            };
            let qx = norm_q(p[0], min_c[0], extent[0]);
            let qy = norm_q(p[1], min_c[1], extent[1]);
            let qz = norm_q(p[2], min_c[2], extent[2]);
            (hilbert_key_3d(qx, qy, qz), idx)
        })
        .collect();

    keys.par_sort_unstable_by_key(|&(k, idx)| (k, idx));
    keys.into_iter().map(|(_, idx)| idx).collect()
}

/// PyO3 binding: compute 3D Hilbert permutation for an `(N, 3)` float64 array.
#[pyfunction]
pub fn hilbert_order_points<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let view = coords.as_array();
    if view.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "coords must have shape (N, 3), got ({}, {})",
            view.nrows(),
            view.ncols()
        )));
    }
    if view.iter().any(|x| !x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coords must contain only finite floating-point values",
        ));
    }
    let pts: Vec<[f64; 3]> = (0..view.nrows())
        .map(|i| [view[[i, 0]], view[[i, 1]], view[[i, 2]]])
        .collect();
    let order = py.allow_threads(|| hilbert_order_points_rs(&pts));
    let out: Vec<i64> = order.into_iter().map(|v| v as i64).collect();
    Ok(PyArray1::from_vec(py, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hilbert_bijection_and_determinism() {
        let mut pts = Vec::new();
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    pts.push([x as f64, y as f64, z as f64]);
                }
            }
        }
        let o1 = hilbert_order_points_rs(&pts);
        let o2 = hilbert_order_points_rs(&pts);
        assert_eq!(o1, o2);
        let mut sorted = o1.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn test_hilbert_improves_or_matches_locality() {
        let mut pts = Vec::new();
        for i in 0..512 {
            // Interleaved bad ordering
            let idx = (i * 73) % 512;
            let x = (idx % 8) as f64;
            let y = ((idx / 8) % 8) as f64;
            let z = (idx / 64) as f64;
            pts.push([x, y, z]);
        }
        let order = hilbert_order_points_rs(&pts);
        let dist = |ord: &[usize]| -> f64 {
            ord.windows(2)
                .map(|w| {
                    let a = pts[w[0]];
                    let b = pts[w[1]];
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    let dz = a[2] - b[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .sum()
        };
        let nat: Vec<usize> = (0..512).collect();
        assert!(dist(&order) < dist(&nat) * 0.5);
    }
}
