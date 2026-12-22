//! Deterministic graph coloring & Gather-by-DOF map (zero FP64 atomics).
//!
//! Guarantees:
//! - Every color bucket contains elements with mutually disjoint DOF sets.
//! - Gather-by-DOF incidence lists are strictly sorted by ascending `elem_id` so parallel
//!   `rayon` assembly produces bit-for-bit identical output across runs.

use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// CSR-like Gather-by-DOF incidence map pointing each DOF to `(elem_id, local_pos)` pairs.
#[derive(Debug, Clone)]
pub struct GatherByDofMap {
    pub dof_ptr: Vec<usize>,
    pub elem_ids: Vec<usize>,
    pub local_pos: Vec<usize>,
}

/// Result of deterministic greedy conflict-free element graph coloring.
#[derive(Debug, Clone)]
pub struct ColoringResult {
    pub color_ids: Vec<usize>,
    pub color_offsets: Vec<usize>,
    pub colored_elems: Vec<usize>,
}

/// Build a deterministic Gather-by-DOF map with incidence lists sorted by ascending `elem_id`.
pub fn build_gather_by_dof_map_rs(
    elem_dofs: &[usize],
    n_elems: usize,
    dofs_per_elem: usize,
    n_dofs: usize,
) -> GatherByDofMap {
    let mut counts = vec![0usize; n_dofs];
    for e in 0..n_elems {
        let base = e * dofs_per_elem;
        for l in 0..dofs_per_elem {
            let d = elem_dofs[base + l];
            counts[d] += 1;
        }
    }

    let mut dof_ptr = vec![0usize; n_dofs + 1];
    for d in 0..n_dofs {
        dof_ptr[d + 1] = dof_ptr[d] + counts[d];
    }

    let total = dof_ptr[n_dofs];
    let mut elem_ids = vec![0usize; total];
    let mut local_pos = vec![0usize; total];
    let mut cursor = dof_ptr[..n_dofs].to_vec();

    // Iterating `e` in ascending order guarantees ascending `elem_id` inside every DOF bucket.
    for e in 0..n_elems {
        let base = e * dofs_per_elem;
        for l in 0..dofs_per_elem {
            let d = elem_dofs[base + l];
            let slot = cursor[d];
            elem_ids[slot] = e;
            local_pos[slot] = l;
            cursor[d] = slot + 1;
        }
    }

    GatherByDofMap {
        dof_ptr,
        elem_ids,
        local_pos,
    }
}

/// Deterministic greedy graph coloring ensuring no two elements in the same color share a DOF.
pub fn color_elements_rs(
    elem_dofs: &[usize],
    n_elems: usize,
    dofs_per_elem: usize,
    n_dofs: usize,
) -> ColoringResult {
    let gather = build_gather_by_dof_map_rs(elem_dofs, n_elems, dofs_per_elem, n_dofs);
    let mut color_ids = vec![usize::MAX; n_elems];
    let mut used_stamp = vec![0usize; 64];
    let mut n_colors = 0usize;

    for e in 0..n_elems {
        let stamp = e + 1;
        let base = e * dofs_per_elem;
        for l in 0..dofs_per_elem {
            let d = elem_dofs[base + l];
            let start = gather.dof_ptr[d];
            let end = gather.dof_ptr[d + 1];
            for &nbr in &gather.elem_ids[start..end] {
                if nbr == e {
                    continue;
                }
                let c = color_ids[nbr];
                if c != usize::MAX {
                    if c >= used_stamp.len() {
                        used_stamp.resize(c + 16, 0);
                    }
                    used_stamp[c] = stamp;
                }
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        color_ids[e] = chosen;
        if chosen + 1 > n_colors {
            n_colors = chosen + 1;
        }
    }

    let mut color_counts = vec![0usize; n_colors];
    for &c in &color_ids {
        color_counts[c] += 1;
    }
    let mut color_offsets = vec![0usize; n_colors + 1];
    for c in 0..n_colors {
        color_offsets[c + 1] = color_offsets[c] + color_counts[c];
    }
    let mut colored_elems = vec![0usize; n_elems];
    let mut cursor = color_offsets[..n_colors].to_vec();
    for (e, &c) in color_ids.iter().enumerate() {
        let slot = cursor[c];
        colored_elems[slot] = e;
        cursor[c] = slot + 1;
    }

    ColoringResult {
        color_ids,
        color_offsets,
        colored_elems,
    }
}

/// PyO3 binding: return `(dof_ptr, elem_ids, local_pos)` for Gather-by-DOF assembly.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn build_gather_by_dof_map<'py>(
    py: Python<'py>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    n_dofs: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let view = elem_dofs.as_array();
    let n_elems = view.nrows();
    let dpe = view.ncols();
    let mut flat = Vec::with_capacity(n_elems * dpe);
    for e in 0..n_elems {
        for l in 0..dpe {
            let v = view[[e, l]];
            if v < 0 || (v as usize) >= n_dofs {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "elem_dofs[{e}, {l}]={v} out of bounds for n_dofs={n_dofs}"
                )));
            }
            flat.push(v as usize);
        }
    }
    let g = py.allow_threads(|| build_gather_by_dof_map_rs(&flat, n_elems, dpe, n_dofs));
    Ok((
        PyArray1::from_vec(py, g.dof_ptr.into_iter().map(|v| v as i64).collect()),
        PyArray1::from_vec(py, g.elem_ids.into_iter().map(|v| v as i64).collect()),
        PyArray1::from_vec(py, g.local_pos.into_iter().map(|v| v as i64).collect()),
    ))
}

/// PyO3 binding: return `(color_ids, color_offsets, colored_elems)` conflict-free coloring.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn color_elements<'py>(
    py: Python<'py>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    n_dofs: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let view = elem_dofs.as_array();
    let n_elems = view.nrows();
    let dpe = view.ncols();
    let mut flat = Vec::with_capacity(n_elems * dpe);
    for e in 0..n_elems {
        for l in 0..dpe {
            let v = view[[e, l]];
            if v < 0 || (v as usize) >= n_dofs {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "elem_dofs[{e}, {l}]={v} out of bounds for n_dofs={n_dofs}"
                )));
            }
            flat.push(v as usize);
        }
    }
    let res = py.allow_threads(|| color_elements_rs(&flat, n_elems, dpe, n_dofs));
    Ok((
        PyArray1::from_vec(py, res.color_ids.into_iter().map(|v| v as i64).collect()),
        PyArray1::from_vec(py, res.color_offsets.into_iter().map(|v| v as i64).collect()),
        PyArray1::from_vec(py, res.colored_elems.into_iter().map(|v| v as i64).collect()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_coloring_conflict_free_and_deterministic() {
        let elem_dofs = vec![0, 1, 2, 1, 2, 3, 2, 3, 4, 4, 5, 6];
        let r1 = color_elements_rs(&elem_dofs, 4, 3, 7);
        let r2 = color_elements_rs(&elem_dofs, 4, 3, 7);
        assert_eq!(r1.color_ids, r2.color_ids);
        assert_eq!(r1.color_offsets, r2.color_offsets);
        assert_eq!(r1.colored_elems, r2.colored_elems);

        let n_colors = r1.color_offsets.len() - 1;
        for c in 0..n_colors {
            let mut seen = HashSet::new();
            for &e in &r1.colored_elems[r1.color_offsets[c]..r1.color_offsets[c + 1]] {
                for l in 0..3 {
                    let d = elem_dofs[e * 3 + l];
                    assert!(seen.insert(d), "conflict on DOF {d} in color {c}");
                }
            }
        }
    }
}
