//! Deterministic Gather-by-DOF incidence map (zero FP64 atomics).
//!
//! Guarantees:
//! - Gather-by-DOF incidence lists are strictly sorted by ascending `elem_id` so parallel
//!   `rayon` assembly produces bit-for-bit identical output across runs.

/// CSR-like Gather-by-DOF incidence map pointing each DOF to `(elem_id, local_pos)` pairs.
#[derive(Debug, Clone)]
pub struct GatherByDofMap {
    pub dof_ptr: Vec<usize>,
    pub elem_ids: Vec<usize>,
    pub local_pos: Vec<usize>,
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
            assert!(
                d < n_dofs,
                "build_gather_by_dof_map_rs: elem_dofs[{e}, {l}]={d} >= n_dofs ({n_dofs})"
            );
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
