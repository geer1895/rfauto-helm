//! Clean-room pure-Rust 3D conforming Red-Green tetrahedral mesh refinement (Bey 1995).
//!
//! Guarantees on arbitrary unstructured tetrahedral meshes:
//! - Finite guaranteed closure termination (strict monotone edge-split fixed point);
//! - Zero hanging nodes (every interior face is either untouched, 1-edge bisected, or 4-way split,
//!   shared identically by both adjacent tetrahedra);
//! - Strictly positive Jacobian orientation on every output tetrahedron;
//! - Exact volume & boundary-area conservation and tag inheritance (`tet_tags`, `tri_tags`);
//! - Bounded element aspect ratio via shortest interior octahedron diagonal selection.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

const LOCAL_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const LOCAL_FACES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

#[inline]
fn edge_key(a: i64, b: i64) -> (i64, i64) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn signed_vol6(v: &[[f64; 3]], a: i64, b: i64, c: i64, d: i64) -> f64 {
    let pa = v[a as usize];
    let pb = v[b as usize];
    let pc = v[c as usize];
    let pd = v[d as usize];
    let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let e3 = [pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2]];
    e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
        - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
        + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
}

#[inline]
fn dist_sq(v: &[[f64; 3]], a: i64, b: i64) -> f64 {
    let pa = v[a as usize];
    let pb = v[b as usize];
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let dz = pb[2] - pa[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_oriented(
    out_tets: &mut Vec<[i64; 4]>,
    out_tags: &mut Vec<i64>,
    verts: &[[f64; 3]],
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    tag: i64,
) {
    if signed_vol6(verts, a, b, c, d) >= 0.0 {
        out_tets.push([a, b, c, d]);
    } else {
        out_tets.push([a, b, d, c]);
    }
    out_tags.push(tag);
}

#[inline]
fn opposite_edge(loc_e: usize) -> (usize, usize) {
    match loc_e {
        0 => (2, 3), // opp (0,1)
        1 => (1, 3), // opp (0,2)
        2 => (1, 2), // opp (0,3)
        3 => (0, 3), // opp (1,2)
        4 => (0, 2), // opp (1,3)
        _ => (0, 1), // opp (2,3)
    }
}

#[inline]
fn is_valid_green_mask(mask: u8) -> bool {
    // 0 edges, 1 edge, 2 opposite edges, 1 complete face (3 edges), or all 6 (red)
    let cnt = mask.count_ones();
    if cnt == 0 || cnt == 1 || cnt == 6 {
        return true;
    }
    if cnt == 2 {
        // Opposite pairs: (0,5)=0b100001, (1,4)=0b010010, (2,3)=0b001100
        return mask == 0b10_0001 || mask == 0b01_0010 || mask == 0b00_1100;
    }
    if cnt == 3 {
        // Complete face edge masks:
        // face (0,1,2): edges 0,1,3 -> 0b001011
        // face (0,1,3): edges 0,2,4 -> 0b010101
        // face (0,2,3): edges 1,2,5 -> 0b100110
        // face (1,2,3): edges 3,4,5 -> 0b111000
        return mask == 0b00_1011
            || mask == 0b01_0101
            || mask == 0b10_0110
            || mask == 0b11_1000;
    }
    false
}

#[inline]
fn tet_edge_mask(tet: [i64; 4], midpoints: &HashMap<(i64, i64), i64>) -> u8 {
    let mut mask = 0u8;
    for (le, &(a, b)) in LOCAL_EDGES.iter().enumerate() {
        if midpoints.contains_key(&edge_key(tet[a], tet[b])) {
            mask |= 1u8 << le;
        }
    }
    mask
}

pub type RefinedTetMesh = (
    Vec<[f64; 3]>,
    Vec<[i64; 4]>,
    Vec<i64>,
    Vec<[i64; 3]>,
    Vec<i64>,
);

/// Core pure-Rust conforming 3D Red-Green refinement returning
/// `(new_verts, new_tets, new_tet_tags, new_tris, new_tri_tags)`.
pub fn refine_tet_mesh_nvb_core(
    vertices: &[[f64; 3]],
    tets: &[[i64; 4]],
    tet_tags: &[i64],
    tris: &[[i64; 3]],
    tri_tags: &[i64],
    marked_tets: &[bool],
) -> RefinedTetMesh {
    let mut split_map: HashMap<(i64, i64), i64> = HashMap::new();
    let mut new_verts: Vec<[f64; 3]> = vertices.to_vec();

    // 1. Seed all 6 edges of every marked tetrahedron
    for (e, &m) in marked_tets.iter().enumerate() {
        if !m || e >= tets.len() {
            continue;
        }
        let nd = tets[e];
        for &(a, b) in &LOCAL_EDGES {
            split_map.entry(edge_key(nd[a], nd[b])).or_insert(-1);
        }
    }

    if split_map.is_empty() {
        return (
            new_verts,
            tets.to_vec(),
            tet_tags.to_vec(),
            tris.to_vec(),
            tri_tags.to_vec(),
        );
    }

    // 2. Monotone closure: upgrade invalid partial-split tets to Red (all 6 edges)
    loop {
        let mut changed = false;
        for &nd in tets {
            let mask = tet_edge_mask(nd, &split_map);
            if !is_valid_green_mask(mask) {
                for &(a, b) in &LOCAL_EDGES {
                    let k = edge_key(nd[a], nd[b]);
                    if let std::collections::hash_map::Entry::Vacant(en) = split_map.entry(k) {
                        en.insert(-1);
                        changed = true;
                    }
                }
            }
        }
        // Also ensure no boundary triangle has exactly 2 split edges
        for &tri in tris {
            let e0 = edge_key(tri[0], tri[1]);
            let e1 = edge_key(tri[1], tri[2]);
            let e2 = edge_key(tri[2], tri[0]);
            let c = (split_map.contains_key(&e0) as u8)
                + (split_map.contains_key(&e1) as u8)
                + (split_map.contains_key(&e2) as u8);
            if c == 2 {
                for k in [e0, e1, e2] {
                    if let std::collections::hash_map::Entry::Vacant(en) = split_map.entry(k) {
                        en.insert(-1);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Allocate deterministic midpoint vertex indices (sorted keys for reproducibility)
    let mut keys: Vec<(i64, i64)> = split_map.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let pa = vertices[k.0 as usize];
        let pb = vertices[k.1 as usize];
        let mid_id = new_verts.len() as i64;
        new_verts.push([
            0.5 * (pa[0] + pb[0]),
            0.5 * (pa[1] + pb[1]),
            0.5 * (pa[2] + pb[2]),
        ]);
        split_map.insert(k, mid_id);
    }

    // 4. Subdivide every tetrahedron according to its exact valid closure mask
    let mut out_tets: Vec<[i64; 4]> = Vec::with_capacity(tets.len() * 2);
    let mut out_tet_tags: Vec<i64> = Vec::with_capacity(tets.len() * 2);

    for (e, &nd) in tets.iter().enumerate() {
        let tag = tet_tags[e];
        let mask = tet_edge_mask(nd, &split_map);
        let cnt = mask.count_ones();
        if cnt == 0 {
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, nd[0], nd[1], nd[2], nd[3], tag);
        } else if cnt == 1 {
            let le = mask.trailing_zeros() as usize;
            let (a, b) = LOCAL_EDGES[le];
            let (c, d) = opposite_edge(le);
            let m = split_map[&edge_key(nd[a], nd[b])];
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, nd[a], m, nd[c], nd[d], tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m, nd[b], nd[c], nd[d], tag);
        } else if cnt == 2 {
            // Two opposite edges split -> 4 sub-tets
            let (a, b, c, d) = if mask == 0b10_0001 {
                (nd[0], nd[1], nd[2], nd[3])
            } else if mask == 0b01_0010 {
                (nd[0], nd[2], nd[1], nd[3])
            } else {
                (nd[0], nd[3], nd[1], nd[2])
            };
            let m1 = split_map[&edge_key(a, b)];
            let m2 = split_map[&edge_key(c, d)];
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, a, m1, c, m2, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, a, m1, m2, d, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m1, b, c, m2, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m1, b, m2, d, tag);
        } else if cnt == 3 {
            // Complete face split -> 4 sub-tets connecting to opposite apex d
            let (a, b, c, d) = if mask == 0b00_1011 {
                (nd[0], nd[1], nd[2], nd[3])
            } else if mask == 0b01_0101 {
                (nd[0], nd[1], nd[3], nd[2])
            } else if mask == 0b10_0110 {
                (nd[0], nd[2], nd[3], nd[1])
            } else {
                (nd[1], nd[2], nd[3], nd[0])
            };
            let mab = split_map[&edge_key(a, b)];
            let mbc = split_map[&edge_key(b, c)];
            let mca = split_map[&edge_key(c, a)];
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, a, mab, mca, d, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, b, mbc, mab, d, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, c, mca, mbc, d, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, mab, mbc, mca, d, tag);
        } else {
            // Red refinement: 4 corner tets + 4 octahedron tets via shortest interior diagonal
            let m01 = split_map[&edge_key(nd[0], nd[1])];
            let m02 = split_map[&edge_key(nd[0], nd[2])];
            let m03 = split_map[&edge_key(nd[0], nd[3])];
            let m12 = split_map[&edge_key(nd[1], nd[2])];
            let m13 = split_map[&edge_key(nd[1], nd[3])];
            let m23 = split_map[&edge_key(nd[2], nd[3])];
            // 4 corners
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, nd[0], m01, m02, m03, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m01, nd[1], m12, m13, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m02, m12, nd[2], m23, tag);
            push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m03, m13, m23, nd[3], tag);
            // Shortest interior octahedron diagonal guarantees bounded aspect ratio
            let d0 = dist_sq(&new_verts, m01, m23);
            let d1 = dist_sq(&new_verts, m02, m13);
            let d2 = dist_sq(&new_verts, m03, m12);
            if d0 <= d1 && d0 <= d2 {
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m01, m23, m02, m03, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m01, m23, m03, m13, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m01, m23, m13, m12, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m01, m23, m12, m02, tag);
            } else if d1 <= d2 {
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m02, m13, m01, m03, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m02, m13, m03, m23, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m02, m13, m23, m12, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m02, m13, m12, m01, tag);
            } else {
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m03, m12, m01, m02, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m03, m12, m02, m23, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m03, m12, m23, m13, tag);
                push_oriented(&mut out_tets, &mut out_tet_tags, &new_verts, m03, m12, m13, m01, tag);
            }
        }
    }

    // 5. Subdivide boundary triangles identically so tri tags stay 100% conforming
    let mut out_tris: Vec<[i64; 3]> = Vec::with_capacity(tris.len() * 2);
    let mut out_tri_tags: Vec<i64> = Vec::with_capacity(tris.len() * 2);
    for (ti, &tr) in tris.iter().enumerate() {
        let tag = tri_tags[ti];
        let (a, b, c) = (tr[0], tr[1], tr[2]);
        let s0 = split_map.get(&edge_key(a, b)).copied();
        let s1 = split_map.get(&edge_key(b, c)).copied();
        let s2 = split_map.get(&edge_key(c, a)).copied();
        match (s0, s1, s2) {
            (None, None, None) => {
                out_tris.push([a, b, c]);
                out_tri_tags.push(tag);
            }
            (Some(mab), None, None) => {
                out_tris.push([a, mab, c]);
                out_tris.push([mab, b, c]);
                out_tri_tags.extend([tag, tag]);
            }
            (None, Some(mbc), None) => {
                out_tris.push([b, mbc, a]);
                out_tris.push([mbc, c, a]);
                out_tri_tags.extend([tag, tag]);
            }
            (None, None, Some(mca)) => {
                out_tris.push([c, mca, b]);
                out_tris.push([mca, a, b]);
                out_tri_tags.extend([tag, tag]);
            }
            (Some(mab), Some(mbc), Some(mca)) => {
                out_tris.push([a, mab, mca]);
                out_tris.push([b, mbc, mab]);
                out_tris.push([c, mca, mbc]);
                out_tris.push([mab, mbc, mca]);
                out_tri_tags.extend([tag, tag, tag, tag]);
            }
            _ => {
                // Guaranteed unreachable after Step 2 closure
                out_tris.push([a, b, c]);
                out_tri_tags.push(tag);
            }
        }
    }

    let _ = LOCAL_FACES;
    (new_verts, out_tets, out_tet_tags, out_tris, out_tri_tags)
}

#[pyfunction]
pub fn refine_tet_mesh_nvb_rs<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tet_tags: PyReadonlyArray1<'py, i64>,
    tris: PyReadonlyArray2<'py, i64>,
    tri_tags: PyReadonlyArray1<'py, i64>,
    marked_tets: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let v_a = vertices.as_array();
    let t_a = tets.as_array();
    let tt_a = tet_tags.as_array();
    let tr_a = tris.as_array();
    let trt_a = tri_tags.as_array();
    let m_a = marked_tets.as_array();

    let n_v = v_a.nrows();
    if v_a.ncols() != 3
        || t_a.ncols() != 4
        || tr_a.ncols() != 3
        || tt_a.len() != t_a.nrows()
        || trt_a.len() != tr_a.nrows()
        || m_a.len() != t_a.nrows()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in refine_tet_mesh_nvb_rs",
        ));
    }

    let verts: Vec<[f64; 3]> = (0..n_v)
        .map(|i| [v_a[(i, 0)], v_a[(i, 1)], v_a[(i, 2)]])
        .collect();
    let mut tets_v: Vec<[i64; 4]> = Vec::with_capacity(t_a.nrows());
    for i in 0..t_a.nrows() {
        let row = [t_a[(i, 0)], t_a[(i, 1)], t_a[(i, 2)], t_a[(i, 3)]];
        if row.iter().any(|&v| v < 0 || (v as usize) >= n_v) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tets contains negative or out-of-range vertex index",
            ));
        }
        tets_v.push(row);
    }
    let ttags_v: Vec<i64> = tt_a.iter().copied().collect();
    let mut tris_v: Vec<[i64; 3]> = Vec::with_capacity(tr_a.nrows());
    for i in 0..tr_a.nrows() {
        let row = [tr_a[(i, 0)], tr_a[(i, 1)], tr_a[(i, 2)]];
        if row.iter().any(|&v| v < 0 || (v as usize) >= n_v) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tris contains negative or out-of-range vertex index",
            ));
        }
        tris_v.push(row);
    }
    let trtags_v: Vec<i64> = trt_a.iter().copied().collect();
    let marked_v: Vec<bool> = m_a.iter().copied().collect();

    let (nv, nt, ntt, ntr, ntrt) = py.allow_threads(|| {
        refine_tet_mesh_nvb_core(&verts, &tets_v, &ttags_v, &tris_v, &trtags_v, &marked_v)
    });

    let v_flat: Vec<f64> = nv.iter().flat_map(|p| *p).collect();
    let t_flat: Vec<i64> = nt.iter().flat_map(|q| *q).collect();
    let tr_flat: Vec<i64> = ntr.iter().flat_map(|q| *q).collect();

    let dict = PyDict::new(py);
    dict.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([nv.len(), 3])?)?;
    dict.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([nt.len(), 4])?)?;
    dict.set_item("tet_tags", PyArray1::from_vec(py, ntt))?;
    dict.set_item("tris", PyArray1::from_vec(py, tr_flat).reshape([ntr.len(), 3])?)?;
    dict.set_item("tri_tags", PyArray1::from_vec(py, ntrt))?;
    Ok(dict)
}
