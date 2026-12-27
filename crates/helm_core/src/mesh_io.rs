//! Gmsh `.msh` v4.1 ASCII tetrahedral mesh reader (clean-room pure Rust).

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::fs;

/// Parsed tagged tetrahedral + boundary-triangle mesh from Gmsh v4.1 ASCII `.msh`.
#[derive(Debug, Clone)]
pub struct TaggedTetMesh {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[usize; 4]>,
    pub tet_tags: Vec<i64>,
    pub tris: Vec<[usize; 3]>,
    pub tri_tags: Vec<i64>,
    pub volume_names: HashMap<i64, String>,
    pub surface_names: HashMap<i64, String>,
}

#[inline]
fn tet_signed_det(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let e3 = [v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]];
    e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
        - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
        + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
}

/// Parse a Gmsh `.msh` v4.1 ASCII buffer preserving `$PhysicalNames`, `$Entities`,
/// 4-node tetrahedra (`type 4`), and 3-node boundary triangles (`type 2`).
pub fn parse_gmsh_v41_tagged_mesh(content: &str) -> Result<TaggedTetMesh, String> {
    let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = clean.lines().map(str::trim);
    let mut node_tags: Vec<usize> = Vec::new();
    let mut coords_raw: Vec<[f64; 3]> = Vec::new();
    let mut tets_raw: Vec<([usize; 4], i64)> = Vec::new();
    let mut tris_raw: Vec<([usize; 3], i64)> = Vec::new();
    let mut volume_names: HashMap<i64, String> = HashMap::new();
    let mut surface_names: HashMap<i64, String> = HashMap::new();
    let mut surf_entity_to_phys: HashMap<i64, i64> = HashMap::new();
    let mut vol_entity_to_phys: HashMap<i64, i64> = HashMap::new();

    while let Some(line) = lines.next() {
        match line {
            "$PhysicalNames" => {
                let count_s = lines.next().ok_or("Truncated $PhysicalNames header")?;
                let count: usize = count_s
                    .parse()
                    .map_err(|e| format!("bad physical name count: {e}"))?;
                for _ in 0..count {
                    let pline = lines.next().ok_or("Truncated $PhysicalNames entry")?;
                    let pp: Vec<&str> = pline.splitn(3, char::is_whitespace).collect();
                    if pp.len() < 3 {
                        return Err(format!("Invalid $PhysicalNames line: {pline}"));
                    }
                    let dim: i32 = pp[0].parse().map_err(|e| format!("bad phys dim: {e}"))?;
                    let tag: i64 = pp[1].parse().map_err(|e| format!("bad phys tag: {e}"))?;
                    let name = pp[2].trim().trim_matches('"').to_string();
                    if dim == 2 {
                        surface_names.insert(tag, name);
                    } else if dim == 3 {
                        volume_names.insert(tag, name);
                    }
                }
            }
            "$Entities" => {
                let header = lines.next().ok_or("Truncated $Entities header")?;
                let hp: Vec<&str> = header.split_whitespace().collect();
                if hp.len() < 4 {
                    return Err(format!("Invalid $Entities header: {header}"));
                }
                let n_pts: usize = hp[0].parse().map_err(|e| format!("bad n_pts: {e}"))?;
                let n_crv: usize = hp[1].parse().map_err(|e| format!("bad n_crv: {e}"))?;
                let n_srf: usize = hp[2].parse().map_err(|e| format!("bad n_srf: {e}"))?;
                let n_vol: usize = hp[3].parse().map_err(|e| format!("bad n_vol: {e}"))?;
                for _ in 0..n_pts {
                    let _ = lines.next().ok_or("Truncated point entity")?;
                }
                for _ in 0..n_crv {
                    let _ = lines.next().ok_or("Truncated curve entity")?;
                }
                for _ in 0..n_srf {
                    let el = lines.next().ok_or("Truncated surface entity")?;
                    let ep: Vec<&str> = el.split_whitespace().collect();
                    if ep.len() >= 8 {
                        let etag: i64 = ep[0].parse().map_err(|e| format!("bad srf tag: {e}"))?;
                        let n_ptag: usize = ep[7].parse().map_err(|e| format!("bad n_ptag: {e}"))?;
                        if n_ptag > 0 && ep.len() >= 9 {
                            let ptag: i64 = ep[8].parse().map_err(|e| format!("bad ptag: {e}"))?;
                            surf_entity_to_phys.insert(etag, ptag);
                        }
                    }
                }
                for _ in 0..n_vol {
                    let el = lines.next().ok_or("Truncated volume entity")?;
                    let ep: Vec<&str> = el.split_whitespace().collect();
                    if ep.len() >= 8 {
                        let etag: i64 = ep[0].parse().map_err(|e| format!("bad vol tag: {e}"))?;
                        let n_ptag: usize = ep[7].parse().map_err(|e| format!("bad n_ptag: {e}"))?;
                        if n_ptag > 0 && ep.len() >= 9 {
                            let ptag: i64 = ep[8].parse().map_err(|e| format!("bad ptag: {e}"))?;
                            vol_entity_to_phys.insert(etag, ptag);
                        }
                    }
                }
            }
            "$Nodes" => {
                let header = lines.next().ok_or("Truncated $Nodes header")?;
                let hp: Vec<&str> = header.split_whitespace().collect();
                if hp.len() < 4 {
                    return Err(format!("Invalid $Nodes header: {header}"));
                }
                let num_blocks: usize = hp[0].parse().map_err(|e| format!("bad numBlocks: {e}"))?;
                let total_nodes: usize = hp[1].parse().map_err(|e| format!("bad numNodes: {e}"))?;
                node_tags.reserve(total_nodes);
                coords_raw.reserve(total_nodes);

                for _ in 0..num_blocks {
                    let bh = lines.next().ok_or("Truncated $Nodes block header")?;
                    let bp: Vec<&str> = bh.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(format!("Invalid $Nodes block header: {bh}"));
                    }
                    let count: usize = bp[3].parse().map_err(|e| format!("bad node count: {e}"))?;
                    for _ in 0..count {
                        let tline = lines.next().ok_or("Truncated node tag")?;
                        let tag: usize = tline.parse().map_err(|e| format!("bad node tag: {e}"))?;
                        node_tags.push(tag);
                    }
                    for _ in 0..count {
                        let cline = lines.next().ok_or("Truncated node coordinates")?;
                        let cp: Vec<&str> = cline.split_whitespace().collect();
                        if cp.len() < 3 {
                            return Err(format!("Invalid node coordinate line: {cline}"));
                        }
                        let x: f64 = cp[0].parse().map_err(|e| format!("bad x: {e}"))?;
                        let y: f64 = cp[1].parse().map_err(|e| format!("bad y: {e}"))?;
                        let z: f64 = cp[2].parse().map_err(|e| format!("bad z: {e}"))?;
                        coords_raw.push([x, y, z]);
                    }
                }
            }
            "$Elements" => {
                let header = lines.next().ok_or("Truncated $Elements header")?;
                let hp: Vec<&str> = header.split_whitespace().collect();
                if hp.len() < 4 {
                    return Err(format!("Invalid $Elements header: {header}"));
                }
                let num_blocks: usize = hp[0].parse().map_err(|e| format!("bad numBlocks: {e}"))?;

                for _ in 0..num_blocks {
                    let bh = lines.next().ok_or("Truncated $Elements block header")?;
                    let bp: Vec<&str> = bh.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(format!("Invalid $Elements block header: {bh}"));
                    }
                    let entity_dim: i32 =
                        bp[0].parse().map_err(|e| format!("bad entity dim: {e}"))?;
                    let entity_tag: i64 =
                        bp[1].parse().map_err(|e| format!("bad entity tag: {e}"))?;
                    let elem_type: usize =
                        bp[2].parse().map_err(|e| format!("bad elem type: {e}"))?;
                    let count: usize = bp[3].parse().map_err(|e| format!("bad elem count: {e}"))?;
                    let phys_tag_2d = surf_entity_to_phys
                        .get(&entity_tag)
                        .copied()
                        .unwrap_or(entity_tag);
                    let phys_tag_3d = vol_entity_to_phys
                        .get(&entity_tag)
                        .copied()
                        .unwrap_or(entity_tag);
                    for _ in 0..count {
                        let eline = lines.next().ok_or("Truncated element line")?;
                        if elem_type == 4 && entity_dim == 3 {
                            let ep: Vec<&str> = eline.split_whitespace().collect();
                            if ep.len() < 5 {
                                return Err(format!("Invalid tet4 element line: {eline}"));
                            }
                            let n0: usize = ep[1].parse().map_err(|e| format!("bad n0: {e}"))?;
                            let n1: usize = ep[2].parse().map_err(|e| format!("bad n1: {e}"))?;
                            let n2: usize = ep[3].parse().map_err(|e| format!("bad n2: {e}"))?;
                            let n3: usize = ep[4].parse().map_err(|e| format!("bad n3: {e}"))?;
                            tets_raw.push(([n0, n1, n2, n3], phys_tag_3d));
                        } else if elem_type == 2 && entity_dim == 2 {
                            let ep: Vec<&str> = eline.split_whitespace().collect();
                            if ep.len() < 4 {
                                return Err(format!("Invalid tri3 element line: {eline}"));
                            }
                            let n0: usize = ep[1].parse().map_err(|e| format!("bad t0: {e}"))?;
                            let n1: usize = ep[2].parse().map_err(|e| format!("bad t1: {e}"))?;
                            let n2: usize = ep[3].parse().map_err(|e| format!("bad t2: {e}"))?;
                            tris_raw.push(([n0, n1, n2], phys_tag_2d));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if node_tags.is_empty() {
        return Err("No $Nodes found in .msh v4.1 file".to_string());
    }
    let mut tag_to_idx = HashMap::with_capacity(node_tags.len());
    for (idx, &tag) in node_tags.iter().enumerate() {
        tag_to_idx.insert(tag, idx);
    }

    let mut tets = Vec::with_capacity(tets_raw.len());
    let mut tet_tags = Vec::with_capacity(tets_raw.len());
    for (conn, ptag) in tets_raw {
        let mut mapped = [0usize; 4];
        for i in 0..4 {
            mapped[i] = *tag_to_idx
                .get(&conn[i])
                .ok_or_else(|| format!("Tet references unknown node tag {}", conn[i]))?;
        }
        let d = tet_signed_det(
            coords_raw[mapped[0]],
            coords_raw[mapped[1]],
            coords_raw[mapped[2]],
            coords_raw[mapped[3]],
        );
        if d < 0.0 {
            mapped.swap(2, 3);
        }
        tets.push(mapped);
        tet_tags.push(ptag);
    }

    let mut tris = Vec::with_capacity(tris_raw.len());
    let mut tri_tags = Vec::with_capacity(tris_raw.len());
    for (conn, ptag) in tris_raw {
        let mut mapped = [0usize; 3];
        for i in 0..3 {
            mapped[i] = *tag_to_idx
                .get(&conn[i])
                .ok_or_else(|| format!("Tri references unknown node tag {}", conn[i]))?;
        }
        tris.push(mapped);
        tri_tags.push(ptag);
    }

    Ok(TaggedTetMesh {
        vertices: coords_raw,
        tets,
        tet_tags,
        tris,
        tri_tags,
        volume_names,
        surface_names,
    })
}

/// Decode a mesh text buffer supporting UTF-8, UTF-8 BOM, UTF-16 LE BOM, and UTF-16 BE BOM.
pub fn decode_mesh_bytes(raw: &[u8]) -> Result<String, String> {
    if let Some(rest) = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return std::str::from_utf8(rest)
            .map(|s| s.to_owned())
            .map_err(|e| format!("Invalid UTF-8 (with BOM) mesh file: {e}"));
    }
    if let Some(rest) = raw.strip_prefix(&[0xFF, 0xFE]) {
        if rest.len() % 2 != 0 {
            return Err("Truncated UTF-16 LE mesh file (odd byte count)".to_string());
        }
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        return String::from_utf16(&units)
            .map_err(|e| format!("Invalid UTF-16 LE mesh file: {e}"));
    }
    if let Some(rest) = raw.strip_prefix(&[0xFE, 0xFF]) {
        if rest.len() % 2 != 0 {
            return Err("Truncated UTF-16 BE mesh file (odd byte count)".to_string());
        }
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        return String::from_utf16(&units)
            .map_err(|e| format!("Invalid UTF-16 BE mesh file: {e}"));
    }
    std::str::from_utf8(raw)
        .map(|s| s.to_owned())
        .map_err(|e| format!("Invalid UTF-8 mesh file: {e}"))
}

/// PyO3 binding: read a tagged Gmsh `.msh` v4.1 ASCII file with physical groups & triangles.
#[pyfunction]
pub fn read_gmsh_v41_tagged_mesh<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let raw = fs::read(path).map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("Failed to read {path}: {e}"))
    })?;
    let text = decode_mesh_bytes(&raw).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let mesh = py
        .allow_threads(|| parse_gmsh_v41_tagged_mesh(&text))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let out = PyDict::new(py);
    let n_v = mesh.vertices.len();
    let v_flat: Vec<f64> = mesh.vertices.into_iter().flatten().collect();
    out.set_item("vertices", PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?)?;

    let n_t = mesh.tets.len();
    let t_flat: Vec<i64> = mesh.tets.into_iter().flatten().map(|x| x as i64).collect();
    out.set_item("tets", PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?)?;
    out.set_item("tet_tags", PyArray1::from_vec(py, mesh.tet_tags))?;

    let n_f = mesh.tris.len();
    let f_flat: Vec<i64> = mesh.tris.into_iter().flatten().map(|x| x as i64).collect();
    out.set_item("tris", PyArray1::from_vec(py, f_flat).reshape([n_f, 3])?)?;
    out.set_item("tri_tags", PyArray1::from_vec(py, mesh.tri_tags))?;

    let vnames = PyDict::new(py);
    for (k, v) in mesh.volume_names {
        vnames.set_item(k, v)?;
    }
    let snames = PyDict::new(py);
    for (k, v) in mesh.surface_names {
        snames.set_item(k, v)?;
    }
    out.set_item("volume_names", vnames)?;
    out.set_item("surface_names", snames)?;
    Ok(out)
}

/// Parsed tetrahedral mesh data from a Gmsh v4.1 ASCII `.msh` file.
#[derive(Debug, Clone)]
pub struct TetMesh {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[usize; 4]>,
    pub entity_tags: Vec<i64>,
}

/// Parse a Gmsh `.msh` v4.1 ASCII text buffer and extract nodes and 4-node tetrahedra (type 4).
pub fn parse_gmsh_v41_tet_mesh(content: &str) -> Result<TetMesh, String> {
    let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = clean.lines().map(str::trim);
    let mut node_tags: Vec<usize> = Vec::new();
    let mut coords_raw: Vec<[f64; 3]> = Vec::new();
    let mut tets_raw: Vec<([usize; 4], i64)> = Vec::new();

    while let Some(line) = lines.next() {
        match line {
            "$Nodes" => {
                let header = lines.next().ok_or("Truncated $Nodes header")?;
                let hp: Vec<&str> = header.split_whitespace().collect();
                if hp.len() < 4 {
                    return Err(format!("Invalid $Nodes header: {header}"));
                }
                let num_blocks: usize = hp[0].parse().map_err(|e| format!("bad numBlocks: {e}"))?;
                let total_nodes: usize = hp[1].parse().map_err(|e| format!("bad numNodes: {e}"))?;
                node_tags.reserve(total_nodes);
                coords_raw.reserve(total_nodes);

                for _ in 0..num_blocks {
                    let bh = lines.next().ok_or("Truncated $Nodes block header")?;
                    let bp: Vec<&str> = bh.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(format!("Invalid $Nodes block header: {bh}"));
                    }
                    let count: usize = bp[3].parse().map_err(|e| format!("bad node count: {e}"))?;
                    for _ in 0..count {
                        let tline = lines.next().ok_or("Truncated node tag")?;
                        let tag: usize = tline.parse().map_err(|e| format!("bad node tag: {e}"))?;
                        node_tags.push(tag);
                    }
                    for _ in 0..count {
                        let cline = lines.next().ok_or("Truncated node coordinates")?;
                        let cp: Vec<&str> = cline.split_whitespace().collect();
                        if cp.len() < 3 {
                            return Err(format!("Invalid node coordinate line: {cline}"));
                        }
                        let x: f64 = cp[0].parse().map_err(|e| format!("bad x: {e}"))?;
                        let y: f64 = cp[1].parse().map_err(|e| format!("bad y: {e}"))?;
                        let z: f64 = cp[2].parse().map_err(|e| format!("bad z: {e}"))?;
                        coords_raw.push([x, y, z]);
                    }
                }
            }
            "$Elements" => {
                let header = lines.next().ok_or("Truncated $Elements header")?;
                let hp: Vec<&str> = header.split_whitespace().collect();
                if hp.len() < 4 {
                    return Err(format!("Invalid $Elements header: {header}"));
                }
                let num_blocks: usize = hp[0].parse().map_err(|e| format!("bad numBlocks: {e}"))?;

                for _ in 0..num_blocks {
                    let bh = lines.next().ok_or("Truncated $Elements block header")?;
                    let bp: Vec<&str> = bh.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(format!("Invalid $Elements block header: {bh}"));
                    }
                    let entity_tag: i64 =
                        bp[1].parse().map_err(|e| format!("bad entity tag: {e}"))?;
                    let elem_type: usize =
                        bp[2].parse().map_err(|e| format!("bad elem type: {e}"))?;
                    let count: usize = bp[3].parse().map_err(|e| format!("bad elem count: {e}"))?;
                    for _ in 0..count {
                        let eline = lines.next().ok_or("Truncated element line")?;
                        if elem_type == 4 {
                            let ep: Vec<&str> = eline.split_whitespace().collect();
                            if ep.len() < 5 {
                                return Err(format!("Invalid tet4 element line: {eline}"));
                            }
                            let n0: usize = ep[1].parse().map_err(|e| format!("bad n0: {e}"))?;
                            let n1: usize = ep[2].parse().map_err(|e| format!("bad n1: {e}"))?;
                            let n2: usize = ep[3].parse().map_err(|e| format!("bad n2: {e}"))?;
                            let n3: usize = ep[4].parse().map_err(|e| format!("bad n3: {e}"))?;
                            tets_raw.push(([n0, n1, n2, n3], entity_tag));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if node_tags.is_empty() {
        return Err("No $Nodes found in .msh v4.1 file".to_string());
    }

    // Build contiguous 0-based vertex remap (handles non-contiguous Gmsh node tags)
    let mut tag_to_idx = std::collections::HashMap::with_capacity(node_tags.len());
    for (idx, &tag) in node_tags.iter().enumerate() {
        tag_to_idx.insert(tag, idx);
    }

    let mut tets = Vec::with_capacity(tets_raw.len());
    let mut entity_tags = Vec::with_capacity(tets_raw.len());
    for (conn, etag) in tets_raw {
        let mut mapped = [0usize; 4];
        for i in 0..4 {
            mapped[i] = *tag_to_idx
                .get(&conn[i])
                .ok_or_else(|| format!("Element references unknown node tag {}", conn[i]))?;
        }
        tets.push(mapped);
        entity_tags.push(etag);
    }

    Ok(TetMesh {
        vertices: coords_raw,
        tets,
        entity_tags,
    })
}

/// PyO3 binding: read a Gmsh `.msh` v4.1 ASCII file and return `(vertices, tets, entity_tags)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn read_gmsh_v41_tet_mesh<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let raw = fs::read(path).map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("Failed to read {path}: {e}"))
    })?;
    let text = decode_mesh_bytes(&raw).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let mesh = py
        .allow_threads(|| parse_gmsh_v41_tet_mesh(&text))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let n_v = mesh.vertices.len();
    let v_flat: Vec<f64> = mesh.vertices.into_iter().flatten().collect();
    let v_arr = PyArray1::from_vec(py, v_flat).reshape([n_v, 3])?;

    let n_t = mesh.tets.len();
    let t_flat: Vec<i64> = mesh.tets.into_iter().flatten().map(|x| x as i64).collect();
    let t_arr = PyArray1::from_vec(py, t_flat).reshape([n_t, 4])?;

    let tag_arr = PyArray1::from_vec(py, mesh.entity_tags);
    Ok((v_arr, t_arr, tag_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_single_tet_v41() {
        let sample = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 4 10 40
3 7 0 4
10
20
30
40
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
$EndNodes
$Elements
1 1 1 1
3 7 4 1
1 10 20 30 40
$EndElements
";
        let mesh = parse_gmsh_v41_tet_mesh(sample).unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.tets, vec![[0, 1, 2, 3]]);
        assert_eq!(mesh.entity_tags, vec![7]);
    }

    #[test]
    fn test_parse_tagged_v41_mesh() {
        let sample = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 101 \"port1\"
3 201 \"dielectric\"
$EndPhysicalNames
$Entities
0 0 1 1
5 0 0 0 1 1 0 1 101 0
7 0 0 0 1 1 1 1 201 1 5
$EndEntities
$Nodes
1 4 1 4
3 7 0 4
1
2
3
4
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
$EndNodes
$Elements
2 2 1 2
2 5 2 1
1 1 2 3
3 7 4 1
2 1 2 3 4
$EndElements
";
        let m = parse_gmsh_v41_tagged_mesh(sample).unwrap();
        assert_eq!(m.volume_names.get(&201).map(String::as_str), Some("dielectric"));
        assert_eq!(m.surface_names.get(&101).map(String::as_str), Some("port1"));
        assert_eq!(m.tet_tags, vec![201]);
        assert_eq!(m.tri_tags, vec![101]);
        assert_eq!(m.tris, vec![[0, 1, 2]]);
    }

    #[test]
    fn test_decode_mesh_bytes_boms() {
        let s = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n";
        assert_eq!(decode_mesh_bytes(s.as_bytes()).unwrap(), s);

        let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
        utf8_bom.extend_from_slice(s.as_bytes());
        assert_eq!(decode_mesh_bytes(&utf8_bom).unwrap(), s);

        let mut utf16_le = vec![0xFF, 0xFE];
        for u in s.encode_utf16() {
            utf16_le.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(decode_mesh_bytes(&utf16_le).unwrap(), s);

        let mut utf16_be = vec![0xFE, 0xFF];
        for u in s.encode_utf16() {
            utf16_be.extend_from_slice(&u.to_be_bytes());
        }
        assert_eq!(decode_mesh_bytes(&utf16_be).unwrap(), s);
    }
}
