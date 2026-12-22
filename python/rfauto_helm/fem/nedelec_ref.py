"""Pure NumPy/SciPy FP64 golden reference for canonical Whitney 1-form tet assembly.

Iron Rule 8 & Iron Rule 10:
- Uses canonical line-integral DOFs (`c_e = int_e E . dl`) oriented from smaller vertex
  index to larger vertex index (`u < v`).
- Provides mirror-symmetric 6-tetrahedron Kuhn-like structured box meshing when `nx, ny, nz`
  are even so PEC/PMC parity folding tests (`T-07`) have exact geometric mirror symmetry.
- Returns complex-symmetric CSR matrices (`K^T = K`, `M^T = M`) with separated `eps_r` and
  `inv_mu_r` material scaling for semi-affine reuse across frequencies.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

LOCAL_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)

# 6-tet Freudenthal/Kuhn decomposition of the unit cube [0,1]^3.
_KUHN_TETS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)


def build_graded_tet_box(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    *,
    mirror_symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a conforming graded tetrahedral mesh on a rectilinear grid `(xs, ys, zs)`.

    Each coordinate array must be strictly increasing with length >= 2. When
    `mirror_symmetric=True` (default), cube diagonals alternate by cell parity
    `(ix % 2, iy % 2, iz % 2)` so adjacent faces always share identical diagonals.
    """
    xs_arr = np.asarray(xs, dtype=np.float64).ravel()
    ys_arr = np.asarray(ys, dtype=np.float64).ravel()
    zs_arr = np.asarray(zs, dtype=np.float64).ravel()
    if xs_arr.size < 2 or ys_arr.size < 2 or zs_arr.size < 2:
        raise ValueError("Coordinate arrays xs, ys, zs must each have length >= 2")
    if (
        not bool(np.all(np.diff(xs_arr) > 0.0))
        or not bool(np.all(np.diff(ys_arr) > 0.0))
        or not bool(np.all(np.diff(zs_arr) > 0.0))
    ):
        raise ValueError("Coordinate arrays xs, ys, zs must be strictly increasing")

    nx = int(xs_arr.size - 1)
    ny = int(ys_arr.size - 1)
    nz = int(zs_arr.size - 1)

    gx, gy, gz = np.meshgrid(xs_arr, ys_arr, zs_arr, indexing="ij")
    vertices = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def vid(ix: int, iy: int, iz: int) -> int:
        return (ix * (ny + 1) + iy) * (nz + 1) + iz

    tets: list[list[int]] = []
    for ix in range(nx):
        fx = mirror_symmetric and (ix % 2 == 1)
        for iy in range(ny):
            fy = mirror_symmetric and (iy % 2 == 1)
            for iz in range(nz):
                fz = mirror_symmetric and (iz % 2 == 1)
                for tet_corners in _KUHN_TETS:
                    nodes: list[int] = []
                    for cx, cy, cz in tet_corners:
                        px = ix + (1 - cx if fx else cx)
                        py = iy + (1 - cy if fy else cy)
                        pz = iz + (1 - cz if fz else cz)
                        nodes.append(vid(px, py, pz))
                    # Ensure positive orientation det([v1-v0, v2-v0, v3-v0]) > 0
                    v = vertices[nodes]
                    det = float(np.linalg.det(np.vstack([v[1] - v[0], v[2] - v[0], v[3] - v[0]])))
                    if det < 0.0:
                        nodes[2], nodes[3] = nodes[3], nodes[2]
                    tets.append(nodes)

    return vertices, np.asarray(tets, dtype=np.int64)


def build_structured_tet_box(
    nx: int,
    ny: int,
    nz: int,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 1.0,
    *,
    mirror_symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a conforming tetrahedral mesh on `[0, lx] x [0, ly] x [0, lz]`.

    When `mirror_symmetric=True` (default), cube diagonals alternate by cell parity
    `(ix % 2, iy % 2, iz % 2)` so adjacent faces always share identical diagonals and
    meshes with even `(nx, ny, nz)` are strictly mirror-symmetric about `lx/2, ly/2, lz/2`.
    """
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError("Grid subdivisions nx, ny, nz must be >= 1")

    xs = np.linspace(0.0, float(lx), nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, float(ly), ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, float(lz), nz + 1, dtype=np.float64)
    return build_graded_tet_box(xs, ys, zs, mirror_symmetric=mirror_symmetric)


def extract_tet_edges(
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract uniquely numbered canonically oriented edges (`u < v`) from tetrahedra.

    Returns `(edges, elem_dofs, elem_signs)` with shapes:
    - `edges`: `(n_edges, 2)` int64 sorted lexicographically.
    - `elem_dofs`: `(n_tets, 6)` int64 mapping local edges to global DOF ids.
    - `elem_signs`: `(n_tets, 6)` float64 orientation signs (`+1.0` or `-1.0`).
    """
    tets_arr = np.asarray(tets, dtype=np.int64)
    n_tets = tets_arr.shape[0]
    edge_map: dict[tuple[int, int], int] = {}
    elem_dofs = np.empty((n_tets, 6), dtype=np.int64)
    elem_signs = np.empty((n_tets, 6), dtype=np.float64)

    for e in range(n_tets):
        nodes = tets_arr[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            u = int(nodes[a])
            v = int(nodes[b])
            if u < v:
                key = (u, v)
                sgn = 1.0
            else:
                key = (v, u)
                sgn = -1.0
            gid = edge_map.get(key)
            if gid is None:
                gid = len(edge_map)
                edge_map[key] = gid
            elem_dofs[e, loc] = gid
            elem_signs[e, loc] = sgn

    # Canonical lexicographic sort for deterministic edge numbering
    sorted_keys = sorted(edge_map.keys())
    remap = np.empty(len(sorted_keys), dtype=np.int64)
    for new_id, key in enumerate(sorted_keys):
        remap[edge_map[key]] = new_id
    elem_dofs = remap[elem_dofs]
    edges = np.asarray(sorted_keys, dtype=np.int64)
    return edges, elem_dofs, elem_signs


def _tet_local_km(
    verts: np.ndarray,
    signs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unweighted 6x6 canonical Whitney 1-form stiffness and mass matrices on one tet."""
    # Barycentric gradients from inverse of [[v0, 1], [v1, 1], [v2, 1], [v3, 1]]
    mat = np.ones((4, 4), dtype=np.float64)
    mat[:, :3] = verts
    det = float(np.linalg.det(mat))
    vol = abs(det) / 6.0
    if vol <= 0.0:
        raise ValueError(f"Degenerate tetrahedron encountered (volume={vol})")
    inv_mat = np.linalg.inv(mat)
    grads = inv_mat[:3, :].T  # shape (4, 3), row i = grad lambda_i
    gram = grads @ grads.T  # shape (4, 4)

    curls = np.empty((6, 3), dtype=np.float64)
    for a, (i, j) in enumerate(LOCAL_EDGES):
        curls[a] = 2.0 * signs[a] * np.cross(grads[i], grads[j])
    k_loc = vol * (curls @ curls.T)

    # Exact integral: int_K (lam_i grad lam_j - lam_j grad lam_i)
    #                     . (lam_k grad lam_l - lam_l grad lam_k) dV
    m_loc = np.empty((6, 6), dtype=np.float64)
    factor = vol / 20.0
    for a, (i, j) in enumerate(LOCAL_EDGES):
        sa = signs[a]
        for b, (k, l_idx) in enumerate(LOCAL_EDGES):
            sb = signs[b]
            term = (
                (2.0 if i == k else 1.0) * gram[j, l_idx]
                - (2.0 if i == l_idx else 1.0) * gram[j, k]
                - (2.0 if j == k else 1.0) * gram[i, l_idx]
                + (2.0 if j == l_idx else 1.0) * gram[i, k]
            )
            m_loc[a, b] = factor * sa * sb * term
    return k_loc, m_loc


def assemble_nedelec_tet_reference(
    vertices: np.ndarray,
    tets: np.ndarray,
    eps_r: np.ndarray | complex | None = None,
    inv_mu_r: np.ndarray | complex | None = None,
    *,
    edges: np.ndarray | None = None,
    elem_dofs: np.ndarray | None = None,
    elem_signs: np.ndarray | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble complex-symmetric canonical Whitney 1-form global CSR `(K, M)`.

    Returns `(K_csr, M_csr, elem_dofs, elem_signs, edges)`.
    """
    v_arr = np.asarray(vertices, dtype=np.float64)
    t_arr = np.asarray(tets, dtype=np.int64)
    n_tets = t_arr.shape[0]

    if edges is None or elem_dofs is None or elem_signs is None:
        edges, elem_dofs, elem_signs = extract_tet_edges(t_arr)
    n_dofs = int(edges.shape[0])

    if eps_r is None:
        eps_vec = np.ones(n_tets, dtype=np.complex128)
    elif np.ndim(eps_r) == 0:
        eps_vec = np.full(n_tets, complex(eps_r), dtype=np.complex128)
    else:
        eps_vec = np.asarray(eps_r, dtype=np.complex128)

    if inv_mu_r is None:
        imu_vec = np.ones(n_tets, dtype=np.complex128)
    elif np.ndim(inv_mu_r) == 0:
        imu_vec = np.full(n_tets, complex(inv_mu_r), dtype=np.complex128)
    else:
        imu_vec = np.asarray(inv_mu_r, dtype=np.complex128)

    rows = np.empty(n_tets * 36, dtype=np.int64)
    cols = np.empty(n_tets * 36, dtype=np.int64)
    k_vals = np.empty(n_tets * 36, dtype=np.complex128)
    m_vals = np.empty(n_tets * 36, dtype=np.complex128)

    for e in range(n_tets):
        k_loc, m_loc = _tet_local_km(v_arr[t_arr[e]], elem_signs[e])
        dofs = elem_dofs[e]
        sl = slice(e * 36, (e + 1) * 36)
        rows[sl] = np.repeat(dofs, 6)
        cols[sl] = np.tile(dofs, 6)
        k_vals[sl] = (imu_vec[e] * k_loc).ravel()
        m_vals[sl] = (eps_vec[e] * m_loc).ravel()

    k_csr = sparse.coo_matrix((k_vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    m_csr = sparse.coo_matrix((m_vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    k_csr.sum_duplicates()
    k_csr.sort_indices()
    m_csr.sum_duplicates()
    m_csr.sort_indices()
    return k_csr, m_csr, elem_dofs, elem_signs, edges


__all__ = [
    "LOCAL_EDGES",
    "assemble_nedelec_tet_reference",
    "build_structured_tet_box",
    "extract_tet_edges",
]
