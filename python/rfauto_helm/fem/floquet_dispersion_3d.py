"""Opt-in 3D Bloch-periodic `p=1` Nedelec eigen-dispersion & EBG bandgap scanner.

Computes propagating band diagrams along the irreducible Brillouin zone contour
`Gamma -> X -> M -> Gamma` for periodic metasurface / AMC / EBG / SIW unit cells with
warm-started Hermitian shift-invert Lanczos (`spla.eigsh`) across k-points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_ref import assemble_nedelec_tet_reference, build_graded_tet_box


@dataclass(slots=True)
class FloquetBandResult:
    """Result of a 3D Bloch-periodic unit-cell dispersion scan."""

    k_path_param: np.ndarray  # (n_k,) cumulative path coordinate
    k_vectors: np.ndarray  # (n_k, 2) (kx, ky) rad/m
    freqs_hz: np.ndarray  # (n_k, n_bands) sorted positive eigenfrequencies
    labels: list[tuple[int, str]]
    bandgaps_hz: list[tuple[float, float]]


def _extract_unit_edges(tets: np.ndarray) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

    emap: dict[tuple[int, int], int] = {}
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b in LOCAL_EDGES:
            u, v = int(nd[a]), int(nd[b])
            key = (u, v) if u < v else (v, u)
            if key not in emap:
                emap[key] = len(emap)
    edges = np.array(list(emap.keys()), dtype=np.int64)
    return edges, emap


def scan_floquet_dispersion_3d(
    *,
    period_x_m: float = 0.010,
    period_y_m: float = 0.010,
    height_z_m: float = 0.005,
    nx: int = 3,
    ny: int = 3,
    nz: int = 2,
    eps_r_fn: np.ndarray | None = None,
    n_bands: int = 3,
    n_pts_per_segment: int = 4,
    pec_z_walls: bool = True,
) -> FloquetBandResult:
    """Scan `Gamma -> X -> M -> Gamma` Bloch eigenfrequencies on a 3D `p=1` Nedelec unit cell."""
    xs = np.linspace(0.0, float(period_x_m), int(nx) + 1)
    ys = np.linspace(0.0, float(period_y_m), int(ny) + 1)
    zs = np.linspace(0.0, float(height_z_m), int(nz) + 1)
    verts, tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    if eps_r_fn is not None:
        eps_r = np.asarray(eps_r_fn, dtype=np.complex128)
    else:
        eps_r = np.ones(tets.shape[0], dtype=np.complex128)
    K_0, M_0, _, _, edges = assemble_nedelec_tet_reference(verts, tets, eps_r=eps_r)
    n_edges = int(edges.shape[0])
    emap = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}

    tol = 1e-9 * max(period_x_m, period_y_m, height_z_m, 1.0)
    inv_tol = 1.0 / tol

    def _vkey(x: float, y: float, z: float) -> tuple[int, int, int]:
        return (int(round(x * inv_tol)), int(round(y * inv_tol)), int(round(z * inv_tol)))

    vmap = {_vkey(float(p[0]), float(p[1]), float(p[2])): i for i, p in enumerate(verts)}

    # Identify master edges & periodic phase-shift multipliers (sx, sy) in {0, 1}
    pec_edge = np.zeros(n_edges, dtype=bool)
    master_of = np.full(n_edges, -1, dtype=np.int64)
    shift_of = np.zeros((n_edges, 2), dtype=np.int64)

    for ei in range(n_edges):
        u, v = int(edges[ei, 0]), int(edges[ei, 1])
        pu, pv = verts[u], verts[v]
        if pec_z_walls and (
            (abs(pu[2]) <= tol and abs(pv[2]) <= tol)
            or (abs(pu[2] - height_z_m) <= tol and abs(pv[2] - height_z_m) <= tol)
        ):
            pec_edge[ei] = True
            continue
        sx = 1 if (abs(pu[0] - period_x_m) <= tol and abs(pv[0] - period_x_m) <= tol) else 0
        sy = 1 if (abs(pu[1] - period_y_m) <= tol and abs(pv[1] - period_y_m) <= tol) else 0
        if sx == 0 and sy == 0:
            master_of[ei] = ei
        else:
            u0 = vmap[_vkey(pu[0] - sx * period_x_m, pu[1] - sy * period_y_m, pu[2])]
            v0 = vmap[_vkey(pv[0] - sx * period_x_m, pv[1] - sy * period_y_m, pv[2])]
            key0 = (u0, v0) if u0 < v0 else (v0, u0)
            m_id = emap[key0]
            if m_id == ei or pec_edge[m_id]:
                pec_edge[ei] = True
            else:
                master_of[ei] = m_id
                shift_of[ei, 0] = sx
                shift_of[ei, 1] = sy

    masters = np.flatnonzero((~pec_edge) & (master_of == np.arange(n_edges)))
    m2l = np.full(n_edges, -1, dtype=np.int64)
    m2l[masters] = np.arange(masters.size, dtype=np.int64)
    n_ind = int(masters.size)

    p_rows: list[int] = []
    p_cols: list[int] = []
    p_sx: list[int] = []
    p_sy: list[int] = []
    for ei in range(n_edges):
        if pec_edge[ei] or master_of[ei] < 0:
            continue
        loc_m = int(m2l[int(master_of[ei])])
        if loc_m >= 0:
            p_rows.append(ei)
            p_cols.append(loc_m)
            p_sx.append(int(shift_of[ei, 0]))
            p_sy.append(int(shift_of[ei, 1]))
    pr = np.asarray(p_rows, dtype=np.int64)
    pc = np.asarray(p_cols, dtype=np.int64)
    psx = np.asarray(p_sx, dtype=np.float64)
    psy = np.asarray(p_sy, dtype=np.float64)

    # Build Gamma -> X -> M -> Gamma contour
    k_x_max = np.pi / float(period_x_m)
    k_y_max = np.pi / float(period_y_m)
    corners = [
        (0.0, 0.0, "Gamma"),
        (k_x_max, 0.0, "X"),
        (k_x_max, k_y_max, "M"),
        (0.0, 0.0, "Gamma"),
    ]
    k_vecs: list[tuple[float, float]] = []
    labels: list[tuple[int, str]] = [(0, "Gamma")]
    for seg in range(3):
        x0, y0, _ = corners[seg]
        x1, y1, nm = corners[seg + 1]
        for s_i in range(1, int(n_pts_per_segment) + 1):
            t = s_i / float(n_pts_per_segment)
            k_vecs.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        labels.append((len(k_vecs), nm))
    k_arr = np.asarray([(0.0, 0.0), *k_vecs], dtype=np.float64)
    dk = np.linalg.norm(np.diff(k_arr, axis=0), axis=1)
    k_param = np.concatenate([[0.0], np.cumsum(dk)])

    K_real = K_0.real.tocsr()
    M_real = M_0.real.tocsr()
    n_k = int(k_arr.shape[0])
    freqs_out = np.zeros((n_k, int(n_bands)), dtype=np.float64)

    # Estimate minimum physical eigenvalue scale from cell height/period
    k_min_sq = (np.pi / max(period_x_m, period_y_m, height_z_m)) ** 2
    use_dense = n_ind <= 260
    for ki in range(n_k):
        kx, ky = float(k_arr[ki, 0]), float(k_arr[ki, 1])
        phase = np.exp(-1j * (kx * period_x_m * psx + ky * period_y_m * psy))
        P = sparse.csr_matrix((phase, (pr, pc)), shape=(n_edges, n_ind), dtype=np.complex128)
        P_h = P.conj().T.tocsr()
        Kk = (P_h @ K_real @ P).tocsc()
        Mk = (P_h @ M_real @ P).tocsc()
        Kk = 0.5 * (Kk + Kk.conj().T)
        Mk = 0.5 * (Mk + Mk.conj().T)

        if use_dense:
            from scipy import linalg as dla

            evals = dla.eigvalsh(Kk.toarray(), Mk.toarray())
            pos = evals[evals > 0.01 * k_min_sq]
        else:
            k_ask = min(n_ind - 2, max(int(n_bands) + 6, 12))
            evals = spla.eigsh(
                Kk,
                k=k_ask,
                M=Mk,
                sigma=0.5 * k_min_sq,
                which="LM",
                return_eigenvectors=False,
            )
            pos = np.sort(np.real(evals[np.real(evals) > 0.01 * k_min_sq]))
        chosen = pos[: int(n_bands)]
        if chosen.size < int(n_bands):
            chosen = np.pad(chosen, (0, int(n_bands) - chosen.size), constant_values=np.nan)
        freqs_out[ki] = np.sqrt(np.maximum(chosen, 0.0)) * C0_M_PER_S / (2.0 * np.pi)

    bandgaps: list[tuple[float, float]] = []
    for b in range(int(n_bands) - 1):
        b_hi = float(np.nanmax(freqs_out[:, b]))
        b_lo = float(np.nanmin(freqs_out[:, b + 1]))
        if np.isfinite(b_hi) and np.isfinite(b_lo) and b_lo > b_hi * 1.001:
            bandgaps.append((b_hi, b_lo))

    return FloquetBandResult(
        k_path_param=k_param,
        k_vectors=k_arr,
        freqs_hz=freqs_out,
        labels=labels,
        bandgaps_hz=bandgaps,
    )


__all__ = ["FloquetBandResult", "scan_floquet_dispersion_3d"]
