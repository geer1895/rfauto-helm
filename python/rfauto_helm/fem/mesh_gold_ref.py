"""Pure NumPy/SciPy FP64 golden reference for 3D RF mesh verification & patch cavity analytics.

Iron Rule 10 golden reference utilities:
- Strict mesh validity audit (`audit_tet_mesh_reference`):
  * positive Jacobian determinant `det(J) > 0` for every tetrahedron
  * zero hanging nodes & conformal interior face connectivity
  * volume conservation & per-tag surface/port area conservation
  * minimum/maximum dihedral angles and radius-ratio aspect-ratio statistics
- Textbook Balanis / Hammerstad-Jensen rectangular microstrip patch antenna cavity-model
  analytic reference (`patch_antenna_cavity_reference`, `design_rect_patch_cavity`):
  * effective permittivity `eps_eff` and open-end fringing extension `delta_L`
  * dominant TM_100 resonant frequency `f0_hz`
  * exact numerical two-slot radiation conductances `(G1, G12)` and edge/inset input resistance
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.special import j0

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES

_TET_EDGE_PAIRS_OPPOSITE: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
    ((1, 2), (0, 3)),
    ((1, 3), (0, 2)),
    ((2, 3), (0, 1)),
)

# Pairs of face indices sharing each edge in LOCAL_FACES = [(0,1,2),(0,1,3),(0,2,3),(1,2,3)]
_DIHEDRAL_FACE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


@dataclass(slots=True)
class MeshQualityReport:
    """Comprehensive FP64 geometric & topological audit report for a tetrahedral mesh."""

    n_vertices: int
    n_tets: int
    n_tris: int
    n_inverted: int
    n_degenerate: int
    min_det: float
    max_det: float
    total_volume_m3: float
    min_dihedral_deg: float
    max_dihedral_deg: float
    min_aspect_ratio: float
    max_aspect_ratio: float
    mean_aspect_ratio: float
    n_nonmanifold_faces: int
    n_boundary_faces: int
    n_hanging_nodes: int
    is_conformal: bool
    surface_areas_by_tag: dict[int, float]
    volume_error_rel: float | None = None
    port_area_errors_rel: dict[int, float] | None = None
    warnings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.n_tets > 0
            and self.n_inverted == 0
            and self.n_degenerate == 0
            and self.n_nonmanifold_faces == 0
            and self.n_hanging_nodes == 0
            and self.is_conformal
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = self.passed
        d["warnings"] = list(self.warnings)
        d["surface_areas_by_tag"] = {str(k): float(v) for k, v in self.surface_areas_by_tag.items()}
        if self.port_area_errors_rel is not None:
            d["port_area_errors_rel"] = {
                str(k): float(v) for k, v in self.port_area_errors_rel.items()
            }
        return d


def _tet_dihedral_and_aspect(vs: np.ndarray) -> tuple[float, float, float]:
    """Compute `(min_dihedral_deg, max_dihedral_deg, radius_aspect_ratio)` for one tet `(4, 3)`."""
    # Outward-consistent face normals (magnitude = 2 * face_area)
    # Face opposite vertex 3: (0,1,2); opp 2: (0,1,3); opp 1: (0,2,3); opp 0: (1,2,3)
    p0, p1, p2, p3 = vs[0], vs[1], vs[2], vs[3]
    det = float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)))
    vol = abs(det) / 6.0
    if vol <= 1e-36:
        return 0.0, 180.0, float("inf")

    # Oriented outward normals when det > 0 (flip all if det < 0; cos angle invariant)
    n0 = np.cross(p2 - p0, p1 - p0)  # face (0,1,2) opposite v3
    n1 = np.cross(p1 - p0, p3 - p0)  # face (0,1,3) opposite v2
    n2 = np.cross(p3 - p0, p2 - p0)  # face (0,2,3) opposite v1
    n3 = np.cross(p2 - p1, p3 - p1)  # face (1,2,3) opposite v0
    if det < 0.0:
        n0, n1, n2, n3 = -n0, -n1, -n2, -n3

    normals = (n0, n1, n2, n3)
    n_norms = [float(np.linalg.norm(n)) for n in normals]
    if any(nn <= 1e-36 for nn in n_norms):
        return 0.0, 180.0, float("inf")
    unit_n = [normals[i] / n_norms[i] for i in range(4)]

    min_deg = 180.0
    max_deg = 0.0
    for fi, fj in _DIHEDRAL_FACE_PAIRS:
        cos_ang = float(np.clip(-np.dot(unit_n[fi], unit_n[fj]), -1.0, 1.0))
        ang = float(np.degrees(np.arccos(cos_ang)))
        if ang < min_deg:
            min_deg = ang
        if ang > max_deg:
            max_deg = ang

    # Standard tetrahedral aspect ratio: R_circum / (3 * r_in) >= 1.0 (1.0 for regular tet)
    # r_in = 3 * V / (sum_i A_i), sum_i A_i = 0.5 * sum_i ||n_i||
    surf_area = 0.5 * sum(n_norms)
    r_in = 3.0 * vol / max(surf_area, 1e-36)
    # Circumradius formula using opposite edge length products:
    # R = sqrt((aA + bB + cC)(aA + bB - cC)(aA - bB + cC)(-aA + bB + cC)) / (24 V)
    a = float(np.linalg.norm(p1 - p0))
    b = float(np.linalg.norm(p2 - p0))
    c = float(np.linalg.norm(p3 - p0))
    aa = float(np.linalg.norm(p3 - p2))
    bb = float(np.linalg.norm(p3 - p1))
    cc = float(np.linalg.norm(p2 - p1))
    p_a, p_b, p_c = a * aa, b * bb, c * cc
    semi = 0.5 * (p_a + p_b + p_c)
    heron_sq = max(semi * (semi - p_a) * (semi - p_b) * (semi - p_c), 0.0)
    r_circ = float(np.sqrt(heron_sq)) / (6.0 * vol)
    aspect = r_circ / max(3.0 * r_in, 1e-36)
    return min_deg, max_deg, max(aspect, 1.0)


def _count_hanging_nodes(
    vertices: np.ndarray,
    tets: np.ndarray,
    boundary_faces: list[tuple[int, int, int]],
    *,
    tol_rel: float = 1e-7,
) -> int:
    """Detect T-junction / hanging vertices lying strictly inside any boundary edge or triangle."""
    if not boundary_faces or vertices.shape[0] == 0:
        return 0
    span = float(np.max(np.ptp(vertices, axis=0)))
    tol = max(tol_rel * max(span, 1e-9), 1e-12)

    # Collect unique boundary vertices only (interior hanging nodes create exposed boundary faces!)
    b_vert_set: set[int] = set()
    for a, b, c in boundary_faces:
        b_vert_set.add(a)
        b_vert_set.add(b)
        b_vert_set.add(c)
    b_verts = np.asarray(sorted(b_vert_set), dtype=np.int64)
    if b_verts.size == 0:
        return 0
    b_coords = vertices[b_verts]

    # Spatial AABB filter per boundary face against boundary vertices
    hanging: set[int] = set()
    for a, b, c in boundary_faces:
        p0, p1, p2 = vertices[a], vertices[b], vertices[c]
        lo = np.minimum(np.minimum(p0, p1), p2) - tol
        hi = np.maximum(np.maximum(p0, p1), p2) + tol
        cand_mask = np.all((b_coords >= lo) & (b_coords <= hi), axis=1)
        cand_ids = b_verts[cand_mask]
        if cand_ids.size <= 3:
            continue
        e0 = p1 - p0
        e1 = p2 - p0
        nvec = np.cross(e0, e1)
        n2 = float(np.dot(nvec, nvec))
        if n2 <= 1e-36:
            continue
        n_len = float(np.sqrt(n2))
        d00 = float(np.dot(e0, e0))
        d01 = float(np.dot(e0, e1))
        d11 = float(np.dot(e1, e1))
        denom = d00 * d11 - d01 * d01
        if abs(denom) <= 1e-36:
            continue
        for vid_raw in cand_ids:
            vid = int(vid_raw)
            if vid in (a, b, c):
                continue
            vp = vertices[vid] - p0
            # Distance to triangle plane
            plane_dist = abs(float(np.dot(vp, nvec))) / n_len
            if plane_dist > tol:
                continue
            d20 = float(np.dot(vp, e0))
            d21 = float(np.dot(vp, e1))
            u = (d11 * d20 - d01 * d21) / denom
            v = (d00 * d21 - d01 * d20) / denom
            w = 1.0 - u - v
            # Strictly inside triangle or on one of its edges (excluding the 3 corners)
            if u >= -1e-6 and v >= -1e-6 and w >= -1e-6:
                dist_corners = min(
                    float(np.linalg.norm(vertices[vid] - p0)),
                    float(np.linalg.norm(vertices[vid] - p1)),
                    float(np.linalg.norm(vertices[vid] - p2)),
                )
                if dist_corners > tol:
                    hanging.add(vid)
    del tets
    return len(hanging)


def audit_tet_mesh_reference(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    tris: np.ndarray | None = None,
    tri_tags: np.ndarray | None = None,
    expected_volume_m3: float | None = None,
    expected_port_areas_m2: Mapping[int, float] | None = None,
    check_hanging_nodes: bool = True,
) -> MeshQualityReport:
    """Pure NumPy/SciPy FP64 golden reference quality & conformance audit for a 3D tet mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {verts.shape}")
    if tets_a.ndim != 2 or tets_a.shape[1] != 4:
        raise ValueError(f"tets must have shape (M, 4), got {tets_a.shape}")

    n_v = int(verts.shape[0])
    n_t = int(tets_a.shape[0])
    if n_t == 0:
        return MeshQualityReport(
            n_vertices=n_v,
            n_tets=0,
            n_tris=0,
            n_inverted=0,
            n_degenerate=0,
            min_det=0.0,
            max_det=0.0,
            total_volume_m3=0.0,
            min_dihedral_deg=0.0,
            max_dihedral_deg=0.0,
            min_aspect_ratio=0.0,
            max_aspect_ratio=0.0,
            mean_aspect_ratio=0.0,
            n_nonmanifold_faces=0,
            n_boundary_faces=0,
            n_hanging_nodes=0,
            is_conformal=False,
            surface_areas_by_tag={},
            warnings=("Mesh contains zero tetrahedra.",),
        )

    # Vectorized signed Jacobian determinants
    d1 = verts[tets_a[:, 1]] - verts[tets_a[:, 0]]
    d2 = verts[tets_a[:, 2]] - verts[tets_a[:, 0]]
    d3 = verts[tets_a[:, 3]] - verts[tets_a[:, 0]]
    dets = np.einsum("ij,ij->i", d1, np.cross(d2, d3))

    n_inverted = int(np.sum(dets < 0.0))
    n_degenerate = int(np.sum(np.abs(dets) <= 1e-36))
    min_det = float(np.min(dets))
    max_det = float(np.max(dets))
    total_vol = float(np.sum(np.abs(dets)) / 6.0)

    # Dihedral angles & aspect ratios
    min_dih = 180.0
    max_dih = 0.0
    min_ar = float("inf")
    max_ar = 0.0
    sum_ar = 0.0
    for e in range(n_t):
        d_lo, d_hi, ar = _tet_dihedral_and_aspect(verts[tets_a[e]])
        if d_lo < min_dih:
            min_dih = d_lo
        if d_hi > max_dih:
            max_dih = d_hi
        if ar < min_ar:
            min_ar = ar
        if ar > max_ar:
            max_ar = ar
        sum_ar += ar
    mean_ar = sum_ar / float(n_t)

    # Face-sharing topology audit
    face_counts: dict[tuple[int, int, int], int] = defaultdict(int)
    for e in range(n_t):
        nd = tets_a[e]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            face_counts[(sf[0], sf[1], sf[2])] += 1

    boundary_faces = [k for k, cnt in face_counts.items() if cnt == 1]
    n_nonmanifold = sum(1 for cnt in face_counts.values() if cnt > 2)
    n_hanging = (
        _count_hanging_nodes(verts, tets_a, boundary_faces) if check_hanging_nodes else 0
    )

    # Tagged surface triangle audit & per-tag area summation
    n_tris = 0
    areas_by_tag: dict[int, float] = {}
    all_tris_owned = True
    if tris is not None and tri_tags is not None:
        tris_a = np.asarray(tris, dtype=np.int64)
        tags_a = np.asarray(tri_tags, dtype=np.int64).ravel()
        n_tris = int(tris_a.shape[0])
        if n_tris > 0:
            e1 = verts[tris_a[:, 1]] - verts[tris_a[:, 0]]
            e2 = verts[tris_a[:, 2]] - verts[tris_a[:, 0]]
            t_areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
            for ti in range(n_tris):
                tg = int(tags_a[ti])
                areas_by_tag[tg] = areas_by_tag.get(tg, 0.0) + float(t_areas[ti])
                sf = sorted((int(tris_a[ti, 0]), int(tris_a[ti, 1]), int(tris_a[ti, 2])))
                if (sf[0], sf[1], sf[2]) not in face_counts:
                    all_tris_owned = False

    vol_err_rel: float | None = None
    if expected_volume_m3 is not None and expected_volume_m3 > 0.0:
        vol_err_rel = abs(total_vol - float(expected_volume_m3)) / float(expected_volume_m3)

    port_errs: dict[int, float] | None = None
    if expected_port_areas_m2 is not None:
        port_errs = {}
        for ptag, exp_a in expected_port_areas_m2.items():
            got_a = areas_by_tag.get(int(ptag), 0.0)
            port_errs[int(ptag)] = abs(got_a - float(exp_a)) / max(float(exp_a), 1e-30)

    warns: list[str] = []
    if n_inverted > 0:
        warns.append(f"{n_inverted} inverted tetrahedra (det(J) < 0).")
    if n_degenerate > 0:
        warns.append(f"{n_degenerate} degenerate tetrahedra (|det(J)| <= 1e-36).")
    if n_nonmanifold > 0:
        warns.append(f"{n_nonmanifold} non-manifold faces shared by >2 tetrahedra.")
    if n_hanging > 0:
        warns.append(f"{n_hanging} hanging nodes detected on boundary/interface faces.")
    if not all_tris_owned:
        warns.append("One or more tagged surface triangles do not belong to any tetrahedron.")
    if min_dih < 5.0:
        warns.append(f"Small minimum dihedral angle ({min_dih:.2f} deg < 5 deg).")

    is_conf = (n_nonmanifold == 0) and (n_hanging == 0) and all_tris_owned
    return MeshQualityReport(
        n_vertices=n_v,
        n_tets=n_t,
        n_tris=n_tris,
        n_inverted=n_inverted,
        n_degenerate=n_degenerate,
        min_det=min_det,
        max_det=max_det,
        total_volume_m3=total_vol,
        min_dihedral_deg=min_dih,
        max_dihedral_deg=max_dih,
        min_aspect_ratio=min_ar,
        max_aspect_ratio=max_ar,
        mean_aspect_ratio=mean_ar,
        n_nonmanifold_faces=n_nonmanifold,
        n_boundary_faces=len(boundary_faces),
        n_hanging_nodes=n_hanging,
        is_conformal=is_conf,
        surface_areas_by_tag=areas_by_tag,
        volume_error_rel=vol_err_rel,
        port_area_errors_rel=port_errs,
        warnings=tuple(warns),
    )


@dataclass(slots=True, frozen=True)
class PatchCavityReference:
    """Balanis / Hammerstad-Jensen cavity-model analytic reference for a rectangular patch."""

    patch_length_m: float
    patch_width_m: float
    sub_height_m: float
    eps_r: float
    eps_eff: float
    delta_l_m: float
    l_eff_m: float
    f0_hz: float
    g1_s: float
    g12_s: float
    r_in_edge_ohm: float
    r_in_feed_ohm: float
    feed_inset_m: float
    directivity_dbi: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def patch_antenna_cavity_reference(
    patch_length_m: float,
    patch_width_m: float,
    sub_height_m: float,
    eps_r: float,
    *,
    feed_inset_m: float = 0.0,
) -> PatchCavityReference:
    """Compute textbook Balanis (Ch. 14) & Hammerstad rectangular microstrip patch reference.

    Parameters
    ----------
    patch_length_m : float
        Resonant patch length `L` along the radiating (E-plane) axis [m].
    patch_width_m : float
        Non-resonant patch width `W` along the H-plane axis [m].
    sub_height_m : float
        Dielectric substrate thickness `h` [m].
    eps_r : float
        Substrate relative permittivity `eps_r >= 1.0`.
    feed_inset_m : float
        Distance from the radiating edge toward the patch center (`0 <= y0 <= L/2`) [m].
    """
    L = float(patch_length_m)
    W = float(patch_width_m)
    h = float(sub_height_m)
    er = float(eps_r)
    if L <= 0.0 or W <= 0.0 or h <= 0.0 or er < 1.0:
        raise ValueError("Patch dimensions must be > 0 and eps_r >= 1.0")

    # Hammerstad / Balanis Eq. (14-1): static effective permittivity
    eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 12.0 * h / W) ** (-0.5)
    # Hammerstad / Balanis Eq. (14-2): open-end fringing length extension
    wh = W / h
    delta_l = h * 0.412 * ((eps_eff + 0.3) * (wh + 0.264)) / ((eps_eff - 0.258) * (wh + 0.8))
    l_eff = L + 2.0 * delta_l
    f0_hz = C0_M_PER_S / (2.0 * l_eff * float(np.sqrt(eps_eff)))

    # Exact Balanis Eqs. (14-12)-(14-18a) slot radiation conductances via 64-pt Gauss-Legendre
    k0 = 2.0 * np.pi * f0_hz / C0_M_PER_S
    t_gl, w_gl = np.polynomial.legendre.leggauss(64)
    theta = 0.5 * np.pi * (t_gl + 1.0)  # [0, pi]
    wt = 0.5 * np.pi * w_gl
    ct = np.cos(theta)
    st = np.sin(theta)
    # Safe evaluation of [sin(0.5 * k0 * W * cos(theta)) / cos(theta)]^2
    arg = 0.5 * k0 * W * ct
    sinc_term = np.where(np.abs(ct) > 1e-12, np.sin(arg) / ct, 0.5 * k0 * W)
    kernel = (sinc_term**2) * (st**3)
    i1 = float(np.sum(wt * kernel))
    g1 = i1 / (120.0 * (np.pi**2))
    g12 = float(np.sum(wt * kernel * j0(k0 * L * st))) / (120.0 * (np.pi**2))
    # Dominant TM_100 mode has antisymmetric voltage between slots -> (+) sign
    r_in_edge = 1.0 / max(2.0 * (g1 + g12), 1e-30)

    y0 = float(np.clip(feed_inset_m, 0.0, 0.5 * L))
    r_in_feed = r_in_edge * float(np.cos(np.pi * y0 / L) ** 2)

    # Balanis Eq. (14-53) & (14-55): two-slot cavity-model broadside directivity
    # Single slot D1 = (2 * pi * W / lambda0)^2 / I1; array factor with mutual coupling G12/G1:
    # D2 = D1 * 2 / (1 + G12 / G1) (valid when k0 * h << 1)
    lam0 = C0_M_PER_S / f0_hz
    d1_lin = ((2.0 * np.pi * W / lam0) ** 2) / max(i1, 1e-30)
    d2_lin = d1_lin * (2.0 / max(1.0 + g12 / max(g1, 1e-30), 1e-30))
    d2_dbi = float(10.0 * np.log10(max(d2_lin, 1e-30)))

    return PatchCavityReference(
        patch_length_m=L,
        patch_width_m=W,
        sub_height_m=h,
        eps_r=er,
        eps_eff=float(eps_eff),
        delta_l_m=float(delta_l),
        l_eff_m=float(l_eff),
        f0_hz=float(f0_hz),
        g1_s=float(g1),
        g12_s=float(g12),
        r_in_edge_ohm=float(r_in_edge),
        r_in_feed_ohm=float(r_in_feed),
        feed_inset_m=y0,
        directivity_dbi=d2_dbi,
    )


def design_rect_patch_cavity(
    f0_target_hz: float,
    eps_r: float,
    sub_height_m: float,
    *,
    z_target_ohm: float = 50.0,
) -> PatchCavityReference:
    """Synthesize rectangular microstrip patch `(L, W, feed_inset)` for target `(f0, Z_in)`."""
    f0 = float(f0_target_hz)
    er = float(eps_r)
    h = float(sub_height_m)
    if f0 <= 0.0 or er < 1.0 or h <= 0.0:
        raise ValueError("Require f0 > 0, eps_r >= 1, h > 0")

    # Balanis Eq. (14-6): efficient radiating width
    W = (C0_M_PER_S / (2.0 * f0)) * float(np.sqrt(2.0 / (er + 1.0)))
    eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 12.0 * h / W) ** (-0.5)
    wh = W / h
    delta_l = h * 0.412 * ((eps_eff + 0.3) * (wh + 0.264)) / ((eps_eff - 0.258) * (wh + 0.8))
    L = C0_M_PER_S / (2.0 * f0 * float(np.sqrt(eps_eff))) - 2.0 * delta_l
    if L <= 0.0:
        raise ValueError(f"Unphysical patch length L={L} for f0={f0}, h={h}, er={er}")

    ref0 = patch_antenna_cavity_reference(L, W, h, er, feed_inset_m=0.0)
    ratio = float(np.clip(float(z_target_ohm) / max(ref0.r_in_edge_ohm, 1e-12), 0.0, 1.0))
    y0 = (L / np.pi) * float(np.arccos(np.sqrt(ratio)))
    return patch_antenna_cavity_reference(L, W, h, er, feed_inset_m=y0)


__all__ = [
    "LOCAL_EDGES",
    "MeshQualityReport",
    "PatchCavityReference",
    "audit_tet_mesh_reference",
    "design_rect_patch_cavity",
    "patch_antenna_cavity_reference",
]
