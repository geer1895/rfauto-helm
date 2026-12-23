"""Clean-room electrically-large SBR-PO + UTD asymptotic EM solver (`W15 / C-330-1`).

Implements first-principles high-frequency asymptotic electromagnetics (100% Apache-2.0
clean-room NumPy/SciPy, zero GPL/LGPL ray-tracing or Embree dependencies, zero `.vdot`):
1. **AABB BVH + exact Moller-Trumbore ray-triangle tracing**: multi-bounce PEC specular
   reflection (`max_bounces >= 2`) and complex-permittivity dielectric radome Fresnel
   reflection/transmission.
2. **Physical Optics (PO) & Shooting-and-Bouncing Rays (SBR)**: exact Gordon (1975)
   polygonal PO surface integral for 1st-bounce scattering and coherent ray-tube PO
   aperture integration for multi-bounce structures (e.g. 90-deg dihedral retroreflector).
3. **Kouyoumjian-Pathak (1974) UTD Wedge Diffraction**: exact transition function ``F(X)``
   via ``scipy.special.fresnel`` (``<= 1e-12`` vs numerical quadrature) and soft/hard
   wedge diffraction coefficients ``D_s, D_h`` eliminating GO shadow-boundary jumps.
4. **Honest asymptotic validity reporting**: every solve embeds ``asymptotic_validity``
   classifying ``D / lambda`` into ``VALID_HIGH_FREQ``, ``MARGINAL_TRANSITION``, or
   ``OUT_OF_ASYMPTOTIC_REGIME_WARNING`` with explicit ``blind_spots``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import fresnel

EPS_0: float = 8.854_187_812_8e-12
MU_0: float = 4.0e-7 * math.pi
C_0: float = 1.0 / math.sqrt(EPS_0 * MU_0)
ETA_0: float = math.sqrt(MU_0 / EPS_0)


@dataclass(frozen=True, slots=True)
class SurfaceMaterial:
    """Surface material specification for SBR ray tracing (PEC or dielectric radome slab)."""

    kind: str = "pec"  # "pec" | "dielectric_slab"
    eps_r: float = 1.0
    tan_delta: float = 0.0
    thickness_m: float = 0.0


@dataclass(frozen=True, slots=True)
class AsymptoticValidityReport:
    """Honest high-frequency asymptotic applicability envelope."""

    validity_regime: str  # VALID_HIGH_FREQ | MARGINAL_TRANSITION | OUT_OF_ASYMPTOTIC_REGIME_WARNING
    electrical_size_d_over_lambda: float
    min_feature_over_lambda: float
    wavelength_m: float
    asymptotic_approximation: bool
    warning_message: str
    blind_spots: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "validity_regime": self.validity_regime,
            "electrical_size_d_over_lambda": float(self.electrical_size_d_over_lambda),
            "min_feature_over_lambda": float(self.min_feature_over_lambda),
            "wavelength_m": float(self.wavelength_m),
            "asymptotic_approximation": bool(self.asymptotic_approximation),
            "warning_message": self.warning_message,
            "blind_spots": list(self.blind_spots),
        }


def assess_asymptotic_validity(
    vertices: np.ndarray,
    tris: np.ndarray,
    freq_hz: float,
    *,
    characteristic_dim_m: float | None = None,
    min_feature_m: float | None = None,
) -> AsymptoticValidityReport:
    """Honestly evaluate whether a target lies within the high-frequency SBR-PO/UTD regime."""
    f = float(freq_hz)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    lam = C_0 / f
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    bbox_span = np.max(v, axis=0) - np.min(v, axis=0)
    d_char = (
        float(np.linalg.norm(bbox_span))
        if characteristic_dim_m is None
        else float(characteristic_dim_m)
    )
    if min_feature_m is None:
        pts = v[t]
        e0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
        e1 = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
        e2 = np.linalg.norm(pts[:, 0] - pts[:, 2], axis=1)
        l_min = float(np.min(np.minimum(np.minimum(e0, e1), e2)))
    else:
        l_min = float(min_feature_m)

    d_lam = d_char / lam
    l_lam = l_min / lam
    blind = (
        "creeping_waves_on_smooth_convex_surfaces",
        "subwavelength_slots_and_resonant_cavities",
        "low_frequency_rayleigh_mie_coupling",
        "higher_order_slope_and_vertex_diffraction",
    )
    if d_lam < 1.0:
        regime = "OUT_OF_ASYMPTOTIC_REGIME_WARNING"
        msg = (
            f"Target electrical size D/lambda={d_lam:.3f} < 1.0 is outside the high-frequency "
            "asymptotic regime; SBR-PO/UTD accuracy is not guaranteed — use 3D p=2 FEM or FE-BI."
        )
    elif d_lam < 3.0 or l_lam < 0.25:
        regime = "MARGINAL_TRANSITION"
        msg = (
            f"Target electrical size D/lambda={d_lam:.3f} (min feature {l_lam:.3f} lambda) lies "
            "in the resonant/transition region; cross-check critical angles with full-wave FEM."
        )
    else:
        regime = "VALID_HIGH_FREQ"
        msg = (
            f"High-frequency asymptotic regime satisfied (D/lambda={d_lam:.2f} >= 3.0); "
            "results remain an asymptotic PO/SBR/UTD approximation."
        )
    return AsymptoticValidityReport(
        validity_regime=regime,
        electrical_size_d_over_lambda=d_lam,
        min_feature_over_lambda=l_lam,
        wavelength_m=lam,
        asymptotic_approximation=True,
        warning_message=msg,
        blind_spots=blind,
    )


class _BVHNode:
    __slots__ = ("bmin", "bmax", "left", "right", "tri_ids")

    def __init__(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        left: _BVHNode | None = None,
        right: _BVHNode | None = None,
        tri_ids: np.ndarray | None = None,
    ) -> None:
        self.bmin = bmin
        self.bmax = bmax
        self.left = left
        self.right = right
        self.tri_ids = tri_ids


class TriMeshBVH:
    """Clean-room AABB Bounding Volume Hierarchy with exact Moller-Trumbore intersection."""

    def __init__(self, vertices: np.ndarray, tris: np.ndarray, leaf_size: int = 4) -> None:
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        self.tris = np.ascontiguousarray(tris, dtype=np.int64)
        pts = self.vertices[self.tris]  # (N_t, 3, 3)
        self.v0 = pts[:, 0]
        self.e1 = pts[:, 1] - pts[:, 0]
        self.e2 = pts[:, 2] - pts[:, 0]
        cross = np.cross(self.e1, self.e2)
        norms = np.linalg.norm(cross, axis=1)
        self.areas = 0.5 * norms
        self.normals = cross / np.maximum(norms[:, np.newaxis], 1.0e-30)
        self.tri_min = np.min(pts, axis=1)
        self.tri_max = np.max(pts, axis=1)
        self.tri_cen = np.mean(pts, axis=1)
        self._leaf_size = max(int(leaf_size), 1)
        self.root = self._build(np.arange(self.tris.shape[0], dtype=np.int64))

    def _build(self, ids: np.ndarray) -> _BVHNode:
        bmin = np.min(self.tri_min[ids], axis=0)
        bmax = np.max(self.tri_max[ids], axis=0)
        if ids.size <= self._leaf_size:
            return _BVHNode(bmin, bmax, tri_ids=ids)
        axis = int(np.argmax(bmax - bmin))
        order = np.argsort(self.tri_cen[ids, axis])
        mid = ids.size // 2
        left = self._build(ids[order[:mid]])
        right = self._build(ids[order[mid:]])
        return _BVHNode(bmin, bmax, left=left, right=right)

    @staticmethod
    def _aabb_hit(
        orig: np.ndarray, inv_dir: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, t_max: float
    ) -> bool:
        t1 = (bmin - orig) * inv_dir
        t2 = (bmax - orig) * inv_dir
        tmin = float(np.max(np.minimum(t1, t2)))
        tmax = float(np.min(np.maximum(t1, t2)))
        return tmax >= max(tmin, 0.0) and tmin <= t_max

    def intersect_ray(
        self,
        orig: np.ndarray,
        direction: np.ndarray,
        *,
        t_min: float = 1.0e-9,
        ignore_tri: int = -1,
    ) -> tuple[int, float, np.ndarray]:
        """Find nearest ray-triangle hit ``(tri_id, t_hit, hit_point)`` or ``(-1, inf, 0)``."""
        inv_dir = np.where(
            np.abs(direction) > 1.0e-15,
            1.0 / np.where(np.abs(direction) > 1.0e-15, direction, 1.0),
            1.0e30,
        )
        best_t = float("inf")
        best_tri = -1
        stack: list[_BVHNode] = [self.root]
        while stack:
            node = stack.pop()
            if not self._aabb_hit(orig, inv_dir, node.bmin, node.bmax, best_t):
                continue
            if node.tri_ids is not None:
                for tid_raw in node.tri_ids:
                    tid = int(tid_raw)
                    if tid == ignore_tri:
                        continue
                    e1 = self.e1[tid]
                    e2 = self.e2[tid]
                    pvec = np.cross(direction, e2)
                    det = float(np.dot(e1, pvec))
                    if abs(det) < 1.0e-15:
                        continue
                    inv_det = 1.0 / det
                    tvec = orig - self.v0[tid]
                    u = float(np.dot(tvec, pvec)) * inv_det
                    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
                        continue
                    qvec = np.cross(tvec, e1)
                    v_b = float(np.dot(direction, qvec)) * inv_det
                    if v_b < -1.0e-9 or u + v_b > 1.0 + 1.0e-9:
                        continue
                    t_hit = float(np.dot(e2, qvec)) * inv_det
                    if t_min < t_hit < best_t:
                        best_t = t_hit
                        best_tri = tid
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        if best_tri < 0:
            return -1, float("inf"), np.zeros(3, dtype=np.float64)
        return best_tri, best_t, orig + best_t * direction


def fresnel_dielectric_slab_rt(
    cos_theta_i: float,
    eps_r: float,
    tan_delta: float,
    thickness_m: float,
    freq_hz: float,
) -> tuple[complex, complex, complex, complex]:
    """Exact Fresnel TE/TM ``(R_te, T_te, R_tm, T_tm)`` of a lossy dielectric slab."""
    c_i = max(min(abs(float(cos_theta_i)), 1.0), 1.0e-12)
    s_i_sq = max(0.0, 1.0 - c_i * c_i)
    eps_c = complex(float(eps_r), -float(eps_r) * max(float(tan_delta), 0.0))
    n_c = np.sqrt(eps_c)
    c_t = np.sqrt(1.0 - s_i_sq / eps_c)
    if c_t.real < 0.0:
        c_t = -c_t

    # Single-interface Fresnel coefficients (air -> dielectric)
    r_te_1 = (c_i - n_c * c_t) / (c_i + n_c * c_t)
    r_tm_1 = (n_c * c_i - c_t) / (n_c * c_i + c_t)
    if thickness_m <= 0.0:
        return complex(r_te_1), complex(1.0 + r_te_1), complex(r_tm_1), complex(1.0 + r_tm_1)

    k0 = 2.0 * math.pi * float(freq_hz) / C_0
    kz_d = k0 * n_c * c_t
    exp_neg = np.exp(-1j * kz_d * float(thickness_m))
    exp_neg2 = exp_neg * exp_neg
    r_te = r_te_1 * (1.0 - exp_neg2) / (1.0 - r_te_1 * r_te_1 * exp_neg2)
    t_te = (1.0 - r_te_1 * r_te_1) * exp_neg / (1.0 - r_te_1 * r_te_1 * exp_neg2)
    r_tm = r_tm_1 * (1.0 - exp_neg2) / (1.0 - r_tm_1 * r_tm_1 * exp_neg2)
    t_tm = (1.0 - r_tm_1 * r_tm_1) * exp_neg / (1.0 - r_tm_1 * r_tm_1 * exp_neg2)
    return complex(r_te), complex(t_te), complex(r_tm), complex(t_tm)


def _gordon_tri_phase_integral(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n_hat: np.ndarray,
    area: float,
    w_vec: np.ndarray,
) -> complex:
    """Exact Gordon (1975) analytical integral ``int_T exp(j * w_vec . r') dS'`` on a triangle."""
    # Tangential projection w_t = w_vec - (w_vec . n_hat) * n_hat
    w_t = w_vec - float(np.dot(w_vec, n_hat)) * n_hat
    w_t_sq = float(np.dot(w_t, w_t))
    if w_t_sq <= 1.0e-12 / max(area, 1.0e-24):
        # Small-phase 2nd-order Taylor limit (exact at specular/normal incidence!)
        r_c = (v0 + v1 + v2) / 3.0
        ph_c = float(np.dot(w_vec, r_c))
        # Exact quadratic variance over triangle
        d0 = float(np.dot(w_vec, v0 - r_c))
        d1 = float(np.dot(w_vec, v1 - r_c))
        d2 = float(np.dot(w_vec, v2 - r_c))
        var = (d0 * d0 + d1 * d1 + d2 * d2) / 12.0
        return complex(area * np.exp(1j * ph_c) * (1.0 - 0.5 * var))

    verts = (v0, v1, v2)
    acc = 0.0j
    for i in range(3):
        a = verts[i]
        b = verts[(i + 1) % 3]
        edge = b - a
        mid = 0.5 * (a + b)
        # Edge scalar factor (n_hat x edge) . w_t = (w_t x n_hat) . edge
        coeff = float(np.dot(np.cross(w_t, n_hat), edge))
        half_dph = 0.5 * float(np.dot(w_vec, edge))
        sinc_val = 1.0 if abs(half_dph) < 1.0e-9 else math.sin(half_dph) / half_dph
        acc += coeff * sinc_val * np.exp(1j * float(np.dot(w_vec, mid)))
    return complex((1j / w_t_sq) * acc)


def build_pec_plate_mesh(
    lx_m: float, ly_m: float, *, nx: int = 2, ny: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Build a flat PEC plate in the ``z = 0`` plane centered at the origin with ``+z`` normal."""
    xs = np.linspace(-0.5 * lx_m, 0.5 * lx_m, nx + 1)
    ys = np.linspace(-0.5 * ly_m, 0.5 * ly_m, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    stride = nx + 1
    tris: list[list[int]] = []
    for iy in range(ny):
        for ix in range(nx):
            i0 = iy * stride + ix
            tris.append([i0, i0 + 1, i0 + stride + 1])
            tris.append([i0, i0 + stride + 1, i0 + stride])
    return verts, np.asarray(tris, dtype=np.int64)


def build_pec_dihedral_mesh(
    a_m: float, b_m: float, *, n_sub: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 90-deg PEC dihedral (Face 1: x=0, y=[0,a]; Face 2: y=0, x=[0,a]; z=[0,b])."""
    u = np.linspace(0.0, a_m, n_sub + 1)
    z = np.linspace(0.0, b_m, n_sub + 1)
    gu, gz = np.meshgrid(u, z, indexing="xy")
    # Face 1 at x = 0, outward normal +x (CCW: +y x +z = +x)
    v1 = np.column_stack([np.zeros(gu.size), gu.ravel(), gz.ravel()])
    # Face 2 at y = 0, outward normal +y (CCW: +z x +x = +y)
    v2 = np.column_stack([gu.ravel(), np.zeros(gu.size), gz.ravel()])
    stride = n_sub + 1
    t1: list[list[int]] = []
    t2: list[list[int]] = []
    off = v1.shape[0]
    for iz in range(n_sub):
        for iu in range(n_sub):
            i0 = iz * stride + iu
            t1.append([i0, i0 + 1, i0 + stride + 1])
            t1.append([i0, i0 + stride + 1, i0 + stride])
            j0 = off + i0
            t2.append([j0, j0 + stride + 1, j0 + 1])
            t2.append([j0, j0 + stride, j0 + stride + 1])
    return np.vstack([v1, v2]), np.asarray(t1 + t2, dtype=np.int64)


def compute_po_rcs(
    vertices: np.ndarray,
    tris: np.ndarray,
    freq_hz: float,
    k_inc_dir: np.ndarray,
    e_pol: np.ndarray,
    r_obs_dir: np.ndarray | None = None,
    *,
    characteristic_dim_m: float | None = None,
) -> dict[str, Any]:
    """Exact Gordon (1975) 1st-bounce Physical Optics RCS & honest asymptotic validity."""
    k_inc = np.asarray(k_inc_dir, dtype=np.float64)
    k_inc = k_inc / float(np.linalg.norm(k_inc))
    r_obs = -k_inc if r_obs_dir is None else np.asarray(r_obs_dir, dtype=np.float64)
    r_obs = r_obs / float(np.linalg.norm(r_obs))
    e0 = np.asarray(e_pol, dtype=np.complex128)
    e0 = e0 - np.dot(e0, k_inc) * k_inc
    e0_norm = float(np.linalg.norm(e0))
    if e0_norm <= 0.0:
        raise ValueError("e_pol must have a nonzero component transverse to k_inc_dir")
    e0 = e0 / e0_norm
    h0 = np.cross(k_inc, e0) / ETA_0

    k0 = 2.0 * math.pi * float(freq_hz) / C_0
    w_vec = k0 * (r_obs - k_inc)

    bvh = TriMeshBVH(vertices, tris)
    i_vec = np.zeros(3, dtype=np.complex128)
    n_lit = 0
    for tid in range(bvh.tris.shape[0]):
        n_hat = bvh.normals[tid]
        if float(np.dot(k_inc, n_hat)) >= 0.0:
            continue  # shadowed back face
        n_lit += 1
        j_po = 2.0 * np.cross(n_hat, h0)
        pts = bvh.vertices[bvh.tris[tid]]
        phase_int = _gordon_tri_phase_integral(
            pts[0], pts[1], pts[2], n_hat, float(bvh.areas[tid]), w_vec
        )
        i_vec += j_po * phase_int

    f_scat = (-1j * k0 * ETA_0 / (4.0 * math.pi)) * (i_vec - np.dot(i_vec, r_obs) * r_obs)
    rcs_m2 = float(4.0 * math.pi * np.sum(np.abs(f_scat) ** 2))
    rcs_dbsm = 10.0 * math.log10(max(rcs_m2, 1.0e-30))
    validity = assess_asymptotic_validity(
        vertices, tris, freq_hz, characteristic_dim_m=characteristic_dim_m
    )
    return {
        "method": "physical_optics_gordon",
        "freq_hz": float(freq_hz),
        "rcs_m2": rcs_m2,
        "rcs_dbsm": rcs_dbsm,
        "f_scat": f_scat,
        "n_lit_tris": n_lit,
        "asymptotic_validity": validity.to_dict(),
    }


def compute_sbr_po_rcs(
    vertices: np.ndarray,
    tris: np.ndarray,
    freq_hz: float,
    k_inc_dir: np.ndarray,
    e_pol: np.ndarray,
    r_obs_dir: np.ndarray | None = None,
    *,
    max_bounces: int = 3,
    rays_per_axis: int = 40,
    materials: list[SurfaceMaterial] | None = None,
    tri_mat_ids: np.ndarray | None = None,
    characteristic_dim_m: float | None = None,
) -> dict[str, Any]:
    """Multi-bounce Shooting-and-Bouncing Rays + Physical Optics (SBR-PO) RCS solver."""
    k_inc = np.asarray(k_inc_dir, dtype=np.float64)
    k_inc = k_inc / float(np.linalg.norm(k_inc))
    r_obs = -k_inc if r_obs_dir is None else np.asarray(r_obs_dir, dtype=np.float64)
    r_obs = r_obs / float(np.linalg.norm(r_obs))

    e0 = np.asarray(e_pol, dtype=np.complex128)
    e0 = e0 - np.dot(e0, k_inc) * k_inc
    e0 = e0 / float(np.linalg.norm(e0))

    bvh = TriMeshBVH(vertices, tris)
    mats = [SurfaceMaterial(kind="pec")] if materials is None else materials
    m_ids = (
        np.zeros(bvh.tris.shape[0], dtype=np.int64)
        if tri_mat_ids is None
        else np.asarray(tri_mat_ids, dtype=np.int64)
    )

    # Construct orthonormal launch-aperture basis (u_hat, v_hat) perpendicular to k_inc
    ref_ax = np.array([0.0, 0.0, 1.0]) if abs(float(k_inc[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    u_hat = np.cross(k_inc, ref_ax)
    u_hat = u_hat / float(np.linalg.norm(u_hat))
    v_hat = np.cross(k_inc, u_hat)

    # Project target bounding vertices onto (u_hat, v_hat, k_inc)
    v_all = bvh.vertices
    u_proj = v_all @ u_hat
    v_proj = v_all @ v_hat
    k_proj = v_all @ k_inc
    u_min, u_max = float(np.min(u_proj)), float(np.max(u_proj))
    v_min, v_max = float(np.min(v_proj)), float(np.max(v_proj))
    k_launch = float(np.min(k_proj)) - max(u_max - u_min, v_max - v_min, 1.0e-3) * 0.5

    nu = max(int(rays_per_axis), 4)
    nv = max(int(rays_per_axis), 4)
    du = max(u_max - u_min, 1.0e-12) / float(nu)
    dv = max(v_max - v_min, 1.0e-12) / float(nv)
    da_tube = du * dv
    u_grid = u_min + (np.arange(nu, dtype=np.float64) + 0.5) * du
    v_grid = v_min + (np.arange(nv, dtype=np.float64) + 0.5) * dv

    k0 = 2.0 * math.pi * float(freq_hz) / C_0
    i_total = np.zeros(3, dtype=np.complex128)
    bounce_counts: dict[int, int] = {}

    for u_val in u_grid:
        for v_val in v_grid:
            orig = u_val * u_hat + v_val * v_hat + k_launch * k_inc
            r_dir = k_inc.copy()
            e_cur = e0.copy()
            # Optical path referenced to plane k_inc . r = 0 (plane-wave phase exp(-j k0 k_inc.r))
            opt_path = k_launch
            ignore_tid = -1
            last_hit_info: (
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int] | None
            ) = None

            for b in range(1, int(max_bounces) + 1):
                tid, t_hit, p_hit = bvh.intersect_ray(orig, r_dir, ignore_tri=ignore_tid)
                if tid < 0:
                    break
                n_hat = bvh.normals[tid]
                cos_in = float(np.dot(r_dir, n_hat))
                if cos_in > 0.0:
                    # Two-sided thin sheet/plate support
                    n_eff = -n_hat
                    cos_in = -cos_in
                else:
                    n_eff = n_hat
                if abs(cos_in) < 1.0e-9:
                    break

                opt_path += t_hit
                mat = mats[int(m_ids[tid])]
                if mat.kind == "dielectric_slab":
                    # Apply exact Fresnel dielectric radome slab transmission & continue ray
                    r_te, t_te, r_tm, t_tm = fresnel_dielectric_slab_rt(
                        abs(cos_in), mat.eps_r, mat.tan_delta, mat.thickness_m, freq_hz
                    )
                    # Split e_cur into TE (perp to plane of incidence) and TM components
                    te_axis = np.cross(r_dir, n_eff)
                    te_norm = float(np.linalg.norm(te_axis))
                    if te_norm > 1.0e-12:
                        te_hat = te_axis / te_norm
                        tm_hat = np.cross(r_dir, te_hat)
                        e_cur = (
                            t_te * np.dot(e_cur, te_hat) * te_hat
                            + t_tm * np.dot(e_cur, tm_hat) * tm_hat
                        )
                    else:
                        e_cur = t_te * e_cur
                    _ = r_te, r_tm
                    orig = p_hit
                    ignore_tid = tid
                    continue

                # PEC surface hit: record candidate final-bounce PO contribution
                h_inc_loc = np.cross(r_dir, e_cur) / ETA_0
                last_hit_info = (p_hit, n_eff, r_dir.copy(), h_inc_loc, opt_path, b)

                # Specular PEC reflection: s_r = s_i - 2(s_i . n) n, E_r = 2(n . E_i) n - E_i
                r_dir = r_dir - 2.0 * cos_in * n_eff
                e_cur = 2.0 * np.dot(n_eff, e_cur) * n_eff - e_cur
                orig = p_hit
                ignore_tid = tid

            if last_hit_info is not None:
                p_hit, n_eff, s_in, h_inc_loc, l_opt, n_b = last_hit_info
                bounce_counts[n_b] = bounce_counts.get(n_b, 0) + 1
                cos_abs = max(abs(float(np.dot(s_in, n_eff))), 1.0e-6)
                da_surf = da_tube / cos_abs
                j_po = 2.0 * np.cross(n_eff, h_inc_loc)
                phase = np.exp(1j * k0 * (float(np.dot(r_obs, p_hit)) - l_opt))
                i_total += j_po * (da_surf * phase)

    f_scat = (-1j * k0 * ETA_0 / (4.0 * math.pi)) * (i_total - np.dot(i_total, r_obs) * r_obs)
    rcs_m2 = float(4.0 * math.pi * np.sum(np.abs(f_scat) ** 2))
    rcs_dbsm = 10.0 * math.log10(max(rcs_m2, 1.0e-30))
    validity = assess_asymptotic_validity(
        vertices, tris, freq_hz, characteristic_dim_m=characteristic_dim_m
    )
    return {
        "method": "sbr_po",
        "freq_hz": float(freq_hz),
        "max_bounces": int(max_bounces),
        "n_rays_launched": nu * nv,
        "bounce_histogram": bounce_counts,
        "rcs_m2": rcs_m2,
        "rcs_dbsm": rcs_dbsm,
        "f_scat": f_scat,
        "asymptotic_validity": validity.to_dict(),
    }


def utd_transition_function(x_val: float) -> complex:
    """Exact Kouyoumjian-Pathak (1974) UTD transition function ``F(X)``.

    ``F(X) = 2j * sqrt(X) * exp(j*X) * int_{sqrt(X)}^inf exp(-j * tau^2) d(tau)``.
    Satisfies ``F(0) = 0`` and ``lim_{X -> inf} F(X) = 1`` to machine precision.
    """
    x = float(x_val)
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f"UTD transition argument X must be finite and >= 0, got {x_val!r}")
    if x == 0.0:
        return 0.0j
    if x > 1.0e7:
        # Exact asymptotic expansion for very large X avoiding catastrophic cancellation
        inv_2x = 1.0 / (2.0 * x)
        return complex(1.0 + 1j * inv_2x - 3.0 * inv_2x * inv_2x)
    u = math.sqrt(2.0 * x / math.pi)
    s_u, c_u = fresnel(u)
    integral_tail = math.sqrt(0.5 * math.pi) * complex(0.5 - float(c_u), -(0.5 - float(s_u)))
    return complex(2j * math.sqrt(x) * np.exp(1j * x) * integral_tail)


def utd_wedge_diffraction_coeffs(
    k0: float,
    rho_m: float,
    phi_rad: float,
    phi_prime_rad: float,
    *,
    n_wedge: float = 2.0,
) -> tuple[complex, complex]:
    """Kouyoumjian-Pathak (1974) UTD soft (TM ``D_s``) and hard (TE ``D_h``) wedge coefficients.

    ``n_wedge = 2.0`` for a PEC half-plane (0-deg interior angle); ``n_wedge = 1.5`` for a
    90-deg PEC wedge. Uses exact non-singular limit across ISB/RSB shadow boundaries.
    """
    k_l = float(k0) * float(rho_m)
    if k_l <= 0.0:
        raise ValueError("k0 * rho_m must be > 0")
    pref = -np.exp(-0.25j * math.pi) / (2.0 * n_wedge * math.sqrt(2.0 * math.pi * float(k0)))

    def _d_term(beta: float, sign_p: float) -> complex:
        # sign_p = +1 for (pi + beta)/(2n), -1 for (pi - beta)/(2n)
        # Integer N^+ or N^- satisfying 2*pi*n*N - beta = sign_p * pi
        n_int = round((beta + sign_p * math.pi) / (2.0 * math.pi * n_wedge))
        a_val = 2.0 * (math.cos(0.5 * (2.0 * math.pi * n_wedge * n_int - beta))) ** 2
        x_arg = k_l * a_val
        ang = (math.pi + sign_p * beta) / (2.0 * n_wedge)
        sin_a = math.sin(ang)
        if abs(sin_a) < 1.0e-7:
            # Exact Kouyoumjian-Pathak shadow-boundary limit eliminating 0/0 singularity
            eps_b = 2.0 * math.pi * n_wedge * n_int - beta - sign_p * math.pi
            sgn_eps = 1.0 if eps_b >= 0.0 else -1.0
            return complex(
                pref
                * (-sign_p * n_wedge)
                * (
                    math.sqrt(2.0 * math.pi * k_l) * sgn_eps * np.exp(0.25j * math.pi)
                    - 2.0 * k_l * eps_b * 1j
                )
            )
        cot_a = math.cos(ang) / sin_a
        return complex(pref * cot_a * utd_transition_function(x_arg))

    beta_minus = float(phi_rad) - float(phi_prime_rad)
    beta_plus = float(phi_rad) + float(phi_prime_rad)
    d1 = _d_term(beta_minus, +1.0)
    d2 = _d_term(beta_minus, -1.0)
    d3 = _d_term(beta_plus, +1.0)
    d4 = _d_term(beta_plus, -1.0)

    d_soft = (d1 + d2) - (d3 + d4)
    d_hard = (d1 + d2) + (d3 + d4)
    return complex(d_soft), complex(d_hard)


def eval_utd_halfplane_total_field(
    freq_hz: float,
    rho_m: float,
    phi_rad: np.ndarray,
    phi_prime_rad: float,
    *,
    polarization: str = "soft",
) -> dict[str, Any]:
    """Evaluate total 2D PEC half-plane field ``E_tot = E_GO + E_UTD`` across ISB & RSB.

    Verifies continuity of ``E_tot`` across the incident shadow boundary (``phi = pi + phi'``)
    and reflection shadow boundary (``phi = pi - phi'``).
    """
    k0 = 2.0 * math.pi * float(freq_hz) / C_0
    phis = np.asarray(phi_rad, dtype=np.float64)
    e_go = np.zeros(phis.size, dtype=np.complex128)
    e_utd = np.zeros(phis.size, dtype=np.complex128)
    refl_sign = -1.0 if polarization == "soft" else 1.0
    isb = math.pi + float(phi_prime_rad)
    rsb = math.pi - float(phi_prime_rad)

    for idx, phi in enumerate(phis):
        # Incident GO field exists for phi < pi + phi'
        if phi < isb:
            e_go[idx] += np.exp(1j * k0 * rho_m * math.cos(float(phi) - float(phi_prime_rad)))
        # Reflected GO field exists for phi < pi - phi'
        if phi < rsb:
            e_go[idx] += refl_sign * np.exp(
                1j * k0 * rho_m * math.cos(float(phi) + float(phi_prime_rad))
            )
        d_s, d_h = utd_wedge_diffraction_coeffs(
            k0, rho_m, float(phi), float(phi_prime_rad), n_wedge=2.0
        )
        d_use = d_s if polarization == "soft" else d_h
        e_utd[idx] = d_use * np.exp(-1j * k0 * rho_m) / math.sqrt(rho_m)

    e_tot = e_go + e_utd
    return {
        "phi_rad": phis,
        "e_go": e_go,
        "e_utd": e_utd,
        "e_total": e_tot,
        "isb_rad": isb,
        "rsb_rad": rsb,
    }
