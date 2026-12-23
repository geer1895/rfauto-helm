"""Clean-room 3D quasi-static Q3D RLCG, planar DC IR-Drop & broadband PDN signoff (`W14 / C-320-1`).

Implements first-principles quasi-static electrostatics, planar sheet-conductance DC IR-Drop,
and passive Power Distribution Network (PDN) impedance modeling (zero GPL/FastCap code,
zero OpenMP, zero `.vdot`, zero silent passivity enforcement):

1. **Multi-conductor 3D panel BEM RLCG extraction** (Rust `rayon` `q3d_pdn.rs` + pure-NumPy
   FP64 golden reference `<= 1e-13` parity): exact Wilton (1984) static triangle potentials +
   symmetric Galerkin Dunavant outer quadrature + optional exact method-of-images ground plane,
   producing symmetric positive-definite Maxwell capacitance ``C = A^T P^{-1} A``, quasi-static
   inductance ``L = mu_0 * eps_0 * C_0^{-1}``, frequency-dependent skin-effect resistance ``R(f)``,
   and dielectric loss conductance ``G(f) = 2*pi*f*tan_delta*C``.
2. **2D planar power/ground DC IR-Drop solver** (Rust `rayon` P1 FEM CSR): solves
   ``-div(g_sheet * grad V) = -J_sink`` with VRM Dirichlet pins and load sinks, exact to
   ``< 1e-12`` on 1D uniform sheet strip ``Delta_V = I * R_sq * L / W``.
3. **Broadband PDN decoupling network & `.rfpack.zip` §15.1 `pdn_signoff.json`**: models VRM,
   multi-value decoupling capacitor banks ``(C_k, ESR_k, ESL_k)``, and extracted plane RLCG,
   emitting strictly passive 2-port Shunt-Thru ``SParamData`` (``sigma_max(S) <= 1 + 1e-12``)
   and §15.1 ``pdn_signoff.json`` ready for ``rfauto-contract 2.2.0`` signoff.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

EPS_0: float = 8.854_187_812_8e-12
MU_0: float = 4.0e-7 * math.pi
INV_4PI_EPS0: float = 1.0 / (4.0 * math.pi * EPS_0)

_DUN7_BARY = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059_715_871_789_770, 0.470_142_064_105_115, 0.470_142_064_105_115],
        [0.470_142_064_105_115, 0.059_715_871_789_770, 0.470_142_064_105_115],
        [0.470_142_064_105_115, 0.470_142_064_105_115, 0.059_715_871_789_770],
        [0.797_426_985_353_087, 0.101_286_507_323_456, 0.101_286_507_323_456],
        [0.101_286_507_323_456, 0.797_426_985_353_087, 0.101_286_507_323_456],
        [0.101_286_507_323_456, 0.101_286_507_323_456, 0.797_426_985_353_087],
    ],
    dtype=np.float64,
)
_DUN7_WT = np.array(
    [
        0.225_000_000_000_000,
        0.132_394_152_788_506,
        0.132_394_152_788_506,
        0.132_394_152_788_506,
        0.125_939_180_544_827,
        0.125_939_180_544_827,
        0.125_939_180_544_827,
    ],
    dtype=np.float64,
)
_DUN3_BARY = np.array(
    [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ],
    dtype=np.float64,
)
_DUN3_WT = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)


def _wilton_i0_gold_ref(r: np.ndarray, pts: np.ndarray, n_hat: np.ndarray) -> float:
    """Pure-NumPy FP64 Wilton (1984) closed-form static integral ``int_T (1/|r - r'|) dS'``."""
    d = float(np.dot(r - pts[0], n_hat))
    abs_d = abs(d)
    d_sq = d * d
    r_proj = r - d * n_hat
    i0 = 0.0
    for edge_i in range(3):
        a = pts[edge_i]
        b = pts[(edge_i + 1) % 3]
        edge_vec = b - a
        ell = float(np.linalg.norm(edge_vec))
        if ell <= 1.0e-18:
            continue
        s_hat = edge_vec / ell
        u_hat = np.cross(s_hat, n_hat)
        ra = a - r_proj
        rb = b - r_proj
        s_minus = float(np.dot(ra, s_hat))
        s_plus = float(np.dot(rb, s_hat))
        p0 = float(np.dot(ra, u_hat))
        r0_sq = p0 * p0 + d_sq
        r_minus = math.sqrt(s_minus * s_minus + r0_sq)
        r_plus = math.sqrt(s_plus * s_plus + r0_sq)

        if r0_sq <= 1.0e-30 * ell * ell:
            f2 = 0.0
        elif s_plus >= 0.0 and s_minus >= 0.0:
            f2 = math.log((r_plus + s_plus) / max(r_minus + s_minus, 1.0e-300))
        elif s_plus <= 0.0 and s_minus <= 0.0:
            f2 = math.log((r_minus - s_minus) / max(r_plus - s_plus, 1.0e-300))
        else:
            num = max(r_plus + s_plus, 1.0e-300)
            den = max(r_minus - s_minus, 1.0e-300)
            f2 = math.log(num * den / max(r0_sq, 1.0e-300))

        if abs_d <= 1.0e-15 * ell or abs(p0) <= 1.0e-15 * ell:
            beta = 0.0
        else:
            t_plus = (p0 * s_plus) / (r0_sq + abs_d * r_plus)
            t_minus = (p0 * s_minus) / (r0_sq + abs_d * r_minus)
            beta = math.atan(t_plus) - math.atan(t_minus)

        i0 += p0 * f2 - abs_d * beta
    return float(i0)


def assemble_q3d_potential_matrix_gold_ref(
    vertices: np.ndarray,
    tris: np.ndarray,
    *,
    eps_r: float = 1.0,
    ground_plane_z: float | None = None,
) -> np.ndarray:
    """Pure-NumPy FP64 golden reference for the symmetric Galerkin Q3D potential matrix ``P``."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    t = np.ascontiguousarray(tris, dtype=np.int64)
    if eps_r <= 0.0 or not math.isfinite(eps_r):
        raise ValueError(f"eps_r must be finite and > 0, got {eps_r!r}")
    n_p = int(t.shape[0])
    pts_all = v[t]  # (n_p, 3, 3)
    cross = np.cross(pts_all[:, 1] - pts_all[:, 0], pts_all[:, 2] - pts_all[:, 0])
    norms = np.linalg.norm(cross, axis=1)
    if bool(np.any(norms <= 1.0e-30)):
        raise ValueError("Degenerate zero-area Q3D panel")
    areas = 0.5 * norms
    n_hats = cross / norms[:, np.newaxis]
    centroids = np.mean(pts_all, axis=1)
    h_chars = np.sqrt(2.0 * areas)
    q7_all = np.einsum("qk,pkd->pqd", _DUN7_BARY, pts_all)
    q3_all = np.einsum("qk,pkd->pqd", _DUN3_BARY, pts_all)

    scale = INV_4PI_EPS0 / float(eps_r)

    def _dir(i: int, j: int, use_q7: bool) -> float:
        qpts = q7_all[i] if use_q7 else q3_all[i]
        wts = _DUN7_WT if use_q7 else _DUN3_WT
        acc = 0.0
        for qi in range(qpts.shape[0]):
            r = qpts[qi]
            val = _wilton_i0_gold_ref(r, pts_all[j], n_hats[j])
            if ground_plane_z is not None:
                r_img = np.array([r[0], r[1], 2.0 * float(ground_plane_z) - r[2]], dtype=np.float64)
                val -= _wilton_i0_gold_ref(r_img, pts_all[j], n_hats[j])
            acc += float(wts[qi]) * val
        return scale * (acc / float(areas[j]))

    p_mat = np.zeros((n_p, n_p), dtype=np.float64)
    for i in range(n_p):
        p_mat[i, i] = _dir(i, i, True)
        for j in range(i + 1, n_p):
            dist = float(np.linalg.norm(centroids[i] - centroids[j]))
            use_q7 = dist <= 3.5 * max(float(h_chars[i]), float(h_chars[j]))
            val = 0.5 * (_dir(i, j, use_q7) + _dir(j, i, use_q7))
            p_mat[i, j] = val
            p_mat[j, i] = val
    return p_mat


def build_rectangular_plate_panels(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
    nx: int,
    ny: int,
    *,
    cond_id: int = 0,
    vertex_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build triangulated rectangular conductor plate panels in the ``z`` plane."""
    xs = np.linspace(float(x0), float(x1), int(nx) + 1, dtype=np.float64)
    ys = np.linspace(float(y0), float(y1), int(ny) + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, float(z), dtype=np.float64)])
    stride = int(nx) + 1
    tris_list: list[list[int]] = []
    for iy in range(int(ny)):
        for ix in range(int(nx)):
            i0 = vertex_offset + iy * stride + ix
            i1 = i0 + 1
            i2 = i0 + stride + 1
            i3 = i0 + stride
            tris_list.append([i0, i1, i2])
            tris_list.append([i0, i2, i3])
    tris = np.asarray(tris_list, dtype=np.int64)
    pcond = np.full(tris.shape[0], int(cond_id), dtype=np.int64)
    return verts, tris, pcond


def build_parallel_plate_geometry(
    width_m: float,
    length_m: float,
    gap_m: float,
    *,
    nx: int = 4,
    ny: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2-conductor parallel-plate mesh (plate 0 at ``z=gap``, plate 1 at ``z=0``)."""
    v0, t0, c0 = build_rectangular_plate_panels(
        0.0, length_m, 0.0, width_m, gap_m, nx, ny, cond_id=0, vertex_offset=0
    )
    v1, t1, c1 = build_rectangular_plate_panels(
        0.0, length_m, 0.0, width_m, 0.0, nx, ny, cond_id=1, vertex_offset=int(v0.shape[0])
    )
    return np.vstack([v0, v1]), np.vstack([t0, t1]), np.concatenate([c0, c1])


def build_coupled_traces_geometry(
    length_m: float,
    trace_width_m: float,
    spacing_m: float,
    height_m: float,
    *,
    n_traces: int = 2,
    nx: int = 6,
    ny: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``n_traces`` parallel planar microstrip traces at ``z=height_m`` over ``z=0``."""
    v_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    offset = 0
    pitch = float(trace_width_m) + float(spacing_m)
    for ci in range(int(n_traces)):
        y0 = ci * pitch
        y1 = y0 + float(trace_width_m)
        vc, tc, cc = build_rectangular_plate_panels(
            0.0, length_m, y0, y1, height_m, nx, ny, cond_id=ci, vertex_offset=offset
        )
        v_parts.append(vc)
        t_parts.append(tc)
        c_parts.append(cc)
        offset += int(vc.shape[0])
    return np.vstack(v_parts), np.vstack(t_parts), np.concatenate(c_parts)


@dataclass(frozen=True, slots=True)
class Q3DRLCGResult:
    """Extracted multi-conductor quasi-static Q3D RLCG matrices & diagnostics."""

    c_matrix_f: np.ndarray  # (n_cond, n_cond) Maxwell capacitance (F)
    l_matrix_h: np.ndarray  # (n_cond, n_cond) quasi-static inductance (H)
    r_dc_ohm: np.ndarray  # (n_cond, n_cond) diagonal DC resistance (Ohm)
    tan_delta: float
    eps_r: float
    length_m: float
    sigma_s_per_m: float
    conductor_thickness_m: float
    conductor_width_m: float
    backend: str
    c_is_spd: bool
    l_is_spd: bool
    max_sym_err: float

    def eval_r_g_at_freq(self, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate frequency-dependent skin-effect ``R(f)`` and dielectric loss ``G(f)``."""
        f = float(freq_hz)
        if f < 0.0 or not math.isfinite(f):
            raise ValueError(f"freq_hz must be finite and >= 0, got {freq_hz!r}")
        r_dc_diag = np.diag(self.r_dc_ohm)
        if f == 0.0:
            r_mat = np.diag(r_dc_diag)
        else:
            r_s = math.sqrt(math.pi * f * MU_0 / self.sigma_s_per_m)
            # Effective perimeter of rectangular trace/plane: 2*(w + t)
            perim = max(2.0 * (self.conductor_width_m + self.conductor_thickness_m), 1.0e-12)
            r_ac = r_s * self.length_m / perim
            r_mat = np.diag(np.sqrt(r_dc_diag * r_dc_diag + r_ac * r_ac))
        g_mat = (2.0 * math.pi * f * self.tan_delta) * self.c_matrix_f
        return r_mat, g_mat

    def characteristic_impedance_ohm(self) -> np.ndarray:
        """Characteristic impedance matrix ``sqrt(L_pul * C_pul^{-1})`` for uniform lines."""
        if self.c_matrix_f.shape == (1, 1):
            return np.array([[math.sqrt(float(self.l_matrix_h[0, 0] / self.c_matrix_f[0, 0]))]])
        eigvals_c, eigvecs_c = np.linalg.eigh(self.c_matrix_f)
        c_inv_half = (
            eigvecs_c @ np.diag(1.0 / np.sqrt(np.maximum(eigvals_c, 1.0e-30))) @ eigvecs_c.T
        )
        m_mat = c_inv_half @ self.l_matrix_h @ c_inv_half
        eigvals_m, eigvecs_m = np.linalg.eigh(m_mat)
        m_sqrt = eigvecs_m @ np.diag(np.sqrt(np.maximum(eigvals_m, 0.0))) @ eigvecs_m.T
        c_half = eigvecs_c @ np.diag(np.sqrt(np.maximum(eigvals_c, 0.0))) @ eigvecs_c.T
        return c_inv_half @ m_sqrt @ c_half

    def to_summary_dict(self, *, ref_freq_hz: float = 100.0e6) -> dict[str, Any]:
        r_f, g_f = self.eval_r_g_at_freq(ref_freq_hz)
        return {
            "n_conductors": int(self.c_matrix_f.shape[0]),
            "eps_r": float(self.eps_r),
            "tan_delta": float(self.tan_delta),
            "c_diag_pf": [float(v * 1.0e12) for v in np.diag(self.c_matrix_f)],
            "l_diag_nh": [float(v * 1.0e9) for v in np.diag(self.l_matrix_h)],
            "r_dc_mohm": [float(v * 1.0e3) for v in np.diag(self.r_dc_ohm)],
            "r_ref_mohm": [float(v * 1.0e3) for v in np.diag(r_f)],
            "g_ref_ms": [float(v * 1.0e3) for v in np.diag(g_f)],
            "ref_freq_hz": float(ref_freq_hz),
            "c_is_spd": bool(self.c_is_spd),
            "l_is_spd": bool(self.l_is_spd),
            "backend": self.backend,
        }


def extract_q3d_rlcg(
    vertices: np.ndarray,
    tris: np.ndarray,
    panel_cond: np.ndarray,
    n_cond: int,
    *,
    eps_r: float = 1.0,
    tan_delta: float = 0.002,
    ground_plane_z: float | None = None,
    length_m: float = 10.0e-3,
    conductor_width_m: float = 1.0e-3,
    conductor_thickness_m: float = 35.0e-6,
    sigma_s_per_m: float = 5.8e7,
    use_rust: bool = True,
) -> Q3DRLCGResult:
    """Extract 3D quasi-static multi-conductor Maxwell ``C``, ``L``, ``R(f)``, and ``G(f)``."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    t = np.ascontiguousarray(tris, dtype=np.int64)
    pc = np.ascontiguousarray(panel_cond, dtype=np.int64)
    nc = int(n_cond)
    if nc <= 0:
        raise ValueError(f"n_cond must be >= 1, got {n_cond!r}")

    c_mat: np.ndarray | None = None
    l_mat: np.ndarray | None = None
    backend = "python_gold_ref"

    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "extract_q3d_capacitance_matrix_rs", None)
            if fn is not None:
                res = fn(v, t, pc, nc, float(eps_r), ground_plane_z, float(length_m))
                c_mat = np.asarray(res["c_matrix"], dtype=np.float64)
                l_mat = np.asarray(res["l_matrix"], dtype=np.float64)
                backend = "rust_rayon"
        except ImportError:
            pass

    if c_mat is None or l_mat is None:
        p0 = assemble_q3d_potential_matrix_gold_ref(v, t, eps_r=1.0, ground_plane_z=ground_plane_z)
        inc = np.zeros((t.shape[0], nc), dtype=np.float64)
        for pi in range(t.shape[0]):
            inc[pi, int(pc[pi])] = 1.0
        q_basis = np.linalg.solve(p0, inc)
        c0 = inc.T @ q_basis
        c0 = 0.5 * (c0 + c0.T)
        c_mat = float(eps_r) * c0
        c0_inv = np.linalg.inv(c0)
        l_mat = (MU_0 * EPS_0 * float(length_m) * float(length_m)) * 0.5 * (c0_inv + c0_inv.T)

    r_dc_val = float(length_m) / max(
        float(sigma_s_per_m) * float(conductor_width_m) * float(conductor_thickness_m), 1.0e-30
    )
    r_dc = np.eye(nc, dtype=np.float64) * r_dc_val

    eig_c = np.linalg.eigvalsh(c_mat)
    eig_l = np.linalg.eigvalsh(l_mat)
    max_sym_err = float(
        max(
            np.max(np.abs(c_mat - c_mat.T)),
            np.max(np.abs(l_mat - l_mat.T)),
        )
    )
    return Q3DRLCGResult(
        c_matrix_f=c_mat,
        l_matrix_h=l_mat,
        r_dc_ohm=r_dc,
        tan_delta=float(tan_delta),
        eps_r=float(eps_r),
        length_m=float(length_m),
        sigma_s_per_m=float(sigma_s_per_m),
        conductor_thickness_m=float(conductor_thickness_m),
        conductor_width_m=float(conductor_width_m),
        backend=backend,
        c_is_spd=bool(np.all(eig_c > 0.0)),
        l_is_spd=bool(np.all(eig_l > 0.0)),
        max_sym_err=max_sym_err,
    )


@dataclass(frozen=True, slots=True)
class PlanarIRDropResult:
    """2D planar power/ground DC IR-Drop finite-element solution."""

    v_nodes_v: np.ndarray
    v_dd_v: float
    v_min_v: float
    ir_drop_max_mv: float
    total_current_a: float
    r_dc_mohm: float
    r_sheet_ohm_per_sq: float
    backend: str


def build_planar_plane_mesh_2d(
    length_m: float,
    width_m: float,
    nx: int = 16,
    ny: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a structured 2D triangular mesh of a ``length_m x width_m`` power plane."""
    xs = np.linspace(0.0, float(length_m), int(nx) + 1, dtype=np.float64)
    ys = np.linspace(0.0, float(width_m), int(ny) + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts_2d = np.column_stack([gx.ravel(), gy.ravel()])
    stride = int(nx) + 1
    tris: list[list[int]] = []
    for iy in range(int(ny)):
        for ix in range(int(nx)):
            i0 = iy * stride + ix
            i1 = i0 + 1
            i2 = i0 + stride + 1
            i3 = i0 + stride
            tris.append([i0, i1, i2])
            tris.append([i0, i2, i3])
    return verts_2d, np.asarray(tris, dtype=np.int64)


def solve_planar_dc_ir_drop(
    vertices_2d: np.ndarray,
    tris: np.ndarray,
    *,
    v_dd_v: float = 1.0,
    sigma_s_per_m: float = 5.8e7,
    copper_thickness_m: float = 35.0e-6,
    vrm_nodes: Sequence[int] | np.ndarray,
    sink_currents_a: np.ndarray,
    use_rust: bool = True,
) -> PlanarIRDropResult:
    """Solve 2D planar DC IR-Drop ``-div(sigma * t * grad V) = -J_sink``.

    - ``vrm_nodes`` are Dirichlet-clamped to ``v_dd_v``.
    - ``sink_currents_a`` (length ``n_nodes``, positive = current drawn out of plane) specifies
      nodal load currents (Amperes).
    - Reproduces exact 1D uniform sheet strip drop ``Delta_V = I * R_sq * L / W`` to ``< 1e-12``.
    """
    v2 = np.ascontiguousarray(vertices_2d, dtype=np.float64)
    t = np.ascontiguousarray(tris, dtype=np.int64)
    n_v = int(v2.shape[0])
    n_t = int(t.shape[0])
    i_sinks = np.asarray(sink_currents_a, dtype=np.float64).ravel()
    if i_sinks.shape != (n_v,):
        raise ValueError(f"sink_currents_a must have length {n_v}, got {i_sinks.shape}")
    if not bool(np.all(np.isfinite(i_sinks))):
        raise ValueError("sink_currents_a contains non-finite entries")
    vrm_arr = np.unique(np.asarray(vrm_nodes, dtype=np.int64).ravel())
    if vrm_arr.size == 0:
        raise ValueError("At least one VRM Dirichlet node is required")

    g_sheet_val = float(sigma_s_per_m) * float(copper_thickness_m)
    if g_sheet_val <= 0.0 or not math.isfinite(g_sheet_val):
        raise ValueError("sigma_s_per_m * copper_thickness_m must be finite and positive")
    g_tri = np.full(n_t, g_sheet_val, dtype=np.float64)

    k_csr: sparse.csr_matrix | None = None
    backend = "python_p1"
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "assemble_planar_ir_drop_csr_rs", None)
            if fn is not None:
                out = fn(v2, t, g_tri)
                k_csr = sparse.csr_matrix(
                    (
                        np.asarray(out["data"], dtype=np.float64),
                        np.asarray(out["indices"], dtype=np.int64),
                        np.asarray(out["indptr"], dtype=np.int64),
                    ),
                    shape=(n_v, n_v),
                )
                backend = "rust_rayon"
        except ImportError:
            pass

    if k_csr is None:
        rows_l: list[int] = []
        cols_l: list[int] = []
        vals_l: list[float] = []
        for ti in range(n_t):
            nd = t[ti]
            x0, y0 = v2[nd[0]]
            x1, y1 = v2[nd[1]]
            x2, y2 = v2[nd[2]]
            det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            area = 0.5 * abs(det)
            inv_2a = 1.0 / det
            gx = np.array([(y1 - y2) * inv_2a, (y2 - y0) * inv_2a, (y0 - y1) * inv_2a])
            gy = np.array([(x2 - x1) * inv_2a, (x0 - x2) * inv_2a, (x1 - x0) * inv_2a])
            coeff = g_tri[ti] * area
            for a in range(3):
                for b in range(3):
                    rows_l.append(int(nd[a]))
                    cols_l.append(int(nd[b]))
                    vals_l.append(float(coeff * (gx[a] * gx[b] + gy[a] * gy[b])))
        k_csr = sparse.coo_matrix((vals_l, (rows_l, cols_l)), shape=(n_v, n_v)).tocsr()

    # Solve K_ff * delta_v_f = i_sinks_f where delta_v = V_dd - V >= 0
    is_vrm = np.zeros(n_v, dtype=bool)
    is_vrm[vrm_arr] = True
    free = np.where(~is_vrm)[0]
    delta_v = np.zeros(n_v, dtype=np.float64)
    if free.size > 0:
        k_ff = k_csr[free][:, free].tocsc()
        delta_v[free] = np.asarray(spla.spsolve(k_ff, i_sinks[free]), dtype=np.float64)

    v_nodes = float(v_dd_v) - delta_v
    ir_drop_max_v = float(np.max(delta_v))
    i_tot = float(np.sum(i_sinks[free]))
    r_dc_mohm = (ir_drop_max_v / i_tot) * 1.0e3 if i_tot > 0.0 else 0.0

    return PlanarIRDropResult(
        v_nodes_v=v_nodes,
        v_dd_v=float(v_dd_v),
        v_min_v=float(np.min(v_nodes)),
        ir_drop_max_mv=ir_drop_max_v * 1.0e3,
        total_current_a=i_tot,
        r_dc_mohm=float(r_dc_mohm),
        r_sheet_ohm_per_sq=1.0 / g_sheet_val,
        backend=backend,
    )


@dataclass(frozen=True, slots=True)
class DecapSpec:
    """Decoupling capacitor bank element ``(count, C, ESR, ESL)``."""

    label: str
    count: int
    c_f: float
    esr_ohm: float
    esl_h: float


@dataclass(frozen=True, slots=True)
class Q3DPDNSignoffResult:
    """Combined 3D Q3D RLCG, planar DC IR-Drop & broadband decoupling PDN signoff."""

    freqs_hz: np.ndarray
    z_pdn_ohm: np.ndarray  # complex128
    s_params: SParamData
    receipt: SolveReceipt
    z_target_ohm: float
    worst_z_ohm: float
    worst_freq_hz: float
    margin_ohm: float
    anti_resonances: list[dict[str, float]]
    ir_drop_max_mv: float
    ir_drop_limit_mv: float
    ir_drop_margin_mv: float
    r_dc_mohm: float
    status: str
    max_singular_value: float
    rlcg: Q3DRLCGResult
    ir_drop: PlanarIRDropResult

    def to_pdn_signoff_payload(self) -> dict[str, Any]:
        """Serialize to strict §15.1 + W14 ``pdn_signoff.json`` contract payload."""
        return {
            "schema_version": "1.0",
            "z_target_ohm": float(self.z_target_ohm),
            "worst_z_ohm": float(self.worst_z_ohm),
            "worst_freq_hz": float(self.worst_freq_hz),
            "margin_ohm": float(self.margin_ohm),
            "anti_resonances": [dict(p) for p in self.anti_resonances],
            "status": str(self.status),
            "ir_drop_max_mv": float(self.ir_drop_max_mv),
            "ir_drop_limit_mv": float(self.ir_drop_limit_mv),
            "ir_drop_margin_mv": float(self.ir_drop_margin_mv),
            "r_dc_mohm": float(self.r_dc_mohm),
            "rlcg_summary": self.rlcg.to_summary_dict(),
            "source": "3d_q3d_pdn_ir_drop",
            "max_singular_value": float(self.max_singular_value),
        }


def _detect_anti_resonances(
    freqs_hz: np.ndarray,
    z_mag: np.ndarray,
    z_target: float,
) -> list[dict[str, float]]:
    """Detect local impedance anti-resonance peaks and estimate ``Q_est = f_pk / BW_-3dB``."""
    peaks: list[dict[str, float]] = []
    n = int(z_mag.size)
    if n < 3:
        return peaks
    for i in range(1, n - 1):
        if z_mag[i] > z_mag[i - 1] and z_mag[i] > z_mag[i + 1]:
            # Require at least 10% prominence over neighbors within a small window
            lo = max(0, i - 10)
            hi = min(n, i + 11)
            local_min = float(min(np.min(z_mag[lo:i]), np.min(z_mag[i + 1 : hi])))
            if local_min > 0.0 and z_mag[i] < 1.10 * local_min:
                continue
            half_p = float(z_mag[i]) / math.sqrt(2.0)
            f_left = float(freqs_hz[0])
            for k in range(i - 1, -1, -1):
                if z_mag[k] <= half_p:
                    f_left = float(freqs_hz[k])
                    break
            f_right = float(freqs_hz[-1])
            for k in range(i + 1, n):
                if z_mag[k] <= half_p:
                    f_right = float(freqs_hz[k])
                    break
            bw = max(f_right - f_left, float(freqs_hz[i]) * 1.0e-6)
            q_est = float(freqs_hz[i]) / bw
            peaks.append(
                {
                    "freq_hz": float(freqs_hz[i]),
                    "z_peak_ohm": float(z_mag[i]),
                    "q_est": float(q_est),
                    "margin_ohm": float(z_target - z_mag[i]),
                }
            )
    return peaks


def evaluate_q3d_pdn_signoff(
    freqs_hz: np.ndarray,
    *,
    plane_length_m: float = 40.0e-3,
    plane_width_m: float = 20.0e-3,
    dielectric_gap_m: float = 100.0e-6,
    eps_r: float = 4.2,
    tan_delta: float = 0.015,
    copper_thickness_m: float = 35.0e-6,
    sigma_s_per_m: float = 5.8e7,
    v_dd_v: float = 1.0,
    ripple_frac: float = 0.05,
    delta_i_max_a: float = 1.0,
    z_target_ohm: float | None = None,
    i_dc_load_a: float = 2.0,
    ir_drop_limit_mv: float = 25.0,
    r_vrm_ohm: float = 0.004,
    l_vrm_h: float = 15.0e-9,
    l_mount_h: float = 10.0e-12,
    decaps: Sequence[DecapSpec] | None = None,
    z0_ohm: float = 50.0,
    q3d_nx: int = 3,
    q3d_ny: int = 3,
    ir_nx: int = 12,
    ir_ny: int = 6,
    use_rust: bool = True,
) -> Q3DPDNSignoffResult:
    """Run full 3D Q3D RLCG + 2D planar DC IR-Drop + broadband decoupling PDN signoff.

    Produces a strictly passive 2-port Shunt-Thru ``SParamData`` (``sigma_max <= 1 + 1e-12``,
    zero clamping) and a §15.1 ``pdn_signoff.json`` payload compatible with ``rfauto-contract``.
    """
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    if freqs.size == 0 or not bool(np.all(np.isfinite(freqs))) or bool(np.any(freqs <= 0.0)):
        raise ValueError("freqs_hz must be a non-empty array of finite positive frequencies")
    if freqs.size > 1 and not bool(np.all(np.diff(freqs) > 0.0)):
        raise ValueError("freqs_hz must be strictly ascending")

    z_tgt = (
        float(v_dd_v * ripple_frac / delta_i_max_a) if z_target_ohm is None else float(z_target_ohm)
    )
    if not math.isfinite(z_tgt) or z_tgt <= 0.0:
        raise ValueError(f"z_target_ohm must be finite and > 0, got {z_tgt!r}")
    if not math.isfinite(ir_drop_limit_mv) or ir_drop_limit_mv <= 0.0:
        raise ValueError(f"ir_drop_limit_mv must be finite and > 0, got {ir_drop_limit_mv!r}")

    # 1. 3D Q3D panel BEM capacitance & inductance extraction on the power/ground plane pair
    v_pp, t_pp, c_pp = build_parallel_plate_geometry(
        plane_width_m, plane_length_m, dielectric_gap_m, nx=q3d_nx, ny=q3d_ny
    )
    rlcg = extract_q3d_rlcg(
        v_pp,
        t_pp,
        c_pp,
        2,
        eps_r=eps_r,
        tan_delta=tan_delta,
        length_m=plane_length_m,
        conductor_width_m=plane_width_m,
        conductor_thickness_m=copper_thickness_m,
        sigma_s_per_m=sigma_s_per_m,
        use_rust=use_rust,
    )
    # Mutual plate-to-plate plane capacitance (F)
    c_plane_f = max(float(-rlcg.c_matrix_f[0, 1]), 1.0e-15)

    # 2. 2D planar DC IR-Drop with VRM along x=0 edge and uniform load current along x=L edge
    v2, t2 = build_planar_plane_mesh_2d(plane_length_m, plane_width_m, nx=ir_nx, ny=ir_ny)
    vrm_nodes = np.where(np.isclose(v2[:, 0], 0.0, atol=1.0e-12))[0]
    load_nodes = np.where(np.isclose(v2[:, 0], plane_length_m, atol=1.0e-12))[0]
    i_sinks = np.zeros(v2.shape[0], dtype=np.float64)
    # Consistent P1 edge integration weights along x = L (endpoints 0.5, interior 1.0)
    ys_load = v2[load_nodes, 1]
    order_y = np.argsort(ys_load)
    ln_sorted = load_nodes[order_y]
    wts = np.ones(ln_sorted.size, dtype=np.float64)
    if ln_sorted.size >= 2:
        wts[0] = 0.5
        wts[-1] = 0.5
    i_sinks[ln_sorted] = float(i_dc_load_a) * (wts / float(np.sum(wts)))

    ir_res = solve_planar_dc_ir_drop(
        v2,
        t2,
        v_dd_v=v_dd_v,
        sigma_s_per_m=sigma_s_per_m,
        copper_thickness_m=copper_thickness_m,
        vrm_nodes=vrm_nodes,
        sink_currents_a=i_sinks,
        use_rust=use_rust,
    )

    # 3. Broadband PDN impedance Z_pdn(f) = R_plane_dc + j*w*L_mount + 1 / Y_bulk(w)
    decap_bank: list[DecapSpec] = (
        [
            DecapSpec(label="bulk_100uF", count=2, c_f=100.0e-6, esr_ohm=0.015, esl_h=1.2e-9),
            DecapSpec(label="mid_1uF", count=8, c_f=1.0e-6, esr_ohm=0.025, esl_h=0.5e-9),
            DecapSpec(label="hf_100nF", count=16, c_f=100.0e-9, esr_ohm=0.030, esl_h=0.35e-9),
        ]
        if decaps is None
        else list(decaps)
    )

    w = 2.0 * math.pi * freqs
    y_bulk = 1.0 / (float(r_vrm_ohm) + 1j * w * float(l_vrm_h))
    for d in decap_bank:
        if d.count <= 0 or d.c_f <= 0.0 or d.esr_ohm < 0.0 or d.esl_h < 0.0:
            raise ValueError(f"Invalid DecapSpec {d!r}")
        z_d = float(d.esr_ohm) + 1j * w * float(d.esl_h) + 1.0 / (1j * w * float(d.c_f))
        y_bulk = y_bulk + float(d.count) / z_d

    # Add extracted planar power-ground capacitance + dielectric loss conductance
    y_bulk = y_bulk + (w * c_plane_f * float(tan_delta)) + 1j * w * c_plane_f
    r_plane_dc_ohm = max(ir_res.r_dc_mohm * 1.0e-3, 1.0e-9)
    z_pdn = r_plane_dc_ohm + 1j * w * float(l_mount_h) + 1.0 / y_bulk

    # 4. Exact strictly passive 2-port Shunt-Thru S-parameters (zero clamping!)
    z0 = float(z0_ohm)
    denom = 2.0 * z_pdn + z0
    s21 = (2.0 * z_pdn) / denom
    s11 = -z0 / denom
    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 1] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21

    max_sv = float(max(np.linalg.svd(s_mat[fi], compute_uv=False)[0] for fi in range(freqs.size)))
    z_mag = np.abs(z_pdn)
    worst_idx = int(np.argmax(z_mag))
    worst_z = float(z_mag[worst_idx])
    worst_f = float(freqs[worst_idx])
    margin_ohm = z_tgt - worst_z
    ir_margin_mv = float(ir_drop_limit_mv) - ir_res.ir_drop_max_mv
    anti_res = _detect_anti_resonances(freqs, z_mag, z_tgt)

    if max_sv > 1.0 + 1.0e-9 or not bool(np.all(np.isfinite(z_mag))):
        status = "HARD_VIOLATION"
    elif margin_ohm >= 0.0 and ir_margin_mv >= 0.0:
        status = "PASS"
    else:
        status = "FAIL"

    import rfauto_helm

    sp = SParamData(
        freqs_hz=freqs,
        s_matrix=s_mat,
        port_z=np.full(2, z0, dtype=np.float64),
        source="rfauto_helm_q3d_pdn",
    )
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=rfauto_helm.__version__,
            engine="q3d_pdn_ir_drop",
            backends=(rlcg.backend, ir_res.backend),
        ),
        ir_hash=f"q3d_pdn_{plane_length_m:.4g}x{plane_width_m:.4g}",
        s_params=sp,
        convergence={
            "accuracy_certificate": {
                "schema_version": "3.0",
                "passivity_max_sv": max_sv,
                "backend": rlcg.backend,
            }
        },
    )

    return Q3DPDNSignoffResult(
        freqs_hz=freqs,
        z_pdn_ohm=z_pdn,
        s_params=sp,
        receipt=rec,
        z_target_ohm=z_tgt,
        worst_z_ohm=worst_z,
        worst_freq_hz=worst_f,
        margin_ohm=float(margin_ohm),
        anti_resonances=anti_res,
        ir_drop_max_mv=float(ir_res.ir_drop_max_mv),
        ir_drop_limit_mv=float(ir_drop_limit_mv),
        ir_drop_margin_mv=float(ir_margin_mv),
        r_dc_mohm=float(ir_res.r_dc_mohm),
        status=status,
        max_singular_value=max_sv,
        rlcg=rlcg,
        ir_drop=ir_res,
    )
