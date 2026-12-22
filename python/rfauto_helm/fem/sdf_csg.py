"""Differentiable 3D Signed-Distance-Field (SDF) & Smooth CSG Implicit Geometry Primitives.

Clean-room pure NumPy/SciPy implementation (`rfauto-helm v1.5.0`, zero external CAD kernel,
zero GPL dependencies).

Sign convention:
- ``phi(x; theta) < 0`` strictly inside solid/cavity domain
- ``phi(x; theta) == 0`` on the exact boundary surface
- ``phi(x; theta) > 0`` outside

Every primitive and smooth CSG combinator provides:
- Vectorized ``eval(pts)`` -> ``(N,)``
- Analytical spatial gradient ``grad(pts)`` -> ``(N, 3)`` and outward unit normal ``normal(pts)``
- Analytical parameter sensitivity ``param_deriv(pts, name)`` -> ``(N,)`` and normal boundary
  velocity ``boundary_normal_velocity(pts, name)`` for direct coupling with ``HarmonicALEMorpher``
- Mean curvature ``mean_curvature(pts)`` and curvature-adaptive mesh sizing field ``sizing_field``
- Damped Newton surface projection ``project_points_to_sdf``
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

import numpy as np


def _as_pts(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 3:
            raise ValueError(f"Expected 3D point of length 3, got {arr.shape}")
        return arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


class SDFNode(ABC):
    """Base class for differentiable 3D SDF primitives and smooth CSG trees."""

    name: str = "sdf"

    @abstractmethod
    def eval(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate signed distance `phi(pts)` with shape `(N,)`."""

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        """Spatial gradient `grad_x phi(pts)` with shape `(N, 3)` (analytical in subclasses)."""
        p = _as_pts(pts)
        out = np.empty_like(p)
        for ax in range(3):
            dp = np.zeros(3, dtype=np.float64)
            dp[ax] = float(eps)
            out[:, ax] = (self.eval(p + dp) - self.eval(p - dp)) / (2.0 * float(eps))
        return out

    def normal(self, pts: np.ndarray) -> np.ndarray:
        """Unit outward normal `grad(phi) / ||grad(phi)||` with shape `(N, 3)`."""
        g = self.grad(pts)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        return g / np.maximum(gn, 1e-15)

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        """Analytical parameter sensitivity `d(phi) / d(param_name)` with shape `(N,)`."""
        del param_name
        return np.zeros(_as_pts(pts).shape[0], dtype=np.float64)

    def boundary_normal_velocity(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        """Normal surface velocity `v_n = -(dphi/dtheta / ||grad phi||) * n_hat` for ALE."""
        g = self.grad(pts)
        gn = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-15)
        n_hat = g / gn
        dphi = self.param_deriv(pts, param_name)[:, np.newaxis]
        return -(dphi / gn) * n_hat

    def mean_curvature(self, pts: np.ndarray, *, eps: float = 1e-5) -> np.ndarray:
        """Mean curvature `kappa = 0.5 * div(n_hat)` via central diffs of analytical normal."""
        p = _as_pts(pts)
        div = np.zeros(p.shape[0], dtype=np.float64)
        for ax in range(3):
            dp = np.zeros(3, dtype=np.float64)
            dp[ax] = float(eps)
            np_hi = self.normal(p + dp)[:, ax]
            np_lo = self.normal(p - dp)[:, ax]
            div += (np_hi - np_lo) / (2.0 * float(eps))
        return 0.5 * div

    def sizing_field(
        self,
        pts: np.ndarray,
        *,
        h_min: float,
        h_max: float,
        kappa_ref: float | None = None,
        band_width: float | None = None,
    ) -> np.ndarray:
        """Curvature-adaptive mesh sizing field `h(x) in [h_min, h_max]`.

        Tightens smoothly toward `h_min` near high-curvature boundary features (`|phi| <= band`)
        and relaxes smoothly toward `h_max` in flat or deep-bulk regions.
        """
        h_lo = float(h_min)
        h_hi = float(h_max)
        if h_lo <= 0.0 or h_hi < h_lo:
            raise ValueError(f"Expected 0 < h_min <= h_max, got ({h_min}, {h_max})")
        p = _as_pts(pts)
        phi = np.abs(self.eval(p))
        k_abs = np.abs(self.mean_curvature(p, eps=max(1e-3 * h_lo, 1e-7)))
        k_ref = float(kappa_ref) if kappa_ref is not None else (1.0 / max(2.0 * h_lo, 1e-12))
        bw = float(band_width) if band_width is not None else (3.0 * h_hi)

        # Curvature-driven target size on surface + smooth distance decay away from boundary
        surf_weight = np.exp(-((phi / max(bw, 1e-12)) ** 2))
        curv_factor = k_abs / (k_abs + max(k_ref, 1e-12))
        refine_alpha = np.clip(surf_weight * (0.25 + 0.75 * curv_factor), 0.0, 1.0)
        return h_hi - refine_alpha * (h_hi - h_lo)


class SDFSphere(SDFNode):
    """Exact differentiable 3D sphere SDF `||x - c|| - R`."""

    def __init__(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        radius: float = 0.005,
        *,
        name: str = "sphere",
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.radius = float(radius)
        if self.radius <= 0.0:
            raise ValueError(f"Sphere radius must be > 0, got {radius}")
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        return np.linalg.norm(p, axis=1) - self.radius

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        del eps
        p = _as_pts(pts) - self.center[np.newaxis, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        safe = np.where(r > 1e-15, p / np.maximum(r, 1e-15), np.array([[1.0, 0.0, 0.0]]))
        return safe

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        n = _as_pts(pts).shape[0]
        if param_name in ("radius", f"{self.name}.radius"):
            return np.full(n, -1.0, dtype=np.float64)
        for ax, nm in enumerate(("cx", "cy", "cz")):
            if param_name in (nm, f"{self.name}.{nm}"):
                return -self.grad(pts)[:, ax]
        return np.zeros(n, dtype=np.float64)


class SDFBox(SDFNode):
    """Exact differentiable axis-aligned 3D box SDF."""

    def __init__(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        half_extents: Sequence[float] = (0.01, 0.005, 0.01),
        *,
        name: str = "box",
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.half_extents = np.asarray(half_extents, dtype=np.float64).reshape(3)
        if np.any(self.half_extents <= 0.0):
            raise ValueError("Box half_extents must be strictly positive")
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        q = np.abs(p) - self.half_extents[np.newaxis, :]
        out_dist = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        in_dist = np.minimum(np.max(q, axis=1), 0.0)
        return out_dist + in_dist

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        del eps
        p = _as_pts(pts) - self.center[np.newaxis, :]
        sgn = np.where(p >= 0.0, 1.0, -1.0)
        q = np.abs(p) - self.half_extents[np.newaxis, :]
        q_pos = np.maximum(q, 0.0)
        out_norm = np.linalg.norm(q_pos, axis=1, keepdims=True)
        outside = out_norm[:, 0] > 1e-15

        g = np.zeros_like(p)
        if bool(np.any(outside)):
            g[outside] = sgn[outside] * (q_pos[outside] / out_norm[outside])
        if bool(np.any(~outside)):
            ins = ~outside
            ax_max = np.argmax(q[ins], axis=1)
            rows = np.flatnonzero(ins)
            g[rows, ax_max] = sgn[rows, ax_max]
        return g

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        n = p.shape[0]
        g_abs = np.abs(self.grad(pts))
        for ax, (hn, cn) in enumerate((("half_x", "cx"), ("half_y", "cy"), ("half_z", "cz"))):
            if param_name in (hn, f"{self.name}.{hn}"):
                return -g_abs[:, ax]
            if param_name in (cn, f"{self.name}.{cn}"):
                return -self.grad(pts)[:, ax]
        return np.zeros(n, dtype=np.float64)


class SDFCylinder(SDFNode):
    """Exact differentiable capped 3D cylinder SDF aligned with coordinate axis `axis`."""

    def __init__(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        radius: float = 0.002,
        half_height: float = 0.005,
        *,
        axis: int = 2,
        name: str = "cylinder",
    ) -> None:
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2, got {axis}")
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.radius = float(radius)
        self.half_height = float(half_height)
        self.axis = int(axis)
        self.name = str(name)
        self._r_axes = tuple(a for a in (0, 1, 2) if a != self.axis)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        r0, r1 = self._r_axes
        rad = np.hypot(p[:, r0], p[:, r1])
        d_r = rad - self.radius
        d_z = np.abs(p[:, self.axis]) - self.half_height
        out = np.hypot(np.maximum(d_r, 0.0), np.maximum(d_z, 0.0))
        ins = np.minimum(np.maximum(d_r, d_z), 0.0)
        return out + ins

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        del eps
        p = _as_pts(pts) - self.center[np.newaxis, :]
        r0, r1 = self._r_axes
        rad = np.hypot(p[:, r0], p[:, r1])
        d_r = rad - self.radius
        d_z = np.abs(p[:, self.axis]) - self.half_height
        safe_r = np.maximum(rad, 1e-15)
        ur0 = np.where(rad > 1e-15, p[:, r0] / safe_r, 1.0)
        ur1 = np.where(rad > 1e-15, p[:, r1] / safe_r, 0.0)
        sz = np.where(p[:, self.axis] >= 0.0, 1.0, -1.0)

        pr = np.maximum(d_r, 0.0)
        pz = np.maximum(d_z, 0.0)
        out = np.hypot(pr, pz)
        outside = out > 1e-15

        g = np.zeros_like(p)
        if bool(np.any(outside)):
            wr = pr[outside] / out[outside]
            wz = pz[outside] / out[outside]
            g[outside, r0] = wr * ur0[outside]
            g[outside, r1] = wr * ur1[outside]
            g[outside, self.axis] = wz * sz[outside]
        if bool(np.any(~outside)):
            ins = ~outside
            use_r = ins & (d_r >= d_z)
            use_z = ins & (d_r < d_z)
            g[use_r, r0] = ur0[use_r]
            g[use_r, r1] = ur1[use_r]
            g[use_z, self.axis] = sz[use_z]
        return g

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        r0, r1 = self._r_axes
        g = self.grad(pts)
        if param_name in ("radius", f"{self.name}.radius"):
            return -np.hypot(g[:, r0], g[:, r1])
        if param_name in ("half_height", f"{self.name}.half_height"):
            return -np.abs(g[:, self.axis])
        return np.zeros(p.shape[0], dtype=np.float64)


class SDFTuningScrew(SDFNode):
    """Differentiable cylindrical RF cavity tuning screw with optional rounded tip fillet."""

    def __init__(
        self,
        x0: float,
        y0: float,
        z_wall: float,
        *,
        radius: float = 0.0012,
        penetration_depth: float = 0.0030,
        chamfer_radius: float = 0.0002,
        axis: int = 2,
        direction: int = -1,
        name: str = "tuning_screw",
    ) -> None:
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.z_wall = float(z_wall)
        self.radius = float(radius)
        self.penetration_depth = float(penetration_depth)
        self.chamfer_radius = max(float(chamfer_radius), 0.0)
        self.axis = int(axis)
        self.direction = 1 if int(direction) >= 0 else -1
        self.name = str(name)
        r_eff = max(self.radius - self.chamfer_radius, 1e-6)
        hh_eff = max(0.5 * self.penetration_depth - self.chamfer_radius, 1e-6)
        z_mid = self.z_wall + self.direction * 0.5 * self.penetration_depth
        if self.axis == 2:
            ctr = (self.x0, self.y0, z_mid)
        elif self.axis == 1:
            ctr = (self.x0, z_mid, self.y0)
        else:
            ctr = (z_mid, self.x0, self.y0)
        self._core = SDFCylinder(ctr, r_eff, hh_eff, axis=self.axis, name=f"{self.name}_core")

    def eval(self, pts: np.ndarray) -> np.ndarray:
        return self._core.eval(pts) - self.chamfer_radius

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        return self._core.grad(pts, eps=eps)

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        if param_name in ("radius", f"{self.name}.radius"):
            return self._core.param_deriv(pts, "radius")
        if param_name in ("penetration_depth", f"{self.name}.penetration_depth"):
            # Center shifts by 0.5*dir*dL AND half_height grows by 0.5*dL
            g = self._core.grad(pts)
            d_hh = 0.5 * self._core.param_deriv(pts, "half_height")
            d_ctr = -0.5 * float(self.direction) * g[:, self.axis]
            return d_hh + d_ctr
        if param_name in ("chamfer_radius", f"{self.name}.chamfer_radius"):
            return (
                -self._core.param_deriv(pts, "radius")
                - self._core.param_deriv(pts, "half_height")
                - 1.0
            )
        return np.zeros(_as_pts(pts).shape[0], dtype=np.float64)


class SDFHornFlare(SDFNode):
    """Differentiable pyramidal or exponential flaring waveguide horn interior SDF along Z."""

    def __init__(
        self,
        z0: float = 0.0,
        length: float = 0.040,
        a0: float = 0.02286,
        b0: float = 0.01016,
        a1: float = 0.050,
        b1: float = 0.036,
        *,
        profile: Literal["linear", "exponential"] = "linear",
        center_xy: tuple[float, float] = (0.0, 0.0),
        name: str = "horn_flare",
    ) -> None:
        self.z0 = float(z0)
        self.length = float(length)
        self.a0, self.b0 = float(a0), float(b0)
        self.a1, self.b1 = float(a1), float(b1)
        self.profile: Literal["linear", "exponential"] = profile
        self.center_xy = (float(center_xy[0]), float(center_xy[1]))
        self.name = str(name)

    def _half_widths_and_slopes(
        self, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = np.clip((z - self.z0) / max(self.length, 1e-12), 0.0, 1.0)
        du_dz = np.where((z > self.z0) & (z < self.z0 + self.length), 1.0 / self.length, 0.0)
        if self.profile == "exponential":
            kx = float(np.log(max(self.a1 / max(self.a0, 1e-12), 1e-6)))
            ky = float(np.log(max(self.b1 / max(self.b0, 1e-12), 1e-6)))
            hx = 0.5 * self.a0 * np.exp(kx * u)
            hy = 0.5 * self.b0 * np.exp(ky * u)
            dhx_dz = hx * kx * du_dz
            dhy_dz = hy * ky * du_dz
        else:
            hx = 0.5 * (self.a0 + (self.a1 - self.a0) * u)
            hy = 0.5 * (self.b0 + (self.b1 - self.b0) * u)
            dhx_dz = 0.5 * (self.a1 - self.a0) * du_dz
            dhy_dz = 0.5 * (self.b1 - self.b0) * du_dz
        return hx, hy, dhx_dz, dhy_dz, u

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts)
        x = p[:, 0] - self.center_xy[0]
        y = p[:, 1] - self.center_xy[1]
        z = p[:, 2]
        hx, hy, dhx, dhy, _ = self._half_widths_and_slopes(z)
        # Signed distance to sloped planes corrected by plane normal length sqrt(1 + slope^2)
        dx = (np.abs(x) - hx) / np.sqrt(1.0 + dhx * dhx)
        dy = (np.abs(y) - hy) / np.sqrt(1.0 + dhy * dhy)
        dz = np.abs(z - (self.z0 + 0.5 * self.length)) - 0.5 * self.length
        return np.maximum(np.maximum(dx, dy), dz)

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        p = _as_pts(pts)
        eps = 1e-7
        for attr in ("a0", "b0", "a1", "b1", "length"):
            if param_name in (attr, f"{self.name}.{attr}"):
                orig = float(getattr(self, attr))
                h = max(eps * max(abs(orig), 1e-3), 1e-9)
                setattr(self, attr, orig + h)
                f_hi = self.eval(p)
                setattr(self, attr, orig - h)
                f_lo = self.eval(p)
                setattr(self, attr, orig)
                return (f_hi - f_lo) / (2.0 * h)
        return np.zeros(p.shape[0], dtype=np.float64)


class SDFWaveguideTwist(SDFNode):
    """Differentiable twisted rectangular waveguide SDF along Z."""

    def __init__(
        self,
        z0: float = 0.0,
        length: float = 0.040,
        a: float = 0.02286,
        b: float = 0.01016,
        twist_angle_rad: float = 0.5 * np.pi,
        *,
        center_xy: tuple[float, float] = (0.0, 0.0),
        name: str = "waveguide_twist",
    ) -> None:
        self.z0 = float(z0)
        self.length = float(length)
        self.a = float(a)
        self.b = float(b)
        self.twist_angle_rad = float(twist_angle_rad)
        self.center_xy = (float(center_xy[0]), float(center_xy[1]))
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts)
        x = p[:, 0] - self.center_xy[0]
        y = p[:, 1] - self.center_xy[1]
        z = p[:, 2]
        u = np.clip((z - self.z0) / max(self.length, 1e-12), 0.0, 1.0)
        ang = self.twist_angle_rad * u
        ca = np.cos(ang)
        sa = np.sin(ang)
        xr = ca * x + sa * y
        yr = -sa * x + ca * y
        q = np.column_stack(
            [
                np.abs(xr) - 0.5 * self.a,
                np.abs(yr) - 0.5 * self.b,
                np.abs(z - (self.z0 + 0.5 * self.length)) - 0.5 * self.length,
            ]
        )
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        p = _as_pts(pts)
        eps = 1e-7
        for attr in ("a", "b", "twist_angle_rad", "length"):
            if param_name in (attr, f"{self.name}.{attr}"):
                orig = float(getattr(self, attr))
                h = max(eps * max(abs(orig), 1e-3), 1e-9)
                setattr(self, attr, orig + h)
                f_hi = self.eval(p)
                setattr(self, attr, orig - h)
                f_lo = self.eval(p)
                setattr(self, attr, orig)
                return (f_hi - f_lo) / (2.0 * h)
        return np.zeros(p.shape[0], dtype=np.float64)


class SDFDielectricLens(SDFNode):
    """Differentiable biconvex / aspheric RF dielectric lens SDF (normalized ellipsoid/conic)."""

    def __init__(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        radius: float = 0.025,
        thickness: float = 0.012,
        *,
        conic_k: float = 0.0,
        axis: int = 2,
        name: str = "dielectric_lens",
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.radius = float(radius)
        self.thickness = float(thickness)
        self.conic_k = float(conic_k)
        self.axis = int(axis)
        self.name = str(name)
        self._r_axes = tuple(a for a in (0, 1, 2) if a != self.axis)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        p = _as_pts(pts) - self.center[np.newaxis, :]
        r0, r1 = self._r_axes
        rr = np.hypot(p[:, r0], p[:, r1])
        zz = p[:, self.axis]
        a = max(self.radius, 1e-12)
        b = max(0.5 * self.thickness, 1e-12)
        # Smooth conic-deformed biconvex lens: (r/a)^2 + (1 + k_c*(r/a)^2)*(z/b)^2 - 1 <= 0
        # Normalized by analytical gradient magnitude for near-unit Eikonal SDF!
        k_c = float(np.clip(self.conic_k, -0.5, 2.0))
        u = rr / a
        v = zz / b
        f = u * u + (1.0 + k_c * u * u) * (v * v) - 1.0
        df_dr = (2.0 * u / a) * (1.0 + k_c * v * v)
        df_dz = (2.0 * v / b) * (1.0 + k_c * u * u)
        gmag = np.maximum(np.hypot(df_dr, df_dz), 1.0 / max(a, b))
        return f / gmag

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        p = _as_pts(pts)
        eps = 1e-7
        for attr in ("radius", "thickness", "conic_k"):
            if param_name in (attr, f"{self.name}.{attr}"):
                orig = float(getattr(self, attr))
                h = max(eps * max(abs(orig), 1e-3), 1e-9)
                setattr(self, attr, orig + h)
                f_hi = self.eval(p)
                setattr(self, attr, orig - h)
                f_lo = self.eval(p)
                setattr(self, attr, orig)
                return (f_hi - f_lo) / (2.0 * h)
        return np.zeros(p.shape[0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Smooth Differentiable CSG Operations, Fillet & Chamfer
# ---------------------------------------------------------------------------


def _smin_poly_and_weights(
    a: np.ndarray, b: np.ndarray, k: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polynomial smooth-min `smin_k(a, b)` with exact analytical derivatives `(wa, wb)`."""
    if k <= 1e-15:
        wa = (a <= b).astype(np.float64)
        return np.minimum(a, b), wa, 1.0 - wa
    h = np.maximum(k - np.abs(a - b), 0.0)
    val = np.minimum(a, b) - (h * h) / (4.0 * k)
    # Exact C^1 derivative: d(smin)/da = 0.5 - (a - b)/(2k) on |a - b| < k
    t = np.clip(0.5 - (a - b) / (2.0 * k), 0.0, 1.0)
    return val, t, 1.0 - t


class SDFSmoothUnion(SDFNode):
    """C^1 polynomial smooth boolean union `smin_k(a, b)`."""

    def __init__(self, a: SDFNode, b: SDFNode, k: float = 0.0005, *, name: str = "sunion") -> None:
        self.a = a
        self.b = b
        self.k = max(float(k), 0.0)
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        val, _, _ = _smin_poly_and_weights(self.a.eval(pts), self.b.eval(pts), self.k)
        return val

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        _, wa, wb = _smin_poly_and_weights(self.a.eval(pts), self.b.eval(pts), self.k)
        return wa[:, np.newaxis] * self.a.grad(pts, eps=eps) + wb[:, np.newaxis] * self.b.grad(
            pts, eps=eps
        )

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        va = self.a.eval(pts)
        vb = self.b.eval(pts)
        _, wa, wb = _smin_poly_and_weights(va, vb, self.k)
        if param_name in ("k", f"{self.name}.k") and self.k > 1e-15:
            diff = np.abs(va - vb)
            active = diff < self.k
            # d/dk [ -(k - d)^2 / (4k) ] = -(k^2 - d^2) / (4 k^2)
            return np.where(active, -(self.k * self.k - diff * diff) / (4.0 * self.k * self.k), 0.0)
        return wa * self.a.param_deriv(pts, param_name) + wb * self.b.param_deriv(pts, param_name)


class SDFSmoothIntersect(SDFNode):
    """C^1 polynomial smooth boolean intersection `-smin_k(-a, -b)`."""

    def __init__(
        self, a: SDFNode, b: SDFNode, k: float = 0.0005, *, name: str = "sintersect"
    ) -> None:
        self.a = a
        self.b = b
        self.k = max(float(k), 0.0)
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        val, _, _ = _smin_poly_and_weights(-self.a.eval(pts), -self.b.eval(pts), self.k)
        return -val

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        _, wa, wb = _smin_poly_and_weights(-self.a.eval(pts), -self.b.eval(pts), self.k)
        return wa[:, np.newaxis] * self.a.grad(pts, eps=eps) + wb[:, np.newaxis] * self.b.grad(
            pts, eps=eps
        )

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        _, wa, wb = _smin_poly_and_weights(-self.a.eval(pts), -self.b.eval(pts), self.k)
        return wa * self.a.param_deriv(pts, param_name) + wb * self.b.param_deriv(pts, param_name)


class SDFSmoothSubtract(SDFNode):
    """C^1 polynomial smooth boolean subtraction `A \\ B = -smin_k(-a, b)`."""

    def __init__(
        self, a: SDFNode, b: SDFNode, k: float = 0.0005, *, name: str = "ssubtract"
    ) -> None:
        self.a = a
        self.b = b
        self.k = max(float(k), 0.0)
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        val, _, _ = _smin_poly_and_weights(-self.a.eval(pts), self.b.eval(pts), self.k)
        return -val

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        _, wa, wb = _smin_poly_and_weights(-self.a.eval(pts), self.b.eval(pts), self.k)
        return wa[:, np.newaxis] * self.a.grad(pts, eps=eps) - wb[:, np.newaxis] * self.b.grad(
            pts, eps=eps
        )

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        _, wa, wb = _smin_poly_and_weights(-self.a.eval(pts), self.b.eval(pts), self.k)
        return wa * self.a.param_deriv(pts, param_name) - wb * self.b.param_deriv(pts, param_name)


class SDFFillet(SDFNode):
    """Smooth outward/inward offset fillet `phi(x) - radius`."""

    def __init__(self, child: SDFNode, radius: float, *, name: str = "fillet") -> None:
        self.child = child
        self.radius = float(radius)
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        return self.child.eval(pts) - self.radius

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        return self.child.grad(pts, eps=eps)

    def param_deriv(self, pts: np.ndarray, param_name: str) -> np.ndarray:
        if param_name in ("radius", f"{self.name}.radius"):
            return np.full(_as_pts(pts).shape[0], -1.0, dtype=np.float64)
        return self.child.param_deriv(pts, param_name)


class SDFChamferUnion(SDFNode):
    """45-degree chamfered boolean union `min(a, b, (a + b - r) / sqrt(2))`."""

    def __init__(self, a: SDFNode, b: SDFNode, r: float = 0.0005, *, name: str = "chamfer") -> None:
        self.a = a
        self.b = b
        self.r = max(float(r), 0.0)
        self.name = str(name)

    def eval(self, pts: np.ndarray) -> np.ndarray:
        va = self.a.eval(pts)
        vb = self.b.eval(pts)
        vc = (va + vb - self.r) * (1.0 / np.sqrt(2.0))
        return np.minimum(np.minimum(va, vb), vc)

    def grad(self, pts: np.ndarray, *, eps: float = 1e-7) -> np.ndarray:
        va = self.a.eval(pts)
        vb = self.b.eval(pts)
        vc = (va + vb - self.r) * (1.0 / np.sqrt(2.0))
        ga = self.a.grad(pts, eps=eps)
        gb = self.b.grad(pts, eps=eps)
        gc = (ga + gb) * (1.0 / np.sqrt(2.0))
        use_c = (vc <= va) & (vc <= vb)
        use_a = (~use_c) & (va <= vb)
        out = np.where(use_a[:, np.newaxis], ga, gb)
        return np.where(use_c[:, np.newaxis], gc, out)


# ---------------------------------------------------------------------------
# Functional Convenience Helpers, Surface Projection & Adaptive Sizing Coords
# ---------------------------------------------------------------------------


def smooth_union(a: SDFNode, b: SDFNode, k: float = 0.0005) -> SDFSmoothUnion:
    return SDFSmoothUnion(a, b, k)


def smooth_subtract(a: SDFNode, b: SDFNode, k: float = 0.0005) -> SDFSmoothSubtract:
    return SDFSmoothSubtract(a, b, k)


def smooth_intersect(a: SDFNode, b: SDFNode, k: float = 0.0005) -> SDFSmoothIntersect:
    return SDFSmoothIntersect(a, b, k)


def fillet(child: SDFNode, radius: float) -> SDFFillet:
    return SDFFillet(child, radius)


def chamfer(a: SDFNode, b: SDFNode, r: float = 0.0005) -> SDFChamferUnion:
    return SDFChamferUnion(a, b, r)


def project_points_to_sdf(
    sdf: SDFNode,
    pts: np.ndarray,
    *,
    n_iters: int = 8,
    tol: float = 1e-11,
    max_step: float | None = None,
) -> np.ndarray:
    """Project 3D surface points onto the exact `phi(x) == 0` iso-surface via damped Newton."""
    x = _as_pts(pts).copy()
    if x.shape[0] == 0:
        return x
    for _ in range(max(1, int(n_iters))):
        phi = sdf.eval(x)
        if float(np.max(np.abs(phi))) <= float(tol):
            break
        g = sdf.grad(x)
        g_sq = np.maximum(np.sum(g * g, axis=1, keepdims=True), 1e-24)
        step = (phi[:, np.newaxis] / g_sq) * g
        if max_step is not None and max_step > 0.0:
            sn = np.linalg.norm(step, axis=1, keepdims=True)
            scale = np.minimum(1.0, float(max_step) / np.maximum(sn, 1e-30))
            step = step * scale
        x -= step
    return x


def compute_sdf_adapted_coords(
    sdf: SDFNode,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    *,
    h_min: float,
    h_max: float,
    n_probe: int = 17,
    max_cells_per_axis: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate curvature-adapted 1D graded `(xs, ys, zs)` coordinates from `sdf.sizing_field`."""
    bmin = np.asarray(bbox_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(bbox_max, dtype=np.float64).reshape(3)
    if np.any(bmax <= bmin):
        raise ValueError("bbox_max must be strictly greater than bbox_min on all 3 axes")

    p_g = [np.linspace(bmin[a], bmax[a], max(5, int(n_probe))) for a in range(3)]
    gx, gy, gz = np.meshgrid(p_g[0], p_g[1], p_g[2], indexing="ij")
    probe_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    h_field = sdf.sizing_field(probe_pts, h_min=h_min, h_max=h_max).reshape(gx.shape)

    coords_out: list[np.ndarray] = []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        h_1d = np.min(h_field, axis=other)  # Conservative minimum required size along axis `ax`
        u_grid = p_g[ax]
        # Integrate 1/h(u) to obtain exact equidistributed curvilinear spacing
        inv_h = 1.0 / np.maximum(h_1d, 1e-12)
        cum = np.zeros_like(u_grid)
        cum[1:] = np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * np.diff(u_grid))
        total_cells = int(np.clip(np.ceil(float(cum[-1])), 2, int(max_cells_per_axis)))
        s_targets = np.linspace(0.0, float(cum[-1]), total_cells + 1)
        ax_coords = np.interp(s_targets, cum, u_grid)
        ax_coords[0] = bmin[ax]
        ax_coords[-1] = bmax[ax]
        coords_out.append(np.ascontiguousarray(ax_coords, dtype=np.float64))

    return coords_out[0], coords_out[1], coords_out[2]


__all__ = [
    "SDFBox",
    "SDFChamferUnion",
    "SDFCylinder",
    "SDFDielectricLens",
    "SDFFillet",
    "SDFHornFlare",
    "SDFNode",
    "SDFSmoothIntersect",
    "SDFSmoothSubtract",
    "SDFSmoothUnion",
    "SDFSphere",
    "SDFTuningScrew",
    "SDFWaveguideTwist",
    "chamfer",
    "compute_sdf_adapted_coords",
    "fillet",
    "project_points_to_sdf",
    "smooth_intersect",
    "smooth_subtract",
    "smooth_union",
]
