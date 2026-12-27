"""Opt-in disk-backed Generalized Scattering Matrix (GSM) reusable brick cache (`v1.4.0`).

Stores verified multi-mode `GSMBrick` blocks as compact `.npz` + `.json` artifacts keyed
STRICTLY by canonical deterministic `rf_mesher.rs` geometry + material + frequency JSON specs
(safely bypassing Blacklist #16 — NEVER hashing non-deterministic external Gmsh `.msh` meshes!),
enabling instant Redheffer star-product assembly of repeated waveguide, iris, via-transition,
and array-cell topologies.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm import __version__ as _HELM_VERSION
from rfauto_helm.io.text_io import read_text_bom_safe

_FORBIDDEN_GMSH_KEYS = frozenset({"msh_path", "gmsh_path", "gmsh_msh", "mesh_bytes", "msh_file"})


@dataclass(slots=True)
class GSMBrick:
    """Multi-frequency, multi-mode 2-port Generalized Scattering Matrix block."""

    key: str
    freqs_hz: np.ndarray  # (n_f,)
    s11: np.ndarray  # (n_f, m1, m1)
    s12: np.ndarray  # (n_f, m1, m2)
    s21: np.ndarray  # (n_f, m2, m1)
    s22: np.ndarray  # (n_f, m2, m2)
    metadata: dict[str, Any]


def make_brick_key(spec: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex key for a brick parameter dictionary."""
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def make_deterministic_rf_mesher_key(
    archetype: str,
    spec_dict: dict[str, Any],
    freqs_hz: np.ndarray | Sequence[float],
    *,
    mesher_version: str = f"rf_mesher_{_HELM_VERSION}",
    n_modes: int = 1,
) -> str:
    """Compute a content-addressed key strictly for deterministic `rf_mesher.rs` bricks.

    Explicitly enforces Blacklist #16: refuses external Gmsh `.msh` mesh hashes.
    """
    arch_norm = str(archetype).strip().lower()
    if "gmsh" in arch_norm or arch_norm.endswith(".msh"):
        raise ValueError(
            "Blacklist #16: GSMBrickCache keys strictly on deterministic rf_mesher.rs specs; "
            f"external Gmsh archetype {archetype!r} is forbidden."
        )
    for k, v in spec_dict.items():
        if str(k).lower() in _FORBIDDEN_GMSH_KEYS or (
            isinstance(v, str) and v.lower().endswith(".msh")
        ):
            raise ValueError(
                f"Blacklist #16: external Gmsh mesh parameter {k!r} cannot be hashed into GSM cache"
            )
    f_arr = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    f_hash = hashlib.sha256(f_arr.tobytes()).hexdigest()[:16]
    canonical = {
        "schema": "rf_mesher_gsm_brick.v1",
        "archetype": arch_norm,
        "mesher_version": str(mesher_version),
        "n_modes": int(n_modes),
        "n_freqs": int(f_arr.size),
        "freqs_sha256": f_hash,
        "spec": spec_dict,
    }
    return make_brick_key(canonical)


def redheffer_star_cascade(left: GSMBrick, right: GSMBrick, *, key: str = "") -> GSMBrick:
    """Exact multi-mode Redheffer star cascade of two 2-port GSM bricks sharing matching freqs."""
    if not np.allclose(left.freqs_hz, right.freqs_hz, rtol=1e-12, atol=1e-6):
        raise ValueError("GSM bricks must share identical frequency grids")
    n_f = int(left.freqs_hz.size)
    m_mid = int(left.s22.shape[1])
    if int(right.s11.shape[0] if right.s11.ndim == 2 else right.s11.shape[1]) != m_mid:
        raise ValueError("Internal mode counts must match between left.s22 and right.s11")
    eye = np.eye(m_mid, dtype=np.complex128)
    s11 = np.empty_like(left.s11)
    s12 = np.empty((n_f, left.s12.shape[1], right.s12.shape[2]), dtype=np.complex128)
    s21 = np.empty((n_f, right.s21.shape[1], left.s21.shape[2]), dtype=np.complex128)
    s22 = np.empty_like(right.s22)
    for fi in range(n_f):
        a11, a12, a21, a22 = left.s11[fi], left.s12[fi], left.s21[fi], left.s22[fi]
        b11, b12, b21, b22 = right.s11[fi], right.s12[fi], right.s21[fi], right.s22[fi]
        d1 = np.linalg.solve(eye - b11 @ a22, b11)
        d2 = np.linalg.solve(eye - a22 @ b11, np.eye(m_mid, dtype=np.complex128))
        d3 = np.linalg.solve(eye - b11 @ a22, np.eye(m_mid, dtype=np.complex128))
        s11[fi] = a11 + a12 @ d1 @ a21
        # P0-2: Exact multi-mode Redheffer star: d3=(I-B11 A22)^{-1}, d2=(I-A22 B11)^{-1}
        s12[fi] = a12 @ d3 @ b12
        s21[fi] = b21 @ d2 @ a21
        s22[fi] = b22 + b21 @ a22 @ d3 @ b12
    return GSMBrick(
        key=key or f"{left.key[:8]}_{right.key[:8]}",
        freqs_hz=left.freqs_hz.copy(),
        s11=s11,
        s12=s12,
        s21=s21,
        s22=s22,
        metadata={"cascade": [left.key, right.key]},
    )


class GSMBrickCache:
    """Disk-backed `.npz` + `.json` cache for deterministic `rf_mesher.rs` multi-mode GSM bricks."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits: int = 0
        self.misses: int = 0

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.npz", self.root / f"{key}.json"

    def put(self, brick: GSMBrick) -> Path:
        npz_p, json_p = self._paths(brick.key)
        np.savez_compressed(
            npz_p,
            freqs_hz=np.asarray(brick.freqs_hz, dtype=np.float64),
            s11=np.asarray(brick.s11, dtype=np.complex128),
            s12=np.asarray(brick.s12, dtype=np.complex128),
            s21=np.asarray(brick.s21, dtype=np.complex128),
            s22=np.asarray(brick.s22, dtype=np.complex128),
        )
        json_p.write_text(json.dumps(brick.metadata, indent=2), encoding="utf-8")
        return npz_p

    def get(self, key: str) -> GSMBrick | None:
        npz_p, json_p = self._paths(key)
        if not npz_p.is_file():
            return None
        with np.load(npz_p) as data:
            freqs_hz = np.array(data["freqs_hz"], copy=True)
            s11 = np.array(data["s11"], copy=True)
            s12 = np.array(data["s12"], copy=True)
            s21 = np.array(data["s21"], copy=True)
            s22 = np.array(data["s22"], copy=True)
        meta = json.loads(read_text_bom_safe(json_p)) if json_p.is_file() else {}
        return GSMBrick(
            key=key,
            freqs_hz=freqs_hz,
            s11=s11,
            s12=s12,
            s21=s21,
            s22=s22,
            metadata=meta,
        )

    def solve_or_load_rf_brick(
        self,
        archetype: str,
        spec: Any,
        freqs_hz: np.ndarray | Sequence[float],
        *,
        hilbert_order: bool = True,
        curved_geometry: bool = False,
    ) -> tuple[GSMBrick, bool]:
        """Load cached deterministic `rf_mesher.rs` 2-port GSM brick or solve & persist it.

        Returns `(brick, cache_hit)`. Safely bypasses Blacklist #16 by keying strictly on
        deterministic `rf_mesher.rs` SI parameters, materials, and frequency grid.
        """
        from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
        from rfauto_helm.solver.sweep_engine import run_frequency_sweep

        f_arr = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if f_arr.size == 0:
            raise ValueError("freqs_hz must be non-empty")
        spec_dict = spec.to_dict() if hasattr(spec, "to_dict") else dict(spec)
        key_dict = {**spec_dict, "curved_geometry": bool(curved_geometry)}
        key = make_deterministic_rf_mesher_key(archetype, key_dict, f_arr)

        cached = self.get(key)
        if cached is not None:
            self.hits += 1
            return cached, True

        self.misses += 1
        f_mid = float(0.5 * (f_arr[0] + f_arr[-1]))
        f_rng = (float(f_arr[0]), float(f_arr[-1])) if f_arr.size > 1 else None
        sys_em, _mesh = build_rf_system_from_spec(
            spec,
            mode_freq_hz=f_mid,
            port_freq_range_hz=f_rng,
            hilbert_order=hilbert_order,
        )
        if sys_em.n_ports != 2:
            raise ValueError(
                f"GSMBrickCache expects 2-port brick, got {sys_em.n_ports} ports ({archetype!r})"
            )
        rec, _ = run_frequency_sweep(
            f_arr,
            sys_em.assemble,
            sys_em.B,
            port_z=sys_em.port_z_refs,
            semi_affine_components=sys_em.semi_affine_components,
            coeff_fn=sys_em.coeff_fn,
            s_postprocess_fn=sys_em.s_postprocess,
            s_error_scale_fn=sys_em.s_error_scale,
        )
        s = rec.s_params.s_matrix  # (n_f, 2, 2)
        brick = GSMBrick(
            key=key,
            freqs_hz=f_arr.copy(),
            s11=s[:, 0:1, 0:1].copy(),
            s12=s[:, 0:1, 1:2].copy(),
            s21=s[:, 1:2, 0:1].copy(),
            s22=s[:, 1:2, 1:2].copy(),
            metadata={
                "archetype": str(archetype),
                "mesher_version": f"rf_mesher_{_HELM_VERSION}",
                "spec": key_dict,
                "n_dofs": int(sys_em.n_free_dofs),
                "n_tets": int(sys_em.n_tets),
            },
        )
        self.put(brick)
        return brick, False


__all__ = [
    "GSMBrick",
    "GSMBrickCache",
    "make_brick_key",
    "make_deterministic_rf_mesher_key",
    "redheffer_star_cascade",
]
