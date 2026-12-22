"""Opt-in disk-backed Generalized Scattering Matrix (GSM) reusable brick cache.

Stores verified multi-mode `GSMBlock` blocks as compact `.npz` + `.json` artifacts keyed by
a caller-supplied geometry/material hash, enabling instant Redheffer star-product assembly
of repeated waveguide, iris, via-transition, and array-cell topologies.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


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
        s12[fi] = a12 @ d2 @ b12
        s21[fi] = b21 @ d3 @ a21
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
    """Disk-backed `.npz` + `.json` cache for reusable multi-mode GSM building blocks."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)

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
        data = np.load(npz_p)
        meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.is_file() else {}
        return GSMBrick(
            key=key,
            freqs_hz=data["freqs_hz"],
            s11=data["s11"],
            s12=data["s12"],
            s21=data["s21"],
            s22=data["s22"],
            metadata=meta,
        )


__all__ = ["GSMBrick", "GSMBrickCache", "make_brick_key", "redheffer_star_cascade"]
