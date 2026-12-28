"""Content-addressed `.rfjit` `mmap` background Schur complement cache (`N26`).

Stores static background Schur complement matrices `S_bg` as raw uncompressed binary
arrays (`.rfjit`) paired with a JSON manifest (`.rfjit.json`) keyed by SHA-256 over the
background matrix sparsity/values, partition indices, frequency, and optional geometry/
stackup metadata. Warm reloads map directly via `np.memmap(..., mode="r")` with zero
deserialization overhead. Any key mismatch, truncation, or corrupt checksum safely
returns `None` so callers fall back transparently to a cold solve.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.io.text_io import read_text_bom_safe

RFJIT_SCHEMA_VERSION = "1.0"


def compute_rfjit_key(
    *,
    freq_hz: float,
    n_free: int,
    bg_dofs: np.ndarray,
    hot_dofs: np.ndarray,
    a_bg_csr: sparse.csr_matrix,
    metadata: Mapping[str, Any] | None = None,
    engine_version: str = __version__,
) -> str:
    """Compute a deterministic SHA-256 content-address key for a static background Schur block."""
    h = hashlib.sha256()
    h.update(f"rfjit-v{RFJIT_SCHEMA_VERSION}|eng={engine_version}".encode())
    h.update(np.float64(freq_hz).tobytes())
    h.update(np.int64(n_free).tobytes())
    h.update(np.ascontiguousarray(bg_dofs, dtype=np.int64).tobytes())
    h.update(b"|HOT|")
    h.update(np.ascontiguousarray(hot_dofs, dtype=np.int64).tobytes())
    h.update(b"|MAT|")
    a_csr = a_bg_csr.tocsr()
    h.update(np.int64(a_csr.shape[0]).tobytes())
    h.update(np.int64(a_csr.nnz).tobytes())
    h.update(np.ascontiguousarray(a_csr.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(a_csr.indices, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(a_csr.data, dtype=np.complex128).tobytes())
    if metadata:
        meta_json = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), default=str)
        h.update(b"|META|")
        h.update(meta_json.encode("utf-8"))
    return h.hexdigest()


def compute_board_rfjit_key(
    *,
    case_name: str,
    model_name: str,
    n_free: int,
    n_ports: int,
    z0_ohms: float,
    port_z0_ohms: np.ndarray,
    affine_blocks: Sequence[sparse.spmatrix],
    freqs_hz: np.ndarray,
    max_anchors: int,
    use_voronoi_lfs: bool,
    port_mode_mat: np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
    engine_version: str = __version__,
) -> str:
    """Compute a deterministic SHA-256 content-address key for a board Krylov basis."""
    h = hashlib.sha256()
    h.update(f"rfjit-board-v{RFJIT_SCHEMA_VERSION}|eng={engine_version}|case={case_name}|".encode())
    h.update(f"model={model_name}|nf={n_free}|np={n_ports}|ma={max_anchors}|".encode())
    h.update(f"vlfs={int(bool(use_voronoi_lfs))}|".encode())
    h.update(np.float64(z0_ohms).tobytes())
    h.update(np.ascontiguousarray(port_z0_ohms, dtype=np.float64).tobytes())
    h.update(b"|FREQS|")
    h.update(np.ascontiguousarray(freqs_hz, dtype=np.float64).tobytes())
    h.update(f"|NBLK={len(affine_blocks)}|".encode())
    for blk in affine_blocks:
        b_csr = blk.tocsr()
        h.update(np.int64(b_csr.shape[0]).tobytes())
        h.update(np.int64(b_csr.shape[1]).tobytes())
        h.update(np.int64(b_csr.nnz).tobytes())
        h.update(np.ascontiguousarray(b_csr.indptr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(b_csr.indices, dtype=np.int64).tobytes())
        b_data = np.asarray(b_csr.data)
        if np.iscomplexobj(b_data):
            h.update(b"C128")
            h.update(np.ascontiguousarray(b_data, dtype=np.complex128).tobytes())
        else:
            h.update(b"F64")
            h.update(np.ascontiguousarray(b_data, dtype=np.float64).tobytes())
    if port_mode_mat is not None:
        pm = np.ascontiguousarray(port_mode_mat)
        h.update(f"|PM={pm.shape}:{pm.dtype}|".encode())
        h.update(pm.tobytes())
    if metadata:
        meta_json = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), default=str)
        h.update(b"|META|")
        h.update(meta_json.encode("utf-8"))
    return h.hexdigest()


def _array_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class RfJitSchurCache:
    """Content-addressed `.rfjit` `mmap` cache for complex-symmetric Schur complements."""

    def __init__(self, cache_dir: str | Path, *, verify_sha256: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.verify_sha256 = bool(verify_sha256)

    def _paths(self, key_sha256: str) -> tuple[Path, Path]:
        stem = key_sha256[:32]
        return self.cache_dir / f"{stem}.rfjit", self.cache_dir / f"{stem}.rfjit.json"

    def load(
        self,
        key_sha256: str,
        *,
        expected_shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Memory-map a cached `S_bg` array, returning `None` on miss or integrity error."""
        bin_path, meta_path = self._paths(key_sha256)
        if not bin_path.is_file() or not meta_path.is_file():
            return None
        try:
            manifest = json.loads(read_text_bom_safe(meta_path))
            if not isinstance(manifest, dict):
                return None
            if manifest.get("schema_version") != RFJIT_SCHEMA_VERSION:
                return None
            if manifest.get("key_sha256") != key_sha256:
                return None
            shape_raw = manifest.get("shape")
            dtype_str = str(manifest.get("dtype", ""))
            if not isinstance(shape_raw, list) or len(shape_raw) != 2:
                return None
            shape = (int(shape_raw[0]), int(shape_raw[1]))
            if expected_shape is not None and shape != expected_shape:
                return None
            dtype = np.dtype(dtype_str)
            expected_bytes = shape[0] * shape[1] * dtype.itemsize
            if bin_path.stat().st_size != expected_bytes:
                return None
            if self.verify_sha256:
                want_sha = str(manifest.get("array_sha256", ""))
                if not want_sha or _array_sha256(bin_path) != want_sha:
                    return None
            # Handle zero-size edge case cleanly without memmap error
            if expected_bytes == 0:
                arr = np.empty(shape, dtype=dtype)
            else:
                arr = np.memmap(bin_path, dtype=dtype, mode="r", shape=shape)
            return arr, manifest
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def save(
        self,
        key_sha256: str,
        s_bg: np.ndarray,
        *,
        backend: str = "faer_sparse",
        freq_hz: float = 0.0,
    ) -> dict[str, Any]:
        """Atomically persist `s_bg` as uncompressed raw `.rfjit` binary + JSON manifest."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path, meta_path = self._paths(key_sha256)
        raw_in = np.asarray(s_bg)
        arr = (
            np.ascontiguousarray(raw_in, dtype=np.float64)
            if (np.issubdtype(raw_in.dtype, np.floating) and raw_in.ndim == 2)
            else np.ascontiguousarray(raw_in, dtype=np.complex128)
        )
        raw_bytes = arr.tobytes()
        arr_sha = hashlib.sha256(raw_bytes).hexdigest()

        tmp_bin = bin_path.with_name(f"{bin_path.name}.tmp")
        with tmp_bin.open("wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_bin, bin_path)

        manifest: dict[str, Any] = {
            "schema_version": RFJIT_SCHEMA_VERSION,
            "engine_version": __version__,
            "key_sha256": key_sha256,
            "array_sha256": arr_sha,
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": str(arr.dtype),
            "n_bytes": int(len(raw_bytes)),
            "backend": str(backend),
            "freq_hz": float(freq_hz),
        }
        tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp")
        tmp_meta.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        return manifest


__all__ = [
    "RFJIT_SCHEMA_VERSION",
    "RfJitSchurCache",
    "compute_board_rfjit_key",
    "compute_rfjit_key",
]
