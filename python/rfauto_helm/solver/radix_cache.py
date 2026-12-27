"""Algebraic prefix radix tree cache (`RadixOperatorTree`) inspired by SGLang RadixAttention.

Strictly keyed by **algebraic CSR matrix topology & component signatures** (shape, nnz,
sample index/ptr checksums, symmetry signature) — NEVER by non-deterministic Gmsh mesh files
(Ban #16 compliant!). Supports both in-memory LRU caching and safe cross-session disk
persistence (`save_disk` / `load_disk` / `persist_dir`, JSON + `.npz`, zero pickle).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.io.text_io import read_text_bom_safe


def compute_algebraic_topology_key(
    components: Sequence[sparse.spmatrix],
    *,
    symmetry_tag: str = "",
) -> str:
    """Compute a deterministic algebraic sparsity-pattern prefix key for CSR components."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"Q={len(components)};sym={symmetry_tag};".encode())
    for comp in components:
        c = comp.tocsr()
        h.update(f"{c.shape[0]}x{c.shape[1]}:{c.nnz};".encode())
        # Hash exact indptr/indices bytes (pure algebraic topology, invariant to values)
        h.update(np.ascontiguousarray(c.indptr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(c.indices, dtype=np.int64).tobytes())
    return h.hexdigest()


def compute_algebraic_operator_key(
    components: Sequence[sparse.spmatrix],
    *,
    symmetry_tag: str = "",
    extra_arrays: Sequence[np.ndarray] = (),
) -> str:
    """Compute an exact algebraic operator key including sparsity, values, and parity maps."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"OP;Q={len(components)};sym={symmetry_tag};".encode())
    for comp in components:
        c = comp.tocsr()
        h.update(f"{c.shape[0]}x{c.shape[1]}:{c.nnz};".encode())
        h.update(np.ascontiguousarray(c.indptr, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(c.indices, dtype=np.int64).tobytes())
        data = np.asarray(c.data, dtype=np.complex128)
        h.update(np.ascontiguousarray(data.real, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(data.imag, dtype=np.float64).tobytes())
    for arr in extra_arrays:
        h.update(f"EXT:{arr.shape}:{arr.dtype};".encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _path_disk_stem(prefix_path: tuple[str, ...]) -> str:
    raw = json.dumps(list(prefix_path), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _serialize_payload_to_disk(
    entry_dir: Path, stem: str, prefix_path: tuple[str, ...], val: Any
) -> bool:
    """Persist safe JSON scalars/dicts and numpy arrays to `<stem>.json` + `<stem>.npz`."""
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "schema_version": "1.0",
        "prefix_path": list(prefix_path),
    }
    if isinstance(val, np.ndarray):
        meta["kind"] = "ndarray"
        arrays["value"] = val
    elif isinstance(val, dict):
        json_part: dict[str, Any] = {}
        arr_keys: list[str] = []
        for k, v in val.items():
            ks = str(k)
            if isinstance(v, np.ndarray):
                arrays[f"arr_{ks}"] = v
                arr_keys.append(ks)
            elif isinstance(v, (int, float, str, bool, list, dict)) or v is None:
                json_part[ks] = v
            else:
                return False
        meta["kind"] = "dict"
        meta["json_fields"] = json_part
        meta["array_keys"] = arr_keys
    elif isinstance(val, (int, float, str, bool, list)) or val is None:
        meta["kind"] = "json"
        meta["value"] = val
    else:
        return False

    entry_dir.mkdir(parents=True, exist_ok=True)
    npz_path = entry_dir / f"{stem}.npz"
    if arrays:
        save_fn: Any = np.savez_compressed
        save_fn(npz_path, **arrays)
    elif npz_path.exists():
        npz_path.unlink(missing_ok=True)
    (entry_dir / f"{stem}.json").write_text(
        json.dumps(meta, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return True


def _deserialize_payload_from_disk(json_path: Path) -> tuple[tuple[str, ...], Any] | None:
    if not json_path.is_file():
        return None
    meta = json.loads(read_text_bom_safe(json_path))
    if meta.get("schema_version") != "1.0" or "prefix_path" not in meta:
        return None
    prefix_path = tuple(str(x) for x in meta["prefix_path"])
    kind = meta.get("kind")
    npz_path = json_path.with_suffix(".npz")
    if kind == "ndarray":
        if not npz_path.is_file():
            return None
        with np.load(npz_path) as data:
            return prefix_path, np.array(data["value"], copy=True)
    if kind == "dict":
        out: dict[str, Any] = dict(meta.get("json_fields", {}))
        arr_keys = list(meta.get("array_keys", []))
        if arr_keys:
            if not npz_path.is_file():
                return None
            with np.load(npz_path) as data:
                for ks in arr_keys:
                    out[ks] = np.array(data[f"arr_{ks}"], copy=True)
        return prefix_path, out
    if kind == "json":
        return prefix_path, meta.get("value")
    return None


@dataclass(slots=True)
class RadixNode:
    """Cached algebraic prefix payload at one level of the radix tree."""

    key: str
    payload: Any
    children: dict[str, RadixNode] = field(default_factory=dict)


class RadixOperatorTree:
    """Thread-safe LRU-capped algebraic prefix cache with optional disk persistence."""

    def __init__(
        self,
        *,
        max_entries: int = 32,
        persist_dir: str | Path | None = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.disk_loads: int = 0
        self.disk_saves: int = 0
        self._persist_dir: Path | None = Path(persist_dir) if persist_dir is not None else None
        if self._persist_dir is not None and self._persist_dir.is_dir():
            self.load_disk(self._persist_dir)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, prefix_path: Sequence[str]) -> Any | None:
        key = tuple(prefix_path)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.hits += 1
                return self._entries[key]
            if self._persist_dir is not None:
                stem = _path_disk_stem(key)
                loaded = _deserialize_payload_from_disk(self._persist_dir / f"{stem}.json")
                if loaded is not None and loaded[0] == key:
                    self._entries[key] = loaded[1]
                    while len(self._entries) > self._max_entries:
                        self._entries.popitem(last=False)
                        self.evictions += 1
                    self.disk_loads += 1
                    self.hits += 1
                    return loaded[1]
            self.misses += 1
            return None

    def put(self, prefix_path: Sequence[str], value: Any) -> None:
        key = tuple(prefix_path)
        with self._lock:
            if key in self._entries:
                self._entries[key] = value
                self._entries.move_to_end(key)
            else:
                while len(self._entries) >= self._max_entries:
                    self._entries.popitem(last=False)
                    self.evictions += 1
                self._entries[key] = value
            if self._persist_dir is not None:
                stem = _path_disk_stem(key)
                if _serialize_payload_to_disk(self._persist_dir, stem, key, value):
                    self.disk_saves += 1

    def save_disk(self, cache_dir: str | Path) -> int:
        """Persist serializable algebraic entries to `cache_dir` (JSON + `.npz`, zero pickle)."""
        target = Path(cache_dir)
        saved = 0
        with self._lock:
            for key, val in self._entries.items():
                stem = _path_disk_stem(key)
                if _serialize_payload_to_disk(target, stem, key, val):
                    saved += 1
            self.disk_saves += saved
        return saved

    def load_disk(self, cache_dir: str | Path) -> int:
        """Hydrate persisted algebraic entries from `cache_dir` into this session cache."""
        src = Path(cache_dir)
        if not src.is_dir():
            return 0
        loaded_n = 0
        with self._lock:
            for jp in sorted(src.glob("*.json")):
                item = _deserialize_payload_from_disk(jp)
                if item is None:
                    continue
                key, val = item
                if key not in self._entries:
                    while len(self._entries) >= self._max_entries:
                        self._entries.popitem(last=False)
                        self.evictions += 1
                    self._entries[key] = val
                    loaded_n += 1
            self.disk_loads += loaded_n
        return loaded_n

    def longest_prefix_match(self, path: Sequence[str]) -> tuple[tuple[str, ...], Any] | None:
        """Return the deepest cached ancestor matching `path` (RadixAttention prefix reuse)."""
        if isinstance(path, (str, bytes)):
            raise TypeError("longest_prefix_match expects a sequence of key segments, not str")
        with self._lock:
            for length in range(len(path), 0, -1):
                sub_key = tuple(path[:length])
                if sub_key in self._entries:
                    self._entries.move_to_end(sub_key)
                    self.hits += 1
                    return sub_key, self._entries[sub_key]
            self.misses += 1
            return None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_GLOBAL_RADIX_CACHE = RadixOperatorTree(max_entries=32)


def get_global_radix_cache() -> RadixOperatorTree:
    return _GLOBAL_RADIX_CACHE


__all__ = [
    "RadixOperatorTree",
    "compute_algebraic_operator_key",
    "compute_algebraic_topology_key",
    "get_global_radix_cache",
]
