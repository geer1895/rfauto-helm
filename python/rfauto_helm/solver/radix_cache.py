"""Algebraic prefix radix tree cache (`RadixOperatorTree`) inspired by SGLang RadixAttention.

Strictly keyed by **algebraic CSR matrix topology & component signatures** (shape, nnz,
sample index/ptr checksums, symmetry signature) — NEVER by non-deterministic Gmsh mesh files
(Ban #16 compliant!). Enables zero-cold-start sharing of:
- Level 1: Parity orbits + folded component templates + symbolic factorization metadata
- Level 2: Persistent reduced bases / latent snapshots across multi-agent sessions
with deterministic LRU eviction.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse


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


@dataclass(slots=True)
class RadixNode:
    """Cached algebraic prefix payload at one level of the radix tree."""

    key: str
    payload: Any
    children: dict[str, RadixNode] = field(default_factory=dict)


class RadixOperatorTree:
    """Thread-safe LRU-capped algebraic prefix cache for multi-session & multi-agent reuse."""

    def __init__(self, *, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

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
            self.misses += 1
            return None

    def put(self, prefix_path: Sequence[str], value: Any) -> None:
        key = tuple(prefix_path)
        with self._lock:
            if key in self._entries:
                self._entries[key] = value
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
            self._entries[key] = value

    def longest_prefix_match(self, path: Sequence[str]) -> tuple[tuple[str, ...], Any] | None:
        """Return the deepest cached ancestor matching `path` (RadixAttention prefix reuse)."""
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
