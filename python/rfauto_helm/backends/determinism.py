"""Cross-platform deterministic execution guard for bit-reproducible solves.

Locks:
- Rust `_helm_core.set_deterministic_mode_rs(True)` (`faer::Par::Seq` + ordered sums)
- Intel oneMKL thread-local quota (`mkl_local_threads(1)`)
- OpenBLAS thread count (`openblas_set_num_threads(1)` when loaded)
- Process environment variables (`VECLIB_MAXIMUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `RAYON_NUM_THREADS`) for nested BLAS/LAPACK calls

Restores all prior state cleanly on exit.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from collections.abc import Iterator
from typing import Any

_DET_LOCK = threading.RLock()
_OPENBLAS_PROBE_DONE = False
_OPENBLAS_LIBS: list[ctypes.CDLL] = []

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

_OPENBLAS_SYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
    ("openblas_get_num_threads", "openblas_set_num_threads"),
)

_MKL_CBWR_BRANCH = 1
_MKL_CBWR_COMPATIBLE = 3


def _is_openblas_filename(name: str) -> bool:
    low = name.lower()
    return "openblas" in low and (
        low.endswith(".dll") or ".so" in low or low.endswith(".dylib")
    )


def _find_openblas_libs() -> list[ctypes.CDLL]:
    """Discover all OpenBLAS shared libraries loaded/bundled by numpy and scipy."""
    global _OPENBLAS_PROBE_DONE, _OPENBLAS_LIBS
    if _OPENBLAS_PROBE_DONE:
        return _OPENBLAS_LIBS
    _OPENBLAS_PROBE_DONE = True

    candidates: list[str] = []
    seen_paths: set[str] = set()

    def _add_candidate(path: str) -> None:
        key = os.path.realpath(path).lower()
        if key not in seen_paths:
            seen_paths.add(key)
            candidates.append(path)

    for mod_name in ("numpy", "scipy"):
        try:
            mod = __import__(mod_name)
        except Exception:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        pkg_dir = os.path.dirname(mod_file)
        parent_dir = os.path.dirname(pkg_dir)
        scan_dirs = [
            os.path.join(parent_dir, "numpy.libs"),
            os.path.join(parent_dir, "scipy.libs"),
            os.path.join(parent_dir, ".libs"),
            os.path.join(pkg_dir, ".libs"),
            os.path.join(pkg_dir, ".dylibs"),
        ]
        for cand_dir in scan_dirs:
            if not os.path.isdir(cand_dir):
                continue
            try:
                entries = sorted(os.listdir(cand_dir))
            except OSError:
                continue
            for fn in entries:
                if _is_openblas_filename(fn):
                    _add_candidate(os.path.join(cand_dir, fn))

    if sys.platform != "win32":
        for name in ("libopenblas.so.0", "libopenblas.so", "libopenblas.dylib"):
            _add_candidate(name)

    libs: list[ctypes.CDLL] = []
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        if any(hasattr(lib, set_sym) for _, set_sym in _OPENBLAS_SYM_PAIRS):
            libs.append(lib)
    _OPENBLAS_LIBS = libs
    return _OPENBLAS_LIBS


def _set_all_openblas_threads(n_threads: int) -> list[tuple[Any, int]]:
    """Lock all discovered numpy/scipy OpenBLAS libraries and return restore records."""
    saved: list[tuple[Any, int]] = []
    target = int(max(1, n_threads))
    for lib in _find_openblas_libs():
        for get_sym, set_sym in _OPENBLAS_SYM_PAIRS:
            set_fn = getattr(lib, set_sym, None)
            if set_fn is None:
                continue
            get_fn = getattr(lib, get_sym, None)
            prev: int | None = None
            if get_fn is not None:
                with contextlib.suppress(Exception):
                    get_fn.argtypes = []
                    get_fn.restype = ctypes.c_int
                    prev = int(get_fn())
            with contextlib.suppress(Exception):
                set_fn.argtypes = [ctypes.c_int]
                set_fn.restype = None
                set_fn(target)
                if prev is not None and prev > 0:
                    saved.append((set_fn, prev))
    return saved


def _restore_all_openblas_threads(saved: list[tuple[Any, int]]) -> None:
    for set_fn, prev_count in reversed(saved):
        with contextlib.suppress(Exception):
            set_fn(int(max(1, prev_count)))


def _set_mkl_cbwr_compatible() -> tuple[Any, int] | None:
    """Best-effort lock Intel oneMKL Conditional Numerical Reproducibility to COMPATIBLE."""
    try:
        from rfauto_helm.backends.mkl_pardiso_backend import _load_mkl_rt

        lib = _load_mkl_rt()
    except Exception:
        return None
    if lib is None:
        return None
    get_fn = getattr(lib, "MKL_CBWR_Get", None) or getattr(lib, "mkl_cbwr_get", None)
    set_fn = getattr(lib, "MKL_CBWR_Set", None) or getattr(lib, "mkl_cbwr_set", None)
    if get_fn is None or set_fn is None:
        return None
    try:
        get_fn.argtypes = [ctypes.c_int32]
        get_fn.restype = ctypes.c_int32
        set_fn.argtypes = [ctypes.c_int32]
        set_fn.restype = ctypes.c_int32
        prev_cbwr = int(get_fn(_MKL_CBWR_BRANCH))
        rc = int(set_fn(_MKL_CBWR_COMPATIBLE))
        if rc == 0 and prev_cbwr >= 0:
            return (set_fn, prev_cbwr)
    except Exception:
        return None
    return None


@contextlib.contextmanager
def deterministic_execution(enabled: bool = True) -> Iterator[bool]:
    """Context manager enforcing bit-reproducible single-threaded ordered reductions."""
    if not enabled:
        yield False
        return

    from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

    with _DET_LOCK:
        env_keys = (*_THREAD_ENV_KEYS, "MKL_CBWR")
        prev_env: dict[str, str | None] = {k: os.environ.get(k) for k in env_keys}
        for k in _THREAD_ENV_KEYS:
            os.environ[k] = "1"
        os.environ["MKL_CBWR"] = "COMPATIBLE"

        prev_rust: bool | None = None
        set_rust = None
        try:
            from rfauto_helm import _helm_core

            set_rust = getattr(_helm_core, "set_deterministic_mode_rs", None)
            if set_rust is not None:
                prev_rust = bool(set_rust(True))
        except ImportError:
            set_rust = None

        saved_oblas = _set_all_openblas_threads(1)
        saved_cbwr = _set_mkl_cbwr_compatible()
        try:
            with mkl_local_threads(1):
                yield True
        finally:
            if saved_cbwr is not None:
                set_cbwr_fn, prev_cbwr = saved_cbwr
                with contextlib.suppress(Exception):
                    set_cbwr_fn(int(prev_cbwr))
            _restore_all_openblas_threads(saved_oblas)
            if set_rust is not None and prev_rust is not None:
                with contextlib.suppress(Exception):
                    set_rust(prev_rust)
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


__all__ = ["deterministic_execution"]
