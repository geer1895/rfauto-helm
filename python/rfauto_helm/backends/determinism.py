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

_DET_LOCK = threading.RLock()
_OPENBLAS_PROBE_DONE = False
_OPENBLAS_LIB: ctypes.CDLL | None = None

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _find_openblas_lib() -> ctypes.CDLL | None:
    global _OPENBLAS_PROBE_DONE, _OPENBLAS_LIB
    if _OPENBLAS_PROBE_DONE:
        return _OPENBLAS_LIB
    _OPENBLAS_PROBE_DONE = True
    try:
        import numpy as np

        pkg_dir = os.path.dirname(np.__file__)
        candidates: list[str] = []
        for root_name in ("numpy.libs", ".libs"):
            cand_dir = os.path.join(os.path.dirname(pkg_dir), root_name)
            if os.path.isdir(cand_dir):
                for fn in os.listdir(cand_dir):
                    low = fn.lower()
                    if "openblas" in low and (
                        low.endswith(".dll") or ".so" in low or low.endswith(".dylib")
                    ):
                        candidates.append(os.path.join(cand_dir, fn))
        for path in candidates:
            try:
                lib = ctypes.CDLL(path)
                if hasattr(lib, "openblas_set_num_threads") or hasattr(
                    lib, "scipy_openblas_set_num_threads"
                ):
                    _OPENBLAS_LIB = lib
                    return lib
            except OSError:
                continue
    except Exception:
        return None
    if sys.platform != "win32":
        for name in ("libopenblas.so.0", "libopenblas.so", "libopenblas.dylib"):
            try:
                lib = ctypes.CDLL(name)
                if hasattr(lib, "openblas_set_num_threads"):
                    _OPENBLAS_LIB = lib
                    return lib
            except OSError:
                continue
    return None


def _set_openblas_threads(n_threads: int) -> int | None:
    lib = _find_openblas_lib()
    if lib is None:
        return None
    get_fn = getattr(lib, "openblas_get_num_threads", None) or getattr(
        lib, "scipy_openblas_get_num_threads", None
    )
    set_fn = getattr(lib, "openblas_set_num_threads", None) or getattr(
        lib, "scipy_openblas_set_num_threads", None
    )
    if set_fn is None:
        return None
    prev: int | None = None
    if get_fn is not None:
        with contextlib.suppress(Exception):
            get_fn.argtypes = []
            get_fn.restype = ctypes.c_int
            prev = int(get_fn())
    with contextlib.suppress(Exception):
        set_fn.argtypes = [ctypes.c_int]
        set_fn.restype = None
        set_fn(int(max(1, n_threads)))
    return prev


@contextlib.contextmanager
def deterministic_execution(enabled: bool = True) -> Iterator[bool]:
    """Context manager enforcing bit-reproducible single-threaded ordered reductions."""
    if not enabled:
        yield False
        return

    from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

    with _DET_LOCK:
        prev_env: dict[str, str | None] = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
        for k in _THREAD_ENV_KEYS:
            os.environ[k] = "1"

        prev_rust: bool | None = None
        set_rust = None
        try:
            from rfauto_helm import _helm_core

            set_rust = getattr(_helm_core, "set_deterministic_mode_rs", None)
            if set_rust is not None:
                prev_rust = bool(set_rust(True))
        except ImportError:
            set_rust = None

        prev_oblas = _set_openblas_threads(1)
        try:
            with mkl_local_threads(1):
                yield True
        finally:
            if prev_oblas is not None:
                _set_openblas_threads(prev_oblas)
            if set_rust is not None and prev_rust is not None:
                with contextlib.suppress(Exception):
                    set_rust(prev_rust)
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


__all__ = ["deterministic_execution"]
