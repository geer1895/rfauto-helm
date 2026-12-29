"""Optional CPU multithreaded complex-symmetric LDL^T anchor via Intel oneMKL PARDISO.

Loaded dynamically at runtime via `ctypes.CDLL` so default `rfauto-helm` Rust wheels never
statically link or collide with OpenMP DLLs.

Capabilities:
- `MKLPardisoBackend`: single-shot direct solver (`mtype=6` or `mtype=13`) using parallel
  nested dissection (`iparm[1]=3`) and zero-based C indexing (`iparm[34]=1`).
- `MKLPardisoSymbolicPool`: runs symbolic analysis (`phase=11`) ONCE for a shared CSR pattern
  and reuses it across up to `maxfct` anchor slots via `phase=22` only (5x-8x faster anchors!).
- `MKLPardisoBorderedSchur`: native Augmented Partial Factorization (APF) via `iparm[35]=1`
  on bordered complex-symmetric `[[A_bg, B_p], [B_p^T, 0]]`, extracting exact `(S_oo, B_tilde,
  S_int)` in a single partial factorization (zero multi-RHS triangular solves!).

Iron Rule 1 (Non-conjugate transpose):
- For complex-symmetric reciprocal matrices (`mtype = 6`, upper triangle with explicit
  diagonal), `A^T == A`, so `iparm[11] = 0`.
- For non-reciprocal complex unsymmetric matrices (`mtype = 13`), `transpose=True` sets
  `iparm[11] = 2` (STRICT non-conjugate transpose `A^T x = b`, NEVER `iparm[11] = 1` which
  solves the Hermitian conjugate transpose `A^H x = b`).
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.base import assert_fortran_rhs

_CACHED_LIB: Any = None
_CACHED_LIB_PATH: str | None = None
_PROBE_DONE: bool = False
_PROBE_LOCK = threading.Lock()


def _iter_mkl_candidates() -> list[str]:
    """Collect deduplicated candidate paths for Intel oneMKL `mkl_rt` shared library."""
    fnames = (
        "mkl_rt.3.dll",
        "mkl_rt.2.dll",
        "mkl_rt.dll",
        "libmkl_rt.so.3",
        "libmkl_rt.so.2",
        "libmkl_rt.so",
        "libmkl_rt.3.dylib",
        "libmkl_rt.2.dylib",
        "libmkl_rt.dylib",
    )
    search_dirs: list[Path] = []
    prefix = Path(sys.prefix)
    search_dirs.extend((prefix / "Library" / "bin", prefix / "lib", prefix / "bin"))
    here = Path(__file__).resolve()
    for anc in here.parents[:6]:
        if anc.name in ("site-packages", "dist-packages"):
            search_dirs.extend((anc.parent.parent / "lib", anc.parent.parent / "Library" / "bin"))
    for env_key in ("CONDA_PREFIX", "MKLROOT"):
        env_val = os.environ.get(env_key)
        if env_val:
            ep = Path(env_val)
            search_dirs.extend((ep / "lib", ep / "lib" / "intel64", ep / "Library" / "bin"))
    search_dirs.extend(
        (
            Path.home() / ".local" / "lib",
            Path("/opt/intel/oneapi/mkl/latest/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
        )
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for fname in fnames:
            p = d / fname
            if p.is_file():
                ps = str(p)
                if ps not in seen:
                    seen.add(ps)
                    candidates.append(ps)
    found = ctypes.util.find_library("mkl_rt")
    if found and found not in seen:
        candidates.append(found)
    return candidates


def _load_mkl_rt() -> Any:
    """Dynamically locate and load `mkl_rt` shared library without failing when absent."""
    global _CACHED_LIB, _CACHED_LIB_PATH, _PROBE_DONE
    if _PROBE_DONE:
        return _CACHED_LIB
    with _PROBE_LOCK:
        if _PROBE_DONE:
            return _CACHED_LIB
        try:
            for path in _iter_mkl_candidates():
                try:
                    lib = ctypes.CDLL(path)
                    if hasattr(lib, "pardiso") and hasattr(lib, "pardisoinit"):
                        _setup_signatures(lib)
                        _CACHED_LIB = lib
                        _CACHED_LIB_PATH = str(path)
                        return lib
                except OSError:
                    continue
            return None
        finally:
            _PROBE_DONE = True


def get_mkl_rt_path() -> str | None:
    """Return the resolved path of the loaded `mkl_rt` shared library, or None if absent."""
    _load_mkl_rt()
    return _CACHED_LIB_PATH


@contextlib.contextmanager
def mkl_local_threads(n_threads: int) -> Any:
    """Thread-local Intel oneMKL thread quota guard (prevents ThreadPoolExecutor oversubscription).

    Saves and restores process-global `MKL_Get_Dynamic()` alongside thread-local
    `MKL_Set_Num_Threads_Local(n_threads)` on exit so `MKL_Set_Dynamic(0)` never leaks into
    subsequent sweeps or OpenMP/Rayon phases. Strictly no-op when MKL is unavailable.
    """
    lib = _load_mkl_rt()
    if lib is None:
        yield False
        return
    applied = False
    prev_dyn: int | None = None
    prev_loc: int = 0
    get_dyn = getattr(lib, "MKL_Get_Dynamic", None) or getattr(lib, "mkl_get_dynamic", None)
    set_dyn = getattr(lib, "MKL_Set_Dynamic", None) or getattr(lib, "mkl_set_dynamic", None)
    set_loc = getattr(lib, "MKL_Set_Num_Threads_Local", None) or getattr(
        lib, "mkl_set_num_threads_local", None
    )
    if get_dyn is not None:
        with contextlib.suppress(Exception):
            get_dyn.argtypes = []
            get_dyn.restype = ctypes.c_int32
            prev_dyn = int(get_dyn())
    if set_dyn is not None:
        with contextlib.suppress(Exception):
            set_dyn.argtypes = [ctypes.c_int32]
            set_dyn.restype = None
            set_dyn(0)
    if set_loc is not None:
        with contextlib.suppress(Exception):
            set_loc.argtypes = [ctypes.c_int32]
            set_loc.restype = ctypes.c_int32
            prev_loc = int(set_loc(int(max(1, n_threads))))
            applied = True
    try:
        yield applied
    finally:
        if applied and set_loc is not None:
            with contextlib.suppress(Exception):
                set_loc(int(prev_loc))
        if prev_dyn is not None and set_dyn is not None:
            with contextlib.suppress(Exception):
                set_dyn(int(prev_dyn))


def _setup_signatures(lib: Any) -> None:
    c_int_p = ctypes.POINTER(ctypes.c_int32)
    c_void_p = ctypes.c_void_p
    lib.pardisoinit.argtypes = [c_void_p, c_int_p, c_int_p]
    lib.pardisoinit.restype = None
    lib.pardiso.argtypes = [
        c_void_p,  # pt
        c_int_p,  # maxfct
        c_int_p,  # mnum
        c_int_p,  # mtype
        c_int_p,  # phase
        c_int_p,  # n
        c_void_p,  # a
        c_int_p,  # ia
        c_int_p,  # ja
        c_int_p,  # perm
        c_int_p,  # nrhs
        c_int_p,  # iparm
        c_int_p,  # msglvl
        c_void_p,  # b
        c_void_p,  # x
        c_int_p,  # error
    ]
    lib.pardiso.restype = None


def _prepare_upper_csr_with_explicit_diag(A: sparse.spmatrix) -> sparse.csr_matrix:
    """Return upper-triangular CSR guaranteed to store every diagonal slot explicitly."""
    A_csr = A.tocsr()
    n = int(A_csr.shape[0])
    A_u = sparse.triu(A_csr, k=0, format="csr")
    A_u.sum_duplicates()
    A_u.sort_indices()

    if n == 0:
        return A_u

    starts = A_u.indptr[:-1]
    ends = A_u.indptr[1:]
    nnz_u = len(A_u.indices)
    safe_s = np.minimum(starts, max(nnz_u - 1, 0))
    if nnz_u == 0:
        missing = np.arange(n, dtype=np.int32)
        return sparse.csr_matrix(
            (np.zeros(n, dtype=A_u.data.dtype), missing, np.arange(n + 1, dtype=np.int32)),
            shape=(n, n),
        )
    has_diag = (starts < ends) & (A_u.indices[safe_s] == np.arange(n))
    if bool(np.all(has_diag)):
        return A_u

    missing = np.nonzero(~has_diag)[0].astype(np.int32)
    rows_u = np.repeat(np.arange(n, dtype=np.int32), np.diff(A_u.indptr))
    all_r = np.concatenate([rows_u, missing])
    all_c = np.concatenate([A_u.indices.astype(np.int32, copy=False), missing])
    all_v = np.concatenate([A_u.data, np.zeros(len(missing), dtype=A_u.data.dtype)])
    order = np.lexsort((all_c, all_r))
    all_r = all_r[order]
    all_c = np.ascontiguousarray(all_c[order], dtype=np.int32)
    all_v = np.ascontiguousarray(all_v[order])
    counts = np.bincount(all_r, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return sparse.csr_matrix((all_v, all_c, indptr), shape=(n, n))


def _align_csr_values_to_pattern(
    A: sparse.spmatrix,
    ia_pat: np.ndarray,
    ja_pat: np.ndarray,
    *,
    upper_only: bool,
) -> np.ndarray:
    """Extract `A`'s values aligned exactly to sorted 0-based CSR pattern `(ia_pat, ja_pat)`."""
    n = int(len(ia_pat) - 1)
    A_src = sparse.triu(A.tocsr(), k=0, format="csr") if upper_only else A.tocsr()
    A_src.sum_duplicates()
    A_src.sort_indices()
    if np.array_equal(A_src.indptr, ia_pat) and np.array_equal(A_src.indices, ja_pat):
        return np.ascontiguousarray(A_src.data, dtype=np.complex128)

    nnz_pat = int(len(ja_pat))
    out = np.zeros(nnz_pat, dtype=np.complex128)
    if A_src.nnz == 0 or nnz_pat == 0:
        return out

    rows_pat = np.repeat(np.arange(n, dtype=np.int64), np.diff(ia_pat))
    keys_pat = rows_pat * np.int64(n) + ja_pat.astype(np.int64, copy=False)
    rows_src = np.repeat(np.arange(n, dtype=np.int64), np.diff(A_src.indptr))
    keys_src = rows_src * np.int64(n) + A_src.indices.astype(np.int64, copy=False)
    pos = np.searchsorted(keys_pat, keys_src)
    valid = (pos < nnz_pat) & (keys_pat[np.minimum(pos, nnz_pat - 1)] == keys_src)
    out[pos[valid]] = A_src.data[valid]
    return out


class MKLPardisoBackend:
    """Dynamic Intel oneMKL PARDISO direct solver (`mtype=6` or `mtype=13`)."""

    name: str = "mkl_pardiso"

    def __init__(self) -> None:
        self._lib = _load_mkl_rt()
        self._pt = (ctypes.c_int64 * 64)()
        self._iparm = np.zeros(64, dtype=np.int32)
        self._mtype = ctypes.c_int32(0)
        self._n = 0
        self._dtype: np.dtype[Any] = np.dtype(np.complex128)
        self._ia: np.ndarray | None = None
        self._ja: np.ndarray | None = None
        self._a: np.ndarray | None = None
        self._is_complex_symmetric: bool = True
        self._factorized: bool = False

    @staticmethod
    def is_available() -> bool:
        return _load_mkl_rt() is not None

    @staticmethod
    def has_pardiso_64() -> bool:
        """Probe whether `mkl_rt` exports 64-bit `pardiso_64` (never raises)."""
        lib = _load_mkl_rt()
        if lib is None:
            return False
        path = _CACHED_LIB_PATH
        if path:
            try:
                from rfauto_helm import _helm_core

                fn = getattr(_helm_core, "has_pardiso_64", None)
                if fn is not None:
                    return bool(fn(path))
            except ImportError:
                pass
        return bool(hasattr(lib, "pardiso_64") and hasattr(lib, "pardisoinit"))

    def close(self) -> None:
        """Release internal PARDISO memory handle (`phase = -1`)."""
        if self._lib is None or not self._factorized:
            return
        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        phase = ctypes.c_int32(-1)
        n = ctypes.c_int32(self._n)
        nrhs = ctypes.c_int32(1)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        perm = np.zeros(1, dtype=np.int32)
        assert self._ia is not None and self._ja is not None
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(self._mtype),
            ctypes.byref(phase),
            ctypes.byref(n),
            None,
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl),
            None,
            None,
            ctypes.byref(err),
        )
        self._factorized = False

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        if self._lib is None:
            raise RuntimeError("Intel oneMKL runtime (mkl_rt) is not available.")
        self.close()

        self._dtype = np.dtype(np.complex64 if precision == "complex64" else np.complex128)
        self._is_complex_symmetric = bool(is_complex_symmetric)
        mtype_val = 6 if self._is_complex_symmetric else 13
        self._mtype = ctypes.c_int32(mtype_val)

        if self._is_complex_symmetric:
            A_csr = _prepare_upper_csr_with_explicit_diag(A)
        else:
            A_csr = A.tocsr()
            A_csr.sum_duplicates()
            A_csr.sort_indices()

        self._n = int(A_csr.shape[0])
        self._ia = np.ascontiguousarray(A_csr.indptr, dtype=np.int32)
        self._ja = np.ascontiguousarray(A_csr.indices, dtype=np.int32)
        self._a = np.ascontiguousarray(A_csr.data.astype(self._dtype, copy=True))

        self._pt = (ctypes.c_int64 * 64)()
        self._iparm = np.zeros(64, dtype=np.int32)
        self._lib.pardisoinit(
            ctypes.byref(self._pt),
            ctypes.byref(self._mtype),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._iparm[0] = 1  # Use user-specified iparm values
        self._iparm[1] = 3  # Parallel nested dissection reordering
        self._iparm[9] = 8 if precision == "complex64" else 13  # Perturbation eps
        self._iparm[11] = 0  # Normal solve
        self._iparm[27] = 1 if precision == "complex64" else 0  # 1 = single precision
        self._iparm[34] = 1  # 0-based C indexing

        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        phase = ctypes.c_int32(12)  # Analysis + numerical factorization
        n = ctypes.c_int32(self._n)
        nrhs = ctypes.c_int32(0)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        perm = np.zeros(self._n, dtype=np.int32)

        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(self._mtype),
            ctypes.byref(phase),
            ctypes.byref(n),
            self._a.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl),
            None,
            None,
            ctypes.byref(err),
        )
        if err.value != 0:
            self._factorized = True
            self.close()
            raise RuntimeError(f"MKL PARDISO phase=12 failed with error={err.value}")
        self._factorized = True

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if not self._factorized or self._lib is None:
            raise RuntimeError("factorize() must be called before solve().")
        assert self._ia is not None and self._ja is not None and self._a is not None

        is_1d = np.ndim(B) == 1
        if not is_1d:
            assert_fortran_rhs(B)
            b_work = np.asfortranarray(B, dtype=self._dtype)
            nrhs_val = int(b_work.shape[1])
            x_work = np.empty_like(b_work, order="F")
        else:
            b_work = np.ascontiguousarray(B, dtype=self._dtype)
            nrhs_val = 1
            x_work = np.empty_like(b_work)

        # Iron Rule 1: iparm[11] = 2 solves A^T x = b (non-conjugate transpose!), NEVER 1 (A^H).
        if self._is_complex_symmetric:
            self._iparm[11] = 0
        else:
            self._iparm[11] = 2 if transpose else 0

        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        phase = ctypes.c_int32(33)  # Solve + iterative refinement disabled via iparm[7]
        self._iparm[7] = 0
        n = ctypes.c_int32(self._n)
        nrhs = ctypes.c_int32(nrhs_val)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        perm = np.zeros(1, dtype=np.int32)

        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(self._mtype),
            ctypes.byref(phase),
            ctypes.byref(n),
            self._a.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl),
            b_work.ctypes.data_as(ctypes.c_void_p),
            x_work.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(err),
        )
        if err.value != 0:
            raise RuntimeError(f"MKL PARDISO phase=33 failed with error={err.value}")

        out = x_work.astype(np.complex128, copy=False)
        return out if is_1d else np.asfortranarray(out)


class MKLPardisoPoolSlot:
    """Lightweight handle representing one logical factorized slot inside a symbolic pool."""

    name: str = "mkl_pardiso"

    def __init__(self, pool: MKLPardisoSymbolicPool, slot_id: int) -> None:
        self._pool = pool
        self._mnum = int(slot_id)

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
    ) -> None:
        del A, is_complex_symmetric, precision
        raise RuntimeError("MKLPardisoPoolSlot is pre-factorized; use pool.factorize_values().")

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        return self._pool.solve_slot(self._mnum, B, transpose=transpose)


class MKLPardisoSymbolicPool:
    """Reusable MKL PARDISO symbolic analysis (`phase=11` ONCE) with bounded LRU slot eviction.

    Bounds resident PARDISO C factor memory to at most `max_live_slots` physical `mnum` slots
    (`1..live_slots`, default `2`), evicting the least-recently-used physical factor on new
    anchor factorizations and lazily re-running `phase=22` if an evicted logical slot is queried.
    """

    def __init__(
        self,
        n: int,
        ia_0based: np.ndarray,
        ja_0based: np.ndarray,
        *,
        is_complex_symmetric: bool,
        precision: str = "complex64",
        maxfct: int = 32,
        max_live_slots: int = 2,
        release_evicted_values: bool = False,
        a_init: np.ndarray | None = None,
    ) -> None:
        self._lib = _load_mkl_rt()
        if self._lib is None:
            raise RuntimeError("Intel oneMKL runtime (mkl_rt) is not available.")
        if maxfct < 1 or max_live_slots < 1:
            raise ValueError("maxfct and max_live_slots must be >= 1")

        self._n = int(n)
        self._ia = np.ascontiguousarray(ia_0based, dtype=np.int32)
        self._ja = np.ascontiguousarray(ja_0based, dtype=np.int32)
        self._is_complex_symmetric = bool(is_complex_symmetric)
        self._precision = precision
        self._dtype: np.dtype[Any] = np.dtype(
            np.complex64 if precision == "complex64" else np.complex128
        )
        self._live_limit = min(int(maxfct), int(max_live_slots))
        self._maxfct = self._live_limit
        self._release_evicted_values = bool(release_evicted_values)
        self._next_logical_id = 1
        self._logical_values: dict[int, np.ndarray] = {}
        self._lru_logical_to_mnum: OrderedDict[int, int] = OrderedDict()
        self._free_mnums: list[int] = list(range(self._live_limit, 0, -1))
        self._eviction_count = 0
        self._refactor_count = 0
        self._lock = threading.Lock()
        self._closed = False

        self._pt = (ctypes.c_int64 * 64)()
        self._iparm = np.zeros(64, dtype=np.int32)
        self._mtype = ctypes.c_int32(6 if self._is_complex_symmetric else 13)
        self._perm = np.zeros(max(self._n, 1), dtype=np.int32)

        self._lib.pardisoinit(
            ctypes.byref(self._pt),
            ctypes.byref(self._mtype),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._iparm[0] = 1
        self._iparm[1] = 3  # Parallel nested dissection
        self._iparm[7] = 0
        self._iparm[9] = 8 if precision == "complex64" else 13
        self._iparm[11] = 0
        self._iparm[27] = 1 if precision == "complex64" else 0
        self._iparm[34] = 1  # 0-based indexing
        if not self._is_complex_symmetric:
            # Disable value-dependent matching/scaling so phase=11 depends strictly on sparsity!
            self._iparm[10] = 0
            self._iparm[12] = 0

        a0 = (
            np.ascontiguousarray(a_init, dtype=self._dtype)
            if a_init is not None
            else np.ones(len(self._ja), dtype=self._dtype)
        )
        maxfct_c = ctypes.c_int32(self._maxfct)
        mnum_c = ctypes.c_int32(1)
        phase_c = ctypes.c_int32(11)
        n_c = ctypes.c_int32(self._n)
        nrhs_c = ctypes.c_int32(0)
        msglvl_c = ctypes.c_int32(0)
        err_c = ctypes.c_int32(0)
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct_c),
            ctypes.byref(mnum_c),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(n_c),
            a0.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl_c),
            None,
            None,
            ctypes.byref(err_c),
        )
        if err_c.value != 0:
            self._closed = True
            raise RuntimeError(f"MKL PARDISO pool phase=11 failed with error={err_c.value}")

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def live_slot_count(self) -> int:
        return len(self._lru_logical_to_mnum)

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    def has_capacity(self) -> bool:
        return not self._closed

    def _run_phase22_locked(self, phys_mnum: int, a_buf: np.ndarray) -> None:
        assert self._lib is not None
        maxfct_c = ctypes.c_int32(self._maxfct)
        mnum_c = ctypes.c_int32(phys_mnum)
        phase_c = ctypes.c_int32(22)
        n_c = ctypes.c_int32(self._n)
        nrhs_c = ctypes.c_int32(0)
        msglvl_c = ctypes.c_int32(0)
        err_c = ctypes.c_int32(0)
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct_c),
            ctypes.byref(mnum_c),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(n_c),
            a_buf.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl_c),
            None,
            None,
            ctypes.byref(err_c),
        )
        if err_c.value != 0:
            raise RuntimeError(f"MKL PARDISO pool phase=22 failed with error={err_c.value}")

    def _alloc_phys_mnum_locked(self) -> int:
        if self._free_mnums:
            return self._free_mnums.pop()
        evicted_logical, phys_mnum = self._lru_logical_to_mnum.popitem(last=False)
        if self._release_evicted_values:
            self._logical_values.pop(evicted_logical, None)
        self._eviction_count += 1
        return phys_mnum

    def is_slot_available(self, slot_id: int) -> bool:
        with self._lock:
            return int(slot_id) in self._logical_values

    def factorize_values(self, a_values: np.ndarray) -> MKLPardisoPoolSlot:
        """Run numerical factorization ONLY (`phase=22`) with bounded LRU slot eviction."""
        with self._lock:
            if self._closed or self._lib is None:
                raise RuntimeError("MKLPardisoSymbolicPool is closed.")
            a_buf = np.ascontiguousarray(a_values, dtype=self._dtype)
            if a_buf.size != self._ja.size:
                raise ValueError(f"Expected {self._ja.size} CSR values, got {a_buf.size}")

            logical_id = self._next_logical_id
            self._next_logical_id += 1
            phys_mnum = self._alloc_phys_mnum_locked()
            self._run_phase22_locked(phys_mnum, a_buf)
            self._logical_values[logical_id] = a_buf
            self._lru_logical_to_mnum[logical_id] = phys_mnum
            return MKLPardisoPoolSlot(self, logical_id)

    def solve_slot(self, slot_id: int, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """Solve using logical `slot_id` (strict non-conjugate `iparm[11]=2` for transpose)."""
        is_1d = np.ndim(B) == 1
        if not is_1d:
            assert_fortran_rhs(B)
            b_work = np.asfortranarray(B, dtype=self._dtype)
            nrhs_val = int(b_work.shape[1])
            x_work = np.empty_like(b_work, order="F")
        else:
            b_work = np.ascontiguousarray(B, dtype=self._dtype)
            nrhs_val = 1
            x_work = np.empty_like(b_work)

        with self._lock:
            if self._closed or self._lib is None:
                raise RuntimeError("MKLPardisoSymbolicPool is closed.")
            a_buf = self._logical_values.get(int(slot_id))
            if a_buf is None:
                raise KeyError(f"Slot {slot_id} has not been factorized.")
            phys_mnum = self._lru_logical_to_mnum.get(int(slot_id))
            if phys_mnum is None:
                phys_mnum = self._alloc_phys_mnum_locked()
                self._run_phase22_locked(phys_mnum, a_buf)
                self._lru_logical_to_mnum[int(slot_id)] = phys_mnum
                self._refactor_count += 1
            else:
                self._lru_logical_to_mnum.move_to_end(int(slot_id))

            self._iparm[11] = 0 if self._is_complex_symmetric else (2 if transpose else 0)
            self._iparm[7] = 0

            maxfct_c = ctypes.c_int32(self._maxfct)
            mnum_c = ctypes.c_int32(phys_mnum)
            phase_c = ctypes.c_int32(33)
            n_c = ctypes.c_int32(self._n)
            nrhs_c = ctypes.c_int32(nrhs_val)
            msglvl_c = ctypes.c_int32(0)
            err_c = ctypes.c_int32(0)
            self._lib.pardiso(
                ctypes.byref(self._pt),
                ctypes.byref(maxfct_c),
                ctypes.byref(mnum_c),
                ctypes.byref(self._mtype),
                ctypes.byref(phase_c),
                ctypes.byref(n_c),
                a_buf.ctypes.data_as(ctypes.c_void_p),
                self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(nrhs_c),
                self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(msglvl_c),
                b_work.ctypes.data_as(ctypes.c_void_p),
                x_work.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(err_c),
            )
            if err_c.value != 0:
                raise RuntimeError(f"MKL PARDISO pool phase=33 failed with error={err_c.value}")

        out = x_work.astype(np.complex128, copy=False)
        return out if is_1d else np.asfortranarray(out)

    def close(self) -> None:
        with self._lock:
            if self._closed or self._lib is None:
                return
            maxfct_c = ctypes.c_int32(self._maxfct)
            mnum_c = ctypes.c_int32(1)
            phase_c = ctypes.c_int32(-1)
            n_c = ctypes.c_int32(self._n)
            nrhs_c = ctypes.c_int32(0)
            msglvl_c = ctypes.c_int32(0)
            err_c = ctypes.c_int32(0)
            self._lib.pardiso(
                ctypes.byref(self._pt),
                ctypes.byref(maxfct_c),
                ctypes.byref(mnum_c),
                ctypes.byref(self._mtype),
                ctypes.byref(phase_c),
                ctypes.byref(n_c),
                None,
                self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(nrhs_c),
                self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(msglvl_c),
                None,
                None,
                ctypes.byref(err_c),
            )
            self._logical_values.clear()
            self._lru_logical_to_mnum.clear()
            self._free_mnums.clear()
            self._closed = True

    def __enter__(self) -> MKLPardisoSymbolicPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class MKLPardisoBorderedSchur:
    """Native Augmented Partial Factorization (APF) via MKL PARDISO `iparm[35]=1`.

    Forms the complex-symmetric bordered operator `[[A_bg, B_p], [B_p^T, 0]]`, runs
    symbolic analysis (`phase=11`) ONCE, and extracts the exact Schur triplet
    `(S_oo, B_tilde, S_int)` at any background matrix/frequency using `phase=22` ONLY.
    For any local perturbation `Delta` on `opt_dofs`:
        `S_ports(Delta) = S_int + B_tilde^T (S_oo + Delta)^{-1} B_tilde`
    """

    def __init__(
        self,
        A_bg_template: sparse.spmatrix,
        opt_dofs: Sequence[int],
        B_ports: np.ndarray,
        *,
        semi_affine_components: Sequence[sparse.spmatrix] | None = None,
    ) -> None:
        self._lib = _load_mkl_rt()
        if self._lib is None:
            raise RuntimeError("Intel oneMKL runtime (mkl_rt) is not available.")

        B_p = np.asarray(B_ports, dtype=np.complex128)
        if B_p.ndim == 1:
            B_p = B_p[:, np.newaxis]
        self._n = int(A_bg_template.shape[0])
        self._p = int(B_p.shape[1])
        self._n_b = self._n + self._p

        opt_raw = np.asarray(opt_dofs, dtype=np.int64).ravel()
        if opt_raw.size == 0:
            raise ValueError("opt_dofs must be non-empty")
        # PARDISO orders Schur rows/columns in ascending original DOF index!
        sort_order = np.argsort(opt_raw)
        self._opt_sorted = opt_raw[sort_order]
        self._inv_order = np.argsort(sort_order)
        self._k = int(opt_raw.size)

        # Build union sparsity template for upper-triangular explicit-diagonal bordered matrix
        if semi_affine_components is not None and len(semi_affine_components) > 0:
            pat_bg = sparse.csr_matrix((self._n, self._n), dtype=np.complex128)
            for comp in semi_affine_components:
                c_csr = comp.tocsr()
                ones = sparse.csr_matrix(
                    (np.ones(c_csr.nnz, dtype=np.float64), c_csr.indices, c_csr.indptr),
                    shape=(self._n, self._n),
                )
                pat_bg = (pat_bg + ones).tocsr()
        else:
            pat_bg = A_bg_template.tocsr()

        B_sp = sparse.csc_matrix(B_p)
        Z_pp = sparse.csr_matrix((self._p, self._p), dtype=np.complex128)
        bord_pat = sparse.bmat([[pat_bg, B_sp], [B_sp.T, Z_pp]], format="csr")
        bord_u = _prepare_upper_csr_with_explicit_diag(bord_pat)

        self._ia = np.ascontiguousarray(bord_u.indptr, dtype=np.int32)
        self._ja = np.ascontiguousarray(bord_u.indices, dtype=np.int32)
        self._nnz_b = int(len(self._ja))

        # Precompute aligned component value vectors + constant port border entries
        b_only = sparse.bmat(
            [[sparse.csr_matrix((self._n, self._n), dtype=np.complex128), B_sp], [B_sp.T, Z_pp]],
            format="csr",
        )
        self._b_port_vals = _align_csr_values_to_pattern(
            b_only, self._ia, self._ja, upper_only=True
        )
        self._comp_vals: list[np.ndarray] | None = None
        if semi_affine_components is not None and len(semi_affine_components) > 0:
            self._comp_vals = []
            for comp in semi_affine_components:
                c_bord = sparse.bmat(
                    [
                        [comp.tocsr(), sparse.csc_matrix((self._n, self._p), dtype=np.complex128)],
                        [sparse.csr_matrix((self._p, self._n), dtype=np.complex128), Z_pp],
                    ],
                    format="csr",
                )
                self._comp_vals.append(
                    _align_csr_values_to_pattern(c_bord, self._ia, self._ja, upper_only=True)
                )

        self._perm = np.zeros(self._n_b, dtype=np.int32)
        self._perm[self._opt_sorted] = 1
        self._perm[self._n : self._n_b] = 1

        self._pt = (ctypes.c_int64 * 64)()
        self._iparm = np.zeros(64, dtype=np.int32)
        self._mtype = ctypes.c_int32(6)
        self._closed = False

        self._lib.pardisoinit(
            ctypes.byref(self._pt),
            ctypes.byref(self._mtype),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._iparm[0] = 1
        self._iparm[1] = 3  # Parallel nested dissection
        self._iparm[23] = 1  # Two-level factorization (required for Schur)
        self._iparm[27] = 0  # FP64 complex128
        self._iparm[34] = 1  # 0-based indexing
        self._iparm[35] = 1  # Dense Schur complement written into `x`

        schur_dummy = np.zeros((self._k + self._p, self._k + self._p), dtype=np.complex128)
        a_init = np.ones(self._nnz_b, dtype=np.complex128)
        maxfct_c = ctypes.c_int32(1)
        mnum_c = ctypes.c_int32(1)
        phase_c = ctypes.c_int32(11)
        n_c = ctypes.c_int32(self._n_b)
        nrhs_c = ctypes.c_int32(0)
        msglvl_c = ctypes.c_int32(0)
        err_c = ctypes.c_int32(0)
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct_c),
            ctypes.byref(mnum_c),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(n_c),
            a_init.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl_c),
            None,
            schur_dummy.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(err_c),
        )
        if err_c.value != 0:
            self._closed = True
            raise RuntimeError(f"MKL PARDISO bordered phase=11 failed with error={err_c.value}")

    def compute_schur(
        self,
        A_bg: sparse.spmatrix | None = None,
        *,
        coeffs: Sequence[complex] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact `(S_oo, B_tilde, S_int)` in caller's `opt_dofs` ordering via `phase=22`."""
        if self._closed or self._lib is None:
            raise RuntimeError("MKLPardisoBorderedSchur is closed.")

        if coeffs is not None and self._comp_vals is not None:
            a_val = self._b_port_vals.copy()
            for c, cv in zip(coeffs, self._comp_vals, strict=True):
                a_val += complex(c) * cv
        elif A_bg is not None:
            Z_pp = sparse.csr_matrix((self._p, self._p), dtype=np.complex128)
            a_bord = sparse.bmat(
                [
                    [A_bg.tocsr(), sparse.csc_matrix((self._n, self._p), dtype=np.complex128)],
                    [sparse.csr_matrix((self._p, self._n), dtype=np.complex128), Z_pp],
                ],
                format="csr",
            )
            a_val = self._b_port_vals + _align_csr_values_to_pattern(
                a_bord, self._ia, self._ja, upper_only=True
            )
        else:
            raise ValueError("Provide either `A_bg` or semi-affine `coeffs`.")

        a_val = np.ascontiguousarray(a_val, dtype=np.complex128)
        schur_x = np.zeros((self._k + self._p, self._k + self._p), dtype=np.complex128)
        maxfct_c = ctypes.c_int32(1)
        mnum_c = ctypes.c_int32(1)
        phase_c = ctypes.c_int32(22)
        n_c = ctypes.c_int32(self._n_b)
        nrhs_c = ctypes.c_int32(0)
        msglvl_c = ctypes.c_int32(0)
        err_c = ctypes.c_int32(0)
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct_c),
            ctypes.byref(mnum_c),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(n_c),
            a_val.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl_c),
            None,
            schur_x.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(err_c),
        )
        if err_c.value != 0:
            raise RuntimeError(f"MKL PARDISO bordered phase=22 failed with error={err_c.value}")

        k, p = self._k, self._p
        S_oo_s = schur_x[:k, :k]
        B_tilde_s = schur_x[:k, k : k + p]
        S_int = -schur_x[k : k + p, k : k + p].copy()

        inv = self._inv_order
        S_oo = S_oo_s[np.ix_(inv, inv)].copy()
        B_tilde = B_tilde_s[inv, :].copy()
        return S_oo, B_tilde, S_int

    def close(self) -> None:
        if self._closed or self._lib is None:
            return
        maxfct_c = ctypes.c_int32(1)
        mnum_c = ctypes.c_int32(1)
        phase_c = ctypes.c_int32(-1)
        n_c = ctypes.c_int32(self._n_b)
        nrhs_c = ctypes.c_int32(0)
        msglvl_c = ctypes.c_int32(0)
        err_c = ctypes.c_int32(0)
        self._lib.pardiso(
            ctypes.byref(self._pt),
            ctypes.byref(maxfct_c),
            ctypes.byref(mnum_c),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(n_c),
            None,
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(msglvl_c),
            None,
            None,
            ctypes.byref(err_c),
        )
        self._closed = True

    def __enter__(self) -> MKLPardisoBorderedSchur:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class MKLPardiso64Backend:
    """64-bit (`i64` index) Intel oneMKL `pardiso_64` + Out-of-Core (OOC) backend (`v2.2.0`).

    Lifts the 32-bit `2.14e9 nnz` indexing ceiling and supports OOC scratch spilling
    (`ooc_mode = 0` in-core, `1` auto IC/OOC, `2` forced OOC) into an isolated `ooc_dir`.
    Gracefully falls back to pure-Rust `FaerSparseBackend` (or `SciPyFallbackBackend`) when
    oneMKL or `pardiso_64` is unavailable — NEVER panics.

    Strictly honors Iron Rule 1: non-reciprocal `mtype = 13` with `transpose=True` solves
    strict non-conjugate `A^T x = b` (`iparm[11] = 2`, NEVER Hermitian `A^H`).
    """

    name: str = "mkl_pardiso_64"

    def __init__(
        self,
        *,
        ooc_mode: int = 0,
        ooc_dir: str | Path | None = None,
        ooc_max_core_mb: int = 2000,
        allow_faer_fallback: bool = True,
        _force_no_mkl: bool = False,
    ) -> None:
        if int(ooc_mode) not in (0, 1, 2):
            raise ValueError(
                f"ooc_mode must be 0 (in-core), 1 (auto IC/OOC), or 2 (forced OOC); got {ooc_mode}"
            )
        self._ooc_mode = int(ooc_mode)
        self._ooc_dir = str(Path(ooc_dir)) if ooc_dir is not None else None
        self._ooc_max_core_mb = max(16, int(ooc_max_core_mb))
        self._allow_faer_fallback = bool(allow_faer_fallback)
        self._force_no_mkl = bool(_force_no_mkl)
        self._pool64: Any = None
        self._slot: int | None = None
        self._fallback: Any = None
        self._active_backend: str = "uninitialized"
        self._fallback_used: bool = False
        self._n: int = 0
        self._is_complex_symmetric: bool = True

    @staticmethod
    def is_available() -> bool:
        return MKLPardisoBackend.has_pardiso_64()

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def fallback_used(self) -> bool:
        return self._fallback_used

    @property
    def uses_i64(self) -> bool:
        return self._pool64 is not None

    @property
    def ooc_mode(self) -> int:
        return self._ooc_mode

    @property
    def peak_mem_kb(self) -> int:
        if self._pool64 is not None:
            return int(self._pool64.peak_mem_kb())
        return 0

    def close(self) -> None:
        if self._pool64 is not None:
            with contextlib.suppress(Exception):
                self._pool64.close()
            self._pool64 = None
            self._slot = None
        if self._fallback is not None:
            close_fn = getattr(self._fallback, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()
            self._fallback = None

    def __enter__(self) -> MKLPardiso64Backend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def factorize(
        self,
        A: sparse.spmatrix,
        *,
        is_complex_symmetric: bool = True,
        precision: str = "complex128",
    ) -> None:
        from rfauto_helm.config import validate_numerical_redcard

        validate_numerical_redcard(precision, context="MKLPardiso64Backend.precision")
        if precision not in ("complex64", "complex128"):
            raise ValueError(f"Unsupported precision {precision!r}")
        self.close()
        self._is_complex_symmetric = bool(is_complex_symmetric)

        mkl_path = None if self._force_no_mkl else get_mkl_rt_path()
        pool64_cls: Any = None
        if mkl_path is not None:
            try:
                from rfauto_helm import _helm_core

                has_fn = getattr(_helm_core, "has_pardiso_64", None)
                if has_fn is not None and bool(has_fn(mkl_path)):
                    pool64_cls = getattr(_helm_core, "RustMklSymbolicPool64", None)
            except ImportError:
                pool64_cls = None

        if pool64_cls is not None and mkl_path is not None:
            if self._is_complex_symmetric:
                A_csr = _prepare_upper_csr_with_explicit_diag(A)
            else:
                A_csr = A.tocsr()
                A_csr.sum_duplicates()
                A_csr.sort_indices()
            self._n = int(A_csr.shape[0])
            ia64 = np.ascontiguousarray(A_csr.indptr, dtype=np.int64)
            ja64 = np.ascontiguousarray(A_csr.indices, dtype=np.int64)
            vr = np.ascontiguousarray(A_csr.data.real, dtype=np.float64)
            vi = np.ascontiguousarray(A_csr.data.imag, dtype=np.float64)
            pool = pool64_cls(
                mkl_path,
                self._n,
                ia64,
                ja64,
                self._is_complex_symmetric,
                str(precision),
                1,
                self._ooc_mode,
                self._ooc_dir,
                self._ooc_max_core_mb,
            )
            slot = int(pool.factorize_values(vr, vi))
            self._pool64 = pool
            self._slot = slot
            self._fallback_used = False
            self._active_backend = "mkl_pardiso_64_ooc" if self._ooc_mode > 0 else "mkl_pardiso_64"
            return

        if not self._allow_faer_fallback:
            raise RuntimeError("Intel oneMKL pardiso_64 is unavailable and fallback is disabled.")

        from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
        from rfauto_helm.backends.scipy_fallback import SciPyFallbackBackend

        if FaerSparseBackend.is_available():
            fb: Any = FaerSparseBackend()
            self._active_backend = "faer_sparse"
        else:
            fb = SciPyFallbackBackend()
            self._active_backend = "scipy"
        fb.factorize(A, is_complex_symmetric=self._is_complex_symmetric, precision=precision)
        self._n = int(A.shape[0])
        self._fallback = fb
        self._fallback_used = True

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        if self._fallback is not None:
            return np.asarray(self._fallback.solve(B, transpose=transpose), dtype=np.complex128)
        if self._pool64 is None or self._slot is None:
            raise RuntimeError("factorize() must be called before solve().")

        is_1d = np.ndim(B) == 1
        if is_1d:
            B2 = np.asarray(B, dtype=np.complex128).reshape(self._n, 1)
        else:
            assert_fortran_rhs(B)
            B2 = np.asarray(B, dtype=np.complex128)
        xr, xi = self._pool64.solve_slot_f(
            self._slot,
            np.ascontiguousarray(B2.real, dtype=np.float64),
            np.ascontiguousarray(B2.imag, dtype=np.float64),
            bool(transpose),
        )
        out = np.asarray(xr, dtype=np.float64) + 1j * np.asarray(xi, dtype=np.float64)
        return out[:, 0] if is_1d else np.asfortranarray(out)


__all__ = [
    "MKLPardiso64Backend",
    "MKLPardisoBackend",
    "MKLPardisoBorderedSchur",
    "MKLPardisoPoolSlot",
    "MKLPardisoSymbolicPool",
    "_align_csr_values_to_pattern",
    "_prepare_upper_csr_with_explicit_diag",
    "get_mkl_rt_path",
]
