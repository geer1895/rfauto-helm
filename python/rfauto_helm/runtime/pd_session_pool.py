"""Disaggregated Prefill-Decode (Factor-Node / Eval-Node) shared-memory session pool.

Uses Python stdlib `multiprocessing.shared_memory.SharedMemory` with a **persistent** Windows-safe
`spawn` worker pool so repeated `eval_batch` calls reuse warm worker processes and pre-attached
shared-memory buffers (eliminating repeated ~1 s Windows spawn tax). Strictly closes workers and
unlinks all shared-memory segments on `close()` / `__exit__` (zero leaked OS resources).
"""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
from multiprocessing.pool import Pool
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np

# Per-worker persistent shared-memory attachment state (populated by `_pd_worker_init`)
_WORKER_CTX: dict[str, Any] = {}


def _pd_worker_cleanup() -> None:
    """Release attached SharedMemory views when a persistent worker process exits."""
    for key in ("shm_aq", "shm_wtb", "shm_vtc"):
        shm = _WORKER_CTX.pop(key, None)
        if shm is not None:
            with contextlib.suppress(Exception):
                shm.close()
    _WORKER_CTX.clear()


def _pd_worker_init(
    aq_name: str,
    aq_shape: tuple[int, ...],
    wtb_name: str,
    wtb_shape: tuple[int, ...],
    vtc_name: str,
    vtc_shape: tuple[int, ...],
) -> None:
    """Attach a persistent worker once to the parent's zero-copy SharedMemory operator stack."""
    _pd_worker_cleanup()
    shm_aq = SharedMemory(name=aq_name)
    shm_wtb = SharedMemory(name=wtb_name)
    shm_vtc = SharedMemory(name=vtc_name)
    _WORKER_CTX["shm_aq"] = shm_aq
    _WORKER_CTX["shm_wtb"] = shm_wtb
    _WORKER_CTX["shm_vtc"] = shm_vtc
    _WORKER_CTX["Aq"] = np.ndarray(aq_shape, dtype=np.complex128, buffer=shm_aq.buf)
    _WORKER_CTX["WTB"] = np.ndarray(wtb_shape, dtype=np.complex128, buffer=shm_wtb.buf)
    _WORKER_CTX["VTC"] = np.ndarray(vtc_shape, dtype=np.complex128, buffer=shm_vtc.buf)
    atexit.register(_pd_worker_cleanup)


def _pd_eval_chunk_persistent(coeffs_chunk: np.ndarray) -> np.ndarray:
    """Evaluate a `(M, Q)` reduced frequency chunk inside a warm persistent worker."""
    Aq = _WORKER_CTX["Aq"]
    WTB = _WORKER_CTX["WTB"]
    VTC = _WORKER_CTX["VTC"]
    M = int(coeffs_chunk.shape[0])
    r = int(Aq.shape[1])
    n_exc = int(WTB.shape[1])
    A_b = np.einsum("mq,qij->mij", coeffs_chunk, Aq, optimize=True)
    Y_b = np.linalg.solve(A_b, np.broadcast_to(WTB, (M, r, n_exc)))
    S_b = np.einsum("kj,mki->mji", VTC, Y_b, optimize=True)
    return np.asarray(S_b, dtype=np.complex128)


def _pd_eval_worker(
    args: tuple[str, tuple[int, ...], str, tuple[int, ...], str, tuple[int, ...], np.ndarray],
) -> np.ndarray:
    """Top-level picklable one-shot worker evaluating reduced S(f) chunk from shared memory."""
    aq_name, aq_shape, wtb_name, wtb_shape, vtc_name, vtc_shape, coeffs_chunk = args
    shm_aq = SharedMemory(name=aq_name)
    shm_wtb = SharedMemory(name=wtb_name)
    shm_vtc = SharedMemory(name=vtc_name)
    try:
        Aq = np.ndarray(aq_shape, dtype=np.complex128, buffer=shm_aq.buf)
        WTB = np.ndarray(wtb_shape, dtype=np.complex128, buffer=shm_wtb.buf)
        VTC = np.ndarray(vtc_shape, dtype=np.complex128, buffer=shm_vtc.buf)
        M = int(coeffs_chunk.shape[0])
        r = int(aq_shape[1])
        n_exc = int(wtb_shape[1])
        A_b = np.einsum("mq,qij->mij", coeffs_chunk, Aq, optimize=True)
        Y_b = np.linalg.solve(A_b, np.broadcast_to(WTB, (M, r, n_exc)))
        S_b = np.einsum("kj,mki->mji", VTC, Y_b, optimize=True)
        return np.asarray(S_b, dtype=np.complex128)
    finally:
        shm_aq.close()
        shm_wtb.close()
        shm_vtc.close()


class PDSessionPool:
    """Persistent zero-copy shared-memory pool dispatching reduced evals across warm workers."""

    def __init__(
        self,
        Aq_red_stack: np.ndarray,
        WTB: np.ndarray,
        VTC: np.ndarray,
        *,
        n_workers: int = 2,
        eager_start: bool = False,
    ) -> None:
        self._aq_arr = np.ascontiguousarray(Aq_red_stack, dtype=np.complex128)
        self._wtb_arr = np.ascontiguousarray(WTB, dtype=np.complex128)
        self._vtc_arr = np.ascontiguousarray(VTC, dtype=np.complex128)
        self._n_workers = max(1, int(n_workers))
        self._shms: list[SharedMemory] = []
        self._pool: Pool | None = None
        self._closed = False
        self.created_shm_names: list[str] = []
        self.pool_spawns: int = 0
        self.batches_evaluated: int = 0

        self._shm_aq = self._alloc_and_copy(self._aq_arr)
        self._shm_wtb = self._alloc_and_copy(self._wtb_arr)
        self._shm_vtc = self._alloc_and_copy(self._vtc_arr)

        if eager_start and self._n_workers > 1:
            self._ensure_pool()

    def _alloc_and_copy(self, arr: np.ndarray) -> SharedMemory:
        shm = SharedMemory(create=True, size=int(arr.nbytes))
        view: Any = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        view[...] = arr
        self._shms.append(shm)
        self.created_shm_names.append(shm.name)
        return shm

    def _ensure_pool(self) -> Pool:
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(
                processes=self._n_workers,
                initializer=_pd_worker_init,
                initargs=(
                    self._shm_aq.name,
                    self._aq_arr.shape,
                    self._shm_wtb.name,
                    self._wtb_arr.shape,
                    self._shm_vtc.name,
                    self._vtc_arr.shape,
                ),
            )
            self.pool_spawns += 1
        return self._pool

    def eval_batch(self, coeffs_batch: np.ndarray) -> np.ndarray:
        """Evaluate `(M, n_obs, n_exc)` reduced S-parameters across warm persistent workers."""
        if self._closed:
            raise RuntimeError("PDSessionPool is closed.")
        C_mat = np.ascontiguousarray(coeffs_batch, dtype=np.complex128)
        self.batches_evaluated += 1
        chunks = [c for c in np.array_split(C_mat, self._n_workers, axis=0) if c.shape[0] > 0]
        if self._n_workers == 1 or len(chunks) == 1:
            return _pd_eval_worker(
                (
                    self._shm_aq.name,
                    self._aq_arr.shape,
                    self._shm_wtb.name,
                    self._wtb_arr.shape,
                    self._shm_vtc.name,
                    self._vtc_arr.shape,
                    C_mat,
                )
            )

        pool = self._ensure_pool()
        parts = pool.map(_pd_eval_chunk_persistent, chunks)
        return np.concatenate(parts, axis=0)

    def close(self) -> None:
        if self._closed:
            return
        # 1. Shut down persistent worker processes first so all OS SharedMemory handles close!
        if self._pool is not None:
            pool = self._pool
            self._pool = None
            try:
                pool.close()
                pool.join()
            except Exception:  # noqa: BLE001
                pool.terminate()
                pool.join()
        # 2. Close and unlink every parent SharedMemory segment cleanly
        for shm in self._shms:
            try:
                shm.close()
            finally:
                with contextlib.suppress(FileNotFoundError):
                    shm.unlink()
        self._shms.clear()
        self._closed = True

    def __enter__(self) -> PDSessionPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["PDSessionPool"]
