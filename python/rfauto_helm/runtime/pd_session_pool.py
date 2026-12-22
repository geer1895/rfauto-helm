"""Disaggregated Prefill-Decode (Factor-Node / Eval-Node) shared-memory session pool.

Uses Python stdlib `multiprocessing.shared_memory.SharedMemory` with Windows-safe `spawn`
workers so multiple Eval-Node processes can evaluate disjoint frequency chunks against a
zero-copy reduced-operator stack published by the Factor-Node. Strictly closes and unlinks
all shared-memory segments on context exit (zero leaked OS resources).
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np


def _pd_eval_worker(
    args: tuple[str, tuple[int, ...], str, tuple[int, ...], str, tuple[int, ...], np.ndarray],
) -> np.ndarray:
    """Top-level picklable worker evaluating reduced S(f) chunk from shared memory."""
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
    """Zero-copy shared-memory pool dispatching reduced frequency evals across worker processes."""

    def __init__(
        self,
        Aq_red_stack: np.ndarray,
        WTB: np.ndarray,
        VTC: np.ndarray,
        *,
        n_workers: int = 2,
    ) -> None:
        self._aq_arr = np.ascontiguousarray(Aq_red_stack, dtype=np.complex128)
        self._wtb_arr = np.ascontiguousarray(WTB, dtype=np.complex128)
        self._vtc_arr = np.ascontiguousarray(VTC, dtype=np.complex128)
        self._n_workers = max(1, int(n_workers))
        self._shms: list[SharedMemory] = []
        self._closed = False
        self.created_shm_names: list[str] = []

        self._shm_aq = self._alloc_and_copy(self._aq_arr)
        self._shm_wtb = self._alloc_and_copy(self._wtb_arr)
        self._shm_vtc = self._alloc_and_copy(self._vtc_arr)

    def _alloc_and_copy(self, arr: np.ndarray) -> SharedMemory:
        shm = SharedMemory(create=True, size=int(arr.nbytes))
        view: Any = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        view[...] = arr
        self._shms.append(shm)
        self.created_shm_names.append(shm.name)
        return shm

    def eval_batch(self, coeffs_batch: np.ndarray) -> np.ndarray:
        """Evaluate `(M, n_obs, n_exc)` reduced S-parameters across `n_workers` spawn processes."""
        if self._closed:
            raise RuntimeError("PDSessionPool is closed.")
        C_mat = np.ascontiguousarray(coeffs_batch, dtype=np.complex128)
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

        ctx = mp.get_context("spawn")
        tasks = [
            (
                self._shm_aq.name,
                self._aq_arr.shape,
                self._shm_wtb.name,
                self._wtb_arr.shape,
                self._shm_vtc.name,
                self._vtc_arr.shape,
                chunk,
            )
            for chunk in chunks
        ]
        with ctx.Pool(processes=min(self._n_workers, len(tasks))) as pool:
            parts = pool.map(_pd_eval_worker, tasks)
        return np.concatenate(parts, axis=0)

    def close(self) -> None:
        if self._closed:
            return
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
