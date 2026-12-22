"""Opt-in Speculative Multi-Fidelity Screening (`SpeculativeScreener`).

Drafts a batch of candidates with a cheap proxy/coarse solver, shortlists every candidate
within ``accept_threshold + safety_margin`` (lower score is better), and verifies every
shortlisted candidate with the exact high-fidelity solver — guaranteeing ZERO unverified accepts.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class ScreeningResult:
    """Verified screening ledger with full timing and false-positive accounting."""

    n_total: int
    n_verified: int
    n_accepted: int
    false_positives_caught: int
    accepted_indices: list[int]
    draft_scores: list[float]
    verified_scores: dict[int, float]
    draft_wall_s: float
    verify_wall_s: float


class SpeculativeScreener:
    """Draft-and-verify batch screener guaranteeing exact high-fidelity acceptance."""

    def __init__(
        self,
        *,
        accept_threshold: float,
        safety_margin: float = 0.0,
        top_k_min: int = 0,
    ) -> None:
        self.accept_threshold = float(accept_threshold)
        self.safety_margin = max(0.0, float(safety_margin))
        self.top_k_min = max(0, int(top_k_min))

    def screen(
        self,
        candidates: Sequence[T],
        draft_score_fn: Callable[[T], float],
        verify_score_fn: Callable[[T], float],
    ) -> ScreeningResult:
        t0 = time.perf_counter()
        draft_scores = [float(draft_score_fn(c)) for c in candidates]
        t_draft = time.perf_counter() - t0

        cutoff = self.accept_threshold + self.safety_margin
        shortlist_set = {i for i, s in enumerate(draft_scores) if s <= cutoff}
        if self.top_k_min > 0 and len(shortlist_set) < min(self.top_k_min, len(candidates)):
            ranked = sorted(range(len(candidates)), key=lambda i: draft_scores[i])
            for idx in ranked[: self.top_k_min]:
                shortlist_set.add(idx)
        shortlist = sorted(shortlist_set)

        t1 = time.perf_counter()
        verified: dict[int, float] = {}
        accepted: list[int] = []
        fp_caught = 0
        for idx in shortlist:
            vs = float(verify_score_fn(candidates[idx]))
            verified[idx] = vs
            if vs <= self.accept_threshold:
                accepted.append(idx)
            elif draft_scores[idx] <= self.accept_threshold:
                fp_caught += 1
        t_verify = time.perf_counter() - t1

        return ScreeningResult(
            n_total=len(candidates),
            n_verified=len(shortlist),
            n_accepted=len(accepted),
            false_positives_caught=fp_caught,
            accepted_indices=accepted,
            draft_scores=draft_scores,
            verified_scores=verified,
            draft_wall_s=t_draft,
            verify_wall_s=t_verify,
        )


__all__ = ["ScreeningResult", "SpeculativeScreener"]
