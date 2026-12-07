"""Deterministic cosine near-duplicate suppression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real

from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.selection.diversity import DiversityCandidate, ExactCosineCache, cosine_similarity


class DeduplicationError(FleetMinerError):
    """Raised when cosine duplicate configuration or inputs are invalid."""


class DuplicateStatus(StrEnum):
    """OpenAPI-aligned selection-local duplicate status values."""

    UNIQUE = "UNIQUE"
    SUPPRESSED = "SUPPRESSED"


@dataclass(frozen=True, slots=True)
class DedupDecision:
    frame_id: str
    status: DuplicateStatus
    representative_frame_id: str | None = None
    similarity: float | None = None
    duplicate_group: str | None = None


@dataclass(frozen=True, slots=True)
class DeduplicationResult:
    kept_frame_ids: tuple[str, ...]
    decisions: tuple[DedupDecision, ...]


class CosineDuplicateGuard:
    """Evaluate one candidate against already accepted representatives."""

    def __init__(self, threshold: float, *, cosine_cache: ExactCosineCache | None = None) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise DeduplicationError("cosine duplicate threshold must be numeric")
        self.threshold = float(threshold)
        self._cosine_cache = cosine_cache
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise DeduplicationError("cosine duplicate threshold must be between 0 and 1")

    def evaluate(
        self,
        candidate: DiversityCandidate,
        representatives: Sequence[DiversityCandidate],
    ) -> DedupDecision:
        if not representatives:
            return DedupDecision(frame_id=candidate.frame_id, status=DuplicateStatus.UNIQUE)

        matches = tuple(
            (representative.frame_id, self._similarity(candidate, representative))
            for representative in representatives
        )
        representative_id, similarity = min(matches, key=lambda item: (-item[1], item[0]))
        if similarity >= self.threshold:
            return DedupDecision(
                frame_id=candidate.frame_id,
                status=DuplicateStatus.SUPPRESSED,
                representative_frame_id=representative_id,
                similarity=similarity,
                duplicate_group=representative_id,
            )
        return DedupDecision(frame_id=candidate.frame_id, status=DuplicateStatus.UNIQUE)

    def _similarity(self, candidate: DiversityCandidate, representative: DiversityCandidate) -> float:
        if self._cosine_cache is None:
            return cosine_similarity(candidate.vector, representative.vector)
        return self._cosine_cache.similarity(candidate, representative)


def suppress_near_duplicates(
    candidates: Sequence[DiversityCandidate],
    threshold: float,
) -> DeduplicationResult:
    """Suppress an ordered batch using only previously kept representatives."""

    guard = CosineDuplicateGuard(threshold)
    representatives: list[DiversityCandidate] = []
    decisions: list[DedupDecision] = []
    for candidate in candidates:
        decision = guard.evaluate(candidate, representatives)
        decisions.append(decision)
        if decision.status is DuplicateStatus.UNIQUE:
            representatives.append(candidate)
    return DeduplicationResult(
        kept_frame_ids=tuple(candidate.frame_id for candidate in representatives),
        decisions=tuple(decisions),
    )
