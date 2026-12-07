"""Deterministic cosine k-center ordering over precomputed embeddings."""

from __future__ import annotations

import math
import operator
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real

from fleet_miner.domain.errors import FleetMinerError
from fleet_miner.selection.progress import SelectionProgressCallback, SelectionProgressEvent

NORMALIZED_NORM_TOLERANCE = 1e-6


class DiversitySelectionError(FleetMinerError):
    """Raised when diversity inputs cannot produce a deterministic ordering."""


class InvalidDiversityCandidateError(DiversitySelectionError):
    """Raised when a candidate identity or embedding violates the contract."""


@dataclass(frozen=True, slots=True)
class DiversityCandidate:
    """Selection-local identity and its already normalized embedding."""

    frame_id: str
    vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class KCenterItem:
    """One item in the deterministic full-pool k-center traversal."""

    frame_id: str
    diversity_score: float
    nearest_center_id: str | None


@dataclass(frozen=True, slots=True)
class FixedKFillResult:
    """Greedy cosine-relaxation additions made after strict refinement."""

    rescued: tuple[KCenterItem, ...]


@dataclass(slots=True)
class ExactCosineCache:
    """Run-local exact pair cache; values always originate in cosine_similarity."""

    values: dict[tuple[str, str], float]
    frame_ids: Sequence[str] = ()
    requests: int = 0
    hits: int = 0
    _indices: dict[str, int] = field(init=False, repr=False)
    _compact_values: array | None = field(init=False, repr=False)
    _compact_present: bytearray | None = field(init=False, repr=False)
    _compact_misses: int = field(init=False, default=0, repr=False)

    def __post_init__(self) -> None:
        self._indices = {frame_id: index for index, frame_id in enumerate(self.frame_ids)}
        if len(self._indices) != len(self.frame_ids):
            raise InvalidDiversityCandidateError("cosine cache frame ids must be unique")
        slots = len(self.frame_ids) * (len(self.frame_ids) + 1) // 2
        self._compact_values = array("d", [0.0]) * slots if slots else None
        self._compact_present = bytearray(slots) if slots else None

    @property
    def misses(self) -> int:
        return self._compact_misses if self._compact_values is not None else len(self.values)

    @property
    def entry_count(self) -> int:
        return self.misses

    @property
    def estimated_memory_bytes(self) -> int:
        if self._compact_values is not None and self._compact_present is not None:
            return len(self._compact_values) * 8 + len(self._compact_present)
        # Two interned frame-id references plus one binary64 value per entry;
        # deliberately a lower-bound diagnostic, never selection input.
        return len(self.values) * 24

    def similarity(self, left: DiversityCandidate, right: DiversityCandidate) -> float:
        self.requests += 1
        left_index = self._indices.get(left.frame_id)
        right_index = self._indices.get(right.frame_id)
        if left_index is not None and right_index is not None and self._compact_values is not None and self._compact_present is not None:
            lower, upper = (left_index, right_index) if left_index <= right_index else (right_index, left_index)
            slot = upper * (upper + 1) // 2 + lower
            if self._compact_present[slot]:
                self.hits += 1
                return self._compact_values[slot]
            value = cosine_similarity(left.vector, right.vector)
            self._compact_values[slot] = value
            self._compact_present[slot] = 1
            self._compact_misses += 1
            return value
        key = (left.frame_id, right.frame_id) if left.frame_id <= right.frame_id else (right.frame_id, left.frame_id)
        value = self.values.get(key)
        if value is not None:
            self.hits += 1
            return value
        value = cosine_similarity(left.vector, right.vector)
        self.values[key] = value
        return value

    def snapshot_values(self) -> dict[tuple[str, str], float]:
        """Materialize compact entries only for benchmark parity references."""

        if self._compact_values is None or self._compact_present is None:
            return dict(self.values)
        frame_ids = tuple(self.frame_ids)
        return {
            (frame_ids[lower], frame_ids[upper]) if frame_ids[lower] <= frame_ids[upper]
            else (frame_ids[upper], frame_ids[lower]): self._compact_values[upper * (upper + 1) // 2 + lower]
            for upper in range(len(frame_ids))
            for lower in range(upper + 1)
            if self._compact_present[upper * (upper + 1) // 2 + lower]
        }


def fill_fixed_k_from_cosine_suppressed(
    *,
    selected: Sequence[DiversityCandidate],
    suppressed: Sequence[DiversityCandidate],
    top_k: int,
    upstream_rank_by_id: Mapping[str, int],
    cosine_cache: ExactCosineCache | None = None,
) -> FixedKFillResult:
    """Fill only cosine-suppressed candidates by greedy max-min diversity.

    The caller is responsible for passing candidates rejected solely by strict
    cosine deduplication; temporal and other hard rejections never enter this
    helper.  Existing selected members remain first, then rescues are returned
    in their deterministic greedy order.
    """

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise InvalidDiversityCandidateError("top_k must be a positive integer")
    validated = validate_diversity_candidates((*selected, *suppressed))
    by_id = {candidate.frame_id: candidate for candidate in validated}
    selected_ids = [candidate.frame_id for candidate in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise InvalidDiversityCandidateError("selected candidates must not contain duplicate frame ids")
    suppressed_ids = [candidate.frame_id for candidate in suppressed]
    if set(selected_ids).intersection(suppressed_ids):
        raise InvalidDiversityCandidateError("selected and suppressed candidates must be disjoint")
    if any(
        frame_id not in upstream_rank_by_id
        or isinstance(upstream_rank_by_id[frame_id], bool)
        or not isinstance(upstream_rank_by_id[frame_id], int)
        or upstream_rank_by_id[frame_id] < 1
        for frame_id in suppressed_ids
    ):
        raise InvalidDiversityCandidateError("suppressed candidates require positive upstream ranks")

    remaining = set(suppressed_ids)
    ordered_remaining_ids = tuple(sorted(remaining, key=lambda frame_id: (upstream_rank_by_id[frame_id], frame_id)))
    rescued: list[KCenterItem] = []
    nearest: dict[str, tuple[str, float]] = {}
    if selected_ids:
        nearest = {
            frame_id: _nearest_center(by_id[frame_id], selected_ids, by_id, cosine_cache)
            for frame_id in remaining
        }
    while len(selected_ids) < top_k and remaining:
        if not selected_ids:
            frame_id = next(frame_id for frame_id in ordered_remaining_ids if frame_id in remaining)
            choice = KCenterItem(frame_id=frame_id, diversity_score=0.0, nearest_center_id=None)
        else:
            choice = min(
                (
                    KCenterItem(frame_id, (1.0 - nearest[frame_id][1]) / 2.0, nearest[frame_id][0])
                    for frame_id in ordered_remaining_ids if frame_id in remaining
                ),
                key=lambda item: (-item.diversity_score, upstream_rank_by_id[item.frame_id], item.frame_id),
            )
        rescued.append(choice)
        selected_ids.append(choice.frame_id)
        remaining.remove(choice.frame_id)
        for frame_id in remaining:
            similarity = _similarity(by_id[frame_id], by_id[choice.frame_id], cosine_cache)
            previous = nearest.get(frame_id)
            if previous is None or similarity > previous[1] or (similarity == previous[1] and choice.frame_id < previous[0]):
                nearest[frame_id] = (choice.frame_id, similarity)
    return FixedKFillResult(rescued=tuple(rescued))


def validate_diversity_candidates(
    candidates: Sequence[DiversityCandidate],
) -> tuple[DiversityCandidate, ...]:
    """Validate the full batch before any k-center state is constructed."""

    validated: list[DiversityCandidate] = []
    seen_ids: set[str] = set()
    dimension: int | None = None
    for candidate in candidates:
        if not isinstance(candidate, DiversityCandidate):
            raise InvalidDiversityCandidateError("diversity candidates must use DiversityCandidate")
        if not isinstance(candidate.frame_id, str) or not candidate.frame_id.strip():
            raise InvalidDiversityCandidateError("frame_id must be a non-empty string")
        if candidate.frame_id in seen_ids:
            raise InvalidDiversityCandidateError(f"duplicate frame_id '{candidate.frame_id}'")
        seen_ids.add(candidate.frame_id)

        vector = _validate_vector(candidate.vector, candidate.frame_id)
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise InvalidDiversityCandidateError("all diversity embeddings must have the same dimension")
        validated.append(DiversityCandidate(frame_id=candidate.frame_id, vector=vector))
    return tuple(validated)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return finite cosine similarity for two validated normalized vectors."""

    if len(left) != len(right) or not left:
        raise InvalidDiversityCandidateError("cosine vectors must be non-empty and have matching dimensions")
    similarity = math.fsum(map(operator.mul, left, right))
    if not math.isfinite(similarity):
        raise InvalidDiversityCandidateError("cosine similarity must be finite")
    if similarity < -1.0 - NORMALIZED_NORM_TOLERANCE or similarity > 1.0 + NORMALIZED_NORM_TOLERANCE:
        raise InvalidDiversityCandidateError("cosine similarity is outside the normalized vector range")
    return min(1.0, max(-1.0, similarity))


def deterministic_k_center(
    candidates: Sequence[DiversityCandidate],
    *,
    initial_frame_id: str | None = None,
    cosine_cache: ExactCosineCache | None = None,
    progress_callback: SelectionProgressCallback | None = None,
) -> tuple[KCenterItem, ...]:
    """Traverse candidates with max-min cosine distance and stable ties."""

    validated = validate_diversity_candidates(candidates)
    if not validated:
        if initial_frame_id is not None:
            raise InvalidDiversityCandidateError(
                "initial_frame_id cannot be provided for an empty candidate pool"
            )
        return ()

    by_id = {candidate.frame_id: candidate for candidate in validated}
    remaining = set(by_id)
    if initial_frame_id is None:
        first_id = min(remaining)
    else:
        if not isinstance(initial_frame_id, str) or not initial_frame_id.strip():
            raise InvalidDiversityCandidateError("initial_frame_id must be a non-empty string")
        if initial_frame_id not in by_id:
            raise InvalidDiversityCandidateError(
                f"initial_frame_id '{initial_frame_id}' is not present in candidates"
            )
        first_id = initial_frame_id
    order = [KCenterItem(frame_id=first_id, diversity_score=0.0, nearest_center_id=None)]
    if progress_callback is not None:
        progress_callback(SelectionProgressEvent(
            phase="selection_diversity", completed_units=1, total_units=len(validated), current_frame_id=first_id,
        ))
    center_ids = [first_id]
    remaining.remove(first_id)
    ordered_frame_ids = tuple(sorted(by_id))

    # Keep the same pairwise cosine implementation and tie rule, but retain
    # each candidate's nearest selected center instead of recomputing every
    # old candidate/center pair on every iteration.
    nearest: dict[str, tuple[str, float]] = {
        frame_id: (first_id, _similarity(by_id[frame_id], by_id[first_id], cosine_cache))
        for frame_id in remaining
    }

    while remaining:
        best_id: str | None = None
        best_score = -1.0
        best_nearest_id: str | None = None
        for frame_id in ordered_frame_ids:
            if frame_id not in remaining:
                continue
            nearest_id, max_similarity = nearest[frame_id]
            diversity_score = (1.0 - max_similarity) / 2.0
            if diversity_score > best_score:
                best_id = frame_id
                best_score = diversity_score
                best_nearest_id = nearest_id

        if best_id is None:
            raise DiversitySelectionError("unable to choose the next deterministic k-center candidate")
        order.append(
            KCenterItem(
                frame_id=best_id,
                diversity_score=best_score,
                nearest_center_id=best_nearest_id,
            )
        )
        if progress_callback is not None:
            progress_callback(SelectionProgressEvent(
                phase="selection_diversity", completed_units=len(order), total_units=len(validated), current_frame_id=best_id,
            ))
        center_ids.append(best_id)
        remaining.remove(best_id)
        for frame_id in remaining:
            previous_id, previous_similarity = nearest[frame_id]
            similarity = _similarity(by_id[frame_id], by_id[best_id], cosine_cache)
            if similarity > previous_similarity or (similarity == previous_similarity and best_id < previous_id):
                nearest[frame_id] = best_id, similarity
    return tuple(order)


def _nearest_center(
    candidate: DiversityCandidate,
    center_ids: Sequence[str],
    by_id: dict[str, DiversityCandidate],
    cosine_cache: ExactCosineCache | None = None,
) -> tuple[str, float]:
    similarities = tuple(
        (center_id, _similarity(candidate, by_id[center_id], cosine_cache))
        for center_id in center_ids
    )
    return min(similarities, key=lambda item: (-item[1], item[0]))


def _similarity(left: DiversityCandidate, right: DiversityCandidate, cache: ExactCosineCache | None) -> float:
    return cosine_similarity(left.vector, right.vector) if cache is None else cache.similarity(left, right)


def _validate_vector(vector: Sequence[float], frame_id: str) -> tuple[float, ...]:
    if isinstance(vector, str | bytes) or not vector:
        raise InvalidDiversityCandidateError(f"embedding for frame '{frame_id}' must not be empty")
    values: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidDiversityCandidateError(f"embedding for frame '{frame_id}' must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise InvalidDiversityCandidateError(f"embedding for frame '{frame_id}' must be finite")
        values.append(number)
    norm = math.sqrt(math.fsum(value * value for value in values))
    if not math.isclose(norm, 1.0, rel_tol=NORMALIZED_NORM_TOLERANCE, abs_tol=NORMALIZED_NORM_TOLERANCE):
        raise InvalidDiversityCandidateError(
            f"embedding for frame '{frame_id}' must be L2-normalized"
        )
    return tuple(values)
