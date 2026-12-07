import math
import operator
import random

import pytest

from fleet_miner.selection.diversity import (
    DiversityCandidate,
    ExactCosineCache,
    InvalidDiversityCandidateError,
    KCenterItem,
    _nearest_center,
    deterministic_k_center,
    fill_fixed_k_from_cosine_suppressed,
    validate_diversity_candidates,
)


def test_operator_mul_dot_is_bit_identical_to_retained_generator_for_exact_cosine() -> None:
    """The faster iterator must preserve the exact canonical dot value."""

    randomizer = random.Random(20260830)
    vectors = [
        tuple(randomizer.uniform(-1.0, 1.0) for _ in range(512)),
        tuple(1.0 if index == 0 else 0.0 for index in range(512)),
        tuple(-1.0 if index % 2 else 1.0 for index in range(512)),
        tuple(1e-150 if index % 2 else -1e-150 for index in range(512)),
    ]
    for left in vectors:
        for right in vectors:
            retained = math.fsum(a * b for a, b in zip(left, right, strict=True))
            optimized = math.fsum(map(operator.mul, left, right))
            assert optimized.hex() == retained.hex()


def test_exact_cosine_cache_reuses_canonical_value_and_reports_diagnostics() -> None:
    left = _candidate("left", (1.0, 0.0))
    right = _candidate("right", (0.0, 1.0))
    cache = ExactCosineCache(values={})

    assert cache.similarity(left, right) == cache.similarity(right, left) == 0.0
    assert cache.requests == 2
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.estimated_memory_bytes == 24


def test_compact_exact_cosine_cache_preserves_symmetric_and_self_pair_semantics() -> None:
    left = _candidate("left", (1.0, 0.0))
    right = _candidate("right", (0.0, 1.0))
    cache = ExactCosineCache(values={}, frame_ids=("right", "left"))

    assert cache.similarity(left, right) == cache.similarity(right, left) == 0.0
    assert cache.similarity(left, left) == 1.0
    assert cache.requests == 3
    assert cache.hits == 1
    assert cache.misses == 2
    assert cache.snapshot_values() == {("left", "right"): 0.0, ("left", "left"): 1.0}


def _candidate(frame_id: str, vector: tuple[float, ...]) -> DiversityCandidate:
    return DiversityCandidate(frame_id=frame_id, vector=vector)


def _reference_k_center(candidates: tuple[DiversityCandidate, ...]) -> tuple[KCenterItem, ...]:
    """Pre-optimization k-center traversal retained only as a parity oracle."""

    validated = validate_diversity_candidates(candidates)
    by_id = {candidate.frame_id: candidate for candidate in validated}
    remaining = set(by_id)
    first_id = min(remaining)
    order = [KCenterItem(first_id, 0.0, None)]
    center_ids = [first_id]
    remaining.remove(first_id)
    while remaining:
        choices = []
        for frame_id in sorted(remaining):
            nearest_id, similarity = _nearest_center(by_id[frame_id], center_ids, by_id)
            choices.append(KCenterItem(frame_id, (1.0 - similarity) / 2.0, nearest_id))
        choice = min(choices, key=lambda item: (-item.diversity_score, item.frame_id))
        order.append(choice)
        center_ids.append(choice.frame_id)
        remaining.remove(choice.frame_id)
    return tuple(order)


def _reference_fixed_k_fill(
    selected: tuple[DiversityCandidate, ...],
    suppressed: tuple[DiversityCandidate, ...],
    top_k: int,
    ranks: dict[str, int],
) -> tuple[KCenterItem, ...]:
    by_id = {candidate.frame_id: candidate for candidate in (*selected, *suppressed)}
    selected_ids = [candidate.frame_id for candidate in selected]
    remaining = {candidate.frame_id for candidate in suppressed}
    result = []
    while len(selected_ids) < top_k and remaining:
        if not selected_ids:
            choice = KCenterItem(min(remaining, key=lambda frame_id: (ranks[frame_id], frame_id)), 0.0, None)
        else:
            choices = [
                KCenterItem(frame_id, (1.0 - similarity) / 2.0, nearest_id)
                for frame_id in remaining
                for nearest_id, similarity in (_nearest_center(by_id[frame_id], selected_ids, by_id),)
            ]
            choice = min(choices, key=lambda item: (-item.diversity_score, ranks[item.frame_id], item.frame_id))
        result.append(choice)
        selected_ids.append(choice.frame_id)
        remaining.remove(choice.frame_id)
    return tuple(result)


def test_k_center_traverses_the_whole_pool_with_hand_checked_cosine_geometry() -> None:
    candidates = (
        _candidate("c", (0.0, 1.0)),
        _candidate("a", (1.0, 0.0)),
        _candidate("b", (-1.0, 0.0)),
    )

    order = deterministic_k_center(candidates)

    assert tuple(item.frame_id for item in order) == ("a", "b", "c")
    assert order[0].diversity_score == 0
    assert order[0].nearest_center_id is None
    assert order[1].diversity_score == pytest.approx(1.0)
    assert order[1].nearest_center_id == "a"
    assert order[2].diversity_score == pytest.approx(0.5)
    assert order[2].nearest_center_id == "a"


def test_k_center_is_independent_of_input_order_and_breaks_ties_by_frame_id() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0)),
        _candidate("c", (0.0, -1.0)),
        _candidate("b", (0.0, 1.0)),
    )

    forward = deterministic_k_center(candidates)
    reverse = deterministic_k_center(tuple(reversed(candidates)))

    assert forward == reverse
    assert tuple(item.frame_id for item in forward) == ("a", "b", "c")


def test_k_center_progress_is_observer_only_and_monotonic() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0)),
        _candidate("b", (0.0, 1.0)),
        _candidate("c", (-1.0, 0.0)),
    )
    events = []
    assert deterministic_k_center(candidates) == deterministic_k_center(candidates, progress_callback=events.append)
    assert [event.completed_units for event in events] == [1, 2, 3]
    assert all(event.phase == "selection_diversity" and event.total_units == 3 for event in events)


def test_incremental_k_center_matches_pre_optimization_reference_across_random_inputs() -> None:
    for seed in range(5):
        generator = random.Random(seed)
        candidates = []
        for index in range(20):
            vector = tuple(generator.uniform(-1.0, 1.0) for _ in range(8))
            norm = math.sqrt(sum(value * value for value in vector))
            candidates.append(_candidate(f"frame-{index:02d}", tuple(value / norm for value in vector)))
        assert deterministic_k_center(tuple(reversed(candidates))) == _reference_k_center(tuple(candidates))


def test_explicit_initial_center_is_used_before_farthest_first_traversal() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0)),
        _candidate("b", (-1.0, 0.0)),
        _candidate("c", (0.0, 1.0)),
    )

    forward = deterministic_k_center(candidates, initial_frame_id="c")
    reverse = deterministic_k_center(tuple(reversed(candidates)), initial_frame_id="c")

    assert forward == reverse
    assert tuple(item.frame_id for item in forward) == ("c", "a", "b")
    assert forward[0].diversity_score == 0.0


def test_empty_pool_returns_empty_order() -> None:
    assert deterministic_k_center(()) == ()


@pytest.mark.parametrize("initial_frame_id", ["", "missing"])
def test_k_center_rejects_invalid_initial_center(initial_frame_id: str) -> None:
    with pytest.raises(InvalidDiversityCandidateError, match="initial_frame_id"):
        deterministic_k_center(
            (_candidate("a", (1.0, 0.0)),),
            initial_frame_id=initial_frame_id,
        )


def test_k_center_rejects_initial_center_for_empty_pool() -> None:
    with pytest.raises(InvalidDiversityCandidateError, match="empty candidate pool"):
        deterministic_k_center((), initial_frame_id="a")


@pytest.mark.parametrize(
    "candidates",
    [
        (_candidate("", (1.0, 0.0)),),
        (_candidate("a", ()),),
        (_candidate("a", (math.nan, 0.0)),),
        (_candidate("a", (2.0, 0.0)),),
        (_candidate("a", (1.0, 0.0)), _candidate("a", (0.0, 1.0))),
        (_candidate("a", (1.0, 0.0)), _candidate("b", (1.0, 0.0, 0.0))),
    ],
)
def test_k_center_rejects_invalid_batch_before_selection(
    candidates: tuple[DiversityCandidate, ...],
) -> None:
    with pytest.raises(InvalidDiversityCandidateError):
        deterministic_k_center(candidates)


def test_fixed_k_fill_recomputes_max_min_diversity_after_each_rescue() -> None:
    result = fill_fixed_k_from_cosine_suppressed(
        selected=(_candidate("s", (1.0, 0.0)),),
        suppressed=(
            _candidate("a", (0.98, math.sqrt(0.0396))),
            _candidate("b", (0.0, 1.0)),
            _candidate("c", (0.1, math.sqrt(0.99))),
        ),
        top_k=3,
        upstream_rank_by_id={"a": 1, "b": 2, "c": 3},
    )

    # b is furthest from s.  Once b is added, c becomes nearly identical to b,
    # so the recomputed greedy choice is a rather than stale-distance c.
    assert tuple(item.frame_id for item in result.rescued) == ("b", "a")


def test_fixed_k_fill_uses_upstream_rank_then_frame_id_for_ties() -> None:
    selected = (_candidate("s", (1.0, 0.0)),)
    suppressed = (_candidate("b", (0.0, 1.0)), _candidate("a", (0.0, 1.0)))

    ranked = fill_fixed_k_from_cosine_suppressed(
        selected=selected,
        suppressed=suppressed,
        top_k=2,
        upstream_rank_by_id={"a": 2, "b": 3},
    )
    frame_tied = fill_fixed_k_from_cosine_suppressed(
        selected=selected,
        suppressed=suppressed,
        top_k=2,
        upstream_rank_by_id={"a": 2, "b": 2},
    )

    assert tuple(item.frame_id for item in ranked.rescued) == ("a",)
    assert tuple(item.frame_id for item in frame_tied.rescued) == ("a",)


def test_incremental_fixed_k_fill_matches_reference_for_randomized_and_tied_inputs() -> None:
    for seed in range(5):
        generator = random.Random(seed)
        vectors = []
        for index in range(12):
            raw = tuple(generator.uniform(-1.0, 1.0) for _ in range(6))
            norm = math.sqrt(sum(value * value for value in raw))
            vectors.append(_candidate(f"frame-{index:02d}", tuple(value / norm for value in raw)))
        selected, suppressed = tuple(vectors[:3]), tuple(vectors[3:])
        ranks = {candidate.frame_id: (index % 3) + 1 for index, candidate in enumerate(suppressed)}
        actual = fill_fixed_k_from_cosine_suppressed(
            selected=selected, suppressed=suppressed, top_k=8, upstream_rank_by_id=ranks,
        )
        assert actual.rescued == _reference_fixed_k_fill(selected, suppressed, 8, ranks)
