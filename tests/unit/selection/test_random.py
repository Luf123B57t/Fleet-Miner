from __future__ import annotations

import pytest

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
)
from fleet_miner.domain.enums import (
    PerceptionTask,
    SelectionReasonCode,
    SelectionStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.models import FrameRecord, ScoreComponent, UncertaintyResult
from fleet_miner.evaluation.baselines import rank_random
from fleet_miner.selection.hybrid import InvalidSelectionCandidateError, SelectionCandidate
from fleet_miner.selection.random import RandomSelectionConfigurationError, RandomSelectionEngine


def _candidate(frame_id: str, *, signal: float = 0.0) -> SelectionCandidate:
    return SelectionCandidate(
        frame=FrameRecord(dataset_id="random-fixture", frame_id=frame_id, native_id=frame_id, image_uri=f"memory://{frame_id}.jpg"),
        embedding=None,
        uncertainty=UncertaintyResult(
            task_type=PerceptionTask.DETECTION, method="diagnostic", status=UncertaintyStatus.OK,
            frame_score_raw=signal, frame_score_normalized=signal,
        ),
        novelty=ScoreComponent(raw=signal, normalized=signal, method="diagnostic"),
        rarity=ScoreComponent(raw=signal, normalized=signal, method="diagnostic"),
    )


def _config(*, top_k: int = 5, seed: int = 42, constraints: SelectionConstraintsCommand | None = None) -> SelectionConfigCommand:
    return SelectionConfigCommand(
        strategy=SelectionStrategy.RANDOM, top_k=top_k, seed=seed, config_version="random-v1",
        weights=SelectionWeightsCommand(uncertainty=.5, novelty=.3, rarity=.2, quality=0),
        constraints=constraints or SelectionConstraintsCommand(),
    )


def _pool(size: int = 20) -> list[SelectionCandidate]:
    return [_candidate(f"frame-{index:03d}", signal=index / max(1, size - 1)) for index in range(size)]


def _positions(batch):
    return {decision.frame_id: (decision.selection.preselection_rank, decision.selection.rank) for decision in batch.decisions}


def test_random_is_deterministic_input_order_independent_and_exact_k() -> None:
    engine = RandomSelectionEngine()
    pool = _pool()
    first = engine.select(pool, _config())
    reversed_input = engine.select(list(reversed(pool)), _config())

    assert first.selected_frame_ids == reversed_input.selected_frame_ids
    assert _positions(first) == _positions(reversed_input)
    assert len(first.selected_frame_ids) == 5
    assert len(set(first.selected_frame_ids)) == 5


def test_random_progress_uses_only_random_and_finalize_phases_without_changing_the_batch() -> None:
    events = []
    engine = RandomSelectionEngine()
    assert engine.select(_pool(8), _config(top_k=3)) == engine.select(
        _pool(8), _config(top_k=3), progress_callback=events.append,
    )
    assert list(dict.fromkeys(event.phase for event in events)) == ["selection_random_draw", "selection_finalize"]


def test_random_changes_order_with_seed_and_matches_evaluation_baseline() -> None:
    pool = _pool(30)
    engine = RandomSelectionEngine()
    first = engine.select(pool, _config(top_k=10, seed=11))
    second = engine.select(pool, _config(top_k=10, seed=97))
    expected = rank_random(
        [candidate.frame.frame_id for candidate in pool], seed=11,
        config_version="random-v1", constraints_id="production",
    )

    assert first.selected_frame_ids == expected.ranked_frame_ids[:10]
    assert first.selected_frame_ids != second.selected_frame_ids


def test_random_membership_ignores_signals_embeddings_and_hybrid_constraints() -> None:
    engine = RandomSelectionEngine()
    ids = [f"frame-{index:03d}" for index in range(20)]
    low = [_candidate(frame_id, signal=0.0) for frame_id in ids]
    high = [_candidate(frame_id, signal=1.0) for frame_id in reversed(ids)]
    strict = _config(top_k=6, constraints=SelectionConstraintsCommand(
        candidate_multiplier=99.0, cosine_duplicate_threshold=0.01,
        min_temporal_gap_seconds=999999.0, soft_quota=SoftQuotaConfigCommand(),
    ))

    assert engine.select(low, _config(top_k=6)).selected_frame_ids == engine.select(high, strict).selected_frame_ids


def test_random_records_only_random_reason_and_not_selected_for_undrawn_candidates() -> None:
    batch = RandomSelectionEngine().select(_pool(8), _config(top_k=3))
    selected = [decision for decision in batch.decisions if decision.selection.selected]
    undrawn = [decision for decision in batch.decisions if not decision.selection.selected]

    assert all(decision.selection.reason_codes == [SelectionReasonCode.RANDOM_BASELINE] for decision in selected)
    assert all(decision.selection.selection_route == "RANDOM_UNIFORM" for decision in selected)
    assert all(decision.selection.final_score is None and decision.diversity_score is None for decision in selected)
    assert all(decision.selection.status is SelectionStatus.NOT_SELECTED and decision.diagnostic_reason == "random_not_drawn" for decision in undrawn)


def test_random_rejects_oversized_or_duplicate_candidate_pools() -> None:
    engine = RandomSelectionEngine()
    with pytest.raises(RandomSelectionConfigurationError, match="exceeds candidate pool size"):
        engine.select(_pool(2), _config(top_k=3))
    with pytest.raises(InvalidSelectionCandidateError, match="duplicate frame_id"):
        engine.select([_candidate("duplicate"), _candidate("duplicate")], _config(top_k=1))
