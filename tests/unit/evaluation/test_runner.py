from __future__ import annotations

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import FrameRecord, ScoreComponent, UncertaintyResult
from fleet_miner.evaluation.runner import EvaluationComparisonError, EvaluationContext, StrategyComparisonRunner
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.selection.hybrid import SelectionCandidate


def _candidate(frame_id: str, uncertainty: float, novelty: float, rarity: float, index: int) -> SelectionCandidate:
    return SelectionCandidate(
        frame=FrameRecord(
            dataset_id="dataset-a",
            frame_id=frame_id,
            native_id=frame_id,
            image_uri=f"memory://{frame_id}",
            scene=frame_id,
            timestamp=index,
        ),
        embedding=EmbeddingResult(
            dataset_id="dataset-a",
            frame_id=frame_id,
            vector=tuple(1.0 if i == index else 0.0 for i in range(4)),
            metadata=EncoderMetadata(
                encoder_name="fixture",
                encoder_version="1",
                config_hash="fixture-hash",
            ),
        ),
        uncertainty=UncertaintyResult(
            task_type=PerceptionTask.DETECTION,
            method="fixture",
            status=UncertaintyStatus.OK,
            frame_score_raw=uncertainty,
            frame_score_normalized=uncertainty,
        ),
        novelty=ScoreComponent(raw=novelty, normalized=novelty, method="fixture"),
        rarity=ScoreComponent(raw=rarity, normalized=rarity, method="fixture"),
    )


def _context() -> EvaluationContext:
    return EvaluationContext(
        candidates=tuple(
            _candidate(frame_id, u, n, r, index)
            for index, (frame_id, u, n, r) in enumerate(
                (
                    ("frame-a", 0.9, 0.2, 0.1),
                    ("frame-b", 0.7, 0.8, 0.3),
                    ("frame-c", 0.4, 0.4, 0.9),
                    ("frame-d", 0.1, 0.1, 0.2),
                )
            )
        ),
        selection_config=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=2,
            seed=11,
            config_version="fixture-selection/1",
            weights=SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0.0),
            constraints=SelectionConstraintsCommand(candidate_multiplier=2.0),
        ),
        constraints_id="fixture-constraints/1",
        seed=11,
        task="detection",
        dataset_id="dataset-a",
    )


def test_comparison_runs_all_five_strategies_through_common_refinement() -> None:
    result = StrategyComparisonRunner().compare(_context())

    assert tuple(row.strategy for row in result.results) == (
        "Random",
        "U-only",
        "N-only",
        "R-only",
        "Hybrid",
    )
    assert all(row.candidate_budget == 4 for row in result.results)
    assert all(row.candidate_multiplier == 2.0 for row in result.results)
    assert all(row.constraints_id == "fixture-constraints/1" for row in result.results)
    assert all(len(row.selected_frame_ids) == 2 for row in result.results)


def test_comparison_is_deterministic_for_same_context_and_seed() -> None:
    first = StrategyComparisonRunner().compare(_context())
    second = StrategyComparisonRunner().compare(_context())

    assert first == second


def test_split_overlap_is_rejected() -> None:
    context = _context()

    try:
        EvaluationContext(
            candidates=context.candidates,
            selection_config=context.selection_config,
            constraints_id=context.constraints_id,
            seed=context.seed,
            calibration_split_id="calibration/1",
            evaluation_split_id="evaluation/1",
            calibration_frame_ids=frozenset({"frame-a"}),
            evaluation_frame_ids=frozenset({"frame-a", "frame-b"}),
        )
    except EvaluationComparisonError as error:
        assert "overlap" in str(error)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("overlapping calibration/evaluation splits must be rejected")
