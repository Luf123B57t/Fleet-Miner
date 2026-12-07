"""Hybrid Top-K selection contract.

Verifies the real ``HybridSelectionEngine`` against synthetic,
well-separated candidates — no model, no network, no SQLite:

* Exactly Top-K frames are selected, ranked by descending weighted score.
* A candidate with no embedding is rejected (``missing_embedding``), never
  silently included.
* A "no_detection" frame (dossier: U_frame = null) still competes on
  novelty/rarity alone when the uncertainty weight is zero, instead of being
  dropped from the candidate pool outright.
* Only ``SelectionStrategy.HYBRID`` is accepted — matches the "no Random
  fallback inside Hybrid" contract.
"""

from __future__ import annotations

import pytest

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import FrameRecord, ScoreComponent, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.selection.hybrid import (
    HybridConfigurationError,
    HybridSelectionEngine,
    SelectionCandidate,
)

DATASET_ID = "dataset_fixture"


def _frame(frame_id: str) -> FrameRecord:
    return FrameRecord(
        dataset_id=DATASET_ID,
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"memory://{frame_id}.jpg",
    )


def _embedding(frame_id: str, *, dimension: int, hot_index: int) -> EmbeddingResult:
    # One-hot vectors keep every pair's cosine similarity at 0.0 — well below
    # the default 0.98 duplicate threshold — so the dedup guard never
    # interferes with the ranking behavior under test.
    vector = tuple(1.0 if i == hot_index else 0.0 for i in range(dimension))
    return EmbeddingResult(
        dataset_id=DATASET_ID,
        frame_id=frame_id,
        vector=vector,
        metadata=EncoderMetadata(encoder_name="fake-encoder", encoder_version="1.0", config_hash="hash-1"),
    )


def _uncertainty(normalized: float) -> UncertaintyResult:
    return UncertaintyResult(
        task_type=PerceptionTask.DETECTION,
        method="fake-method",
        status=UncertaintyStatus.OK,
        frame_score_raw=normalized,
        frame_score_normalized=normalized,
    )


def _config(*, top_k: int, weights: SelectionWeightsCommand | None = None) -> SelectionConfigCommand:
    return SelectionConfigCommand(
        strategy=SelectionStrategy.HYBRID,
        top_k=top_k,
        seed=11,
        config_version="selection-contract/1.0",
        weights=weights or SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
        constraints=SelectionConstraintsCommand(),
    )


def test_selects_exactly_top_k_frames_ranked_by_descending_score() -> None:
    scores = {"frame-a": 0.9, "frame-b": 0.7, "frame-c": 0.5, "frame-d": 0.3, "frame-e": 0.1}
    candidates = [
        SelectionCandidate(
            frame=_frame(frame_id),
            embedding=_embedding(frame_id, dimension=len(scores), hot_index=i),
            uncertainty=_uncertainty(score),
        )
        for i, (frame_id, score) in enumerate(scores.items())
    ]

    batch = HybridSelectionEngine().select(candidates, _config(top_k=3))

    assert batch.selected_frame_ids == ("frame-a", "frame-b", "frame-c")
    ranks = {
        decision.frame_id: decision.selection.rank
        for decision in batch.decisions
        if decision.selection.selected
    }
    assert ranks == {"frame-a": 1, "frame-b": 2, "frame-c": 3}


def test_candidate_without_embedding_is_rejected_not_silently_dropped() -> None:
    candidates = [
        SelectionCandidate(frame=_frame("frame-a"), embedding=_embedding("frame-a", dimension=2, hot_index=0), uncertainty=_uncertainty(0.9)),
        SelectionCandidate(frame=_frame("frame-b"), embedding=None, uncertainty=_uncertainty(0.8)),
    ]

    batch = HybridSelectionEngine().select(candidates, _config(top_k=2))

    decisions_by_id = {d.frame_id: d for d in batch.decisions}
    assert decisions_by_id["frame-b"].selection.selected is False
    assert decisions_by_id["frame-b"].selection.rejection_reason == "missing_embedding"
    assert decisions_by_id["frame-b"].considered is False
    # The candidate is still present in the decision set (auditable), not
    # silently omitted from the batch entirely.
    assert "frame-b" in decisions_by_id


def test_no_detection_frame_still_competes_on_novelty_when_uncertainty_weight_is_zero() -> None:
    # Dossier rule: a frame with no detections gets U_frame = null but must
    # still be eligible via Novelty/Rarity, not dropped from the pool.
    weights = SelectionWeightsCommand(uncertainty=0.0, novelty=1.0, rarity=0.0, quality=0.0)
    no_detection_uncertainty = UncertaintyResult(
        task_type=PerceptionTask.DETECTION,
        method="fake-method",
        status=UncertaintyStatus.NO_DETECTION,
    )
    candidates = [
        SelectionCandidate(
            frame=_frame("frame-empty-road"),
            embedding=_embedding("frame-empty-road", dimension=2, hot_index=0),
            uncertainty=no_detection_uncertainty,
            novelty=ScoreComponent(raw=0.95, normalized=0.95, method="fake-novelty"),
        ),
        SelectionCandidate(
            frame=_frame("frame-common-scene"),
            embedding=_embedding("frame-common-scene", dimension=2, hot_index=1),
            uncertainty=_uncertainty(0.9),
            novelty=ScoreComponent(raw=0.10, normalized=0.10, method="fake-novelty"),
        ),
    ]

    batch = HybridSelectionEngine().select(candidates, _config(top_k=1, weights=weights))

    assert batch.selected_frame_ids == ("frame-empty-road",)


def test_engine_rejects_non_hybrid_strategy() -> None:
    candidates = [
        SelectionCandidate(
            frame=_frame("frame-a"),
            embedding=_embedding("frame-a", dimension=1, hot_index=0),
            uncertainty=_uncertainty(0.9),
        )
    ]
    config = SelectionConfigCommand(
        strategy=SelectionStrategy.RANDOM,
        top_k=1,
        seed=11,
        config_version="selection-contract/1.0",
        weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
        constraints=SelectionConstraintsCommand(),
    )

    with pytest.raises(HybridConfigurationError):
        HybridSelectionEngine().select(candidates, config)


def test_empty_candidate_pool_returns_empty_batch_with_warning() -> None:
    batch = HybridSelectionEngine().select([], _config(top_k=5))

    assert batch.selected_frame_ids == ()
    assert "empty_candidate_pool" in batch.warnings
