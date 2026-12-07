import math
from collections.abc import Sequence
from dataclasses import replace

import pytest

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.enums import (
    PerceptionTask,
    SelectionReasonCode,
    SelectionStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.models import ScoreComponent, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.selection.hybrid import (
    HybridConfigurationError,
    HybridSelectionEngine,
    InvalidSelectionCandidateError,
    MissingSelectionComponentError,
    SelectionCandidate,
    SoftQuotaPolicy,
    UnsupportedSelectionComponentError,
    validate_hybrid_selection_static_config,
)
from fleet_miner.selection.soft_quota import SoftQuotaOutcome, SoftQuotaTrace


def _frame(
    frame_id: str,
    *,
    scene: str | None = None,
    timestamp: int | None = None,
) -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-a",
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"{frame_id}.jpg",
        scene=scene,
        timestamp=timestamp,
    )


def _embedding(
    frame_id: str,
    vector: tuple[float, ...],
    *,
    encoder_name: str = "fake",
    encoder_version: str = "1",
    config_hash: str = "hash",
) -> EmbeddingResult:
    return EmbeddingResult(
        dataset_id="dataset-a",
        frame_id=frame_id,
        vector=vector,
        metadata=EncoderMetadata(
            encoder_name=encoder_name,
            encoder_version=encoder_version,
            config_hash=config_hash,
            expected_dimension=len(vector),
        ),
    )


def _uncertainty(
    normalized: float | None = None,
    *,
    status: UncertaintyStatus = UncertaintyStatus.OK,
) -> UncertaintyResult:
    return UncertaintyResult(
        task_type=PerceptionTask.DETECTION,
        method="test-model-risk",
        status=status,
        frame_score_raw=normalized if status is UncertaintyStatus.OK else None,
        frame_score_normalized=normalized if status is UncertaintyStatus.OK else None,
        method_config_version="risk-v2",
        model_id="model-a",
        model_version="1",
        config_hash="risk-hash",
    )


def _score(value: float, method: str) -> ScoreComponent:
    return ScoreComponent(raw=value, normalized=value, method=method)


def _candidate(
    frame_id: str,
    vector: tuple[float, ...] | None,
    *,
    uncertainty: UncertaintyResult | object | None = None,
    novelty: ScoreComponent | None = None,
    rarity: ScoreComponent | None = None,
    scene: str | None = None,
    timestamp: int | None = None,
    encoder_name: str = "fake",
    encoder_version: str = "1",
    config_hash: str = "hash",
) -> SelectionCandidate:
    return SelectionCandidate(
        frame=_frame(frame_id, scene=scene, timestamp=timestamp),
        embedding=(
            None
            if vector is None
            else _embedding(
                frame_id,
                vector,
                encoder_name=encoder_name,
                encoder_version=encoder_version,
                config_hash=config_hash,
            )
        ),
        uncertainty=uncertainty,  # type: ignore[arg-type]
        novelty=novelty,
        rarity=rarity,
    )


def _config(
    *,
    top_k: int = 1,
    weights: SelectionWeightsCommand | None = None,
    constraints: SelectionConstraintsCommand | None = None,
    seed: int = 23,
) -> SelectionConfigCommand:
    return SelectionConfigCommand(
        strategy=SelectionStrategy.HYBRID,
        top_k=top_k,
        seed=seed,
        config_version="selection-v2",
        weights=weights
        or SelectionWeightsCommand(
            uncertainty=1.0,
            novelty=0.0,
            rarity=0.0,
            quality=0.0,
        ),
        constraints=constraints or SelectionConstraintsCommand(),
    )


def _decision(batch, frame_id: str):
    return next(item for item in batch.decisions if item.frame_id == frame_id)


def test_hybrid_progress_reports_real_phase_order_without_changing_the_batch() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(.9)),
        _candidate("b", (0.0, 1.0), uncertainty=_uncertainty(.8)),
        _candidate("c", (-1.0, 0.0), uncertainty=_uncertainty(.7)),
        _candidate("d", (0.0, -1.0), uncertainty=_uncertainty(.6)),
    )
    events = []
    engine = HybridSelectionEngine()
    assert engine.select(candidates, _config(top_k=2)) == engine.select(
        candidates, _config(top_k=2), progress_callback=events.append,
    )
    phases = list(dict.fromkeys(event.phase for event in events))
    assert phases == [
        "selection_ranking", "selection_constraints", "selection_diversity",
        "selection_soft_quota", "selection_finalize",
    ]
    constraints = [event for event in events if event.phase == "selection_constraints"]
    assert [event.completed_units for event in constraints] == sorted(event.completed_units for event in constraints)
    assert [event.accepted_count for event in constraints] == sorted(event.accepted_count for event in constraints)
    assert all(event.target_count == 2 for event in constraints)
    diversity = [event for event in events if event.phase == "selection_diversity"]
    assert [event.completed_units for event in diversity] == sorted(event.completed_units for event in diversity)
    finalize = [event for event in events if event.phase == "selection_finalize"]
    assert finalize[-1].completed_units == finalize[-1].total_units == len(candidates)


class _RecordingQuotaPolicy:
    def __init__(self, result: Sequence[str] | None = None) -> None:
        self.result = result
        self.calls: list[tuple[tuple[str, ...], SoftQuotaConfigCommand, SoftQuotaContextCommand, int]] = []

    def prioritize(
        self,
        candidates: Sequence[SelectionCandidate],
        config: SoftQuotaConfigCommand,
        context: SoftQuotaContextCommand,
        target_k: int,
    ) -> SoftQuotaOutcome:
        ids = tuple(candidate.frame.frame_id for candidate in candidates)
        self.calls.append((ids, config, context, target_k))
        return SoftQuotaOutcome(
            ordered_frame_ids=tuple(self.result if self.result is not None else ids),
            trace=SoftQuotaTrace(
                policy=config.policy,
                config_version=config.config_version,
                class_budget=0,
                cluster_budget=0,
                class_targets={},
                class_satisfied={},
                class_unmet={},
                cluster_targets={},
                cluster_satisfied={},
                cluster_unmet={},
                selected_by_class_quota=(),
                selected_by_cluster_quota=(),
                unused_class_budget=0,
                unused_cluster_budget=0,
            ),
        )


def _quota_context() -> SoftQuotaContextCommand:
    return SoftQuotaContextCommand(perception_task=PerceptionTask.DETECTION)


def test_soft_quota_fake_satisfies_runtime_protocol() -> None:
    assert isinstance(_RecordingQuotaPolicy(), SoftQuotaPolicy)


def test_hybrid_uses_canonical_u_n_r_without_renormalizing() -> None:
    weights = SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0.0)
    candidate = _candidate(
        "a",
        (1.0, 0.0),
        uncertainty=_uncertainty(0.8),
        novelty=_score(0.4, "known-memory-nearest"),
        rarity=_score(0.2, "current-pool-knn"),
    )

    decision = _decision(
        HybridSelectionEngine().select((candidate,), _config(weights=weights)),
        "a",
    )

    assert decision.selection.final_score == pytest.approx(0.56)
    assert decision.components.uncertainty_contribution == pytest.approx(0.4)
    assert decision.components.novelty_contribution == pytest.approx(0.12)
    assert decision.components.rarity_contribution == pytest.approx(0.04)
    assert decision.components.quality is None


@pytest.mark.parametrize(
    "status",
    [
        UncertaintyStatus.UNSUPPORTED,
        UncertaintyStatus.UNCALIBRATED,
        UncertaintyStatus.NO_PREDICTION,
        UncertaintyStatus.ERROR,
    ],
)
def test_positive_uncertainty_weight_rejects_every_non_ok_status(
    status: UncertaintyStatus,
) -> None:
    candidate = _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(status=status))

    with pytest.raises(MissingSelectionComponentError, match=f"status={status.value}"):
        HybridSelectionEngine().select((candidate,), _config())


def test_no_detection_with_positive_uncertainty_weight_keeps_candidate_without_u_contribution() -> None:
    candidate = _candidate(
        "a", (1.0, 0.0), uncertainty=_uncertainty(status=UncertaintyStatus.NO_DETECTION),
        novelty=_score(0.9, "n"), rarity=_score(0.8, "r"),
    )
    decision = _decision(
        HybridSelectionEngine().select(
            (candidate,),
            _config(weights=SelectionWeightsCommand(0.5, 0.3, 0.2, 0.0)),
        ),
        "a",
    )
    assert decision.components.uncertainty is None
    assert decision.base_priority_score == pytest.approx(0.3 * 0.9 + 0.2 * 0.8)


@pytest.mark.parametrize(
    ("weights", "candidate", "component"),
    [
        (
            SelectionWeightsCommand(1.0, 0.0, 0.0, 0.0),
            _candidate("a", (1.0, 0.0)),
            "uncertainty",
        ),
        (
            SelectionWeightsCommand(0.0, 1.0, 0.0, 0.0),
            _candidate("a", (1.0, 0.0)),
            "novelty",
        ),
        (
            SelectionWeightsCommand(0.0, 0.0, 1.0, 0.0),
            _candidate("a", (1.0, 0.0)),
            "rarity",
        ),
    ],
)
def test_positive_weight_missing_component_fails_fast(
    weights: SelectionWeightsCommand,
    candidate: SelectionCandidate,
    component: str,
) -> None:
    with pytest.raises(MissingSelectionComponentError, match=component):
        HybridSelectionEngine().select((candidate,), _config(weights=weights))


def test_zero_weight_components_remain_unavailable_without_fabricated_values() -> None:
    weights = SelectionWeightsCommand(0.0, 1.0, 0.0, 0.0)
    candidate = _candidate(
        "a",
        (1.0, 0.0),
        uncertainty=_uncertainty(status=UncertaintyStatus.NO_DETECTION),
        novelty=_score(0.7, "known-memory-nearest"),
    )

    decision = _decision(
        HybridSelectionEngine().select((candidate,), _config(weights=weights)),
        "a",
    )

    assert decision.components.uncertainty is None
    assert decision.components.uncertainty_contribution is None
    assert decision.components.rarity is None
    assert decision.selection.final_score == pytest.approx(0.7)


def test_stale_uncertainty_object_is_rejected() -> None:
    class _V1Result:
        normalized = 0.5

    candidate = _candidate("a", (1.0, 0.0), uncertainty=_V1Result())

    with pytest.raises(InvalidSelectionCandidateError, match="canonical UncertaintyResult"):
        HybridSelectionEngine().select((candidate,), _config())


def test_diversity_is_not_aliased_to_missing_novelty() -> None:
    weights = SelectionWeightsCommand(0.0, 1.0, 0.0, 0.0)
    candidates = (
        _candidate("a", (1.0, 0.0)),
        _candidate("b", (-1.0, 0.0)),
    )

    with pytest.raises(MissingSelectionComponentError, match="novelty"):
        HybridSelectionEngine().select(candidates, _config(weights=weights))


def test_base_score_order_and_frame_id_tie_define_top_nk() -> None:
    constraints = SelectionConstraintsCommand(candidate_multiplier=1.0, deterministic_fallback=False)
    candidates = (
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.1)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
    )

    batch = HybridSelectionEngine().select(
        candidates,
        _config(top_k=1, constraints=constraints),
    )

    assert batch.selected_frame_ids == ("a",)
    assert _decision(batch, "b").diagnostic_reason == "outside_candidate_budget"
    assert _decision(batch, "c").diagnostic_reason == "outside_candidate_budget"


def test_top_nk_size_uses_ceil_on_base_score_order() -> None:
    constraints = SelectionConstraintsCommand(candidate_multiplier=1.1, deterministic_fallback=False)
    candidates = tuple(
        _candidate(frame_id, vector, uncertainty=_uncertainty(score))
        for frame_id, vector, score in (
            ("a", (1.0, 0.0), 0.9),
            ("b", (-1.0, 0.0), 0.8),
            ("c", (0.0, 1.0), 0.7),
            ("d", (0.0, -1.0), 0.6),
        )
    )

    batch = HybridSelectionEngine().select(
        candidates,
        _config(top_k=2, constraints=constraints),
    )

    assert _decision(batch, "c").considered is True
    assert _decision(batch, "d").diagnostic_reason == "outside_candidate_budget"


def test_temporal_runs_before_dedup() -> None:
    constraints = SelectionConstraintsCommand(min_temporal_gap_seconds=1.0)
    candidates = (
        _candidate(
            "a",
            (1.0, 0.0),
            uncertainty=_uncertainty(0.9),
            scene="same",
            timestamp=0,
        ),
        _candidate(
            "b",
            (1.0, 0.0),
            uncertainty=_uncertainty(0.8),
            scene="same",
            timestamp=500_000,
        ),
    )

    rejected = _decision(
        HybridSelectionEngine().select(candidates, _config(constraints=constraints)),
        "b",
    )

    assert rejected.selection.rejection_reason == "temporal_gap_below_threshold"
    assert rejected.selection.temporal_status == "SUPPRESSED"
    assert rejected.selection.duplicate_status is None


def test_missing_temporal_metadata_is_unavailable_but_remains_eligible() -> None:
    constraints = SelectionConstraintsCommand(min_temporal_gap_seconds=1.0)
    candidate = _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.8))

    decision = _decision(
        HybridSelectionEngine().select((candidate,), _config(constraints=constraints)),
        "a",
    )

    assert decision.selection.selected is True
    assert decision.selection.temporal_status == "UNAVAILABLE"
    assert decision.selection.reason_codes == [SelectionReasonCode.HYBRID_SCORE]


def test_temporal_reason_requires_enabled_applicable_guard_that_passed() -> None:
    constraints = SelectionConstraintsCommand(min_temporal_gap_seconds=1.0)
    candidate = _candidate(
        "a",
        (1.0, 0.0),
        uncertainty=_uncertainty(0.8),
        scene="scene-a",
        timestamp=0,
    )

    decision = _decision(
        HybridSelectionEngine().select((candidate,), _config(constraints=constraints)),
        "a",
    )

    assert decision.selection.reason_codes == [
        SelectionReasonCode.HYBRID_SCORE,
        SelectionReasonCode.TEMPORAL_REPRESENTATIVE,
    ]


def test_fallback_consumes_base_score_suffix_with_the_same_constraints() -> None:
    constraints = SelectionConstraintsCommand(
        candidate_multiplier=1.0,
        min_temporal_gap_seconds=1.0,
        deterministic_fallback=True,
    )
    candidates = (
        _candidate(
            "a",
            (1.0, 0.0),
            uncertainty=_uncertainty(0.9),
            scene="same",
            timestamp=0,
        ),
        _candidate(
            "b",
            (0.0, 1.0),
            uncertainty=_uncertainty(0.8),
            scene="same",
            timestamp=500_000,
        ),
        _candidate(
            "c",
            (-1.0, 0.0),
            uncertainty=_uncertainty(0.7),
            scene="other",
            timestamp=0,
        ),
    )

    batch = HybridSelectionEngine().select(
        candidates,
        _config(top_k=2, constraints=constraints),
    )

    assert batch.selected_frame_ids == ("a", "c")
    assert _decision(batch, "b").selection.status is SelectionStatus.REJECTED
    assert "candidate_pool_expanded" in batch.warnings


def test_disabled_fallback_does_not_consume_base_score_suffix() -> None:
    constraints = SelectionConstraintsCommand(
        candidate_multiplier=1.0,
        min_temporal_gap_seconds=1.0,
        deterministic_fallback=False,
    )
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9), scene="s", timestamp=0),
        _candidate(
            "b",
            (0.0, 1.0),
            uncertainty=_uncertainty(0.8),
            scene="s",
            timestamp=500_000,
        ),
        _candidate("c", (-1.0, 0.0), uncertainty=_uncertainty(0.7)),
    )

    batch = HybridSelectionEngine().select(
        candidates,
        _config(top_k=2, constraints=constraints),
    )

    assert batch.selected_frame_ids == ("a",)
    assert _decision(batch, "c").diagnostic_reason == "outside_candidate_budget"
    assert "candidate_pool_expanded" not in batch.warnings


def _cosine_duplicate_groups() -> tuple[SelectionCandidate, ...]:
    vectors = (
        ("a", (1.0, 0.0, 0.0, 0.0)),
        ("b", (0.0, 1.0, 0.0, 0.0)),
        ("c", (0.0, 0.0, 1.0, 0.0)),
        ("d", (0.0, 0.0, 0.0, 1.0)),
    )
    return tuple(
        _candidate(f"{prefix}{index}", vector, uncertainty=_uncertainty(0.99 - order * 0.01))
        for order, (prefix, vector) in enumerate(vectors)
        for index in range(3)
    )


def test_fixed_k_relaxes_only_cosine_suppressed_candidates_after_strict_pass() -> None:
    candidates = _cosine_duplicate_groups()
    batch = HybridSelectionEngine().select(
        candidates,
        _config(
            top_k=8,
            constraints=SelectionConstraintsCommand(
                candidate_multiplier=3.0,
                cosine_duplicate_threshold=0.98,
                deterministic_fallback=True,
            ),
        ),
    )

    assert len(batch.selected_frame_ids) == 8
    assert len(set(batch.selected_frame_ids)) == 8
    assert batch.refinement_trace is not None
    assert batch.refinement_trace.strict_dedup_unique_count == 4
    assert batch.refinement_trace.cosine_suppressed_count == 8
    assert batch.refinement_trace.strict_selected_count == 4
    assert batch.refinement_trace.relaxed_dedup_fill_count == 4
    assert batch.refinement_trace.final_selected_count == 8
    assert "fixed_k_relaxed_cosine_dedup" in batch.warnings
    original_u = {
        candidate.frame.frame_id: candidate.uncertainty.frame_score_normalized
        for candidate in candidates
        if candidate.uncertainty is not None
    }
    for frame_id in batch.selected_frame_ids[4:]:
        decision = _decision(batch, frame_id)
        assert decision.selection.fallback_reason == "FIXED_K_RELAXED_COSINE_DEDUP"
        assert decision.selection.duplicate_status == "SUPPRESSED"
        assert decision.selection.representative_frame_id is not None
        assert decision.selection.similarity_value == pytest.approx(1.0)
        assert decision.components.uncertainty == original_u[frame_id]


def test_fixed_k_does_not_run_when_strict_candidates_already_fill_k() -> None:
    candidates = tuple(
        _candidate(
            frame_id,
            tuple(1.0 if position == index else 0.0 for position in range(6)),
            uncertainty=_uncertainty(0.9 - index * 0.1),
        )
        for index, frame_id in enumerate(("a", "b", "c", "d", "e", "f"))
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=4))

    assert len(batch.selected_frame_ids) == 4
    assert batch.refinement_trace is not None
    assert batch.refinement_trace.strict_dedup_unique_count == 6
    assert batch.refinement_trace.relaxed_dedup_fill_count == 0
    assert "fixed_k_relaxed_cosine_dedup" not in batch.warnings


def test_candidate_expansion_precedes_cosine_relaxation() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (1.0, 0.0), uncertainty=_uncertainty(0.8)),
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.7)),
    )
    batch = HybridSelectionEngine().select(
        candidates,
        _config(
            top_k=2,
            constraints=SelectionConstraintsCommand(candidate_multiplier=1.0, deterministic_fallback=True),
        ),
    )

    assert batch.selected_frame_ids == ("a", "c")
    assert "candidate_pool_expanded" in batch.warnings
    assert "fixed_k_relaxed_cosine_dedup" not in batch.warnings


def test_fixed_k_never_rescues_temporal_or_missing_embedding_rejections() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9), scene="s", timestamp=0),
        _candidate("b", (1.0, 0.0), uncertainty=_uncertainty(0.8), scene="s", timestamp=500_000),
        _candidate("c", None, uncertainty=_uncertainty(0.7)),
    )
    batch = HybridSelectionEngine().select(
        candidates,
        _config(
            top_k=2,
            constraints=SelectionConstraintsCommand(min_temporal_gap_seconds=1.0, deterministic_fallback=True),
        ),
    )

    assert batch.selected_frame_ids == ("a",)
    assert _decision(batch, "b").selection.rejection_reason == "temporal_gap_below_threshold"
    assert _decision(batch, "c").selection.rejection_reason == "missing_embedding"
    assert batch.refinement_trace is not None
    assert batch.refinement_trace.relaxed_dedup_fill_count == 0
    assert batch.refinement_trace.remaining_shortfall == 1


def test_fixed_k_cosine_relaxation_is_reproducible() -> None:
    config = _config(
        top_k=8,
        constraints=SelectionConstraintsCommand(candidate_multiplier=3.0, deterministic_fallback=True),
    )

    first = HybridSelectionEngine().select(_cosine_duplicate_groups(), config)
    second = HybridSelectionEngine().select(_cosine_duplicate_groups(), config)

    assert first.selected_frame_ids == second.selected_frame_ids
    assert [item.selection.fallback_reason for item in first.decisions] == [item.selection.fallback_reason for item in second.decisions]


def test_highest_base_score_is_the_k_center_seed() -> None:
    candidates = (
        _candidate("z", (1.0, 0.0), uncertainty=_uncertainty(0.2)),
        _candidate("a", (0.0, 1.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.5)),
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=2))

    assert batch.selected_frame_ids[0] == "a"
    assert _decision(batch, "a").diversity_score == 0.0
    assert _decision(batch, "a").selection.final_score == pytest.approx(0.9)
    assert _decision(batch, "a").selection.preselection_rank == 1
    assert _decision(batch, "a").selection.preselection_pool_size == 3
    assert _decision(batch, "a").selection.diversity_score == 0.0


def test_selected_preselection_evidence_keeps_base_order_after_diversity_refinement() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (0.9950371902, 0.0995037190), uncertainty=_uncertainty(0.8)),
        _candidate("c", (-1.0, 0.0), uncertainty=_uncertainty(0.7)),
        _candidate("d", (0.0, 1.0), uncertainty=_uncertainty(0.6)),
        _candidate("e", (0.0, -1.0), uncertainty=_uncertainty(0.5)),
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=2))
    selected = {decision.frame_id: decision.selection for decision in batch.decisions if decision.selection.selected}

    assert set(selected) == {"a", "c"}
    assert {item.preselection_pool_size for item in selected.values()} == {5}
    assert selected["a"].preselection_rank == 1
    assert selected["c"].preselection_rank == 3
    assert selected["c"].rank == 2


def test_non_final_representative_can_suppress_a_later_duplicate() -> None:
    candidates = (
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.8)),
        _candidate("c", (1.0, 0.0), uncertainty=_uncertainty(0.7)),
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=1))

    assert batch.selected_frame_ids == ("b",)
    assert _decision(batch, "a").selection.status is SelectionStatus.NOT_SELECTED
    assert _decision(batch, "c").selection.representative_frame_id == "a"
    assert _decision(batch, "c").selection.rejection_reason == "cosine_duplicate"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("encoder_name", "different"),
        ("encoder_version", "2"),
        ("config_hash", "different-hash"),
    ],
)
def test_selection_rejects_mixed_embedding_semantic_identity(field: str, value: str) -> None:
    options = {field: value}
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (0.0, 1.0), uncertainty=_uncertainty(0.8), **options),
    )

    with pytest.raises(InvalidSelectionCandidateError, match="encoder name, version, and config hash"):
        HybridSelectionEngine().select(candidates, _config())


@pytest.mark.parametrize(
    "candidates",
    [
        (
            _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
            _candidate("b", (1.0, 0.0, 0.0), uncertainty=_uncertainty(0.8)),
        ),
        (_candidate("a", (2.0, 0.0), uncertainty=_uncertainty(0.9)),),
        (_candidate("a", (math.nan, 0.0), uncertainty=_uncertainty(0.9)),),
    ],
)
def test_selection_rejects_invalid_embedding_vectors(
    candidates: tuple[SelectionCandidate, ...],
) -> None:
    with pytest.raises(InvalidSelectionCandidateError):
        HybridSelectionEngine().select(candidates, _config())


def test_embedding_identity_mismatch_is_rejected() -> None:
    candidate = SelectionCandidate(
        frame=_frame("a"),
        embedding=_embedding("different", (1.0, 0.0)),
        uncertainty=_uncertainty(0.5),
    )

    with pytest.raises(InvalidSelectionCandidateError, match="identity"):
        HybridSelectionEngine().select((candidate,), _config())


def test_missing_embedding_is_explicitly_rejected() -> None:
    candidate = _candidate("a", None, uncertainty=_uncertainty(0.7))

    batch = HybridSelectionEngine().select((candidate,), _config())
    decision = _decision(batch, "a")

    assert decision.selection.status is SelectionStatus.REJECTED
    assert decision.selection.rejection_reason == "missing_embedding"
    assert decision.diversity_score is None
    assert "missing_embeddings_excluded" in batch.warnings


def test_empty_soft_quota_is_noop_and_does_not_call_policy() -> None:
    policy = _RecordingQuotaPolicy(result=("foreign",))
    candidate = _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.8))

    batch = HybridSelectionEngine(policy).select((candidate,), _config())

    assert batch.selected_frame_ids == ("a",)
    assert policy.calls == []


def test_soft_quota_configuration_requires_context() -> None:
    constraints = SelectionConstraintsCommand(soft_quota=SoftQuotaConfigCommand())

    with pytest.raises(HybridConfigurationError, match="soft_quota_context"):
        HybridSelectionEngine().select((), _config(constraints=constraints))


def test_static_soft_quota_validation_does_not_require_runtime_context() -> None:
    constraints = SelectionConstraintsCommand(soft_quota=SoftQuotaConfigCommand())

    validate_hybrid_selection_static_config(_config(constraints=constraints))


def test_soft_quota_policy_can_only_reorder_diversity_candidates() -> None:
    policy = _RecordingQuotaPolicy(result=("c", "b", "a"))
    quota_config = SoftQuotaConfigCommand()
    quota_context = _quota_context()
    constraints = SelectionConstraintsCommand(
        soft_quota=quota_config,
        soft_quota_context=quota_context,
    )
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.8)),
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.7)),
    )

    batch = HybridSelectionEngine(policy).select(
        candidates,
        _config(top_k=1, constraints=constraints),
    )

    assert batch.selected_frame_ids == ("c",)
    assert policy.calls == [(('a', 'b', 'c'), quota_config, quota_context, 1)]


@pytest.mark.parametrize(
    "result",
    [
        ("a", "b"),
        ("a", "a", "b"),
        ("a", "b", "foreign"),
    ],
)
def test_soft_quota_policy_rejects_non_permutation_output(result: tuple[str, ...]) -> None:
    policy = _RecordingQuotaPolicy(result=result)
    constraints = SelectionConstraintsCommand(
        soft_quota=SoftQuotaConfigCommand(),
        soft_quota_context=_quota_context(),
    )
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.8)),
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.7)),
    )

    with pytest.raises(HybridConfigurationError, match="permutation"):
        HybridSelectionEngine(policy).select(
            candidates,
            _config(top_k=1, constraints=constraints),
        )


def test_impossible_soft_quota_preserves_policy_remainder_without_failing() -> None:
    policy = _RecordingQuotaPolicy()
    constraints = SelectionConstraintsCommand(
        soft_quota=SoftQuotaConfigCommand(),
        soft_quota_context=_quota_context(),
    )
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.8)),
    )

    batch = HybridSelectionEngine(policy).select(
        candidates,
        _config(top_k=2, constraints=constraints),
    )

    assert batch.selected_frame_ids == ("a", "b")


def test_fixed_k_and_reason_codes_follow_post_constraint_diversity() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.8)),
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.7)),
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=2))

    assert batch.selected_frame_ids == ("a", "b")
    assert _decision(batch, "a").selection.reason_codes == [SelectionReasonCode.HYBRID_SCORE]
    assert _decision(batch, "b").selection.reason_codes == [
        SelectionReasonCode.HYBRID_SCORE,
        SelectionReasonCode.DIVERSITY_GAIN,
    ]
    assert _decision(batch, "b").selection.final_score == pytest.approx(0.8)


def test_returns_fewer_than_k_when_feasible_pool_is_exhausted() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.8)),
    )

    batch = HybridSelectionEngine().select(candidates, _config(top_k=3))

    assert batch.selected_frame_ids == ("a", "b")
    assert "eligible_pool_smaller_than_top_k" in batch.warnings


def test_selection_is_deterministic_and_independent_of_input_order() -> None:
    candidates = (
        _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.3)),
        _candidate("b", (-1.0, 0.0), uncertainty=_uncertainty(0.9)),
        _candidate("c", (0.0, 1.0), uncertainty=_uncertainty(0.6)),
    )
    engine = HybridSelectionEngine()

    forward = engine.select(candidates, _config(top_k=2))
    reverse = engine.select(tuple(reversed(candidates)), _config(top_k=2))

    assert forward == reverse


def test_positive_quality_weight_is_explicitly_unsupported() -> None:
    weights = SelectionWeightsCommand(0.5, 0.0, 0.0, 0.5)

    with pytest.raises(UnsupportedSelectionComponentError, match="quality_weight"):
        HybridSelectionEngine().select((), _config(weights=weights))


@pytest.mark.parametrize(
    "config",
    [
        replace(_config(), strategy=SelectionStrategy.RANDOM),
        replace(_config(), top_k=0),
        replace(_config(), weights=SelectionWeightsCommand(0.8, 0.0, 0.0, 0.0)),
        replace(
            _config(),
            constraints=SelectionConstraintsCommand(perceptual_hash_threshold=8),
        ),
    ],
)
def test_invalid_or_unsupported_selection_configuration_fails_fast(
    config: SelectionConfigCommand,
) -> None:
    with pytest.raises(HybridConfigurationError):
        HybridSelectionEngine().select((), config)


def test_empty_candidate_pool_is_explicit() -> None:
    batch = HybridSelectionEngine().select((), _config())

    assert batch.decisions == ()
    assert batch.selected_frame_ids == ()
    assert batch.warnings == ("empty_candidate_pool",)


def test_final_scores_are_finite() -> None:
    candidate = _candidate("a", (1.0, 0.0), uncertainty=_uncertainty(0.5))

    score = _decision(HybridSelectionEngine().select((candidate,), _config()), "a").selection.final_score

    assert score is not None
    assert math.isfinite(score)


def test_refine_ranked_preserves_hybrid_output_for_canonical_order() -> None:
    """Freeze the public Hybrid result across the hybrid selection seam extraction."""

    weights = SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0.0)
    candidates = [
        _candidate(
            "frame-a",
            (1.0, 0.0, 0.0),
            uncertainty=_uncertainty(0.9),
            novelty=_score(0.2, "novelty"),
            rarity=_score(0.1, "rarity"),
            scene="scene-a",
            timestamp=1,
        ),
        _candidate(
            "frame-b",
            (0.0, 1.0, 0.0),
            uncertainty=_uncertainty(0.8),
            novelty=_score(0.4, "novelty"),
            rarity=_score(0.2, "rarity"),
            scene="scene-b",
            timestamp=2,
        ),
        _candidate(
            "frame-c",
            (0.0, 0.0, 1.0),
            uncertainty=_uncertainty(0.1),
            novelty=_score(0.9, "novelty"),
            rarity=_score(0.8, "rarity"),
            scene="scene-c",
            timestamp=3,
        ),
    ]
    config = _config(top_k=2, weights=weights)
    engine = HybridSelectionEngine()

    expected = engine.select(candidates, config)
    actual = engine.refine_ranked(
        candidates,
        config,
        ranked_frame_ids=("frame-b", "frame-a", "frame-c"),
    )

    assert actual == expected


def test_refine_ranked_rejects_incomplete_external_order() -> None:
    candidate = _candidate("frame-a", (1.0, 0.0), uncertainty=_uncertainty(0.9))

    with pytest.raises(InvalidSelectionCandidateError, match="cover exactly"):
        HybridSelectionEngine().refine_ranked(
            (candidate,),
            _config(top_k=1),
            ranked_frame_ids=(),
        )
