import pytest

from fleet_miner.application.ports import (
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.domain.enums import PerceptionTask, SelectionReasonCode, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import FrameRecord, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.selection.hybrid import HybridSelectionEngine, SelectionCandidate
from fleet_miner.selection.soft_quota import DeficitAwareClassClusterQuotaPolicy


def _candidate(frame_id: str) -> SelectionCandidate:
    frame = FrameRecord(
        dataset_id="dataset",
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"{frame_id}.jpg",
    )
    return SelectionCandidate(
        frame=frame,
        embedding=EmbeddingResult(
            dataset_id="dataset",
            frame_id=frame_id,
            vector=(1.0, 0.0) if frame_id == "a" else (0.0, 1.0),
            metadata=EncoderMetadata("encoder", "v1", "hash", expected_dimension=2),
        ),
        uncertainty=UncertaintyResult(
            task_type=PerceptionTask.DETECTION,
            method="fake",
            status=UncertaintyStatus.OK,
            frame_score_raw=0.5,
            frame_score_normalized=0.5,
            method_config_version="risk-v1",
        ),
    )


def _config(context: SoftQuotaContextCommand, *, top_k: int = 10, quota: SoftQuotaConfigCommand | None = None) -> SelectionConfigCommand:
    return SelectionConfigCommand(
        strategy=SelectionStrategy.HYBRID,
        top_k=top_k,
        seed=11,
        config_version="selection-v1",
        weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
        constraints=SelectionConstraintsCommand(soft_quota=quota or SoftQuotaConfigCommand(), soft_quota_context=context),
    )


def test_class_scarcity_allocates_more_budget_to_rare_class() -> None:
    candidates = tuple(_candidate(frame_id) for frame_id in ("a1", "a2", "a3", "b1", "b2"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={
            "a1": ("A",), "a2": ("A",), "a3": ("A",), "b1": ("B",), "b2": ("B",),
        },
        known_class_frame_counts={"A": 90, "B": 10},
        known_class_frame_total=100,
    )

    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(cluster_enabled=False),
        context,
        15,
    )

    assert outcome.trace.class_targets["B"] > outcome.trace.class_targets["A"]
    assert outcome.trace.selected_by_class_quota[0] == "b1"


def test_multilabel_frame_satisfies_multiple_deficits_once() -> None:
    candidates = tuple(_candidate(frame_id) for frame_id in ("a", "x", "b", "c"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={"a": ("A",), "x": ("B", "C"), "b": ("B",), "c": ("C",)},
        known_class_frame_counts={"A": 90, "B": 5, "C": 5},
        known_class_frame_total=100,
    )
    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(cluster_enabled=False),
        context,
        10,
    )

    assert outcome.trace.selected_by_class_quota[0] == "x"
    assert outcome.trace.class_satisfied["B"] == 1
    assert outcome.trace.class_satisfied["C"] == 1
    assert outcome.trace.selected_by_class_quota.count("x") == 1


def test_missing_known_context_makes_class_quota_unavailable_without_fabrication() -> None:
    candidates = (_candidate("a"), _candidate("b"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={"a": ("A",), "b": ("B",)},
    )

    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(cluster_enabled=False),
        context,
        10,
    )

    assert outcome.trace.selected_by_class_quota == ()
    assert outcome.trace.class_targets == {}
    assert "CLASS_QUOTA_UNAVAILABLE:missing_known_class_context" in outcome.trace.diagnostics


def test_class_budget_is_a_cap_and_unmet_deficits_return_to_global_fill() -> None:
    candidates = (_candidate("a"), _candidate("b"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={"a": ("A",), "b": ("B",)},
        known_class_frame_counts={"A": 100, "B": 0},
        known_class_frame_total=100,
    )
    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(class_max_fraction=0.20, cluster_enabled=False),
        context,
        100,
    )

    assert outcome.trace.class_budget == 20
    assert outcome.trace.selected_by_class_quota == ("b", "a")
    assert outcome.trace.unused_class_budget == 18
    assert outcome.ordered_frame_ids == ("b", "a")


def test_depth_disables_class_quota_but_allows_cluster_quota() -> None:
    candidates = tuple(_candidate(frame_id) for frame_id in ("a", "b", "c"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DEPTH,
        class_ids_by_frame={"a": ("fake",), "b": ("fake",), "c": ("fake",)},
        known_class_frame_counts={"fake": 1},
        known_class_frame_total=1,
        cluster_id_by_frame={"a": "A", "b": "B", "c": "C"},
    )
    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(class_max_fraction=1.0, cluster_max_fraction=1.0),
        context,
        3,
    )

    assert outcome.trace.class_budget == 0
    assert outcome.trace.selected_by_class_quota == ()
    assert outcome.trace.selected_by_cluster_quota


def test_cluster_quota_targets_rarest_cluster_first_and_reports_partial_context() -> None:
    candidates = tuple(_candidate(frame_id) for frame_id in ("a1", "a2", "a3", "b1", "b2", "c1", "unclustered"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        cluster_id_by_frame={"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "c1": "C"},
    )
    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(class_enabled=False, cluster_max_fraction=0.3),
        context,
        10,
    )

    assert outcome.trace.selected_by_cluster_quota == ("c1", "b1", "a1")
    assert "CLUSTER_QUOTA_PARTIAL_CONTEXT" in outcome.trace.diagnostics


def test_cluster_quota_does_not_repeat_cluster_already_covered_by_class_quota() -> None:
    candidates = tuple(_candidate(frame_id) for frame_id in ("a", "b", "c"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={"a": ("A",), "b": ("B",), "c": ("C",)},
        known_class_frame_counts={"A": 100, "B": 0, "C": 0},
        known_class_frame_total=100,
        cluster_id_by_frame={"a": "A", "b": "C", "c": "C"},
    )
    outcome = DeficitAwareClassClusterQuotaPolicy().prioritize(
        candidates,
        SoftQuotaConfigCommand(class_max_fraction=0.5, cluster_max_fraction=0.5),
        context,
        4,
    )

    assert "b" in outcome.trace.selected_by_class_quota
    assert "b" not in outcome.trace.selected_by_cluster_quota
    assert len(set(outcome.ordered_frame_ids)) == len(candidates)


def test_quota_is_post_diversity_correction_with_truthful_reason_codes() -> None:
    candidates = (_candidate("a"), _candidate("b"), _candidate("c"))
    context = SoftQuotaContextCommand(
        perception_task=PerceptionTask.DETECTION,
        class_ids_by_frame={"a": ("A",), "b": ("B",), "c": ("B",)},
        known_class_frame_counts={"A": 100, "B": 0},
        known_class_frame_total=100,
    )
    batch = HybridSelectionEngine().select(
        candidates,
        _config(context, top_k=2, quota=SoftQuotaConfigCommand(class_max_fraction=0.5, cluster_enabled=False)),
    )

    assert batch.soft_quota_trace is not None
    assert batch.selected_frame_ids[0] == "b"
    selected_b = next(item for item in batch.decisions if item.frame_id == "b")
    assert SelectionReasonCode.SOFT_QUOTA_CLASS in selected_b.selection.reason_codes
    assert len(batch.selected_frame_ids) == 2


def test_no_quota_policy_keeps_existing_order() -> None:
    candidates = (_candidate("a"), _candidate("b"))
    config = SelectionConfigCommand(
        strategy=SelectionStrategy.HYBRID,
        top_k=1,
        seed=1,
        config_version="selection-v1",
        weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
        constraints=SelectionConstraintsCommand(),
    )
    batch = HybridSelectionEngine().select(candidates, config)

    assert batch.selected_frame_ids == ("a",)
    assert batch.soft_quota_trace is None


def test_zero_quota_budgets_preserve_post_diversity_order() -> None:
    candidates = (_candidate("a"), _candidate("b"))
    context = SoftQuotaContextCommand(perception_task=PerceptionTask.DETECTION)
    batch = HybridSelectionEngine().select(
        candidates,
        _config(
            context,
            top_k=1,
            quota=SoftQuotaConfigCommand(class_enabled=False, cluster_enabled=False),
        ),
    )

    assert batch.selected_frame_ids == ("a",)
    assert batch.soft_quota_trace is not None
    assert batch.soft_quota_trace.class_budget == batch.soft_quota_trace.cluster_budget == 0
