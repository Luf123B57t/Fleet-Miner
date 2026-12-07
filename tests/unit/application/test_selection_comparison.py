from __future__ import annotations

from dataclasses import replace

import pytest

from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    PipelineContext,
    RunCheckpoint,
    StageProgressReporter,
)
from fleet_miner.application.ports import (
    CreateRunCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaContextCommand,
)
from fleet_miner.application.production_services import (
    ProductionFrameScore,
    ProductionScoringResult,
    ProductionSelectionService,
)
from fleet_miner.application.selection_comparison import (
    SelectionComparisonService,
    SelectionComparisonUnavailableError,
)
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import DetectionOutput, FrameRecord, ScoreComponent, UncertaintyResult
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata


class Checkpoints:
    def __init__(self, checkpoint: RunCheckpoint) -> None:
        self.checkpoint = checkpoint
        self.save_calls = 0

    def get(self, run_id: str) -> RunCheckpoint:
        assert run_id == self.checkpoint.run_id
        return self.checkpoint

    def save(self, _: RunCheckpoint) -> None:
        self.save_calls += 1


class ProgressWrites:
    def upsert_stage_progress(self, **_kwargs: object) -> None:
        pass


class SoftQuotaContextBuilder:
    def __init__(self) -> None:
        self.calls = 0

    def build(self, *, command, scoring) -> SoftQuotaContextCommand:
        self.calls += 1
        return SoftQuotaContextCommand(
            perception_task=command.model.perception_task,
            class_ids_by_frame={item.frame.frame_id: ("A",) for item in scoring.frames},
            known_class_frame_counts={"A": len(scoring.frames)},
            known_class_frame_total=len(scoring.frames),
        )


class RecordingSelectionService:
    def __init__(self, service: ProductionSelectionService) -> None:
        self.service = service
        self.results = []

    def __call__(self, context, scoring):
        result = self.service(context, scoring)
        self.results.append(result)
        return result


def command() -> CreateRunCommand:
    return CreateRunCommand(
        name="comparison", dataset_id="dataset",
        model=ModelConfigCommand("model-v1", "CPU", 1, PerceptionTask.DETECTION, "model", "fixture"),
        encoder=EncoderConfigCommand("encoder", "v1", 2, True),
        quality=QualityConfigCommand(), privacy=PrivacyConfigCommand("PUBLIC_DATA", True),
        selection=SelectionConfigCommand(
            SelectionStrategy.RANDOM, 2, 7, "random-v1",
            SelectionWeightsCommand(.5, .3, .2, 0), SelectionConstraintsCommand(),
        ),
    )


def scoring() -> ProductionScoringResult:
    values = (("a", .1, (1.0, 0.0)), ("b", .2, (0.0, 1.0)), ("c", .8, (.8, .6)), ("d", .9, (.6, .8)))
    return ProductionScoringResult(tuple(
        ProductionFrameScore(
            frame=FrameRecord(dataset_id="dataset", frame_id=frame_id, native_id=frame_id, image_uri=f"memory://{frame_id}"),
            prediction=DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[]),
            embedding=EmbeddingResult("dataset", frame_id, vector, EncoderMetadata("encoder", "v1", "hash", 2)),
            uncertainty=UncertaintyResult(task_type=PerceptionTask.DETECTION, method="fixture", status=UncertaintyStatus.OK, frame_score_raw=value, frame_score_normalized=value),
            novelty=ScoreComponent(raw=value, normalized=value, method="fixture"),
            rarity=ScoreComponent(raw=value, normalized=value, method="fixture"), quality=None,
        )
        for frame_id, value, vector in values
    ))


def checkpoint() -> tuple[RunCheckpoint, ProductionSelectionService, SoftQuotaContextBuilder]:
    context_builder = SoftQuotaContextBuilder()
    run_command, result, selection = command(), scoring(), ProductionSelectionService(soft_quota_context_builder=context_builder)
    original = selection(PipelineContext("random-run", run_command, None, {OrchestrationStage.SCORING: result}), result)
    return RunCheckpoint(
        run_id="random-run", command=run_command, state=RunStatus.COMPLETED,
        completed_stages=(OrchestrationStage.SCORING, OrchestrationStage.SELECTION),
        stage_data={OrchestrationStage.SCORING: result, OrchestrationStage.SELECTION: original}, revision=4,
    ), selection, context_builder


def test_compare_reuses_checkpoint_scoring_and_production_hybrid_selection() -> None:
    original, selection, context_builder = checkpoint()
    store = Checkpoints(original)
    recording_selection = RecordingSelectionService(selection)

    result = SelectionComparisonService(store, recording_selection).compare("random-run", SelectionStrategy.HYBRID)

    expected = selection(
        PipelineContext("random-run", replace(original.command, selection=SelectionComparisonService._target_selection(original.command.selection, SelectionStrategy.HYBRID)), None, {OrchestrationStage.SCORING: original.stage_data[OrchestrationStage.SCORING]}),
        original.stage_data[OrchestrationStage.SCORING],
    )["selection"].selected_frame_ids
    assert result.target_strategy is SelectionStrategy.HYBRID
    assert result.candidate_pool_size == 4
    assert recording_selection.results[0]["selection"].soft_quota_trace is not None
    assert set(recording_selection.results[0]["selection"].selected_frame_ids).issubset(
        {item.frame.frame_id for item in original.stage_data[OrchestrationStage.SCORING].frames}
    )
    assert context_builder.calls == 2
    assert result.overlap.shared_count == len(set(expected).intersection(original.stage_data[OrchestrationStage.SELECTION]["selection"].selected_frame_ids))
    assert result.reused == {"candidate_pool": True, "perception": True, "embedding": True, "scoring": True}
    assert store.save_calls == 0
    assert store.checkpoint is original and store.checkpoint.revision == 4


def test_compare_uses_uncertainty_weights_and_requires_same_k() -> None:
    original, selection, _ = checkpoint()
    result = SelectionComparisonService(Checkpoints(original), selection).compare("random-run", SelectionStrategy.UNCERTAINTY)
    assert result.target_strategy is SelectionStrategy.UNCERTAINTY
    assert result.model_risk_distribution_baseline is not None
    assert result.posthoc_value_is_selection_objective_for_target is False

    broken = replace(original, stage_data={**original.stage_data, OrchestrationStage.SELECTION: {"selection": replace(original.stage_data[OrchestrationStage.SELECTION]["selection"], decisions=())}})
    with pytest.raises(SelectionComparisonUnavailableError, match="cùng số lượng K"):
        SelectionComparisonService(Checkpoints(broken), selection).compare("random-run", SelectionStrategy.HYBRID)


@pytest.mark.parametrize("strategy", (SelectionStrategy.RANDOM, SelectionStrategy.HYBRID))
def test_production_selection_observer_is_exactly_semantic_noop(strategy: SelectionStrategy) -> None:
    run_command = replace(
        command(), selection=replace(command().selection, strategy=strategy, config_version=f"{strategy.value}-v1")
    )
    result = scoring()
    selection = ProductionSelectionService()
    without_observer = selection(
        PipelineContext("selection-parity", run_command, None, {OrchestrationStage.SCORING: result}), result
    )["selection"]
    reporter = StageProgressReporter(ProgressWrites(), "selection-parity", OrchestrationStage.SELECTION)
    reporter.start(total_units=2 if strategy is SelectionStrategy.RANDOM else 5, unit_type="selection_steps")
    with_observer = selection(
        PipelineContext("selection-parity", run_command, None, {OrchestrationStage.SCORING: result}, reporter), result
    )["selection"]
    reporter.complete()

    assert with_observer.selected_frame_ids == without_observer.selected_frame_ids
    assert with_observer.decisions == without_observer.decisions
    assert with_observer.refinement_trace == without_observer.refinement_trace
