"""Task-agnostic orchestration with injected test doubles only."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest

from fleet_miner.application.orchestrator import (
    ModelRiskUnavailableError,
    OrchestrationStage,
    PipelineContext,
    PipelineExecutionError,
    PipelineOrchestrator,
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
)
from fleet_miner.application.production_services import ProductionSelectionService
from fleet_miner.application.run_service import RunService
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.selection.progress import SelectionProgressEvent


class _MemoryCheckpoints:
    def __init__(self) -> None:
        self.items: dict[str, RunCheckpoint] = {}
        self.saved: list[RunCheckpoint] = []

    def get(self, run_id: str) -> RunCheckpoint:
        return self.items[run_id]

    def save(self, checkpoint: RunCheckpoint) -> None:
        self.items[checkpoint.run_id] = checkpoint
        self.saved.append(checkpoint)


class _ProgressRepository:
    def __init__(self) -> None:
        self.writes: list[dict[str, object]] = []

    def upsert_stage_progress(self, **kwargs: object) -> None:
        self.writes.append(kwargs)


@dataclass(frozen=True)
class _FakeAdapter:
    task_type: PerceptionTask
    model_id: str


class _RecordingProvider:
    def __init__(self) -> None:
        self.models: list[ModelConfigCommand] = []
        self.adapter: _FakeAdapter | None = None

    def resolve(self, model: ModelConfigCommand) -> _FakeAdapter:
        self.models.append(model)
        self.adapter = _FakeAdapter(model.perception_task, model.model_id)
        return self.adapter


class _RecordingStages:
    def __init__(self) -> None:
        self.calls: list[OrchestrationStage] = []
        self.contexts: list[PipelineContext] = []

    def _run(self, stage: OrchestrationStage, context: PipelineContext) -> dict[str, int]:
        self.calls.append(stage)
        self.contexts.append(context)
        return {"total_frames": 1, "processed_frames": 1}

    def index(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.INGESTION, context)

    def quality(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.QUALITY, context)

    def perception(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.PERCEPTION, context)

    def embedding(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.EMBEDDING, context)

    def scoring(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.SCORING, context)

    def selection(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.SELECTION, context)

    def persist(self, context: PipelineContext) -> object:
        return self._run(OrchestrationStage.PERSISTENCE, context)


class _ModelRiskFailingStages(_RecordingStages):
    def scoring(self, context: PipelineContext) -> object:
        self.calls.append(OrchestrationStage.SCORING)
        raise ModelRiskUnavailableError("LIUS_CLASS_CALIBRATION_UNAVAILABLE", "missing LIUS class", retryable=False)


def _command(task: PerceptionTask) -> CreateRunCommand:
    return CreateRunCommand(
        name="generic orchestration",
        dataset_id="dataset-1",
        model=ModelConfigCommand(
            perception_task=task,
            model_id=f"{task}-model",
            model_family="test-family",
            model_version="v7",
            checkpoint_ref="memory://checkpoint",
            config_hash="model-config-hash",
            device="CUDA",
            batch_size=7,
            confidence_threshold=0.73,
        ),
        encoder=EncoderConfigCommand("test-encoder", "v1", 2, True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=1,
            seed=1,
            config_version="v1",
            weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0),
            constraints=SelectionConstraintsCommand(),
        ),
    )


def test_stage_progress_activity_start_is_stable_within_logical_activity() -> None:
    repository = _ProgressRepository()
    reporter = StageProgressReporter(repository, "run-1", OrchestrationStage.SCORING)
    reporter.start(total_units=3, unit_type="frames")
    reporter.begin_frame(index=1, total=3, frame_id="frame-1", substage="scoring_detection_lius")
    first = repository.writes[-1]["detail"]
    assert isinstance(first, dict)
    started_at = first["activity_started_at"]

    reporter.begin_frame(index=2, total=3, frame_id="frame-2", substage="scoring_detection_lius")
    reporter.update_substage_progress(2, 4, current_frame_id="frame-2")
    reporter.begin_frame_batch(
        start_index=3, end_index=3, total=3, batch_index=1, total_batches=1,
        substage="scoring_detection_lius",
    )
    same_activity = repository.writes[-1]["detail"]
    assert isinstance(same_activity, dict)
    assert same_activity["activity_started_at"] == started_at

    reporter.begin_frame(
        index=3, total=3, frame_id="frame-3", substage="scoring_detection_lius", activity="scoring_lius_retry"
    )
    changed_activity = repository.writes[-1]["detail"]
    assert isinstance(changed_activity, dict)
    assert changed_activity["activity_started_at"] != started_at

    reporter.begin_frame(index=3, total=3, frame_id="frame-3", substage="scoring_rarity")
    next_activity = repository.writes[-1]["detail"]
    assert isinstance(next_activity, dict)
    assert next_activity["activity_started_at"] != changed_activity["activity_started_at"]


@pytest.mark.parametrize("task", tuple(PerceptionTask))
def test_orchestrator_runs_each_task_through_the_same_generic_lifecycle(task: PerceptionTask) -> None:
    checkpoints = _MemoryCheckpoints()
    provider = _RecordingProvider()
    stages = _RecordingStages()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(
            checkpoints,
            PerceptionAdapterRegistry(),
            stages,
            perception_provider=provider,
        ),
    )
    command = _command(task)

    service.create_run(command, "tester", run_id="run-1")
    service.start_run("run-1", "tester", "start-key")
    status = service.execute_run("run-1")

    assert status.state is RunStatus.COMPLETED
    assert provider.models == [command.model]
    assert (
        provider.models[0].perception_task,
        provider.models[0].model_id,
        provider.models[0].model_family,
        provider.models[0].model_version,
        provider.models[0].checkpoint_ref,
        provider.models[0].config_hash,
        provider.models[0].device,
        provider.models[0].batch_size,
        provider.models[0].confidence_threshold,
    ) == (
        task,
        f"{task}-model",
        "test-family",
        "v7",
        "memory://checkpoint",
        "model-config-hash",
        "CUDA",
        7,
        0.73,
    )
    assert stages.calls == list(OrchestrationStage)
    assert all(context.perception is provider.adapter for context in stages.contexts)
    assert [checkpoint.state for checkpoint in checkpoints.saved if checkpoint.state is not RunStatus.CREATED][0:2] == [
        RunStatus.QUEUED,
        RunStatus.RUNNING,
    ]
    assert [checkpoint.current_stage for checkpoint in checkpoints.saved if checkpoint.current_stage] == [
        stage for stage in OrchestrationStage for _ in range(2)
    ]


def test_create_run_disables_novelty_without_reference_and_is_idempotent() -> None:
    checkpoints = _MemoryCheckpoints()
    service = RunService(checkpoints, PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _RecordingStages()))
    command = replace(
        _command(PerceptionTask.DETECTION),
        selection=replace(
            _command(PerceptionTask.DETECTION).selection,
            weights=SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0),
        ),
    )

    first = service.create_run(command, "tester", idempotency_key="same-command")
    second = service.create_run(command, "tester", idempotency_key="same-command")
    stored = checkpoints.get(first.run_id).command.selection.weights

    assert first.run_id == second.run_id
    assert stored.uncertainty == pytest.approx(5 / 7)
    assert stored.novelty == 0
    assert stored.rarity == pytest.approx(2 / 7)
    assert stored.quality == 0


def test_orchestrator_persists_typed_model_risk_failure_and_retryability() -> None:
    checkpoints = _MemoryCheckpoints()
    stages = _ModelRiskFailingStages()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), stages, perception_provider=_RecordingProvider()),
    )
    service.create_run(_command(PerceptionTask.DETECTION), "tester", run_id="run-risk")
    service.start_run("run-risk", "tester", "start-key")

    with pytest.raises(PipelineExecutionError):
        service.execute_run("run-risk")

    failure = checkpoints.get("run-risk").failure
    assert failure is not None
    assert failure.code == "LIUS_CLASS_CALIBRATION_UNAVAILABLE"
    assert failure.retryable is False
    with pytest.raises(ValueError, match="non-retryable"):
        service.retry_run("run-risk", "tester", "retry-key", from_stage="SCORING")


def test_scoring_restart_skips_encoder_check_without_reclassifying_model_risk_failure() -> None:
    checkpoints = _MemoryCheckpoints()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(
            checkpoints,
            PerceptionAdapterRegistry(),
            _ModelRiskFailingStages(),
            perception_provider=_RecordingProvider(),
        ),
        encoder_identity_resolver=lambda _command: {"encoder": "locked"},
    )
    service.create_run(_command(PerceptionTask.DETECTION), "tester", run_id="run-risk-restart")
    checkpoint = checkpoints.get("run-risk-restart")
    checkpoints.save(
        replace(
            checkpoint,
            state=RunStatus.QUEUED,
            completed_stages=tuple(OrchestrationStage)[:4],
            restart_from=OrchestrationStage.SCORING,
        )
    )

    with pytest.raises(PipelineExecutionError):
        service.execute_run("run-risk-restart")

    failure = checkpoints.get("run-risk-restart").failure
    assert failure is not None
    assert failure.stage is OrchestrationStage.SCORING
    assert failure.code == "LIUS_CLASS_CALIBRATION_UNAVAILABLE"
    assert failure.retryable is False


def test_create_run_preserves_novelty_when_reference_exists() -> None:
    checkpoints = _MemoryCheckpoints()
    service = RunService(checkpoints, PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _RecordingStages()))
    command = replace(
        _command(PerceptionTask.DETECTION),
        reference_set_ref="/known.json",
        reference_set_hash="known-hash",
        selection=replace(
            _command(PerceptionTask.DETECTION).selection,
            weights=SelectionWeightsCommand(uncertainty=0.5, novelty=0.3, rarity=0.2, quality=0),
        ),
    )

    service.create_run(command, "tester", run_id="with-reference")

    assert checkpoints.get("with-reference").command.selection.weights == command.selection.weights


def test_create_run_requires_an_active_signal_when_novelty_is_disabled() -> None:
    checkpoints = _MemoryCheckpoints()
    service = RunService(checkpoints, PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _RecordingStages()))
    command = replace(
        _command(PerceptionTask.DETECTION),
        selection=replace(
            _command(PerceptionTask.DETECTION).selection,
            weights=SelectionWeightsCommand(uncertainty=0, novelty=1, rarity=0, quality=0),
        ),
    )

    with pytest.raises(ValueError, match="NOVELTY_REFERENCE_REQUIRED"):
        service.create_run(command, "tester", run_id="no-active-signal")


@pytest.mark.parametrize(
    ("strategy", "phases", "total_units"),
    [
        (SelectionStrategy.HYBRID, ("selection_ranking", "selection_constraints", "selection_diversity", "selection_soft_quota", "selection_finalize"), 5),
        (SelectionStrategy.RANDOM, ("selection_random_draw", "selection_finalize"), 2),
    ],
)
def test_selection_progress_observer_advances_completed_steps_before_the_next_phase(
    strategy: SelectionStrategy, phases: tuple[str, ...], total_units: int
) -> None:
    repository = _ProgressRepository()
    reporter = StageProgressReporter(repository, "selection-progress", OrchestrationStage.SELECTION)
    reporter.start(total_units=total_units, unit_type="selection_steps")
    observer = ProductionSelectionService._build_selection_progress_observer(
        PipelineContext("selection-progress", replace(_command(PerceptionTask.DETECTION), selection=replace(_command(PerceptionTask.DETECTION).selection, strategy=strategy)), None, {}, reporter),
        strategy,
    )
    assert observer is not None

    for phase in phases:
        observer(SelectionProgressEvent(phase=phase, completed_units=0, total_units=1))
    reporter.complete()

    first_write_by_substage = {}
    for write in repository.writes:
        detail = write["detail"]
        if isinstance(detail, dict):
            first_write_by_substage.setdefault(detail["substage"], write)
    assert [first_write_by_substage[phase]["completed_units"] for phase in phases] == list(range(total_units))
    assert repository.writes[-1]["completed_units"] == total_units
