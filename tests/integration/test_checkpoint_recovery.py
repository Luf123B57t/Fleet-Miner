"""Orchestrator checkpoint and retry integration contract.

Verifies against the real ``PipelineOrchestrator`` / ``RunService`` /
``state_machine``:

* A stage failure is durably recorded (state FAILED, failure.stage set,
  completed_stages unchanged) instead of silently continuing.
* ``retry_run`` + ``execute_run`` resumes from the failed stage and does NOT
  re-execute stages that already completed successfully.
* A successful run passes through every ``OrchestrationStage`` exactly once
  and ends COMPLETED.

Uses an in-memory checkpoint repository and fake ``PipelineStages`` /
``PerceptionAdapter`` — no model, network, or SQLite.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    PipelineExecutionError,
    PipelineOrchestrator,
    RunCheckpoint,
    StageFailure,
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
from fleet_miner.application.run_service import RunService
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy
from fleet_miner.inference.embedding import OpenCLIPRuntimeUnavailableError
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapterRegistry


class InMemoryCheckpointRepository:
    """Minimal in-process ``RunCheckpointRepository`` — no SQLite, no network."""

    def __init__(self) -> None:
        self._items: dict[str, RunCheckpoint] = {}
        self.save_calls = 0

    def get(self, run_id: str) -> RunCheckpoint:
        return self._items[run_id]

    def save(self, checkpoint: RunCheckpoint) -> None:
        self.save_calls += 1
        self._items[checkpoint.run_id] = checkpoint


class FakePerceptionAdapter:
    """Satisfies the ``PerceptionAdapter`` protocol; never loads a real model."""

    @property
    def task_type(self) -> PerceptionTask:
        return PerceptionTask.DETECTION

    @property
    def model_id(self) -> str:
        return "fake-detector"

    @property
    def model_family(self) -> str:
        return "FAKE"

    @property
    def model_version(self) -> str:
        return "1.0"

    @property
    def checkpoint_ref(self) -> str | None:
        return None

    @property
    def capabilities(self) -> DetectionCapabilities:
        # PerceptionAdapterRegistry.register() reads this eagerly, so it must
        # be a real, valid capability object even though these tests never
        # exercise task-specific model-risk routing.
        return DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=True,
            class_probabilities_available=False,
            tta_compatible=False,
        )

    def predict(self, frame):  # pragma: no cover - not exercised by these tests
        raise NotImplementedError


class RecordingFailOnceStages:
    """Real ``PipelineStages`` shape; ``scoring`` fails once, then succeeds.

    Every call is recorded so a test can assert a stage was invoked exactly
    once even across a failure + retry cycle — the concrete regression this
    test suite protects against is "retry silently re-runs completed stages".
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._scoring_attempts = 0

    def index(self, context) -> dict[str, object]:
        self.calls.append("index")
        return {"total_frames": 3, "processed_frames": 3}

    def quality(self, context) -> dict[str, object]:
        self.calls.append("quality")
        return {}

    def perception(self, context) -> dict[str, object]:
        self.calls.append("perception")
        return {}

    def embedding(self, context) -> dict[str, object]:
        self.calls.append("embedding")
        return {}

    def scoring(self, context) -> dict[str, object]:
        self.calls.append("scoring")
        self._scoring_attempts += 1
        if self._scoring_attempts == 1:
            raise RuntimeError("transient scoring failure")
        return {}

    def selection(self, context) -> dict[str, object]:
        self.calls.append("selection")
        return {"records": ()}

    def persist(self, context) -> dict[str, object]:
        self.calls.append("persist")
        return {"processed_frames": 3, "total_frames": 3}


class AlwaysSucceedsStages:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def _record(self, name: str) -> dict[str, object]:
        self.calls.append(name)
        return {}

    def index(self, context):
        self.calls.append("index")
        return {"total_frames": 2, "processed_frames": 2}

    def quality(self, context):
        return self._record("quality")

    def perception(self, context):
        return self._record("perception")

    def embedding(self, context):
        return self._record("embedding")

    def scoring(self, context):
        return self._record("scoring")

    def selection(self, context):
        self.calls.append("selection")
        return {"records": ()}

    def persist(self, context):
        self.calls.append("persist")
        return {"processed_frames": 2, "total_frames": 2}


class OpenCLIPFailingStages(AlwaysSucceedsStages):
    def embedding(self, context):
        self.calls.append("embedding")
        raise OpenCLIPRuntimeUnavailableError("OpenCLIP runtime dependency is unavailable: open_clip")


def _command() -> CreateRunCommand:
    return CreateRunCommand(
        name="t029-integration-run",
        dataset_id="dataset_fixture",
        model=ModelConfigCommand(
            model_version="1.0",
            device="CPU",
            batch_size=1,
            perception_task=PerceptionTask.DETECTION,
            model_id="fake-detector",
            model_family="FAKE",
        ),
        encoder=EncoderConfigCommand(encoder_name="fake-encoder", encoder_version="1.0", dimension=8, normalized=True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=5,
            seed=11,
            config_version="checkpoint-recovery/1.0",
            weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
            constraints=SelectionConstraintsCommand(),
        ),
    )


def _registry() -> PerceptionAdapterRegistry:
    return PerceptionAdapterRegistry([FakePerceptionAdapter()])


def test_successful_run_executes_every_stage_exactly_once_and_completes() -> None:
    repository = InMemoryCheckpointRepository()
    stages = AlwaysSucceedsStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))

    run = service.create_run(_command(), actor_id="tester", run_id="run-happy-path")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")
    status = service.execute_run(run.run_id)

    assert status.state == RunStatus.COMPLETED
    assert status.completed_stages == tuple(stage.value for stage in OrchestrationStage)
    assert [stage.status for stage in status.stages] == ["completed"] * 7
    assert status.progress is not None
    assert status.progress.percent == 100.0
    assert stages.calls == ["index", "quality", "perception", "embedding", "scoring", "selection", "persist"]


def test_status_projection_uses_persisted_stage_truth_for_early_and_failed_runs() -> None:
    created = RunCheckpoint(run_id="run-status", command=_command())
    created_status = created.status_snapshot()
    assert created_status.completed_stages == ()
    assert [stage.status for stage in created_status.stages] == ["waiting"] * 7

    running = replace(
        created,
        state=RunStatus.RUNNING,
        current_stage=OrchestrationStage.PERCEPTION,
        completed_stages=(OrchestrationStage.INGESTION, OrchestrationStage.QUALITY),
    )
    running_status = running.status_snapshot()
    assert running_status.completed_stages == ("INGESTION", "QUALITY")
    assert [stage.status for stage in running_status.stages] == [
        "completed", "completed", "running", "waiting", "waiting", "waiting", "waiting"
    ]

    failed = replace(
        running,
        state=RunStatus.FAILED,
        current_stage=OrchestrationStage.EMBEDDING,
        completed_stages=(
            OrchestrationStage.QUALITY,
            OrchestrationStage.INGESTION,
            OrchestrationStage.INGESTION,
        ),
        failure=StageFailure(OrchestrationStage.EMBEDDING, "embedding failed"),
    )
    failed_status = failed.status_snapshot()
    assert failed_status.completed_stages == ("INGESTION", "QUALITY")
    assert [stage.status for stage in failed_status.stages] == [
        "completed", "completed", "waiting", "failed", "waiting", "waiting", "waiting"
    ]
    assert failed_status.failed_stage == "EMBEDDING"


def test_status_read_does_not_save_or_dispatch() -> None:
    repository = InMemoryCheckpointRepository()
    repository.save(RunCheckpoint(run_id="run-read-only", command=_command()))
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), AlwaysSucceedsStages()))
    saves_before = repository.save_calls

    status = service.get_run_status("run-read-only", actor_id="tester")

    assert status.run_id == "run-read-only"
    assert repository.save_calls == saves_before


def test_stage_failure_is_durably_recorded_without_silently_continuing() -> None:
    repository = InMemoryCheckpointRepository()
    stages = RecordingFailOnceStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))

    run = service.create_run(_command(), actor_id="tester", run_id="run-fails-once")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")

    with pytest.raises(PipelineExecutionError):
        service.execute_run(run.run_id)

    status = service.get_run_status(run.run_id, actor_id="tester")
    assert status.state == RunStatus.FAILED
    assert status.failed_stage == OrchestrationStage.SCORING.value
    # completed_stages must stop right before the failing stage — a stage
    # that never returned successfully must never be marked completed.
    checkpoint = repository.get(run.run_id)
    assert checkpoint.completed_stages == (
        OrchestrationStage.INGESTION,
        OrchestrationStage.QUALITY,
        OrchestrationStage.PERCEPTION,
        OrchestrationStage.EMBEDDING,
    )
    assert stages.calls == ["index", "quality", "perception", "embedding", "scoring"]


def test_openclip_runtime_failure_keeps_its_durable_failure_code() -> None:
    repository = InMemoryCheckpointRepository()
    stages = OpenCLIPFailingStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))
    run = service.create_run(_command(), actor_id="tester", run_id="run-openclip-failure")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")

    with pytest.raises(PipelineExecutionError):
        service.execute_run(run.run_id)

    failure = repository.get(run.run_id).failure
    assert failure is not None
    assert failure.stage is OrchestrationStage.EMBEDDING
    assert failure.code == "OPENCLIP_RUNTIME_UNAVAILABLE"


def test_retry_resumes_from_failed_stage_without_rerunning_completed_stages() -> None:
    repository = InMemoryCheckpointRepository()
    stages = RecordingFailOnceStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))

    run = service.create_run(_command(), actor_id="tester", run_id="run-retry")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")
    with pytest.raises(PipelineExecutionError):
        service.execute_run(run.run_id)

    service.retry_run(run.run_id, actor_id="tester", idempotency_key="retry-1")
    status = service.execute_run(run.run_id)

    assert status.state == RunStatus.COMPLETED
    # index/quality/perception/embedding must appear exactly once each even
    # though execute_run() was called twice — this is the core regression
    # guard: retry must not redo already-completed stages.
    assert stages.calls == [
        "index",
        "quality",
        "perception",
        "embedding",
        "scoring",  # first attempt: fails
        "scoring",  # retry attempt: succeeds
        "selection",
        "persist",
    ]


def test_retry_after_a_completed_run_is_rejected_by_the_state_machine() -> None:
    # The lifecycle only allows FAILED -> QUEUED for retry_run(); a run that
    # finished successfully (COMPLETED has no outgoing transitions) must not
    # be retried silently.
    repository = InMemoryCheckpointRepository()
    stages = AlwaysSucceedsStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))

    run = service.create_run(_command(), actor_id="tester", run_id="run-already-completed")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")
    status = service.execute_run(run.run_id)
    assert status.state == RunStatus.COMPLETED

    with pytest.raises(Exception):
        service.retry_run(run.run_id, actor_id="tester", idempotency_key="retry-1")


def test_execute_before_start_is_rejected() -> None:
    repository = InMemoryCheckpointRepository()
    stages = AlwaysSucceedsStages()
    service = RunService(repository, PipelineOrchestrator(repository, _registry(), stages))

    run = service.create_run(_command(), actor_id="tester", run_id="run-not-started")

    with pytest.raises(PipelineExecutionError):
        service.execute_run(run.run_id)
