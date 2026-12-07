"""Local dispatch and durable checkpoint coverage without AI runtimes."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fleet_miner.api.main import create_app
from fleet_miner.application.dispatcher import LocalRunDispatcher
from fleet_miner.application.orchestrator import (
    OrchestrationStage,
    PipelineContext,
    PipelineOrchestrator,
    RunCheckpoint,
    StageFailure,
)
from fleet_miner.application.ports import (
    CreateRunCommand,
    EncoderConfigCommand,
    ModelConfigCommand,
    PipelineStage,
    PrivacyConfigCommand,
    QualityConfigCommand,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.application.run_service import RunService
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy
from fleet_miner.domain.models import DetectionOutput, FrameRecord
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.storage.checkpoints import SQLiteRunCheckpointRepository
from fleet_miner.storage.database import initialize_database


def _command() -> CreateRunCommand:
    return CreateRunCommand(
        name="dispatch test",
        dataset_id="dataset-1",
        model=ModelConfigCommand(
            model_version="v1",
            device="CPU",
            batch_size=1,
            perception_task=PerceptionTask.DETECTION,
            model_id="configured-model",
            model_family="test",
        ),
        encoder=EncoderConfigCommand(
            encoder_name="test-encoder", encoder_version="v1", dimension=2, normalized=True
        ),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=1,
            seed=1,
            config_version="selection-v1",
            weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0),
            constraints=SelectionConstraintsCommand(),
        ),
    )


class _NoStages:
    def _fail(self, _: PipelineContext) -> object:
        raise AssertionError("empty perception registry must fail before pipeline stages")

    index = _fail
    quality = _fail
    perception = _fail
    embedding = _fail
    scoring = _fail
    selection = _fail
    persist = _fail


class _RecordingDispatcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, PipelineStage | None]] = []

    def submit(self, run_id: str, from_stage: PipelineStage | None = None) -> None:
        self.calls.append((run_id, from_stage))

    def shutdown(self) -> None:
        pass


class _Perception:
    task_type = PerceptionTask.DETECTION
    model_id = "configured-model"
    model_family = "test"
    model_version = "v1"
    checkpoint_ref = None
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        return DetectionOutput(task_type=self.task_type, instances=[])


class _BlockingStages:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def index(self, _: PipelineContext) -> dict[str, int]:
        self.started.set()
        assert self.release.wait(timeout=3)
        return {"total_frames": 1}

    def _complete(self, _: PipelineContext) -> dict[str, int]:
        return {"total_frames": 1, "processed_frames": 1}

    quality = _complete
    perception = _complete
    embedding = _complete
    scoring = _complete
    selection = _complete
    persist = _complete


def _service_with_dispatcher(
    repository: SQLiteRunCheckpointRepository,
    registry: PerceptionAdapterRegistry,
    stages: Any,
) -> tuple[RunService, LocalRunDispatcher]:
    orchestrator = PipelineOrchestrator(repository, registry, stages)
    service: RunService
    dispatcher = LocalRunDispatcher(
        lambda run_id, from_stage: service.execute_run(run_id, from_stage=from_stage)
    )
    service = RunService(repository, orchestrator, dispatcher=dispatcher)
    return service, dispatcher


def _wait_for_state(service: RunService, run_id: str, expected: RunStatus) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if service.get_run_status(run_id, "tester").state is expected:
            return
        time.sleep(0.01)
    raise AssertionError(f"run did not reach {expected}")


def test_sqlite_checkpoint_round_trip_survives_repository_recreation(tmp_path) -> None:
    database_path = tmp_path / "checkpoints.sqlite"
    initialize_database(database_path)
    checkpoint = RunCheckpoint(
        run_id="checkpoint-run",
        command=_command(),
        state=RunStatus.FAILED,
        completed_stages=(OrchestrationStage.INGESTION, OrchestrationStage.QUALITY),
        current_stage=OrchestrationStage.SCORING,
        stage_data={OrchestrationStage.INGESTION: {"total_frames": 3}},
        total_frames=3,
        processed_frames=2,
        failed_frames=1,
        failure=StageFailure(OrchestrationStage.SCORING, "risk provider unavailable"),
        restart_from=OrchestrationStage.SCORING,
        revision=9,
        updated_at=datetime.now(UTC),
    )
    SQLiteRunCheckpointRepository(database_path).save(checkpoint)

    restored = SQLiteRunCheckpointRepository(database_path).get("checkpoint-run")

    assert restored == checkpoint


def test_start_and_retry_submit_once_per_new_idempotency_key() -> None:
    class MemoryCheckpoints:
        def __init__(self) -> None:
            self.items: dict[str, RunCheckpoint] = {}

        def get(self, run_id: str) -> RunCheckpoint:
            return self.items[run_id]

        def save(self, checkpoint: RunCheckpoint) -> None:
            self.items[checkpoint.run_id] = checkpoint

    checkpoints = MemoryCheckpoints()
    dispatcher = _RecordingDispatcher()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _NoStages()),
        dispatcher=dispatcher,
    )
    service.create_run(_command(), "tester", run_id="run-1")

    first = service.start_run("run-1", "tester", "start-key")
    assert service.start_run("run-1", "tester", "start-key") == first
    checkpoints.save(
        replace(
            checkpoints.get("run-1"),
            state=RunStatus.FAILED,
            failure=StageFailure(OrchestrationStage.SCORING, "scoring failed"),
        )
    )
    service.retry_run("run-1", "tester", "retry-key", from_stage="SCORING")

    assert dispatcher.calls == [("run-1", None), ("run-1", "SCORING")]
    assert checkpoints.get("run-1").restart_from is OrchestrationStage.SCORING


def test_dispatch_submission_failure_is_durable_and_retryable() -> None:
    class MemoryCheckpoints:
        def __init__(self) -> None:
            self.items: dict[str, RunCheckpoint] = {}

        def get(self, run_id: str) -> RunCheckpoint:
            return self.items[run_id]

        def save(self, checkpoint: RunCheckpoint) -> None:
            self.items[checkpoint.run_id] = checkpoint

    class FailingDispatcher:
        def submit(self, run_id: str, from_stage: PipelineStage | None = None) -> None:
            raise RuntimeError("worker unavailable")

        def shutdown(self) -> None:
            pass

    checkpoints = MemoryCheckpoints()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _NoStages()),
        dispatcher=FailingDispatcher(),
    )
    service.create_run(_command(), "tester", run_id="dispatch-failure")

    with pytest.raises(RuntimeError, match="dispatch submission failed"):
        service.start_run("dispatch-failure", "tester", "start-key")

    checkpoint = checkpoints.get("dispatch-failure")
    assert checkpoint.state is RunStatus.FAILED
    assert checkpoint.failure is not None
    assert checkpoint.failure.code == "DISPATCH_SUBMISSION_FAILED"
    assert checkpoint.failure.retryable is True


def test_reconciliation_marks_only_queued_and_running_checkpoints_failed() -> None:
    class MemoryCheckpoints:
        def __init__(self) -> None:
            self.items: dict[str, RunCheckpoint] = {}

        def get(self, run_id: str) -> RunCheckpoint:
            return self.items[run_id]

        def save(self, checkpoint: RunCheckpoint) -> None:
            self.items[checkpoint.run_id] = checkpoint

        def list_nonterminal(self) -> tuple[RunCheckpoint, ...]:
            return tuple(item for item in self.items.values() if item.state in {RunStatus.QUEUED, RunStatus.RUNNING})

    checkpoints = MemoryCheckpoints()
    for run_id, state in (("created", RunStatus.CREATED), ("queued", RunStatus.QUEUED), ("running", RunStatus.RUNNING)):
        checkpoints.save(RunCheckpoint(run_id=run_id, command=_command(), state=state))
    service = RunService(checkpoints, PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _NoStages()))

    assert service.reconcile_orphaned_runs() == 2
    assert checkpoints.get("created").state is RunStatus.CREATED
    for run_id in ("queued", "running"):
        failure = checkpoints.get(run_id).failure
        assert checkpoints.get(run_id).state is RunStatus.FAILED
        assert failure is not None and failure.code == "ORPHANED_EXECUTION_AFTER_RESTART"


def test_sqlite_stage_progress_is_monotonic_and_retry_resettable(tmp_path) -> None:
    database_path = tmp_path / "stage-progress.sqlite"
    initialize_database(database_path)
    repository = SQLiteRunCheckpointRepository(database_path)
    repository.save(RunCheckpoint(run_id="progress-run", command=_command()))
    repository.upsert_stage_progress(
        run_id="progress-run", stage=OrchestrationStage.QUALITY, status="running",
        completed_units=1, total_units=3, unit_type="u_images_attempted", current_frame_id="u-1",
        detail={"substage": "scoring_depth_tta", "activity": "scoring_depth_tta", "activity_started_at": "2026-01-01T00:00:00+00:00", "current_frame_index": 2, "current_frame_total": 5, "substage_completed_units": 1, "substage_total_units": 4},
    )
    persisted = repository.get_active_stage_progress("progress-run")
    assert persisted is not None
    assert (persisted.completed_units, persisted.substage, persisted.current_frame_index, persisted.current_frame_total) == (1, "scoring_depth_tta", 2, 5)
    assert persisted.activity == "scoring_depth_tta"
    assert persisted.activity_started_at is not None and persisted.activity_started_at.isoformat() == "2026-01-01T00:00:00+00:00"
    repository.upsert_stage_progress(
        run_id="progress-run", stage=OrchestrationStage.QUALITY, status="running",
        completed_units=1, total_units=3, unit_type="u_images_attempted", current_frame_id="u-1",
        detail={"substage": "scoring_depth_tta", "current_frame_index": 2, "substage_completed_units": 2, "substage_total_units": 4},
    )
    persisted = repository.get_active_stage_progress("progress-run")
    assert persisted is not None
    assert (persisted.completed_units, persisted.substage_completed_units) == (1, 2)
    repository.upsert_stage_progress(
        run_id="progress-run", stage=OrchestrationStage.QUALITY, status="completed",
        completed_units=3, total_units=3, unit_type="u_images_attempted", current_frame_id=None,
    )
    persisted = repository.get_active_stage_progress("progress-run")
    assert persisted is not None and persisted.substage is None
    with pytest.raises(ValueError, match="cannot decrease"):
        repository.upsert_stage_progress(
            run_id="progress-run", stage=OrchestrationStage.QUALITY, status="running",
            completed_units=0, total_units=3, unit_type="u_images_attempted", current_frame_id="u-0",
        )
    repository.reset_stage_progress_from("progress-run", OrchestrationStage.QUALITY)
    assert repository.get_active_stage_progress("progress-run") is None


def test_idempotent_create_reuses_locked_model_hash_without_new_discovery() -> None:
    class MemoryCheckpoints:
        def __init__(self) -> None:
            self.items: dict[str, RunCheckpoint] = {}

        def get(self, run_id: str) -> RunCheckpoint:
            return self.items[run_id]

        def save(self, checkpoint: RunCheckpoint) -> None:
            self.items[checkpoint.run_id] = checkpoint

    class ModelConfigResolver:
        def __init__(self) -> None:
            self.new_calls = 0
            self.existing_calls = 0

        def canonicalize_new(self, command: CreateRunCommand) -> CreateRunCommand:
            self.new_calls += 1
            return replace(command, model=replace(command.model, config_hash="locked-hash"))

        def canonicalize_existing(
            self,
            command: CreateRunCommand,
            locked_command: CreateRunCommand,
        ) -> CreateRunCommand:
            self.existing_calls += 1
            return replace(
                command,
                model=replace(command.model, config_hash=locked_command.model.config_hash),
            )

    checkpoints = MemoryCheckpoints()
    resolver = ModelConfigResolver()
    service = RunService(
        checkpoints,
        PipelineOrchestrator(checkpoints, PerceptionAdapterRegistry(), _NoStages()),
        model_config_identity_resolver=resolver,
    )

    first = service.create_run(_command(), "tester", idempotency_key="same-request")
    second = service.create_run(_command(), "tester", idempotency_key="same-request")

    assert second == first
    assert resolver.new_calls == 1
    assert resolver.existing_calls == 1
    assert checkpoints.get(first.run_id).command.model.config_hash == "locked-hash"


def test_dispatched_failure_leaves_queued_and_survives_service_recreation(tmp_path) -> None:
    database_path = tmp_path / "dispatch.sqlite"
    initialize_database(database_path)
    repository = SQLiteRunCheckpointRepository(database_path)
    service, dispatcher = _service_with_dispatcher(repository, PerceptionAdapterRegistry(), _NoStages())
    try:
        service.create_run(_command(), "tester", run_id="run-failure")
        service.start_run("run-failure", "tester", "start-key")

        _wait_for_state(service, "run-failure", RunStatus.FAILED)
        restored_repository = SQLiteRunCheckpointRepository(database_path)
        restored = restored_repository.get("run-failure")
        recreated_service = RunService(
            restored_repository,
            PipelineOrchestrator(restored_repository, PerceptionAdapterRegistry(), _NoStages()),
        )

        assert restored.failure is not None
        assert restored.failure.stage is OrchestrationStage.PERCEPTION
        assert restored.failure.message == "unknown perception adapter: detection:configured-model"
        assert restored.revision >= 2
        assert recreated_service.get_run_status("run-failure", "tester").state is RunStatus.FAILED
    finally:
        dispatcher.shutdown()


def test_start_endpoint_returns_before_blocking_pipeline_finishes(tmp_path) -> None:
    database_path = tmp_path / "api.sqlite"
    initialize_database(database_path)
    stages = _BlockingStages()
    service, dispatcher = _service_with_dispatcher(
        SQLiteRunCheckpointRepository(database_path),
        PerceptionAdapterRegistry((_Perception(),)),
        stages,
    )
    services = SimpleNamespace(run_service=service, ingestion_service=object(), dispatcher=dispatcher)
    app = create_app(application_services=services)
    payload = {
        "name": "api dispatch",
        "dataset_id": "dataset-1",
        "model": {
            "model_version": "v1", "device": "CPU", "batch_size": 1,
            "perception_task": "detection", "model_id": "configured-model", "model_family": "test",
        },
        "encoder": {"encoder_name": "test-encoder", "encoder_version": "v1", "dimension": 2, "normalized": True},
        "privacy": {"mode": "PUBLIC_DATA", "fail_closed": True},
        "selection": {
            "strategy": "hybrid", "top_k": 1, "seed": 1, "config_version": "selection-v1",
            "weights": {"uncertainty": 1, "novelty": 0, "rarity": 0, "quality": 0},
            "constraints": {},
        },
    }
    headers = {"Idempotency-Key": "create-key", "X-Actor-Id": "tester"}

    with TestClient(app) as client:
        created = client.post("/api/runs", json=payload, headers=headers)
        assert created.status_code == 200
        started_at = time.monotonic()
        started = client.post(
            f"/api/runs/{created.json()['run_id']}/start",
            headers={**headers, "Idempotency-Key": "start-key"},
        )
        elapsed = time.monotonic() - started_at

        assert started.status_code == 200
        assert elapsed < 0.5
        assert stages.started.wait(timeout=1)
        assert service.get_run_status(created.json()["run_id"], "tester").state is RunStatus.RUNNING
        stages.release.set()
        _wait_for_state(service, created.json()["run_id"], RunStatus.COMPLETED)
