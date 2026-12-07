"""Retry coverage using entirely local fake adapters and persistence."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from fleet_miner.application.artifact_service import PipelineArtifactService
from fleet_miner.application.orchestrator import (
    CanonicalPersistenceStage,
    OrchestrationStage,
    PipelineContext,
    PipelineExecutionError,
    PipelineOrchestrator,
    RunCheckpoint,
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
from fleet_miner.application.production_services import (
    ProductionFrameScore,
    ProductionScoringResult,
    ProductionSelectionService,
)
from fleet_miner.application.run_service import RepositoryRunMetadataPersistence, RunService
from fleet_miner.domain.enums import DepthType, PerceptionTask, RunStatus, SelectionStrategy, UncertaintyStatus
from fleet_miner.domain.models import (
    ArtifactReference,
    DepthOutput,
    DetectionOutput,
    FrameRecord,
    ScoreComponent,
    SegmentationOutput,
    UncertaintyResult,
)
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.scoring.guide_like import GuideLikeScore
from fleet_miner.selection.hybrid import SelectionCandidate
from fleet_miner.selection.random import RandomSelectionEngine
from fleet_miner.storage.artifacts import PipelineArtifactWriter
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    DatasetRepository,
    RunRepository,
    StorageConflictError,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/ai_output_valid.json"


class MemoryRuns:
    def __init__(self) -> None:
        self.items: dict[str, RunCheckpoint] = {}

    def get(self, run_id: str) -> RunCheckpoint:
        return self.items[run_id]

    def save(self, checkpoint: RunCheckpoint) -> None:
        self.items[checkpoint.run_id] = checkpoint


class FakePerception:
    task_type = PerceptionTask.DETECTION
    model_id = "configured-model"
    model_family = "test-family"
    model_version = "model-v7"
    checkpoint_ref = "memory://checkpoint"
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )

    def __init__(self) -> None:
        self.frames: list[FrameRecord] = []

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        self.frames.append(frame)
        return DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[])


class FakeStages:
    def __init__(self, *, fail_scoring_once: bool = False) -> None:
        self.calls: list[str] = []
        self.contexts: list[PipelineContext] = []
        self.fail_scoring_once = fail_scoring_once
        self.outputs: dict[tuple[str, str, str], object] = {}

    def _call(self, name: str, context: PipelineContext) -> dict[str, object]:
        self.calls.append(name)
        self.contexts.append(context)
        if name == "scoring" and self.fail_scoring_once:
            self.fail_scoring_once = False
            raise RuntimeError("risk scorer unavailable")
        if name == "perception":
            context.perception.predict(_frame("frame-1"))
        if name == "persist":
            # This is the public canonical identity used by AIOutputRepository.
            self.outputs.setdefault((context.run_id, context.command.dataset_id, "frame-1"), object())
            return {"total_frames": 1, "processed_frames": 1}
        return {"total_frames": 1}

    def index(self, context: PipelineContext) -> object: return self._call("index", context)
    def quality(self, context: PipelineContext) -> object: return self._call("quality", context)
    def perception(self, context: PipelineContext) -> object: return self._call("perception", context)
    def embedding(self, context: PipelineContext) -> object: return self._call("embedding", context)
    def scoring(self, context: PipelineContext) -> object: return self._call("scoring", context)
    def selection(self, context: PipelineContext) -> object: return self._call("selection", context)
    def persist(self, context: PipelineContext) -> object: return self._call("persist", context)


def _frame(frame_id: str) -> FrameRecord:
    return FrameRecord(dataset_id="dataset-1", frame_id=frame_id, native_id=frame_id, image_uri=f"memory://{frame_id}")


def _command() -> CreateRunCommand:
    return CreateRunCommand(
        name="retry test", dataset_id="dataset-1",
        model=ModelConfigCommand(model_version="model-v7", device="CPU", batch_size=1, perception_task=PerceptionTask.DETECTION, model_id="configured-model", detector_id="legacy-detector-alias", model_family="test-family", checkpoint_ref="memory://checkpoint", config_hash="model-config-hash", uncertainty_method="tta_detection_disagreement"),
        encoder=EncoderConfigCommand(encoder_name="fake-encoder", encoder_version="v2", dimension=2, normalized=True),
        quality=QualityConfigCommand(), privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(strategy=SelectionStrategy.HYBRID, top_k=1, seed=19, config_version="selection-v1", weights=SelectionWeightsCommand(uncertainty=1, novelty=0, rarity=0, quality=0), constraints=SelectionConstraintsCommand()),
    )


def _task_prediction(task: PerceptionTask):
    if task is PerceptionTask.DETECTION:
        return DetectionOutput(task_type=task, instances=[])
    if task is PerceptionTask.SEGMENTATION:
        return SegmentationOutput(
            task_type=task,
            mask_ref=ArtifactReference(uri="memory://mask", artifact_type="segmentation_mask", format="npy"),
            probability_map_ref=ArtifactReference(
                uri="memory://probabilities",
                artifact_type="segmentation_probabilities",
                format="npy",
            ),
            height=2,
            width=2,
        )
    return DepthOutput(
        task_type=task,
        depth_map_ref=ArtifactReference(uri="memory://depth", artifact_type="depth_map", format="npy"),
        depth_type=DepthType.RELATIVE,
        height=2,
        width=2,
    )


@pytest.mark.parametrize("task", tuple(PerceptionTask))
def test_production_selection_keeps_run_identity_separate_from_selection_identity(task: PerceptionTask) -> None:
    command = replace(
        _command(),
        model=replace(_command().model, perception_task=task),
    )
    frame = _frame("identity-frame")
    prediction = _task_prediction(task)
    embedding = EmbeddingResult(
        dataset_id=frame.dataset_id,
        frame_id=frame.frame_id,
        vector=(1.0, 0.0),
        metadata=EncoderMetadata("fake-encoder", "v2", "fixture", expected_dimension=2),
    )
    uncertainty = UncertaintyResult(
        task_type=task,
        method="fixture-method",
        status=UncertaintyStatus.OK,
        frame_score_raw=0.5,
        frame_score_normalized=0.5,
    )
    score = ProductionScoringResult(
        frames=(
            ProductionFrameScore(
                frame=frame,
                prediction=prediction,
                embedding=embedding,
                uncertainty=uncertainty,
                novelty=ScoreComponent(raw=0.2, normalized=0.2, method="novelty"),
                rarity=ScoreComponent(raw=0.3, normalized=0.3, method="rarity"),
                quality=None,
            ),
        ),
    )
    selected = ProductionSelectionService()(PipelineContext("identity-run", command, FakePerception(), {}), score)
    record = selected["records"][0]

    assert record.provenance.config_version == command.schema_version
    assert selected["selection"].config_version == command.selection.config_version


def test_production_random_selection_ignores_lius_rescue_membership() -> None:
    command = replace(_command(), selection=replace(
        _command().selection, strategy=SelectionStrategy.RANDOM, top_k=2, seed=42, config_version="random-v1",
    ))
    frames = tuple(_frame(frame_id) for frame_id in ("frame-a", "frame-b", "rescue-frame"))
    regular = UncertaintyResult(
        task_type=PerceptionTask.DETECTION, method="lius", status=UncertaintyStatus.OK,
        frame_score_raw=.9, frame_score_normalized=.9,
    )
    rescue = UncertaintyResult(
        task_type=PerceptionTask.DETECTION, method="lius", status=UncertaintyStatus.UNCALIBRATED,
        components={"diagnostic_code": "lius_class_calibration_unavailable"},
    )
    scoring = ProductionScoringResult(frames=tuple(
        ProductionFrameScore(
            frame=frame, prediction=DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[]), embedding=None,
            uncertainty=rescue if frame.frame_id == "rescue-frame" else regular,
            novelty=ScoreComponent(raw=.9, normalized=.9, method="novelty"), rarity=ScoreComponent(raw=.9, normalized=.9, method="rarity"), quality=None,
            guide_like=GuideLikeScore(frame.frame_id, 1.0, 1.0, 1.0, (99,), "guide-v1") if frame.frame_id == "rescue-frame" else None,
        )
        for frame in frames
    ))
    expected = RandomSelectionEngine().select(
        tuple(SelectionCandidate(frame=frame) for frame in frames), command.selection,
    ).selected_frame_ids

    result = ProductionSelectionService()(PipelineContext("random-run", command, FakePerception(), {}), scoring)
    batch = result["selection"]

    assert batch.selected_frame_ids == expected
    assert all(item.selection.selection_route == "RANDOM_UNIFORM" and not item.selection.rare_case_used for item in batch.decisions)


def _service(stages: FakeStages) -> tuple[RunService, MemoryRuns, FakePerception]:
    runs = MemoryRuns()
    perception = FakePerception()
    orchestrator = PipelineOrchestrator(runs, PerceptionAdapterRegistry((perception,)), stages)
    return RunService(runs, orchestrator), runs, perception


def test_config_identity_reaches_perception_boundary_without_detector_implementation() -> None:
    stages = FakeStages()
    service, _, perception = _service(stages)
    run = service.create_run(_command(), "tester", run_id="run-1")
    first = service.start_run(run.run_id, "tester", "start-key")
    assert service.start_run(run.run_id, "tester", "start-key") == first

    status = service.execute_run(run.run_id)

    assert status.state is RunStatus.COMPLETED
    assert perception.frames[0].frame_id == "frame-1"
    boundary = stages.contexts[0].command.model
    assert boundary.model_id == "configured-model"
    assert boundary.detector_id == "legacy-detector-alias"
    assert boundary.model_family == "test-family"
    assert boundary.model_version == "model-v7"
    assert boundary.checkpoint_ref == "memory://checkpoint"
    assert "ultralytics" not in inspect.getsource(PipelineOrchestrator)


def test_failure_records_stage_and_retry_resumes_without_duplicate_output_identity() -> None:
    stages = FakeStages(fail_scoring_once=True)
    service, runs, _ = _service(stages)
    service.create_run(_command(), "tester", run_id="run-2")
    service.start_run("run-2", "tester", "start-key")

    with pytest.raises(PipelineExecutionError, match="SCORING"):
        service.execute_run("run-2")

    failed = runs.get("run-2")
    assert failed.state is RunStatus.FAILED
    assert failed.failure is not None and failed.failure.stage is OrchestrationStage.SCORING
    failed_status = service.get_run_status("run-2", "tester")
    assert failed_status.failed_stage == "SCORING"
    assert failed_status.retryable is True
    assert failed.completed_stages == tuple(OrchestrationStage)[:4]
    preserved_index = failed.stage_data[OrchestrationStage.INGESTION]

    service.retry_run("run-2", "tester", "retry-key", from_stage="SCORING")
    status = service.execute_run("run-2")

    assert status.state is RunStatus.COMPLETED
    assert runs.get("run-2").stage_data[OrchestrationStage.INGESTION] == preserved_index
    assert stages.calls == ["index", "quality", "perception", "embedding", "scoring", "scoring", "selection", "persist"]
    assert len(stages.outputs) == 1


def test_existing_repositories_persist_reproducibility_and_canonical_outputs(tmp_path: Path) -> None:
    database_path = tmp_path / "pipeline.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        DatasetRepository(connection).create_dataset("dataset-1", "Dataset", "file:///dataset-1")
        memory = MemoryRuns()
        perception = FakePerception()
        service = RunService(
            memory,
            PipelineOrchestrator(memory, PerceptionAdapterRegistry((perception,)), FakeStages()),
            RepositoryRunMetadataPersistence(RunRepository(connection)),
        )
        command = _command()
        service.create_run(command, "tester", run_id="run-db")

        run = RunRepository(connection).get_run("run-db")
        config = RunRepository(connection).get_run_config(run["config_id"])
        perception_config = RunRepository(connection).get_perception_config("run-db")
        assert run is not None and config is not None and perception_config is not None
        persisted_config = json.loads(config["config_json"])
        assert persisted_config["model"]["model_id"] == command.model.model_id
        assert persisted_config["model"]["detector_id"] == command.model.detector_id
        assert persisted_config["encoder"]["encoder_name"] == command.encoder.encoder_name
        assert persisted_config["selection"]["top_k"] == command.selection.top_k
        assert perception_config["model_family"] == command.model.model_family

        record = json.loads(FIXTURE.read_text(encoding="utf-8"))
        record["provenance"].update(
            {
                "run_id": "run-db",
                "config_version": command.schema_version,
                "model_name": command.model.model_id,
                "model_id": command.model.model_id,
                "model_family": command.model.model_family,
                "model_version": command.model.model_version,
                "checkpoint_ref": command.model.checkpoint_ref,
                "config_hash": command.model.config_hash,
                "encoder_name": command.encoder.encoder_name,
                "encoder_version": command.encoder.encoder_version,
            }
        )
        record["frame"]["dataset_id"] = command.dataset_id
        context = PipelineContext(
            "run-db",
            command,
            perception,
            {OrchestrationStage.SELECTION: (record,)},
        )
        persistence = CanonicalPersistenceStage(AIOutputRepository(connection))
        first = persistence.persist(context)
        second = persistence.persist(context)

        assert first["persisted_run_frame_ids"] == second["persisted_run_frame_ids"]
        assert connection.execute("SELECT COUNT(*) FROM run_frames").fetchone()[0] == 1
        assert AIOutputRepository(connection).get_ai_output(
            "run-db", command.dataset_id, record["frame"]["frame_id"]
        ) is not None
    finally:
        close_database(connection)


def test_production_selection_persists_locked_perception_identity_and_retries_idempotently(tmp_path: Path) -> None:
    database_path = tmp_path / "production-identity.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        DatasetRepository(connection).create_dataset("dataset-1", "Dataset", "file:///dataset-1")
        command = _command()
        runs = MemoryRuns()
        metadata = RepositoryRunMetadataPersistence(RunRepository(connection))
        service = RunService(
            runs,
            PipelineOrchestrator(runs, PerceptionAdapterRegistry(), FakeStages()),
            metadata,
        )
        service.create_run(command, "tester", run_id="production-identity")
        persisted_identity = RunRepository(connection).get_perception_config("production-identity")
        assert persisted_identity is not None
        assert persisted_identity["config_version"] == command.schema_version

        frame = _frame("identity-frame")
        score = ProductionScoringResult(
            frames=(
                ProductionFrameScore(
                    frame=frame,
                    prediction=DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[]),
                    embedding=EmbeddingResult(
                        dataset_id=frame.dataset_id,
                        frame_id=frame.frame_id,
                        vector=(1.0, 0.0),
                        metadata=EncoderMetadata("fake-encoder", "v2", "fixture", expected_dimension=2),
                    ),
                    uncertainty=UncertaintyResult(
                        task_type=PerceptionTask.DETECTION,
                        method="fixture-method",
                        status=UncertaintyStatus.OK,
                        frame_score_raw=0.5,
                        frame_score_normalized=0.5,
                    ),
                    novelty=ScoreComponent(raw=0.2, normalized=0.2, method="novelty"),
                    rarity=ScoreComponent(raw=0.3, normalized=0.3, method="rarity"),
                    quality=None,
                ),
            ),
        )
        context = PipelineContext("production-identity", command, FakePerception(), {})
        selection = ProductionSelectionService()(context, score)
        record = selection["records"][0]
        assert record.provenance.config_version == command.schema_version
        assert selection["selection"].config_version == command.selection.config_version
        assert record.selection is not None
        assert record.selection.preselection_rank == 1
        assert record.selection.preselection_pool_size == 1
        assert record.selection.selection_route == "HYBRID_CANONICAL"
        assert record.selection.rare_case_used is False

        output_repository = AIOutputRepository(connection)
        artifact_service = PipelineArtifactService(
            output_repository,
            PipelineArtifactWriter(tmp_path / "pipeline-artifacts"),
        )
        persistence = CanonicalPersistenceStage(output_repository, artifact_service)
        first = persistence.persist(PipelineContext(
            context.run_id,
            command,
            context.perception,
            {OrchestrationStage.SELECTION: selection},
        ))
        second = persistence.persist(PipelineContext(
            context.run_id,
            command,
            context.perception,
            {OrchestrationStage.SELECTION: selection},
        ))
        assert first["persisted_run_frame_ids"] == second["persisted_run_frame_ids"]
        assert connection.execute("SELECT COUNT(*) FROM run_frames").fetchone()[0] == 1
        assert first["artifact"].record_count == 1
        assert first["artifact"].schema_version == record.provenance.schema_version
        assert command.schema_version.replace("/", "-") in first["artifact"].jsonl_path.name
        assert first["artifact"].jsonl_path.exists()
        assert first["artifact"].csv_path.exists()
        assert second["artifact"].jsonl_sha256 == first["artifact"].jsonl_sha256
        assert second["artifact"].csv_sha256 == first["artifact"].csv_sha256
        persisted_selection = connection.execute(
            "SELECT rank, preselection_rank, preselection_pool_size FROM selection_results WHERE selected = 1"
        ).fetchone()
        assert tuple(persisted_selection) == (1, 1, 1)

        timestamp_changed = record.model_copy(
            update={
                "provenance": record.provenance.model_copy(
                    update={"processed_at": record.provenance.processed_at + timedelta(seconds=5)}
                )
            }
        )
        assert output_repository.save_ai_output(timestamp_changed.model_dump(mode="json")) == first["persisted_run_frame_ids"][0]

        conflicting = record.model_copy(
            update={"provenance": record.provenance.model_copy(update={"config_version": "other-run-config"})}
        )
        with pytest.raises(StorageConflictError, match="run_perception_configs.run_id"):
            AIOutputRepository(connection).save_ai_output(conflicting.model_dump(mode="json"))
    finally:
        close_database(connection)
