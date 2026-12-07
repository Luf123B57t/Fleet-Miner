"""Offline end-to-end pipeline integration tests.

Covers index through artifact/report orchestration using tiny local
fixtures, injected adapters, no API keys, no network, and no model
downloads.

Ties together, through the REAL application layer (not a re-implementation):

  RunService.create_run/start_run/execute_run
    -> PipelineOrchestrator, stages injected by this test
    -> EmbeddingExtractor with a deterministic CPU stand-in encoder
    -> HybridSelectionEngine
    -> orchestrator.CanonicalPersistenceStage writing through an
       in-memory AIOutputRepository stand-in (no SQLite)
    -> PipelineArtifactService / PipelineArtifactWriter exporting
       the persisted run to JSONL/CSV and reading it back

Only the INDEX/QUALITY/PERCEPTION/EMBEDDING/SCORING/SELECTION stage bodies
are "injected adapters" (this test's own glue, per the module docstring);
PERSISTENCE reuses the real ``CanonicalPersistenceStage`` from
``application/orchestrator.py`` unmodified, and artifact export reuses the
real artifact service unmodified.

Known limitation: this
is still not the *production* wiring — ``application/bootstrap.py`` itself
has no real worker (``_WorkerStagesUnavailable``). This test proves the
pieces compose correctly end-to-end when wired together, which is exactly
the gap that leaves open; it does not claim the wiring here is what
production actually runs.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest
from PIL import Image

from fleet_miner.application.artifact_service import PipelineArtifactService
from fleet_miner.application.orchestrator import (
    CanonicalPersistenceStage,
    OrchestrationStage,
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
from fleet_miner.application.run_service import RunService
from fleet_miner.domain.enums import (
    BBoxFormat,
    BBoxUnit,
    PerceptionTask,
    ProcessingStatus,
    RunStatus,
    SelectionStrategy,
    UncertaintyStatus,
)
from fleet_miner.domain.models import (
    CanonicalAIOutput,
    DetectionOutput,
    FrameRecord,
    PredictionRecord,
    ProcessingError,
    ProvenanceModel,
    ScoreComponent,
    UncertaintyResult,
)
from fleet_miner.inference.embedding import EmbeddingExtractor, EncoderMetadata
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapterRegistry
from fleet_miner.selection.hybrid import HybridSelectionEngine, SelectionCandidate
from fleet_miner.storage.artifacts import PipelineArtifactWriter

RUN_ID = "run-t029-offline-pipeline"
DATASET_ID = "sprint3-offline-pipeline-fixture"
MODEL_ID = "fixture-detector"
ENCODER_NAME = "fixture-deterministic-encoder"


class InMemoryCheckpointRepository:
    """Same minimal shape already verified in test_orchestrator_retry_checkpoint.py."""

    def __init__(self) -> None:
        self._items: dict[str, RunCheckpoint] = {}

    def get(self, run_id: str) -> RunCheckpoint:
        return self._items[run_id]

    def save(self, checkpoint: RunCheckpoint) -> None:
        self._items[checkpoint.run_id] = checkpoint


class InMemoryAIOutputRepository:
    """Stands in for the real SQLite-backed ``storage.repositories.AIOutputRepository``.

    Only implements ``save_ai_output`` (what ``CanonicalPersistenceStage``
    calls) and ``list_selected_outputs`` (what ``PipelineArtifactService``
    calls) — no direct SQL anywhere.
    """

    def __init__(self) -> None:
        self._records: list[dict[str, object]] = []

    def save_ai_output(self, record: dict[str, object]) -> int:
        self._records.append(record)
        return len(self._records)

    def list_selected_outputs(self, run_id: str) -> list[dict[str, object]]:
        return [r for r in self._records if r["provenance"]["run_id"] == run_id]


class FixtureDetectionAdapter:
    """Real ``PerceptionAdapter``: predicts a deterministic detection per frame."""

    task_type = PerceptionTask.DETECTION
    model_id = MODEL_ID
    model_family = "FIXTURE"
    model_version = "1.0"
    checkpoint_ref = None

    @property
    def capabilities(self) -> DetectionCapabilities:
        return DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=True,
            class_probabilities_available=False,
            tta_compatible=False,
        )

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        return DetectionOutput(
            task_type=PerceptionTask.DETECTION,
            instances=[
                PredictionRecord(
                    class_id=0,
                    class_name="fixture-class",
                    confidence=0.9,
                    bbox=(0.1, 0.1, 0.4, 0.4),
                    bbox_format=BBoxFormat.XYXY,
                    bbox_unit=BBoxUnit.NORMALIZED,
                )
            ],
        )


class DeterministicHashEncoderBackend:
    """CPU-only, no-network stand-in for a real pretrained encoder — same
    reusable CPU-only pattern so embedding really
    runs through ``EmbeddingExtractor`` unmodified."""

    def __init__(self, dimension: int = 8) -> None:
        self._dimension = dimension
        self.metadata = EncoderMetadata(
            encoder_name=ENCODER_NAME,
            encoder_version="1.0.0",
            config_hash="offline-pipeline-fixture",
            expected_dimension=dimension,
        )

    def encode_batch(self, images: list[Image.Image]) -> list[list[float]]:
        return [self._encode_one(image) for image in images]

    def _encode_one(self, image: Image.Image) -> list[float]:
        digest = hashlib.sha256(image.tobytes()).digest()
        values: list[float] = []
        while len(values) < self._dimension:
            digest = hashlib.sha256(digest).digest()
            values.extend(byte / 255.0 for byte in digest)
        return values[: self._dimension]


def _make_frame(index: int) -> FrameRecord:
    frame_id = f"frame-{index:03d}"
    return FrameRecord(
        dataset_id=DATASET_ID,
        frame_id=frame_id,
        native_id=frame_id,
        image_uri=f"synthetic://{frame_id}.jpg",
        scene="scene-a",
        timestamp=index * 100_000,
    )


def _make_image(index: int) -> Image.Image:
    return Image.new("RGB", (8, 8), color=(index * 10 % 256, 50, 100))


class OfflinePipelineStages:
    """Injected-adapter ``PipelineStages`` for this test only.

    ``index``/``quality``/``perception``/``embedding``/``scoring``/``selection``
    are this test's own glue (per the module docstring: "injected adapters").
    ``persist`` is intentionally NOT overridden here — the test wires the
    real ``CanonicalPersistenceStage`` in directly, see ``_orchestrator``.
    """

    def __init__(self, frame_count: int = 3) -> None:
        self._frame_count = frame_count
        self.calls: list[str] = []
        self._frames = [_make_frame(i) for i in range(frame_count)]
        self._images = {frame.frame_id: _make_image(i) for i, frame in enumerate(self._frames)}
        self._extractor = EmbeddingExtractor(
            DeterministicHashEncoderBackend(),
            image_loader=lambda frame: self._images[frame.frame_id],
        )

    def index(self, context) -> dict[str, object]:
        self.calls.append("index")
        return {
            "total_frames": len(self._frames),
            "processed_frames": len(self._frames),
            "frames": self._frames,
        }

    def quality(self, context) -> dict[str, object]:
        self.calls.append("quality")
        return {}

    def perception(self, context) -> dict[str, object]:
        self.calls.append("perception")
        predictions = {frame.frame_id: context.perception.predict(frame) for frame in self._frames}
        return {"predictions": predictions}

    def embedding(self, context) -> dict[str, object]:
        self.calls.append("embedding")
        embeddings = self._extractor.encode_batch(self._frames)
        return {"embeddings": {e.frame_id: e for e in embeddings}}

    def scoring(self, context) -> dict[str, object]:
        self.calls.append("scoring")
        # Real UncertaintyResult objects (real Pydantic validation), built
        # directly rather than via a full LIUS/calibration setup — capability
        # routing and UNCALIBRATED/ERROR behavior already have dedicated
        # coverage in test_uncertainty_router_capability.py and
        # test_model_risk_estimate_contract.py; this stage's job is proving
        # orchestration composes, not re-testing that math.
        scores = {
            frame.frame_id: UncertaintyResult(
                task_type=PerceptionTask.DETECTION,
                method="lius",
                status=UncertaintyStatus.OK,
                frame_score_raw=0.3 + 0.1 * i,
                frame_score_normalized=0.3 + 0.1 * i,
            )
            for i, frame in enumerate(self._frames)
        }
        return {"uncertainty": scores}

    def selection(self, context) -> dict[str, object]:
        self.calls.append("selection")
        embeddings = context.completed[OrchestrationStage.EMBEDDING]["embeddings"]
        uncertainties = context.completed[OrchestrationStage.SCORING]["uncertainty"]
        predictions = context.completed[OrchestrationStage.PERCEPTION]["predictions"]

        candidates = tuple(
            SelectionCandidate(
                frame=frame,
                embedding=embeddings[frame.frame_id],
                uncertainty=uncertainties[frame.frame_id],
            )
            for frame in self._frames
        )
        config = SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=2,
            seed=7,
            config_version="fleet-miner-run/1.0",
            weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
            constraints=SelectionConstraintsCommand(),
        )
        batch = HybridSelectionEngine().select(candidates, config)

        records: list[dict[str, object]] = []
        now = datetime.now(timezone.utc)
        for decision in batch.decisions:
            if not decision.selection.selected:
                continue
            frame = next(f for f in self._frames if f.frame_id == decision.frame_id)
            output = CanonicalAIOutput(
                provenance=ProvenanceModel(
                    schema_version="2.0.0",
                    run_id=context.run_id,
                    config_version="fleet-miner-run/1.0",
                    model_name=MODEL_ID,
                    model_version="1.0",
                    model_id=MODEL_ID,
                    model_family="FIXTURE",
                    encoder_name=ENCODER_NAME,
                    encoder_version="1.0.0",
                    processed_at=now,
                ),
                frame=frame,
                perception_output=predictions[frame.frame_id],
                predictions=predictions[frame.frame_id].instances,
                uncertainty_result=uncertainties[frame.frame_id],
                embedding=embeddings[frame.frame_id].to_record(f"synthetic://{frame.frame_id}.embedding.npy"),
                selection=decision.selection,
                processing=ProcessingError(status=ProcessingStatus.SUCCESS),
            )
            records.append(output.model_dump(mode="json"))
        return {"records": records, "selected_frame_ids": batch.selected_frame_ids}


def _command() -> CreateRunCommand:
    return CreateRunCommand(
        name="t029-offline-pipeline-run",
        dataset_id=DATASET_ID,
        model=ModelConfigCommand(
            model_version="1.0",
            device="CPU",
            batch_size=1,
            perception_task=PerceptionTask.DETECTION,
            model_id=MODEL_ID,
            model_family="FIXTURE",
        ),
        encoder=EncoderConfigCommand(encoder_name=ENCODER_NAME, encoder_version="1.0.0", dimension=8, normalized=True),
        quality=QualityConfigCommand(),
        privacy=PrivacyConfigCommand(mode="PUBLIC_DATA", fail_closed=True),
        selection=SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID,
            top_k=2,
            seed=7,
            config_version="fleet-miner-run/1.0",
            weights=SelectionWeightsCommand(uncertainty=1.0, novelty=0.0, rarity=0.0, quality=0.0),
            constraints=SelectionConstraintsCommand(),
        ),
    )


def _registry() -> PerceptionAdapterRegistry:
    return PerceptionAdapterRegistry([FixtureDetectionAdapter()])


def test_offline_pipeline_reaches_completed_and_persists_selected_frames() -> None:
    repository = InMemoryCheckpointRepository()
    outputs = InMemoryAIOutputRepository()
    stages = OfflinePipelineStages(frame_count=3)
    stages.persist = CanonicalPersistenceStage(outputs).persist  # reuse the real persistence stage
    orchestrator = PipelineOrchestrator(repository, _registry(), stages)
    service = RunService(repository, orchestrator)

    run = service.create_run(_command(), actor_id="tester", run_id=RUN_ID)
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")
    status = service.execute_run(run.run_id)

    assert status.state == RunStatus.COMPLETED
    assert stages.calls == ["index", "quality", "perception", "embedding", "scoring", "selection"]

    checkpoint = repository.get(RUN_ID)
    selection_output = checkpoint.stage_data[OrchestrationStage.SELECTION]
    assert len(selection_output["selected_frame_ids"]) == 2  # top_k=2 out of 3 candidates

    persisted = outputs.list_selected_outputs(RUN_ID)
    assert len(persisted) == 2
    for record in persisted:
        # Round-trips through the real Pydantic contract, proving the record
        # this test built is a genuinely valid CanonicalAIOutput, not just a
        # dict that happens to satisfy this test's own assertions.
        CanonicalAIOutput.model_validate(record)


def test_offline_pipeline_output_exports_through_the_real_artifact_writer(tmp_path) -> None:
    repository = InMemoryCheckpointRepository()
    outputs = InMemoryAIOutputRepository()
    stages = OfflinePipelineStages(frame_count=3)
    stages.persist = CanonicalPersistenceStage(outputs).persist
    orchestrator = PipelineOrchestrator(repository, _registry(), stages)
    service = RunService(repository, orchestrator)

    run = service.create_run(_command(), actor_id="tester", run_id=RUN_ID)
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")
    service.execute_run(run.run_id)

    writer = PipelineArtifactWriter(workspace=tmp_path)
    artifact_service = PipelineArtifactService(outputs, writer)
    result = artifact_service.create_for_run(RUN_ID)

    assert result.record_count == 2
    read_back = writer.read_jsonl(result.jsonl_path)
    assert {record.frame.frame_id for record in read_back} == set(
        repository.get(RUN_ID).stage_data[OrchestrationStage.SELECTION]["selected_frame_ids"]
    )


def test_offline_pipeline_fails_closed_when_perception_stage_raises() -> None:
    """A perception-stage exception must fail the run durably, not silently
    skip to selection with partial data (no silent fallback, same rule as
    the checkpoint-recovery suite)."""

    class BrokenPerceptionStages(OfflinePipelineStages):
        def perception(self, context) -> dict[str, object]:
            self.calls.append("perception")
            raise RuntimeError("simulated perception backend crash")

    repository = InMemoryCheckpointRepository()
    outputs = InMemoryAIOutputRepository()
    stages = BrokenPerceptionStages(frame_count=2)
    stages.persist = CanonicalPersistenceStage(outputs).persist
    orchestrator = PipelineOrchestrator(repository, _registry(), stages)
    service = RunService(repository, orchestrator)

    run = service.create_run(_command(), actor_id="tester", run_id="run-t029-offline-pipeline-broken")
    service.start_run(run.run_id, actor_id="tester", idempotency_key="start-1")

    with pytest.raises(Exception):
        service.execute_run(run.run_id)

    status = service.get_run_status(run.run_id, actor_id="tester")
    assert status.state == RunStatus.FAILED
    assert status.failed_stage == OrchestrationStage.PERCEPTION.value
    assert outputs.list_selected_outputs(run.run_id) == []
