"""Run-scoped production perception provider coverage."""

from __future__ import annotations

import sys

import pytest

from fleet_miner.application.orchestrator import PipelineContext, PipelineOrchestrator, RunCheckpoint
from fleet_miner.application.perception_provider import ProductionPerceptionProvider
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
from fleet_miner.domain.enums import PerceptionTask, RunStatus, SelectionStrategy
from fleet_miner.domain.models import DetectionOutput, FrameRecord
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapterRegistry, PerceptionResolutionError


def _model(**overrides: object) -> ModelConfigCommand:
    values: dict[str, object] = {
        "model_version": "v1",
        "device": "CPU",
        "batch_size": 1,
        "perception_task": PerceptionTask.DETECTION,
        "model_id": "yolo11s",
        "model_family": "YOLO",
        "checkpoint_ref": "yolo11s.pt",
        "config_hash": "configured-hash",
        "confidence_threshold": 0.25,
    }
    values.update(overrides)
    return ModelConfigCommand(**values)


def _command(model: ModelConfigCommand) -> CreateRunCommand:
    return CreateRunCommand(
        name="provider test",
        dataset_id="dataset",
        model=model,
        encoder=EncoderConfigCommand("encoder", "v1", 2, True),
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


def test_yolo_provider_propagates_every_run_scoped_model_field() -> None:
    adapter = ProductionPerceptionProvider().resolve(
        _model(
            model_version="v7",
            checkpoint_ref="models/custom.pt",
            config_hash="hash-v7",
            confidence_threshold=0.61,
            device="MPS",
        )
    )
    legacy = adapter._legacy_adapter

    assert legacy.model_version == "v7"
    assert legacy.metadata.config_hash == "hash-v7"
    assert legacy.checkpoint_ref == "models/custom.pt"
    assert legacy._confidence_threshold == 0.61
    assert legacy._device == "mps"


def test_yolo_provider_creates_independent_adapters_and_keeps_default_checkpoint() -> None:
    provider = ProductionPerceptionProvider()
    first = provider.resolve(_model(model_version="v1", checkpoint_ref=None, device="CPU"))
    second = provider.resolve(_model(model_version="v2", checkpoint_ref="alternate.pt", device="CUDA"))

    assert first is not second
    assert first._legacy_adapter.checkpoint_ref == "yolo11s.pt"
    assert second._legacy_adapter.checkpoint_ref == "alternate.pt"
    assert first._legacy_adapter.model_version == "v1"
    assert second._legacy_adapter.model_version == "v2"
    assert first._legacy_adapter._device == "cpu"
    assert second._legacy_adapter._device == "cuda"


@pytest.mark.parametrize(
    "model",
    (
        _model(model_id="other"),
        _model(perception_task=PerceptionTask.SEGMENTATION),
        _model(device="AUTO"),
    ),
)
def test_yolo_provider_rejects_unsupported_run_configurations(model: ModelConfigCommand) -> None:
    with pytest.raises(PerceptionResolutionError):
        ProductionPerceptionProvider().resolve(model)


def test_yolo_provider_resolution_does_not_import_ultralytics() -> None:
    assert "ultralytics" not in sys.modules
    ProductionPerceptionProvider().resolve(_model())
    assert "ultralytics" not in sys.modules


def test_registry_only_orchestrator_behavior_remains_available() -> None:
    class MemoryCheckpoints:
        def __init__(self, checkpoint: RunCheckpoint) -> None:
            self.checkpoint = checkpoint

        def get(self, _: str) -> RunCheckpoint:
            return self.checkpoint

        def save(self, checkpoint: RunCheckpoint) -> None:
            self.checkpoint = checkpoint

    class RegistryPerception:
        task_type = PerceptionTask.DETECTION
        model_id = "registry-model"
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

    class Stages:
        def __init__(self) -> None:
            self.resolved_perception = None

        def _stage(self, context: PipelineContext) -> dict[str, int]:
            self.resolved_perception = context.perception
            return {"total_frames": 1, "processed_frames": 1}

        index = _stage
        quality = _stage
        perception = _stage
        embedding = _stage
        scoring = _stage
        selection = _stage
        persist = _stage

    model = _model(model_id="registry-model")
    checkpoints = MemoryCheckpoints(RunCheckpoint(run_id="run", command=_command(model), state=RunStatus.QUEUED))
    perception = RegistryPerception()
    stages = Stages()
    completed = PipelineOrchestrator(
        checkpoints,
        PerceptionAdapterRegistry((perception,)),
        stages,
    ).execute("run")

    assert completed.state is RunStatus.COMPLETED
    assert stages.resolved_perception is perception
