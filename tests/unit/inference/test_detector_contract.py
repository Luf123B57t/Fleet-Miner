"""Architecture tests for the task-aware perception boundary and legacy detector facade."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError, fields

import pytest

from fleet_miner.application.ports import CreateRunCommand, ModelConfigCommand
from fleet_miner.domain.enums import (
    BBoxFormat,
    BBoxUnit,
    CameraChannel,
    DepthType,
    PerceptionTask,
)
from fleet_miner.domain.models import DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.detector import (
    DetectorAdapter,
    DetectorRegistry,
    DetectorResolutionError,
    YOLO11sAdapter,
    YOLO11sPerceptionAdapter,
)
from fleet_miner.inference.models import (
    DepthCapabilities,
    DetectionCapabilities,
    DetectionSuppressionMode,
    SegmentationCapabilities,
)
from fleet_miner.inference.perception import PerceptionAdapter, PerceptionAdapterRegistry


class FakeDetectorAdapter:
    detector_id = "fake-detector"
    model_version = "test-1"
    checkpoint_ref = "memory://fake-detector/test-1"

    def predict(self, _frame: FrameRecord) -> tuple[PredictionRecord, ...]:
        return (
            PredictionRecord(
                class_id=1,
                class_name="vehicle",
                confidence=0.9,
                bbox=(1, 2, 30, 40),
                bbox_format=BBoxFormat.XYXY,
                bbox_unit=BBoxUnit.PIXEL,
            ),
        )


class FakePerceptionAdapter:
    task_type = PerceptionTask.DETECTION
    model_id = "generic-detector"
    model_family = "DETR"
    model_version = "test-1"
    checkpoint_ref = None
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )

    def predict(self, _frame: FrameRecord) -> DetectionOutput:
        return DetectionOutput(task_type=PerceptionTask.DETECTION)


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-1",
        frame_id="frame-1",
        native_id="native-frame-1",
        scene="scene-1",
        sample_id="sample-1",
        timestamp=1_000_000,
        camera_channel=CameraChannel.FRONT,
        image_uri="file:///frame-1.jpg",
    )


def test_fake_detector_uses_legacy_facade_and_canonical_predictions() -> None:
    adapter = FakeDetectorAdapter()

    assert isinstance(adapter, DetectorAdapter)
    prediction = adapter.predict(_frame())[0]
    assert isinstance(prediction, PredictionRecord)
    assert prediction.class_name == "vehicle"
    assert prediction.bbox == (1, 2, 30, 40)


def test_detector_registry_resolves_legacy_compatibility_adapter() -> None:
    adapter = FakeDetectorAdapter()
    registry = DetectorRegistry([adapter])

    assert registry.resolve("fake-detector") is adapter
    with pytest.raises(DetectorResolutionError, match="unknown detector_id"):
        registry.resolve("yolo11s")


def test_run_config_carries_task_aware_model_metadata_and_optional_legacy_aliases() -> None:
    model = ModelConfigCommand(
        model_version="test-1",
        device="CPU",
        batch_size=1,
        perception_task=PerceptionTask.DETECTION,
        model_id="fake-detector",
        model_family="YOLO",
        checkpoint_ref="memory://fake-detector/test-1",
        detector_id="fake-detector",
    )

    assert model.perception_task is PerceptionTask.DETECTION
    assert model.model_id == "fake-detector"
    assert model.detector_id == "fake-detector"
    assert model.checkpoint_ref == "memory://fake-detector/test-1"
    assert model.uncertainty_method is None
    assert "manifest_ref" in {item.name for item in fields(CreateRunCommand)}


def test_generic_perception_registry_resolves_task_and_model_identity() -> None:
    adapter = FakePerceptionAdapter()

    assert isinstance(adapter, PerceptionAdapter)
    output = adapter.predict(_frame())
    assert isinstance(output, DetectionOutput)
    assert output.task_type is PerceptionTask.DETECTION
    assert PerceptionAdapterRegistry([adapter]).resolve(
        PerceptionTask.DETECTION, "generic-detector"
    ) is adapter


def test_yolo_v2_wrapper_exposes_canonical_identity_capabilities_and_metadata() -> None:
    legacy = YOLO11sAdapter(model_version="11.0-test", config_hash="configured-hash")
    adapter = YOLO11sPerceptionAdapter(legacy_adapter=legacy)

    assert isinstance(adapter, PerceptionAdapter)
    assert not isinstance(adapter, DetectorAdapter)
    assert adapter.task_type is PerceptionTask.DETECTION
    assert adapter.model_id == "yolo11s"
    assert adapter.model_family == "YOLO"
    assert adapter.model_version == "11.0-test"
    assert adapter.checkpoint_ref == "yolo11s.pt"
    assert adapter.metadata is legacy.metadata
    assert adapter.capabilities == DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=False,
        class_probabilities_available=False,
        tta_compatible=False,
    )

    registry = PerceptionAdapterRegistry([adapter])
    assert registry.resolve(PerceptionTask.DETECTION, "yolo11s") is adapter


def test_perception_capabilities_are_task_typed_and_immutable() -> None:
    detection = FakePerceptionAdapter.capabilities
    segmentation = SegmentationCapabilities(
        pixel_logits_available=True,
        probability_map_available=False,
    )
    depth = DepthCapabilities(
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=True,
        tta_compatible=True,
    )

    assert detection.task_type is PerceptionTask.DETECTION
    assert segmentation.task_type is PerceptionTask.SEGMENTATION
    assert depth.task_type is PerceptionTask.DEPTH
    with pytest.raises(FrozenInstanceError):
        detection.tta_compatible = False  # type: ignore[misc]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=1,  # type: ignore[arg-type]
            class_probabilities_available=True,
            tta_compatible=True,
        ),
        lambda: DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=False,
            class_probabilities_available=1,  # type: ignore[arg-type]
            tta_compatible=True,
        ),
        lambda: DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=False,
            class_probabilities_available=True,
            tta_compatible=1,  # type: ignore[arg-type]
        ),
        lambda: SegmentationCapabilities(
            pixel_logits_available=1,  # type: ignore[arg-type]
            probability_map_available=True,
        ),
        lambda: SegmentationCapabilities(
            pixel_logits_available=True,
            probability_map_available=0,  # type: ignore[arg-type]
        ),
        lambda: DepthCapabilities(
            depth_types=frozenset({DepthType.RELATIVE}),
            valid_mask_available=1,  # type: ignore[arg-type]
            tta_compatible=True,
        ),
        lambda: DepthCapabilities(
            depth_types=frozenset({DepthType.RELATIVE}),
            valid_mask_available=True,
            tta_compatible=1,  # type: ignore[arg-type]
        ),
    ],
)
def test_perception_capabilities_require_strict_boolean_flags(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(TypeError, match="must be a bool"):
        factory()


def test_detection_capabilities_reject_invalid_suppression_contract() -> None:
    with pytest.raises(TypeError, match="DetectionSuppressionMode"):
        DetectionCapabilities(
            suppression_mode="nms_based",  # type: ignore[arg-type]
            pre_nms_output_available=False,
            class_probabilities_available=True,
            tta_compatible=True,
        )
    with pytest.raises(ValueError, match="NMS-free"):
        DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_FREE,
            pre_nms_output_available=True,
            class_probabilities_available=True,
            tta_compatible=True,
        )


def test_segmentation_capabilities_require_dense_probability_signal() -> None:
    with pytest.raises(ValueError, match="pixel logits or a probability map"):
        SegmentationCapabilities(
            pixel_logits_available=False,
            probability_map_available=False,
        )


@pytest.mark.parametrize(
    "depth_types, error_type, message",
    [
        (set({DepthType.RELATIVE}), TypeError, "frozenset"),
        (frozenset(), ValueError, "must not be empty"),
        (frozenset({"relative"}), TypeError, "DepthType"),
    ],
)
def test_depth_capabilities_require_typed_non_empty_frozenset(
    depth_types: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        DepthCapabilities(
            depth_types=depth_types,  # type: ignore[arg-type]
            valid_mask_available=False,
            tta_compatible=True,
        )


def test_runtime_perception_protocol_requires_capabilities() -> None:
    class MissingCapabilitiesAdapter:
        task_type = PerceptionTask.DETECTION
        model_id = "missing-capabilities"
        model_family = "generic"
        model_version = "test-1"
        checkpoint_ref = None

        def predict(self, _frame: FrameRecord) -> DetectionOutput:
            return DetectionOutput(task_type=PerceptionTask.DETECTION)

    assert not isinstance(MissingCapabilitiesAdapter(), PerceptionAdapter)


def test_perception_registry_rejects_untyped_or_mismatched_capabilities() -> None:
    class UntypedCapabilitiesAdapter(FakePerceptionAdapter):
        capabilities = {"tta_compatible": True}

    class MismatchedCapabilitiesAdapter(FakePerceptionAdapter):
        capabilities = SegmentationCapabilities(
            pixel_logits_available=False,
            probability_map_available=True,
        )

    with pytest.raises(TypeError, match="typed perception capability"):
        PerceptionAdapterRegistry([UntypedCapabilitiesAdapter()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="does not match adapter task"):
        PerceptionAdapterRegistry([MismatchedCapabilitiesAdapter()])  # type: ignore[list-item]


def test_perception_registry_preserves_duplicate_registration_behavior() -> None:
    registry = PerceptionAdapterRegistry([FakePerceptionAdapter()])

    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakePerceptionAdapter())
