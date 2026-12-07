"""Unit tests for canonical detector output without model or network access."""

from __future__ import annotations

import builtins
from dataclasses import dataclass
from typing import Any

import pytest
from PIL import Image

from fleet_miner.data.models import FrameRecord
from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, PerceptionTask
from fleet_miner.domain.errors import OptionalDependencyMissingError
from fleet_miner.domain.models import DetectionOutput, PredictionRecord
from fleet_miner.inference.detector import (
    DetectorAdapter,
    UltralyticsYOLODetectionAdapter,
    YOLO11sAdapter,
    YOLO11sPerceptionAdapter,
    YOLODetectionPerceptionAdapter,
)
from fleet_miner.inference.models import (
    DetectionCapabilities,
    DetectionSuppressionMode,
    DetectorModelLoadError,
    DetectorOutputError,
)


@dataclass
class FakeBoxes:
    xyxy: list[list[float]]
    conf: list[float]
    cls: list[float]


@dataclass
class FakeResult:
    boxes: FakeBoxes | None
    names: dict[int, str]


class FakeModel:
    def __init__(self, results: list[FakeResult]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> list[FakeResult]:
        self.calls.append(kwargs)
        return self.results


def _frame(frame_id: str = "frame-1") -> FrameRecord:
    return FrameRecord(dataset_id="dataset-1", frame_id=frame_id, native_id=frame_id, image_uri=f"{frame_id}.jpg")


def _image_loader(_frame: FrameRecord) -> Image.Image:
    return Image.new("RGB", (8, 8), color=(127, 127, 127))


def _adapter(model: FakeModel, **kwargs: Any) -> YOLO11sAdapter:
    return YOLO11sAdapter(
        model_version="11.0-test",
        model_factory=lambda _checkpoint: model,
        image_loader=_image_loader,
        **kwargs,
    )


def _perception_adapter(model: FakeModel, **kwargs: Any) -> YOLO11sPerceptionAdapter:
    return YOLO11sPerceptionAdapter(legacy_adapter=_adapter(model, **kwargs))


def test_yolo_adapter_maps_backend_output_to_canonical_predictions() -> None:
    model = FakeModel([FakeResult(FakeBoxes([[1, 2, 30, 40]], [0.9], [1]), {1: "vehicle"})])
    adapter = _adapter(model)

    predictions = adapter.predict(_frame())

    assert isinstance(adapter, DetectorAdapter)
    assert predictions == (
        PredictionRecord(
            class_id=1,
            class_name="vehicle",
            confidence=0.9,
            bbox=(1, 2, 30, 40),
            bbox_format=BBoxFormat.XYXY,
            bbox_unit=BBoxUnit.PIXEL,
        ),
    )
    assert all(type(item) is PredictionRecord for item in predictions)
    assert model.calls[0]["verbose"] is False


def test_generic_ultralytics_adapter_preserves_dynamic_identity_and_canonical_output() -> None:
    model = FakeModel([FakeResult(FakeBoxes([[1, 2, 30, 40]], [0.9], [1]), {1: "vehicle"})])
    legacy = UltralyticsYOLODetectionAdapter(
        model_id="yolo11n",
        model_name="YOLO11n",
        model_version="yolo11n",
        checkpoint_ref="yolo11n.pt",
        model_factory=lambda _checkpoint: model,
        image_loader=_image_loader,
    )
    adapter = YOLODetectionPerceptionAdapter(
        legacy_adapter=legacy,
        capabilities=DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_BASED,
            pre_nms_output_available=False,
            class_probabilities_available=False,
            tta_compatible=False,
        ),
    )

    assert legacy.detector_id == adapter.model_id == "yolo11n"
    assert legacy.metadata.model_name == "YOLO11n"
    assert adapter.predict(_frame()).instances[0].bbox == (1, 2, 30, 40)


def test_yolo_perception_adapter_returns_canonical_detection_output() -> None:
    model = FakeModel([FakeResult(FakeBoxes([[1, 2, 30, 40]], [0.9], [1]), {1: "vehicle"})])

    output = _perception_adapter(model).predict(_frame())

    assert type(output) is DetectionOutput
    assert output.task_type is PerceptionTask.DETECTION
    assert output.instances == [
        PredictionRecord(
            class_id=1,
            class_name="vehicle",
            confidence=0.9,
            bbox=(1, 2, 30, 40),
            bbox_format=BBoxFormat.XYXY,
            bbox_unit=BBoxUnit.PIXEL,
        )
    ]
    assert all(type(item) is PredictionRecord for item in output.instances)


def test_yolo_perception_adapter_maps_empty_predictions_to_empty_instances() -> None:
    output = _perception_adapter(FakeModel([FakeResult(None, {})])).predict(_frame())

    assert output == DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[])


def test_yolo_batch_preserves_frame_order_and_empty_detections() -> None:
    model = FakeModel([
        FakeResult(FakeBoxes([[1, 2, 30, 40]], [0.9], [1]), {1: "vehicle"}),
        FakeResult(None, {}),
    ])
    adapter = _perception_adapter(model)

    outputs = adapter.predict_batch((_frame("first"), _frame("second")))

    assert [len(output.instances) for output in outputs] == [1, 0]
    assert outputs[0].instances[0].class_id == 1
    assert isinstance(model.calls[0]["source"], list)
    assert len(model.calls[0]["source"]) == 2


@pytest.mark.parametrize(
    ("boxes", "message"),
    [
        (FakeBoxes([[1, 2, 3]], [0.5], [0]), "four values"),
        (FakeBoxes([[1, 2, float("nan"), 4]], [0.5], [0]), "NaN or Inf"),
        (FakeBoxes([[1, 2, 3, 4]], [float("inf")], [0]), "NaN or Inf"),
    ],
)
def test_yolo_perception_adapter_propagates_legacy_output_validation(
    boxes: FakeBoxes,
    message: str,
) -> None:
    model = FakeModel([FakeResult(boxes, {0: "vehicle"})])

    with pytest.raises(DetectorOutputError, match=message):
        _perception_adapter(model).predict(_frame())


def test_yolo_perception_adapter_preserves_lazy_single_model_load() -> None:
    model = FakeModel([])
    loaded_checkpoints: list[str] = []

    def factory(checkpoint: str) -> FakeModel:
        loaded_checkpoints.append(checkpoint)
        return model

    legacy = YOLO11sAdapter(
        model_version="11.0-test",
        model_factory=factory,
        image_loader=_image_loader,
    )
    adapter = YOLO11sPerceptionAdapter(legacy_adapter=legacy)

    assert loaded_checkpoints == []
    assert model.calls == []

    adapter.predict(_frame())
    adapter.predict(_frame())

    assert loaded_checkpoints == ["yolo11s.pt"]
    assert len(model.calls) == 2


def test_metadata_is_traceable_and_generated_hash_is_deterministic() -> None:
    first = _adapter(FakeModel([]))
    second = _adapter(FakeModel([]))

    assert first.metadata.model_name == "YOLO11s"
    assert first.metadata.model_version == "11.0-test"
    assert first.metadata.config_hash == second.metadata.config_hash
    assert len(first.metadata.config_hash) == 64


def test_explicit_config_hash_is_preserved() -> None:
    adapter = _adapter(FakeModel([]), config_hash="run-config-hash")

    assert adapter.metadata.config_hash == "run-config-hash"


@pytest.mark.parametrize("boxes", [None, FakeBoxes([], [], [])])
def test_no_detection_returns_an_empty_tuple(boxes: FakeBoxes | None) -> None:
    assert _adapter(FakeModel([FakeResult(boxes, {})])).predict(_frame()) == ()


@pytest.mark.parametrize(
    ("bbox", "confidence", "class_id", "message"),
    [
        ([1, 2, float("nan"), 4], 0.5, 0, "NaN or Inf"),
        ([1, 2, 3, 4], float("inf"), 0, "NaN or Inf"),
        ([1, 2, 3, 4], 1.1, 0, "between 0 and 1"),
        ([4, 2, 3, 4], 0.5, 0, "ordered XYXY"),
        ([1, 2, 3, 4], 0.5, 0.5, "non-negative integer"),
    ],
)
def test_invalid_backend_values_are_rejected(
    bbox: list[float], confidence: float, class_id: float, message: str
) -> None:
    model = FakeModel([FakeResult(FakeBoxes([bbox], [confidence], [class_id]), {0: "vehicle"})])

    with pytest.raises(DetectorOutputError, match=message):
        _adapter(model).predict(_frame())


def test_inconsistent_backend_arrays_are_rejected() -> None:
    model = FakeModel([FakeResult(FakeBoxes([[1, 2, 3, 4]], [], [0]), {0: "vehicle"})])

    with pytest.raises(DetectorOutputError, match="inconsistent lengths"):
        _adapter(model).predict(_frame())


def test_model_load_failure_is_not_swallowed() -> None:
    def fail(_checkpoint: str) -> Any:
        raise RuntimeError("backend failed")

    adapter = YOLO11sAdapter(
        model_version="11.0-test", model_factory=fail, image_loader=_image_loader
    )

    with pytest.raises(DetectorModelLoadError) as captured:
        adapter.predict(_frame())
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_missing_ultralytics_reports_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "ultralytics":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    adapter = YOLO11sAdapter(model_version="11.0-test", image_loader=_image_loader)

    with pytest.raises(OptionalDependencyMissingError, match="ultralytics"):
        adapter.predict(_frame())
