"""Unit tests for the vendor-neutral DETR/RT-DETR adapter."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

import fleet_miner.inference.detr as detr_module
from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, PerceptionTask
from fleet_miner.domain.models import DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.detr import DETRPerceptionAdapter
from fleet_miner.inference.models import (
    DetectionCapabilities,
    DetectionSuppressionMode,
    DetectorModelLoadError,
    DetectorOutputError,
)
from fleet_miner.inference.perception import PerceptionAdapter, PerceptionAdapterRegistry


class FakeBackend:
    def __init__(self, candidates: list[object]) -> None:
        self.candidates = candidates
        self.calls: list[Image.Image] = []

    def predict(self, image: Image.Image) -> list[object]:
        self.calls.append(image)
        return self.candidates


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-1",
        frame_id="frame-1",
        native_id="native-frame-1",
        image_uri="frame-1.jpg",
    )


def _image_loader(_frame: FrameRecord) -> Image.Image:
    return Image.new("RGB", (8, 8), color=(127, 127, 127))


def _candidate(**overrides: Any) -> object:
    values: dict[str, Any] = {
        "class_id": 1,
        "class_name": "vehicle",
        "confidence": 0.8,
        "bbox_xyxy": (1.0, 2.0, 30.0, 40.0),
        "bbox_unit": BBoxUnit.PIXEL,
        "class_probabilities": {"vehicle": 0.8, "pedestrian": 0.1},
    }
    values.update(overrides)
    return detr_module._DETRDetectionCandidate(**values)


def _adapter(
    backend: FakeBackend,
    *,
    model_family: str = "DETR",
    model_id: str = "detr-r50",
    class_probabilities_available: bool = True,
    tta_compatible: bool = True,
) -> DETRPerceptionAdapter:
    return DETRPerceptionAdapter(
        model_id=model_id,
        model_family=model_family,
        model_version="1.0-test",
        checkpoint_ref="memory://detr/test",
        class_probabilities_available=class_probabilities_available,
        tta_compatible=tta_compatible,
        backend_factory=lambda _checkpoint: backend,
        image_loader=_image_loader,
    )


@pytest.mark.parametrize(
    ("model_family", "model_id"),
    [("DETR", "detr-r50"), ("RT-DETR", "rtdetr-r50")],
)
def test_adapter_exposes_detection_identity_and_explicit_capabilities(
    model_family: str,
    model_id: str,
) -> None:
    adapter = _adapter(
        FakeBackend([]),
        model_family=model_family,
        model_id=model_id,
        class_probabilities_available=False,
        tta_compatible=True,
    )

    assert isinstance(adapter, PerceptionAdapter)
    assert adapter.task_type is PerceptionTask.DETECTION
    assert adapter.model_id == model_id
    assert adapter.model_family == model_family
    assert adapter.model_version == "1.0-test"
    assert adapter.checkpoint_ref == "memory://detr/test"
    assert adapter.capabilities == DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=False,
        tta_compatible=True,
    )


def test_adapter_is_the_only_public_module_contract() -> None:
    assert detr_module.__all__ == ["DETRPerceptionAdapter"]


def test_adapter_maps_candidates_to_canonical_detection_output() -> None:
    candidate = _candidate()

    output = _adapter(FakeBackend([candidate])).predict(_frame())

    assert type(output) is DetectionOutput
    assert output.task_type is PerceptionTask.DETECTION
    assert output.instances == [
        PredictionRecord(
            class_id=1,
            class_name="vehicle",
            confidence=0.8,
            bbox=(1.0, 2.0, 30.0, 40.0),
            bbox_format=BBoxFormat.XYXY,
            bbox_unit=BBoxUnit.PIXEL,
            class_probabilities={"vehicle": 0.8, "pedestrian": 0.1},
        )
    ]
    assert all(type(instance) is PredictionRecord for instance in output.instances)
    assert all(instance is not candidate for instance in output.instances)


def test_adapter_maps_unavailable_probabilities_to_none() -> None:
    adapter = _adapter(
        FakeBackend([_candidate(class_probabilities=None)]),
        class_probabilities_available=False,
    )

    output = adapter.predict(_frame())

    assert output.instances[0].class_probabilities is None


@pytest.mark.parametrize(
    ("available", "probabilities", "message"),
    [
        (True, None, "requires a non-empty mapping"),
        (True, {}, "requires a non-empty mapping"),
        (False, {"vehicle": 0.8}, "conflict with declared"),
    ],
)
def test_probability_output_must_match_declared_capability(
    available: bool,
    probabilities: object,
    message: str,
) -> None:
    adapter = _adapter(
        FakeBackend([_candidate(class_probabilities=probabilities)]),
        class_probabilities_available=available,
    )

    with pytest.raises(DetectorOutputError, match=message):
        adapter.predict(_frame())


def test_empty_backend_output_maps_to_empty_detection_output() -> None:
    output = _adapter(FakeBackend([])).predict(_frame())

    assert output == DetectionOutput(
        task_type=PerceptionTask.DETECTION,
        instances=[],
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"class_id": -1}, "non-negative integer"),
        ({"class_id": True}, "non-negative integer"),
        ({"class_name": ""}, "non-empty string"),
        ({"confidence": "0.8"}, "must be numeric"),
        ({"confidence": float("nan")}, "NaN or Inf"),
        ({"confidence": float("inf")}, "NaN or Inf"),
        ({"confidence": -0.1}, "between 0 and 1"),
        ({"confidence": 1.1}, "between 0 and 1"),
        ({"bbox_xyxy": (1.0, 2.0, 3.0)}, "four values"),
        ({"bbox_xyxy": (1.0, 2.0, float("nan"), 4.0)}, "NaN or Inf"),
        ({"bbox_xyxy": (1.0, 2.0, float("inf"), 4.0)}, "NaN or Inf"),
        ({"bbox_xyxy": (4.0, 2.0, 3.0, 4.0)}, "ordered XYXY"),
        ({"bbox_unit": "pixel"}, "must be a BBoxUnit"),
    ],
)
def test_malformed_detection_candidates_are_rejected(
    overrides: dict[str, object],
    message: str,
) -> None:
    adapter = _adapter(FakeBackend([_candidate(**overrides)]))

    with pytest.raises(DetectorOutputError, match=message):
        adapter.predict(_frame())


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        ({"": 0.8}, "names must be non-empty"),
        ({"vehicle": "0.8"}, "must be numeric"),
        ({"vehicle": float("nan")}, "NaN or Inf"),
        ({"vehicle": float("inf")}, "NaN or Inf"),
        ({"vehicle": -0.1}, "between 0 and 1"),
        ({"vehicle": 1.1}, "between 0 and 1"),
    ],
)
def test_invalid_class_probabilities_are_rejected(
    probabilities: object,
    message: str,
) -> None:
    adapter = _adapter(
        FakeBackend([_candidate(class_probabilities=probabilities)]),
    )

    with pytest.raises(DetectorOutputError, match=message):
        adapter.predict(_frame())


def test_backend_specific_objects_are_rejected_instead_of_leaking() -> None:
    class VendorResult:
        pass

    adapter = _adapter(FakeBackend([VendorResult()]))

    with pytest.raises(DetectorOutputError, match="backend-neutral"):
        adapter.predict(_frame())


def test_backend_output_container_must_be_a_sequence() -> None:
    class GeneratorBackend:
        def predict(self, _image: Image.Image) -> object:
            return (_candidate() for _ in range(1))

    adapter = DETRPerceptionAdapter(
        model_id="detr-r50",
        model_family="DETR",
        model_version="1.0-test",
        checkpoint_ref=None,
        class_probabilities_available=True,
        tta_compatible=False,
        backend_factory=lambda _checkpoint: GeneratorBackend(),  # type: ignore[arg-type]
        image_loader=_image_loader,
    )

    with pytest.raises(DetectorOutputError, match="must be a sequence"):
        adapter.predict(_frame())


def test_backend_is_initialized_lazily_once_and_reused() -> None:
    backend = FakeBackend([])
    loaded_checkpoints: list[str | None] = []
    loaded_frames: list[str] = []

    def factory(checkpoint_ref: str | None) -> FakeBackend:
        loaded_checkpoints.append(checkpoint_ref)
        return backend

    def image_loader(frame: FrameRecord) -> Image.Image:
        loaded_frames.append(frame.frame_id)
        return _image_loader(frame)

    adapter = DETRPerceptionAdapter(
        model_id="rtdetr-r50",
        model_family="RT-DETR",
        model_version="1.0-test",
        checkpoint_ref="memory://rtdetr/test",
        class_probabilities_available=False,
        tta_compatible=True,
        backend_factory=factory,
        image_loader=image_loader,
    )
    registry = PerceptionAdapterRegistry([adapter])

    assert registry.resolve(PerceptionTask.DETECTION, "rtdetr-r50") is adapter
    assert loaded_checkpoints == []
    assert loaded_frames == []

    adapter.predict(_frame())
    adapter.predict(_frame())

    assert loaded_checkpoints == ["memory://rtdetr/test"]
    assert loaded_frames == ["frame-1", "frame-1"]
    assert len(backend.calls) == 2


def test_backend_load_error_is_wrapped_with_original_cause() -> None:
    def fail(_checkpoint_ref: str | None) -> FakeBackend:
        raise RuntimeError("backend load failed")

    adapter = DETRPerceptionAdapter(
        model_id="detr-r50",
        model_family="DETR",
        model_version="1.0-test",
        checkpoint_ref=None,
        class_probabilities_available=False,
        tta_compatible=False,
        backend_factory=fail,
        image_loader=_image_loader,
    )

    with pytest.raises(DetectorModelLoadError) as captured:
        adapter.predict(_frame())
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_invalid_backend_factory_result_is_an_explicit_load_error() -> None:
    adapter = DETRPerceptionAdapter(
        model_id="detr-r50",
        model_family="DETR",
        model_version="1.0-test",
        checkpoint_ref=None,
        class_probabilities_available=False,
        tta_compatible=False,
        backend_factory=lambda _checkpoint: object(),  # type: ignore[arg-type]
        image_loader=_image_loader,
    )

    with pytest.raises(DetectorModelLoadError, match="must implement predict"):
        adapter.predict(_frame())


def test_backend_inference_errors_propagate_without_fallback() -> None:
    class FailingBackend:
        def predict(self, _image: Image.Image) -> list[object]:
            raise MemoryError("backend inference failed")

    adapter = DETRPerceptionAdapter(
        model_id="detr-r50",
        model_family="DETR",
        model_version="1.0-test",
        checkpoint_ref=None,
        class_probabilities_available=False,
        tta_compatible=False,
        backend_factory=lambda _checkpoint: FailingBackend(),
        image_loader=_image_loader,
    )

    with pytest.raises(MemoryError, match="backend inference failed"):
        adapter.predict(_frame())


@pytest.mark.parametrize("model_family", ["YOLO", "", "detr"])
def test_adapter_rejects_unsupported_or_invalid_model_family(model_family: str) -> None:
    with pytest.raises(ValueError, match="model_family"):
        _adapter(FakeBackend([]), model_family=model_family)


@pytest.mark.parametrize("field_value", [0, 1, None, "true"])
def test_adapter_requires_strict_capability_booleans(field_value: object) -> None:
    with pytest.raises(TypeError, match="must be a bool"):
        DETRPerceptionAdapter(
            model_id="detr-r50",
            model_family="DETR",
            model_version="1.0-test",
            checkpoint_ref=None,
            class_probabilities_available=field_value,  # type: ignore[arg-type]
            tta_compatible=False,
            backend_factory=lambda _checkpoint: FakeBackend([]),
            image_loader=_image_loader,
        )
