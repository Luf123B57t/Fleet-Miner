"""Unit tests for the vendor-neutral SegFormer adapter."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

import fleet_miner.inference.segmentation as segmentation_module
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import (
    ArtifactReference,
    FrameRecord,
    SegmentationOutput,
)
from fleet_miner.inference.models import InferenceError, SegmentationCapabilities
from fleet_miner.inference.perception import (
    PerceptionAdapter,
    PerceptionAdapterRegistry,
    PerceptionResolutionError,
)
from fleet_miner.inference.segmentation import SegFormerPerceptionAdapter


class FakeBackend:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls: list[Image.Image] = []

    def predict(self, image: Image.Image) -> object:
        self.calls.append(image)
        return self.result


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-1",
        frame_id="frame-1",
        native_id="native-frame-1",
        image_uri="frame-1.jpg",
    )


def _image_loader(_frame: FrameRecord) -> Image.Image:
    return Image.new("RGB", (8, 8), color=(127, 127, 127))


def _mask_ref() -> ArtifactReference:
    return ArtifactReference(
        uri="memory://artifacts/frame-1.mask.png",
        artifact_type="semantic_mask",
        format="png",
        shape=(8, 8),
    )


def _logits_ref() -> ArtifactReference:
    return ArtifactReference(
        uri="memory://artifacts/frame-1.logits.npz",
        artifact_type="pixel_logits",
        format="npz",
        shape=(3, 8, 8),
        dtype="float32",
    )


def _probability_map_ref() -> ArtifactReference:
    return ArtifactReference(
        uri="memory://artifacts/frame-1.probability.npz",
        artifact_type="pixel_probabilities",
        format="npz",
        shape=(3, 8, 8),
        dtype="float32",
    )


def _result(**overrides: Any) -> object:
    values: dict[str, Any] = {
        "mask_ref": _mask_ref(),
        "logits_ref": _logits_ref(),
        "probability_map_ref": _probability_map_ref(),
        "height": 8,
        "width": 8,
    }
    values.update(overrides)
    return segmentation_module._SegmentationBackendResult(**values)


def _adapter(
    backend: FakeBackend,
    *,
    pixel_logits_available: bool = True,
    probability_map_available: bool = True,
) -> SegFormerPerceptionAdapter:
    return SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref="memory://segformer/test",
        pixel_logits_available=pixel_logits_available,
        probability_map_available=probability_map_available,
        backend_factory=lambda _checkpoint: backend,
        image_loader=_image_loader,
    )


@pytest.mark.parametrize(
    ("pixel_logits", "probability_map"),
    [(True, False), (False, True), (True, True)],
)
def test_adapter_exposes_identity_and_explicit_capabilities(
    pixel_logits: bool,
    probability_map: bool,
) -> None:
    adapter = _adapter(
        FakeBackend(_result()),
        pixel_logits_available=pixel_logits,
        probability_map_available=probability_map,
    )

    assert isinstance(adapter, PerceptionAdapter)
    assert adapter.task_type is PerceptionTask.SEGMENTATION
    assert adapter.model_id == "segformer-b0"
    assert adapter.model_family == "SegFormer"
    assert adapter.model_version == "1.0-test"
    assert adapter.checkpoint_ref == "memory://segformer/test"
    assert adapter.capabilities == SegmentationCapabilities(
        pixel_logits_available=pixel_logits,
        probability_map_available=probability_map,
    )


def test_adapter_is_the_only_public_module_contract() -> None:
    assert segmentation_module.__all__ == ["SegFormerPerceptionAdapter"]


@pytest.mark.parametrize(
    ("pixel_logits", "probability_map", "logits_ref", "probability_ref"),
    [
        (True, False, _logits_ref(), None),
        (False, True, None, _probability_map_ref()),
        (True, True, _logits_ref(), _probability_map_ref()),
    ],
)
def test_adapter_maps_materialized_refs_to_canonical_output(
    pixel_logits: bool,
    probability_map: bool,
    logits_ref: ArtifactReference | None,
    probability_ref: ArtifactReference | None,
) -> None:
    result = _result(
        logits_ref=logits_ref,
        probability_map_ref=probability_ref,
    )
    adapter = _adapter(
        FakeBackend(result),
        pixel_logits_available=pixel_logits,
        probability_map_available=probability_map,
    )

    output = adapter.predict(_frame())

    assert type(output) is SegmentationOutput
    assert output.task_type is PerceptionTask.SEGMENTATION
    assert output.mask_ref == result.mask_ref
    assert output.logits_ref == logits_ref
    assert output.probability_map_ref == probability_ref
    assert output.height == 8
    assert output.width == 8
    assert output.regions == []
    assert output.mask_ref is not result.mask_ref
    if logits_ref is not None:
        assert output.logits_ref is not logits_ref
    if probability_ref is not None:
        assert output.probability_map_ref is not probability_ref
    assert not isinstance(output, segmentation_module._SegmentationBackendResult)
    assert not isinstance(output, Image.Image)


@pytest.mark.parametrize(
    (
        "pixel_logits",
        "probability_map",
        "logits_ref",
        "probability_ref",
        "message",
    ),
    [
        (True, True, None, _probability_map_ref(), "requires an artifact reference"),
        (False, True, _logits_ref(), _probability_map_ref(), "conflicts with declared"),
        (True, True, _logits_ref(), None, "requires an artifact reference"),
        (True, False, _logits_ref(), _probability_map_ref(), "conflicts with declared"),
    ],
)
def test_output_signals_must_exactly_match_declared_capabilities(
    pixel_logits: bool,
    probability_map: bool,
    logits_ref: ArtifactReference | None,
    probability_ref: ArtifactReference | None,
    message: str,
) -> None:
    adapter = _adapter(
        FakeBackend(
            _result(
                logits_ref=logits_ref,
                probability_map_ref=probability_ref,
            )
        ),
        pixel_logits_available=pixel_logits,
        probability_map_available=probability_map,
    )

    with pytest.raises(InferenceError, match=message):
        adapter.predict(_frame())


def test_adapter_rejects_capability_contract_without_dense_signal() -> None:
    with pytest.raises(ValueError, match="pixel logits or a probability map"):
        _adapter(
            FakeBackend(_result(logits_ref=None, probability_map_ref=None)),
            pixel_logits_available=False,
            probability_map_available=False,
        )


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("pixel_logits_available", 1),
        ("pixel_logits_available", None),
        ("probability_map_available", 0),
        ("probability_map_available", "true"),
    ],
)
def test_adapter_requires_strict_capability_booleans(
    field_name: str,
    field_value: object,
) -> None:
    values: dict[str, Any] = {
        "model_id": "segformer-b0",
        "model_version": "1.0-test",
        "checkpoint_ref": None,
        "pixel_logits_available": True,
        "probability_map_available": True,
        "backend_factory": lambda _checkpoint: FakeBackend(_result()),
        "image_loader": _image_loader,
    }
    values[field_name] = field_value

    with pytest.raises(TypeError, match="must be a bool"):
        SegFormerPerceptionAdapter(**values)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"mask_ref": object()}, "mask_ref"),
        ({"logits_ref": object()}, "logits_ref"),
        ({"probability_map_ref": object()}, "probability_map_ref"),
        ({"height": 0}, "height must be a positive integer"),
        ({"height": -1}, "height must be a positive integer"),
        ({"height": 8.0}, "height must be a positive integer"),
        ({"height": True}, "height must be a positive integer"),
        ({"width": 0}, "width must be a positive integer"),
        ({"width": 8.0}, "width must be a positive integer"),
        ({"width": False}, "width must be a positive integer"),
    ],
)
def test_malformed_backend_result_is_rejected(
    overrides: dict[str, object],
    message: str,
) -> None:
    adapter = _adapter(FakeBackend(_result(**overrides)))

    with pytest.raises(InferenceError, match=message):
        adapter.predict(_frame())


def test_canonical_artifact_references_are_revalidated() -> None:
    invalid_ref = ArtifactReference.model_construct(
        uri="",
        artifact_type="",
    )
    adapter = _adapter(FakeBackend(_result(mask_ref=invalid_ref)))

    with pytest.raises(InferenceError, match="mask_ref is not a valid"):
        adapter.predict(_frame())


def test_foreign_backend_result_is_rejected_instead_of_leaking() -> None:
    class VendorResult:
        pass

    adapter = _adapter(FakeBackend(VendorResult()))

    with pytest.raises(InferenceError, match="backend-neutral"):
        adapter.predict(_frame())


def test_backend_is_initialized_lazily_once_and_registry_does_not_load_it() -> None:
    backend = FakeBackend(_result())
    loaded_checkpoints: list[str | None] = []
    loaded_frames: list[str] = []

    def factory(checkpoint_ref: str | None) -> FakeBackend:
        loaded_checkpoints.append(checkpoint_ref)
        return backend

    def image_loader(frame: FrameRecord) -> Image.Image:
        loaded_frames.append(frame.frame_id)
        return _image_loader(frame)

    adapter = SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref="memory://segformer/test",
        pixel_logits_available=True,
        probability_map_available=True,
        backend_factory=factory,
        image_loader=image_loader,
    )
    registry = PerceptionAdapterRegistry()

    with pytest.raises(PerceptionResolutionError):
        registry.resolve(PerceptionTask.SEGMENTATION, "segformer-b0")
    registry.register(adapter)
    assert registry.resolve(PerceptionTask.SEGMENTATION, "segformer-b0") is adapter
    assert loaded_checkpoints == []
    assert loaded_frames == []

    adapter.predict(_frame())
    adapter.predict(_frame())

    assert loaded_checkpoints == ["memory://segformer/test"]
    assert loaded_frames == ["frame-1", "frame-1"]
    assert len(backend.calls) == 2


def test_backend_factory_failure_is_wrapped_with_original_cause() -> None:
    def fail(_checkpoint_ref: str | None) -> FakeBackend:
        raise RuntimeError("backend load failed")

    adapter = SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref=None,
        pixel_logits_available=True,
        probability_map_available=False,
        backend_factory=fail,
        image_loader=_image_loader,
    )

    with pytest.raises(InferenceError, match="failed to load") as captured:
        adapter.predict(_frame())
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_invalid_backend_factory_result_is_an_explicit_load_error() -> None:
    adapter = SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref=None,
        pixel_logits_available=True,
        probability_map_available=False,
        backend_factory=lambda _checkpoint: object(),  # type: ignore[arg-type]
        image_loader=_image_loader,
    )

    with pytest.raises(InferenceError, match="must implement predict"):
        adapter.predict(_frame())


def test_backend_inference_error_propagates_without_fallback() -> None:
    class FailingBackend:
        def predict(self, _image: Image.Image) -> object:
            raise MemoryError("segmentation inference failed")

    adapter = SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref=None,
        pixel_logits_available=True,
        probability_map_available=False,
        backend_factory=lambda _checkpoint: FailingBackend(),
        image_loader=_image_loader,
    )

    with pytest.raises(MemoryError, match="segmentation inference failed"):
        adapter.predict(_frame())


def test_image_loader_error_propagates_without_loading_backend() -> None:
    factory_calls: list[str | None] = []

    def image_loader(_frame: FrameRecord) -> Image.Image:
        raise OSError("image load failed")

    def factory(checkpoint_ref: str | None) -> FakeBackend:
        factory_calls.append(checkpoint_ref)
        return FakeBackend(_result())

    adapter = SegFormerPerceptionAdapter(
        model_id="segformer-b0",
        model_version="1.0-test",
        checkpoint_ref=None,
        pixel_logits_available=True,
        probability_map_available=False,
        backend_factory=factory,
        image_loader=image_loader,
    )

    with pytest.raises(OSError, match="image load failed"):
        adapter.predict(_frame())
    assert factory_calls == []
