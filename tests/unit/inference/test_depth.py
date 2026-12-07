"""Unit tests for the vendor-neutral Depth Anything adapter."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

import fleet_miner.inference.depth as depth_module
from fleet_miner.domain.enums import DepthType, PerceptionTask
from fleet_miner.domain.models import ArtifactReference, DepthOutput, FrameRecord
from fleet_miner.inference.depth import DepthAnythingPerceptionAdapter
from fleet_miner.inference.models import DepthCapabilities, InferenceError
from fleet_miner.inference.perception import (
    PerceptionAdapter,
    PerceptionAdapterRegistry,
    PerceptionResolutionError,
)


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


def _depth_map_ref() -> ArtifactReference:
    return ArtifactReference(
        uri="memory://artifacts/frame-1.depth.npz",
        artifact_type="depth_map",
        format="npz",
        shape=(8, 8),
        dtype="float32",
    )


def _valid_mask_ref() -> ArtifactReference:
    return ArtifactReference(
        uri="memory://artifacts/frame-1.valid.png",
        artifact_type="valid_mask",
        format="png",
        shape=(8, 8),
    )


def _result(**overrides: Any) -> object:
    values: dict[str, Any] = {
        "depth_map_ref": _depth_map_ref(),
        "depth_type": DepthType.RELATIVE,
        "valid_mask_ref": _valid_mask_ref(),
        "height": 8,
        "width": 8,
    }
    values.update(overrides)
    return depth_module._DepthBackendResult(**values)


def _adapter(
    backend: FakeBackend,
    *,
    depth_types: frozenset[DepthType] = frozenset({DepthType.RELATIVE}),
    valid_mask_available: bool = True,
    tta_compatible: bool = False,
) -> DepthAnythingPerceptionAdapter:
    return DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref="memory://depth-anything/test",
        depth_types=depth_types,
        valid_mask_available=valid_mask_available,
        tta_compatible=tta_compatible,
        backend_factory=lambda _checkpoint: backend,
        image_loader=_image_loader,
    )


@pytest.mark.parametrize(
    ("depth_types", "valid_mask", "tta_compatible"),
    [
        (frozenset({DepthType.RELATIVE}), False, False),
        (frozenset({DepthType.METRIC}), True, False),
        (frozenset({DepthType.RELATIVE, DepthType.METRIC}), True, True),
    ],
)
def test_adapter_exposes_identity_and_explicit_capabilities(
    depth_types: frozenset[DepthType],
    valid_mask: bool,
    tta_compatible: bool,
) -> None:
    adapter = _adapter(
        FakeBackend(_result()),
        depth_types=depth_types,
        valid_mask_available=valid_mask,
        tta_compatible=tta_compatible,
    )

    assert isinstance(adapter, PerceptionAdapter)
    assert adapter.task_type is PerceptionTask.DEPTH
    assert adapter.model_id == "depth-anything-v2"
    assert adapter.model_family == "Depth Anything"
    assert adapter.model_version == "2.0-test"
    assert adapter.checkpoint_ref == "memory://depth-anything/test"
    assert adapter.capabilities == DepthCapabilities(
        depth_types=depth_types,
        valid_mask_available=valid_mask,
        tta_compatible=tta_compatible,
    )


def test_adapter_is_the_only_public_module_contract() -> None:
    assert depth_module.__all__ == ["DepthAnythingPerceptionAdapter"]


@pytest.mark.parametrize(
    ("depth_type", "valid_mask_available", "valid_mask_ref"),
    [
        (DepthType.RELATIVE, True, _valid_mask_ref()),
        (DepthType.METRIC, False, None),
    ],
)
def test_adapter_maps_materialized_refs_to_canonical_depth_output(
    depth_type: DepthType,
    valid_mask_available: bool,
    valid_mask_ref: ArtifactReference | None,
) -> None:
    depth_map_ref = _depth_map_ref()
    result = _result(
        depth_map_ref=depth_map_ref,
        depth_type=depth_type,
        valid_mask_ref=valid_mask_ref,
    )
    adapter = _adapter(
        FakeBackend(result),
        depth_types=frozenset({depth_type}),
        valid_mask_available=valid_mask_available,
        tta_compatible=True,
    )

    output = adapter.predict(_frame())

    assert type(output) is DepthOutput
    assert output.task_type is PerceptionTask.DEPTH
    assert output.depth_map_ref == depth_map_ref
    assert output.depth_map_ref is not depth_map_ref
    assert output.depth_type is depth_type
    assert output.valid_mask_ref == valid_mask_ref
    if valid_mask_ref is not None:
        assert output.valid_mask_ref is not valid_mask_ref
    assert output.height == 8
    assert output.width == 8
    assert output.native_uncertainty_ref is None
    assert output.metadata == {}
    assert not isinstance(output, depth_module._DepthBackendResult)
    assert not isinstance(output, Image.Image)


def test_optional_dimensions_follow_canonical_depth_contract() -> None:
    adapter = _adapter(FakeBackend(_result(height=None, width=None)))

    output = adapter.predict(_frame())

    assert output.height is None
    assert output.width is None


def test_backend_depth_type_must_be_declared_by_capabilities() -> None:
    adapter = _adapter(
        FakeBackend(_result(depth_type=DepthType.METRIC)),
        depth_types=frozenset({DepthType.RELATIVE}),
    )

    with pytest.raises(InferenceError, match="not declared"):
        adapter.predict(_frame())


def test_backend_depth_type_must_use_canonical_enum() -> None:
    adapter = _adapter(FakeBackend(_result(depth_type="relative")))

    with pytest.raises(InferenceError, match="canonical DepthType"):
        adapter.predict(_frame())


@pytest.mark.parametrize(
    ("available", "valid_mask_ref", "should_pass", "message"),
    [
        (True, _valid_mask_ref(), True, None),
        (True, None, False, "requires an artifact reference"),
        (False, None, True, None),
        (False, _valid_mask_ref(), False, "conflicts with declared"),
    ],
)
def test_valid_mask_output_must_match_declared_capability(
    available: bool,
    valid_mask_ref: ArtifactReference | None,
    should_pass: bool,
    message: str | None,
) -> None:
    adapter = _adapter(
        FakeBackend(_result(valid_mask_ref=valid_mask_ref)),
        valid_mask_available=available,
    )

    if should_pass:
        assert adapter.predict(_frame()).valid_mask_ref == valid_mask_ref
    else:
        with pytest.raises(InferenceError, match=message):
            adapter.predict(_frame())


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("height", 0),
        ("height", -1),
        ("height", 8.0),
        ("height", True),
        ("width", 0),
        ("width", -1),
        ("width", 8.0),
        ("width", False),
    ],
)
def test_invalid_dimensions_are_rejected(
    field_name: str,
    field_value: object,
) -> None:
    adapter = _adapter(FakeBackend(_result(**{field_name: field_value})))

    with pytest.raises(InferenceError, match=f"{field_name} must be a positive integer"):
        adapter.predict(_frame())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"depth_map_ref": None}, "depth_map_ref"),
        ({"depth_map_ref": object()}, "depth_map_ref"),
        ({"valid_mask_ref": object()}, "valid_mask_ref"),
    ],
)
def test_foreign_artifact_references_are_rejected(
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
    adapter = _adapter(FakeBackend(_result(depth_map_ref=invalid_ref)))

    with pytest.raises(InferenceError, match="depth_map_ref is not a valid"):
        adapter.predict(_frame())


def test_foreign_backend_result_is_rejected_instead_of_leaking() -> None:
    class VendorResult:
        pass

    adapter = _adapter(FakeBackend(VendorResult()))

    with pytest.raises(InferenceError, match="backend-neutral"):
        adapter.predict(_frame())


def test_backend_is_lazy_reused_and_registry_does_not_initialize_it() -> None:
    backend = FakeBackend(_result())
    loaded_checkpoints: list[str | None] = []
    loaded_frames: list[str] = []

    def factory(checkpoint_ref: str | None) -> FakeBackend:
        loaded_checkpoints.append(checkpoint_ref)
        return backend

    def image_loader(frame: FrameRecord) -> Image.Image:
        loaded_frames.append(frame.frame_id)
        return _image_loader(frame)

    adapter = DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref="memory://depth-anything/test",
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=True,
        tta_compatible=True,
        backend_factory=factory,
        image_loader=image_loader,
    )
    registry = PerceptionAdapterRegistry()

    with pytest.raises(PerceptionResolutionError):
        registry.resolve(PerceptionTask.DEPTH, "depth-anything-v2")
    registry.register(adapter)
    assert registry.resolve(PerceptionTask.DEPTH, "depth-anything-v2") is adapter
    assert loaded_checkpoints == []
    assert loaded_frames == []

    adapter.predict(_frame())
    assert loaded_checkpoints == ["memory://depth-anything/test"]
    assert loaded_frames == ["frame-1"]
    assert len(backend.calls) == 1

    adapter.predict(_frame())
    assert loaded_checkpoints == ["memory://depth-anything/test"]
    assert loaded_frames == ["frame-1", "frame-1"]
    assert len(backend.calls) == 2


def test_backend_factory_failure_is_wrapped_with_original_cause() -> None:
    def fail(_checkpoint_ref: str | None) -> FakeBackend:
        raise RuntimeError("backend load failed")

    adapter = DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref=None,
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=False,
        tta_compatible=False,
        backend_factory=fail,
        image_loader=_image_loader,
    )

    with pytest.raises(InferenceError, match="failed to load") as captured:
        adapter.predict(_frame())
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_invalid_backend_factory_result_is_an_explicit_load_error() -> None:
    adapter = DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref=None,
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=False,
        tta_compatible=False,
        backend_factory=lambda _checkpoint: object(),  # type: ignore[arg-type]
        image_loader=_image_loader,
    )

    with pytest.raises(InferenceError, match="must implement predict"):
        adapter.predict(_frame())


def test_backend_inference_error_propagates_without_fallback() -> None:
    class FailingBackend:
        def predict(self, _image: Image.Image) -> object:
            raise MemoryError("depth inference failed")

    adapter = DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref=None,
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=False,
        tta_compatible=False,
        backend_factory=lambda _checkpoint: FailingBackend(),
        image_loader=_image_loader,
    )

    with pytest.raises(MemoryError, match="depth inference failed"):
        adapter.predict(_frame())


def test_image_loader_error_propagates_without_loading_backend() -> None:
    factory_calls: list[str | None] = []

    def image_loader(_frame: FrameRecord) -> Image.Image:
        raise OSError("image load failed")

    def factory(checkpoint_ref: str | None) -> FakeBackend:
        factory_calls.append(checkpoint_ref)
        return FakeBackend(_result())

    adapter = DepthAnythingPerceptionAdapter(
        model_id="depth-anything-v2",
        model_version="2.0-test",
        checkpoint_ref=None,
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=False,
        tta_compatible=False,
        backend_factory=factory,
        image_loader=image_loader,
    )

    with pytest.raises(OSError, match="image load failed"):
        adapter.predict(_frame())
    assert factory_calls == []
