from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import fleet_miner.application.model_factory as model_factory
from fleet_miner.application.model_factory import (
    ModelResolutionError,
    ProductionModelFactoryRegistry,
    _safe_state_dict,
    _TorchvisionDeepLabBackend,
    _TransformersDETRBackend,
    resolve_model_checkpoint,
    resolve_runtime_device,
    validate_model_checkpoint_layout,
)
from fleet_miner.application.ports import ModelConfigCommand
from fleet_miner.domain.enums import PerceptionTask


def _model(task: PerceptionTask, family: str, version: str, model_id: str) -> ModelConfigCommand:
    return ModelConfigCommand(
        model_version=version,
        device="CPU",
        batch_size=1,
        perception_task=task,
        model_id=model_id,
        model_family=family,
        checkpoint_ref="missing-checkpoint",
    )


@pytest.mark.parametrize(
    "task,family,version,model_id",
    (
        (PerceptionTask.DETECTION, "YOLO", "yolo11s", "yolo11s"),
        (PerceptionTask.DETECTION, "DETR", "detr", "detr-resnet-50"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b0-ade512", "segformer-b0-ade512"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b1-ade512", "segformer-b1-ade512"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b2-ade512", "segformer-b2-ade512"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b3-ade512", "segformer-b3-ade512"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b4-ade512", "segformer-b4-ade512"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-small", "depth-anything-v2-small"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-base", "depth-anything-v2-base"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-large", "depth-anything-v2-large"),
    ),
)
def test_factory_rejects_missing_local_checkpoint(
    task: PerceptionTask, family: str, version: str, model_id: str
) -> None:
    with pytest.raises(ModelResolutionError, match="does not exist"):
        ProductionModelFactoryRegistry().resolve(_model(task, family, version, model_id))


def test_checkpoint_resolution_accepts_matching_outer_quotes(tmp_path) -> None:
    checkpoint = tmp_path / "yolo.pt"
    checkpoint.write_bytes(b"fixture")
    model = replace(_model(PerceptionTask.DETECTION, "YOLO", "v11", "yolo11s"), checkpoint_ref=f'"{checkpoint}"')

    assert resolve_model_checkpoint(model).path == checkpoint.resolve()


@pytest.mark.parametrize(
    ("family", "version", "message"),
    (("YOLO", "v13", "YOLOv13.*YOLOv8"), ("DETR", "rt-detr", "RT-DETR.*DETR")),
)
def test_factory_rejects_unsupported_version_before_checkpoint_resolution(
    family: str, version: str, message: str
) -> None:
    model = _model(PerceptionTask.DETECTION, family, version, "placeholder")
    with pytest.raises(ModelResolutionError, match=message):
        ProductionModelFactoryRegistry().resolve(model)


def test_factory_rejects_runtime_model_id_mismatch() -> None:
    model = _model(PerceptionTask.DETECTION, "YOLO", "v11", "detr-resnet-50")
    with pytest.raises(ModelResolutionError, match="runtime model_id does not match catalog selection"):
        ProductionModelFactoryRegistry().resolve(model)


@pytest.mark.parametrize(
    ("requested", "cuda_available", "expected"),
    (("AUTO", True, "cuda"), ("AUTO", False, "cpu"), ("CPU", True, "cpu"), ("CUDA", True, "cuda")),
)
def test_runtime_device_resolution_honors_cuda_capability(
    monkeypatch: pytest.MonkeyPatch, requested: str, cuda_available: bool, expected: str
) -> None:
    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: cuda_available)

    assert resolve_runtime_device(requested, configured_default="cpu") == expected


def test_explicit_cuda_never_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: False)

    with pytest.raises(ModelResolutionError, match="cuda.*unavailable"):
        resolve_runtime_device("CUDA")


def test_factory_resolves_auto_to_cuda_without_inheriting_cpu_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "yolo.pt"
    checkpoint.write_bytes(b"weights")
    model = replace(
        _model(PerceptionTask.DETECTION, "YOLO", "v11", "yolo11s"),
        device="AUTO",
        checkpoint_ref=str(checkpoint),
    )
    received: dict[str, str] = {}

    class FakeYOLOAdapter:
        def __init__(self, **kwargs: str) -> None:
            received.update(kwargs)
            self.detector_id = kwargs["model_id"]
            self.model_family = kwargs["model_family"]
            self.model_version = kwargs["model_version"]
            self.checkpoint_ref = kwargs["checkpoint_ref"]

    monkeypatch.setattr(model_factory, "cuda_is_available", lambda: True)
    monkeypatch.setattr(model_factory, "UltralyticsYOLODetectionAdapter", FakeYOLOAdapter)

    ProductionModelFactoryRegistry(default_device="cpu").resolve(model)

    assert received["device"] == "cuda"


def test_transformer_sharded_checkpoint_requires_safe_existing_shards(tmp_path) -> None:
    root = tmp_path / "detr"
    root.mkdir()
    for name in ("config.json", "preprocessor_config.json"):
        (root / name).write_text("{}", encoding="utf-8")
    (root / "model.safetensors.index.json").write_text('{"weight_map":{"a":"part-1.safetensors"}}', encoding="utf-8")
    (root / "part-1.safetensors").write_bytes(b"weights")
    model = replace(
        _model(PerceptionTask.DETECTION, "DETR", "detr", "detr-resnet-50"),
        checkpoint_ref=str(root),
    )
    assert validate_model_checkpoint_layout(model) == root.resolve()
    (root / "part-1.safetensors").unlink()
    with pytest.raises(ModelResolutionError, match="missing checkpoint shard"):
        validate_model_checkpoint_layout(model)


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id", "suffix", "layout"),
    (
        (PerceptionTask.DETECTION, "YOLO", "yolo11s", "yolo11s", ".pt", "yolo_pt"),
        (PerceptionTask.DETECTION, "DETR", "detr", "detr-resnet-50", None, "transformers_directory"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b0-ade512", "segformer-b0-ade512", ".pth", "hf_state_dict_pth"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-small", "depth-anything-v2-small", ".pth", "hf_state_dict_pth"),
    ),
)
def test_checkpoint_resolver_uses_selected_profile_not_filename(
    tmp_path, task, family, version, model_id, suffix, layout
) -> None:
    if suffix is None:
        checkpoint = _transformer_checkpoint(tmp_path / "checkpoint", model_id)
    else:
        checkpoint = tmp_path / f"checkpoint{suffix}"
        checkpoint.write_bytes(b"weights")
    model = replace(_model(task, family, version, model_id), checkpoint_ref=str(checkpoint))

    assert resolve_model_checkpoint(model).layout == layout


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id"),
    (
        (PerceptionTask.SEGMENTATION, "SegFormer", "b1-ade512", "segformer-b1-ade512"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-base", "depth-anything-v2-base"),
    ),
)
def test_new_exact_profiles_fail_closed_for_unverifiable_state_dict_layout(tmp_path, task, family, version, model_id) -> None:
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"weights")

    with pytest.raises(ModelResolutionError, match="checkpoint kind is invalid"):
        resolve_model_checkpoint(replace(_model(task, family, version, model_id), checkpoint_ref=str(checkpoint)))


def test_state_dict_loader_uses_weights_only_and_only_allows_explicit_wrapper(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.pth"
    path.write_bytes(b"placeholder")
    calls = []

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return {"state_dict": {"weight": torch.tensor([1.0])}}

    monkeypatch.setattr(torch, "load", load)

    assert set(_safe_state_dict(path)) == {"weight"}
    assert calls[0][1] == {"map_location": "cpu", "weights_only": True}

    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {"model": {"weight": torch.tensor([1.0])}})
    with pytest.raises(ModelResolutionError, match="only tensor"):
        _safe_state_dict(path)


def _transformer_checkpoint(root, model_id):
    root.mkdir()
    configs = {
        "detr-resnet-50": '{"model_type":"detr","backbone":"resnet50"}',
        "segformer-b0-ade512": '{"model_type":"segformer","hidden_sizes":[32,64,160,256]}',
        "depth-anything-v2-small": '{"model_type":"depth_anything"}',
    }
    (root / "config.json").write_text(configs[model_id], encoding="utf-8")
    (root / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    return root


class _FakeDETRModel:
    config = SimpleNamespace(id2label={0: "car", 1: "person"})

    def __call__(self, **_: object) -> SimpleNamespace:
        return SimpleNamespace(
            logits=torch.tensor([[[4.0, 1.0, 0.0], [3.5, 2.5, 0.0], [0.0, 0.0, 4.0], [1.0, 2.0, 0.0]]]),
            pred_boxes=torch.tensor(
                [
                    [
                        [0.20, 0.20, 0.10, 0.10],
                        [0.60, 0.60, 0.20, 0.20],
                        [0.40, 0.40, 0.10, 0.10],
                        [0.80, 0.20, 0.10, 0.10],
                    ]
                ]
            ),
        )


class _FakeDETRProcessor:
    def __call__(self, **_: object) -> dict[str, object]:
        return {}


def _backend(threshold: float) -> _TransformersDETRBackend:
    backend = object.__new__(_TransformersDETRBackend)
    backend._processor = _FakeDETRProcessor()
    backend._model = _FakeDETRModel()
    backend._device = "cpu"
    backend._threshold = threshold
    return backend


def test_detr_backend_preserves_query_distributions_and_handles_no_object() -> None:
    candidates = _backend(0.5).predict(Image.new("RGB", (100, 50)))

    assert len(candidates) == 3
    assert [candidate.class_id for candidate in candidates] == [0, 0, 1]
    assert candidates[0].bbox_xyxy != candidates[1].bbox_xyxy
    first = candidates[0].class_probabilities
    second = candidates[1].class_probabilities
    assert first is not None and second is not None
    assert first != second
    assert sum(first.values()) == pytest.approx(1.0)
    assert sum(second.values()) == pytest.approx(1.0)
    assert "__no_object__" in first
    assert candidates[0].bbox_xyxy == pytest.approx((15.0, 7.5, 25.0, 12.5))


def test_detr_backend_applies_configured_threshold_to_object_probability() -> None:
    candidates = _backend(0.8).predict(Image.new("RGB", (100, 50)))

    assert len(candidates) == 1
    assert candidates[0].class_id == 0
    assert candidates[0].confidence > 0.8


def test_torchvision_deeplab_backend_emits_canonical_dense_logits_and_probabilities(tmp_path) -> None:
    class Model:
        def __call__(self, _inputs):
            return {"out": torch.tensor([[[[2.0, 0.0]], [[0.0, 2.0]], [[0.0, 0.0]]]])}

    backend = object.__new__(_TorchvisionDeepLabBackend)
    backend._model = Model()
    backend._device = "cpu"
    backend._store = model_factory._DenseArtifactStore(tmp_path)

    result = backend.predict(Image.new("RGB", (2, 1)))

    probabilities = np.load(result.probability_map_ref.uri)
    logits = np.load(result.logits_ref.uri)
    assert logits.shape == (3, 1, 2)
    assert probabilities.shape == (3, 1, 2)
    assert probabilities.sum(axis=0) == pytest.approx(np.ones((1, 2)))
