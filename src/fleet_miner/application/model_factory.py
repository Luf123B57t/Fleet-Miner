"""Production model-family factories behind the application boundary.

Factories load only explicit local checkpoints. Heavy framework imports happen
when a configured adapter is first resolved, never during module import.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from fleet_miner.application.ports import ModelConfigCommand
from fleet_miner.application.production_profiles import ProductionProfile, validate_production_profile
from fleet_miner.domain.enums import BBoxUnit, DepthType
from fleet_miner.domain.models import ArtifactReference, FrameRecord
from fleet_miner.inference.depth import (
    DepthAnythingPerceptionAdapter,
    _DepthBackendResult,
)
from fleet_miner.inference.detector import (
    UltralyticsYOLODetectionAdapter,
    YOLODetectionPerceptionAdapter,
)
from fleet_miner.inference.detr import DETRPerceptionAdapter, _DETRDetectionCandidate
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.inference.perception import PerceptionAdapter
from fleet_miner.inference.segmentation import (
    DeepLabPerceptionAdapter,
    SegFormerPerceptionAdapter,
    _SegmentationBackendResult,
)
from fleet_miner.local_uri import LocalURIError, normalize_user_path_input
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig
from fleet_miner.storage.hashing import sha256_file


class ModelResolutionError(ValueError):
    """Raised when a run cannot be resolved to a local model."""


@dataclass(frozen=True, slots=True)
class ResolvedModelCheckpoint:
    path: Path
    kind: str
    layout: str
    recipe_id: str | None = None


def _local_checkpoint(ref: str | None, *, directory: bool = False) -> Path:
    try:
        ref = normalize_user_path_input(ref) if ref is not None else ""
    except LocalURIError as exc:
        raise ModelResolutionError(str(exc)) from exc
    if not ref:
        raise ModelResolutionError("an explicit local checkpoint_ref is required")
    path = Path(ref).expanduser()
    if not path.exists():
        raise ModelResolutionError(f"checkpoint_ref does not exist: {ref}")
    if directory and not path.is_dir():
        raise ModelResolutionError(f"checkpoint_ref must be a model directory: {ref}")
    if not directory and not path.is_file():
        raise ModelResolutionError(f"checkpoint_ref must be a model file: {ref}")
    return path.resolve()


def cuda_is_available() -> bool:
    """Return whether this PyTorch runtime can execute CUDA work."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_runtime_device(requested_device: str, configured_default: str = "cpu") -> str:
    value = str(requested_device).upper()
    if value == "AUTO":
        # Keep the argument for callers using the old API, but AUTO is a
        # runtime-capability policy and must not inherit a configured CPU default.
        _ = configured_default
        return "cuda" if cuda_is_available() else "cpu"
    if value == "CPU":
        return "cpu"
    if value not in {"CPU", "CUDA", "MPS"}:
        raise ModelResolutionError(f"unsupported device '{requested_device}'")
    resolved = value.lower()
    validate_device_available(resolved)
    return resolved


def validate_device_available(device: str) -> None:
    if device == "cpu":
        return
    try:
        import torch
    except ImportError as error:
        raise ModelResolutionError(f"device '{device}' requires torch") from error
    available = cuda_is_available() if device == "cuda" else hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if not available:
        raise ModelResolutionError(f"requested device '{device}' is unavailable")


def resolve_model_checkpoint(
    model: ModelConfigCommand, *, profile: ProductionProfile | None = None
) -> ResolvedModelCheckpoint:
    profile = profile or validate_production_profile(
        task=model.perception_task,
        model_family=model.model_family,
        model_version=model.model_version,
        model_id=model.model_id,
        declared_uncertainty_method=model.uncertainty_method,
    )
    try:
        checkpoint_ref = normalize_user_path_input(model.checkpoint_ref) if model.checkpoint_ref is not None else ""
    except LocalURIError as exc:
        raise ModelResolutionError(str(exc)) from exc
    if not checkpoint_ref:
        raise ModelResolutionError("an explicit local checkpoint_ref is required")
    path = Path(checkpoint_ref).expanduser()
    if not path.exists():
        raise ModelResolutionError(f"checkpoint_ref does not exist: {model.checkpoint_ref}")
    if not (path.is_file() or path.is_dir()):
        raise ModelResolutionError(f"checkpoint_ref must be a local model file or directory: {model.checkpoint_ref}")
    path = path.resolve()
    accepted = profile.accepted_checkpoint_layouts or ((profile.checkpoint_kind or profile.checkpoint_layout),)
    if path.is_dir():
        if "transformers_directory" not in accepted:
            raise ModelResolutionError(f"{profile.label} does not accept a model directory checkpoint")
        _validate_transformer_directory_layout(path)
        return ResolvedModelCheckpoint(path, "transformers", "transformers_directory")
    if path.suffix.lower() == ".pth" and "hf_state_dict_pth" in accepted:
        return ResolvedModelCheckpoint(
            path,
            "torch_state_dict",
            "hf_state_dict_pth",
            _recipe_id_for(profile),
        )
    if path.suffix.lower() == ".pth" and "torchvision_state_dict_pth" in accepted:
        return ResolvedModelCheckpoint(path, "torchvision_state_dict", "torchvision_state_dict_pth")
    if path.suffix.lower() == ".pt" and "yolo_pt" in accepted:
        return ResolvedModelCheckpoint(path, "yolo_pt", "yolo_pt")
    allowed = " or ".join(accepted)
    raise ModelResolutionError(f"{profile.label} checkpoint kind is invalid; expected {allowed}")


def validate_model_checkpoint_layout(
    model: ModelConfigCommand, *, profile: ProductionProfile | None = None
) -> Path:
    return resolve_model_checkpoint(model, profile=profile).path


def _validate_transformer_directory_layout(path: Path) -> None:
    required = ("config.json", "preprocessor_config.json")
    missing = [name for name in required if not (path / name).is_file()]
    single_weights = ("model.safetensors", "pytorch_model.bin")
    indexes = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    if missing:
        raise ModelResolutionError("model checkpoint directory is missing Transformers config/preprocessor/weights")
    if any((path / name).is_file() for name in single_weights):
        return
    index = next((path / name for name in indexes if (path / name).is_file()), None)
    if index is None:
        raise ModelResolutionError("model checkpoint directory is missing Transformers config/preprocessor/weights")
    _validate_transformer_weight_index(path, index)
    return


def validate_model_checkpoint_semantics(
    model: ModelConfigCommand, *, profile: ProductionProfile
) -> ResolvedModelCheckpoint:
    """Prove local checkpoint identity as far as its safe metadata permits.

    This boundary intentionally never calls adapter ``predict``.  Transformers
    profiles are proven from their local config metadata; YOLO uses the local
    Ultralytics loader only to inspect checkpoint metadata.
    """

    checkpoint = resolve_model_checkpoint(model, profile=profile)
    if checkpoint.layout == "yolo_pt":
        if checkpoint.path.suffix.lower() != ".pt":
            raise ModelResolutionError(f"{profile.label} checkpoint_ref must be a local .pt file")
        _validate_yolo_checkpoint_metadata(checkpoint.path, profile)
    elif checkpoint.layout == "transformers_directory":
        _validate_transformer_config_metadata(checkpoint.path, profile)
        if profile.model_id in _NEW_TRANSFORMER_MODEL_IDS:
            _validate_new_transformer_weights(checkpoint.path, profile)
    elif checkpoint.layout == "torchvision_state_dict_pth":
        _validate_torchvision_deeplab_state_dict(checkpoint.path, profile)
    else:
        _validate_hf_state_dict(checkpoint, profile)
    return checkpoint


_NEW_SEGFORMER_MODEL_IDS = frozenset({
    "segformer-b1-ade512", "segformer-b2-ade512", "segformer-b3-ade512", "segformer-b4-ade512",
})
_NEW_DEPTH_MODEL_IDS = frozenset({"depth-anything-v2-base", "depth-anything-v2-large"})
_NEW_TRANSFORMER_MODEL_IDS = _NEW_SEGFORMER_MODEL_IDS | _NEW_DEPTH_MODEL_IDS


def _recipe_id_for(profile: ProductionProfile) -> str:
    recipes = {
        "segformer-b0-ade512": "segformer-b0-ade512-hf-recipe-v1",
        "depth-anything-v2-small": "depth-anything-v2-small-hf-recipe-v1",
    }
    try:
        return recipes[profile.model_id or ""]
    except KeyError as error:
        raise ModelResolutionError(f"no state-dict recipe exists for {profile.model_id}") from error


def _recipe_root(profile: ProductionProfile) -> Path:
    root = Path(__file__).resolve().parents[1] / "model_recipes" / str(profile.model_id)
    if not (root / "config.json").is_file() or not (root / "preprocessor_config.json").is_file():
        raise ModelResolutionError(f"missing application-owned recipe for {profile.model_id}")
    return root


def _safe_state_dict(path: Path) -> Mapping[str, Any]:
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ModelResolutionError("unable to safely load checkpoint state_dict") from error
    if isinstance(payload, Mapping) and isinstance(payload.get("state_dict"), Mapping):
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping) or not payload:
        raise ModelResolutionError("checkpoint must contain a state_dict mapping")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in payload.items()):
        raise ModelResolutionError("checkpoint must contain only tensor state_dict entries")
    return payload


_DEEPLAB_RESNET_STAGES = {
    "deeplabv3-resnet50": (3, 4, 6, 3),
    "deeplabv3-resnet101": (3, 4, 23, 3),
}
_DEEPLAB_MOBILENET_ID = "deeplabv3-mobilenet-v3-large"
_DEEPLAB_MODEL_IDS = frozenset((*_DEEPLAB_RESNET_STAGES, _DEEPLAB_MOBILENET_ID))


def _deeplab_state_dict(path: Path) -> Mapping[str, Any]:
    state_dict = _safe_state_dict(path)
    prefixed = [key.startswith("module.") for key in state_dict]
    if any(prefixed) and not all(prefixed):
        raise ModelResolutionError("DeepLab checkpoint has mixed distributed state_dict prefixes")
    return ({key.removeprefix("module."): value for key, value in state_dict.items()} if all(prefixed) else state_dict)


def _deeplab_num_classes(state_dict: Mapping[str, Any]) -> tuple[int, bool]:
    weight = state_dict.get("classifier.4.weight")
    bias = state_dict.get("classifier.4.bias")
    if getattr(weight, "ndim", None) != 4 or tuple(weight.shape[1:]) != (256, 1, 1):
        raise ModelResolutionError("DeepLab checkpoint lacks the required classifier head topology")
    num_classes = int(weight.shape[0])
    if num_classes < 2 or getattr(bias, "ndim", None) != 1 or tuple(bias.shape) != (num_classes,):
        raise ModelResolutionError("DeepLab checkpoint has an invalid classifier head")
    if "classifier.0.project.0.weight" not in state_dict or "classifier.1.weight" not in state_dict:
        raise ModelResolutionError("checkpoint is not a torchvision DeepLabV3 state_dict")
    aux_keys = [key for key in state_dict if key.startswith("aux_classifier.")]
    if not aux_keys:
        return num_classes, False
    aux_weight = state_dict.get("aux_classifier.4.weight")
    aux_bias = state_dict.get("aux_classifier.4.bias")
    if (
        getattr(aux_weight, "ndim", None) != 4
        or tuple(aux_weight.shape) != (num_classes, 256, 1, 1)
        or getattr(aux_bias, "ndim", None) != 1
        or tuple(aux_bias.shape) != (num_classes,)
    ):
        raise ModelResolutionError("DeepLab checkpoint has an incompatible auxiliary classifier")
    return num_classes, True


def _validate_deeplab_backbone(state_dict: Mapping[str, Any], profile: ProductionProfile) -> None:
    model_id = profile.model_id or ""
    if model_id in _DEEPLAB_RESNET_STAGES:
        if getattr(state_dict.get("backbone.conv1.weight"), "shape", None) != (64, 3, 7, 7):
            raise ModelResolutionError("DeepLab checkpoint does not prove a ResNet backbone")
        expected_stages = _DEEPLAB_RESNET_STAGES[model_id]
        for stage, expected_count in enumerate(expected_stages, start=1):
            indices = {
                int(match.group(1))
                for key in state_dict
                if (match := re.fullmatch(rf"backbone\.layer{stage}\.(\d+)\.conv1\.weight", key))
            }
            if indices != set(range(expected_count)):
                raise ModelResolutionError(
                    f"DeepLab checkpoint does not prove required {profile.variant} residual block topology"
                )
        if any(key.startswith("backbone.0.") for key in state_dict):
            raise ModelResolutionError("MobileNet checkpoint cannot be used as a ResNet DeepLab profile")
        return
    if model_id == _DEEPLAB_MOBILENET_ID:
        if "backbone.0.0.weight" not in state_dict or "backbone.1.block.0.0.weight" not in state_dict:
            raise ModelResolutionError("DeepLab checkpoint does not prove a MobileNetV3-Large backbone")
        if any(key.startswith("backbone.layer") for key in state_dict):
            raise ModelResolutionError("ResNet checkpoint cannot be used as a MobileNet DeepLab profile")
        return
    raise ModelResolutionError(f"no torchvision DeepLab verifier exists for {model_id}")


def _build_torchvision_deeplab(profile: ProductionProfile, num_classes: int, aux_loss: bool):
    from torchvision.models.segmentation import (
        deeplabv3_mobilenet_v3_large,
        deeplabv3_resnet50,
        deeplabv3_resnet101,
    )

    constructors = {
        "deeplabv3-resnet50": deeplabv3_resnet50,
        "deeplabv3-resnet101": deeplabv3_resnet101,
        "deeplabv3-mobilenet-v3-large": deeplabv3_mobilenet_v3_large,
    }
    try:
        return constructors[profile.model_id or ""](
            weights=None, weights_backbone=None, num_classes=num_classes, aux_loss=aux_loss,
        )
    except KeyError as error:
        raise ModelResolutionError(f"no torchvision DeepLab runtime exists for {profile.model_id}") from error


def _load_torchvision_deeplab(path: Path, profile: ProductionProfile, device: str):
    state_dict = _deeplab_state_dict(path)
    num_classes, aux_loss = _deeplab_num_classes(state_dict)
    _validate_deeplab_backbone(state_dict, profile)
    return _load_torchvision_deeplab_weights(state_dict, profile, num_classes, aux_loss, device)


def _load_torchvision_deeplab_weights(
    state_dict: Mapping[str, Any], profile: ProductionProfile, num_classes: int, aux_loss: bool, device: str,
):
    try:
        model = _build_torchvision_deeplab(profile, num_classes, aux_loss)
        model.load_state_dict(state_dict, strict=True)
    except ModelResolutionError:
        raise
    except Exception as error:
        raise ModelResolutionError(
            f"checkpoint state_dict does not match exact {profile.architecture} {profile.variant}"
        ) from error
    return model.to(device).eval()


def _validate_torchvision_deeplab_state_dict(path: Path, profile: ProductionProfile) -> None:
    _load_torchvision_deeplab(path, profile, "cpu")


def _load_hf_state_dict(checkpoint: ResolvedModelCheckpoint, profile: ProductionProfile, device: str):
    recipe = _recipe_root(profile)
    state_dict = _safe_state_dict(checkpoint.path)
    try:
        if profile.model_id == "segformer-b0-ade512":
            from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

            config = SegformerConfig.from_pretrained(recipe, local_files_only=True)
            processor = SegformerImageProcessor.from_pretrained(recipe, local_files_only=True)
            model = SegformerForSemanticSegmentation(config)
        elif profile.model_id == "depth-anything-v2-small":
            from transformers import AutoImageProcessor, DepthAnythingConfig, DepthAnythingForDepthEstimation

            config = DepthAnythingConfig.from_pretrained(recipe, local_files_only=True)
            processor = AutoImageProcessor.from_pretrained(recipe, local_files_only=True)
            model = DepthAnythingForDepthEstimation(config)
        else:
            raise ModelResolutionError(f"no state-dict recipe exists for {profile.model_id}")
        model.load_state_dict(state_dict, strict=True)
    except ModelResolutionError:
        raise
    except Exception as error:
        raise ModelResolutionError(
            f"checkpoint state_dict does not match {profile.architecture or profile.model_id}"
        ) from error
    return processor, model.to(device).eval()


def _validate_hf_state_dict(checkpoint: ResolvedModelCheckpoint, profile: ProductionProfile) -> None:
    _load_hf_state_dict(checkpoint, profile, "cpu")


def _validate_yolo_checkpoint_metadata(path: Path, profile: ProductionProfile) -> None:
    try:
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older supported torch releases
            payload = torch.load(path, map_location="cpu")
    except Exception as error:
        raise ModelResolutionError("unable to inspect local YOLO checkpoint metadata") from error
    model = payload.get("model") if isinstance(payload, Mapping) else payload
    task = _resolve_yolo_task(payload, model)
    expected_task = _normalize_yolo_task(profile.expected_task)
    if task != expected_task:
        raise ModelResolutionError("YOLO checkpoint is not a detection model")
    yaml = getattr(model, "yaml", None)
    scale = yaml.get("scale") if isinstance(yaml, dict) else None
    if scale != profile.expected_scale:
        raise ModelResolutionError(
            f"YOLO checkpoint metadata does not prove the required {profile.label} variant"
        )
    yaml_file = yaml.get("yaml_file") if isinstance(yaml, dict) else None
    if not isinstance(yaml_file, str) or not yaml_file.strip():
        raise ModelResolutionError("YOLO checkpoint has unproven model identity: serialized yaml_file is missing")
    architecture = Path(yaml_file).stem.lower()
    accepted = profile.expected_architecture_tokens
    if any(architecture == token or architecture == f"{token}{profile.expected_scale}" for token in accepted):
        return
    if architecture.startswith("yolo"):
        raise ModelResolutionError(f"YOLO checkpoint metadata identifies incompatible architecture: {architecture}")
    raise ModelResolutionError("YOLO checkpoint has unproven model identity: serialized yaml_file is not a supported YOLO identifier")


def _resolve_yolo_task(payload: object, model: object) -> str | None:
    """Resolve declared Ultralytics task metadata without inferring a default."""

    payload_mapping = payload if isinstance(payload, Mapping) else None
    candidates = (
        _mapping_yolo_task(payload_mapping),
        _normalize_yolo_task(getattr(model, "task", None)),
        _mapping_yolo_task(payload_mapping.get("train_args") if payload_mapping is not None else None),
        _mapping_yolo_task(getattr(model, "args", None)),
    )
    return next((task for task in candidates if task is not None), None)


def _mapping_yolo_task(value: object) -> str | None:
    return _normalize_yolo_task(value.get("task")) if isinstance(value, Mapping) else None


def _normalize_yolo_task(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized or None


def _validate_transformer_config_metadata(root: Path, profile: ProductionProfile) -> None:
    try:
        payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelResolutionError("invalid Transformers config.json") from error
    if not isinstance(payload, dict):
        raise ModelResolutionError("invalid Transformers config.json")
    for key, expected in profile.semantic_config:
        actual: object = payload
        for part in key.split("."):
            actual = actual.get(part) if isinstance(actual, dict) else None
        if isinstance(expected, tuple):
            actual = tuple(actual) if isinstance(actual, list) else actual
        if actual != expected:
            raise ModelResolutionError(
                f"checkpoint config does not match {profile.architecture or profile.model_id}: {key}"
            )
    if profile.model_id in _NEW_SEGFORMER_MODEL_IDS:
        _validate_segformer_ade512_metadata(root, payload)


def _validate_segformer_ade512_metadata(root: Path, config: Mapping[str, Any]) -> None:
    """Require the local metadata which distinguishes ADE20K/512 checkpoints."""

    architectures = config.get("architectures")
    if architectures is not None and (
        not isinstance(architectures, list) or "SegformerForSemanticSegmentation" not in architectures
    ):
        raise ModelResolutionError("checkpoint config is not semantic-segmentation architecture")
    labels = config.get("num_labels")
    if labels is None and isinstance(config.get("id2label"), Mapping):
        labels = len(config["id2label"])
    if labels != 150:
        raise ModelResolutionError("checkpoint config does not prove the required ADE20K 150-class ontology")
    try:
        processor = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelResolutionError("invalid Transformers preprocessor_config.json") from error
    if not isinstance(processor, Mapping) or not _has_512_processor_semantics(processor):
        raise ModelResolutionError("checkpoint preprocessor does not prove required 512-size semantics")


def _has_512_processor_semantics(processor: Mapping[str, Any]) -> bool:
    """Accept historical scalar or explicit square 512 processor representations only."""

    values = [processor[key] for key in ("size", "crop_size", "image_size") if key in processor]
    return bool(values) and all(_is_square_512(value) for value in values)


def _is_square_512(value: Any) -> bool:
    if value == 512:
        return True
    if not isinstance(value, Mapping):
        return False
    dimensions = tuple(value.get(key) for key in ("height", "width"))
    if dimensions == (512, 512):
        return True
    return False


def _validate_new_transformer_weights(root: Path, profile: ProductionProfile) -> None:
    """Load only the exact new profile on CPU; never download or run inference."""

    try:
        resolved_config = _load_new_transformers_model(root, profile)
    except ModelResolutionError:
        raise
    except Exception as error:
        raise ModelResolutionError(
            f"local Transformers weights are not load-compatible with {profile.model_id}"
        ) from error
    if profile.model_id in _NEW_DEPTH_MODEL_IDS and getattr(resolved_config, "depth_estimation_type", None) != "relative":
        raise ModelResolutionError("resolved Depth Anything config is not relative depth")


def _load_new_transformers_model(root: Path, profile: ProductionProfile):
    """Return the resolved local config after strict local CPU weight loading."""

    if profile.model_id in _NEW_SEGFORMER_MODEL_IDS:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig.from_pretrained(root, local_files_only=True)
        SegformerForSemanticSegmentation.from_pretrained(root, local_files_only=True)
        return config
    if profile.model_id in _NEW_DEPTH_MODEL_IDS:
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

        config = DepthAnythingConfig.from_pretrained(root, local_files_only=True)
        DepthAnythingForDepthEstimation.from_pretrained(root, local_files_only=True)
        return config
    raise ModelResolutionError(f"no local Transformers loader exists for {profile.model_id}")


def _validate_transformer_weight_index(root: Path, index_path: Path) -> None:
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelResolutionError(f"invalid transformer weight index: {index_path}") from error
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ModelResolutionError(f"weight index has no valid weight_map: {index_path}")
    root = root.resolve()
    for shard_name in set(weight_map.values()):
        if not isinstance(shard_name, str) or not shard_name.strip():
            raise ModelResolutionError(f"invalid shard name in {index_path}")
        relative = Path(shard_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ModelResolutionError(f"unsafe shard path in {index_path}: {shard_name}")
        shard = (root / relative).resolve()
        try:
            shard.relative_to(root)
        except ValueError as error:
            raise ModelResolutionError(f"shard escapes checkpoint root: {shard_name}") from error
        if not shard.is_file():
            raise ModelResolutionError(f"missing checkpoint shard: {shard}")


def checkpoint_identity(ref: str) -> str:
    path = Path(ref).expanduser().resolve()
    if not path.exists() or not (path.is_file() or path.is_dir()):
        raise ModelResolutionError(f"checkpoint_ref does not exist: {ref}")
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.name.encode("utf-8"))
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    else:
        for child in sorted(item for item in path.rglob("*") if item.is_file()):
            relative = child.relative_to(path).as_posix().encode("utf-8")
            digest.update(relative)
            digest.update(child.stat().st_size.to_bytes(8, "big"))
            with child.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _image_loader(frame: FrameRecord) -> Image.Image:
    from fleet_miner.inference.detector import _local_image_loader

    return _local_image_loader(frame)


class _DenseArtifactStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def write(self, frame: Image.Image, array: Any, *, artifact_type: str) -> ArtifactReference:
        del frame
        import numpy as np

        self._root.mkdir(parents=True, exist_ok=True)
        value = np.asarray(array)
        digest = hashlib.sha256()
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
        for chunk in np.nditer(value, flags=["external_loop", "buffered"], order="C"):
            digest.update(np.ascontiguousarray(chunk).tobytes())
        name = digest.hexdigest()
        path = self._root / f"{name}-{artifact_type}.npy"
        if not path.exists():
            np.save(path, value, allow_pickle=False)
        return ArtifactReference(
            uri=str(path.resolve()),
            artifact_type=artifact_type,
            format="npy",
            shape=tuple(int(item) for item in value.shape),
            dtype=str(value.dtype),
            checksum=sha256_file(path),
        )


class _TransformersDETRBackend:
    def __init__(self, checkpoint: str, device: str, threshold: float) -> None:
        from transformers import DetrForObjectDetection, DetrImageProcessor

        self._processor = DetrImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        self._model = DetrForObjectDetection.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
        self._device = device
        self._threshold = threshold

    def predict(self, image: Image.Image) -> list[_DETRDetectionCandidate]:
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        labels = self._model.config.id2label
        logits = outputs.logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        object_probabilities = probabilities[..., :-1]
        scores, class_ids = object_probabilities.max(dim=-1)
        keep = scores > self._threshold

        # DETR boxes are query-aligned normalized center-format boxes.  Keep
        # that alignment all the way through filtering so each emitted
        # candidate carries the distribution and box from the same query.
        boxes = outputs.pred_boxes[0]
        center_x, center_y, width, height = boxes.unbind(dim=-1)
        boxes = torch.stack(
            (
                center_x - 0.5 * width,
                center_y - 0.5 * height,
                center_x + 0.5 * width,
                center_y + 0.5 * height,
            ),
            dim=-1,
        )
        scale = boxes.new_tensor([image.width, image.height, image.width, image.height])
        boxes = boxes * scale
        no_object_index = probabilities.shape[-1] - 1

        def label_name(index: int) -> str:
            return str(labels.get(index, labels.get(str(index), index)))

        no_object_name = label_name(no_object_index)
        if no_object_name == str(no_object_index):
            no_object_name = "__no_object__"

        candidates: list[_DETRDetectionCandidate] = []
        for query_index in torch.nonzero(keep, as_tuple=False).flatten().tolist():
            query = probabilities[query_index]
            class_probabilities = {
                label_name(index): float(value)
                for index, value in enumerate(query.tolist())
                if index != no_object_index
            }
            class_probabilities[no_object_name] = float(query[no_object_index])
            class_id = int(class_ids[query_index])
            candidates.append(
                _DETRDetectionCandidate(
                    class_id=class_id,
                    class_name=label_name(class_id),
                    confidence=float(scores[query_index]),
                    bbox_xyxy=tuple(float(item) for item in boxes[query_index].tolist()),
                    bbox_unit=BBoxUnit.PIXEL,
                    class_probabilities=class_probabilities,
                )
            )
        return candidates


class _TransformersSegFormerBackend:
    def __init__(
        self,
        checkpoint: ResolvedModelCheckpoint,
        profile: ProductionProfile,
        device: str,
        store: _DenseArtifactStore,
    ) -> None:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        if checkpoint.layout == "transformers_directory":
            self._processor = SegformerImageProcessor.from_pretrained(checkpoint.path, local_files_only=True)
            self._model = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint.path, local_files_only=True
            ).to(device).eval()
        else:
            self._processor, self._model = _load_hf_state_dict(checkpoint, profile, device)
        self._device = device
        self._store = store

    def predict(self, image: Image.Image) -> _SegmentationBackendResult:
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        mask = probabilities.argmax(axis=0).astype("int64")
        return _SegmentationBackendResult(
            mask_ref=self._store.write(image, mask, artifact_type="segmentation-mask"),
            logits_ref=self._store.write(image, logits[0].detach().cpu().numpy(), artifact_type="segmentation-logits"),
            probability_map_ref=self._store.write(image, probabilities, artifact_type="segmentation-probabilities"),
            height=int(mask.shape[0]),
            width=int(mask.shape[1]),
        )


class _TorchvisionDeepLabBackend:
    """Local torchvision DeepLabV3 loader with canonical dense segmentation artifacts."""

    def __init__(self, checkpoint: ResolvedModelCheckpoint, profile: ProductionProfile, device: str, store: _DenseArtifactStore) -> None:
        self._model = _load_torchvision_deeplab(checkpoint.path, profile, device)
        self._device = device
        self._store = store

    def predict(self, image: Image.Image) -> _SegmentationBackendResult:
        import numpy as np
        import torch
        import torch.nn.functional as functional

        pixels = np.asarray(image.convert("RGB"), dtype="float32").copy() / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
        mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = tensor.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        inputs = ((tensor - mean) / std).to(self._device)
        with torch.no_grad():
            logits = self._model(inputs)["out"]
        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] < 2:
            raise ModelResolutionError("torchvision DeepLab backend returned invalid semantic logits")
        if tuple(logits.shape[-2:]) != (image.height, image.width):
            logits = functional.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        mask = probabilities.argmax(axis=0).astype("int64")
        return _SegmentationBackendResult(
            mask_ref=self._store.write(image, mask, artifact_type="segmentation-mask"),
            logits_ref=self._store.write(image, logits[0].detach().cpu().numpy(), artifact_type="segmentation-logits"),
            probability_map_ref=self._store.write(image, probabilities, artifact_type="segmentation-probabilities"),
            height=int(mask.shape[0]), width=int(mask.shape[1]),
        )


class _TransformersDepthBackend:
    def __init__(
        self,
        checkpoint: ResolvedModelCheckpoint,
        profile: ProductionProfile,
        device: str,
        store: _DenseArtifactStore,
    ) -> None:
        from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

        if checkpoint.layout == "transformers_directory":
            self._processor = AutoImageProcessor.from_pretrained(checkpoint.path, local_files_only=True)
            self._model = DepthAnythingForDepthEstimation.from_pretrained(
                checkpoint.path, local_files_only=True
            ).to(device).eval()
        else:
            self._processor, self._model = _load_hf_state_dict(checkpoint, profile, device)
        self._device = device
        self._store = store

    def predict(self, image: Image.Image) -> _DepthBackendResult:
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            depth = self._model(**inputs).predicted_depth[0].detach().cpu().numpy()
        valid = torch.isfinite(torch.from_numpy(depth)).numpy().astype("uint8")
        return _DepthBackendResult(
            depth_map_ref=self._store.write(image, depth, artifact_type="depth-map"),
            depth_type=DepthType.RELATIVE,
            valid_mask_ref=self._store.write(image, valid, artifact_type="depth-valid-mask"),
            height=int(depth.shape[-2]),
            width=int(depth.shape[-1]),
        )


class ProductionModelFactoryRegistry:
    """Resolve one adapter from persisted model configuration."""

    def __init__(self, *, artifact_root: Path | None = None, default_device: str = "auto") -> None:
        self._artifact_root = artifact_root or Path("artifacts") / "intermediate-model"
        self._default_device = resolve_runtime_device(default_device)

    def resolve(self, model: ModelConfigCommand) -> PerceptionAdapter:
        try:
            profile = validate_production_profile(
                task=model.perception_task,
                model_family=model.model_family,
                model_version=model.model_version,
                model_id=model.model_id,
                declared_uncertainty_method=model.uncertainty_method,
            )
        except ValueError as error:
            raise ModelResolutionError(str(error)) from error
        requested_device = model.device.value if hasattr(model.device, "value") else str(model.device)
        device = self._resolve_device(requested_device)
        checkpoint = resolve_model_checkpoint(model, profile=profile)
        if profile.runtime_backend == "ultralytics_yolo":
            declared = dict(profile.declared_capabilities)
            pre_nms_available = bool(declared.get("pre_nms_output_available"))
            return YOLODetectionPerceptionAdapter(
                legacy_adapter=UltralyticsYOLODetectionAdapter(
                    model_id=model.model_id,
                    model_name=profile.label,
                    model_family=model.model_family,
                    model_version=profile.version,
                    checkpoint_ref=str(checkpoint.path),
                    config_hash=model.config_hash,
                    confidence_threshold=model.confidence_threshold,
                    device=device,
                    pre_nms_config=PreNMSConfig() if pre_nms_available else None,
                    nms_free_probability_capture=bool(declared.get("class_probabilities_available")),
                ),
                capabilities=DetectionCapabilities(
                    suppression_mode=DetectionSuppressionMode(str(declared["suppression_mode"]).lower()),
                    pre_nms_output_available=pre_nms_available,
                    class_probabilities_available=bool(declared.get("class_probabilities_available")),
                    tta_compatible=bool(declared.get("tta_compatible")),
                ),
                assign_prediction_ids_enabled=True,
            )
        if profile.runtime_backend == "transformers_detr":
            return DETRPerceptionAdapter(
                model_id=model.model_id,
                model_family=model.model_family,
                model_version=model.model_version,
                checkpoint_ref=str(checkpoint.path),
                class_probabilities_available=True,
                tta_compatible=True,
                backend_factory=lambda _: _TransformersDETRBackend(str(checkpoint.path), device, model.confidence_threshold),
                image_loader=_image_loader,
                assign_prediction_ids_enabled=True,
            )
        store = _DenseArtifactStore(self._artifact_root / model.model_id)
        if profile.runtime_backend == "transformers_segformer":
            return SegFormerPerceptionAdapter(
                model_id=model.model_id,
                model_version=model.model_version,
                checkpoint_ref=str(checkpoint.path),
                pixel_logits_available=True,
                probability_map_available=True,
                backend_factory=lambda _: _TransformersSegFormerBackend(checkpoint, profile, device, store),
                image_loader=_image_loader,
            )
        if profile.runtime_backend == "torchvision_deeplab":
            return DeepLabPerceptionAdapter(
                model_id=model.model_id,
                model_version=model.model_version,
                checkpoint_ref=str(checkpoint.path),
                pixel_logits_available=True,
                probability_map_available=True,
                backend_factory=lambda _: _TorchvisionDeepLabBackend(checkpoint, profile, device, store),
                image_loader=_image_loader,
            )
        if profile.runtime_backend == "transformers_depth":
            return DepthAnythingPerceptionAdapter(
                model_id=model.model_id,
                model_version=model.model_version,
                checkpoint_ref=str(checkpoint.path),
                depth_types=frozenset({DepthType.RELATIVE}),
                valid_mask_available=True,
                tta_compatible=True,
                backend_factory=lambda _: _TransformersDepthBackend(checkpoint, profile, device, store),
                image_loader=_image_loader,
            )
        raise ModelResolutionError(
            f"unsupported production model: {model.perception_task}:{model.model_family}:{model.model_id}"
        )

    @staticmethod
    def _device(value: str) -> str:
        normalized = value.upper()
        if normalized == "AUTO":
            raise ModelResolutionError("AUTO requires a configured production default device")
        if normalized == "CPU":
            return "cpu"
        if normalized == "CUDA":
            return "cuda"
        if normalized == "MPS":
            return "mps"
        raise ModelResolutionError(f"explicit CPU/CUDA/MPS device required, got {value}")

    def _resolve_device(self, value: str) -> str:
        return resolve_runtime_device(value)
