"""Detection adapters for the generic boundary and legacy compatibility."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

from PIL import Image, UnidentifiedImageError

from fleet_miner.domain.enums import (
    BBoxFormat,
    BBoxUnit,
    PerceptionTask,
)
from fleet_miner.domain.errors import OptionalDependencyMissingError
from fleet_miner.domain.identity import assign_prediction_ids
from fleet_miner.domain.models import DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.models import (
    DetectionCapabilities,
    DetectionSuppressionMode,
    DetectorMetadata,
    DetectorModelLoadError,
    DetectorOutputError,
    ImageReadError,
)

ModelFactory = Callable[[str], Any]
ImageLoader = Callable[[FrameRecord], Image.Image]


@runtime_checkable
class DetectorAdapter(Protocol):
    """Deprecated compatibility boundary for one configured detector."""

    @property
    def detector_id(self) -> str:
        """Stable legacy registry identifier, for example ``yolo11s``."""
        ...

    @property
    def model_version(self) -> str:
        """Version persisted with the run and canonical provenance."""
        ...

    @property
    def checkpoint_ref(self) -> str | None:
        """Optional serializable checkpoint/configuration reference."""
        ...

    def predict(self, frame: FrameRecord) -> tuple[PredictionRecord, ...]:
        """Return legacy detection predictions without backend result objects."""
        ...

class DetectorResolutionError(LookupError):
    """Raised when a run asks for an adapter that has not been registered."""


class DetectorRegistry:
    """Deprecated detection-only facade; use ``PerceptionAdapterRegistry``."""

    def __init__(self, adapters: Iterable[DetectorAdapter] = ()) -> None:
        self._adapters: dict[str, DetectorAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: DetectorAdapter) -> None:
        if adapter.detector_id in self._adapters:
            raise ValueError(f"detector_id already registered: {adapter.detector_id}")
        self._adapters[adapter.detector_id] = adapter

    def resolve(self, detector_id: str) -> DetectorAdapter:
        try:
            return self._adapters[detector_id]
        except KeyError as exc:
            raise DetectorResolutionError(f"unknown detector_id: {detector_id}") from exc


def _config_hash(config: dict[str, object]) -> str:
    payload = json.dumps(config, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _local_image_loader(frame: FrameRecord) -> Image.Image:
    raw_uri = frame.image_uri
    parsed = urlparse(raw_uri)
    if parsed.scheme == "file":
        path_text = unquote(parsed.path)
        if parsed.netloc:
            path_text = f"//{parsed.netloc}{path_text}"
        elif len(path_text) >= 3 and path_text[0] == "/" and path_text[2] == ":":
            path_text = path_text[1:]
        path = Path(path_text)
    elif parsed.scheme and not (len(parsed.scheme) == 1 and raw_uri[1:3] in {":\\", ":/"}):
        raise ImageReadError(f"frame '{frame.frame_id}' image_uri must reference a local file")
    else:
        path = Path(raw_uri)
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageReadError(f"unable to read image for frame '{frame.frame_id}'") from exc


def _as_list(value: Any, field_name: str) -> list[Any]:
    try:
        converted = value.tolist() if hasattr(value, "tolist") else list(value)
    except (TypeError, ValueError) as exc:
        raise DetectorOutputError(f"invalid detector field: {field_name}") from exc
    if not isinstance(converted, list):
        raise DetectorOutputError(f"invalid detector field: {field_name}")
    return converted


class UltralyticsYOLODetectionAdapter:
    """Configured Ultralytics axis-aligned detector with lazy model loading."""

    def __init__(
        self,
        *,
        model_id: str,
        model_name: str,
        model_version: str,
        model_family: str = "YOLO",
        config_hash: str | None = None,
        checkpoint_ref: str = "yolo11s.pt",
        confidence_threshold: float = 0.25,
        device: str = "cpu",
        model_factory: ModelFactory | None = None,
        image_loader: ImageLoader | None = None,
        pre_nms_config: object | None = None,
        nms_free_probability_capture: bool = False,
    ) -> None:
        if not model_id.strip() or not model_name.strip() or not model_version.strip():
            raise ValueError("model_id, model_name, and model_version must be non-empty strings")
        if not checkpoint_ref.strip():
            raise ValueError("checkpoint_ref must be a non-empty string")
        if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be finite and between 0 and 1")
        if not device.strip():
            raise ValueError("device must be a non-empty string")
        self.detector_id = model_id
        self.model_family = model_family
        self._model_version = model_version
        self._checkpoint_ref = checkpoint_ref
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._model_factory = model_factory
        self._image_loader = image_loader or _local_image_loader
        self._pre_nms_config = pre_nms_config
        self._nms_free_probability_capture = nms_free_probability_capture
        self._last_pre_nms: tuple[tuple[tuple[float, float, float, float], float], ...] = ()
        self._last_pre_nms_by_frame: dict[str, tuple[tuple[tuple[float, float, float, float], float], ...]] = {}
        self._active_pre_nms_frames: tuple[FrameRecord, ...] = ()
        self._last_class_probabilities: tuple[tuple[dict[str, float], ...], ...] = ()
        self._model: Any | None = None
        generated_hash = _config_hash(
            {
                "checkpoint_ref": checkpoint_ref,
                "confidence_threshold": confidence_threshold,
                "model_id": model_id,
                "device": device,
                "model_version": model_version,
            }
        )
        self._metadata = DetectorMetadata(
            model_name=model_name,
            model_version=model_version,
            config_hash=config_hash or generated_hash,
        )

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def checkpoint_ref(self) -> str:
        return self._checkpoint_ref

    @property
    def pre_nms_enabled(self) -> bool:
        return self._pre_nms_config is not None

    @property
    def nms_free_probability_capture_enabled(self) -> bool:
        return self._nms_free_probability_capture

    @property
    def metadata(self) -> DetectorMetadata:
        return self._metadata

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        factory = self._model_factory
        if factory is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise OptionalDependencyMissingError(
                    "ultralytics is required when an Ultralytics YOLO adapter is used"
                ) from exc
            factory = YOLO
        try:
            self._model = factory(self._checkpoint_ref)
        except Exception as exc:
            raise DetectorModelLoadError(
                f"failed to load detector model '{self._metadata.model_name}'"
            ) from exc
        return self._model

    def predict(self, frame: FrameRecord) -> tuple[PredictionRecord, ...]:
        return self.predict_batch((frame,))[0]

    def predict_image(self, frame: FrameRecord, image: Image.Image) -> tuple[PredictionRecord, ...]:
        return self._predict_images((frame,), (image,))[0]

    def predict_batch(self, frames: tuple[FrameRecord, ...] | list[FrameRecord]) -> tuple[tuple[PredictionRecord, ...], ...]:
        frame_list = tuple(frames)
        if not frame_list:
            return ()
        return self._predict_images(frame_list, tuple(self._image_loader(frame) for frame in frame_list))

    def _predict_images(
        self, frames: tuple[FrameRecord, ...], images: tuple[Image.Image, ...]
    ) -> tuple[tuple[PredictionRecord, ...], ...]:
        if len(frames) != len(images):
            raise DetectorOutputError("detector frames do not match image batch")
        self._last_pre_nms = ()
        self._last_pre_nms_by_frame = {}
        self._active_pre_nms_frames = frames
        self._last_class_probabilities = ()
        model = self._load_model()
        kwargs: dict[str, object] = {
            "source": images[0] if len(images) == 1 else list(images),
            "conf": self._confidence_threshold,
            "device": self._device,
            "verbose": False,
        }
        if self._pre_nms_config is not None:
            from fleet_miner.inference.yolo_pre_nms import PALDetectionPredictor

            kwargs["predictor"] = PALDetectionPredictor.factory(
                config=self._pre_nms_config,
                capture=lambda proposals, _results: self._capture_pre_nms(self._active_pre_nms_frames, proposals),
            )
        elif self._nms_free_probability_capture:
            from fleet_miner.inference.yolo_nms_free import NMSFreeProbabilityPredictor

            kwargs["predictor"] = NMSFreeProbabilityPredictor.factory(
                capture=lambda distributions, _results: setattr(self, "_last_class_probabilities", distributions),
            )
        results = model.predict(**kwargs)
        if not results and len(frames) == 1 and self._pre_nms_config is None:
            return ((),)
        if len(results) != len(frames):
            raise DetectorOutputError("detector result count does not match input frame count")
        prediction_batches: list[tuple[PredictionRecord, ...]] = []
        for result_index, result in enumerate(results):
            predictions: list[PredictionRecord] = []
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                prediction_batches.append(())
                continue
            coordinates = _as_list(boxes.xyxy, "boxes.xyxy")
            confidences = _as_list(boxes.conf, "boxes.conf")
            class_ids = _as_list(boxes.cls, "boxes.cls")
            if not (len(coordinates) == len(confidences) == len(class_ids)):
                raise DetectorOutputError("detector box fields have inconsistent lengths")
            names = getattr(result, "names", getattr(model, "names", {}))
            distributions = self._last_class_probabilities[result_index] if self._nms_free_probability_capture else ()
            if self._nms_free_probability_capture and len(distributions) != len(coordinates):
                raise DetectorOutputError("NMS-free probability capture does not match final detections")
            for prediction_index, (raw_bbox, raw_confidence, raw_class_id) in enumerate(zip(
                coordinates, confidences, class_ids, strict=True
            )):
                predictions.append(self._prediction(
                    raw_bbox,
                    raw_confidence,
                    raw_class_id,
                    names,
                    class_probabilities=distributions[prediction_index] if distributions else None,
                ))
            prediction_batches.append(tuple(predictions))
        if self._pre_nms_config is not None:
            missing = set(frame.frame_id for frame in frames).difference(self._last_pre_nms_by_frame)
            if missing:
                raise DetectorOutputError("pre-NMS capture does not cover every detector result")
            self._last_pre_nms = self._last_pre_nms_by_frame[frames[-1].frame_id]
        return tuple(prediction_batches)

    def _capture_pre_nms(
        self,
        frames: tuple[FrameRecord, ...],
        proposal_batches: tuple[tuple[tuple[tuple[float, float, float, float], float], ...], ...],
    ) -> None:
        if len(proposal_batches) != len(frames):
            raise DetectorOutputError("pre-NMS capture does not match detector input batch")
        self._last_pre_nms_by_frame = {
            frame.frame_id: proposals for frame, proposals in zip(frames, proposal_batches, strict=True)
        }

    @property
    def last_pre_nms_proposals(self) -> tuple[tuple[tuple[float, float, float, float], float], ...]:
        return self._last_pre_nms

    def pre_nms_proposals_for(
        self, frame: FrameRecord
    ) -> tuple[tuple[tuple[float, float, float, float], float], ...]:
        return self._last_pre_nms_by_frame.get(frame.frame_id, ())

    @staticmethod
    def _prediction(
        raw_bbox: Any,
        raw_confidence: Any,
        raw_class_id: Any,
        names: Any,
        class_probabilities: Mapping[str, float] | None = None,
    ) -> PredictionRecord:
        bbox_values = _as_list(raw_bbox, "bbox")
        if len(bbox_values) != 4:
            raise DetectorOutputError("bbox must contain four values")
        try:
            bbox = tuple(float(value) for value in bbox_values)
            confidence = float(raw_confidence)
            class_value = float(raw_class_id)
        except (TypeError, ValueError) as exc:
            raise DetectorOutputError("detector output must contain numeric values") from exc
        if not all(math.isfinite(value) for value in (*bbox, confidence, class_value)):
            raise DetectorOutputError("detector output contains NaN or Inf")
        if not 0 <= confidence <= 1:
            raise DetectorOutputError("confidence must be between 0 and 1")
        if class_value < 0 or not class_value.is_integer():
            raise DetectorOutputError("class id must be a non-negative integer")
        if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            raise DetectorOutputError("bbox must follow ordered XYXY coordinates")
        class_id = int(class_value)
        try:
            class_name = names[class_id]
        except (KeyError, IndexError, TypeError) as exc:
            raise DetectorOutputError(f"missing class name for class id {class_id}") from exc
        if not isinstance(class_name, str) or not class_name.strip():
            raise DetectorOutputError(f"invalid class name for class id {class_id}")
        return PredictionRecord(
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            bbox=bbox,
            bbox_format=BBoxFormat.XYXY,
            bbox_unit=BBoxUnit.PIXEL,
            class_probabilities=None if class_probabilities is None else dict(class_probabilities),
            metadata=(
                {}
                if class_probabilities is None
                else {"class_probability_conversion": "normalized_same_hypothesis_sigmoid_scores"}
            ),
        )


class YOLODetectionPerceptionAdapter:
    """Task-aware wrapper whose capabilities come from the verified profile."""

    task_type = PerceptionTask.DETECTION
    def __init__(
        self,
        *,
        legacy_adapter: UltralyticsYOLODetectionAdapter,
        capabilities: DetectionCapabilities,
        assign_prediction_ids_enabled: bool = False,
    ) -> None:
        self._legacy_adapter = legacy_adapter
        self.model_id = legacy_adapter.detector_id
        self.model_family = legacy_adapter.model_family
        self._declared_capabilities = capabilities
        self._assign_prediction_ids = assign_prediction_ids_enabled

    @property
    def model_version(self) -> str:
        return self._legacy_adapter.model_version

    @property
    def checkpoint_ref(self) -> str:
        return self._legacy_adapter.checkpoint_ref

    @property
    def metadata(self) -> DetectorMetadata:
        return self._legacy_adapter.metadata

    @property
    def capabilities(self) -> DetectionCapabilities:
        return DetectionCapabilities(
            suppression_mode=self._declared_capabilities.suppression_mode,
            pre_nms_output_available=(
                self._declared_capabilities.pre_nms_output_available
                and self._legacy_adapter.pre_nms_enabled
            ),
            class_probabilities_available=(
                self._declared_capabilities.class_probabilities_available
                and self._legacy_adapter.nms_free_probability_capture_enabled
            ),
            tta_compatible=(
                self._declared_capabilities.tta_compatible
                and self._legacy_adapter.nms_free_probability_capture_enabled
            ),
        )

    @property
    def last_pre_nms_proposals(self):
        return self._legacy_adapter.last_pre_nms_proposals

    def pre_nms_proposals_for(self, frame: FrameRecord):
        return self._legacy_adapter.pre_nms_proposals_for(frame)

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        return self._output(frame, self._legacy_adapter.predict(frame))

    def predict_batch(self, frames: tuple[FrameRecord, ...] | list[FrameRecord]) -> tuple[DetectionOutput, ...]:
        frame_list = tuple(frames)
        prediction_batches = self._legacy_adapter.predict_batch(frame_list)
        return tuple(
            self._output(frame, predictions)
            for frame, predictions in zip(frame_list, prediction_batches, strict=True)
        )

    def predict_transformed_image(self, frame: FrameRecord, image: Image.Image) -> DetectionOutput:
        return self._output(frame, self._legacy_adapter.predict_image(frame, image))

    def _output(self, frame: FrameRecord, predictions: tuple[PredictionRecord, ...]) -> DetectionOutput:
        if self._assign_prediction_ids:
            predictions = assign_prediction_ids(
                frame_id=frame.frame_id,
                model_identity=f"{self.model_id}:{self.model_version}:{self.metadata.config_hash}:{self.checkpoint_ref}",
                predictions=predictions,
            )
        return DetectionOutput(task_type=self.task_type, instances=list(predictions))


class YOLO11sAdapter(UltralyticsYOLODetectionAdapter):
    """Compatibility facade for persisted yolo11s integrations."""

    detector_id = "yolo11s"

    def __init__(self, *, model_version: str, **kwargs: Any) -> None:
        super().__init__(
            model_id="yolo11s",
            model_name="YOLO11s",
            model_version=model_version,
            checkpoint_ref=kwargs.pop("checkpoint_ref", "yolo11s.pt"),
            **kwargs,
        )


class YOLO11sPerceptionAdapter(YOLODetectionPerceptionAdapter):
    """Compatibility wrapper retaining the previous constructor shape."""

    def __init__(self, *, legacy_adapter: YOLO11sAdapter, assign_prediction_ids_enabled: bool = False) -> None:
        super().__init__(
            legacy_adapter=legacy_adapter,
            capabilities=DetectionCapabilities(
                suppression_mode=DetectionSuppressionMode.NMS_BASED,
                pre_nms_output_available=True,
                class_probabilities_available=False,
                tta_compatible=False,
            ),
            assign_prediction_ids_enabled=assign_prediction_ids_enabled,
        )
