"""Vendor-neutral DETR and RT-DETR perception adapter.

The injected backend seam is intentionally private.  Concrete vendor packages
must translate their outputs into the private candidate shape before this
adapter maps them to Fleet Miner's canonical detection contract.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image

from fleet_miner.domain.enums import BBoxFormat, BBoxUnit, PerceptionTask
from fleet_miner.domain.identity import assign_prediction_ids
from fleet_miner.domain.models import DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.models import (
    DetectionCapabilities,
    DetectionSuppressionMode,
    DetectorModelLoadError,
    DetectorOutputError,
)

__all__ = ["DETRPerceptionAdapter"]


@dataclass(frozen=True, slots=True)
class _DETRDetectionCandidate:
    """Private backend-injection DTO; never returned from the adapter."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bbox_unit: BBoxUnit
    class_probabilities: Mapping[str, float] | None = None


@runtime_checkable
class _DETRBackend(Protocol):
    def predict(self, image: Image.Image) -> Sequence[_DETRDetectionCandidate]:
        """Return backend-neutral candidates for one loaded image."""
        ...


_DETRBackendFactory = Callable[[str | None], _DETRBackend]
_ImageLoader = Callable[[FrameRecord], Image.Image]


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DetectorOutputError(f"{field_name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise DetectorOutputError(f"{field_name} contains NaN or Inf")
    return converted


class DETRPerceptionAdapter:
    """Task-aware detection adapter for injected DETR/RT-DETR backends."""

    task_type = PerceptionTask.DETECTION
    _SUPPORTED_FAMILIES = frozenset({"DETR", "RT-DETR"})

    def __init__(
        self,
        *,
        model_id: str,
        model_family: str,
        model_version: str,
        checkpoint_ref: str | None,
        class_probabilities_available: bool,
        tta_compatible: bool,
        backend_factory: _DETRBackendFactory,
        image_loader: _ImageLoader,
        assign_prediction_ids_enabled: bool = False,
    ) -> None:
        self._model_id = _non_empty_string(model_id, "model_id")
        self._model_family = _non_empty_string(model_family, "model_family")
        if self._model_family not in self._SUPPORTED_FAMILIES:
            raise ValueError("model_family must be DETR or RT-DETR")
        self._model_version = _non_empty_string(model_version, "model_version")
        if checkpoint_ref is not None:
            _non_empty_string(checkpoint_ref, "checkpoint_ref")
        if not callable(backend_factory):
            raise TypeError("backend_factory must be callable")
        if not callable(image_loader):
            raise TypeError("image_loader must be callable")

        self._checkpoint_ref = checkpoint_ref
        self._backend_factory = backend_factory
        self._image_loader = image_loader
        self._assign_prediction_ids = assign_prediction_ids_enabled
        self._backend: _DETRBackend | None = None
        self._capabilities = DetectionCapabilities(
            suppression_mode=DetectionSuppressionMode.NMS_FREE,
            pre_nms_output_available=False,
            class_probabilities_available=class_probabilities_available,
            tta_compatible=tta_compatible,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_family(self) -> str:
        return self._model_family

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def checkpoint_ref(self) -> str | None:
        return self._checkpoint_ref

    @property
    def capabilities(self) -> DetectionCapabilities:
        return self._capabilities

    def _load_backend(self) -> _DETRBackend:
        if self._backend is not None:
            return self._backend
        try:
            backend = self._backend_factory(self._checkpoint_ref)
        except Exception as exc:
            raise DetectorModelLoadError(
                f"failed to load detection backend '{self._model_id}'"
            ) from exc
        if not isinstance(backend, _DETRBackend):
            raise DetectorModelLoadError(
                f"detection backend '{self._model_id}' must implement predict(image)"
            )
        self._backend = backend
        return backend

    def predict(self, frame: FrameRecord) -> DetectionOutput:
        image = self._image_loader(frame)
        return self.predict_transformed_image(frame, image)

    def predict_transformed_image(self, frame: FrameRecord, image: Image.Image) -> DetectionOutput:
        """Predict an already transformed image with the cached backend.

        This is the narrow seam used by production TTA.  It intentionally
        shares the normal canonicalization and deterministic prediction-id
        path with :meth:`predict` and never creates another backend.
        """
        candidates = self._load_backend().predict(image)
        if isinstance(candidates, str | bytes) or not isinstance(candidates, Sequence):
            raise DetectorOutputError("DETR backend output must be a sequence")
        instances = [self._prediction(candidate) for candidate in candidates]
        if self._assign_prediction_ids:
            instances = list(assign_prediction_ids(
                frame_id=frame.frame_id,
                model_identity=f"{self._model_family}:{self._model_id}:{self._model_version}:{self._checkpoint_ref}",
                predictions=instances,
            ))
        return DetectionOutput(
            task_type=PerceptionTask.DETECTION,
            instances=list(instances),
        )

    def _prediction(self, candidate: object) -> PredictionRecord:
        if not isinstance(candidate, _DETRDetectionCandidate):
            raise DetectorOutputError(
                "DETR backend must return backend-neutral detection candidates"
            )

        class_id = candidate.class_id
        if type(class_id) is not int or class_id < 0:
            raise DetectorOutputError("class_id must be a non-negative integer")
        class_name = candidate.class_name
        if not isinstance(class_name, str) or not class_name.strip():
            raise DetectorOutputError("class_name must be a non-empty string")

        confidence = _finite_number(candidate.confidence, "confidence")
        if not 0 <= confidence <= 1:
            raise DetectorOutputError("confidence must be between 0 and 1")

        raw_bbox = candidate.bbox_xyxy
        if not isinstance(raw_bbox, tuple) or len(raw_bbox) != 4:
            raise DetectorOutputError("bbox_xyxy must contain four values")
        bbox = tuple(_finite_number(value, "bbox_xyxy") for value in raw_bbox)
        if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            raise DetectorOutputError("bbox_xyxy must follow ordered XYXY coordinates")
        if not isinstance(candidate.bbox_unit, BBoxUnit):
            raise DetectorOutputError("bbox_unit must be a BBoxUnit")

        probabilities = self._class_probabilities(candidate.class_probabilities)
        return PredictionRecord(
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            bbox=bbox,
            bbox_format=BBoxFormat.XYXY,
            bbox_unit=candidate.bbox_unit,
            class_probabilities=probabilities,
        )

    def _class_probabilities(
        self,
        raw_probabilities: Mapping[str, float] | None,
    ) -> dict[str, float] | None:
        available = self._capabilities.class_probabilities_available
        if not available:
            if raw_probabilities is not None:
                raise DetectorOutputError(
                    "class probabilities conflict with declared backend capability"
                )
            return None
        if not isinstance(raw_probabilities, Mapping) or not raw_probabilities:
            raise DetectorOutputError(
                "declared class-probability capability requires a non-empty mapping"
            )

        probabilities: dict[str, float] = {}
        for class_name, raw_probability in raw_probabilities.items():
            if not isinstance(class_name, str) or not class_name.strip():
                raise DetectorOutputError(
                    "class probability names must be non-empty strings"
                )
            probability = _finite_number(raw_probability, "class probability")
            if not 0 <= probability <= 1:
                raise DetectorOutputError(
                    "class probabilities must be between 0 and 1"
                )
            probabilities[class_name] = probability
        return probabilities
