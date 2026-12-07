"""Inference-local contracts for task-aware and legacy adapters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, TypeAlias

from fleet_miner.domain.enums import (
    DepthType,
    PerceptionTask,
)
from fleet_miner.domain.errors import FleetMinerError


class DetectionSuppressionMode(StrEnum):
    """Post-processing family exposed by a detection adapter."""

    NMS_BASED = "nms_based"
    NMS_FREE = "nms_free"


def _validate_strict_bools(instance: object, field_names: tuple[str, ...]) -> None:
    for field_name in field_names:
        if type(getattr(instance, field_name)) is not bool:
            raise TypeError(f"{field_name} must be a bool")


@dataclass(frozen=True, slots=True)
class DetectionCapabilities:
    """Runtime features exposed by a configured detection adapter.

    ``class_probabilities_available`` refers only to canonical per-instance
    probability mappings, not raw logits or full query distributions.
    ``tta_compatible`` describes eligibility for future repeated transformed
    inference; it does not mean a TTA model-risk method is implemented.
    """

    task_type: ClassVar[PerceptionTask] = PerceptionTask.DETECTION

    suppression_mode: DetectionSuppressionMode
    pre_nms_output_available: bool
    class_probabilities_available: bool
    tta_compatible: bool

    def __post_init__(self) -> None:
        if not isinstance(self.suppression_mode, DetectionSuppressionMode):
            raise TypeError("suppression_mode must be a DetectionSuppressionMode")
        _validate_strict_bools(
            self,
            (
                "pre_nms_output_available",
                "class_probabilities_available",
                "tta_compatible",
            ),
        )
        if self.suppression_mode is DetectionSuppressionMode.NMS_FREE and self.pre_nms_output_available:
            raise ValueError("NMS-free detection cannot expose pre-NMS output")


@dataclass(frozen=True, slots=True)
class SegmentationCapabilities:
    """Runtime dense-output features exposed by a segmentation adapter."""

    task_type: ClassVar[PerceptionTask] = PerceptionTask.SEGMENTATION

    pixel_logits_available: bool
    probability_map_available: bool

    def __post_init__(self) -> None:
        _validate_strict_bools(self, ("pixel_logits_available", "probability_map_available"))
        if not self.pixel_logits_available and not self.probability_map_available:
            raise ValueError("segmentation requires pixel logits or a probability map")


@dataclass(frozen=True, slots=True)
class DepthCapabilities:
    """Runtime output features exposed by a configured depth adapter.

    ``tta_compatible`` is eligibility metadata for a future repeated
    transformed inference path, not an implemented depth-risk method.
    """

    task_type: ClassVar[PerceptionTask] = PerceptionTask.DEPTH

    depth_types: frozenset[DepthType]
    valid_mask_available: bool
    tta_compatible: bool

    def __post_init__(self) -> None:
        if type(self.depth_types) is not frozenset:
            raise TypeError("depth_types must be a frozenset of DepthType values")
        if not self.depth_types:
            raise ValueError("depth_types must not be empty")
        if any(not isinstance(depth_type, DepthType) for depth_type in self.depth_types):
            raise TypeError("depth_types must contain only DepthType values")
        _validate_strict_bools(self, ("valid_mask_available", "tta_compatible"))


PerceptionCapabilities: TypeAlias = (
    DetectionCapabilities | SegmentationCapabilities | DepthCapabilities
)


@dataclass(frozen=True, slots=True)
class DetectorMetadata:
    """Traceable detector identity carried alongside canonical predictions."""

    model_name: str
    model_version: str
    config_hash: str

    def __post_init__(self) -> None:
        for field_name in ("model_name", "model_version", "config_hash"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class QualityConfig:
    """Technical model defaults; these are not Fleet Miner business thresholds."""

    blur_threshold: float = 0.1
    min_brightness: float = 0.1
    max_brightness: float = 0.9
    laplacian_scale: float = 1_000.0
    max_dimension: int = 512

    def __post_init__(self) -> None:
        if not math.isfinite(self.blur_threshold) or not 0 <= self.blur_threshold <= 1:
            raise ValueError("blur_threshold must be between 0 and 1")
        if not all(math.isfinite(value) for value in (self.min_brightness, self.max_brightness)) or not (
            0 <= self.min_brightness <= self.max_brightness <= 1
        ):
            raise ValueError("brightness thresholds must satisfy 0 <= min <= max <= 1")
        if not math.isfinite(self.laplacian_scale) or self.laplacian_scale <= 0:
            raise ValueError("laplacian_scale must be positive")
        if self.max_dimension < 3:
            raise ValueError("max_dimension must be at least 3")


class InferenceError(FleetMinerError):
    """Base error for local inference failures."""


class ImageReadError(InferenceError):
    """Raised when a frame image cannot be read as a local image."""


class DetectorModelLoadError(InferenceError):
    """Raised when a configured detector model cannot be initialized."""


class DetectorOutputError(InferenceError):
    """Raised when a backend emits invalid or inconsistent detections."""
