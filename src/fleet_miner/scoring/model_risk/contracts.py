"""Small runtime seams used by task-specific model-risk scorers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real
from typing import Protocol, runtime_checkable

from fleet_miner.domain.enums import DepthType
from fleet_miner.domain.models import (
    ArtifactReference,
    FrameRecord,
    PredictionOutput,
)
from fleet_miner.inference.models import PerceptionCapabilities
from fleet_miner.scoring.normalization import FrozenECDFNormalizer


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ModelRiskIdentity:
    model_id: str
    model_version: str
    config_hash: str
    method_config_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "model_id",
            "model_version",
            "config_hash",
            "method_config_version",
        ):
            object.__setattr__(self, field_name, _text(getattr(self, field_name), field_name))


@dataclass(frozen=True, slots=True)
class ModelRiskContext:
    """Ephemeral context around canonical frame, prediction and capabilities."""

    frame: FrameRecord
    prediction: PredictionOutput
    capabilities: PerceptionCapabilities
    identity: ModelRiskIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.frame, FrameRecord):
            raise TypeError("frame must be a canonical FrameRecord")
        if self.prediction.task_type is not self.capabilities.task_type:
            raise ValueError("prediction task must match capability task")


@dataclass(frozen=True, slots=True)
class CalibrationIdentity:
    calibration_id: str
    dataset_id: str
    method: str
    model: ModelRiskIdentity

    def __post_init__(self) -> None:
        for field_name in ("calibration_id", "dataset_id", "method"):
            object.__setattr__(self, field_name, _text(getattr(self, field_name), field_name))
        if not isinstance(self.model, ModelRiskIdentity):
            raise TypeError("model must be a ModelRiskIdentity")


@dataclass(frozen=True, slots=True)
class DenseArray:
    """Backend-neutral immutable dense array with row-major flattened values."""

    shape: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.shape) is not tuple or not self.shape:
            raise TypeError("shape must be a non-empty tuple")
        if any(type(size) is not int or size < 0 for size in self.shape):
            raise ValueError("shape dimensions must be non-negative integers")
        if type(self.values) is not tuple:
            raise TypeError("values must be a tuple")
        expected = math.prod(self.shape)
        if len(self.values) != expected:
            raise ValueError("values length must match shape")
        converted = tuple(_finite(value, "values") for value in self.values)
        object.__setattr__(self, "values", converted)


@dataclass(frozen=True, slots=True)
class PreNMSInstanceEvidence:
    instance_index: int
    pre_nms_count: int
    prediction_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.instance_index) is not int or self.instance_index < 0:
            raise ValueError("instance_index must be a non-negative integer")
        if type(self.pre_nms_count) is not int or self.pre_nms_count < 0:
            raise ValueError("pre_nms_count must be a non-negative integer")
        if self.prediction_id is not None:
            object.__setattr__(self, "prediction_id", _text(self.prediction_id, "prediction_id"))


@dataclass(frozen=True, slots=True)
class PreNMSDetectionBatch:
    frame_id: str
    evidence: tuple[PreNMSInstanceEvidence, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_id", _text(self.frame_id, "frame_id"))
        if type(self.evidence) is not tuple or any(
            not isinstance(item, PreNMSInstanceEvidence) for item in self.evidence
        ):
            raise TypeError("evidence must be a tuple of PreNMSInstanceEvidence")


class TTATransformKind(StrEnum):
    ORIGINAL = "original"
    HORIZONTAL_FLIP = "horizontal_flip"
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    GAMMA = "gamma"


@dataclass(frozen=True, slots=True)
class TTATransform:
    kind: TTATransformKind
    factor: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TTATransformKind):
            raise TypeError("kind must be a TTATransformKind")
        photometric = {
            TTATransformKind.BRIGHTNESS,
            TTATransformKind.CONTRAST,
            TTATransformKind.GAMMA,
        }
        if self.kind in photometric:
            factor = _finite(self.factor, "factor")
            if factor <= 0:
                raise ValueError("photometric transform factor must be positive")
            object.__setattr__(self, "factor", factor)
        elif self.factor is not None:
            raise ValueError("geometric/original transforms must not define factor")


@dataclass(frozen=True, slots=True)
class TTAPolicy:
    transforms: tuple[TTATransform, ...]

    def __post_init__(self) -> None:
        if type(self.transforms) is not tuple or any(
            not isinstance(item, TTATransform) for item in self.transforms
        ):
            raise TypeError("transforms must be a tuple of TTATransform")
        if len(self.transforms) < 2:
            raise ValueError("TTA policy requires at least two transforms")
        originals = sum(
            transform.kind is TTATransformKind.ORIGINAL for transform in self.transforms
        )
        if originals != 1:
            raise ValueError("TTA policy requires exactly one original transform")


@dataclass(frozen=True, slots=True)
class TTAPass:
    transform: TTATransform
    output: PredictionOutput
    canvas_width: int
    canvas_height: int

    def __post_init__(self) -> None:
        if not isinstance(self.transform, TTATransform):
            raise TypeError("transform must be a TTATransform")
        for field_name in ("canvas_width", "canvas_height"):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class LIUSClassParameters:
    class_id: int
    beta0: float
    beta1: float
    beta2: float
    ontology_version: str
    calibration: CalibrationIdentity

    def __post_init__(self) -> None:
        if type(self.class_id) is not int or self.class_id < 0:
            raise ValueError("class_id must be a non-negative integer")
        for field_name in ("beta0", "beta1", "beta2"):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name))
        object.__setattr__(
            self,
            "ontology_version",
            _text(self.ontology_version, "ontology_version"),
        )
        if not isinstance(self.calibration, CalibrationIdentity):
            raise TypeError("calibration must be a CalibrationIdentity")


@runtime_checkable
class PreNMSProvider(Protocol):
    def collect(self, frame: FrameRecord, prediction: PredictionOutput) -> PreNMSDetectionBatch:
        ...


@runtime_checkable
class TTAExecutor(Protocol):
    def run(
        self,
        frame: FrameRecord,
        policy: TTAPolicy,
        *,
        canonical_prediction: PredictionOutput,
    ) -> tuple[TTAPass, ...]:
        ...


@runtime_checkable
class DenseArtifactReader(Protocol):
    def read(self, reference: ArtifactReference) -> DenseArray:
        ...


@runtime_checkable
class LIUSCalibrationProvider(Protocol):
    def get(
        self,
        calibration: CalibrationIdentity,
        class_id: int,
    ) -> LIUSClassParameters | None:
        ...


@runtime_checkable
class SpatialFeatureExtractor(Protocol):
    def extract(self, entropy_map: DenseArray) -> tuple[float, ...]:
        ...


@runtime_checkable
class GMMScoreProvider(Protocol):
    def score_nll(
        self,
        features: tuple[float, ...],
        calibration: CalibrationIdentity,
    ) -> float | None:
        ...


@runtime_checkable
class ECDFProvider(Protocol):
    def get(self, calibration: CalibrationIdentity) -> FrozenECDFNormalizer | None:
        ...


@runtime_checkable
class DepthValidityPolicy(Protocol):
    def valid_mask(self, depth: DenseArray, depth_type: DepthType) -> tuple[bool, ...]:
        ...
