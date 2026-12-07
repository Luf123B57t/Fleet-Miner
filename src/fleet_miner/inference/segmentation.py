"""Vendor-neutral SegFormer perception adapter.

The injected backend is responsible for returning references to already
materialized dense artifacts.  This adapter only validates and maps those
references to Fleet Miner's canonical segmentation output.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image
from pydantic import ValidationError

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import (
    ArtifactReference,
    FrameRecord,
    SegmentationOutput,
)
from fleet_miner.inference.models import InferenceError, SegmentationCapabilities

__all__ = ["SegFormerPerceptionAdapter"]


class _SegmentationModelLoadError(InferenceError):
    """Raised when an injected segmentation backend cannot be initialized."""


class _SegmentationOutputError(InferenceError):
    """Raised when an injected backend returns an invalid segmentation result."""


@dataclass(frozen=True, slots=True)
class _SegmentationBackendResult:
    """Private injection DTO containing only canonical artifact references."""

    mask_ref: ArtifactReference
    logits_ref: ArtifactReference | None
    probability_map_ref: ArtifactReference | None
    height: int
    width: int


@runtime_checkable
class _SegmentationBackend(Protocol):
    def predict(self, image: Image.Image) -> _SegmentationBackendResult:
        """Return references to artifacts materialized outside this adapter."""
        ...


_SegmentationBackendFactory = Callable[[str | None], _SegmentationBackend]
_ImageLoader = Callable[[FrameRecord], Image.Image]


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


class SegFormerPerceptionAdapter:
    """Task-aware segmentation adapter for an injected SegFormer backend."""

    task_type = PerceptionTask.SEGMENTATION
    model_family = "SegFormer"

    def __init__(
        self,
        *,
        model_id: str,
        model_version: str,
        checkpoint_ref: str | None,
        pixel_logits_available: bool,
        probability_map_available: bool,
        backend_factory: _SegmentationBackendFactory,
        image_loader: _ImageLoader,
    ) -> None:
        self._model_id = _non_empty_string(model_id, "model_id")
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
        self._backend: _SegmentationBackend | None = None
        self._capabilities = SegmentationCapabilities(
            pixel_logits_available=pixel_logits_available,
            probability_map_available=probability_map_available,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def checkpoint_ref(self) -> str | None:
        return self._checkpoint_ref

    @property
    def capabilities(self) -> SegmentationCapabilities:
        return self._capabilities

    def _load_backend(self) -> _SegmentationBackend:
        if self._backend is not None:
            return self._backend
        try:
            backend = self._backend_factory(self._checkpoint_ref)
        except Exception as exc:
            raise _SegmentationModelLoadError(
                f"failed to load segmentation backend '{self._model_id}'"
            ) from exc
        if not isinstance(backend, _SegmentationBackend):
            raise _SegmentationModelLoadError(
                f"segmentation backend '{self._model_id}' must implement predict(image)"
            )
        self._backend = backend
        return backend

    def predict(self, frame: FrameRecord) -> SegmentationOutput:
        image = self._image_loader(frame)
        result = self._load_backend().predict(image)
        if not isinstance(result, _SegmentationBackendResult):
            raise _SegmentationOutputError(
                "segmentation backend must return a backend-neutral segmentation result"
            )

        height = self._dimension(result.height, "height")
        width = self._dimension(result.width, "width")
        self._validate_signal_consistency(result)

        mask_ref = self._artifact_reference(result.mask_ref, "mask_ref")
        logits_ref = self._optional_artifact_reference(
            result.logits_ref,
            "logits_ref",
        )
        probability_map_ref = self._optional_artifact_reference(
            result.probability_map_ref,
            "probability_map_ref",
        )
        try:
            return SegmentationOutput(
                task_type=PerceptionTask.SEGMENTATION,
                mask_ref=mask_ref,
                logits_ref=logits_ref,
                probability_map_ref=probability_map_ref,
                height=height,
                width=width,
            )
        except ValidationError as exc:
            raise _SegmentationOutputError(
                "backend result does not satisfy canonical SegmentationOutput"
            ) from exc

    def _validate_signal_consistency(
        self,
        result: _SegmentationBackendResult,
    ) -> None:
        self._validate_signal(
            signal_name="pixel logits",
            available=self._capabilities.pixel_logits_available,
            reference=result.logits_ref,
        )
        self._validate_signal(
            signal_name="probability map",
            available=self._capabilities.probability_map_available,
            reference=result.probability_map_ref,
        )

    @staticmethod
    def _validate_signal(
        *,
        signal_name: str,
        available: bool,
        reference: object | None,
    ) -> None:
        if available and reference is None:
            raise _SegmentationOutputError(
                f"declared {signal_name} capability requires an artifact reference"
            )
        if not available and reference is not None:
            raise _SegmentationOutputError(
                f"{signal_name} artifact conflicts with declared backend capability"
            )

    @staticmethod
    def _dimension(value: object, field_name: str) -> int:
        if type(value) is not int or value <= 0:
            raise _SegmentationOutputError(
                f"{field_name} must be a positive integer"
            )
        return value

    @classmethod
    def _optional_artifact_reference(
        cls,
        value: object | None,
        field_name: str,
    ) -> ArtifactReference | None:
        if value is None:
            return None
        return cls._artifact_reference(value, field_name)

    @staticmethod
    def _artifact_reference(
        value: object,
        field_name: str,
    ) -> ArtifactReference:
        if not isinstance(value, ArtifactReference):
            raise _SegmentationOutputError(
                f"{field_name} must be a canonical ArtifactReference"
            )
        try:
            return ArtifactReference.model_validate(value.model_dump(mode="python"))
        except (TypeError, ValueError, ValidationError) as exc:
            raise _SegmentationOutputError(
                f"{field_name} is not a valid canonical ArtifactReference"
            ) from exc


class DeepLabPerceptionAdapter(SegFormerPerceptionAdapter):
    """Canonical semantic-segmentation adapter for exact torchvision DeepLabV3 profiles."""

    model_family = "DeepLab"
