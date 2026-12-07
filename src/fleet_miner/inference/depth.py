"""Vendor-neutral Depth Anything perception adapter.

The injected backend supplies references to already materialized depth
artifacts.  This adapter only validates and maps those references to Fleet
Miner's canonical depth output.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image
from pydantic import ValidationError

from fleet_miner.domain.enums import DepthType, PerceptionTask
from fleet_miner.domain.models import (
    ArtifactReference,
    DepthOutput,
    FrameRecord,
)
from fleet_miner.inference.models import DepthCapabilities, InferenceError

__all__ = ["DepthAnythingPerceptionAdapter"]


class _DepthModelLoadError(InferenceError):
    """Raised when an injected depth backend cannot be initialized."""


class _DepthOutputError(InferenceError):
    """Raised when an injected backend returns an invalid depth result."""


@dataclass(frozen=True, slots=True)
class _DepthBackendResult:
    """Private injection DTO containing only canonical artifact references."""

    depth_map_ref: ArtifactReference
    depth_type: DepthType
    valid_mask_ref: ArtifactReference | None
    height: int | None
    width: int | None


@runtime_checkable
class _DepthBackend(Protocol):
    def predict(self, image: Image.Image) -> _DepthBackendResult:
        """Return references to artifacts materialized outside this adapter."""
        ...


_DepthBackendFactory = Callable[[str | None], _DepthBackend]
_ImageLoader = Callable[[FrameRecord], Image.Image]


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


class DepthAnythingPerceptionAdapter:
    """Task-aware depth adapter for an injected Depth Anything backend."""

    task_type = PerceptionTask.DEPTH
    model_family = "Depth Anything"

    def __init__(
        self,
        *,
        model_id: str,
        model_version: str,
        checkpoint_ref: str | None,
        depth_types: frozenset[DepthType],
        valid_mask_available: bool,
        tta_compatible: bool,
        backend_factory: _DepthBackendFactory,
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
        self._backend: _DepthBackend | None = None
        self._capabilities = DepthCapabilities(
            depth_types=depth_types,
            valid_mask_available=valid_mask_available,
            tta_compatible=tta_compatible,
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
    def capabilities(self) -> DepthCapabilities:
        return self._capabilities

    def _load_backend(self) -> _DepthBackend:
        if self._backend is not None:
            return self._backend
        try:
            backend = self._backend_factory(self._checkpoint_ref)
        except Exception as exc:
            raise _DepthModelLoadError(
                f"failed to load depth backend '{self._model_id}'"
            ) from exc
        if not isinstance(backend, _DepthBackend):
            raise _DepthModelLoadError(
                f"depth backend '{self._model_id}' must implement predict(image)"
            )
        self._backend = backend
        return backend

    def predict(self, frame: FrameRecord) -> DepthOutput:
        image = self._image_loader(frame)
        return self.predict_transformed_image(frame, image)

    def predict_transformed_image(self, frame: FrameRecord, image: Image.Image) -> DepthOutput:
        """Predict an already transformed image using the cached backend."""
        del frame
        result = self._load_backend().predict(image)
        if not isinstance(result, _DepthBackendResult):
            raise _DepthOutputError(
                "Depth Anything backend must return a backend-neutral depth result"
            )

        depth_type = self._depth_type(result.depth_type)
        self._validate_mask_consistency(result.valid_mask_ref)
        depth_map_ref = self._artifact_reference(
            result.depth_map_ref,
            "depth_map_ref",
        )
        valid_mask_ref = self._optional_artifact_reference(
            result.valid_mask_ref,
            "valid_mask_ref",
        )
        height = self._optional_dimension(result.height, "height")
        width = self._optional_dimension(result.width, "width")

        try:
            return DepthOutput(
                task_type=PerceptionTask.DEPTH,
                depth_map_ref=depth_map_ref,
                depth_type=depth_type,
                valid_mask_ref=valid_mask_ref,
                height=height,
                width=width,
            )
        except ValidationError as exc:
            raise _DepthOutputError(
                "backend result does not satisfy canonical DepthOutput"
            ) from exc

    def _depth_type(self, value: object) -> DepthType:
        if not isinstance(value, DepthType):
            raise _DepthOutputError("depth_type must be a canonical DepthType")
        if value not in self._capabilities.depth_types:
            raise _DepthOutputError(
                f"depth_type '{value.value}' is not declared by backend capabilities"
            )
        return value

    def _validate_mask_consistency(self, reference: object | None) -> None:
        available = self._capabilities.valid_mask_available
        if available and reference is None:
            raise _DepthOutputError(
                "declared valid-mask capability requires an artifact reference"
            )
        if not available and reference is not None:
            raise _DepthOutputError(
                "valid-mask artifact conflicts with declared backend capability"
            )

    @staticmethod
    def _optional_dimension(value: object | None, field_name: str) -> int | None:
        if value is None:
            return None
        if type(value) is not int or value <= 0:
            raise _DepthOutputError(f"{field_name} must be a positive integer")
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
            raise _DepthOutputError(
                f"{field_name} must be a canonical ArtifactReference"
            )
        try:
            return ArtifactReference.model_validate(value.model_dump(mode="python"))
        except (TypeError, ValueError) as exc:
            raise _DepthOutputError(
                f"{field_name} is not a valid canonical ArtifactReference"
            ) from exc
