"""Native dense depth map support for NumPy, uint16 PNG, and PFM."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image

from fleet_miner.data.annotations.native import image_shape, resolve_annotation_path
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import AnnotationProvenance, AnnotationResolutionRequest, AnnotationResolutionResult, ArtifactReference

DEPTH_NPY_V1 = "DEPTH_NPY_V1"
DEPTH_UINT16_PNG_V1 = "DEPTH_UINT16_PNG_V1"
DEPTH_PFM_V1 = "DEPTH_PFM_V1"


def _read_pfm(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    parts = raw.split(b"\n", 3)
    if len(parts) < 4 or parts[0] not in {b"Pf", b"PF"}:
        raise ValueError("PFM_HEADER_INVALID")
    channels = 1 if parts[0] == b"Pf" else 3
    match = re.fullmatch(rb"\s*(\d+)\s+(\d+)\s*", parts[1])
    if not match:
        raise ValueError("PFM_DIMENSIONS_INVALID")
    width, height = int(match.group(1)), int(match.group(2))
    scale = float(parts[2].strip())
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("PFM_SCALE_INVALID")
    dtype = "<f4" if scale < 0 else ">f4"
    count = width * height * channels
    values = np.frombuffer(parts[3], dtype=dtype, count=count)
    if values.size != count:
        raise ValueError("PFM_DATA_LENGTH_INVALID")
    values = values.reshape((height, width, channels) if channels == 3 else (height, width))
    return np.flipud(values)


class DepthMapAnnotationResolver:
    def __init__(self, *, source_type: str, image_root_uri: str | None, label_root_uri: str | None, dialect: str, depth_type: str | None, depth_scale: float | None, invalid_value: float | int | None):
        self.source_type, self.image_root_uri, self.label_root_uri = source_type, image_root_uri, label_root_uri
        self.dialect, self.depth_type, self.depth_scale, self.invalid_value = dialect, depth_type, depth_scale, invalid_value

    def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        if request.perception_task is not PerceptionTask.DEPTH:
            raise ValueError("depth resolver supports depth only")
        extension = {DEPTH_NPY_V1: ".npy", DEPTH_UINT16_PNG_V1: ".png", DEPTH_PFM_V1: ".pfm"}[self.dialect]
        provenance = AnnotationProvenance(source_kind="depth_map", annotation_version=self.dialect)
        try:
            located = resolve_annotation_path(request.frame, source_type=self.source_type, image_root_uri=self.image_root_uri, label_root_uri=self.label_root_uri, extension=extension)
        except (ValueError, OSError):
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.INVALID, provenance=provenance, reason_code="ANNOTATION_PATH_OUTSIDE_ROOT")
        if located is None or not located[0].is_file():
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.MISSING, provenance=provenance)
        path, relative = located
        try:
            expected = image_shape(request.frame, source_root_uri=self.image_root_uri or self.label_root_uri)
            if self.dialect == DEPTH_NPY_V1:
                try:
                    array = np.load(path, allow_pickle=False)
                except ValueError:
                    return self._invalid(provenance, "DEPTH_DTYPE_INVALID")
                if array.ndim != 2 or array.dtype.kind not in {"f", "i", "u"}:
                    return self._invalid(provenance, "DEPTH_DTYPE_INVALID")
                dtype = str(array.dtype)
            elif self.dialect == DEPTH_UINT16_PNG_V1:
                with Image.open(path) as image:
                    array = np.asarray(image)
                    if image.mode not in {"I;16", "I;16B", "I;16L"} or array.ndim != 2 or array.dtype.kind != "u":
                        return self._invalid(provenance, "DEPTH_UINT16_PNG_REQUIRED")
                dtype = str(array.dtype)
            else:
                array = _read_pfm(path)
                if array.ndim != 2:
                    return self._invalid(provenance, "DEPTH_PFM_GRAYSCALE_REQUIRED")
                dtype = str(array.dtype)
            if tuple(array.shape) != tuple(expected):
                return self._invalid(provenance, "DEPTH_SHAPE_MISMATCH")
            values = np.asarray(array, dtype=np.float64)
            valid = np.isfinite(values)
            if self.invalid_value is not None:
                valid &= values != self.invalid_value
            valid &= values > 0
            if not np.any(valid):
                return self._invalid(provenance, "DEPTH_NO_VALID_PIXELS")
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            metadata: dict[str, str | int | float | bool | None] = {}
            if self.depth_type is not None:
                metadata["depth_type"] = self.depth_type
            if self.depth_scale is not None:
                metadata["depth_scale"] = self.depth_scale
            if self.invalid_value is not None:
                metadata["invalid_value"] = self.invalid_value
            ref = ArtifactReference(uri=str(path), artifact_type="depth_ground_truth", format=path.suffix.lstrip("."), shape=tuple(array.shape), dtype=dtype, checksum=checksum, metadata=metadata)
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.VALID, ground_truth_refs=(ref,), provenance=AnnotationProvenance(source_kind="depth_map", source_ref=relative, annotation_version=self.dialect, checksum=checksum))
        except (OSError, ValueError, TypeError):
            return self._invalid(provenance, "DEPTH_READ_ERROR")

    @staticmethod
    def _invalid(provenance: AnnotationProvenance, reason: str) -> AnnotationResolutionResult:
        return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.INVALID, provenance=provenance, reason_code=reason)
