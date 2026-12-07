"""Native semantic segmentation class-id mask support."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from fleet_miner.data.annotations.native import image_shape, resolve_annotation_path
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import AnnotationProvenance, AnnotationResolutionRequest, AnnotationResolutionResult, ArtifactReference

SEGMENTATION_MASK_PNG_V1 = "SEGMENTATION_MASK_PNG_V1"
SEGMENTATION_MASK_NPY_V1 = "SEGMENTATION_MASK_NPY_V1"


class SegmentationMaskAnnotationResolver:
    def __init__(self, *, source_type: str, image_root_uri: str | None, label_root_uri: str | None, dialect: str, ignore_label: int | None = None):
        self.source_type = source_type
        self.image_root_uri = image_root_uri
        self.label_root_uri = label_root_uri
        self.dialect = dialect
        self.ignore_label = ignore_label

    def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        if request.perception_task is not PerceptionTask.SEGMENTATION:
            raise ValueError("segmentation resolver supports segmentation only")
        extension = ".png" if self.dialect == SEGMENTATION_MASK_PNG_V1 else ".npy"
        provenance = AnnotationProvenance(source_kind="segmentation_mask", annotation_version=self.dialect)
        try:
            located = resolve_annotation_path(request.frame, source_type=self.source_type, image_root_uri=self.image_root_uri, label_root_uri=self.label_root_uri, extension=extension)
        except (ValueError, OSError):
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.INVALID, provenance=provenance, reason_code="ANNOTATION_PATH_OUTSIDE_ROOT")
        if located is None or not located[0].is_file():
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.MISSING, provenance=provenance)
        path, relative = located
        try:
            shape = image_shape(request.frame, source_root_uri=self.image_root_uri or self.label_root_uri)
            if self.dialect == SEGMENTATION_MASK_PNG_V1:
                with Image.open(path) as image:
                    if image.mode not in {"L", "P", "I;16", "I"}:
                        return self._invalid(provenance, "SEGMENTATION_COLOR_MASK_REQUIRES_MAPPING")
                    mask_shape = (image.height, image.width)
                    dtype = str(np.asarray(image).dtype)
            else:
                try:
                    array = np.load(path, allow_pickle=False)
                except ValueError:
                    return self._invalid(provenance, "SEGMENTATION_NPY_DTYPE_INVALID")
                if array.ndim != 2 or array.dtype.kind not in {"u", "i"}:
                    return self._invalid(provenance, "SEGMENTATION_NPY_DTYPE_INVALID")
                mask_shape, dtype = tuple(array.shape), str(array.dtype)
            if tuple(shape) != tuple(mask_shape):
                return self._invalid(provenance, "SEGMENTATION_SHAPE_MISMATCH")
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            ref = ArtifactReference(uri=str(path), artifact_type="segmentation_ground_truth", format=path.suffix.lstrip("."), shape=tuple(mask_shape), dtype=dtype, checksum=checksum, metadata={"encoding": "class_id_mask", "ignore_label": self.ignore_label} if self.ignore_label is not None else {"encoding": "class_id_mask"})
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.VALID, ground_truth_refs=(ref,), provenance=AnnotationProvenance(source_kind="segmentation_mask", source_ref=relative, annotation_version=self.dialect, checksum=checksum))
        except (OSError, ValueError, TypeError):
            return self._invalid(provenance, "SEGMENTATION_READ_ERROR")

    @staticmethod
    def _invalid(provenance: AnnotationProvenance, reason: str) -> AnnotationResolutionResult:
        return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.INVALID, provenance=provenance, reason_code=reason)
