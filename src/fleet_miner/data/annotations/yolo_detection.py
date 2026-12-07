"""Configured native YOLO Detection TXT resolution for folder datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from fleet_miner.data.annotations.yolo_txt import (
    YOLO_DETECTION_TXT_V1,
    YoloDetectionSyntaxError,
    parse_yolo_detection_rows,
)
from fleet_miner.data.errors import DatasetValidationError
from fleet_miner.data.manifest import resolve_allowed_path, resolve_root_uri
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import (
    AnnotationProvenance,
    AnnotationResolutionRequest,
    AnnotationResolutionResult,
    ArtifactReference,
)


@dataclass(frozen=True, slots=True)
class YoloLabelRoot:
    """One explicit, independently configured source of YOLO label files."""

    source_id: str
    root_uri: str


@dataclass(frozen=True, slots=True)
class _ResolvedYoloLabelRoot:
    source_id: str
    path: Path


class YoloDetectionAnnotationResolver:
    """Resolve a frame through explicit image and label roots without scanning."""

    def __init__(self, image_root_uri: str, label_roots: tuple[YoloLabelRoot, ...]) -> None:
        if not isinstance(image_root_uri, str):
            raise DatasetValidationError("YOLO annotation image_root_uri must be a string")
        self._image_root = resolve_root_uri(image_root_uri)
        if not label_roots:
            raise DatasetValidationError("YOLO annotation resolver requires at least one label root")

        source_ids: set[str] = set()
        paths: set[Path] = set()
        resolved_roots: list[_ResolvedYoloLabelRoot] = []
        for root in label_roots:
            if not isinstance(root.source_id, str) or not isinstance(root.root_uri, str):
                raise DatasetValidationError("YOLO label root source_id and root_uri must be strings")
            source_id = root.source_id.strip()
            root_uri = root.root_uri.strip()
            if not source_id or not root_uri:
                raise DatasetValidationError("YOLO label root source_id and root_uri must be non-empty")
            if source_id in source_ids:
                raise DatasetValidationError(f"YOLO label root source_id is duplicated: {source_id!r}")
            resolved = resolve_root_uri(root_uri)
            if resolved in paths:
                raise DatasetValidationError("YOLO label root path is duplicated")
            source_ids.add(source_id)
            paths.add(resolved)
            resolved_roots.append(_ResolvedYoloLabelRoot(source_id, resolved))
        self._label_roots = tuple(resolved_roots)

    def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        if request.perception_task is not PerceptionTask.DETECTION:
            raise ValueError("YOLO Detection TXT resolver supports Detection only")
        if request.annotation_dialect != YOLO_DETECTION_TXT_V1:
            raise ValueError("YOLO Detection TXT resolver requires its explicit annotation dialect")

        try:
            image_path = resolve_allowed_path(request.frame.image_uri, self._image_root)
            relative_image = image_path.relative_to(self._image_root)
        except (DatasetValidationError, OSError):
            return self._invalid_mapping(request, "YOLO_FRAME_IMAGE_OUTSIDE_IMAGE_ROOT")

        candidates: list[tuple[_ResolvedYoloLabelRoot, Path, Path]] = []
        for label_root in self._label_roots:
            relative_label = relative_image.with_suffix(".txt")
            try:
                candidate = (label_root.path / relative_label).resolve()
            except OSError:
                return self._invalid_mapping(request, "YOLO_LABEL_CANDIDATE_OUTSIDE_LABEL_ROOT")
            if not candidate.is_relative_to(label_root.path):
                return self._invalid_mapping(request, "YOLO_LABEL_CANDIDATE_OUTSIDE_LABEL_ROOT")
            if candidate.is_file():
                candidates.append((label_root, candidate, relative_label))

        if not candidates:
            return AnnotationResolutionResult(
                outcome=AnnotationResolutionOutcome.MISSING,
                provenance=AnnotationProvenance(
                    source_kind="yolo_detection_txt",
                    annotation_version=YOLO_DETECTION_TXT_V1,
                    evidence={"annotation_dialect": YOLO_DETECTION_TXT_V1},
                ),
                evidence={"frame_id": request.frame.frame_id, "candidate_count": 0},
            )
        if len(candidates) > 1:
            return AnnotationResolutionResult(
                outcome=AnnotationResolutionOutcome.AMBIGUOUS,
                provenance=AnnotationProvenance(
                    source_kind="yolo_detection_txt",
                    annotation_version=YOLO_DETECTION_TXT_V1,
                    evidence={
                        "annotation_dialect": YOLO_DETECTION_TXT_V1,
                        "candidate_count": len(candidates),
                    },
                ),
                reason_code="YOLO_LABEL_AMBIGUOUS",
                evidence={"frame_id": request.frame.frame_id, "candidate_count": len(candidates)},
            )

        label_root, candidate, relative_label = candidates[0]
        try:
            content = candidate.read_bytes()
            rows = parse_yolo_detection_rows(content.decode("utf-8"))
        except (OSError, UnicodeDecodeError):
            return self._invalid_file(request, label_root, relative_label, None, "YOLO_LABEL_READ_ERROR")
        except YoloDetectionSyntaxError as error:
            return self._invalid_file(
                request,
                label_root,
                relative_label,
                content,
                "YOLO_LABEL_SYNTAX_INVALID",
                line_number=error.line_number,
            )

        checksum = hashlib.sha256(content).hexdigest()
        provenance = self._provenance(label_root, relative_label, checksum, object_count=len(rows))
        evidence = {
            "frame_id": request.frame.frame_id,
            "annotation_present": True,
            "object_count": len(rows),
            "label_source_id": label_root.source_id,
            "relative_label_path": relative_label.as_posix(),
            "annotation_dialect": YOLO_DETECTION_TXT_V1,
        }
        if not rows:
            return AnnotationResolutionResult(
                outcome=AnnotationResolutionOutcome.VALID,
                ground_truth_refs=(),
                provenance=provenance,
                evidence=evidence,
            )
        return AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.VALID,
            ground_truth_refs=(
                ArtifactReference(
                    uri=str(candidate),
                    artifact_type="detection_ground_truth",
                    format="txt",
                    checksum=checksum,
                ),
            ),
            provenance=provenance,
            evidence=evidence,
        )

    @staticmethod
    def _provenance(
        label_root: _ResolvedYoloLabelRoot,
        relative_label: Path,
        checksum: str | None,
        *,
        object_count: int | None = None,
    ) -> AnnotationProvenance:
        evidence: dict[str, str | int | float | bool | None] = {
            "annotation_dialect": YOLO_DETECTION_TXT_V1,
            "annotation_present": True,
            "label_source_id": label_root.source_id,
            "relative_label_path": relative_label.as_posix(),
        }
        if object_count is not None:
            evidence["object_count"] = object_count
        return AnnotationProvenance(
            source_kind="yolo_detection_txt",
            source_ref=relative_label.as_posix(),
            annotation_version=YOLO_DETECTION_TXT_V1,
            checksum=checksum,
            evidence=evidence,
        )

    def _invalid_file(
        self,
        request: AnnotationResolutionRequest,
        label_root: _ResolvedYoloLabelRoot,
        relative_label: Path,
        content: bytes | None,
        reason_code: str,
        *,
        line_number: int | None = None,
    ) -> AnnotationResolutionResult:
        evidence: dict[str, str | int | float | bool | None] = {
            "frame_id": request.frame.frame_id,
            "annotation_present": True,
            "label_source_id": label_root.source_id,
            "relative_label_path": relative_label.as_posix(),
            "annotation_dialect": YOLO_DETECTION_TXT_V1,
        }
        if line_number is not None:
            evidence["line_number"] = line_number
        checksum = None if content is None else hashlib.sha256(content).hexdigest()
        return AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.INVALID,
            provenance=self._provenance(label_root, relative_label, checksum),
            reason_code=reason_code,
            evidence=evidence,
        )

    @staticmethod
    def _invalid_mapping(request: AnnotationResolutionRequest, reason_code: str) -> AnnotationResolutionResult:
        return AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.INVALID,
            provenance=AnnotationProvenance(
                source_kind="yolo_detection_txt",
                annotation_version=YOLO_DETECTION_TXT_V1,
                evidence={"annotation_dialect": YOLO_DETECTION_TXT_V1},
            ),
            reason_code=reason_code,
            evidence={"frame_id": request.frame.frame_id},
        )
