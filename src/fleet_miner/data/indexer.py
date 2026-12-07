"""Dataset-agnostic deterministic frame indexing."""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from fleet_miner.data.errors import DatasetValidationError, IndexingError
from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.manifest import resolve_allowed_path, validate_local_image
from fleet_miner.data.models import (
    FrameRecord,
    IndexResult,
    SourceFrame,
    SourceItemError,
    ValidationIssue,
)


class FrameIndexer:
    def __init__(self, root: Path, *, artifact_roots: Iterable[Path] = (), skip_invalid: bool = False) -> None:
        self.root = root.resolve()
        self.artifact_roots = tuple(path.resolve() for path in artifact_roots)
        self.skip_invalid = skip_invalid

    def _fail(self, issue: ValidationIssue, issues: list[ValidationIssue]) -> None:
        if not self.skip_invalid:
            raise IndexingError(f"{issue.code}: {issue.message}")
        issues.append(issue)

    @staticmethod
    def _issue(error: SourceItemError) -> ValidationIssue:
        return ValidationIssue(
            code=error.code,
            message=error.message,
            source_ref=error.source_ref,
            field=error.field,
            native_id=error.native_id,
        )

    @staticmethod
    def _identity(source: SourceFrame) -> tuple[str, str, str | None]:
        return source.dataset_id, source.native_id, source.camera_channel

    @staticmethod
    def _sort_key(frame: FrameRecord) -> tuple[object, ...]:
        if frame.scene is not None and frame.timestamp is not None:
            return 0, frame.scene, frame.timestamp, frame.camera_channel or "", frame.native_id, frame.image_uri
        return 1, frame.image_uri, frame.native_id, frame.camera_channel or ""

    def _validate_source(self, source: SourceFrame) -> ValidationIssue | None:
        for field in ("dataset_id", "native_id", "image_uri"):
            value = getattr(source, field)
            if not isinstance(value, str) or not value.strip():
                return ValidationIssue("INVALID_FIELD", f"{field} must be a non-empty string", source_ref=source.source_ref, field=field, native_id=source.native_id)
        if source.timestamp is not None and (
            isinstance(source.timestamp, bool) or not isinstance(source.timestamp, int) or source.timestamp < 0
        ):
            return ValidationIssue("INVALID_TIMESTAMP", "timestamp must be an integer >= 0 or null", source_ref=source.source_ref, field="timestamp", native_id=source.native_id)
        if source.camera_channel is not None and (
            not isinstance(source.camera_channel, str) or not source.camera_channel.strip()
        ):
            return ValidationIssue("INVALID_CAMERA_CHANNEL", "camera_channel must be a non-empty string or null", source_ref=source.source_ref, field="camera_channel", native_id=source.native_id)
        if not isinstance(source.metadata, dict):
            return ValidationIssue("INVALID_METADATA", "metadata must be an object", source_ref=source.source_ref, field="metadata", native_id=source.native_id)
        try:
            FrameRecord.model_validate(
                {
                    "dataset_id": source.dataset_id,
                    "frame_id": "source-validation",
                    "native_id": source.native_id,
                    "image_uri": source.image_uri,
                    "scene": source.scene,
                    "timestamp": source.timestamp,
                    "sample_id": source.sample_id,
                    "camera_channel": source.camera_channel,
                    "task_capabilities": source.task_capabilities,
                    "ground_truth_refs": source.ground_truth_refs,
                    "metadata": source.metadata,
                }
            )
        except ValidationError as error:
            return ValidationIssue("INVALID_FRAME_METADATA", str(error), source_ref=source.source_ref, native_id=source.native_id)
        return None

    @staticmethod
    def _metadata_with_provenance(source: SourceFrame) -> tuple[dict, ValidationIssue | None]:
        metadata = copy.deepcopy(source.metadata)
        reserved = metadata.get("_ingestion")
        if reserved is None:
            reserved = {}
            metadata["_ingestion"] = reserved
        if not isinstance(reserved, dict):
            return metadata, ValidationIssue(
                "RESERVED_METADATA_CONFLICT",
                "metadata._ingestion must be an object when supplied",
                source_ref=source.source_ref,
                field="metadata._ingestion",
                native_id=source.native_id,
            )
        existing = reserved.get("source_native_id")
        if existing is not None and existing != source.native_id:
            return metadata, ValidationIssue(
                "RESERVED_METADATA_CONFLICT",
                "metadata._ingestion.source_native_id conflicts with source native identity",
                source_ref=source.source_ref,
                field="metadata._ingestion.source_native_id",
                native_id=source.native_id,
            )
        reserved["source_native_id"] = source.native_id
        return metadata, None

    def index(self, source_frames: Iterable[SourceFrame | SourceItemError], dataset_id: str) -> IndexResult:
        issues: list[ValidationIssue] = []
        valid_sources: list[SourceFrame] = []
        total_seen = 0
        for item in source_frames:
            total_seen += 1
            if isinstance(item, SourceItemError):
                self._fail(self._issue(item), issues)
                continue
            if item.dataset_id != dataset_id:
                self._fail(
                    ValidationIssue("DATASET_ID_MISMATCH", "source dataset_id does not match requested dataset", source_ref=item.source_ref, field="dataset_id", native_id=item.native_id),
                    issues,
                )
                continue
            if issue := self._validate_source(item):
                self._fail(issue, issues)
                continue
            valid_sources.append(item)

        groups: dict[tuple[str, str, str | None], list[SourceFrame]] = defaultdict(list)
        for source in valid_sources:
            groups[self._identity(source)].append(source)
        duplicate_sources = {id(source) for group in groups.values() if len(group) > 1 for source in group}
        for source in valid_sources:
            if id(source) in duplicate_sources:
                self._fail(
                    ValidationIssue("DUPLICATE_SOURCE_IDENTITY", "duplicate dataset_id/native_id/camera_channel", source_ref=source.source_ref, field="native_id", native_id=source.native_id),
                    issues,
                )
        valid_sources = [source for source in valid_sources if id(source) not in duplicate_sources]

        indexed: list[tuple[SourceFrame, str, dict]] = []
        for source in valid_sources:
            try:
                image_path = resolve_allowed_path(source.image_uri, self.root, self.artifact_roots)
                validate_local_image(image_path)
            except DatasetValidationError as error:
                code = "CORRUPT_IMAGE" if str(error).startswith("Corrupt image") else "INVALID_IMAGE_PATH"
                self._fail(ValidationIssue(code, str(error), source_ref=source.source_ref, field="image_uri", native_id=source.native_id), issues)
                continue
            frame_id = generate_frame_id(source.dataset_id, source.native_id, source.camera_channel)
            if source.provided_frame_id is not None and source.provided_frame_id != frame_id:
                self._fail(
                    ValidationIssue("PROVIDED_FRAME_ID_MISMATCH", "provided_frame_id does not match locked UUID5 rule", source_ref=source.source_ref, field="provided_frame_id", native_id=source.native_id),
                    issues,
                )
                continue
            metadata, issue = self._metadata_with_provenance(source)
            if issue:
                self._fail(issue, issues)
                continue
            indexed.append((source, frame_id, metadata))

        identity_to_frame_id = {self._identity(source): frame_id for source, frame_id, _ in indexed}
        records: list[FrameRecord] = []
        for source, frame_id, metadata in indexed:
            links: dict[str, str | None] = {}
            link_failed = False
            for native_relation, frame_relation in (("prev_native_id", "prev_frame_id"), ("next_native_id", "next_frame_id")):
                related_native_id = getattr(source, native_relation)
                if related_native_id is None:
                    links[frame_relation] = None
                    continue
                if related_native_id == source.native_id:
                    self._fail(ValidationIssue("SELF_TEMPORAL_LINK", f"{native_relation} cannot self-reference", source_ref=source.source_ref, field=native_relation, native_id=source.native_id), issues)
                    link_failed = True
                    break
                related_id = identity_to_frame_id.get((source.dataset_id, related_native_id, source.camera_channel))
                if related_id is None:
                    self._fail(ValidationIssue("BROKEN_TEMPORAL_LINK", f"{native_relation} does not resolve in indexed input", source_ref=source.source_ref, field=native_relation, native_id=source.native_id), issues)
                    link_failed = True
                    break
                links[frame_relation] = related_id
            if link_failed:
                continue
            records.append(
                FrameRecord(
                    dataset_id=source.dataset_id,
                    frame_id=frame_id,
                    native_id=source.native_id,
                    image_uri=source.image_uri,
                    sample_id=source.sample_id,
                    scene=source.scene,
                    timestamp=source.timestamp,
                    camera_channel=source.camera_channel,
                    prev_frame_id=links["prev_frame_id"],
                    next_frame_id=links["next_frame_id"],
                    task_capabilities=source.task_capabilities,
                    ground_truth_refs=source.ground_truth_refs,
                    metadata=metadata,
                )
            )

        if not records:
            raise IndexingError("NO_VALID_FRAMES: no valid frames remain after ingestion validation")
        records.sort(key=self._sort_key)
        compatibility = "FULL" if all(frame.scene is not None and frame.timestamp is not None for frame in records) else "CORE"
        return IndexResult(
            dataset_id=dataset_id,
            frames=tuple(records),
            issues=tuple(issues),
            total_seen=total_seen,
            valid_count=len(records),
            skipped_count=total_seen - len(records),
            compatibility=compatibility,
        )
