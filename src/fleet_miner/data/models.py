"""Data-ingestion models that remain independent of AI and persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import ArtifactReference, FrameRecord


class ValidationSeverity(StrEnum):
    ERROR = "ERROR"
    WARNING = "WARNING"


@dataclass(frozen=True, slots=True)
class SourceFrame:
    dataset_id: str
    native_id: str
    image_uri: str
    sample_id: str | None = None
    scene: str | None = None
    timestamp: int | None = None
    camera_channel: str | None = None
    prev_native_id: str | None = None
    next_native_id: str | None = None
    provided_frame_id: str | None = None
    task_capabilities: tuple[PerceptionTask, ...] | None = None
    ground_truth_refs: dict[PerceptionTask, tuple[ArtifactReference, ...]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_ref: str | None = None


@dataclass(frozen=True, slots=True)
class SourceItemError:
    code: str
    message: str
    source_ref: str | None = None
    field: str | None = None
    native_id: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    message: str
    severity: ValidationSeverity = ValidationSeverity.ERROR
    source_ref: str | None = None
    field: str | None = None
    native_id: str | None = None


@dataclass(frozen=True, slots=True)
class IndexResult:
    dataset_id: str
    frames: tuple[FrameRecord, ...]
    issues: tuple[ValidationIssue, ...]
    total_seen: int
    valid_count: int
    skipped_count: int
    compatibility: str
