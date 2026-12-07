"""Domain models for Fleet Miner and the canonical AI output contract."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from fleet_miner.domain.enums import (
    AnnotationResolutionOutcome,
    BBoxFormat,
    BBoxUnit,
    DatasetOrganization,
    DepthType,
    MemoryScoreStatus,
    PerceptionTask,
    ProcessingStatus,
    QualityStatus,
    RunStatus,
    SelectionReasonCode,
    SelectionStatus,
    SelectionStrategy,
    UncertaintyStatus,
)


# Foundation public models. Keep these stable for application ports and integrations.
class FrameRecord(BaseModel):
    """Canonical runtime frame shared by ingestion and downstream adapters."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    frame_id: str = Field(..., min_length=1)
    native_id: str = Field(..., min_length=1)
    image_uri: str = Field(..., min_length=1)
    scene: str | None = Field(
        default=None,
        min_length=1,
        validation_alias=AliasChoices("scene", "scene_id"),
        serialization_alias="scene",
    )
    timestamp: StrictInt | None = Field(default=None, ge=0)
    sample_id: str | None = Field(default=None, min_length=1)
    camera_channel: str | None = Field(default=None, min_length=1)
    prev_frame_id: str | None = Field(default=None, min_length=1)
    next_frame_id: str | None = Field(default=None, min_length=1)
    task_capabilities: tuple[PerceptionTask, ...] | None = None
    ground_truth_refs: dict[PerceptionTask, tuple["ArtifactReference", ...]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, str] = Field(default_factory=dict)

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_legacy_datetime_timestamp(cls, value: object) -> object:
        if not isinstance(value, datetime):
            return value
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("legacy datetime timestamp must include a timezone")
        utc_value = value.astimezone(UTC)
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        delta = utc_value - epoch
        return ((delta.days * 86_400 + delta.seconds) * 1_000_000) + delta.microseconds

    @model_validator(mode="after")
    def normalize_task_metadata(self) -> "FrameRecord":
        if self.task_capabilities is not None:
            if len(self.task_capabilities) != len(set(self.task_capabilities)):
                raise ValueError("task_capabilities must not contain duplicates")
            self.task_capabilities = tuple(sorted(self.task_capabilities, key=lambda task: task.value))
        if self.ground_truth_refs is not None:
            self.ground_truth_refs = dict(
                sorted(self.ground_truth_refs.items(), key=lambda item: item[0].value)
            )
        return self

    @property
    def scene_id(self) -> str | None:
        """Deprecated compatibility accessor; new code must use ``scene``."""

        return self.scene


class ObjectPrediction(BaseModel):
    prediction_id: str = Field(..., min_length=1)
    frame_id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    confidence: FiniteFloat = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class EmbeddingMetadata(BaseModel):
    frame_id: str = Field(..., min_length=1)
    embedding_uri: str = Field(..., min_length=1)
    encoder_name: str = Field(..., min_length=1)
    dimensions: int = Field(..., gt=0)


class SelectionRun(BaseModel):
    run_id: str = Field(..., min_length=1)
    strategy: SelectionStrategy
    status: RunStatus
    seed: int = Field(..., ge=0)
    config_uri: str | None = None
    created_at: datetime


class ProvenanceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)
    config_version: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    model_version: str = Field(..., min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    model_family: str | None = Field(default=None, min_length=1)
    checkpoint_ref: str | None = Field(default=None, min_length=1)
    config_hash: str | None = Field(default=None, min_length=1)
    encoder_name: str = Field(..., min_length=1)
    encoder_version: str = Field(..., min_length=1)
    processed_at: datetime


class QualityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: QualityStatus
    blur_score: FiniteFloat = Field(ge=0, le=1)
    brightness_score: FiniteFloat = Field(ge=0, le=1)
    privacy_status: str | None = None
    reasons: list[str] = Field(default_factory=list)


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_id: int = Field(ge=0)
    class_name: str = Field(..., min_length=1)
    confidence: FiniteFloat = Field(ge=0, le=1)
    bbox: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    bbox_format: BBoxFormat
    bbox_unit: BBoxUnit
    prediction_id: str | None = Field(default=None, min_length=1)
    class_probabilities: dict[str, FiniteFloat] | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ArtifactReference(BaseModel):
    """Stable reference to a dense artifact; bytes never belong in the contract."""

    model_config = ConfigDict(extra="forbid")

    uri: str = Field(..., min_length=1)
    artifact_type: str = Field(..., min_length=1)
    format: str | None = Field(default=None, min_length=1)
    shape: tuple[int, ...] | None = None
    dtype: str | None = Field(default=None, min_length=1)
    checksum: str | None = Field(default=None, min_length=1)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AnnotationProvenance(BaseModel):
    """Portable evidence about the source used to resolve ground truth."""

    model_config = ConfigDict(extra="forbid")

    source_kind: str = Field(..., min_length=1)
    source_ref: str | None = Field(default=None, min_length=1)
    annotation_version: str | None = Field(default=None, min_length=1)
    checksum: str | None = Field(default=None, min_length=1)
    evidence: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AnnotationResolutionRequest(BaseModel):
    """Pure input to a task- and dialect-aware annotation resolver."""

    model_config = ConfigDict(extra="forbid")

    frame: FrameRecord
    perception_task: PerceptionTask
    annotation_dialect: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)


class AnnotationResolutionResult(BaseModel):
    """Canonical, fail-closed result of annotation resolution for one frame."""

    model_config = ConfigDict(extra="forbid")

    outcome: AnnotationResolutionOutcome
    ground_truth_refs: tuple[ArtifactReference, ...] | None = None
    provenance: AnnotationProvenance | None = None
    reason_code: str | None = Field(default=None, min_length=1)
    evidence: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_outcome_payload(self) -> "AnnotationResolutionResult":
        if self.outcome is AnnotationResolutionOutcome.VALID:
            if self.reason_code is not None:
                raise ValueError("valid annotation resolution must not include reason_code")
            # An empty tuple is valid for a structurally valid negative detection image.
            if self.ground_truth_refs is None:
                self.ground_truth_refs = ()
        elif self.outcome is AnnotationResolutionOutcome.MISSING:
            if self.ground_truth_refs is not None:
                raise ValueError("missing annotation resolution must not include ground_truth_refs")
            if self.reason_code is not None:
                raise ValueError("missing annotation resolution must not include reason_code")
        else:
            if self.ground_truth_refs is not None:
                raise ValueError("invalid or ambiguous annotation resolution must not include ground_truth_refs")
            if self.reason_code is None:
                raise ValueError("invalid or ambiguous annotation resolution requires reason_code")
        return self


class DatasetPartition(BaseModel):
    """Canonical ordered L/U membership without duplicating frame truth."""

    model_config = ConfigDict(extra="forbid")

    perception_task: PerceptionTask
    organization: DatasetOrganization
    current_dataset_id: str = Field(..., min_length=1)
    labeled_source_dataset_id: str | None = Field(default=None, min_length=1)
    labeled_frame_ids: tuple[str, ...]
    unlabeled_frame_ids: tuple[str, ...]
    annotation_provenance: AnnotationProvenance
    schema_version: str = Field(default="fleet-miner-dataset-partition/1.0", min_length=1)
    partition_hash: str | None = Field(default=None, min_length=1)
    partition_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def canonicalize_and_validate(self) -> "DatasetPartition":
        labeled = tuple(sorted(self.labeled_frame_ids))
        unlabeled = tuple(sorted(self.unlabeled_frame_ids))
        if not labeled or not unlabeled:
            raise ValueError("dataset partition requires non-empty labeled and unlabeled frame sets")
        if any(not frame_id.strip() for frame_id in (*labeled, *unlabeled)):
            raise ValueError("dataset partition frame ids must be non-empty")
        if len(labeled) != len(set(labeled)) or len(unlabeled) != len(set(unlabeled)):
            raise ValueError("dataset partition frame sets must not contain duplicates")
        if set(labeled).intersection(unlabeled):
            raise ValueError("dataset partition labeled and unlabeled frame sets must be disjoint")
        if self.organization is DatasetOrganization.MIXED:
            if self.labeled_source_dataset_id is not None:
                raise ValueError("mixed dataset partition must use the current dataset as its label source")
        elif (
            self.labeled_source_dataset_id is None
            or self.labeled_source_dataset_id == self.current_dataset_id
        ):
            raise ValueError("separate dataset partition requires a distinct labeled source dataset")

        self.labeled_frame_ids = labeled
        self.unlabeled_frame_ids = unlabeled
        payload = {
            "schema_version": self.schema_version,
            "perception_task": self.perception_task.value,
            "organization": self.organization.value,
            "current_dataset_id": self.current_dataset_id,
            "labeled_source_dataset_id": self.labeled_source_dataset_id,
            "labeled_frame_ids": labeled,
            "unlabeled_frame_ids": unlabeled,
            "annotation_provenance": self.annotation_provenance.model_dump(mode="json"),
        }
        canonical_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if self.partition_hash is not None and self.partition_hash != canonical_hash:
            raise ValueError("dataset partition hash does not match its canonical payload")
        canonical_id = f"partition-{canonical_hash[:24]}"
        if self.partition_id is not None and self.partition_id != canonical_id:
            raise ValueError("dataset partition id does not match its canonical payload")
        self.partition_hash = canonical_hash
        self.partition_id = canonical_id
        return self


class DetectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal[PerceptionTask.DETECTION]
    instances: list[PredictionRecord] = Field(default_factory=list)


class SegmentationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal[PerceptionTask.SEGMENTATION]
    mask_ref: ArtifactReference
    logits_ref: ArtifactReference | None = None
    probability_map_ref: ArtifactReference | None = None
    height: int = Field(gt=0)
    width: int = Field(gt=0)
    regions: list[dict[str, str | int | float | bool | None]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_probability_artifact(self) -> "SegmentationOutput":
        if self.logits_ref is None and self.probability_map_ref is None:
            raise ValueError("segmentation output requires logits_ref or probability_map_ref")
        return self


class DepthOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal[PerceptionTask.DEPTH]
    depth_map_ref: ArtifactReference
    depth_type: DepthType
    valid_mask_ref: ArtifactReference | None = None
    native_uncertainty_ref: ArtifactReference | None = None
    height: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, gt=0)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


PredictionOutput = Annotated[
    DetectionOutput | SegmentationOutput | DepthOutput,
    Field(discriminator="task_type"),
]


class UncertaintyResult(BaseModel):
    """Task-specific model-risk result, separate from novelty, rarity and diversity."""

    model_config = ConfigDict(extra="forbid")

    task_type: PerceptionTask
    method: str = Field(..., min_length=1)
    status: UncertaintyStatus
    frame_score_raw: FiniteFloat | None = None
    frame_score_normalized: FiniteFloat | None = Field(default=None, ge=0, le=1)
    uncertainty_map_ref: ArtifactReference | None = None
    instance_scores: list[dict[str, str | int | float | bool | None]] = Field(default_factory=list)
    components: dict[str, FiniteFloat | str | bool | None] = Field(default_factory=dict)
    method_config_version: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    model_version: str | None = Field(default=None, min_length=1)
    config_hash: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_score_status(self) -> "UncertaintyResult":
        no_score_statuses = {
            UncertaintyStatus.UNSUPPORTED,
            UncertaintyStatus.UNCALIBRATED,
            UncertaintyStatus.NO_PREDICTION,
            UncertaintyStatus.NO_DETECTION,
            UncertaintyStatus.ERROR,
        }
        if self.status in no_score_statuses and (
            self.frame_score_raw is not None or self.frame_score_normalized is not None
        ):
            raise ValueError("uncertainty scores must be null for a non-scoring status")
        if self.status is UncertaintyStatus.OK and self.frame_score_normalized is None:
            raise ValueError("ok uncertainty result requires frame_score_normalized")
        return self


class EmbeddingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_uri: str = Field(..., min_length=1)
    dimension: int = Field(gt=0)
    dtype: str = Field(..., min_length=1)
    normalized: bool
    encoder_name: str = Field(..., min_length=1)
    encoder_version: str = Field(..., min_length=1)


class ScoreComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw: FiniteFloat
    normalized: FiniteFloat = Field(ge=0, le=1)
    method: str = Field(..., min_length=1)


class MemoryScoreResult(BaseModel):
    """Status-bearing novelty or rarity result before selection conversion."""

    model_config = ConfigDict(extra="forbid")

    status: MemoryScoreStatus
    raw_score: FiniteFloat | None = None
    normalized_score: FiniteFloat | None = Field(default=None, ge=0, le=1)
    method: str = Field(..., min_length=1)
    config_version: str = Field(..., min_length=1)
    components: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_score_status(self) -> "MemoryScoreResult":
        if self.status is MemoryScoreStatus.OK:
            if self.raw_score is None or self.normalized_score is None:
                raise ValueError("ok memory score requires raw_score and normalized_score")
        elif self.status is MemoryScoreStatus.UNCALIBRATED:
            if self.raw_score is None or self.normalized_score is not None:
                raise ValueError("uncalibrated memory score requires raw_score only")
        elif self.raw_score is not None or self.normalized_score is not None:
            raise ValueError("unavailable memory score must not contain numeric values")
        return self

    def to_score_component(self) -> ScoreComponent | None:
        if self.status is not MemoryScoreStatus.OK:
            return None
        return ScoreComponent(
            raw=self.raw_score,
            normalized=self.normalized_score,
            method=self.method,
        )


class FrameScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uncertainty: ScoreComponent | None
    novelty: ScoreComponent | None
    rarity: ScoreComponent | None
    normalization_method: str = Field(..., min_length=1)
    base_priority_score: FiniteFloat = Field(ge=0, le=1)


class SelectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: SelectionStatus
    selected: bool
    rank: int | None = Field(default=None, ge=1)
    preselection_rank: int | None = Field(default=None, ge=1)
    preselection_pool_size: int | None = Field(default=None, ge=1)
    final_score: FiniteFloat | None = Field(default=None, ge=0, le=1)
    diversity_score: FiniteFloat | None = Field(default=None, ge=0, le=1)
    rare_case_score: FiniteFloat | None = Field(default=None, ge=0, le=1)
    rare_case_used: bool = False
    selection_route: str | None = None
    cluster_id: int | None = None
    reason_codes: list[SelectionReasonCode] = Field(default_factory=list)
    duplicate_status: str | None = None
    temporal_status: str | None = None
    duplicate_group: str | None = None
    representative_frame_id: str | None = None
    similarity_value: FiniteFloat | None = Field(default=None, ge=0, le=1)
    rejection_reason: str | None = None
    conflict_reason: str | None = None
    fallback_reason: str | None = None

    @model_validator(mode="after")
    def validate_selection_state(self) -> "SelectionResult":
        if self.selected:
            if self.status is not SelectionStatus.SELECTED:
                raise ValueError("selected frames must use SELECTED status")
            if not self.reason_codes:
                raise ValueError("selected frames require at least one reason code")
        elif self.status is SelectionStatus.SELECTED:
            raise ValueError("SELECTED status requires selected=true")
        return self


class ProcessingError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ProcessingStatus
    error_code: str | None = None
    error_message: str | None = None
    failed_stage: str | None = None
    retryable: bool = False
    retry_count: int = Field(default=0, ge=0)


class CanonicalAIOutput(BaseModel):
    """Canonical record for one processed frame."""

    model_config = ConfigDict(extra="forbid")

    provenance: ProvenanceModel
    frame: FrameRecord
    quality: QualityResult | None = None
    perception_output: PredictionOutput
    # Deprecated detection-only compatibility projection. V2 consumers must use
    # perception_output, which is the canonical source of truth.
    predictions: list[PredictionRecord] = Field(default_factory=list)
    uncertainty_result: UncertaintyResult | None = None
    embedding: EmbeddingRecord | None = None
    scores: FrameScore | None = None
    selection: SelectionResult | None = None
    processing: ProcessingError

    @model_validator(mode="after")
    def validate_perception_consistency(self) -> "CanonicalAIOutput":
        if not self.provenance.schema_version.startswith("2."):
            raise ValueError("CanonicalAIOutput requires provenance.schema_version 2.x")
        if self.perception_output.task_type is PerceptionTask.DETECTION:
            if self.predictions and self.predictions != self.perception_output.instances:
                raise ValueError("legacy predictions must match detection perception_output.instances")
        elif self.predictions:
            raise ValueError("legacy predictions are only valid for detection output")
        if self.uncertainty_result is not None:
            if self.uncertainty_result.task_type is not self.perception_output.task_type:
                raise ValueError("uncertainty_result.task_type must match perception_output.task_type")
            if self.uncertainty_result.status is UncertaintyStatus.OK:
                if self.scores is not None and self.scores.uncertainty is None:
                    raise ValueError("ok uncertainty cannot have a null score component")
                if self.scores is not None and self.uncertainty_result.frame_score_normalized is not None and self.scores.uncertainty.normalized != self.uncertainty_result.frame_score_normalized:
                    raise ValueError("frame score uncertainty must match uncertainty_result")
            elif self.uncertainty_result.status is UncertaintyStatus.NO_DETECTION and self.scores is not None and self.scores.uncertainty is not None:
                raise ValueError("no_detection uncertainty must have a null score component")
        return self


# Canonical root model retained for backward-compatible consumers.
AIOutputModel = CanonicalAIOutput
