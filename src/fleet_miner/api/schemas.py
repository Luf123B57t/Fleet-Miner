"""HTTP request/response DTOs translated to existing application commands."""

from __future__ import annotations

import math
from dataclasses import asdict
from datetime import datetime
from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, Field, field_validator, model_validator

from fleet_miner.application.labeling import (
    LabelingJobSnapshot,
    LabelingBatchSnapshot,
    LabelingMappingSnapshot,
    LabelingPreflightSnapshot,
    LabelingProviderSnapshot,
    LabelingSyncSnapshot,
)
from fleet_miner.application.model_verification import ModelVerificationResult
from fleet_miner.application.selection_comparison import (
    DistributionSummary,
    HighValueCapture,
    OverlapSummary,
    SelectionComparisonResult,
    SignalComparison,
    StrategyMetricValue,
)
from fleet_miner.application.batch_export import LocalImageExportJobSnapshot
from fleet_miner.application.ports import (
    BatchContractSnapshot,
    ConfiguredAnnotationSourceCommand,
    CreateRunCommand,
    DatasetIndexCommand,
    DatasetIndexResult,
    EncoderConfigCommand,
    ExportPreviewSnapshot,
    ExportSnapshot,
    ModelConfigCommand,
    PipelineStage,
    PrepareDatasetPartitionCommand,
    PrivacyConfigCommand,
    QualityConfigCommand,
    ReviewArtifactSnapshot,
    ReviewBatchRefinementSnapshot,
    ReviewCandidateDetailSnapshot,
    ReviewCandidateSnapshot,
    ReviewDecisionCommand,
    ReviewDecisionSnapshot,
    ReviewRareCaseEvidenceSnapshot,
    ReviewSelectionEvidenceSnapshot,
    ReviewSummarySnapshot,
    SegmentationLegendItemSnapshot,
    RunStatusSnapshot,
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
    SoftQuotaConfigCommand,
    VerifyModelCommand,
    YoloLabelRootCommand,
)
from fleet_miner.application.preflight import RunPreflightReadiness
from fleet_miner.application.production_profiles import (
    ModelFamilyCatalog,
    ModelTaskCatalog,
    ProductionProfile,
)
from fleet_miner.application.shell import (
    DatasetPage,
    DatasetSnapshot,
    HistoryAssociationSnapshot,
    RunHistoryPage,
    RunHistorySnapshot,
)
from fleet_miner.data.identity import FRAME_ID_RULE
from fleet_miner.domain.enums import (
    AnnotationStatus,
    DatasetOrganization,
    PerceptionTask,
    ReviewDecision,
    RunStatus,
    SelectionStrategy,
)
from fleet_miner.domain.models import SelectionRun


class DatasetIndexRequest(BaseModel):
    name: str = Field(min_length=1)
    root_uri: str = Field(min_length=1)
    source_type: Literal[
        "FOLDER", "MANIFEST_CSV", "MANIFEST_JSON", "MANIFEST_JSONL", "NUSCENES", "BDD100K", "WAYMO_OPEN", "KITTI_DEPTH"
    ]
    camera: str = Field(default="FRONT", min_length=1)
    schema_version: str = Field(default="1.0", min_length=1)
    manifest_uri: str | None = None
    skip_invalid_items: bool = True
    id_generation_rule: str = Field(default=FRAME_ID_RULE, pattern=f"^{FRAME_ID_RULE}$")
    metadata_mapping: dict[str, str] = Field(default_factory=dict)

    def to_command(self) -> DatasetIndexCommand:
        return DatasetIndexCommand(**self.model_dump())


class ValidationIssueResponse(BaseModel):
    field: str
    message: str
    file: str | None = None
    line: int | None = None
    item_id: str | None = None


class FieldAvailabilityResponse(BaseModel):
    available: bool
    valid_frame_count: int


class DatasetIndexResponse(BaseModel):
    dataset_id: str
    valid_frame_count: int
    invalid_frame_count: int
    total_frame_count: int
    compatibility: Literal["CORE", "FULL"]
    core_compatible: bool
    full_compatible: bool
    field_availability: dict[str, FieldAvailabilityResponse]
    limitations: list[str]
    validation_issues: list[ValidationIssueResponse]

    @classmethod
    def from_result(cls, result: DatasetIndexResult) -> DatasetIndexResponse:
        available = {
            name: FieldAvailabilityResponse(
                available=count > 0,
                valid_frame_count=count,
            )
            for name, count in result.field_availability.items()
        }
        for required in ("image_uri", "frame_id", "scene", "timestamp", "camera_channel"):
            available.setdefault(required, FieldAvailabilityResponse(available=False, valid_frame_count=0))
        return cls(
            dataset_id=result.dataset.dataset_id,
            valid_frame_count=result.valid_items,
            invalid_frame_count=result.invalid_items,
            total_frame_count=result.total_items,
            compatibility=result.compatibility,
            core_compatible=result.valid_items > 0,
            full_compatible=result.compatibility == "FULL",
            field_availability=available,
            limitations=list(result.compatibility_limitations),
            validation_issues=[ValidationIssueResponse(**asdict(issue)) for issue in result.issues],
        )


class AnnotationSourceRequest(BaseModel):
    annotation_status: AnnotationStatus
    annotation_format: str | None = None
    annotation_uri: str | None = None
    use_for_calibration: bool = False
    simulation_mode: bool = False


class YoloLabelRootRequest(BaseModel):
    source_id: str = Field(min_length=1)
    root_uri: str = Field(min_length=1)


class ConfiguredAnnotationSourceRequest(BaseModel):
    source_type: str = Field(min_length=1)
    annotation_dialect: str = Field(min_length=1)
    image_root_uri: str | None = Field(default=None, min_length=1)
    label_root_uri: str | None = Field(default=None, min_length=1)
    yolo_label_roots: list[YoloLabelRootRequest] = Field(default_factory=list)
    depth_type: str | None = None
    depth_scale: float | None = Field(default=None, gt=0)
    invalid_value: float | int | None = None
    segmentation_ignore_label: int | None = Field(default=None, ge=0)

    @field_validator("depth_type")
    @classmethod
    def validate_depth_type(cls, value: str | None) -> str | None:
        if value is not None and value not in {"relative", "metric"}:
            raise ValueError("depth_type must be relative or metric")
        return value

    @model_validator(mode="after")
    def validate_dialect_options(self) -> "ConfiguredAnnotationSourceRequest":
        if self.annotation_dialect in {"DEPTH_NPY_V1", "DEPTH_UINT16_PNG_V1", "DEPTH_PFM_V1"} and self.depth_type is None:
            raise ValueError("depth_type is required for depth annotations")
        if self.annotation_dialect == "DEPTH_UINT16_PNG_V1" and self.depth_scale is None:
            raise ValueError("depth_scale is required for 16-bit PNG depth")
        return self

    def to_command(self) -> ConfiguredAnnotationSourceCommand:
        return ConfiguredAnnotationSourceCommand(
            source_type=self.source_type,
            annotation_dialect=self.annotation_dialect,
            image_root_uri=self.image_root_uri,
            label_root_uri=self.label_root_uri,
            yolo_label_roots=tuple(YoloLabelRootCommand(**item.model_dump()) for item in self.yolo_label_roots),
            depth_type=self.depth_type,
            depth_scale=self.depth_scale,
            invalid_value=self.invalid_value,
            segmentation_ignore_label=self.segmentation_ignore_label,
        )


class PrepareDatasetPartitionRequest(BaseModel):
    perception_task: PerceptionTask
    organization: DatasetOrganization
    annotation_source: ConfiguredAnnotationSourceRequest | None = None
    labeled_source_dataset_id: str | None = Field(default=None, min_length=1)
    production_eligible: bool = True

    def to_command(self, current_dataset_id: str) -> PrepareDatasetPartitionCommand:
        return PrepareDatasetPartitionCommand(
            current_dataset_id=current_dataset_id,
            perception_task=self.perception_task,
            organization=self.organization,
            annotation_source=(self.annotation_source.to_command() if self.annotation_source is not None else None),
            labeled_source_dataset_id=self.labeled_source_dataset_id,
            production_eligible=self.production_eligible,
        )


class DatasetPartitionResponse(BaseModel):
    partition_id: str
    partition_hash: str
    perception_task: PerceptionTask
    organization: DatasetOrganization
    current_dataset_id: str
    labeled_source_dataset_id: str | None
    labeled_frame_ids: list[str]
    unlabeled_frame_ids: list[str]

    @classmethod
    def from_partition(cls, partition) -> DatasetPartitionResponse:
        return cls(**partition.model_dump())


class KnownReferenceRequest(BaseModel):
    current_dataset_id: str = Field(min_length=1)


class KnownReferenceResponse(BaseModel):
    reference_dataset_id: str
    reference_set_id: str
    reference_set_ref: str
    reference_set_hash: str
    frame_count: int
    encoder_name: str
    encoder_version: str

    @classmethod
    def from_snapshot(cls, value) -> "KnownReferenceResponse":
        return cls(**{name: getattr(value, name) for name in cls.model_fields})


class KnownReferenceBuildResponse(BaseModel):
    build_id: str
    reference_dataset_id: str
    current_dataset_id: str
    state: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"]
    processed_frames: int = Field(ge=0)
    total_frames: int = Field(gt=0)
    current_frame_id: str | None
    phase: Literal["VALIDATING_REFERENCE", "LOADING_EMBEDDING_MODEL", "EMBEDDING", "PERSISTING_REFERENCE", "COMPLETED"]
    substage: str | None = None
    phase_processed_frames: int | None = Field(default=None, ge=0)
    phase_total_frames: int | None = Field(default=None, gt=0)
    batch_index: int | None = Field(default=None, ge=0)
    total_batches: int | None = Field(default=None, ge=0)
    elapsed_seconds: float | None = Field(default=None, ge=0)
    eta_seconds: float | None = Field(default=None, ge=0)
    percent: float = Field(ge=0, le=100)
    result: KnownReferenceResponse | None
    error: str | None
    error_code: str | None = None

    @classmethod
    def from_snapshot(cls, value) -> "KnownReferenceBuildResponse":
        return cls(
            build_id=value.build_id,
            reference_dataset_id=value.reference_dataset_id,
            current_dataset_id=value.current_dataset_id,
            state=value.state,
            processed_frames=value.processed_frames,
            total_frames=value.total_frames,
            current_frame_id=value.current_frame_id,
            phase=value.phase,
            substage=value.substage,
            phase_processed_frames=value.phase_processed_frames,
            phase_total_frames=value.phase_total_frames,
            batch_index=value.batch_index,
            total_batches=value.total_batches,
            elapsed_seconds=value.elapsed_seconds,
            eta_seconds=value.eta_seconds,
            percent=(value.processed_frames / value.total_frames) * 100,
            result=KnownReferenceResponse.from_snapshot(value.result) if value.result is not None else None,
            error=value.error,
            error_code=value.error_code,
        )


class AnnotationValidationResponse(BaseModel):
    valid: bool
    annotation_status: AnnotationStatus
    annotation_format: str | None = None
    annotation_uri: str | None = None
    total_frame_count: int
    labeled_frame_count: int
    unlabeled_frame_count: int
    invalid_annotation_count: int
    classes: list[int]
    remediation: str | None = None
    supported_formats: list[str] = Field(default_factory=list)

    @classmethod
    def from_value(cls, value, *, supported_formats: tuple[str, ...]) -> AnnotationValidationResponse:
        return cls(**value.payload(), supported_formats=list(supported_formats))


class CalibrationSplitRequest(BaseModel):
    seed: int = Field(default=42, ge=0)
    top_k: int = Field(gt=0)


class CalibrationSplitResponse(BaseModel):
    split_id: str
    split_hash: str
    seed: int
    calibration_frame_ids: list[str]
    mining_frame_ids: list[str]
    simulation_mode: bool
    calibration_count: int
    mining_pool_count: int
    overlap: int
    feasible: bool
    blockers: list[str]


class CalibrationBuildRequest(BaseModel):
    split_id: str = Field(min_length=1)
    model: ModelConfigRequest


class CalibrationBuildResponse(BaseModel):
    build_id: str
    status: Literal["success", "failed"]
    artifact_id: str | None = None
    artifact_path: str | None = None
    model_config_hash: str | None = None
    example_count: int | None = None
    fitted_class_ids: list[int] = Field(default_factory=list)
    split_id: str


class HistoryAssociationResponse(BaseModel):
    available: bool
    ready: bool | None = None
    selected_count: int
    reviewed_count: int
    approved_count: int
    rejected_count: int
    pending_count: int
    review_started_at: datetime | None = None
    review_updated_at: datetime | None = None
    batch_id: str | None = None
    batch_status: str | None = None
    labeling_job_id: str | None = None
    labeling_state: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: HistoryAssociationSnapshot) -> HistoryAssociationResponse:
        return cls(**asdict(snapshot))


class RunHistoryItemResponse(BaseModel):
    run_id: str
    created_at: datetime
    status: RunStatus
    dataset_id: str
    dataset_name: str | None
    dataset_type: str | None
    task: PerceptionTask | None
    model_id: str | None
    model_family: str | None
    model_version: str | None
    top_k: int | None
    strategy: SelectionStrategy | None
    current_stage: str | None
    review: HistoryAssociationResponse

    @classmethod
    def from_snapshot(cls, snapshot: RunHistorySnapshot) -> RunHistoryItemResponse:
        return cls(
            run_id=snapshot.run_id,
            created_at=snapshot.created_at,
            status=snapshot.status,
            dataset_id=snapshot.dataset_id,
            dataset_name=snapshot.dataset_name,
            dataset_type=snapshot.dataset_type,
            task=snapshot.task,
            model_id=snapshot.model_id,
            model_family=snapshot.model_family,
            model_version=snapshot.model_version,
            top_k=snapshot.top_k,
            strategy=snapshot.strategy,
            current_stage=snapshot.current_stage,
            review=HistoryAssociationResponse.from_snapshot(snapshot.review),
        )


class RunHistoryResponse(BaseModel):
    offset: int
    limit: int
    total: int
    runs: list[RunHistoryItemResponse]

    @classmethod
    def from_page(cls, page: RunHistoryPage) -> RunHistoryResponse:
        return cls(offset=page.offset, limit=page.limit, total=page.total, runs=[RunHistoryItemResponse.from_snapshot(item) for item in page.runs])


class DatasetRecordResponse(BaseModel):
    dataset_id: str
    name: str
    source_type: str | None
    source_descriptor: str
    frame_count: int
    task_capabilities: list[PerceptionTask]
    ground_truth_available: bool
    schema_version: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_snapshot(cls, snapshot: DatasetSnapshot) -> DatasetRecordResponse:
        return cls(
            dataset_id=snapshot.dataset_id,
            name=snapshot.name,
            source_type=snapshot.source_type,
            source_descriptor=snapshot.source_descriptor,
            frame_count=snapshot.frame_count,
            task_capabilities=list(snapshot.task_capabilities),
            ground_truth_available=snapshot.ground_truth_available,
            schema_version=snapshot.schema_version,
            created_at=snapshot.created_at,
            updated_at=snapshot.updated_at,
        )


class DatasetPageResponse(BaseModel):
    offset: int
    limit: int
    total: int
    datasets: list[DatasetRecordResponse]

    @classmethod
    def from_page(cls, page: DatasetPage) -> DatasetPageResponse:
        return cls(offset=page.offset, limit=page.limit, total=page.total, datasets=[DatasetRecordResponse.from_snapshot(item) for item in page.datasets])


class DatasetDeleteResponse(BaseModel):
    dataset_id: str
    deleted: bool


class DatasetReuseConfigResponse(BaseModel):
    dataset_id: str
    name: str
    source_type: str | None
    root_uri: str
    manifest_uri: str | None = None
    metadata_mapping: dict[str, str] = Field(default_factory=dict)


class ModelConfigRequest(BaseModel):
    model_version: str = Field(min_length=1)
    device: Literal["AUTO", "CPU", "CUDA", "MPS"] = "AUTO"
    batch_size: int = Field(default=1, ge=1)
    perception_task: PerceptionTask
    model_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    checkpoint_ref: str | None = None
    config_hash: str | None = None
    detector_id: str | None = None
    uncertainty_method: str | None = None
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)

    def to_command(self) -> ModelConfigCommand:
        return ModelConfigCommand(**self.model_dump())


class ModelVersionCatalogResponse(BaseModel):
    version: str
    label: str
    available: bool
    model_id: str | None = Field(
        default=None,
        description="Internal runtime implementation identity; not a user-facing version label.",
    )
    uncertainty_method: str | None = None
    calibration_required: bool | None = None
    unavailable_reason: str | None = None
    architecture: str | None = None
    variant: str | None = None
    aliases: list[str] = Field(default_factory=list)
    checkpoint_kind: str | None = None
    checkpoint_layout: str | None = None
    checkpoint_hint: str | None = None
    checkpoint_help: str | None = None
    accepted_checkpoint_layouts: list[str] = Field(default_factory=list)
    declared_capabilities: dict[str, object] = Field(default_factory=dict)

    @classmethod
    def from_profile(cls, profile: ProductionProfile) -> ModelVersionCatalogResponse:
        return cls(
            version=profile.version,
            label=profile.label,
            available=profile.available,
            model_id=profile.model_id,
            uncertainty_method=profile.uncertainty_method,
            calibration_required=profile.calibration_required,
            unavailable_reason=profile.unavailable_reason,
            architecture=profile.architecture,
            variant=profile.variant,
            aliases=list(profile.aliases),
            checkpoint_kind=profile.checkpoint_kind,
            checkpoint_layout=profile.checkpoint_layout,
            checkpoint_hint=profile.checkpoint_hint,
            checkpoint_help=profile.checkpoint_help,
            accepted_checkpoint_layouts=list(profile.accepted_checkpoint_layouts),
            declared_capabilities=dict(profile.declared_capabilities),
        )


class ModelFamilyCatalogResponse(BaseModel):
    family: str
    label: str
    available: bool
    versions: list[ModelVersionCatalogResponse]

    @classmethod
    def from_catalog(cls, catalog: ModelFamilyCatalog) -> ModelFamilyCatalogResponse:
        return cls(
            family=catalog.family,
            label=catalog.label,
            available=catalog.available,
            versions=[ModelVersionCatalogResponse.from_profile(version) for version in catalog.versions],
        )


class ModelTaskCatalogResponse(BaseModel):
    task: PerceptionTask
    label: str
    families: list[ModelFamilyCatalogResponse]

    @classmethod
    def from_catalog(cls, catalog: ModelTaskCatalog) -> ModelTaskCatalogResponse:
        return cls(
            task=catalog.task,
            label=catalog.label,
            families=[ModelFamilyCatalogResponse.from_catalog(family) for family in catalog.families],
        )


class ModelCatalogResponse(BaseModel):
    tasks: list[ModelTaskCatalogResponse]


class VerifyModelRequest(BaseModel):
    model_id: str = Field(min_length=1)
    checkpoint_ref: str = Field(min_length=1)
    device: Literal["AUTO", "CPU", "CUDA", "MPS"] = "AUTO"
    perception_task: PerceptionTask | None = None

    def to_command(self) -> VerifyModelCommand:
        return VerifyModelCommand(**self.model_dump())


class VerifyModelResponse(BaseModel):
    verified: bool
    model_id: str
    task: PerceptionTask | None
    architecture: str | None
    variant: str | None
    checkpoint_status: str
    checkpoint_kind: str | None
    checkpoint_layout: str | None
    requested_device: str
    resolved_device: str | None
    declared_capabilities: dict[str, object]
    verified_capabilities: dict[str, object] | None
    uncertainty_method: str | None
    calibration_required: bool | None
    verification_version: str
    verification_fingerprint: str | None
    blocker_code: str | None
    blocker_reason: str | None

    @classmethod
    def from_result(cls, result: ModelVerificationResult) -> VerifyModelResponse:
        return cls(**{
            key: value
            for key, value in asdict(result).items()
            if key != "resolved_checkpoint_ref"
        })


class EncoderConfigRequest(BaseModel):
    encoder_name: str = Field(min_length=1)
    encoder_version: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    normalized: bool

    def to_command(self) -> EncoderConfigCommand:
        return EncoderConfigCommand(**self.model_dump())


class QualityConfigRequest(BaseModel):
    blur_threshold: float | None = Field(default=None, ge=0, le=1)
    min_brightness: float | None = Field(default=None, ge=0, le=1)
    max_brightness: float | None = Field(default=None, ge=0, le=1)
    skip_unreadable: bool = True

    @model_validator(mode="after")
    def validate_brightness_range(self) -> QualityConfigRequest:
        if (
            self.min_brightness is not None
            and self.max_brightness is not None
            and self.min_brightness > self.max_brightness
        ):
            raise ValueError("min_brightness must be <= max_brightness")
        return self

    def to_command(self) -> QualityConfigCommand:
        return QualityConfigCommand(**self.model_dump())


class PrivacyConfigRequest(BaseModel):
    mode: Literal["PUBLIC_DATA", "REAL_DATA"]
    fail_closed: bool
    detector_version: str | None = None
    threshold: float | None = None
    fallback_full_frame_blur: bool = False

    def to_command(self) -> PrivacyConfigCommand:
        return PrivacyConfigCommand(**self.model_dump())


class SelectionWeightsRequest(BaseModel):
    uncertainty: float = Field(ge=0, le=1)
    novelty: float = Field(ge=0, le=1)
    rarity: float = Field(ge=0, le=1)
    quality: float = Field(ge=0, le=1)


class SoftQuotaRequest(BaseModel):
    policy: str = "deficit_aware_class_cluster_v1"
    config_version: str = "soft-quota-v1"
    class_enabled: bool = True
    class_max_fraction: float = Field(default=0.20, ge=0, le=1)
    cluster_enabled: bool = True
    cluster_max_fraction: float = Field(default=0.10, ge=0, le=1)
    cluster_min_per_target_cluster: int = Field(default=1, ge=1)
    condition_enabled: bool = False
    business_priority_enabled: bool = False


class SelectionConstraintsRequest(BaseModel):
    candidate_multiplier: float = Field(default=3.0, ge=1)
    cosine_duplicate_threshold: float = Field(default=0.98, ge=0, le=1)
    perceptual_hash_threshold: int | None = None
    min_temporal_gap_seconds: float | None = None
    scene_cap: int | None = Field(default=None, gt=0)
    soft_quota: SoftQuotaRequest | None = None
    deterministic_fallback: bool = True

    def to_command(self) -> SelectionConstraintsCommand:
        values = self.model_dump()
        if self.soft_quota is not None:
            values["soft_quota"] = SoftQuotaConfigCommand(**values["soft_quota"])
        return SelectionConstraintsCommand(**values)


class SelectionConfigRequest(BaseModel):
    strategy: SelectionStrategy
    top_k: int = Field(gt=0)
    seed: int = Field(ge=0)
    config_version: str = Field(min_length=1)
    weights: SelectionWeightsRequest
    constraints: SelectionConstraintsRequest

    @model_validator(mode="after")
    def validate_weight_sum(self) -> SelectionConfigRequest:
        if not math.isclose(
            self.weights.uncertainty + self.weights.novelty + self.weights.rarity + self.weights.quality,
            1.0,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise ValueError("selection weights must sum to 1")
        return self

    def to_command(self) -> SelectionConfigCommand:
        return SelectionConfigCommand(
            strategy=self.strategy,
            top_k=self.top_k,
            seed=self.seed,
            config_version=self.config_version,
            weights=SelectionWeightsCommand(**self.weights.model_dump()),
            constraints=self.constraints.to_command(),
        )


class RunDraftRequest(BaseModel):
    name: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    model: ModelConfigRequest
    encoder: EncoderConfigRequest
    quality: QualityConfigRequest = Field(default_factory=QualityConfigRequest)
    privacy: PrivacyConfigRequest
    selection: SelectionConfigRequest
    manifest_ref: str | None = None
    reference_set_ref: str | None = Field(default=None, min_length=1)
    reference_set_hash: str | None = Field(default=None, min_length=1)
    calibration_split_id: str | None = Field(default=None, min_length=1)
    partition_id: str | None = Field(default=None, min_length=1)
    schema_version: str = Field(default="fleet-miner-run/1.0", min_length=1)
    notes: str | None = None

    def to_command(self) -> CreateRunCommand:
        return CreateRunCommand(
            name=self.name,
            dataset_id=self.dataset_id,
            model=self.model.to_command(),
            encoder=self.encoder.to_command(),
            quality=self.quality.to_command(),
            privacy=self.privacy.to_command(),
            selection=self.selection.to_command(),
            manifest_ref=self.manifest_ref,
            reference_set_ref=self.reference_set_ref,
            reference_set_hash=self.reference_set_hash,
            calibration_split_id=self.calibration_split_id,
            partition_id=self.partition_id,
            schema_version=self.schema_version,
            notes=self.notes,
        )


class CreateRunRequest(RunDraftRequest):
    @model_validator(mode="after")
    def validate_production_strategy(self) -> CreateRunRequest:
        if self.selection.strategy not in {SelectionStrategy.HYBRID, SelectionStrategy.UNCERTAINTY, SelectionStrategy.RANDOM}:
            raise ValueError("production Create Run supports only HYBRID, UNCERTAINTY and RANDOM selection")
        return self


class RunPreflightRequest(RunDraftRequest):
    """The same draft as create, without transport-level HYBRID rejection."""


class ReadinessCheckResponse(BaseModel):
    code: str
    status: Literal["ready", "pending_build", "blocked", "disabled", "not_required"]
    blocking: bool
    message: str | None = None
    remediation: str | None = None


class PreflightDatasetResponse(BaseModel):
    dataset_id: str
    valid_frame_count: int | None = None


class PreflightModelResponse(BaseModel):
    task: PerceptionTask
    family: str
    version: str
    label: str | None = None
    available: bool
    model_id: str | None = None
    uncertainty_method: str | None = None
    calibration_required: bool | None = None


class ModelRiskReadinessResponse(BaseModel):
    method: str | None = None
    calibration_required: bool | None = None
    calibration_status: Literal["ready", "pending_build", "blocked", "not_required", "unavailable"]


class NoveltyReadinessResponse(BaseModel):
    status: Literal["enabled", "disabled", "unavailable"]
    reason: str | None = None


class PreflightWeightsResponse(BaseModel):
    uncertainty: float
    novelty: float | None
    rarity: float
    quality: float


class SelectionReadinessResponse(BaseModel):
    top_k: int
    strategy: SelectionStrategy
    seed: int
    requested_weights: PreflightWeightsResponse
    effective_weights: PreflightWeightsResponse


class RunPreflightResponse(BaseModel):
    ready: bool
    checks: list[ReadinessCheckResponse]
    blocking_reasons: list[str]
    dataset: PreflightDatasetResponse
    model: PreflightModelResponse
    model_risk: ModelRiskReadinessResponse
    novelty: NoveltyReadinessResponse
    selection: SelectionReadinessResponse

    @classmethod
    def from_readiness(cls, readiness: RunPreflightReadiness) -> RunPreflightResponse:
        command = readiness.canonical_command
        profile = readiness.model_profile
        calibration = next((check for check in readiness.checks if check.code == "CALIBRATION"), None)
        calibration_status = "unavailable" if calibration is None else calibration.status
        effective_novelty = None if readiness.novelty_status == "disabled" else readiness.effective_weights.novelty
        return cls(
            ready=readiness.ready,
            checks=[ReadinessCheckResponse(**asdict(check)) for check in readiness.checks],
            blocking_reasons=list(readiness.blocking_reasons),
            dataset=PreflightDatasetResponse(
                dataset_id=command.dataset_id,
                valid_frame_count=readiness.dataset_frame_count,
            ),
            model=PreflightModelResponse(
                task=command.model.perception_task,
                family=command.model.model_family,
                version=command.model.model_version,
                label=None if profile is None else profile.label,
                available=bool(profile and profile.available),
                model_id=None if profile is None else profile.model_id,
                uncertainty_method=None if profile is None else profile.uncertainty_method,
                calibration_required=None if profile is None else profile.calibration_required,
            ),
            model_risk=ModelRiskReadinessResponse(
                method=None if profile is None else profile.uncertainty_method,
                calibration_required=None if profile is None else profile.calibration_required,
                calibration_status=calibration_status,
            ),
            novelty=NoveltyReadinessResponse(
                status=readiness.novelty_status,
                reason=readiness.novelty_reason,
            ),
            selection=SelectionReadinessResponse(
                top_k=command.selection.top_k,
                strategy=command.selection.strategy,
                seed=command.selection.seed,
                requested_weights=PreflightWeightsResponse(**asdict(readiness.requested_weights)),
                effective_weights=PreflightWeightsResponse(
                    uncertainty=readiness.effective_weights.uncertainty,
                    novelty=effective_novelty,
                    rarity=readiness.effective_weights.rarity,
                    quality=readiness.effective_weights.quality,
                ),
            ),
        )


class RunResponse(BaseModel):
    run_id: str
    dataset_id: str
    partition_id: str | None
    model_id: str
    model_version: str
    top_k: int
    strategy: SelectionStrategy
    status: RunStatus
    seed: int
    created_at: datetime

    @classmethod
    def from_run(cls, run: SelectionRun, command: CreateRunCommand) -> RunResponse:
        return cls(
            **run.model_dump(),
            dataset_id=command.dataset_id,
            partition_id=command.partition_id,
            model_id=command.model.model_id,
            model_version=command.model.model_version,
            top_k=command.selection.top_k,
        )


class JobReceiptResponse(BaseModel):
    job_id: str
    run_id: str
    state: str
    stage: str
    created_at: datetime
    idempotency_key: str | None = None


class RetryRunRequest(BaseModel):
    from_stage: PipelineStage | None = None
    invalidate_stale_cache: bool = True


class RunStageStatusResponse(BaseModel):
    code: PipelineStage
    status: Literal["waiting", "running", "completed", "failed"]


class RunStageProgressResponse(BaseModel):
    stage: PipelineStage
    status: Literal["waiting", "running", "completed", "failed"]
    completed_units: int
    total_units: int | None = None
    total_known: bool
    unit_type: str | None = None
    current_frame_id: str | None = None
    substage: str | None = None
    current_frame_index: int | None = None
    current_frame_total: int | None = None
    substage_completed_units: int | None = None
    substage_total_units: int | None = None
    activity: str | None = None
    current_frame_start_index: int | None = None
    current_frame_end_index: int | None = None
    batch_index: int | None = None
    total_batches: int | None = None
    activity_started_at: datetime | None = None
    updated_at: datetime


class RunFailureResponse(BaseModel):
    code: str
    message: str
    stage: PipelineStage
    retryable: bool


class RunStatusResponse(BaseModel):
    run_id: str
    status: RunStatus
    current_stage: str | None = None
    processed: int = 0
    total: int = 0
    failed: int = 0
    percent: float | None = None
    error: str | None = None
    failed_stage: str | None = None
    retryable: bool | None = None
    completed_stages: list[PipelineStage]
    stages: list[RunStageStatusResponse]
    revision: int
    updated_at: datetime
    stage_progress: RunStageProgressResponse | None = None
    overall_percent: float | None = None
    failure: RunFailureResponse | None = None

    @classmethod
    def from_snapshot(cls, snapshot: RunStatusSnapshot) -> RunStatusResponse:
        progress = snapshot.progress
        return cls(
            run_id=snapshot.run_id,
            status=snapshot.state,
            current_stage=progress.stage if progress else None,
            processed=progress.processed_frames if progress else 0,
            total=progress.total_frames if progress else 0,
            failed=progress.failed_frames if progress else 0,
            percent=progress.percent if progress else None,
            error=snapshot.last_error,
            failed_stage=snapshot.failed_stage,
            retryable=snapshot.retryable,
            completed_stages=list(snapshot.completed_stages),
            stages=[RunStageStatusResponse(code=stage.code, status=stage.status) for stage in snapshot.stages],
            revision=snapshot.revision,
            updated_at=snapshot.updated_at,
            stage_progress=(
                None
                if snapshot.stage_progress is None
                else RunStageProgressResponse(
                    stage=snapshot.stage_progress.stage,
                    status=snapshot.stage_progress.status,
                    completed_units=snapshot.stage_progress.completed_units,
                    total_units=snapshot.stage_progress.total_units,
                    total_known=snapshot.stage_progress.total_units is not None,
                    unit_type=snapshot.stage_progress.unit_type,
                    current_frame_id=snapshot.stage_progress.current_frame_id,
                    substage=snapshot.stage_progress.substage,
                    current_frame_index=snapshot.stage_progress.current_frame_index,
                    current_frame_total=snapshot.stage_progress.current_frame_total,
                    substage_completed_units=snapshot.stage_progress.substage_completed_units,
                    substage_total_units=snapshot.stage_progress.substage_total_units,
                    activity=snapshot.stage_progress.activity,
                    current_frame_start_index=snapshot.stage_progress.current_frame_start_index,
                    current_frame_end_index=snapshot.stage_progress.current_frame_end_index,
                    batch_index=snapshot.stage_progress.batch_index,
                    total_batches=snapshot.stage_progress.total_batches,
                    activity_started_at=snapshot.stage_progress.activity_started_at,
                    updated_at=snapshot.stage_progress.updated_at,
                )
            ),
            overall_percent=snapshot.overall_percent,
            failure=(None if snapshot.failure is None else RunFailureResponse(**asdict(snapshot.failure))),
        )


class ReviewSummaryResponse(BaseModel):
    run_id: str
    ready: bool
    requested_top_k: int | None
    candidate_count: int
    reviewed_count: int
    approved_count: int
    rejected_count: int
    pending_count: int
    editable: bool
    locked: bool

    @classmethod
    def from_snapshot(cls, snapshot: ReviewSummarySnapshot) -> ReviewSummaryResponse:
        return cls(**asdict(snapshot))


class SelectionComparisonRequest(BaseModel):
    strategy: Literal["hybrid", "uncertainty"]

    @property
    def target_strategy(self) -> SelectionStrategy:
        return SelectionStrategy(self.strategy)


class StrategyMetricValueResponse(BaseModel):
    baseline: float | None
    target: float | None
    delta: float | None
    baseline_available: int
    target_available: int

    @classmethod
    def from_value(cls, value: StrategyMetricValue) -> "StrategyMetricValueResponse":
        return cls(**asdict(value))


class SignalComparisonResponse(BaseModel):
    signal: Literal["U", "N", "R"]
    baseline_mean: float | None
    target_mean: float | None
    baseline_available: int
    target_available: int

    @classmethod
    def from_value(cls, value: SignalComparison) -> "SignalComparisonResponse":
        return cls(**asdict(value))


class DistributionSummaryResponse(BaseModel):
    count: int
    minimum: float | None
    q1: float | None
    median: float | None
    q3: float | None
    maximum: float | None

    @classmethod
    def from_value(cls, value: DistributionSummary) -> "DistributionSummaryResponse":
        return cls(**asdict(value))


class HighValueCaptureResponse(BaseModel):
    signal: Literal["U", "N", "R"]
    available: bool
    top_fraction: float
    high_value_count: int
    baseline_capture_count: int
    baseline_capture_rate: float | None
    target_capture_count: int
    target_capture_rate: float | None

    @classmethod
    def from_value(cls, value: HighValueCapture) -> "HighValueCaptureResponse":
        return cls(**asdict(value))


class OverlapSummaryResponse(BaseModel):
    baseline_only_count: int
    shared_count: int
    target_only_count: int
    jaccard: float
    baseline_only_ids: list[str]
    shared_ids: list[str]
    target_only_ids: list[str]

    @classmethod
    def from_value(cls, value: OverlapSummary) -> "OverlapSummaryResponse":
        return cls(**asdict(value))


class SelectionComparisonResponse(BaseModel):
    run_id: str
    baseline_strategy: SelectionStrategy
    target_strategy: SelectionStrategy
    top_k: int
    candidate_pool_size: int
    signals: list[SignalComparisonResponse]
    posthoc_batch_value: StrategyMetricValueResponse
    value_distribution_baseline: DistributionSummaryResponse
    value_distribution_target: DistributionSummaryResponse
    high_value_capture: list[HighValueCaptureResponse]
    diversity: StrategyMetricValueResponse
    overlap: OverlapSummaryResponse
    model_risk_distribution_baseline: DistributionSummaryResponse | None
    model_risk_distribution_target: DistributionSummaryResponse | None
    posthoc_value_is_selection_objective_for_target: bool
    reused: dict[str, bool]
    rerun: list[str]

    @classmethod
    def from_result(cls, result: SelectionComparisonResult) -> "SelectionComparisonResponse":
        return cls(
            run_id=result.run_id,
            baseline_strategy=result.baseline_strategy,
            target_strategy=result.target_strategy,
            top_k=result.top_k,
            candidate_pool_size=result.candidate_pool_size,
            signals=[SignalComparisonResponse.from_value(item) for item in result.signals],
            posthoc_batch_value=StrategyMetricValueResponse.from_value(result.posthoc_batch_value),
            value_distribution_baseline=DistributionSummaryResponse.from_value(result.value_distribution_baseline),
            value_distribution_target=DistributionSummaryResponse.from_value(result.value_distribution_target),
            high_value_capture=[HighValueCaptureResponse.from_value(item) for item in result.high_value_capture],
            diversity=StrategyMetricValueResponse.from_value(result.diversity),
            overlap=OverlapSummaryResponse.from_value(result.overlap),
            model_risk_distribution_baseline=(None if result.model_risk_distribution_baseline is None else DistributionSummaryResponse.from_value(result.model_risk_distribution_baseline)),
            model_risk_distribution_target=(None if result.model_risk_distribution_target is None else DistributionSummaryResponse.from_value(result.model_risk_distribution_target)),
            posthoc_value_is_selection_objective_for_target=result.posthoc_value_is_selection_objective_for_target,
            reused=dict(result.reused), rerun=list(result.rerun),
        )


class ReviewRareCaseEvidenceResponse(BaseModel):
    used: bool
    normalized: float | None
    route: str | None

    @classmethod
    def from_snapshot(cls, snapshot: ReviewRareCaseEvidenceSnapshot) -> "ReviewRareCaseEvidenceResponse":
        return cls(**asdict(snapshot))


class ReviewBatchRefinementResponse(BaseModel):
    duplicate_status: str | None
    similarity: float | None
    diversity_score: float | None
    temporal_status: str | None
    class_quota: bool
    cluster_quota: bool

    @classmethod
    def from_snapshot(cls, snapshot: ReviewBatchRefinementSnapshot) -> "ReviewBatchRefinementResponse":
        return cls(**asdict(snapshot))


class ReviewSelectionEvidenceResponse(BaseModel):
    preselection_rank: int | None
    preselection_pool_size: int | None
    final_rank: int | None
    base_priority_score: float | None
    rare_case: ReviewRareCaseEvidenceResponse
    batch_refinement: ReviewBatchRefinementResponse
    fallback_reason: str | None
    strategy: str | None = None
    seed: int | None = None
    requested_top_k: int | None = None
    candidate_pool_size: int | None = None
    sampling_probability: float | None = None

    @classmethod
    def from_snapshot(cls, snapshot: ReviewSelectionEvidenceSnapshot | None) -> "ReviewSelectionEvidenceResponse":
        if snapshot is None:
            return cls(
                preselection_rank=None, preselection_pool_size=None, final_rank=None,
                base_priority_score=None,
                rare_case=ReviewRareCaseEvidenceResponse(used=False, normalized=None, route=None),
                batch_refinement=ReviewBatchRefinementResponse(
                    duplicate_status=None, similarity=None, diversity_score=None,
                    temporal_status=None, class_quota=False, cluster_quota=False,
                ),
                fallback_reason=None,
                strategy=None, seed=None, requested_top_k=None,
                candidate_pool_size=None, sampling_probability=None,
            )
        return cls(
            preselection_rank=snapshot.preselection_rank,
            preselection_pool_size=snapshot.preselection_pool_size,
            final_rank=snapshot.final_rank,
            base_priority_score=snapshot.base_priority_score,
            rare_case=ReviewRareCaseEvidenceResponse.from_snapshot(snapshot.rare_case),
            batch_refinement=ReviewBatchRefinementResponse.from_snapshot(snapshot.batch_refinement),
            fallback_reason=snapshot.fallback_reason,
            strategy=snapshot.strategy,
            seed=snapshot.seed,
            requested_top_k=snapshot.requested_top_k,
            candidate_pool_size=snapshot.candidate_pool_size,
            sampling_probability=snapshot.sampling_probability,
        )


class ReviewCandidateResponse(BaseModel):
    run_id: str
    dataset_id: str
    frame_id: str
    rank: int | None = None
    reason_codes: list[str]
    decision: Literal["PENDING", "APPROVE", "REJECT"]
    decision_version: int
    preview_available: bool
    available_artifact_types: list[str]
    task: str | None = None
    canonical_output_available: bool
    score_evidence: dict[str, object]
    final_score: float | None = None
    base_priority_score: float | None = None
    selection_evidence: ReviewSelectionEvidenceResponse
    artifacts: list[ReviewArtifactResponse]

    @classmethod
    def from_snapshot(cls, snapshot: ReviewCandidateSnapshot) -> ReviewCandidateResponse:
        return cls(
            run_id=snapshot.run_id,
            dataset_id=snapshot.dataset_id,
            frame_id=snapshot.frame_id,
            rank=snapshot.rank,
            decision=snapshot.decision,
            decision_version=snapshot.decision_version,
            preview_available=snapshot.preview_available,
            reason_codes=list(snapshot.reason_codes),
            available_artifact_types=list(snapshot.available_artifact_types),
            task=snapshot.task,
            canonical_output_available=snapshot.canonical_output_available,
            score_evidence=dict(snapshot.score_evidence),
            final_score=snapshot.final_score,
            base_priority_score=snapshot.base_priority_score,
            selection_evidence=ReviewSelectionEvidenceResponse.from_snapshot(snapshot.selection_evidence),
            artifacts=[ReviewArtifactResponse.from_snapshot(item) for item in snapshot.artifacts],
        )


class ReviewCandidatePageResponse(BaseModel):
    run_id: str
    offset: int
    limit: int
    total: int
    candidates: list[ReviewCandidateResponse]


class ReviewArtifactResponse(BaseModel):
    artifact_type: str
    available: bool
    href: str | None = None
    reason: str | None = None

    @classmethod
    def from_snapshot(cls, snapshot: ReviewArtifactSnapshot) -> ReviewArtifactResponse:
        return cls(**asdict(snapshot))


class SegmentationLegendItemResponse(BaseModel):
    class_id: int = Field(ge=0)
    class_name: str
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")

    @classmethod
    def from_snapshot(cls, snapshot: SegmentationLegendItemSnapshot) -> SegmentationLegendItemResponse:
        return cls(**asdict(snapshot))


class ReviewDecisionResponse(BaseModel):
    decision: Literal["PENDING", "APPROVE", "REJECT"]
    reject_reason: str | None = None
    note: str | None = None
    reviewer_id: str | None = None
    version: int
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_snapshot(cls, snapshot: ReviewDecisionSnapshot) -> ReviewDecisionResponse:
        return cls(**asdict(snapshot))


class ReviewCandidateDetailResponse(BaseModel):
    candidate: ReviewCandidateResponse
    metadata: dict[str, object]
    task: str
    prediction: dict[str, object]
    scores: dict[str, object]
    decision: ReviewDecisionResponse
    artifacts: list[ReviewArtifactResponse]
    provenance: dict[str, object]
    segmentation_legend: list[SegmentationLegendItemResponse] = Field(default_factory=list)

    @classmethod
    def from_snapshot(cls, snapshot: ReviewCandidateDetailSnapshot) -> ReviewCandidateDetailResponse:
        return cls(
            candidate=ReviewCandidateResponse.from_snapshot(snapshot.candidate),
            metadata=dict(snapshot.metadata),
            task=snapshot.task,
            prediction=dict(snapshot.prediction),
            scores=dict(snapshot.scores),
            decision=ReviewDecisionResponse.from_snapshot(snapshot.decision),
            artifacts=[ReviewArtifactResponse.from_snapshot(item) for item in snapshot.artifacts],
            provenance=dict(snapshot.provenance),
            segmentation_legend=[
                SegmentationLegendItemResponse.from_snapshot(item)
                for item in snapshot.segmentation_legend
            ],
        )


class ReviewDecisionRequest(BaseModel):
    decision: Literal["PENDING", "APPROVE", "REJECT"]
    reject_reason: str | None = Field(default=None, max_length=1000)
    note: str | None = Field(default=None, max_length=4000)
    expected_version: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_reason(self) -> ReviewDecisionRequest:
        reason = self.reject_reason.strip() if self.reject_reason is not None else None
        if self.decision == "REJECT" and not reason:
            raise ValueError("reject_reason is required when decision is REJECT")
        if self.decision in {"APPROVE", "PENDING"} and reason is not None:
            raise ValueError("reject_reason must be null when decision is APPROVE or PENDING")
        self.reject_reason = reason
        return self

    def to_command(self) -> ReviewDecisionCommand:
        return ReviewDecisionCommand(
            run_id="",
            dataset_id="",
            batch_id="",
            decision=ReviewDecision(self.decision),
            reject_reason=self.reject_reason,
            note=self.note,
            expected_version=self.expected_version,
        )


class BatchLockBlockerResponse(BaseModel):
    code: str
    message: str


class BatchSummaryResponse(BaseModel):
    batch_id: str
    run_id: str
    status: Literal["DRAFT", "LOCKED"]
    revision: int
    selected_count: int
    approved_count: int
    rejected_count: int
    pending_count: int
    lockable: bool
    blocking_reasons: list[BatchLockBlockerResponse]
    created_at: datetime
    updated_at: datetime
    locked_at: datetime | None = None

    @classmethod
    def from_snapshot(cls, snapshot: BatchContractSnapshot) -> BatchSummaryResponse:
        return cls(
            batch_id=snapshot.batch_id,
            run_id=snapshot.run_id,
            status=snapshot.status.value,
            revision=snapshot.revision,
            selected_count=snapshot.selected_count,
            approved_count=snapshot.approved_count,
            rejected_count=snapshot.rejected_count,
            pending_count=snapshot.pending_count,
            lockable=snapshot.lockable,
            blocking_reasons=[
                BatchLockBlockerResponse(code=item.code, message=item.message) for item in snapshot.blocking_reasons
            ],
            created_at=snapshot.created_at,
            updated_at=snapshot.updated_at,
            locked_at=snapshot.locked_at,
        )


class EnsureBatchRequest(BaseModel):
    pass


class LockBatchRequestV1(BaseModel):
    confirmed: Literal[True]
    expected_revision: int = Field(ge=0)


class ExportChecksumResponse(BaseModel):
    algorithm: str
    digest: str


class ExportResponse(BaseModel):
    export_id: str
    batch_id: str
    run_id: str
    format: Literal["CSV", "JSON", "JSONL"]
    schema_version: str
    filename: str
    item_count: int
    checksum: ExportChecksumResponse
    created_at: datetime
    download_href: str

    @classmethod
    def from_snapshot(cls, snapshot: ExportSnapshot) -> ExportResponse:
        return cls(
            export_id=snapshot.export_id,
            batch_id=snapshot.batch_id,
            run_id=snapshot.run_id,
            format=snapshot.format,
            schema_version=snapshot.schema_version,
            filename=snapshot.filename,
            item_count=snapshot.item_count,
            checksum=ExportChecksumResponse(algorithm=snapshot.checksum.algorithm, digest=snapshot.checksum.digest),
            created_at=snapshot.created_at,
            download_href=snapshot.download_href,
        )


class ExportDeleteResponse(BaseModel):
    batch_id: str
    export_id: str
    deleted: bool


class ExportPreviewRequest(BaseModel):
    format: Literal["CSV", "JSON", "JSONL"]


class LocalImageExportRequest(BaseModel):
    destination_root: str = ""
    folder_name: str = Field(min_length=1)


class LocalImageExportResponse(BaseModel):
    batch_id: str
    run_id: str
    status: str
    exported_count: int
    destination: str


class LocalImageExportJobResponse(BaseModel):
    job_id: str
    batch_id: str
    run_id: str
    state: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"]
    processed_count: int = Field(ge=0)
    total_count: int = Field(ge=0)
    current_frame_id: str | None = None
    destination: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_lifecycle(self) -> "LocalImageExportJobResponse":
        if self.processed_count > self.total_count:
            raise ValueError("processed_count must not exceed total_count")
        if self.state == "COMPLETED" and (self.processed_count != self.total_count or self.destination is None or self.error is not None):
            raise ValueError("completed image export job is inconsistent")
        if self.state == "FAILED" and self.error is None:
            raise ValueError("failed image export job requires an error")
        return self

    @classmethod
    def from_snapshot(cls, snapshot: LocalImageExportJobSnapshot) -> "LocalImageExportJobResponse":
        return cls(**asdict(snapshot))


class ExportPreviewResponse(BaseModel):
    batch_id: str
    format: Literal["CSV", "JSON", "JSONL"]
    schema_version: str
    item_count: int
    items: list[dict[str, object]]
    rendered_preview: str

    @classmethod
    def from_snapshot(cls, snapshot: ExportPreviewSnapshot) -> ExportPreviewResponse:
        return cls(
            batch_id=snapshot.batch_id,
            format=snapshot.format,
            schema_version=snapshot.schema_version,
            item_count=snapshot.item_count,
            items=[dict(item) for item in snapshot.items],
            rendered_preview=snapshot.rendered_preview,
        )


class LabelingProviderResponse(BaseModel):
    provider: Literal["CVAT", "LABEL_STUDIO"]
    configured: bool
    reachable: bool | None
    capabilities: list[dict[str, object]]
    base_url: str | None = None
    configuration_source: str | None = None

    @classmethod
    def from_snapshot(cls, value: LabelingProviderSnapshot) -> LabelingProviderResponse:
        return cls(
            provider=value.provider,
            configured=value.configured,
            reachable=value.reachable,
            capabilities=[dict(item) for item in value.capabilities],
            base_url=value.base_url,
            configuration_source=value.configuration_source,
        )


class LabelingProviderConfigureRequest(BaseModel):
    base_url: AnyHttpUrl
    api_token: str = Field(min_length=1, max_length=4096, json_schema_extra={"writeOnly": True})
    verify_tls: bool = True
    auth_scheme: Literal["bearer", "token"] | None = None


class LabelingProviderConfigurationResponse(BaseModel):
    provider: Literal["CVAT", "LABEL_STUDIO"]
    configured: bool
    reachable: bool
    base_url: str
    message: str | None = None


class LabelingBatchResponse(BaseModel):
    batch_id: str
    run_id: str
    dataset_id: str
    dataset_name: str | None
    task: str | None
    model_id: str | None
    selected_count: int
    approved_count: int
    locked_at: str | None
    eligible: bool
    blockers: list[dict[str, str]]

    @classmethod
    def from_snapshot(cls, value: LabelingBatchSnapshot) -> LabelingBatchResponse:
        data = asdict(value)
        data["blockers"] = [dict(item) for item in value.blockers]
        return cls(**data)


class LabelingProjectResponse(BaseModel):
    project_id: str
    name: str
    capabilities: list[str]


class LabelingConnectionResponse(BaseModel):
    provider: str
    reachable: bool
    message: str | None = None


class LabelingJobRequest(BaseModel):
    provider: Literal["CVAT", "LABEL_STUDIO"]
    external_project_id: str = Field(min_length=1)


class LabelingPreflightResponse(BaseModel):
    batch_id: str
    provider: str
    project_id: str
    task: str | None
    approved_count: int
    asset_ready_count: int
    mapping_ready_count: int
    unsupported_count: int
    ready: bool
    can_push: bool
    annotation_ready: bool
    blockers: list[dict[str, str]]
    warnings: list[dict[str, str]]
    capabilities: list[dict[str, object]]

    @classmethod
    def from_snapshot(cls, value: LabelingPreflightSnapshot) -> LabelingPreflightResponse:
        return cls(
            batch_id=value.batch_id,
            provider=value.provider,
            project_id=value.project_id,
            task=value.task,
            approved_count=value.approved_count,
            asset_ready_count=value.asset_ready_count,
            mapping_ready_count=value.mapping_ready_count,
            unsupported_count=value.unsupported_count,
            ready=value.ready,
            can_push=value.can_push,
            annotation_ready=value.annotation_ready,
            blockers=[dict(item) for item in value.blockers],
            warnings=[dict(item) for item in value.warnings],
            capabilities=[dict(item) for item in value.capabilities],
        )


class LabelingJobResponse(BaseModel):
    labeling_job_id: str
    batch_id: str
    provider: str
    external_project_id: str
    external_project_name: str | None
    external_job_id: str | None
    state: str
    task: str
    item_count: int
    external_url: str | None
    created_at: str
    updated_at: str
    last_error: str | None

    @classmethod
    def from_snapshot(cls, value: LabelingJobSnapshot) -> LabelingJobResponse:
        return cls(**asdict(value))


class LabelingMappingResponse(BaseModel):
    job_item_id: int
    run_frame_id: int
    dataset_id: str
    frame_id: str
    external_item_id: str | None
    state: str
    synced_at: str | None

    @classmethod
    def from_snapshot(cls, value: LabelingMappingSnapshot) -> LabelingMappingResponse:
        return cls(**asdict(value))


class LabelingSyncRequest(BaseModel):
    failed_only: bool = False


class LabelingSyncResponse(BaseModel):
    sync_id: str
    labeling_job_id: str
    status: str
    imported_count: int
    unchanged_count: int
    warning_count: int
    failed_count: int
    items: list[dict[str, object]]

    @classmethod
    def from_snapshot(cls, value: LabelingSyncSnapshot) -> LabelingSyncResponse:
        return cls(
            sync_id=value.sync_id,
            labeling_job_id=value.labeling_job_id,
            status=value.status,
            imported_count=value.imported_count,
            unchanged_count=value.unchanged_count,
            warning_count=value.warning_count,
            failed_count=value.failed_count,
            items=[dict(item) for item in value.items],
        )
