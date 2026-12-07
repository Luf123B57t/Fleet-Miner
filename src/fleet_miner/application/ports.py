"""Application boundaries for the Fleet Miner modular monolith.

HTTP transports call these protocols through application services. This module
intentionally contains only transport-neutral commands, snapshots and
protocols. It contains no FastAPI routes, HTTP clients, SQLite access,
selection implementation, CVAT/Label Studio networking, or retraining logic.

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from fleet_miner.data.identity import FRAME_ID_RULE
from fleet_miner.domain.enums import (
    BatchStatus,
    DatasetOrganization,
    PerceptionTask,
    ReviewDecision,
    RunStatus,
    SelectionStrategy,
)
from fleet_miner.domain.models import (
    AnnotationResolutionRequest,
    AnnotationResolutionResult,
    SelectionRun,
)

# ---------------------------------------------------------------------------
# OpenAPI-aligned scalar types
# ---------------------------------------------------------------------------

SourceType = Literal[
    "FOLDER",
    "MANIFEST_CSV",
    "MANIFEST_JSON",
    "MANIFEST_JSONL",
    "NUSCENES",
    "BDD100K",
    "WAYMO_OPEN",
    "KITTI_DEPTH",
]
DataMode = Literal["PUBLIC_DATA", "REAL_DATA"]
DeviceType = Literal["AUTO", "CPU", "CUDA", "MPS"]

ExportFormat = Literal["CSV", "JSON", "JSONL"]

JobState = Literal[
    "PENDING",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
]

PipelineStage = Literal[
    "INGESTION",
    "QUALITY",
    "PERCEPTION",
    "EMBEDDING",
    "SCORING",
    "SELECTION",
    "PERSISTENCE",
]

StageStatus = Literal["waiting", "running", "completed", "failed"]
ReviewDecisionState = Literal["PENDING", "APPROVE", "REJECT"]

RejectReason = Literal[
    "DUPLICATE",
    "BAD_QUALITY",
    "NOT_USEFUL",
    "PREDICTION_ERROR",
    "OTHER",
]

GoNoGoDecision = Literal[
    "GO",
    "GO_CONDITIONAL",
    "PIVOT",
    "NO_GO",
]


# ---------------------------------------------------------------------------
# Commands aligned with OpenAPI request schemas
# ---------------------------------------------------------------------------


class AnnotationResolverPort(Protocol):
    """Resolves canonical GT references without exposing source-specific parsing."""

    def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        """Return VALID, MISSING, INVALID, or AMBIGUOUS for one canonical frame."""


@dataclass(frozen=True, slots=True)
class DatasetIndexCommand:
    """Transport-neutral counterpart of ``DatasetIndexRequest``."""

    name: str
    root_uri: str
    source_type: SourceType
    camera: str
    schema_version: str
    manifest_uri: str | None = None
    skip_invalid_items: bool = True
    id_generation_rule: str = FRAME_ID_RULE
    metadata_mapping: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class YoloLabelRootCommand:
    source_id: str
    root_uri: str


@dataclass(frozen=True, slots=True)
class ConfiguredAnnotationSourceCommand:
    source_type: str
    annotation_dialect: str
    image_root_uri: str | None = None
    label_root_uri: str | None = None
    yolo_label_roots: tuple[YoloLabelRootCommand, ...] = ()
    depth_type: str | None = None
    depth_scale: float | None = None
    invalid_value: float | int | None = None
    segmentation_ignore_label: int | None = None


@dataclass(frozen=True, slots=True)
class PrepareDatasetPartitionCommand:
    current_dataset_id: str
    perception_task: PerceptionTask
    organization: DatasetOrganization
    annotation_source: ConfiguredAnnotationSourceCommand | None = None
    labeled_source_dataset_id: str | None = None
    production_eligible: bool = True


@dataclass(frozen=True, slots=True)
class ModelConfigCommand:
    """Task/model identity embedded in ``CreateRunRequest``.

    ``perception_task`` and ``model_family`` are product selections;
    ``model_version`` is the selected catalog key; ``model_id`` is the resolved
    internal runtime identity; ``checkpoint_ref`` is a backend-visible local
    checkpoint. ``detector_id`` and ``uncertainty_method`` remain optional
    compatibility aliases.
    """

    model_version: str
    device: DeviceType
    batch_size: int
    perception_task: PerceptionTask
    model_id: str
    model_family: str
    checkpoint_ref: str | None = None
    config_hash: str | None = None
    detector_id: str | None = None
    uncertainty_method: str | None = None
    confidence_threshold: float = 0.25


@dataclass(frozen=True, slots=True)
class VerifyModelCommand:
    """Read-only exact-model checkpoint verification request."""

    model_id: str
    checkpoint_ref: str
    device: DeviceType = "AUTO"
    perception_task: PerceptionTask | None = None


@dataclass(frozen=True, slots=True)
class EncoderConfigCommand:
    """Embedding encoder configuration embedded in ``CreateRunRequest``."""

    encoder_name: str
    encoder_version: str
    dimension: int
    normalized: bool


@dataclass(frozen=True, slots=True)
class QualityConfigCommand:
    """Quality-gate settings embedded in ``CreateRunRequest``."""

    blur_threshold: float | None = None
    min_brightness: float | None = None
    max_brightness: float | None = None
    skip_unreadable: bool = True


@dataclass(frozen=True, slots=True)
class PrivacyConfigCommand:
    """Privacy policy embedded in ``CreateRunRequest``."""

    mode: DataMode
    fail_closed: bool
    detector_version: str | None = None
    threshold: float | None = None
    fallback_full_frame_blur: bool = False


@dataclass(frozen=True, slots=True)
class SelectionWeightsCommand:
    """Normalized hybrid-score weights."""

    uncertainty: float
    novelty: float
    rarity: float
    quality: float


@dataclass(frozen=True, slots=True)
class SoftQuotaConfigCommand:
    """Versioned CP5F policy configuration, independent of candidate payloads."""

    policy: str = "deficit_aware_class_cluster_v1"
    config_version: str = "soft-quota-v1"
    class_enabled: bool = True
    class_max_fraction: float = 0.20
    cluster_enabled: bool = True
    cluster_max_fraction: float = 0.10
    cluster_min_per_target_cluster: int = 1
    condition_enabled: bool = False
    business_priority_enabled: bool = False


@dataclass(frozen=True, slots=True)
class SoftQuotaContextCommand:
    """Task and precomputed coverage metadata consumed by soft quota policy."""

    perception_task: PerceptionTask
    class_ids_by_frame: Mapping[str, tuple[str, ...]] | None = None
    known_class_frame_counts: Mapping[str, int] | None = None
    known_class_frame_total: int | None = None
    cluster_id_by_frame: Mapping[str, str] | None = None


@dataclass(frozen=True, slots=True)
class SelectionConstraintsCommand:
    """Deduplication, temporal, quota and fallback guardrails."""

    candidate_multiplier: float = 3.0
    cosine_duplicate_threshold: float = 0.98
    perceptual_hash_threshold: int | None = None
    min_temporal_gap_seconds: float | None = None
    scene_cap: int | None = None
    soft_quota: SoftQuotaConfigCommand | None = None
    soft_quota_context: SoftQuotaContextCommand | None = None
    deterministic_fallback: bool = True


@dataclass(frozen=True, slots=True)
class SelectionConfigCommand:
    """Selection configuration embedded in ``CreateRunRequest``."""

    strategy: SelectionStrategy
    top_k: int
    seed: int
    config_version: str
    weights: SelectionWeightsCommand
    constraints: SelectionConstraintsCommand


@dataclass(frozen=True, slots=True)
class CreateRunCommand:
    """Transport-neutral counterpart of ``CreateRunRequest``."""

    name: str
    dataset_id: str
    model: ModelConfigCommand
    encoder: EncoderConfigCommand
    quality: QualityConfigCommand
    privacy: PrivacyConfigCommand
    selection: SelectionConfigCommand
    manifest_ref: str | None = None
    reference_set_ref: str | None = None
    reference_set_hash: str | None = None
    calibration_split_id: str | None = None
    partition_id: str | None = None
    schema_version: str = "fleet-miner-run/1.0"
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class ReviewDecisionCommand:
    """Transport-neutral counterpart of ``DecisionUpsertRequest``."""

    run_id: str
    dataset_id: str
    batch_id: str
    decision: ReviewDecision
    reject_reason: str | None = None
    note: str | None = None
    review_duration_ms: int | None = None
    expected_version: int = 0


@dataclass(frozen=True, slots=True)
class ReviewArtifactSnapshot:
    artifact_type: str
    available: bool
    href: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SegmentationLegendItemSnapshot:
    class_id: int
    class_name: str
    color: str


@dataclass(frozen=True, slots=True)
class ReviewDecisionSnapshot:
    decision: ReviewDecisionState
    reject_reason: str | None
    note: str | None
    reviewer_id: str | None
    version: int
    created_at: datetime | None
    updated_at: datetime | None


@dataclass(frozen=True, slots=True)
class ReviewRareCaseEvidenceSnapshot:
    used: bool
    normalized: float | None
    route: str | None


@dataclass(frozen=True, slots=True)
class ReviewBatchRefinementSnapshot:
    duplicate_status: str | None
    similarity: float | None
    diversity_score: float | None
    temporal_status: str | None
    class_quota: bool
    cluster_quota: bool


@dataclass(frozen=True, slots=True)
class ReviewSelectionEvidenceSnapshot:
    preselection_rank: int | None
    preselection_pool_size: int | None
    final_rank: int | None
    base_priority_score: float | None
    rare_case: ReviewRareCaseEvidenceSnapshot
    batch_refinement: ReviewBatchRefinementSnapshot
    fallback_reason: str | None
    strategy: str | None = None
    seed: int | None = None
    requested_top_k: int | None = None
    candidate_pool_size: int | None = None
    sampling_probability: float | None = None


@dataclass(frozen=True, slots=True)
class ReviewCandidateSnapshot:
    run_id: str
    dataset_id: str
    frame_id: str
    rank: int | None
    reason_codes: tuple[str, ...]
    decision: ReviewDecisionState
    decision_version: int
    preview_available: bool
    available_artifact_types: tuple[str, ...]
    task: str | None = None
    canonical_output_available: bool = False
    score_evidence: Mapping[str, object] = field(default_factory=dict)
    final_score: float | None = None
    base_priority_score: float | None = None
    selection_evidence: ReviewSelectionEvidenceSnapshot | None = None
    artifacts: tuple[ReviewArtifactSnapshot, ...] = ()


@dataclass(frozen=True, slots=True)
class ReviewCandidateDetailSnapshot:
    candidate: ReviewCandidateSnapshot
    metadata: Mapping[str, object]
    task: str
    prediction: Mapping[str, object]
    scores: Mapping[str, object]
    decision: ReviewDecisionSnapshot
    artifacts: tuple[ReviewArtifactSnapshot, ...]
    provenance: Mapping[str, object] = field(default_factory=dict)
    segmentation_legend: tuple[SegmentationLegendItemSnapshot, ...] = ()


@dataclass(frozen=True, slots=True)
class LocalImageExportSnapshot:
    batch_id: str
    run_id: str
    status: str
    exported_count: int
    destination: str


@dataclass(frozen=True, slots=True)
class ReviewSummarySnapshot:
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


# ---------------------------------------------------------------------------
# Application snapshots aligned with OpenAPI response resources
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidationIssueSnapshot:
    field: str
    message: str
    file: str | None = None
    line: int | None = None
    item_id: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetManifestSnapshot:
    dataset_id: str
    root_uri: str
    source_type: SourceType
    camera: str
    schema_version: str
    name: str | None = None
    manifest_uri: str | None = None
    config_hash: str | None = None
    created_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class DatasetIndexResult:
    dataset: DatasetManifestSnapshot
    total_items: int
    valid_items: int
    invalid_items: int
    duplicate_ids: int
    issues: tuple[ValidationIssueSnapshot, ...] = ()
    preview_frame_ids: tuple[str, ...] = ()
    compatibility: Literal["CORE", "FULL"] = "CORE"
    compatibility_limitations: tuple[str, ...] = ()
    field_availability: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class JobReceipt:
    job_id: str
    run_id: str
    state: JobState
    stage: PipelineStage
    created_at: datetime
    idempotency_key: str | None = None


@dataclass(frozen=True, slots=True)
class RunProgressSnapshot:
    stage: PipelineStage
    processed_frames: int
    total_frames: int
    failed_frames: int
    percent: float
    estimated_seconds_remaining: int | None = None


@dataclass(frozen=True, slots=True)
class RunStageSnapshot:
    code: PipelineStage
    status: StageStatus


@dataclass(frozen=True, slots=True)
class RunStageProgressSnapshot:
    """Durable G4 progress for one canonical pipeline stage."""

    stage: PipelineStage
    status: StageStatus
    completed_units: int
    total_units: int | None
    unit_type: str | None
    current_frame_id: str | None
    updated_at: datetime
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


@dataclass(frozen=True, slots=True)
class RunFailureSnapshot:
    code: str
    message: str
    stage: PipelineStage
    retryable: bool


@dataclass(frozen=True, slots=True)
class RunStatusSnapshot:
    run_id: str
    state: RunStatus
    progress: RunProgressSnapshot | None
    revision: int
    updated_at: datetime
    next_action: str | None = None
    last_error: str | None = None
    failed_stage: PipelineStage | None = None
    retryable: bool | None = None
    completed_stages: tuple[PipelineStage, ...] = ()
    stages: tuple[RunStageSnapshot, ...] = ()
    stage_progress: RunStageProgressSnapshot | None = None
    overall_percent: float | None = None
    failure: RunFailureSnapshot | None = None


@dataclass(frozen=True, slots=True)
class BatchLockBlockerSnapshot:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class BatchContractSnapshot:
    batch_id: str
    run_id: str
    status: BatchStatus
    revision: int
    selected_count: int
    approved_count: int
    rejected_count: int
    pending_count: int
    lockable: bool
    blocking_reasons: tuple[BatchLockBlockerSnapshot, ...]
    created_at: datetime
    updated_at: datetime
    locked_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ExportChecksumSnapshot:
    algorithm: str
    digest: str


@dataclass(frozen=True, slots=True)
class ExportSnapshot:
    export_id: str
    batch_id: str
    run_id: str
    format: ExportFormat
    schema_version: str
    filename: str
    item_count: int
    checksum: ExportChecksumSnapshot
    created_at: datetime
    download_href: str


@dataclass(frozen=True, slots=True)
class ExportPreviewSnapshot:
    batch_id: str
    format: ExportFormat
    schema_version: str
    item_count: int
    items: tuple[Mapping[str, object], ...]
    rendered_preview: str


@dataclass(frozen=True, slots=True)
class ComparisonSnapshot:
    same_quality_filtered_pool: bool
    same_top_k: bool
    same_constraints: bool
    random_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StrategyMetricSnapshot:
    metric: str
    hybrid_value: float | None
    random_mean: float | None
    random_sd: float | None
    relative_improvement: float | None = None
    threshold_met: bool | None = None


@dataclass(frozen=True, slots=True)
class EvaluationReportSnapshot:
    report_id: str
    run_id: str
    batch_id: str
    comparison: ComparisonSnapshot
    metrics: tuple[StrategyMetricSnapshot, ...]
    north_star_value: float | None
    decision: GoNoGoDecision
    runtime_seconds: float
    created_at: datetime
    decision_reasons: tuple[str, ...] = ()
    metric_definition_version: str = "mvp-metrics/1.0"


# ---------------------------------------------------------------------------
# Logical application ports
# ---------------------------------------------------------------------------


class DatasetIngestionPort(Protocol):
    def index_dataset(
        self,
        command: DatasetIndexCommand,
        actor_id: str,
    ) -> DatasetIndexResult:
        """Validate metadata and index local frame references."""
        ...


class RunWorkflowPort(Protocol):
    def create_run(
        self,
        command: CreateRunCommand,
        actor_id: str,
        *,
        idempotency_key: str | None = None,
    ) -> SelectionRun:
        """Create a draft selection run without starting the pipeline."""
        ...

    def start_run(
        self,
        run_id: str,
        actor_id: str,
        idempotency_key: str,
    ) -> JobReceipt:
        """Queue an existing draft run."""
        ...

    def retry_run(
        self,
        run_id: str,
        actor_id: str,
        idempotency_key: str,
        from_stage: PipelineStage | None = None,
        invalidate_stale_cache: bool = True,
    ) -> JobReceipt:
        """Retry from a durable checkpoint while preserving valid cache data."""
        ...

    def get_run(
        self,
        run_id: str,
        actor_id: str,
    ) -> SelectionRun:
        """Return persisted run metadata."""
        ...

    def get_run_command(self, run_id: str, actor_id: str) -> CreateRunCommand:
        """Return the canonical reproducibility configuration for one run."""
        ...

    def get_run_status(
        self,
        run_id: str,
        actor_id: str,
    ) -> RunStatusSnapshot:
        """Return the compact processing status used by the UI."""
        ...


class ReviewContractPort(Protocol):
    """Small Review contract used by the Gate 7.1 transport."""

    def get_summary(self, run_id: str) -> ReviewSummarySnapshot: ...

    def list_candidates(
        self, run_id: str, *, offset: int, limit: int
    ) -> tuple[int, tuple[ReviewCandidateSnapshot, ...]]: ...

    def get_candidate_detail(
        self, run_id: str, dataset_id: str, frame_id: str
    ) -> ReviewCandidateDetailSnapshot: ...

    def render_artifact(
        self, *, run_id: str, dataset_id: str, frame_id: str, artifact_type: str
    ) -> tuple[bytes, str]: ...

    def save_decision(
        self,
        *,
        run_id: str,
        dataset_id: str,
        frame_id: str,
        actor_id: str,
        idempotency_key: str,
        command: ReviewDecisionCommand,
    ) -> ReviewDecisionSnapshot: ...
