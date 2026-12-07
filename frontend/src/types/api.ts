export type DatasetSourceType =
  | "FOLDER"
  | "MANIFEST_CSV"
  | "MANIFEST_JSON"
  | "MANIFEST_JSONL"
  | "NUSCENES"
  | "BDD100K"
  | "WAYMO_OPEN"
  | "KITTI_DEPTH";

export type PerceptionTask = "detection" | "segmentation" | "depth";
export type DatasetOrganization = "MIXED" | "SEPARATE";
export type AnnotationStatus = "UNLABELED" | "PARTIALLY_LABELED" | "LABELED";
export type SelectionStrategy = "random" | "temporal" | "uncertainty" | "hybrid";
export type RunStatus = "created" | "queued" | "running" | "completed" | "failed";
export type PipelineStage = "INGESTION" | "QUALITY" | "PERCEPTION" | "EMBEDDING" | "SCORING" | "SELECTION" | "PERSISTENCE";

export interface HealthResponse { status: "ok"; service: string; version: string; }

export interface DatasetIndexRequest {
  name: string;
  root_uri: string;
  source_type: DatasetSourceType;
  camera: string;
  schema_version: string;
  manifest_uri?: string;
  skip_invalid_items: boolean;
  metadata_mapping: Record<string, string>;
}

export interface FieldAvailability { available: boolean; valid_frame_count: number; }
export interface ValidationIssue { field: string; message: string; file?: string | null; line?: number | null; item_id?: string | null; }
export interface DatasetIndexResponse {
  dataset_id: string;
  valid_frame_count: number;
  invalid_frame_count: number;
  total_frame_count: number;
  compatibility: "CORE" | "FULL";
  core_compatible: boolean;
  full_compatible: boolean;
  field_availability: Record<string, FieldAvailability>;
  limitations: string[];
  validation_issues: ValidationIssue[];
}

export interface DatasetRecordResponse {
  dataset_id: string;
  name: string;
  source_type: DatasetSourceType | string | null;
  source_descriptor: string;
  frame_count: number;
  task_capabilities: PerceptionTask[];
  ground_truth_available: boolean;
  schema_version: string | null;
  created_at: string;
  updated_at: string;
}

export interface DatasetPageResponse {
  offset: number;
  limit: number;
  total: number;
  datasets: DatasetRecordResponse[];
}

export interface AnnotationSourceRequest {
  annotation_status: AnnotationStatus;
  annotation_format?: string | null;
  annotation_uri?: string | null;
  use_for_calibration: boolean;
  simulation_mode: boolean;
}
export interface AnnotationValidationResponse {
  valid: boolean;
  annotation_status: AnnotationStatus;
  annotation_format: string | null;
  annotation_uri: string | null;
  total_frame_count: number;
  labeled_frame_count: number;
  unlabeled_frame_count: number;
  invalid_annotation_count: number;
  classes: number[];
  remediation: string | null;
  supported_formats: string[];
}
export interface CalibrationSplitResponse {
  split_id: string; split_hash: string; seed: number;
  calibration_frame_ids: string[]; mining_frame_ids: string[];
  simulation_mode: boolean; calibration_count: number; mining_pool_count: number;
  overlap: number; feasible: boolean; blockers: string[];
}

export interface RunHistoryAssociation {
  available: boolean;
  ready: boolean | null;
  selected_count: number;
  reviewed_count: number;
  approved_count: number;
  rejected_count: number;
  pending_count: number;
  review_started_at: string | null;
  review_updated_at: string | null;
  batch_id: string | null;
  batch_status: string | null;
  labeling_job_id: string | null;
  labeling_state: string | null;
}

export interface RunHistoryItem {
  run_id: string;
  created_at: string;
  status: RunStatus;
  dataset_id: string;
  dataset_name: string | null;
  dataset_type: string | null;
  task: PerceptionTask | null;
  model_id: string | null;
  model_family: string | null;
  model_version: string | null;
  top_k: number | null;
  strategy: SelectionStrategy | null;
  current_stage: string | null;
  review: RunHistoryAssociation;
}

export interface RunHistoryResponse {
  offset: number;
  limit: number;
  total: number;
  runs: RunHistoryItem[];
}

export interface ModelVersionCatalog {
  version: string;
  label: string;
  available: boolean;
  model_id: string | null;
  uncertainty_method: string | null;
  calibration_required: boolean | null;
  unavailable_reason: string | null;
  architecture?: string | null;
  variant?: string | null;
  aliases?: string[];
  checkpoint_kind?: string | null;
  checkpoint_layout?: string | null;
  checkpoint_hint?: string | null;
  checkpoint_help?: string | null;
  accepted_checkpoint_layouts?: string[];
  declared_capabilities?: Record<string, unknown>;
}
export interface DatasetDeleteResponse { dataset_id: string; deleted: boolean; }
export interface DatasetReuseConfigResponse {
  dataset_id: string;
  name: string;
  source_type: DatasetSourceType | null;
  root_uri: string;
  manifest_uri: string | null;
  metadata_mapping: Record<string, string>;
}
export interface ModelFamilyCatalog { family: string; label: string; available: boolean; versions: ModelVersionCatalog[]; }
export interface ModelTaskCatalog { task: PerceptionTask; label: string; families: ModelFamilyCatalog[]; }
export interface ModelCatalogResponse { tasks: ModelTaskCatalog[]; }
export interface VerifyModelRequest {
  model_id: string;
  checkpoint_ref: string;
  device: "AUTO" | "CPU" | "CUDA" | "MPS";
  perception_task?: PerceptionTask;
}
export interface VerifyModelResponse {
  verified: boolean;
  model_id: string;
  task: PerceptionTask | null;
  architecture: string | null;
  variant: string | null;
  checkpoint_status: string;
  checkpoint_kind: string | null;
  checkpoint_layout: string | null;
  requested_device: string;
  resolved_device: string | null;
  declared_capabilities: Record<string, unknown>;
  verified_capabilities: Record<string, unknown> | null;
  uncertainty_method: string | null;
  calibration_required: boolean | null;
  verification_version: string;
  verification_fingerprint: string | null;
  blocker_code: string | null;
  blocker_reason: string | null;
}

export interface PrepareDatasetPartitionRequest {
  perception_task: PerceptionTask;
  organization: DatasetOrganization;
  annotation_source?: {
    source_type: string;
    annotation_dialect: string;
    image_root_uri?: string | null;
    label_root_uri?: string | null;
    yolo_label_roots: Array<{ source_id: string; root_uri: string }>;
    depth_type?: "relative" | "metric" | null;
    depth_scale?: number | null;
    invalid_value?: number | null;
    segmentation_ignore_label?: number | null;
  };
  labeled_source_dataset_id?: string | null;
  production_eligible: boolean;
}
export interface DatasetPartitionResponse {
  partition_id: string;
  partition_hash: string;
  perception_task: PerceptionTask;
  organization: DatasetOrganization;
  current_dataset_id: string;
  labeled_source_dataset_id: string | null;
  labeled_frame_ids: string[];
  unlabeled_frame_ids: string[];
}
export interface KnownReferenceResponse {
  reference_dataset_id: string;
  reference_set_id: string;
  reference_set_ref: string;
  reference_set_hash: string;
  frame_count: number;
  encoder_name: string;
  encoder_version: string;
}
export type KnownReferenceBuildState = "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
export type KnownReferenceBuildPhase = "VALIDATING_REFERENCE" | "LOADING_EMBEDDING_MODEL" | "EMBEDDING" | "PERSISTING_REFERENCE" | "COMPLETED";
export interface KnownReferenceBuildResponse {
  build_id: string;
  reference_dataset_id: string;
  current_dataset_id: string;
  state: KnownReferenceBuildState;
  processed_frames: number;
  total_frames: number;
  current_frame_id: string | null;
  phase: KnownReferenceBuildPhase;
  substage: string | null;
  phase_processed_frames: number | null;
  phase_total_frames: number | null;
  batch_index: number | null;
  total_batches: number | null;
  elapsed_seconds: number | null;
  eta_seconds: number | null;
  percent: number;
  result: KnownReferenceResponse | null;
  error: string | null;
}

export interface SelectionWeights { uncertainty: number; novelty: number; rarity: number; quality: number; }
export interface LocalImageExportResponse { batch_id: string; run_id: string; status: string; exported_count: number; destination: string; }
export type LocalImageExportJobState = "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
export interface LocalImageExportJobResponse {
  job_id: string; batch_id: string; run_id: string; state: LocalImageExportJobState;
  processed_count: number; total_count: number; current_frame_id: string | null;
  destination: string | null; error: string | null;
}
export interface CreateRunRequest {
  name: string;
  dataset_id: string;
  manifest_ref?: string;
  reference_set_ref?: string;
  reference_set_hash?: string;
  calibration_split_id?: string;
  partition_id?: string;
  model: {
    model_version: string;
    device: "AUTO" | "CPU" | "CUDA" | "MPS";
    batch_size: number;
    perception_task: PerceptionTask;
    model_id: string;
    model_family: string;
    checkpoint_ref?: string;
    confidence_threshold: number;
  };
  encoder: { encoder_name: string; encoder_version: string; dimension: number; normalized: boolean };
  quality: { skip_unreadable: boolean };
  privacy: { mode: "PUBLIC_DATA"; fail_closed: boolean };
  selection: {
    strategy: SelectionStrategy;
    top_k: number;
    seed: number;
    config_version: string;
    weights: SelectionWeights;
    constraints: {
      candidate_multiplier?: number;
      cosine_duplicate_threshold?: number;
      deterministic_fallback: boolean;
      soft_quota?: {
        policy: "deficit_aware_class_cluster_v1";
        config_version: "soft-quota-v1";
        class_enabled: boolean;
        class_max_fraction: number;
        cluster_enabled: boolean;
        cluster_max_fraction: number;
        cluster_min_per_target_cluster: number;
        condition_enabled: boolean;
        business_priority_enabled: boolean;
      };
    };
  };
}

export type RunPreflightRequest = CreateRunRequest;
export type ReadinessCheckStatus = "ready" | "pending_build" | "blocked" | "disabled" | "not_required";
export interface ReadinessCheck { code: string; status: ReadinessCheckStatus; blocking: boolean; message?: string | null; remediation?: string | null; }
export interface PreflightDataset { dataset_id: string; valid_frame_count: number | null; }
export interface PreflightModel {
  task: PerceptionTask;
  family: string;
  version: string;
  label: string | null;
  available: boolean;
  model_id: string | null;
  uncertainty_method: string | null;
  calibration_required: boolean | null;
}
export interface ModelRiskReadiness {
  method: string | null;
  calibration_required: boolean | null;
  calibration_status: "ready" | "pending_build" | "blocked" | "not_required" | "unavailable";
}
export interface NoveltyReadiness { status: "enabled" | "disabled" | "unavailable"; reason: string | null; }
export interface PreflightWeights { uncertainty: number; novelty: number | null; rarity: number; quality: number; }
export interface SelectionReadiness {
  top_k: number;
  strategy: SelectionStrategy;
  seed: number;
  requested_weights: PreflightWeights;
  effective_weights: PreflightWeights;
}
export interface RunPreflightResponse {
  ready: boolean;
  checks: ReadinessCheck[];
  blocking_reasons: string[];
  dataset: PreflightDataset;
  model: PreflightModel;
  model_risk: ModelRiskReadiness;
  novelty: NoveltyReadiness;
  selection: SelectionReadiness;
}

export interface CalibrationBuildResponse {
  build_id: string;
  status: "success" | "failed";
  artifact_id?: string | null;
  artifact_path?: string | null;
  model_config_hash?: string | null;
  example_count?: number | null;
  fitted_class_ids: number[];
  split_id: string;
}

export interface RunResponse {
  run_id: string;
  dataset_id: string;
  model_id: string;
  model_version: string;
  top_k: number;
  strategy: SelectionStrategy;
  status: RunStatus;
  seed: number;
  created_at: string;
}
export interface JobReceipt { job_id: string; run_id: string; state: string; stage: PipelineStage; created_at: string; idempotency_key?: string | null; }
export interface RunStatusResponse {
  run_id: string;
  status: RunStatus;
  current_stage: PipelineStage | null;
  processed: number;
  total: number;
  failed: number;
  percent: number | null;
  error: string | null;
  failed_stage: PipelineStage | null;
  retryable: boolean | null;
  completed_stages: PipelineStage[];
  stages: RunStageStatusResponse[];
  revision: number;
  updated_at: string;
  stage_progress: RunStageProgressResponse | null;
  overall_percent: number | null;
  failure: RunFailureResponse | null;
}

export type RunStageStatus = "waiting" | "running" | "completed" | "failed";
export interface RunStageStatusResponse {
  code: PipelineStage;
  status: RunStageStatus;
}
export interface RunStageProgressResponse {
  stage: PipelineStage;
  status: RunStageStatus;
  completed_units: number;
  total_units: number | null;
  total_known: boolean;
  unit_type: string | null;
  current_frame_id: string | null;
  substage?: string | null;
  current_frame_index?: number | null;
  current_frame_total?: number | null;
  substage_completed_units?: number | null;
  substage_total_units?: number | null;
  activity?: string | null;
  current_frame_start_index?: number | null;
  current_frame_end_index?: number | null;
  batch_index?: number | null;
  total_batches?: number | null;
  activity_started_at?: string | null;
  updated_at: string;
}
export interface RunFailureResponse {
  code: string;
  message: string;
  stage: PipelineStage;
  retryable: boolean;
}

export type ReviewDecisionState = "PENDING" | "APPROVE" | "REJECT";
export type ReviewArtifactType = "source" | "segmentation_mask" | "depth_preview";

export interface ReviewSummaryResponse {
  run_id: string;
  ready: boolean;
  requested_top_k: number | null;
  candidate_count: number;
  reviewed_count: number;
  approved_count: number;
  rejected_count: number;
  pending_count: number;
  editable: boolean;
  locked: boolean;
}

export interface ReviewCandidateResponse {
  run_id: string;
  dataset_id: string;
  frame_id: string;
  rank: number | null;
  reason_codes: string[];
  decision: ReviewDecisionState;
  decision_version: number;
  preview_available: boolean;
  available_artifact_types: ReviewArtifactType[];
  task: string | null;
  canonical_output_available: boolean;
  score_evidence: ReviewScoreEvidence;
  final_score: number | null;
  base_priority_score: number | null;
  selection_evidence: ReviewSelectionEvidence;
  artifacts: ReviewArtifactResponse[];
}

export interface ReviewScoreComponent { raw: number | null; normalized: number | null; method: string | null; status?: string | null; }
export interface ReviewScoreEvidence { model_risk: ReviewScoreComponent | null; novelty: ReviewScoreComponent | null; rarity: ReviewScoreComponent | null; }
export interface ReviewRareCaseEvidence { used: boolean; normalized: number | null; route: string | null; }
export interface ReviewBatchRefinementEvidence { duplicate_status: string | null; similarity: number | null; diversity_score: number | null; temporal_status: string | null; class_quota: boolean; cluster_quota: boolean; }
export interface ReviewSelectionEvidence { preselection_rank: number | null; preselection_pool_size: number | null; final_rank: number | null; base_priority_score: number | null; rare_case: ReviewRareCaseEvidence; batch_refinement: ReviewBatchRefinementEvidence; fallback_reason: string | null; strategy?: string | null; seed?: number | null; requested_top_k?: number | null; candidate_pool_size?: number | null; sampling_probability?: number | null; }

export interface ReviewCandidatePageResponse {
  run_id: string;
  offset: number;
  limit: number;
  total: number;
  candidates: ReviewCandidateResponse[];
}

export interface ReviewArtifactResponse {
  artifact_type: ReviewArtifactType;
  available: boolean;
  href: string | null;
}

export interface ReviewDecisionResponse {
  decision: ReviewDecisionState;
  reject_reason: string | null;
  note: string | null;
  reviewer_id: string | null;
  version: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface SegmentationLegendItem {
  class_id: number;
  class_name: string;
  color: string;
}

export interface ReviewCandidateDetailResponse {
  candidate: ReviewCandidateResponse;
  metadata: Record<string, unknown>;
  task: string;
  prediction: Record<string, unknown>;
  scores: Record<string, unknown>;
  decision: ReviewDecisionResponse;
  artifacts: ReviewArtifactResponse[];
  provenance: Record<string, unknown>;
  segmentation_legend?: SegmentationLegendItem[];
}

export type BatchStatus = "DRAFT" | "LOCKED";
export interface BatchLockBlocker { code: string; message: string; }
export interface BatchSummaryResponse {
  batch_id: string;
  run_id: string;
  status: BatchStatus;
  revision: number;
  selected_count: number;
  approved_count: number;
  rejected_count: number;
  pending_count: number;
  lockable: boolean;
  blocking_reasons: BatchLockBlocker[];
  created_at: string;
  updated_at: string;
  locked_at?: string | null;
}
export type ExportFormat = "CSV" | "JSON" | "JSONL";
export interface ExportChecksum { algorithm: string; digest: string; }
export interface ExportResponse {
  export_id: string;
  batch_id: string;
  run_id: string;
  format: ExportFormat;
  schema_version: string;
  filename: string;
  item_count: number;
  checksum: ExportChecksum;
  created_at: string;
  download_href: string;
}
export interface ExportDeleteResponse {
  batch_id: string;
  export_id: string;
  deleted: boolean;
}
export interface ExportPreviewResponse {
  batch_id: string;
  format: ExportFormat;
  schema_version: string;
  item_count: number;
  items: Record<string, unknown>[];
  rendered_preview: string;
}

export interface ReviewDecisionRequest {
  decision: "PENDING" | "APPROVE" | "REJECT";
  reject_reason: string | null;
  note: string | null;
  expected_version: number;
}

export type ComparisonTargetStrategy = "hybrid" | "uncertainty";
export interface ComparisonMetricValue { baseline: number | null; target: number | null; delta: number | null; baseline_available: number; target_available: number; }
export interface SignalComparison { signal: "U" | "N" | "R"; baseline_mean: number | null; target_mean: number | null; baseline_available: number; target_available: number; }
export interface DistributionSummary { count: number; minimum: number | null; q1: number | null; median: number | null; q3: number | null; maximum: number | null; }
export interface HighValueCapture { signal: "U" | "N" | "R"; available: boolean; top_fraction: number; high_value_count: number; baseline_capture_count: number; baseline_capture_rate: number | null; target_capture_count: number; target_capture_rate: number | null; }
export interface OverlapSummary { baseline_only_count: number; shared_count: number; target_only_count: number; jaccard: number; baseline_only_ids: string[]; shared_ids: string[]; target_only_ids: string[]; }
export interface SelectionComparisonResponse {
  run_id: string;
  baseline_strategy: "random";
  target_strategy: ComparisonTargetStrategy;
  top_k: number;
  candidate_pool_size: number;
  signals: SignalComparison[];
  posthoc_batch_value: ComparisonMetricValue;
  value_distribution_baseline: DistributionSummary;
  value_distribution_target: DistributionSummary;
  high_value_capture: HighValueCapture[];
  diversity: ComparisonMetricValue;
  overlap: OverlapSummary;
  model_risk_distribution_baseline: DistributionSummary | null;
  model_risk_distribution_target: DistributionSummary | null;
  posthoc_value_is_selection_objective_for_target: boolean;
  reused: Record<string, boolean>;
  rerun: string[];
}

export type LabelingProvider = "CVAT" | "LABEL_STUDIO";
export type LabelingJobState = "CREATING" | "ACTIVE" | "PARTIAL" | "COMPLETED" | "FAILED" | "UNKNOWN";
export type LabelingSyncResult = "IMPORTED" | "UNCHANGED" | "WARNING" | "FAILED";
export interface LabelingProviderResponse { provider: LabelingProvider; configured: boolean; reachable: boolean | null; capabilities: Record<string, unknown>[]; base_url: string | null; configuration_source: "ENV" | "RUNTIME" | null; }
export interface LabelingProviderConfigureRequest { base_url: string; api_token: string; verify_tls: boolean; auth_scheme?: "bearer" | "token" | null; }
export interface LabelingProviderConfigurationResponse { provider: LabelingProvider; configured: boolean; reachable: boolean; base_url: string; message: string | null; }
export interface LabelingBatchResponse { batch_id: string; run_id: string; dataset_id: string; dataset_name: string | null; task: PerceptionTask | null; model_id: string | null; selected_count: number; approved_count: number; locked_at: string | null; eligible: boolean; blockers: { code: string; message: string }[]; }
export interface LabelingProjectResponse { project_id: string; name: string; capabilities: string[]; }
export interface LabelingConnectionResponse { provider: string; reachable: boolean; message: string | null; }
export interface LabelingPreflightResponse { batch_id: string; provider: LabelingProvider; project_id: string; task: PerceptionTask | null; approved_count: number; asset_ready_count: number; mapping_ready_count: number; unsupported_count: number; ready: boolean; can_push?: boolean; annotation_ready?: boolean; blockers?: { code: string; message: string }[]; warnings?: { code: string; message: string }[]; capabilities?: { task: string; supported: boolean; reason: string | null; code: string | null; evidence: Record<string, unknown> | null }[]; }
export interface LabelingJobRequest { provider: LabelingProvider; external_project_id: string; }
export interface LabelingJobResponse { labeling_job_id: string; batch_id: string; provider: LabelingProvider; external_project_id: string; external_project_name: string | null; external_job_id: string | null; state: LabelingJobState; task: string; item_count: number; external_url: string | null; created_at: string; updated_at: string; last_error: string | null; }
export interface LabelingMappingResponse { job_item_id: number; run_frame_id: number; dataset_id: string; frame_id: string; external_item_id: string | null; state: string; synced_at: string | null; }
export interface LabelingSyncResponse { sync_id: string; labeling_job_id: string; status: string; imported_count: number; unchanged_count: number; warning_count: number; failed_count: number; items: Record<string, unknown>[]; }
