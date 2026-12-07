PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY CHECK (length(dataset_id) > 0),
    name TEXT NOT NULL CHECK (length(name) > 0),
    dataset_type TEXT,
    source_uri TEXT NOT NULL CHECK (length(source_uri) > 0),
    schema_version TEXT,
    metadata_json TEXT CHECK (metadata_json IS NULL OR json_valid(metadata_json)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS frames (
    dataset_id TEXT NOT NULL CHECK (length(dataset_id) > 0),
    frame_id TEXT NOT NULL CHECK (length(frame_id) > 0),
    native_id TEXT NOT NULL CHECK (length(native_id) > 0),
    sample_id TEXT,
    image_uri TEXT NOT NULL CHECK (length(image_uri) > 0),
    scene_id TEXT,
    timestamp REAL,
    camera_channel TEXT,
    prev_frame_id TEXT,
    next_frame_id TEXT,
    task_capabilities_json TEXT CHECK (task_capabilities_json IS NULL OR json_valid(task_capabilities_json)),
    ground_truth_refs_json TEXT CHECK (ground_truth_refs_json IS NULL OR json_valid(ground_truth_refs_json)),
    metadata_json TEXT CHECK (metadata_json IS NULL OR json_valid(metadata_json)),
    UNIQUE (dataset_id, frame_id),
    FOREIGN KEY (dataset_id)
        REFERENCES datasets(dataset_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

-- POST-GATE12: a dataset-owned, backend-validated declaration.  Raw labels
-- stay on the backend filesystem and are never copied into browser state.
CREATE TABLE IF NOT EXISTS dataset_annotation_sources (
    dataset_id TEXT PRIMARY KEY,
    annotation_status TEXT NOT NULL CHECK (annotation_status IN ('UNLABELED','PARTIALLY_LABELED','LABELED')),
    annotation_format TEXT,
    annotation_uri TEXT,
    use_for_calibration INTEGER NOT NULL DEFAULT 0 CHECK (use_for_calibration IN (0,1)),
    simulation_mode INTEGER NOT NULL DEFAULT 0 CHECK (simulation_mode IN (0,1)),
    validation_json TEXT CHECK (validation_json IS NULL OR json_valid(validation_json)),
    descriptor_hash TEXT NOT NULL CHECK (length(descriptor_hash) > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS calibration_splits (
    split_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    split_hash TEXT NOT NULL UNIQUE,
    seed INTEGER NOT NULL CHECK (seed >= 0),
    calibration_frame_ids_json TEXT NOT NULL CHECK (json_valid(calibration_frame_ids_json)),
    mining_frame_ids_json TEXT NOT NULL CHECK (json_valid(mining_frame_ids_json)),
    simulation_mode INTEGER NOT NULL CHECK (simulation_mode IN (0,1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS calibration_builds (
    build_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    split_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('idle','validating_source','ready_to_build','building','success','failed','stale')),
    request_json TEXT NOT NULL CHECK (json_valid(request_json)),
    artifact_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    FOREIGN KEY (split_id) REFERENCES calibration_splits(split_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dataset_partitions (
    partition_id TEXT PRIMARY KEY CHECK (length(partition_id) > 0),
    partition_hash TEXT NOT NULL UNIQUE CHECK (length(partition_hash) > 0),
    schema_version TEXT NOT NULL CHECK (length(schema_version) > 0),
    perception_task TEXT NOT NULL CHECK (perception_task IN ('detection', 'segmentation', 'depth')),
    organization TEXT NOT NULL CHECK (organization IN ('MIXED', 'SEPARATE')),
    current_dataset_id TEXT NOT NULL,
    labeled_source_dataset_id TEXT,
    annotation_provenance_json TEXT NOT NULL CHECK (json_valid(annotation_provenance_json)),
    annotation_config_json TEXT NOT NULL CHECK (json_valid(annotation_config_json)),
    production_eligible INTEGER NOT NULL CHECK (production_eligible IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (current_dataset_id) REFERENCES datasets(dataset_id) ON DELETE RESTRICT,
    FOREIGN KEY (labeled_source_dataset_id) REFERENCES datasets(dataset_id) ON DELETE RESTRICT,
    CHECK (
        (organization = 'MIXED' AND labeled_source_dataset_id IS NULL)
        OR (organization = 'SEPARATE' AND labeled_source_dataset_id IS NOT NULL
            AND labeled_source_dataset_id <> current_dataset_id)
    )
);

CREATE TABLE IF NOT EXISTS dataset_partition_members (
    partition_id TEXT NOT NULL,
    frame_id TEXT NOT NULL CHECK (length(frame_id) > 0),
    dataset_id TEXT NOT NULL CHECK (length(dataset_id) > 0),
    role TEXT NOT NULL CHECK (role IN ('L', 'U')),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    PRIMARY KEY (partition_id, frame_id),
    UNIQUE (partition_id, role, ordinal),
    FOREIGN KEY (partition_id) REFERENCES dataset_partitions(partition_id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id, frame_id) REFERENCES frames(dataset_id, frame_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dataset_partition_annotation_evidence (
    partition_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('VALID', 'MISSING')),
    provenance_json TEXT NOT NULL CHECK (json_valid(provenance_json)),
    evidence_json TEXT NOT NULL CHECK (json_valid(evidence_json)),
    PRIMARY KEY (partition_id, frame_id),
    FOREIGN KEY (partition_id, frame_id)
        REFERENCES dataset_partition_members(partition_id, frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_configs (
    config_id TEXT PRIMARY KEY CHECK (length(config_id) > 0),
    config_version TEXT NOT NULL CHECK (length(config_version) > 0),
    config_hash TEXT NOT NULL UNIQUE CHECK (length(config_hash) > 0),
    config_json TEXT NOT NULL CHECK (json_valid(config_json)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY CHECK (length(run_id) > 0),
    dataset_id TEXT NOT NULL CHECK (length(dataset_id) > 0),
    partition_id TEXT,
    config_id TEXT NOT NULL CHECK (length(config_id) > 0),
    model_name TEXT NOT NULL CHECK (length(model_name) > 0),
    model_version TEXT NOT NULL CHECK (length(model_version) > 0),
    encoder_name TEXT NOT NULL CHECK (length(encoder_name) > 0),
    encoder_version TEXT NOT NULL CHECK (length(encoder_version) > 0),
    status TEXT NOT NULL DEFAULT 'CREATED' CHECK (length(status) > 0),
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id)
        REFERENCES datasets(dataset_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    FOREIGN KEY (partition_id)
        REFERENCES dataset_partitions(partition_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    FOREIGN KEY (config_id)
        REFERENCES run_configs(config_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    UNIQUE (run_id, dataset_id)
);

CREATE TRIGGER IF NOT EXISTS dataset_partition_member_owner_insert
BEFORE INSERT ON dataset_partition_members
BEGIN
    SELECT CASE WHEN NEW.role = 'U' AND NEW.dataset_id <> (
        SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id
    ) THEN RAISE(ABORT, 'partition U membership must belong to current dataset') END;
    SELECT CASE WHEN NEW.role = 'L' AND NEW.dataset_id <> COALESCE(
        (SELECT labeled_source_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id),
        (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id)
    ) THEN RAISE(ABORT, 'partition L membership must belong to label source') END;
END;

CREATE TRIGGER IF NOT EXISTS dataset_partition_member_owner_update
BEFORE UPDATE OF partition_id, dataset_id, role ON dataset_partition_members
BEGIN
    SELECT CASE WHEN NEW.role = 'U' AND NEW.dataset_id <> (
        SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id
    ) THEN RAISE(ABORT, 'partition U membership must belong to current dataset') END;
    SELECT CASE WHEN NEW.role = 'L' AND NEW.dataset_id <> COALESCE(
        (SELECT labeled_source_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id),
        (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id)
    ) THEN RAISE(ABORT, 'partition L membership must belong to label source') END;
END;

-- V2 companion metadata: keep legacy runs unchanged for existing consumers.
CREATE TABLE IF NOT EXISTS run_perception_configs (
    run_id TEXT PRIMARY KEY CHECK (length(run_id) > 0),
    perception_task TEXT NOT NULL CHECK (perception_task IN ('detection', 'segmentation', 'depth')),
    model_id TEXT NOT NULL CHECK (length(model_id) > 0),
    model_family TEXT NOT NULL CHECK (length(model_family) > 0),
    model_version TEXT NOT NULL CHECK (length(model_version) > 0),
    checkpoint_ref TEXT,
    config_hash TEXT,
    config_version TEXT NOT NULL CHECK (length(config_version) > 0),
    architecture TEXT,
    variant TEXT,
    checkpoint_kind TEXT,
    verification_version TEXT,
    verification_fingerprint TEXT,
    declared_capabilities_json TEXT CHECK (declared_capabilities_json IS NULL OR json_valid(declared_capabilities_json)),
    verified_capabilities_json TEXT CHECK (verified_capabilities_json IS NULL OR json_valid(verified_capabilities_json)),
    uncertainty_method TEXT,
    calibration_required INTEGER CHECK (calibration_required IS NULL OR calibration_required IN (0, 1)),
    calibration_status TEXT CHECK (calibration_status IS NULL OR calibration_status IN ('not_required', 'ready', 'pending_build', 'blocked', 'failed')),
    calibration_identity_json TEXT CHECK (calibration_identity_json IS NULL OR json_valid(calibration_identity_json)),
    calibration_artifact_id TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_frames (
    run_frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL CHECK (length(run_id) > 0),
    dataset_id TEXT NOT NULL CHECK (length(dataset_id) > 0),
    frame_id TEXT NOT NULL CHECK (length(frame_id) > 0),
    schema_version TEXT NOT NULL CHECK (length(schema_version) > 0),
    processing_status TEXT NOT NULL CHECK (length(processing_status) > 0),
    error_code TEXT,
    error_message TEXT,
    retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)),
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    failed_stage TEXT,
    processed_at TEXT NOT NULL CHECK (length(processed_at) > 0),
    raw_record_json TEXT CHECK (raw_record_json IS NULL OR json_valid(raw_record_json)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, dataset_id, frame_id),
    FOREIGN KEY (run_id, dataset_id)
        REFERENCES runs(run_id, dataset_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (dataset_id, frame_id)
        REFERENCES frames(dataset_id, frame_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS quality_results (
    run_frame_id INTEGER PRIMARY KEY,
    quality_status TEXT NOT NULL CHECK (length(quality_status) > 0),
    blur_score REAL,
    brightness_score REAL,
    privacy_status TEXT,
    quality_reasons_json TEXT CHECK (quality_reasons_json IS NULL OR json_valid(quality_reasons_json)),
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    run_frame_id INTEGER NOT NULL,
    prediction_id TEXT,
    class_id INTEGER NOT NULL CHECK (class_id >= 0),
    class_name TEXT NOT NULL CHECK (length(class_name) > 0),
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL CHECK (x_max >= x_min),
    y_max REAL NOT NULL CHECK (y_max >= y_min),
    bbox_format TEXT NOT NULL CHECK (length(bbox_format) > 0),
    bbox_unit TEXT NOT NULL CHECK (length(bbox_unit) > 0),
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

-- Canonical V2 task-aware output. Artifact references only; never dense bytes.
CREATE TABLE IF NOT EXISTS perception_outputs (
    run_frame_id INTEGER PRIMARY KEY,
    task_type TEXT NOT NULL CHECK (task_type IN ('detection', 'segmentation', 'depth')),
    output_json TEXT NOT NULL CHECK (json_valid(output_json)),
    artifact_refs_json TEXT NOT NULL CHECK (json_valid(artifact_refs_json)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_frame_id) REFERENCES run_frames(run_frame_id) ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS uncertainty_results (
    run_frame_id INTEGER PRIMARY KEY,
    task_type TEXT NOT NULL CHECK (task_type IN ('detection', 'segmentation', 'depth')),
    method TEXT NOT NULL CHECK (length(method) > 0),
    status TEXT NOT NULL CHECK (status IN ('ok', 'unsupported', 'uncalibrated', 'no_prediction', 'no_detection', 'error')),
    frame_score_raw REAL,
    frame_score_normalized REAL CHECK (frame_score_normalized IS NULL OR (frame_score_normalized >= 0 AND frame_score_normalized <= 1)),
    uncertainty_map_ref_json TEXT CHECK (uncertainty_map_ref_json IS NULL OR json_valid(uncertainty_map_ref_json)),
    instance_scores_json TEXT NOT NULL CHECK (json_valid(instance_scores_json)),
    components_json TEXT NOT NULL CHECK (json_valid(components_json)),
    method_config_version TEXT,
    model_id TEXT,
    model_version TEXT,
    config_hash TEXT,
    FOREIGN KEY (run_frame_id) REFERENCES run_frames(run_frame_id) ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS embeddings (
    run_frame_id INTEGER PRIMARY KEY,
    embedding_uri TEXT NOT NULL CHECK (length(embedding_uri) > 0),
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    dtype TEXT NOT NULL CHECK (length(dtype) > 0),
    normalized INTEGER NOT NULL CHECK (normalized IN (0, 1)),
    encoder_name TEXT NOT NULL CHECK (length(encoder_name) > 0),
    encoder_version TEXT NOT NULL CHECK (length(encoder_version) > 0),
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS frame_scores (
    run_frame_id INTEGER PRIMARY KEY,
    uncertainty_raw REAL,
    uncertainty_normalized REAL CHECK (uncertainty_normalized IS NULL OR (uncertainty_normalized >= 0 AND uncertainty_normalized <= 1)),
    uncertainty_method TEXT,
    novelty_raw REAL,
    novelty_normalized REAL CHECK (novelty_normalized IS NULL OR (novelty_normalized >= 0 AND novelty_normalized <= 1)),
    novelty_method TEXT,
    rarity_raw REAL,
    rarity_normalized REAL CHECK (rarity_normalized IS NULL OR (rarity_normalized >= 0 AND rarity_normalized <= 1)),
    rarity_method TEXT,
    normalization_method TEXT,
    base_priority_score REAL CHECK (base_priority_score IS NULL OR (base_priority_score >= 0 AND base_priority_score <= 1)),
    method_config_version TEXT,
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS selection_results (
    run_frame_id INTEGER PRIMARY KEY,
    selection_status TEXT NOT NULL CHECK (length(selection_status) > 0),
    selected INTEGER NOT NULL CHECK (selected IN (0, 1)),
    rank INTEGER CHECK (rank IS NULL OR rank >= 1),
    preselection_rank INTEGER CHECK (preselection_rank IS NULL OR preselection_rank >= 1),
    preselection_pool_size INTEGER CHECK (preselection_pool_size IS NULL OR preselection_pool_size >= 1),
    final_score REAL CHECK (final_score IS NULL OR (final_score >= 0 AND final_score <= 1)),
    diversity_score REAL CHECK (diversity_score IS NULL OR (diversity_score >= 0 AND diversity_score <= 1)),
    rare_case_score REAL CHECK (rare_case_score IS NULL OR (rare_case_score >= 0 AND rare_case_score <= 1)),
    rare_case_used INTEGER NOT NULL DEFAULT 0 CHECK (rare_case_used IN (0, 1)),
    selection_route TEXT,
    cluster_id INTEGER,
    duplicate_status TEXT,
    duplicate_group TEXT,
    representative_frame_id TEXT,
    representative_run_frame_id INTEGER,
    similarity_value REAL,
    temporal_status TEXT,
    rejection_reason TEXT,
    conflict_reason TEXT,
    fallback_reason TEXT,
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (representative_run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS selection_reason_codes (
    run_frame_id INTEGER NOT NULL,
    reason_code TEXT NOT NULL CHECK (length(reason_code) > 0),
    PRIMARY KEY (run_frame_id, reason_code),
    FOREIGN KEY (run_frame_id)
        REFERENCES selection_results(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_frame_id INTEGER NOT NULL,
    reviewer_id TEXT NOT NULL CHECK (length(reviewer_id) > 0),
    decision TEXT NOT NULL CHECK (length(decision) > 0),
    reject_reason TEXT,
    note TEXT,
    version INTEGER NOT NULL CHECK (version >= 1),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (decision <> 'REJECT' OR (reject_reason IS NOT NULL AND length(reject_reason) > 0)),
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_decision_idempotency (
    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id TEXT NOT NULL CHECK (length(actor_id) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
    decision_id INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (actor_id, idempotency_key),
    FOREIGN KEY (decision_id)
        REFERENCES review_decisions(decision_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY CHECK (length(batch_id) > 0),
    run_id TEXT NOT NULL CHECK (length(run_id) > 0),
    name TEXT,
    status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (length(status) > 0),
    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
    target_size INTEGER CHECK (target_size IS NULL OR target_size > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    locked_at TEXT,
    FOREIGN KEY (run_id)
        REFERENCES runs(run_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS batches_one_per_run ON batches(run_id);

CREATE TABLE IF NOT EXISTS batch_items (
    batch_id TEXT NOT NULL CHECK (length(batch_id) > 0),
    run_frame_id INTEGER NOT NULL,
    display_order INTEGER CHECK (display_order IS NULL OR display_order >= 1),
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (batch_id, run_frame_id),
    FOREIGN KEY (batch_id)
        REFERENCES batches(batch_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exports (
    export_id TEXT PRIMARY KEY CHECK (length(export_id) > 0),
    batch_id TEXT NOT NULL CHECK (length(batch_id) > 0),
    format TEXT NOT NULL CHECK (length(format) > 0),
    schema_version TEXT NOT NULL CHECK (length(schema_version) > 0),
    file_uri TEXT NOT NULL CHECK (length(file_uri) > 0),
    checksum TEXT,
    checksum_algorithm TEXT NOT NULL DEFAULT 'sha256',
    item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0),
    filename TEXT NOT NULL DEFAULT 'fleet-miner-export',
    batch_revision INTEGER NOT NULL DEFAULT 0 CHECK (batch_revision >= 0),
    created_by TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (batch_id)
        REFERENCES batches(batch_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS batch_lock_idempotency (
    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id TEXT NOT NULL CHECK (length(actor_id) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
    batch_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (actor_id, idempotency_key),
    FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS export_idempotency (
    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id TEXT NOT NULL CHECK (length(actor_id) > 0),
    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
    export_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (actor_id, idempotency_key),
    FOREIGN KEY (export_id) REFERENCES exports(export_id) ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS export_items (
    export_id TEXT NOT NULL CHECK (length(export_id) > 0),
    run_frame_id INTEGER NOT NULL,
    row_number INTEGER CHECK (row_number IS NULL OR row_number >= 1),
    PRIMARY KEY (export_id, run_frame_id),
    FOREIGN KEY (export_id)
        REFERENCES exports(export_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (run_frame_id)
        REFERENCES run_frames(run_frame_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY CHECK (length(version) > 0),
    name TEXT NOT NULL CHECK (length(name) > 0),
    checksum TEXT,
    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE VIEW IF NOT EXISTS latest_review_decisions AS
SELECT
    decision_id,
    run_frame_id,
    reviewer_id,
    decision,
    reject_reason,
    note,
    version,
    created_at,
    updated_at
FROM (
    SELECT
        review_decisions.*,
        ROW_NUMBER() OVER (
            PARTITION BY run_frame_id
            ORDER BY version DESC, updated_at DESC, decision_id DESC
        ) AS row_num
    FROM review_decisions
)
WHERE row_num = 1;

CREATE UNIQUE INDEX IF NOT EXISTS uq_predictions_external_id
ON predictions(run_frame_id, prediction_id)
WHERE prediction_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_frames_dataset_frame
ON frames(dataset_id, frame_id);

CREATE INDEX IF NOT EXISTS idx_frames_scene_time
ON frames(dataset_id, scene_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_run_frames_run_id
ON run_frames(run_id, run_frame_id);

CREATE INDEX IF NOT EXISTS idx_run_perception_configs_task_model
ON run_perception_configs(perception_task, model_id);

CREATE TABLE IF NOT EXISTS run_stage_progress (
    run_id TEXT NOT NULL REFERENCES run_checkpoints(run_id) ON DELETE CASCADE,
    stage TEXT NOT NULL CHECK (stage IN ('INGESTION', 'QUALITY', 'PERCEPTION', 'EMBEDDING', 'SCORING', 'SELECTION', 'PERSISTENCE')),
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'completed', 'failed')),
    completed_units INTEGER NOT NULL CHECK (completed_units >= 0),
    total_units INTEGER CHECK (total_units IS NULL OR total_units >= completed_units),
    unit_type TEXT,
    current_frame_id TEXT,
    detail_json TEXT CHECK (detail_json IS NULL OR json_valid(detail_json)),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, stage)
);

CREATE INDEX IF NOT EXISTS idx_perception_outputs_task
ON perception_outputs(task_type);

CREATE INDEX IF NOT EXISTS idx_run_frames_run_status
ON run_frames(run_id, processing_status);

CREATE INDEX IF NOT EXISTS idx_scores_priority
ON frame_scores(base_priority_score DESC);

CREATE INDEX IF NOT EXISTS idx_selection_selected_rank
ON selection_results(selected, rank);

CREATE INDEX IF NOT EXISTS idx_selection_cluster
ON selection_results(cluster_id);

CREATE INDEX IF NOT EXISTS idx_selection_duplicate_group
ON selection_results(duplicate_group);

CREATE INDEX IF NOT EXISTS idx_review_run_frame
ON review_decisions(run_frame_id, updated_at DESC, version DESC);

CREATE INDEX IF NOT EXISTS idx_batch_items_batch_order
ON batch_items(batch_id, display_order);

CREATE INDEX IF NOT EXISTS idx_exports_batch
ON exports(batch_id, created_at DESC);

CREATE TABLE IF NOT EXISTS labeling_jobs (
    labeling_job_id TEXT PRIMARY KEY CHECK (length(labeling_job_id) > 0),
    batch_id TEXT NOT NULL,
    provider TEXT NOT NULL CHECK (provider IN ('CVAT', 'LABEL_STUDIO')),
    external_project_id TEXT NOT NULL,
    external_project_name TEXT,
    external_job_id TEXT,
    external_identity_json TEXT NOT NULL DEFAULT '{}',
    task_type TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('CREATING','ACTIVE','PARTIAL','COMPLETED','FAILED','UNKNOWN')),
    item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0),
    correlation_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_error TEXT,
    external_url TEXT,
    FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS labeling_job_items (
    job_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    labeling_job_id TEXT NOT NULL,
    run_frame_id INTEGER NOT NULL,
    dataset_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    external_item_id TEXT,
    external_identity_json TEXT NOT NULL DEFAULT '{}',
    mapping_state TEXT NOT NULL CHECK (mapping_state IN ('PENDING','READY','FAILED','SYNCED')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    synced_at TEXT,
    UNIQUE(labeling_job_id, run_frame_id),
    UNIQUE(labeling_job_id, external_item_id),
    FOREIGN KEY (labeling_job_id) REFERENCES labeling_jobs(labeling_job_id) ON DELETE CASCADE,
    FOREIGN KEY (run_frame_id) REFERENCES run_frames(run_frame_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS labeling_idempotency (
    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation TEXT NOT NULL CHECK (operation IN ('PUSH','SYNC')),
    actor_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(operation, actor_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS labeling_sync_runs (
    sync_id TEXT PRIMARY KEY,
    labeling_job_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    status TEXT NOT NULL,
    imported_count INTEGER NOT NULL DEFAULT 0,
    unchanged_count INTEGER NOT NULL DEFAULT 0,
    warning_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (labeling_job_id) REFERENCES labeling_jobs(labeling_job_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS labeling_sync_items (
    sync_id TEXT NOT NULL,
    job_item_id INTEGER NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('IMPORTED','UNCHANGED','WARNING','FAILED')),
    message TEXT,
    annotation_fingerprint TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(sync_id, job_item_id),
    FOREIGN KEY (sync_id) REFERENCES labeling_sync_runs(sync_id) ON DELETE CASCADE,
    FOREIGN KEY (job_item_id) REFERENCES labeling_job_items(job_item_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS labeling_annotation_versions (
    annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_item_id INTEGER NOT NULL,
    run_frame_id INTEGER NOT NULL,
    provider TEXT NOT NULL,
    task_type TEXT NOT NULL,
    external_annotation_id TEXT NOT NULL,
    external_version TEXT,
    fingerprint TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    source_updated_at TEXT,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    sync_version INTEGER NOT NULL DEFAULT 1,
    UNIQUE(job_item_id, external_annotation_id, fingerprint),
    FOREIGN KEY (job_item_id) REFERENCES labeling_job_items(job_item_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_labeling_jobs_batch ON labeling_jobs(batch_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_labeling_job_items_job ON labeling_job_items(labeling_job_id, job_item_id);
CREATE INDEX IF NOT EXISTS idx_labeling_annotations_item ON labeling_annotation_versions(job_item_id, imported_at DESC);
