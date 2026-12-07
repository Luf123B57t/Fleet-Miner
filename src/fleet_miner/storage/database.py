"""SQLite helpers for Fleet Miner persistence.

This module owns connection and transaction boundaries for dataset, frame, and
run persistence. Services use repositories/ports rather than
making domain objects depend on ``sqlite3``. Restart recovery uses persisted
records; tests must use temporary databases and never commit ``*.db`` files.
No schema redesign or business workflow implementation belongs here.
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeAlias

DatabasePath: TypeAlias = str | Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
CURRENT_SCHEMA_VERSION = "011"
CURRENT_SCHEMA_NAME = "current_schema"
_PREVIOUS_SCHEMA_VERSION = "001"
_REVIEW_SCHEMA_VERSION = "002"
_TRANSACTION_LOCK = threading.RLock()

_APPLICATION_TABLES = frozenset(
    {
        "datasets",
        "frames",
        "run_configs",
        "runs",
        "run_perception_configs",
        "run_frames",
        "quality_results",
        "predictions",
        "perception_outputs",
        "uncertainty_results",
        "embeddings",
        "frame_scores",
        "selection_results",
        "selection_reason_codes",
        "review_decisions",
        "review_decision_idempotency",
        "batches",
        "batch_lock_idempotency",
        "batch_items",
        "exports",
        "export_idempotency",
        "export_items",
        "labeling_jobs",
        "labeling_job_items",
        "labeling_idempotency",
        "labeling_sync_runs",
        "labeling_sync_items",
        "labeling_annotation_versions",
        "dataset_annotation_sources",
        "calibration_splits",
        "calibration_builds",
        "dataset_partitions",
        "dataset_partition_members",
        "dataset_partition_annotation_evidence",
        "run_stage_progress",
        "schema_migrations",
    }
)


def get_schema_sql(schema_path: DatabasePath | None = None) -> str:
    """Return schema SQL text."""
    path = Path(schema_path) if schema_path is not None else SCHEMA_PATH
    return path.read_text(encoding="utf-8")


def _is_memory_database(db_path: DatabasePath) -> bool:
    return str(db_path) == ":memory:"


def _configure_connection(connection: sqlite3.Connection, *, journal_mode: str | None) -> sqlite3.Connection:
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    if journal_mode is not None:
        connection.execute(f"PRAGMA journal_mode = {journal_mode}")
    return connection


def connect_database(db_path: DatabasePath) -> sqlite3.Connection:
    """Open a configured SQLite connection."""
    return _configure_connection(
        sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False),
        # The workspace filesystem is FUSE-backed. SQLite's WAL shared-memory
        # sidecar is not stable there and can surface as ``disk I/O error`` on
        # a later connection. DELETE journal mode keeps the database to one
        # portable journal file while the existing busy timeout handles writers.
        journal_mode=None if _is_memory_database(db_path) else "DELETE",
    )


def connect_database_readonly(db_path: DatabasePath) -> sqlite3.Connection:
    """Open an existing SQLite database without schema/WAL side effects."""
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, isolation_level=None, check_same_thread=False)
    return _configure_connection(connection, journal_mode=None)


def initialize_database(db_path: DatabasePath, schema_path: DatabasePath | None = None) -> None:
    """Initialize only a new database or validate the supported current schema."""
    if not _is_memory_database(db_path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # Do not enable WAL while inspecting an unsupported legacy database: this
    # function must reject it before any schema mutation is attempted.
    connection = _configure_connection(sqlite3.connect(str(db_path), isolation_level=None), journal_mode=None)
    try:
        if _application_table_names(connection):
            _migrate_supported_schema(connection)
            _validate_current_schema(connection)
        else:
            _initialize_fresh_database(connection, schema_path)
        _ensure_t026_checkpoint_schema(connection)
    finally:
        close_database(connection)


def _application_table_names(connection: sqlite3.Connection) -> set[str]:
    placeholders = ", ".join("?" for _ in _APPLICATION_TABLES)
    rows = connection.execute(
        f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({placeholders})",
        tuple(_APPLICATION_TABLES),
    )
    return {str(row["name"]) for row in rows}


def _storage_validation_error(message: str) -> Exception:
    # Repositories imports transaction() from this module, so importing the
    # existing storage exception only when needed avoids an import cycle.
    from fleet_miner.storage.repositories import StorageValidationError

    return StorageValidationError(message)


def _initialize_fresh_database(connection: sqlite3.Connection, schema_path: DatabasePath | None) -> None:
    """Create schema.sql and its sole version record as one transaction."""

    script = (
        "BEGIN IMMEDIATE;\n"
        f"{get_schema_sql(schema_path)}\n"
        "INSERT INTO schema_migrations (version, name, checksum) VALUES "
        f"('{CURRENT_SCHEMA_VERSION}', '{CURRENT_SCHEMA_NAME}', NULL);\n"
    )
    try:
        # executescript() commits a pending transaction before execution. The
        # BEGIN is deliberately part of this script, and commit follows schema
        # validation below.
        connection.executescript(script)
        _validate_current_schema(connection)
        connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise


def _validate_current_schema(connection: sqlite3.Connection) -> None:
    """Confirm that an application database is exactly the supported schema."""

    tables = _application_table_names(connection)
    if not _APPLICATION_TABLES <= tables:
        raise _storage_validation_error(
            f"Unsupported Fleet Miner database schema. Expected version {CURRENT_SCHEMA_VERSION}; recreate the database."
        )

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations not in (
        [
            (_PREVIOUS_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
            (_REVIEW_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
            ("003", CURRENT_SCHEMA_NAME, None),
            ("004", CURRENT_SCHEMA_NAME, None),
            ("005", CURRENT_SCHEMA_NAME, None),
            ("006", CURRENT_SCHEMA_NAME, None),
            ("007", CURRENT_SCHEMA_NAME, None),
            ("008", CURRENT_SCHEMA_NAME, None),
            ("009", CURRENT_SCHEMA_NAME, None),
            ("010", CURRENT_SCHEMA_NAME, None),
            (CURRENT_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
        ],
        [
            ("010", CURRENT_SCHEMA_NAME, None),
            (CURRENT_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
        ],
        [(CURRENT_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None)],
    ):
        raise _storage_validation_error(
            f"Unsupported Fleet Miner database schema. Expected version {CURRENT_SCHEMA_VERSION}; recreate the database."
        )


def _migrate_supported_schema(connection: sqlite3.Connection) -> None:
    """Apply the durable Review and Batch/Export migrations in place."""

    tables = _application_table_names(connection)
    if "schema_migrations" not in tables:
        return
    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations == [(_PREVIOUS_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None)]:
        with transaction(connection):
            connection.execute(
                """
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
                )
                """
            )
            connection.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, NULL)",
                (_REVIEW_SCHEMA_VERSION, CURRENT_SCHEMA_NAME),
            )

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations == [
        (_PREVIOUS_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
        (_REVIEW_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None),
    ]:
        duplicate = connection.execute(
            "SELECT run_id FROM batches GROUP BY run_id HAVING COUNT(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            raise _storage_validation_error(
                f"Cannot migrate to schema 003: multiple batches exist for run '{duplicate['run_id']}'"
            )
        with transaction(connection):
            batch_columns = {row["name"] for row in connection.execute("PRAGMA table_info(batches)")}
            if "revision" not in batch_columns:
                connection.execute(
                    "ALTER TABLE batches ADD COLUMN revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0)"
                )
            export_columns = {row["name"] for row in connection.execute("PRAGMA table_info(exports)")}
            if "checksum_algorithm" not in export_columns:
                connection.execute("ALTER TABLE exports ADD COLUMN checksum_algorithm TEXT NOT NULL DEFAULT 'sha256'")
            if "item_count" not in export_columns:
                connection.execute(
                    "ALTER TABLE exports ADD COLUMN item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0)"
                )
            if "filename" not in export_columns:
                connection.execute("ALTER TABLE exports ADD COLUMN filename TEXT NOT NULL DEFAULT 'fleet-miner-export'")
            if "batch_revision" not in export_columns:
                connection.execute(
                    "ALTER TABLE exports ADD COLUMN batch_revision INTEGER NOT NULL DEFAULT 0 CHECK (batch_revision >= 0)"
                )
            connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS batches_one_per_run ON batches(run_id)")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_lock_idempotency (
                    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_id TEXT NOT NULL CHECK (length(actor_id) > 0),
                    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
                    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
                    batch_id TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (actor_id, idempotency_key),
                    FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON UPDATE CASCADE ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS export_idempotency (
                    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_id TEXT NOT NULL CHECK (length(actor_id) > 0),
                    idempotency_key TEXT NOT NULL CHECK (length(idempotency_key) > 0),
                    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
                    export_id TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (actor_id, idempotency_key),
                    FOREIGN KEY (export_id) REFERENCES exports(export_id) ON UPDATE CASCADE ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, NULL)",
                ("003", CURRENT_SCHEMA_NAME),
            )

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] == ("003", CURRENT_SCHEMA_NAME, None):
        with transaction(connection):
            connection.executescript(
                """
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
                INSERT INTO schema_migrations (version, name, checksum) VALUES ('004', 'current_schema', NULL);
                """
            )

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    # A startup can be interrupted after writing the migration record but before
    # every new table is visible (notably on local SQLite/WAL volumes).  Treat
    # these migrations as idempotent and self-heal partial upgrades.
    if migrations and migrations[-1] in {
        ("004", CURRENT_SCHEMA_NAME, None),
        ("005", CURRENT_SCHEMA_NAME, None),
    }:
        with transaction(connection):
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS dataset_annotation_sources (
                    dataset_id TEXT PRIMARY KEY,
                    annotation_status TEXT NOT NULL CHECK (annotation_status IN ('UNLABELED','PARTIALLY_LABELED','LABELED')),
                    annotation_format TEXT, annotation_uri TEXT,
                    use_for_calibration INTEGER NOT NULL DEFAULT 0 CHECK (use_for_calibration IN (0,1)),
                    simulation_mode INTEGER NOT NULL DEFAULT 0 CHECK (simulation_mode IN (0,1)),
                    validation_json TEXT CHECK (validation_json IS NULL OR json_valid(validation_json)),
                    descriptor_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS calibration_splits (
                    split_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, split_hash TEXT NOT NULL UNIQUE,
                    seed INTEGER NOT NULL CHECK (seed >= 0),
                    calibration_frame_ids_json TEXT NOT NULL CHECK (json_valid(calibration_frame_ids_json)),
                    mining_frame_ids_json TEXT NOT NULL CHECK (json_valid(mining_frame_ids_json)),
                    simulation_mode INTEGER NOT NULL CHECK (simulation_mode IN (0,1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS calibration_builds (
                    build_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, split_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('idle','validating_source','ready_to_build','building','success','failed','stale')),
                    request_json TEXT NOT NULL CHECK (json_valid(request_json)), artifact_id TEXT, error_message TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE,
                    FOREIGN KEY (split_id) REFERENCES calibration_splits(split_id) ON DELETE CASCADE
                );
                INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('005', 'current_schema', NULL);
                """
            )

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("005", CURRENT_SCHEMA_NAME, None),
        ("006", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_g1_partition_schema(connection)

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("006", CURRENT_SCHEMA_NAME, None),
        ("007", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_g2_model_verification_schema(connection)

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("007", CURRENT_SCHEMA_NAME, None),
        ("008", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_g3_calibration_lifecycle_schema(connection)

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("008", CURRENT_SCHEMA_NAME, None),
        ("009", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_g4_run_lifecycle_schema(connection)

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("009", CURRENT_SCHEMA_NAME, None),
        ("010", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_review_selection_evidence_schema(connection)

    migrations = [
        (row["version"], row["name"], row["checksum"])
        for row in connection.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version")
    ]
    if migrations and migrations[-1] in {
        ("010", CURRENT_SCHEMA_NAME, None),
        ("011", CURRENT_SCHEMA_NAME, None),
    }:
        _ensure_stage_progress_detail_schema(connection)

    foreign_keys_enabled = connection.execute("PRAGMA foreign_keys").fetchone()[0]
    if foreign_keys_enabled != 1:
        raise _storage_validation_error("SQLite foreign key enforcement is not enabled")

    frame_columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(frames)")}
    native_id = frame_columns.get("native_id")
    if native_id is None or int(native_id["notnull"]) != 1:
        raise _storage_validation_error(
            f"Unsupported Fleet Miner database schema. Expected version {CURRENT_SCHEMA_VERSION}; recreate the database."
        )

    schema_sql = {
        row["name"]: " ".join(str(row["sql"] or "").lower().split())
        for row in connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN ('frames', 'run_frames')"
        )
    }
    frames_sql = schema_sql.get("frames", "")
    run_frames_sql = schema_sql.get("run_frames", "")
    required_frames_fragments = (
        "native_id text not null",
        "json_valid(task_capabilities_json)",
        "json_valid(ground_truth_refs_json)",
        "json_valid(metadata_json)",
        "unique (dataset_id, frame_id)",
        "foreign key (dataset_id) references datasets(dataset_id)",
    )
    if any(fragment not in frames_sql for fragment in required_frames_fragments) or (
        "foreign key (dataset_id, frame_id) references frames(dataset_id, frame_id)" not in run_frames_sql
    ):
        raise _storage_validation_error(
            f"Unsupported Fleet Miner database schema. Expected version {CURRENT_SCHEMA_VERSION}; recreate the database."
        )


def _ensure_g1_partition_schema(connection: sqlite3.Connection) -> None:
    """Apply or self-heal the additive G1 DatasetPartition schema."""

    with transaction(connection):
        connection.executescript(
            """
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
                CHECK ((organization = 'MIXED' AND labeled_source_dataset_id IS NULL)
                    OR (organization = 'SEPARATE' AND labeled_source_dataset_id IS NOT NULL
                        AND labeled_source_dataset_id <> current_dataset_id))
            );
            CREATE TABLE IF NOT EXISTS dataset_partition_members (
                partition_id TEXT NOT NULL, frame_id TEXT NOT NULL CHECK (length(frame_id) > 0),
                dataset_id TEXT NOT NULL CHECK (length(dataset_id) > 0),
                role TEXT NOT NULL CHECK (role IN ('L', 'U')),
                ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
                PRIMARY KEY (partition_id, frame_id), UNIQUE (partition_id, role, ordinal),
                FOREIGN KEY (partition_id) REFERENCES dataset_partitions(partition_id) ON DELETE CASCADE,
                FOREIGN KEY (dataset_id, frame_id) REFERENCES frames(dataset_id, frame_id) ON DELETE RESTRICT
            );
            CREATE TABLE IF NOT EXISTS dataset_partition_annotation_evidence (
                partition_id TEXT NOT NULL, frame_id TEXT NOT NULL,
                outcome TEXT NOT NULL CHECK (outcome IN ('VALID', 'MISSING')),
                provenance_json TEXT NOT NULL CHECK (json_valid(provenance_json)),
                evidence_json TEXT NOT NULL CHECK (json_valid(evidence_json)),
                PRIMARY KEY (partition_id, frame_id),
                FOREIGN KEY (partition_id, frame_id)
                    REFERENCES dataset_partition_members(partition_id, frame_id) ON DELETE CASCADE
            );
            CREATE TRIGGER IF NOT EXISTS dataset_partition_member_owner_insert
            BEFORE INSERT ON dataset_partition_members BEGIN
                SELECT CASE WHEN NEW.role = 'U' AND NEW.dataset_id <>
                    (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id)
                    THEN RAISE(ABORT, 'partition U membership must belong to current dataset') END;
                SELECT CASE WHEN NEW.role = 'L' AND NEW.dataset_id <> COALESCE(
                    (SELECT labeled_source_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id),
                    (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id))
                    THEN RAISE(ABORT, 'partition L membership must belong to label source') END;
            END;
            CREATE TRIGGER IF NOT EXISTS dataset_partition_member_owner_update
            BEFORE UPDATE OF partition_id, dataset_id, role ON dataset_partition_members BEGIN
                SELECT CASE WHEN NEW.role = 'U' AND NEW.dataset_id <>
                    (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id)
                    THEN RAISE(ABORT, 'partition U membership must belong to current dataset') END;
                SELECT CASE WHEN NEW.role = 'L' AND NEW.dataset_id <> COALESCE(
                    (SELECT labeled_source_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id),
                    (SELECT current_dataset_id FROM dataset_partitions WHERE partition_id = NEW.partition_id))
                    THEN RAISE(ABORT, 'partition L membership must belong to label source') END;
            END;
            """
        )
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
        if "partition_id" not in columns:
            connection.execute(
                "ALTER TABLE runs ADD COLUMN partition_id TEXT REFERENCES dataset_partitions(partition_id)"
            )
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('006', 'current_schema', NULL)"
        )


def _ensure_g2_model_verification_schema(connection: sqlite3.Connection) -> None:
    """Apply or self-heal the additive G2 run verification snapshot columns."""

    columns = {
        "architecture": "TEXT",
        "variant": "TEXT",
        "checkpoint_kind": "TEXT",
        "verification_version": "TEXT",
        "verification_fingerprint": "TEXT",
        "declared_capabilities_json": "TEXT",
        "verified_capabilities_json": "TEXT",
        "uncertainty_method": "TEXT",
        "calibration_required": "INTEGER",
    }
    with transaction(connection):
        existing = {row["name"] for row in connection.execute("PRAGMA table_info(run_perception_configs)")}
        for name, definition in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE run_perception_configs ADD COLUMN {name} {definition}")
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('007', 'current_schema', NULL)"
        )


def _ensure_g3_calibration_lifecycle_schema(connection: sqlite3.Connection) -> None:
    """Apply or self-heal the nullable G3 lifecycle linkage columns."""

    columns = {
        "calibration_status": "TEXT CHECK (calibration_status IS NULL OR calibration_status IN ('not_required', 'ready', 'pending_build', 'blocked', 'failed'))",
        "calibration_identity_json": "TEXT CHECK (calibration_identity_json IS NULL OR json_valid(calibration_identity_json))",
        "calibration_artifact_id": "TEXT",
    }
    with transaction(connection):
        existing = {row["name"] for row in connection.execute("PRAGMA table_info(run_perception_configs)")}
        for name, definition in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE run_perception_configs ADD COLUMN {name} {definition}")
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('008', 'current_schema', NULL)"
        )


def _ensure_t026_checkpoint_schema(connection: sqlite3.Connection) -> None:
    """Add the durable run checkpoint table to supported SQLite databases."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS run_checkpoints (
            run_id TEXT PRIMARY KEY CHECK (length(run_id) > 0),
            command_payload BLOB NOT NULL,
            state TEXT NOT NULL CHECK (length(state) > 0),
            completed_stages_json TEXT NOT NULL CHECK (json_valid(completed_stages_json)),
            current_stage TEXT,
            restart_from TEXT,
            stage_data_payload BLOB NOT NULL,
            total_frames INTEGER NOT NULL CHECK (total_frames >= 0),
            processed_frames INTEGER NOT NULL CHECK (processed_frames >= 0),
            failed_frames INTEGER NOT NULL CHECK (failed_frames >= 0),
            failure_stage TEXT,
            failure_message TEXT,
            failure_retryable INTEGER,
            failure_code TEXT,
            revision INTEGER NOT NULL CHECK (revision >= 0),
            updated_at TEXT NOT NULL CHECK (length(updated_at) > 0)
        )
        """
    )


def _ensure_g4_run_lifecycle_schema(connection: sqlite3.Connection) -> None:
    """Apply or self-heal G4 checkpoint failure and stage-progress storage."""

    with transaction(connection):
        _ensure_t026_checkpoint_schema(connection)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(run_checkpoints)")}
        if "failure_code" not in columns:
            connection.execute("ALTER TABLE run_checkpoints ADD COLUMN failure_code TEXT")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS run_stage_progress (
                run_id TEXT NOT NULL REFERENCES run_checkpoints(run_id) ON DELETE CASCADE,
                stage TEXT NOT NULL CHECK (stage IN (
                    'INGESTION', 'QUALITY', 'PERCEPTION', 'EMBEDDING',
                    'SCORING', 'SELECTION', 'PERSISTENCE'
                )),
                status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'completed', 'failed')),
                completed_units INTEGER NOT NULL CHECK (completed_units >= 0),
                total_units INTEGER CHECK (total_units IS NULL OR total_units >= completed_units),
                unit_type TEXT,
                current_frame_id TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, stage)
            )
            """
        )
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('009', 'current_schema', NULL)"
        )


def _ensure_review_selection_evidence_schema(connection: sqlite3.Connection) -> None:
    """Add nullable, read-only explanation evidence for newly selected frames."""

    columns = {
        "preselection_rank": "INTEGER CHECK (preselection_rank IS NULL OR preselection_rank >= 1)",
        "preselection_pool_size": "INTEGER CHECK (preselection_pool_size IS NULL OR preselection_pool_size >= 1)",
        "diversity_score": "REAL CHECK (diversity_score IS NULL OR (diversity_score >= 0 AND diversity_score <= 1))",
        "rare_case_score": "REAL CHECK (rare_case_score IS NULL OR (rare_case_score >= 0 AND rare_case_score <= 1))",
        "rare_case_used": "INTEGER NOT NULL DEFAULT 0 CHECK (rare_case_used IN (0, 1))",
        "selection_route": "TEXT",
    }
    with transaction(connection):
        existing = {row["name"] for row in connection.execute("PRAGMA table_info(selection_results)")}
        for name, definition in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE selection_results ADD COLUMN {name} {definition}")
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('010', 'current_schema', NULL)"
        )


def _ensure_stage_progress_detail_schema(connection: sqlite3.Connection) -> None:
    """Add nullable active-substage detail without changing stage progress semantics."""

    with transaction(connection):
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(run_stage_progress)")}
        if "detail_json" not in columns:
            connection.execute(
                "ALTER TABLE run_stage_progress "
                "ADD COLUMN detail_json TEXT CHECK (detail_json IS NULL OR json_valid(detail_json))"
            )
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, checksum) VALUES ('011', 'current_schema', NULL)"
        )


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Commit on success and rollback on exception."""
    with _TRANSACTION_LOCK:
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except Exception:
            connection.rollback()
            raise
        else:
            connection.commit()


def close_database(connection: sqlite3.Connection) -> None:
    """Close a SQLite connection."""
    connection.close()
