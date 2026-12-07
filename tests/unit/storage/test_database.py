import json
import sqlite3
from copy import deepcopy
from pathlib import Path

import pytest

from fleet_miner.domain.models import CanonicalAIOutput, FrameRecord
from fleet_miner.storage.database import (
    CURRENT_SCHEMA_NAME,
    CURRENT_SCHEMA_VERSION,
    close_database,
    connect_database,
    initialize_database,
    transaction,
)
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    DatasetRepository,
    ExportRepository,
    ReviewRepository,
    RunRepository,
    StorageValidationError,
)

FIXTURE_PATH = Path("tests/fixtures/ai_output_valid.json")
V2_FIXTURE_PATHS = (
    FIXTURE_PATH,
    Path("tests/fixtures/ai_output_segmentation_valid.json"),
    Path("tests/fixtures/ai_output_depth_valid.json"),
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "fleet_miner_test.sqlite"


@pytest.fixture
def connection(db_path: Path):
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        yield conn
    finally:
        close_database(conn)


def _create_run(conn: sqlite3.Connection, run_id: str, *, dataset_id: str = "dataset-1") -> None:
    datasets = DatasetRepository(conn)
    runs = RunRepository(conn)
    if datasets.get_dataset(dataset_id) is None:
        datasets.create_dataset(dataset_id, f"Dataset {dataset_id}", f"file:///{dataset_id}")
    config_id = f"config-{run_id}"
    runs.create_run_config(config_id, "v1", f"hash-{run_id}", {"run_id": run_id})
    runs.create_run(
        run_id,
        dataset_id,
        config_id,
        model_name="detector",
        model_version="1",
        encoder_name="encoder",
        encoder_version="1",
    )


def _create_run_frame(conn: sqlite3.Connection, run_id: str, frame_id: str) -> int:
    datasets = DatasetRepository(conn)
    runs = RunRepository(conn)
    datasets.upsert_frame(
        FrameRecord(
            dataset_id="dataset-1",
            frame_id=frame_id,
            native_id=f"native-{frame_id}",
            image_uri=f"file:///{frame_id}.jpg",
            scene="scene-1",
            timestamp=1,
        )
    )
    return runs.create_run_frame(
        run_id,
        "dataset-1",
        frame_id,
        schema_version="0.3",
        processing_status="COMPLETED",
        processed_at="2026-08-05T00:00:00Z",
    )


def test_connection_uses_sqlite_row_and_foreign_keys(db_path: Path):
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        row = conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table' LIMIT 1").fetchone()
        assert isinstance(row, sqlite3.Row)
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        close_database(conn)


def test_connection_uses_delete_journal_mode_for_file_databases(db_path: Path):
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        close_database(conn)


def test_initialize_is_idempotent_and_preserves_data(db_path: Path):
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        DatasetRepository(conn).create_dataset("dataset-1", "Dataset 1", "file:///dataset")
    finally:
        close_database(conn)

    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        row = DatasetRepository(conn).get_dataset("dataset-1")
        assert row is not None
        assert row["name"] == "Dataset 1"
    finally:
        close_database(conn)


def test_initialize_records_the_single_current_schema_version(db_path: Path) -> None:
    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        rows = list(connection.execute("SELECT version, name, checksum FROM schema_migrations"))
        assert [tuple(row) for row in rows] == [(CURRENT_SCHEMA_VERSION, CURRENT_SCHEMA_NAME, None)]
    finally:
        close_database(connection)

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 1
    finally:
        close_database(connection)


def test_existing_empty_sqlite_file_initializes_as_fresh(tmp_path: Path) -> None:
    database_path = tmp_path / "empty.sqlite"
    sqlite3.connect(database_path).close()

    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        assert connection.execute("SELECT version FROM schema_migrations").fetchone()[0] == CURRENT_SCHEMA_VERSION
    finally:
        close_database(connection)


def test_g2_g4_columns_migrate_from_006_without_backfilling_rows(db_path: Path) -> None:
    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        connection.execute(
            "INSERT INTO datasets (dataset_id, name, source_uri) VALUES ('g2-dataset', 'G2', 'file:///g2')"
        )
        connection.execute(
            "INSERT INTO run_configs (config_id, config_version, config_hash, config_json) VALUES ('g2-config', 'v1', 'h', '{}')"
        )
        connection.execute(
            "INSERT INTO runs (run_id, dataset_id, config_id, model_name, model_version, encoder_name, encoder_version) VALUES ('g2-run', 'g2-dataset', 'g2-config', 'model', 'v1', 'encoder', 'v1')"
        )
        connection.execute("DELETE FROM schema_migrations")
        connection.executemany(
            "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, 'current_schema', NULL)",
            [(f"{version:03d}",) for version in range(1, 7)],
        )
    finally:
        close_database(connection)

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(run_perception_configs)")}
        assert {
            "verification_version", "verified_capabilities_json", "uncertainty_method",
            "calibration_status", "calibration_identity_json", "calibration_artifact_id",
        } <= columns
        assert connection.execute("SELECT COUNT(*) FROM run_perception_configs").fetchone()[0] == 0
        assert connection.execute("SELECT version FROM schema_migrations WHERE version = '007'").fetchone() is not None
        assert connection.execute("SELECT version FROM schema_migrations WHERE version = '008'").fetchone() is not None
        assert connection.execute("SELECT version FROM schema_migrations WHERE version = '009'").fetchone() is not None
        assert connection.execute("SELECT version FROM schema_migrations WHERE version = '010'").fetchone() is not None
        assert connection.execute("SELECT version FROM schema_migrations WHERE version = '011'").fetchone() is not None
        selection_columns = {row["name"] for row in connection.execute("PRAGMA table_info(selection_results)")}
        assert {"preselection_rank", "preselection_pool_size", "diversity_score", "rare_case_score", "rare_case_used", "selection_route"} <= selection_columns
        checkpoint_columns = {row["name"] for row in connection.execute("PRAGMA table_info(run_checkpoints)")}
        assert "failure_code" in checkpoint_columns
        assert connection.execute("SELECT COUNT(*) FROM run_stage_progress").fetchone()[0] == 0
        assert "detail_json" in {row["name"] for row in connection.execute("PRAGMA table_info(run_stage_progress)")}
    finally:
        close_database(connection)


def test_stage_progress_detail_migrates_from_010_without_data_loss(db_path: Path) -> None:
    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        connection.execute("INSERT INTO datasets (dataset_id, name, source_uri) VALUES ('migration-dataset', 'Migration', 'file:///migration')")
        connection.execute("DELETE FROM schema_migrations")
        connection.execute("INSERT INTO schema_migrations (version, name, checksum) VALUES ('010', 'current_schema', NULL)")
        connection.execute("ALTER TABLE run_stage_progress DROP COLUMN detail_json")
    finally:
        close_database(connection)

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        assert connection.execute("SELECT name FROM datasets WHERE dataset_id = 'migration-dataset'").fetchone()[0] == "Migration"
        assert "detail_json" in {row["name"] for row in connection.execute("PRAGMA table_info(run_stage_progress)")}
        assert [row[0] for row in connection.execute("SELECT version FROM schema_migrations ORDER BY version")] == ["010", "011"]
    finally:
        close_database(connection)

def test_review_idempotency_schema_migrates_from_001_without_data_loss(db_path: Path) -> None:
    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        connection.execute("DROP TABLE review_decision_idempotency")
        connection.execute("DELETE FROM schema_migrations")
        connection.execute(
            "INSERT INTO schema_migrations (version, name, checksum) VALUES ('001', 'current_schema', NULL)"
        )
    finally:
        close_database(connection)

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'review_decision_idempotency'"
        ).fetchone() is not None
        assert [row[0] for row in connection.execute("SELECT version FROM schema_migrations ORDER BY version")] == [
            "001",
            "002",
                "003",
                "004",
                "005",
                "006",
                "007",
                "008",
                "009",
                "010",
                "011",
        ]
    finally:
        close_database(connection)


def test_unsupported_schema_version_is_rejected_without_mutation(db_path: Path) -> None:
    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        connection.execute("UPDATE schema_migrations SET version = '999'")
    finally:
        close_database(connection)

    with pytest.raises(StorageValidationError, match="Expected version 011"):
        initialize_database(db_path)


def test_fresh_initialization_rolls_back_when_schema_script_fails(tmp_path: Path) -> None:
    database_path = tmp_path / "failed-init.sqlite"
    schema_path = tmp_path / "invalid-schema.sql"
    schema_path.write_text("CREATE TABLE broken (id INTEGER);\nTHIS IS INVALID SQL;\n", encoding="utf-8")

    with pytest.raises(sqlite3.OperationalError):
        initialize_database(database_path, schema_path=schema_path)

    connection = sqlite3.connect(database_path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0] == 0
    finally:
        connection.close()


def test_initialize_creates_file_under_tmp_path(db_path: Path, tmp_path: Path):
    initialize_database(db_path)
    assert db_path.exists()
    assert db_path.parent == tmp_path
    assert not (Path.cwd() / db_path.name).exists()


def test_transaction_commits_success(connection: sqlite3.Connection):
    connection.execute("CREATE TABLE tx_test (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    with transaction(connection):
        connection.execute("INSERT INTO tx_test (name) VALUES (?)", ("committed",))
    row = connection.execute("SELECT name FROM tx_test").fetchone()
    assert row["name"] == "committed"


def test_transaction_rolls_back_on_exception(connection: sqlite3.Connection):
    connection.execute("CREATE TABLE tx_test (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    with pytest.raises(RuntimeError):
        with transaction(connection):
            connection.execute("INSERT INTO tx_test (name) VALUES (?)", ("rolled-back",))
            raise RuntimeError("boom")
    assert connection.execute("SELECT COUNT(*) AS count FROM tx_test").fetchone()["count"] == 0


def test_ai_output_fixture_persists_and_round_trips_after_reopen(db_path: Path):
    record = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    provenance = record["provenance"]
    frame = record["frame"]
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        _create_run(conn, provenance["run_id"], dataset_id=frame["dataset_id"])
        AIOutputRepository(conn).save_ai_output(record)
    finally:
        close_database(conn)

    conn = connect_database(db_path)
    try:
        restored = AIOutputRepository(conn).get_ai_output(
            provenance["run_id"], frame["dataset_id"], frame["frame_id"]
        )
    finally:
        close_database(conn)

    assert restored == record
    assert restored["selection"]["reason_codes"] == ["HIGH_UNCERTAINTY"]
    assert restored["embedding"]["embedding_uri"] == "qdrant://fleet_collection/frame_999"


@pytest.mark.parametrize("fixture_path", V2_FIXTURE_PATHS)
def test_v2_generic_perception_tables_are_canonical(connection: sqlite3.Connection, fixture_path: Path) -> None:
    record = json.loads(fixture_path.read_text(encoding="utf-8"))
    provenance = record["provenance"]
    frame = record["frame"]
    _create_run(connection, provenance["run_id"], dataset_id=frame["dataset_id"])

    run_frame_id = AIOutputRepository(connection).save_ai_output(record)
    config = connection.execute("SELECT * FROM run_perception_configs WHERE run_id = ?", (provenance["run_id"],)).fetchone()
    output = connection.execute("SELECT * FROM perception_outputs WHERE run_frame_id = ?", (run_frame_id,)).fetchone()
    uncertainty = connection.execute("SELECT * FROM uncertainty_results WHERE run_frame_id = ?", (run_frame_id,)).fetchone()

    assert config is not None
    assert config["perception_task"] == record["perception_output"]["task_type"]
    assert config["model_id"] == provenance["model_id"]
    assert output is not None
    assert json.loads(output["output_json"]) == CanonicalAIOutput.model_validate(record).model_dump(mode="json")["perception_output"]
    normalized_output = CanonicalAIOutput.model_validate(record).model_dump(mode="json")["perception_output"]
    assert json.loads(output["artifact_refs_json"]) == [
        value for key, value in normalized_output.items() if key.endswith("_ref") and value is not None
    ]
    assert uncertainty is not None
    assert uncertainty["status"] == record["uncertainty_result"]["status"]
    assert json.loads(uncertainty["components_json"]) == record["uncertainty_result"]["components"]


def test_ai_output_rollback_prevents_partial_canonical_record(connection: sqlite3.Connection):
    record = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    provenance = record["provenance"]
    frame = record["frame"]
    _create_run(connection, provenance["run_id"], dataset_id=frame["dataset_id"])
    record["processing"]["retry_count"] = -1

    with pytest.raises(StorageValidationError):
        AIOutputRepository(connection).save_ai_output(record)

    assert AIOutputRepository(connection).get_ai_output(
        provenance["run_id"], frame["dataset_id"], frame["frame_id"]
    ) is None


def test_ai_output_preserves_processing_error_and_retry_state(connection: sqlite3.Connection):
    record = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    record = deepcopy(record)
    record["processing"] = {
        "status": "FAILED",
        "error_code": "DETECTOR_TIMEOUT",
        "error_message": "detector did not respond",
        "failed_stage": "detector",
        "retryable": True,
        "retry_count": 2,
    }
    provenance = record["provenance"]
    frame = record["frame"]
    _create_run(connection, provenance["run_id"], dataset_id=frame["dataset_id"])

    run_frame_id = AIOutputRepository(connection).save_ai_output(record)
    row = connection.execute(
        "SELECT processing_status, error_code, failed_stage, retryable, retry_count FROM run_frames WHERE run_frame_id = ?",
        (run_frame_id,),
    ).fetchone()
    restored = AIOutputRepository(connection).get_ai_output(
        provenance["run_id"], frame["dataset_id"], frame["frame_id"]
    )

    assert tuple(row) == ("FAILED", "DETECTOR_TIMEOUT", "detector", 1, 2)
    assert restored == record


def test_review_history_and_latest_view(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    reviews = ReviewRepository(connection)

    first_id = reviews.add_decision(run_frame_id, "reviewer-1", "APPROVE")
    second_id = reviews.add_decision(run_frame_id, "reviewer-1", "REJECT", reject_reason="bad frame")

    history = reviews.get_history(run_frame_id)
    latest = reviews.get_latest_decision(run_frame_id)
    assert [row["decision_id"] for row in history] == [first_id, second_id]
    assert latest is not None
    assert latest["decision"] == "REJECT"
    assert latest["version"] == 2


def test_reject_without_reason_is_blocked(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    with pytest.raises(StorageValidationError):
        ReviewRepository(connection).add_decision(run_frame_id, "reviewer-1", "REJECT")


def test_batch_rejects_run_frame_from_other_run(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    _create_run(connection, "run-2")
    _create_run_frame(connection, "run-1", "frame-1")
    other_run_frame_id = _create_run_frame(connection, "run-2", "frame-2")
    batches = BatchRepository(connection)
    batches.create_batch("batch-1", "run-1")

    with pytest.raises(StorageValidationError):
        batches.add_item("batch-1", other_run_frame_id)


def test_batch_rejects_duplicate_item(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    batches = BatchRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.add_item("batch-1", run_frame_id)

    with pytest.raises(sqlite3.IntegrityError):
        batches.add_item("batch-1", run_frame_id)


def test_lock_batch(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    batches = BatchRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.lock_batch("batch-1")

    row = connection.execute("SELECT status, locked_at FROM batches WHERE batch_id = ?", ("batch-1",)).fetchone()
    assert row["status"] == "LOCKED"
    assert row["locked_at"] is not None


def test_export_rejects_unlocked_batch(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    batches = BatchRepository(connection)
    exports = ExportRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.add_item("batch-1", run_frame_id)
    exports.create_export("export-1", "batch-1", format="JSONL", schema_version="0.3", file_uri="file:///export.jsonl")

    with pytest.raises(StorageValidationError):
        exports.add_item("export-1", run_frame_id)


def test_export_rejects_frame_without_approve(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    batches = BatchRepository(connection)
    exports = ExportRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.add_item("batch-1", run_frame_id)
    batches.lock_batch("batch-1")
    exports.create_export("export-1", "batch-1", format="JSONL", schema_version="0.3", file_uri="file:///export.jsonl")

    with pytest.raises(StorageValidationError):
        exports.add_item("export-1", run_frame_id)


def test_export_rejects_frame_not_in_batch(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    batch_run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    outside_run_frame_id = _create_run_frame(connection, "run-1", "frame-2")
    batches = BatchRepository(connection)
    reviews = ReviewRepository(connection)
    exports = ExportRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.add_item("batch-1", batch_run_frame_id)
    batches.lock_batch("batch-1")
    reviews.add_decision(outside_run_frame_id, "reviewer-1", "APPROVE")
    exports.create_export("export-1", "batch-1", format="JSONL", schema_version="0.3", file_uri="file:///export.jsonl")

    with pytest.raises(StorageValidationError):
        exports.add_item("export-1", outside_run_frame_id)


def test_export_accepts_approved_locked_batch_item(connection: sqlite3.Connection):
    _create_run(connection, "run-1")
    run_frame_id = _create_run_frame(connection, "run-1", "frame-1")
    batches = BatchRepository(connection)
    reviews = ReviewRepository(connection)
    exports = ExportRepository(connection)
    batches.create_batch("batch-1", "run-1")
    batches.add_item("batch-1", run_frame_id)
    batches.lock_batch("batch-1")
    reviews.add_decision(run_frame_id, "reviewer-1", "APPROVE")
    exports.create_export("export-1", "batch-1", format="JSONL", schema_version="0.3", file_uri="file:///export.jsonl")

    exports.add_item("export-1", run_frame_id, row_number=1)

    items = exports.get_items("export-1")
    approved = exports.get_approved_frames_for_export("batch-1")
    assert len(items) == 1
    assert items[0]["run_frame_id"] == run_frame_id
    assert len(approved) == 1


def test_persistence_after_reopen(db_path: Path):
    initialize_database(db_path)
    conn = connect_database(db_path)
    try:
        DatasetRepository(conn).create_dataset("dataset-1", "Dataset 1", "file:///dataset")
    finally:
        close_database(conn)

    conn = connect_database(db_path)
    try:
        row = DatasetRepository(conn).get_dataset("dataset-1")
        assert row is not None
        assert row["source_uri"] == "file:///dataset"
    finally:
        close_database(conn)
