import sqlite3
from pathlib import Path

import pytest

SCHEMA_PATH = Path("src/fleet_miner/storage/schema.sql")
MVP_TABLES = {
    "datasets",
    "frames",
    "dataset_annotation_sources",
    "calibration_splits",
    "calibration_builds",
    "dataset_partitions",
    "dataset_partition_members",
    "dataset_partition_annotation_evidence",
    "run_configs",
    "runs",
    "run_perception_configs",
    "run_stage_progress",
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
    "schema_migrations",
}


@pytest.fixture
def connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        yield conn
    finally:
        conn.close()


def _seed_run_frame(conn: sqlite3.Connection, *, suffix: str = "1") -> int:
    conn.execute(
        "INSERT OR IGNORE INTO datasets (dataset_id, name, source_uri) VALUES (?, ?, ?)",
        ("dataset-1", "Dataset 1", "file:///dataset"),
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO run_configs (config_id, config_version, config_hash, config_json)
        VALUES (?, ?, ?, ?)
        """,
        ("config-1", "v1", "hash-1", "{}"),
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO runs (
            run_id, dataset_id, config_id, model_name, model_version, encoder_name, encoder_version
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("run-1", "dataset-1", "config-1", "detector", "1", "encoder", "1"),
    )
    frame_id = f"frame-{suffix}"
    conn.execute(
        """
        INSERT OR IGNORE INTO frames (frame_id, dataset_id, native_id, image_uri, scene_id, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (frame_id, "dataset-1", f"native-{frame_id}", f"file:///{frame_id}.jpg", "scene-1", float(suffix)),
    )
    cursor = conn.execute(
        """
        INSERT INTO run_frames (run_id, dataset_id, frame_id, schema_version, processing_status, processed_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("run-1", "dataset-1", frame_id, "0.3", "COMPLETED", "2026-08-05T00:00:00Z"),
    )
    return int(cursor.lastrowid)


def test_schema_runs_and_contains_exact_mvp_tables(connection: sqlite3.Connection):
    connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert tables == MVP_TABLES


def test_latest_review_decisions_view_exists(connection: sqlite3.Connection):
    row = connection.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'view' AND name = 'latest_review_decisions'"
    ).fetchone()
    assert row is not None


def test_foreign_keys_are_enabled(connection: sqlite3.Connection):
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_foreign_key_to_missing_record_is_blocked(connection: sqlite3.Connection):
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO frames (frame_id, dataset_id, native_id, image_uri) VALUES (?, ?, ?, ?)",
            ("frame-missing-dataset", "missing", "missing-native", "file:///frame.jpg"),
        )


def test_frame_native_id_is_required_and_frame_json_columns_validate(connection: sqlite3.Connection):
    connection.execute(
        "INSERT INTO datasets (dataset_id, name, source_uri) VALUES (?, ?, ?)",
        ("dataset-constraints", "Dataset", "file:///dataset"),
    )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO frames (dataset_id, frame_id, image_uri) VALUES (?, ?, ?)",
            ("dataset-constraints", "missing-native", "file:///frame.jpg"),
        )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO frames (dataset_id, frame_id, native_id, image_uri, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("dataset-constraints", "invalid-json", "native", "file:///frame.jpg", "not-json"),
        )


def test_frame_identity_is_unique_per_dataset_and_run_frame_uses_it(connection: sqlite3.Connection):
    _seed_run_frame(connection)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO run_frames (run_id, dataset_id, frame_id, schema_version, processing_status, processed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("run-1", "dataset-1", "frame-1", "0.3", "COMPLETED", "2026-08-05T00:00:01Z"),
        )

    connection.execute(
        "INSERT INTO datasets (dataset_id, name, source_uri) VALUES (?, ?, ?)",
        ("dataset-2", "Dataset 2", "file:///dataset-2"),
    )
    connection.execute(
        "INSERT INTO frames (dataset_id, frame_id, native_id, image_uri) VALUES (?, ?, ?, ?)",
        ("dataset-2", "frame-1", "native-frame-1", "file:///dataset-2/frame-1.jpg"),
    )


def test_run_config_hash_is_unique(connection: sqlite3.Connection):
    connection.execute(
        "INSERT INTO run_configs (config_id, config_version, config_hash, config_json) VALUES (?, ?, ?, ?)",
        ("config-a", "v1", "same-hash", "{}"),
    )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO run_configs (config_id, config_version, config_hash, config_json) VALUES (?, ?, ?, ?)",
            ("config-b", "v1", "same-hash", "{}"),
        )


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_prediction_confidence_range_is_checked(connection: sqlite3.Connection, confidence: float):
    run_frame_id = _seed_run_frame(connection)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO predictions (
                run_frame_id, class_id, class_name, confidence, x_min, y_min, x_max, y_max, bbox_format, bbox_unit
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_frame_id, 1, "vehicle", confidence, 0, 0, 10, 10, "XYXY", "PIXEL"),
        )


@pytest.mark.parametrize(
    ("x_min", "y_min", "x_max", "y_max"),
    [(10, 0, 5, 10), (0, 10, 10, 5)],
)
def test_prediction_bbox_order_is_checked(
    connection: sqlite3.Connection,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
):
    run_frame_id = _seed_run_frame(connection)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO predictions (
                run_frame_id, class_id, class_name, confidence, x_min, y_min, x_max, y_max, bbox_format, bbox_unit
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_frame_id, 1, "vehicle", 0.5, x_min, y_min, x_max, y_max, "XYXY", "PIXEL"),
        )


def test_json_text_must_be_valid(connection: sqlite3.Connection):
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO datasets (dataset_id, name, source_uri, metadata_json) VALUES (?, ?, ?, ?)",
            ("dataset-json", "Dataset", "file:///dataset", "{bad json"),
        )


def test_delete_run_cascades_to_ai_output(connection: sqlite3.Connection):
    run_frame_id = _seed_run_frame(connection)
    connection.execute(
        "INSERT INTO quality_results (run_frame_id, quality_status) VALUES (?, ?)",
        (run_frame_id, "PASSED"),
    )
    connection.execute(
        """
        INSERT INTO predictions (
            run_frame_id, class_id, class_name, confidence, x_min, y_min, x_max, y_max, bbox_format, bbox_unit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_frame_id, 1, "vehicle", 0.5, 0, 0, 10, 10, "XYXY", "PIXEL"),
    )
    connection.execute(
        """
        INSERT INTO embeddings (
            run_frame_id, embedding_uri, dimension, dtype, normalized, encoder_name, encoder_version
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (run_frame_id, "file:///embedding.npy", 128, "float32", 1, "encoder", "1"),
    )
    connection.execute("DELETE FROM runs WHERE run_id = ?", ("run-1",))

    assert connection.execute("SELECT COUNT(*) FROM run_frames").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM quality_results").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0


def test_delete_frame_used_by_run_is_restricted(connection: sqlite3.Connection):
    _seed_run_frame(connection)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("DELETE FROM frames WHERE dataset_id = ? AND frame_id = ?", ("dataset-1", "frame-1"))


def test_delete_representative_run_frame_sets_null(connection: sqlite3.Connection):
    selected_run_frame_id = _seed_run_frame(connection, suffix="1")
    representative_run_frame_id = _seed_run_frame(connection, suffix="2")
    connection.execute(
        """
        INSERT INTO selection_results (
            run_frame_id, selection_status, selected, representative_run_frame_id
        )
        VALUES (?, ?, ?, ?)
        """,
        (selected_run_frame_id, "DUPLICATE", 0, representative_run_frame_id),
    )
    connection.execute("DELETE FROM run_frames WHERE run_frame_id = ?", (representative_run_frame_id,))

    row = connection.execute(
        "SELECT representative_run_frame_id FROM selection_results WHERE run_frame_id = ?",
        (selected_run_frame_id,),
    ).fetchone()
    assert row[0] is None


def test_frame_temporal_references_do_not_require_prior_frame(connection: sqlite3.Connection):
    connection.execute(
        "INSERT INTO datasets (dataset_id, name, source_uri) VALUES (?, ?, ?)",
        ("dataset-self", "Dataset", "file:///dataset"),
    )
    connection.execute(
        """
        INSERT INTO frames (frame_id, dataset_id, native_id, image_uri, prev_frame_id)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("frame-next", "dataset-self", "native-frame-next", "file:///next.jpg", "frame-prev"),
    )
    row = connection.execute(
        "SELECT prev_frame_id FROM frames WHERE dataset_id = ? AND frame_id = ?",
        ("dataset-self", "frame-next"),
    ).fetchone()
    assert row[0] == "frame-prev"


def test_prediction_partial_unique_index(connection: sqlite3.Connection):
    run_frame_id = _seed_run_frame(connection, suffix="1")
    other_run_frame_id = _seed_run_frame(connection, suffix="2")
    params = (run_frame_id, "pred-1", 1, "vehicle", 0.5, 0, 0, 10, 10, "XYXY", "PIXEL")
    connection.execute(
        """
        INSERT INTO predictions (
            run_frame_id, prediction_id, class_id, class_name, confidence,
            x_min, y_min, x_max, y_max, bbox_format, bbox_unit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        params,
    )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            """
            INSERT INTO predictions (
                run_frame_id, prediction_id, class_id, class_name, confidence,
                x_min, y_min, x_max, y_max, bbox_format, bbox_unit
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
    connection.execute(
        """
        INSERT INTO predictions (
            run_frame_id, prediction_id, class_id, class_name, confidence,
            x_min, y_min, x_max, y_max, bbox_format, bbox_unit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_frame_id, None, 1, "vehicle", 0.5, 0, 0, 10, 10, "XYXY", "PIXEL"),
    )
    connection.execute(
        """
        INSERT INTO predictions (
            run_frame_id, prediction_id, class_id, class_name, confidence,
            x_min, y_min, x_max, y_max, bbox_format, bbox_unit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_frame_id, None, 2, "person", 0.6, 1, 1, 11, 11, "XYXY", "PIXEL"),
    )
    connection.execute(
        """
        INSERT INTO predictions (
            run_frame_id, prediction_id, class_id, class_name, confidence,
            x_min, y_min, x_max, y_max, bbox_format, bbox_unit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (other_run_frame_id, "pred-1", 1, "vehicle", 0.5, 0, 0, 10, 10, "XYXY", "PIXEL"),
    )
