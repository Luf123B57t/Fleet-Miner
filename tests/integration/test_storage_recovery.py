"""Recovery tests against the real SQLite repositories."""

import json
import sqlite3
from pathlib import Path

import pytest

from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import AIOutputRepository, DatasetRepository, ReviewRepository, RunRepository

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_valid.json"


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _create_run(connection: sqlite3.Connection, record: dict) -> None:
    provenance = record["provenance"]
    frame = record["frame"]
    datasets = DatasetRepository(connection)
    runs = RunRepository(connection)
    datasets.create_dataset(frame["dataset_id"], "Recovery dataset", "file:///recovery-dataset")
    runs.create_run_config("recovery-config", provenance["config_version"], "recovery-hash", {})
    runs.create_run(
        provenance["run_id"],
        frame["dataset_id"],
        "recovery-config",
        model_name=provenance["model_name"],
        model_version=provenance["model_version"],
        encoder_name=provenance["encoder_name"],
        encoder_version=provenance["encoder_version"],
    )


def test_storage_recovery_reopens_canonical_output_and_review_history(tmp_path: Path) -> None:
    database_path = tmp_path / "recovery.sqlite"
    record = _fixture()
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _create_run(connection, record)
        run_frame_id = AIOutputRepository(connection).save_ai_output(record)
        ReviewRepository(connection).add_decision(run_frame_id, "reviewer-1", "APPROVE")
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        restored = AIOutputRepository(connection).get_ai_output(
            record["provenance"]["run_id"], record["frame"]["dataset_id"], record["frame"]["frame_id"]
        )
        run_frame_id = RunRepository(connection).get_run_frame_id(
            record["provenance"]["run_id"], record["frame"]["dataset_id"], record["frame"]["frame_id"]
        )
        latest = ReviewRepository(connection).get_latest_decision(run_frame_id)

        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert restored == record
        assert latest is not None
        assert latest["decision"] == "APPROVE"
        assert latest["version"] == 1
    finally:
        close_database(connection)


def test_retry_attempt_does_not_duplicate_persisted_frame_or_children(tmp_path: Path) -> None:
    database_path = tmp_path / "retry.sqlite"
    record = _fixture()
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _create_run(connection, record)
        repository = AIOutputRepository(connection)
        run_frame_id = repository.save_ai_output(record)

        assert repository.save_ai_output(record) == run_frame_id

        assert connection.execute("SELECT COUNT(*) FROM run_frames").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == len(record["predictions"])
        assert connection.execute("SELECT COUNT(*) FROM frame_scores").fetchone()[0] == 1
    finally:
        close_database(connection)
