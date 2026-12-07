"""Integration coverage for run and configuration persistence."""

import json
import sqlite3
from pathlib import Path

import pytest

from fleet_miner.data.models import FrameRecord, IndexResult
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetRepository, RunRepository, StorageConflictError


def _create_dataset(connection: sqlite3.Connection, dataset_id: str = "dataset-run") -> None:
    frame = FrameRecord(
        dataset_id=dataset_id,
        frame_id="frame-run",
        native_id="native-frame-run",
        image_uri=f"file:///{dataset_id}/frame-run.jpg",
    )
    result = IndexResult(
        dataset_id=dataset_id,
        frames=(frame,),
        issues=(),
        total_seen=1,
        valid_count=1,
        skipped_count=0,
        compatibility="CORE",
    )
    DatasetRepository(connection).persist_index_result(
        result,
        name="Run Dataset",
        source_uri=f"file:///{dataset_id}",
        dataset_type="custom",
        schema_version="1.0",
        metadata={"profile_id": "run-test", "compatibility": "CORE"},
    )


def test_run_config_status_and_links_survive_restart(tmp_path: Path) -> None:
    database_path = tmp_path / "run-roundtrip.sqlite"
    config = {"thresholds": {"quality": 0.7}, "seed": 42, "budget": 10}
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _create_dataset(connection)
        repository = RunRepository(connection)
        repository.create_run_config("config-1", "v1", "config-hash-1", config)
        repository.create_run(
            "run-1",
            "dataset-run",
            "config-1",
            model_name="detector",
            model_version="1.0",
            encoder_name="encoder",
            encoder_version="1.0",
        )
        repository.update_run_status("run-1", "running", started_at="2026-08-10T00:00:00Z")
        repository.update_run_status("run-1", "completed", completed_at="2026-08-10T00:01:00Z")
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM run_frames").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM quality_results").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM frame_scores").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM selection_results").fetchone()[0] == 0
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        repository = RunRepository(connection)
        config_row = repository.get_run_config("config-1")
        run = repository.get_run("run-1")
        runs = repository.list_runs(dataset_id="dataset-run")

        assert config_row is not None
        assert json.loads(config_row["config_json"]) == config
        assert run is not None
        assert run["dataset_id"] == "dataset-run"
        assert run["config_id"] == "config-1"
        assert run["status"] == "completed"
        assert run["started_at"] == "2026-08-10T00:00:00Z"
        assert run["completed_at"] == "2026-08-10T00:01:00Z"
        assert [item["run_id"] for item in runs] == ["run-1"]
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        close_database(connection)


def test_run_foreign_keys_duplicate_identity_and_status_are_storage_only(tmp_path: Path) -> None:
    database_path = tmp_path / "run-constraints.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        repository = RunRepository(connection)
        with pytest.raises(sqlite3.IntegrityError):
            repository.create_run(
                "missing-dataset-run",
                "missing-dataset",
                "missing-config",
                model_name="detector",
                model_version="1",
                encoder_name="encoder",
                encoder_version="1",
            )

        _create_dataset(connection)
        with pytest.raises(sqlite3.IntegrityError):
            repository.create_run(
                "missing-config-run",
                "dataset-run",
                "missing-config",
                model_name="detector",
                model_version="1",
                encoder_name="encoder",
                encoder_version="1",
            )

        repository.create_run_config("config-1", "v1", "config-hash-1", {})
        repository.create_run(
            "run-1",
            "dataset-run",
            "config-1",
            model_name="detector",
            model_version="1",
            encoder_name="encoder",
            encoder_version="1",
        )
        with pytest.raises(sqlite3.IntegrityError):
            repository.create_run(
                "run-1",
                "dataset-run",
                "config-1",
                model_name="detector",
                model_version="1",
                encoder_name="encoder",
                encoder_version="1",
            )

        repository.update_run_status("run-1", "reviewing")
        assert repository.get_run("run-1")["status"] == "reviewing"
    finally:
        close_database(connection)


def test_run_perception_verification_snapshot_survives_restart_and_conflicts(tmp_path: Path) -> None:
    database_path = tmp_path / "run-verification.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _create_dataset(connection)
        repository = RunRepository(connection)
        repository.create_run_config("config-verify", "v1", "hash-verify", {})
        repository.create_run(
            "run-verify", "dataset-run", "config-verify",
            model_name="detr-resnet-50", model_version="detr", encoder_name="encoder", encoder_version="v1",
        )
        kwargs = dict(
            perception_task="detection", model_id="detr-resnet-50", model_family="DETR", model_version="detr",
            checkpoint_ref="C:/models/detr", config_hash=None, config_version="fleet-miner-run/1.0",
            architecture="DETR", variant="ResNet-50", checkpoint_kind="transformers_directory",
            verification_version="model-verify/1", verification_fingerprint="fingerprint",
            declared_capabilities={"suppression_mode": "NMS_FREE"},
            verified_capabilities={"suppression_mode": "nms_free", "tta_compatible": True},
            uncertainty_method="tta_detection_disagreement", calibration_required=False,
            calibration_status="ready", calibration_identity={"identity": "g3"},
            calibration_artifact_id="artifact-g3",
        )
        repository.ensure_perception_config("run-verify", **kwargs)
        repository.ensure_perception_config("run-verify", **kwargs)
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        repository = RunRepository(connection)
        row = repository.get_perception_config("run-verify")
        assert row is not None
        assert row["verification_fingerprint"] == "fingerprint"
        assert json.loads(row["verified_capabilities_json"])["tta_compatible"] is True
        assert row["calibration_status"] == "ready"
        assert json.loads(row["calibration_identity_json"]) == {"identity": "g3"}
        assert row["calibration_artifact_id"] == "artifact-g3"
        with pytest.raises(StorageConflictError, match="run_perception_configs.run_id"):
            repository.ensure_perception_config("run-verify", **{**kwargs, "verification_fingerprint": "other"})
    finally:
        close_database(connection)
