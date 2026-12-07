"""Export guard and canonical JSONL round-trip tests."""

import copy
import json
from pathlib import Path

import pytest

from fleet_miner.domain.models import CanonicalAIOutput
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    DatasetRepository,
    ExportRepository,
    ReviewRepository,
    RunRepository,
    StorageValidationError,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_valid.json"


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _create_run(connection, record: dict) -> None:
    provenance = record["provenance"]
    frame = record["frame"]
    DatasetRepository(connection).create_dataset(frame["dataset_id"], "Export dataset", "file:///export-dataset")
    runs = RunRepository(connection)
    runs.create_run_config("export-config", provenance["config_version"], "export-hash", {})
    runs.create_run(
        provenance["run_id"],
        frame["dataset_id"],
        "export-config",
        model_name=provenance["model_name"],
        model_version=provenance["model_version"],
        encoder_name=provenance["encoder_name"],
        encoder_version=provenance["encoder_version"],
    )


def test_locked_export_includes_only_latest_approved_canonical_record(tmp_path: Path) -> None:
    database_path = tmp_path / "export.sqlite"
    approved = _fixture()
    rejected = copy.deepcopy(approved)
    rejected["frame"]["frame_id"] = "frame_rejected"
    rejected["selection"] = {"status": "NOT_SELECTED", "selected": False, "reason_codes": []}
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        _create_run(connection, approved)
        outputs = AIOutputRepository(connection)
        approved_id = outputs.save_ai_output(approved)
        rejected_id = outputs.save_ai_output(rejected)
        batches = BatchRepository(connection)
        reviews = ReviewRepository(connection)
        exports = ExportRepository(connection)
        batches.create_batch("batch-1", approved["provenance"]["run_id"])
        batches.add_item("batch-1", approved_id, display_order=1)
        batches.add_item("batch-1", rejected_id, display_order=2)
        reviews.add_decision(approved_id, "reviewer-1", "APPROVE")
        reviews.add_decision(rejected_id, "reviewer-1", "REJECT", reject_reason="BAD_QUALITY")
        batches.lock_batch("batch-1")
        exports.create_export(
            "export-1",
            "batch-1",
            format="JSONL",
            schema_version=approved["provenance"]["schema_version"],
            file_uri=(tmp_path / "batch.jsonl").as_uri(),
        )
        exports.add_item("export-1", approved_id, row_number=1)

        with pytest.raises(StorageValidationError, match="APPROVE"):
            exports.add_item("export-1", rejected_id, row_number=2)

        rows = exports.get_approved_frames_for_export("batch-1")
        exported = json.loads(rows[0]["raw_record_json"])
        assert len(rows) == 1
        assert CanonicalAIOutput.model_validate(exported).model_dump(mode="json") == approved
        assert exported["selection"]["reason_codes"] == approved["selection"]["reason_codes"]
    finally:
        close_database(connection)


def test_canonical_jsonl_round_trip_preserves_handoff_fields(tmp_path: Path) -> None:
    record = _fixture()
    jsonl_path = tmp_path / "canonical.jsonl"
    payload = CanonicalAIOutput.model_validate(record).model_dump(mode="json")
    jsonl_path.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")

    restored = CanonicalAIOutput.model_validate(json.loads(jsonl_path.read_text(encoding="utf-8").strip()))
    dumped = restored.model_dump(mode="json")

    assert dumped == payload
    assert dumped["provenance"]["schema_version"] == record["provenance"]["schema_version"]
    assert dumped["frame"]["dataset_id"] == record["frame"]["dataset_id"]
    assert dumped["predictions"] == record["predictions"]
    assert dumped["selection"]["reason_codes"] == record["selection"]["reason_codes"]
    assert dumped["processing"] == record["processing"]
