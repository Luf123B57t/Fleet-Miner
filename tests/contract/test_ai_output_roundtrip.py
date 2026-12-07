import copy
import json
from pathlib import Path

import pytest
from jsonschema import validate

from fleet_miner.domain.models import AIOutputModel, CanonicalAIOutput
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import AIOutputRepository, DatasetRepository, RunRepository

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATHS = (
    ROOT / "tests/fixtures/ai_output_valid.json",
    ROOT / "tests/fixtures/ai_output_segmentation_valid.json",
    ROOT / "tests/fixtures/ai_output_depth_valid.json",
)
SCHEMA_PATH = ROOT / "src/fleet_miner/domain/ai_output.schema.json"


def _database_round_trip(tmp_path: Path, record: dict) -> dict:
    """Persist a canonical record, reopen SQLite, and return the stored payload."""

    db_path = tmp_path / "ai-output-roundtrip.db"
    initialize_database(db_path)

    connection = connect_database(db_path)
    try:
        provenance = record["provenance"]
        frame = record["frame"]
        datasets = DatasetRepository(connection)
        runs = RunRepository(connection)
        datasets.create_dataset(
            dataset_id=frame["dataset_id"],
            name=frame["dataset_id"],
            source_uri=frame["image_uri"],
        )
        config_id = f"config-{provenance['run_id']}"
        runs.create_run_config(
            config_id=config_id,
            config_version=provenance["config_version"],
            config_hash=config_id,
            config={},
        )
        runs.create_run(
            run_id=provenance["run_id"],
            dataset_id=frame["dataset_id"],
            config_id=config_id,
            model_name=provenance["model_name"],
            model_version=provenance["model_version"],
            encoder_name=provenance["encoder_name"],
            encoder_version=provenance["encoder_version"],
        )
        AIOutputRepository(connection).save_ai_output(record)
    finally:
        close_database(connection)

    connection = connect_database(db_path)
    try:
        stored = AIOutputRepository(connection).get_ai_output(
            run_id=record["provenance"]["run_id"],
            dataset_id=record["frame"]["dataset_id"],
            frame_id=record["frame"]["frame_id"],
        )
    finally:
        close_database(connection)

    assert isinstance(stored, dict)
    return stored


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS)
def test_ai_output_roundtrip_preserves_canonical_contract(fixture_path: Path) -> None:
    raw_data = json.loads(fixture_path.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    model = AIOutputModel.model_validate(raw_data)
    dumped = model.model_dump(mode="json")
    serialized = json.dumps(dumped, allow_nan=False, sort_keys=True)
    json_payload = json.loads(serialized)

    validate(instance=json_payload, schema=schema)
    restored = AIOutputModel.model_validate(json_payload)

    assert restored.model_dump(mode="json") == dumped
    assert raw_data["provenance"]["schema_version"] == "2.0.0"
    assert json_payload["provenance"]["schema_version"] == raw_data["provenance"]["schema_version"]
    assert json_payload["provenance"]["run_id"] == raw_data["provenance"]["run_id"]
    assert json_payload["frame"]["dataset_id"] == raw_data["frame"]["dataset_id"]
    assert json_payload["frame"]["frame_id"] == raw_data["frame"]["frame_id"]
    assert json_payload["frame"]["native_id"] == raw_data["frame"]["native_id"]
    assert json_payload["frame"]["scene"] == raw_data["frame"].get("scene")
    assert json_payload["perception_output"]["task_type"] == raw_data["perception_output"]["task_type"]
    assert json_payload["processing"]["status"] == raw_data["processing"]["status"]


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS)
def test_ai_output_database_roundtrip_survives_reopen(tmp_path: Path, fixture_path: Path) -> None:
    source = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload = CanonicalAIOutput.model_validate(source).model_dump(mode="json")

    restored = CanonicalAIOutput.model_validate(
        _database_round_trip(tmp_path, payload)
    ).model_dump(mode="json")

    validate(instance=restored, schema=json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    assert restored == payload


def test_ai_output_database_roundtrip_preserves_reason_codes(tmp_path: Path) -> None:
    source = json.loads(FIXTURE_PATHS[0].read_text(encoding="utf-8"))
    source = copy.deepcopy(source)
    source["selection"]["reason_codes"].append("RARE_CLASS")
    payload = CanonicalAIOutput.model_validate(source).model_dump(mode="json")

    restored = CanonicalAIOutput.model_validate(
        _database_round_trip(tmp_path, payload)
    ).model_dump(mode="json")

    assert restored["selection"]["reason_codes"] == ["HIGH_UNCERTAINTY", "RARE_CLASS"]
