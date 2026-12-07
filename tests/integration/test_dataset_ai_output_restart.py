from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.models import SourceFrame
from fleet_miner.data.registry import DatasetAdapterRegistry
from fleet_miner.domain.models import CanonicalAIOutput
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    DatasetRepository,
    RunRepository,
    StorageConflictError,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = {
    "detection": ROOT / "tests/fixtures/ai_output_valid.json",
    "segmentation": ROOT / "tests/fixtures/ai_output_segmentation_valid.json",
    "depth": ROOT / "tests/fixtures/ai_output_depth_valid.json",
}


def write_image(path: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())


def indexed_manifest_result(tmp_path: Path):
    write_image(tmp_path / "images" / "frame.png")
    source = SourceFrame("dataset-v2", "native-frame", "images/frame.png", camera_channel="CAM_FRONT")
    manifest = {
        "schema_version": "2.0.0",
        "dataset_id": "dataset-v2",
        "profile_id": "manifest-v2",
        "source_type": "canonical_manifest",
        "root_uri": str(tmp_path),
        "frames": [
            {
                "dataset_id": "dataset-v2",
                "frame_id": generate_frame_id(source.dataset_id, source.native_id, source.camera_channel),
                "native_id": "native-frame",
                "image_uri": "images/frame.png",
                "scene": "scene-v2",
                "timestamp": 1234567,
                "camera_channel": "CAM_FRONT",
                "task_capabilities": ["depth", "detection", "segmentation"],
                "ground_truth_refs": {
                    "depth": [
                        {"uri": "ground_truth/frame.png", "artifact_type": "depth_ground_truth", "format": "png"}
                    ]
                },
                "metadata": {"weather": "rain"},
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    profile = {
        "source_type": "canonical_manifest",
        "dataset_id": "dataset-v2",
        "profile_id": "manifest-v2",
        "source_options": {"manifest_uri": "manifest.json"},
    }
    return profile, DatasetAdapterRegistry().index(profile, tmp_path)


def create_run(connection, record: dict) -> None:
    provenance = record["provenance"]
    runs = RunRepository(connection)
    runs.create_run_config("config-v2", provenance["config_version"], "hash-v2", {})
    runs.create_run(
        provenance["run_id"],
        "dataset-v2",
        "config-v2",
        model_name=provenance["model_name"],
        model_version=provenance["model_version"],
        encoder_name=provenance["encoder_name"],
        encoder_version=provenance["encoder_version"],
    )


@pytest.mark.parametrize("task", ["detection", "segmentation", "depth"])
def test_indexed_frame_and_v2_task_metadata_survive_restart(tmp_path: Path, task: str) -> None:
    db_path = tmp_path / f"{task}.sqlite"
    profile, index = indexed_manifest_result(tmp_path)
    frame = index.frames[0]
    record = json.loads(FIXTURES[task].read_text(encoding="utf-8"))
    record["provenance"]["run_id"] = f"run-{task}"
    record["frame"] = frame.model_dump(mode="json")
    payload = CanonicalAIOutput.model_validate(record).model_dump(mode="json")

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        DatasetRepository(connection).persist_index_result(
            index,
            name="Manifest v2",
            source_uri=str(tmp_path),
            dataset_type=profile["source_type"],
            schema_version="2.0.0",
            metadata={"profile_id": profile["profile_id"]},
        )
        create_run(connection, payload)
        runs = RunRepository(connection)
        first_link = runs.ensure_run_frame(payload["provenance"]["run_id"], frame.dataset_id, frame.frame_id)
        assert runs.ensure_run_frame(payload["provenance"]["run_id"], frame.dataset_id, frame.frame_id) == first_link
        assert AIOutputRepository(connection).save_ai_output(payload) == first_link
    finally:
        close_database(connection)

    connection = connect_database(db_path)
    try:
        restored_frame = DatasetRepository(connection).get_frame_record(frame.dataset_id, frame.frame_id)
        restored = AIOutputRepository(connection).get_ai_output(payload["provenance"]["run_id"], frame.dataset_id, frame.frame_id)
        config = RunRepository(connection).get_perception_config(payload["provenance"]["run_id"])
        run_frame_id = RunRepository(connection).get_run_frame_id(payload["provenance"]["run_id"], frame.dataset_id, frame.frame_id)
        output = connection.execute("SELECT * FROM perception_outputs WHERE run_frame_id = ?", (run_frame_id,)).fetchone()
        uncertainty = connection.execute("SELECT * FROM uncertainty_results WHERE run_frame_id = ?", (run_frame_id,)).fetchone()

        assert restored_frame == frame
        assert restored is not None
        assert config["perception_task"] == task
        assert config["model_id"] == payload["provenance"]["model_id"]
        assert json.loads(output["output_json"])["task_type"] == task
        assert uncertainty["method"] == payload["uncertainty_result"]["method"]
        assert uncertainty["status"] == payload["uncertainty_result"]["status"]
        assert all(row["type"].upper() != "BLOB" for row in connection.execute("PRAGMA table_info(frames)"))
        assert json.loads(connection.execute("SELECT ground_truth_refs_json FROM frames WHERE frame_id = ?", (frame.frame_id,)).fetchone()[0])["depth"][0]["artifact_type"] == "depth_ground_truth"
    finally:
        close_database(connection)


def test_identical_output_is_semantically_idempotent_and_different_output_conflicts(tmp_path: Path) -> None:
    db_path = tmp_path / "idempotency.sqlite"
    profile, index = indexed_manifest_result(tmp_path)
    frame = index.frames[0]
    record = json.loads(FIXTURES["detection"].read_text(encoding="utf-8"))
    record["provenance"]["run_id"] = "run-idempotency"
    record["frame"] = frame.model_dump(mode="json")
    payload = CanonicalAIOutput.model_validate(record).model_dump(mode="json")

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        DatasetRepository(connection).persist_index_result(index, name="Manifest v2", source_uri=str(tmp_path), dataset_type=profile["source_type"], schema_version="2.0.0")
        create_run(connection, payload)
        outputs = AIOutputRepository(connection)
        first = outputs.save_ai_output(payload)
        reordered = json.loads(json.dumps(payload, sort_keys=True))
        assert outputs.save_ai_output(reordered) == first
        assert connection.execute("SELECT COUNT(*) FROM predictions WHERE run_frame_id = ?", (first,)).fetchone()[0] == 1

        conflicting = copy.deepcopy(payload)
        conflicting["perception_output"]["instances"][0]["confidence"] = 0.5
        conflicting["predictions"][0]["confidence"] = 0.5
        with pytest.raises(StorageConflictError):
            outputs.save_ai_output(conflicting)
        assert CanonicalAIOutput.model_validate(outputs.get_ai_output("run-idempotency", frame.dataset_id, frame.frame_id)).model_dump(mode="json") == payload
    finally:
        close_database(connection)


def test_conflicting_ai_frame_rolls_back_all_ai_state(tmp_path: Path) -> None:
    db_path = tmp_path / "ai-frame-conflict.sqlite"
    profile, index = indexed_manifest_result(tmp_path)
    frame = index.frames[0]
    record = json.loads(FIXTURES["detection"].read_text(encoding="utf-8"))
    record["provenance"]["run_id"] = "run-frame-conflict"
    record["frame"] = frame.model_dump(mode="json")
    payload = CanonicalAIOutput.model_validate(record).model_dump(mode="json")
    conflicting = copy.deepcopy(payload)
    conflicting["frame"]["scene"] = "conflicting-scene"

    initialize_database(db_path)
    connection = connect_database(db_path)
    try:
        DatasetRepository(connection).persist_index_result(
            index,
            name="Manifest v2",
            source_uri=str(tmp_path),
            dataset_type=profile["source_type"],
            schema_version="2.0.0",
        )
        create_run(connection, payload)

        with pytest.raises(StorageConflictError, match="canonical frame payload conflicts"):
            AIOutputRepository(connection).save_ai_output(conflicting)

        assert RunRepository(connection).get_run_frame_id("run-frame-conflict", frame.dataset_id, frame.frame_id) is None
        assert connection.execute("SELECT COUNT(*) FROM run_perception_configs").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM perception_outputs").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM uncertainty_results").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM frame_scores").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM selection_results").fetchone()[0] == 0
    finally:
        close_database(connection)
