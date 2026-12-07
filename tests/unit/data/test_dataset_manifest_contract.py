import copy
import json
from pathlib import Path

import pytest

from scripts import prepare_dataset
from fleet_miner.data.errors import DatasetValidationError

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "schemas" / "dataset_manifest.schema.json"
FIXTURES = ROOT / "tests" / "fixtures"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def schema() -> dict:
    return load_json(SCHEMA_PATH)


@pytest.fixture
def valid_manifest() -> dict:
    return load_json(FIXTURES / "dataset_manifest_valid.json")


def test_generic_valid_fixture_passes(schema: dict, valid_manifest: dict) -> None:
    prepare_dataset.validate_manifest(valid_manifest, schema)


def test_invalid_fixture_fails_schema(schema: dict) -> None:
    invalid_manifest = load_json(FIXTURES / "dataset_manifest_invalid.json")

    with pytest.raises(DatasetValidationError, match="image_uri"):
        prepare_dataset.validate_manifest(invalid_manifest, schema)


@pytest.mark.parametrize(
    ("fixture_name", "expected_compatibility"),
    [
        ("nuscenes_sample_manifest.json", "FULL"),
        ("bdd100k_sample_manifest.json", "CORE"),
        ("waymo_sample_manifest.json", "FULL"),
    ],
)
def test_built_in_samples_pass(schema: dict, fixture_name: str, expected_compatibility: str) -> None:
    manifest = load_json(FIXTURES / fixture_name)

    prepare_dataset.validate_manifest(manifest, schema)

    assert prepare_dataset.compatibility(manifest)[0] == expected_compatibility


def test_duplicate_frame_id_fails_semantic_validation(valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][1]["frame_id"] = manifest["frames"][0]["frame_id"]

    with pytest.raises(DatasetValidationError, match="duplicate frame_id"):
        prepare_dataset.validate_manifest_semantics(manifest)


def test_frame_dataset_id_mismatch_fails_semantic_validation(valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0]["dataset_id"] = "other-dataset"

    with pytest.raises(DatasetValidationError, match="does not match"):
        prepare_dataset.validate_manifest_semantics(manifest)


def test_unknown_prev_frame_id_fails_semantic_validation(valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0]["prev_frame_id"] = "missing-frame"

    with pytest.raises(DatasetValidationError, match="is not in the manifest"):
        prepare_dataset.validate_manifest_semantics(manifest)


@pytest.mark.parametrize("relation", ["prev_frame_id", "next_frame_id"])
def test_self_temporal_reference_fails_semantic_validation(valid_manifest: dict, relation: str) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0][relation] = manifest["frames"][0]["frame_id"]

    with pytest.raises(DatasetValidationError, match="cannot self-reference"):
        prepare_dataset.validate_manifest_semantics(manifest)


def test_negative_timestamp_fails_schema(schema: dict, valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0]["timestamp"] = -1

    with pytest.raises(DatasetValidationError, match="minimum"):
        prepare_dataset.validate_manifest(manifest, schema)


def test_bdd_manifest_allows_null_scene_and_timestamp(schema: dict) -> None:
    manifest = load_json(FIXTURES / "bdd100k_sample_manifest.json")

    prepare_dataset.validate_manifest(manifest, schema)
    assert all(frame["scene"] is None and frame["timestamp"] is None for frame in manifest["frames"])


def test_metadata_allows_arbitrary_keys(schema: dict, valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0]["metadata"]["future_extension"] = {"nested": ["value"]}

    prepare_dataset.validate_manifest(manifest, schema)


def test_unknown_frame_field_is_rejected_by_schema(schema: dict, valid_manifest: dict) -> None:
    manifest = copy.deepcopy(valid_manifest)
    manifest["frames"][0]["unsupported"] = "value"

    with pytest.raises(DatasetValidationError, match="Additional properties"):
        prepare_dataset.validate_manifest(manifest, schema)


def test_v2_manifest_uses_scene_and_kitti_gt_artifact_reference(schema: dict) -> None:
    manifest = load_json(FIXTURES / "kitti_depth_sample_manifest.json")

    prepare_dataset.validate_manifest(manifest, schema)
    frame = manifest["frames"][0]
    assert manifest["schema_version"] == "2.0.0"
    assert "scene_id" not in frame
    assert frame["task_capabilities"] == ["depth"]
    assert frame["ground_truth_refs"]["depth"][0]["artifact_type"] == "depth_ground_truth"


def test_manifest_rejects_duplicate_capabilities_and_dense_gt_metadata(schema: dict, valid_manifest: dict) -> None:
    duplicate = copy.deepcopy(valid_manifest)
    duplicate["frames"][0]["task_capabilities"] = ["detection", "detection"]
    with pytest.raises(DatasetValidationError, match="unique"):
        prepare_dataset.validate_manifest(duplicate, schema)

    dense = copy.deepcopy(valid_manifest)
    dense["frames"][0]["ground_truth_refs"] = {
        "depth": [{"uri": "ground_truth/frame.png", "artifact_type": "depth_ground_truth", "metadata": {"pixels": [1, 2]}}]
    }
    with pytest.raises(DatasetValidationError):
        prepare_dataset.validate_manifest(dense, schema)


def test_v1_manifest_is_read_normalized_but_new_output_is_v2(schema: dict, valid_manifest: dict) -> None:
    legacy = copy.deepcopy(valid_manifest)
    legacy["schema_version"] = "1.0"
    for frame in legacy["frames"]:
        frame["scene_id"] = frame.pop("scene")

    normalized = prepare_dataset.validate_manifest(legacy, schema)

    assert normalized["schema_version"] == "2.0.0"
    assert "scene" in normalized["frames"][0]
