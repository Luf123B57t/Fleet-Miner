from pathlib import Path

import pytest

from fleet_miner.data.errors import DatasetValidationError
from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.manifest import (
    DEFAULT_SCHEMA_PATH,
    compatibility,
    load_json,
    load_schema,
    manifest_to_source_frames,
    resolve_root_uri,
    validate_manifest,
    validate_profile_manifest_identity,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures"


def test_loads_t019_valid_manifest_from_canonical_schema() -> None:
    manifest = load_json(FIXTURES / "dataset_manifest_valid.json")
    schema = load_schema()

    assert DEFAULT_SCHEMA_PATH == ROOT / "schemas" / "dataset_manifest.schema.json"
    validate_manifest(manifest, schema)


def test_invalid_t019_manifest_is_rejected() -> None:
    with pytest.raises(DatasetValidationError, match="image_uri"):
        validate_manifest(load_json(FIXTURES / "dataset_manifest_invalid.json"), load_schema())


@pytest.mark.parametrize("mutation", ["dataset", "duplicate", "broken_link"])
def test_manifest_semantic_errors_are_rejected(mutation: str) -> None:
    manifest = load_json(FIXTURES / "dataset_manifest_valid.json")
    if mutation == "dataset":
        manifest["frames"][0]["dataset_id"] = "other"
    elif mutation == "duplicate":
        manifest["frames"][1]["frame_id"] = manifest["frames"][0]["frame_id"]
    else:
        manifest["frames"][0]["prev_frame_id"] = "missing"

    with pytest.raises(DatasetValidationError):
        validate_manifest(manifest, load_schema())


def test_manifest_profile_identity_mismatch_is_rejected() -> None:
    profile = {
        "profile_id": "other",
        "source_type": "folder",
        "dataset_id": "generic-dataset",
    }
    with pytest.raises(DatasetValidationError, match="profile_id mismatch"):
        validate_profile_manifest_identity(profile, load_json(FIXTURES / "dataset_manifest_valid.json"))


def test_manifest_conversion_preserves_source_identity_and_links() -> None:
    frames = manifest_to_source_frames(load_json(FIXTURES / "nuscenes_sample_manifest.json"), "fixture.json")

    assert frames[0].native_id == "sample-data-token-001"
    assert frames[0].next_native_id == "sample-data-token-002"
    assert frames[1].prev_native_id == "sample-data-token-001"
    assert frames[0].provided_frame_id
    assert frames[0].metadata["native_camera_name"] == "CAM_FRONT"


def test_canonical_manifest_rejects_uuid5_identity_mismatch() -> None:
    manifest = load_json(FIXTURES / "dataset_manifest_valid.json")
    frame = manifest["frames"][0]
    frame["frame_id"] = generate_frame_id(frame["dataset_id"], "different-native", frame.get("camera_channel"))

    with pytest.raises(DatasetValidationError, match="Fleet Miner UUID5 identity"):
        validate_manifest(manifest, load_schema())


def test_canonical_manifest_rejects_non_uuid_frame_id() -> None:
    manifest = load_json(FIXTURES / "dataset_manifest_valid.json")
    manifest["frames"][0]["frame_id"] = "not-a-uuid"

    with pytest.raises(DatasetValidationError, match="schema validation"):
        validate_manifest(manifest, load_schema())


@pytest.mark.parametrize(
    "frame, expected",
    [
        ({"scene": "scene", "timestamp": 1}, "FULL"),
        ({"scene": "scene", "timestamp": None}, "CORE"),
        ({"scene": "scene"}, "CORE"),
        ({"timestamp": 1}, "CORE"),
    ],
)
def test_compatibility_accepts_omitted_optional_fields(frame: dict, expected: str) -> None:
    assert compatibility({"frames": [frame]})[0] == expected


def test_root_uri_accepts_matching_outer_quotes(tmp_path: Path) -> None:
    assert resolve_root_uri(f'  "{tmp_path}"  ') == tmp_path.resolve()
    with pytest.raises(DatasetValidationError, match="unmatched"):
        resolve_root_uri(f'"{tmp_path}')
