import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts import prepare_dataset
from fleet_miner.data.errors import (
    DataSourceError,
    DatasetValidationError,
    IndexingError,
    MissingOptionalDependencyError,
)
from fleet_miner.data.identity import generate_frame_id

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs" / "datasets"
FIXTURES = ROOT / "tests" / "fixtures"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "config_name",
    ["nuscenes_mini.yaml", "bdd100k.yaml", "waymo_open.yaml", "kitti_depth.yaml", "custom_dataset.template.yaml"],
)
def test_profiles_load_and_validate(config_name: str) -> None:
    profile = prepare_dataset.load_yaml(CONFIGS / config_name)

    prepare_dataset.validate_profile(profile)


def test_config_only_cli_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = prepare_dataset.main(["--config", str(CONFIGS / "nuscenes_mini.yaml")])

    assert exit_code == 0
    assert "Dataset profile: nuscenes_mini" in capsys.readouterr().out


def test_custom_profile_rejects_unsupported_input_format() -> None:
    profile = prepare_dataset.load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"]["input_format"] = "folder"

    with pytest.raises(DatasetValidationError, match="input_format"):
        prepare_dataset.validate_profile(profile)


def test_custom_profile_requires_image_uri_mapping() -> None:
    profile = prepare_dataset.load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"]["mapping"]["image_uri"] = None

    with pytest.raises(DatasetValidationError, match="mapping.image_uri"):
        prepare_dataset.validate_profile(profile)


@pytest.mark.parametrize("field", ["python_module", "command"])
def test_custom_profile_rejects_executable_fields(field: str) -> None:
    profile = prepare_dataset.load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"][field] = "not-allowed"

    with pytest.raises(DatasetValidationError, match=field):
        prepare_dataset.validate_profile(profile)


@pytest.mark.parametrize(
    ("config_name", "manifest_name", "compatibility"),
    [
        ("nuscenes_mini.yaml", "nuscenes_sample_manifest.json", "FULL"),
        ("bdd100k.yaml", "bdd100k_sample_manifest.json", "CORE"),
        ("waymo_open.yaml", "waymo_sample_manifest.json", "FULL"),
    ],
)
def test_valid_manifest_cli_reports_compatibility(
    capsys: pytest.CaptureFixture[str], config_name: str, manifest_name: str, compatibility: str
) -> None:
    exit_code = prepare_dataset.main(
        ["--config", str(CONFIGS / config_name), "--manifest", str(FIXTURES / manifest_name)]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Manifest: VALID" in output
    assert f"Compatibility: {compatibility}" in output


def test_invalid_manifest_cli_fails_without_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = prepare_dataset.main(
        [
            "--config",
            str(CONFIGS / "nuscenes_mini.yaml"),
            "--manifest",
            str(FIXTURES / "dataset_manifest_invalid.json"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code != 0
    assert "ERROR:" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "error", [
        DatasetValidationError("bad manifest"),
        DataSourceError("bad source"),
        IndexingError("bad index"),
        MissingOptionalDependencyError("missing waymo"),
    ],
)
def test_cli_renders_all_expected_dataset_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    monkeypatch.setattr(prepare_dataset, "load_yaml", lambda _: (_ for _ in ()).throw(error))

    assert prepare_dataset.main(["--config", "profile.yaml"]) == 1
    captured = capsys.readouterr()
    assert f"ERROR: {error}" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("field", ["profile_id", "source_type", "dataset_id"])
def test_profile_manifest_identity_mismatch_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str
) -> None:
    manifest = copy.deepcopy(load_json(FIXTURES / "nuscenes_sample_manifest.json"))
    if field == "source_type":
        manifest[field] = "folder"
    elif field == "dataset_id":
        manifest[field] = "other-dataset"
        rewritten_ids = {
            frame["frame_id"]: generate_frame_id(
                "other-dataset", frame["native_id"], frame.get("camera_channel")
            )
            for frame in manifest["frames"]
        }
        for frame in manifest["frames"]:
            frame["dataset_id"] = "other-dataset"
            frame["frame_id"] = rewritten_ids[frame["frame_id"]]
            for relation in ("prev_frame_id", "next_frame_id"):
                if frame.get(relation) is not None:
                    frame[relation] = rewritten_ids[frame[relation]]
    else:
        manifest[field] = "unexpected-profile"
    manifest_path = tmp_path / "mismatch.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    exit_code = prepare_dataset.main(
        ["--config", str(CONFIGS / "nuscenes_mini.yaml"), "--manifest", str(manifest_path)]
    )

    assert exit_code == 1
    assert f"Profile/manifest {field} mismatch" in capsys.readouterr().err


def test_check_paths_requires_missing_environment_variable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("NUSCENES_ROOT", raising=False)

    exit_code = prepare_dataset.main(["--config", str(CONFIGS / "nuscenes_mini.yaml"), "--check-paths"])

    assert exit_code == 1
    assert "Environment variable 'NUSCENES_ROOT'" in capsys.readouterr().err


def test_index_cli_writes_only_a_v2_canonical_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    Image.new("RGB", (2, 2), "white").save(tmp_path / "frame.png")
    profile = {
        "profile_version": "1.0",
        "profile_id": "folder-test",
        "display_name": "Folder Test",
        "built_in": False,
        "developer_mode": True,
        "source_type": "folder",
        "dataset_id": "folder-test",
        "root_uri": str(tmp_path),
        "camera_channels": [],
        "source_options": {},
        "capabilities": {},
        "task_capabilities": None,
    }
    config = tmp_path / "profile.yaml"
    output = tmp_path / "manifest.json"
    config.write_text(json.dumps(profile), encoding="utf-8")

    assert prepare_dataset.main(["--config", str(config), "--index", "--output-manifest", str(output)]) == 0
    manifest = load_json(output)

    assert capsys.readouterr().out.endswith("Indexed frames: 1\n")
    assert manifest["schema_version"] == "2.0.0"
    assert "scene_id" not in manifest["frames"][0]
