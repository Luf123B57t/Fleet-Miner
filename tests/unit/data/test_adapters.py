import builtins
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from fleet_miner.data.adapters.bdd100k import BDD100KAdapter
from fleet_miner.data.adapters.custom_manifest import CustomManifestAdapter
from fleet_miner.data.adapters.folder import FolderAdapter
from fleet_miner.data.adapters.nuscenes import NuScenesAdapter
from fleet_miner.data.adapters.waymo import WaymoAdapter, WaymoRawFrame
from fleet_miner.data.errors import DataSourceError, MissingOptionalDependencyError
from fleet_miner.data.indexer import FrameIndexer
from fleet_miner.data.manifest import load_yaml
from fleet_miner.data.models import SourceItemError

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs" / "datasets"


def image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image_bytes())


def test_folder_adapter_discovers_nested_case_insensitive_images(tmp_path: Path) -> None:
    write_image(tmp_path / "nested" / "A.PNG")
    (tmp_path / "nested" / "note.txt").write_text("ignore", encoding="utf-8")
    profile = {"dataset_id": "folder", "camera_channels": []}
    frames = list(FolderAdapter(profile, tmp_path).iter_source_frames())

    assert [frame.native_id for frame in frames] == ["nested/A.PNG"]
    assert frames[0].scene is None and frames[0].timestamp is None


def test_folder_adapter_scans_images_only_and_preserves_dataset_relative_identity(tmp_path: Path) -> None:
    write_image(tmp_path / "images" / "a.jpg")
    write_image(tmp_path / "labels" / "a.png")
    profile = {"dataset_id": "folder", "camera_channels": []}
    frames = list(FolderAdapter(profile, tmp_path).iter_source_frames())
    assert len(frames) == 1
    assert frames[0].native_id == "images/a.jpg"


def test_nuscenes_adapter_maps_cam_front_only(tmp_path: Path) -> None:
    metadata = tmp_path / "v1.0-mini"
    metadata.mkdir()
    write_image(tmp_path / "samples" / "front.png")
    tables = {
        "sample_data": [
            {"token": "front", "calibrated_sensor_token": "cal-front", "sample_token": "sample", "timestamp": 1, "filename": "samples/front.png", "prev": "", "next": ""},
            {"token": "back", "calibrated_sensor_token": "cal-back", "sample_token": "sample", "timestamp": 1, "filename": "samples/front.png", "prev": "", "next": ""},
        ],
        "sample": [{"token": "sample", "scene_token": "scene"}],
        "scene": [{"token": "scene"}],
        "calibrated_sensor": [{"token": "cal-front", "sensor_token": "sensor-front"}, {"token": "cal-back", "sensor_token": "sensor-back"}],
        "sensor": [{"token": "sensor-front", "channel": "CAM_FRONT"}, {"token": "sensor-back", "channel": "CAM_BACK"}],
    }
    for name, payload in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    profile = load_yaml(CONFIGS / "nuscenes_mini.yaml")
    frames = list(NuScenesAdapter(profile, tmp_path).iter_source_frames())

    assert len(frames) == 1
    assert frames[0].native_id == "front"
    result = FrameIndexer(tmp_path).index(frames, profile["dataset_id"])
    assert result.compatibility == "FULL"


def test_bdd_adapter_uses_committed_profile_without_metadata_source(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "bdd100k.yaml")
    write_image(tmp_path / "images" / "100k" / "train" / "one.jpg")
    frames = list(BDD100KAdapter(profile, tmp_path).iter_source_frames())
    result = FrameIndexer(tmp_path).index(frames, profile["dataset_id"])

    assert result.compatibility == "CORE"
    assert result.frames[0].metadata["_ingestion"]["source_native_id"]
    assert set(result.frames[0].metadata) == {"_ingestion"}


@pytest.mark.parametrize(
    ("input_format", "manifest_name", "contents"),
    [
        ("csv", "manifest.csv", "image_path,native\nimage.png,custom-1\n"),
        ("json", "manifest.json", '[{"image_path": "image.png", "native": "custom-1"}]'),
        ("jsonl", "manifest.jsonl", '{"image_path": "image.png", "native": "custom-1"}\n'),
    ],
)
def test_custom_adapter_supports_declared_formats(tmp_path: Path, input_format: str, manifest_name: str, contents: str) -> None:
    write_image(tmp_path / "image.png")
    (tmp_path / manifest_name).write_text(contents, encoding="utf-8")
    profile = load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"].update({"input_format": input_format, "manifest_uri": manifest_name})
    profile["source_options"]["mapping"].update({"image_uri": "image_path", "native_id": "native"})
    frames = list(CustomManifestAdapter(profile, tmp_path).iter_source_frames())
    result = FrameIndexer(tmp_path).index(frames, profile["dataset_id"])

    assert result.valid_count == 1
    assert result.compatibility == "CORE"


def test_custom_adapter_reports_invalid_timestamp_with_csv_line(tmp_path: Path) -> None:
    write_image(tmp_path / "image.png")
    (tmp_path / "manifest.csv").write_text("image_path,time\nimage.png,not-a-time\n", encoding="utf-8")
    profile = load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"]["mapping"]["timestamp"] = "time"
    frames = list(CustomManifestAdapter(profile, tmp_path).iter_source_frames())

    assert isinstance(frames[0], SourceItemError)
    assert frames[0].source_ref == "manifest.csv:2"


def test_custom_adapter_preserves_mapped_task_metadata(tmp_path: Path) -> None:
    write_image(tmp_path / "image.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps([{
            "image_path": "image.png", "native": "custom-1",
            "tasks": ["depth"],
            "gt": {"depth": [{"uri": "labels/depth.png", "artifact_type": "depth_ground_truth"}]},
        }]),
        encoding="utf-8",
    )
    profile = load_yaml(CONFIGS / "custom_dataset.template.yaml")
    profile["source_options"].update({"input_format": "json", "manifest_uri": "manifest.json"})
    profile["source_options"]["mapping"].update({
        "image_uri": "image_path", "native_id": "native",
        "task_capabilities": "tasks", "ground_truth_refs": "gt",
    })
    result = FrameIndexer(tmp_path).index(CustomManifestAdapter(profile, tmp_path).iter_source_frames(), profile["dataset_id"])

    assert [task.value for task in result.frames[0].task_capabilities] == ["depth"]
    assert result.frames[0].ground_truth_refs["depth"][0].uri == "labels/depth.png"


def test_nuscenes_adapter_rejects_missing_or_unknown_scene_token(tmp_path: Path) -> None:
    metadata = tmp_path / "v1.0-mini"
    metadata.mkdir()
    write_image(tmp_path / "samples" / "front.png")
    tables = {
        "sample_data": [{"token": "front", "calibrated_sensor_token": "cal", "sample_token": "sample", "timestamp": 1, "filename": "samples/front.png"}],
        "sample": [{"token": "sample", "scene_token": "unknown"}],
        "scene": [{"token": "known"}],
        "calibrated_sensor": [{"token": "cal", "sensor_token": "sensor"}],
        "sensor": [{"token": "sensor", "channel": "CAM_FRONT"}],
    }
    for name, payload in tables.items():
        (metadata / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    profile = load_yaml(CONFIGS / "nuscenes_mini.yaml")
    frames = list(NuScenesAdapter(profile, tmp_path).iter_source_frames())

    assert isinstance(frames[0], SourceItemError)
    assert frames[0].code == "MISSING_REFERENCE"
    assert frames[0].field == "scene_token"


def test_waymo_streams_raw_frames_after_materializing_each_image(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path)
    first = WaymoRawFrame("context-a", 1, image_bytes())
    second = WaymoRawFrame("context-a", 2, image_bytes())

    def backend():
        yield first
        assert adapter._cache_path(adapter._cache_root(), first).is_file()
        yield second

    adapter.backend = backend()
    assert len(list(adapter.iter_source_frames())) == 2


@pytest.mark.parametrize(("unit", "value", "expected"), [("us", "7", 7), ("ms", "7", 7000), ("s", "1.5", 1500000), ("iso8601", "1970-01-01T00:00:01+00:00", 1000000)])
def test_custom_timestamp_units(unit: str, value: str, expected: int) -> None:
    assert CustomManifestAdapter._timestamp(value, unit) == expected


def test_waymo_fake_backend_materializes_cache_and_links_contexts(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    raw = [
        WaymoRawFrame("context-a", 2, image_bytes()),
        WaymoRawFrame("context-b", 1, image_bytes()),
        WaymoRawFrame("context-a", 1, image_bytes()),
    ]
    adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path, backend=raw)
    frames = list(adapter.iter_source_frames())
    result = FrameIndexer(tmp_path, artifact_roots=[adapter._cache_root()]).index(frames, profile["dataset_id"])

    assert result.compatibility == "FULL"
    context_a = [frame for frame in result.frames if frame.scene == "context-a"]
    assert context_a[0].next_frame_id == context_a[1].frame_id
    assert all(Path(frame.image_uri).is_relative_to(adapter._cache_root()) for frame in result.frames)


def test_waymo_cache_path_is_deterministic_and_reused(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    raw = WaymoRawFrame("context-a", 7, image_bytes())
    first_adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path, backend=[raw])
    first_frame = list(first_adapter.iter_source_frames())[0]
    cache_path = Path(first_frame.image_uri)
    first_mtime = cache_path.stat().st_mtime_ns

    second_adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path, backend=[raw])
    second_frame = list(second_adapter.iter_source_frames())[0]

    assert Path(second_frame.image_uri) == cache_path
    assert second_adapter._cache_path(second_adapter._cache_root(), raw) == cache_path
    assert cache_path.stat().st_mtime_ns == first_mtime


def test_waymo_cache_rejects_escape_and_hashes_unsafe_context(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    profile["source_options"]["cache_dir"] = "../outside-cache"
    with pytest.raises(DataSourceError, match="escapes workspace root"):
        WaymoAdapter(profile, tmp_path, workspace_root=tmp_path)._cache_root()

    safe_profile = load_yaml(CONFIGS / "waymo_open.yaml")
    raw = WaymoRawFrame("../../unsafe-context", 9, image_bytes())
    adapter = WaymoAdapter(safe_profile, tmp_path, workspace_root=tmp_path, backend=[raw])
    frame = list(adapter.iter_source_frames())[0]

    assert Path(frame.image_uri).is_relative_to(adapter._cache_root())
    assert "unsafe-context" not in Path(frame.image_uri).parts


def test_waymo_temporal_links_never_cross_contexts(tmp_path: Path) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    raw = [
        WaymoRawFrame("context-a", 1, image_bytes()),
        WaymoRawFrame("context-b", 2, image_bytes()),
        WaymoRawFrame("context-a", 3, image_bytes()),
        WaymoRawFrame("context-b", 4, image_bytes()),
    ]
    adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path, backend=raw)
    result = FrameIndexer(tmp_path, artifact_roots=[adapter._cache_root()]).index(
        adapter.iter_source_frames(), profile["dataset_id"]
    )
    by_id = {frame.frame_id: frame for frame in result.frames}

    for frame in result.frames:
        for linked_id in (frame.prev_frame_id, frame.next_frame_id):
            if linked_id is not None:
                assert by_id[linked_id].scene == frame.scene


def test_waymo_missing_optional_dependency_is_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = load_yaml(CONFIGS / "waymo_open.yaml")
    adapter = WaymoAdapter(profile, tmp_path, workspace_root=tmp_path)
    original_import = builtins.__import__

    def missing_waymo(name: str, *args: object, **kwargs: object) -> object:
        if name in {"tensorflow", "waymo_open_dataset"}:
            raise ImportError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_waymo)
    with pytest.raises(MissingOptionalDependencyError, match="optional TensorFlow"):
        list(adapter.iter_source_frames())
