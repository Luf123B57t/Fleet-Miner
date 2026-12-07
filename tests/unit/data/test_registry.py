import inspect
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from fleet_miner.data.adapters.folder import FolderAdapter
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.models import SourceFrame
from fleet_miner.data.registry import DatasetAdapterRegistry
from fleet_miner.inference.embedding import EmbeddingExtractor, EncoderMetadata


def write_image(path: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())


def test_registry_indexes_folder_and_rejects_unknown_source(tmp_path: Path) -> None:
    write_image(tmp_path / "frames" / "one.png")
    registry = DatasetAdapterRegistry()
    profile = {"source_type": "folder", "dataset_id": "folder", "camera_channels": []}

    result = registry.index(profile, tmp_path)

    assert result.frames[0].native_id == "frames/one.png"
    with pytest.raises(DataSourceError, match="Unsupported"):
        registry.resolve({"source_type": "unknown"}, tmp_path)


def test_folder_indexing_persists_readable_absolute_image_uri_and_stable_identity(tmp_path: Path) -> None:
    root_image = tmp_path / "one.png"
    nested_image = tmp_path / "frames" / "nested" / "two.png"
    write_image(root_image)
    write_image(nested_image)
    profile = {"source_type": "folder", "dataset_id": "folder", "camera_channels": []}
    registry = DatasetAdapterRegistry()

    first = registry.index(profile, tmp_path)
    second = registry.index(profile, tmp_path)
    first_by_native = {frame.native_id: frame for frame in first.frames}

    assert Path(first_by_native["one.png"].image_uri) == root_image.resolve()
    assert Path(first_by_native["frames/nested/two.png"].image_uri) == nested_image.resolve()
    assert all(Path(frame.image_uri).is_file() for frame in first.frames)
    assert first_by_native["frames/nested/two.png"].native_id == "frames/nested/two.png"
    assert [frame.frame_id for frame in first.frames] == [frame.frame_id for frame in second.frames]
    assert [frame.native_id for frame in first.frames] == [frame.native_id for frame in second.frames]
    assert [frame.image_uri for frame in first.frames] == [frame.image_uri for frame in second.frames]

    class _Backend:
        metadata = EncoderMetadata("fixture", "v1", "fixture", expected_dimension=1)

        def encode_batch(self, images: tuple[object, ...]) -> tuple[tuple[float, ...], ...]:
            assert len(images) == 1
            return ((1.0,),)

    result = EmbeddingExtractor(_Backend()).encode(first_by_native["frames/nested/two.png"])
    assert result.frame_id == first_by_native["frames/nested/two.png"].frame_id


def test_folder_image_loader_contract_has_no_hard_coded_workspace_root() -> None:
    source = inspect.getsource(FolderAdapter)
    assert "/workspace" not in source
    assert "\\workspace" not in source
    assert "tmp" not in source.lower()


def test_registry_routes_canonical_manifest_with_task_metadata(tmp_path: Path) -> None:
    write_image(tmp_path / "images" / "one.png")
    source = SourceFrame("manifest-data", "native-one", "images/one.png", camera_channel="CAM_FRONT")
    manifest = {
        "schema_version": "2.0.0",
        "dataset_id": "manifest-data",
        "profile_id": "manifest-profile",
        "source_type": "canonical_manifest",
        "root_uri": str(tmp_path),
        "frames": [
            {
                "dataset_id": "manifest-data",
                "frame_id": generate_frame_id(source.dataset_id, source.native_id, source.camera_channel),
                    "native_id": "native-one",
                    "image_uri": "images/one.png",
                    "camera_channel": "CAM_FRONT",
                "task_capabilities": ["segmentation", "detection"],
                "ground_truth_refs": {
                    "segmentation": [{"uri": "labels/one.png", "artifact_type": "semantic_mask", "format": "png"}]
                },
                "metadata": {},
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    profile = {
        "source_type": "canonical_manifest",
        "dataset_id": "manifest-data",
        "profile_id": "manifest-profile",
        "source_options": {"manifest_uri": "manifest.json"},
    }

    result = DatasetAdapterRegistry().index(profile, tmp_path)

    assert [task.value for task in result.frames[0].task_capabilities] == ["detection", "segmentation"]
    assert result.frames[0].ground_truth_refs["segmentation"][0].uri == "labels/one.png"


def test_registry_pairs_kitti_depth_ground_truth_only_when_present(tmp_path: Path) -> None:
    write_image(tmp_path / "images" / "sequence" / "one.png")
    write_image(tmp_path / "ground_truth" / "sequence" / "one.png")
    profile = {
        "source_type": "kitti_depth",
        "dataset_id": "kitti",
        "source_options": {
            "images_dir": "images",
            "ground_truth_dir": "ground_truth",
            "ground_truth_extension": ".png",
        },
    }

    result = DatasetAdapterRegistry().index(profile, tmp_path)

    frame = result.frames[0]
    assert frame.native_id == "sequence/one.png"
    assert [task.value for task in frame.task_capabilities] == ["depth"]
    assert frame.ground_truth_refs["depth"][0].uri == "ground_truth/sequence/one.png"
