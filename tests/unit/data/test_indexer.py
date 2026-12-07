from pathlib import Path

import pytest
from PIL import Image

from fleet_miner.data.errors import IndexingError
from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.indexer import FrameIndexer
from fleet_miner.data.models import SourceFrame, SourceItemError


def make_image(root: Path, name: str = "image.png") -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), "white").save(path)
    return path.relative_to(root).as_posix()


def source(image_uri: str, **overrides: object) -> SourceFrame:
    values = {"dataset_id": "dataset", "native_id": "native", "image_uri": image_uri, "metadata": {}}
    values.update(overrides)
    return SourceFrame(**values)


def test_uuid5_identity_changes_only_with_locked_inputs(tmp_path: Path) -> None:
    uri = make_image(tmp_path)
    base = source(uri)
    make_id = lambda frame: generate_frame_id(frame.dataset_id, frame.native_id, frame.camera_channel)
    assert make_id(base) == make_id(base)
    assert make_id(base) != make_id(source(uri, dataset_id="other"))
    assert make_id(base) != make_id(source(uri, native_id="other"))
    assert make_id(base) != make_id(source(uri, camera_channel="CAM_FRONT"))


def test_indexes_one_thousand_unique_frames_deterministically(tmp_path: Path) -> None:
    uri = make_image(tmp_path)
    frames = [source(uri, native_id=f"native-{index:04d}") for index in range(1000)]
    first = FrameIndexer(tmp_path).index(reversed(frames), "dataset")
    second = FrameIndexer(tmp_path).index(frames, "dataset")

    assert len({frame.frame_id for frame in first.frames}) == 1000
    assert [frame.frame_id for frame in first.frames] == [frame.frame_id for frame in second.frames]


def test_duplicate_identity_invalidates_entire_group_in_skip_mode(tmp_path: Path) -> None:
    uri = make_image(tmp_path)
    result = FrameIndexer(tmp_path, skip_invalid=True).index([source(uri), source(uri), source(uri, native_id="ok")], "dataset")

    assert result.valid_count == 1
    assert len([issue for issue in result.issues if issue.code == "DUPLICATE_SOURCE_IDENTITY"]) == 2


def test_source_item_errors_are_handled_only_by_indexer_policy(tmp_path: Path) -> None:
    uri = make_image(tmp_path)
    item_error = SourceItemError("SOURCE_ERROR", "invalid native row", "row:2", "image_uri")
    with pytest.raises(IndexingError, match="SOURCE_ERROR"):
        FrameIndexer(tmp_path).index([item_error], "dataset")
    result = FrameIndexer(tmp_path, skip_invalid=True).index([item_error, source(uri)], "dataset")
    assert result.valid_count == 1
    assert result.issues[0].source_ref == "row:2"


def test_missing_and_corrupt_images_follow_strict_and_skip_policy(tmp_path: Path) -> None:
    uri = make_image(tmp_path, "valid.png")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_text("not an image", encoding="utf-8")
    with pytest.raises(IndexingError):
        FrameIndexer(tmp_path).index([source("missing.png")], "dataset")
    result = FrameIndexer(tmp_path, skip_invalid=True).index([source(uri), source("corrupt.png", native_id="bad")], "dataset")
    assert result.valid_count == 1
    assert result.issues[0].code == "CORRUPT_IMAGE"


def test_temporal_links_and_full_compatibility(tmp_path: Path) -> None:
    first_uri = make_image(tmp_path, "one.png")
    second_uri = make_image(tmp_path, "two.png")
    result = FrameIndexer(tmp_path).index(
        [
            source(first_uri, native_id="one", scene="scene", timestamp=1, next_native_id="two"),
            source(second_uri, native_id="two", scene="scene", timestamp=2, prev_native_id="one"),
        ],
        "dataset",
    )

    assert result.compatibility == "FULL"
    assert result.frames[0].next_frame_id == result.frames[1].frame_id
    assert result.frames[0].metadata["_ingestion"]["source_native_id"] == "one"
    assert result.frames[0].native_id == "one"
    assert "native_id" in result.frames[0].model_fields


def test_path_traversal_and_reserved_metadata_conflict_are_rejected(tmp_path: Path) -> None:
    uri = make_image(tmp_path)
    with pytest.raises(IndexingError, match="INVALID_IMAGE_PATH"):
        FrameIndexer(tmp_path).index([source("../outside.png")], "dataset")
    with pytest.raises(IndexingError, match="RESERVED_METADATA_CONFLICT"):
        FrameIndexer(tmp_path).index([source(uri, metadata={"_ingestion": {"source_native_id": "other"}})], "dataset")
